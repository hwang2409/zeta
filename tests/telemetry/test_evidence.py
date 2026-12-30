"""ZETA-512 operation evidence: every read-time state through the real receiver commit path.

Producers are the real recorder, operation, activity, effect, and child-spawn APIs sending frames to a real
``CaptureServer``; dead producers are real exited processes found by the receiver's own sweeps; reclaim is
the soft cap's own ``delete_oldest_chunk``. Only ``kind_conflict`` is built with SQL: the commit path
validates the projection, so it cannot produce one.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest

from tests.support.capture import settle
from tests.support.owned import hang_guard
from tests.telemetry.test_capture_v2 import (
    _capture_env,
    _hold_output_slots,
    _make_owner,
    _send_output_frame,
)
from tests.telemetry.test_effects import _effect_tool_loop
from zeta.agent._child_spawn import child_terminal, observe_child_setup
from zeta.protocol.types import ToolCall, ToolResult
from zeta.read_page import InvalidParams
from zeta.telemetry import facts
from zeta.telemetry.attempt_output import _birth, drain_capture
from zeta.telemetry.capture_client import (
    BytesBodyRef,
    CaptureFacts,
    FrameType,
    SeriesJoin,
)
from zeta.telemetry.facts import (
    Dimension,
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    Result,
    VersionFact,
)
from zeta.telemetry.final_body import tool_observation_scope
from zeta.telemetry.owner import owner_to_wire
from zeta.telemetry.receiver import content, store
from zeta.telemetry.receiver import facts as projection
from zeta.telemetry.receiver.evidence import (
    EVIDENCE_SETTLE_NS,
    RECLAIM_FLOOR_MARGIN_NS,
    TelemetryEvidenceReader,
)
from zeta.telemetry.receiver.paths import database_path
from zeta.telemetry.recorder import ObservationRecorder
from zeta.telemetry.viewer import OperationNotFound
from zeta.telemetry.viewer.evidence import EvidenceNotFound

SESSION = "e" * 32
BODY = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hello"}]}).encode()
_DIGEST = re.compile(r"[0-9a-f]{64}|v2:")


@contextmanager
def _env(tmp_path, **options):
    with _capture_env(tmp_path, use_default_socket=True, **options) as env:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")  # Operation facts need the home identity.
        _make_owner(env.home, SESSION)
        recorder = ObservationRecorder.capture(env.home, SESSION)
        assert recorder is not None
        env.session_recorder = recorder
        yield env


def _read(env, operation_id, *, now=None, **params):
    assert drain_capture(hang_guard())
    reader = TelemetryEvidenceReader(env.home) if now is None else TelemetryEvidenceReader(env.home, now_ns=lambda: now)
    page = reader.operation_evidence({"session_id": SESSION, "operation_id": operation_id, **params}, lambda _: True)
    # T12 (evidence part): no field of any page is or contains a content digest or address.
    assert not _DIGEST.search(json.dumps(page)), page
    return page


def _states(page):
    return {item["relation"]: (item["state"], item["reason"], item["units"]) for item in page["primary"]}


def _clock(env, operation_id):
    """(started_wall, wall of its last record) of a stored operation, for an injected read clock."""
    assert drain_capture(hang_guard())
    with closing(sqlite3.connect(database_path(env.home))) as db:
        started, offset = db.execute(
            "SELECT started_wall, start_offset FROM fact_operations WHERE operation_id=?", (operation_id,)).fetchone()
        last = db.execute("SELECT max(offset_ns) FROM fact_records WHERE operation_id=?", (operation_id,)).fetchone()[0]
    return started, started - offset + last


def _reclaim(env):
    with closing(store._connect(database_path(env.home))) as db:
        while content.delete_oldest_chunk(db)[0]:
            pass
        return db.execute("SELECT content_reclaimed_through_ns FROM viewer_meta").fetchone()[0]


def _set_floor(env, value):
    # The floor's writer (delete_oldest_chunk) is pinned in test_soft_cap; this places it exactly.
    with closing(store._connect(database_path(env.home))) as db, db:
        db.execute("UPDATE viewer_meta SET content_reclaimed_through_ns=?", (value,))


def _attempt(env, attempt, *, body=BODY, endpoint="messages", output=True, finish=True):
    recorder = env.session_recorder
    capture = CaptureFacts("POST", endpoint, "application/json", "v2", len(body or b""), "session", 0, "call-" + attempt)
    handle = recorder.begin_final_body(recorder.owner, attempt, BytesBodyRef(body), capture) if body is not None else None
    series = recorder.begin_attempt_output(attempt, capture) if output else None
    operation = recorder.begin_operation(Operation(Kind.ATTEMPT, attempt_ordinal=0))
    operation.link(LinkFact("attempt", attempt))
    operation.version(VersionFact(Dimension.ENDPOINT, endpoint))
    if series is not None:
        series.observe("text", "model output")
        series.finish("success")
    if finish:
        operation.finish(OperationOutcome(Kind.ATTEMPT, Result.SUCCESS))
    if handle is not None:
        settle(env.home, recorder.owner, handle)
    return operation.operation_id


def _dead_process():
    """A real producer identity whose process has exited."""
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    birth = _birth(child.pid)
    child.communicate(timeout=hang_guard())
    assert birth
    return child.pid, birth


def _sweep(env):
    with closing(store._connect(database_path(env.home))) as db:
        sweep = content.Sweep(env.home)
        while not sweep.step(db):
            db.commit()  # the writer's loop ends each step's implicit transaction the same way
        db.commit()


def test_provider_attempt_request_and_output_states(tmp_path):
    with _env(tmp_path) as env:
        stored = _attempt(env, "call_stored-a1-000000000001")
        page = _read(env, stored)
        assert (page["owner_state"], page["operation_kind"], page["join_coverage"]) == ("live", "provider_attempt", "linked")
        assert _states(page)["request"] == ("complete", None, 1)
        state, reason, units = _states(page)["output"]
        assert (state, reason) == ("complete", None) and units >= 1
        assert page["items"] == [] and page["next_cursor"] is None and page["reclaim_may_affect"] is False
        assert all(item["series_id"] == "call_stored-a1-000000000001" for item in page["primary"])

        # Body-only Codex side calls open no output series: no output relation, by design.
        websearch = _attempt(env, "call_search-a1-000000000002", endpoint="websearch", output=False)
        assert set(_states(_read(env, websearch))) == {"request"}
        image = _attempt(env, "call_image-a1-000000000005", endpoint="image_generation", output=False)
        assert set(_states(_read(env, image))) == {"request"}

        # Output refused at the active limit: a receipt-only row, not an absent one.
        with _hold_output_slots(env, "active"):
            refused = _attempt(env, "call_refused-a1-000000000003")
        assert _states(_read(env, refused))["output"] == ("receipt_only", "output_active_limit", 0)

        # The request capture refused on the receiver: incomplete, with its status as the reason.
        invalid = _attempt(env, "call_invalid-a1-000000000004", body=b"\xff not json", output=False)
        state, reason, units = _states(_read(env, invalid))["request"]
        assert (state, units) == ("incomplete", 0) and reason not in (None, "available")

        # Reclaim: the request is reclaimed (terminal available, no content) and the output row is gone.
        floor = _reclaim(env)
        assert floor > 0
        page = _read(env, stored)
        assert _states(page) == {"request": ("reclaimed", None, 0), "output": ("missing", None, 0)}
        assert all(item["reclaim_may_affect"] for item in page["primary"]) and page["reclaim_may_affect"]
        # The receipt-only row survives reclaim.
        assert _states(_read(env, refused))["output"] == ("receipt_only", "output_active_limit", 0)

        with pytest.raises(OperationNotFound):
            _read(env, "9" * 32)


def test_pending_settles_into_missing_and_late_frames_turn_it_present(tmp_path):
    with _env(tmp_path) as env:
        recorder = env.session_recorder
        # A running attempt whose request and output have not arrived: pending, not loss.
        running = _attempt(env, "call_late-a1-000000000001", body=None, output=False, finish=False)
        started, _ = _clock(env, running)
        far = started + 10 * EVIDENCE_SETTLE_NS
        assert _states(_read(env, running, now=far)) == {"request": ("pending", None, 0), "output": ("pending", None, 0)}

        # A tool operation whose activity never arrived (receiver down for the whole call).
        tool = recorder.begin_operation(Operation(Kind.TOOL))
        tool.link(LinkFact("activity", "f" * 32))
        tool.finish(OperationOutcome(Kind.TOOL, Result.SUCCESS))
        _, ended = _clock(env, tool.operation_id)
        assert _states(_read(env, tool.operation_id, now=ended + EVIDENCE_SETTLE_NS - 1)) == {"activity": ("pending", None, 0)}
        assert _states(_read(env, tool.operation_id, now=ended + EVIDENCE_SETTLE_NS)) == {"activity": ("missing", None, 0)}

        # A finished attempt settles at its terminal plus the grace.
        done = _attempt(env, "call_done-a1-000000000002", body=None, output=False)
        _, ended = _clock(env, done)
        assert _states(_read(env, done, now=ended + EVIDENCE_SETTLE_NS - 1))["request"][0] == "pending"
        assert _states(_read(env, done, now=ended + EVIDENCE_SETTLE_NS)) == {
            "request": ("missing", None, 0), "output": ("missing", None, 0)}
        # Late frames commit after the grace: missing becomes present on the next read.
        handle = recorder.begin_final_body(recorder.owner, "call_done-a1-000000000002", BytesBodyRef(BODY),
                                           CaptureFacts("POST", "messages", "application/json", "v2", len(BODY), "session", 0, "c"))
        settle(env.home, recorder.owner, handle)
        output = recorder.begin_attempt_output("call_done-a1-000000000002", CaptureFacts(
            "POST", "messages", "application/json", "v2", 0, "session", 0, "c"))
        output.observe("text", "late")
        output.finish("success")
        late = _states(_read(env, done, now=ended + 10 * EVIDENCE_SETTLE_NS))
        assert late["request"] == ("complete", None, 1) and late["output"][0] == "complete"

        # A missing row that reclaim may have taken is missing, never pending, even while running.
        _set_floor(env, started)
        page = _read(env, running, now=started)
        assert _states(page) == {"request": ("missing", None, 0), "output": ("missing", None, 0)}
        assert page["reclaim_may_affect"]
        # The margin: output ordinal 0 can commit a few ms before the attempt's started_wall.
        _set_floor(env, started - 5_000_000)
        assert _read(env, running, now=started)["reclaim_may_affect"]
        _set_floor(env, started - RECLAIM_FLOOR_MARGIN_NS - 1)
        page = _read(env, running, now=started)
        assert not page["reclaim_may_affect"] and _states(page)["request"][0] == "pending"


def _commit(env, operation_id, anchor, records, uncertain=None):
    owner = env.session_recorder.owner
    with closing(store._connect(database_path(env.home))) as db:
        for ordinal, (offset, payload) in enumerate(records):
            batch = facts.Batch(owner, operation_id, anchor, 0, facts.Record(ordinal, offset, payload))
            assert projection.commit(db, env.home, facts.decode(facts.encode(batch)), 0, admits_raw=lambda: True)[0] is None
        if uncertain is not None:
            batch = facts.Batch(owner, operation_id, anchor, 0, None, uncertain)
            assert projection.commit(db, env.home, facts.decode(facts.encode(batch)), 0, admits_raw=lambda: True)[0] is None


def test_loss_operations_settle_without_a_terminal(tmp_path):
    with _env(tmp_path) as env:
        pid, birth = _dead_process()
        wall = 10**18
        # telemetry_loss early in a running operation: pending until its last record plus the grace.
        lossy = "1" * 32
        _commit(env, lossy, facts.Anchor("d" * 32, pid, birth, wall, 0, predecessor=None),
                [(0, Operation(Kind.TOOL)), (5, LinkFact("activity", "f" * 32))], facts.Uncertain(2, 3, 9))
        last = wall + 9
        assert _states(_read(env, lossy, now=last + EVIDENCE_SETTLE_NS - 1)) == {"activity": ("pending", None, 0)}
        assert _states(_read(env, lossy, now=last + EVIDENCE_SETTLE_NS)) == {"activity": ("missing", None, 0)}
        assert _read(env, lossy, now=last)["primary"][0]["reclaim_may_affect"] is False

        # process_loss: the receiver's own sweep finds the dead producer; missing at once.
        dead = "2" * 32
        _commit(env, dead, facts.Anchor("d" * 32, pid, birth, wall, 0),
                [(0, Operation(Kind.TOOL)), (5, LinkFact("activity", "c" * 32))])
        _sweep(env)
        with closing(sqlite3.connect(database_path(env.home))) as db:
            assert db.execute("SELECT completeness FROM fact_operations WHERE operation_id=?", (dead,)).fetchone()[0] == "process_loss"
        assert _states(_read(env, dead, now=wall)) == {"activity": ("missing", None, 0)}

        # A series of a dead producer: process_lost, found by the content sweep.
        header = {**owner_to_wire(env.session_recorder.owner), "attempt_id": "c" * 32, "terminal": None,
                  "pid": pid, "birth": list(birth), "ordinal": 0, "series": {"kind": "native_tool"}}
        assert _send_output_frame(env, FrameType.OUTPUT_BATCH, header, [
            {"disposition": "open", "record_ordinal": 0, "value": "opened"}]) is None
        assert _states(_read(env, dead, now=wall)) == {"activity": ("open", None, 1)}
        _sweep(env)
        assert _states(_read(env, dead, now=wall)) == {"activity": ("process_lost", "process_lost", 1)}


def test_kind_conflict_is_fixture_built(tmp_path):
    with _env(tmp_path) as env:
        stored = _attempt(env, "call_kind-a1-000000000001")
        assert drain_capture(hang_guard())  # the output row is committed (acked) before it is rewritten
        with closing(store._connect(database_path(env.home))) as db, db:
            changed = db.execute("UPDATE output_attempts SET series_kind='native_tool' WHERE group_id=?",
                                 ("call_kind-a1-000000000001",)).rowcount
        assert changed == 1
        state, _, units = _states(_read(env, stored))["output"]
        assert (state, units) == ("kind_conflict", 0)


@pytest.mark.asyncio
async def test_tool_activity_and_effects_join_by_exact_activity(tmp_path):
    from tests.support.owned import await_or_fail
    from zeta.core.tool_dispatch import execute_owned_tool

    started: list[str] = []
    release = asyncio.Event()
    with _env(tmp_path) as env:
        env.recorder = env.session_recorder  # the tool loop records under the evidence session
        loop = _effect_tool_loop(env, started, release)
        calls = [asyncio.create_task(execute_owned_tool(loop, ToolCall("same-call", "edit", {"file": name}),
                                                        lambda value, call_id: ToolResult(call_id, "done")))
                 for name in ("first.txt", "second.txt")]
        for task in calls:
            await await_or_fail(task, what="duplicate call")
        assert await asyncio.to_thread(drain_capture, hang_guard())
        with closing(sqlite3.connect(database_path(env.home))) as db:
            tools = [row[0] for row in db.execute("SELECT operation_id FROM fact_operations WHERE operation_kind='tool'")]
        seen = set()
        for operation in tools:
            page = await asyncio.to_thread(_read, env, operation)
            [activity] = page["primary"]
            [effect] = page["items"]
            assert (activity["relation"], activity["state"], effect["relation"], effect["state"]) == (
                "activity", "complete", "effect", "complete")
            assert effect["units"] >= 1 and effect["series_id"].startswith("effect_")
            seen.add((activity["series_id"], effect["series_id"]))
        # Two calls with one tool_call_id: two operations, each with only its own activity and effect.
        assert len(tools) == 2 and len(seen) == 2 and len({a for a, _ in seen}) == 2

        # An activity and its effect refused at the active limit are receipt-only, joined by activity id.
        release.set()
        started.clear()
        with _hold_output_slots(env, "active"):
            await execute_owned_tool(loop, ToolCall("refused", "edit", {"file": "f.txt"}),
                                     lambda value, call_id: ToolResult(call_id, "done"))
        assert await asyncio.to_thread(drain_capture, hang_guard())
        with closing(sqlite3.connect(database_path(env.home))) as db:
            [refused] = [row[0] for row in db.execute("SELECT operation_id FROM fact_operations WHERE operation_kind='tool'")
                         if row[0] not in tools]
        page = await asyncio.to_thread(_read, env, refused)
        assert _states(page) == {"activity": ("receipt_only", "output_active_limit", 0)}
        assert [(i["relation"], i["state"], i["reason"]) for i in page["items"]] == [
            ("effect", "receipt_only", "output_active_limit")]


def _acp(env, run, *, refuse_prompt=False):
    recorder = env.session_recorder
    process = recorder.begin_activity(SeriesJoin("acp_process", child_run_id=run), {"command": "agy"})
    process.observe("stdout", "started")
    process.finish("success")
    if refuse_prompt:
        with _hold_output_slots(env, "active"):
            recorder.begin_activity(SeriesJoin("acp_prompt", child_run_id=run), {"prompt": 1}).finish("success")
    else:
        prompt = recorder.begin_activity(SeriesJoin("acp_prompt", child_run_id=run), {"prompt": 1})
        prompt.observe("text", "answer")
        prompt.finish("success")


def _terminal_operation(env, run):
    assert drain_capture(hang_guard())
    with closing(sqlite3.connect(database_path(env.home))) as db:
        rows = db.execute(
            "SELECT o.operation_id FROM fact_operations o JOIN fact_records r USING(operation_id) "
            "WHERE o.operation_kind='child' AND r.record_kind='link' AND json_extract(r.scalar_json,'$.identity')=? "
            "AND o.terminal_kind IS NOT NULL ORDER BY o.operation_sequence DESC", (run,)).fetchall()
    return rows[0][0]


@pytest.mark.asyncio
async def test_child_series_and_reclaim_start(tmp_path):
    with _env(tmp_path) as env:
        recorder = env.session_recorder
        run = f"{SESSION}:1:2"  # a nested run id joins

        async def setup(observation):
            # A tool-spawned child: the ACCEPTED spawn operation starts before the run's content.
            observation.submit(SimpleNamespace(name="agy", harness="agy"), True, "m", 2)
            observation.allocated(run)
            observation.started()
            _acp(env, run, refuse_prompt=True)
            return {"structuredContent": {"status": "running"}}

        with tool_observation_scope(recorder, "a" * 32, "spawn-call"):
            await observe_child_setup(setup)
        child_terminal(recorder, run, "completed", 1)
        terminal = _terminal_operation(env, run)
        page = _read(env, terminal)
        assert (page["operation_kind"], page["primary"], page["reclaim_may_affect"]) == ("child", [], False)
        assert sorted((i["relation"], i["state"], i["reason"], i["child_run_id"]) for i in page["items"]) == [
            ("child_process", "complete", None, run), ("child_prompt", "receipt_only", "output_active_limit", run)]

        # Reclaim takes the process series; read from the later terminal operation, the start is the spawn's.
        _reclaim(env)
        page = _read(env, terminal)
        assert [i["relation"] for i in page["items"]] == ["child_prompt"]  # receipt-only rows survive reclaim
        assert page["reclaim_may_affect"] and page["items"][0]["reclaim_may_affect"]
        with closing(sqlite3.connect(database_path(env.home))) as db:
            spawn_start = db.execute(
                "SELECT min(started_wall) FROM fact_operations o JOIN fact_records d USING(operation_id) "
                "WHERE o.operation_kind='child' AND d.record_kind='decision' AND d.subtype='accepted'").fetchone()[0]
        _set_floor(env, spawn_start - RECLAIM_FLOOR_MARGIN_NS - 1)
        assert not _read(env, terminal)["reclaim_may_affect"]
        # A child operation that starts more than the margin after the spawn: its own start cannot bound the
        # run's content, so a floor between the two starts may still have reclaimed it.
        late, pid = "7" * 32, os.getpid()
        _commit(env, late, facts.Anchor("d" * 32, pid, _birth(pid), spawn_start + 3 * RECLAIM_FLOOR_MARGIN_NS, 0),
                [(0, Operation(Kind.CHILD)), (1, LinkFact("child", run))])
        _set_floor(env, spawn_start + RECLAIM_FLOOR_MARGIN_NS)
        assert _read(env, late)["reclaim_may_affect"]



@pytest.mark.asyncio
async def test_serve_spawned_child_has_no_spawn_start(tmp_path, monkeypatch):
    """serve ``child_run_spawn`` runs ``spawn_child``: no spawn operation, so the reclaim start is unknown."""
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.support.owned import await_or_fail
    from zeta.agent import runner
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import TextContent
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog

    child_backend = FakeBackend([ScriptedTurn([TextContent("child done")])])
    # test-contract: seam give the real child a scripted model; spawn and lifecycle stay real.
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *_a, **_kw: (child_backend, None))
    with _env(tmp_path) as env, ConversationStore(tmp_path / "sessions", cwd=tmp_path) as conversation:
        loop = AgentLoop(FakeBackend([]), conversation, skill_catalog=SkillCatalog.empty())
        loop.capture_recorder = env.session_recorder
        try:
            run = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn")
            await await_or_fail(loop._background_owner.wait(), what="child completes")
        finally:
            await await_or_fail(loop.close(), what="close root")
        # The run's ACP series (an agy child would send them under this run id).
        await asyncio.to_thread(_acp, env, run)
        terminal = await asyncio.to_thread(_terminal_operation, env, run)
        with closing(sqlite3.connect(database_path(env.home))) as db:
            assert not db.execute(
                "SELECT 1 FROM fact_records JOIN fact_operations USING(operation_id) WHERE operation_kind='child' "
                "AND record_kind='decision' AND subtype='accepted'").fetchall()  # no spawn operation exists
        page = await asyncio.to_thread(_read, env, terminal)
        assert len(page["items"]) == 2 and not page["reclaim_may_affect"]  # floor 0: nothing reclaimed
        await asyncio.to_thread(_reclaim, env)
        page = await asyncio.to_thread(_read, env, terminal)
        assert page["items"] == [] and page["reclaim_may_affect"]


def test_indexed_items_page_with_an_owner_bound_cursor(tmp_path):
    with _env(tmp_path) as env:
        run = f"{SESSION}:4"
        for _ in range(3):
            _acp(env, run)
        child_terminal(env.session_recorder, run, "completed", 1)
        terminal = _terminal_operation(env, run)
        first = _read(env, terminal, limit=4)
        second = _read(env, terminal, limit=4, cursor=first["next_cursor"])
        assert len(first["items"]) == 4 and len(second["items"]) == 2 and second["next_cursor"] is None
        keys = [(i["opened_ns"], i["series_id"]) for i in first["items"] + second["items"]]
        assert keys == sorted(keys) and len(set(keys)) == 6
        for bad in ({"cursor": first["next_cursor"], "operation_id": "8" * 32}, {"limit": 0}, {"limit": 101},
                    {"cursor": None}, {"unknown": 1}, {"operation_id": "X" * 32}):
            with pytest.raises(InvalidParams):
                TelemetryEvidenceReader(env.home).operation_evidence(
                    {"session_id": SESSION, "operation_id": terminal, **bad}, lambda _: True)
        decoded = base64.urlsafe_b64decode(first["next_cursor"] + "=" * (-len(first["next_cursor"]) % 4)).decode()
        assert not _DIGEST.search(decoded)

        # A replaced owner: deleted page, and the old cursor no longer belongs to the new owner.
        (env.home / "sessions" / SESSION).rename(env.home / f"gone-{SESSION}")
        assert _read(env, terminal)["owner_state"] == "deleted"
        _make_owner(env.home, SESSION)
        with pytest.raises(InvalidParams):
            _read(env, terminal, cursor=first["next_cursor"])



def _content(env, operation_id, relation, series_id, **params):
    assert drain_capture(hang_guard())
    try:
        chunk = TelemetryEvidenceReader(env.home).content(
            {"session_id": SESSION, "operation_id": operation_id, "relation": relation, "series_id": series_id,
             **params},
            lambda _: True)
    except (EvidenceNotFound, InvalidParams) as refusal:
        # T12 (errors): a refusal carries no content digest or address in its message or its fields either.
        assert not _DIGEST.search(json.dumps([str(refusal), refusal.args, vars(refusal)], default=str)), refusal
        raise
    # T12 (content part): no field but the canonical text is or contains a content digest or address.
    assert not _DIGEST.search(json.dumps({key: value for key, value in chunk.items() if key != "text"})), chunk
    return chunk


def _paged(env, operation_id, relation, series_id, *, unit=0, limit=1024):
    """Every slice of one unit, read to the end; each one fits its limit."""
    texts, offset = [], 0
    while True:
        chunk = _content(env, operation_id, relation, series_id, unit=unit, offset=offset, limit=limit)
        assert (chunk["state"], chunk["representation"], chunk["offset"]) == ("available", "canonical_v2", offset), chunk
        assert len(chunk["text"].encode()) <= limit
        texts.append(chunk["text"])
        if chunk["next_offset"] is None:
            return "".join(texts).encode(), chunk
        assert chunk["next_offset"] > offset
        offset = chunk["next_offset"]


def _stored(env, series_id, unit=0):
    """This session's stored canonical bytes of one series unit, read whole, and its blob key."""
    with closing(sqlite3.connect(database_path(env.home))) as db:
        row = db.execute(
            "SELECT b.hash, b.uncompressed_bytes, b.compressed_bytes FROM output_refs r JOIN content_blobs b "
            "ON b.hash=r.blob_hash WHERE r.source_session_id=? AND r.group_id=? AND r.ordinal=?",
            (SESSION, series_id, unit)).fetchone()
        return content.read_v2_slice(db, *row, 0, row[1]), row[0]


def _request_blob(env, attempt):
    with closing(sqlite3.connect(database_path(env.home))) as db:
        row = db.execute("SELECT b.hash, b.uncompressed_bytes, b.compressed_bytes FROM content_attempts a "
                         "JOIN content_blobs b ON b.hash=a.blob_hash WHERE a.source_session_id=? AND a.attempt_id=?",
                         (SESSION, attempt)).fetchone()
        return content.read_v2_slice(db, *row, 0, row[1])


def test_content_pages_verified_slices_to_the_end(tmp_path):
    """T13: chunks concatenate to the stored canonical bytes (ASCII and multibyte); integrity is a state."""
    with _env(tmp_path) as env:
        recorder = env.session_recorder
        attempt = "call_slices-a1-000000000001"
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "ascii " * 400}]}).encode()
        capture = CaptureFacts("POST", "messages", "application/json", "v2", len(body), "session", 0, "c")
        handle = recorder.begin_final_body(recorder.owner, attempt, BytesBodyRef(body), capture)
        series = recorder.begin_attempt_output(attempt, capture)
        operation = recorder.begin_operation(Operation(Kind.ATTEMPT, attempt_ordinal=0))
        operation.link(LinkFact("attempt", attempt))
        operation.version(VersionFact(Dimension.ENDPOINT, "messages"))
        series.observe("text", "é漢🙂" * 700)  # every cut can fall inside a two-, three-, or four-byte character
        series.digest("text", "a digest record")
        series.finish("success")
        operation.finish(OperationOutcome(Kind.ATTEMPT, Result.SUCCESS))
        settle(env.home, recorder.owner, handle)
        op = operation.operation_id

        text, last = _paged(env, op, "request", attempt)
        assert text == _request_blob(env, attempt) and b"ascii ascii" in text
        assert (last["units"], last["total_bytes"]) == (1, len(text))
        units = _states(_read(env, op))["output"][2]
        texts = []
        for unit in range(units):  # the opening record and each later batch are separate units
            text, last = _paged(env, op, "output", attempt, unit=unit)
            assert text == _stored(env, attempt, unit)[0] and last["units"] == units
            texts.append(text)
        [text] = [text for text in texts if "é漢🙂".encode() in text]
        assert len(text) > 4 * 1024  # several 1 KiB slices
        unit = texts.index(text)
        _, blob_key = _stored(env, attempt, unit)
        # The scan scope is right: the text holds a sha256 by design (a _Digest record); no other field does.
        assert re.search(r"[0-9a-f]{64}", b"".join(texts).decode())
        multibyte = text.index("é".encode())
        with pytest.raises(InvalidParams):  # an offset inside a character
            _content(env, op, "output", attempt, unit=unit, offset=multibyte + 1)
        with pytest.raises(InvalidParams):
            _content(env, op, "output", attempt, unit=unit, offset=len(text) + 1)
        assert _content(env, op, "output", attempt, unit=unit, offset=len(text))["text"] == ""

        # A corrupted part is never served; a deleted part is missing.
        with closing(store._connect(database_path(env.home))) as db, db:
            [(part,)] = db.execute("SELECT content FROM content_v2_payloads WHERE hash=? AND ordinal=0", (blob_key,))
            db.execute("UPDATE content_v2_payloads SET content=? WHERE hash=? AND ordinal=0",
                       (bytes([part[0] ^ 1]) + part[1:], blob_key))
        chunk = _content(env, op, "output", attempt, unit=unit)
        assert (chunk["state"], chunk["text"], chunk["representation"], chunk["next_offset"]) == ("corrupt", None, None, None)
        with closing(store._connect(database_path(env.home))) as db, db:
            db.execute("DELETE FROM content_v2_payloads WHERE hash=?", (blob_key,))
        chunk = _content(env, op, "output", attempt, unit=unit)
        assert (chunk["state"], chunk["text"], chunk["total_bytes"]) == ("missing", None, None)


def test_content_authorization_refuses_every_unlisted_reference(tmp_path, monkeypatch):
    """T11: a reference resolves only through the operation's own listing; every refusal is one error."""
    with _env(tmp_path) as env:
        attempt = "call_auth-a1-000000000001"
        stored = _attempt(env, attempt)
        other_attempt = "call_other-a1-000000000002"
        other = _attempt(env, other_attempt)
        with _hold_output_slots(env, "active"):
            refused = _attempt(env, "call_refused-a1-000000000003")
        kind = _attempt(env, "call_kind-a1-000000000004")
        assert drain_capture(hang_guard())
        with closing(store._connect(database_path(env.home))) as db, db:
            changed = db.execute(
                "UPDATE output_attempts SET series_kind='native_tool' WHERE group_id='call_kind-a1-000000000004'").rowcount
        assert changed == 1
        # Another owner stores a series with the same attempt id and other content.
        _make_owner(env.home, "f" * 32)
        foreign_recorder = ObservationRecorder.capture(env.home, "f" * 32)
        env.session_recorder, ours = foreign_recorder, env.session_recorder
        foreign = _attempt(env, attempt, body=json.dumps({"model": "foreign"}).encode())
        env.session_recorder = ours

        own = _content(env, stored, "request", attempt)
        assert own["state"] == "available" and "hello" in own["text"] and "foreign" not in own["text"]
        assert _content(env, stored, "output", attempt)["text"] == _stored(env, attempt)[0].decode()
        refusals = [
            (stored, "request", other_attempt, {}),  # another operation's series
            (other, "output", attempt, {}),
            (foreign, "request", attempt, {}),  # another owner's operation, same series id
            ("9" * 32, "request", attempt, {}),  # no such operation
            (stored, "activity", attempt, {}),  # a relation the operation does not have
            (stored, "request", attempt, {"unit": 1}),  # unit >= units
            (stored, "output", attempt, {"unit": 7}),
            (refused, "output", "call_refused-a1-000000000003", {}),  # receipt only: no unit
            (kind, "output", "call_kind-a1-000000000004", {}),  # kind_conflict: no content is served
        ]
        for operation, relation, series_id, extra in refusals:
            with pytest.raises(EvidenceNotFound) as caught:
                _content(env, operation, relation, series_id, **extra)
            assert (caught.value.operation_id, caught.value.relation, caught.value.series_id) == (
                operation, relation, series_id)
        for bad in ({"limit": 1023}, {"limit": 262_145}, {"unit": -1}, {"offset": True}, {"unknown": 1},
                    {"series_id": "not an id"}, {"relation": "body"}):
            with pytest.raises(InvalidParams):
                _content(env, stored, **{"relation": "request", "series_id": attempt, **bad})

        # Deleted between the owner read and the end of the read: no text.
        real_slice = content.read_v2_slice

        def delete_mid_read(*args):
            (env.home / "sessions" / SESSION).rename(env.home / f"gone-{SESSION}")
            return real_slice(*args)

        # test-contract: seam delete the session while the slice is being read.
        monkeypatch.setattr(content, "read_v2_slice", delete_mid_read)
        chunk = _content(env, stored, "request", attempt)
        assert (chunk["owner_state"], chunk["state"], chunk["text"], chunk["units"]) == ("deleted", "deleted", None, None)
        monkeypatch.undo()
        # A replaced incarnation: the old operation's series are not the new owner's.
        _make_owner(env.home, SESSION)
        with pytest.raises(EvidenceNotFound):
            _content(env, stored, "request", attempt)


@pytest.mark.asyncio
async def test_tool_content_is_redacted_and_listed_series_are_readable(tmp_path):
    """T14: a secret in tool arguments is omitted in the served text; effect and child units read too."""
    from tests.support.owned import await_or_fail
    from zeta.core.tool_dispatch import execute_owned_tool

    started = ["warm"]  # one call: the registry releases when it sees the second start
    release = asyncio.Event()
    secret = "hunter2-very-secret"
    with _env(tmp_path) as env:
        env.recorder = env.session_recorder
        loop = _effect_tool_loop(env, started, release)
        await await_or_fail(execute_owned_tool(
            loop, ToolCall("call-1", "edit", {"file": "f.txt", "password": secret}),
            lambda value, call_id: ToolResult(call_id, "done")), what="tool call")
        assert await asyncio.to_thread(drain_capture, hang_guard())
        with closing(sqlite3.connect(database_path(env.home))) as db:
            [(tool,)] = db.execute("SELECT operation_id FROM fact_operations WHERE operation_kind='tool'").fetchall()
        page = await asyncio.to_thread(_read, env, tool)
        [activity], [effect] = page["primary"], page["items"]
        text, _ = await asyncio.to_thread(_paged, env, tool, "activity", activity["series_id"])
        assert secret.encode() not in text and b'"[secret omitted]"' in text and b'"f.txt"' in text
        effect_text, _ = await asyncio.to_thread(_paged, env, tool, "effect", effect["series_id"])
        assert effect_text == (await asyncio.to_thread(_stored, env, effect["series_id"]))[0]
        with pytest.raises(EvidenceNotFound):  # an effect is not the activity relation
            await asyncio.to_thread(_content, env, tool, "activity", effect["series_id"])

        run = f"{SESSION}:3"
        await asyncio.to_thread(_acp, env, run)
        child_terminal(env.session_recorder, run, "completed", 1)
        terminal = await asyncio.to_thread(_terminal_operation, env, run)
        for item in (await asyncio.to_thread(_read, env, terminal))["items"]:
            text, _ = await asyncio.to_thread(_paged, env, terminal, item["relation"], item["series_id"])
            assert text == (await asyncio.to_thread(_stored, env, item["series_id"]))[0]
            other = "child_prompt" if item["relation"] == "child_process" else "child_process"
            with pytest.raises(EvidenceNotFound):  # the same series under the other child relation
                await asyncio.to_thread(_content, env, terminal, other, item["series_id"])
