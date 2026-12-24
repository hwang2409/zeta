from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.test_session_tree_budget import _CHILD, _OTHER, _OWNER, _ROOT, _root
from zeta.core.checkpoints.mutation import ConversationDedupeConflict
from zeta.core.session import SessionManager
from zeta.core.session_tree_budget import (
    BudgetRefusal,
    SessionTreeBudget,
)
from zeta.core.session_tree_budget import ledger as budget_ledger
from zeta.core.session_tree_budget.ledger import (
    BudgetConflict,
    BudgetCounters,
    BudgetError,
    BudgetLimits,
    BudgetSource,
    BudgetWindowPolicy,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.runtime.loop.session_startup import SessionStartupMixin
from zeta.storage_format import advance

_DAY_1 = "2026-12-17"
_DAY_2 = "2026-12-18"
_DAY_3 = "2026-12-19"
_BEFORE = datetime(2026, 12, 17, 23, 59, 59, 999999, UTC)
_MIDNIGHT = datetime(2026, 12, 18, tzinfo=UTC)
_DAY = timedelta(days=1)
_LIMITS = BudgetLimits(100, 100, 100)
_POLICY = BudgetWindowPolicy((70, 90))


@dataclass
class Clock:
    now: datetime = _BEFORE

    def utc_now(self) -> datetime:
        return self.now


def _canonical(data):
    return (json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n").encode()


@pytest.fixture
def windowed(tmp_path):
    sidecar = _root(tmp_path, epoch=17) / "session_tree_budget.json"
    clock = Clock()
    owner = SessionTreeBudget(tmp_path, _ROOT.session_id, _OWNER, clock=clock)
    owner._initialize(_LIMITS, window_policy=_POLICY)
    return owner, clock, sidecar


@pytest.mark.parametrize(("offset", "windows", "current", "turns", "renewals"), [
    pytest.param(-1, {_DAY_1}, _DAY_1, 1, 0, id="one-microsecond-before"),
    pytest.param(0, {_DAY_2}, _DAY_2, 0, 1, id="exact-midnight"),
    pytest.param(1, {_DAY_2}, _DAY_2, 0, 1, id="one-microsecond-after"),
])
@pytest.mark.platform
@pytest.mark.asyncio
async def test_turn_and_attempt_use_their_own_admission_window(windowed, offset, windows, current, turns, renewals):
    owner, clock, sidecar = windowed
    turn = await owner.admit_turn(_ROOT)
    clock.now = _MIDNIGHT + timedelta(microseconds=offset)
    attempt = await turn.admit_attempt()
    raw = json.loads(sidecar.read_bytes())
    assert raw["windows"].keys() == windows
    assert raw["in_flight_attempts"][0]["window_id"] == current
    assert attempt.update.snapshot.used == BudgetCounters(1, 0, turns)
    assert (await owner.snapshot()).ends_at == (
        f"{(_MIDNIGHT + timedelta(microseconds=offset) + _DAY).date()}T00:00:00Z"
    )
    assert len(await owner._pending_window_events()) == renewals
    assert (await attempt.settle(None)).snapshot.in_flight == 0


@pytest.mark.platform
@pytest.mark.asyncio
async def test_root_and_child_race_to_renew_under_the_same_flock(windowed, tmp_path):
    owner, clock, sidecar = windowed
    other = SessionTreeBudget(tmp_path, _ROOT.session_id, _OWNER, clock=clock)
    root_turn = await owner.admit_turn(_ROOT)
    child_turn = await other.admit_turn(_CHILD)
    clock.now = _MIDNIGHT
    attempts = await await_or_fail(asyncio.gather(root_turn.admit_attempt(), child_turn.admit_attempt()),
                                  what="first root and child admissions")
    raw = json.loads(sidecar.read_bytes())
    assert [m["window_id"] for m in raw["in_flight_attempts"]] == [_DAY_2, _DAY_2]
    assert (await owner.snapshot()).used == BudgetCounters(2, 0, 0)
    assert [event["transition"] for event in raw["outbox"]] == ["renewal"]
    assert raw["outbox"][0]["session_tree_budget_window"]["used"] == {
        "requests": 0, "provider_turns": 0, "tokens": 0,
    }
    for attempt in attempts:
        await attempt.settle(None)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_old_buckets_wait_for_last_marker_and_outbox_reference(windowed, tmp_path):
    owner, clock, sidecar = windowed
    stale = SessionTreeBudget(tmp_path, _ROOT.session_id, _OTHER, clock=clock)
    first = await (await owner.admit_turn(_ROOT)).admit_attempt()
    clock.now = _MIDNIGHT
    await (await stale.admit_turn(_CHILD)).admit_attempt()
    second = await (await owner.admit_turn(BudgetSource("other-child", "memory"))).admit_attempt()
    clock.now += _DAY
    assert (await owner.snapshot()).window_id == _DAY_3
    assert json.loads(sidecar.read_bytes())["windows"].keys() == {_DAY_1, _DAY_2, _DAY_3}

    # Settle and retry a late observation after two rollovers. It never changes current status.
    for _ in range(2):
        update = await first.settle({"input_tokens": 90, "output_tokens": 10})
        assert update.snapshot.used == BudgetCounters(0, 0, 0)
    pending = await owner._pending_window_events()
    old_events = [e for e in pending if e["window_id"] == _DAY_1]
    assert [e["transition"] for e in old_events] == ["warning", "warning", "exhausted"]
    for event in old_events:
        snap = event["session_tree_budget_window"]
        assert (snap["used"]["tokens"], snap["in_flight"], snap["window_id"]) == (100, 0, _DAY_1)
    assert len({e["event_id"] for e in pending}) == 5
    # Reopen without configuration; the committed list is recoverable before any delivery.
    reopened = SessionTreeBudget(tmp_path, _ROOT.session_id, _OWNER, clock=clock)
    assert await reopened._pending_window_events() == pending
    for event in old_events[:-1]:
        await reopened._ack_window_event(event["event_id"])
    assert json.loads(sidecar.read_bytes())["windows"].keys() == {_DAY_1, _DAY_2, _DAY_3}
    for event in (old_events[-1], pending[0], pending[0]):
        await reopened._ack_window_event(event["event_id"])
    await reopened.retire_stale(frozenset({_OTHER}))
    assert json.loads(sidecar.read_bytes())["windows"].keys() == {_DAY_2, _DAY_3}
    await second.settle(None)
    assert json.loads(sidecar.read_bytes())["windows"].keys() == {_DAY_3}


@pytest.mark.parametrize("jump", [1, 4], ids=["one-day", "skipped-days"])
@pytest.mark.platform
@pytest.mark.asyncio
async def test_forward_skip_and_backward_clock_keep_window_identity(windowed, jump):
    owner, clock, sidecar = windowed
    clock.now = _BEFORE + jump * _DAY
    future = await owner.snapshot()
    assert future.window_id == clock.now.date().isoformat()
    (renewal,) = await owner._pending_window_events()
    assert renewal["previous_window_id"] == _DAY_1
    assert renewal["skipped_windows"] == jump - 1
    assert json.loads(sidecar.read_bytes())["windows"].keys() == {future.window_id}
    clock.now = _BEFORE
    attempt = await (await owner.admit_turn(_ROOT)).admit_attempt()
    assert attempt.update.snapshot.window_id == future.window_id
    clock.now += jump * _DAY
    assert (await attempt.settle(None)).snapshot.used == BudgetCounters(1, 0, 1)
    assert await owner._pending_window_events() == (renewal,)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_warning_equality_and_exhausted_window_renewal(windowed):
    owner, clock, _ = windowed
    turn = await owner.admit_turn(_ROOT)
    for tokens, total, next_warning in ((70, 70, 90), (20, 90, None), (10, 100, None)):
        attempt = await turn.admit_attempt()
        update = await attempt.settle({"input_tokens": tokens, "output_tokens": 0})
        assert update.snapshot.used.tokens == total
        assert update.snapshot.next_warning_percent == next_warning
    with pytest.raises(BudgetRefusal, match="exhausted"):
        await turn.admit_attempt()
    clock.now = _MIDNIGHT
    assert (await turn.admit_attempt()).update.snapshot.used == BudgetCounters(1, 0, 0)
    events = await owner._pending_window_events()
    assert [(e["transition"], e.get("threshold_percent"), e["session_tree_budget_window"]["used"]["tokens"])
            for e in events] == [("warning", 70, 70), ("warning", 90, 90), ("exhausted", None, 100), ("renewal", None, 0)]


@pytest.mark.parametrize("stop", ["before-replace", "cap"], ids=["publication-failure", "write-cap"])
@pytest.mark.platform
@pytest.mark.asyncio
async def test_failed_rollover_and_charge_leave_no_partial_commit(windowed, monkeypatch, stop):
    owner, clock, sidecar = windowed
    turn = await owner.admit_turn(_ROOT)
    before = sidecar.read_bytes()
    clock.now = _MIDNIGHT
    real_replace = os.replace

    def fail_replace(src, dst, **kwargs):
        if dst == sidecar.name:
            raise OSError("stop before replacing the ledger")
        return real_replace(src, dst, **kwargs)

    with monkeypatch.context() as patch:
        if stop == "cap":
            # test-contract: durability force the write cap while the last good ledger still fits
            patch.setattr(budget_ledger, "_MAX_BYTES", len(before))
        else:
            patch.setattr(os, "replace", fail_replace)
        with pytest.raises(BudgetError, match="size limit" if stop == "cap" else "storage unavailable"):
            await turn.admit_attempt()
    assert sidecar.read_bytes() == before
    attempt = await turn.admit_attempt()
    assert attempt.update.snapshot.used.requests == 1
    assert len(await owner._pending_window_events()) == 1


@pytest.mark.parametrize("bad", [
    "future-version", "bool-version", "future-bucket", "bad-day", "unreferenced-bucket",
    "marker-window", "marker-duplicate", "event-window", "event-duplicate", "event-id",
    "bad-skip", "bad-snapshot", "bad-policy", "forbidden-content", "duplicate-key",
    "noncanonical", "truncated", "oversized",
])
@pytest.mark.platform
@pytest.mark.asyncio
async def test_v2_parse_is_closed_canonical_and_bounded(windowed, bad):
    owner, clock, sidecar = windowed
    turn = await owner.admit_turn(_ROOT)
    clock.now = _MIDNIGHT
    await turn.admit_attempt()
    valid = sidecar.read_bytes()
    data = json.loads(valid)
    assert valid == _canonical(data)
    event, = data["outbox"]
    marker, = data["in_flight_attempts"]
    # The persisted shape is metadata only, including the nested event snapshot.
    assert not any(key in valid for key in (b'"prompt"', b'"provider"', b'"account"', b'"response"', b'"tool"'))
    match bad:
        case "future-version" | "bool-version":
            data["version"] = 3 if bad == "future-version" else True
        case "future-bucket" | "unreferenced-bucket":
            data["windows"][_DAY_3 if bad == "future-bucket" else _DAY_1] = data["windows"][_DAY_2]
        case "bad-day":
            data["current_window_id"] = "2026-02-30"
        case "marker-window":
            marker["window_id"] = _DAY_1
        case "marker-duplicate":
            data["in_flight_attempts"].append(marker)
        case "event-window":
            event["window_id"] = _DAY_1
        case "event-duplicate":
            data["outbox"].append(event)
        case "event-id":
            event["event_id"] = "a" * 64
        case "bad-skip":
            event["skipped_windows"] = True
        case "bad-snapshot":
            event["session_tree_budget_window"]["in_flight"] = False
        case "bad-policy":
            data["config"]["policy"]["warning_percents"] = [90, 70]
        case "forbidden-content":
            event["session_tree_budget_window"]["provider"] = "not persisted"
    corrupt = {
        "duplicate-key": valid.replace(b'"version":2', b'"version":2,"version":2'),
        "noncanonical": b" " + valid,
        "truncated": valid[:-15],
        "oversized": b" " * (1024 * 1024 + 1),
    }.get(bad, _canonical(data))
    sidecar.write_bytes(corrupt)
    with pytest.raises(BudgetError):
        await owner.snapshot()
    with pytest.raises(BudgetError):
        await owner.admit_turn(_CHILD)
    assert sidecar.read_bytes() == corrupt


@pytest.mark.parametrize("value", [[], [70, 70], [0], [100], [True], [70.0], list(range(1, 10)), (70,)])
def test_window_policy_is_a_closed_sorted_integer_array(value):
    with pytest.raises(BudgetError):
        BudgetWindowPolicy.from_mapping({"kind": "utc_day", "warning_percents": value})


@pytest.mark.parametrize("tz", [None, timezone(timedelta(hours=1))], ids=["naive", "non-utc"])
@pytest.mark.platform
@pytest.mark.asyncio
async def test_invalid_clock_cannot_mutate_ledger(windowed, tz):
    owner, clock, sidecar = windowed
    before = sidecar.read_bytes()
    clock.now = _MIDNIGHT.replace(tzinfo=tz)
    with pytest.raises(BudgetError, match="aware UTC"):
        await owner.admit_turn(_ROOT)
    assert sidecar.read_bytes() == before


@pytest.mark.platform
@pytest.mark.asyncio
async def test_window_configuration_is_immutable_and_internal(windowed):
    owner, _, sidecar = windowed
    original = sidecar.read_bytes()
    assert await asyncio.to_thread(owner._initialize, _LIMITS, window_policy=_POLICY) == await owner.snapshot()
    with pytest.raises(BudgetConflict):
        await owner.create(_LIMITS)
    with pytest.raises(BudgetConflict):
        await asyncio.to_thread(owner._initialize, _LIMITS, window_policy=BudgetWindowPolicy((80,)))
    assert sidecar.read_bytes() == original


@pytest.mark.parametrize("stop,rows_at_stop,live_at_stop,live_after", [
    pytest.param("before-append", 0, 0, 1, id="ledger-committed-append-absent"),
    pytest.param("before-install", 1, 0, 0, id="append-committed-install-not-returned"),
    pytest.param("hard-crash", 1, 0, 0, id="process-dies-after-durable-append"),
    pytest.param("before-live", 1, 0, 0, id="installed-live-not-called"),
    pytest.param("before-ack", 1, 1, 1, id="live-called-ack-not-committed"),
    pytest.param("two-drainers", 1, 0, 1, id="duplicate-acks-before-winner-publishes"),
    pytest.param("conflict", 1, 0, 0, id="different-content-never-acked"),
])
@pytest.mark.platform
@pytest.mark.asyncio
async def test_committed_window_row_and_live_eligibility(tmp_path, monkeypatch, stop, rows_at_stop, live_at_stop, live_after):
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    root = opened.metadata.session_id
    store = opened.store
    clock = Clock()
    live = []
    owner = SessionTreeBudget(tmp_path, root, store.execution_lease.epoch, clock=clock)
    loop = SessionStartupMixin()
    loop.store = store
    loop.context_assembler = SimpleNamespace(request_admission=SimpleNamespace(tree_budget=owner))
    loop._publish_background_event = live.append
    arrived = asyncio.Event()
    release = asyncio.Event()
    task = None

    async def pause():
        arrived.set()
        await await_or_fail(release.wait(), what="release the stopped window drainer")

    real_append = ConversationStore.append_budget_window_event_async
    real_ack = SessionTreeBudget._ack_window_event

    async def append(store, data):
        if stop == "before-append":
            await pause()
        delta = await real_append(store, data)
        if stop == "before-live" or (stop == "two-drainers" and not delta.duplicate):
            await pause()
        return delta

    async def ack(self, event_id):
        if stop == "before-ack":
            await pause()
        await real_ack(self, event_id)

    try:
        await owner.create(_LIMITS, window_policy=_POLICY)
        clock.now = _MIDNIGHT
        pending = await owner._pending_window_events()
        (event,) = pending
        if stop == "conflict":
            # Same deterministic transition, different exact observed state.
            snapshot = {**event["session_tree_budget_window"], "updated_at": "2026-12-18T00:00:01.000000Z"}
            await real_append(store, {**event, "session_tree_budget_window": snapshot})
            with pytest.raises(ConversationDedupeConflict):
                await loop._drain_budget_window_events(pending)
            # test-contract: durability a conflicting row leaves its outbox receipt pending.
            assert await owner._pending_window_events() == pending
            assert live == []
            return
        if stop == "hard-crash":
            await asyncio.to_thread(store.close)
            # The worker exits after the conversation write, before it can
            # install, publish or acknowledge. Reopen from disk below.
            crash_code = r'''
import asyncio, json, os, sys
from zeta.core.session import SessionManager
manager = SessionManager(sys.argv[1])
opened = manager.open(sys.argv[2])
async def stop():
    os._exit(73)
opened.store._before_committed_install = stop
asyncio.run(opened.store.append_budget_window_event_async(json.loads(sys.argv[3])))
'''
            result = await asyncio.to_thread(
                subprocess.run, [sys.executable, "-c", crash_code, str(tmp_path), root, json.dumps(event)],
                capture_output=True, check=False, timeout=hang_guard(20),
            )
            assert result.returncode == 73, result.stderr
            assert (store.session_dir / "conversation.jsonl").read_bytes().count(
                b'"type":"session_tree_budget_window_event"'
            ) == rows_at_stop
        else:
            with monkeypatch.context() as patch:
                patch.setattr(ConversationStore, "append_budget_window_event_async", append)
                # test-contract: durability stop after live publication but before acknowledging.
                patch.setattr(SessionTreeBudget, "_ack_window_event", ack)
                if stop == "before-install":
                    # test-contract: durability stop after the log commit but before resident install.
                    patch.setattr(store, "_before_committed_install", pause)
                task = asyncio.create_task(loop._drain_budget_window_events(pending))
                await await_or_fail(arrived.wait(), what=f"window drainer stopped at {stop}")
                raw_log = (store.session_dir / "conversation.jsonl").read_bytes() if rows_at_stop else b""
                assert raw_log.count(b'"type":"session_tree_budget_window_event"') == rows_at_stop
                assert len(live) == live_at_stop
                if stop == "two-drainers":
                    await loop._drain_budget_window_events(pending)
                    # test-contract: durability duplicate acknowledgement wins before live publication.
                    assert not await owner._pending_window_events()
                    assert live == []
                    release.set()
                    await await_or_fail(task, what="winner publishes after duplicate acknowledges")
                else:
                    task.cancel()
                    release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await await_or_fail(task, what="cancel window drainer without retrying live")
                    # test-contract: durability cancellation cannot silently acknowledge an event.
                    assert await owner._pending_window_events() == pending
        await asyncio.to_thread(store.close)
        reopened = await asyncio.to_thread(manager.open, root)
        loop.store = reopened.store
        owner = SessionTreeBudget(tmp_path, root, reopened.store.execution_lease.epoch, clock=clock)
        loop.context_assembler.request_admission.tree_budget = owner
        await loop._drain_budget_window_events(await owner._pending_window_events())
        assert len(live) == live_after
        rows = [reopened.store.entry(ref) for ref in reopened.store.resident_refs()
                if ref.type == budget_ledger.WINDOW_EVENT_ROW]
        assert len(rows) == 1 and rows[0].data == event
        # test-contract: durability both new and duplicate appends clear the matching receipt.
        assert not await owner._pending_window_events()
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), hang_guard())
        await asyncio.to_thread(loop.store.close)


async def _window_drain_with_resident_races(tmp_path, races: int):
    """A window drainer whose first `races` commits lose to a resident sync append."""
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    store = opened.store
    clock = Clock()
    owner = SessionTreeBudget(tmp_path, opened.metadata.session_id, store.execution_lease.epoch, clock=clock)
    loop = SessionStartupMixin()
    loop.store = store
    loop.context_assembler = SimpleNamespace(request_admission=SimpleNamespace(tree_budget=owner))
    loop.live = []
    loop._publish_background_event = loop.live.append
    loop._closed = False
    loop._create_task = asyncio.create_task
    loop.clock = clock
    main = asyncio.get_running_loop()
    loop.raced = 0
    loop.races = races

    def resident_append(done: threading.Event) -> None:
        try:
            # The loop thread persists a failed turn outside the async write lock.
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent("failed turn")]))
            loop.raced += 1
        finally:
            done.set()

    def race() -> None:
        # Worker thread: the durable writer already compared its cursor.
        if loop.raced < loop.races:
            done = threading.Event()
            main.call_soon_threadsafe(resident_append, done)
            assert done.wait(hang_guard())

    # test-contract: seam a resident sync append lands inside the window event commit window.
    store._after_committed_mutation_started = race
    await owner.create(_LIMITS, window_policy=_POLICY)
    clock.now = _MIDNIGHT
    return store, owner, loop


def _window_rows(store):
    return [store.entry(ref).data for ref in store.resident_refs() if ref.type == budget_ledger.WINDOW_EVENT_ROW]


@pytest.mark.platform
@pytest.mark.asyncio
async def test_window_event_append_retries_a_resident_append_in_its_commit_window(tmp_path, caplog):
    store, owner, loop = await _window_drain_with_resident_races(tmp_path, races=1)
    try:
        pending = await owner._pending_window_events()
        (event,) = pending
        with caplog.at_level(logging.WARNING):
            await await_or_fail(loop._drain_budget_window_events(pending), what="drain window outbox")
        assert loop.raced == 1
        # test-contract: durability a generation conflict from a resident append retries, not defers.
        assert _window_rows(store) == [event], caplog.text
        assert [entry.data for entry in loop.live] == [event]
        assert not await owner._pending_window_events()
        assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_failed_window_drain_schedules_its_own_redrain(tmp_path, caplog):
    store, owner, loop = await _window_drain_with_resident_races(tmp_path, races=3)
    waiting = asyncio.Event()
    go = asyncio.Event()
    delays = []

    async def wait(delay):
        delays.append(delay)
        waiting.set()
        await await_or_fail(go.wait(), what="release the scheduled window redrain")

    # test-contract: seam drive the redrain backoff without wall-clock sleeps.
    loop._budget_window_redrain_wait = wait
    try:
        pending = await owner._pending_window_events()
        (event,) = pending
        with caplog.at_level(logging.WARNING):
            await await_or_fail(loop._drain_budget_window_events(pending), what="drain window outbox")
        assert "could not append session tree budget window event" in caplog.text
        assert _window_rows(store) == [] and loop.live == []
        # test-contract: durability a failed drain re-drains the outbox without another budget update.
        await await_or_fail(waiting.wait(), what="scheduled window redrain")
        assert await owner._pending_window_events() == pending
        go.set()
        await await_or_fail(loop._budget_window_redrain, what="scheduled window redrain delivers")
        assert delays == [1.0] and loop.raced == 3
        assert _window_rows(store) == [event]
        assert [entry.data for entry in loop.live] == [event]
        assert not await owner._pending_window_events()
    finally:
        go.set()
        redrain = getattr(loop, "_budget_window_redrain", None)
        if redrain is not None and not redrain.done():
            redrain.cancel()
            await asyncio.wait_for(asyncio.gather(redrain, return_exceptions=True), hang_guard())
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_redrain_delivers_event_whose_drain_failed_during_older_pass(tmp_path):
    store, owner, loop = await _window_drain_with_resident_races(tmp_path, races=3)
    delivering_first = asyncio.Event()
    release_first = asyncio.Event()
    delays = []
    real_ack = owner._ack_window_event

    async def wait(delay):
        delays.append(delay)

    # test-contract: seam drive the redrain backoff without wall-clock sleeps.
    loop._budget_window_redrain_wait = wait
    try:
        pending = await owner._pending_window_events()
        (first,) = pending

        async def ack(event_id):
            if event_id == first["event_id"]:
                delivering_first.set()
                await await_or_fail(release_first.wait(), what="release first redrain pass")
            await real_ack(event_id)

        # test-contract: seam pause the redrain while it is delivering the older snapshot.
        owner._ack_window_event = ack
        await await_or_fail(loop._drain_budget_window_events(pending), what="drain first window event")
        await await_or_fail(delivering_first.wait(), what="redrain delivering older snapshot")
        redrain = loop._budget_window_redrain
        assert redrain is not None and not redrain.done()

        loop.clock.now = _MIDNIGHT + _DAY
        pending_after = await owner._pending_window_events()
        first_again, second = pending_after
        assert first_again == first
        loop.races = 6
        await await_or_fail(loop._drain_budget_window_events((second,)), what="drain second window event")
        assert loop._budget_window_redrain is redrain and not redrain.done()

        release_first.set()
        # test-contract: durability a failed drain during an active redrain still delivers without another budget update.
        await await_or_fail(redrain, what="same redrain delivers new event")
        assert loop._budget_window_redrain is redrain
        assert _window_rows(store) == [first, second]
        assert [entry.data for entry in loop.live] == [first, second]
        assert not await owner._pending_window_events()
        assert delays == [1.0, 2.0] and loop.raced == 6
    finally:
        release_first.set()
        redrain = getattr(loop, "_budget_window_redrain", None)
        if redrain is not None and not redrain.done():
            redrain.cancel()
            await asyncio.wait_for(asyncio.gather(redrain, return_exceptions=True), hang_guard())
        await asyncio.to_thread(store.close)
