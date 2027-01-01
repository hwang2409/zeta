from __future__ import annotations

import asyncio
import json
import random
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.notification_fixtures import notification_payloads
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_contract import check_schema
from tests.test_notification_context_delivery import _notice, _stage
from tests.test_notification_context_registry import (
    FEATURE,
    METHOD,
    TASK,
    _new_store,
    _params,
    _register,
    _rows,
    _task_catalog,
)
from zeta.core import history_status
from zeta.core.store import ConversationStore
from zeta.core.store._history_index import HistoryIndex
from zeta.core.store._history_rebuild import join_history_index
from zeta.core.store._rows import ResidentRows
from zeta.core.store._step_delivery import NotificationInput
from zeta.core.store.notification_context import (
    NotificationContextRegistry,
    RegistrationRefusal,
    _RegisterCommand,
    _Registration,
    claimed_event,
)
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.server.handlers.history import history
from zeta.server.protocol import ErrorDescriptor, ProtocolError
from zeta.storage_format import StorageFormatError, advance, open_writer
from zeta.tui.checkpoints import HistoryEntryRenderer
from zeta.tui.transcript.root_history_source import RootTUIHistorySource

EXTENSION = "notification_context_terminal_association_v1"
EVENT = "notification_context_associated"
UNAVAILABLE = {"code": -32005, "message": "state unavailable", "data": {"code": "state_unavailable", "retryable": True}}
pytestmark = [pytest.mark.platform, pytest.mark.asyncio]


def _read(store, **params):
    return history(SimpleNamespace(opened=SimpleNamespace(store=store)), params,
                   notification_context=True, terminal_association=True, backward_enabled=True)


def _associations(result):
    return [row for row in result["messages"] if row.get("event") == EVENT]


@pytest.mark.parametrize("work_kind", ["background_task", "child_run"])
@pytest.mark.parametrize("first_delivery", ["stage", "ack"])
@pytest.mark.parametrize("register_first", [True, False])
async def test_physical_owner_survives_sibling_deliveries(tmp_path, work_kind, first_delivery, register_first):
    store = await _new_store(tmp_path, epoch=17)
    try:
        _task_catalog(store, [TASK])
        if work_kind == "child_run":
            await store.append_child_run_started_async("root:1", None, None, "worker", "2026-12-15T00:00:00Z")
        work = {"kind": work_kind, "id": TASK if work_kind == "background_task" else "root:1"}

        async def notice():
            if work_kind == "background_task":
                return await _notice(store)
            row, appended = await store.append_agent_notification_if_absent_async(notification_payloads()["agent_completion"])
            assert appended
            return row

        anchor = await store.append_message_async(Message(
            MessageRole.USER, [TextContent("fork here")], metadata={"zeta.origin": "user"},
        ))
        if register_first:
            receipt = await _register(store, work=work, terminal_association=True)
            assert receipt["status"] == "registered"
        source = await notice()
        if first_delivery == "stage":
            staged = await _stage(store)
            assert (claimed_event(staged.notification_message) is not None) is register_first
        else:
            await store.acknowledge_staged_delivery(None, (source.id,))
        if not register_first:
            receipt = await _register(store, work=work, terminal_association=True)
            assert receipt["source"] == {"notification_id": source.id}
        original_tip = store.branch_refs()[-1].id
        (owner,) = _associations(await asyncio.to_thread(_read, store))
        assert owner["data"]["items"][0]["source"] == {"notification_id": source.id}
        assert owner["id"] == f"{original_tip}:{EVENT}"
        await store.append_message_fork_async(anchor.id)
        sibling = await notice()
        assert sibling.id != source.id
        sibling_stage = await _stage(store)
        assert claimed_event(sibling_stage.notification_message) is None
        await store.acknowledge_staged_delivery(None, (sibling.id,))
        assert not _associations(await asyncio.to_thread(_read, store, before=None))
        assert await _register(store, work=work, terminal_association=True) == {**receipt, "duplicate": True}
        assert await _register(store, work=work, correlation_key="different", terminal_association=True) == RegistrationRefusal("conflict")
        await store.switch_to_branch_async(original_tip)
        assert _associations(await asyncio.to_thread(_read, store, before=None)) == [owner]
        assert len(_rows(store)) == 1
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("route", ["ack", "ordinary-append", "legacy-sidecar"])
async def test_off_loop_append_rebuilds_after_transcript_replacement(tmp_path, route):
    home = tmp_path / "live"
    store = await _new_store(home, epoch=17)
    try:
        source = await _notice(store)
        prefix = store.path.read_bytes()
        replacement = await _new_store(tmp_path / "replacement", epoch=17)
        try:
            replacement.path.write_bytes(prefix)
            _task_catalog(replacement, [TASK])
            receipt = await _register(replacement, terminal_association=True)
            assert receipt["status"] == "registered"
            replacement_log = replacement.path.read_bytes()
        finally:
            await asyncio.to_thread(replacement.close)

        await store.append_message_async(Message(
            MessageRole.USER, [TextContent("unrelated")], metadata={"zeta.origin": "user"},
        ))
        assert replacement_log.count(b"\n") == store.path.read_bytes().count(b"\n")
        assert not _associations(await asyncio.to_thread(_read, store, before=None))
        index_path = store.session_dir / "history-index.sqlite3"
        with closing(sqlite3.connect(index_path)) as db:
            assert db.execute("SELECT 1 FROM entries WHERE type = 'notification_context_registered'").fetchone() is None
            old_facts = json.loads(db.execute("SELECT value FROM meta WHERE key = 'facts'").fetchone()[0])
        assert old_facts["prefix_digest"] == store._history_index_facts()["prefix_digest"]

        swapped = store.path.with_suffix(".replacement")
        swapped.write_bytes(replacement_log)
        swapped.replace(store.path)
        if route == "ordinary-append":
            await store.append_message_async(Message(
                MessageRole.USER, [TextContent("after replacement")], metadata={"zeta.origin": "user"},
            ))
            # Inspect before a history read can repair a stale direct apply.
            rows = map(json.loads, store.path.read_bytes().splitlines()[1:])
            expected = [(row["seq"], row["id"], row["type"]) for row in rows]
            with closing(sqlite3.connect(index_path)) as db:
                assert db.execute("SELECT seq, id, type FROM entries ORDER BY seq").fetchall() == expected
            return
        if route == "legacy-sidecar":
            # Simulate an old writer stamping the replacement's facts over the
            # previous index rows. Reopen as an upgrade would.
            await asyncio.to_thread(store._sync_log_without_waiting)
            replacement_facts = store._history_index_facts()
            assert replacement_facts["prefix_digest"] != old_facts["prefix_digest"]
            session_id = store.session_id
            await asyncio.to_thread(store.close)
            with closing(sqlite3.connect(index_path)) as db, db:
                db.execute("UPDATE meta SET value = ? WHERE key = 'facts'", (
                    json.dumps({**old_facts, **replacement_facts, "schema_version": 15}),
                ))

            def reopen():
                with open_writer(home) as lease:
                    return ConversationStore(home / "sessions", session_id=session_id, _storage_lease=lease)

            store = await asyncio.to_thread(reopen)
        await asyncio.to_thread(store._acknowledge_staged_delivery, None, (source.id,))
        ack = store.branch_refs()[-1]
        assert ack.type == "notification_ack"
        owners = _associations(await asyncio.to_thread(_read, store, before=None))
        assert [owner["id"] for owner in owners] == [f"{ack.id}:{EVENT}"]
        assert owners[0]["data"]["items"][0]["source"] == {"notification_id": source.id}
        with closing(sqlite3.connect(index_path)) as db:
            assert db.execute("SELECT seq FROM entries WHERE type = 'notification_context_registered'").fetchone() == (ack.seq - 1,)
            facts = json.loads(db.execute("SELECT value FROM meta WHERE key = 'facts'").fetchone()[0])
        assert all(facts[key] == value for key, value in store._history_index_facts().items())
    finally:
        await asyncio.to_thread(store.close)


def _indexed_projection(store):
    with closing(sqlite3.connect(store.session_dir / "history-index.sqlite3")) as db:
        return (
            db.execute("SELECT * FROM entries ORDER BY seq").fetchall(),
            db.execute("SELECT * FROM association_owners ORDER BY owner_row_id").fetchall(),
        )


def _open_existing(home, session_id):
    with open_writer(home) as lease:
        return ConversationStore(home / "sessions", session_id=session_id, _storage_lease=lease)


@pytest.mark.parametrize("damage", ["missing-predecessor", "tip-id", "inactive-card"])
async def test_ack_rebuilds_sidecar_with_matching_facts_but_wrong_rows(tmp_path, damage):
    store = await _new_store(tmp_path, epoch=17)
    try:
        card = await _notice(store)
        predecessor = await store.append_message_async(Message(
            MessageRole.USER, [TextContent("earlier")], metadata={"zeta.origin": "user"},
        ))
        tip = await store.append_message_async(Message(
            MessageRole.USER, [TextContent("tip")], metadata={"zeta.origin": "user"},
        ))
        assert store._history_index.available
        statements = {
            "missing-predecessor": ("DELETE FROM entries WHERE id=?", predecessor.id),
            "tip-id": ("UPDATE entries SET id='wrong-tip' WHERE id=?", tip.id),
            "inactive-card": ("UPDATE entries SET history_group=NULL WHERE id=?", card.id),
        }
        sql, row_id = statements[damage]
        with closing(sqlite3.connect(store._history_index.path)) as db, db:
            assert db.execute(sql, (row_id,)).rowcount == 1
        await asyncio.to_thread(store._acknowledge_staged_delivery, None, (card.id,))
        # Inspect the sidecar before any history request can repair it.
        assert store._history_index.available
        (rows, owners) = _indexed_projection(store)
        assert [row[1] for row in rows] == [ref.id for ref in store.branch_refs()]
        assert next(row for row in rows if row[1] == card.id)[6] is not None
        assert rows[-1][4] == "notification_ack"
        assert owners == []
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("seed", [2618, 17016, 44006])
async def test_seeded_live_history_matches_full_rebuild(tmp_path, seed):
    rng = random.Random(seed)
    live_home, oracle_home = tmp_path / "live", tmp_path / "oracle"
    live = await _new_store(live_home, epoch=17)
    try:
        oracle = await _new_store(oracle_home, epoch=17)
        try:
            oracle_log = oracle.path
            oracle_index = oracle._history_index.path
        finally:
            await asyncio.to_thread(oracle.close)

        async def compare(step, ack_id=None, owns=False):
            # Reopen a separate store with no sidecar: the old full projection
            # folds the authoritative physical rows, including inactive branches.
            oracle_log.write_bytes(live.path.read_bytes())
            oracle_index.unlink(missing_ok=True)
            rebuilt = await asyncio.to_thread(_open_existing, oracle_home, live.session_id)
            try:
                # Check SQL before public history can mask an invalid index with
                # its resident fallback. A deliberately unavailable cache may rebuild.
                assert await asyncio.to_thread(join_history_index, live), (seed, step)
                assert _indexed_projection(live) == _indexed_projection(rebuilt), (seed, step)
                actual = await asyncio.to_thread(_read, live, before=None)
                expected = await asyncio.to_thread(_read, rebuilt, before=None)
                assert actual == expected, (seed, step)
                if ack_id is not None:
                    assert any(row["id"] == f"{ack_id}:{EVENT}" for row in _associations(actual)) is owns
            finally:
                await asyncio.to_thread(rebuilt.close)

        async def message(text):
            return await asyncio.to_thread(live.append_message, Message(
                MessageRole.USER, [TextContent(text)], metadata={"zeta.origin": "user"},
            ))

        async def ack(card):
            await asyncio.to_thread(live._acknowledge_staged_delivery, None, (card.id,))
            ref = live.branch_refs()[-1]
            assert ref.type == "notification_ack"
            return ref.id

        async def resume():
            await asyncio.to_thread(live.close)
            return await asyncio.to_thread(_open_existing, live_home, live.session_id)

        anchor = await message("anchor")
        await compare("anchor")
        # Cover both forms of live log replacement before the first registration;
        # the old sidecar is still open with the same length and seq boundary.
        edits = ["replace", "rewrite", "truncate"]
        rng.shuffle(edits)
        for step in edits:
            card = await _notice(live, task=f"task-{rng.randrange(10**12):012d}")
            marker = f"EDIT-{rng.randrange(10**8):08d}"
            await message(marker)
            if step == "truncate":
                before = live.path.read_bytes()
                boundary = before.rfind(b"\n", 0, -1) + 1
                with live.path.open("r+b") as log:
                    log.truncate(boundary)
            else:
                before = live.path.read_bytes()
                after = before.replace(marker.encode(), marker.lower().encode())
                assert before != after and len(before) == len(after)
                if step == "replace":
                    replacement = live.path.with_suffix(".replacement")
                    replacement.write_bytes(after)
                    replacement.replace(live.path)
                else:
                    with live.path.open("r+b") as log:
                        log.write(after)
            await compare(step, await ack(card))
            if rng.choice([False, True]):
                live = await resume()
                await compare(f"resume after {step}")

        # Every seed exercises both ownership routes, in random order, with
        # variation in the number of interleaved messages and resume points.
        routes = ["ack", "stage"]
        rng.shuffle(routes)
        for offset, route in enumerate(routes):
            task = f"task-{100 + offset:012d}"
            _task_catalog(live, [task])
            receipt = await _register(live, terminal_association=True, work={"kind": "background_task", "id": task})
            assert receipt["status"] == "registered"
            for i in range(rng.randrange(1, 4)):
                await message(f"{route} {i}")
            card = await _notice(live, task=task)
            if route == "stage":
                staged = await _stage(live)
                assert claimed_event(staged.notification_message) is not None
                assert _associations(await asyncio.to_thread(_read, live, before=None))
                await compare("staged owner")
            if rng.choice([False, True]):
                live = await resume()
            await compare(route, await ack(card), owns=route == "ack")

        original = live.branch_refs()[-1].id
        await live.append_message_fork_async(anchor.id)
        await compare("fork")
        card = await _notice(live, task=f"task-{rng.randrange(10**12):012d}")
        await compare("sibling ack", await ack(card))
        await asyncio.to_thread(live.append_compaction_marker, "summary", anchor.seq, anchor.seq)
        await compare("compaction")
        live = await resume()
        await compare("resume compacted fork")
        await live.switch_to_branch_async(original)
        await compare("switch back")
    finally:
        await asyncio.to_thread(live.close)


async def test_inactive_pre_registration_source_does_not_retire_work(tmp_path):
    store = await _new_store(tmp_path, epoch=17)
    try:
        _task_catalog(store, [TASK])
        anchor = await store.append_message_async(Message(
            MessageRole.USER, [TextContent("fork here")], metadata={"zeta.origin": "user"},
        ))
        old = await _notice(store)
        await store.acknowledge_staged_delivery(None, (old.id,))
        await store.append_message_fork_async(anchor.id)
        active = await _notice(store)
        assert await _register(store) == RegistrationRefusal("work_retired")
        receipt = await _register(store, terminal_association=True)
        assert receipt["status"] == "registered" and "source" not in receipt
        await store.acknowledge_staged_delivery(None, (active.id,))
        (owner,) = _associations(await asyncio.to_thread(_read, store))
        assert owner["data"]["items"][0]["source"] == {"notification_id": active.id}
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_committed_result_publishes_only_after_install(tmp_path, asynchronous):
    store = await _new_store(tmp_path, epoch=17)
    install_entered, install_release = asyncio.Event(), asyncio.Event()
    pending = None
    try:
        _task_catalog(store, [TASK])
        source = await _notice(store)
        await _stage(store)
        params = _params(context={"data": "private-association-context"})
        published = []

        def publish(data, seq):
            assert store.branch_refs()[-1].seq == seq
            assert _rows(store)[-1]["seq"] == seq
            published.append(data)

        registry = NotificationContextRegistry(store)
        if asynchronous:
            async def install():
                install_entered.set()
                await await_or_fail(install_release.wait(), what="release install")

            # test-contract: seam delays resident installation after the durable write.
            store._before_committed_install = install
            pending = asyncio.create_task(registry.register(params, terminal_association=True, publish=publish))
            await await_or_fail(install_entered.wait(), what="durable registration before install")
            assert len(_rows(store)) == 1 and not published
            pending.cancel()
            install_release.set()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(pending, what="finish cancelled registration")
        else:
            command = _RegisterCommand(request=_Registration.parse(store.session_id, params),
                                       terminal_association=True, publish=publish)
            delta = store.commit(command, store.conversation_generation)
            assert delta.result.receipt["source"] == {"notification_id": source.id}
        assert published == [{"items": [{"work": params["work"], "correlation_key": params["correlation_key"],
                                         "source": {"notification_id": source.id}}]}]
        retry = await registry.register(params, terminal_association=True, publish=publish)
        assert retry["duplicate"] and len(published) == 1
        page = await RootTUIHistorySource(store).page()
        (unit,) = [unit for unit in page.units if unit.entry_id.endswith(f":{EVENT}")]
        rendered = []
        renderer = HistoryEntryRenderer((), presenter=None, print_unit=lambda value, **_: rendered.append(value),
                                       print_user=lambda _: None, print_system=lambda _: None, provider=None, offer_retry=False)
        renderer.render(unit.value)
        assert rendered[0].plain == f"notification context associated · task {TASK} · host-event"
        (owner,) = _associations(await asyncio.to_thread(_read, store, before=None))
        assert (unit.entry_id, unit.value.data) == (owner["id"], owner["data"])
        assert b"private-association-context" not in (store.session_dir / "history-index.sqlite3").read_bytes()
    finally:
        install_release.set()
        if pending is not None:
            await await_or_fail(asyncio.gather(pending, return_exceptions=True), what="drain registration")
        await asyncio.to_thread(store.close)
    reopened = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
    try:
        assert await _register(reopened, terminal_association=True, context=params["context"]) == retry
        assert _associations(await asyncio.to_thread(_read, reopened)) == [owner]
    finally:
        await asyncio.to_thread(reopened.close)


async def test_epoch_16_to_17_keeps_v1_receipts_and_reads_v2(tmp_path):
    store = await _new_store(tmp_path, epoch=16)
    other = "task-000000000002"
    try:
        _task_catalog(store, [TASK, other])
        old = await _register(store)
        assert _rows(store)[0]["data"]["version"] == 1
    finally:
        await asyncio.to_thread(store.close)
    await asyncio.to_thread(advance, tmp_path, expected_epoch=16, target_epoch=17)
    with pytest.raises(StorageFormatError):
        await asyncio.to_thread(open_writer, tmp_path, capability=16)
    store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
    try:
        assert await _register(store, terminal_association=True) == {**old, "duplicate": True, "status": "registered"}
        receipt = await _register(store, task=other)
        assert "status" not in receipt and "source" not in receipt
        assert _rows(store)[1]["data"]["version"] == 2
        assert _rows(store)[1]["data"]["terminal_source"] is None
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("backward", [True, False])
async def test_observer_requires_current_index(tmp_path, backward):
    store = await _new_store(tmp_path, epoch=17)
    params = {"before": None} if backward else {}
    try:
        _task_catalog(store, [TASK])
        notice = await _notice(store)
        await store.acknowledge_staged_delivery(None, (notice.id,))
        await _register(store, terminal_association=True)
        expected = await asyncio.to_thread(_read, store, **params)
        root = store.session_dir
    finally:
        await asyncio.to_thread(store.close)
    async def query():
        observer = await asyncio.to_thread(ConversationStore, root.parent, session_id=root.name, _read_only=True, _observer_snapshot=True)
        try:
            return await asyncio.to_thread(_read, observer, **params)
        finally:
            await asyncio.to_thread(observer.close)
    assert await query() == expected
    (root / "history-index.sqlite3").unlink()
    with pytest.raises(ProtocolError) as exc:
        await query()
    assert exc.value.descriptor is ErrorDescriptor.STATE_READ_UNAVAILABLE
    assert exc.value.data == UNAVAILABLE["data"]
    assert not (root / "history-index.sqlite3").exists()


async def test_serve_late_publication_and_required_pages(tmp_path, monkeypatch):
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=17)
    backend = FakeBackend([])
    server = replay_server(tmp_path, "unix", lambda provider, model, home: (backend, model or "offline"))
    await server.start()
    clients = []
    try:
        for _ in range(3):
            clients.append(await connect_replay(server, "unix"))
        controller, observer, legacy = clients
        await negotiate(controller, protocol_version="1.2", extra=(FEATURE, EXTENSION))
        session = (await controller.request(2, "new_session", {}))["result"]["session"]["session_id"]
        for client, features in ((observer, (FEATURE, EXTENSION)), (legacy, (FEATURE,))):
            await negotiate(client, observer=True, protocol_version="1.2", extra=features)
            joined = await client.request(2, "session_history_and_subscribe", {"session_id": session})
            assert "result" in joined, joined
        store = server.controllers.attached().runtime.opened.store
        _task_catalog(store, [TASK])
        await store.commit_delivery_input(NotificationInput(
            "task_exit", {"task_id": TASK, "headline": "finished", "exit_code": 0}, dedupe_key=TASK,
        ))
        (source,) = store.agent_notifications()
        await _stage(store)
        before = await observer.request(3, "session_history", {"session_id": session})
        assert not _associations(before["result"])
        params = _params(session, context={"data": "private payload"})
        receipt = (await controller.request(4, METHOD, params))["result"]
        assert receipt["status"] == "terminal_associated" and receipt["source"] == {"notification_id": source.id}
        associated = await observer.event(EVENT)
        check_schema(associated, f"/events/{EVENT}/params")
        for direction in ({}, {"before": None}):
            for client in (observer, legacy):
                result = (await client.request(5, "session_history", {"session_id": session, **direction}))["result"]
                if client is legacy:
                    assert not _associations(result)
                else:
                    (owner,) = _associations(result)
                    assert owner["data"] == associated["data"]
                    assert "private payload" not in json.dumps(result)
        assert (await controller.request(6, METHOD, params))["result"] == {**receipt, "duplicate": True}
        assert not backend.calls
        # test-contract: seam makes the indexed read unavailable after its join attempt.
        monkeypatch.setattr(store, "history_index_page", lambda _request: None)
        for direction in ({}, {"before": None}):
            reply = await observer.request(7, "session_history", {"session_id": session, **direction})
            assert reply == {"jsonrpc": "2.0", "id": 7, "error": UNAVAILABLE}
            assert "result" in await legacy.request(7, "session_history", {"session_id": session, **direction})
        assert not any(frame.get("params", {}).get("event") == EVENT for frame in legacy.wire_received)
        assert [frame["params"] for frame in observer.wire_received if frame.get("params", {}).get("event") == EVENT] == [associated]
    finally:
        for client in reversed(clients):
            await client.close()
        await server.close()


@pytest.mark.parametrize("backward", [True, False])
@pytest.mark.parametrize("state", ["schema14", "failed", "cancelled"])
async def test_extension_rebuild_lifecycle(tmp_path, monkeypatch, backward, state):
    import sqlite3
    import threading

    from zeta.core.store._history_index import HistoryIndex

    store = await _new_store(tmp_path, epoch=17)
    try:
        _task_catalog(store, [TASK])
        source = await _notice(store)
        await store.acknowledge_staged_delivery(None, (source.id,))
        await _register(store, terminal_association=True)
        params = {"before": None} if backward else {}
        expected = await asyncio.to_thread(_read, store, **params)
        index_path = store.session_dir / "history-index.sqlite3"
        if state == "schema14":
            with sqlite3.connect(index_path) as db:
                db.execute("UPDATE meta SET value=json_set(value,'$.schema_version',14) WHERE key='facts'")
                db.execute("DROP TABLE association_owners")
        else:
            index_path.unlink()
        store._history_index._mark_unavailable()
        if state == "cancelled":
            store._history_index.cancel_rebuilds()
        threads = []
        original = HistoryIndex._rebuild

        def rebuild(self, *args):
            threads.append(threading.current_thread().name)
            if state == "failed":
                raise OSError("injected index write failure")
            return original(self, *args)

        # test-contract: seam observes the real off-loop rebuild and injects index I/O failure.
        monkeypatch.setattr(HistoryIndex, "_rebuild", rebuild)
        if state == "schema14":
            assert await asyncio.to_thread(_read, store, **params) == expected
            assert threads and all(name.startswith("zeta-history-rebuild-") for name in threads)
        else:
            with pytest.raises(ProtocolError) as exc:
                await asyncio.to_thread(_read, store, **params)
            assert (exc.value.code, exc.value.message, exc.value.data) == (
                UNAVAILABLE["code"], UNAVAILABLE["message"], UNAVAILABLE["data"],
            )
            assert bool(threads) is (state == "failed")
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("invalidate", ["branch", "repair"])
async def test_owner_suffix_does_not_stale_backward_boundary(tmp_path, invalidate):
    store = await _new_store(tmp_path, epoch=17)
    try:
        _task_catalog(store, [TASK])
        anchor = await store.append_message_async(Message(
            MessageRole.USER, [TextContent("fork here")], metadata={"zeta.origin": "user"},
        ))
        for i in range(145):
            await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent(f"reply {i}")]))
        source = await _notice(store)
        await store.acknowledge_staged_delivery(None, (source.id,))
        newest = await asyncio.to_thread(_read, store, before=None)
        before = newest["next_before"]
        assert before is not None
        request = {"before": before, "history_validator": newest["history_validator"]}
        page = await asyncio.to_thread(_read, store, **request)
        await _register(store, terminal_association=True)
        assert await asyncio.to_thread(_read, store, **request) == page
        assert not _associations(page)
        assert len(_associations(await asyncio.to_thread(_read, store, before=None))) == 1
        if invalidate == "branch":
            await store.append_message_fork_async(anchor.id)
        else:
            # test-contract: seam isolates the repair-lineage validator from repair mechanics.
            store._repair_generation = "test-repair"
            store._history_index._mark_unavailable()
            await asyncio.to_thread(store._sync_history_index, ())
        with pytest.raises(ProtocolError) as exc:
            await asyncio.to_thread(_read, store, **request)
        assert exc.value.descriptor is ErrorDescriptor.HISTORY_SNAPSHOT_STALE
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("corruption", ["future", "missing", "mismatched", "unknown_key"])
async def test_corrupt_v2_registration_fails_reload(tmp_path, corruption):
    from zeta.core.checkpoints import ConversationIntegrityError

    store = await _new_store(tmp_path, epoch=17)
    try:
        _task_catalog(store, [TASK])
        await _register(store, terminal_association=True)
        log = store.session_dir / "conversation.jsonl"
    finally:
        await asyncio.to_thread(store.close)
    raw = log.read_text().splitlines()
    row = json.loads(raw[-1])
    if corruption == "future":
        row["data"]["version"] = 3
    elif corruption == "missing":
        del row["data"]["terminal_source"]
    elif corruption == "mismatched":
        row["data"]["terminal_source"] = {"notification_id": "nonexistent"}
    else:
        row["data"]["terminal_source"] = {"notification_id": "nonexistent", "context": "private"}
    log.write_text("\n".join([*raw[:-1], json.dumps(row)]) + "\n")
    with pytest.raises(ConversationIntegrityError):
        await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root", _read_only=True)


async def test_capacity_and_wire_batch_limit_are_independent_of_staging_budget(tmp_path):
    from zeta.agent.pending_delivery import StepDeliveryFlow
    from zeta.server.protocol import EventDescriptor, FrameCodec

    store = await _new_store(tmp_path, epoch=17)
    try:
        tasks = [f"task-{i:012d}" for i in range(1, 257)]
        _task_catalog(store, tasks)
        for i, task in enumerate(tasks):
            receipt = await _register(store, task=task, correlation_key=f"batch-{i // 64}", terminal_association=True)
            assert receipt["status"] == "registered"
        ids = [(await _notice(store, task)).id for task in tasks]
        flow = StepDeliveryFlow(store)
        claim = await flow.claim_request("idle_start")
        event = flow.announce_notification_context(claim)
        assert event is not None
        items = event.data["items"]
        assert [item["source"]["notification_id"] for item in items] == ids[:len(items)]
        assert 1 <= len(items) <= 256
        wire_items = [
            {"correlation_key": f"batch-{i // 64}", "work": {"kind": "background_task", "id": task},
             "source": {"notification_id": source}}
            for i, (task, source) in enumerate(zip(tasks, ids, strict=True))
        ]
        for n in (1, 64, 65, 256):
            data = {"items": wire_items[:n]}
            frame = FrameCodec().notification(EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED, store.session_id, data=data)
            check_schema(json.loads(frame)["params"], f"/events/{EVENT}/params")
        (owner,) = _associations(await asyncio.to_thread(_read, store, before=None))
        assert owner["data"] == event.data
        assert flow.announce_notification_context(claim) is None
    finally:
        await asyncio.to_thread(store.close)


def _index_tables(store):
    # Every derived table a delta writes, plus the facts that are not file identity.
    with closing(sqlite3.connect(store.session_dir / "history-index.sqlite3")) as db:
        facts = json.loads(db.execute("SELECT value FROM meta WHERE key='facts'").fetchone()[0])
        status = db.execute("SELECT value FROM meta WHERE key='slash_status'").fetchone()
        return {
            "facts": {k: v for k, v in facts.items() if k not in {"st_dev", "st_ino", "mtime_ns", "ctime_ns"}},
            "slash_status": status,
            **{
                table: db.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()
                for table in ("entries", "warm_rows", "message_tool_calls", "approval_calls",
                              "accepted_messages", "association_owners")
            },
        }


class _FailOnce:
    """Raise at one publish step of the next delta write, then behave normally."""

    def __init__(self, monkeypatch, step):
        self.fired = False
        if step == "entries":
            # Fail inside the entries insert, after its first row.
            original = HistoryIndex._project_entries

            def project(index, *args):
                projected, total, tui_total = original(index, *args)
                return self._rows(projected), total, tui_total

            target, name, value = HistoryIndex, "_project_entries", project
        else:
            target, name = {
                "warm-rows": (history_status, "warm_facts"),
                "correlations": (HistoryIndex, "_write_correlations"),
                "meta": (HistoryIndex, "_set_meta"),
                "status": (history_status, "update"),
            }[step]
            original = getattr(target, name)

            def value(*args, **kwargs):
                if not self.fired:
                    self.fired = True
                    raise sqlite3.OperationalError(f"injected {step} failure")
                return original(*args, **kwargs)

        # test-contract: seam inject a SQLite failure at one sidecar publish step
        monkeypatch.setattr(target, name, value)

    def _rows(self, projected):
        yield projected[0]
        if not self.fired:
            self.fired = True
            raise sqlite3.OperationalError("injected entries failure")
        yield from projected[1:]


# ingested: rows appended in this process; warm: reopened from the sidecar;
# lazy: reopened by full validation, payloads left on disk; durable: warm plus
# the persistent durable writer that the first async append reloads.
_LOADS = ("ingested", "warm", "lazy", "durable")
_STEPS = ("user", "assistant-tool", "notification", "ack", "compaction", "duplicate-ack",
          "restart", "registration", "fail-entries", "fail-warm-rows", "fail-correlations",
          "fail-meta", "fail-status")


@pytest.mark.parametrize("step", _STEPS)
@pytest.mark.parametrize("load", _LOADS)
async def test_history_index_extension_matches_full_rebuild(tmp_path, monkeypatch, load, step):
    """One table for the extension gate: every route extends or falls back to a rebuild."""
    live_home, oracle_home = tmp_path / "live", tmp_path / "oracle"
    oracle = await _new_store(oracle_home, epoch=17)
    oracle_log, oracle_index = oracle.path, oracle._history_index.path
    await asyncio.to_thread(oracle.close)

    async def message(store, text, role=MessageRole.USER):
        metadata = {"zeta.origin": "user"} if role is MessageRole.USER else {}
        return await store.append_message_async(Message(role, [TextContent(text)], metadata=metadata))

    live = await _new_store(live_home, epoch=17)
    try:
        for i in range(6):
            await message(live, f"m{i}", MessageRole.USER if i % 2 == 0 else MessageRole.ASSISTANT)
        if load == "lazy":
            await _notice(live, task="task-000000000099")  # a non-message row forces full validation
        if load != "ingested":
            warm_loads = []
            original_warm = ResidentRows.warm.__func__

            def warm(cls, *args):
                warm_loads.append(cls)
                return original_warm(cls, *args)

            # test-contract: seam prove which load path installed the physical rows
            monkeypatch.setattr(ResidentRows, "warm", classmethod(warm))
            for _ in range(2):  # the second reopen finds a current sidecar
                session_id = live.session_id
                assert await asyncio.to_thread(join_history_index, live)
                await asyncio.to_thread(live.close)
                warm_loads.clear()
                live = await asyncio.to_thread(_open_existing, live_home, session_id)
            assert bool(warm_loads) is (load != "lazy"), load
        if load == "durable":
            await message(live, "first write creates the durable writer")
        cards = [await _notice(live, task=f"task-{k:012d}") for k in range(3)]
        assert await asyncio.to_thread(join_history_index, live)

        rebuilds = []
        original = HistoryIndex._rebuild

        def count_rebuild(index, *args):
            rebuilds.append(step)
            original(index, *args)

        # test-contract: seam count whole index passes on the append under test
        monkeypatch.setattr(HistoryIndex, "_rebuild", count_rebuild)
        failure = _FailOnce(monkeypatch, step.removeprefix("fail-")) if step.startswith("fail-") else None

        async def ack(*targets):
            await asyncio.to_thread(live._acknowledge_staged_delivery, None, tuple(c.id for c in targets))

        if step == "user":
            await message(live, "user row")
        elif step == "assistant-tool":
            call = ToolCall("call-1", "read", {"path": "f"})
            await live.append_message_async(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
            await live.append_message_async(
                Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult(call.id, "body"))
            )
        elif step == "notification":
            await _notice(live, task="task-000000000077")
        elif step == "ack" or failure is not None:
            await ack(*cards)
            await message(live, "reply", MessageRole.ASSISTANT)
        elif step == "compaction":
            first = live.branch_refs()[0]
            await asyncio.to_thread(live.append_compaction_marker, "summary", first.seq, first.seq)
        elif step == "duplicate-ack":
            await ack(cards[0])
            await ack(cards[0], cards[1])
        elif step == "restart":
            await ack(cards[0])
            session_id = live.session_id
            await asyncio.to_thread(live.close)
            live = await asyncio.to_thread(_open_existing, live_home, session_id)
            await ack(cards[1])
            await message(live, "after restart")
        else:  # a real registration: its ack must rebuild or extend correctly
            _task_catalog(live, ["task-000000000050"])
            receipt = await _register(
                live, terminal_association=True, work={"kind": "background_task", "id": "task-000000000050"},
            )
            assert receipt["status"] == "registered"
            card = await _notice(live, task="task-000000000050")
            await ack(card)

        if failure is not None:
            assert failure.fired, step
            assert rebuilds, f"{load}/{step}: a failed delta write must fall back to a rebuild"
        elif step not in {"registration", "restart"}:
            # Inspect the sidecar before a read could repair it.
            assert rebuilds == [], f"{load}/{step} must extend the history index"
            assert live._history_index.available
        assert await asyncio.to_thread(join_history_index, live)
        oracle_log.write_bytes(live.path.read_bytes())
        oracle_index.unlink(missing_ok=True)
        rebuilt = await asyncio.to_thread(_open_existing, oracle_home, live.session_id)
        try:
            assert await asyncio.to_thread(join_history_index, rebuilt)
            assert _index_tables(live) == _index_tables(rebuilt), (load, step)
        finally:
            await asyncio.to_thread(rebuilt.close)
    finally:
        await asyncio.to_thread(live.close)
