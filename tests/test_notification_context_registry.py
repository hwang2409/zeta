from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest

from tests.support.fake_backend import OfflineBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_close import close_serve
from tests.test_server import _connect, _request
from zeta.agent._delivery_notifications import _select_notification_delivery
from zeta.core.store import ConversationStore
from zeta.core.store import notification_context as registry
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.server import ZetaServer
from zeta.storage_format import StorageFormatError, advance, open_writer
from zeta.tools._shared.process import BackgroundTaskRegistry

FEATURE = "notification_context_v1"
METHOD = "notification_context_register"
ROOT = "root"
TASK = "task-000000000001"
ROW = "notification_context_registered"
NOW = datetime(2026, 12, 15, tzinfo=UTC)


def _params(session_id=ROOT, task=TASK, **overrides):
    return {
        "session_id": session_id, "work": {"kind": "background_task", "id": task},
        "correlation_key": "host-event", "context": {"data": {"z": 1, "a": 2}}, **overrides,
    }


def _task_catalog(store, task_ids):
    (store.session_dir / "background_tasks.json").write_text(json.dumps([
        {"task_id": task_id, "command": "true", "pid": 100, "exit_code": 0,
         "status": "exited", "notify_on_exit": False} for task_id in task_ids
    ]))


async def _new_store(home, *, epoch=21):
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=epoch)
    def open_store():
        with open_writer(home) as lease:
            return ConversationStore(home / "sessions", session_id=ROOT, _storage_lease=lease)

    return await asyncio.to_thread(open_store)


async def _register(store, *, terminal_association=False, **overrides):
    return await await_or_fail(
        registry.NotificationContextRegistry(store).register(_params(store.session_id, **overrides), terminal_association=terminal_association),
        what="commit notification context",
    )


def _rows(store):
    log = store.session_dir / "conversation.jsonl"
    return [row for line in log.read_text().splitlines() if (row := json.loads(line))["type"] == ROW] if log.exists() else []


@asynccontextmanager
async def _serve(home, *, version="1.2", features=(FEATURE,), epoch=21, existing=False, role="controller"):
    if not existing:
        await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=epoch)
    server = ZetaServer(home=home, port=0, provider="codex",
                        backend_factory=lambda provider, model, home: (OfflineBackend(), model or "offline"))
    reader, writer = await _connect(server)
    try:
        async def call(method, params=None):
            return (await await_or_fail(_request(reader, writer, 1, method, params or {}), what=method))[-1]
        hello = (await call("hello", {"protocol_version": version, "features": list(features), "role": role}))["result"]
        yield server, call, hello["capabilities"]
    finally:
        await close_serve(server, writer)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_register_wire_negotiation_closed_errors_and_durable_replay(tmp_path):
    async with _serve(tmp_path) as (server, call, capabilities):
        assert FEATURE in capabilities["features"] and METHOD in capabilities["requests"]
        assert (await call(METHOD, _params()))["error"]["code"] == -32003
        session = (await call("new_session"))["result"]["session"]["session_id"]
        store = server.controllers.attached().runtime.opened.store
        params = _params(session)
        assert (await call(METHOD, _params("another-session")))["error"]["code"] == -32003
        unknown = (await call(METHOD, params))["error"]
        assert unknown["code"] == -32012
        assert unknown["data"] == {"code": "notification_context_work_not_found", "work": params["work"]}
        for authority_field in ("session_tree_budget", "delivery_tool_policy"):
            assert (await call(METHOD, {**params, authority_field: {}}))["error"]["data"] == {
                "code": "notification_context_invalid", "reason": "keys",
            }
        assert (await call(METHOD, {**params, "context": {"data": ["é" * 2048] * 4}}))["error"]["data"] == {
            "code": "notification_context_too_large", "limit_bytes": 16384, "bytes": 16406,
        }
        await asyncio.to_thread(_task_catalog, store, [TASK])
        first = (await call(METHOD, params))["result"]
        assert first == {"accepted": True, "duplicate": False, "session_id": session,
                         "work": params["work"], "correlation_key": "host-event", "expires_at": first["expires_at"]}
        assert (await call(METHOD, {**params, "correlation_key": "other"}))["error"]["data"] == {
            "code": "notification_context_conflict",
        }
        assert (await call("set_turn_context", {"text": "removed"}))["error"]["code"] == -32601
    async with _serve(tmp_path, existing=True) as (server, call, _):
        assert "result" in await call("resume", {"session_id": session})
        assert (await call(METHOD, {**params, "ttl_seconds": 604800, "context": {"data": {"a": 2, "z": 1}}}))["result"] == {
            **first, "duplicate": True,
        }
        assert "result" in await call("new_session")
        assert "result" in await call("delete_session", {"session_id": session})
        assert not (tmp_path / "sessions" / session).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(("version", "features", "epoch"), [("1.1", (FEATURE,), 21), ("1.2", (), 21), ("1.2", (FEATURE,), 20)])
async def test_unavailable_registration_does_not_dispatch(tmp_path, version, features, epoch):
    async with _serve(tmp_path, version=version, features=features, epoch=epoch) as (_, call, capabilities):
        assert FEATURE not in capabilities["features"] and METHOD not in capabilities["requests"]
        assert (await call(METHOD, _params()))["error"]["code"] == -32601


def _nest(depth):
    value = None
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.asyncio
async def test_registration_bounds_and_exact_id_grammar(tmp_path):
    store = await _new_store(tmp_path)
    try:
        registration = registry.NotificationContextRegistry(store)
        invalid = [
            ("work", {"work": {"kind": "child_run", "id": identity}})
            for identity in ("other:1", "root:0", "root:01", "root:١", "root" + ":1" * 65, "root:" + "1" * 252)
        ] + [
            ("work", {"work": {"kind": "background_task", "id": identity}})
            for identity in ("task-00000000000F", "task-00000000001", "task-000000000001\n", 1)
        ] + [
            ("ttl", {"ttl_seconds": v}) for v in (True, 59, 2_592_001, 60.0, None)
        ] + [
            ("correlation_key", {"correlation_key": v}) for v in ("", "x\n", "é" * 129, 1)
        ] + [
            (reason, {"context": value}) for reason, value in (
                ("context", {}), ("context", {"data": None, "bytes": 0}),
                ("context", {"data": None, "label": "é" * 81}),
                ("context", {"data": None, "label": "\u2028"}),
                ("depth", {"data": _nest(9)}), ("count", {"data": [None] * 256}),
                ("count", {"data": {str(i): i for i in range(128)}}),
                ("context", {"data": {"é" * 65: 0}}),
                ("context", {"data": "é" * 2049}),
                ("context", {"data": float("inf")}), ("context", {"data": "\ud800"}),
            )
        ]
        for reason, patch in invalid:
            with pytest.raises(registry.InvalidRegistration, match=f"^{reason}$"):
                await registration.register(_params(**patch))
        assert not _rows(store)
        await asyncio.to_thread(_task_catalog, store, [TASK])
        result = await _register(store, ttl_seconds=2_592_000, correlation_key="é" * 128,
                                 context={"data": _nest(8), "label": "é" * 80})
        assert result["accepted"] is True
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["no_identity", "terminal_task_only", "notice_pending", "staged", "acked", "registered_then_staged"])
@pytest.mark.parametrize("epoch", [21, 22])
async def test_terminal_timing_uses_root_receipts_not_task_status(tmp_path, state, epoch):
    store = await _new_store(tmp_path, epoch=epoch)
    try:
        if state != "no_identity":
            await asyncio.to_thread(_task_catalog, store, [TASK])
        if state == "registered_then_staged":
            first = await _register(store)
            assert first["accepted"] is True
        if state != "terminal_task_only":
            notice = await asyncio.to_thread(store.append_task_notification, task_id=TASK, command="true", exit_code=0)
            if state in {"staged", "registered_then_staged"}:
                staged = await store.stage_delivery_request(None, None, _select_notification_delivery)
                assert staged.notification_ids == (notice.id,)
                claim = registry.claimed_event(staged.notification_message)
                if state == "registered_then_staged" and epoch == 22:
                    assert claim == {"items": [{"correlation_key": "host-event", "work": _params()["work"]}]}
                else:
                    assert claim is None
                    assert "host-event" not in str(staged.notification_message.to_dict())
            if state == "acked":
                await store.acknowledge_staged_delivery(None, (notice.id,))
        result = await _register(store)
        if state == "registered_then_staged":
            assert result == {**first, "duplicate": True}
            assert await _register(store, correlation_key="other") == registry.RegistrationRefusal("work_retired")
        elif state in {"staged", "acked", "no_identity"}:
            assert result == registry.RegistrationRefusal("work_not_found" if state == "no_identity" else "work_retired")
            assert not _rows(store)
        else:
            assert result["duplicate"] is False
            assert len(_rows(store)) == 1
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_two_controllers_serialize_and_child_identity_survives(tmp_path):
    await asyncio.to_thread(advance, tmp_path, expected_epoch=0, target_epoch=22)
    server = replay_server(tmp_path, "unix", lambda *_: (OfflineBackend(), "offline"))
    clients = []
    try:
        await await_or_fail(server.start(), what="start two-controller server")
        async def connect():
            client = await connect_replay(server, "unix")
            clients.append(client)
            hello = await negotiate(client, replay=False, protocol_version="1.2", extra=(FEATURE, "multi_controller"))
            assert FEATURE in hello["result"]["capabilities"]["features"]
            return client

        left, right = await connect(), await connect()
        session = (await left.request(2, "new_session", {}))["result"]["session"]["session_id"]
        store = server.controllers.resident(session).runtime.opened.store
        assert (await right.request(2, "resume", {"session_id": session}))["error"]["data"]["code"] == "session_controlled"
        for index in (1, 2):
            await store.append_child_run_started_async(f"{session}:{index}", None, None, "worker", "2026-12-15T00:00:00Z")
        exact, conflict = [_params(session, work={"kind": "child_run", "id": f"{session}:{i}"}) for i in (1, 2)]
        first = (await left.request(3, METHOD, exact))["result"]
        assert first["duplicate"] is False
        assert (await left.request(4, METHOD, conflict))["result"]["duplicate"] is False
        assert "result" in await left.request(5, "new_session", {})
        assert "result" in await right.request(3, "resume", {"session_id": session})
        assert (await right.request(4, METHOD, exact))["result"] == {**first, "duplicate": True}
        refused = await right.request(5, METHOD, {**conflict, "correlation_key": "other"})
        assert refused["error"]["data"] == {"code": "notification_context_conflict"}
        assert len(_rows(server.controllers.resident(session).runtime.opened.store)) == 2
    finally:
        for client in clients:
            await await_or_fail(client.close(), what="close controller")
        await await_or_fail(server.close(), what="close two-controller server")


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("notify", [True, False], ids=["terminal-before-notice", "notifications-disabled"])
async def test_real_task_terminal_is_not_root_retirement(tmp_path, notify):
    store = await _new_store(tmp_path, epoch=22)
    terminal, release, published = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def publish(item):
        terminal.set()
        await await_or_fail(release.wait(), what="release root notification publication")
        await asyncio.to_thread(store.append_task_notification, task_id=item.task_id, command=item.command, exit_code=item.exit_code)
        published.set()

    tasks = None
    try:
        with open_writer(tmp_path) as lease:
            tasks = BackgroundTaskRegistry(
                session_dir=store.session_dir, directory_fd=store.directory_fd,
                storage_lease=lease, notification_sink=publish,
            )
        task, _ = await await_or_fail(tasks.start("true", tmp_path, notify_on_exit=notify), what="start task")
        if notify:
            await await_or_fail(terminal.wait(), what="terminal task about to notify root")
        else:
            await await_or_fail(tasks.wait(task), what="task terminal persistence")
        (record,) = json.loads((store.session_dir / "background_tasks.json").read_text())
        assert record["task_id"] == task and record["running"] is False and record["exit_code"] == 0
        assert not store.agent_notifications(pending_only=False)
        assert (await _register(store, task=task))["duplicate"] is False
        if notify:
            release.set()
            await await_or_fail(published.wait(), what="root notification committed")
        staged = await store.stage_delivery_request(None, None, _select_notification_delivery)
        if notify:
            assert registry.claimed_event(staged.notification_message) == {"items": [{
                "correlation_key": "host-event", "work": _params(task=task)["work"],
            }]}
        else:
            assert staged.notification_message is None and not terminal.is_set()
            # Simulate a row from a future writer using the existing fallback reader.
            notice = await asyncio.to_thread(store.append_task_notification, task_id=task, command="true", exit_code=0)
            path = store.path
            await await_or_fail(tasks.close(), what="close disabled background task owner")
            tasks = None
            await asyncio.to_thread(store.close)
            text = path.read_text()
            assert text.count('"kind":"task_exited"') == 1
            path.write_text(text.replace('"kind":"task_exited"', '"kind":"future_exit"'))
            store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id=ROOT)
            staged = await store.stage_delivery_request(None, None, _select_notification_delivery)
            assert staged.notification_ids == (notice.id,)
            assert registry.claimed_event(staged.notification_message) is None
            await store.acknowledge_staged_delivery(None, (notice.id,))
        assert await _register(store, task=task, correlation_key="other") == registry.RegistrationRefusal(
            "work_retired" if notify else "conflict",
        )
    finally:
        release.set()
        if tasks is not None:
            await await_or_fail(tasks.close(), what="close background task owner")
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("race", ["register-first", "stage-first", "duplicate", "conflict"])
async def test_competing_root_writes_are_serialized(tmp_path, monkeypatch, race):
    store = await _new_store(tmp_path, epoch=23)
    held, competing = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    commands = []
    try:
        _task_catalog(store, [TASK])
        notice = await asyncio.to_thread(store.append_task_notification, task_id=TASK, command="true", exit_code=0)
        submit = store._commit_storage_command
        submissions = 0

        async def observed(command):
            nonlocal submissions
            submissions += 1
            if submissions == 2:
                competing.set()
            return await submit(command)

        def hold_first_write():
            loop.call_soon_threadsafe(held.set)
            assert release.wait(timeout=hang_guard())

        async def stage():
            return await store.stage_delivery_request(None, None, _select_notification_delivery)

        with monkeypatch.context() as patch:
            # test-contract: seam hold the first real writer until its competitor enters the store.
            patch.setattr(store, "_before_committed_mutation", hold_first_write)
            # test-contract: seam observe when the competing command reaches the write sequencer.
            patch.setattr(store, "_commit_storage_command", observed)
            async def register():
                return await _register(store, terminal_association=race == "stage-first")

            async def different():
                return await _register(store, correlation_key="other")

            operations = {
                "register-first": (register, stage), "stage-first": (stage, register),
                "duplicate": (register, register), "conflict": (register, different),
            }[race]
            commands.append(asyncio.create_task(operations[0]()))
            await await_or_fail(held.wait(), what="first command in durable writer")
            commands.append(asyncio.create_task(operations[1]()))
            await await_or_fail(competing.wait(), what="competing root-store command")
            release.set()
            results = await await_or_fail(asyncio.gather(*commands), what="settle competing root writes")
        if race in {"duplicate", "conflict"}:
            first, second = results
            assert first["duplicate"] is False and first["correlation_key"] == "host-event"
            assert second == ({**first, "duplicate": True} if race == "duplicate" else registry.RegistrationRefusal("conflict"))
            assert len(_rows(store)) == 1
            return
        result, staged = results if race == "register-first" else results[::-1]
        assert staged.notification_ids == (notice.id,)
        if race == "register-first":
            assert result["duplicate"] is False
            assert registry.claimed_event(staged.notification_message) == {"items": [{
                "correlation_key": "host-event", "work": _params()["work"],
            }]}
        else:
            assert isinstance(result, dict) and result.get("status") == "terminal_associated", result
            assert result["accepted"] is True and result["duplicate"] is False
            assert result["source"] == {"notification_id": notice.id}
            assert registry.claimed_event(staged.notification_message) is None
            assert _rows(store)[0]["data"]["terminal_source"] == result["source"]
        assert len(_rows(store)) == 1
    finally:
        release.set()
        await await_or_fail(asyncio.gather(*commands, return_exceptions=True), what="drain store commands")
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_both_caps_expiry_and_epoch20_upgrade(tmp_path, monkeypatch):
    store = await _new_store(tmp_path, epoch=20)
    try:
        await store.append_message_async(Message(MessageRole.ASSISTANT, [TextContent("existing epoch-20 session")]))
        assert not _rows(store)
    finally:
        await asyncio.to_thread(store.close)
    await asyncio.to_thread(advance, tmp_path, expected_epoch=20, target_epoch=21)
    store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id=ROOT)
    now = NOW
    # test-contract: seam advances the registry clock without waiting out the TTL.
    monkeypatch.setattr(registry, "_now", lambda: now)
    try:
        (old_row,) = store.branch_refs()
        assert Message.from_dict(store.entry(old_row).data["message"]).content == [TextContent("existing epoch-20 session")]
        assert not _rows(store)
        tasks = [f"task-{i:012x}" for i in range(258)]
        await asyncio.to_thread(_task_catalog, store, tasks)
        async with asyncio.timeout(hang_guard(60)):
            for index, task in enumerate(tasks[:256]):
                if index == 64:
                    assert await _register(store, task=task, correlation_key="group-0") == registry.RegistrationRefusal("capacity")
                assert (await _register(store, task=task, correlation_key=f"group-{index // 64}", ttl_seconds=60))["duplicate"] is False
            assert await _register(store, task=tasks[256]) == registry.RegistrationRefusal("capacity")
            now += timedelta(seconds=60)
            original = await _register(store, task=tasks[0], correlation_key="group-0", ttl_seconds=60)
            assert original["duplicate"] is True and original["expires_at"] == "2026-12-15T00:01:00.000Z"
            assert await _register(store, task=tasks[0], correlation_key="different") == registry.RegistrationRefusal("work_retired")
            assert (await _register(store, task=tasks[256], correlation_key="group-0"))["expires_at"] == "2026-12-22T00:01:00.000Z"
    finally:
        await asyncio.to_thread(store.close)
    with pytest.raises(StorageFormatError, match="newer than writer capability 20"):
        await asyncio.to_thread(open_writer, tmp_path, capability=20)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize(("phase", "cancel", "committed"), [
    ("identity", True, False), ("identity", False, False),
    ("append", True, True), ("append", False, False),
    ("response", True, True), ("response", False, True),
])
async def test_registration_fault_retries(tmp_path, monkeypatch, phase, cancel, committed):
    store = await _new_store(tmp_path, epoch=22)
    reached = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    task = None
    try:
        await asyncio.to_thread(_task_catalog, store, [TASK])
        with monkeypatch.context() as patch:
            def fault():
                loop.call_soon_threadsafe(reached.set)
                assert release.wait(timeout=hang_guard())
                if not cancel:
                    raise OSError("injected registration failure")

            if phase == "identity":
                original = registry._identity_exists

                def identity(*args):
                    fault()
                    return original(*args)

                # test-contract: seam controls the identity read before mutation submission.
                patch.setattr(registry, "_identity_exists", identity)
            elif phase == "append":
                # test-contract: seam holds a submitted durable mutation before its append.
                patch.setattr(store, "_before_committed_mutation", fault)

            async def request():
                result = await registry.NotificationContextRegistry(store).register(_params())
                if phase == "response":
                    await asyncio.to_thread(fault)
                return result

            task = asyncio.create_task(request())
            await await_or_fail(reached.wait(), what=f"reach {phase}")
            if cancel:
                task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError if cancel else OSError):
                await await_or_fail(task, what=f"settle {phase}")
        assert len(_rows(store)) == int(committed)
        await asyncio.to_thread(store.close)
        store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id=ROOT)
        retried = await _register(store)
        assert retried["duplicate"] is committed
        assert len(_rows(store)) == 1
        notice = await asyncio.to_thread(store.append_task_notification, task_id=TASK, command="true", exit_code=0)
        staged = await store.stage_delivery_request(None, None, _select_notification_delivery)
        assert staged.notification_ids == (notice.id,)
        assert registry.claimed_event(staged.notification_message) == {"items": [{
            "correlation_key": "host-event", "work": _params()["work"],
        }]}
        assert await _register(store) == {**retried, "duplicate": True}
    finally:
        release.set()
        if task is not None:
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="drain register")
        await asyncio.to_thread(store.close)


@pytest.mark.asyncio
async def test_observer_cannot_register(tmp_path):
    async with _serve(tmp_path, features=(FEATURE, "serve_observers"), role="observer") as (_, call, capabilities):
        assert FEATURE in capabilities["features"] and METHOD not in capabilities["requests"]
        assert (await call(METHOD, _params()))["error"]["code"] == -32008


@pytest.mark.platform
@pytest.mark.asyncio
async def test_fork_does_not_undo_terminal_staging(tmp_path):
    store = await _new_store(tmp_path)
    try:
        await asyncio.to_thread(_task_catalog, store, [TASK])
        forkpoint = await store.append_message_async(Message(
            MessageRole.USER, [TextContent("fork here")], metadata={"zeta.origin": "user"},
        ))
        notice = await asyncio.to_thread(store.append_task_notification, task_id=TASK, command="true", exit_code=0)
        assert (await store.stage_delivery_request(None, None, _select_notification_delivery)).notification_ids == (notice.id,)
        await store.append_message_fork_async(forkpoint.id)
        assert notice.id not in {ref.id for ref in store.branch_refs()}
        assert await _register(store) == registry.RegistrationRefusal("work_retired")
        assert not _rows(store)
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_registration_writer_and_reload_validate_the_closed_stored_shape(tmp_path):
    from zeta.core.store import ConversationIntegrityError, TranscriptLoadError

    store = await _new_store(tmp_path)
    log = store.session_dir / "conversation.jsonl"
    try:
        await asyncio.to_thread(_task_catalog, store, [TASK])
        await _register(store, ttl_seconds=60)
        row, = _rows(store)
        for corrupt in (
            {"version": True}, {"opaque_extra": 1}, {"ttl_seconds": 61},
            {"expires_at": row["data"]["expires_at"].replace("Z", "+00:00")},
            {"work": {"kind": "background_task", "id": TASK, "session_id": ROOT}},
            {"context": {"data": None, "bytes": 4}},
        ):
            # test-contract: seam attempts a malformed stored append, independently of wire validation.
            with pytest.raises(ConversationIntegrityError, match="invalid payload"):
                await asyncio.to_thread(store._append_row, ROW, {**row["data"], **corrupt})
        assert _rows(store) == [row]
    finally:
        await asyncio.to_thread(store.close)

    row["data"]["version"] = 2
    log.write_text(json.dumps(row) + "\n")
    # test-contract: seam loads raw corrupt bytes without invoking a transcript repair owner.
    with pytest.raises(TranscriptLoadError):
        await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id=ROOT, _read_only=True)
