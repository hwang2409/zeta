from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest

from tests.support.fake_backend import OfflineBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.test_server import _connect, _request
from zeta.agent._delivery_notifications import _select_notification_delivery
from zeta.core.store import ConversationStore
from zeta.core.store import notification_context as registry
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.server import ZetaServer
from zeta.storage_format import StorageFormatError, advance, open_writer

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


async def _register(store, **overrides):
    return await await_or_fail(
        registry.NotificationContextRegistry(store).register(_params(store.session_id, **overrides)),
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
async def test_terminal_timing_uses_root_receipts_not_task_status(tmp_path, state):
    store = await _new_store(tmp_path)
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


@pytest.mark.asyncio
async def test_two_controllers_serialize_and_child_identity_survives(tmp_path):
    store = await _new_store(tmp_path)
    try:
        work = {"kind": "child_run", "id": "root:1"}
        assert await _register(store, work=work) == registry.RegistrationRefusal("work_not_found")
        await store.append_child_run_started_async("root:1", None, None, "test child", "2026-12-15T00:00:00Z")
        other = {"kind": "child_run", "id": "root:2"}
        await store.append_child_run_started_async("root:2", None, None, "test child", "2026-12-15T00:00:00Z")
        first, second = await await_or_fail(asyncio.gather(_register(store, work=work), _register(store, work=work)), what="exact concurrent retries")
        assert sorted([first["duplicate"], second["duplicate"]]) == [False, True]
        assert first["expires_at"] == second["expires_at"]
        results = await await_or_fail(asyncio.gather(
            _register(store, work=other, correlation_key="left"), _register(store, work=other, correlation_key="right"),
        ), what="conflicting concurrent registrations")
        assert sum(isinstance(result, dict) for result in results) == 1
        assert registry.RegistrationRefusal("conflict") in results
        assert len(_rows(store)) == 2
    finally:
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
    with pytest.raises(StorageFormatError, match="newer than writer capability 20"):
        await asyncio.to_thread(open_writer, tmp_path, capability=20)
    store = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id=ROOT)
    now = NOW
    # test-contract: seam advances the registry clock without waiting out the TTL.
    monkeypatch.setattr(registry, "_now", lambda: now)
    try:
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


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize(("phase", "cancel", "committed"), [
    ("identity", True, False), ("identity", False, False),
    ("append", True, True), ("append", False, False),
    ("response", True, True), ("response", False, True),
])
async def test_registration_fault_retries(tmp_path, monkeypatch, phase, cancel, committed):
    store = await _new_store(tmp_path)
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
        assert (await _register(store))["duplicate"] is committed
        assert len(_rows(store)) == 1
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
