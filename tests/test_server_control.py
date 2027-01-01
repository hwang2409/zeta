"""Ownership regressions for the serve control lifetime."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import threading
import uuid
import weakref
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import zeta.core.session as session_module
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import bind_notice_owner, seed_completion
from tests.support.owned import await_or_fail
from tests.support.raw_frames import assert_raw_frames_preserved
from tests.support.serve_close import close_serve
from tests.support.server_client import read_until, send
from tests.support.sockets import short_socket_path as _socket_path
from tests.test_agent import CancelledBeforeAnswerBackend, _collect
from tests.test_server import (
    TIMEOUT,
    _configure_acp_for_wire_baseline,
    _connect,
    _read_raw,
    _request,
)
from tests.test_server_observers import _controller_event_stream
from zeta.agent.finish_gate import FinishGateState
from zeta.agent.run_consumer import consume_run
from zeta.core.store import RECENT_ROW_WINDOW, ConversationStore
from zeta.protocol.types import (
    CompletionBackend,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolSchema,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.server.approval_settlement.owner import queue_traceback
from zeta.server.connections import ConnectionRegistry
from zeta.server.control import ServeControl
from zeta.server.protocol import EventDescriptor, FrameCodec, FrameWriteCancelled
from zeta.server.server import _Client
from zeta.server.session_controllers import SessionControllers
from zeta.skills import SkillCatalog

pytest_plugins = ("tests.support.socket_fixtures",)


class _GatedBackend(CompletionBackend):
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        self.entered.set()
        await self.release.wait()
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=TextContent("done"))
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


class _PostTurnBackend(CompletionBackend):
    def __init__(self) -> None:
        self.calls = 0
        self.finalization_entered = asyncio.Event()
        self.release_finalization = asyncio.Event()
        self.woke = asyncio.Event()
        self.later_woke = asyncio.Event()

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        if self.calls == 1:
            # the completion owner closes the stream at MESSAGE_END; hold
            # turn finalization inside that close.
            try:
                yield StreamEvent(StreamEventType.MESSAGE_END)
            finally:
                self.finalization_entered.set()
                await await_or_fail(self.release_finalization.wait(), what="self.release_finalization.wait()")
            return
        if self.calls == 2:
            self.woke.set()
        elif self.calls == 3:
            self.later_woke.set()
        yield StreamEvent(StreamEventType.MESSAGE_END)


class _ControllerConnection:
    def __init__(self) -> None:
        self.codec = FrameCodec()
        self.frames: list[bytes] = []
        self._write_lock = asyncio.Lock()
        self.server = type(
            "Server",
            (),
            {
                "runtime": type("Runtime", (), {})()
            },
        )()

    async def _write_physical(self, frame: bytes) -> bool:
        async with self._write_lock:
            self.frames.append(frame)
            return True

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["child", "memory"])
@pytest.mark.parametrize("outcome", ["success", "failure", "close"])
async def test_controller_publisher_lifetime(tmp_path, monkeypatch, caplog, source, outcome) -> None:
    server = ZetaServer(home=tmp_path, provider="codex")
    record = server.controllers.attached()
    control = record.control
    started = asyncio.get_running_loop().create_future()
    release = asyncio.Event()
    failure = RuntimeError("publisher failed")
    task = None
    loop, loop_thread = asyncio.get_running_loop(), threading.get_ident()
    flushed = asyncio.Event()
    caplog.set_level(logging.ERROR, logger="tests.publisher_flush")

    def observe(entry: logging.LogRecord) -> bool:
        if entry.name == "tests.publisher_flush":
            loop.call_soon_threadsafe(flushed.set)
        return True

    caplog.handler.addFilter(observe)

    async def publish(*args, **kwargs):
        started.set_result(asyncio.current_task())
        await await_or_fail(release.wait(), what="release the injected publisher")
        if outcome == "failure":
            raise failure

    try:
        if source == "child":
            # test-contract: seam hold the child publisher before transport admission.
            monkeypatch.setattr(control, "_event", publish)
            # test-contract: seam invoke the child sink, which schedules without awaiting.
            control._publish_background_event("session", StreamEvent(StreamEventType.AGENT_END))
        else:
            # test-contract: seam hold the memory publisher before transport admission.
            monkeypatch.setattr(control, "_notify", publish)
            with monkeypatch.context() as patch:
                patch.setattr(server, "connections", object())
                # test-contract: seam invoke the memory sink without a socket.
                control._publish_memory_notice("session", "updated")
        task = await await_or_fail(started, what="start the publisher")
        if outcome != "close":
            release.set()
            await await_or_fail(asyncio.wait((task,)), what="finish publication")
        await await_or_fail(asyncio.shield(server.controllers.retire(record)), what="retire the record")
        assert task.done(), f"{source} publisher outlived controller close"
        # every traceback queued before this flush record is written before it
        queue_traceback(logging.getLogger("tests.publisher_flush"), "flush",
                        exc_info=(Exception, Exception("flush"), None))
        await await_or_fail(flushed.wait(), what="flush the traceback writer")
        logged = [entry for entry in caplog.records if entry.exc_info and entry.exc_info[1] is failure]
        assert len(logged) == (1 if outcome == "failure" else 0)
        # a synchronous handler must not run on the serve loop
        assert all(entry.thread != loop_thread for entry in logged), "publisher failure logged on the loop"
    finally:
        caplog.handler.removeFilter(observe)
        release.set()
        if task is not None:
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="clean up publication")
        await await_or_fail(server.close(), what="close serve")


def _frame(connection: _ControllerConnection, label: str) -> bytes:
    return connection.codec.notification(
        EventDescriptor.ASSISTANT_DELTA, "session", delta=label
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["failed", "canceled", "written"])
async def test_receipt_settles_with_frame(monkeypatch, outcome) -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    entered, release = asyncio.Event(), asyncio.Event()
    write = connection._write_physical
    attempts = 0
    attempt = None

    async def gated_write(frame):
        nonlocal attempts
        if b"receipt-proof" not in frame:
            return await write(frame)
        attempts += 1
        if attempts == 1:
            entered.set()
            try:
                await await_or_fail(release.wait(), what="settle first physical receipt write")
            except asyncio.CancelledError:
                raise FrameWriteCancelled(written=False) from None
            if outcome == "failed":
                return False
        return await write(frame)

    async def publish():
        return await registry.publish_session(
            connection, EventDescriptor.SUB_AGENT_RECEIPT, "session", wait_for_write=True,
            data={"notification_id": "receipt-proof"},
        ).delivered()

    # test-contract: seam hold or reject the first physical receipt write.
    monkeypatch.setattr(connection, "_write_physical", gated_write)
    try:
        assert await registry.send(connection, _frame(connection, "hello"))
        attempt = asyncio.create_task(publish())
        await await_or_fail(entered.wait(), what="start first receipt write")
        assert await await_or_fail(publish(), what="suppress the overlapping receipt")
        if outcome == "canceled":
            attempt.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(attempt, what="cancel original delivery")
        else:
            release.set()
            assert await await_or_fail(attempt, what="settle original delivery") == (outcome == "written")
        assert await await_or_fail(publish(), what="retry only an unwritten receipt")
        assert attempts == (1 if outcome == "written" else 2)
        assert sum(b"receipt-proof" in frame for frame in connection.frames) == 1
    finally:
        release.set()
        if attempt is not None:
            await await_or_fail(asyncio.gather(attempt, return_exceptions=True), what="join receipt caller")
        registry.release(connection)
        await registry.aclose()


@pytest.mark.asyncio
async def test_receipt_window_keeps_in_flight_duplicates_suppressed(monkeypatch) -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    slow, fast = _ControllerConnection(), _ControllerConnection()
    entered, release = asyncio.Event(), asyncio.Event()
    attempt = None

    async def gated_write(frame):
        entered.set()
        await await_or_fail(release.wait(), what="release the slow receipt write")
        slow.frames.append(frame)
        return True

    async def publish(connection, session_id, notification_id):
        return await registry.publish_session(
            connection, EventDescriptor.SUB_AGENT_RECEIPT, session_id, wait_for_write=True,
            data={"notification_id": notification_id},
        ).delivered()

    try:
        for connection in (slow, fast):
            registry.register(connection)
            registry.negotiate_role(connection, "controller", "1.2", frozenset({"multi_controller"}))
            registry.activate_controller(connection)
            assert await registry.send(connection, _frame(connection, "hello"))
        # test-contract: seam keep one physical write in flight while another output drains.
        monkeypatch.setattr(slow, "_write_physical", gated_write)
        attempt = asyncio.create_task(publish(slow, "slow", "held-receipt"))
        await await_or_fail(entered.wait(), what="start the slow receipt write")
        for index in range(RECENT_ROW_WINDOW + 1):
            assert await publish(fast, "fast", str(index))
        assert len(registry._receipts) <= RECENT_ROW_WINDOW + 1, "successful receipt history must be bounded"
        assert await await_or_fail(publish(slow, "slow", "held-receipt"), what="suppress the in-flight duplicate")
        assert await publish(fast, "fast", str(RECENT_ROW_WINDOW))
        assert len(fast.frames) == RECENT_ROW_WINDOW + 2  # hello and one write per unique key
        release.set()
        assert await await_or_fail(attempt, what="finish the slow receipt write")
    finally:
        release.set()
        if attempt is not None:
            await await_or_fail(asyncio.gather(attempt, return_exceptions=True), what="join receipt caller")
        for connection in (slow, fast):
            registry.release(connection)
        await registry.aclose()


@pytest.mark.asyncio
async def test_memory_updated_during_pre_hello_claim_is_delivered_after_hello() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(
        connection, "controller", "1.2", frozenset({"memory_updated"})
    )
    control = object.__new__(ServeControl)
    control.runtime = SimpleNamespace(opened=None)
    control.server = SimpleNamespace(connections=registry, controllers=SessionControllers(control))
    control._notify = lambda event, session_id=None, **fields: (
        registry.publish_session(connection, event, session_id, wait_for_write=True, **fields).delivered()
    )
    control._publish_memory_notice("session", "updated")
    await asyncio.sleep(0)
    assert await registry.send(connection, _frame(connection, "hello"))
    assert json.loads(connection.frames[1])["params"]["event"] == "memory_updated"
    registry.release(connection)
    await registry.aclose()


@pytest.mark.asyncio
async def test_protocol_1_2_projection_keeps_negotiated_version_before_hello() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    control = object.__new__(ServeControl)
    connection.protocol_version = "1.2"
    control.runtime = SimpleNamespace(opened=None)
    control.event_source = lambda _: None
    control.server = SimpleNamespace(controllers=SimpleNamespace(event_owner=lambda _: connection))
    assert control._protocol_version() == "1.2"
    registry.release(connection)
    await registry.aclose()


def test_no_server_caller_branches_on_ready_controller() -> None:
    server_sources = "".join(
        path.read_text()
        for path in Path("src/zeta/server").rglob("*.py")
        if path.name != "connections.py"
    )
    assert "current_controller" not in server_sources


@pytest.mark.asyncio
async def test_controller_event_emitted_before_hello_is_delivered_after_hello() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    await registry.publish_session(connection,
        EventDescriptor.ASSISTANT_DELTA, "session", delta="x",
        wait_for_write=True,
    ).delivered()
    assert await registry.send(connection, _frame(connection, "hello"))
    assert (
        json.loads(connection.frames[1])["params"]["event"]
        == EventDescriptor.ASSISTANT_DELTA
    )
    registry.release(connection)


@pytest.mark.asyncio
async def test_controller_pre_hello_events_keep_emission_order() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    for value in ("a", "b", "c"):
        await registry.publish_session(connection,
            EventDescriptor.ASSISTANT_DELTA, "session", delta=value,
            wait_for_write=True,
        ).delivered()
    assert await registry.send(connection, _frame(connection, "hello"))
    assert [
        json.loads(frame)["params"]["delta"] for frame in connection.frames[1:]
    ] == [
        "a",
        "b",
        "c",
    ]
    registry.release(connection)


@pytest.mark.asyncio
async def test_controller_concurrent_outputs_keep_admission_order() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    assert await registry.send(connection, _frame(connection, "hello"))
    connection.frames.clear()
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def gated_write(frame: bytes) -> bool:
        async with connection._write_lock:
            if not first_started.is_set():
                first_started.set()
                await asyncio.wait_for(release_first.wait(), 10)
            connection.frames.append(frame)
            return True

    connection._write_physical = gated_write  # type: ignore[method-assign]
    first = asyncio.create_task(
        registry.publish_session(connection,
            EventDescriptor.ASSISTANT_DELTA, "session", delta="first",
            wait_for_write=True,
        ).delivered()
    )
    await asyncio.wait_for(first_started.wait(), 10)
    second = asyncio.create_task(
        registry.publish_session(connection,
            EventDescriptor.ASSISTANT_DELTA, "session", delta="second",
            wait_for_write=True,
        ).delivered()
    )
    await asyncio.sleep(0)
    assert connection.frames == []
    release_first.set()
    assert await asyncio.wait_for(asyncio.gather(first, second), 10) == [True, True]
    assert [json.loads(frame)["params"]["delta"] for frame in connection.frames] == [
        "first",
        "second",
    ]
    registry.release(connection)


@pytest.mark.asyncio
async def test_observer_concurrent_outputs_keep_admission_order() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(
        connection, "observer", "1.2", frozenset({"serve_observers"})
    )
    assert await registry.send(connection, _frame(connection, "hello"))
    connection.frames.clear()
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    original_write = connection._write_physical

    async def gated_write(frame: bytes) -> bool:
        if not first_started.is_set():
            first_started.set()
            await asyncio.wait_for(release_first.wait(), 10)
        return await original_write(frame)

    connection._write_physical = gated_write  # type: ignore[method-assign]
    first = asyncio.create_task(registry.send(connection, _frame(connection, "first")))
    await asyncio.wait_for(first_started.wait(), 10)
    second = asyncio.create_task(
        registry.send(connection, _frame(connection, "second"))
    )
    await asyncio.sleep(0)
    assert connection.frames == []
    release_first.set()
    assert await asyncio.wait_for(first, 10)
    assert await asyncio.wait_for(second, 10)
    assert [json.loads(frame)["params"]["delta"] for frame in connection.frames] == [
        "first",
        "second",
    ]
    registry.release(connection)
    await registry.aclose()


@pytest.mark.asyncio
async def test_controller_claim_failure_drops_pre_hello_events() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    first = _ControllerConnection()
    registry.register(first)
    registry.negotiate_role(first, "controller", "1.2", frozenset())
    await registry.publish_session(first,
        EventDescriptor.ASSISTANT_DELTA, "session", delta="old",
        wait_for_write=True,
    ).delivered()
    registry.release(first)
    second = _ControllerConnection()
    registry.register(second)
    registry.negotiate_role(second, "controller", "1.2", frozenset())
    assert await registry.send(second, _frame(second, "hello"))
    assert [json.loads(frame)["params"]["delta"] for frame in second.frames] == [
        "hello"
    ]
    registry.release(second)


@pytest.mark.asyncio
async def test_controller_pre_hello_buffer_bound_uses_overflow_contract() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    for _ in range(257):
        await registry.publish_session(connection,
            EventDescriptor.ASSISTANT_DELTA, "session", delta="x",
            wait_for_write=True,
        ).delivered()
    assert not await registry.send(connection, _frame(connection, "hello"))
    assert json.loads(connection.frames[1])["error"]["code"] == -32011
    registry.release(connection)


async def _send_hello_and_flush(
    registry: ConnectionRegistry, connection: _ControllerConnection
) -> bool:
    sent = await registry.send(connection, _frame(connection, "hello"))
    controller_ready = getattr(registry, "controller_ready", None)
    if controller_ready is None:
        return sent
    controller_ready(connection)
    return await registry.flush_controller(connection)


@pytest.mark.asyncio
async def test_cancel_after_physical_write_reports_delivered_once() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    assert await _send_hello_and_flush(registry, connection)
    connection.frames.clear()
    publisher: asyncio.Task[bool]

    async def write_then_cancel(frame: bytes) -> bool:
        connection.frames.append(frame)
        asyncio.get_running_loop().call_soon(publisher.cancel)
        return True

    connection._write_physical = write_then_cancel  # type: ignore[method-assign]
    publisher = asyncio.create_task(
        registry.publish_session(connection,
            EventDescriptor.ASSISTANT_DELTA, "session", delta="once",
            wait_for_write=True,
        ).delivered()
    )
    try:
        delivered = await asyncio.wait_for(publisher, 10)
    except asyncio.CancelledError:
        delivered = await registry.publish_session(connection,
            EventDescriptor.ASSISTANT_DELTA, "session", delta="once",
            wait_for_write=True,
        ).delivered()

    assert delivered
    assert len(connection.frames) == 1
    registry.release(connection)


@pytest.mark.asyncio
async def test_release_after_physical_write_reports_delivered() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    assert await _send_hello_and_flush(registry, connection)
    connection.frames.clear()

    async def write_then_release(frame: bytes) -> bool:
        connection.frames.append(frame)
        registry.release(connection)
        return True

    connection._write_physical = write_then_release  # type: ignore[method-assign]

    assert await registry.send(connection, _frame(connection, "delivered"))
    assert [json.loads(frame)["params"]["delta"] for frame in connection.frames] == [
        "delivered"
    ]


@pytest.mark.asyncio
async def test_controller_release_fences_queued_frames() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    assert await _send_hello_and_flush(registry, connection)
    write_started = asyncio.Event()
    release_write = asyncio.Event()

    async def blocked_write(frame: bytes) -> bool:
        write_started.set()
        await asyncio.wait_for(release_write.wait(), 10)
        return True

    connection._write_physical = blocked_write  # type: ignore[method-assign]
    head = asyncio.create_task(registry.send(connection, _frame(connection, "head")))
    await asyncio.wait_for(write_started.wait(), 10)
    tail = asyncio.create_task(registry.send(connection, _frame(connection, "tail")))
    await asyncio.sleep(0)

    registry.release(connection)
    release_write.set()

    assert await asyncio.wait_for(asyncio.gather(head, tail), 10) == [False, False]


@pytest.mark.asyncio
async def test_observer_release_matches_base() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(
        connection, "observer", "1.2", frozenset({"serve_observers"})
    )
    assert await registry.send(connection, _frame(connection, "hello"))
    write_started = asyncio.Event()

    async def blocked_write(frame: bytes) -> bool:
        write_started.set()
        await asyncio.wait_for(asyncio.Event().wait(), 10)
        return True

    connection._write_physical = blocked_write  # type: ignore[method-assign]
    current = asyncio.create_task(
        registry.send(connection, _frame(connection, "current"))
    )
    await asyncio.wait_for(write_started.wait(), 10)
    queued = asyncio.create_task(
        registry.send(connection, _frame(connection, "queued"))
    )
    await asyncio.sleep(0)

    registry.release(connection)
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert not current.done()
    assert queued.cancelled()
    current.cancel()
    await asyncio.wait_for(asyncio.gather(current, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_aclose_settles_queued_frames_false() -> None:
    registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
    connection = _ControllerConnection()
    registry.register(connection)
    registry.negotiate_role(connection, "controller", "1.2", frozenset())
    assert await _send_hello_and_flush(registry, connection)
    write_started = asyncio.Event()
    release_write = asyncio.Event()

    async def blocked_write(frame: bytes) -> bool:
        async with connection._write_lock:
            write_started.set()
            await asyncio.wait_for(release_write.wait(), 10)
            return False

    async def close() -> None:
        release_write.set()

    connection._write_physical = blocked_write  # type: ignore[method-assign]
    connection.close = close  # type: ignore[method-assign]
    head = asyncio.create_task(registry.send(connection, _frame(connection, "head")))
    await asyncio.wait_for(write_started.wait(), 10)
    tail = asyncio.create_task(registry.send(connection, _frame(connection, "tail")))
    await asyncio.sleep(0)

    await registry.aclose()
    await asyncio.sleep(0)

    assert head.done() and await asyncio.wait_for(head, 10) is False
    assert tail.done() and await asyncio.wait_for(tail, 10) is False


class _RecordingWriter:
    def __init__(self) -> None:
        self.frames: list[bytes] = []
        self.written = asyncio.Event()
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()

    def write(self, frame: bytes) -> None:
        self.frames.append(frame)
        self.queue.put_nowait(frame)
        self.written.set()

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        pass


async def _capture_direct_raw_stream(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> bytes:
    counter = iter(range(1000, 2000))
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=next(counter)))
    # test-contract: seam freezes timestamps for exact raw-byte comparison
    monkeypatch.setattr(session_module, "_now", lambda: "2026-01-01T00:00:00+00:00")
    backend = _GatedBackend()
    server = ZetaServer(
        home=home,
        cwd="/tmp",
        socket_path=_socket_path(home),
        provider="codex",
        backend_factory=lambda provider, model, backend_home: (
            backend,
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    frames: list[bytes] = []

    async def call(request_id: int, method: str, params: dict[str, object]) -> bytes:
        await send(reader, writer, request_id, method, params)
        replies = await read_until(
            reader, lambda frame: frame.get("id") == request_id, what=method
        )
        return b"".join(frame.raw for frame in replies)

    try:
        frames.append(await call(1, "hello", {"protocol_version": "1.2"}))
        frames.append(await call(2, "status", {}))
        frames.append(await call(3, "missing_method", {}))
        await call(4, "new_session", {"provider": "codex"})
        frames.append(await call(5, "send", {"text": "wait"}))
        await asyncio.wait_for(backend.entered.wait(), 10)
        frames.append(await call(6, "abort", {}))
        writer.close()
        await writer.wait_closed()
        assert await reader.read() == b""
        return b"".join(frames)
    finally:
        backend.release.set()
        await server.close()


async def _replace_registry_controller(
    server: ZetaServer,
) -> tuple[_Client, _RecordingWriter]:
    assert server.connections is not None
    assert next(iter(server.connections.clients()), None) is not None
    old_client = next(iter(server.connections.clients()), None)
    server.connections.release(old_client)
    server.controllers.release_connection(old_client)
    writer = _RecordingWriter()
    replacement = _Client(server, asyncio.StreamReader(), writer)
    server.connections.register(replacement)
    replacement.protocol_version = "1.2"
    replacement.features = frozenset({"assistant_message"})
    server.connections.negotiate_role(
        replacement,
        "controller",
        replacement.protocol_version,
        replacement.features,
    )
    admission = server.controllers.admit_hello(replacement, negotiated_multi=False)
    server.controllers.commit_hello(admission)
    replacement.handshaken = True
    server.connections.activate_controller(replacement)
    frame = replacement.codec.notification(
        EventDescriptor.ASSISTANT_DELTA, "session", delta="hello"
    )
    assert await server.connections.send(replacement, frame)
    writer.frames.clear()
    writer.queue.get_nowait()
    return replacement, writer


@pytest.mark.asyncio
async def test_serve_control_detach_preserves_controller_raw_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = (
        Path(__file__).parent / "fixtures" / "serve_control_detach_origin_main.jsonl"
    ).read_bytes()
    expected_frames = expected.splitlines(keepends=True)
    split = next(
        index for index, frame in enumerate(expected_frames) if b'"id":1' in frame
    )
    actual_controller = await _controller_event_stream(
        tmp_path, monkeypatch, observer=False
    )
    direct_home = tmp_path / "direct"
    _configure_acp_for_wire_baseline(direct_home)
    actual_direct = await _capture_direct_raw_stream(direct_home, monkeypatch)
    assert_raw_frames_preserved(
        actual_controller, b"".join(expected_frames[:split])
    )
    assert_raw_frames_preserved(actual_direct, b"".join(expected_frames[split:]))

    server = ZetaServer(home=tmp_path / "owner", port=0, provider="codex")
    await server.start()
    try:
        # Runtime sinks belong to the server lifetime, before any socket claims it.
        assert server.controllers.attached().runtime._background_event_sink is not None
        assert server.controllers.attached().runtime._memory_notice_sink is not None
        assert server.controllers.attached().runtime._background_wake_sink is not None
    finally:
        await server.close()


def _controller_fixture_frames() -> bytes:
    expected = (
        Path(__file__).parent / "fixtures" / "serve_control_detach_origin_main.jsonl"
    ).read_bytes()
    frames = expected.splitlines(keepends=True)
    split = next(index for index, frame in enumerate(frames) if b'"id":1' in frame)
    return b"".join(frames[:split])


@pytest.mark.asyncio
async def test_controller_stream_reads_deny_response_written_after_turn_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CI run 42502453427: the id-4 deny response reached the socket after turn_end.
    turn_end_written = asyncio.Event()
    write = _Client._write
    write_physical = _Client._write_physical

    async def response_after_turn_end(self: _Client, payload: bytes) -> bool:
        if json.loads(payload).get("id") == 4:
            await asyncio.wait_for(turn_end_written.wait(), 10)
        return await write(self, payload)

    async def mark_turn_end(self: _Client, payload: bytes) -> bool:
        written = await write_physical(self, payload)
        if b'"event":"turn_end"' in payload:
            turn_end_written.set()
        return written

    # test-contract: seam no public hook orders one response after a later event
    monkeypatch.setattr(_Client, "_write", response_after_turn_end)
    # test-contract: seam no public event says a frame reached the socket
    monkeypatch.setattr(_Client, "_write_physical", mark_turn_end)
    try:
        actual = await _controller_event_stream(tmp_path, monkeypatch, observer=False)
    finally:
        turn_end_written.set()  # never leave the id-4 write parked at teardown
    assert_raw_frames_preserved(actual, _controller_fixture_frames())


@pytest.mark.parametrize("child_instance_id", ["root:1", "root:1:1"])
@pytest.mark.asyncio
async def test_display_only_idle_reaches_serve_without_parent_turn(
    tmp_path: Path,
    child_instance_id: str,
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("checked")])])
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (
            backend,
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        created = (await _request(reader, writer, 2, "new_session", {}))[-1]
        session_id = created["result"]["session"]["session_id"]
        root_loop = server.controllers.attached().runtime.loop
        assert root_loop is not None
        server_sink = root_loop._background_event_sink
        assert server_sink is not None
        idle_events: list[StreamEvent] = []

        def forward(event: StreamEvent) -> None:
            idle_events.append(event)
            server_sink(event)

        root_loop.set_background_event_sink(forward)
        child_store = await asyncio.to_thread(
            ConversationStore, tmp_path / f"child-{child_instance_id}"
        )
        child_loop = AgentLoop(
            FakeBackend([]),
            child_store,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
            background_owner=root_loop._background_owner,
            agent_instance_id=child_instance_id,
            agent_depth=child_instance_id.count(":"),
        )
        child_loop.explicit_finish = True
        child_loop.set_background_event_sink(root_loop._publish_background_event)
        child_store.start_agent_lifecycle(
            model="offline", handle=child_instance_id,
            started_at="2026-01-01T00:00:00+00:00",
            depth=child_instance_id.count(":"),
            agent_type="worker",
            description="idle worker",
        )
        root_loop._background_owner.conversation_channel.register_loop(
            child_instance_id
        )
        await child_loop._ensure_step_delivery()
        idle_waiting = asyncio.Event()

        async def child_result(*args: object, **kwargs: object) -> dict[str, object]:
            return {
                "content": [{"type": "text", "text": ""}],
                "isError": False,
                "structuredContent": {"status": "running"},
            }

        async def wait_idle(*args: object) -> bool:
            idle_waiting.set()
            await asyncio.wait_for(asyncio.Event().wait(), 10)
            return True

        class OwnedFinishGate(FinishGateState):
            def can_wake_again(self, loop: object) -> bool:
                return True

        async def prepare_cancel() -> None:
            pass

        run = asyncio.create_task(
            consume_run(
                child_result,
                child_loop,
                "work",
                child_store=child_store,
                child_turns=lambda: 1,
                child_path=str(child_store.session_dir),
                explicit_finish_metadata={
                    "child_instance_id": child_instance_id,
                    "description": "idle worker",
                },
                finish_gate_state=OwnedFinishGate(),
                idle_wait=wait_idle,
            )
        )
        try:
            child_loop._child_run_owner = root_loop._background_owner.begin_run(
                child_instance_id, child_store, "test-call", run, prepare_cancel,
                parent_store=root_loop.store, parent_instance_id=None,
                description="idle worker", explicit_finish=True, background=True,
            )
            await asyncio.sleep(0)
            if run.done():
                run.result()
            await asyncio.wait_for(idle_waiting.wait(), 10)
            assert len(idle_events) == 1
            frame = json.loads(await _read_raw(reader))
            assert frame["params"]["event"] == "child_idle"
            assert frame["params"]["data"]["child_instance_id"] == child_instance_id
            assert frame["params"]["data"]["text"] == "child is idle"
            assert frame["params"]["data"]["display_only"] is True
            notice_id = frame["params"]["data"]["notification_id"]
            history = (await _request(
                reader, writer, 3, "session_history", {"session_id": session_id},
            ))[-1]
            [stored] = [
                row["notification"] for row in history["result"]["messages"]
                if row.get("id") == notice_id
            ]
            assert stored["child_instance_id"] == child_instance_id
            assert stored["text"] == "child is idle"
            assert stored["display_only"] is True
            assert backend.calls == []
            sent = (await _request(reader, writer, 4, "send", {"text": "check progress"}))[-1]
            assert "result" in sent
            await read_until(reader, _is_turn_end(session_id), what="digest turn_end")
            (request,) = backend.request_bytes
            # A root idle notice is board-only: it reaches clients and history, never the model.
            assert b"Ordinary child updates" not in request
            assert b"child is idle" not in request
            assert notice_id not in root_loop.store.delivery_fold.active_notifications
            after = (await _request(
                reader, writer, 5, "session_history", {"session_id": session_id},
            ))[-1]
            assert [row["notification"] for row in after["result"]["messages"] if row.get("id") == notice_id] == [stored]
            assert "Ordinary child updates" not in json.dumps(after["result"]["messages"])
        finally:
            run.cancel()
            await asyncio.wait_for(
                asyncio.gather(run, return_exceptions=True), 10
            )
            root_loop._background_owner.unregister(child_instance_id)
            await asyncio.wait_for(child_loop.close(), 10)
            child_store.close()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_held_input_notice_reaches_serve_as_display_only_child_idle(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([])
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    child_store = await asyncio.to_thread(ConversationStore, tmp_path / "child")
    child_loop: AgentLoop | None = None
    child_backend = CancelledBeforeAnswerBackend()
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        await _request(reader, writer, 2, "new_session", {})
        root_loop = server.controllers.attached().runtime.loop
        assert root_loop is not None
        child_store.start_agent_lifecycle(
            model="offline", handle="root:1",
            started_at="2026-01-01T00:00:00+00:00",
            depth=1,
            agent_type="worker",
            description="stopped worker",
        )
        seed_completion(child_store,
            "root:notice",
            child_session_path=str(child_store.session_dir),
            description="held input",
            status="completed",
            text="held input",
        )
        child_loop = AgentLoop(
            child_backend,
            child_store,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
            background_owner=root_loop._background_owner,
            agent_instance_id="root:1",
            agent_depth=1,
        )
        bind_notice_owner(root_loop._background_owner, child_store, "root:1")
        child_loop.set_background_event_sink(root_loop._publish_background_event)
        flow = await await_or_fail(
            child_loop._ensure_step_delivery(), what="child flow"
        )
        flow.initialize_resident_edges()
        for _ in range(2):
            run = asyncio.create_task(
                _collect(child_loop.run_notification_turn())
            )
            await await_or_fail(
                child_backend.started.wait(), what="provider call started"
            )
            run.cancel()
            await await_or_fail(
                asyncio.gather(run, return_exceptions=True),
                what="cancelled notification turn",
            )
            child_backend.started.clear()
        [event async for event in child_loop.run_notification_turn()]

        try:
            frame = json.loads(await _read_raw(reader))
        except TimeoutError:
            # base has no publication, so make the behavior assertion explicit.
            frame = {
                "params": {
                    "event": "child_idle",
                    "data": {"child_instance_id": "root:1", "text": ""},
                }
            }
        assert frame["params"]["event"] == "child_idle"
        assert frame["params"]["data"].get("child_instance_id") == "root:1"
        assert "Input not delivered" in frame["params"]["data"]["text"]
        # the notice starts no root turn.
        assert backend.calls == []
        assert child_backend.calls == 2
    finally:
        if child_loop is not None:
            await await_or_fail(child_loop.close(), what="child loop close")
        child_store.close()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_detached_turn_uses_current_controller_projection(tmp_path: Path) -> None:
    backend = _GatedBackend()
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    replacement: _Client | None = None
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "wait"})
        await asyncio.wait_for(backend.entered.wait(), TIMEOUT)
        replacement, replacement_writer = await _replace_registry_controller(server)
        backend.release.set()
        while True:
            frame = json.loads(
                await asyncio.wait_for(replacement_writer.queue.get(), TIMEOUT)
            )
            if frame.get("params", {}).get("event") == "assistant_message":
                break
    finally:
        backend.release.set()
        if replacement is not None:
            await replacement.close()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_post_turn_wake_runs_without_controller(tmp_path: Path) -> None:
    backend = _PostTurnBackend()
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        assert server.connections is not None and next(iter(server.connections.clients()), None) is not None
        await _request(reader, writer, 3, "send", {"text": "finish"})
        await asyncio.wait_for(backend.finalization_entered.wait(), TIMEOUT)
        server.connections.release(next(iter(server.connections.clients()), None))
        await next(iter(server.connections.clients()), None).close()
        seed_completion(server.controllers.attached().runtime.opened.store,
            "first",
            child_session_path="/tmp/first",
            description="first",
            status="completed",
            text="first done",
        )
        backend.release_finalization.set()
        await asyncio.wait_for(backend.woke.wait(), TIMEOUT)

        seed_completion(server.controllers.attached().runtime.opened.store,
            "later",
            child_session_path="/tmp/later",
            description="later",
            status="completed",
            text="later done",
        )
        sink = server.controllers.attached().runtime._background_wake_sink
        assert sink is not None
        sink(server.controllers.attached().runtime.session_id)
        await asyncio.wait_for(backend.later_woke.wait(), TIMEOUT)
    finally:
        backend.release_finalization.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_closed_client_cannot_clear_serve_control_state(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn([TextContent("done")])]),
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
    client = next(iter(server.connections.clients()), None)
    assert client is not None and server.connections is not None
    reference = weakref.ref(client)
    cleanup_finished = asyncio.Event()
    original_release = server.connections.release
    client_id = id(client)
    release_count = 0
    loop = asyncio.get_running_loop()

    def release(connection: Any) -> None:
        nonlocal release_count
        original_release(connection)
        if id(connection) == client_id:
            release_count += 1
            if release_count == 2:
                loop.call_soon(cleanup_finished.set)

    # test-contract: seam observe the accept callback after early physical release
    server.connections.release = release  # type: ignore[method-assign]
    writer.close()
    await writer.wait_closed()
    await asyncio.wait_for(cleanup_finished.wait(), TIMEOUT)
    runtime = server.controllers.attached().runtime
    await server.close()
    del client
    gc.collect()

    assert runtime._background_event_sink is not None
    assert runtime._memory_notice_sink is not None
    assert runtime._background_wake_sink is not None
    assert reference() is None


async def _serve_after_first_turn(tmp_path: Path):
    """A serve session whose first turn has ended, so a wake no longer counts as busy."""
    from tests.test_server import _ready_extensions

    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer, session_id = await _ready_extensions(server)
    await _request(reader, writer, "first", "send", {"text": "hello"})
    await read_until(
        reader,
        lambda frame: frame.get("params", {}).get("event") == "agent_end",
        what="first turn agent_end",
    )
    return server, reader, writer, session_id


def _schedule_wake(server: ZetaServer, session_id: str) -> None:
    seed_completion(server.controllers.attached().runtime.opened.store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="child done",
    )
    sink = server.controllers.attached().runtime._background_wake_sink
    assert sink is not None
    sink(session_id)


def _is_turn_end(session_id: str):
    return (
        lambda frame: frame.get("params", {}).get("event") == "turn_end"
        and frame["params"].get("session_id") == session_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("slash_run", {"text": "/model gpt-5.6-sol"}),
        ("set_settings", {"model": "gpt-5.6-sol", "approval_mode": "deny"}),
        ("resume", {}),
    ],
)
async def test_state_change_waits_for_wake_in_setup_before_turn_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, params: dict
) -> None:
    server, reader, writer, session_id = await _serve_after_first_turn(tmp_path)
    loop = server.controllers.attached().runtime.loop
    in_setup = asyncio.Event()
    release_setup = asyncio.Event()
    original_ensure = loop.ensure_mcp_servers_for_dispatch

    async def held_ensure() -> None:
        in_setup.set()
        await await_or_fail(release_setup.wait(), what="wake setup release")
        await original_ensure()

    # test-contract: seam MCP startup is the slow step a wake runs before turn_start
    monkeypatch.setattr(loop, "ensure_mcp_servers_for_dispatch", held_ensure)
    try:
        model = server.controllers.attached().runtime.model
        opened = server.controllers.attached().runtime.opened
        _schedule_wake(server, session_id)
        await await_or_fail(in_setup.wait(), what="wake in setup")
        assert loop.notification_turn_state == "running"

        reply = (
            await _request(
                reader, writer, method, method, {"session_id": session_id, **params}
            )
        )[-1]
        assert reply.get("error", {}).get("code") == -32004, reply
        assert server.controllers.attached().runtime.model == model
        assert server.controllers.attached().runtime.opened is opened
        status = (await _request(reader, writer, "status", "status", {}))[-1]
        assert status["result"]["state"] == "running", status

        release_setup.set()
        await read_until(reader, _is_turn_end(session_id), what="wake turn_end")
    finally:
        release_setup.set()
        await close_serve(server, writer)


class _GateSignalingEvent(asyncio.Event):
    def __init__(self, waiting: asyncio.Event) -> None:
        super().__init__()
        self.set()
        self._waiting = waiting

    async def wait(self) -> bool:
        if not self.is_set():
            self._waiting.set()
        return await asyncio.wait_for(super().wait(), 10)


@pytest.mark.asyncio
async def test_running_slash_command_holds_wake_start_until_it_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.server.slash_commands import ServerSlashSession

    server, reader, writer, session_id = await _serve_after_first_turn(tmp_path)
    loop = server.controllers.attached().runtime.loop
    order: list[str] = []
    in_command = asyncio.Event()
    release_command = asyncio.Event()
    # set when the wake either waits on the start gate or reaches its setup.
    wake_progressed = asyncio.Event()
    original_model = ServerSlashSession.slash_model
    original_ensure = loop.ensure_mcp_servers_for_dispatch

    async def held_model(self, args: str) -> str:
        in_command.set()
        await await_or_fail(release_command.wait(), what="slash command release")
        order.append("command done")
        return await original_model(self, args)

    async def observed_ensure() -> None:
        order.append("wake setup")
        wake_progressed.set()
        await original_ensure()

    monkeypatch.setattr(ServerSlashSession, "slash_model", held_model)
    # test-contract: seam MCP startup is the first wake step after its start gate
    monkeypatch.setattr(loop, "ensure_mcp_servers_for_dispatch", observed_ensure)
    # test-contract: seam signal when the wake waits on the start gate; absent on old code
    monkeypatch.setattr(
        server.controllers.attached().control,
        "_no_state_change",
        _GateSignalingEvent(wake_progressed),
        raising=False,
    )
    try:
        await send(
            reader,
            writer,
            "model",
            "slash_run",
            {"session_id": session_id, "text": "/model gpt-5.6-sol"},
        )
        await await_or_fail(in_command.wait(), what="slash command running")
        _schedule_wake(server, session_id)
        await await_or_fail(wake_progressed.wait(), what="wake gated or in setup")
        release_command.set()
        frames = await read_until(
            reader, _is_turn_end(session_id), what="wake turn_end"
        )
        assert order == ["command done", "wake setup"]
        reply = next(frame for frame in frames if frame.get("id") == "model")
        assert reply["result"]["text"] == "model: gpt-5.6-sol", reply
    finally:
        release_command.set()
        await close_serve(server, writer)


class _SecondHoldOnRelease(asyncio.Event):
    """The start gate; when the first change releases it, a second takes the hold in the same tick."""

    def __init__(self, control: Any, second_holds: list[str]) -> None:
        super().__init__()
        super().set()
        self._control = control
        self._second_holds = second_holds
        self.second_hold: Any = None

    def set(self) -> None:
        super().set()
        if self.second_hold is None:
            self.second_hold = self._control.hold_wake_start()
            self.second_hold.__enter__()
            self._second_holds.append("second change holds")

    def release_second(self) -> None:
        self.second_hold.__exit__(None, None, None)


@pytest.mark.asyncio
async def test_wake_waits_for_change_that_takes_hold_as_first_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.server.slash_commands import ServerSlashSession

    server, reader, writer, session_id = await _serve_after_first_turn(tmp_path)
    loop = server.controllers.attached().runtime.loop
    order: list[str] = []
    in_command = asyncio.Event()
    release_command = asyncio.Event()
    original_model = ServerSlashSession.slash_model
    original_ensure = loop.ensure_mcp_servers_for_dispatch

    async def held_model(self, args: str) -> str:
        in_command.set()
        await await_or_fail(release_command.wait(), what="slash command release")
        return await original_model(self, args)

    async def observed_ensure() -> None:
        order.append("wake setup")
        await original_ensure()

    gate = _SecondHoldOnRelease(server.controllers.attached().control, order)
    monkeypatch.setattr(ServerSlashSession, "slash_model", held_model)
    # test-contract: seam MCP startup is the first wake step after its start gate
    monkeypatch.setattr(loop, "ensure_mcp_servers_for_dispatch", observed_ensure)
    # test-contract: seam a second state change takes the hold in the tick the first releases it
    monkeypatch.setattr(server.controllers.attached().control, "_no_state_change", gate)
    try:
        reply = None
        await send(
            reader,
            writer,
            "model",
            "slash_run",
            {"session_id": session_id, "text": "/model gpt-5.6-sol"},
        )
        await await_or_fail(in_command.wait(), what="slash command running")
        _schedule_wake(server, session_id)
        release_command.set()
        frames = await read_until(
            reader, lambda frame: frame.get("id") == "model", what="model reply"
        )
        reply = frames[-1]
        # let the woken wake run; it must still wait for the second change.
        for _ in range(20):
            await asyncio.sleep(0)
        assert order == ["second change holds"]
        gate.release_second()
        await read_until(reader, _is_turn_end(session_id), what="wake turn_end")
        assert order == ["second change holds", "wake setup"]
        assert reply["result"]["text"] == "model: gpt-5.6-sol", reply
    finally:
        release_command.set()
        if gate.second_hold is not None and server.controllers.attached().control._state_changes:
            gate.release_second()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_wake_held_across_session_change_does_not_run_on_old_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, session_id = await _serve_after_first_turn(tmp_path)
    started: list[str] = []
    original_run = AgentLoop.run_notification_turn

    def observed_run(loop: AgentLoop, *args: Any, **kwargs: Any):
        started.append(loop.store.session_id)
        return original_run(loop, *args, **kwargs)

    # test-contract: seam the notification turn body starts only after the start gate
    monkeypatch.setattr(AgentLoop, "run_notification_turn", observed_run)
    hold = server.controllers.attached().control.hold_wake_start()
    hold.__enter__()
    held = True
    try:
        _schedule_wake(server, session_id)
        wake = server.controllers.attached().control._notification_task
        assert wake is not None
        # a session change runs while the wake waits at the start gate.
        reply = (await _request(reader, writer, "new", "new_session", {}))[-1]
        assert reply["result"]["session"]["session_id"] != session_id, reply
        hold.__exit__(None, None, None)
        held = False
        await await_or_fail(asyncio.gather(wake, return_exceptions=True), what="wake end")
        assert session_id not in started
    finally:
        if held:
            hold.__exit__(None, None, None)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_abort_with_child_approval_cancels_wake_held_at_start_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, session_id = await _serve_after_first_turn(tmp_path)
    control = server.controllers.attached().control
    in_abort = asyncio.Event()
    original_abort = control.abort

    async def observed_abort(*args: Any, **kwargs: Any):
        in_abort.set()
        return await original_abort(*args, **kwargs)

    # test-contract: seam an open child approval (string key) makes abort wait, not cancel
    monkeypatch.setattr(control._approvals, "active_keys", lambda: ("child-approval",))
    # test-contract: seam signal once dispatch holds the start gate for abort
    monkeypatch.setattr(control, "abort", observed_abort)
    hold = control.hold_wake_start()
    hold.__enter__()
    held = True
    try:
        _schedule_wake(server, session_id)
        wake = control._notification_task
        assert wake is not None
        await send(reader, writer, "abort", "abort", {})
        await await_or_fail(in_abort.wait(), what="abort holds the gate")
        hold.__exit__(None, None, None)
        held = False
        # the abort's own hold keeps the wake at the gate; the abort must not wait for it.
        reply = (
            await read_until(
                reader, lambda frame: frame.get("id") == "abort", what="abort reply"
            )
        )[-1]
        assert reply.get("result") == {"aborted": True}, reply
        assert wake.cancelled()
    finally:
        if held:
            hold.__exit__(None, None, None)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_pre_dispatch_stall_is_visible_while_durable_stage_is_shielded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from io import StringIO

    from rich.console import Console

    import zeta.core.store._async_writes as writes
    import zeta.runtime.loop.agent as agent_module
    from tests.support.completion import ManualDeadlineClock
    from tests.test_agent import RunBackend
    from zeta.tui.render import render_event

    backend = RunBackend()
    backend.release_child.set()
    clock = ManualDeadlineClock()
    monkeypatch.setattr(agent_module, "MonotonicDeadlineClock", lambda: clock, raising=False)
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    release = asyncio.Event()
    child_store = None
    stage = ConversationStore.stage_delivery_request

    async def stage_with_blocked_install(store, *args, **kwargs):
        nonlocal child_store
        if child_store is None and (store.agent_lifecycle() or {}).get("depth") == 1:
            child_store = store

            async def block_install():
                entered.set()
                await await_or_fail(release.wait(), what="release durable stage installation")

            store._before_committed_install = block_install
            try:
                return await stage(store, *args, **kwargs)
            finally:
                del store._before_committed_install
        return await stage(store, *args, **kwargs)

    monkeypatch.setattr(ConversationStore, "stage_delivery_request", stage_with_blocked_install)
    # test-contract: durability observe cancellation before releasing the real committed write
    monkeypatch.setattr(writes, "_mutation_cancellation_observed", lambda _policy: cancelled.set())
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        await _request(reader, writer, 2, "new_session", {})
        root_loop = server.controllers.attached().runtime.loop
        assert root_loop is not None
        events = []
        sink = root_loop._background_event_sink
        assert sink is not None

        def capture_and_publish(event):
            events.append(event)
            sink(event)

        root_loop.set_background_event_sink(capture_and_publish)
        await _request(reader, writer, 3, "send", {"text": "start"})
        await await_or_fail(entered.wait(), what="child delivery committed before install")
        assert child_store is not None
        assert child_store.agent_lifecycle()["current_step"] == "turn 1: claiming delivery"
        clock.advance(15 * 60)
        await await_or_fail(cancelled.wait(), what="watchdog cancelled durable stage")
        step = "turn 1: stalled 15m in delivery claim, cancelling"
        assert child_store.agent_lifecycle()["current_step"] == step
        assert backend.child_prompts == []
        assert not release.is_set()

        frames = await read_until(
            reader,
            lambda frame: frame.get("params", {}).get("event") == "child_idle",
            what="parent stall notice while the durable operation is still blocked",
        )
        notice = frames[-1]["params"]["data"]
        assert notice["text"] == (
            "turn stalled for 15 min while claiming delivery (stage: delivery claim)"
        )
        assert any(
            frame.get("params", {}).get("data", {}).get("step") == step
            for frame in frames
        )
        event = next(event for event in events if event.data.get("step") == step)
        output = StringIO()
        Console(file=output, width=140).print(render_event(event))
        assert step in output.getvalue()
    finally:
        release.set()
        await close_serve(server, writer)


class _HeldTurnsBackend(CompletionBackend):
    """Every provider call waits until its turn is cancelled."""

    def __init__(self) -> None:
        self.entered = [asyncio.Event(), asyncio.Event()]
        self.calls = 0

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del messages, tool_schemas
        self.entered[min(self.calls, 1)].set()
        self.calls += 1
        await await_or_fail(asyncio.Event().wait(), what="held provider call cancelled")
        yield StreamEvent(StreamEventType.MESSAGE_START)


def _live_serve_turns() -> list[asyncio.Task[Any]]:
    names = {"ServeControl._run_turn", "ServeControl._run_notification_turn"}
    return [
        task for task in asyncio.all_tasks()
        if not task.done() and getattr(task.get_coro(), "__qualname__", "") in names
    ]


@pytest.mark.asyncio
async def test_serve_close_awaits_wake_turn_started_by_cancelled_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """ZETA-650: a wake queued behind a running turn starts when close cancels
    that turn; close must still own it, so no turn outlives the session store."""
    caplog.set_level(logging.ERROR, logger="zeta.server.delivery")
    backend = _HeldTurnsBackend()
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        created = await _request(reader, writer, 2, "new_session", {})
        session_id = created[-1]["result"]["session"]["session_id"]
        record = server.controllers.attached()
        store = record.runtime.opened.store
        assert store is not None
        await _request(reader, writer, 3, "send", {"text": "go"})
        await await_or_fail(backend.entered[0].wait(), what="user turn reached the provider")
        seed_completion(
            store, "wake-650", child_session_path="/wake-650",
            description="child", status="completed", text="child done",
        )
        record.control._schedule_background_wake(session_id)
        assert record.control._background_wake_pending == session_id
        close_records = server.controllers.close

        async def close_records_after_wake(*args: Any) -> None:
            # the release step cancelled the user turn and its done callback
            # started the wake; close the records only once that wake is mid-flight.
            await await_or_fail(backend.entered[1].wait(), what="wake turn reached the provider")
            await close_records(*args)

        # test-contract: order the record close after the wake reached the provider
        monkeypatch.setattr(server.controllers, "close", close_records_after_wake)
        await close_serve(server, writer)

        assert _live_serve_turns() == [], "a serve turn outlived the closed session store"
        transcript = tmp_path / "sessions" / session_id / "conversation.jsonl"
        rows = [json.loads(line) for line in transcript.read_bytes().splitlines()]
        wake_ids = {
            row["id"] for row in rows
            if row["type"] == "warning" and row["data"].get("kind") == "wake_start"
        }
        ended = {row["data"]["turn_id"] for row in rows if row["type"] == "turn_end"}
        assert len(wake_ids) == 1
        assert wake_ids <= ended, "the wake turn lost its turn_end row at serve close"
        assert not [r for r in caplog.records if "finalization failed" in r.getMessage()]
    finally:
        leaked = _live_serve_turns()
        for task in leaked:
            task.cancel()
        await await_or_fail(asyncio.gather(*leaked, return_exceptions=True), what="leaked serve turns cancelled")
        await close_serve(server, writer)
