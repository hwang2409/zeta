
"""Idempotent client-delivery tests for the native serve protocol."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.branch_reads import branch_entries, branch_messages, resident_entries
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_close import close_serve
from tests.support.server_backend import StopThenFailBackend
from tests.support.server_client import event as _event
from tests.support.server_client import frames_until_event as _frames_until_event
from tests.support.server_client import request as _request
from tests.support.sockets import short_socket_path as _socket_path
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.context import ContextAssembler
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._client_delivery import ClientDelivery
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.providers.completion import owned_completion
from zeta.server import ZetaServer
from zeta.server.delivery import (
    DeliveryRequests,
    ResolvedModelInput,
    _deliver_after_commit,
)
from zeta.server.session_controllers import SessionControllers

pytest_plugins = ("tests.support.socket_fixtures",)

TIMEOUT = 3


def _replies(frames: list[dict[str, Any]]) -> list[str]:
    return [
        block["text"]
        for frame in frames
        if frame.get("params", {}).get("event") == "assistant_message"
        for block in frame["params"]["message"]["content"]
        if block.get("type") == "text"
    ]


async def _connect(server: ZetaServer):
    await asyncio.wait_for(server.start(), TIMEOUT)
    return await asyncio.wait_for(
        asyncio.open_unix_connection(str(server.socket_path)), TIMEOUT
    )




class BlockingBackend:
    def __init__(self) -> None:
        self.calls = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.calls += 1
        self.started.set()
        await self.release.wait()
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


class SteerTurnEndBackend:
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.first_started = asyncio.Event()
        self.second_started = asyncio.Event()
        self.release_first = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls.append(list(messages))
        if len(self.calls) == 1:
            self.first_started.set()
            await await_or_fail(self.release_first.wait(), what="first backend release")
        else:
            self.second_started.set()
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )



async def _deliver(
    requests: DeliveryRequests, method: str, params: dict[str, Any], features: frozenset[str]
) -> dict[str, object]:
    """A delivery as the serve request runs it: through a session use. Return or
    raise only once the delivery's completion released that use, so its effects
    are final even when the request was cancelled first."""
    use = SessionControllers(requests._control).owned(None)  # type: ignore[arg-type]
    try:
        return await getattr(requests, method)(use, params, features)
    finally:
        async with asyncio.timeout(10):
            while use.record.uses:
                await asyncio.sleep(0)

@pytest.mark.asyncio
async def test_max_turns_emits_terminal_error(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("data")
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("read-1", "read", {"path": str(target)})]
            ),
            ScriptedTurn(tool_calls=[ToolCall("read-2", "read", {"path": str(target)})]),
        ]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-max-turns"),
        max_turns=1,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "read"})
        await _event(reader, "approval_request")
        await _request(reader, writer, 4, "deny", {"request_id": "read-1"})
        error = await _event(reader, "error")
        assert error["error"] == {
            "code": "max_turns",
            "message": "maximum turns reached: 1",
        }
        assert (await _event(reader, "agent_end"))["event"] == "agent_end"
        assert len(backend.calls) == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["send", "steer"])
async def test_delivery_id_cancel_after_append_finishes_effects(
    tmp_path: Path, method: str
) -> None:
    store = ConversationStore(tmp_path / method, session_id="session-1")
    effects: list[str] = []
    append_started = asyncio.Event()
    release_append = asyncio.Event()
    request_task: asyncio.Task[dict[str, object]] | None = None
    original_append = store.append_client_delivery_async

    async def append(*args: Any, **kwargs: Any):
        append_started.set()
        await await_or_fail(release_append.wait(), what="append release")
        result = await original_append(*args, **kwargs)
        assert request_task is not None
        request_task.cancel()
        await asyncio.sleep(0)
        return result

    store.append_client_delivery_async = append

    def steer(message: Message) -> None:
        effects.append("steer")
        store.queue_client_steering(message)

    loop = type("Loop", (), {"steer": lambda self, message: steer(message), "backend": None})()
    control = type("Control", (), {})()
    control.runtime = type("Runtime", (), {
        "loop": loop, "opened": type("Opened", (), {"store": store})(),
        "session_id": "session-1",
    })()
    control._model_inputs = type("Inputs", (), {
        "resolve": lambda self, session_id, params, enabled: ResolvedModelInput(
            params["text"], params["text"], MessageOrigin.USER, None
        )
    })()
    control.turn_busy = lambda: method == "steer"
    control.reject_client_turn_if_detached = lambda: None
    control._reject_if_unhealthy = lambda: None

    async def user_message(*args: Any, **kwargs: Any) -> None:
        effects.append("echo")

    control.user_message = user_message
    control.start_turn = lambda *args, **kwargs: effects.append("start")

    requests = DeliveryRequests(control)
    features = frozenset({"delivery_id"})
    request_task = asyncio.create_task(
        _deliver(requests, method, {"text": "hello", "delivery_id": "cancel-1"}, features)
    )
    await await_or_fail(append_started.wait(), what="append start")
    release_append.set()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(request_task, what="canceled delivery request")

    assert store.client_delivery("cancel-1") is not None
    # canceled at commit: no echo, the work still runs once
    assert effects == (["start"] if method == "send" else ["steer"])
    duplicate = await _deliver(requests, method, {"text": "hello", "delivery_id": "cancel-1"}, features)
    assert duplicate["duplicate"] is True
    assert effects == (["start"] if method == "send" else ["steer"])
    if method == "steer":
        dropped = await store.drop_client_steering_async("turn_end")
        assert len(dropped) == 1
        assert store.client_delivery("cancel-1").status == "dropped"
        assert not store.has_pending_client_steering
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["send", "steer"])
async def test_delivery_id_cancel_before_append_commits_does_nothing(
    tmp_path: Path, method: str
) -> None:
    store = ConversationStore(tmp_path / method, session_id="session-1")
    append_started = asyncio.Event()
    original_append = store.append_client_delivery_async

    async def append(*args: Any, **kwargs: Any):
        append_started.set()
        # held until the test cancels the request; wait_for cancels the inner wait too
        await asyncio.wait_for(asyncio.Event().wait(), 10)
        return await original_append(*args, **kwargs)

    store.append_client_delivery_async = append
    loop = type("Loop", (), {"steer": lambda self, message: None, "backend": None})()
    control = type("Control", (), {})()
    control.runtime = type("Runtime", (), {
        "loop": loop, "opened": type("Opened", (), {"store": store})(),
        "session_id": "session-1",
    })()
    control._model_inputs = type("Inputs", (), {
        "resolve": lambda self, session_id, params, enabled: ResolvedModelInput(
            params["text"], params["text"], MessageOrigin.USER, None
        )
    })()
    control.turn_busy = lambda: method == "steer"
    control.reject_client_turn_if_detached = lambda: None
    control._reject_if_unhealthy = lambda: None
    effects: list[str] = []

    async def user_message(*args: Any, **kwargs: Any) -> None:
        effects.append("echo")

    control.user_message = user_message
    control.start_turn = lambda *args, **kwargs: effects.append("start")
    requests = DeliveryRequests(control)
    task = asyncio.create_task(
        _deliver(requests, method, {"text": "hello", "delivery_id": "cancel-2"}, frozenset({"delivery_id"}))
    )
    await await_or_fail(append_started.wait(), what="append start")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="canceled delivery request")
    assert store.client_delivery("cancel-2") is None
    assert effects == []
    store.close()


async def test_delivery_id_echo_waits_for_durable_append(tmp_path: Path) -> None:
    backend = BlockingBackend()
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-echo-order"),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {
                "protocol_version": "1.2",
                "features": [
                    "delivery_id",
                    "user_message_event",
                    "user_message_delivery_id",
                ],
            },
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        original_append = server.controllers.attached().runtime.opened.store.append_client_delivery_async

        async def fail_append(*args, **kwargs):
            raise OSError("injected durable-write failure")

        server.controllers.attached().runtime.opened.store.append_client_delivery_async = fail_append
        failed_send = await _request(
            reader, writer, 3, "send", {"text": "ghost", "delivery_id": "ghost-1"}
        )
        assert failed_send[-1]["error"]["code"] == -32000
        assert server.controllers.attached().runtime.opened.store.client_delivery("ghost-1") is None

        await _request(reader, writer, 4, "send", {"text": "active"})
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        failed_steer = await _request(
            reader,
            writer,
            5,
            "steer",
            {"text": "ghost steer", "delivery_id": "ghost-steer"},
        )
        assert failed_steer[-1]["error"]["code"] == -32000
        assert server.controllers.attached().runtime.opened.store.client_delivery("ghost-steer") is None
        backend.release.set()
        await _event(reader, "agent_end")

        server.controllers.attached().runtime.opened.store.append_client_delivery_async = original_append
        await _request(
            reader, writer, 6, "send", {"text": "real", "delivery_id": "real-1"}
        )
        frames = await _frames_until_event(reader, "agent_end")
        echoes = [
            frame["params"]
            for frame in frames
            if frame.get("params", {}).get("event") == "user_message"
        ]
        assert len(echoes) == 1
        assert echoes == [
            {
                "event": "user_message",
                "session_id": server.controllers.attached().runtime.session_id,
                "text": "real",
                "mode": "send",
                "attachments": [],
                "delivery_id": "real-1",
            }
        ]
        assert server.controllers.attached().runtime.opened.store.client_delivery("real-1") is not None
        backend.release.set()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_duplicate_send_starts_one_turn(tmp_path: Path) -> None:
    backend = BlockingBackend()
    server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        hello = await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        assert hello[-1]["result"]["capabilities"]["features"] == ["delivery_id"]
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        first = await _request(
            reader,
            writer,
            3,
            "send",
            {"text": "hello", "delivery_id": "batch-1"},
        )
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        duplicate = await _request(
            reader,
            writer,
            4,
            "send",
            {"text": "hello", "delivery_id": "batch-1"},
        )
        assert first[-1]["result"]["accepted"] is True
        assert duplicate[-1]["result"] == {
            **first[-1]["result"],
            "duplicate": True,
        }
        assert backend.calls == 1
        assert len(branch_messages(server.controllers.attached().runtime.opened.store)) == 1
        backend.release.set()
        await _event(reader, "agent_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_duplicate_steer_is_queued_once_and_status_becomes_delivered(
    tmp_path: Path,
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("read-1", "read", {"path": str(target)})]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "read"})
        await _event(reader, "approval_request")
        accepted = await _request(
            reader,
            writer,
            4,
            "steer",
            {"text": "also this", "delivery_id": "batch-steer"},
        )
        duplicate = await _request(
            reader,
            writer,
            5,
            "steer",
            {"text": "also this", "delivery_id": "batch-steer"},
        )
        queued = await _request(
            reader,
            writer,
            6,
            "delivery_status",
            {"delivery_id": "batch-steer"},
        )
        assert accepted[-1]["result"] == {"accepted": True}
        assert duplicate[-1]["result"] == {"accepted": True, "duplicate": True}
        assert queued[-1]["result"]["status"] == "queued"
        assert server.controllers.attached().runtime.loop.has_pending_steering

        await _request(reader, writer, 7, "deny", {"request_id": "read-1"})
        await _event(reader, "agent_end")
        delivered = await _request(
            reader,
            writer,
            8,
            "delivery_status",
            {"delivery_id": "batch-steer"},
        )
        assert delivered[-1]["result"]["status"] == "delivered"
        texts = [
            block.text
            for message in branch_messages(server.controllers.attached().runtime.opened.store)
            if message.role is MessageRole.USER
            for block in message.content
            if isinstance(block, TextContent)
        ]
        assert texts.count("also this") == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_websocket_multi_new_session_steer_starts_next_turn(tmp_path: Path) -> None:
    backend = SteerTurnEndBackend()
    server = replay_server(tmp_path, "websocket", lambda p, m, h: (backend, m or "offline"))
    client = await connect_replay(server, "websocket")
    try:
        hello = await negotiate(
            client,
            replay=False,
            extra=("multi_controller", "delivery_id", "session_history_fidelity"),
            protocol_version="1.2",
        )
        assert "multi_controller" in hello["result"]["capabilities"]["features"]
        created = await client.request(2, "new_session", {})
        session = {"session_id": created["result"]["session"]["session_id"]}
        sent = await client.request(3, "send", {**session, "text": "first"})
        assert sent["result"]["accepted"] is True
        await client.event("turn_start")
        await await_or_fail(backend.first_started.wait(), what="first provider request")
        steer = await client.request(
            4, "steer", {**session, "text": "next", "delivery_id": "late-steer"}
        )
        assert steer["result"] == {"accepted": True}

        backend.release_first.set()
        await client.event("agent_end")
        while True:
            params = (await client.read()).get("params", {})
            if params.get("event") in {"turn_start", "delivery_status"}:
                break
        assert params["event"] == "turn_start", f"expected next turn, got {params!r}"
        await client.event("agent_end")
        assert len(backend.calls) == 2
        assert backend.calls[1][-1].content == [TextContent("next")]
    finally:
        backend.release_first.set()
        await close_serve(server, client.writer)


@pytest.mark.asyncio
async def test_steer_committed_at_turn_finalization_starts_next_turn(
    tmp_path: Path,
) -> None:
    backend = SteerTurnEndBackend()
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-steer-finalize"),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    resume_publish = asyncio.Event()
    backend.release_first.clear()
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "first"})
        await await_or_fail(backend.first_started.wait(), what="first provider request")

        store = server.controllers.attached().runtime.opened.store
        committed = asyncio.Event()
        finalize_started = asyncio.Event()
        finalize_finished = asyncio.Event()
        original_append = store.append_client_delivery_async
        original_finalize = server.controllers.attached().control.deliveries.finalize_turn

        async def pause_after_commit(*args: Any, **kwargs: Any) -> None:
            await original_append(*args, **kwargs)
            if args[0] == "late-steer":
                committed.set()
                await await_or_fail(resume_publish.wait(), what="resume steer publication")

        async def track_finalize(*args: Any, **kwargs: Any) -> None:
            finalize_started.set()
            try:
                await original_finalize(*args, **kwargs)
            finally:
                finalize_finished.set()

        store.append_client_delivery_async = pause_after_commit
        server.controllers.attached().control.deliveries.finalize_turn = track_finalize
        steer = asyncio.create_task(
            _request(
                reader,
                writer,
                4,
                "steer",
                {"text": "late steer", "delivery_id": "late-steer"},
            )
        )
        await await_or_fail(committed.wait(), what="durable steer commit")
        backend.release_first.set()
        await await_or_fail(finalize_started.wait(), what="turn finalization start")
        resume_publish.set()

        accepted = await await_or_fail(steer, what="steer response")
        assert accepted[-1]["result"] == {"accepted": True}
        await await_or_fail(finalize_finished.wait(), what="turn finalization")
        status = await _request(
            reader,
            writer,
            5,
            "delivery_status",
            {"delivery_id": "late-steer"},
        )
        assert status[-1]["result"]["status"] != "dropped"
        await await_or_fail(backend.second_started.wait(), what="next turn request")
        second_texts = [
            block.text
            for message in backend.calls[1]
            for block in message.content
            if isinstance(block, TextContent)
        ]
        assert second_texts.count("late steer") == 1, second_texts
        await _frames_until_event(reader, "agent_end")
        assert _replies(await _frames_until_event(reader, "agent_end")) == ["done"]
        status = await _request(
            reader,
            writer,
            6,
            "delivery_status",
            {"delivery_id": "late-steer"},
        )
        assert status[-1]["result"]["status"] == "delivered"
        assert len(backend.calls) == 2
        assert not server.controllers.attached().runtime.loop.has_pending_steering
    finally:
        resume_publish.set()
        backend.release_first.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_send_with_delivery_id_after_warm_resume(tmp_path: Path) -> None:
    def seed_session() -> str:
        opened = SessionManager(tmp_path).create(
            provider="codex", model="offline", cwd=tmp_path
        )
        with opened.store as store:
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent("earlier")]), MessageOrigin.USER
                )
            )
            return store.session_id

    session_id = await await_or_fail(
        asyncio.to_thread(seed_session), what="seed indexed session"
    )
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        resumed = await _request(reader, writer, 2, "resume", {"session_id": session_id})
        assert "result" in resumed[-1], resumed[-1]
        params = {"text": "continue", "delivery_id": "first-delivery"}
        sent = await _request(reader, writer, 3, "send", params)
        assert "error" not in sent[-1], sent[-1]
        assert sent[-1]["result"]["accepted"] is True
        await _event(reader, "agent_end")
        duplicate = await _request(reader, writer, 4, "send", params)
        assert duplicate[-1]["result"]["duplicate"] is True
        assert len(backend.calls) == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_server_restart_keeps_delivery_deduplication(tmp_path: Path) -> None:
    first_backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    first_server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-1"),
        backend_factory=lambda provider, model, home: (
            first_backend,
            model or "offline",
        ),
    )
    reader, writer = await _connect(first_server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        created = await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        session_id = created[-1]["result"]["session"]["session_id"]
        await _request(
            reader,
            writer,
            3,
            "send",
            {"text": "once", "delivery_id": "restart-1"},
        )
        await _event(reader, "agent_end")
    finally:
        await close_serve(first_server, writer)

    second_backend = FakeBackend([])
    second_server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-2"),
        backend_factory=lambda provider, model, home: (
            second_backend,
            model or "offline",
        ),
    )
    reader, writer = await _connect(second_server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "resume", {"session_id": session_id})
        duplicate = await _request(
            reader,
            writer,
            3,
            "send",
            {"text": "once", "delivery_id": "restart-1"},
        )
        assert duplicate[-1]["result"] == {
            "accepted": True,
            "session_id": session_id,
            "duplicate": True,
        }
        assert second_backend.calls == []
    finally:
        await close_serve(second_server, writer)


@pytest.mark.asyncio
async def test_delivery_status_unknown_and_feature_gate(tmp_path: Path) -> None:
    server = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path))
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        rejected = await _request(
            reader,
            writer,
            3,
            "send",
            {"text": "hello", "delivery_id": "not-negotiated"},
        )
        assert rejected[-1]["error"]["code"] == -32602
    finally:
        await close_serve(server, writer)

    server = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path, "-status"))
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        sessions = await _request(reader, writer, 2, "list_sessions")
        session_id = sessions[-1]["result"]["sessions"][0]["session_id"]
        await _request(reader, writer, 3, "resume", {"session_id": session_id})
        unknown = await _request(
            reader,
            writer,
            4,
            "delivery_status",
            {"delivery_id": "missing"},
        )
        invalid = await _request(
            reader,
            writer,
            5,
            "delivery_status",
            {"delivery_id": "bad id"},
        )
        assert unknown[-1]["result"] == {
            "delivery_id": "missing",
            "status": "unknown",
        }
        assert invalid[-1]["error"]["code"] == -32602
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_delivery_effect_callback_only_runs_after_durable_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    callback_observations: list[bool] = []
    original_write_bytes = ConversationStore._write_bytes

    def fail_write(self, data):
        del self, data
        raise OSError("injected durable-write failure")

    monkeypatch.setattr(ConversationStore, "_write_bytes", fail_write)
    with pytest.raises(OSError, match="injected"):
        await store.append_client_delivery_async(
            "fault-1",
            "steer",
            "queued",
            {"accepted": True},
            on_persisted=lambda: callback_observations.append(True),
        )
    assert callback_observations == []
    assert store.client_delivery("fault-1") is None

    monkeypatch.setattr(ConversationStore, "_write_bytes", original_write_bytes)
    await store.append_client_delivery_async(
        "fault-1",
        "steer",
        "queued",
        {"accepted": True},
        on_persisted=lambda: callback_observations.append(
            store.client_delivery("fault-1") is not None
        ),
    )
    assert callback_observations == [True]
    store.close()


def _evict_delivery(
    store: ConversationStore,
    delivery_id: str,
    *,
    method: str = "send",
    status: str = "delivered",
) -> None:
    acceptance_status = "delivered" if method == "send" else "queued"
    outcome = (
        {"accepted": True, "session_id": store.session_id}
        if method == "send"
        else {"accepted": True}
    )
    rows: list[tuple[str, dict[str, object]]] = [
        (
            "client_delivery",
            {
                "delivery_id": delivery_id,
                "method": method,
                "status": acceptance_status,
                "outcome": outcome,
            },
        )
    ]
    rows.extend(
        (
            "client_delivery",
            {
                "delivery_id": f"filler-{index}",
                "method": "steer",
                "status": "queued",
                "outcome": {"accepted": True},
            },
        )
        for index in range(1_000)
    )
    if status == "dropped":
        rows.append(
            (
                "client_delivery",
                {
                    "delivery_id": delivery_id,
                    "method": "steer",
                    "status": "dropped",
                    "reason": "clear",
                },
            )
        )
    store.append_many(rows)


def test_delivery_lookup_retains_evicted_outcomes_without_ids(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    _evict_delivery(store, "old-delivered")
    _evict_delivery(store, "old-dropped", method="steer", status="dropped")

    assert store.client_delivery("old-delivered") is None
    assert store.client_delivery_outcome("old-delivered") == "delivered"
    assert store.client_delivery("old-dropped") is None
    assert store.client_delivery_outcome("old-dropped") == "dropped"
    assert store.client_delivery_outcome("never-seen") is None
    assert store.client_delivery("filler-999").status == "queued"
    store.close()


@pytest.mark.asyncio
async def test_evicted_delivery_status_and_send_reuse_are_distinct(
    tmp_path: Path,
) -> None:
    backend = BlockingBackend()
    server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        _evict_delivery(server.controllers.attached().runtime.opened.store, "old-send")

        status = await _request(
            reader, writer, 3, "delivery_status", {"delivery_id": "old-send"}
        )
        rejected = await _request(
            reader,
            writer,
            4,
            "send",
            {"text": "must not run", "delivery_id": "old-send"},
        )
        unknown = await _request(
            reader, writer, 5, "delivery_status", {"delivery_id": "never-seen"}
        )

        assert status[-1]["result"] == {
            "delivery_id": "old-send",
            "status": "evicted",
            "outcome": "delivered",
        }
        assert rejected[-1]["error"] == {
            "code": -32010,
            "message": "delivery id already used",
            "data": {"outcome": "delivered"},
        }
        assert unknown[-1]["result"] == {
            "delivery_id": "never-seen",
            "status": "unknown",
        }
        assert backend.calls == 0
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_evicted_dropped_steer_status_and_reuse_are_distinct(
    tmp_path: Path,
) -> None:
    server = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path))
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        _evict_delivery(
            server.controllers.attached().runtime.opened.store,
            "old-steer",
            method="steer",
            status="dropped",
        )

        status = await _request(
            reader, writer, 3, "delivery_status", {"delivery_id": "old-steer"}
        )
        rejected = await _request(
            reader,
            writer,
            4,
            "steer",
            {"text": "must not queue", "delivery_id": "old-steer"},
        )

        assert status[-1]["result"] == {
            "delivery_id": "old-steer",
            "status": "evicted",
            "outcome": "dropped",
        }
        assert rejected[-1]["error"] == {
            "code": -32010,
            "message": "delivery id already used",
            "data": {"outcome": "dropped"},
        }
        assert not server.controllers.attached().runtime.loop.has_pending_steering
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_restart_rebuilds_evicted_delivery_outcome(tmp_path: Path) -> None:
    first = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path, "-first"))
    reader, writer = await _connect(first)
    await _request(
        reader,
        writer,
        1,
        "hello",
        {"protocol_version": "1.1", "features": ["delivery_id"]},
    )
    try:
        created = await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        session_id = created[-1]["result"]["session"]["session_id"]
        _evict_delivery(first.controllers.attached().runtime.opened.store, "restart-old")
    finally:
        await close_serve(first, writer)

    resumed = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path, "-resumed"))
    reader, writer = await _connect(resumed)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "resume", {"session_id": session_id})
        status = await _request(
            reader, writer, 3, "delivery_status", {"delivery_id": "restart-old"}
        )
        assert status[-1]["result"] == {
            "delivery_id": "restart-old",
            "status": "evicted",
            "outcome": "delivered",
        }
    finally:
        await close_serve(resumed, writer)


def test_delivery_record_accepts_tagged_user_message_atomically(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    message = with_message_origin(
        Message(MessageRole.USER, [TextContent("hello")]), MessageOrigin.USER
    )
    store.append_client_delivery(
        "send-atomic",
        "send",
        "delivered",
        {"accepted": True, "session_id": store.session_id},
        message=message,
    )
    assert store.client_delivery("send-atomic").status == "delivered"
    assert [item.content[0].text for item in branch_messages(store)] == ["hello"]
    store.close()


async def _queued_steer_server(tmp_path: Path, suffix: str):
    backend = BlockingBackend()
    server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, suffix),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    await _request(
        reader,
        writer,
        1,
        "hello",
        {
            "protocol_version": "1.1",
            "features": ["delivery_id", "abort_scope"],
        },
    )
    await _request(reader, writer, 2, "new_session", {"provider": "codex"})
    await _request(reader, writer, 3, "send", {"text": "wait"})
    await asyncio.wait_for(backend.started.wait(), TIMEOUT)
    accepted = await _request(
        reader,
        writer,
        4,
        "steer",
        {"text": "later", "delivery_id": "drop-me"},
    )
    assert accepted[-1]["result"] == {"accepted": True}
    return server, backend, reader, writer


@pytest.mark.asyncio
async def test_session_abort_marks_accepted_steering_dropped(tmp_path: Path) -> None:
    server, _backend, reader, writer = await _queued_steer_server(tmp_path, "-abort")
    try:
        await _request(reader, writer, 5, "abort", {"scope": "session"})
        status = await _request(
            reader, writer, 6, "delivery_status", {"delivery_id": "drop-me"}
        )
        assert status[-1]["result"]["status"] == "dropped"
        assert server.controllers.attached().runtime.opened.store.client_delivery("drop-me").reason == "abort"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_clear_steering_marks_delivery_dropped_and_duplicate_rejected(
    tmp_path: Path,
) -> None:
    server, backend, reader, writer = await _queued_steer_server(tmp_path, "-clear")
    try:
        cleared = await _request(reader, writer, 5, "clear_steering")
        duplicate = await _request(
            reader,
            writer,
            6,
            "steer",
            {"text": "later", "delivery_id": "drop-me"},
        )
        assert cleared[-1]["result"] == {"cleared": 1}
        assert duplicate[-1]["result"] == {
            "accepted": False,
            "duplicate": True,
            "status": "dropped",
        }
        assert server.controllers.attached().runtime.opened.store.client_delivery("drop-me").reason == "clear"
        backend.release.set()
        await _event(reader, "agent_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_disconnect_marks_accepted_steering_dropped(tmp_path: Path) -> None:
    server, _backend, _reader, writer = await _queued_steer_server(tmp_path, "-disconnect")
    writer.close()
    await writer.wait_closed()
    for _ in range(100):
        if not (server.connections is not None and next(iter(server.connections.clients()), None) is not None):
            break
        await asyncio.sleep(0.01)
    assert not (server.connections is not None and next(iter(server.connections.clients()), None) is not None)

    reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
    try:
        await _request(
            reader,
            writer,
            7,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        status = await _request(
            reader, writer, 8, "delivery_status", {"delivery_id": "drop-me"}
        )
        assert status[-1]["result"]["status"] == "dropped"
        assert server.controllers.attached().runtime.opened.store.client_delivery("drop-me").reason == "disconnect"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_restart_marks_orphaned_steering_dropped(tmp_path: Path) -> None:
    first = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path, "-restart-1"))
    reader, writer = await _connect(first)
    await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
    try:
        created = await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        session_id = created[-1]["result"]["session"]["session_id"]
    finally:
        await close_serve(first, writer)

    store = ConversationStore(tmp_path / "sessions", session_id=session_id)
    accepted_message = with_message_origin(
        Message(MessageRole.USER, [TextContent("resume this exact steer")]),
        MessageOrigin.USER,
    )
    acceptance = {
        "delivery_id": "restart-steer",
        "method": "steer",
        "status": "queued",
        "outcome": {"accepted": True},
        "accepted_message": accepted_message.to_dict(),
    }
    try:
        store._append_row("client_delivery", acceptance)
    except ValueError:
        store.append_client_delivery(
            "restart-steer", "steer", "queued", {"accepted": True}
        )
    store.close()

    resumed = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path, "-restart-2"))
    reader, writer = await _connect(resumed)
    try:
        await _request(
            reader,
            writer,
            3,
            "hello",
            {
                "protocol_version": "1.2",
                "features": ["delivery_id", "session_history_fidelity"],
            },
        )
        resumed_frames = await _request(
            reader, writer, 4, "resume", {"session_id": session_id}
        )
        assert not any(
            frame.get("params", {}).get("event") == "delivery_status"
            for frame in resumed_frames
        )
        status = await _request(
            reader,
            writer,
            5,
            "delivery_status",
            {"delivery_id": "restart-steer"},
        )
        assert status[-1]["result"]["status"] == "dropped"
        delivery = resumed.controllers.attached().runtime.opened.store.client_delivery("restart-steer")
        assert delivery.reason == "restart"
        history = await _request(
            reader,
            writer,
            6,
            "session_history",
            {"session_id": session_id},
        )
        terminal = next(
            row
            for row in history[-1]["result"]["messages"]
            if row.get("delivery_id") == "restart-steer"
        )
        assert terminal["content"] == [
            {"type": "text", "text": "resume this exact steer"}
        ]
    finally:
        await close_serve(resumed, writer)


@pytest.mark.asyncio
async def test_orphan_steer_is_rejected_without_acceptance(tmp_path: Path) -> None:
    server = ZetaServer(provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path, "-orphan"))
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        rejected = await _request(
            reader,
            writer,
            3,
            "steer",
            {"text": "orphan", "delivery_id": "orphan-steer"},
        )
        status = await _request(
            reader, writer, 4, "delivery_status", {"delivery_id": "orphan-steer"}
        )
        assert rejected[-1]["error"]["code"] == -32005
        assert status[-1]["result"]["status"] == "unknown"
    finally:
        await close_serve(server, writer)


def test_steer_acceptance_keeps_legacy_delivery_shape_without_text(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="compat-session")
    store.append_client_delivery(
        "compat-steer",
        "steer",
        "queued",
        {"accepted": True},
    )

    (delivery,) = branch_entries(store)
    assert delivery.type == "client_delivery"
    assert delivery.data == {
        "delivery_id": "compat-steer",
        "method": "steer",
        "status": "queued",
        "outcome": {"accepted": True},
    }
    assert all(entry.type not in {"message", "warning"} for entry in branch_entries(store))
    store.close()


@pytest.mark.asyncio
async def test_all_history_fidelity_rows_open_and_replay_with_origin_main_reader(
    tmp_path: Path,
) -> None:
    old_reader_src = os.environ.get("HISTORY_FIDELITY_ORIGIN_MAIN_SRC")
    if old_reader_src is None:
        pytest.skip(
            "set HISTORY_FIDELITY_ORIGIN_MAIN_SRC to an origin/main worktree src directory"
        )

    backend = StopThenFailBackend()
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-origin-main-compat"),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    session_id = ""
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {
                "protocol_version": "1.2",
                "features": [
                    "abort_scope",
                    "delivery_id",
                    "session_history_fidelity",
                ],
            },
        )
        created = await _request(
            reader, writer, 2, "new_session", {"provider": "codex"}
        )
        session_id = created[-1]["result"]["session"]["session_id"]
        store = server.controllers.attached().runtime.opened.store
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("bash-compat", "bash", {"command": "exit 7"}))],
            )
        )
        store.append_message(
            with_message_origin(
                Message(
                    MessageRole.USER,
                    tool_result=ToolResult(
                        "bash-compat",
                        "failed",
                        is_error=True,
                        structured_content={
                            "exit_code": 7,
                            "stdout": "",
                            "stderr": "failed",
                            "stdout_truncated": False,
                            "stderr_truncated": False,
                            "cwd_after": str(tmp_path),
                        },
                        content_blocks=[
                            {
                                "type": "image",
                                "data": "YWJj",
                                "mimeType": "image/png",
                            }
                        ],
                    ),
                ),
                MessageOrigin.USER,
            )
        )
        for delivery_id, terminal in (
            ("compat-delivered", "delivered"),
            ("compat-dropped", "dropped"),
        ):
            steering = with_message_origin(
                Message(MessageRole.USER, [TextContent(delivery_id)]),
                MessageOrigin.USER,
            )
            store.append_client_delivery(
                delivery_id, "steer", "queued", {"accepted": True}
            )
            store.queue_client_steering(steering, delivery_id)
            if terminal == "delivered":
                batch = store.claim_client_steering()
                assert batch is not None
                await store.deliver_client_steering(batch)
            else:
                store.drop_client_steering("abort")

        history = await _request(
            reader,
            writer,
            30,
            "session_history",
            {"session_id": session_id},
        )
        rows = history[-1]["result"]["messages"]
        assert rows[0]["content"][0]["tool_call"]["arguments"] == {
            "command": "exit 7"
        }
        assert rows[1]["tool_result"]["structured_content"]["exit_code"] == 7
        assert rows[1]["tool_result"]["content_blocks"] == [
            {
                "type": "image",
                "mimeType": "image/png",
                "size": 3,
                "data_omitted": True,
            }
        ]
        delivery_rows = [row for row in rows if row.get("event") == "delivery_status"]
        assert {row["status"] for row in delivery_rows} == {"delivered", "dropped"}
        assert next(row for row in delivery_rows if row["status"] == "dropped")[
            "content"
        ] == [{"type": "text", "text": "steer dropped: abort"}]

        await _request(reader, writer, 3, "send", {"text": "stop this turn"})
        await asyncio.wait_for(backend.started.wait(), 10)
        await _request(reader, writer, 4, "abort")
        await _event(reader, "turn_aborted")
        await _request(reader, writer, 5, "send", {"text": "fail this turn"})
        await _event(reader, "error")
    finally:
        await close_serve(server, writer)

    session_root = tmp_path / "sessions"
    result = await asyncio.to_thread(
        subprocess.run,
        [
            sys.executable,
            "-c",
            (
                "import zeta; from pathlib import Path; "
                "from zeta.core.store import ConversationStore; "
                "print(zeta.__file__); "
                "store = ConversationStore(Path(__import__('sys').argv[1]), "
                "session_id=__import__('sys').argv[2]); "
                "rows = branch_entries(store); store.close(); "
                "print('old reader replayed', len(rows), 'rows')"
            ),
            str(session_root),
            session_id,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": old_reader_src},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "old reader replayed" in result.stdout
    assert str(Path(old_reader_src) / "zeta" / "__init__.py") in result.stdout


def test_delivery_lookup_does_not_read_log_after_load(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_client_delivery(
        "indexed", "steer", "queued", {"accepted": True}
    )

    class UnreadableEntries(list):
        blocked = False

        def __iter__(self):
            if self.blocked:
                raise AssertionError("delivery lookup read the conversation log")
            return super().__iter__()

        def __reversed__(self):
            if self.blocked:
                raise AssertionError("delivery lookup read the conversation log")
            return super().__reversed__()

    unreadable_entries = UnreadableEntries(resident_entries(store))
    store._resident_rows = type(store._resident_rows).prepared(unreadable_entries)
    unreadable_entries.blocked = True
    assert store.client_delivery("indexed").status == "queued"
    store.close()


class _FailingActiveTurnBackend:
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls.append(list(messages))
        if len(self.calls) == 1:
            self.started.set()
            await self.release.wait()
            yield StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("backend_error", "failed"),
            )
            return
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


@pytest.mark.asyncio
async def test_failed_turn_drops_queued_steering_before_next_turn(tmp_path: Path) -> None:
    backend = _FailingActiveTurnBackend()
    server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-failed"),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader, writer, 1, "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "first"})
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        await _request(
            reader, writer, 4, "steer",
            {"text": "stale", "delivery_id": "failed-steer"},
        )
        backend.release.set()
        await _event(reader, "agent_end")
        delivery = server.controllers.attached().runtime.opened.store.client_delivery("failed-steer")
        assert delivery.status == "dropped"
        assert delivery.reason == "failed"
        assert not server.controllers.attached().runtime.loop.has_pending_steering

        await _request(reader, writer, 5, "send", {"text": "next"})
        await _event(reader, "agent_end")
        assert not any(
            isinstance(block, TextContent) and block.text == "stale"
            for message in backend.calls[-1]
            for block in message.content
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_clear_steering_does_not_drop_admitted_provider_input(tmp_path: Path) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("read-1", "read", {"path": str(target)})]),
        ScriptedTurn([TextContent("done")]),
    ])
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path, "-claim"),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    entered = asyncio.Event()
    release = asyncio.Event()
    try:
        await _request(reader, writer, 1, "hello", {
            "protocol_version": "1.2", "features": ["delivery_id", "served_turn_end", "abort_scope"],
        })
        [created] = await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        sid = created["result"]["session"]["session_id"]
        assembler = server.controllers.attached().runtime.loop.context_assembler
        admit = assembler.admit_request

        async def gate_admission(*args, **kwargs):
            if backend.calls:
                entered.set()
                await await_or_fail(release.wait(), what="admission release")
            return await admit(*args, **kwargs)

        assembler.admit_request = gate_admission
        await _request(reader, writer, 3, "send", {"text": "read"})
        await _event(reader, "approval_request")
        [accepted] = await _request(reader, writer, 4, "steer", {
            "text": "claimed steer", "delivery_id": "claimed-steer",
        })
        assert accepted["result"] == {"accepted": True}
        await _request(reader, writer, 5, "deny", {"request_id": "read-1"})
        await await_or_fail(entered.wait(), what="second request admission")
        [cleared] = await _request(reader, writer, 6, "clear_steering")
        assert cleared["result"] == {"cleared": 0}
        release.set()

        frames = await await_or_fail(_frames_until_event(reader, "agent_end"), what="agent end")
        assert not [frame for frame in frames if frame.get("params", {}).get("event") == "error"]
        assert len(backend.calls) == 2
        assert [
            block.text for messages, _ in backend.calls for message in messages
            for block in message.content if isinstance(block, TextContent)
            and block.text == "claimed steer"
        ] == ["claimed steer"]
        [status] = await _request(reader, writer, 7, "delivery_status", {"delivery_id": "claimed-steer"})
        assert status["result"]["status"] == "delivered"
        [history] = await _request(reader, writer, 8, "session_history", {"session_id": sid})
        [end] = [row for row in history["result"]["messages"] if row.get("event") == "served_turn_end"]
        assert end["data"]["reason"] != "error"
    finally:
        release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_steering_is_queued_until_dispatch_and_dropped_after_restart(
    tmp_path: Path,
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("read-1", "read", {"path": str(target)})]
            ),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    server = ZetaServer(provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "-dispatch"),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    release = asyncio.Event()
    crash_home = tmp_path.parent / f"{tmp_path.name}-crash"
    session_id = ""
    try:
        await _request(
            reader, writer, 1, "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        created = await _request(
            reader, writer, 2, "new_session", {"provider": "codex"}
        )
        session_id = created[-1]["result"]["session"]["session_id"]
        original = server.controllers.attached().runtime.loop.context_assembler.assemble
        entered = asyncio.Event()
        calls = 0

        async def blocked_assemble(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                entered.set()
                await asyncio.wait_for(release.wait(), 10)
            return await original(*args, **kwargs)

        server.controllers.attached().runtime.loop.context_assembler.assemble = blocked_assemble
        await _request(reader, writer, 3, "send", {"text": "read"})
        await _event(reader, "approval_request")
        await _request(
            reader, writer, 4, "steer",
            {"text": "later", "delivery_id": "dispatch-steer"},
        )
        await _request(reader, writer, 5, "deny", {"request_id": "read-1"})
        await asyncio.wait_for(entered.wait(), TIMEOUT)

        delivery = server.controllers.attached().runtime.opened.store.client_delivery("dispatch-steer")
        assert delivery.status == "queued"
        assert len(backend.calls) == 1
        shutil.copytree(tmp_path, crash_home)

        release.set()
        async with asyncio.timeout(TIMEOUT):
            while True:
                delivery = server.controllers.attached().runtime.opened.store.client_delivery("dispatch-steer")
                if len(backend.calls) == 2 and delivery.status == "delivered":
                    break
                await asyncio.sleep(0.01)
    finally:
        release.set()
        await close_serve(server, writer)

    resumed = ZetaServer(provider="codex",
        home=crash_home,
        socket_path=_socket_path(tmp_path, "-restarted"),
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    reader, writer = await _connect(resumed)
    try:
        await _request(
            reader, writer, 6, "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 7, "resume", {"session_id": session_id})
        status = await _request(
            reader, writer, 8, "delivery_status",
            {"delivery_id": "dispatch-steer"},
        )
        assert status[-1]["result"]["status"] == "dropped"
        delivery = resumed.controllers.attached().runtime.opened.store.client_delivery("dispatch-steer")
        assert delivery.reason == "restart"
        assert all(
            not any(
                isinstance(block, TextContent) and block.text == "later"
                for block in message.content
            )
            for message in branch_messages(resumed.controllers.attached().runtime.opened.store)
        )
    finally:
        await close_serve(resumed, writer)
class _Store:
    def __init__(self) -> None:
        self.rows: dict[str, ClientDelivery] = {}

    async def append_client_delivery_async(
        self, delivery_id, operation, status, outcome, **kwargs
    ) -> None:
        del kwargs
        self.rows[delivery_id] = ClientDelivery(delivery_id, operation, status, outcome)

    def client_delivery(self, delivery_id):
        return self.rows.get(delivery_id)

    async def replay_client_delivery(self, delivery_id):
        return self.client_delivery(delivery_id)

    def client_delivery_outcome(self, delivery_id):
        del delivery_id


class _Control:
    def __init__(self, *, steer: bool = False) -> None:
        self.store = _Store()
        self.steer_calls = 0
        self.start_calls = 0
        self.echo_started = asyncio.Event()
        self.echo_error = False
        self.echo_stalls = False
        self.release_echo = asyncio.Event()
        # a backend without an account credential owner: the model availability check admits it
        self.loop = SimpleNamespace(steer=self._steer, backend=object())
        self.runtime = SimpleNamespace(
            loop=self.loop,
            opened=SimpleNamespace(store=self.store),
            session_id="session",
        )
        self._model_inputs = SimpleNamespace(
            resolve=lambda *args, **kwargs: SimpleNamespace(
                text="hello",
                display_text="hello",
                origin=MessageOrigin.USER,
                message=None,
            )
        )
        self._steer = steer

    def turn_busy(self) -> bool:
        return self._steer

    def reject_client_turn_if_detached(self) -> None:
        pass

    def _reject_if_unhealthy(self) -> None:
        pass

    async def user_message(self, *args, **kwargs) -> None:
        del args, kwargs
        self.echo_started.set()
        if self.echo_stalls:
            await self.release_echo.wait()
        if self.echo_error:
            raise ConnectionError("echo failed")

    def start_turn(self, *args, **kwargs) -> None:
        del args, kwargs
        self.start_calls += 1

    def _steer(self, message) -> None:
        del message
        self.steer_calls += 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "reason"),
    [("publish", None), ("clear suffix", None), ("cancel admission", "clear"),
     ("cancel publication", None), ("failed append", "failed"),
     ("abort", "abort"), ("disconnect", "disconnect")],
)
async def test_claimed_steering_lifecycle(tmp_path: Path, action, reason) -> None:
    store = ConversationStore(tmp_path, session_id="session")
    assembler = ContextAssembler(store, token_budget=8_192)
    flow = StepDeliveryFlow(store, context_assembler=assembler)
    control = _Control(steer=True)
    control.runtime.opened.store = store
    control.loop.steer = store.queue_client_steering
    requests = DeliveryRequests(control)
    features = frozenset({"delivery_id"})

    async def steer(delivery_id):
        return await _deliver(requests, "steer", {"text": delivery_id, "delivery_id": delivery_id}, features)

    entered, release = asyncio.Event(), asyncio.Event()
    task = None

    async def gate(*args):
        entered.set()
        await await_or_fail(release.wait(), what="claim lifecycle release")

    try:
        assert await steer("first") == {"accepted": True}
        if action == "cancel admission":
            assembler.admit_request = gate
            task = asyncio.create_task(flow.prepare_request("after_tools", []))
            await await_or_fail(entered.wait(), what="request admission")
        else:
            prepared = await flow.prepare_request("after_tools", [])
            assert prepared.messages[-1].content == [TextContent("first")]
        claim = store.client_steering_claim
        assert claim is not None
        assert await steer("first") == {"accepted": True, "duplicate": True}
        assert store.client_delivery("first").status == "queued"
        assert store.drop_client_steering("clear") == 0
        with pytest.raises(RuntimeError, match="already claimed"):
            store.claim_client_steering()

        if action in {"clear suffix", "abort", "disconnect"}:
            assert await steer("second") == {"accepted": True}
        if action == "clear suffix":
            retry = await flow.prepare_request("retry", [])
            assert retry.messages == prepared.messages
            assert store.client_steering_claim is claim
            assert store.drop_client_steering("clear") == 1
            assert store.client_delivery("second").reason == "clear"
        if action == "cancel admission":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what="cancelled request admission")
            flow.release_active()
            next_claim = store.claim_client_steering()
            assert next_claim is not None
            with pytest.raises(RuntimeError, match="not active"):
                store.release_client_steering_claim(claim)
            with pytest.raises(RuntimeError, match="not active"):
                await store.deliver_client_steering(claim)
            store.release_client_steering_claim(next_claim)
            assert store.drop_client_steering("clear") == 1
        elif action == "cancel publication":
            store._before_committed_install = gate
            task = asyncio.create_task(flow.publish_active_steering())
            await await_or_fail(entered.wait(), what="durable steering publication")
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what="cancelled publication")
        elif action == "failed append":
            def fail_append():
                raise OSError("steering append failed")

            original = store._after_committed_mutation_started
            store._after_committed_mutation_started = fail_append
            try:
                with pytest.raises(OSError, match="steering append failed"):
                    await flow.publish_active_steering()
            finally:
                store._after_committed_mutation_started = original
            assert store.client_steering_claim is claim
            await store.drop_client_steering_async("failed")
        elif action in {"abort", "disconnect"}:
            if action == "abort":
                assert store.drop_client_steering("abort") == 2
            else:
                assert len(await store.drop_client_steering_async("disconnect")) == 2
            assert store.client_delivery("second").reason == reason
        else:
            await flow.publish_active_steering()
            await flow.publish_active_steering()  # provider retry must not republish

        flow.release_active()
        assert store.claim_client_steering() is None
        with pytest.raises(RuntimeError, match="not active"):
            await store.deliver_client_steering(claim)
        delivered = reason is None
        assert await steer("first") == (
            {"accepted": True, "duplicate": True} if delivered
            else {"accepted": False, "duplicate": True, "status": "dropped"}
        )
        status = "delivered" if delivered else "dropped"
        outcome = store.client_delivery("first")
        assert (outcome.status, outcome.reason) == (status, reason)
        assert [
            row.data["status"] for row in branch_entries(store)
            if row.type == "client_delivery" and row.data["delivery_id"] == "first"
        ] == ["queued", status]
        assert [m.content for m in branch_messages(store)] == (
            [[TextContent("first")]] if delivered else []
        )
    finally:
        release.set()
        if task is not None and not task.done():
            task.cancel()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="claim lifecycle cleanup")
        flow.release_active()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["send", "steer"])
async def test_committed_delivery_runs_work_when_echo_fails(method: str) -> None:
    control = _Control(steer=method == "steer")
    control.echo_error = True
    requests = DeliveryRequests(control)
    params = {"text": "hello", "delivery_id": f"{method}-error"}

    with pytest.raises(ConnectionError):
        await _deliver(requests, method, params, frozenset({"delivery_id"}))

    assert control.start_calls + control.steer_calls == 1
    retry = await _deliver(requests, method, params, frozenset({"delivery_id"}))
    assert retry["duplicate"] is True
    assert control.start_calls + control.steer_calls == 1


@pytest.mark.asyncio
async def test_repeat_cancel_does_not_interrupt_echo_cancellation_cleanup() -> None:
    echo_started = asyncio.Event()
    cancel_started = asyncio.Event()
    release_cancel = asyncio.Event()
    cleanup_interrupted = False
    effects: list[str] = []

    async def echo() -> None:
        nonlocal cleanup_interrupted
        echo_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancel_started.set()
            try:
                await release_cancel.wait()
            except asyncio.CancelledError:
                cleanup_interrupted = True

    request = asyncio.create_task(
        _deliver_after_commit(echo, lambda: effects.append("work"), canceled=False)
    )
    await echo_started.wait()
    request.cancel()
    await cancel_started.wait()
    await asyncio.sleep(0)
    request.cancel()
    await asyncio.sleep(0)
    release_cancel.set()

    with pytest.raises(asyncio.CancelledError):
        await request
    assert not cleanup_interrupted
    assert effects == ["work"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["send", "steer"])
async def test_cancel_cleans_up_echo_and_runs_committed_work(method: str) -> None:
    control = _Control(steer=method == "steer")
    control.echo_stalls = True
    requests = DeliveryRequests(control)
    request = asyncio.create_task(
        _deliver(requests, method,
            {"text": "hello", "delivery_id": f"{method}-cancel"},
            frozenset({"delivery_id", "user_message_event"}),
        )
    )
    await await_or_fail(control.echo_started.wait(), what="echo starts")
    request.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(request, 1)
    assert control.start_calls + control.steer_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["send", "steer"])
async def test_cancel_during_commit_runs_work_without_waiting_for_echo(method: str) -> None:
    control = _Control(steer=method == "steer")
    control.echo_stalls = True
    requests = DeliveryRequests(control)
    request: asyncio.Task[dict[str, object]] | None = None
    commit = control.store.append_client_delivery_async

    async def append_then_cancel(*args, **kwargs) -> None:
        await commit(*args, **kwargs)
        assert request is not None
        request.cancel()  # the first cancel lands after the row is durable
        await asyncio.sleep(0)

    control.store.append_client_delivery_async = append_then_cancel
    request = asyncio.create_task(
        _deliver(requests, method,
            {"text": "hello", "delivery_id": f"{method}-commit-cancel"},
            frozenset({"delivery_id", "user_message_event"}),
        )
    )

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(request), 1)
    assert control.start_calls + control.steer_calls == 1
    assert not control.echo_started.is_set()


class HeldLaterStepBackend:
    """Return scripted steps; stream and hold the last one before MESSAGE_END."""

    def __init__(self, steps: list[ScriptedTurn]) -> None:
        self.steps = steps
        self.calls = 0
        self.requests: list[list[Message]] = []
        self.streaming = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls += 1
        self.requests.append(list(messages))
        if self.calls <= len(self.steps):
            step = self.steps[self.calls - 1]
            message = Message(
                MessageRole.ASSISTANT,
                [*step.content, *(ToolUseContent(call) for call in step.tool_calls)],
            )
            yield StreamEvent(StreamEventType.MESSAGE_END, message=message)
            return
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(
            StreamEventType.MESSAGE_UPDATE, content=TextContent("still streaming")
        )
        self.streaming.set()
        await await_or_fail(self.release.wait(), what="held step release")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("still streaming")]),
        )


@pytest.mark.parametrize("answer", ["deny", "approve"])
@pytest.mark.asyncio
async def test_turn_after_tool_step_stays_busy_for_steer_and_send(
    tmp_path: Path, answer: str
) -> None:
    # achilles turn-end-race-frames.log: after a deny, the next model step was
    # streaming, yet steer got -32005 and a retried send aborted that turn.
    target = tmp_path / "input.txt"
    target.write_text("data")
    backend = HeldLaterStepBackend(
        [
            ScriptedTurn([TextContent("first turn done")]),
            ScriptedTurn(tool_calls=[ToolCall("read-1", "read", {"path": str(target)})]),
        ]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "warm up"})
        await _event(reader, "agent_end")
        await _request(reader, writer, 4, "send", {"text": "read"})
        await _event(reader, "approval_request")
        await _request(reader, writer, 5, answer, {"request_id": "read-1"})
        await _event(reader, "assistant_delta")
        await await_or_fail(backend.streaming.wait(), what="later step streaming")

        steer = await _request(
            reader,
            writer,
            6,
            "steer",
            {"text": "also this", "delivery_id": "late-steer"},
        )
        retry = await _request(
            reader,
            writer,
            7,
            "send",
            {"text": "also this", "delivery_id": "late-send"},
        )
        # steer joins the live turn; a send is OPERATION_BUSY instead of replacing it
        assert (
            steer[-1].get("result"),
            retry[-1].get("error", {}).get("code"),
        ) == ({"accepted": True}, -32004), (steer[-1], retry[-1])

        backend.release.set()
        await _event(reader, "agent_end")
        # the steer arrived during the final step, so the next turn answers it
        await _event(reader, "agent_end")
        assert backend.calls == 4
    finally:
        backend.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_send_turn_stays_busy_for_steer_after_earlier_turn_end(
    tmp_path: Path,
) -> None:
    backend = HeldLaterStepBackend([ScriptedTurn([TextContent("first turn done")])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "warm up"})
        await _event(reader, "agent_end")
        await _request(reader, writer, 4, "send", {"text": "second"})
        await _event(reader, "assistant_delta")
        await await_or_fail(backend.streaming.wait(), what="second turn streaming")

        steer = await _request(
            reader,
            writer,
            5,
            "steer",
            {"text": "also this", "delivery_id": "steer-2"},
        )
        assert steer[-1].get("result") == {"accepted": True}, steer[-1]
    finally:
        backend.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_steer_during_final_response_is_answered_by_next_turn(
    tmp_path: Path,
) -> None:
    # achilles: a steer sent while the final no-tool reply streamed was
    # accepted, then reported dropped at turn end and never answered.
    backend = HeldLaterStepBackend([])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "first"})
        await _event(reader, "assistant_delta")
        await await_or_fail(backend.streaming.wait(), what="final reply streaming")
        steer = await _request(
            reader,
            writer,
            4,
            "steer",
            {"text": "also this", "delivery_id": "final-steer"},
        )
        assert steer[-1].get("result") == {"accepted": True}, steer[-1]

        backend.release.set()
        await _event(reader, "agent_end")
        status = await _request(
            reader, writer, 5, "delivery_status", {"delivery_id": "final-steer"}
        )
        assert status[-1]["result"]["status"] != "dropped", status[-1]
        next_turn = await _frames_until_event(reader, "agent_end")
        names = [frame.get("params", {}).get("event") for frame in next_turn]
        assert "agent_start" in names and "turn_end" in names, names
        assert _replies(next_turn) == ["still streaming"]
        status = await _request(
            reader, writer, 6, "delivery_status", {"delivery_id": "final-steer"}
        )
        assert status[-1]["result"]["status"] == "delivered"
        assert backend.calls == 2
        steered = [
            block.text
            for message in backend.requests[1]
            for block in message.content
            if isinstance(block, TextContent)
        ]
        assert steered.count("also this") == 1, steered
        assert not server.controllers.attached().runtime.loop.has_pending_steering
    finally:
        backend.release.set()
        await close_serve(server, writer)


class OneAtATimeBackend:
    """Stream and hold the first reply; answer later requests at once."""

    def __init__(self) -> None:
        self.requests: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self.streaming = asyncio.Event()
        self.release = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.requests.append(
            [
                block.text
                for message in messages
                for block in message.content
                if isinstance(block, TextContent)
            ]
        )
        number = len(self.requests)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if number == 1:
                yield StreamEvent(StreamEventType.MESSAGE_START)
                yield StreamEvent(
                    StreamEventType.MESSAGE_UPDATE, content=TextContent("reply1")
                )
                self.streaming.set()
                await await_or_fail(self.release.wait(), what="first reply release")
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent(f"reply{number}")]),
            )
        finally:
            self.active -= 1


@pytest.mark.asyncio
async def test_send_after_turn_end_and_queued_steer_start_one_turn(
    tmp_path: Path,
) -> None:
    # review of #1323: a send between turn_end and the end-of-turn steering
    # check started a turn, then the check started a second one on the same loop.
    backend = OneAtATimeBackend()
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    control = server.controllers.attached().control
    original_event = control._event
    original_start = control.start_turn
    at_agent_end = asyncio.Event()
    publish_agent_end = asyncio.Event()
    turns: list[asyncio.Task[None]] = []

    async def hold_first_agent_end(event: StreamEvent, *args: Any, **kwargs: Any):
        if event.type is StreamEventType.AGENT_END and not at_agent_end.is_set():
            at_agent_end.set()
            await await_or_fail(publish_agent_end.wait(), what="agent_end release")
        return await original_event(event, *args, **kwargs)

    def record_start(*args: Any, **kwargs: Any) -> None:
        original_start(*args, **kwargs)
        turns.append(control._turn_task)

    # test-contract: seam serve has no public hold between turn_end and agent_end
    control._event = hold_first_agent_end
    # test-contract: seam serve has no public turn-start observation
    control.start_turn = record_start
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "first"})
        await await_or_fail(backend.streaming.wait(), what="first reply streaming")
        steer = await _request(
            reader, writer, 4, "steer", {"text": "steered", "delivery_id": "s1"}
        )
        assert steer[-1].get("result") == {"accepted": True}, steer[-1]
        backend.release.set()
        await await_or_fail(at_agent_end.wait(), what="first turn_end published")
        sent = await _request(reader, writer, 5, "send", {"text": "user next"})
        assert sent[-1]["result"]["accepted"] is True, sent[-1]
        publish_agent_end.set()
        await await_or_fail(
            asyncio.gather(*turns, return_exceptions=True), what="started turns"
        )

        assert backend.max_active == 1, backend.requests
        assert len(backend.requests) == 2, backend.requests
        assert backend.requests[1].count("user next") == 1, backend.requests
        assert backend.requests[1].count("steered") == 1, backend.requests
        assert len(turns) == 2, turns
        status = await _request(
            reader, writer, 6, "delivery_status", {"delivery_id": "s1"}
        )
        assert status[-1]["result"]["status"] == "delivered"
        assert not server.controllers.attached().runtime.loop.has_pending_steering
    finally:
        publish_agent_end.set()
        backend.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_late_steer_is_dropped_when_connected_client_loses_mcp_bindings(
    tmp_path: Path,
) -> None:
    backend = HeldLaterStepBackend([])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)

    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {
                "protocol_version": "1.2",
                "features": ["delivery_id", "session_history_fidelity"],
            },
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "first"})
        await await_or_fail(backend.streaming.wait(), what="final reply streaming")
        steer = await _request(
            reader,
            writer,
            4,
            "steer",
            {"text": "also this", "delivery_id": "unbound-steer"},
        )
        assert steer[-1].get("result") == {"accepted": True}, steer[-1]
        # test-contract: seam serve has no public way to lose MCP bindings mid-turn
        server.controllers.attached().control._mcp_binding_required = True
        server.controllers.attached().control._active_mcp_bindings = {}

        backend.release.set()
        dropped = await _event(reader, "delivery_status")
        assert dropped["delivery_id"] == "unbound-steer"
        assert dropped["status"] == "dropped"
        assert dropped["reason"] == "turn_end"
        status = await _request(
            reader, writer, 5, "delivery_status", {"delivery_id": "unbound-steer"}
        )
        assert status[-1]["result"]["status"] == "dropped", status[-1]
        assert backend.calls == 1
        assert not server.controllers.attached().runtime.loop.has_pending_steering
    finally:
        backend.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_send_holding_its_echo_orders_against_end_of_turn_steering(
    tmp_path: Path,
) -> None:
    # a send that passed its busy check is still echoing when the finished turn
    # decides about its unread steer; without one guard both start a turn.
    backend = OneAtATimeBackend()
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    control = server.controllers.attached().control
    deliveries = control.deliveries
    original_event = control._event
    original_echo = control.user_message
    original_start = control.start_turn
    original_continue = deliveries.continue_after_turn
    at_agent_end = asyncio.Event()
    publish_agent_end = asyncio.Event()
    echo_held = asyncio.Event()
    release_echo = asyncio.Event()
    decision_entered = asyncio.Event()
    turns: list[asyncio.Task[None]] = []
    send: asyncio.Task[list[dict[str, Any]]] | None = None

    async def hold_first_agent_end(event: StreamEvent, *args: Any, **kwargs: Any):
        if event.type is StreamEventType.AGENT_END and not at_agent_end.is_set():
            at_agent_end.set()
            await await_or_fail(publish_agent_end.wait(), what="agent_end release")
        return await original_event(event, *args, **kwargs)

    async def hold_send_echo(text: str, mode: str, *args: Any, **kwargs: Any) -> None:
        if mode == "send" and text == "user next":
            echo_held.set()
            await await_or_fail(release_echo.wait(), what="send echo release")
        await original_echo(text, mode, *args, **kwargs)

    def record_start(*args: Any, **kwargs: Any) -> None:
        original_start(*args, **kwargs)
        turns.append(control._turn_task)

    async def enter_decision(*args: Any, **kwargs: Any) -> None:
        decision_entered.set()
        await original_continue(*args, **kwargs)

    # test-contract: seam serve has no public hold between turn_end and agent_end
    control._event = hold_first_agent_end
    # test-contract: seam serve has no public hold inside a send's echo
    control.user_message = hold_send_echo
    # test-contract: seam serve has no public turn-start observation
    control.start_turn = record_start
    # test-contract: seam serve has no public end-of-turn decision observation
    deliveries.continue_after_turn = enter_decision
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["delivery_id"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "first"})
        await await_or_fail(backend.streaming.wait(), what="first reply streaming")
        steer = await _request(
            reader, writer, 4, "steer", {"text": "steered", "delivery_id": "s2"}
        )
        assert steer[-1].get("result") == {"accepted": True}, steer[-1]
        backend.release.set()
        await await_or_fail(at_agent_end.wait(), what="first turn_end published")
        send = asyncio.create_task(
            _request(reader, writer, 5, "send", {"text": "user next"})
        )
        await await_or_fail(echo_held.wait(), what="send echo held")
        publish_agent_end.set()
        await await_or_fail(decision_entered.wait(), what="end-of-turn decision")
        release_echo.set()
        sent = await await_or_fail(send, what="send response")
        assert sent[-1]["result"]["accepted"] is True, sent[-1]
        await await_or_fail(
            asyncio.gather(*turns, return_exceptions=True), what="started turns"
        )

        assert backend.max_active == 1, backend.requests
        assert len(backend.requests) == 2, backend.requests
        assert backend.requests[1].count("user next") == 1, backend.requests
        assert backend.requests[1].count("steered") == 1, backend.requests
        assert len(turns) == 2, turns
        status = await _request(
            reader, writer, 6, "delivery_status", {"delivery_id": "s2"}
        )
        assert status[-1]["result"]["status"] == "delivered"
    finally:
        publish_agent_end.set()
        release_echo.set()
        backend.release.set()
        if send is not None:
            await asyncio.wait_for(asyncio.gather(send, return_exceptions=True), 10)
        await close_serve(server, writer)
