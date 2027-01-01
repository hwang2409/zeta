"""Real-socket tests for the native frontend server."""

from __future__ import annotations

import ast
import asyncio
import fcntl
import inspect
import json
import logging
import multiprocessing
import os
import queue
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable
from contextlib import aclosing, closing, contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from websockets.asyncio.client import connect

import zeta.accounts.session as account_session_module
import zeta.agent.pending_delivery as pending_delivery_module
import zeta.core.slash as core_slash
import zeta.server.handlers.history as history_module
import zeta.server.protocol as protocol_module
from tests.support.approval_seed import seed_approval_request
from tests.support.branch_reads import branch_entries, branch_messages, resident_entries
from tests.support.completion import completion_control
from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import (
    FakeBackend,
    OfflineBackend,
    PerActorFakeBackend,
    ScriptedTurn,
)
from tests.support.notification_fixtures import (
    ORPHAN_NOTICE_KINDS,
    bind_notice_owner,
    notification_payloads,
    publish_child_notice,
    seed_child_idle,
    seed_completion,
    seed_completion_once,
)
from tests.support.owned import await_or_fail
from tests.support.processes import readline_ready, wait_for_path_command
from tests.support.raw_frames import without_instance_id
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient, check_schema
from tests.support.server_client import (
    EventOwner,
    assert_event_order,
    event_owner,
    frames_for_call,
    open_serve_tcp,
    read_until,
    tcp_token,
)
from tests.support.server_client import (
    event as _buffered_event,
)
from tests.support.server_client import (
    frames_until_event as _buffered_frames_until_event,
)
from tests.support.server_client import (
    read as _buffered_read,
)
from tests.support.server_client import (
    read_raw as _read_raw,
)
from tests.support.server_client import (
    request as _buffered_request,
)
from tests.support.server_client import (
    send as _send,
)
from tests.support.sockets import short_socket_path as _socket_path
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import (
    AccountCredentialLockTimeoutError,
    AccountId,
    AccountStore,
    AccountUsage,
)
from zeta.attention_records import AttentionStore
from zeta.config.settings import SettingsError
from zeta.core.approval import ApprovalDecision, ApprovalPolicy, ApprovalRequest
from zeta.core.session import SessionManager, SessionMetadata, persist_metadata_change
from zeta.core.session_files import read_reference_generation
from zeta.core.slash import compaction_history as original_history
from zeta.core.store import (
    ConversationEntry,
    ConversationIntegrityError,
    ConversationStore,
)
from zeta.core.store._validation import NOTIFICATION_KINDS
from zeta.mcp.oauth_store import MCPCredentialStore, MCPOAuthToken, token_store_path
from zeta.models.catalog import REMOVED_PROVIDER_ERROR
from zeta.oauth import OAuthTokens
from zeta.project_errors import ProjectRegistryBusyError
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import (
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    harness_notice,
    with_message_origin,
)
from zeta.providers.completion import owned_completion
from zeta.providers.ollama import OllamaBackend
from zeta.runtime.foreground_events import ForegroundEventPublisher
from zeta.runtime.loop import AgentLoop
from zeta.runtime.loop.empty_turn import DispatchProgress, empty_turn_error
from zeta.server import ZetaServer
from zeta.server.approval_lifecycle import (
    ApprovalLifecycle,
    Cancel,
    Start,
    approval_display_fields,
)
from zeta.server.approval_settlement.approval_grants import GrantPublication
from zeta.server.approval_settlement.owner import queue_traceback
from zeta.server.connections import Admission
from zeta.server.control import ServeControl
from zeta.server.event_contract import (
    LIVE_NOTIFICATION_KINDS,
    NOTIFICATION_WIRE_EVENTS,
    STREAM_EVENT_WIRE_EVENTS,
    notification_wire_event,
    tool_end,
)
from zeta.server.handlers import registry
from zeta.server.protocol import (
    MAX_FRAME_BYTES,
    MAX_REQUEST_ID_BYTES,
    EventDescriptor,
    FrameCodec,
    SlashResultKindDescriptor,
)
from zeta.server.server import _Client
from zeta.server.slash_commands import _SERVE_MCP_VERBS, ServerSlashSession
from zeta.session_retention import RetentionPlanner, retention_authority
from zeta.session_retention.pin import RETENTION_PIN_FILENAME
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.storage_format import open_writer
from zeta.tui.render import render_event
from zeta.upgrade import watch as upgrade_watch

pytest_plugins = ("tests.support.socket_fixtures",)

# A hang guard for waits on real frames, not a speed limit: a loaded CI
# runner can take more than a few seconds between frames.
TIMEOUT = 30


async def _open_session(home: Path, session_id: str):
    return await asyncio.to_thread(SessionManager(home).open, session_id)


def _hold_registry_lock_after_start(
    home: str,
    warmed: multiprocessing.synchronize.Event,
    start: multiprocessing.synchronize.Event,
    ready: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
) -> None:
    # Warm up this spawned process (import plus opening the home fd) and signal
    # `warmed` before the test starts timing the lock handoff. Only the flock
    # itself then falls inside the `ready` deadline. Without this, slow spawn
    # startup on a loaded CI runner can miss the deadline, the lock never looks
    # held, and the account-lock timeout never reaches serve.
    store = AccountStore(home)
    with store._home() as home_fd:
        warmed.set()
        assert start.wait(timeout=30), "hang: set_settings never reached the lock"
        with store._registry_guard(home_fd):
            ready.set()
            assert release.wait(timeout=30), "hang: test never released the lock"


def test_every_durable_notification_kind_has_an_explicit_wire_event() -> None:
    assert NOTIFICATION_KINDS
    assert not (set(NOTIFICATION_KINDS) & LIVE_NOTIFICATION_KINDS)
    assert set(NOTIFICATION_WIRE_EVENTS) == set(NOTIFICATION_KINDS) | LIVE_NOTIFICATION_KINDS
    assert all(
        event != "sub_agent_receipt" or kind == "agent_completion"
        for kind, event in NOTIFICATION_WIRE_EVENTS.items()
    )


def test_every_stream_event_has_a_wire_mapping() -> None:
    assert set(STREAM_EVENT_WIRE_EVENTS) == set(StreamEventType)
    assert all(STREAM_EVENT_WIRE_EVENTS.values())
    assert STREAM_EVENT_WIRE_EVENTS[StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED] is (
        EventDescriptor.NOTIFICATION_CONTEXT_ASSOCIATED
    )
    assert EventDescriptor.NOTIFICATION_CONTEXT_CLAIMED not in STREAM_EVENT_WIRE_EVENTS.values()


@pytest.mark.asyncio
async def test_canceled_write_to_stalled_client_aborts_within_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.05)

    class StalledTransport:
        def __init__(self) -> None:
            self.aborted = False
            self.closed = asyncio.Event()

        def abort(self) -> None:
            self.aborted = True
            self.closed.set()

    class StalledWriter:
        def __init__(self) -> None:
            self.transport = StalledTransport()
            self.entered = asyncio.Event()

        def write(self, payload: bytes) -> None:
            self.entered.set()

        async def drain(self) -> None:
            await asyncio.wait_for(self.transport.closed.wait(), TIMEOUT)
            raise ConnectionResetError("aborted")

    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    writer = StalledWriter()
    client = _Client(server, asyncio.StreamReader(), writer)
    frame = client.codec.notification(EventDescriptor.SUB_AGENT_RECEIPT, "session-1", data={})
    publish = asyncio.create_task(client._write(frame))
    await asyncio.wait_for(writer.entered.wait(), TIMEOUT)
    publish.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(publish, 2)
    assert writer.transport.aborted
    assert not client._write_lock.locked()


@pytest.mark.asyncio
async def test_canceled_write_ignoring_abort_and_cancel_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.05)
    release = asyncio.Event()
    drain_exited = asyncio.Event()

    class StubbornWriter:
        def write(self, payload: bytes) -> None:
            pass

        async def drain(self) -> None:
            try:
                while not release.is_set():
                    try:
                        await asyncio.wait_for(release.wait(), 10)
                    except asyncio.CancelledError:
                        continue
            finally:
                drain_exited.set()

    started = asyncio.Event()
    codec = protocol_module.FrameCodec()
    original = codec.write

    async def write(writer: object, payload: bytes) -> bool:
        started.set()
        return await original(writer, payload)

    codec.write = write  # type: ignore[method-assign]
    outcomes: list[bool] = []

    async def publish() -> None:
        try:
            await protocol_module.finish_frame_write(
                codec, StubbornWriter(), codec.response(None, {})
            )
        except protocol_module.FrameWriteCancelled as cancelled:
            outcomes.append(cancelled.written)
            raise

    task = asyncio.create_task(publish())
    try:
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=2)
        assert done == {task}
        assert outcomes == [False]
    finally:
        release.set()
        await await_or_fail(drain_exited.wait(), what="cancellation-resistant drain")
        with suppress(protocol_module.FrameWriteCancelled):
            await await_or_fail(task, what="canceled frame write")


@pytest.mark.asyncio
async def test_server_close_owns_cancellation_resistant_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.01)
    started = asyncio.Event()
    release = asyncio.Event()

    class Writer:
        class Transport:
            def abort(self) -> None:
                pass

        transport = Transport()

        def write(self, payload: bytes) -> None:
            pass

        async def drain(self) -> None:
            started.set()
            while not release.is_set():
                try:
                    await asyncio.wait_for(release.wait(), 10)
                except asyncio.CancelledError:
                    if getattr(self, "cancels", 0) < 2:
                        self.cancels = getattr(self, "cancels", 0) + 1
                        continue
                    raise

    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    client = _Client(server, asyncio.StreamReader(), Writer())
    before = set(asyncio.all_tasks())
    write = asyncio.create_task(client._write_physical(client.codec.response(None, {})))
    try:
        await await_or_fail(started.wait(), what="write start")
        write.cancel()
        with pytest.raises(protocol_module.FrameWriteCancelled):
            await await_or_fail(write, what="canceled write")
        orphaned = tuple(
            task
            for task in asyncio.all_tasks()
            if task not in before
            and not task.done()
            and task.get_coro().__qualname__ == "FrameCodec.write"
        )
        assert len(orphaned) == 1
        await await_or_fail(server.close(), what="server close")
        assert all(task.done() or task.cancelled() for task in orphaned)
    finally:
        release.set()
        pending = [
            task
            for task in asyncio.all_tasks()
            if task not in before and not task.done()
        ]
        for task in pending:
            task.cancel()
        await await_or_fail(
            asyncio.gather(write, *pending, return_exceptions=True),
            what="write cleanup",
        )
        if server.connections is not None:
            await await_or_fail(server.close(), what="server cleanup")


@pytest.mark.asyncio
async def test_server_close_drains_write_registered_during_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.01)
    started = asyncio.Event()
    release = asyncio.Event()

    class Writer:
        class Transport:
            def abort(self) -> None:
                pass

        transport = Transport()

        def write(self, payload: bytes) -> None:
            pass

        async def drain(self) -> None:
            started.set()
            while not release.is_set():
                try:
                    await asyncio.wait_for(release.wait(), 10)
                except asyncio.CancelledError:
                    self.cancels = getattr(self, "cancels", 0) + 1
                    if self.cancels >= 3:
                        raise

        def close(self) -> None:
            pass

        async def wait_closed(self) -> None:
            pass

    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    client = _Client(server, asyncio.StreamReader(), Writer())
    assert server.connections is not None
    registry = server.connections
    registry.negotiate_role(client, "controller", "1.0", frozenset())
    before = set(asyncio.all_tasks())
    sending = asyncio.create_task(registry.send(client, client.codec.response(None, {})))
    real_aclose = registry.aclose

    async def skip_aclose() -> None:
        pass

    registry.aclose = skip_aclose  # type: ignore[method-assign]
    try:
        await await_or_fail(started.wait(), what="registered write start")
        physical = tuple(
            task
            for task in asyncio.all_tasks()
            if task not in before
            and not task.done()
            and task.get_coro().__qualname__ == "FrameCodec.write"
        )
        assert len(physical) == 1
        await await_or_fail(server.close(), what="server close")
        assert all(task.done() or task.cancelled() for task in physical)
    finally:
        release.set()
        for task in asyncio.all_tasks():
            if task not in before and not task.done():
                task.cancel()
        await await_or_fail(
            asyncio.gather(sending, return_exceptions=True), what="registered write cleanup"
        )
        await await_or_fail(real_aclose(), what="registry cleanup")


@pytest.mark.asyncio
async def test_server_close_survives_orphaned_write_settling_during_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.01)
    started = asyncio.Event()
    stall = asyncio.get_running_loop().create_future()
    gate = asyncio.get_running_loop().create_future()

    class Writer:
        class Transport:
            def abort(self) -> None:
                pass

        transport = Transport()

        def write(self, payload: bytes) -> None:
            pass

        async def drain(self) -> None:
            started.set()
            try:
                await asyncio.wait_for(stall, 10)
            except asyncio.CancelledError:
                pass  # resist the abort-time cancel so the write stays orphaned
            await asyncio.wait_for(gate, 10)

    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    await await_or_fail(server.start(), what="server start")
    listener = server._server
    assert listener is not None and listener.is_serving()
    client = _Client(server, asyncio.StreamReader(), Writer())
    write = asyncio.create_task(client._write_physical(client.codec.response(None, {})))
    assert server.connections is not None
    real_aclose = server.connections.aclose

    async def settle_orphan_then_aclose() -> None:
        await real_aclose()
        # The orphaned write finishes in the step right before the frame
        # owner closes, so its done callback runs inside the owner's close.
        gate.set_result(None)
        await asyncio.sleep(0)

    server.connections.aclose = settle_orphan_then_aclose  # type: ignore[method-assign]
    try:
        await await_or_fail(started.wait(), what="write start")
        write.cancel()
        with pytest.raises(protocol_module.FrameWriteCancelled):
            await await_or_fail(write, what="canceled write")
        await await_or_fail(server.close(), what="server close")
        assert not listener.is_serving()
    finally:
        if not gate.done():
            gate.set_result(None)
        if listener.is_serving():
            listener.close()
            await await_or_fail(listener.wait_closed(), what="listener cleanup")


@pytest.mark.asyncio
async def test_repeated_stalled_unix_writes_close_each_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.01)
    path = _socket_path(tmp_path)
    peers: list[asyncio.StreamWriter] = []
    accepted: asyncio.Queue[asyncio.StreamWriter] = asyncio.Queue()

    async def accept(
        _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        peers.append(writer)
        await accepted.put(writer)

    server = await asyncio.start_unix_server(accept, path=str(path))
    writers: list[asyncio.StreamWriter] = []
    try:
        for _ in range(20):
            _reader, writer = await asyncio.open_unix_connection(str(path))
            writers.append(writer)
            peer = await asyncio.wait_for(accepted.get(), 1)
            # Keep the peer open and never read its socket.
            assert not peer.is_closing()
            write_started = asyncio.Event()
            codec = protocol_module.FrameCodec()
            original_write = codec.write

            async def write(
                target: object,
                payload: bytes,
                *,
                _original=original_write,
                _started=write_started,
            ) -> bool:
                _started.set()
                return await _original(target, payload)

            codec.write = write  # type: ignore[method-assign]
            large_frame = codec.response(
                None, "x" * (protocol_module.MAX_FRAME_BYTES - 64)
            )
            assert len(large_frame) > 1_000_000
            task = asyncio.create_task(
                protocol_module.finish_frame_write(codec, writer, large_frame)
            )
            await asyncio.wait_for(write_started.wait(), 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            assert writer.transport is not None
            assert writer.transport.is_closing()

        assert not hasattr(protocol_module, "_DETACHED_FRAME_WRITES")
    finally:
        for writer in [*writers, *peers]:
            writer.close()
        await asyncio.wait_for(
            asyncio.gather(
                *(writer.wait_closed() for writer in [*writers, *peers]),
                return_exceptions=True,
            ),
            10,
        )
        server.close()
        await server.wait_closed()
        path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_live_slow_write_is_not_aborted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.01)
    release = asyncio.Event()

    class Writer:
        def __init__(self) -> None:
            self.aborted = False

        def write(self, payload: bytes) -> None:
            pass

        async def drain(self) -> None:
            await asyncio.wait_for(release.wait(), 10)

        class Transport:
            def abort(self) -> None:
                raise AssertionError("live write was aborted")

        transport = Transport()

    writer = Writer()
    codec = protocol_module.FrameCodec()
    task = asyncio.create_task(
        protocol_module.finish_frame_write(codec, writer, codec.response(None, {}))
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0.03)
    assert not task.done()
    release.set()
    assert await asyncio.wait_for(task, 1)
    assert not hasattr(protocol_module, "_DETACHED_FRAME_WRITES")


@pytest.mark.asyncio
async def test_abort_error_still_completes_canceled_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 0.01)
    started = asyncio.Event()

    class Writer:
        def write(self, payload: bytes) -> None:
            pass

        async def drain(self) -> None:
            await asyncio.wait_for(started.wait(), 10)

        class Transport:
            def abort(self) -> None:
                raise RuntimeError("already closed")

        transport = Transport()

    writer = Writer()
    codec = protocol_module.FrameCodec()
    task = asyncio.create_task(
        protocol_module.finish_frame_write(codec, writer, codec.response(None, {}))
    )
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not hasattr(protocol_module, "_DETACHED_FRAME_WRITES")


@pytest.mark.asyncio
async def test_canceled_write_surfaces_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(protocol_module, "FRAME_CANCEL_GRACE", 1.0)
    fail = asyncio.Event()

    class FailingWriter:
        def write(self, payload: bytes) -> None:
            pass

        async def drain(self) -> None:
            await asyncio.wait_for(fail.wait(), 10)
            raise RuntimeError("codec bug")

    task = asyncio.create_task(
        protocol_module.finish_frame_write(
            protocol_module.FrameCodec(),
            FailingWriter(),
            protocol_module.FrameCodec().response(None, {}),
        )
    )
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    fail.set()
    with pytest.raises(RuntimeError, match="codec bug"):
        await asyncio.wait_for(task, 2)


def test_serve_maps_account_state_unknown() -> None:
    assert (
        STREAM_EVENT_WIRE_EVENTS[StreamEventType.ACCOUNT_STATE_UNKNOWN]
        == "account_state_unknown"
    )


@pytest.mark.asyncio
async def test_serve_maps_real_list_attention_tool_result(tmp_path: Path) -> None:
    def prepare():
        manager = SessionManager(tmp_path)
        project = manager.project_registry.create_project("alpha", "Alpha")
        current = manager.create(
            provider="codex", model="fake", project_id=project.project_id
        )
        predecessor = manager.create(
            provider="codex", model="fake", project_id=project.project_id
        )
        record = AttentionStore(
            predecessor.store.session_dir, writer_epoch=5
        ).request(
            session_id=predecessor.store.session_id,
            project_id=project.project_id,
            entry_id=None,
            entry_seq=None,
            title="Choose a path",
            why="The predecessor stopped.",
        )
        predecessor.store.close()
        return manager, project, current, predecessor.store.session_id, record

    manager, project, current, predecessor_id, record = await asyncio.to_thread(
        prepare
    )
    loop = AgentLoop(
        FakeBackend([]),
        current.store,
        max_turns=1,
        skill_catalog=SkillCatalog.empty(),
        root_project_id=project.project_id,
        project_registry=manager.project_registry,
    )
    call = ToolCall("attention-list", "list_attention", {})
    result = await loop.tool_registry.execute(call)
    policy_store = ConversationStore(tmp_path / "serve")
    policy = ApprovalPolicy(store=policy_store)
    client = ServeControl(
        SimpleNamespace(),
        SimpleNamespace(policy=policy, state=None),
        ForegroundEventPublisher(),
    )
    notifications: list[tuple[str, dict[str, object]]] = []

    async def notify(
        event: str, session_id: str | None, **fields: object
    ) -> None:
        del session_id
        notifications.append((event, fields))

    client._notify = notify
    await client._event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                result["content"][0]["text"],
                structured_content=result["structuredContent"],
            ),
        ),
        session_id=current.store.session_id,
        background=True,
    )

    wire_result = notifications[0][1]["tool_result"]
    item = wire_result["structured_content"]["items"][0]
    assert item["id"] == record.id
    assert item["owning_session"] == predecessor_id
    await loop.close()
    policy_store.close()
    current.store.close()


def test_agent_status_lost_reason_survives_serve_tool_mapping() -> None:
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("status-1", "agent_status", {"handle": "root:1"}),
        tool_result=ToolResult(
            tool_call_id="status-1",
            content="child root:1: state: failed; reason: lost: owner process exited",
            structured_content={
                "children": [
                    {
                        "handle": "root:1",
                        "state": "failed",
                        "reason": "lost: owner process exited",
                    }
                ]
            },
        ),
    )

    mapped = tool_end(event, fidelity=True)

    assert mapped["tool_result"]["structured_content"]["children"][0] == {
        "handle": "root:1",
        "state": "failed",
        "reason": "lost: owner process exited",
    }


def test_server_sends_only_wire_map_event_names() -> None:
    tree = ast.parse(dedent(inspect.getsource(_Client)))
    literal_notifications = [
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_notify"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ]

    assert literal_notifications == []


@pytest.mark.asyncio
async def test_protocol_1_1_client_receives_sub_agent_receipt_for_known_kinds(
    tmp_path: Path,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        hello = (
            await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        )[-1]["result"]
        assert hello["protocol_version"] == "1.1"
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        session_id = server.controllers.attached().runtime.session_id
        for kind in NOTIFICATION_KINDS:
            await server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.AGENT_NOTIFICATION,
                    data={"kind": kind},
                ),
                session_id=session_id,
            )
        # Read through a later response so both missing and extra events fail without a wait.
        await _send(reader, writer, 3, "list_sessions")
        frames = await read_until(reader, lambda frame: frame.get("id") == 3, what="legacy notification fence")
        expected = [
            ("sub_agent_receipt", kind)
            for kind in NOTIFICATION_KINDS
            if not notification_wire_event(kind, "1.1").features
        ]
        assert [
            (frame["params"]["event"], frame["params"]["data"]["kind"])
            for frame in frames if "params" in frame
        ] == expected
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_protocol_1_2_client_receives_explicit_notification_events(
    tmp_path: Path,
) -> None:
    initialize_storage_home(tmp_path)
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        hello = (
            await _request(reader, writer, 1, "hello", {"protocol_version": "1.2", "features": ["child_runs", "child_recovery", "watch_v1"]})
        )[-1]["result"]
        assert hello["protocol_version"] == "1.2"
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        runtime = server.controllers.attached().runtime
        session_id = runtime.session_id
        payloads = notification_payloads()
        payloads["child_question"]["agent_description"] = "nested verifier"
        entries = runtime.opened.store.append_many(
            ("notification", payloads[kind]) for kind in NOTIFICATION_KINDS
        )
        live_payloads = [{**entry.data, "notification_id": entry.id} for entry in entries]
        live_payloads.append({"kind": "future_kind"})
        for data in live_payloads:
            await server.controllers.attached().control._event(
                StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=data),
                session_id=session_id,
            )
        notifications = [(await _read(reader))["params"] for _ in live_payloads]

        assert [item["event"] for item in notifications] == [
            *(NOTIFICATION_WIRE_EVENTS[kind] for kind in NOTIFICATION_KINDS),
            "sub_agent_receipt",
        ]
        [watch_notice] = [item for item in notifications if item["event"] == "watch_result"]
        check_schema(watch_notice, "/events/watch_result/params")
        expected_payloads = {
            **payloads,
            "agent_completion": {**payloads["agent_completion"], "model": None},
            "watch_result": {
                "kind": "watch_result", "origin": "notification",
                "result_id": payloads["watch_result"]["result_id"], "status": "accepted",
            },
        }
        assert [item["data"] for item in notifications] == [
            {**expected_payloads[kind], "notification_id": entry.id}
            for kind, entry in zip(NOTIFICATION_KINDS, entries, strict=True)
        ] + [{"kind": "future_kind"}]

        history = (
            await _request(reader, writer, 3, "session_history", {"session_id": session_id})
        )[-1]["result"]["messages"]
        by_id = {row["id"]: row["notification"] for row in history if "notification" in row}
        # History intentionally rewrites project inbox text, which is not a child notice.
        for kind, entry in zip(NOTIFICATION_KINDS, entries, strict=True):
            if kind != "project_inbox":
                assert by_id[entry.id] == expected_payloads[kind]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_child_message_delivered_event_maps_from_background_run(
    tmp_path: Path,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        session_id = server.controllers.attached().runtime.session_id
        await server.controllers.attached().control._event(
            StreamEvent(
                StreamEventType.CHILD_MESSAGE_DELIVERED,
                data={"child_label": "worker", "preview": "check the retry"},
            ),
            session_id=session_id,
        )

        notification = await _read(reader)
        assert notification["params"] == {
            "event": "child_message_delivered",
            "session_id": session_id,
            "data": {"child_label": "worker", "preview": "check the retry"},
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_retention_stays_dormant_until_requested_session(
    tmp_path: Path,
) -> None:
    initialize_storage_home(tmp_path)
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":11}\n')
    lease = await asyncio.to_thread(open_writer, tmp_path)
    try:
        def seed_retention() -> None:
            with RetentionPlanner(tmp_path, lease) as planner:
                assert planner.run_pass(days=30).complete
            assert retention_authority(tmp_path, lease, days=lambda: 30).applied

        await asyncio.to_thread(seed_retention)
    finally:
        await asyncio.to_thread(lease.close)

    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader = writer = None
    try:
        reader, writer = await _connect(server)
        assert server._retention_owner is not None
        frames = await _request(
            reader, writer, 1, "hello",
            {"protocol_version": "1.1", "features": ["session_retention"]},
        )
        assert not any(
            frame.get("params", {}).get("event") == "session_retention"
            for frame in frames
        )
    finally:
        if writer is not None:
            await close_serve(server, writer)
        else:
            await server.close()

    assert (tmp_path / "retention-arm.json").is_file()
    assert (tmp_path / "retention-state.json").is_file()

    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader = writer = None
    try:
        reader, writer = await _connect(server)
        await _request(
            reader, writer, 1, "hello",
            {"protocol_version": "1.1", "features": ["session_retention"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        assert server._retention_owner is not None
        assert server._retention_owner.task is not None
    finally:
        if writer is not None:
            await close_serve(server, writer)
        else:
            await server.close()


def test_removed_fake_provider_has_clear_serve_error(tmp_path: Path) -> None:
    with pytest.raises(
        SettingsError,
        match=REMOVED_PROVIDER_ERROR,
    ):
        ZetaServer(home=tmp_path, cwd=tmp_path, provider="fake", port=0)


@pytest.mark.asyncio
async def test_removed_fake_provider_has_clear_new_session_error(
    tmp_path: Path,
) -> None:
    server = ZetaServer(home=tmp_path, cwd=tmp_path, provider="codex", port=0)
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        response = (
            await _request(
                reader,
                writer,
                2,
                "new_session",
                {"provider": "fake"},
            )
        )[-1]
        assert response["error"] == {
            "code": -32602,
            "message": REMOVED_PROVIDER_ERROR,
        }
    finally:
        await close_serve(server, writer)


@pytest.fixture(autouse=True)
def _controlled_terminal_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.delenv("COLORTERM", raising=False)


def test_approval_wire_payload_includes_live_display_label(tmp_path: Path) -> None:
    request = ApprovalRequest(
        "approval",
        ToolCall("approval", "inbox", {"action": "send", "project": "p_beta"}),
        label="beta (p_beta)",
    )
    approvals = _bare_approval_lifecycle(tmp_path)

    try:
        payload = approvals.observe(request)
        assert payload["label"] == "beta (p_beta)"
    finally:
        approvals._policy().store.close()


def test_delegated_approval_payload_includes_execution_context() -> None:
    request = ApprovalRequest(
        "child-write",
        ToolCall("child-write", "write", {"path": "src/file.py"}),
        effective_cwd="/worktree",
        resolved_path="/worktree/src/file.py",
    )

    assert approval_display_fields(request) == {
        "approval_display": {
            "effective_cwd": "/worktree",
            "resolved_path": "/worktree/src/file.py",
        }
    }


async def _connect(server: ZetaServer):
    await asyncio.wait_for(server.start(), TIMEOUT)
    if server.port is None:
        return await asyncio.wait_for(
            asyncio.open_unix_connection(str(server.socket_path)), TIMEOUT
        )
    return await asyncio.wait_for(
        open_serve_tcp(server), TIMEOUT
    )


_read = _buffered_read
_request = _buffered_request
_frames_until_event = _buffered_frames_until_event
_event = _buffered_event


def _named_events(frames: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [
        frame["params"]
        for frame in frames
        if frame.get("params", {}).get("event") == name
    ]


async def _frames_until_eof(reader: asyncio.StreamReader) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    while line := await asyncio.wait_for(reader.readline(), TIMEOUT):
        frames.append(json.loads(line))
    return frames


class OAuthRefreshFailureBackend:
    def __init__(self, driver: Any, status_code: int) -> None:
        self.driver = driver
        self.status_code = status_code

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    self.status_code, json={"error": "invalid_grant"}
                )
            )
        ) as client:
            await self.driver.refresh("expired-refresh", client)
        if False:
            yield


class FailingWakeBackend:
    def __init__(self) -> None:
        self.calls = 0

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.calls += 1
        if False:
            yield
        raise RuntimeError("boom")


class DisconnectThenSucceedBackend:
    def __init__(self) -> None:
        self.calls = 0
        self.started = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await await_or_fail(
                asyncio.Event().wait(), what="first completion cancellation"
            )
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("retried")]),
        )


class AbortTwiceThenSucceedBackend:
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.started = [asyncio.Event(), asyncio.Event()]

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls.append(messages)
        call_index = len(self.calls) - 1
        if call_index < len(self.started):
            self.started[call_index].set()
            await await_or_fail(
                asyncio.Event().wait(), what="repeated completion cancellation"
            )
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("retried")]),
        )


class BlockingThenCaptureBackend:
    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.started = asyncio.Event()
        self.second_started = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        self.calls.append(messages)
        if len(self.calls) == 1:
            self.started.set()
            await await_or_fail(
                asyncio.Event().wait(), what="captured completion cancellation"
            )
        elif len(self.calls) == 2:
            self.second_started.set()
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


class DelegatedApprovalBackend(OfflineBackend):
    def __init__(
        self,
        parent_call: ToolCall,
        child_call: ToolCall,
        *,
        child_prompt: str,
    ) -> None:
        self.parent = FakeBackend(
            [
                ScriptedTurn(tool_calls=[parent_call]),
                ScriptedTurn([TextContent("done")]),
            ]
        )
        self.child = FakeBackend(
            [
                ScriptedTurn(tool_calls=[child_call]),
                ScriptedTurn([TextContent("done")]),
            ]
        )
        self.child_prompt = child_prompt
        self.child_started = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        is_child = any(
            message.role is MessageRole.USER
            and any(
                isinstance(block, TextContent) and block.text == self.child_prompt
                for block in message.content
            )
            for message in messages
        )
        backend = self.child if is_child else self.parent
        if is_child:
            self.child_started.set()
        elif self.parent.calls:
            await asyncio.wait_for(self.child_started.wait(), 10)
        async for event in backend.complete(messages, tool_schemas, control=completion_control()):
            yield event


class NestedDelegatedApprovalBackend(OfflineBackend):
    def __init__(self, target: Path) -> None:
        child = ToolCall(
            "child-agent",
            "agent",
            {"prompt": "child prompt", "description": "child", "background": True},
        )
        grandchild = ToolCall(
            "grandchild-agent",
            "agent",
            {
                "prompt": "grandchild prompt",
                "description": "grandchild",
                "background": True,
            },
        )
        approval = ToolCall("grandchild-read", "read", {"path": str(target)})
        self.parent = FakeBackend(
            [ScriptedTurn(tool_calls=[child]), ScriptedTurn([TextContent("done")])]
        )
        self.child = FakeBackend(
            [
                ScriptedTurn(tool_calls=[grandchild]),
                ScriptedTurn([TextContent("must not continue")]),
            ]
        )
        self.grandchild = FakeBackend(
            [
                ScriptedTurn(tool_calls=[approval]),
                ScriptedTurn([TextContent("must not continue")]),
            ]
        )
        self.child_held = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        prompts = [
            block.text
            for message in messages
            if message.role is MessageRole.USER
            for block in message.content
            if isinstance(block, TextContent)
        ]
        if "grandchild prompt" in prompts:
            backend = self.grandchild
        elif "child prompt" in prompts:
            backend = self.child
            if backend.calls:
                # Hold the child mid-turn until the test cancels it; a child that
                # finishes on its own settles the grandchild approval before it
                # is published, and no approval_request ever reaches the client.
                self.child_held.set()
                await await_or_fail(
                    asyncio.Event().wait(), timeout=TIMEOUT, what="child cancel"
                )
        else:
            backend = self.parent
        async for event in backend.complete(
            messages, tool_schemas, control=completion_control()
        ):
            yield event


class BackgroundChildAndForegroundToolBackend(OfflineBackend):
    def __init__(self, command: str) -> None:
        self.command = command
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()
        self.child_fails = False

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del tool_schemas
        if any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in messages
        ):
            blocks = [TextContent("notification handled")]
        else:
            last_user = next(
                (
                    block.text
                    for message in reversed(messages)
                    if message.role is MessageRole.USER
                    for block in message.content
                    if isinstance(block, TextContent)
                ),
                "",
            )
            has_tool_result = any(
                message.role is MessageRole.TOOL_RESULT for message in messages
            )
            if last_user == "start child" and not has_tool_result:
                blocks = [
                    ToolUseContent(
                        ToolCall(
                            "background-child",
                            "agent",
                            {
                                "prompt": "child work",
                                "description": "background child",
                                "background": True,
                            },
                        )
                    )
                ]
            elif last_user == "child work":
                self.child_started.set()
                await await_or_fail(
                    self.release_child.wait(), what="release background child"
                )
                if self.child_fails:
                    raise RuntimeError("child failed")
                blocks = [TextContent("child complete")]
            elif last_user == "run slowly":
                blocks = [
                    ToolUseContent(
                        ToolCall("slow-tool", "bash", {"command": self.command})
                    )
                ]
            else:
                blocks = [TextContent("done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, blocks),
        )


class EarlyCloseRetryBackend:
    def __init__(self) -> None:
        self.calls = 0

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.calls += 1
        if self.calls == 1:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="discard me")
            return
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="keep me")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("keep me")]),
        )


class AccountLockRetryBackend:
    def __init__(self) -> None:
        self.calls = 0
        self._completion_wait = _no_wait

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.calls += 1
        if self.calls == 1:
            raise AccountCredentialLockTimeoutError(AccountId("codex", "work"))
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="done")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


class LongRateLimitError(RuntimeError):
    status_code = 429
    retry_after = 524749.0
    retryable = True


class LongRateLimitBackend:
    provider = "codex"

    def __init__(self) -> None:
        self.calls = 0
        self.waits: list[float] = []
        self._completion_wait = self._wait

    async def _wait(self, delay: float) -> None:
        self.waits.append(delay)

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.calls += 1
        if self.calls == 1:
            raise LongRateLimitError("busy")
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="done")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
        )


async def _no_wait(_delay: float) -> None:
    return None


async def _provider_retry_frames(
    tmp_path: Path, *, features: list[str] | None
) -> tuple[EarlyCloseRetryBackend, dict[str, Any], list[dict[str, Any]]]:
    backend = EarlyCloseRetryBackend()
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        hello_params: dict[str, object] = {"protocol_version": "1.1"}
        if features is not None:
            hello_params["features"] = features
        hello = (await _request(reader, writer, 1, "hello", hello_params))[-1]["result"]
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        frames = await _request(reader, writer, 3, "send", {"text": "hello"})
        while not any(
            frame.get("params", {}).get("event") == "agent_end" for frame in frames
        ):
            frames.append(await _read(reader))
        return backend, hello, frames
    finally:
        await close_serve(server, writer)


async def _ready(server: ZetaServer, protocol_version: str = "1.0"):
    reader, writer = await _connect(server)
    await _request(reader, writer, 1, "hello", {"protocol_version": protocol_version})
    await _request(reader, writer, 2, "new_session", {"provider": "codex"})
    return reader, writer


@pytest.mark.asyncio
async def test_serve_reports_no_progress_stop_and_accepts_next_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    original_admit = DispatchProgress.admit

    def repeated_admit(self, store, prepared, flow, retrying_context, **kwargs):
        # the real stop path: the same request admitted a third time in a row.
        original_admit(self, store, prepared, flow, retrying_context, **kwargs)
        original_admit(self, store, prepared, flow, retrying_context, **kwargs)
        return original_admit(self, store, prepared, flow, retrying_context, **kwargs)

    monkeypatch.setattr(DispatchProgress, "admit", repeated_admit)
    reader, writer = await _ready(server, "1.1")
    try:
        frames = await _request(reader, writer, 3, "send", {"text": "hello"})
        while not any(
            frame.get("params", {}).get("event") == "agent_end" for frame in frames
        ):
            frames.append(await _read(reader))
        events = [frame["params"] for frame in frames if frame.get("method") == "event"]
        error = next(event for event in events if event["event"] == "error")
        assert error["error"]["code"] == "no_progress_loop"
        assert "Input not delivered: it is held and goes with the next message." in error["error"]["message"]
        assert not any(event["event"] == "assistant_message" for event in events)

        monkeypatch.setattr(DispatchProgress, "admit", original_admit)
        await _request(reader, writer, 4, "send", {"text": "again"})
        committed = await _event(reader, "assistant_message")
        assert committed["message"]["role"] == "assistant"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_server_streams_scripted_turn_over_real_socket(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    assert server.controllers.attached().runtime._test_scripted_provider is True
    reader, writer = await _ready(server)
    try:
        frames = await _request(reader, writer, 3, "send", {"text": "hello"})
        assert frames[-1]["result"]["accepted"] is True
        assert (await _event(reader, "assistant_delta"))["delta"]
        committed = await _event(reader, "assistant_message")
        assert committed["message"]["role"] == "assistant"
        await _event(reader, "turn_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_server_forwards_empty_refusal_classification(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn(stop_reason="refusal")])
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        frames = await _request(reader, writer, 3, "send", {"text": "hello"})
        assert frames[-1]["result"]["accepted"] is True
        turn_end = await _event(reader, "turn_end")
        assert turn_end["data"].get("completion") == "refusal"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_server_streams_display_safe_thinking_body_without_metadata(
    tmp_path: Path,
) -> None:
    sentinel = "raw-reasoning-metadata-sentinel"

    class MetadataBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            async for event in super().complete(messages, tool_schemas, control=completion_control()):
                if (
                    event.type is StreamEventType.MESSAGE_END
                    and event.message is not None
                ):
                    yield replace(
                        event,
                        message=Message(
                            event.message.role,
                            event.message.content,
                            metadata={"codex_output_items": [{"text": sentinel}]},
                        ),
                    )
                else:
                    yield event

    backend = MetadataBackend([ScriptedTurn([ThinkingContent("summary")])])
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "hello"})
        await _event(reader, "assistant_delta")
        raw_frame = await _read_raw(reader)
        assert sentinel.encode() not in raw_frame
        committed = json.loads(raw_frame)
        params = committed["params"]
        assert params["event"] == "assistant_message"
        message = params["message"]
        assert message["content"] == [
            {"type": "thinking", "text": "summary", "body": "summary"}
        ]
        assert "metadata" not in message
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_version", ["1.0", "1.1"])
@pytest.mark.parametrize("status_code", [400, 401])
@pytest.mark.parametrize("provider", ["anthropic", "codex"])
async def test_oauth_refresh_rejection_reaches_serve_as_auth_error(
    tmp_path: Path, provider: str, status_code: int, protocol_version: str
) -> None:
    from zeta.codex import CodexCredentialDriver
    from zeta.providers.anthropic import AnthropicCredentialDriver

    driver_type = (
        AnthropicCredentialDriver if provider == "anthropic" else CodexCredentialDriver
    )
    backend = OAuthRefreshFailureBackend(
        driver_type(token_url="https://refresh.test/token"), status_code
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda _provider, model, _home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server, protocol_version)
    try:
        await _request(reader, writer, 3, "send", {"text": "trigger refresh"})
        error = await _event(reader, "error")
        assert error["error"] == {
            "code": "auth_error",
            "message": (
                f"{'Claude' if provider == 'anthropic' else 'Codex'} OAuth token "
                f"refresh failed with HTTP {status_code}"
            ),
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_ollama_model_window_error_reaches_serve(tmp_path: Path) -> None:
    backend = OllamaBackend(
        model="local-model",
        model_context_window=10,
        token_budget=10,
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda _provider, model, _home: (
            backend,
            model or "local-model",
        ),
    )
    reader, writer = await _ready(server)
    try:
        assembler = server.controllers.attached().runtime.loop.context_assembler
        assembler.update_token_budget(10)
        assembler.system_prompt = Message(
            MessageRole.SYSTEM,
            [TextContent("system prompt is much too large")],
        )
        await _request(reader, writer, 3, "send", {"text": "prompt"})

        error = await _event(reader, "error")

        message = error["error"]["message"]
        assert "Ollama model 'local-model' has a context window (10 tokens)" in message
        assert "increase num_ctx" in message
        assert "--token-budget" not in message
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_unexpected_turn_error_matches_event_schema(tmp_path: Path) -> None:
    duplicate = ToolCall("duplicate-id", "read", {})
    backend = FakeBackend([ScriptedTurn(tool_calls=[duplicate, duplicate])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "trigger failure"})
        error = await _event(reader, "error")
        assert error["error"] == {
            "code": "server_error",
            "message": "duplicate tool call id in one execution batch",
        }
        assert error["data"] == {}
        assert isinstance(error["session_id"], str)
        assert (await _request(reader, writer, 4, "status"))[-1]["result"][
            "state"
        ] == "idle"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_round_trip_and_deny(tmp_path: Path) -> None:
    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("call-1", "read", {"path": str(target)})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        assert approval["request_id"] == "call-1"
        frames = await _request(reader, writer, 4, "deny", {"request_id": "call-1"})
        assert frames[-1]["result"]["decision"] == "deny"
        frames += await _frames_until_event(reader, "tool_end")
        frames += await _frames_until_event(reader, "turn_end")
        approval_end = _named_events(frames, "approval_end")
        assert len(approval_end) == 1
        assert approval_end[0]["request_id"] == approval["request_id"]
        end = _named_events(frames, "tool_end")[-1]
        assert end["tool_result"]["is_error"] is True
    finally:
        await close_serve(server, writer)


def _history_event_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"id", "role"}}


@pytest.mark.asyncio
async def test_session_history_and_subscribe_joins_live_sequence_on_unix_socket(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _connect(server)
    try:
        hello = (
            await _request(
                reader,
                writer,
                1,
                "hello",
                {"protocol_version": "1.1", "features": ["session_replay_seq"]},
            )
        )[-1]["result"]
        assert "session_history_and_subscribe" in hello["capabilities"]["requests"]
        session = (
            await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        )[-1]["result"]["session"]
        result = (
            await _request(
                reader,
                writer,
                3,
                "session_history_and_subscribe",
                {"session_id": session["session_id"]},
            )
        )[-1]["result"]
        assert result["replay"]["history_seq"] == 0
        await server.controllers.attached().control._notify(
            EventDescriptor.TURN_START, session["session_id"], data={}
        )
        while True:
            frame = await _read(reader)
            if frame.get("method") != "event":
                continue
            event = frame["params"]
            if event.get("event") == "turn_start" and "stream_id" in event:
                break
        assert event["stream_id"] == result["replay"]["stream_id"]
        assert event["seq"] == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_replay_releases_completed_frames_for_long_stream(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1", "features": ["session_replay_seq"]})
        session = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]["result"]["session"]
        result = (await _request(reader, writer, 3, "session_history_and_subscribe", {"session_id": session["session_id"]}))[-1]["result"]
        assert result["replay"]["history_seq"] == 0
        for sequence in range(1, 301):
            await server.controllers.attached().control._notify(EventDescriptor.TURN_START, session["session_id"], data={})
            while True:
                frame = await _read(reader)
                if frame.get("method") != "event":
                    continue
                event = frame["params"]
                if event.get("event") == "turn_start" and "stream_id" in event:
                    break
            assert event["stream_id"] == result["replay"]["stream_id"]
            assert event["seq"] == sequence
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_replay_join_admits_response_before_held_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    reader, writer = await _connect(server)
    entered = asyncio.Event()
    release = asyncio.Event()
    original = _Client._write_physical

    async def gated(client: _Client, payload: bytes) -> bool:
        if b'"id":3' in payload:
            entered.set()
            await await_or_fail(release.wait(), what="release gated response")
        return await original(client, payload)

    # test-contract: seam — gate the real transport writer without replacing the output owner.
    monkeypatch.setattr(_Client, "_write_physical", gated)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1", "features": ["session_replay_seq"]})
        session = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]["result"]["session"]
        join = asyncio.create_task(_request(reader, writer, 3, "session_history_and_subscribe", {"session_id": session["session_id"]}))
        await await_or_fail(entered.wait(), what="join response write")
        control = server.controllers.attached().control
        for _ in range(3):
            # admit without waiting for the owner's write: the response write is held
            server.publish_session_event(control.event_source(session["session_id"]), EventDescriptor.TURN_START, data={})
        release.set()
        assert (await await_or_fail(join, what="join response"))[-1]["result"]["replay"]["history_seq"] == 0
        events = [await await_or_fail(_event(reader, "turn_start"), what="replay event") for _ in range(3)]
        assert [event["seq"] for event in events] == [1, 2, 3]
    finally:
        release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["allow", "deny", "abort"])
async def test_session_history_matches_live_approval_lifecycle(
    tmp_path: Path, decision: str
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("call-1", "read", {"path": str(target)})
    turns = [ScriptedTurn(tool_calls=[call])]
    if decision != "abort":
        turns.append(ScriptedTurn([TextContent("done")]))
    backend = FakeBackend(turns)
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        live_request = await _event(reader, "approval_request")
        method = {"allow": "approve", "deny": "deny", "abort": "abort"}[decision]
        params = (
            {"request_id": live_request["request_id"]} if decision != "abort" else {}
        )
        frames = await _request(reader, writer, 4, method, params)
        terminal = "agent_end" if decision != "abort" else "turn_aborted"
        frames += await _frames_until_event(reader, terminal)
        live_end = _named_events(frames, "approval_end")
        assert len(live_end) == 1

        history = (
            await _request(
                reader,
                writer,
                5,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        request_index = next(
            index
            for index, row in enumerate(history)
            if row.get("event") == "approval_request"
        )
        end_index = next(
            index
            for index, row in enumerate(history)
            if row.get("event") == "approval_end"
        )
        assert history[request_index - 1]["role"] == "assistant"
        assert history[request_index - 1]["content"][0]["type"] == "tool_use"
        assert end_index == request_index + 1
        assert history[end_index + 1]["role"] == "tool_result"

        expected_request = {
            key: value for key, value in live_request.items() if key != "session_id"
        }
        expected_end = {
            key: value for key, value in live_end[0].items() if key != "session_id"
        }
        assert _history_event_payload(history[request_index]) == expected_request
        assert _history_event_payload(history[end_index]) == expected_end
        assert history[end_index]["data"]["decision"] == decision
        if decision == "abort":
            assert history[end_index]["reason"] == "turn_canceled"
            assert history[end_index]["data"]["reason"] == "turn_canceled"
        else:
            assert "reason" not in history[end_index]
            assert "reason" not in history[end_index]["data"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_history_records_controller_disconnect_approval_abort(
    tmp_path: Path,
) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    await _request(reader, writer, 3, "send", {"text": "read it"})
    try:
        await _event(reader, "approval_request")
        assert server.connections is not None
        holder = server.connections.legacy_controller_holder
        assert holder is not None
        writer.close()
        await writer.wait_closed()
        await await_or_fail(holder.released.wait(), what="old controller slot release")

        # The slot can release before approval cleanup; hello waits for both.
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        hello = await _request(
            reader,
            writer,
            4,
            "hello",
            {"protocol_version": "1.0", "client_version": "1.1"},
        )
        assert hello[-1]["result"]["protocol_version"] == "1.1"
        assert server.controllers.attached().runtime.policy is not None
        assert not (await server.controllers.attached().runtime.policy.pending_requests())
        history = (
            await _request(
                reader,
                writer,
                5,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        approval_end = next(
            row for row in history if row.get("event") == "approval_end"
        )
        assert approval_end["reason"] == "controller_disconnected"
        assert approval_end["data"] == {
            "decision": "abort",
            "reason": "controller_disconnected",
        }
    finally:
        await close_serve(server, writer)


def test_session_history_uses_one_immutable_snapshot_and_one_linear_scan() -> None:
    class Snapshot(tuple):
        iterations = 0

        def __iter__(self):
            type(self).iterations += 1
            return super().__iter__()

    entries = Snapshot(
        (
            SimpleNamespace(
                seq=0,
                id="message-1",
                type="message",
                data={
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": "one"}],
                    }
                },
            ),
            SimpleNamespace(
                seq=0,
                id="message-2",
                type="message",
                data={
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "two"}],
                    }
                },
            ),
        )
    )
    calls = 0

    class Store:
        def branch_refs(self):
            nonlocal calls
            calls += 1
            return entries

        def entry(self, ref):
            return ref

    runtime = SimpleNamespace(opened=SimpleNamespace(store=Store()))
    result = history_module.history(runtime, {}, include_delivery_id=False)

    assert [row["id"] for row in result["messages"]] == ["message-1", "message-2"]
    assert calls == 1
    assert Snapshot.iterations == 1


@pytest.mark.asyncio
async def test_session_history_keeps_main_durable_entry_cursor_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history_module, "HISTORY_FIRST_PAGE_ENTRIES", 8)
    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("call-1", "read", {"path": str(target)})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    try:
        store = server.controllers.attached().runtime.opened.store
        for index in range(6):
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(f"prefix {index}")]),
                    MessageOrigin.USER,
                )
            )
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        frames = await _request(
            reader,
            writer,
            4,
            "approve",
            {"request_id": approval["request_id"]},
        )
        if not _named_events(frames, "agent_end"):
            await _frames_until_event(reader, "agent_end")

        store.append_compaction_marker(
            "evicted history fixture",
            1,
            2,
            kind="evict",
            view=[
                {
                    "seq": 1,
                    "message": Message(
                        MessageRole.ASSISTANT, [TextContent("evicted")]
                    ).to_dict(),
                }
            ],
        )
        pages: dict[int, list[dict[str, Any]]] = {}
        wire_pages: dict[int, bytes] = {}
        forward: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = (
                await _request(
                    reader,
                    writer,
                    f"page-{offset}",
                    "session_history",
                    {"session_id": session_id, "offset": offset},
                )
            )[-1]["result"]
            pages[offset] = page["messages"]
            wire_pages[offset] = json.dumps(
                page, sort_keys=True, separators=(",", ":")
            ).encode()
            forward.extend(page["messages"])
            if page["next_offset"] is None:
                break
            offset = page["next_offset"]

        repeated_wire_pages: dict[int, bytes] = {}
        offset = 0
        while True:
            page = (
                await _request(
                    reader,
                    writer,
                    f"repeat-{offset}",
                    "session_history",
                    {"session_id": session_id, "offset": offset},
                )
            )[-1]["result"]
            repeated_wire_pages[offset] = json.dumps(
                page, sort_keys=True, separators=(",", ":")
            ).encode()
            if page["next_offset"] is None:
                break
            offset = page["next_offset"]
        assert repeated_wire_pages == wire_pages

        # origin/main issues offset 8 here: six prefixes, the user message,
        # and the assistant approval anchor. It must resume at the resolution.
        assert pages[0][-2]["role"] == "assistant"
        assert pages[0][-2]["content"][0]["type"] == "tool_use"
        assert pages[0][-1]["event"] == "approval_request"
        assert pages[8][0]["event"] == "approval_end"
        backward_pages = {}
        for page_offset in reversed(tuple(pages)):
            backward_pages[page_offset] = (
                await _request(
                    reader,
                    writer,
                    f"back-{page_offset}",
                    "session_history",
                    {"session_id": session_id, "offset": page_offset},
                )
            )[-1]["result"]["messages"]
        backward = [row for page_offset in pages for row in backward_pages[page_offset]]
        assert backward == forward
        assert len(
            {(row["id"], row.get("event"), row["role"]) for row in forward}
        ) == len(forward)

        for invalid in (-1, "8"):
            error = (
                await _request(
                    reader,
                    writer,
                    f"invalid-{invalid}",
                    "session_history",
                    {"session_id": session_id, "offset": invalid},
                )
            )[-1]["error"]
            assert error["code"] == -32602
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("page_limit", range(1, 6))
async def test_session_history_never_splits_approval_anchor_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page_limit: int
) -> None:
    monkeypatch.setattr(
        history_module, "HISTORY_PAGE_ENTRIES", page_limit, raising=False
    )
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    try:
        store = server.controllers.attached().runtime.opened.store
        for index in range(6):
            store.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(f"prefix {index}")]),
                    MessageOrigin.USER,
                )
            )
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        frames = await _request(
            reader, writer, 4, "approve", {"request_id": approval["request_id"]}
        )
        if not _named_events(frames, "agent_end"):
            await _frames_until_event(reader, "agent_end")

        offset = 0
        saw_request = False
        while True:
            page = (
                await _request(
                    reader,
                    writer,
                    f"page-{offset}",
                    "session_history",
                    {"session_id": session_id, "offset": offset},
                )
            )[-1]["result"]
            for index, row in enumerate(page["messages"]):
                if row.get("event") != "approval_request":
                    continue
                saw_request = True
                assert index > 0
                assert page["messages"][index - 1]["role"] == "assistant"
                assert page["messages"][index - 1]["id"] == row["id"]
            if page["next_offset"] is None:
                break
            assert page["next_offset"] - offset <= page_limit
            offset = page["next_offset"]
        assert saw_request
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_history_loads_legacy_approval_abort_without_reason(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer, session_id = await _ready_extensions(server)
    try:
        call = ToolCall("legacy-call", "read", {"path": "legacy.txt"})
        store = server.controllers.attached().runtime.opened.store
        seed_approval_request(store, call.id, call)
        store.append_approval_resolution(call.id, "abort")
        reopened = (await asyncio.wait_for(_open_session(tmp_path, session_id), 10)).store
        assert "reason" not in resident_entries(reopened)[-1].data

        history = (
            await _request(
                reader,
                writer,
                3,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        approval_end = next(
            row for row in history if row.get("event") == "approval_end"
        )
        assert approval_end["data"] == {"decision": "abort"}
        assert "reason" not in approval_end
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_abort_emits_approval_end_before_turn_aborted(tmp_path: Path) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        durable_at_turn_aborted = False
        original_notify = server.controllers.attached().control._notify

        async def record_turn_aborted(event, session_id=None, **fields):
            nonlocal durable_at_turn_aborted
            if event == "turn_aborted":
                durable_at_turn_aborted = any(
                    entry.type == "message"
                    and (
                        message := Message.from_dict(entry.data["message"])
                    ).tool_result
                    is not None
                    and message.tool_result.tool_call_id == call.id
                    for entry in branch_entries(server.controllers.attached().runtime.opened.store)
                )
            return await original_notify(event, session_id, **fields)

        server.controllers.attached().control._notify = record_turn_aborted
        frames = await _request(reader, writer, 4, "abort")
        frames += await _request(reader, writer, 5, "status")
        frames += await _frames_until_event(reader, "turn_aborted")
        names = [frame["params"]["event"] for frame in frames if "params" in frame]
        assert names.count("approval_end") == 1
        assert names.count("turn_aborted") == 1
        assert names.index("approval_end") < names.index("turn_aborted")
        assert durable_at_turn_aborted
        ends = _named_events(frames, "approval_end")
        assert ends[0]["request_id"] == approval["request_id"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_client_close_emits_approval_end_once(tmp_path: Path) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        assert next(iter(server.connections.clients()), None) is not None
        closing = asyncio.create_task(next(iter(server.connections.clients()), None).close())
        frames = await _frames_until_eof(reader)
        await await_or_fail(closing, what="client close")
        ends = _named_events(frames, "approval_end")
        assert [event["request_id"] for event in ends] == [approval["request_id"]]
    finally:
        writer.close()
        await server.close()


@pytest.mark.asyncio
async def test_server_shutdown_emits_approval_end_once(tmp_path: Path) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    await _request(reader, writer, 3, "send", {"text": "read it"})
    approval = await _event(reader, "approval_request")
    closing = asyncio.create_task(server.close())
    frames = await _frames_until_eof(reader)
    await closing
    ends = _named_events(frames, "approval_end")
    assert [event["request_id"] for event in ends] == [approval["request_id"]]
    writer.close()


@pytest.mark.asyncio
async def test_foreground_and_delegated_same_raw_id_distinct_request_ids_and_matched_ends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_id = "shared-call"
    target = tmp_path / "input.txt"
    target.write_text("data")
    foreground = ToolCall(raw_id, "read", {"path": str(target)})
    agent = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "read", "description": "child", "background": True},
    )
    delegated = ToolCall(raw_id, "read", {"path": str(target)})
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[foreground, agent]),
            ScriptedTurn([TextContent("parent done")]),
        ],
        {
            "read": [
                ScriptedTurn(tool_calls=[delegated]),
                ScriptedTurn([TextContent("child done")]),
            ]
        },
        parent_prompt="both",
        gated_child_call=2,
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    agent_ended = asyncio.Event()
    append_history = server.controllers.attached().control._approvals._append_delegated_history
    notify = server.controllers.attached().control._notify

    async def delay_delegated_approval_end(
        record: object, payload: dict[str, object] | None
    ) -> object:
        if isinstance(record.target.key, tuple):
            async with asyncio.timeout(10):
                await agent_ended.wait()
        return await append_history(record, payload)

    async def record_agent_end(
        event: str, session_id: str | None = None, **fields: object
    ) -> bool:
        published = await notify(event, session_id, **fields)
        if event == "agent_end":
            agent_ended.set()
        return published

    # test-contract: seam holds the delegated approval-end admission until agent_end
    monkeypatch.setattr(
        server.controllers.attached().control._approvals,
        "_append_delegated_history",
        delay_delegated_approval_end,
    )
    # test-contract: seam patches the attached pair's private hook
    monkeypatch.setattr(server.controllers.attached().control, "_notify", record_agent_end)
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "both"})
        first = await _event(reader, "approval_request")
        second = await _event(reader, "approval_request")
        requests = {event["delegated"]: event for event in (first, second)}
        assert set(requests) == {False, True}
        assert requests[False]["tool_call"]["id"] == raw_id
        assert requests[True]["tool_call"]["id"] == raw_id
        assert requests[False]["request_id"] != requests[True]["request_id"]

        frames = await _request(
            reader, writer, 4, "deny", {"request_id": requests[False]["request_id"]}
        )
        frames += await _request(
            reader, writer, 5, "deny", {"request_id": requests[True]["request_id"]}
        )
        expected_end_ids = {event["request_id"] for event in requests.values()}
        while not expected_end_ids <= {
            event["request_id"] for event in _named_events(frames, "approval_end")
        }:
            frames.append(await _read(reader))
        assert {
            event["request_id"] for event in _named_events(frames, "approval_end")
        } == expected_end_ids
        assert server.controllers.attached().runtime.opened is not None
        assert any(
            isinstance(block, TextContent) and block.text == "parent done"
            for message in branch_messages(server.controllers.attached().runtime.opened.store)
            for block in message.content
        )
        child_store = await asyncio.to_thread(
            ConversationStore,
            server.controllers.attached().runtime.opened.store.session_dir / "agents",
            session_id="1",
        )
        try:
            assert any(
                isinstance(block, TextContent) and block.text == "child done"
                for message in branch_messages(child_store)
                for block in message.content
            )
        finally:
            await asyncio.to_thread(child_store.close)
    finally:
        await close_serve(server, writer)


def _observe_controller_write(
    server: ZetaServer, monkeypatch: pytest.MonkeyPatch, owner: EventOwner
) -> asyncio.Event:
    controller = server.connections.legacy_controller_holder
    assert controller is not None
    connection = controller.connection
    original_write = connection._write_physical
    observed = asyncio.Event()

    async def observe_write(payload: bytes) -> bool:
        written = await original_write(payload)
        if written and event_owner(json.loads(payload)) == owner:
            observed.set()
        return written

    # test-contract: seam only a successful physical write proves wire order
    monkeypatch.setattr(connection, "_write_physical", observe_write)
    return observed


@pytest.mark.asyncio
async def test_child_cancel_while_approval_pending_emits_one_matching_approval_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    agent = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "read", "description": "child", "background": True},
    )
    child_call = ToolCall("child-call", "read", {"path": str(target)})
    backend = DelegatedApprovalBackend(agent, child_call, child_prompt="read")
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    background_wait: asyncio.Task[None] | None = None
    try:
        parent_tool_owner = (
            "tool_end", server.controllers.attached().runtime.session_id, agent.id
        )
        parent_tool_end_written = _observe_controller_write(
            server, monkeypatch, parent_tool_owner
        )
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        frames = await _frames_until_event(reader, "approval_request")
        approval = _named_events(frames, "approval_request")[0]
        assert approval["delegated"] is True
        await asyncio.wait_for(parent_tool_end_written.wait(), 10)
        assert server.controllers.attached().runtime.loop is not None
        assert server.controllers.attached().runtime.loop._background_owner.cancel(
            approval["agent_instance_id"], "unspecified"
        )
        # test-contract: seam no public completion hook exists for child cancellation
        background_wait = asyncio.create_task(
            asyncio.wait_for(server.controllers.attached().runtime.loop._background_owner.wait(), 10)
        )
        frames += await _request(reader, writer, 4, "status")
        try:
            async with asyncio.timeout(10):
                while not _named_events(frames, "approval_end"):
                    frames.append(await _read(reader))
                through_approval_end = len(frames)
                while True:
                    frame = await _read(reader)
                    frames.append(frame)
                    params = frame.get("params", {})
                    event = params.get("event")
                    tool_call = params.get("tool_call")
                    # A root child's cancel is board-only: no parent turn follows, so
                    # the child's terminal receipt frame closes its lifecycle.
                    if (
                        event == "tool_end"
                        and isinstance(tool_call, dict)
                        and (
                            tool_call.get("id") == "child-call"
                            or tool_call.get("id") == agent.id
                            and "notification_id" in params.get("data", {})
                        )
                    ) or event in {"turn_end", "turn_aborted", "agent_end"}:
                        break
        except TimeoutError:
            pytest.fail(
                f"no approval_end for {approval['request_id']} within 10 s after child cancel"
            )
        ends = _named_events(frames, "approval_end")
        # test-contract: seam exact lifecycle cardinality is the protocol contract
        assert len(ends) == 1
        assert [event["request_id"] for event in ends] == [approval["request_id"]]
        # A later child completion notice can reuse the parent tool-call id.
        assert_event_order(
            frames[:through_approval_end],
            parent_tool_owner,
            ("approval_end", approval["session_id"], approval["request_id"]),
        )
        assert len(backend.child.calls) == 1
    finally:
        test_error = sys.exception()
        try:
            if background_wait is not None:
                try:
                    await asyncio.wait_for(background_wait, 10)
                except TimeoutError:
                    pytest.fail("background owner task did not finish within 10 s")
        except BaseException as cleanup_error:
            if test_error is None:
                raise
            test_error.add_note(f"background owner cleanup failed: {cleanup_error!r}")
        finally:
            cleanup_error = sys.exception()
            try:
                await close_serve(server, writer)
            except BaseException as close_error:
                if cleanup_error is None:
                    raise
                cleanup_error.add_note(f"server cleanup failed: {close_error!r}")


@pytest.mark.asyncio
async def test_cancel_child_with_grandchild_approval_starts_no_new_child_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    backend = NestedDelegatedApprovalBackend(target)
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    assert server.controllers.attached().runtime.loop is not None
    owner = server.controllers.attached().runtime.loop._background_owner
    original_register = owner.register
    deferred_registration: list[tuple[tuple[object, ...], dict[str, object]]] = []
    grandchild_watchers: list[asyncio.Task[object]] = []
    closed_grandchild_loops: list[AgentLoop] = []
    grandchild_close_started = [asyncio.Event(), asyncio.Event()]
    release_grandchild_close = [asyncio.Event(), asyncio.Event()]
    grandchild_close_calls = 0
    original_loop_close = AgentLoop.close

    async def record_grandchild_close(
        agent_loop: AgentLoop, **kwargs: object
    ) -> tuple[str, ...]:
        nonlocal grandchild_close_calls
        if agent_loop.agent_depth == 2 and grandchild_close_calls < 2:
            if agent_loop not in closed_grandchild_loops:
                closed_grandchild_loops.append(agent_loop)
            call_index = grandchild_close_calls
            grandchild_close_calls += 1
            grandchild_close_started[call_index].set()
            await await_or_fail(
                release_grandchild_close[call_index].wait(),
                timeout=TIMEOUT,
                what=f"release grandchild close {call_index + 1}",
            )
        return await original_loop_close(agent_loop, **kwargs)

    monkeypatch.setattr(AgentLoop, "close", record_grandchild_close)

    def defer_grandchild_registration(
        *args: object, **kwargs: object
    ) -> None:
        if kwargs.get("parent_instance_id") is not None:
            deferred_registration.append((args, kwargs))
            assert isinstance(args[2], asyncio.Task)
            grandchild_watchers.append(args[2])
            return
        original_register(*args, **kwargs)

    # test-contract: force approval publication before the grandchild is registered
    monkeypatch.setattr(owner, "register", defer_grandchild_registration)
    child_watcher: asyncio.Task[object] | None = None
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        approval = await _event(reader, "approval_request")
        grandchild_id = approval["agent_instance_id"]
        child_id = grandchild_id.rsplit(":", 1)[0]
        # test-contract: seam no public child-completion hook exists
        child_watcher = owner._watchers[child_id]
        await await_or_fail(backend.child_held.wait(), timeout=TIMEOUT, what="child held")
        assert owner.cancel(child_id, "unspecified")
        args, kwargs = deferred_registration.pop()
        original_register(*args, **kwargs)
        frames = deque(await _request(reader, writer, 4, "status"), maxlen=50)
        frame_count = len(frames)

        def wait_diagnostics() -> str:
            frame_summary = [
                (
                    frame.get("method", "-"),
                    frame.get("id", "-"),
                    frame.get("params", {}).get("event", "-"),
                )
                for frame in frames
            ]
            pending = [
                (item.get("request_id"), item.get("agent_instance_id"))
                for item in server.controllers.attached().control.pending_approvals_now()
            ]
            run_states = {}
            for instance_id in (child_id, grandchild_id):
                watcher = owner._watchers.get(instance_id)
                run_states[instance_id] = (
                    "absent"
                    if watcher is None
                    else "cancelled"
                    if watcher.cancelled()
                    else "done"
                    if watcher.done()
                    else "pending"
                )
            return (
                f"{frame_count} frames, last 50: {frame_summary!r}; "
                f"pending_approvals={pending!r}; runs={run_states!r}"
            )

        async def wait_for_approval_end() -> None:
            nonlocal frame_count
            while not any(
                event["request_id"] == approval["request_id"]
                for event in _named_events(frames, "approval_end")
            ):
                frames.append(await _read(reader))
                frame_count += 1

        await await_or_fail(
            wait_for_approval_end(),
            timeout=TIMEOUT,
            what=lambda: f"approval_end for grandchild ({wait_diagnostics()})",
        )
        status = (await _request(reader, writer, 5, "status"))[-1]["result"]
        matching_ends = [
            event
            for event in _named_events(frames, "approval_end")
            if event["request_id"] == approval["request_id"]
        ]
        assert len(matching_ends) == 1
        assert matching_ends[0]["reason"] == "child_cleanup"
        assert all(
            item["request_id"] != approval["request_id"]
            for item in status["pending_approvals"]
        )
        assert len(backend.grandchild.calls) == 1
        assert len(grandchild_watchers) == 1
        grandchild_watcher = grandchild_watchers[0]
        for call_index in range(2):
            await await_or_fail(
                grandchild_close_started[call_index].wait(),
                timeout=TIMEOUT,
                what=f"grandchild close {call_index + 1} start",
            )
            grandchild_watcher.cancel()
            release_grandchild_close[call_index].set()
        await await_or_fail(
            asyncio.gather(grandchild_watcher, return_exceptions=True),
            timeout=TIMEOUT,
            what="grandchild watcher cleanup",
        )
        assert grandchild_watcher.done()
        assert len(closed_grandchild_loops) == 1
        grandchild_loop = closed_grandchild_loops[0]
        assert grandchild_loop._closed
        assert grandchild_loop.tool_registry._closed
        assert grandchild_loop.tool_registry.background_tasks._closed
    finally:
        for release_close in release_grandchild_close:
            release_close.set()
        if child_watcher is not None and not child_watcher.done():
            child_watcher.cancel()
            await await_or_fail(
                asyncio.gather(child_watcher, return_exceptions=True),
                timeout=TIMEOUT,
                what="child watcher cleanup",
            )
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cancel_child_publishes_grandchild_approval_end_when_child_store_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A closed-store rejection during settlement must not suppress approval_end.
    target = tmp_path / "input.txt"
    target.write_text("data")
    backend = NestedDelegatedApprovalBackend(target)
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        approval = await _event(reader, "approval_request")
        grandchild_id = approval["agent_instance_id"]
        child_id = grandchild_id.rsplit(":", 1)[0]
        assert server.controllers.attached().runtime.loop is not None
        owner = server.controllers.attached().runtime.loop._background_owner
        child_watcher = owner._watchers[child_id]
        grandchild_watcher = owner._watchers[grandchild_id]
        grandchild_store = owner._child_stores[grandchild_id]
        resolution_rejected = False

        async def reject_resolution(*args: object, **kwargs: object) -> None:
            nonlocal resolution_rejected
            resolution_rejected = True
            raise ValueError("session store is closed")

        # test-contract: seam inject the closed-store write rejection without closing the lease still owned by child cleanup
        monkeypatch.setattr(grandchild_store, "resolve_approval_async", reject_resolution)
        assert owner.cancel(child_id, "unspecified")
        frames = await _request(reader, writer, 4, "status")
        async with asyncio.timeout(TIMEOUT):
            while not any(
                event["request_id"] == approval["request_id"]
                for event in _named_events(frames, "approval_end")
            ):
                frames.append(await _read(reader))
        await _request(reader, writer, 5, "status")
        assert len(backend.grandchild.calls) == 1
        outcomes = await await_or_fail(
            asyncio.gather(
                asyncio.shield(child_watcher), asyncio.shield(grandchild_watcher),
                return_exceptions=True,
            ),
            timeout=TIMEOUT,
            what="child and grandchild cancellation cleanup",
        )
        assert outcomes == [None, None], "both child watchers must finish cleanly"
        assert resolution_rejected
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resolution", "expected_decision", "expected_reason"),
    [("deny", "deny", None), ("cleanup", "abort", "child_cleanup")],
)
async def test_delegated_approval_history_and_live_end_keep_durable_identity(
    tmp_path: Path,
    resolution: str,
    expected_decision: str,
    expected_reason: str | None,
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    agent = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "read", "description": "child", "background": True},
    )
    child_call = ToolCall("child-call", "read", {"path": str(target)})
    backend = DelegatedApprovalBackend(agent, child_call, child_prompt="read")
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        live_request = await _event(reader, "approval_request")
        assert live_request["delegated"] is True
        history = (
            await _request(
                reader,
                writer,
                "pending-history",
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        durable_request = next(
            row for row in history if row.get("event") == "approval_request"
        )
        assert _history_event_payload(durable_request) == {
            key: value for key, value in live_request.items() if key != "session_id"
        }

        if resolution == "deny":
            frames = await _request(
                reader,
                writer,
                4,
                "deny",
                {"request_id": live_request["request_id"]},
            )
            seen_events = {
                frame.get("params", {}).get("event")
                for frame in frames
                if frame.get("params", {}).get("event") in {"tool_end", "approval_end"}
            }
            while seen_events != {"tool_end", "approval_end"}:
                frame = await _read(reader)
                frames.append(frame)
                event_name = frame.get("params", {}).get("event")
                if event_name in {"tool_end", "approval_end"}:
                    seen_events.add(event_name)
            live_end = _named_events(frames, "approval_end")
        else:
            assert server.controllers.attached().runtime.loop is not None
            assert server.controllers.attached().runtime.loop._background_owner.cancel(
                live_request["agent_instance_id"], "unspecified"
            )
            await asyncio.wait_for(server.controllers.attached().runtime.loop._background_owner.wait(), 10)
            frames = await _request(reader, writer, 4, "status")
            seen_events = {
                frame.get("params", {}).get("event")
                for frame in frames
                if frame.get("params", {}).get("event") in {"tool_end", "approval_end"}
            }
            while seen_events != {"tool_end", "approval_end"}:
                frame = await _read(reader)
                frames.append(frame)
                event_name = frame.get("params", {}).get("event")
                if event_name in {"tool_end", "approval_end"}:
                    seen_events.add(event_name)
            live_end = _named_events(frames, "approval_end")
        assert len(live_end) == 1
        assert live_end[0]["request_id"] == live_request["request_id"]
        assert live_end[0]["data"]["decision"] == expected_decision
        if expected_reason is None:
            assert "reason" not in live_end[0]
            assert "reason" not in live_end[0]["data"]
        else:
            assert live_end[0]["reason"] == expected_reason
            assert live_end[0]["data"]["reason"] == expected_reason

        history = (
            await _request(
                reader,
                writer,
                "resolved-history",
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        durable_end = next(row for row in history if row.get("event") == "approval_end")
        assert _history_event_payload(durable_end) == {
            key: value for key, value in live_end[0].items() if key != "session_id"
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_status_surfaces_transcript_index_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
    )
    reader, writer = await _ready(server, "1.1")
    try:
        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        requested: list[str] = []

        def failure(session_id: str) -> str:
            requested.append(session_id)
            return "disk full; pending changes will retry"

        monkeypatch.setattr(loop, "transcript_index_failure", failure, raising=False)
        status = (
            await _request(
                reader,
                writer,
                3,
                "status",
                {"include_connection_setup_counts": True},
            )
        )[-1]["result"]

        assert requested == [server.controllers.attached().runtime.session_id]
        assert status.get("transcript_index_failure") == (
            "disk full; pending changes will retry"
        )
        assert status["connection_setup_counts"] == list(loop.connection_setup_counts())
        assert status["max_agent_depth"] == 3
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_status_pending_delegated_identity_matches_event(tmp_path: Path) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    agent = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "read", "description": "child", "background": True},
    )
    child_call = ToolCall("child-call", "read", {"path": str(target)})
    backend = DelegatedApprovalBackend(agent, child_call, child_prompt="read")
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        approval = await _event(reader, "approval_request")
        status = (await _request(reader, writer, 4, "status"))[-1]["result"]
        pending = status["pending_approvals"]
        assert len(pending) == 1
        assert pending[0]["request_id"] == approval["request_id"]
        assert pending[0]["delegated"] is True
        assert pending[0]["agent_instance_id"] == approval["agent_instance_id"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_status_pending_approvals_does_not_parse_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    agent = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "read", "description": "child", "background": True},
    )
    child_call = ToolCall("child-call", "read", {"path": str(target)})
    backend = DelegatedApprovalBackend(agent, child_call, child_prompt="read")
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        await _event(reader, "approval_request")
        assert server.controllers.attached().runtime.opened is not None
        stores = server.controllers.attached().runtime.loop._background_owner.conversation_stores()
        child_store = next(
            store for store in stores if store is not server.controllers.attached().runtime.opened.store
        )
        for index in range(100):
            server.controllers.attached().runtime.opened.store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"parent {index}")])
            )
            child_store.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"child {index}")])
            )

        target_dirs = {store.session_dir for store in stores}
        full_log_parses = 0
        original_load = ConversationStore._load

        def count_target_load(store: ConversationStore) -> None:
            nonlocal full_log_parses
            if store.session_dir in target_dirs and any(
                frame.function == "strict" for frame in inspect.stack()
            ):
                full_log_parses += 1
            original_load(store)

        monkeypatch.setattr(ConversationStore, "_load", count_target_load)
        status = (await _request(reader, writer, 4, "status"))[-1]["result"]
        assert len(status["pending_approvals"]) == 1
        assert full_log_parses == 0
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_status_reads_delegated_approval_from_resident_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("data")
    agent = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "read", "description": "child", "background": True},
    )
    child_call = ToolCall("child-call", "read", {"path": str(target)})
    backend = DelegatedApprovalBackend(agent, child_call, child_prompt="read")
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        approval = await _event(reader, "approval_request")
        def fail_parse(
            cls: type[ConversationEntry], value: dict[str, Any]
        ) -> ConversationEntry:
            raise AssertionError(f"status parsed log row: {value!r}")

        with monkeypatch.context() as parse_patch:
            parse_patch.setattr(
                ConversationEntry, "from_dict", classmethod(fail_parse)
            )
            status = (await _request(reader, writer, 4, "status"))[-1]["result"]
            assert (
                status["pending_approvals"][0]["request_id"]
                == approval["request_id"]
            )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_resolve_approval_writes_through_detached_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn(tool_calls=[call])]),
            model or "offline",
        ),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        assert server.controllers.attached().runtime.opened is not None
        resident = server.controllers.attached().runtime.opened.store
        calls: list[tuple[ConversationStore, int]] = []
        original = ConversationStore.resolve_approval

        def record_resolve(
            store: ConversationStore, request_id: str, decision: str, **kwargs: Any
        ) -> bool:
            calls.append((store, threading.get_ident()))
            return original(store, request_id, decision, **kwargs)

        record_resolve.__name__ = "resolve_approval"
        monkeypatch.setattr(ConversationStore, "resolve_approval", record_resolve)
        response = await _request(
            reader, writer, 4, "deny", {"request_id": approval["request_id"]}
        )
        assert response[-1]["result"]["accepted"] is True
        assert calls
        assert all(store is not resident for store, _ in calls)
        assert all(thread_id != threading.get_ident() for _, thread_id in calls)
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_filtered", "owner_filtered", "block_reply", "reuse_error", "drop_reply", "grant_failure"),
    [
        (False, False, True, False, False, False),
        (False, False, True, False, False, True),
        (False, True, False, False, False, False),
        (False, False, False, True, False, False),
        (False, True, True, True, False, False),
        (False, False, True, False, True, False),
        # Filtering is not logging: a filtered request logger leaves the owner to report.
        (True, False, True, False, False, False),
        (True, True, False, False, False, False),
    ],
)
async def test_settlement_traceback_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    request_filtered: bool, owner_filtered: bool, block_reply: bool, reuse_error: bool,
    drop_reply: bool, grant_failure: bool,
) -> None:
    error = OSError("private-test-error") if grant_failure else ConversationIntegrityError("private-test-error")
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn(tool_calls=[call])]), model or "offline",
        ),
    )
    reader, writer = await _ready(server)
    caplog.set_level(logging.CRITICAL if owner_filtered else logging.ERROR,
                     logger="zeta.server.approval_settlement.owner")
    caplog.set_level(logging.CRITICAL if request_filtered else logging.ERROR, logger="zeta.server.server")
    caplog.set_level(logging.ERROR, logger="tests.settlement_flush")
    flushed = asyncio.Event()
    entered, release = asyncio.Event(), asyncio.Event()
    if not block_reply:
        release.set()
    release_sink = threading.Event()
    replied: set[int] = set()
    records: list[tuple[logging.LogRecord, set[int]]] = []
    observed: asyncio.Queue[None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    original = _Client._write_physical

    async def gate_reply(client: _Client, frame: bytes) -> bool:
        if b'"id":4' in frame and b'"error":' in frame:
            entered.set()
            await await_or_fail(release.wait(), what="release approval reply writer")
            if drop_reply:
                return False
        written = await original(client, frame)
        if b'"error":' in frame and written:
            replied.add(json.loads(frame)["id"])
        return written

    def observe(record: logging.LogRecord) -> bool:
        if record.name == "tests.settlement_flush":
            loop.call_soon_threadsafe(flushed.set)
        elif record.exc_info and record.name in {
            "zeta.server.server", "zeta.server.approval_settlement.owner",
        }:
            records.append((record, replied.copy()))
            loop.call_soon_threadsafe(observed.put_nowait, None)
            if reuse_error and len(records) == 1 and record.thread != loop_thread:
                release_sink.wait(timeout=10)
        return True

    async def fail_resolution(*args: object, **kwargs: object) -> None:
        raise error

    # test-contract: seam — gate the physical writer and observe real log records.
    monkeypatch.setattr(_Client, "_write_physical", gate_reply)
    caplog.handler.addFilter(observe)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        with monkeypatch.context() as patch:
            params = {"request_id": approval["request_id"]}
            if grant_failure:
                patch.setattr(GrantPublication, "publish", fail_resolution)
                method = "approve"
                params["scope"] = "always_tool"
            else:
                method = "deny"
                patch.setattr(ConversationStore, "resolve_approval_async", fail_resolution)
            if drop_reply:
                # test-contract: transport — this request intentionally has no response.
                writer.write(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "deny", "params": params}).encode() + b"\n")
                await writer.drain()
            else:
                await _send(reader, writer, 4, method, params)
            await await_or_fail(entered.wait(), what="enter approval reply writer")
            if block_reply:
                assert not records, "settlement traceback emitted before the error reply"
            release.set()
            if not drop_reply:
                frames = await read_until(reader, lambda frame: frame.get("id") == 4, what="approval reply")
                message = "approval persistence failed: private-test-error" if grant_failure else "private-test-error"
                assert frames[-1] == {
                    "jsonrpc": "2.0", "id": 4,
                    "error": {"code": -32000, "message": message},
                }
            if not (request_filtered and owner_filtered):
                await await_or_fail(observed.get(), what="approval traceback")
        if reuse_error:
            control = server.controllers.attached().control
            monkeypatch.setattr(control, "pending_approvals", fail_resolution)
            assert (await _request(reader, writer, 5, "status"))[-1] == {
                "jsonrpc": "2.0", "id": 5,
                "error": {"code": -32000, "message": "private-test-error"},
            }
            release_sink.set()
            await await_or_fail(observed.get(), what="independent status traceback")
        # Close drains settlement tasks; the flush record follows every queued traceback.
        await await_or_fail(server.close(), what="serve close")
        queue_traceback(logging.getLogger("tests.settlement_flush"), "flush",
                        exc_info=(Exception, Exception("flush"), None))
        await await_or_fail(flushed.wait(), what="flush settlement log worker")
        expected_replies = (
            [] if request_filtered and owner_filtered
            else [set()] if drop_reply
            else [{4}, {4, 5}] if reuse_error
            else [{4}]
        )
        owner_reports = drop_reply or request_filtered
        expected_logger = (
            "zeta.server.approval_settlement.owner" if owner_reports else "zeta.server.server"
        )
        assert [seen for _, seen in records] == expected_replies
        assert all(record.name == expected_logger for record, _ in records)
        assert all(record.thread != loop_thread for record, _ in records)
        # Request records omit the message; owner records keep the settled exception and chain.
        assert all(
            (record.exc_info[1] is error) if owner_reports
            else "private-test-error" not in str(record.exc_info[1])
            for record, _ in records
        )
    finally:
        release.set()
        release_sink.set()
        caplog.handler.removeFilter(observe)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_status_store_integrity_failure_is_server_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    reader, writer = await _ready(server)

    async def fail_read() -> list[dict[str, object]]:
        raise ConversationIntegrityError("store read failed")

    monkeypatch.setattr(server.controllers.attached().control, "pending_approvals", fail_read)
    try:
        response = (await _request(reader, writer, 3, "status"))[-1]
        assert response["error"] == {
            "code": -32000,
            "message": "store read failed",
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_status_pending_foreground_has_delegated_false_and_no_child_id(
    tmp_path: Path,
) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        status = (await _request(reader, writer, 4, "status"))[-1]["result"]
        pending = status["pending_approvals"]
        assert len(pending) == 1
        assert pending[0]["request_id"] == approval["request_id"]
        assert pending[0]["delegated"] is False
        assert "agent_instance_id" not in pending[0]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_decision_then_loop_end_emits_single_approval_end(tmp_path: Path) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        await _request(
            reader, writer, 4, "deny", {"request_id": approval["request_id"]}
        )
        terminal_frames = await _frames_until_event(reader, "turn_end")
        ends = _named_events(terminal_frames, "approval_end")
        assert [event["request_id"] for event in ends] == [approval["request_id"]]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_lifecycle_prunes_ended_approvals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = 20
    backend = FakeBackend(
        [
            turn
            for index in range(turns)
            for turn in (
                ScriptedTurn(
                    tool_calls=[
                        ToolCall(
                            f"call-{index}",
                            "read",
                            {"path": str(tmp_path / f"input-{index}")},
                        )
                    ]
                ),
                ScriptedTurn([TextContent("done")]),
            )
        ]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    tool_end_written = asyncio.Event()
    controller = server.connections.legacy_controller_holder.connection
    original_send = server.connections.send
    original_write = controller._write_physical

    async def gated_send(connection: object, payload: bytes) -> bool:
        if connection is controller and json.loads(payload).get("id") == 4:
            await asyncio.wait_for(tool_end_written.wait(), 10)
        return await original_send(connection, payload)

    async def record_write(payload: bytes) -> bool:
        written = await original_write(payload)
        frame = json.loads(payload)
        if (
            frame.get("method") == "event"
            and frame["params"].get("event") == "tool_end"
        ):
            tool_end_written.set()
        return written

    monkeypatch.setattr(server.connections, "send", gated_send)
    monkeypatch.setattr(controller, "_write_physical", record_write)
    try:
        for index in range(turns):
            await _request(reader, writer, 3 + index * 2, "send", {"text": "read it"})
            approval = await _event(reader, "approval_request")
            await _request(
                reader,
                writer,
                4 + index * 2,
                "deny",
                {"request_id": approval["request_id"]},
            )
            await _frames_until_event(reader, "tool_end")
            await _frames_until_event(reader, "agent_end")

        assert next(iter(server.connections.clients()), None) is not None
        assert server.controllers.attached().control._approvals.state.records == {}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_and_steer_continue_the_same_turn(tmp_path: Path) -> None:
    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("call-1", "read", {"path": str(target)})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        await _event(reader, "approval_request")
        await _request(reader, writer, 4, "steer", {"text": "also check this"})
        await _request(reader, writer, 5, "approve", {"request_id": "call-1"})
        await _event(reader, "assistant_message")
        await _event(reader, "turn_end")
        assert any(
            message.role.value == "user"
            and any(
                getattr(block, "text", "") == "also check this"
                for block in message.content
            )
            for message in backend.calls[1][0]
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_scope_always_tool_records_session_policy_and_skips_next_turn(
    tmp_path: Path,
) -> None:
    """always_tool approval mutates always_allow, so the next turn's same-tool
    call auto-runs without prompting. Other tools still ask, and the effect
    lasts the session only — a legacy client that omits `scope` sees the old
    per-request behavior."""

    first = tmp_path / "one.txt"
    first.write_text("first")
    second = tmp_path / "two.txt"
    second.write_text("second")
    first_call = ToolCall("call-1", "read", {"path": str(first)})
    second_call = ToolCall("call-2", "read", {"path": str(second)})
    bash_call = ToolCall("call-3", "bash", {"command": "true"})
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[first_call]),
            ScriptedTurn(tool_calls=[second_call, bash_call]),
            ScriptedTurn([TextContent("done")]),
        ]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read them"})
        first_ask = await _event(reader, "approval_request")
        assert first_ask["request_id"] == "call-1"
        allowed = await _request(
            reader,
            writer,
            4,
            "approve",
            {"request_id": "call-1", "scope": "always_tool"},
        )
        assert allowed[-1]["result"]["scope"] == "always_tool"
        assert allowed[-1]["result"]["decision"] == "approve"
        assert server.controllers.attached().runtime.policy is not None
        assert any(
            rule.tool == "read" and rule.pattern is None
            for rule in server.controllers.attached().runtime.policy.always_allow
        )
        # The next turn's read auto-approves (no fresh approval_request for
        # call-2). The bash call in the same turn still asks. Its request can
        # arrive before or after the approval response; both orders are valid.
        asks = _named_events(allowed, "approval_request")
        next_ask = asks[-1] if asks else await _event(reader, "approval_request")
        assert next_ask["request_id"] == "call-3", (
            "read must auto-approve after always_tool, so the next ask is bash"
        )
        await _request(reader, writer, 5, "deny", {"request_id": "call-3"})
        await _frames_until_event(reader, "turn_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_without_scope_keeps_legacy_shape(tmp_path: Path) -> None:
    """Omitting `scope` preserves the pre-ZETA-131 wire shape: no `scope` key
    in the result and no policy mutation. Legacy clients keep working."""

    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("call-1", "read", {"path": str(target)})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        await _event(reader, "approval_request")
        frames = await _request(reader, writer, 4, "approve", {"request_id": "call-1"})
        result = frames[-1]["result"]
        assert result == {
            "accepted": True,
            "request_id": "call-1",
            "decision": "approve",
        }
        assert server.controllers.attached().runtime.policy is not None
        assert not server.controllers.attached().runtime.policy.always_allow
        await _event(reader, "turn_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_scope_rejects_invalid_values(tmp_path: Path) -> None:
    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("call-1", "read", {"path": str(target)})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        await _event(reader, "approval_request")
        rejected = await _request(
            reader,
            writer,
            4,
            "approve",
            {"request_id": "call-1", "scope": "session"},
        )
        assert rejected[-1]["error"]["code"] == -32602
        rejected_deny = await _request(
            reader,
            writer,
            5,
            "deny",
            {"request_id": "call-1", "scope": "always_tool"},
        )
        assert rejected_deny[-1]["error"]["code"] == -32602
        # Non-string scope shapes (array, object, null, integer, boolean)
        # must return -32602, not the -32000 the set-membership check raised
        # before the type guard landed.
        next_id = 6
        for bad_scope in ([], {}, None, 1, True):
            rejected_shape = await _request(
                reader,
                writer,
                next_id,
                "approve",
                {"request_id": "call-1", "scope": bad_scope},
            )
            error = rejected_shape[-1]["error"]
            assert error["code"] == -32602, f"scope={bad_scope!r} error {error!r}"
            assert error["message"] == "scope must be 'once' or 'always_tool'"
            next_id += 1
        await _request(reader, writer, next_id, "deny", {"request_id": "call-1"})
        await _frames_until_event(reader, "turn_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_resumed_approval_finishes_idle_after_terminal_event(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="offline", cwd=tmp_path)
    )
    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("resumed-call", "read", {"path": str(target)})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    opened.store.close()
    backend = FakeBackend([])
    server = ZetaServer(
        home=tmp_path,
        provider="codex",
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(
            reader, writer, 2, "resume", {"session_id": opened.metadata.session_id}
        )
        approved = await _request(reader, writer, 3, "approve", {"request_id": call.id})
        assert approved[-1]["result"]["decision"] == "approve"
        await _event(reader, "tool_end")
        turn_task = server.controllers.attached().control._turn_task
        assert turn_task is not None
        await asyncio.wait_for(turn_task, 10)
        status = await _request(reader, writer, 4, "status")
        assert status[-1]["result"]["state"] == "idle"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_abort_mid_stream(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn([TextContent("first"), TextContent("second")], delay=0.2)]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "stop"})
        await _event(reader, "assistant_delta")
        frames = await _request(reader, writer, 4, "abort")
        assert frames[-1]["result"]["aborted"] is True
        await _frames_until_event(reader, "turn_aborted")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["session", "foreground"])
async def test_new_run_after_approval_abort_runs_normally(
    tmp_path: Path,
    scope: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = ToolCall("approval-race", "read", {"path": str(tmp_path / "input")})
    next_reply = "the next serve run completed"
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[call]),
            ScriptedTurn([TextContent(next_reply)]),
        ]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    approval_end_started = asyncio.Event()
    allow_approval_end = asyncio.Event()
    reader, writer = await _connect(server)
    original_write_physical = server.connections._write_physical

    async def pause_approval_end(connection: object, payload: object) -> object:
        frame = json.loads(payload)
        if frame.get("params", {}).get("event") == "approval_end":
            approval_end_started.set()
            await await_or_fail(
                allow_approval_end.wait(),
                what="approval_end release gate",
            )
        return await original_write_physical(connection, payload)

    # test-contract: seam hold the physical approval-end write during abort
    monkeypatch.setattr(server.connections, "_write_physical", pause_approval_end)
    abort: asyncio.Task[list[dict[str, Any]]] | None = None
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "wait for approval"})
        await _event(reader, "approval_request")

        abort = asyncio.create_task(
            _request(reader, writer, 4, "abort", {"scope": scope})
        )
        await await_or_fail(
            approval_end_started.wait(),
            what="approval_end publication gate",
        )
        allow_approval_end.set()

        response = await await_or_fail(abort, what="abort response")
        assert response[-1]["result"] == {"aborted": True}
        frames = list(response)
        if not _named_events(frames, "turn_aborted"):
            frames += await await_or_fail(
                _frames_until_event(reader, "turn_aborted"),
                what="turn_aborted frame",
            )
        sentinel = asyncio.Event()
        asyncio.get_running_loop().call_soon(sentinel.set)
        await await_or_fail(sentinel.wait(), what="post-abort sentinel")

        names = [
            frame.get("params", {}).get("event")
            for frame in frames
            if frame.get("params", {}).get("event") is not None
        ]
        approval_end_index = names.index("approval_end")
        turn_aborted_index = names.index("turn_aborted")
        assert names[approval_end_index : turn_aborted_index + 1] == [
            "approval_end",
            "tool_end",
            "turn_aborted",
        ]
        canceled_tool_end = _named_events(frames, "tool_end")[-1]
        assert canceled_tool_end["tool_call"]["id"] == call.id
        assert canceled_tool_end["tool_result"]["is_canceled"] is True
        assert len(backend.calls) == 1
        history = branch_messages(server.controllers.attached().runtime.opened.store)
        assert next_reply not in json.dumps(
            [message.to_dict() for message in history]
        )
        frames += await _request(reader, writer, 5, "status", {})
        names = [frame.get("params", {}).get("event") for frame in frames]
        assert names.count("approval_end") == 1
        assert names.index("approval_end") < names.index("turn_aborted")
        after_abort = names[names.index("turn_aborted") + 1 :]
        assert not {"tool_start", "tool_end", "turn_start"}.intersection(after_abort)

        next_frames = await _request(
            reader, writer, 6, "send", {"text": "run after abort"}
        )
        if not _named_events(next_frames, "turn_end"):
            try:
                next_frames += await asyncio.wait_for(
                    _frames_until_event(reader, "turn_end"), 10
                )
            except TimeoutError:
                assert len(backend.calls) == 2
                raise
        next_names = [
            frame.get("params", {}).get("event")
            for frame in next_frames
            if frame.get("params", {}).get("event") is not None
        ]
        assert [
            name for name in next_names if name in {"turn_start", "turn_end"}
        ] == ["turn_start", "turn_end"]
        history = branch_messages(server.controllers.attached().runtime.opened.store)
        assert next_reply in json.dumps([message.to_dict() for message in history])
    finally:
        allow_approval_end.set()
        if abort is not None and not abort.done():
            abort.cancel()
            await await_or_fail(
                asyncio.gather(abort, return_exceptions=True),
                what="abort request cleanup",
            )
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_foreground_abort_only_ends_foreground_approval(
    tmp_path: Path,
) -> None:
    call = ToolCall("foreground-approval", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    child_store = await asyncio.to_thread(ConversationStore, tmp_path / "delegated-child")
    child_task: asyncio.Task[None] | None = None
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "wait for approval"})
        foreground = await _event(reader, "approval_request")

        delegated_call = ToolCall("child-approval", "bash", {"command": "true"})
        delegated_request = ApprovalRequest(
            delegated_call.id,
            delegated_call,
            child_instance_id="background-child",
        )
        await asyncio.to_thread(
            child_store.append_message_with_approval_requests,
            Message(MessageRole.ASSISTANT, [ToolUseContent(delegated_call)]),
            [(delegated_call.id, delegated_call)],
        )
        assert server.controllers.attached().runtime.policy is not None
        server.controllers.attached().runtime.policy.register_delegated(
            delegated_request,
            child_store,
            child_instance_id="background-child",
        )
        assert server.controllers.attached().runtime.loop is not None
        child_task = asyncio.create_task(
            asyncio.wait_for(asyncio.Event().wait(), 60)
        )
        server.controllers.attached().runtime.loop._background_owner.register(
            "background-child", child_task.cancel, child_task
        )
        assert next(iter(server.connections.clients()), None) is not None
        server.controllers.attached().control._approvals.observe(delegated_request)

        await _request(reader, writer, 4, "abort", {"scope": "foreground"})
        ended = [await _event(reader, "approval_end")]
        assert [event["request_id"] for event in ended] == [foreground["request_id"]]
        assert delegated_request.key in server.controllers.attached().control._approvals.active_keys()
        assert delegated_request.key in server.controllers.attached().control._approvals.state.records
        assert server.controllers.attached().runtime.policy._delegated == {}
        assert not child_task.done()
    finally:
        await close_serve(server, writer)
        await asyncio.to_thread(child_store.close)


@pytest.mark.asyncio
async def test_foreground_abort_mid_stream_keeps_pending_steering(
    tmp_path: Path,
) -> None:
    backend = BlockingThenCaptureBackend()
    server = ZetaServer(
        provider="codex",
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
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        assert hello[-1]["result"]["capabilities"]["features"] == ["abort_scope"]
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "start"})
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        await _request(reader, writer, 4, "steer", {"text": "keep this"})

        frames = await _request(reader, writer, 5, "abort", {"scope": "foreground"})
        assert frames[-1]["result"] == {"aborted": True}
        await _frames_until_event(reader, "turn_aborted")
        assert server.controllers.attached().runtime.loop is not None
        assert server.controllers.attached().runtime.loop.has_pending_steering

        await _request(reader, writer, 6, "send", {"text": "continue"})
        await _event(reader, "agent_end")
        assert any(
            message.role is MessageRole.USER
            and any(
                isinstance(block, TextContent) and block.text == "keep this"
                for block in message.content
            )
            for message in backend.calls[1]
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_clear_steering_returns_cleared_count(tmp_path: Path) -> None:
    backend = BlockingThenCaptureBackend()
    server = ZetaServer(
        provider="codex",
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
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        assert "clear_steering" in hello[-1]["result"]["capabilities"]["requests"]
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "start"})
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        await _request(reader, writer, 4, "steer", {"text": "discard one"})
        await _request(reader, writer, 5, "steer", {"text": "discard two"})

        cleared = await _request(reader, writer, 6, "clear_steering")
        assert cleared[-1]["result"] == {"cleared": 2}
        assert server.controllers.attached().runtime.loop is not None
        assert not server.controllers.attached().runtime.loop.has_pending_steering
        assert (await _request(reader, writer, 7, "clear_steering"))[-1]["result"] == {
            "cleared": 0
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_clear_steering_requires_abort_scope_feature(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(server)
    try:
        frames = await _request(reader, writer, 3, "clear_steering")
        assert frames[-1]["error"] == {
            "code": -32601,
            "message": "clear_steering requires the negotiated abort_scope feature",
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_foreground_abort_does_not_interrupt_tool_cleanup(
    tmp_path: Path,
) -> None:
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()
    cleanup_finished = asyncio.Event()
    handler_started = asyncio.Event()

    async def controlled_tool(arguments: dict[str, Any]) -> ToolResult:
        del arguments
        handler_started.set()
        try:
            await await_or_fail(
                asyncio.Event().wait(), what="controlled tool wait"
            )
        except asyncio.CancelledError:
            cleanup_started.set()
            await await_or_fail(cleanup_release.wait(), what="cleanup release")
            cleanup_finished.set()
            return ToolResult("controlled", "cleaned up")

    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("controlled", "controlled", {})],
            )
        ]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        cli_yolo=True,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    abort: asyncio.Task[list[dict[str, Any]]] | None = None
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        assert server.controllers.attached().runtime.loop is not None
        server.controllers.attached().runtime.loop.tool_registry.register(
            "controlled",
            controlled_tool,
            parameters={"type": "object", "properties": {}},
            requires_approval=False,
        )
        await _request(reader, writer, 3, "send", {"text": "run controlled"})
        await _event(reader, "tool_start")
        await await_or_fail(handler_started.wait(), what="controlled tool start")

        abort = asyncio.create_task(
            _request(reader, writer, 4, "abort", {"scope": "foreground"})
        )
        await await_or_fail(cleanup_started.wait(), what="tool cleanup start")
        cleanup_release.set()
        frames = await await_or_fail(abort, what="foreground abort response")
        assert frames[-1]["result"] == {"aborted": True}
        await await_or_fail(cleanup_finished.wait(), what="tool cleanup finish")
    finally:
        cleanup_release.set()
        if abort is not None and not abort.done():
            abort.cancel()
            await await_or_fail(
                asyncio.gather(abort, return_exceptions=True),
                what="foreground abort cleanup",
            )
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_foreground_abort_cancels_tool_but_keeps_background_child(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "foreground-finished"
    release = tmp_path / "release-foreground"
    pid_path = tmp_path / "foreground-pid"
    command = (
        f"echo $$ > {shlex.quote(str(pid_path))} && "
        f"{wait_for_path_command(release)} && touch {shlex.quote(str(marker))}"
    )
    backend = BackgroundChildAndForegroundToolBackend(command)
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        cwd=tmp_path,
        socket_path=_socket_path(tmp_path),
        cli_yolo=True,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "start child"})
        await _event(reader, "agent_end")
        await asyncio.wait_for(backend.child_started.wait(), TIMEOUT)
        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        owner = loop._background_owner
        assert owner.running

        await _request(reader, writer, 4, "send", {"text": "run slowly"})
        await _event(reader, "tool_start")
        foreground_pid: int | None = None
        async with asyncio.timeout(TIMEOUT):
            while foreground_pid is None:
                try:
                    foreground_pid = int(pid_path.read_text())
                except (FileNotFoundError, ValueError):
                    await asyncio.sleep(0)
        frames = await _request(reader, writer, 5, "abort", {"scope": "foreground"})
        assert frames[-1]["result"] == {"aborted": True}
        await _frames_until_event(reader, "turn_aborted")
        assert owner.running

        backend.release_child.set()
        completion = await _event(reader, "tool_end")
        assert completion["tool_call"]["id"] == "background-child"
        assert completion["tool_result"]["content"].startswith("child complete")
        async with asyncio.timeout(TIMEOUT):
            while True:
                try:
                    os.kill(foreground_pid, 0)
                except ProcessLookupError:
                    break
                await asyncio.sleep(0.01)
        release.touch()
        assert not marker.exists()
    finally:
        backend.release_child.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_abort_scope_requires_negotiation_and_rejects_unknown_scope(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(server)
    try:
        unnegotiated = await _request(
            reader, writer, 3, "abort", {"scope": "foreground"}
        )
        assert unnegotiated[-1]["error"]["code"] == -32602
    finally:
        await close_serve(server, writer)

    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        unknown = await _request(reader, writer, 3, "abort", {"scope": "turn"})
        assert unknown[-1]["error"]["code"] == -32602
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_resume_second_client_and_malformed_frame(tmp_path: Path) -> None:
    first = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(first)
    session = (await _request(reader, writer, 3, "status"))[-1]["result"]["session"][
        "session_id"
    ]
    try:
        second_reader, second_writer = await asyncio.wait_for(
            asyncio.open_unix_connection(str(first.socket_path)), TIMEOUT
        )
        refused = (
            await _request(
                second_reader,
                second_writer,
                1,
                "hello",
                {"protocol_version": "1.0"},
            )
        )[-1]
        assert refused["error"]["code"] == -32001
        second_writer.close()
        await asyncio.wait_for(second_writer.wait_closed(), TIMEOUT)
        writer.write(b"not json\n")
        await writer.drain()
        malformed = await _read(reader)
        assert malformed["error"]["code"] == -32700
    finally:
        await close_serve(first, writer)

    resumed = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _connect(resumed)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        frames = await _request(reader, writer, 2, "resume", {"session_id": session})
        assert frames[-1]["result"]["session"]["session_id"] == session
    finally:
        await close_serve(resumed, writer)


@pytest.mark.asyncio
async def test_server_can_bind_localhost_port(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        assert server.port != 0
        assert server.address.startswith("127.0.0.1:")
        result = await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        assert result[-1]["result"]["protocol_version"] == "1.0"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_oversized_frame_returns_error_and_keeps_connection_usable(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(server)
    try:
        oversized = (
            b'{"jsonrpc":"2.0","id":"oversized","method":"status","params":{"padding":"'
            + b"x" * MAX_FRAME_BYTES
            + b'"}}\n'
        )
        writer.write(oversized)
        await writer.drain()
        error = await _read(reader)
        assert error["id"] == "oversized"
        assert error["error"]["code"] == -32600
        status = await _request(reader, writer, 3, "status")
        assert status[-1]["result"]["session"] is not None
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_maximum_legal_frame_gets_bounded_error_response(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _connect(server)
    await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
    await _request(reader, writer, 2, "new_session", {"provider": "codex"})
    assert server.controllers.attached().runtime.opened is not None
    server.controllers.attached().runtime.opened.metadata.system_prompt = "x" * MAX_FRAME_BYTES
    request_id = "legal-frame"
    padding_length = MAX_FRAME_BYTES
    while True:
        candidate = (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "status",
                    "params": {"padding": "x" * padding_length},
                },
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
        if len(candidate) <= MAX_FRAME_BYTES:
            break
        padding_length -= len(candidate) - MAX_FRAME_BYTES
    padding_length += MAX_FRAME_BYTES - len(candidate)
    candidate = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "status",
                "params": {"padding": "x" * padding_length},
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode()
    assert len(candidate) == MAX_FRAME_BYTES
    try:
        writer.write(candidate)
        await writer.drain()
        raw = await _read_raw(reader)
        response_frame = json.loads(raw)
        assert response_frame["id"] == request_id
        assert response_frame["error"]["code"] == -32007
        assert len(raw) <= MAX_FRAME_BYTES
    finally:
        await close_serve(server, writer)


def test_request_id_limit_is_inclusive() -> None:
    valid = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "x" * MAX_REQUEST_ID_BYTES,
            "method": "status",
        }
    ).encode()
    invalid = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": "x" * (MAX_REQUEST_ID_BYTES + 1),
            "method": "status",
        }
    ).encode()
    from zeta.server.protocol import ProtocolError

    codec = FrameCodec()
    assert codec.parse_request(valid)["id"] == "x" * MAX_REQUEST_ID_BYTES
    with pytest.raises(ProtocolError, match="request id exceeds"):
        codec.parse_request(invalid)


@pytest.mark.asyncio
async def test_huge_numeric_request_id_returns_error_and_keeps_connection_usable(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(server)
    try:
        writer.write(
            b'{"jsonrpc":"2.0","id":'
            + b"7" * 5_000
            + b',"method":"status","params":{}}\n'
        )
        await writer.drain()
        error = await _read(reader)
        assert error["id"] is None
        assert error["error"]["code"] == -32600
        status = await _request(reader, writer, 3, "status")
        assert status[-1]["result"]["session"] is not None
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_malformed_and_wrong_type_frames_keep_connection_usable(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(server)
    try:
        writer.write(b'{"jsonrpc":"2.0","id":"known-id","method":NaN,"params":{}}\n')
        await writer.drain()
        malformed = await _read(reader)
        assert malformed["id"] == "known-id"
        assert malformed["error"]["code"] == -32700

        writer.write(
            b'{"jsonrpc":"2.0","id":["wrong-type"],"method":"status","params":{}}\n'
        )
        await writer.drain()
        wrong_type = await _read(reader)
        assert wrong_type["id"] is None
        assert wrong_type["error"]["code"] == -32600

        status = await _request(reader, writer, 3, "status")
        assert status[-1]["result"]["session"] is not None
    finally:
        await close_serve(server, writer)


def test_protocol_schema_documents_all_reviewed_event_contracts() -> None:
    protocol = (Path(__file__).parents[1] / "docs" / "serve-protocol.md").read_text(
        encoding="utf-8"
    )
    rows = protocol.splitlines()
    assert (
        "| `frame_too_large` | `-32007` | none | "
        "outbound frame exceeds the size limit |"
    ) in rows
    events = json.loads(
        (Path(__file__).parents[1] / "docs" / "serve-protocol.schema.json").read_text(encoding="utf-8")
    )["events"]
    assert events["tool_output"]["params"]["required"] == ["data", "event", "output", "tool_call"]
    for name in ("turn_start", "turn_end", "agent_start", "agent_end", "message_start", "compaction_start", "compaction_end"):
        assert events[name]["params"]["properties"]["data"]["type"] == "object"
    assert "during tool execution or approval waits" in protocol


@pytest.mark.asyncio
async def test_list_sessions_marks_oversized_result_as_truncated(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    huge = SessionMetadata.new(
        session_id="a" * 32,
        provider="codex",
        model="offline",
        cwd=str(tmp_path),
        retained_tail=8,
        compaction_budget=200_000,
        system_prompt="x" * MAX_FRAME_BYTES,
    )
    server.manager.list_sessions_read_only = lambda: [huge]
    reader, writer = await _ready(server)
    try:
        frames = await _request(reader, writer, 3, "list_sessions")
        result = frames[-1]["result"]
        assert result.get("truncated") is not True
        assert len(result["sessions"]) == 1
        assert len(json.dumps(frames[-1]).encode()) <= MAX_FRAME_BYTES
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_list_sessions_uses_maximum_request_id_for_boundary(
    tmp_path: Path,
) -> None:
    codec = FrameCodec()
    probe = SessionMetadata.new(
        session_id="a" * 32,
        provider="codex",
        model="offline",
        cwd=str(tmp_path),
        retained_tail=8,
        compaction_budget=200_000,
    )
    probe_wire = {
        **probe.to_catalog_dict(),
        "first_message_preview": "",
        "in_use": False,
    }
    base_size = len(codec.response(0, {"sessions": [probe_wire]}))
    huge = SessionMetadata.new(
        session_id=probe.session_id,
        provider="codex",
        model="offline",
        cwd=str(tmp_path),
        retained_tail=8,
        compaction_budget=200_000,
        system_prompt="x" * (MAX_FRAME_BYTES - 128 - base_size),
    )
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    server.manager.list_sessions_read_only = lambda: [huge]
    reader, writer = await _connect(server)
    request_id = "x" * MAX_REQUEST_ID_BYTES
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        frames = await _request(reader, writer, request_id, "list_sessions")
        assert len(frames[-1]["result"]["sessions"]) == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_invalid_utf8_tail_preserves_request_id(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(server)
    try:
        writer.write(
            b'{"jsonrpc":"2.0","id":"tail-id","method":"status","params":{}}\xff\n'
        )
        await writer.drain()
        error = await _read(reader)
        assert error["id"] == "tail-id"
        assert error["error"]["code"] == -32700
    finally:
        await close_serve(server, writer)


async def _unix_hello(server: ZetaServer, request_id: str) -> None:
    reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
    try:
        reply = await _request(
            reader, writer, request_id, "hello", {"protocol_version": "1.0"}
        )
        assert reply[-1]["result"]["server"] == "zeta"
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_socket_start_rejects_regular_path_and_removes_stale_socket(
    tmp_path: Path,
) -> None:
    socket_path = _socket_path(tmp_path)
    socket_path.write_text("do not delete")
    server = ZetaServer(home=tmp_path, socket_path=socket_path, provider="codex")
    with pytest.raises(RuntimeError, match="non-socket"):
        await server.start()
    socket_path.unlink()

    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(socket_path))
    stale.close()
    await server.start()
    contender = ZetaServer(
        home=tmp_path / "contender", socket_path=socket_path, provider="codex"
    )
    try:
        assert stat.S_IMODE(socket_path.stat().st_mode) == 0o600
        await _unix_hello(server, "stale-replaced")
        with pytest.raises(RuntimeError, match="already listening"):
            await contender.start()
        await _unix_hello(server, "live-server-preserved")
    finally:
        await contender.close()
        await server.close()
    assert not socket_path.exists()


@pytest.mark.asyncio
async def test_old_server_close_preserves_replacement_protocol_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket_path = _socket_path(tmp_path)
    old_server = ZetaServer(
        home=tmp_path / "old", socket_path=socket_path, provider="codex"
    )
    replacement = ZetaServer(
        home=tmp_path / "replacement", socket_path=socket_path, provider="codex"
    )

    with monkeypatch.context() as patch:
        patch.setattr(fcntl, "flock", lambda *_args: None)
        await old_server.start()
    socket_path.unlink()
    await replacement.start()
    try:
        await _unix_hello(replacement, "replacement-before-close")
        await old_server.close()
        await _unix_hello(replacement, "replacement-after-close")
    finally:
        await old_server.close()
        await replacement.close()


@pytest.mark.asyncio
async def test_socket_lock_prevents_replacement_during_owner_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket_path = _socket_path(tmp_path)
    owner = ZetaServer(
        home=tmp_path / "owner", socket_path=socket_path, provider="codex"
    )
    contender = ZetaServer(
        home=tmp_path / "contender", socket_path=socket_path, provider="codex"
    )
    socket_path = owner.socket_path
    await owner.start()
    await _unix_hello(owner, "owner")

    real_unlink = os.unlink
    attempted = False
    contender_error: Exception | None = None
    path_after_attempt: bool | None = None

    def interleaved_unlink(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *args: object,
        **kwargs: object,
    ) -> None:
        nonlocal attempted, contender_error, path_after_attempt
        if Path(os.fsdecode(path)) != socket_path or attempted:
            real_unlink(path, *args, **kwargs)
            return
        attempted = True
        real_unlink(path)

        def run_contender() -> None:
            nonlocal contender_error
            try:
                asyncio.run(contender.start())
            except RuntimeError as exc:
                contender_error = exc

        thread = threading.Thread(target=run_contender)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()
        path_after_attempt = socket_path.exists()
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", interleaved_unlink)
    await owner.close()

    assert attempted
    assert isinstance(contender_error, RuntimeError)
    assert "already listening" in str(contender_error)
    assert path_after_attempt is False

    replacement = ZetaServer(
        home=tmp_path / "replacement", socket_path=socket_path, provider="codex"
    )
    await replacement.start()
    try:
        await _unix_hello(replacement, "replacement-after-owner-close")
    finally:
        await replacement.close()
    assert not socket_path.exists()


@pytest.mark.asyncio
async def test_account_warning_waits_for_successful_hello(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    await server.start()
    server._account_warnings = ("could not clean up account directory /secret",)
    writers = []
    try:
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        writers.append(writer)
        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(0)
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        writers.append(writer)
        hello = await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        assert hello[-1]["result"]["notices"] == [
            "could not clean up account directory /secret",
        ]
    finally:
        await close_serve(server, *writers)


@pytest.mark.asyncio
async def test_rejected_pre_hello_request_closes_connection(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _connect(server)
    try:
        writer.write(b'{"jsonrpc":"2.0","id":1,"method":"status","params":{}}\n')
        await writer.drain()
        error = await _read(reader)
        assert error["error"]["code"] == -32002
        assert await asyncio.wait_for(reader.read(), TIMEOUT) == b""
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_disconnect_aborts_pending_approval_without_phantom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    # The disconnect abort is made durable inside the controller-release task,
    # not synchronously on the read loop. Capture that task so the assertion
    # waits for the real completion signal instead of a wall-clock sleep.
    release_started = asyncio.Event()
    release_tasks: list[asyncio.Task[None]] = []
    begin_controller_release = server.controllers.attached().control.begin_controller_release

    def capture_release(**kwargs: object) -> asyncio.Task[None]:
        task = begin_controller_release(**kwargs)
        release_tasks.append(task)
        release_started.set()
        return task

    monkeypatch.setattr(server.controllers.attached().control, "begin_controller_release", capture_release)
    reader, writer = await _ready(server)
    await _request(reader, writer, 3, "send", {"text": "read it"})
    await _event(reader, "approval_request")
    writer.close()
    await writer.wait_closed()
    await await_or_fail(release_started.wait(), what="controller release start")
    await await_or_fail(
        asyncio.shield(release_tasks[0]), what="controller release abort"
    )
    assert server.controllers.attached().runtime.policy is not None
    assert (await server.controllers.attached().runtime.policy.pending_requests()) == []
    await server.close()


@pytest.mark.asyncio
async def test_late_approval_after_disconnect_abort_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    assert server.connections is not None
    controller = server.connections.legacy_controller_holder
    assert controller is not None
    first_client_released = asyncio.Event()
    release = server.connections.release

    def record_release(connection: object) -> None:
        release(connection)
        if connection is controller.connection:
            first_client_released.set()

    monkeypatch.setattr(server.connections, "release", record_release)
    second_writer = None
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        await _event(reader, "approval_request")
        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(first_client_released.wait(), 10)
        second_reader, second_writer = await asyncio.open_unix_connection(
            str(server.socket_path)
        )
        await _request(
            second_reader,
            second_writer,
            1,
            "hello",
            {"protocol_version": "1.0"},
        )
        error = (
            await _request(
                second_reader,
                second_writer,
                2,
                "approve",
                {"request_id": "call-1"},
            )
        )[-1]
        assert error["error"]["code"] == -32006
    finally:
        await close_serve(server, writer, second_writer)


@pytest.mark.asyncio
async def test_client_close_persists_streamed_data(tmp_path: Path) -> None:
    backend = FakeBackend(
        [ScriptedTurn([TextContent("first"), TextContent("second")], delay=0.2)]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    session_id = server.controllers.attached().runtime.session_id
    await _request(reader, writer, 3, "send", {"text": "stream"})
    await _event(reader, "assistant_delta")
    writer.close()
    await writer.wait_closed()
    # test-contract: latency < the detached turn must commit before reopening
    await asyncio.sleep(0.1)
    reopened = await asyncio.to_thread(server.controllers.attached().runtime.manager.open, session_id)
    try:
        messages = branch_messages(reopened.store)
    finally:
        await asyncio.to_thread(reopened.store.close)
    assert any(
        message.role.value == "assistant"
        and "first" in "".join(getattr(block, "text", "") for block in message.content)
        for message in messages
    )
    await server.close()


def _bare_approval_lifecycle(tmp_path: Path) -> ApprovalLifecycle:
    def admit(*args: object, **kwargs: object) -> Admission:
        del args, kwargs
        return Admission("admitted")

    async def offload(job: Callable[[], object]) -> object:
        return job()

    policy = ApprovalPolicy(store=ConversationStore(tmp_path / "parent"))
    return ApprovalLifecycle(
        admit=admit,
        request_turn_failure=lambda: None,
        policy=lambda: policy,
        session_id=lambda: "session",
        parent_store=lambda: None,
        offload=offload,
        is_closing=lambda: False,
    )


def test_delegated_approval_wire_keys_are_unique(tmp_path: Path) -> None:
    approvals = _bare_approval_lifecycle(tmp_path)
    tool_call = ToolCall("same", "read", {"path": "x"})
    first = ApprovalRequest("same", tool_call, child_instance_id="child-a")
    second = ApprovalRequest("same", tool_call, child_instance_id="child-b")
    approvals.register_delegated(first, ConversationStore(tmp_path / "a"), "child-a")
    approvals.register_delegated(second, ConversationStore(tmp_path / "b"), "child-b")
    assert approvals.wire_id(first.key) != approvals.wire_id(second.key)


@pytest.mark.asyncio
async def test_serve_child_cleanup_is_segment_exact(tmp_path: Path) -> None:
    approvals = _bare_approval_lifecycle(tmp_path)
    stores: dict[str, ConversationStore] = {}
    requests: dict[str, ApprovalRequest] = {}
    try:
        for index, child_id in enumerate(("session:1:1", "session:10", "session:1x")):
            store = ConversationStore(tmp_path / f"serve-child-{index}")
            call = ToolCall(f"serve-call-{index}", "read", {"path": "input"})
            store.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call)],
            )
            request = ApprovalRequest(call.id, call, child_instance_id=child_id)
            approvals.register_delegated(request, store, child_id)
            await approvals.transition(
                Start(
                    StreamEvent(
                        StreamEventType.TOOL_APPROVAL_START,
                        tool_call=call,
                        data={"agent_instance_id": child_id},
                    ),
                    "session",
                    "approval_request",
                )
            )
            stores[child_id] = store
            requests[child_id] = request

        cleanup = approvals.cleanup_delegated("session:1")
        assert cleanup is not None
        await await_or_fail(cleanup, what="serve nested child cleanup")

        nested = requests["session:1:1"]
        assert (await stores["session:1:1"].approval_resolution(nested.request_id))[
            "reason"
        ] == "child_cleanup"
        assert set(approvals.active_keys()) == {
            requests["session:10"].key,
            requests["session:1x"].key,
        }
    finally:
        await approvals.wait_for_approval_settlement()
        for store in stores.values():
            store.close()
        approvals._policy().store.close()


@pytest.mark.asyncio
async def test_reused_core_key_gets_fresh_wire_id_after_end(tmp_path: Path) -> None:
    approvals = _bare_approval_lifecycle(tmp_path)
    store = ConversationStore(tmp_path / "child")
    tool_call = ToolCall("same", "read", {"path": "x"})
    request = ApprovalRequest("same", tool_call, child_instance_id="child")
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(tool_call)]),
        [(tool_call.id, tool_call)],
    )
    approvals.register_delegated(request, store, "child")
    first = approvals.wire_id(request.key)
    await approvals.transition(
        Start(
            StreamEvent(
                StreamEventType.TOOL_APPROVAL_START,
                tool_call=tool_call,
                data={"agent_instance_id": "child"},
            ),
            "session",
            "approval_request",
        )
    )
    await approvals.transition(Cancel(tool_call.id, "child", "turn_canceled"))
    approvals.register_delegated(request, store, "child")
    assert approvals.wire_id(request.key) != first


@pytest.mark.asyncio
async def test_account_lock_wait_precedes_successful_assistant_frame(
    tmp_path: Path,
) -> None:
    backend = AccountLockRetryBackend()
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        frames = await _request(reader, writer, 3, "send", {"text": "hello"})
        while not any(
            frame.get("params", {}).get("event") == "agent_end" for frame in frames
        ):
            frames.append(await _read(reader))
    finally:
        await close_serve(server, writer)

    events = [frame["params"] for frame in frames if frame.get("method") == "event"]
    names = [event["event"] for event in events]
    retry = next(event for event in events if event["event"] == "retry")
    assert "waiting for account lock" in retry["data"]["text"]
    assert names.index("retry") < names.index("assistant_message")
    assert backend.calls == 2


@pytest.mark.asyncio
async def test_long_rate_limit_hold_reaches_client_then_turn_completes(
    tmp_path: Path,
) -> None:
    backend = LongRateLimitBackend()
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        frames = await _request(reader, writer, 3, "send", {"text": "hello"})
        while not any(
            frame.get("params", {}).get("event") == "agent_end" for frame in frames
        ):
            frames.append(await _read(reader))
    finally:
        await close_serve(server, writer)

    events = [frame["params"] for frame in frames if frame.get("method") == "event"]
    names = [event["event"] for event in events]
    assert "error" not in names
    retries = [event["data"] for event in events if event["event"] == "retry"]
    assert [retry["kind"] for retry in retries] == ["provider_rate_limit_hold"]
    retry = retries[0]
    assert (retry["delay"], retry["retry_after"]) == (300, 524749)
    assert retry["provider"] == "codex"
    assert retry["reason"] and retry["attempt"] == 1
    assert retry["until"] > 0 and "rate-limited until" in retry["text"]
    assert names.index("retry") < names.index("assistant_message")
    assert backend.calls == 2 and sum(backend.waits) == 300


@pytest.mark.asyncio
async def test_negotiated_client_receives_assistant_reset(tmp_path: Path) -> None:
    backend, hello, frames = await _provider_retry_frames(
        tmp_path, features=["assistant_reset"]
    )

    assert hello["capabilities"]["features"] == ["assistant_reset"]
    events = [
        frame["params"]["event"] for frame in frames if frame.get("method") == "event"
    ]
    assert backend.calls == 2
    assert events.index("retry") < events.index("assistant_reset")
    assert events == [
        "agent_start",
        "turn_start",
        "assistant_delta",
        "retry",
        "assistant_reset",
        "assistant_delta",
        "assistant_message",
        "turn_end",
        "agent_end",
    ]


@pytest.mark.asyncio
async def test_serve_client_without_reset_optin_keeps_post_stream_retry_off(
    tmp_path: Path,
) -> None:
    backend, _hello, frames = await _provider_retry_frames(tmp_path, features=[])

    events = [frame["params"] for frame in frames if frame.get("method") == "event"]
    assert backend.calls == 1
    assert [
        event["delta"] for event in events if event["event"] == "assistant_delta"
    ] == ["discard me"]
    assert not any(event["event"] in {"retry", "assistant_reset"} for event in events)
    assert any(event["event"] == "error" for event in events)


@pytest.mark.asyncio
async def test_serve_emits_assistant_reset_before_retry_deltas() -> None:
    client = object.__new__(ServeControl)
    client.server = SimpleNamespace()
    client.runtime = SimpleNamespace(state=None)
    notifications: list[tuple[str, dict[str, object]]] = []

    async def notify(event: str, session_id: str | None, **fields: object) -> None:
        del session_id
        notifications.append((event, fields))

    def ignore_stale_approvals(_session_id: str | None) -> None:
        return None

    client._notify = notify
    client._end_stale_approvals = ignore_stale_approvals
    await client._event(
        StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="discard me"),
        session_id="session",
    )
    await client._event(
        StreamEvent(StreamEventType.RETRY, data={"text": "retry scheduled"}),
        session_id="session",
    )
    await client._event(
        StreamEvent(StreamEventType.ASSISTANT_RESET),
        session_id="session",
    )
    await client._event(
        StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="keep me"),
        session_id="session",
    )

    assert [event for event, _fields in notifications] == [
        "assistant_delta",
        "retry",
        "assistant_reset",
        "assistant_delta",
    ]


@pytest.mark.asyncio
async def test_serve_maps_tool_output_limit_recovery_and_error() -> None:
    client = object.__new__(ServeControl)
    client.server = SimpleNamespace()
    client.runtime = SimpleNamespace(state=None)
    notifications: list[tuple[str, dict[str, object]]] = []

    async def notify(event: str, session_id: str | None, **fields: object) -> None:
        del session_id
        notifications.append((event, fields))

    def ignore_stale_approvals(_session_id: str | None) -> None:
        return None

    client._notify = notify
    client._end_stale_approvals = ignore_stale_approvals
    await client._event(
        StreamEvent(
            StreamEventType.RETRY,
            data={
                "kind": "output_limit_recovery",
                "reason": "max_tokens",
                "text": "output token limit reached while writing a <write> call",
            },
        ),
        session_id="session",
        background=True,
    )
    await client._event(
        StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo(
                "max_tokens",
                "the model reached its output-token limit while thinking and did not produce a reply",
            ),
        ),
        session_id="session",
        background=True,
    )
    bounded_error = empty_turn_error("n" * 12_000, "i" * 12_000, "error")
    await client._event(
        StreamEvent(StreamEventType.ERROR, error=bounded_error),
        session_id="session",
        background=True,
    )

    assert notifications == [
        (
            "retry",
            {
                "data": {
                    "kind": "output_limit_recovery",
                    "reason": "max_tokens",
                    "text": "output token limit reached while writing a <write> call",
                }
            },
        ),
        (
            "error",
            {
                "error": {
                    "code": "max_tokens",
                    "message": "the model reached its output-token limit while thinking and did not produce a reply",
                },
                "data": {},
            },
        ),
        (
            "error",
            {
                "error": {"code": "empty_turn", "message": bounded_error.message},
                "data": {},
            },
        ),
    ]


@pytest.mark.asyncio
async def test_live_approval_without_exact_pending_request_is_not_approvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = ApprovalPolicy(store=ConversationStore(tmp_path))
    client = ServeControl(
        # a fake server whose one record never closes
        SimpleNamespace(controllers=SimpleNamespace(is_closing=lambda control: False)),
        SimpleNamespace(policy=policy, state=None),
        ForegroundEventPublisher(),
    )

    async def run_blocking(job: Callable[[], object]) -> object:
        return job()

    client._run_blocking = run_blocking
    notifications: list[tuple[str, dict[str, object]]] = []

    def admit(event: str, session_id: str | None, **fields: object) -> Admission:
        notifications.append((event, fields))
        return Admission("no_controller")

    # test-contract: seam observe approval admission through the single publication route
    monkeypatch.setattr(client, "_admit_controller", admit)
    call = ToolCall("missing", "write", {"path": "provider/path"})
    await client._event(
        StreamEvent(
            StreamEventType.TOOL_APPROVAL_START,
            tool_call=call,
            data={"agent_instance_id": "child"},
        ),
        session_id="session",
    )

    assert [event for event, _fields in notifications] == ["error"]
    assert notifications[0][1]["error"] == {
        "code": "approval_context_missing",
        "message": "approval request is unavailable; denying live approval",
    }


@pytest.mark.asyncio
async def test_bad_resume_preserves_current_session(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path), provider="codex"
    )
    reader, writer = await _ready(server)
    try:
        before = (await _request(reader, writer, 3, "status"))[-1]["result"]["session"][
            "session_id"
        ]
        error = (
            await _request(reader, writer, 4, "resume", {"session_id": "missing"})
        )[-1]
        assert error["error"]["code"] == -32602
        after = (await _request(reader, writer, 5, "status"))[-1]["result"]["session"][
            "session_id"
        ]
        assert after == before
        frames = await _request(reader, writer, 6, "send", {"text": "still here"})
        assert frames[-1]["result"]["accepted"] is True
        await _event(reader, "assistant_message")
        await _event(reader, "turn_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_switch_clears_delegated_mappings(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
    )
    reader, writer = await _ready(server)
    first_session = server.controllers.attached().runtime.session_id
    try:
        assert next(iter(server.connections.clients()), None) is not None
        approvals = server.controllers.attached().control._approvals
        first_wire = approvals.wire_id(("child-a", "same"))
        await _request(reader, writer, 3, "new_session", {"provider": "codex"})
        assert approvals.core_key(first_wire) == first_wire

        second_wire = approvals.wire_id(("child-b", "same"))
        await _request(reader, writer, 4, "resume", {"session_id": first_session})
        assert approvals.core_key(second_wire) == second_wire
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_swap_resets_usage_for_create_and_resume(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first")], usage={"input_tokens": 3}),
            ScriptedTurn([TextContent("second")], usage={"input_tokens": 5}),
        ]
    )
    server = ZetaServer(
        home=tmp_path,
        provider="codex",
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    first_session = server.controllers.attached().runtime.session_id
    try:
        await _request(reader, writer, 3, "send", {"text": "first"})
        await _event(reader, "usage")
        await _event(reader, "agent_end")
        assert (await _request(reader, writer, 4, "status"))[-1]["result"]["usage"]

        await _request(reader, writer, 5, "new_session", {"provider": "codex"})
        assert (await _request(reader, writer, 6, "status"))[-1]["result"][
            "usage"
        ] == {}

        await _request(reader, writer, 7, "send", {"text": "second"})
        await _event(reader, "usage")
        await _event(reader, "agent_end")
        assert (await _request(reader, writer, 8, "status"))[-1]["result"]["usage"]

        await _request(reader, writer, 9, "resume", {"session_id": first_session})
        assert (await _request(reader, writer, 10, "status"))[-1]["result"][
            "usage"
        ] == {}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_parameterless_new_session_uses_server_defaults_after_override(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, str | None]] = []

    def build_backend(
        provider: str, model: str | None, home: Path
    ) -> tuple[FakeBackend, str]:
        calls.append((provider, model))
        return FakeBackend([]), model or "offline"

    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        model="server-default",
        backend_factory=build_backend,
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(
            reader,
            writer,
            3,
            "new_session",
            {"provider": "codex", "model": "session-override"},
        )
        result = await _request(reader, writer, 4, "new_session")
        assert result[-1]["result"]["session"]["model"] == "server-default"
        assert calls[-1] == ("codex", "server-default")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["unix", "websocket"])
async def test_session_swap_rejects_pending_notification_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
) -> None:
    parent_call = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "wait", "description": "child", "background": True},
    )
    child_call = ToolCall("child-call", "read", {"path": str(tmp_path / "input")})
    # Hold the parent's second turn until the client has read the delegated
    # approval_request. On main the child's approval_request and the parent's
    # agent_end have no order (the child event is a free task), so without this
    # gate agent_end can be published first; ServeClient.event then drops it
    # while reading approval_request and the later event("agent_end") hangs. The
    # gate makes the test deterministic without asserting a non-contract order.
    parent_second_started = asyncio.Event()
    release_parent_second = asyncio.Event()
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[parent_call]),
            ScriptedTurn([TextContent("parent done")]),
        ],
        {"wait": [ScriptedTurn(tool_calls=[child_call])]},
        parent_prompt="start",
        parent_second_started=parent_second_started,
        release_parent_second=release_parent_second,
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        ws_port=0 if transport == "websocket" else None,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    await server.start()
    if transport == "unix":
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        client = ServeClient(reader=reader, writer=writer)
    else:
        assert server._websocket is not None
        websocket = await connect(
            f"ws://127.0.0.1:{server._websocket.port}/",
            subprotocols=["zeta.v1", f"zeta.bearer.{server._websocket.token}"],
        )
        client = ServeClient(websocket=websocket)
    agent_end_published = asyncio.Event()
    release_agent_end = asyncio.Event()
    notification_captured = asyncio.Event()
    release_notification = asyncio.Event()
    original_notify = server.controllers.attached().control._notify
    original_notification_turn = AgentLoop.run_notification_turn

    async def notify(event: str, *args: object, **kwargs: object) -> None:
        await original_notify(event, *args, **kwargs)
        if event == "agent_end":
            agent_end_published.set()
            await asyncio.wait_for(release_agent_end.wait(), TIMEOUT)

    async def gated_notification_turn(*args: object, **kwargs: object):
        notification_captured.set()
        await asyncio.wait_for(release_notification.wait(), TIMEOUT)
        async with aclosing(original_notification_turn(*args, **kwargs)) as events:
            async for event in events:
                yield event

    # test-contract: seam serve has no public agent-end publication gate
    monkeypatch.setattr(server.controllers.attached().control, "_notify", notify)
    monkeypatch.setattr(
        AgentLoop, "run_notification_turn", gated_notification_turn
    )  # test-contract: seam serve has no public notification-turn start gate
    notification_turn: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(
            client.request("hello", "hello", {"protocol_version": "1.1"}), TIMEOUT
        )
        await asyncio.wait_for(
            client.request("new", "new_session", {"provider": "codex"}), TIMEOUT
        )
        old_session_id = server.controllers.attached().runtime.session_id
        await asyncio.wait_for(
            client.request("send", "send", {"text": "start"}), TIMEOUT
        )
        approval = await asyncio.wait_for(client.event("approval_request"), TIMEOUT)
        assert approval["delegated"] is True
        await await_or_fail(
            parent_second_started.wait(), what="parent second turn started"
        )
        release_parent_second.set()
        await asyncio.wait_for(agent_end_published.wait(), timeout=TIMEOUT)

        rejected = await asyncio.wait_for(
            client.request("busy-swap", "new_session", {"provider": "codex"}),
            TIMEOUT,
        )
        assert rejected["error"]["code"] == -32004

        release_agent_end.set()
        await asyncio.wait_for(client.event("agent_end"), TIMEOUT)
        await asyncio.wait_for(
            client.request(
                "approve",
                "approve",
                {"request_id": approval["request_id"]},
            ),
            TIMEOUT,
        )
        await asyncio.wait_for(notification_captured.wait(), timeout=TIMEOUT)
        notification_turn = server.controllers.attached().control._turn_task
        assert notification_turn is not None
        release_notification.set()
        await asyncio.wait_for(asyncio.shield(notification_turn), timeout=TIMEOUT)

        swapped = await asyncio.wait_for(
            client.request("swap", "new_session", {"provider": "codex"}), TIMEOUT
        )
        new_session_id = swapped["result"]["session"]["session_id"]
        assert new_session_id != old_session_id

        resumed = await asyncio.wait_for(
            client.request("resume", "resume", {"session_id": old_session_id}),
            TIMEOUT,
        )
        assert resumed["result"]["session"]["session_id"] == old_session_id
        history = await asyncio.wait_for(
            client.request(
                "history", "session_history", {"session_id": old_session_id}
            ),
            TIMEOUT,
        )
        assert "result" in history, history
        assert any(
            message.get("role") == "assistant"
            and message.get("content") == [{"type": "text", "text": "parent done"}]
            for message in history["result"]["messages"]
        )
    finally:
        release_parent_second.set()
        release_agent_end.set()
        release_notification.set()
        if notification_turn is not None:
            if not notification_turn.done():
                notification_turn.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(notification_turn, TIMEOUT)
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_session_swap_reserves_child_completion_during_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = BackgroundChildAndForegroundToolBackend("unused")
    # A failed child is urgent at root, so its completion still wakes the parent.
    backend.child_fails = True
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        cwd=tmp_path,
        socket_path=_socket_path(tmp_path),
        cli_yolo=True,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server, protocol_version="1.1")
    old_session_id = server.controllers.attached().runtime.session_id
    setup_entered = asyncio.Event()
    release_setup = asyncio.Event()
    wake_attempted = asyncio.Event()
    notification_captured = asyncio.Event()
    release_notification = asyncio.Event()
    original_run_setup = server.controllers.attached().runtime._run_setup
    original_terminate_approvals = server.controllers.attached().control._terminate_pending_approvals
    original_schedule_wake = server.controllers.attached().control._schedule_background_wake
    original_notification_turn = AgentLoop.run_notification_turn
    setup_calls = 0
    termination_calls = 0
    watcher: asyncio.Task[None] | None = None
    wake_task: asyncio.Task[None] | None = None
    swap: asyncio.Task[list[dict[str, Any]]] | None = None

    async def gated_run_setup(*args: object, **kwargs: object):
        nonlocal setup_calls
        setup_calls += 1
        if setup_calls == 2:
            raise RuntimeError("forced setup failure")
        return await original_run_setup(*args, **kwargs)

    async def gated_terminate_approvals(*args: object, **kwargs: object) -> None:
        nonlocal termination_calls
        termination_calls += 1
        if termination_calls == 1:
            setup_entered.set()
            await asyncio.wait_for(release_setup.wait(), TIMEOUT)
        await original_terminate_approvals(*args, **kwargs)

    def observe_schedule_wake(session_id: str) -> None:
        nonlocal wake_task
        original_schedule_wake(session_id)
        if setup_entered.is_set():
            wake_task = server.controllers.attached().control._turn_task
            wake_attempted.set()

    async def gated_notification_turn(*args: object, **kwargs: object):
        notification_captured.set()
        await asyncio.wait_for(release_notification.wait(), TIMEOUT)
        async with aclosing(original_notification_turn(*args, **kwargs)) as events:
            async for event in events:
                yield event

    # test-contract: seam serve has no public session-setup gate
    monkeypatch.setattr(server.controllers.attached().runtime, "_run_setup", gated_run_setup)
    # test-contract: seam serve has no public pre-setup gate
    monkeypatch.setattr(
        server.controllers.attached().control, "_terminate_pending_approvals", gated_terminate_approvals
    )
    # test-contract: seam serve has no public background-wake observation
    monkeypatch.setattr(
        server.controllers.attached().control, "_schedule_background_wake", observe_schedule_wake
    )
    monkeypatch.setattr(
        AgentLoop, "run_notification_turn", gated_notification_turn
    )  # test-contract: seam serve has no public notification-turn start gate
    try:
        await _request(reader, writer, 3, "send", {"text": "start child"})
        await asyncio.wait_for(_event(reader, "agent_end"), TIMEOUT)
        await asyncio.wait_for(backend.child_started.wait(), TIMEOUT)

        swap = asyncio.create_task(
            _request(reader, writer, 4, "new_session", {"provider": "codex"})
        )
        await asyncio.wait_for(setup_entered.wait(), TIMEOUT)
        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        owner = loop._background_owner
        assert len(owner._watchers) == 1
        watcher = next(iter(owner._watchers.values()))
        loop.set_background_wake_callback(None)
        backend.release_child.set()
        # test-contract: seam serve has no public child-completion join
        await asyncio.wait_for(asyncio.shield(watcher), TIMEOUT)
        server.controllers.attached().control._schedule_background_wake(old_session_id)
        await asyncio.wait_for(wake_attempted.wait(), TIMEOUT)
        if wake_task is not None:
            await asyncio.wait_for(notification_captured.wait(), TIMEOUT)
        release_setup.set()
        swap_frames = await asyncio.wait_for(swap, TIMEOUT)
        new_session_id = swap_frames[-1]["result"]["session"]["session_id"]
        assert new_session_id != old_session_id
        release_notification.set()
        if wake_task is not None:
            result = await asyncio.wait_for(
                asyncio.gather(wake_task, return_exceptions=True), TIMEOUT
            )
            assert result == [None], result

        failed = await _request(reader, writer, 5, "new_session", {"provider": "codex"})
        assert failed[-1]["error"]["code"] == -32000
        retry = await _request(reader, writer, 6, "new_session", {"provider": "codex"})
        assert "result" in retry[-1], retry[-1]

        resumed = await _request(
            reader, writer, 7, "resume", {"session_id": old_session_id}
        )
        assert resumed[-1]["result"]["session"]["session_id"] == old_session_id
        await asyncio.wait_for(_event(reader, "turn_end"), TIMEOUT)
        history = await _request(
            reader,
            writer,
            8,
            "session_history",
            {"session_id": old_session_id},
        )
        assert any(
            message.get("role") == "assistant"
            and message.get("content")
            == [{"type": "text", "text": "notification handled"}]
            for message in history[-1]["result"]["messages"]
        )
    finally:
        backend.release_child.set()
        release_setup.set()
        release_notification.set()
        if wake_task is not None:
            if not wake_task.done():
                wake_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(wake_task, TIMEOUT)
        if swap is not None:
            if not swap.done():
                swap.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(swap, TIMEOUT)
        if watcher is not None:
            if not watcher.done():
                watcher.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(watcher, TIMEOUT)
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name,delegated", [("write", False), ("write", True), ("bash", True)])
async def test_approval_stream_carries_captured_execution_facts(
    tmp_path: Path,
    tool_name: str,
    delegated: bool,
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    if tool_name == "write":
        outside = tmp_path / "outside"
        outside.mkdir()
        (repository / "innocent-alias").symlink_to(outside, target_is_directory=True)
        child_call = ToolCall(
            "child-call",
            "write",
            {"path": "innocent-alias/file.txt", "content": "data"},
        )
        expected_field = "resolved_path"
        expected_value = str(outside / "file.txt")
    else:
        shell_cwd = repository / "custom-cwd"
        shell_cwd.mkdir()
        child_call = ToolCall(
            "child-call",
            "bash",
            {"command": "pwd", "cwd": str(shell_cwd)},
        )
        expected_field = "effective_cwd"
        expected_value = str(shell_cwd)

    parent_call = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "run child tool", "description": "child", "background": True},
    )
    backend = DelegatedApprovalBackend(
        parent_call,
        child_call,
        child_prompt="run child tool",
    ) if delegated else FakeBackend([ScriptedTurn(tool_calls=[child_call])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path / "home",
        cwd=repository,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        approval = await _event(reader, "approval_request")
        assert approval.get("delegated", False) is delegated
        assert approval["approval_display"][expected_field] == expected_value
        await _request(
            reader,
            writer,
            4,
            "deny",
            {"request_id": approval["request_id"]},
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_parent_mode_resolves_live_delegated_approvals_independently(
    tmp_path: Path,
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("child data", encoding="utf-8")
    child_call = ToolCall("same-provider-id", "read", {"path": str(target)})
    parent_calls = [
        ToolCall(
            "agent-one",
            "agent",
            {"prompt": "read one", "description": "child one", "background": True},
        ),
        ToolCall(
            "agent-two",
            "agent",
            {"prompt": "read two", "description": "child two", "background": True},
        ),
    ]
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=parent_calls),
            ScriptedTurn([TextContent("parent done")]),
        ],
        {
            prompt: [
                ScriptedTurn(tool_calls=[child_call]),
                ScriptedTurn([TextContent("child done")]),
            ]
            for prompt in ("read one", "read two")
        },
        parent_prompt="delegate",
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "delegate"})
        first = await _event(reader, "approval_request")
        second = await _event(reader, "approval_request")
        assert first["request_id"] != second["request_id"]
        assert first["tool_call"]["id"] == second["tool_call"]["id"]
        assert first["delegated"] is True
        assert second["delegated"] is True
        rejected = await _request(
            reader,
            writer,
            4,
            "approve",
            {"request_id": first["request_id"], "scope": "always_tool"},
        )
        assert rejected[-1]["error"]["code"] == -32602

        first_result = await _request(
            reader, writer, 7, "approve", {"request_id": first["request_id"]}
        )
        second_result = await _request(
            reader, writer, 5, "approve", {"request_id": second["request_id"]}
        )
        assert first_result[-1]["result"]["accepted"] is True
        assert second_result[-1]["result"]["accepted"] is True
        terminal_children: set[str] = set()

        def record_progress(frames: list[dict[str, Any]]) -> None:
            for event in frames:
                params = event.get("params", {})
                if params.get("event") != "tool_end":
                    continue
                tool_call = params.get("tool_call") or {}
                result = params.get("tool_result") or {}
                structured = result.get("structured_content") or {}
                if (
                    tool_call.get("id") in {"agent-one", "agent-two"}
                    and params.get("data", {}).get("notification_id")
                    and structured.get("status") != "running"
                ):
                    terminal_children.add(tool_call["id"])

        record_progress(first_result)
        record_progress(second_result)
        while len(terminal_children) < 2:
            record_progress([await _read(reader)])
        # Terminal child notifications can precede parent-turn finalization.
        # A root child success is board-only, so no wake turn follows it: wait
        # for the parent's own turn to go idle instead of a later agent_end.
        request_id = 6
        async with asyncio.timeout(TIMEOUT):
            while True:
                status = await _request(reader, writer, request_id, "status")
                if status[-1]["result"]["state"] == "idle":
                    break
                request_id += 1
                await asyncio.sleep(0)
        assert server.controllers.attached().runtime.policy is not None
        assert (await server.controllers.attached().runtime.policy.pending_requests()) == []
        assert terminal_children == {"agent-one", "agent-two"}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_and_tui_composition_have_matching_runtime_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "zeta-home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(
        'provider = "codex"\n'
        "token_budget = 12345\n"
        "stream_stall_seconds = 45\n"
        "stream_stall_retries = 4\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    tui_calls: list[tuple[object, ...]] = []
    serve_calls: list[tuple[object, ...]] = []
    from tests.support.server_backend import ServerFakeBackend
    from tests.support.tui_backend import FakeInteractiveBackend
    from zeta.cli.main import build_parser
    from zeta.server import runtime as server_runtime
    from zeta.tui import app as tui_app

    def tui_backend(
        provider: str,
        model: str | None,
        *,
        home: Path,
        stall_seconds: float | None = None,
        stall_retries: int | None = None,
        token_budget: int | None = None,
        account: AccountId | None = None,
        account_runtime: object | None = None,
    ) -> tuple[FakeInteractiveBackend, str]:
        tui_calls.append(
            (provider, model, home, stall_seconds, stall_retries, token_budget)
        )
        selected = model or "offline"
        return FakeInteractiveBackend(model=selected), selected

    def serve_backend(
        provider: str,
        model: str | None,
        home: Path,
        *,
        stall_seconds: float | None = None,
        stall_retries: int | None = None,
        require_credentials: bool = False,
        token_budget: int | None = None,
        account: AccountId | None = None,
        account_runtime: object | None = None,
    ) -> tuple[ServerFakeBackend, str]:
        assert not require_credentials
        serve_calls.append(
            (provider, model, home, stall_seconds, stall_retries, token_budget)
        )
        selected = model or "offline"
        return ServerFakeBackend(model=selected), selected

    monkeypatch.setattr(tui_app, "build_backend", tui_backend)
    monkeypatch.setattr(server_runtime, "default_backend", serve_backend)
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER")
    await asyncio.to_thread(named_account_credentials(home, "codex").save, OAuthTokens("test-access", "test-refresh", 4_000_000_000))
    await asyncio.to_thread(AccountStore(home).set_default, AccountId("codex", "default"))
    tui = await asyncio.to_thread(
        tui_app.create_app, build_parser().parse_args(["--provider", "codex"])
    )
    server = ZetaServer(home=home, socket_path=_socket_path(tmp_path), provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session")
        tui_loop = tui.loop
        serve_loop = server.controllers.attached().runtime.loop
        assert serve_loop is not None
        assert tui_calls == serve_calls
        assert (
            tui_loop.context_assembler.token_budget
            == serve_loop.context_assembler.token_budget
        )
        assert (
            tui_loop.context_assembler.retained_tail
            == serve_loop.context_assembler.retained_tail
        )
        assert (tui_loop._background_event_sink is not None) == (
            serve_loop._background_event_sink is not None
        )
    finally:
        await tui.loop.close()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_sigterm_cleans_socket_after_streaming_delta(tmp_path: Path) -> None:
    socket_path = _socket_path(tmp_path)
    script = """
import asyncio
import sys
from zeta.server import ZetaServer, run_server


class ReadyServer(ZetaServer):
    async def start(self) -> None:
        await super().start()
        print("ready", flush=True)


server = ReadyServer(
    home=sys.argv[1], socket_path=sys.argv[2], provider="codex"
)
asyncio.run(run_server(server))
"""
    from zeta.storage_format import advance

    advance(tmp_path, expected_epoch=0)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        str(tmp_path),
        str(socket_path),
        env=environment,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        ready = await readline_ready(process.stdout, what="serve script")
        assert ready == b"ready\n"
        reader, writer = await asyncio.open_unix_connection(str(socket_path))
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "hello"})
        assert (await _event(reader, "assistant_delta"))["delta"]
        process.send_signal(signal.SIGTERM)
        await asyncio.wait_for(process.wait(), TIMEOUT)
        assert process.returncode == 0
        writer.close()
        await writer.wait_closed()
    finally:
        if process.returncode is None:
            process.kill()
            await asyncio.wait_for(process.wait(), TIMEOUT)
    assert not socket_path.exists()


async def _ready_extensions(server):
    reader, writer = await _connect(server)
    hello = (
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.0", "client_version": "1.1"},
        )
    )[-1]["result"]
    assert hello["protocol_version"] == "1.1"
    assert "send_images" in hello["capabilities"]["requests"]
    session = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[
        -1
    ]["result"]["session"]
    return reader, writer, session["session_id"]


@pytest.mark.asyncio
async def test_extensions_negotiate_and_old_clients_remain_unchanged(tmp_path):
    from zeta.server.protocol import MethodDescriptor

    extension_requests = tuple(
        descriptor.wire
        for descriptor in MethodDescriptor
        if descriptor.since is not None
    )
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        hello = (
            await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        )[-1]["result"]
        assert hello["protocol_version"] == "1.0"
        assert not set(extension_requests) & set(hello["capabilities"]["requests"])
        for method in extension_requests:
            assert (await _request(reader, writer, method, method))[-1]["error"][
                "code"
            ] == -32601
        assert (
            "result"
            in (
                await _request(reader, writer, 3, "new_session", {"provider": "codex"})
            )[-1]
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_tree_fork_switch_and_history_persist(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)

    async def rpc(method, **params):
        return (
            await _request(
                reader, writer, method, method, {"session_id": sid, **params}
            )
        )[-1]

    async def context_tokens():
        text = (await rpc("slash_run", text="/status"))["result"]["text"]
        return re.search(r"^tokens_in_current_context: (.*)$", text, re.MULTILINE).group(1)

    def branch_estimate():
        estimate = server.controllers.attached().runtime.loop.store.current_request_estimate()
        return "unknown" if estimate is None else str(estimate)

    try:
        assert (await rpc("session_tree"))["result"] == {"branches": []}
        for text in ("first", "second"):
            await _request(reader, writer, text, "send", {"text": text})
            await _event(reader, "agent_end")
        history = (await rpc("session_history"))["result"]
        user = [row for row in history["messages"] if row["role"] == "user"]
        assert [row["content"][0]["text"] for row in user] == ["first", "second"]
        original = (await rpc("session_tree"))["result"]["branches"][0]["id"]
        assert (await rpc("fork_message", message_id="missing"))["error"][
            "code"
        ] == -32602
        branches = (await rpc("fork_message", message_id=user[0]["id"]))["result"][
            "branches"
        ]
        assert len(branches) == 2
        assert await context_tokens() == branch_estimate()
        assert all(branch["depth"] == 1 for branch in branches)
        assert sum(branch["current"] for branch in branches) == 1
        forked = (await rpc("session_history"))["result"]["messages"]
        assert len(forked) == 1 and forked[0]["id"] == user[0]["id"]
        assert (await rpc("switch_branch", head_id="missing"))["error"][
            "code"
        ] == -32602
        branches = (await rpc("switch_branch", head_id=original))["result"]["branches"]
        assert sum(branch["current"] for branch in branches) == 1
        assert await context_tokens() == branch_estimate()
        restored = (await rpc("session_history"))["result"]["messages"]
        assert restored == history["messages"]
        reopened = await asyncio.wait_for(_open_session(tmp_path, sid), 10)
        assert [m.to_dict() for m in branch_messages(reopened.store)] == [
            m.to_dict() for m in branch_messages(server.controllers.attached().runtime.loop.store)
        ]
        assert (await rpc("session_history", offset=-1))["error"]["code"] == -32602
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_inbox_reconcile_uses_receipt_index_not_entry_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.project_registry import ProjectRegistry

    home = tmp_path / "home"
    project_root = tmp_path / "project"
    project_root.mkdir()
    await asyncio.to_thread(
        ProjectRegistry(home / "projects").create_project,
        "activation",
        "activation test",
        project_root,
    )
    assert not hasattr(ConversationStore, "entries")
    server = ZetaServer(
        home=home,
        cwd=project_root,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    try:
        await server.controllers.attached().runtime.create_session()
        assert "inbox" in server.controllers.attached().runtime.loop.tool_registry.registered_names
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_serve_resume_renders_removed_automation_session_fixture(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="offline", cwd=tmp_path)
    )
    session_id = opened.metadata.session_id
    transcript_path = opened.store.path
    opened.store.close()
    fixture = Path(__file__).parent / "fixtures" / "automation-session-compat.jsonl"
    with transcript_path.open("ab") as transcript:
        transcript.write(fixture.read_bytes())

    server = ZetaServer(
        home=tmp_path,
        provider="codex",
        port=0,
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    await server.controllers.attached().runtime.resume_session(session_id)
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        history = (
            await _request(
                reader,
                writer,
                2,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        call = next(
            block["tool_call"]
            for message in history
            for block in message["content"]
            if block["type"] == "tool_use"
        )
        assert call["name"] == "automation"
        assert any(
            message["tool_result"]
            and message["tool_result"]["content"] == "No automations found."
            for message in history
        )
        assert any(
            block.get("text") == "Automation interrupted; not automatically replayed."
            for message in history
            for block in message["content"]
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_resume_renders_legacy_browser_tool_messages(
    tmp_path: Path,
) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="offline", cwd=tmp_path)
    )
    session_id = opened.metadata.session_id
    transcript_path = opened.store.path
    opened.store.close()
    fixture = Path(__file__).parent / "fixtures" / "legacy_browser_transcript.jsonl"
    with transcript_path.open("ab") as transcript:
        transcript.write(fixture.read_bytes())

    server = ZetaServer(
        home=tmp_path,
        provider="codex",
        port=0,
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    await server.controllers.attached().runtime.resume_session(session_id)
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        history = (
            await _request(
                reader,
                writer,
                2,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        browser_call = next(
            block["tool_call"]
            for message in history
            for block in message["content"]
            if block["type"] == "tool_use"
        )
        browser_result = next(
            message["tool_result"]
            for message in history
            if message["tool_result"] is not None
        )
        assert browser_call == {
            "id": "browser-call-1",
            "name": "browser",
            "arguments": {},
        }
        assert browser_result["tool_call_id"] == "browser-call-1"
        assert browser_result["content"] == "Example Domain"

        provider_context = await server.controllers.attached().runtime.loop.context_assembler.assemble()
        provider_browser_call = next(
            block.tool_call
            for message in provider_context
            for block in message.content
            if isinstance(block, ToolUseContent)
        )
        provider_browser_result = next(
            message.tool_result
            for message in provider_context
            if message.tool_result is not None
        )
        assert provider_browser_call.name == "browser"
        assert provider_browser_call.id == "browser-call-1"
        assert provider_browser_result.tool_call_id == "browser-call-1"
        assert provider_browser_result.content == "Example Domain"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_history_shows_zeta_notice_as_system_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.runtime.loop.empty_turn import build_nudge_message

    monkeypatch.setattr(history_module, "HISTORY_FIRST_PAGE_ENTRIES", 8)
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        store = server.controllers.attached().runtime.opened.store
        expected = []
        notice_ids: dict[str, str] = {}
        notices = {
            3: build_nudge_message(),
            4: harness_notice(
                "shell cwd",
                "/removed/worktree was removed; continuing in /survivor",
                event="shell_cwd_recovered",
            ),
        }
        for index in range(9):
            if index in notices:
                notice = notices[index]
                assert notice.role is MessageRole.SYSTEM
                event = notice.metadata["zeta_event"]
                notice_ids[event] = store.append_message(notice).id
                expected.append(notice_ids[event])
            expected.append(
                store.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent(f"visible-{index}")])
                ).id
            )

        first = (
            await _request(
                reader,
                writer,
                "history-1",
                "session_history",
                {"session_id": sid, "offset": 0},
            )
        )[-1]["result"]
        second = (
            await _request(
                reader,
                writer,
                "history-2",
                "session_history",
                {"session_id": sid, "offset": first["next_offset"]},
            )
        )[-1]["result"]

        rows = [*first["messages"], *second["messages"]]
        assert [row["id"] for row in rows] == expected
        assert first["next_offset"] == 8
        assert second["next_offset"] is None
        notice_rows = {
            event: next(row for row in rows if row["id"] == notice_id)
            for event, notice_id in notice_ids.items()
        }
        assert notice_rows["empty_turn_nudge"]["role"] == "system"
        assert notice_rows["empty_turn_nudge"]["content"][0]["text"].startswith(
            "[zeta] empty-turn recovery:"
        )
        assert notice_rows["shell_cwd_recovered"]["role"] == "system"
        assert notice_rows["shell_cwd_recovered"]["content"][0]["text"] == (
            "[zeta] shell cwd: /removed/worktree was removed; "
            "continuing in /survivor"
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "status_code", "expected_code"),
    [
        ("backend_error", None, "backend_error"),
        ("auth_error", None, "auth_error"),
        ("model_not_found", None, "model_access_error"),
        ("permission_denied", None, "model_access_error"),
        ("subscription_limit", 400, "subscription_limit"),
    ],
)
async def test_history_projects_bounded_failed_turn_state(
    tmp_path: Path, code: str, status_code: int | None, expected_code: str
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        server.controllers.attached().runtime.opened.store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [ThinkingContent("", "signed")],
                metadata={
                    FAILED_TURN_MARKER: True,
                    FAILED_TURN_ERROR: {
                        "code": code,
                        "message": "provider disconnected",
                        "status_code": status_code,
                        "provider_error": True,
                        "secret": "must not cross the protocol",
                    },
                    "fd_diagnostics": {"open_fd_count": 99},
                },
            )
        )
        result = (
            await _request(
                reader,
                writer,
                "history",
                "session_history",
                {"session_id": sid},
            )
        )[-1]["result"]
        failed = result["messages"][-1]
        assert failed["failed_turn"] == {
            "code": expected_code,
            "message": "provider disconnected",
            "provider_error": True,
        }
        assert "metadata" not in failed
        assert "secret" not in json.dumps(failed)
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_reconnect_streams_pending_notification_turn(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("notified")])])
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child-1",
        child_session_path="/tmp/child-1",
        description="child",
        status="completed",
        text="child done",
    )
    try:
        history = (
            await _request(
                reader,
                writer,
                3,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        notification = next(row for row in history if row.get("notification"))
        assert notification["content"][0]["text"] == "child done"

        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(0.05)
        reader, writer = await open_serve_tcp(server)
        frames = await _request(
            reader,
            writer,
            4,
            "hello",
            {"protocol_version": "1.0"},
        )
        frames += await _frames_until_event(reader, "turn_end")
        receipts = _named_events(frames, "sub_agent_receipt")
        assert receipts[0]["data"]["child_instance_id"] == "child-1"
        assert len(backend.calls) == 1
        events = [frame.get("params", {}).get("event") for frame in frames]
        # the receipt comes at acceptance: after the turn starts, before its answer
        assert (
            events.index("turn_start")
            < events.index("sub_agent_receipt")
            < events.index("message_start")
        ), events
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_notification_receipt_is_not_republished_after_canceled_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("first")]),
            ScriptedTurn([TextContent("retry")]),
        ]
    )
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    client = next(iter(server.connections.clients()), None)
    assert client is not None
    published = asyncio.Event()
    release_publication = asyncio.Event()
    original_write = client.codec.write

    async def gate_after_receipt_bytes(target: object, payload: bytes) -> bool:
        written = await original_write(target, payload)
        if b'"sub_agent_receipt"' in payload and not published.is_set():
            published.set()
            await asyncio.wait_for(release_publication.wait(), TIMEOUT)
        return written

    monkeypatch.setattr(client.codec, "write", gate_after_receipt_bytes)
    notification = seed_completion(server.controllers.attached().runtime.opened.store,
        "child-retry",
        child_session_path="/tmp/child-retry",
        description="child",
        status="completed",
        text="child retry done",
    )
    try:
        server.controllers.attached().control._schedule_background_wake(session_id)
        await asyncio.wait_for(published.wait(), TIMEOUT)
        first_turn = server.controllers.attached().control._turn_task
        assert first_turn is not None
        first_turn.cancel()
        release_publication.set()
        await asyncio.wait_for(asyncio.gather(first_turn, return_exceptions=True), 10)
        assert [
            entry.id for entry in server.controllers.attached().runtime.opened.store.agent_notifications()
        ] == [notification.id]

        server.controllers.attached().control._schedule_background_wake(session_id)
        frames = await _frames_until_event(reader, "turn_end")
        receipts = [
            frame["params"]
            for frame in frames
            if frame.get("params", {}).get("event") == "sub_agent_receipt"
        ]
        matching = [
            receipt
            for receipt in receipts
            if receipt.get("data", {}).get("notification_id") == notification.id
        ]
        assert len(matching) == 1
        assert len(backend.calls) == 2
        for messages, _tools in backend.calls:
            assert (
                sum(
                    message.metadata.get("zeta_event") == "agent_notifications"
                    and notification.id
                    in message.metadata.get("zeta.step_delivery", {}).get(
                        "notification_ids", []
                    )
                    for message in messages
                )
                == 1
            )
    finally:
        release_publication.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_history_handles_task_legacy_and_unknown_kinds(
    tmp_path: Path,
) -> None:
    # S7: session_history renders task_exited, legacy (no kind), and unknown
    # notification kinds, preserving each kind on the row.
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    task_cause = (
        "task task-1 (printf hi) killed by the task safety bound: "
        "running 3600 seconds, bound 3600 seconds"
    )
    store.append_task_notification(
        task_id="task-1",
        command="printf hi",
        exit_code=0,
        output_tail="hi",
        note=task_cause,
        background_metadata=("run_background", "task_kill"),
    )
    store._append_row(
        "notification",
        {
            "child_instance_id": "child-legacy",
            "child_session_path": "agents/1",
            "description": "background child",
            "status": "completed",
            "text": "legacy done",
        },
    )
    unknown = seed_child_idle(store,
        "future-child",
        child_session_path="agents/future",
        description="future notification",
        text="heads up",
    )
    assert unknown is not None
    loaded = next(
        store.entry(ref) for ref in store.resident_refs() if ref.id == unknown.id
    )
    loaded.data["kind"] = "monitor_alert"  # Simulate a future kind loaded from disk.
    try:
        history = (
            await _request(
                reader, writer, 3, "session_history", {"session_id": session_id}
            )
        )[-1]["result"]["messages"]
        rows = [row for row in history if row.get("notification")]
        by_kind = {
            row["notification"].get("kind", "agent_completion"): row for row in rows
        }
        assert set(by_kind) == {"task_exited", "agent_completion", "monitor_alert"}
        assert task_cause in by_kind["task_exited"]["content"][0]["text"]
        assert by_kind["agent_completion"]["content"][0]["text"] == "legacy done"
        assert by_kind["monitor_alert"]["content"][0]["text"] == "heads up"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_cause, wait_for_acknowledgement",
    [
        ("foreground child completion cleanup", False),
        ("tool registry closed", False),
        ("tool registry closed", True),
    ],
    ids=["child-cleanup", "registry-close", "acknowledged-before-lookup"],
)
async def test_close_kill_cause_reaches_live_serve_event(
    tmp_path: Path,
    task_cause: str,
    wait_for_acknowledgement: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Protocol 1.2 gives close-driven task exits an explicit event.
    backend = FakeBackend([ScriptedTurn([TextContent("notified")])])
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    writer.close()
    await asyncio.wait_for(writer.wait_closed(), TIMEOUT)
    reader, writer = await asyncio.wait_for(
        open_serve_tcp(server), TIMEOUT
    )
    try:
        hello_frames = await _request(
            reader, writer, 4, "hello", {"protocol_version": "1.2"}
        )
        store = server.controllers.attached().runtime.opened.store
        seed_completion(store,
            "child-1",
            child_session_path="/tmp/child-1",
            description="child",
            status="completed",
            text="child done",
        )
        registry = server.controllers.attached().runtime.loop.tool_registry.background_tasks
        task_id, _pid = await registry.start("sleep 30", tmp_path)
        admission_started = threading.Event()
        admission_held_past_old_deadline = threading.Event()
        release_admission = threading.Event()
        hold_observer: threading.Thread | None = None
        if task_cause == "tool registry closed":
            flow = await server.controllers.attached().runtime.loop._ensure_step_delivery()
            original_produce = flow.produce

            async def gated_produce(item):
                if getattr(item, "kind", None) == "task_exit":
                    admission_started.set()
                    assert await asyncio.wait_for(
                        asyncio.to_thread(release_admission.wait, 10), 10
                    ), "task-exit admission was not released"
                return await original_produce(item)

            monkeypatch.setattr(flow, "produce", gated_produce)

            def observe_old_deadline() -> None:
                if admission_started.wait(10) and not release_admission.wait(1.1):
                    admission_held_past_old_deadline.set()

            hold_observer = threading.Thread(target=observe_old_deadline)
            hold_observer.start()
        registry.begin_shutdown(task_cause)
        close_task = asyncio.create_task(registry.close())
        try:
            if hold_observer is not None:
                assert await asyncio.wait_for(
                    asyncio.to_thread(admission_held_past_old_deadline.wait, 10), 10
                )
                release_admission.set()
            close_result = await asyncio.wait_for(
                asyncio.gather(close_task, return_exceptions=True), 10
            )
            assert close_result == [(task_id,)]
        finally:
            release_admission.set()
            if not close_task.done():
                close_task.cancel()
            await asyncio.wait_for(
                asyncio.gather(close_task, return_exceptions=True), 10
            )
            if hold_observer is not None:
                await asyncio.wait_for(asyncio.to_thread(hold_observer.join, 10), 10)

        history_frames = await _request(
            reader,
            writer,
            6,
            "session_history",
            {"session_id": session_id},
        )
        history = history_frames[-1]["result"]["messages"]
        task_rows = [
            row
            for row in history
            if (row.get("notification") or {}).get("kind") == "task_exited"
        ]
        assert len(task_rows) == 1
        assert task_cause in task_rows[0]["content"][0]["text"]
        task_frames = history_frames
        if wait_for_acknowledgement:
            # Wait for the notification turn to acknowledge the row before lookup.
            task_frames += await _frames_until_event(reader, "turn_end")
        notification = next(
            (
                entry
                for entry in store.agent_notifications(pending_only=False)
                if entry.data.get("kind") == "task_exited"
            ),
            None,
        )
        assert notification is not None, (
            "durable task-exited notification was not found"
        )
        rendered = render_event(
            StreamEvent(
                StreamEventType.AGENT_NOTIFICATION,
                data={
                    "notification_id": notification.id,
                    **notification.data,
                    "tui_presented": store.is_agent_notification_presented_to_tui(
                        notification.id
                    ),
                },
            )
        )
        assert rendered is not None
        assert task_cause in rendered.plain

        if not any(
            frame.get("params", {}).get("event") == "turn_end" for frame in task_frames
        ):
            task_frames += await _frames_until_event(reader, "turn_end")
        events = [
            frame["params"]
            for frame in task_frames + hello_frames
            if frame.get("params", {}).get("event")
            in {"task_exit_notification", "sub_agent_receipt"}
        ]
        task_events = [e for e in events if e["event"] == "task_exit_notification"]
        receipt_events = [e for e in events if e["event"] == "sub_agent_receipt"]
        assert len(task_events) == 1
        assert task_events[0]["data"]["task_id"] == task_id
        assert task_events[0]["data"]["kind"] == "task_exited"
        assert task_events[0]["data"]["note"] == task_cause
        assert {e["data"].get("kind", "agent_completion") for e in receipt_events} == {
            "agent_completion"
        }
        assert len(backend.calls) == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block_count,text",
    [(0, ""), (20, "\x00" * 8000), (130, "x" * 8000)],
    ids=["large-tools", "json-escaping", "near-limit-message"],
)
async def test_history_pages_large_messages_with_bounded_tool_arguments(
    tmp_path, block_count, text
):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    # The default asyncio reader limit is only 64 KiB.
    reader._limit = MAX_FRAME_BYTES
    try:
        store = server.controllers.attached().runtime.opened.store
        entries = []
        for index in range(17):
            message = Message(
                MessageRole.ASSISTANT,
                [
                    *[TextContent(text) for _ in range(block_count)],
                    ToolUseContent(
                        ToolCall(str(index), "write", {"content": "x" * 135_000})
                    ),
                ],
            )
            if not block_count:
                assert FrameCodec().response_fits("message", message.to_dict())
            entries.append(store.append_message(message))
        offset = 0
        rows = []
        page_sizes = []
        # Control characters exercise the largest legal encoded request id.
        request_id = "\x00" * MAX_REQUEST_ID_BYTES
        while offset is not None:
            response = (
                await _request(
                    reader,
                    writer,
                    request_id,
                    "session_history",
                    {
                        "session_id": sid,
                        "offset": offset,
                    },
                )
            )[-1]
            assert "error" not in response
            page = response["result"]
            encoded = FrameCodec().response(request_id, page)
            assert len(encoded) <= MAX_FRAME_BYTES
            if block_count == 130:
                assert len(encoded) > MAX_FRAME_BYTES - 10_000
            assert page["messages"]
            page_sizes.append(len(page["messages"]))
            rows.extend(page["messages"])
            next_offset = page["next_offset"]
            assert next_offset is None or next_offset == offset + len(page["messages"])
            offset = next_offset
        assert [row["id"] for row in rows] == [entry.id for entry in entries]
        assert page_sizes == ([17] if not block_count else [1] * 17)
        for index, row in enumerate(rows):
            assert row["content"][:-1] == [{"type": "text", "text": text}] * block_count
            assert row["content"][-1] == {
                "type": "tool_use",
                "tool_call": {"id": str(index), "name": "write", "arguments": {}},
            }
        assert all(
            message.content[-1].tool_call.arguments == {"content": "x" * 135_000}
            for message in branch_messages(store)
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_history_advances_past_single_oversized_persisted_message(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        store = server.controllers.attached().runtime.opened.store
        oversized = store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("x" * 8000)] * 140),
                MessageOrigin.USER,
            )
        )
        following = store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("after")]), MessageOrigin.USER
            )
        )
        response = (
            await _request(
                reader, writer, "history", "session_history", {"session_id": sid}
            )
        )[-1]
        assert "error" not in response
        page = response["result"]
        assert page["next_offset"] is None
        assert [row["id"] for row in page["messages"]] == [oversized.id, following.id]
        assert "truncated" in page["messages"][0]["content"][0]["text"]
        assert page["messages"][1]["content"] == [{"type": "text", "text": "after"}]
        assert len(branch_messages(store)[0].content) == 140
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_settings_apply_to_active_session_and_resume(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)

    async def rpc(method, **params):
        return (
            await _request(
                reader, writer, method, method, {"session_id": sid, **params}
            )
        )[-1]

    try:
        catalog = (await rpc("model_catalog"))["result"]
        assert catalog["providers"]["gpt-5.6-luna"] == "codex"
        assert (await rpc("session_settings"))["result"] == {
            "model": "gpt-5.6-luna",
            "approval_mode": "ask",
            "plan_mode": False,
        }
        for model, mode in (("invalid", "ask"), ("gpt-5.6-luna", "invalid")):
            assert (await rpc("set_settings", model=model, approval_mode=mode))[
                "error"
            ]["code"] == -32602
        settings = {"model": "gpt-5.6-sol", "approval_mode": "deny"}
        assert (await rpc("set_settings", **settings))["result"] == settings
        assert (
            await _request(
                reader,
                writer,
                "plan-on",
                "slash_run",
                {"session_id": sid, "text": "/plan on"},
            )
        )[-1]["result"]["kind"] == "output"
        assert (await rpc("session_settings"))["result"]["plan_mode"] is True
        await _request(reader, writer, "new-plan", "new_session", {"provider": "codex"})
        await _request(reader, writer, "resume-plan", "resume", {"session_id": sid})
        assert (await rpc("session_settings"))["result"]["plan_mode"] is True
        assert (
            await _request(
                reader,
                writer,
                "implement",
                "slash_run",
                {"session_id": sid, "text": "/implement"},
            )
        )[-1]["result"]["kind"] == "model_input"
        await _request(
            reader, writer, "new-implement", "new_session", {"provider": "codex"}
        )
        await _request(
            reader, writer, "resume-implement", "resume", {"session_id": sid}
        )
        assert (await rpc("session_settings"))["result"]["plan_mode"] is False
        assert server.controllers.attached().runtime.metadata.model_fallback == (
            "codex",
            "gpt-5.6-luna",
            1_050_000,
        )
        assert server.controllers.attached().runtime.loop.backend.model == "gpt-5.6-sol"
        assert server.controllers.attached().runtime.policy.default.value == "deny"
        await _request(reader, writer, "new", "new_session", {"provider": "codex"})
        assert (await rpc("set_settings", **settings))["error"]["code"] == -32003
        assert server.controllers.attached().runtime.policy.default.value == "ask"
        await _request(reader, writer, "resume", "resume", {"session_id": sid})
        assert (await rpc("session_settings"))["result"] == {
            **settings,
            "plan_mode": False,
        }
        assert not (tmp_path / "settings.json").exists()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_new_session_resume_and_status_report_effective_yolo_mode(tmp_path):
    # ZETA-131 round 3: with settings.toml yolo=true, composition wires
    # the live policy default to `allow`, but the stored session metadata
    # keeps `approval_mode = None` until an explicit `set_settings`
    # writes it. The wire responses for `new_session`, `resume`, and
    # `status` must project the RUNNING policy default so the frontend client header
    # indicator can paint the auto-approve state — a raw `to_dict()`
    # emits `approval_mode: null`, which the frontend client treats as "no update"
    # and the indicator stays hidden.
    (tmp_path / "settings.toml").write_text("yolo = true\n", encoding="utf-8")
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        first = (
            await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        )[-1]["result"]["session"]
        sid_a = first["session_id"]
        assert first["approval_mode"] == "allow"
        # A first `status` right after new_session — the production order.
        status_a = (await _request(reader, writer, 3, "status"))[-1]["result"]
        assert status_a["session"]["session_id"] == sid_a
        assert status_a["session"]["approval_mode"] == "allow"
        # Switch: a second `new_session` returns a distinct id, same mode.
        second = (
            await _request(reader, writer, 4, "new_session", {"provider": "codex"})
        )[-1]["result"]["session"]
        sid_b = second["session_id"]
        assert sid_b != sid_a
        assert second["approval_mode"] == "allow"
        # Resume the ORIGINAL session — its stored metadata still has
        # `approval_mode: null` on disk (we never called `set_settings`).
        # The resume response must surface the effective policy anyway.
        stored = await asyncio.to_thread(
            SessionManager(tmp_path).read_metadata, sid_a
        )
        assert stored.approval_mode is None
        resumed = (await _request(reader, writer, 5, "resume", {"session_id": sid_a}))[
            -1
        ]["result"]["session"]
        assert resumed["session_id"] == sid_a
        assert resumed["approval_mode"] == "allow"
        # A trailing `status` (the periodic poll after switch/reconnect)
        # also carries the effective mode.
        status_final = (await _request(reader, writer, 6, "status"))[-1]["result"]
        assert status_final["session"]["session_id"] == sid_a
        assert status_final["session"]["approval_mode"] == "allow"
        # And the disk metadata is UNCHANGED — the projection is a
        # read-side transform, not a write-through.
        persisted = await asyncio.to_thread(
            SessionManager(tmp_path).read_metadata, sid_a
        )
        assert persisted.approval_mode is None
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_images_persist_forward_and_reject_invalid_input(tmp_path):
    import base64

    from zeta.protocol.types import ImageContent
    from zeta.server.handlers.send_images import MAX_IMAGE_BYTES

    backend = FakeBackend([ScriptedTurn(content=[TextContent("seen")])])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        port=0,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, sid = await _ready_extensions(server)
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
    )
    image = {
        "name": "test.png",
        "mime_type": "image/png",
        "data": base64.b64encode(png).decode(),
    }

    async def send(images, session_id=sid):
        return (
            await _request(
                reader,
                writer,
                "images",
                "send_images",
                {"session_id": session_id, "text": "inspect", "images": images},
            )
        )[-1]

    try:
        assert (await send([image], "missing"))["error"]["code"] == -32003
        for invalid in (
            {**image, "name": "../escape.png"},
            {**image, "data": "!"},
            {**image, "mime_type": "text/plain"},
            {**image, "data": base64.b64encode(b"x").decode()},
            {**image, "data": base64.b64encode(png + b"x" * MAX_IMAGE_BYTES).decode()},
        ):
            assert (await send([invalid]))["error"]["code"] == -32602
        assert not (server.controllers.attached().runtime.opened.store.session_dir / "attachments").exists()
        assert (await send([image]))["result"]["accepted"]
        await _event(reader, "agent_end")
        message = branch_messages(server.controllers.attached().runtime.loop.store)[0]
        attachment = next(
            block for block in message.content if isinstance(block, ImageContent)
        )
        assert attachment.size == len(png)
        assert Path(attachment.path).read_bytes() == png
        assert Path(attachment.path).is_relative_to(
            server.controllers.attached().runtime.opened.store.session_dir
        )
        assert attachment in backend.calls[0][0][-1].content
        history = (
            await _request(
                reader, writer, "history", "session_history", {"session_id": sid}
            )
        )[-1]["result"]["messages"]
        assert history[0]["content"][1] == {
            "type": "attachment",
            "name": "test.png",
            "size": len(png),
        }
        assert "data" not in history[0]["content"][1]
        assert branch_messages((await asyncio.wait_for(_open_session(tmp_path, sid), 10)).store)[0] == message
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_model", "start_budget", "target_model", "target_budget"),
    [
        ("gpt-5.6-luna", 1_000_000, "gpt-5.6-sol", 8_192),
        ("gpt-5.6-sol", 8_192, "gpt-5.6-luna", 1_000_000),
    ],
)
async def test_serve_model_transition_recomputes_every_budget_and_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_model: str,
    start_budget: int,
    target_model: str,
    target_budget: int,
) -> None:
    from zeta.core.slash import MODEL_CONTEXT_WINDOWS

    monkeypatch.setitem(
        MODEL_CONTEXT_WINDOWS,
        "codex",
        {"gpt-5.6-luna": 1_000_000, "gpt-5.6-sol": 8_192},
    )
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        model=start_model,
    )
    reader, writer, sid = await _ready_extensions(server)
    try:
        runtime = server.controllers.attached().runtime
        response = (
            await _request(
                reader,
                writer,
                "settings",
                "set_settings",
                {
                    "session_id": sid,
                    "model": target_model,
                    "approval_mode": "deny",
                },
            )
        )[-1]
        assert "result" in response, response
        assert response["result"]["model"] == target_model
        assembler = runtime.loop.context_assembler
        assert assembler.token_budget == target_budget
        assert assembler.trigger_token_budget == int(target_budget * 0.9)
        assert assembler.delivery_notification_budget == (
            512 if target_budget == 8_192 else 8_192
        )
        seed_completion_once(runtime.loop.store,
            "pending-child",
            child_session_path="/tmp/child",
            description="pending",
            status="completed",
            text="done",
        )
        flow = await runtime.loop._ensure_step_delivery()
        prepared = await flow.prepare_request("after_tools", [])
        assert prepared.notification_ids
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("failure", [None, "backend", "metadata"])
async def test_settings_retune_budget_atomically(
    tmp_path, monkeypatch, pinned, failure
):
    from zeta.core.slash import MODEL_CONTEXT_WINDOWS

    monkeypatch.setitem(
        MODEL_CONTEXT_WINDOWS,
        "codex",
        {"gpt-5.6-luna": 1_050_000, "gpt-5.6-sol": 400_000},
    )
    if pinned:
        (tmp_path / "settings.toml").write_text("token_budget = 123456\n")
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    runtime = server.controllers.attached().runtime
    metadata_before = runtime.metadata.to_dict()
    old_budget = 123456 if pinned else 1_050_000
    assert runtime.loop.context_assembler.token_budget == old_budget
    try:
        with monkeypatch.context() as patch:
            if failure == "backend":
                original = runtime.loop.prepare_backend_state

                def fail_model(backend):
                    state = original(backend)
                    if backend.model == "gpt-5.6-sol":
                        raise OSError("target backend failed")
                    return state

                patch.setattr(runtime.loop, "prepare_backend_state", fail_model)
            elif failure == "metadata":
                import zeta.core.session as session_module

                original = session_module.os.replace

                def fail_metadata(source, destination, **kwargs):
                    if Path(destination).name == "meta.json":
                        raise OSError("metadata persistence failed")
                    return original(source, destination, **kwargs)

                patch.setattr(session_module.os, "replace", fail_metadata)
            response = (
                await _request(
                    reader,
                    writer,
                    "settings",
                    "set_settings",
                    {
                        "session_id": sid,
                        "model": "gpt-5.6-sol",
                        "approval_mode": "deny",
                    },
                )
            )[-1]
        if failure:
            assert response["error"]["code"] == -32000
            assert runtime.metadata.to_dict() == metadata_before
            assert runtime.loop.backend.model == "gpt-5.6-luna"
            assert runtime.loop.context_assembler.token_budget == old_budget
            assert runtime.policy.default.value == "ask"
            assert (
                (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).metadata.to_dict() == metadata_before
            )
        else:
            assert response["result"] == {
                "model": "gpt-5.6-sol",
                "approval_mode": "deny",
            }
            expected_budget = 123456 if pinned else 400_000
            assert runtime.loop.context_assembler.token_budget == expected_budget
            assert runtime.metadata.compaction_budget == expected_budget
            assert runtime.metadata.budget_pinned == pinned
            assert (
                (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).metadata.compaction_budget
                == expected_budget
            )
            await _request(reader, writer, "resume", "resume", {"session_id": sid})
            assert runtime.loop.context_assembler.token_budget == expected_budget
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_server_new_session_defaults_to_evict(tmp_path: Path) -> None:
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path, provider="codex")
    try:
        metadata = await runtime.create_session()

        assert not hasattr(metadata, "compaction")
        assert runtime.loop is not None
        assert "recall_history" in runtime.loop.tool_registry.registered_names
        assert "project_update" not in runtime.loop.tool_registry.registered_names
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_image_names_match_verified_types(tmp_path):
    import base64
    import io

    from PIL import Image

    from zeta.server.handlers.send_images import (
        DIRECTION_CONTROLS,
        prepare_image_delivery,
    )
    from zeta.server.protocol import ProtocolError
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path, provider="codex")
    await runtime.create_session()

    def image_bytes(format_name):
        output = io.BytesIO()
        Image.new("RGB", (1, 1), "white").save(output, format=format_name)
        return output.getvalue()

    png = image_bytes("PNG")
    item = {
        "name": "safe.png",
        "mime_type": "image/png",
        "data": base64.b64encode(png).decode(),
    }
    invalid_names = [
        "../bad.png",
        "..\\bad.png",
        "bad/path.png",
        "bad\\path.png",
        "bad.jpg",
        "bad",
        "bad.png.exe",
        "bad\x7f.png",
    ]
    invalid_names += [f"bad{control}.png" for control in DIRECTION_CONTROLS]
    try:
        for name in invalid_names:
            with pytest.raises(ProtocolError):
                prepare_image_delivery(runtime, {"images": [{**item, "name": name}]})
        attachments = runtime.opened.store.session_dir / "attachments"
        assert not attachments.exists()
        for mime, raw, names in [
            ("image/png", png, ["safe.PNG", "写真.png"]),
            ("image/jpeg", image_bytes("JPEG"), ["safe.jpg", "safe.JPEG"]),
            ("image/gif", image_bytes("GIF"), ["safe.gif"]),
            ("image/webp", image_bytes("WEBP"), ["safe.webp"]),
        ]:
            for name in names:
                message = await asyncio.to_thread(
                    prepare_image_delivery,
                    runtime,
                    {
                        "images": [
                            {
                                "name": name,
                                "mime_type": mime,
                                "data": base64.b64encode(raw).decode(),
                            }
                        ]
                    },
                )
                assert Path(message.message.content[1].path).name == name
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["write", "flush", "replace"])
@pytest.mark.parametrize("fail_at", [1, 2])
@pytest.mark.parametrize("existing", [False, True])
async def test_attachment_failure_removes_entire_batch(
    tmp_path, monkeypatch, failure, fail_at, existing
):
    import base64
    import io
    from contextlib import contextmanager

    from PIL import Image

    from zeta.server.handlers import send_images
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path, provider="codex")
    await runtime.create_session()
    output = io.BytesIO()
    Image.new("RGB", (1, 1), "white").save(output, format="PNG")
    png = output.getvalue()
    item = {
        "name": "same.png",
        "mime_type": "image/png",
        "data": base64.b64encode(png).decode(),
    }
    attachments = runtime.opened.store.session_dir / "attachments"
    if existing:
        await asyncio.to_thread(
            send_images.prepare_image_delivery, runtime, {"images": [item]}
        )
    before = set(attachments.rglob("*"))
    original_open = os.fdopen
    original_replace = send_images.os.replace
    writes = 0
    replacements = 0

    @contextmanager
    def failing_open(fd, *args, **kwargs):
        nonlocal writes
        with original_open(fd, *args, **kwargs) as handle:
            if args == ("wb",):
                writes += 1
                if writes == fail_at:
                    from unittest.mock import Mock

                    wrapper = Mock(wraps=handle)
                    if failure == "write":

                        def fail_write(raw):
                            handle.write(raw[:4])
                            handle.flush()
                            raise OSError("mid-write failure")

                        wrapper.write.side_effect = fail_write
                        yield wrapper
                        return
                    if failure == "flush":
                        wrapper.flush.side_effect = OSError("flush failure")
                        yield wrapper
                        return
            yield handle

    def failing_replace(source, destination, **kwargs):
        nonlocal replacements
        from zeta.core.session_files import read_session_file

        assert read_session_file(kwargs["src_dir_fd"], source) == png
        assert destination not in os.listdir(kwargs["dst_dir_fd"])
        replacements += 1
        if failure == "replace" and replacements == fail_at:
            raise OSError("replace failure")
        return original_replace(source, destination, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "fdopen", failing_open)
            patch.setattr(send_images.os, "replace", failing_replace)
            with pytest.raises(OSError):
                await asyncio.to_thread(
                    send_images.prepare_image_delivery,
                    runtime,
                    {"images": [item, item]},
                )
        assert attachments.exists() == existing
        assert set(attachments.rglob("*")) == before
        assert all(path.read_bytes() == png for path in before if path.is_file())
        assert branch_messages(runtime.opened.store) == []
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["claude", "codex"])
async def test_real_catalog_is_complete_for_real_launch(tmp_path, provider):
    from zeta.models.catalog import PROVIDER_MODELS, known_model_names

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider=provider,
        backend_factory=lambda p, m, h: (FakeBackend([]), m or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        sid = server.controllers.attached().runtime.session_id
        result = (
            await _request(reader, writer, 3, "model_catalog", {"session_id": sid})
        )[-1]["result"]
        assert result["models"] == known_model_names()
        assert result["providers"] == {
            m: p for p, models in PROVIDER_MODELS.items() for m in models
        }
        assert not {"offline", "faster"} & set(result["models"])
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("failure", [None, "backend", "metadata"])
async def test_cross_provider_settings_preserve_session_and_budget(
    tmp_path, monkeypatch, pinned, failure
):
    from zeta.core.slash import budget_for_model

    if pinned:
        (tmp_path / "settings.toml").write_text("token_budget = 123456\n")
    builds = []

    def build(provider, model, home):
        builds.append((provider, model, home))
        if provider == "codex" and failure == "backend":
            raise RuntimeError("target backend failed")
        return FakeBackend([ScriptedTurn([TextContent(provider)])]), model

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="claude",
        model="claude-sonnet-4-6",
        backend_factory=build,
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        sid = runtime.session_id
        state, loop, opened = runtime.state, runtime.loop, runtime.opened
        backend = loop.backend
        metadata_before = runtime.metadata.to_dict()
        budget_before = loop.context_assembler.token_budget
        opened.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("keep history")]),
                MessageOrigin.USER,
            )
        )
        history = branch_messages(opened.store)
        runtime.usage["input_tokens"] = 123
        with monkeypatch.context() as patch:
            if failure == "metadata":

                def fail_metadata(*args, **kwargs):
                    raise OSError("metadata persistence failed")

                patch.setattr(runtime.manager, "_write_unlocked", fail_metadata)
            response = (
                await _request(
                    reader,
                    writer,
                    3,
                    "set_settings",
                    {
                        "session_id": sid,
                        "model": "gpt-5.4",
                        "approval_mode": "deny",
                    },
                )
            )[-1]
        assert builds[-1] == ("codex", "gpt-5.4", tmp_path)
        assert (
            runtime.state is state and runtime.loop is loop and runtime.opened is opened
        )
        assert branch_messages(opened.store) == history
        assert runtime.usage == {"input_tokens": 123}
        if failure:
            assert response["error"]["code"] == -32000
            assert runtime.metadata.to_dict() == metadata_before
            assert (
                (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).metadata.to_dict() == metadata_before
            )
            assert loop.backend is backend
            assert loop.context_assembler.backend is backend
            assert loop.context_assembler.token_budget == budget_before
            assert runtime.policy.default.value == "ask"
        else:
            assert response["result"] == {"model": "gpt-5.4", "approval_mode": "deny"}
            assert loop.backend is not backend
            assert loop.context_assembler.backend is loop.backend
            expected = 123456 if pinned else budget_for_model("codex", "gpt-5.4")
            assert loop.context_assembler.token_budget == expected
            assert runtime.metadata.compaction_budget == expected
            assert runtime.metadata.budget_pinned == pinned
            assert runtime.metadata.provider == "codex"
            assert runtime.metadata.override_audit[-1]["provider"] == {
                "from": "claude",
                "to": "codex",
            }
            await _request(reader, writer, 4, "send", {"text": "use new backend"})
            await _event(reader, "agent_end")
            assert branch_messages(runtime.opened.store)[-1].content == [TextContent("codex")]
            await _request(reader, writer, 5, "resume", {"session_id": sid})
            assert runtime.provider == "codex" and runtime.model == "gpt-5.4"
            assert runtime.loop.context_assembler.token_budget == expected
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cross_provider_settings_reject_mid_turn_then_apply_when_idle(tmp_path):
    from tests.support.server_backend import ServerFakeBackend

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="claude",
        model="claude-sonnet-4-6",
        backend_factory=lambda p, m, h: (ServerFakeBackend(delay=0.2, model=m), m),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        params = {
            "session_id": server.controllers.attached().runtime.session_id,
            "model": "gpt-5.4",
            "approval_mode": "ask",
        }
        backend = server.controllers.attached().runtime.loop.backend
        await _request(reader, writer, 3, "send", {"text": "hello"})
        response = (await _request(reader, writer, 4, "set_settings", params))[-1]
        assert response["error"]["code"] == -32004
        assert server.controllers.attached().runtime.loop.backend is backend
        await _request(reader, writer, 5, "abort")
        assert (
            "result" in (await _request(reader, writer, 6, "set_settings", params))[-1]
        )
        assert server.controllers.attached().runtime.provider == "codex"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["claude", "codex"])
async def test_cross_provider_missing_credentials_returns_rpc_error(
    tmp_path, monkeypatch, target
):
    from zeta.accounts import AccountCredentials
    from zeta.codex import CodexCredentialDriver
    from zeta.oauth import OAuthTokens
    from zeta.providers.anthropic import AnthropicCredentialDriver
    from zeta.providers.factory import credential_store

    monkeypatch.delenv("ZETA_ALLOW_API_KEY", raising=False)
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER")
    monkeypatch.setattr(AnthropicCredentialDriver, "bootstrap", lambda self: None)
    monkeypatch.setattr(CodexCredentialDriver, "bootstrap", lambda self: None)
    source, source_model, model = (
        ("claude", "claude-sonnet-4-6", "gpt-5.4")
        if target == "codex"
        else ("codex", "gpt-5.4", "claude-sonnet-4-6")
    )
    server = ZetaServer(home=tmp_path, port=0, provider=source, model=source_model)
    source_account = "anthropic" if source == "claude" else "codex"
    await asyncio.to_thread(
        named_account_credentials(tmp_path, source_account).save,
        OAuthTokens("test-access", "test-refresh", 4_000_000_000),
    )
    await asyncio.to_thread(AccountStore(tmp_path).set_default, AccountId(source_account, "default"))
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        before = runtime.metadata.to_dict()
        backend = runtime.loop.backend
        response = (
            await _request(
                reader,
                writer,
                3,
                "set_settings",
                {
                    "session_id": runtime.session_id,
                    "model": model,
                    "approval_mode": "deny",
                },
            )
        )[-1]
        assert response["error"]["code"] == -32000
        assert "login" in response["error"]["message"]
        assert runtime.metadata.to_dict() == before
        assert runtime.loop.backend is backend
        assert "result" in (await _request(reader, writer, 4, "status"))[-1]
        credential = await asyncio.to_thread(credential_store, target, home=tmp_path)
        assert credential is not None
        await asyncio.to_thread(
            credential.save, OAuthTokens("test-access", "test-refresh", 4_000_000_000)
        )
        response = (
            await _request(
                reader,
                writer,
                5,
                "set_settings",
                {
                    "session_id": runtime.session_id,
                    "model": model,
                    "approval_mode": "deny",
                },
            )
        )[-1]
        assert response["result"] == {"model": model, "approval_mode": "deny"}
        assert runtime.provider == target
        assert runtime.loop.backend is not backend
        assert isinstance(runtime.loop.backend.token_store, AccountCredentials)
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("server_provider", ["claude", "codex"])
async def test_removed_provider_resume_is_rejected_without_session_mutation(
    tmp_path: Path, server_provider: str
) -> None:
    opened = await asyncio.to_thread(
        SessionManager(tmp_path).create,
        provider="fake",
        model="offline",
        cwd=tmp_path,
    )
    with opened.store.path.open("ab") as stream:
        stream.write(b'{"type":')
    before_files = {
        path: path.read_bytes()
        for path in opened.store.session_dir.rglob("*")
        if path.is_file()
    }
    builds: list[str] = []

    def build(provider: str, model: str | None, _home: Path):
        builds.append(provider)
        return FakeBackend([ScriptedTurn([TextContent("still here")])]), (
            model or "gpt-5.6-luna"
        )

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider=server_provider,
        backend_factory=build,
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        for request_id in (2, 4):
            state = server.controllers.attached().runtime.state
            before_builds = list(builds)
            response = (
                await _request(
                    reader,
                    writer,
                    request_id,
                    "resume",
                    {"session_id": opened.metadata.session_id},
                )
            )[-1]
            assert response["error"] == {
                "code": -32602,
                "message": REMOVED_PROVIDER_ERROR,
            }
            assert server.controllers.attached().runtime.state is state
            assert builds == before_builds
            assert {path: path.read_bytes() for path in before_files} == before_files
            if state is None:
                await _request(reader, writer, 3, "new_session")
        assert (await _request(reader, writer, 5, "send", {"text": "still here"}))[-1][
            "result"
        ]["accepted"]
        await _event(reader, "turn_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("server_provider", ["claude", "codex"])
async def test_session_listing_includes_real_and_removed_provider_sessions(
    tmp_path: Path, server_provider: str
) -> None:
    manager = SessionManager(tmp_path)
    sessions = {}
    for provider, model in (
        ("fake", "offline"),
        ("claude", "claude-sonnet-4-6"),
        ("codex", "gpt-5.4"),
    ):
        opened = await asyncio.to_thread(
            manager.create, provider=provider, model=model, cwd=tmp_path
        )
        sessions[provider] = opened.metadata.session_id
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider=server_provider,
        backend_factory=lambda _provider, model, _home: (
            FakeBackend([]),
            model or "gpt-5.6-luna",
        ),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        response = (await _request(reader, writer, 2, "list_sessions"))[-1]["result"]
        assert {row["session_id"] for row in response["sessions"]} == set(
            sessions.values()
        )
        rejected = (
            await _request(
                reader,
                writer,
                3,
                "resume",
                {"session_id": sessions["fake"]},
            )
        )[-1]
        assert rejected["error"]["message"] == REMOVED_PROVIDER_ERROR
        for request_id, provider in enumerate(("claude", "codex"), start=4):
            resumed = (
                await _request(
                    reader,
                    writer,
                    request_id,
                    "resume",
                    {"session_id": sessions[provider]},
                )
            )[-1]
            assert resumed["result"]["session"]["session_id"] == sessions[provider]
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize(
    ("settings_text", "expected_provider"),
    [
        ('model = "gpt-5.6-luna"\n', "codex"),
        ('provider = "claude"\n', "claude"),
    ],
)
def test_plain_serve_resolves_provider_from_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings_text: str,
    expected_provider: str,
) -> None:
    from zeta import server as server_module
    from zeta.cli.main import main as cli_main
    from zeta.models.catalog import PROVIDER_MODELS, known_model_names

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(settings_text)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    legacy = (
        SessionManager(home)
        .create(provider="fake", model="offline", cwd=tmp_path)
        .metadata.session_id
    )

    async def check_server(server: ZetaServer) -> None:
        server.socket_path = _socket_path(tmp_path)
        server.controllers.attached().runtime.backend_factory = lambda _provider, model, _home: (
            FakeBackend([]),
            model or "claude-sonnet-4-6",
        )
        reader, writer = await _connect(server)
        try:
            await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
            created = (await _request(reader, writer, 2, "new_session"))[-1]["result"][
                "session"
            ]
            assert created["provider"] == expected_provider
            sid = created["session_id"]
            catalog = (
                await _request(reader, writer, 3, "model_catalog", {"session_id": sid})
            )[-1]["result"]
            assert catalog == {
                "models": known_model_names(),
                "providers": {
                    model: provider
                    for provider, models in PROVIDER_MODELS.items()
                    for model in models
                },
            }
            listed = (await _request(reader, writer, 4, "list_sessions"))[-1]["result"]
            assert {row["session_id"] for row in listed["sessions"]} == {sid, legacy}
            rejected = (
                await _request(reader, writer, 5, "resume", {"session_id": legacy})
            )[-1]
            assert rejected["error"]["message"] == REMOVED_PROVIDER_ERROR
            assert server.controllers.attached().runtime.session_id == sid
        finally:
            await close_serve(server, writer)

    monkeypatch.setattr(server_module, "run_server", check_server)
    assert cli_main(["serve"]) == 0


@pytest.mark.asyncio
async def test_session_list_includes_single_line_first_message_preview(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _ready(server)
    try:
        await _request(reader, writer, 3, "send", {"text": "first\nmessage\tpreview"})
        await _event(reader, "turn_end")
        await _request(reader, writer, 4, "send", {"text": "later message"})
        await _event(reader, "turn_end")
        result = (await _request(reader, writer, 5, "list_sessions"))[-1]["result"]
        assert result["sessions"][0]["first_message_preview"] == "first message preview"
        assert result["sessions"][0]["in_use"] is True
        assert result["sessions"][0]["owner_pid"] == os.getpid()
        assert "name" not in result["sessions"][0]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_list_sessions_page_touches_only_page_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = SessionManager(tmp_path)
    sessions = []
    for index in range(5):
        opened = await asyncio.to_thread(
            manager.create, provider="codex", model="offline", cwd=tmp_path
        )
        opened.metadata.updated_at = f"2030-01-01T00:00:0{index}+00:00"
        await asyncio.to_thread(manager._write, opened.metadata)
        opened.store.close()
        sessions.append(opened.metadata.session_id)

    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    preview_reads: list[str] = []
    reconciliations: list[str] = []
    original_open = os.open

    def counted_open(path, flags, mode=0o777, *, dir_fd=None):
        if path == "conversation.jsonl":
            preview_reads.append(path)
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", counted_open)
    # test-contract: seam count catalog reconciliation without changing production
    monkeypatch.setattr(
        server.controllers.attached().runtime.manager, "_reconcile_project_link", reconciliations.append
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
                "features": ["list_sessions_paging"],
            },
        )
        frame = (
            await _request(
                reader, writer, 2, "list_sessions", {"offset": 0, "limit": 1}
            )
        )[-1]
        assert "result" in frame, frame
        result = frame["result"]
        assert [row["session_id"] for row in result["sessions"]] == [sessions[-1]]
        assert len(preview_reads) == 1
        assert reconciliations == []
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_idle_status_resolves_config_off_event_loop_once_per_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    event_loop_thread = threading.get_ident()
    config_threads: list[int] = []
    original_config = server.controllers.attached().runtime._config

    def tracked_config(*args, **kwargs):
        config_threads.append(threading.get_ident())
        return original_config(*args, **kwargs)

    # test-contract: seam verify the settings resolver leaves the serve event loop
    monkeypatch.setattr(server.controllers.attached().runtime, "_config", tracked_config)
    reader, writer = await _connect(server)
    observer_reader, observer_writer = await open_serve_tcp(server)
    try:
        startup_config_calls = len(config_threads)
        assert startup_config_calls == 0  # the launch scope is project identity only, no settings
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        await _request(
            observer_reader,
            observer_writer,
            2,
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": ["serve_observers"],
            },
        )

        controller_status = (await _request(reader, writer, 3, "status"))[-1]["result"]
        observer_status = (
            await _request(observer_reader, observer_writer, 4, "status")
        )[-1]["result"]

        assert controller_status["max_agent_depth"] == 3
        assert observer_status["max_agent_depth"] == 3
        assert len(config_threads) - startup_config_calls == 2
        assert all(thread_id != event_loop_thread for thread_id in config_threads)
    finally:
        await close_serve(server, writer, observer_writer)


@pytest.mark.asyncio
async def test_status_responsive_during_slow_list_sessions(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    entered = threading.Event()
    release = threading.Event()

    threads: list[str] = []

    def blocked_catalog():
        threads.append(threading.current_thread().name)
        entered.set()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise AssertionError("catalog read ran on the event loop")
        release.wait(10)
        return []

    server.manager.list_sessions_read_only = blocked_catalog
    reader, writer = await _connect(server)
    status_reader, status_writer = await open_serve_tcp(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        await _request(
            status_reader,
            status_writer,
            2,
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": ["serve_observers"],
            },
        )
        writer.write(b'{"jsonrpc":"2.0","id":3,"method":"list_sessions","params":{}}\n')
        await writer.drain()
        await asyncio.to_thread(entered.wait)

        status = await _request(status_reader, status_writer, 4, "status")
        assert status[-1]["id"] == 4
        release.set()
        catalog = await _read(reader)
        assert catalog["id"] == 3
        assert catalog["result"]["sessions"] == []
        # the controller catalog uses the registry's bounded read pool
        assert threads and threads[0].startswith("zeta-read-")
    finally:
        release.set()
        await close_serve(server, writer, status_writer)


@pytest.mark.asyncio
async def test_catalog_row_bounds_system_prompt(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    opened.metadata.system_prompt = "x" * 100_000
    await asyncio.to_thread(manager._write, opened.metadata)
    opened.store.close()

    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        frame = (await _request(reader, writer, 2, "list_sessions"))[-1]
        row = frame["result"]["sessions"][0]
        assert row["system_prompt"] == "x" * 512
        assert len(json.dumps(frame).encode()) <= MAX_FRAME_BYTES
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_provider,start_model",
    [
        ("codex", "gpt-5.4"),
        ("claude", "claude-sonnet-4-6"),
    ],
)
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("raise_error", [False, True])
@pytest.mark.parametrize(
    "status_code,detail",
    [
        (400, "Unsupported subscription"),
        (404, "Resource does not exist"),
        (403, "Access denied for this account"),
    ],
)
async def test_unusable_model_reverts_durably_and_next_send_works(
    tmp_path,
    start_provider,
    start_model,
    restart,
    raise_error,
    status_code,
    detail,
):
    from zeta.protocol.types import ErrorInfo, StreamEvent, StreamEventType

    completions = []

    class AccountBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            completions.append(self.model)
            if self.model == "gpt-5.4-mini":
                if raise_error:
                    from zeta.codex import CodexHTTPError

                    raise CodexHTTPError(detail, status_code=status_code)
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo(
                        "http_error",
                        detail,
                        status_code=status_code,
                    ),
                )
            else:
                async for event in super().complete(messages, tool_schemas, control=completion_control()):
                    yield event

    def build(provider, model, home):
        backend = AccountBackend([ScriptedTurn([TextContent("usable model")])])
        backend.model = model
        return backend, model

    def make_server():
        return ZetaServer(
            home=tmp_path,
            port=0,
            provider=start_provider,
            model=start_model,
            backend_factory=build,
        )

    server = make_server()
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        sid = runtime.session_id
        old_budget = runtime.metadata.compaction_budget
        for model in ["gpt-5.4-mini", "gpt-5.4", "gpt-5.4-mini"]:
            applied = (
                await _request(
                    reader,
                    writer,
                    3,
                    "set_settings",
                    {
                        "session_id": sid,
                        "model": model,
                        "approval_mode": "deny",
                    },
                )
            )[-1]
            assert "result" in applied
            assert completions == [], "Apply must never run a completion"
            expected = (
                None
                if model == start_model
                else (start_provider, start_model, old_budget)
            )
            assert runtime.metadata.model_fallback == expected
        if restart:
            await server.close()
            writer.close()
            await asyncio.wait_for(writer.wait_closed(), 10)
            server = make_server()
            reader, writer = await _connect(server)
            await _request(reader, writer, 4, "hello", {"protocol_version": "1.1"})
            await _request(reader, writer, 5, "resume", {"session_id": sid})
            runtime = server.controllers.attached().runtime
        await _request(reader, writer, 6, "send", {"text": "first request"})
        failure = await _event(reader, "error")
        assert failure["error"]["code"] == "model_reverted"
        assert (
            f"Model reverted to {start_model} ({start_provider})"
            in failure["error"]["message"]
        )
        assert detail in failure["error"]["message"]
        await _event(reader, "agent_end")
        metadata = (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).metadata
        assert (metadata.provider, metadata.model) == (start_provider, start_model)
        assert metadata.model_fallback is None
        assert metadata.compaction_budget == old_budget
        assert runtime.loop.context_assembler.token_budget == old_budget
        assert runtime.loop.backend is runtime.loop.context_assembler.backend
        assert runtime.policy.default.value == "deny"
        await _request(reader, writer, 7, "send", {"text": "next request"})
        message = await _event(reader, "assistant_message")
        assert message["message"]["content"][0]["text"] == "usable model"
        await _event(reader, "agent_end")
        assert completions == ["gpt-5.4-mini", start_model]
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize(
    "code,status_code,provider_error,expected",
    [
        ("auth_error", None, True, True),
        ("http_error", 400, True, True),
        ("http_error", 403, True, True),
        ("http_error", 404, True, True),
        ("permission_denied", None, True, True),
        ("model_not_found", None, True, True),
        ("http_error", 429, True, False),
        ("http_error", 500, True, False),
        ("transport_error", None, True, False),
        ("auth_error", 403, False, False),
        ("http_error", None, True, False),
        # an out-of-usage 400 is a held account, not a model the account cannot use
        ("subscription_limit", 400, True, False),
    ],
)
def test_model_entitlement_error_classification(
    code, status_code, provider_error, expected
):
    from zeta.protocol.types import ErrorInfo
    from zeta.server.model_selection import entitlement_error

    # Wording must never determine classification, even when it suggests recovery.
    error = ErrorInfo(
        code, "Model unavailable: credentials required", status_code, provider_error
    )
    assert entitlement_error(error) is expected


@pytest.mark.asyncio
async def test_successful_selection_clears_fallback_and_background_errors_do_not_revert(
    tmp_path,
):
    from zeta.protocol.types import ErrorInfo, StreamEvent, StreamEventType

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="claude",
        model="claude-sonnet-4-6",
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn([TextContent("success")])]),
            model,
        ),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        sid = runtime.session_id
        await _request(
            reader,
            writer,
            3,
            "set_settings",
            {
                "session_id": sid,
                "model": "gpt-5.4",
                "approval_mode": "ask",
            },
        )
        pending = runtime.metadata.model_fallback
        assert pending
        await server.controllers.attached().control._event(
            StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("auth_error", "child login", provider_error=True),
            ),
            session_id=sid,
            background=True,
        )
        await _event(reader, "error")
        assert runtime.metadata.model_fallback == pending
        await server.controllers.attached().control._event(
            StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("transport_error", "connection reset"),
            ),
            session_id=sid,
        )
        await _event(reader, "error")
        assert runtime.metadata.model_fallback == pending
        await _request(reader, writer, 4, "send", {"text": "confirm selection"})
        await _event(reader, "agent_end")
        assert runtime.metadata.model_fallback is None
        assert (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).metadata.model_fallback is None
        await server.controllers.attached().control._event(
            StreamEvent(
                StreamEventType.ERROR,
                error=ErrorInfo("auth_error", "expired later", provider_error=True),
            ),
            session_id=sid,
        )
        await _event(reader, "error")
        assert runtime.model == "gpt-5.4"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_account_lock_timeout_reaches_serve_with_retryable_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.accounts.store as account_store

    account = AccountId("codex", "work")
    await asyncio.to_thread(
        named_account_credentials(tmp_path, "codex", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    await asyncio.to_thread(AccountStore(tmp_path).set_default, account)
    monkeypatch.setattr(account_store, "OAUTH_REFRESH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(account_store, "ACCOUNT_LOCK_TURN_WAIT_SECONDS", 0.05)
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="claude",
        model="claude-sonnet-4-6",
        backend_factory=lambda _provider, model, _home: (
            FakeBackend([]),
            model or "claude-sonnet-4-6",
        ),
    )
    reader, writer = await _connect(server)
    context = multiprocessing.get_context("spawn")
    warmed = context.Event()
    start = context.Event()
    ready = context.Event()
    release = context.Event()
    holder = context.Process(
        target=_hold_registry_lock_after_start,
        args=(str(tmp_path), warmed, start, ready, release),
    )
    holder.start()
    try:
        # Let the spawned holder finish startup before timing the lock handoff,
        # so only the flock acquire sits inside the `ready` deadline below.
        assert await asyncio.to_thread(warmed.wait, 60), "hang: holder never warmed up"
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        original_resolve = AccountStore.resolve_account

        def resolve_then_lock(store, provider, selected=None):
            resolved = original_resolve(store, provider, selected)
            start.set()
            assert ready.wait(timeout=30), "hang: holder never acquired the lock"
            return resolved

        monkeypatch.setattr(AccountStore, "resolve_account", resolve_then_lock)
        response = (
            await asyncio.wait_for(
                _request(
                    reader,
                    writer,
                    3,
                    "set_settings",
                    {
                        "session_id": server.controllers.attached().runtime.session_id,
                        "model": "gpt-5.4",
                        "approval_mode": "ask",
                    },
                ),
                timeout=10,
            )
        )[-1]
        assert response["error"] == {
            "code": -32008,
            "message": (
                "cannot access codex:work: another process holds the account lock; "
                "retry the turn"
            ),
            "data": {"code": "account_lock_timeout", "retryable": True},
        }
    finally:
        release.set()
        holder.join(timeout=5)
        if holder.is_alive():
            holder.kill()
            holder.join(timeout=5)
        holder.close()
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["1.0", "1.1"])
async def test_recovery_storage_and_error_codes_respect_wire_version(tmp_path, version):
    from zeta.protocol.types import ErrorInfo, StreamEvent, StreamEventType
    from zeta.server import model_selection

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="claude",
        model="claude-sonnet-4-6",
        backend_factory=lambda provider, model, home: (FakeBackend([]), model),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": version})
        created = (await _request(reader, writer, 2, "new_session"))[-1]["result"]
        assert "model_fallback" not in created["session"]
        runtime = server.controllers.attached().runtime
        sid = runtime.session_id
        await model_selection.apply(runtime, "gpt-5.4", "ask")
        assert runtime.metadata.model_fallback is not None
        resumed = (await _request(reader, writer, 3, "resume", {"session_id": sid}))[
            -1
        ]["result"]
        status = (await _request(reader, writer, 4, "status"))[-1]["result"]
        listed = (await _request(reader, writer, 5, "list_sessions"))[-1]["result"]
        for session in [resumed["session"], status["session"], *listed["sessions"]]:
            assert "model_fallback" not in session
        assert runtime.metadata.model_fallback is not None
        info = ErrorInfo(
            "http_error", "Resource absent", status_code=404, provider_error=True
        )
        # Event persistence must retain structured information as well.
        event = StreamEvent.from_dict(
            StreamEvent(StreamEventType.ERROR, error=info).to_dict()
        )
        assert event.error == info
        await server.controllers.attached().control._event(event, session_id=sid)
        failure = (await _event(reader, "error"))["error"]
        assert set(failure) == {"code", "message"}
        if version == "1.0":
            assert failure == {"code": "http_error", "message": "Resource absent"}
        else:
            assert failure["code"] == "model_reverted"
        assert runtime.model == "claude-sonnet-4-6"
        assert runtime.metadata.model_fallback is None
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["1.0", "1.1"])
async def test_local_context_failure_reaches_serve_as_harness_error(tmp_path, monkeypatch, version):
    from zeta.core.context import ContextAssembler

    detail = "local context assembly failed"

    async def fail_context(*args, **kwargs):
        raise RuntimeError(detail)

    monkeypatch.setattr(ContextAssembler, "prepare_context", fail_context)
    backend = FakeBackend([])
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="claude",
        model="claude-sonnet-4-6",
        backend_factory=lambda provider, model, home: (backend, model),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": version})
        await _request(reader, writer, 2, "new_session")
        await _request(reader, writer, 3, "send", {"text": "start"})
        failure = (await _event(reader, "error"))["error"]
        assert failure == {"code": "harness_error", "message": detail}
        await _event(reader, "agent_end")
        assert not backend.calls
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_return_to_fallback_does_not_restore_itself(tmp_path):
    from zeta.codex import CodexHTTPError

    class DeniedBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            raise CodexHTTPError("Access denied", status_code=403)
            yield  # pragma: no cover - keep the provider's async iterator contract

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        model="gpt-5.4",
        backend_factory=lambda provider, model, home: (DeniedBackend([]), model),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        sid = server.controllers.attached().runtime.session_id
        for model in ["gpt-5.4-mini", "gpt-5.4"]:
            await _request(
                reader,
                writer,
                3,
                "set_settings",
                {
                    "session_id": sid,
                    "model": model,
                    "approval_mode": "ask",
                },
            )
        assert server.controllers.attached().runtime.metadata.model_fallback is None
        assert (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).metadata.model_fallback is None
        await _request(reader, writer, 4, "send", {"text": "try returned selection"})
        failure = (await _event(reader, "error"))["error"]
        assert failure == {"code": "model_access_error", "message": "Access denied"}
        await _event(reader, "agent_end")
        assert server.controllers.attached().runtime.model == "gpt-5.4"
        assert server.controllers.attached().runtime.metadata.model_fallback is None
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_mcp_auth_failure_does_not_revert_model(tmp_path, monkeypatch):
    from zeta.codex import CodexAuthError
    from zeta.server import model_selection

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="claude",
        model="claude-sonnet-4-6",
        backend_factory=lambda provider, model, home: (FakeBackend([]), model),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        await model_selection.apply(runtime, "gpt-5.4", "ask")
        fallback = runtime.metadata.model_fallback

        async def fail_mcp_setup():
            raise CodexAuthError("MCP OAuth credentials expired", status_code=403)

        monkeypatch.setattr(runtime.loop, "ensure_mcp_servers_for_dispatch", fail_mcp_setup)
        await _request(reader, writer, 3, "send", {"text": "start MCP"})
        failure = (await _event(reader, "error"))["error"]
        assert failure == {
            "code": "auth_error",
            "message": "MCP OAuth credentials expired",
        }
        await _event(reader, "agent_end")
        assert runtime.model == "gpt-5.4"
        assert runtime.metadata.model_fallback == fallback
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,stream_events",
    [
        (
            "claude",
            [
                {
                    "type": "error",
                    "error": {"type": "permission_error", "message": "Denied"},
                }
            ],
        ),
        (
            "claude",
            [
                {
                    "type": "error",
                    "error": {"type": "not_found_error", "message": "Denied"},
                }
            ],
        ),
        (
            "claude",
            [
                {"type": "message_start", "message": {"id": "test-message"}},
                {
                    "type": "error",
                    "error": {"type": "permission_error", "message": "Denied"},
                },
            ],
        ),
        (
            "claude",
            [{"type": "error", "error": {"status_code": 403, "message": "Denied"}}],
        ),
        ("codex", [{"type": "error", "status_code": 403, "message": "Denied"}]),
        ("codex", [{"type": "error", "code": "model_not_found", "message": "Denied"}]),
        (
            "codex",
            [
                {
                    "type": "error",
                    "error": {"type": "permission_denied", "message": "Denied"},
                }
            ],
        ),
        (
            "codex",
            [
                {"type": "response.created", "response": {"id": "test-response"}},
                {
                    "type": "response.failed",
                    "response": {
                        "error": {"code": "model_not_found", "message": "Denied"},
                    },
                },
            ],
        ),
    ],
)
async def test_stream_access_error_restores_model_over_wire(
    tmp_path, provider, stream_events
):
    import httpx

    from zeta.providers.anthropic import _decode_response as decode_anthropic
    from zeta.providers.codex import _decode_response as decode_codex

    decode = decode_anthropic if provider == "claude" else decode_codex
    original = "claude-sonnet-4-6" if provider == "claude" else "gpt-5.4"
    selected = "claude-opus-4-6" if provider == "claude" else "gpt-5.4-mini"
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in stream_events)

    class StreamBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            if self.model == selected:
                response = httpx.Response(200, text=stream)
                try:
                    async for event in decode(response):
                        yield event
                finally:
                    await response.aclose()
            else:
                async for event in super().complete(messages, tool_schemas, control=completion_control()):
                    yield event

    def build(provider, model, home):
        backend = StreamBackend([ScriptedTurn([TextContent("restored")])])
        backend.model = model
        return backend, model

    server = ZetaServer(
        home=tmp_path, port=0, provider=provider, model=original, backend_factory=build
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        sid = server.controllers.attached().runtime.session_id
        result = (
            await _request(
                reader,
                writer,
                3,
                "set_settings",
                {
                    "session_id": sid,
                    "model": selected,
                    "approval_mode": "ask",
                },
            )
        )[-1]
        assert "result" in result
        assert server.controllers.attached().runtime.metadata.model_fallback is not None
        await _request(reader, writer, 4, "send", {"text": "try selection"})
        failure = (await _event(reader, "error"))["error"]
        assert failure["code"] == "model_reverted"
        await _event(reader, "agent_end")
        assert server.controllers.attached().runtime.model == original
        metadata = (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).metadata
        assert (metadata.provider, metadata.model) == (provider, original)
        assert metadata.model_fallback is None
        await _request(reader, writer, 5, "send", {"text": "try fallback"})
        message = await _event(reader, "assistant_message")
        assert message["message"]["content"][0]["text"] == "restored"
        await _event(reader, "agent_end")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape", ["claude", "codex-flat", "codex-nested", "codex-failed"]
)
@pytest.mark.parametrize("status", [403, 404])
@pytest.mark.parametrize(
    "message_fields", [{}, {"message": None}, {"message": {"text": "Denied"}}]
)
@pytest.mark.parametrize("partial", [False, True])
async def test_stream_access_recovery_does_not_depend_on_message(
    tmp_path,
    shape,
    status,
    message_fields,
    partial,
):
    import httpx

    from zeta.providers.anthropic import AnthropicStreamError
    from zeta.providers.anthropic import _decode_response as decode_anthropic
    from zeta.providers.codex import CodexStreamError
    from zeta.providers.codex import _decode_response as decode_codex
    from zeta.runtime.loop.agent import _error_info
    from zeta.server.model_selection import entitlement_error

    provider = "claude" if shape == "claude" else "codex"
    code = "permission_denied" if status == 403 else "model_not_found"
    detail = {"status_code": status, **message_fields}
    events = []
    if provider == "claude":
        detail["type"] = "permission_error" if status == 403 else "not_found_error"
        if partial:
            events = [
                {"type": "message_start", "message": {"id": "test-message"}},
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text"},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "partial"},
                },
            ]
        events.append({"type": "error", "error": detail})
    else:
        detail["code"] = code
        if partial or shape == "codex-failed":
            events = [{"type": "response.created", "response": {"id": "test-response"}}]
        if partial:
            events.extend(
                [
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {"type": "message", "id": "test-message"},
                    },
                    {
                        "type": "response.content_part.added",
                        "output_index": 0,
                        "content_index": 0,
                        "part": {"type": "output_text"},
                    },
                    {
                        "type": "response.output_text.delta",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "partial",
                    },
                ]
            )
        if shape == "codex-flat":
            events.append({"type": "error", **detail})
        elif shape == "codex-nested":
            events.append({"type": "error", "error": detail})
        else:
            events.append({"type": "response.failed", "response": {"error": detail}})

    decode = decode_anthropic if provider == "claude" else decode_codex
    error_type = AnthropicStreamError if provider == "claude" else CodexStreamError
    response = httpx.Response(
        200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events)
    )
    decoded = []
    try:
        with pytest.raises(error_type) as raised:
            async for item in decode(response):
                decoded.append(item)
        info = _error_info(raised.value, provider_error=True)
        assert (info.code, info.status_code) == (code, status)
        assert entitlement_error(info)
        assert any(item.delta == "partial" for item in decoded) is partial
    finally:
        await response.aclose()

    # Reuse the round-3 wire scenario without changing its assertions:
    # dedicated code, durable restoration, and a successful next send.
    await test_stream_access_error_restores_model_over_wire(tmp_path, provider, events)


@pytest.mark.asyncio
async def test_serve_session_response_includes_account_fields(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        await persist_metadata_change(
            server.controllers.attached().runtime.manager,
            server.controllers.attached().runtime.metadata,
            lambda candidate: server.controllers.attached().runtime.manager.record_account_selection(
                candidate,
                AccountId("codex", "named"),
                boundary=3,
                switched=True,
            ),
        )
        row = (await _request(reader, writer, 3, "list_sessions"))[-1]["result"][
            "sessions"
        ][0]
        assert row["selected_accounts"] == {"codex": "codex:named"}
        assert row["account_switch_sequences"] == {"codex": 1}
        assert row["native_context_boundaries"] == {"codex": 3}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_management_lifecycle_and_active_delete(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        hello = (
            await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        )[-1]["result"]
        assert {"rename_session", "delete_session"} <= set(
            hello["capabilities"]["requests"]
        )
        created = (await _request(reader, writer, 2, "new_session"))[-1]["result"][
            "session"
        ]
        sid = created["session_id"]
        await _request(reader, writer, 3, "send", {"text": "original preview"})
        await _event(reader, "agent_end")
        renamed = (
            await _request(
                reader,
                writer,
                4,
                "rename_session",
                {"session_id": sid, "name": "  Project   notes  "},
            )
        )[-1]["result"]["session"]
        assert renamed["name"] == "Project notes"
        assert server.controllers.attached().runtime.metadata.name == "Project notes"
        row = (await _request(reader, writer, 5, "list_sessions"))[-1]["result"][
            "sessions"
        ][0]
        assert row["name"] == "Project notes"
        assert row["first_message_preview"] == "original preview"
        error = (
            await _request(reader, writer, 6, "delete_session", {"session_id": sid[:8]})
        )[-1]["error"]
        assert error["data"]["code"] == "active_session"
        assert server.controllers.attached().runtime.session_id == sid
        assert (tmp_path / "sessions" / sid).exists()
        second = (await _request(reader, writer, 7, "new_session"))[-1]["result"][
            "session"
        ]
        resumed = (await _request(reader, writer, 8, "resume", {"session_id": sid}))[
            -1
        ]["result"]["session"]
        assert resumed["name"] == "Project notes"
        # Switching away closes the prior store and releases its lifetime lease.
        assert (
            "result"
            in (
                await _request(
                    reader,
                    writer,
                    9,
                    "delete_session",
                    {"session_id": second["session_id"]},
                )
            )[-1]
        )
    finally:
        await close_serve(server, writer)

    # A fresh server reads the saved name; management needs no active session.
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        assert (
            await asyncio.to_thread(SessionManager(tmp_path).read_metadata, sid)
        ).name == "Project notes"
        for invalid in (None, 42, [], "x" * 61):
            result = (
                await _request(
                    reader,
                    writer,
                    2,
                    "rename_session",
                    {"session_id": sid, "name": invalid},
                )
            )[-1]
            assert result["error"]["code"] == -32602
        await _request(
            reader, writer, 3, "rename_session", {"session_id": sid, "name": " \t\n "}
        )
        row = next(
            row
            for row in (await _request(reader, writer, 4, "list_sessions"))[-1][
                "result"
            ]["sessions"]
            if row["session_id"] == sid
        )
        assert row["name"] == ""
        assert row["first_message_preview"] == "original preview"
        # An external open store blocks RPC deletion even with no active server session.
        with (await asyncio.wait_for(_open_session(tmp_path, sid), 10)).store:
            error = (
                await _request(reader, writer, 5, "delete_session", {"session_id": sid})
            )[-1]["error"]
            assert "in use" in error["message"]
            assert (tmp_path / "sessions" / sid).exists()
        assert (
            await _request(reader, writer, 5, "delete_session", {"session_id": sid})
        )[-1]["result"] == {"session_id": sid, "index_repair": None}
        assert not (tmp_path / "sessions" / sid).exists()
        assert all(
            row["session_id"] != sid
            for row in (await _request(reader, writer, 6, "list_sessions"))[-1][
                "result"
            ]["sessions"]
        )
        corrupt = tmp_path / "sessions" / "corrupt"
        corrupt.mkdir()
        (corrupt / "meta.json").write_bytes(b"\xff")
        assert (
            "result"
            in (
                await _request(
                    reader, writer, 7, "delete_session", {"session_id": "corrupt"}
                )
            )[-1]
        )
        assert not corrupt.exists()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_management_legacy_gate_and_preview(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _ready(server)
    try:
        sid = server.controllers.attached().runtime.session_id
        await asyncio.to_thread(
            server.controllers.attached().runtime.manager.rename, sid, "private display name"
        )
        for method, params in (
            ("rename_session", {"name": "changed"}),
            ("delete_session", {}),
        ):
            result = (
                await _request(reader, writer, 3, method, {"session_id": sid, **params})
            )[-1]
            assert result["error"]["code"] == -32601
        row = (await _request(reader, writer, 4, "list_sessions"))[-1]["result"][
            "sessions"
        ][0]
        assert "name" not in row
        expected = server.controllers.attached().runtime.metadata.to_dict()
        expected.pop("name")
        # The only gated field is name; all original metadata and preview remain.
        row.pop("first_message_preview")
        assert row.pop("in_use") is True
        assert row.pop("owner_pid") == os.getpid()
        expected["updated_at"] = row["updated_at"]
        expected["system_prompt"] = expected["system_prompt"][:512]
        assert row == expected
        assert (
            (
                await asyncio.to_thread(SessionManager(tmp_path).read_metadata, sid)
            ).name == "private display name"
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", ["../outside", "/tmp/outside", ".", "..", "", "bad\x00id"]
)
async def test_session_delete_rpc_rejects_unsafe_ids(tmp_path, session_id):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        result = (
            await _request(
                reader, writer, 2, "delete_session", {"session_id": session_id}
            )
        )[-1]
        assert result["error"]["code"] == -32602
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_empty_server_session_skips_detached_recovery_store(
    tmp_path, monkeypatch
):
    from zeta.agent import recovery_lease
    from zeta.server.runtime import ServerRuntime

    constructions = 0
    store_type = recovery_lease.ConversationStore

    def counted_store(*args, **kwargs):
        nonlocal constructions
        constructions += 1
        return store_type(*args, **kwargs)

    monkeypatch.setattr(recovery_lease, "ConversationStore", counted_store)
    runtime = ServerRuntime(tmp_path, cwd=tmp_path, provider="codex")
    try:
        await runtime.create_session()
        assert constructions == 0, "empty server recovery constructed a detached store"
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_resume_does_not_bump_updated_at(tmp_path):
    """ZETA-134 A5: selecting a session must not rewrite its updated_at.

    A read-only session select would otherwise reorder the sidebar with the
    selected row jumping to "now" even though nothing user-visible changed.
    """
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path, cwd=tmp_path, provider="codex")
    try:
        first = await runtime.create_session()
        first_id = first.session_id
        await runtime.create_session()
        before = (await asyncio.to_thread(runtime.manager.read_metadata, first_id)).updated_at
        await runtime.resume_session(first_id)
        after = (await asyncio.to_thread(runtime.manager.read_metadata, first_id)).updated_at
        assert before == after
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_runtime_retains_registry_after_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path, provider="codex")
    await runtime.create_session()
    state = runtime.state
    registry = runtime.loop.tool_registry.background_tasks
    original_shutdown = registry._shutdown
    failure = OSError("registry close failed")
    attempts = 0

    async def flaky_shutdown() -> tuple[str, ...]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise failure
        return await original_shutdown()

    monkeypatch.setattr(registry, "_shutdown", flaky_shutdown)

    with pytest.raises(OSError) as raised:
        await runtime.close()
    assert raised.value is failure
    assert runtime.state is state
    assert attempts == 2

    await runtime.close()
    assert runtime.state is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["close", "replace-close", "activate", "resume-compose"]
)
async def test_runtime_failure_releases_all_session_leases(
    tmp_path, monkeypatch, failure
):
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path, cwd=tmp_path, provider="codex")
    await runtime.create_session()
    old_id = runtime.session_id
    old_store = runtime.opened.store
    incoming = []
    compose = runtime._compose

    def retain_composition(**kwargs):
        composition = compose(**kwargs)
        incoming.append(composition)
        return composition

    # test-contract: seam capture composed runtimes to prove cleanup
    monkeypatch.setattr(runtime, "_compose", retain_composition)

    async def fail_close():
        raise RuntimeError("close failed")

    async def fail_activate(_self):
        raise RuntimeError("activation failed")

    try:
        if failure in {"close", "replace-close"}:
            monkeypatch.setattr(runtime.loop, "close", fail_close)
        if failure == "activate":
            monkeypatch.setattr(type(runtime.loop), "activate", fail_activate)
        if failure == "resume-compose":
            await runtime.close()

            def fail_compose(**_kwargs):
                raise RuntimeError("composition failed")

            monkeypatch.setattr(runtime, "_compose", fail_compose)
            operation = runtime.resume_session(old_id)
        elif failure == "close":
            operation = runtime.close()
        else:
            operation = runtime.create_session()
        with pytest.raises(RuntimeError, match="failed"):
            await await_or_fail(operation, what=f"{failure} runtime transition")
        assert runtime.state is None
        assert old_store._closed
        assert all(composition.opened.store._closed for composition in incoming)
        # Keep the runtime and exception-producing store alive while deleting.
        sessions = runtime.manager.list_sessions()
        assert len(sessions) == (2 if failure in {"replace-close", "activate"} else 1)
        for metadata in sessions:
            await runtime.manager.delete_async(metadata.session_id)
        assert runtime.manager.list_sessions() == []
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_rename_succeeds_during_slow_stream_and_delete_declines(tmp_path):
    from tests.support.server_backend import ServerFakeBackend
    from zeta.protocol.types import StreamEventType

    started = asyncio.Event()
    release = asyncio.Event()

    class PausedBackend(ServerFakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            async for event in super().complete(messages, tool_schemas, control=completion_control()):
                yield event
                if event.type == StreamEventType.MESSAGE_UPDATE:
                    started.set()
                    await asyncio.wait_for(release.wait(), 10)

    server = ZetaServer(
        home=tmp_path,
        cwd=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda *_args: (PausedBackend(delay=0), "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        sid = (await _request(reader, writer, 2, "new_session"))[-1]["result"][
            "session"
        ]["session_id"]
        # Also check an inactive target so the streaming guard, not the active guard, decides deletion.
        other = await asyncio.to_thread(
            server.controllers.attached().runtime.manager.create,
            provider="codex",
            model="offline",
            cwd=tmp_path,
        )
        other.store.close()
        await _request(reader, writer, 3, "send", {"text": "slow response"})
        await asyncio.wait_for(started.wait(), TIMEOUT)
        result = (
            await _request(
                reader,
                writer,
                4,
                "rename_session",
                {"session_id": sid, "name": "mid-stream"},
            )
        )[-1]
        assert result["result"]["session"]["name"] == "mid-stream"
        assert server.controllers.attached().runtime.state.status == "running"
        error = (
            await _request(
                reader,
                writer,
                5,
                "delete_session",
                {"session_id": other.metadata.session_id},
            )
        )[-1]["error"]
        assert error["code"] == -32004
        release.set()
        await _event(reader, "agent_end")
        metadata = await asyncio.to_thread(server.controllers.attached().runtime.manager.read_metadata, sid)
        assert metadata.name == "mid-stream"
        assert (
            "result"
            in (
                await _request(
                    reader,
                    writer,
                    6,
                    "delete_session",
                    {"session_id": other.metadata.session_id},
                )
            )[-1]
        )
    finally:
        release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_attachment_symlink_cannot_write_outside_session(tmp_path):
    import base64

    from zeta.server.handlers.send_images import prepare_image_delivery
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path / "home", cwd=tmp_path, provider="codex")
    await runtime.create_session()
    outside = tmp_path / "outside"
    outside.mkdir()
    (runtime.opened.store.session_dir / "attachments").symlink_to(
        outside, target_is_directory=True
    )
    png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    try:
        with pytest.raises(OSError):
            prepare_image_delivery(
                runtime,
                {
                    "images": [
                        {
                            "name": "x.png",
                            "mime_type": "image/png",
                            "data": base64.b64encode(png).decode(),
                        }
                    ]
                },
            )
        assert list(outside.iterdir()) == []
    finally:
        await runtime.close()


def _seed_slash_fixtures(tmp_path: Path) -> Path:
    """Seed a home + project layout with one macro and one skill.

    Home holds a skill (`/greet`) so ``slash_list`` and ``slash_run`` observe
    the full builtin + macro + skill triple that the shared registry stitches
    together. Every scope-floor test uses this so the tests fail loudly if
    any tier stops loading. The project is git-initialised so ``/init``
    resolves a project root and returns its model prompt.
    """

    project = tmp_path / "project"
    (project / ".zeta" / "commands").mkdir(parents=True)
    subprocess.run(
        ["git", "init", "--quiet", str(project)],
        check=True,
        capture_output=True,
    )
    (project / ".zeta" / "commands" / "review.md").write_text(
        "---\ndescription: skim the current diff\n---\nDo a review: $ARGUMENTS\n",
        encoding="utf-8",
    )
    (project / ".zeta" / "commands" / "hi.md").write_text(
        "---\ndescription: greet\n---\nSay hi to $ARGUMENTS\n",
        encoding="utf-8",
    )
    (project / ".zeta" / "commands" / "local.md").write_text(
        "---\ndescription: inspect locally\nkind: exec\n---\nprintf local\n",
        encoding="utf-8",
    )
    (project / ".zeta" / "commands" / "shell.md").write_text(
        "---\ndescription: inspect the branch\n---\nBranch: !`git branch --show-current`\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir(mode=0o700, exist_ok=True)
    skill_dir = home / "skills" / "greet"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: greet\ndescription: greet the user\nkeywords: [greet]\n---\n\n"
        "Say hi like you mean it.\n",
        encoding="utf-8",
    )
    return project


async def _raw_response_line(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    request_id: str,
    method: str,
    params: dict[str, Any],
) -> str:
    await _send(reader, writer, request_id, method, params)
    frames = await read_until(
        reader, lambda frame: frame.get("id") == request_id, what=method
    )
    return frames[-1].raw.decode().removesuffix("\n")


def _configure_acp_for_wire_baseline(home: Path) -> None:
    # Keep the byte baseline focused on slash compatibility, without a startup diagnostic.
    home.mkdir(mode=0o700)
    (home / "acp.json").write_text('{"agents":{"sample":{"command":"false","args":[]}}}')


async def _hello_wire_line(home: Path, params: dict[str, Any]) -> str:
    _configure_acp_for_wire_baseline(home)
    server = ZetaServer(home=home, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        return await _raw_response_line(reader, writer, "hello", "hello", params)
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("method", ["new_session", "resume"])
@pytest.mark.parametrize("busy", [False, True], ids=["normal", "busy"])
@pytest.mark.asyncio
async def test_session_swap_project_registry_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, busy: bool
) -> None:
    project = tmp_path / "project"
    await asyncio.to_thread(
        subprocess.run,
        ["git", "init", "--quiet", str(project)],
        check=True,
        capture_output=True,
    )
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    await asyncio.to_thread(
        server.controllers.attached().runtime.manager.project_registry.create_project, "other", "test"
    )
    params: dict[str, object] = {"provider": "codex"}
    if method == "resume":
        opened = await asyncio.to_thread(
            server.controllers.attached().runtime.manager.create,
            provider="codex",
            model="test",
            cwd=project,
            auto_project=False,
        )
        params = {"session_id": opened.metadata.session_id}
        opened.store.close()
    reader, writer = await _connect(server)
    try:
        await _request(
            reader, writer, 1, "hello", {"protocol_version": "1.2"}
        )
        if busy:
            def busy_registry(_fd: int, _mode: int) -> None:
                raise ProjectRegistryBusyError()

            # test-contract: seam hold the registry busy through the retry budget
            monkeypatch.setattr(
                ProjectRegistry, "_acquire_lock", staticmethod(busy_registry)
            )
        await _send(reader, writer, 2, method, params)
        frames = await read_until(
            reader, lambda frame: frame.get("id") == 2, what=f"{method} response"
        )
        await _send(reader, writer, 3, "status", {})
        frames += await read_until(
            reader, lambda frame: frame.get("id") == 3, what="status response"
        )
        response = next(frame for frame in frames if frame.get("id") == 2)
        notices = [
            frame
            for frame in frames
            if frame.get("params", {}).get("data", {}).get("kind")
            == "project_registry_busy"
        ]

        assert "result" in response
        if busy:
            assert len(notices) == 1, frames
            notice = notices[0]
            assert notice["params"]["event"] == "sub_agent_receipt"
            assert notice["params"]["session_id"] == response["result"][
                "session"
            ]["session_id"]
            assert notice["params"]["data"] == {
                "notification_id": f"project-registry-busy:{notice['params']['session_id']}",
                "kind": "project_registry_busy",
                "text": (
                    "project memory and inbox are off for this session: "
                    "the project registry was busy; restart to retry"
                ),
            }
        else:
            assert [frame.get("id") for frame in frames] == [2, 3]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_retention_pin_table_uses_public_slash_run(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path / "home", cwd=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    try:
        baseline = read_reference_generation(server.home)
        for text, expected, delta in (
            ("/pin", "session pinned", 1),
            ("/pin", "session pinned", 1),
            ("/unpin", "session unpinned", 2),
            ("/unpin", "session unpinned", 2),
            ("/pin extra", "usage: /pin", 2),
        ):
            response = await _request(
                reader, writer, text, "slash_run", {"session_id": session_id, "text": text}
            )
            assert response[-1]["result"] == {"kind": "output", "text": expected}
            assert read_reference_generation(server.home) == baseline + delta
        sidecar = server.home / "sessions" / session_id / RETENTION_PIN_FILENAME
        assert not sidecar.exists()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_retention_pin_unsafe_sidecar_fails_closed(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path / "home", cwd=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    try:
        sidecar = server.home / "sessions" / session_id / RETENTION_PIN_FILENAME
        sidecar.write_bytes(b"unsafe")
        before = read_reference_generation(server.home)
        response = await _request(
            reader, writer, "unsafe", "slash_run", {"session_id": session_id, "text": "/unpin"}
        )
        assert response[-1]["result"] == {
            "kind": "output",
            "text": "retention pin unsafe: refusing change",
        }
        assert sidecar.read_bytes() == b"unsafe"
        assert read_reference_generation(server.home) == before
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_slash_run_rejects_pin_mutation_below_retention_epoch(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "storage-format.json").write_text('{"writer_epoch":7}\n')
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    try:
        response = await _request(
            reader, writer, "old", "slash_run", {"session_id": session_id, "text": "/pin"}
        )
        assert response[-1]["result"] == {
            "kind": "output",
            "text": "retention pins unavailable: upgrade the home before pinning",
        }
        assert not (
            server.home / "sessions" / session_id / RETENTION_PIN_FILENAME
        ).exists()
        assert not (server.home / "session-reference-generation").exists()
        assert not (server.home / ".domain-locks").exists()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_slash_wire_pin_matches_origin_main_fixture(tmp_path: Path) -> None:
    observed = [
        await _hello_wire_line(tmp_path / "hello-1.0", {"protocol_version": "1.0"}),
        await _hello_wire_line(
            tmp_path / "hello-1.1",
            {
                "protocol_version": "1.1",
                "features": ["model_input_ids"],
            },
        ),
    ]
    observer_home = tmp_path / "hello-observer"
    _configure_acp_for_wire_baseline(observer_home)
    observer_server = ZetaServer(
        home=observer_home,
        port=0,
        provider="codex",
    )
    controller_reader, controller_writer = await _connect(observer_server)
    await _request(
        controller_reader,
        controller_writer,
        "controller",
        "hello",
        {"protocol_version": "1.2", "features": ["serve_observers"]},
    )
    observer_reader, observer_writer = await open_serve_tcp(observer_server)
    try:
        observed.append(
            await _raw_response_line(
                observer_reader,
                observer_writer,
                "observer",
                "hello",
                {
                    "protocol_version": "1.2",
                    "role": "observer",
                    "features": ["serve_observers"],
                },
            )
        )
    finally:
        await close_serve(observer_server, controller_writer, observer_writer)

    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        observed.extend(
            [
                await _raw_response_line(
                    reader,
                    writer,
                    "list-default",
                    "slash_list",
                    {"session_id": sid},
                ),
                await _raw_response_line(
                    reader,
                    writer,
                    "list-complete",
                    "slash_list",
                    {"session_id": sid, "include_unavailable": True},
                ),
                await _raw_response_line(
                    reader,
                    writer,
                    "mcp-bare",
                    "slash_run",
                    {"session_id": sid, "text": "/mcp"},
                ),
                await _raw_response_line(
                    reader,
                    writer,
                    "mcp-status",
                    "slash_run",
                    {"session_id": sid, "text": "/mcp status"},
                ),
            ]
        )
    finally:
        await close_serve(server, writer)

    help_project = tmp_path / "help-project"
    help_project.mkdir()
    await asyncio.to_thread(
        subprocess.run,
        ["git", "init", "--quiet", str(help_project)],
        check=True,
        capture_output=True,
    )
    help_server = ZetaServer(
        home=tmp_path / "help-home",
        cwd=help_project,
        port=0,
        provider="codex",
    )
    help_reader, help_writer, help_sid = await _ready_extensions(help_server)
    try:
        observed.append(
            await _raw_response_line(
                help_reader,
                help_writer,
                "help",
                "slash_run",
                {"session_id": help_sid, "text": "/help"},
            )
        )
    finally:
        await close_serve(help_server, help_writer)

    fixture = Path(__file__).parent / "fixtures" / "serve_slash_wire_pin.jsonl"
    rows = fixture.read_text().splitlines()
    assert rows[0] == (
        "# baseline origin/main 66c084d8; accepted deltas: "
        "W1, W2, W3, W5, text->output, decisions, runs_while_busy, resident-budget, resident-health, refresh, brief, fleet, usage, watch, role, lane, upgrade"
    )
    assert [without_instance_id(line) for line in observed] == rows[1:]


@pytest.mark.asyncio
async def test_serve_slash_decisions_lists_and_resolves_attention_kinds(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    registry = ProjectRegistry(tmp_path / "home" / "projects")
    try:
        await asyncio.to_thread(registry.create_project, "serve attention", "test", project)
    finally:
        registry._storage_lease.close()
    reader, writer, session_id = await _ready_extensions(server)
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        assert registry is not None
        project_id = opened.metadata.project_id
        store = await asyncio.to_thread(
            AttentionStore, opened.store.session_dir, writer_epoch=5
        )
        decision = await asyncio.to_thread(store.request,
            session_id=session_id,
            project_id=project_id,
            entry_id=None,
            entry_seq=None,
            title="choose",
            why="choose one",
        )
        answer = await asyncio.to_thread(store.request,
            session_id=session_id,
            project_id=project_id,
            entry_id=None,
            entry_seq=None,
            title="status",
            why="an answer",
            kind="answer",
        )
        await asyncio.to_thread(store.replace, replace(answer, status="open", resolved_at=None))
        broken_path = store.directory / "junk.json"
        broken_path.write_bytes(b"must not be read")

        listed = (
            await _request(
                reader,
                writer,
                "list-attention",
                "slash_run",
                {"session_id": session_id, "text": "/decisions"},
            )
        )[-1]["result"]["text"]
        assert listed.index(f"{decision.id} [decision]") < listed.index(
            f"{answer.id} [answer]"
        )
        assert "junk.json [broken] attention/junk.json: invalid_name" in listed
        assert broken_path.read_bytes() == b"must not be read"

        dismissed = (
            await _request(
                reader,
                writer,
                "dismiss-answer",
                "slash_run",
                {
                    "session_id": session_id,
                    "text": f"/decisions dismiss {answer.id}",
                },
            )
        )[-1]["result"]
        assert dismissed["kind"] == "output"
        answer_record = await asyncio.to_thread(store.get, answer.id)
        assert answer_record.status == "resolved"
        assert answer_record.decision is None
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions")
        assert (
            await asyncio.to_thread(inbox.new_ids, project_id, session_id=session_id)
            == ()
        )

        refused = (
            await _request(
                reader,
                writer,
                "dismiss-decision",
                "slash_run",
                {
                    "session_id": session_id,
                    "text": f"/decisions dismiss {decision.id}",
                },
            )
        )[-1]
        assert "error" in refused
        assert "require a reply" in refused["error"]["message"]

        reply = await asyncio.to_thread(store.request,
            session_id=session_id,
            project_id=project_id,
            entry_id=None,
            entry_seq=None,
            title="later",
            why="a deferred item",
            kind="deferred",
        )
        replied = (
            await _request(
                reader,
                writer,
                "reply-answer",
                "slash_run",
                {
                    "session_id": session_id,
                    "text": f"/decisions reply {reply.id} follow up",
                },
            )
        )[-1]["result"]
        assert replied["kind"] == "output"
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions")
        message_ids = await asyncio.to_thread(
            inbox.new_ids, project_id, session_id=session_id
        )
        assert len(message_ids) == 1
        message = await asyncio.to_thread(
            inbox.claim, project_id, message_ids[0], session_id
        )
        assert message is not None
        assert "follow up" in message["body"]
        # The relayed reply names the attention item it answers.
        assert message["in_reply_to"] == reply.id
        assert (await asyncio.to_thread(store.get, reply.id)).status == "resolved"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_request_attention_kind_is_in_tool_end_result(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "attention-call",
                        "request_attention",
                        {"ask": "answer", "why": "context", "kind": "answer"},
                    )
                ]
            ),
            ScriptedTurn([TextContent("done")]),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "default-attention-call",
                        "request_attention",
                        {"ask": "decision", "why": "choose"},
                    )
                ]
            ),
            ScriptedTurn([TextContent("done again")]),
        ]
    )
    server = ZetaServer(
        home=tmp_path / "home",
        cwd=project,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    try:
        await _request(
            reader, writer, "send-attention", "send", {"text": "request it"}
        )
        end = await _event(reader, "tool_end")
        assert end["tool_result"]["structured_content"]["kind"] == "answer"
        await _event(reader, "assistant_message")
        await _event(reader, "turn_end")
        await _request(
            reader, writer, "send-default-attention", "send", {"text": "ask again"}
        )
        default_end = await _event(reader, "tool_end")
        assert default_end["tool_result"]["structured_content"]["kind"] == "decision"
        await _event(reader, "assistant_message")
        await _event(reader, "turn_end")

        assert AttentionStore(
            server.controllers.attached().runtime.opened.store.session_dir  # type: ignore[union-attr]
        , writer_epoch=5).list()[0].kind == "answer"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_slash_list_advertises_only_commands_the_real_transport_can_run(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    (project / ".zeta" / "mcp.json").write_text(
        json.dumps(
            {
                "servers": {
                    "live": {
                        "transport": "stdio",
                        "command": "missing-command",
                        "enabled": False,
                    },
                    "oauth": {
                        "transport": "streamable-http",
                        "url": "https://mcp.test",
                        "enabled": False,
                        "auth": {"type": "oauth"},
                    },
                }
            }
        )
    )
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        runnable = (
            await _request(
                reader, writer, "runnable", "slash_list", {"session_id": sid}
            )
        )[-1]["result"]
        complete = (
            await _request(
                reader,
                writer,
                "complete",
                "slash_list",
                {"session_id": sid, "include_unavailable": True},
            )
        )[-1]["result"]
        runnable_by_name = {entry["name"]: entry for entry in runnable["commands"]}
        complete_by_name = {entry["name"]: entry for entry in complete["commands"]}
        unavailable = set(complete_by_name) - set(runnable_by_name)

        assert {
            "status",
            "compact",
            "mcp",
            "model",
            "help",
            "init",
            "review",
            "greet",
            "plan",
            "implement",
        } <= set(runnable_by_name)
        assert {
            "always",
            "approve",
            "deny",
            "fork",
            "keys",
            "local",
            "permissions",
            "restart",
            "shell",
            "theme",
        } <= unavailable
        assert all(entry["unavailable"] is None for entry in runnable_by_name.values())
        assert all(
            complete_by_name[name]["unavailable"] == "requires_tui"
            and complete_by_name[name]["client_only"] is True
            for name in unavailable
        )
        assert complete_by_name["accounts"]["description"] == (
            "list, switch, or label accounts"
        )
        assert runnable_by_name["review"]["source"] == "project"
        assert runnable_by_name["greet"]["kind"] == "skill"

        plan_mode = (
            await _request(
                reader, writer, "plan-settings", "session_settings", {"session_id": sid}
            )
        )[-1]["result"]
        assert plan_mode["plan_mode"] is False
        bare = (
            await _request(
                reader,
                writer,
                "plan-bare",
                "slash_run",
                {"session_id": sid, "text": "/plan"},
            )
        )[-1]["result"]
        assert bare == {
            "kind": "output",
            "text": "plan mode: on (read-only tools; deliver the plan as your answer)",
        }
        assert (
            await _request(
                reader,
                writer,
                "plan-bare-settings",
                "session_settings",
                {"session_id": sid},
            )
        )[-1]["result"]["plan_mode"] is True
        await _request(
            reader,
            writer,
            "plan-off",
            "slash_run",
            {"session_id": sid, "text": "/plan off"},
        )
        enabled = (
            await _request(
                reader,
                writer,
                "plan-on",
                "slash_run",
                {"session_id": sid, "text": "/plan on"},
            )
        )[-1]["result"]
        assert enabled == {
            "kind": "output",
            "text": "plan mode: on (read-only tools; deliver the plan as your answer)",
        }
        prompt = (
            await _request(
                reader,
                writer,
                "plan-prompt",
                "slash_run",
                {"session_id": sid, "text": "/plan write a plan"},
            )
        )[-1]["result"]
        assert prompt["kind"] == "model_input"
        assert prompt["text"] == "write a plan"
        implemented = (
            await _request(
                reader,
                writer,
                "implement",
                "slash_run",
                {"session_id": sid, "text": "/implement"},
            )
        )[-1]["result"]
        assert implemented["kind"] == "model_input"
        assert implemented["text"] == "implement the plan you proposed above"
        assert (
            await _request(
                reader,
                writer,
                "plan-settings-2",
                "session_settings",
                {"session_id": sid},
            )
        )[-1]["result"]["plan_mode"] is False

        documented_kinds = set(
            re.findall(
                r"^  - `([a-z_]+)`: ",
                (Path(__file__).parents[1] / "docs" / "serve-protocol.md").read_text(),
                re.MULTILINE,
            )
        )
        for number, name in enumerate(runnable_by_name, 10):
            response = (
                await _request(
                    reader,
                    writer,
                    number,
                    "slash_run",
                    {
                        "session_id": sid,
                        "text": f"/{name}",
                    },
                )
            )[-1]
            assert "result" in response, (name, response)
            result = response["result"]
            assert result["kind"] in documented_kinds, (name, result)
            assert result["kind"] not in {"client_only", "error", "unknown"}, (
                name,
                result,
            )
            assert "unsupported" not in str(result).lower()

        for number, name in enumerate(unavailable, 100):
            result = (
                await _request(
                    reader,
                    writer,
                    number,
                    "slash_run",
                    {"session_id": sid, "text": f"/{name}"},
                )
            )[-1]["result"]
            assert result["kind"] in documented_kinds, (name, result)
            assert result == {"kind": "client_only", "name": name}

        help_result = (
            await _request(
                reader,
                writer,
                "help",
                "slash_run",
                {"session_id": sid, "text": "/help"},
            )
        )[-1]["result"]
        assert "/status" in help_result["text"]
        assert "/keys" not in help_result["text"]

        model_with_name = (
            await _request(
                reader,
                writer,
                "model-with-name",
                "slash_run",
                {"session_id": sid, "text": "/model not-a-real-model"},
            )
        )[-1]["result"]
        assert model_with_name["kind"] == "output"
        assert "unsupported" not in str(model_with_name).lower()

        mcp_arguments = {
            "status": "",
            "auth": "live",
            "logout": "live",
            "add": "added --stdio missing-command",
            "remove": "added",
            "enable": "live",
            "disable": "live",
            "trust": "live",
            "untrust": "live",
        }
        assert set(mcp_arguments) == set(_SERVE_MCP_VERBS)
        registered_kinds = {kind.value for kind in SlashResultKindDescriptor}
        for number, verb in enumerate(_SERVE_MCP_VERBS, 200):
            result = (
                await _request(
                    reader,
                    writer,
                    number,
                    "slash_run",
                    {
                        "session_id": sid,
                        "text": f"/mcp {verb} {mcp_arguments[verb]}".rstrip(),
                    },
                )
            )[-1]["result"]
            assert result["kind"] in registered_kinds, (verb, result)
            assert result["kind"] in documented_kinds, (verb, result)
            assert result["kind"] == "output", (verb, result)

        credential_file = token_store_path("oauth", tmp_path / "home")
        credential_file.parent.mkdir(parents=True, exist_ok=True)
        credential_file.write_text("{broken")
        credential_error = (
            await _request(
                reader,
                writer,
                "mcp-structured-error",
                "slash_run",
                {"session_id": sid, "text": "/mcp logout oauth"},
            )
        )[-1]["result"]
        assert credential_error["kind"] in registered_kinds
        assert credential_error["kind"] in documented_kinds
        assert credential_error["credential_store_error"]["code"] == (
            "mcp_credential_store"
        )

        invalid = (
            await _request(
                reader,
                writer,
                "invalid",
                "slash_list",
                {"session_id": sid, "include_unavailable": "yes"},
            )
        )[-1]["error"]
        assert invalid["code"] == -32602
        wrong_session = (
            await _request(
                reader, writer, "wrong", "slash_list", {"session_id": "other"}
            )
        )[-1]["error"]
        assert wrong_session["code"] == -32003
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize(
    "text",
    [
        "/tmp",
        "/tmp is full",
        "/Users/henry/x.py is broken",
        "/this is pasted prose\nsecond line",
        "//foo",
    ],
)
@pytest.mark.asyncio
async def test_serve_slash_run_keeps_slash_like_model_text(
    tmp_path: Path, text: str
) -> None:
    server = ZetaServer(home=tmp_path / "home", cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        result = (
            await _request(
                reader,
                writer,
                "slash-model-text",
                "slash_run",
                {"session_id": sid, "text": text},
            )
        )[-1]["result"]
        name = text.split("\n", 1)[0][1:].split(maxsplit=1)[0]
        assert result == {"kind": "unknown", "name": name}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_plan_prompt_returns_opaque_input_id(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path / "home", port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        hello = (
            await _request(
                reader,
                writer,
                "hello",
                "hello",
                {"protocol_version": "1.1", "features": ["model_input_ids"]},
            )
        )[-1]["result"]
        assert "model_input_ids" in hello["capabilities"]["features"]
        sid = (
            await _request(reader, writer, "new", "new_session", {"provider": "codex"})
        )[-1]["result"]["session"]["session_id"]
        await _request(
            reader, writer, "on", "slash_run", {"session_id": sid, "text": "/plan on"}
        )
        result = (
            await _request(
                reader,
                writer,
                "prompt",
                "slash_run",
                {"session_id": sid, "text": "/plan write a plan"},
            )
        )[-1]["result"]
        assert result["kind"] == "model_input"
        assert result["input_id"]
        assert "text" not in result
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_does_not_advertise_or_run_tui_approval_commands(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        run_result = (
            await _request(
                reader,
                writer,
                "run",
                "slash_run",
                {"session_id": sid, "text": "/approve"},
            )
        )[-1]["result"]
        list_result = (
            await _request(reader, writer, "list", "slash_list", {"session_id": sid})
        )[-1]["result"]

        assert run_result == {"kind": "client_only", "name": "approve"}
        assert {entry["name"] for entry in list_result["commands"]}.isdisjoint(
            {"approve", "deny"}
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_slash_memory_accept(tmp_path: Path) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    registry = __import__(
        "zeta.project_registry", fromlist=["ProjectRegistry"]
    ).ProjectRegistry(home / "projects")

    def seed():
        seeded = registry.create_project("demo", "scope", project)
        registry.initialize_memory(seeded.project_id)
        snapshot = registry.memory_snapshot(seeded.project_id)
        registry.compare_and_swap_memory(
            seeded.project_id,
            expected_digest=snapshot.digest,
            updates={"state.md": "automatic\n"},
            provenance={"session_id": "s", "seq_start": 1, "seq_end": 1},
        )
        return seeded

    seeded = await asyncio.to_thread(seed)
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        result = (
            await _request(
                reader,
                writer,
                "memory-accept",
                "slash_run",
                {"session_id": sid, "text": "/memory accept state.md"},
            )
        )[-1]["result"]
        assert result == {"kind": "output", "text": "memory accepted: state.md"}
        log = await asyncio.to_thread(registry.memory_log, seeded.project_id)
        assert log[-1]["provenance"] == {"accepted_by": "user"}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_memory_command_parity_tui_and_serve() -> None:
    from types import SimpleNamespace

    from zeta.tui.slash_handlers import SlashHandlerMixin

    class Registry:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []
            self.memory_transactions = SimpleNamespace(
                read=lambda project_id: SimpleNamespace(format=1)
            )

        def ensure_memory_supported(self, project_id: str) -> None:
            self.calls.append(("format", project_id))

        def memory_format(self, project_id: str) -> int:
            self.calls.append(("format-version", project_id))
            return 1

        def memory_log(
            self, project_id: str, *, limit: int = 100
        ) -> list[dict[str, object]]:
            self.calls.append(("log", project_id))
            return [{"version": "v1", "kind": "update"}]

        def undo_memory(self, project_id: str) -> list[tuple[str, str]]:
            self.calls.append(("undo", project_id))
            return [("state.md", "old")]

        def accept_memory(self, project_id: str, name: str) -> list[tuple[str, str]]:
            self.calls.append(("accept", f"{project_id}:{name}"))
            return [(name, "accepted")]

    tui_registry = Registry()
    tui = SimpleNamespace(
        loop=SimpleNamespace(
            project_registry=tui_registry,
            session_metadata=SimpleNamespace(project_id="p"),
        )
    )
    runtime = SimpleNamespace(
        metadata=SimpleNamespace(project_id="p"),
        manager=SimpleNamespace(project_registry=Registry()),
    )
    tui_outputs = [
        await SlashHandlerMixin.slash_memory(tui, command)
        for command in ("log", "undo", "accept state.md")
    ]
    serve_outputs = [
        await ServerSlashSession(runtime).slash_memory(command)
        for command in ("log", "undo", "accept state.md")
    ]
    assert tui_outputs == serve_outputs
    assert tui_registry.calls == runtime.manager.project_registry.calls


@pytest.mark.asyncio
async def test_slash_status_uses_live_hooks_usage_and_cost_over_real_transport(
    tmp_path: Path,
) -> None:
    from zeta.tui.app import _status_card_lines

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "hooks.toml").write_text(
        '[[hook]]\nevent = "stop"\ncommand = "true"\n', encoding="utf-8"
    )
    backend = FakeBackend(
        [
            ScriptedTurn(
                [TextContent("done")],
                usage={"input_tokens": 100, "output_tokens": 50},
            )
        ]
    )
    server = ZetaServer(
        home=home,
        cwd=_seed_slash_fixtures(tmp_path),
        port=0,
        provider="codex",
        model="gpt-5.6-luna",
        allow_hooks=True,
        backend_factory=lambda provider, model, home: (
            backend,
            model or "gpt-5.6-luna",
        ),
    )
    reader, writer, sid = await _ready_extensions(server)
    try:
        await _request(reader, writer, "send", "send", {"text": "hello"})
        await _event(reader, "usage")
        await _event(reader, "turn_end")

        result = (
            await _request(
                reader,
                writer,
                "status",
                "slash_run",
                {"session_id": sid, "text": "/status"},
            )
        )[-1]["result"]
        assert result["kind"] == "output"
        serve_text = result["text"]
        assert "hooks: stop: true" in serve_text
        assert "cache_hit_trend: 1:0%" in serve_text
        assert "estimated_cost_usd: $" in serve_text
        assert "estimated_cost_usd: unavailable" not in serve_text

        tui_lines = _status_card_lines(
            ServerSlashSession(server.controllers.attached().runtime).slash_status()
        )
        tui_text = "\n".join(
            "".join(text for _style, text in line) for line in tui_lines
        )
        for line in (
            "hooks: stop: true",
            "  cache_hit_trend: 1:0%",
            next(
                line
                for line in serve_text.splitlines()
                if line.startswith("  estimated_cost_usd: $")
            ),
        ):
            assert line in tui_text
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_slash_status_transcript_work_does_not_block_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    observer_reader, observer_writer = await open_serve_tcp(server)
    entered = threading.Event()
    release = threading.Event()
    worker_completed = threading.Event()
    worker_errors: list[BaseException] = []
    request_task: asyncio.Task[None] | None = None

    def capture_worker_error(args: threading.ExceptHookArgs) -> None:
        worker_errors.append(args.exc_value)

    monkeypatch.setattr(threading, "excepthook", capture_worker_error)
    assert server.connections is not None
    loop = server.connections.loop
    call_soon_threadsafe = loop.call_soon_threadsafe

    def track_read_completion(
        callback: Callable[..., object], *args: object
    ) -> asyncio.Handle:
        try:
            return call_soon_threadsafe(callback, *args)
        finally:
            if type(callback).__qualname__ == "_Handoff":
                worker_completed.set()

    monkeypatch.setattr(loop, "call_soon_threadsafe", track_read_completion)
    try:
        await _request(
            observer_reader,
            observer_writer,
            "observer-hello",
            "hello",
            {
                "protocol_version": "1.2",
                "role": "observer",
                "features": ["serve_observers", "ping"],
            },
        )
        assert server.controllers.attached().runtime.loop is not None
        store = server.controllers.attached().runtime.loop.store
        sources = store.append_many(
            (
                "message",
                {
                    "message": Message(
                        MessageRole.ASSISTANT, [TextContent("source")]
                    ).to_dict()
                },
            )
            for _ in range(1_000)
        )
        store.append_compaction_marker("summary", sources[0].seq, sources[-1].seq)
        original_counter = server.controllers.attached().runtime.loop.context_assembler.token_counter

        def blocked_counter(message: Message) -> int:
            entered.set()
            assert release.wait(30), "status transcript worker was not released"
            return original_counter(message)

        # test-contract: seam hold the real synchronous transcript projection
        monkeypatch.setattr(
            core_slash,
            "compaction_history",
            lambda entries, _counter: original_history(entries, blocked_counter),
        )
        probe_ready = threading.Event()
        probe_frames: list[dict[str, Any]] = []
        probe_errors: list[BaseException] = []

        def probe_while_blocked() -> None:
            try:
                with socket.create_connection(("127.0.0.1", server.port)) as probe:
                    probe.settimeout(10)
                    with probe.makefile("rwb") as stream:
                        # test-contract: transport synchronous socket probe from another thread
                        stream.write(
                            b'{"jsonrpc":"2.0","id":"probe-hello","method":"hello",'
                            b'"params":{"protocol_version":"1.2","role":"observer",'
                            b'"token":'
                            + json.dumps(tcp_token(server.home, server.port)).encode()
                            + b',"features":["serve_observers","ping"]}}\n'
                        )
                        stream.flush()
                        probe_frames.append(json.loads(stream.readline()))
                        probe_ready.set()
                        if not entered.wait(10):
                            raise AssertionError(
                                "status transcript worker did not start"
                            )
                        stream.write(
                            b'{"jsonrpc":"2.0","id":"live","method":"status",'
                            b'"params":{}}\n'
                        )
                        stream.flush()
                        probe_frames.append(json.loads(stream.readline()))
            except (OSError, ValueError, AssertionError) as exc:
                probe_errors.append(exc)
            finally:
                probe_ready.set()
                release.set()

        probe_thread = threading.Thread(target=probe_while_blocked)
        probe_thread.start()
        assert await asyncio.to_thread(probe_ready.wait, 10)
        assert not probe_errors

        writer.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "blocked-status",
                    "method": "slash_run",
                    "params": {"session_id": sid, "text": "/status"},
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()
        await asyncio.to_thread(probe_thread.join, 20)
        assert not probe_thread.is_alive()
        assert not probe_errors
        assert probe_frames[-1]["id"] == "live"

        status = await _read(reader)
        assert status["id"] == "blocked-status"
        assert status["result"]["kind"] == "output"

        entered.clear()
        release.clear()
        worker_completed.clear()
        writer.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "cancelled-status",
                    "method": "slash_run",
                    "params": {"session_id": sid, "text": "/status"},
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()
        assert await asyncio.to_thread(entered.wait, 10)

        client = next(iter(server.connections.clients()), None)
        assert client is not None
        request_task = client._run_task
        assert request_task is not None
        request_task.cancel()
        # A cancelled /status waits for its started worker before it re-raises,
        # so release the worker before awaiting the cancelled request.
        release.set()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(request_task, 10)
        assert await asyncio.to_thread(worker_completed.wait, 10)
        assert not worker_errors
        frames = await _frames_until_eof(reader)
        assert not any(
            frame.get("id") == "cancelled-status"
            or frame.get("params", {}).get("event") is not None
            for frame in frames
        )
        assert (await _request(observer_reader, observer_writer, "after", "ping"))[-1][
            "id"
        ] == "after"
    finally:
        release.set()
        if request_task is not None and not request_task.done():
            request_task.cancel()
        await close_serve(server, observer_writer)


@pytest.mark.parametrize("read_state", ["running", "queued"])
async def test_serve_close_settles_slash_status_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_state: str
) -> None:
    """A slash /status read that is running or queued ends when serve closes."""

    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    _reader, writer, sid = await _ready_extensions(server)
    release = threading.Event()
    held: list[threading.Event] = []
    workers: list[threading.Thread] = []
    worker_errors: list[BaseException] = []
    status_entered = threading.Event()
    slash_read_queued = asyncio.Event()
    occupiers: list[asyncio.Task[object]] = []
    request_task: asyncio.Task[None] | None = None
    closed = False
    monkeypatch.setattr(
        threading, "excepthook", lambda args: worker_errors.append(args.exc_value)
    )

    def hold_worker(entered: threading.Event) -> object:
        workers.append(threading.current_thread())
        entered.set()
        assert release.wait(30), "read worker was not released"
        return None

    assert server.controllers.attached().runtime.loop is not None
    store = server.controllers.attached().runtime.loop.store
    source = store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("source")])
    )
    store.append_compaction_marker("summary", source.seq, source.seq)
    original_counter = server.controllers.attached().runtime.loop.context_assembler.token_counter

    def blocked_counter(message: Message) -> int:
        if not status_entered.is_set():
            hold_worker(status_entered)
        return original_counter(message)

    # test-contract: seam hold the real synchronous transcript projection
    monkeypatch.setattr(
        core_slash,
        "compaction_history",
        lambda entries, _counter: original_history(entries, blocked_counter),
    )
    registry = server.connections
    assert registry is not None
    run_blocking = registry.run_blocking

    async def track_slash_read(job: Callable[[], object]) -> object:
        # Waiters run only after this task yields, which is after the enqueue.
        slash_read_queued.set()
        return await run_blocking(job)

    try:
        if read_state == "queued":
            # Occupy both serve read workers so the /status read stays queued.
            for _ in range(2):
                entered = threading.Event()
                held.append(entered)
                occupiers.append(
                    asyncio.create_task(
                        run_blocking(lambda entered=entered: hold_worker(entered))
                    )
                )
            for entered in held:
                assert await asyncio.to_thread(entered.wait, 10)
        monkeypatch.setattr(registry, "run_blocking", track_slash_read)
        writer.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "closing-status",
                    "method": "slash_run",
                    "params": {"session_id": sid, "text": "/status"},
                }
            ).encode()
            + b"\n"
        )
        await writer.drain()
        await await_or_fail(slash_read_queued.wait(), what="/status read submission")
        if read_state == "running":
            assert await asyncio.to_thread(status_entered.wait, 10)
        client = next(iter(server.connections.clients()), None)
        assert client is not None
        request_task = client._run_task
        assert request_task is not None

        await await_or_fail(server.close(), what="server close")
        # The workers are still held: only the registry close can end these.
        await await_or_fail(
            asyncio.gather(request_task, *occupiers, return_exceptions=True),
            what=f"{read_state} /status request after server close",
        )
        assert request_task.cancelled()
        assert all(task.cancelled() for task in occupiers)
        assert server.connections is None
        closed = True

        release.set()
        for worker in workers:
            await asyncio.to_thread(worker.join, 10)
            assert not worker.is_alive(), f"{worker.name} did not exit"
        assert not worker_errors
        # A queued read that close dropped never starts after the release.
        assert status_entered.is_set() == (read_state == "running")
    finally:
        release.set()
        for task in (request_task, *occupiers):
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await asyncio.wait_for(task, 10)
        if not closed:
            await asyncio.wait_for(server.close(), 10)
        writer.close()
        with suppress(Exception):
            await asyncio.wait_for(writer.wait_closed(), 10)


@pytest.mark.parametrize("with_fact_floor", [False, True])
async def test_slash_status_maps_compaction_with_or_without_fact_floor(
    tmp_path: Path, with_fact_floor: bool
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        assert server.controllers.attached().runtime.loop is not None
        store = server.controllers.attached().runtime.loop.store
        source = store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent("source")])
        )
        aggregate = {
            "fact": {"type": "pr", "pr": 7},
            "first_seq": source.seq,
            "last_seq": source.seq,
            "value_rank": [source.seq, 0],
        }
        store.append_compaction_marker(
            "summary",
            source.seq,
            source.seq,
            kind="evict",
            view=[
                {
                    "seq": source.seq,
                    "message": Message(
                        MessageRole.ASSISTANT, [TextContent("receipt")]
                    ).to_dict(),
                }
            ],
            fact_floor=(
                {"version": 1, "oldest": [aggregate], "newest": [aggregate]}
                if with_fact_floor
                else None
            ),
        )

        result = (
            await _request(
                reader,
                writer,
                "status",
                "slash_run",
                {"session_id": sid, "text": "/status"},
            )
        )[-1]["result"]

        assert result["kind"] == "output"
        assert "compaction_history:\n  turn 1: 1 entries" in result["text"]
        assert "retained typed facts" not in result["text"]
    finally:
        await close_serve(server, writer)


async def test_serve_project_init_runs_discovery_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import project_context

    loop_thread = threading.get_ident()
    discovery_threads: list[int] = []
    run_discovery_git = project_context._run_discovery_git

    def record_discovery(*args, **kwargs):
        discovery_threads.append(threading.get_ident())
        return run_discovery_git(*args, **kwargs)

    # test-contract: seam observe the real Git subprocess seam through socket RPC
    monkeypatch.setattr(project_context, "_run_discovery_git", record_discovery)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    server = ZetaServer(
        home=tmp_path / "home",
        cwd=workspace,
        port=0,
        provider="codex",
    )
    reader, writer, sid = await _ready_extensions(server)
    discovery_threads.clear()
    try:
        response = (
            await _request(
                reader,
                writer,
                "project-init",
                "slash_run",
                {"session_id": sid, "text": "/project init"},
            )
        )[-1]

        project_id = server.controllers.attached().runtime.metadata.project_id
        assert project_id is not None
        assert response["result"] == {
            "kind": "output",
            "text": (
                f"project: workspace ({project_id})\n"
                f"root: {workspace.resolve()}\n"
                "memory: brief, decisions, state, backlog, changelog"
            ),
        }
        assert discovery_threads
        assert all(thread_id != loop_thread for thread_id in discovery_threads)
    finally:
        await close_serve(server, writer)


async def test_slash_run_dispatches_scope_floor(tmp_path: Path) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)

    async def run(text: str) -> dict:
        return (
            await _request(
                reader,
                writer,
                text,
                "slash_run",
                {"session_id": sid, "text": text},
            )
        )[-1]

    try:
        # /status returns a composed notice.
        result = (await run("/status"))["result"]
        assert result["kind"] == "output"
        assert "session_id:" in result["text"]

        # /help enumerates commands so a frontend client can show the same catalog inline.
        result = (await run("/help"))["result"]
        assert result["kind"] == "output"
        assert "/status" in result["text"]

        # /init inside a project returns a model prompt (no args allowed).
        result = (await run("/init"))["result"]
        assert result["kind"] == "model_input"
        assert result["text"]

        # /model without arguments reports the current model.
        result = (await run("/model"))["result"]
        assert result == {
            "kind": "output",
            "text": f"model: {server.controllers.attached().runtime.model} (open Settings to switch)",
        }

        # /model switching applies through the shared settings path.
        result = (await run("/model gpt-5.6-sol"))["result"]
        assert result == {"kind": "output", "text": "model: gpt-5.6-sol"}
        assert server.controllers.attached().runtime.model == "gpt-5.6-sol"

        result = (await run("/vim off"))["result"]
        assert result == {"kind": "output", "text": "vim mode: off"}
        assert server.controllers.attached().runtime.metadata.vim_mode is False
        result = (await run("/vim toggle"))["result"]
        assert result == {"kind": "output", "text": "vim mode: on"}
        assert server.controllers.attached().runtime.metadata.vim_mode is True

        # /compact is safe on an empty conversation; it reports nothing to compact.
        result = (await run("/compact"))["result"]
        assert result["kind"] == "output"

        # Prompt macros return model input, not chat text.
        result = (await run("/hi Henry"))["result"]
        assert result == {
            "kind": "model_input",
            "text": "Say hi to Henry",
            "display_text": "/hi Henry",
            "origin": "slash_expansion",
        }

        # A named skill loads and returns its prompt body as model input so a
        # frontend client can send it up the shared send path. The test seeds a
        # `~/.zeta/skills/greet` skill in `_seed_slash_fixtures` — this is
        # the real skill seam the earlier version of the test never touched.
        result = (await run("/greet"))["result"]
        assert result["kind"] == "model_input"
        assert "Say hi like you mean it" in result["text"]

        # Client-only commands report themselves so the frontend client can dispatch locally.
        result = (await run("/theme"))["result"]
        assert result == {"kind": "client_only", "name": "theme"}

        result = (await run("/fork"))["result"]
        assert result == {"kind": "client_only", "name": "fork"}

        # Unknown slash-safe commands return a visible error, never model input.
        result = (await run("/statu"))["result"]
        assert result == {
            "kind": "error",
            "text": (
                "unknown command /statu. type // to send it as text. "
                "did you mean /status?"
            ),
        }
        # Paths remain unhandled by the shared slash dispatcher.
        result = (await run("/Users/henry/x"))["result"]
        assert result["kind"] == "unknown"

        # Text that does not start with `/` is a shape error, not a passthrough.
        error = (await run("hello"))["error"]
        assert error["code"] == -32602
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_resume_slash_list_shows_skill_parse_notice(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        lambda: manager.create(
            provider="codex",
            model="offline",
            cwd=tmp_path,
            system_prompt="preserved prompt",
            skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(),
            prompt_recipe=None,
            auto_project=False,
        )
    )
    session_id = opened.metadata.session_id
    opened.store.close()
    malformed = home / "skills" / "broken" / "SKILL.md"
    malformed.parent.mkdir(parents=True)
    malformed.write_text("not frontmatter", encoding="utf-8")
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.0", "client_version": "1.1"},
        )
        await _request(reader, writer, 2, "resume", {"session_id": session_id})
        result = (
            await _request(
                reader,
                writer,
                3,
                "slash_list",
                {"session_id": session_id},
            )
        )[-1]["result"]

        assert any(
            str(malformed) in notice and "missing YAML frontmatter" in notice
            for notice in result["notices"]
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_slash_extensions_reject_legacy_clients(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        for method in ("slash_list", "slash_run"):
            error = (
                await _request(
                    reader,
                    writer,
                    method,
                    method,
                    {"session_id": "any", "text": "/status"},
                )
            )[-1]["error"]
            assert error["code"] == -32601
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_accounts_label_command(tmp_path: Path) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        result = (
            await _request(
                reader,
                writer,
                "accounts-label",
                "slash_run",
                {
                    "session_id": sid,
                    "text": "/accounts rename codex:work henry",
                },
            )
        )[-1]["result"]
        assert result == {
            "kind": "output",
            "text": "renamed codex:work to codex:henry",
        }
        assert (
            await asyncio.to_thread(
                AccountStore(home).resolve_reference, "codex", "henry"
            )
            == account
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_accounts_slash_marks_missing_credentials_unavailable(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    current = AccountId("codex", "current")
    missing = AccountId("codex", "missing")
    for account in (current, missing):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    AccountStore(home).credential_path(missing).unlink()
    await asyncio.to_thread(AccountStore(home).set_default, current)
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        result = (
            await _request(
                reader,
                writer,
                "accounts-list",
                "slash_run",
                {"session_id": sid, "text": "/accounts"},
            )
        )[-1]["result"]
        assert result["kind"] == "output"
        assert "codex:missing  unavailable: credentials missing" in result["text"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_account_logout_runs_store_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    current = AccountId("codex", "current")
    removed = AccountId("codex", "removed")
    for account in (current, removed):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, current)
    logout = AccountStore.logout
    off_loop_calls = 0

    def checked_logout(store: AccountStore, account: AccountId, *, sessions_root: Path):
        nonlocal off_loop_calls
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        off_loop_calls += 1
        return logout(store, account, sessions_root=sessions_root)

    monkeypatch.setattr(AccountStore, "logout", checked_logout)
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        reply = (
            await _request(
                reader,
                writer,
                "accounts-logout",
                "account_logout",
                {"session_id": sid, "account": "codex:removed"},
            )
        )[-1]
        assert "result" in reply, reply
        result = reply["result"]
        assert result == {
            "account": "codex:removed",
            "message": "logged out codex:removed",
        }
        assert off_loop_calls == 1
        assert not await asyncio.to_thread(AccountStore(home).contains, removed)
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_account_list_runs_store_off_loop_and_includes_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    store = AccountStore(home)
    missing = AccountId("anthropic", "missing")
    await asyncio.to_thread(
        named_account_credentials(home, "anthropic", "missing").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    store.credential_path(missing).unlink()
    await asyncio.to_thread(
        store._write_usage_bytes,
        account,
        json.dumps(
            {
                "version": 1,
                "captured_at": "2026-10-22T12:00:00Z",
                "source": "usage_endpoint",
                "windows": [
                    {
                        "kind": "primary",
                        "used_percent": 6.0,
                        "window_minutes": 10080,
                        "resets_at": "2026-10-29T03:24:45Z",
                    }
                ],
                "last_attempt_at": "2026-10-22T12:00:00Z",
                "last_error": "internal refresh error; retry or restart zeta",
            }
        ).encode(),
    )
    refreshed = False

    async def refresh_stale(self):
        nonlocal refreshed
        refreshed = True
        return {}

    monkeypatch.setattr(AccountUsage, "refresh_stale", refresh_stale)
    list_display = AccountStore.list_display
    off_loop_reads = 0

    def checked_list_display(account_store: AccountStore):
        nonlocal off_loop_reads
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        off_loop_reads += 1
        return list_display(account_store)

    monkeypatch.setattr(AccountStore, "list_display", checked_list_display)
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        listed = (
            await _request(
                reader,
                writer,
                "accounts-list",
                "account_list",
                {"session_id": sid},
            )
        )[-1]["result"]
        rows = {row["account"]: row for row in listed["accounts"]}
        row = rows["codex:work"]
        assert row["available"] is True
        assert row["current"] is True
        assert row["default"] is True
        assert rows["anthropic:missing"]["available"] is False
        assert row["usage"]["error"] == "internal refresh error; retry or restart zeta"
        assert row["usage"]["snapshot"]["windows"] == [
            {
                "kind": "primary",
                "used_percent": 6.0,
                "window_minutes": 10080,
                "resets_at": "2026-10-29T03:24:45Z",
            }
        ]

        refreshed_list = (
            await _request(
                reader,
                writer,
                "accounts-refresh",
                "account_refresh",
                {"session_id": sid},
            )
        )[-1]["result"]
        assert refreshed
        assert refreshed_list == listed

        status = (
            await _request(
                reader,
                writer,
                "accounts-status",
                "slash_run",
                {"session_id": sid, "text": "/status"},
            )
        )[-1]["result"]["text"]
        assert "unavailable_accounts: anthropic:missing" in status.splitlines()
        assert off_loop_reads == 3
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_account_refresh_reports_busy_lifecycle_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    monkeypatch.setattr("zeta.accounts.store.OAUTH_REFRESH_TIMEOUT_SECONDS", 0)
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    locked = threading.Event()
    release = threading.Event()

    def hold_lifecycle_lock() -> None:
        with AccountStore(home).lifecycle_guard(account):
            locked.set()
            release.wait(10)

    holder = threading.Thread(target=hold_lifecycle_lock)
    holder.start()
    assert locked.wait(1)
    try:
        refreshed = (
            await _request(
                reader,
                writer,
                "accounts-refresh-busy",
                "account_refresh",
                {"session_id": sid},
            )
        )[-1]["result"]
        assert refreshed["accounts"][0]["usage"]["error"] == (
            "account busy; retry after the other account operation finishes"
        )
    finally:
        release.set()
        holder.join(10)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_accounts_panel_does_not_block_on_held_lifecycle_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    account = AccountId("codex", "work")
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "work").save,
        OAuthTokens("access", "refresh", 9_999_999_999),
    )
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    locked = threading.Event()
    release = threading.Event()

    def hold_lifecycle_lock() -> None:
        with AccountStore(home).lifecycle_guard(account):
            locked.set()
            release.wait(30)

    holder = threading.Thread(target=hold_lifecycle_lock)
    holder.start()
    assert locked.wait(10)
    publisher_waiting = threading.Event()
    original_lifecycle_guard = AccountStore._lifecycle_guard

    @contextmanager
    def waiting_lifecycle_guard(store, home_fd, guarded_account, *, wait=True):
        publisher_waiting.set()
        with original_lifecycle_guard(store, home_fd, guarded_account, wait=wait):
            yield

    # test-contract: seam no public seam exposes the account lifecycle guard
    monkeypatch.setattr(AccountStore, "_lifecycle_guard", waiting_lifecycle_guard)
    publisher_errors: list[BaseException] = []

    def publish_credentials() -> None:
        try:
            named_account_credentials(home, "codex", "work").save(
                OAuthTokens("new-access", "new-refresh", 9_999_999_999)
            )
        except BaseException as exc:  # noqa: BLE001 - assert the thread outcome below
            publisher_errors.append(exc)

    publisher = threading.Thread(target=publish_credentials)
    publisher.start()
    assert publisher_waiting.wait(10)
    try:
        response = await asyncio.wait_for(
            _request(
                reader,
                writer,
                "accounts-list",
                "slash_run",
                {"session_id": sid, "text": "/accounts"},
            ),
            10,
        )
        assert response[-1]["result"]["kind"] == "output"
        assert not release.is_set()
        assert holder.is_alive()
        assert publisher.is_alive()
    finally:
        release.set()
        await asyncio.to_thread(holder.join, 10)
        await asyncio.to_thread(publisher.join, 10)
        await close_serve(server, writer)

    assert not holder.is_alive()
    assert not publisher.is_alive()
    assert publisher_errors == []
    assert await asyncio.wait_for(
        asyncio.to_thread(
            named_account_credentials(home, "codex", "work").read,
        ),
        10,
    ) == OAuthTokens("new-access", "new-refresh", 9_999_999_999)


@pytest.mark.asyncio
async def test_slash_run_guards_mutations_while_approvals_pending(
    tmp_path: Path,
) -> None:
    """`/compact` and `/model <name>` must fire ``require_mutable`` before
    dispatching. Otherwise a mutation lands while the loop is idle but the
    store still holds an outstanding tool call — the same seam every other
    mutation RPC guards with the exact same check."""

    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="offline", cwd=tmp_path)
    )
    # Seed one outstanding tool call so ``pending_requests()`` returns it
    # even though no turn task is running — this is the scenario the fix
    # closes: _require_idle passes, require_mutable must not.
    call = ToolCall("guarded-call", "read", {"path": str(tmp_path / "input")})
    opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        [(call.id, call)],
    )
    opened.store.close()
    server = ZetaServer(
        home=tmp_path,
        provider="codex",
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(
            reader, writer, 2, "resume", {"session_id": opened.metadata.session_id}
        )
        sid = opened.metadata.session_id

        async def run(rid: object, text: str) -> dict:
            return (
                await _request(
                    reader, writer, rid, "slash_run", {"session_id": sid, "text": text}
                )
            )[-1]

        # Read-only commands remain dispatchable — the guard only trips
        # mutating built-ins so `/status` still returns while an approval
        # is pending.
        assert (await run(3, "/status"))["result"]["kind"] == "output"
        vim_status = (await run("vim-read", "/vim"))["result"]
        assert vim_status == {
            "kind": "output",
            "text": f"vim mode: {'on' if server.controllers.attached().runtime.metadata.vim_mode else 'off'}",
        }
        # An unknown `/vim` argument is read-only, even while approval is pending.
        assert (await run("vim-invalid", "/vim bogus"))["result"] == {
            "kind": "output",
            "text": "vim mode unchanged: use /vim on, /vim off, or /vim toggle",
        }
        assert server.controllers.attached().runtime.metadata.vim_mode is True
        # `/compact` mutates the context store — must reject.
        assert (await run(4, "/compact"))["error"]["code"] == -32004
        # `/model` with args mutates settings — must reject.
        assert (await run(5, "/model gpt-5.6-sol"))["error"]["code"] == -32004
        # MCP config commands mutate shared config — must reject.
        assert (await run("mcp-disable", "/mcp disable example"))["error"][
            "code"
        ] == -32004
        # `/project init` mutates the session association — must reject.
        assert (await run("project-init", "/project init"))["error"]["code"] == -32004
        # `/model` with no args is read-only and bypasses the mutation guard.
        assert (await run(6, "/model"))["result"] == {
            "kind": "output",
            "text": f"model: {server.controllers.attached().runtime.model} (open Settings to switch)",
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_slash_run_during_running_turn_applies_busy_policy(
    tmp_path: Path,
) -> None:
    from tests.support.server_backend import ServerFakeBackend
    from zeta.protocol.types import StreamEventType

    await asyncio.to_thread(
        subprocess.run,
        ["git", "init", "--quiet", str(tmp_path)],
        check=True,
        capture_output=True,
    )
    started = asyncio.Event()
    release = asyncio.Event()

    class PausedBackend(ServerFakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            # the busy turn is cancelled at release.wait(); closing the inner
            # run then cancels and awaits its attempt producer.
            inner = super().complete(messages, tool_schemas, control=completion_control())
            async with aclosing(inner):
                async for event in inner:
                    yield event
                    if event.type == StreamEventType.MESSAGE_UPDATE:
                        started.set()
                        # test-contract: seam the whole serve journey owns the hang guard
                        await release.wait()

    server = ZetaServer(
        home=tmp_path,
        cwd=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda *_args: (PausedBackend(delay=0), "offline"),
    )

    async def exercise_busy_policy() -> None:
        reader, writer, sid = await _ready_extensions(server)
        try:
            await _request(reader, writer, 3, "send", {"text": "slow"})
            await asyncio.wait_for(started.wait(), TIMEOUT)
            fixture = Path(__file__).parent / "fixtures" / "serve_slash_busy_wire_pin.jsonl"
            rows = [
                json.loads(line)
                for line in fixture.read_text().splitlines()
                if line and not line.startswith("#")
            ]
            # These rows are explicit because the base fixture was captured before
            # /plan was a serve command and must never be captured from the head.
            rows.extend(
                [
                    {"text": "/plan", "error_code": -32004},
                    {"text": "/plan on", "error_code": -32004},
                    {"text": "/plan write a plan", "error_code": -32004},
                    {"text": "/implement", "error_code": -32004},
                ]
            )
            before = (
                await _request(
                    reader, writer, "before-plan", "session_settings", {"session_id": sid}
                )
            )[-1]["result"]["plan_mode"]
            for request_id, row in enumerate(rows, start=4):
                text = row["text"]
                response = await _request(
                    reader,
                    writer,
                    request_id,
                    "slash_run",
                    {"session_id": sid, "text": text},
                )
                message = response[-1]
                if text == "/plan":
                    after = (
                        await _request(
                            reader,
                            writer,
                            "after-plan",
                            "session_settings",
                            {"session_id": sid},
                        )
                    )[-1]["result"]["plan_mode"]
                    assert after is before
                if "result" in row:
                    assert "result" in message and "error" not in message, message
                    assert message["result"] == row["result"]
                elif "result_kind" in row:
                    assert "result" in message and "error" not in message, message
                    assert message["result"]["kind"] == row["result_kind"]
                else:
                    assert "error" in message and "result" not in message, message
                    assert message["error"]["code"] == row["error_code"], message
        finally:
            release.set()
            await close_serve(server, writer)

    await await_or_fail(
        exercise_busy_policy(), timeout=120, what="busy-policy serve journey"
    )


@pytest.mark.asyncio
async def test_slash_list_runs_while_busy_matches_the_busy_gate_for_every_row(
    tmp_path: Path,
) -> None:
    from tests.support.server_backend import ServerFakeBackend
    from zeta.protocol.types import StreamEventType

    project = _seed_slash_fixtures(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    class PausedBackend(ServerFakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            async for event in super().complete(
                messages, tool_schemas, control=completion_control()
            ):
                yield event
                if event.type == StreamEventType.MESSAGE_UPDATE:
                    started.set()
                    await await_or_fail(release.wait(), what="release busy turn")

    server = await asyncio.to_thread(
        ZetaServer,
        home=tmp_path / "home",
        cwd=project,
        port=0,
        provider="codex",
        backend_factory=lambda *_args: (PausedBackend(delay=0), "offline"),
    )
    reader, writer, sid = await _ready_extensions(server)
    try:
        catalog = (
            await _request(
                reader,
                writer,
                "catalog",
                "slash_list",
                {"session_id": sid, "include_unavailable": True},
            )
        )[-1]["result"]["commands"]
        policies = {row["name"]: row.get("runs_while_busy") for row in catalog}
        # Every kind of row is covered: builtins, macros, skills.
        assert {"status", "plan", "approve", "review", "local", "greet"} <= set(
            policies
        )
        # Bare /plan toggles nothing but is still refused while busy (the gate's
        # policy is ServeSlash() with no read form).
        assert policies["plan"] == "never"
        await _request(reader, writer, "send", "send", {"text": "slow"})
        await await_or_fail(started.wait(), what="busy turn start")

        async def busy_run(text: str) -> dict[str, Any]:
            return (
                await _request(
                    reader, writer, text, "slash_run", {"session_id": sid, "text": text}
                )
            )[-1]

        # A form each read_forms command refuses; "x" for commands with no args form.
        mutating_args = {"plan": "write a plan"}
        for name, policy in policies.items():
            bare = await busy_run(f"/{name}")
            with_args = await busy_run(f"/{name} {mutating_args.get(name, 'x')}")
            if policy == "always":
                assert "result" in bare and "result" in with_args, (name, bare, with_args)
            elif policy == "never":
                assert bare.get("error", {}).get("code") == -32004, (name, bare)
                assert with_args.get("error", {}).get("code") == -32004, (name, with_args)
            else:
                assert policy == "read_forms", (name, policy)
                assert "result" in bare, (name, bare)
                assert with_args.get("error", {}).get("code") == -32004, (name, with_args)
    finally:
        release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_session_loads_private_instructions_from_linked_worktree(
    tmp_path: Path,
) -> None:
    from zeta.project_registry import ProjectRegistry
    from zeta.server.runtime import ServerRuntime

    home = tmp_path / "zeta-home"
    root = tmp_path / "repo"
    worktree = tmp_path / "linked"
    root.mkdir()

    async def run_git(*args: str) -> None:
        await asyncio.to_thread(
            subprocess.run, ["git", *args], cwd=root, check=True, capture_output=True
        )

    await run_git("init")
    await run_git("config", "user.email", "test@example.com")
    await run_git("config", "user.name", "test")
    (root / "tracked").write_text("initial", encoding="utf-8")
    await run_git("add", "tracked")
    await run_git("commit", "-m", "initial")
    await run_git("worktree", "add", "-b", "feature", str(worktree))
    project = await asyncio.to_thread(ProjectRegistry(home / "projects").create_project, "repo", "test", root)
    private = home / "projects" / project.project_id / "AGENTS.md"
    private.write_text("LINKED-SERVE-PRIVATE-MARKER", encoding="utf-8")
    runtime = ServerRuntime(home, cwd=worktree, provider="codex")
    try:
        metadata = await runtime.create_session()
        assert metadata.project_id == project.project_id
        assert "LINKED-SERVE-PRIVATE-MARKER" in metadata.system_prompt
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_serve_linked_worktree_runs_one_git_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core import project_context
    from zeta.project_registry import ProjectRegistry
    from zeta.server.runtime import ServerRuntime

    home = tmp_path / "zeta-home"
    root = tmp_path / "repo"
    worktree = tmp_path / "linked"
    root.mkdir()

    async def run_git(*args: str) -> None:
        await asyncio.to_thread(
            subprocess.run, ["git", *args], cwd=root, check=True, capture_output=True
        )

    await run_git("init")
    await run_git("config", "user.email", "test@example.com")
    await run_git("config", "user.name", "Test")
    (root / "tracked").write_text("initial", encoding="utf-8")
    await run_git("add", "tracked")
    await run_git("commit", "-m", "initial")
    await run_git("worktree", "add", "-b", "feature", str(worktree))
    await asyncio.to_thread(ProjectRegistry(home / "projects").create_project, "repo", "test", root)
    real_run = subprocess.run
    commands: list[list[str]] = []

    def count_git(command: list[str], *args: object, **kwargs: object):
        commands.append(command)
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(project_context.subprocess, "run", count_git)
    runtime = ServerRuntime(home, cwd=worktree, provider="codex")
    try:
        await runtime.create_session()
        assert len(commands) == 2
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_serve_session_loads_private_instructions(tmp_path: Path) -> None:
    from zeta.project_registry import ProjectRegistry
    from zeta.server.runtime import ServerRuntime

    home = tmp_path / "zeta-home"
    cwd = tmp_path / "project"
    cwd.mkdir()
    project = await asyncio.to_thread(ProjectRegistry(home / "projects").create_project, "project", "test", cwd)
    private = home / "projects" / project.project_id / "AGENTS.md"
    private.write_text("SERVE-PRIVATE-MARKER", encoding="utf-8")
    runtime = ServerRuntime(home, cwd=cwd, provider="codex")
    try:
        metadata = await runtime.create_session()

        assert "SERVE-PRIVATE-MARKER" in metadata.system_prompt
        assert str(private.resolve()) in metadata.context_files
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [False, True])
async def test_server_uses_only_existing_project_after_one_git_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registered: bool
) -> None:
    from zeta.core import project_context
    from zeta.server.runtime import ServerRuntime

    cwd = tmp_path / "repo"
    cwd.mkdir()
    await asyncio.to_thread(
        subprocess.run, ["git", "init"], cwd=cwd, check=True, capture_output=True
    )
    home = tmp_path / "zeta-home"
    manager = SessionManager(home)
    existing = (
        await asyncio.to_thread(manager.project_registry.find_or_create_for_directory, cwd)
        if registered
        else None
    )

    real_discovery_git = project_context._run_discovery_git
    calls = 0

    def count_discovery(*args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        return real_discovery_git(*args, **kwargs)

    monkeypatch.setattr(project_context, "_run_discovery_git", count_discovery)
    runtime = ServerRuntime(home, cwd=cwd, provider="codex")
    try:
        metadata = await runtime.create_session()
        assert calls == 1
        assert metadata.project_id == (
            existing.project_id if existing is not None else None
        )
        assert len(await asyncio.to_thread(manager.project_registry.list_projects)) == int(registered)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_set_compaction_rejects_removed_summary_mode(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        response = (
            await _request(
                reader,
                writer,
                "c1",
                "set_compaction",
                {
                    "session_id": sid,
                    "mode": "summary",
                },
            )
        )[-1]
        assert response["error"]["code"] == -32602
        assert response["error"]["message"] == (
            "compaction mode selection was removed; eviction is always used"
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_set_compaction_requires_protocol_1_1(tmp_path):
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _ready(server)
    try:
        response = (
            await _request(reader, writer, 3, "set_compaction", {"mode": "summary"})
        )[-1]
        assert response["error"]["code"] == -32601
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_same_session_resume_preserves_background_child(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    await server.controllers.attached().runtime.create_session(provider="codex")
    loop = server.controllers.attached().runtime.loop
    assert loop is not None
    owner = loop._background_owner
    child = asyncio.create_task(asyncio.sleep(60))
    canceled = False

    def cancel() -> None:
        nonlocal canceled
        canceled = True
        child.cancel()

    owner.register("child", cancel, child)
    await server.controllers.attached().runtime.resume_session(server.controllers.attached().runtime.session_id)
    try:
        assert server.controllers.attached().runtime.loop is loop
        assert owner.owns_running("child")
        assert not canceled
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_resume_other_session_keeps_existing_semantics(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    await server.controllers.attached().runtime.create_session(provider="codex")
    first_session = server.controllers.attached().runtime.session_id
    await server.controllers.attached().runtime.create_session(provider="codex")
    second_session = server.controllers.attached().runtime.session_id
    second_loop = server.controllers.attached().runtime.loop
    assert second_loop is not None
    owner = second_loop._background_owner
    child = asyncio.create_task(asyncio.sleep(60))
    owner.register("child", child.cancel, child)
    try:
        await server.controllers.attached().runtime.resume_session(first_session)
        assert second_session != first_session
        assert server.controllers.attached().runtime.loop is not second_loop
        assert not owner.owns_running("child")
    finally:
        await server.close()


def test_serve_yolo_sets_allow_default(tmp_path: Path, monkeypatch) -> None:
    from zeta import server as server_module
    from zeta.cli.main import main as cli_main

    monkeypatch.setenv("ZETA_HOME", str(tmp_path))

    async def check_server(server):
        assert server.controllers.attached().runtime._config(None, None).yolo is True

    monkeypatch.setattr(server_module, "run_server", check_server)
    assert cli_main(["--provider", "codex", "--yolo", "serve"]) == 0


def test_serve_no_yolo_overrides_settings(tmp_path: Path, monkeypatch) -> None:
    from zeta import server as server_module
    from zeta.cli.main import main as cli_main

    (tmp_path / "settings.toml").write_text("yolo = true\n")
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))

    async def check_server(server):
        assert server.controllers.attached().runtime._config(None, None).yolo is False

    monkeypatch.setattr(server_module, "run_server", check_server)
    assert cli_main(["--provider", "codex", "--no-yolo", "serve"]) == 0


@pytest.mark.asyncio
async def test_failed_wake_turn_keeps_durable_notification_input(
    tmp_path: Path,
) -> None:
    backend = FailingWakeBackend()
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        await _request(reader, writer, 4, "hello", {"protocol_version": "1.0"})
        await _frames_until_event(reader, "agent_end")
        for _ in range(10000):
            if server.controllers.attached().runtime.loop.notification_turn_state == "idle":
                break
            await asyncio.sleep(0)
        assert backend.calls == 1
        assert [entry.data["text"] for entry in store.agent_notifications()] == ["done"]
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in branch_messages(store)
            )
            == 1
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_foreground_abort_retries_interrupted_notification_turn(
    tmp_path: Path,
) -> None:
    backend = BlockingThenCaptureBackend()
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        await _request(
            reader,
            writer,
            4,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        frames = await _request(reader, writer, 5, "abort", {"scope": "foreground"})
        assert frames[-1]["result"]["aborted"] is True
        await _frames_until_event(reader, "agent_end")
        for _ in range(10000):
            if not store.agent_notifications():
                break
            await asyncio.sleep(0)
        assert len(backend.calls) == 2
        assert store.agent_notifications() == []
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in branch_messages(store)
            )
            == 1
        )
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in backend.calls[1]
            )
            == 1
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [None, "session"])
async def test_session_abort_does_not_retry_notification_turn(
    tmp_path: Path,
    scope: str | None,
) -> None:
    backend = DisconnectThenSucceedBackend()
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        features = ["abort_scope"] if scope is not None else []
        await _request(
            reader,
            writer,
            4,
            "hello",
            {"protocol_version": "1.1", "features": features},
        )
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        params = {} if scope is None else {"scope": scope}
        frames = await _request(reader, writer, 5, "abort", params)
        assert frames[-1]["result"]["aborted"] is True
        await asyncio.sleep(0.05)
        assert backend.calls == 1
        assert len(store.agent_notifications()) == 1
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in branch_messages(store)
            )
            == 1
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_repeated_foreground_notification_aborts_schedule_one_retry_each(
    tmp_path: Path,
) -> None:
    backend = AbortTwiceThenSucceedBackend()
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        await _request(
            reader,
            writer,
            4,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await asyncio.wait_for(backend.started[0].wait(), TIMEOUT)
        first = await _request(reader, writer, 5, "abort", {"scope": "foreground"})
        assert first[-1]["result"]["aborted"] is True
        await asyncio.wait_for(backend.started[1].wait(), TIMEOUT)
        await asyncio.sleep(0.05)
        assert len(backend.calls) == 2

        second = await _request(reader, writer, 6, "abort", {"scope": "foreground"})
        assert second[-1]["result"]["aborted"] is True
        await _frames_until_event(reader, "agent_end")
        assert len(backend.calls) == 3
        assert store.agent_notifications() == []
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in branch_messages(store)
            )
            == 1
        )
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in backend.calls[2]
            )
            == 1
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_count", [2, 5])
async def test_foreground_aborts_after_notification_retry_report_idle(
    tmp_path: Path,
    abort_count: int,
) -> None:
    backend = BlockingThenCaptureBackend()
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        await _request(
            reader,
            writer,
            4,
            "hello",
            {"protocol_version": "1.1", "features": ["abort_scope"]},
        )
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        frames = await _request(reader, writer, 5, "abort", {"scope": "foreground"})
        assert frames[-1]["result"]["aborted"] is True
        retry_task = server.controllers.attached().control._turn_task
        assert retry_task is not None
        await asyncio.wait_for(asyncio.shield(retry_task), TIMEOUT)

        for offset in range(1, abort_count):
            frames = await _request(
                reader,
                writer,
                5 + offset,
                "abort",
                {"scope": "foreground"},
            )
            assert frames[-1]["result"]["aborted"] is False

        await _frames_until_event(reader, "agent_end")
        async with asyncio.timeout(TIMEOUT):
            while server.controllers.attached().runtime.loop.notification_turn_state != "idle":
                await asyncio.sleep(0)
        await asyncio.wait_for(backend.second_started.wait(), TIMEOUT)
        assert len(backend.calls) == 2
        assert server.controllers.attached().runtime.loop.schedule_notification_turn() is False
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_disconnected_wake_turn_reuses_durable_notification_input(
    tmp_path: Path,
) -> None:
    backend = DisconnectThenSucceedBackend()
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        await _request(reader, writer, 4, "hello", {"protocol_version": "1.0"})
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        writer.close()
        await writer.wait_closed()
        for _ in range(10000):
            if not (server.connections is not None and next(iter(server.connections.clients()), None) is not None):
                break
            await asyncio.sleep(0)
        assert len(store.agent_notifications()) == 1

        reader, writer = await open_serve_tcp(server)
        await _request(reader, writer, 5, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 6, "send", {"text": "retry"})
        await _frames_until_event(reader, "agent_end")
        assert backend.calls == 2
        assert (
            sum(
                message.metadata.get("zeta_event") == "agent_notifications"
                for message in branch_messages(store)
            )
            == 1
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_send_immediately_after_reconnect_does_not_steal_wake_turn(
    tmp_path: Path,
) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("notification handled")]),
            ScriptedTurn([TextContent("user handled")]),
        ]
    )
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    seed_completion(server.controllers.attached().runtime.opened.store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        await _request(reader, writer, 4, "hello", {"protocol_version": "1.0"})
        rejected = await _request(reader, writer, 5, "send", {"text": "user now"})
        assert rejected[-1]["error"]["code"] == -32004
        await _frames_until_event(reader, "agent_end")
        async with asyncio.timeout(TIMEOUT):
            while next(iter(server.connections.clients()), None) is not None and server.controllers.attached().control.turn_busy():
                await asyncio.sleep(0)

        await _request(reader, writer, 6, "send", {"text": "user now"})
        await _frames_until_event(reader, "agent_end")
        assert len(backend.calls) == 2
        assert any(
            message.metadata.get("zeta_event") == "agent_notifications"
            for message in backend.calls[0][0]
        )
        assert any(
            message.role is MessageRole.USER
            and any(
                isinstance(block, TextContent) and block.text == "user now"
                for block in message.content
            )
            for message in backend.calls[1][0]
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_disconnected_child_survives_client_reconnect(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    loop = server.controllers.attached().runtime.loop
    assert loop is not None
    owner = loop._background_owner
    child = asyncio.create_task(asyncio.sleep(60))
    owner.register("child", child.cancel, child)
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        await _request(reader, writer, 4, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 5, "resume", {"session_id": session_id})
        assert server.controllers.attached().runtime.loop is loop
        assert owner.owns_running("child")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_reconnect_runs_pending_notification_turn_once(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("notified")])])
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, _session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text="done",
    )
    writer.close()
    await writer.wait_closed()
    await asyncio.sleep(0.05)
    try:
        reader, writer = await open_serve_tcp(server)
        frames = await _request(reader, writer, 4, "hello", {"protocol_version": "1.0"})
        frames += await _frames_until_event(reader, "agent_end")
        assert any(
            frame.get("params", {}).get("event") == "assistant_message"
            for frame in frames
        )
        assert len(backend.calls) == 1
        async with asyncio.timeout(TIMEOUT):
            while store.agent_notifications():
                await asyncio.sleep(0)
        assert store.agent_notifications() == []
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_repeated_resume_does_not_duplicate_notification_turn(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("notified")])])
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer, session_id = await _ready_extensions(server)
    store = server.controllers.attached().runtime.opened.store
    summary = "review the patch\n\n" + "detail " * 1000 + "final evidence"
    notice = seed_completion(store,
        "child",
        child_session_path="/tmp/child",
        description="child",
        status="completed",
        text=f"done: {summary}",
        report={"status": "done", "summary": summary, "verdict": "pass", "head_sha": "abcdef0"},
    )
    try:
        frames = await _request(reader, writer, 3, "resume", {"session_id": session_id})
        frames += await _request(reader, writer, 4, "resume", {"session_id": session_id})
        if not any(frame.get("params", {}).get("event") == "agent_end" for frame in frames):
            frames += await _frames_until_event(reader, "agent_end")
        await _request(reader, writer, 5, "resume", {"session_id": session_id})
        async with asyncio.timeout(TIMEOUT):
            while store.agent_notifications():
                await asyncio.sleep(0)
        assert len(backend.calls) == 1
        assert store.agent_notifications() == []
        messages, _ = backend.calls[0]
        delivery, = [m for m in messages if m.metadata.get("zeta_event") == "agent_notifications"]
        assert delivery.metadata["notifications"] == [{
            "notification_id": notice.id,
            "kind": "agent_completion",
            "child_instance_id": "child",
            "description": "child",
            "status": "completed",
            "report_status": "done",
            "verdict": "pass",
            "head_sha": "abcdef0",
            "summary": " ".join(summary.split())[:300],
            "full_output": "agent_output child",
        }]
        assert "final evidence" not in json.dumps([m.to_dict() for m in messages])
        live_notice, = [frame["params"]["data"] for frame in frames
                        if frame.get("params", {}).get("event") == "sub_agent_receipt"]
        assert live_notice["summary"] == summary
        assert live_notice["text"] == notice.data["text"]
        assert live_notice.keys() == notice.data.keys() | {"model", "notification_id", "tui_presented"}
        history = (await _request(reader, writer, 6, "session_history", {
            "session_id": session_id,
        }))[-1]["result"]
        wire_notice, = [row["notification"] for row in history["messages"] if row.get("notification")]
        assert wire_notice["summary"] == summary
        assert wire_notice["text"] == notice.data["text"]
        assert wire_notice.keys() == notice.data.keys() | {"model"}
    finally:
        await close_serve(server, writer)


def _persisted_home_bytes(home: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(home)): path.read_bytes()
        for path in home.rglob("*")
        if path.is_file() and not path.name.startswith(".storage-format")
    }


@pytest.mark.parametrize("bad_row", [b'{"broken":\n', b'{"broken":'])
@pytest.mark.asyncio
async def test_epoch_two_serve_does_not_offer_or_run_transcript_repair(
    tmp_path: Path,
    bad_row: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The home byte snapshot covers run/upgrade/hosts: keep the presence poll from rewriting it mid-test.
    monkeypatch.setattr(upgrade_watch, "POLL_SECONDS", 10.0**9)
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":2}\n')
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    assert server.controllers.attached().runtime.opened is not None
    transcript = server.controllers.attached().runtime.opened.store.path
    active_session_id = (
        await _request(reader, writer, 3, "new_session", {"provider": "codex"})
    )[-1]["result"]["session"]["session_id"]
    transcript.write_bytes(transcript.read_bytes() + bad_row)
    unchanged = _persisted_home_bytes(tmp_path)
    expected_error = {
        "code": -32013,
        "message": (
            "transcript repair needs the stored-format upgrade "
            "(home epoch 2, needs 4)"
        ),
        "data": {
            "code": "transcript_repair_requires_upgrade",
            "home_epoch": 2,
            "required_epoch": 4,
        },
    }
    try:
        commands = (
            await _request(
                reader, writer, 4, "slash_list", {"session_id": active_session_id}
            )
        )[-1]["result"]["commands"]
        assert "repair-transcript" not in {command["name"] for command in commands}

        direct = (
            await _request(
                reader,
                writer,
                5,
                "repair_transcript",
                {"session_id": session_id, "confirm": True},
            )
        )[-1]
        assert direct == {"jsonrpc": "2.0", "id": 5, "error": expected_error}

        slash = (
            await _request(
                reader,
                writer,
                6,
                "slash_run",
                {
                    "session_id": active_session_id,
                    "text": f"/repair-transcript {session_id} confirm",
                },
            )
        )[-1]
        assert slash == {"jsonrpc": "2.0", "id": 6, "error": expected_error}
        assert _persisted_home_bytes(tmp_path) == unchanged

        if bad_row.endswith(b"\n"):
            corrupt = (
                await _request(
                    reader, writer, 7, "resume", {"session_id": session_id}
                )
            )[-1]["error"]
            assert corrupt == {
                "code": -32000,
                "message": (
                    "transcript terminated invalid conversation row at row 2 "
                    f"(session {session_id})"
                ),
                "data": {
                    "code": "corrupt_transcript",
                    "kind": "invalid_row",
                    "row": 2,
                    "repairable": True,
                    "session_id": session_id,
                    "actions": [],
                },
            }
            assert _persisted_home_bytes(tmp_path) == unchanged
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_resume_corrupt_transcript_returns_bounded_structured_error(
    tmp_path: Path,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    path = server.controllers.attached().runtime.opened.store.path
    await _request(reader, writer, 3, "new_session", {"provider": "codex"})
    retained = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b'{"private":"must-not-leak"\n')
    damaged = path.read_bytes()
    try:
        response = (
            await _request(reader, writer, 4, "resume", {"session_id": session_id})
        )[-1]
        assert response["error"] == {
            "code": -32000,
            "message": f"transcript terminated invalid conversation row at row 2 (session {session_id})",
            "data": {
                "code": "corrupt_transcript",
                "kind": "invalid_row",
                "row": 2,
                "repairable": True,
                "session_id": session_id,
                "actions": [
                    {
                        "method": "repair_transcript",
                        "session_id": session_id,
                        "requires_confirmation": True,
                    }
                ],
            },
        }
        assert "must-not-leak" not in json.dumps(response)
        assert str(path) not in json.dumps(response)
        assert path.read_bytes() == damaged

        refusal = (
            await _request(
                reader,
                writer,
                5,
                "repair_transcript",
                {"session_id": session_id, "confirm": False},
            )
        )[-1]
        assert refusal["error"]["message"] == "repair_transcript requires confirm=true"
        repaired = (
            await _request(
                reader,
                writer,
                6,
                "repair_transcript",
                {"session_id": session_id, "confirm": True},
            )
        )[-1]["result"]
        quarantine_id = repaired["quarantine_id"]
        assert repaired == {
            "session_id": session_id,
            "child_run_id": None,
            "quarantine_id": quarantine_id,
            "retained_last_sequence": 0,
            "memory_review_required": False,
            "overlapping_memory_versions": [],
        }
        assert (
            path.with_name(
                f"conversation.quarantine.{quarantine_id}.jsonl"
            ).read_bytes()
            == damaged[len(retained) :]
        )
        resumed = (
            await _request(reader, writer, 7, "resume", {"session_id": session_id})
        )[-1]
        assert resumed["result"]["session"]["session_id"] == session_id
        history = (
            await _request(
                reader,
                writer,
                8,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        recovery = history[-1]["transcript_recovery"]
        assert recovery["quarantine_id"] == quarantine_id
        assert recovery["session_id"] == session_id
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize(("home_epoch", "writer_epoch"), [(4, 5), (5, 6)])
@pytest.mark.asyncio
async def test_serve_current_session_repair_updates_live_memory_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    close_direct_test_runtime_owners: None,
    home_epoch: int,
    writer_epoch: int,
) -> None:
    import zeta.core.store._log as store_log
    import zeta.memory.auto as memory_auto
    from tests.support.owned import await_or_fail
    from zeta import project_registry, storage_format
    from zeta.project_registry import ProjectRegistry, ProjectRegistryError

    workspace = tmp_path / "repo"
    workspace.mkdir()
    for epoch in range(home_epoch):
        await asyncio.to_thread(
            storage_format.advance,
            tmp_path,
            expected_epoch=epoch,
            target_epoch=epoch + 1,
        )
    for module in (storage_format, store_log, memory_auto, project_registry):
        monkeypatch.setattr(module, "WRITER_EPOCH", writer_epoch, raising=False)
    registry = await asyncio.to_thread(ProjectRegistry, tmp_path / "projects")
    project = await asyncio.to_thread(
        registry.create_project, "recovery", "test", workspace
    )
    server = ZetaServer(
        home=tmp_path,
        cwd=workspace,
        port=0,
        provider="codex",
        auto_memory=True,
    )
    reader, writer, session_id = await _ready_extensions(server)
    assert server.controllers.attached().runtime.opened is not None
    assert server.controllers.attached().runtime.loop is not None
    root = server.controllers.attached().runtime.opened.store
    reconciler = server.controllers.attached().runtime.loop.memory_reconciler
    assert reconciler is not None
    assert reconciler.session_id == session_id
    root.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("retained")]),
            MessageOrigin.USER,
        )
    )
    memory_write_error: ProjectRegistryError | None = None
    try:
        await asyncio.to_thread(
            lambda: registry.compare_and_swap_memory(
                project.project_id,
                expected_digest=registry.memory_digest(project.project_id),
                updates={"state.md": "automatic\n"},
                provenance={
                    "session_id": session_id,
                    "seq_start": 1,
                    "seq_end": 2,
                    "model": "offline",
                },
            )
        )
    except ProjectRegistryError as exc:
        memory_write_error = exc
    assert memory_write_error is None, (
        f"epoch-{home_epoch} project writes were disabled: {memory_write_error}"
    )
    transcript = root.path
    transcript.write_bytes(transcript.read_bytes() + b"{not json}\n")
    damaged = transcript.read_bytes()
    try:
        repaired = (
            await _request(
                reader,
                writer,
                3,
                "repair_transcript",
                {"session_id": session_id, "confirm": True},
            )
        )[-1]["result"]
        quarantine_id = repaired["quarantine_id"]
        assert repaired["memory_review_required"] is True
        assert transcript.with_name(
            f"conversation.quarantine.{quarantine_id}.jsonl"
        ).read_bytes() == damaged
        recovery_evidence = transcript.with_name(
            f"conversation.recovery.{quarantine_id}.json"
        )
        assert json.loads(recovery_evidence.read_text())["state"] == "committed"
        resumed = (
            await _request(reader, writer, 4, "resume", {"session_id": session_id})
        )[-1]
        assert resumed["result"]["session"]["session_id"] == session_id

        await await_or_fail(
            asyncio.to_thread(
                reconciler.state.record_scanner_failure,
                seq=2,
                cause="delayed live publication",
                occurred_at="2026-01-01T00:00:00Z",
            ),
            what="publish delayed live memory failure",
        )
        memory_state = json.loads(
            (transcript.parent / "memory-reconcile.json").read_text(encoding="utf-8")
        )
        assert reconciler.state.generation == memory_state["generation"] == 1
        assert (
            reconciler.state.recovery_quarantine_id
            == memory_state["recovery_quarantine_id"]
            == quarantine_id
        )
        assert reconciler.state.recovery_cutoff == memory_state["recovery_cutoff"] == 1
        assert reconciler.state.paused_for_recovery is True
        assert memory_state["recovery_paused"] is True
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_repairs_child_and_reopens_it_usable(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    assert server.controllers.attached().runtime.opened is not None
    root = server.controllers.attached().runtime.opened.store
    child = await asyncio.to_thread(
        ConversationStore, root.session_dir / "agents", session_id="1"
    )
    await asyncio.to_thread(child.append_message,
        with_message_origin(
            Message(MessageRole.USER, [TextContent("retained")]),
            MessageOrigin.USER,
        )
    )
    await asyncio.to_thread(child.close)
    transcript = root.session_dir / "agents" / "1" / "conversation.jsonl"
    transcript.write_bytes(transcript.read_bytes() + b"{not json}\n")
    try:
        repaired = (
            await _request(
                reader,
                writer,
                3,
                "repair_transcript",
                {
                    "session_id": session_id,
                    "child_run_id": f"{session_id}:1",
                    "confirm": True,
                },
            )
        )[-1]["result"]
        assert repaired["child_run_id"] == f"{session_id}:1"
        assert repaired["memory_review_required"] is False

        reopened = await asyncio.to_thread(
            ConversationStore, root.session_dir / "agents", session_id="1"
        )
        try:
            await asyncio.to_thread(reopened.append_message,
                with_message_origin(
                    Message(MessageRole.USER, [TextContent("usable")]),
                    MessageOrigin.USER,
                )
            )
            assert [message.content[0].text for message in branch_messages(reopened)] == [
                "retained",
                "usable",
            ]
        finally:
            await asyncio.to_thread(reopened.close)
        assert len(root.agent_notifications()) == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_resume_missing_session_structured_error(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _ready(server)
    try:
        response = (
            await _request(reader, writer, 3, "resume", {"session_id": "missing"})
        )[-1]
        assert response["error"] == {
            "code": -32602,
            "message": "session missing was not found",
            "data": {"code": "session_not_found", "session_id": "missing"},
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_model_selection_respects_unknown_account_fence(
    tmp_path: Path,
) -> None:
    from tests.support.credentials import named_account_credentials
    from tests.support.server_backend import ServerFakeBackend
    from zeta.accounts import AccountError
    from zeta.oauth import OAuthTokens
    from zeta.server import model_selection

    token = OAuthTokens("access", "refresh", 9_999_999_999.0)
    await asyncio.to_thread(named_account_credentials(tmp_path, "codex").save, token)
    await asyncio.to_thread(
        named_account_credentials(tmp_path, "anthropic").save, token
    )
    builds: list[tuple[str, str]] = []

    def backend_factory(provider, model, _home):
        builds.append((provider, model))
        return ServerFakeBackend(model=model), model

    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        model="gpt-5.4",
        backend_factory=backend_factory,
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        context = runtime.loop.account_context
        await asyncio.to_thread(
            runtime.manager.record_session_settings,
            runtime.metadata,
            model="claude-sonnet-4-6",
            approval_mode="ask",
            budget=runtime.metadata.compaction_budget,
            provider="claude",
        )
        assert runtime.metadata.provider == "claude"
        assert context.active_provider == "codex"
        context._account_state_unknown = True
        before = len(builds)

        with pytest.raises(AccountError, match="state is unknown"):
            await model_selection.apply(runtime, "claude-sonnet-4-6", "ask")

        assert len(builds) == before
        assert context.account_state_unknown
        assert runtime.metadata.provider == "claude"
        assert context.active_provider == "codex"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_model_selection_uses_account_transition(
    tmp_path: Path,
) -> None:
    from tests.support.credentials import named_account_credentials
    from tests.support.server_backend import ServerFakeBackend
    from zeta.oauth import OAuthTokens

    token = OAuthTokens("access", "refresh", 9_999_999_999.0)
    await asyncio.to_thread(named_account_credentials(tmp_path, "codex").save, token)
    await asyncio.to_thread(
        named_account_credentials(tmp_path, "anthropic").save, token
    )
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        model="gpt-5.4",
        backend_factory=lambda _p, m, _h: (ServerFakeBackend(model=m), m),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        persisted_before = await asyncio.to_thread(
            runtime.manager.read_metadata, runtime.session_id
        )
        assert runtime.metadata.to_storage_dict() == persisted_before.to_storage_dict()
        response = await _request(
            reader,
            writer,
            3,
            "set_settings",
            {
                "session_id": runtime.session_id,
                "model": "claude-sonnet-4-6",
                "approval_mode": "ask",
            },
        )

        assert response[-1]["result"]["model"] == "claude-sonnet-4-6"
        assert runtime.metadata.provider == "claude"
        assert runtime.loop.account_context.active_provider == "anthropic"
        persisted = await asyncio.to_thread(
            runtime.manager.read_metadata, runtime.session_id
        )
        assert persisted.to_dict() == runtime.metadata.to_dict()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_cross_provider_model_change_updates_account_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.credentials import named_account_credentials
    from tests.support.server_backend import ServerFakeBackend
    from zeta.accounts import AccountId
    from zeta.oauth import OAuthTokens
    from zeta.protocol.types import Message, MessageRole, TextContent, ThinkingContent
    from zeta.server import model_selection

    token = OAuthTokens("access", "refresh", 9_999_999_999.0)
    await asyncio.to_thread(named_account_credentials(tmp_path, "codex").save, token)
    await asyncio.to_thread(
        named_account_credentials(tmp_path, "anthropic").save, token
    )
    server = ZetaServer(
        home=tmp_path,
        port=0,
        provider="codex",
        model="gpt-5.4",
        backend_factory=lambda _p, m, _h: (ServerFakeBackend(model=m), m),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session")
        runtime = server.controllers.attached().runtime
        await runtime.loop.account_context.switch_active(
            runtime.loop,
            AccountId("codex", "default"),
            boundary=0,
            provider=runtime.metadata.provider,
            build_backend=lambda _account: None,
        )
        await runtime.loop.account_context.switch_active(
            runtime.loop,
            AccountId("anthropic", "default"),
            boundary=0,
            provider=runtime.metadata.provider,
            build_backend=lambda _account: None,
        )
        native = Message(
            MessageRole.ASSISTANT,
            [ThinkingContent("codex", "encrypted"), TextContent("answer")],
            metadata={"account_provider": "codex", "account_switch_sequence": 1},
        )
        runtime.loop.store.append_message(native)

        await model_selection.apply(runtime, "claude-sonnet-4-6", "ask")
        assert runtime.loop.context_assembler.trigger_token_budget == int(
            runtime.loop.context_assembler.token_budget * 0.9
        )
        assert runtime.loop.account_context.active_provider == "anthropic"
        assert runtime.loop.account_context.switch_sequence == 1
        # Codex reasoning never reaches anthropic, not even as unsigned text.
        assert runtime.loop._account_safe_context([native])[0].content == [
            TextContent("answer"),
        ]
        await model_selection.apply(runtime, "gpt-5.4", "ask")
        assert runtime.loop.context_assembler.trigger_token_budget == int(
            runtime.loop.context_assembler.token_budget * 0.9
        )
        assert runtime.loop.account_context.active_provider == "codex"
        assert runtime.loop.account_context.switch_sequence == 1
        assert runtime.loop._account_safe_context([native])[0].content == native.content

        previous = (
            runtime.loop.backend,
            runtime.loop.account_context.active_provider,
            runtime.loop.account_context.switch_sequence,
        )
        monkeypatch.setattr(
            runtime.manager,
            "_write_unlocked",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("write failed")),
        )
        with pytest.raises(OSError, match="settings were not persisted"):
            await model_selection.apply(runtime, "claude-sonnet-4-6", "ask")
        assert (
            runtime.loop.backend,
            runtime.loop.account_context.active_provider,
            runtime.loop.account_context.switch_sequence,
        ) == previous
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_limit_event_and_switch_action(tmp_path: Path) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    client = object.__new__(ServeControl)
    client.server = SimpleNamespace()
    client.runtime = SimpleNamespace(state=None)
    notifications: list[tuple[str, dict[str, object]]] = []

    async def notify(event: str, session_id: str | None, **fields: object) -> None:
        del session_id
        notifications.append((event, fields))

    def ignore_stale_approvals(_session_id: str | None) -> None:
        return None

    client._notify = notify
    client._end_stale_approvals = ignore_stale_approvals
    limit_data = {
        "account": "codex:first",
        "resets_at": "2026-10-27T18:31:48Z",
        "reset_local": "oct 27 18:31 pdt",
        "window_minutes": 10080,
        "action": "switch",
        "alternative": "codex:second",
    }
    await client._event(
        StreamEvent(StreamEventType.ACCOUNT_LIMIT, data=limit_data),
        session_id="session",
    )
    assert notifications == [("account_limit", {"data": limit_data})]

    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        response = (
            await _request(
                reader,
                writer,
                "accounts-switch",
                "account_switch",
                {"session_id": sid, "account": "codex:second"},
            )
        )[-1]["result"]
        assert response == {
            "account": "codex:second",
            "replay": False,
            "account_state": "ready",
        }
        assert (
            await asyncio.to_thread(
                server.controllers.attached().runtime.loop.account_context.resolve, "codex"
            )
            == second
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_account_switch_does_not_block_loop_while_registry_lock_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    locked = threading.Event()
    release = threading.Event()
    waiting = threading.Event()

    def hold_registry_lock() -> None:
        store = AccountStore(home)
        with store._home() as home_fd, store._registry_guard(home_fd):
            locked.set()
            assert release.wait(5)

    holder = threading.Thread(target=hold_registry_lock)
    holder.start()
    assert await asyncio.to_thread(locked.wait, 1)
    original_credential_guard = AccountStore.credential_guard

    @contextmanager
    def observed_credential_guard(store, account, **kwargs):
        waiting.set()
        with original_credential_guard(store, account, **kwargs) as home_fd:
            yield home_fd

    monkeypatch.setattr(AccountStore, "credential_guard", observed_credential_guard)
    ticks = 0
    stop = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        async with asyncio.timeout(10):
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0)

    ticker_task = asyncio.create_task(ticker())
    request_task = asyncio.create_task(
        _request(
            reader,
            writer,
            "accounts-switch-locked",
            "account_switch",
            {"session_id": sid, "account": str(second)},
        )
    )
    try:
        assert await asyncio.to_thread(waiting.wait, 1)
        for _ in range(3):
            await asyncio.sleep(0.01)
        assert ticks > 1
        release.set()
        response = await asyncio.wait_for(request_task, 5)
        assert response[-1]["result"] == {
            "account": str(second),
            "replay": False,
            "account_state": "ready",
        }
    finally:
        release.set()
        stop.set()
        await asyncio.wait_for(ticker_task, 10)
        if not request_task.done():
            request_task.cancel()
        holder.join(timeout=10)
        await close_serve(server, writer)


def _serve_switch_rename_race(home_value: str, results: object) -> None:
    home = Path(home_value)
    from zeta.storage_format import advance

    advance(home, expected_epoch=0)
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        named_account_credentials(home, account.provider, account.name).save(
            OAuthTokens(account.name, "refresh", 9_999_999_999)
        )
    AccountStore(home).set_default(first)
    server = ZetaServer(home=home, cwd=home, port=0, provider="codex")

    async def run() -> None:
        reader, writer, sid = await _ready_extensions(server)
        assert next(iter(server.connections.clients()), None) is not None and server.controllers.attached().runtime.loop is not None
        first_client = next(iter(server.connections.clients()), None)
        second_client = _Client(server, asyncio.StreamReader(), writer)
        # an observer-free second connection past hello, as a real one would be
        second_client.handshaken = True
        second_client.protocol_version = first_client.protocol_version
        manager = server.controllers.attached().runtime.manager
        original_commit = account_session_module.SessionAccountContext._commit_locked
        metadata_lock = manager._metadata_lock
        event_loop = asyncio.get_running_loop()
        rename_tasks: list[asyncio.Task[object]] = []
        switch_thread: list[int] = []
        rename_waits_for_lock = threading.Event()

        @contextmanager
        def observed_metadata_lock(*args: object, **kwargs: object):
            if switch_thread and threading.get_ident() != switch_thread[0]:
                rename_waits_for_lock.set()
            with metadata_lock(*args, **kwargs) as directory_fd:
                yield directory_fd

        def commit_then_wait_for_rename(self: object, state: object, directory_fd: int):
            metadata = original_commit(self, state, directory_fd)
            switch_thread.append(threading.get_ident())

            def start_rename() -> None:
                rename_tasks.append(
                    asyncio.create_task(
                        registry.dispatch(
                            second_client,
                            "rename-session",
                            "rename_session",
                            {"session_id": sid, "name": "renamed during switch"},
                        )
                    )
                )

            event_loop.call_soon_threadsafe(start_rename)
            # worst order: the rename waits for the metadata lock this thread
            # holds before the switch asks the loop to apply its result.
            assert rename_waits_for_lock.wait(10), "rename never reached the lock"
            return metadata

        # test-contract: seam force the rename to wait on the switch's metadata lock
        manager._metadata_lock = observed_metadata_lock  # type: ignore[method-assign]
        account_session_module.SessionAccountContext._commit_locked = (  # type: ignore[method-assign]
            commit_then_wait_for_rename
        )
        try:
            results.put("racing")  # type: ignore[attr-defined]
            response = await _request(
                reader,
                writer,
                "switch-racing-rename",
                "account_switch",
                {"session_id": sid, "account": str(second)},
            )
            assert response[-1]["result"]["account"] == str(second)
            assert rename_waits_for_lock.is_set() and rename_tasks
            await await_or_fail(
                rename_tasks[0],
                timeout=10,
                what="second-client rename during account switch",
            )
            assert server.controllers.attached().runtime.metadata.name == "renamed during switch"
        finally:
            account_session_module.SessionAccountContext._commit_locked = (  # type: ignore[method-assign]
                original_commit
            )
            manager._metadata_lock = metadata_lock  # type: ignore[method-assign]
            await first_client.close()
            await server.close()

    try:
        asyncio.run(run())
    except BaseException as exc:  # noqa: BLE001 - report child failure to parent
        results.put(repr(exc))  # type: ignore[attr-defined]
    else:
        results.put(None)  # type: ignore[attr-defined]


def test_serve_switch_and_second_client_rename_do_not_deadlock(tmp_path: Path) -> None:
    # a deadlock blocks the child's event loop, so only a process boundary can
    # bound it; the limit starts once the child is set up, not at spawn.
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    process = context.Process(
        target=_serve_switch_rename_race,
        args=(str(tmp_path / "race-home"), results),
    )
    process.start()
    outcome: object = "serve child did not report an outcome"
    try:
        try:
            ready = results.get(timeout=120)
        except queue.Empty:
            pytest.fail("serve child never reached the switch")
        assert ready == "racing", ready
        try:
            outcome = results.get(timeout=30)
        except queue.Empty:
            pytest.fail("serve switch and second-client rename deadlocked")
    finally:
        if process.is_alive():
            process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        results.close()
    assert outcome is None
    assert process.exitcode == 0


@pytest.mark.asyncio
async def test_serve_shutdown_with_switch_lock_held_exits_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    first = AccountId("codex", "first")
    second = AccountId("codex", "second")
    for account in (first, second):
        await asyncio.to_thread(
            named_account_credentials(home, account.provider, account.name).save,
            OAuthTokens(account.name, "refresh", 9_999_999_999),
        )
    await asyncio.to_thread(AccountStore(home).set_default, first)
    monkeypatch.setattr(
        account_session_module, "ACCOUNT_SWITCH_LOCK_TIMEOUT_SECONDS", 0.05
    )
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    assert server.controllers.attached().runtime.opened is not None
    manager = server.controllers.attached().runtime.manager
    lock_held = threading.Event()
    commit_entered = threading.Event()
    release = threading.Event()
    metadata_lock = manager._metadata_lock

    def hold_metadata_lock() -> None:
        with metadata_lock(server.controllers.attached().runtime.opened.metadata.session_id):
            lock_held.set()
            assert release.wait(5)

    holder = threading.Thread(target=hold_metadata_lock)
    holder.start()
    assert await asyncio.to_thread(lock_held.wait, 10)

    @contextmanager
    def observed_metadata_lock(*args: object, **kwargs: object):
        commit_entered.set()
        with metadata_lock(*args, **kwargs) as directory_fd:
            yield directory_fd

    # test-contract: seam observe account-switch lock ordering
    monkeypatch.setattr(manager, "_metadata_lock", observed_metadata_lock)
    request_task = asyncio.create_task(
        _request(
            reader,
            writer,
            "accounts-switch-shutdown",
            "account_switch",
            {"session_id": sid, "account": str(second)},
        )
    )
    try:
        assert await asyncio.to_thread(commit_entered.wait, 10)
        client = next(iter(server.connections.clients()), None)
        assert client is not None and client._run_task is not None
        handler = client._run_task
        await asyncio.wait_for(server.close(), 10)
        assert handler.done()
    finally:
        release.set()
        holder.join(timeout=10)
        writer.close()
        await writer.wait_closed()
        await await_or_fail(
            asyncio.gather(request_task, return_exceptions=True),
            what="account switch request cleanup",
        )


@pytest.mark.asyncio
async def test_8k_steering_alone_over_budget_keeps_main_requeue_serve(
    tmp_path: Path,
) -> None:
    class BlockingBackend:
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
                await asyncio.wait_for(self.release.wait(), 10)
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("done")]),
            )

    backend = BlockingBackend()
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
        assert server.controllers.attached().runtime.loop is not None
        assembler = server.controllers.attached().runtime.loop.context_assembler
        assembler.update_token_budget(8_192)
        assembler.system_prompt = Message(
            MessageRole.SYSTEM, [TextContent("short system prompt")]
        )
        oversized = "oversized-steering-" * 10_000
        await _request(reader, writer, 3, "send", {"text": "start"})
        await asyncio.wait_for(backend.started.wait(), TIMEOUT)
        await _request(
            reader,
            writer,
            4,
            "steer",
            {"text": oversized, "delivery_id": "oversized-steering"},
        )
        captured = server.controllers.attached().runtime.loop.store.pending_client_steering()
        assert captured
        steering_tokens = assembler.estimate_messages(captured)
        assert server.controllers.attached().runtime.loop.step_delivery is not None
        await server.controllers.attached().runtime.loop.step_delivery.produce(
            pending_delivery_module.PromptInput(
                "agent-send-waits", MessageOrigin.AGENT_SEND, None
            )
        )
        backend.release.set()
        error = await _event(reader, "error")
        await _event(reader, "agent_end")

        expected = (
            "your message was not sent: it is larger than this model's context "
            f"window ({steering_tokens} of {assembler.estimator_token_budget} "
            "tokens). shorten it and resend it, or switch to a larger model."
        )
        assert error["error"]["message"] == expected
        assert not server.controllers.attached().runtime.loop.has_pending_steering
        status = await _request(
            reader,
            writer,
            5,
            "delivery_status",
            {"delivery_id": "oversized-steering"},
        )
        assert status[-1]["result"]["status"] == "dropped"
        assert (
            server.controllers.attached().runtime.loop.store.client_delivery("oversized-steering").reason
            == "failed"
        )
        assert server.controllers.attached().runtime.loop.step_delivery.prompt_priority is not None
        assert all(
            not any(
                isinstance(block, TextContent) and block.text == oversized
                for message in call_messages
                for block in message.content
            )
            for call_messages in backend.calls
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_low_capacity_notice_wire_path(tmp_path: Path) -> None:
    backend = FakeBackend([])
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
            {"protocol_version": "1.1", "features": ["memory_updated"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        assert server.controllers.attached().runtime.loop is not None
        loop = server.controllers.attached().runtime.loop
        assembler = loop.context_assembler
        assembler.update_token_budget(8_192)
        minimum = assembler.estimator_token_budget
        low, high = 0, assembler.estimator_token_budget * 8
        while low < high:
            middle = (low + high + 1) // 2
            candidate = Message(MessageRole.SYSTEM, [TextContent("k" * middle)])
            if assembler.estimate_messages((candidate,)) <= (
                assembler.estimator_token_budget - minimum + 1
            ):
                low = middle
            else:
                high = middle - 1
        assembler.system_prompt = Message(MessageRole.SYSTEM, [TextContent("k" * low)])
        assert loop.step_delivery is not None
        await loop.step_delivery.produce(
            pending_delivery_module.NotificationInput(
                "child_completion",
                {
                    "child_instance_id": "c" * 80,
                    "child_session_path": "p" * 200,
                    "description": "d" * 120,
                    "status": "completed",
                    # the estimator counts each non-ASCII char as its 6-char escape, so this digest exceeds the 512-token notification budget.
                    "text": "界" * 256,
                    "report": {
                        "status": "done",
                        "verdict": "pass",
                        "head_sha": "a" * 40,
                        "summary": "界" * 256,
                        "pr_number": 1_111_111_111,
                    },
                },
                dedupe_key="c" * 80,
            )
        )

        notice = await _event(reader, "memory_updated")

        expected = (
            "1 background updates waiting; context too small to show them; full "
            f"records: {loop.store.path}"
        )
        assert notice["message"] == expected
        assert backend.calls == []
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("negotiated", [False, True], ids=["legacy", "feature"])
async def test_config_changed_requires_live_config_changed_feature(
    tmp_path: Path, negotiated: bool
) -> None:
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    try:
        features = ["live_config_changed"] if negotiated else []
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": features},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        assert server.controllers.attached().runtime.loop is not None
        profile = tmp_path / "agents" / "specialist.md"
        profile.parent.mkdir(parents=True)
        profile.write_text(
            "---\nname: specialist\ndescription: focused specialist\n"
            "---\nprofile body\n",
            encoding="utf-8",
        )

        prepared_events: list[StreamEvent] = []
        server.controllers.attached().runtime.loop.set_background_event_sink(prepared_events.append)
        await server.controllers.attached().runtime.loop.refresh_live_config()
        assert len(prepared_events) == 1
        await server.controllers.attached().control._event(prepared_events[0], background=True)

        # Wire assertion: the one owner of the feature gate is the connection, so
        # a controller that did not negotiate live_config_changed never receives
        # the config_changed frame. Read every frame up to the status response and
        # check the wire, not the internal _notify seam.
        await _send(reader, writer, 3, "status", {})
        frames = await read_until(
            reader, lambda frame: frame.get("id") == 3, what="status response"
        )
        wire_events = [frame.get("params", {}).get("event") for frame in frames]
        assert ("config_changed" in wire_events) is negotiated
        if negotiated:
            config_event = next(
                frame["params"]
                for frame in frames
                if frame.get("params", {}).get("event") == "config_changed"
            )
            assert config_event["data"]["changes"]["agents"]["added"] == ["specialist"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_unnegotiated_config_change_preserves_complete_frame_stream(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)

    async def raw_request_frames(
        request_id: int, method: str, params: dict[str, object]
    ) -> bytes:
        request = (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params,
                }
            ).encode()
            + b"\n"
        )
        writer.write(request)
        await asyncio.wait_for(writer.drain(), 10)
        frames: list[bytes] = []
        while True:
            # test-contract: transport exact raw frames are required to compare byte-for-byte streams
            frame = await asyncio.wait_for(reader.readline(), 10)
            assert frame, f"server closed before the {method} response"
            frames.append(frame)
            if json.loads(frame).get("id") == request_id:
                return b"".join(frames)

    try:
        await asyncio.wait_for(
            raw_request_frames(1, "hello", {"protocol_version": "1.1", "features": []}),
            30,
        )
        await asyncio.wait_for(
            raw_request_frames(2, "new_session", {"provider": "codex"}), 30
        )
        assert server.controllers.attached().runtime.loop is not None
        profile = tmp_path / "agents" / "specialist.md"
        profile.parent.mkdir(parents=True)
        profile.write_text(
            "---\nname: specialist\ndescription: focused specialist\n"
            "---\nprofile body\n",
            encoding="utf-8",
        )
        prepared_events: list[StreamEvent] = []
        server.controllers.attached().runtime.loop.set_background_event_sink(prepared_events.append)
        await asyncio.wait_for(server.controllers.attached().runtime.loop.refresh_live_config(), 10)
        assert len(prepared_events) == 1

        base_frames = await asyncio.wait_for(raw_request_frames(3, "status", {}), 30)
        await asyncio.wait_for(
            server.controllers.attached().control._event(prepared_events[0], background=True), 10
        )
        actual_frames = await asyncio.wait_for(raw_request_frames(3, "status", {}), 30)

        assert actual_frames == base_frames
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_many_config_changes_reach_negotiated_serve_client_bounded(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["live_config_changed"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        assert server.controllers.attached().runtime.loop is not None
        for index in range(132):
            name = f"item-{index}-" + "x" * 8_000
            for kind, body in (("skills", "skill body"), ("agents", "profile body")):
                path = tmp_path / kind / f"item-{index}.md"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    f"---\nname: {name}\ndescription: focused\n---\n{body}\n",
                    encoding="utf-8",
                )
        prepared_events: list[StreamEvent] = []
        server.controllers.attached().runtime.loop.set_background_event_sink(prepared_events.append)
        await server.controllers.attached().runtime.loop.refresh_live_config()

        assert len(prepared_events) == 1
        await server.controllers.attached().control._event(prepared_events[0], background=True)
        frame = await _read(reader)
        assert frame["params"]["event"] == "config_changed", (
            "bounded config changes became a serve error frame"
        )
        config_event = frame["params"]

        skills = config_event["data"]["changes"]["skills"]
        agents = config_event["data"]["changes"]["agents"]
        assert len(skills["added"]) == 26, "serve skill changes were not bounded"
        assert len(agents["added"]) == 26, "serve agent changes were not bounded"
        assert skills["added"][-1] == "and 107 more"
        assert agents["added"][-1] == "and 107 more"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_active_status_overlays_live_config_without_persisting_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.1", "features": ["live_config_changed"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        assert server.controllers.attached().runtime.loop is not None
        persisted = server.controllers.attached().runtime.metadata.agent_catalog
        profile = tmp_path / "agents" / "specialist.md"
        profile.parent.mkdir(parents=True)
        profile.write_text(
            "---\nname: specialist\ndescription: focused specialist\n"
            "---\nprofile body\n",
            encoding="utf-8",
        )
        await server.controllers.attached().runtime.loop.refresh_live_config()
        from zeta.skills.agent_catalog import AgentCatalog
        from zeta.skills.catalog import SkillCatalog

        snapshot_calls: list[str] = []
        original_skill_snapshot = SkillCatalog.to_snapshot
        original_agent_snapshot = AgentCatalog.to_snapshot

        def skill_snapshot(catalog: SkillCatalog):
            snapshot_calls.append("skills")
            return original_skill_snapshot(catalog)

        def agent_snapshot(catalog: AgentCatalog):
            snapshot_calls.append("agents")
            return original_agent_snapshot(catalog)

        monkeypatch.setattr(SkillCatalog, "to_snapshot", skill_snapshot)
        monkeypatch.setattr(AgentCatalog, "to_snapshot", agent_snapshot)
        status = (await _request(reader, writer, 3, "status", {}))[-1]["result"]

        assert snapshot_calls == [], "status rebuilt active catalog snapshots"
        assert "specialist" in {
            item["name"] for item in status["session"]["agent_catalog"]
        }
        assert server.controllers.attached().runtime.metadata.agent_catalog is persisted
        assert "specialist" not in {item["name"] for item in (persisted or [])}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_maps_non_owner_agent_cancel_through_tool_end(tmp_path: Path) -> None:
    policy_store = ConversationStore(tmp_path)
    policy = ApprovalPolicy(store=policy_store)
    client = ServeControl(
        # a fake server whose one record never closes
        SimpleNamespace(controllers=SimpleNamespace(is_closing=lambda control: False)),
        SimpleNamespace(policy=policy, state=None),
        ForegroundEventPublisher(),
    )
    notifications: list[tuple[str, dict[str, object]]] = []

    async def notify(
        event: str, session_id: str | None, **fields: object
    ) -> None:
        del session_id
        notifications.append((event, fields))

    client._notify = notify
    call = ToolCall("non-owner-cancel", "agent_cancel", {"handle": "root:1:1"})
    await client._event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "agent error: unknown child handle",
                is_error=True,
            ),
        ),
        session_id="session",
        background=True,
    )

    assert notifications[0][0] == "tool_end"
    result = notifications[0][1]["tool_result"]
    assert result["content"] == "agent error: unknown child handle"
    assert result["is_error"] is True
    policy_store.close()


@pytest.mark.asyncio
async def test_serve_maps_real_descendant_status_tool_result(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    for store, handle, target, depth in (
        (root, "root:1", child, 1),
        (child, "root:1:1", grandchild, 2),
    ):
        call = ToolCall(f"agent-{depth}", "agent", {"prompt": "inspect"})
        target.start_agent_lifecycle(
            model="offline", handle=handle,
            started_at=f"2026-11-08T00:00:0{depth}+00:00",
            depth=depth,
            agent_type="general",
            description="nested verifier",
        )
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("running")],
                tool_result=ToolResult(
                    call.id,
                    "running",
                    structured_content={
                        "child_instance_id": handle,
                        "child_session_path": str(target.session_dir),
                    },
                ),
            )
        )
    loop = AgentLoop(
        FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    call = ToolCall("nested-status", "agent_status", {"handle": "root:1:1"})
    result = await loop.tool_registry.execute(call)
    policy_store = ConversationStore(tmp_path / "serve")
    policy = ApprovalPolicy(store=policy_store)
    client = ServeControl(
        # a fake server whose one record never closes
        SimpleNamespace(controllers=SimpleNamespace(is_closing=lambda control: False)),
        SimpleNamespace(policy=policy, state=None),
        ForegroundEventPublisher(),
    )
    notifications: list[tuple[str, dict[str, object]]] = []

    async def notify(
        event: str, session_id: str | None, **fields: object
    ) -> None:
        del session_id
        notifications.append((event, fields))

    client._notify = notify
    await client._event(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                result["content"][0]["text"],
                structured_content=result["structuredContent"],
            ),
        ),
        session_id="session",
        background=True,
    )

    wire_result = notifications[0][1]["tool_result"]
    children = wire_result["structured_content"]["children"]
    assert children[0]["handle"] == "root:1:1"
    assert children[0]["description"] == "nested verifier"
    await loop.close()
    policy_store.close()
    grandchild.close()
    child.close()
    root.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("record", "reason", "description"),
    [
        pytest.param("{broken", "malformed", "malformed", id="malformed"),
        pytest.param(
            json.dumps({"access_token": "x" * (70 * 1024)}),
            "oversized",
            "too large",
            id="oversized",
        ),
    ],
)
async def test_slash_run_mcp_credential_evidence_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record: str,
    reason: str,
    description: str,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir(mode=0o700)
    project.mkdir()
    initialize_storage_home(home)
    (home / "mcp.json").write_text(
        json.dumps(
            {
                "servers": {
                    "live": {
                        "transport": "streamable-http",
                        "url": "https://mcp.test",
                        "enabled": False,
                        "auth": {"type": "oauth"},
                    }
                }
            }
        )
    )
    credential_file = token_store_path("live", home)
    credential_file.parent.mkdir()
    credential_file.write_text(record)

    async def fake_authorize(**_kwargs: object) -> MCPOAuthToken:
        return MCPOAuthToken(
            access_token="recovered-token",
            refresh_token="refresh-token",
            expires_at=None,
            token_type="Bearer",
            scope=None,
            authorization_server="https://auth.test",
            token_endpoint="https://auth.test/token",
            authorization_endpoint="https://auth.test/authorize",
            client_id="client",
            client_secret=None,
            redirect_uri="http://127.0.0.1/callback",
            resource="https://mcp.test",
        )

    monkeypatch.setattr("zeta.mcp.oauth.authorize", fake_authorize)
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer, sid = await _ready_extensions(server)
    try:
        project_config = project / ".zeta" / "mcp.json"

        async def run_mcp(request_id: str, command: str) -> dict[str, object]:
            return (
                await _request(
                    reader,
                    writer,
                    request_id,
                    "slash_run",
                    {"session_id": sid, "text": f"/mcp {command}"},
                )
            )[-1]["result"]

        commands = (
            "add surprise --stdio missing-command",
            "disable surprise",
            "trust surprise",
            "untrust surprise",
            "enable surprise",
        )
        for index, command in enumerate(commands):
            result = await run_mcp(f"mcp-mutation-{index}", command)
            assert result["kind"] == "output"
        assert project_config.exists()
        assert "surprise" in json.loads(project_config.read_text())["servers"]
        removed = await run_mcp("mcp-mutation-remove", "remove surprise")
        assert removed["kind"] == "output"
        assert "surprise" not in json.loads(project_config.read_text())["servers"]

        response = (
            await _request(
                reader,
                writer,
                "mcp-status-error",
                "slash_run",
                {"session_id": sid, "text": "/mcp status"},
            )
        )[-1]["result"]
        expected_text = (
            f"MCP credential file is {description} for 'live': "
            f"{credential_file.absolute()}. "
            "Move this file aside, then run '/mcp auth live'."
        )
        assert response == {
            "kind": "output",
            "text": expected_text,
            "credential_store_error": {
                "code": "mcp_credential_store",
                "reason": reason,
                "server": "live",
                "credential_file": str(credential_file.absolute()),
                "operation": "load",
                "recovery": "move_aside_then_auth",
                "text": expected_text,
            },
        }
        assert credential_file.read_text() == record

        for command, operation in (
            ("/mcp auth live", "load"),
            ("/mcp logout live", "delete"),
        ):
            error_response = (
                await _request(
                    reader,
                    writer,
                    f"mcp-{operation}-error",
                    "slash_run",
                    {"session_id": sid, "text": command},
                )
            )[-1]["result"]
            assert error_response == {
                "kind": "output",
                "text": expected_text,
                "credential_store_error": {
                    "code": "mcp_credential_store",
                    "reason": reason,
                    "server": "live",
                    "credential_file": str(credential_file.absolute()),
                    "operation": operation,
                    "recovery": "move_aside_then_auth",
                    "text": expected_text,
                },
            }
            assert credential_file.read_text() == record

        moved_evidence = credential_file.with_suffix(".evidence")
        credential_file.rename(moved_evidence)
        recovered = (
            await _request(
                reader,
                writer,
                "mcp-auth-recovered",
                "slash_run",
                {"session_id": sid, "text": "/mcp auth live"},
            )
        )[-1]["result"]
        assert recovered["kind"] == "output"
        assert "credential_store_error" not in recovered
        assert json.loads(credential_file.read_text())["token"]["access_token"] == (
            "recovered-token"
        )
        assert moved_evidence.read_text() == record

        logged_out = (
            await _request(
                reader,
                writer,
                "mcp-logout-recovered",
                "slash_run",
                {"session_id": sid, "text": "/mcp logout live"},
            )
        )[-1]["result"]
        assert logged_out == {"kind": "output", "text": "logged out live."}
        assert (await MCPCredentialStore(home=home).load("live")).token is None
    finally:
        await close_serve(server, writer)



@pytest.mark.asyncio
@pytest.mark.parametrize(
    "variant",
    ["oserror", "cancelled"],
)
async def test_delegated_history_failure_still_publishes_approval_end_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    failure = variant
    # The deny settlement is the one publisher: it writes the delegated history,
    # so cancel it inside that write. No runtime route publishes in parallel,
    # so there is no ownership race to force.
    target = tmp_path / "input.txt"
    target.write_text("data")
    agent = ToolCall(
        "agent-one",
        "agent",
        {"prompt": "read", "description": "child", "background": True},
    )
    child_call = ToolCall("history-failure-call", "read", {"path": str(target)})
    backend = DelegatedApprovalBackend(agent, child_call, child_prompt="read")
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    history_write_started = asyncio.Event()
    history_cancelled = asyncio.Event()
    history_calls = 0
    history_release = asyncio.Event()
    original_append = ConversationStore.append_approval_history_async

    async def fail_terminal_history(self, payload):
        nonlocal history_calls
        if payload.get("event") == "approval_end":
            history_calls += 1
            history_write_started.set()
            if failure == "oserror":
                raise OSError("forced delegated history failure")
            try:
                await asyncio.wait_for(history_release.wait(), timeout=10)
            except asyncio.CancelledError:
                history_cancelled.set()
                raise
        return await original_append(self, payload)

    # test-contract: seam the durable store has no deterministic failure hook
    monkeypatch.setattr(
        ConversationStore, "append_approval_history_async", fail_terminal_history
    )

    reader, writer = await _ready(server)
    frames: list[dict[str, Any]] = []
    try:
        parent_session_id = server.controllers.attached().runtime.session_id
        parent_tool_end_written = _observe_controller_write(
            server, monkeypatch, ("tool_end", parent_session_id, agent.id)
        )
        async with asyncio.timeout(10):
            await _request(reader, writer, 3, "send", {"text": "delegate"})
            frames += await read_until(
                reader,
                lambda frame: (
                    frame.get("params", {}).get("event") == "approval_request"
                    and frame["params"]["tool_call"]["id"] == child_call.id
                ),
                what=f"approval_request for {child_call.id}",
            )
            approval = _named_events(frames, "approval_request")[0]
            assert approval["delegated"] is True
            writer.write(
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "deny",
                            "params": {"request_id": approval["request_id"]},
                        }
                    )
                    + "\n"
                ).encode()
            )
            await writer.drain()
            await asyncio.wait_for(history_write_started.wait(), timeout=10)
            owner = None
            if failure == "cancelled":
                await asyncio.wait_for(parent_tool_end_written.wait(), 10)
                record = server.controllers.attached().control._approvals.state.records[
                    (approval["agent_instance_id"], child_call.id)
                ]
                owner = record.settlement
                assert owner is not None and not owner.done()
                owner.cancel()
                await asyncio.wait_for(history_cancelled.wait(), timeout=10)
            approval_owner = (
                "approval_end",
                approval["session_id"],
                approval["request_id"],
            )
            frames += await read_until(
                reader,
                lambda frame: event_owner(frame) == approval_owner,
                what=f"approval_end for {approval['request_id']}",
            )
            assert len(frames_for_call(frames, approval["request_id"])) == 2
            key = (approval["agent_instance_id"], child_call.id)
            if owner is not None:
                # The cancelled owner drains without a hang. A cancelled shield
                # task re-raises CancelledError, so inspect completion rather
                # than awaiting its result.
                done, _ = await asyncio.wait([owner], timeout=10)
                assert owner in done, "publication owner did not drain"
                assert history_calls == 1
                status_frames = await _request(reader, writer, 5, "status")
                frames.extend(status_frames)
                assert status_frames[-1].get("result", {}).get("state") in {
                    "idle",
                    "running",
                }
            else:
                frames += await read_until(
                    reader,
                    lambda frame: frame.get("params", {}).get("event") == "error",
                    what="approval persistence error",
                )
                error = _named_events(frames, "error")[0]
                approval_end = next(
                    index
                    for index, frame in enumerate(frames)
                    if event_owner(frame) == approval_owner
                )
                names = [frame.get("params", {}).get("event") for frame in frames]
                assert approval_end < names.index("error")
                assert error["error"] == {
                    "code": "server_error",
                    "message": "approval history could not be persisted",
                }
                assert error["data"] == {"request_id": approval["request_id"]}
                status_frames = await _request(reader, writer, 5, "status")
                frames.extend(status_frames)
                assert status_frames[-1]["result"]["state"] == "idle"
                health = server.controllers.attached().control._approvals.state.health
                assert health is not None
                assert health.code == "approval_persistence_failed"
            child_tool_owner = (
                "tool_end",
                approval["session_id"],
                child_call.id,
            )
            parent_tool_owner = (
                "tool_end",
                approval["session_id"],
                agent.id,
            )
            # test-contract: seam exact lifecycle order is the protocol contract
            assert_event_order(frames, parent_tool_owner, approval_owner)
            if any(event_owner(frame) == child_tool_owner for frame in frames):
                assert_event_order(frames, approval_owner, child_tool_owner)
            assert key not in server.controllers.attached().control._approvals.state.records
    finally:
        history_release.set()
        await asyncio.wait_for(close_serve(server, writer), timeout=10)


@pytest.mark.asyncio
async def test_approval_end_backpressure_releases_before_tool_and_turn_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("approved")
    call = ToolCall("backpressured-call", "read", {"path": str(target)})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _ready(server)
    write_started = asyncio.Event()
    release_write = asyncio.Event()
    controller = server.connections.legacy_controller_holder
    assert controller is not None
    connection = controller.connection
    original_write = connection._write_physical
    original_enqueue = server.connections._enqueue
    tool_end_started = asyncio.Event()

    async def gated_write(payload: bytes) -> bool:
        frame = json.loads(payload)
        if frame.get("params", {}).get("event") == "approval_end":
            write_started.set()
            await asyncio.wait_for(release_write.wait(), timeout=10)
        return await original_write(payload)

    def record_enqueue(output, frame, *, wake=True):
        payload = json.loads(frame.payload)
        if payload.get("params", {}).get("event") == "tool_end":
            tool_end_started.set()
        return original_enqueue(output, frame, wake=wake)

    # test-contract: seam the transport has no public physical-write backpressure hook
    monkeypatch.setattr(connection, "_write_physical", gated_write)
    # test-contract: seam the bounded queue has no public admission hook
    monkeypatch.setattr(server.connections, "_enqueue", record_enqueue)
    frames: list[dict[str, Any]] = []
    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = await _event(reader, "approval_request")
        # test-contract: transport raw request must remain pending while settlement gates are exercised
        writer.write(
            (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "deny",
                        "params": {"request_id": approval["request_id"]},
                    }
                )
                + "\n"
            ).encode()
        )
        await writer.drain()
        async with asyncio.timeout(10):
            await write_started.wait()
            await tool_end_started.wait()
            release_write.set()
            while not _named_events(frames, "turn_end"):
                frames.append(await _read(reader))
        names = [frame.get("params", {}).get("event") for frame in frames]
        assert len(_named_events(frames, "approval_end")) == 1
        assert (
            names.index("approval_end")
            < names.index("tool_end")
            < names.index("turn_end")
        )
    finally:
        release_write.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_session_history_returns_broken_sent_ledger_activation_notice(
    tmp_path: Path,
) -> None:
    from zeta.project_registry import ProjectRegistry

    workspace = tmp_path / "project"
    workspace.mkdir()
    await asyncio.to_thread(
        ProjectRegistry(tmp_path / "projects").create_project,
        "project",
        "test",
        workspace,
    )
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(
        lambda: manager.create(provider="codex", model="offline", cwd=workspace)
    )
    session_id = opened.metadata.session_id
    ledger = opened.store.session_dir / "project-inbox-sent.json"
    ledger.write_bytes(b"{")
    opened.store.close()
    server = ZetaServer(
        home=tmp_path,
        cwd=workspace,
        port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )
    writer = None
    try:
        activation_error = None
        try:
            await server.controllers.attached().runtime.resume_session(session_id)
        except Exception as exc:  # noqa: BLE001 - base behavior is asserted below
            activation_error = exc
        assert activation_error is None
        reader, writer = await _connect(server)
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        history = (
            await _request(
                reader,
                writer,
                2,
                "session_history",
                {"session_id": session_id},
            )
        )[-1]["result"]["messages"]
        notices = [
            row
            for row in history
            if any(
                block.get("type") == "text"
                and "sent history is incomplete (invalid_json)" in block.get("text", "")
                for block in row["content"]
            )
        ]
        assert len(notices) == 1
        notice = "\n".join(
            block["text"]
            for block in notices[0]["content"]
            if block.get("type") == "text"
        )
        assert notices[0]["role"] == "system"
        assert "file was not changed" in notice
        assert "unless the repaired ledger includes their IDs" in notice
    finally:
        if writer is None:
            await close_serve(server)
        else:
            await close_serve(server, writer)


@pytest.mark.parametrize("surface", ["live", "history"])
@pytest.mark.asyncio
async def test_orphaned_notice_field_in_live_event_and_history(
    tmp_path: Path, surface: str,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        hello = (
            await _request(
                reader,
                writer,
                1,
                "hello",
                {"protocol_version": "1.2", "features": ["child_runs"]},
            )
        )[-1]["result"]
        assert hello["protocol_version"] == "1.2"
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        runtime = server.controllers.attached().runtime
        session_id = runtime.session_id
        dead_lead = f"{session_id}:1"
        orphan_child = f"{session_id}:1:1"
        runtime.loop.set_background_wake_callback(None)
        runtime.loop.set_background_event_sink(None)
        owner = runtime.loop._background_owner
        channel = owner.conversation_channel
        store = runtime.opened.store
        with (
            closing(await asyncio.to_thread(ConversationStore, tmp_path / "lead")) as lead_store,
            closing(await asyncio.to_thread(ConversationStore, tmp_path / "worker")) as worker_store,
        ):
            watcher = asyncio.create_task(asyncio.sleep(0))
            await await_or_fail(watcher, what="fixture watcher")
            owner.register(dead_lead, lambda: None, watcher, parent_store=store)
            owner.register(
                orphan_child, lambda: None, watcher,
                parent_store=lead_store, parent_instance_id=dead_lead,
            )
            bind_notice_owner(owner, worker_store, orphan_child)
            owner.adopt(orphan_child, store)
            owner.unregister(dead_lead)
            try:
                for kind in ORPHAN_NOTICE_KINDS:
                    await publish_child_notice(channel, kind, orphan_child, str(worker_store.session_dir))
            finally:
                owner.unregister(orphan_child)
        # A recovering hold and a root success are board-only: settled, never pending, but every row
        # is still stored once and shown on both surfaces.
        entries = store.agent_notifications(pending_only=False)
        assert [entry.data["kind"] for entry in entries] == list(ORPHAN_NOTICE_KINDS)

        if surface == "live":
            for entry in entries:
                await server.controllers.attached().control._event(
                    StreamEvent(
                        StreamEventType.AGENT_NOTIFICATION,
                        data={**entry.data, "notification_id": entry.id},
                    ),
                    session_id=session_id,
                )
            notifications = [(await _read(reader))["params"] for _ in entries]
            assert [item["event"] for item in notifications] == [
                NOTIFICATION_WIRE_EVENTS[kind] for kind in ORPHAN_NOTICE_KINDS
            ]
            for item in notifications:
                assert item["data"].get("orphaned_from") == dead_lead
        else:
            history = (
                await _request(reader, writer, 3, "session_history", {"session_id": session_id})
            )[-1]["result"]["messages"]
            by_id = {row["id"]: row["notification"] for row in history if "notification" in row}
            for entry in entries:
                assert by_id[entry.id].get("orphaned_from") == dead_lead

        schema = json.loads(
            (Path(__file__).parents[1] / "docs" / "serve-protocol.schema.json").read_text(
                encoding="utf-8"
            )
        )["events"]
        for event_name in ("child_idle", "child_question", "child_hold", "child_stall"):
            props = schema[event_name]["params"]["properties"]["data"]["properties"]
            assert "orphaned_from" in props
        receipt_variants = schema["sub_agent_receipt"]["params"]["properties"]["data"]["anyOf"]
        assert "orphaned_from" in receipt_variants[0]["properties"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("version", ["1.2", "1.1"])
async def test_run_background_limits_reach_live_serve_and_history(tmp_path: Path, version: str) -> None:
    launch = ToolCall("deadline-launch", "run_background", {
        "command": "trap 'exit 0' TERM; read -r line",
        "timeout": 2, "max_output": 4,
    })
    backend = FakeBackend([ScriptedTurn(tool_calls=[launch]), ScriptedTurn([TextContent("done")]), ScriptedTurn([TextContent("done")])])
    server = ZetaServer(home=tmp_path, port=0, provider="codex",
                        backend_factory=lambda provider, model, home: (backend, model or "offline"))
    reader, writer, session_id = await _ready_extensions(server)
    writer.close()
    await asyncio.wait_for(writer.wait_closed(), TIMEOUT)
    reader, writer = await asyncio.wait_for(open_serve_tcp(server), TIMEOUT)
    try:
        hello = (await _request(reader, writer, 10, "hello", {
            "protocol_version": version, "features": ["state_read_v1"] if version == "1.2" else [],
        }))[-1]["result"]
        assert hello["protocol_version"] == version
        registry = server.controllers.attached().runtime.loop.tool_registry
        registry.approval_policy.default = ApprovalDecision.ALLOW
        sent = (await _request(reader, writer, 11, "send", {"text": "start a deadline"}))[-1]
        assert "result" in sent, sent
        started = (await _event(reader, "tool_end"))["tool_result"]
        assert started.get("is_error") is not True, "the live tool must accept limits"
        task_id = started["structured_content"]["task_id"]
        await await_or_fail(registry.background_tasks.wait(task_id), what="durable deadline exit")
        event_name = "task_exit_notification" if version == "1.2" else "sub_agent_receipt"
        terminal = (await _event(reader, event_name))["data"]
        assert terminal["background_phase"] == "task_timeout"
        assert terminal["exit_code"] == 0
        assert terminal["note"] == "timed out after 2s"
        rows = (await _request(reader, writer, 12, "session_history", {"session_id": session_id}))[-1]["result"]["messages"]
        exits = [row for row in rows if (row.get("notification") or {}).get("kind") == "task_exited"]
        assert len(exits) == 1
        assert "timed out" in exits[0]["content"][0]["text"]
        assert terminal["task_id"] == task_id
        await _event(reader, "agent_end")
        writer.close()
        await asyncio.wait_for(writer.wait_closed(), TIMEOUT)
        reader, writer = await asyncio.wait_for(open_serve_tcp(server), TIMEOUT)
        await _request(reader, writer, 13, "hello", {
            "protocol_version": "1.2", "features": ["state_read_v1"],
        })
        resumed = (await _request(reader, writer, 14, "resume", {"session_id": session_id}))[-1]
        assert "result" in resumed, resumed
        replay = (await _request(reader, writer, 15, "session_history", {"session_id": session_id}))[-1]
        replay_exits = [row for row in replay["result"]["messages"]
                        if (row.get("notification") or {}).get("kind") == "task_exited"]
        assert replay_exits == exits
        catalog = (await _request(reader, writer, 16, "state_background_tasks", {
            "session_id": session_id,
        }))[-1]
        assert [(row["task_id"], row["status"]) for row in catalog["result"]["items"]] == [
            (terminal["task_id"], "failed"),
        ]
    finally:
        await close_serve(server, writer)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("fidelity", [False, True], ids=["legacy-wire", "fidelity-wire"])
async def test_workspace_files_send_live_and_history(tmp_path, fidelity, monkeypatch):
    if shutil.which("rg") is None:
        pytest.skip("ripgrep is not installed")
    target = tmp_path / "workspace.txt"
    target.write_text("outside selection\nneedle old\nneedle second\n")
    unlink = os.unlink

    def fail_backup_cleanup(path, **kwargs):
        if str(path).startswith(".zeta-edit."):
            # Let a missing staged name raise FileNotFoundError as it normally would.
            os.stat(path, dir_fd=kwargs.get("dir_fd"))
            raise OSError("backup cleanup failure")
        unlink(path, **kwargs)

    monkeypatch.setattr(os, "unlink", fail_backup_cleanup)
    path = str(target)
    calls = [
        ToolCall("legacy-read", "read", {"path": path, "offset": 1, "limit": 1}),
        ToolCall("ranges", "read", {"files": [{"path": path, "ranges": [[2, 2]]}]}),
        ToolCall("limited", "search", {"pattern": "needle", "paths": [path], "max": 1}),
        ToolCall("change", "edit", {"files": [{"path": path, "edits": [{"old_string": "needle old", "new_string": "changed"}]}]}),
        ToolCall("miss", "edit", {"files": [{"path": path, "edits": [{"old_string": "needle old", "new_string": "retry"}]}]}),
    ]
    backend = FakeBackend([*(ScriptedTurn(tool_calls=[call]) for call in calls), ScriptedTurn([TextContent("done")])])
    server = ZetaServer(home=tmp_path, provider="codex", socket_path=_socket_path(tmp_path),
                        backend_factory=lambda provider, model, home: (backend, model or "offline"))
    reader, writer = await _connect(server)
    try:
        hello = {"protocol_version": "1.1", "features": ["session_history_fidelity"] if fidelity else []}
        await _request(reader, writer, 1, "hello", hello)
        session = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]["result"]["session"]
        frames = await _request(reader, writer, 3, "send", {"text": "workspace tools"})
        for index, call in enumerate(calls, 4):
            if not any(event["request_id"] == call.id for event in _named_events(frames, "approval_request")):
                frames += await _frames_until_event(reader, "approval_request")
            assert _named_events(frames, "approval_request")[-1]["request_id"] == call.id
            frames += await _request(reader, writer, index, "approve", {"request_id": call.id})
        if not _named_events(frames, "agent_end"):
            frames += await _frames_until_event(reader, "agent_end")
        live = {event["tool_call"]["id"]: event for event in _named_events(frames, "tool_end")}
        history = (await _request(reader, writer, 20, "session_history", {"session_id": session["session_id"]}))[-1]["result"]["messages"]
        replay = {row["tool_result"]["tool_call_id"]: row["tool_result"] for row in history if row.get("role") == "tool_result"}
        assert live.keys() == replay.keys() == {call.id for call in calls}
        for call in calls:
            assert live[call.id]["tool_call"]["arguments"] == call.arguments
            assert live[call.id]["tool_result"]["content"] == replay[call.id]["content"]
        assert replay["legacy-read"]["content"] == "needle old"
        assert "2\tneedle old" in replay["ranges"]["content"]
        assert "needle second" not in replay["limited"]["content"]
        assert "match cap" in replay["limited"]["content"]
        assert not live["change"]["tool_result"]["is_error"]
        assert not replay["change"]["is_error"]
        assert "committed with 1 cleanup warning" in replay["change"]["content"]
        assert replay["miss"]["is_error"] and "current excerpt" in replay["miss"]["content"]
        if fidelity:
            committed = replay["change"]["structured_content"]
            assert committed["outcome"] == "committed"
            (backup,) = target.parent.resolve().glob(".zeta-edit.*.tmp")
            assert str(backup) in committed["cleanup_warnings"][0]
            assert "backup cleanup failure" in committed["cleanup_warnings"][0]
            assert committed == live["change"]["tool_result"]["structured_content"]
            conflict = replay["miss"]["structured_content"]
            assert conflict["error"]["message"].startswith("edits 1: old_string not found")
            assert "changed" in conflict["current_excerpt"]["text"]
        assert target.read_text() == "outside selection\nchanged\nneedle second\n"
    finally:
        await close_serve(server, writer)
