
"""Race and wire regressions for serve-owned approval reservation."""

from __future__ import annotations

import ast
import asyncio
import fcntl
import inspect
import json
import os
import threading
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

import zeta.core.session as session_module
import zeta.core.store._async_writes as async_writes_module
from tests.support.branch_reads import resident_entries
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.sockets import short_socket_path as _socket_path
from tests.test_server import (
    TIMEOUT,
    _connect,
    _frames_until_event,
    _named_events,
    _read_raw,
    _request,
)
from zeta.core.approval import ApprovalRequest
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.server import ZetaServer
from zeta.server.handlers import lifecycle, registry
from zeta.server.protocol import EventDescriptor, ProtocolError
from zeta.server.slash_commands import ServerSlashSession
from zeta.tools.agent.approval import ChildApprovalPolicy

pytest_plugins = ("tests.support.socket_fixtures",)


async def _deliver(server: ZetaServer, method: str, params: dict[str, object], features: frozenset[str]) -> dict[str, object]:
    """``send``/``steer`` through the attached record's use, as the serve request does."""
    with server.controllers.owned(None) as use:
        return await getattr(use.control.deliveries, method)(use, params, features)


async def _decide(server: ZetaServer, method: str, request_id: str, scope: str = "once") -> dict[str, object]:
    """Decide through the attached record's use, as the serve request does."""
    with server.controllers.owned(None) as use:
        return await use.control.resolve_approval(use, method, request_id, scope)


def test_approval_lifecycle_state_has_one_writer_in_all_production_modules() -> None:
    root = Path(__file__).parents[1] / "src"
    lifecycle_path = root / "zeta" / "server" / "approval_lifecycle.py"
    record_fields = {
        "target",
        "wire_id",
        "generation",
        "token",
        "phase",
        "state",
        "disposition",
        "request",
        "history_published",
        "published",
        "settlement",
    }
    violations: list[str] = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
            for target in targets:
                if not isinstance(target, ast.Attribute):
                    continue
                function = parents.get(node)
                while function is not None and not isinstance(
                    function, (ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    function = parents.get(function)
                function_name = function.name if function is not None else "<module>"
                writes_lifecycle_state = target.attr == "_state" and (
                    path == lifecycle_path
                    or "approval" in ast.unparse(target.value).lower()
                )
                if writes_lifecycle_state and not (
                    path == lifecycle_path and function_name in {"__init__", "_swap"}
                ):
                    violations.append(f"{path}:{target.lineno}: writes _state")
                owner = target.value.id if isinstance(target.value, ast.Name) else ""
                if target.attr in record_fields and "record" in owner.lower():
                    violations.append(
                        f"{path}:{target.lineno}: writes approval record {target.attr}"
                    )
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            constructor = call.func.id if isinstance(call.func, ast.Name) else ""
            if constructor not in {"ApprovalMachineState", "ApprovalRecord"}:
                continue
            function = parents.get(call)
            while function is not None and not isinstance(
                function, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                function = parents.get(function)
            function_name = function.name if function is not None else "<module>"
            allowed_functions = {
                "ApprovalMachineState": {"__init__", "_swap"},
                "ApprovalRecord": {"_new_record"},
            }
            if (
                path != lifecycle_path
                or function_name not in allowed_functions[constructor]
            ):
                violations.append(f"{path}:{call.lineno}: constructs {constructor}")
    assert not violations, (
        "approval state writes outside lifecycle swap seam: " + ", ".join(violations)
    )


@pytest.mark.asyncio
async def test_delegated_tool_end_survives_approval_history_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, _foreground = await _approval_server(tmp_path)
    child_store = await asyncio.to_thread(ConversationStore, tmp_path / "child")
    call = ToolCall("child-call", "read", {"path": "/tmp/input"})
    child_store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    policy = server.controllers.attached().runtime.policy
    assert policy is not None
    request = ApprovalRequest(call.id, call, child_instance_id="child")
    policy.register_delegated(request, child_store, child_instance_id="child")
    history_started = asyncio.Event()
    release_history = asyncio.Event()
    resolving: asyncio.Task[dict[str, object]] | None = None
    try:
        await await_or_fail(
            server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.TOOL_APPROVAL_START,
                    tool_call=call,
                    data={"agent_instance_id": "child"},
                ),
                session_id=server.controllers.attached().runtime.session_id,
                background=True,
            ),
            what="delegated approval start",
        )
        await await_or_fail(
            _frames_until_event(reader, "approval_request"), what="approval request"
        )
        wire_id = server.controllers.attached().control._approvals.wire_id(request.key)
        original_append = server.controllers.attached().control._approvals._append_delegated_history

        async def hold_history(
            record: object, payload: dict[str, object] | None
        ) -> object:
            history_started.set()
            await await_or_fail(
                release_history.wait(), what="release approval history"
            )
            return await original_append(record, payload)

        # test-contract: seam gates delegated history to force the stale-record order
        monkeypatch.setattr(
            server.controllers.attached().control._approvals, "_append_delegated_history", hold_history
        )
        resolving = asyncio.create_task(
            _decide(server, "deny", wire_id)
        )
        await await_or_fail(history_started.wait(), what="approval history start")
        await await_or_fail(
            server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=call,
                    tool_result=ToolResult(call.id, "child result"),
                    data={"agent_instance_id": "child"},
                ),
                session_id=server.controllers.attached().runtime.session_id,
                background=True,
            ),
            what="child tool end",
        )
        release_history.set()
        await await_or_fail(resolving, what="approval resolution")

        async def read_until_tool_end() -> list[dict[str, object]]:
            frames: list[dict[str, object]] = []
            while True:
                try:
                    raw = await asyncio.wait_for(_read_raw(reader), 10)
                except TimeoutError:
                    return frames
                frame = json.loads(raw)
                frames.append(frame)
                if frame.get("params", {}).get("event") == "tool_end":
                    return frames

        frames = await await_or_fail(
            read_until_tool_end(), timeout=20, what="child tool_end publication"
        )
        assert len(_named_events(frames, "tool_end")) == 1
    finally:
        release_history.set()
        if resolving is not None and not resolving.done():
            resolving.cancel()
        if resolving is not None:
            await await_or_fail(
                asyncio.gather(resolving, return_exceptions=True),
                what="approval resolution cleanup",
            )
        await close_serve(server, writer)
        child_store.close()


@pytest.mark.asyncio
async def test_approval_lifecycle_transition_rejects_unknown_event(
    tmp_path: Path,
) -> None:
    server, _reader, writer, _call = await _approval_server(tmp_path)
    try:
        with pytest.raises(AssertionError, match="unhandled approval lifecycle event"):
            await server.controllers.attached().control._approvals.transition(object())  # type: ignore[arg-type]
    finally:
        await close_serve(server, writer)


class _AbortEvent:
    def __init__(self) -> None:
        self._event = asyncio.Event()

    def is_set(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()

    def set(self, **kwargs: object) -> None:
        del kwargs
        self._event.set()


class _StoreGate:
    """Bounded detached-writer gate: a wrong loop call times out instead of hanging."""

    def __init__(self, store: ConversationStore, method: str) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread_ids: list[int] = []
        self.method = method
        self.session_dir = store.session_dir
        self.bound_original = getattr(store, method)
        self.original = getattr(type(store), method)

    def call(self, *args: object, **kwargs: object) -> object:
        self.thread_ids.append(threading.get_ident())
        self.entered.set()
        assert self.release.wait(timeout=1), (
            f"timed out waiting to release {self.method}"
        )
        return self.bound_original(*args, **kwargs)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def gated(store: ConversationStore, *args: object, **kwargs: object) -> object:
            if store.session_dir != self.session_dir:
                return self.original(store, *args, **kwargs)
            self.thread_ids.append(threading.get_ident())
            self.entered.set()
            assert self.release.wait(timeout=1), (
                f"timed out waiting to release {self.method}"
            )
            return self.original(store, *args, **kwargs)

        gated.__name__ = self.method
        monkeypatch.setattr(ConversationStore, self.method, gated)


async def _wait_thread_gate(gate: _StoreGate) -> None:
    assert await asyncio.to_thread(gate.entered.wait, TIMEOUT)


def _reservation_gate(
    server: ZetaServer, monkeypatch: pytest.MonkeyPatch
) -> asyncio.Event:
    entered = asyncio.Event()
    reserve = getattr(server.controllers.attached().control, "_reserve", None)
    if reserve is not None:

        def gated_reserve(*args: object, **kwargs: object) -> bool:
            result = reserve(*args, **kwargs)
            entered.set()
            return result

        # test-contract: seam patches the attached pair's private hook
        monkeypatch.setattr(server.controllers.attached().control, "_reserve", gated_reserve)
    else:
        terminate = server.controllers.attached().control._terminate_pending_approvals

        async def gated_terminate(*args: object, **kwargs: object) -> None:
            entered.set()
            await terminate(*args, **kwargs)

        # test-contract: seam patches the attached pair's private hook
        monkeypatch.setattr(
            server.controllers.attached().control, "_terminate_pending_approvals", gated_terminate
        )
    return entered


def _terminal_gate(
    server: ZetaServer, monkeypatch: pytest.MonkeyPatch
) -> asyncio.Event:
    entered = asyncio.Event()
    original = server.controllers.attached().control._end_approval

    async def finish(*args: object, **kwargs: object) -> None:
        await original(*args, **kwargs)
        entered.set()

    # test-contract: seam patches the attached pair's private hook
    monkeypatch.setattr(server.controllers.attached().control, "_end_approval", finish)
    return entered


async def _approval_server(
    tmp_path: Path,
    approval_count: int = 1,
    *,
    protocol_version: str = "1.0",
    features: list[str] | None = None,
    approval_reconnect_grace: int = 90,
    backend: FakeBackend | None = None,
) -> tuple[ZetaServer, asyncio.StreamReader, asyncio.StreamWriter, ToolCall]:
    backend = backend or FakeBackend([])
    server = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path),
        provider="codex",
        cwd="/tmp",
        backend_factory=lambda provider, model, home: (
            backend,
            model or "offline",
        ),
        approval_reconnect_grace=approval_reconnect_grace,
    )
    reader, writer = await _connect(server)
    hello: dict[str, object] = {"protocol_version": protocol_version}
    if features is not None:
        hello["features"] = features
    await _request(reader, writer, 1, "hello", hello)
    await _request(reader, writer, 2, "new_session", {"provider": "codex"})
    calls = [
        ToolCall(f"call-{index}", "read", {"path": f"/tmp/input-{index}"})
        for index in range(1, approval_count + 1)
    ]
    server.controllers.attached().runtime.opened.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call) for call in calls]),
        [(call.id, call) for call in calls],
    )
    return server, reader, writer, calls[0]


def _start_event(call: ToolCall) -> StreamEvent:
    return StreamEvent(StreamEventType.TOOL_APPROVAL_START, tool_call=call)


def _end_event(call: ToolCall, decision: str = "abort") -> StreamEvent:
    return StreamEvent(
        StreamEventType.TOOL_APPROVAL_END,
        tool_call=call,
        data={"decision": decision},
    )


@pytest.mark.asyncio
async def test_aborted_approval_without_live_turn_starts_no_recovery_turn(
    tmp_path: Path,
) -> None:
    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        server.controllers.attached().runtime.opened.store.resolve_approval(
            call.id, "abort", reason="child_cleanup"
        )
        with pytest.raises(ProtocolError) as lost:
            await _decide(server, "deny", call.id)

        assert lost.value.code == -32006
        assert server.controllers.attached().control._turn_task is None
        assert server.controllers.attached().runtime.opened.store.approval_state_now(call.id) == (call, "abort")
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_denied_approval_without_live_turn_resumes_model(tmp_path: Path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    server, reader, writer, call = await _approval_server(tmp_path, backend=backend)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        await _decide(server, "deny", call.id)

        resume = server.controllers.attached().control._turn_task
        assert resume is not None
        await await_or_fail(resume, what="denied approval recovery")
        await _request(reader, writer, 3, "send", {"text": "continue"})
        await _frames_until_event(reader, "agent_end")
        assert any(
            message.tool_result is not None
            and message.tool_result.content == "tool execution denied"
            for message in backend.calls[0][0]
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_next_turn_closes_a_recovered_approval_for_every_client(
    tmp_path: Path,
) -> None:
    # The durable request has no live record, as after a restart: the dead
    # turn's request is still answerable until the next turn starts.
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    server, reader, writer, call = await _approval_server(tmp_path, backend=backend)
    try:
        status = (await _request(reader, writer, 3, "status", {}))[-1]["result"]
        assert [row["request_id"] for row in status["pending_approvals"]] == [call.id]

        await _request(reader, writer, 4, "send", {"text": "continue"})
        frames = await _frames_until_event(reader, "agent_end")

        ends = _named_events(frames, "approval_end")
        assert [(end["request_id"], end["data"]["decision"]) for end in ends] == [
            (call.id, "abort")
        ]
        assert ends[0]["data"]["reason"] == "turn_canceled"
        status = (await _request(reader, writer, 5, "status", {}))[-1]["result"]
        assert status["pending_approvals"] == []
        late = await _request(reader, writer, 6, "approve", {"request_id": call.id})
        assert late[-1].get("result", {}).get("decision") != "allow"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_first", [False, True])
async def test_delegated_cleanup_overlaps_worker_resolve_exact_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_first: bool
) -> None:
    server, _reader, writer, _foreground = await _approval_server(tmp_path)
    store = await asyncio.to_thread(ConversationStore, tmp_path / "child")
    call = ToolCall("child-call", "read", {"path": "input"})
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    policy = server.controllers.attached().runtime.policy
    assert policy is not None
    request = ApprovalRequest(call.id, call, child_instance_id="child")
    policy.register_delegated(request, store, child_instance_id="child")
    await server.controllers.attached().control._event(
        StreamEvent(
            StreamEventType.TOOL_APPROVAL_START,
            tool_call=call,
            data={"agent_instance_id": "child"},
        ),
        session_id="parent",
        background=True,
    )
    wire_id = server.controllers.attached().control._approvals.wire_id(request.key)
    gate = _StoreGate(store, "resolve_approval")
    gate.install(monkeypatch)
    try:
        if cleanup_first:
            cleanup = policy.cleanup_delegated("child")
            assert cleanup is not None
            await _wait_thread_gate(gate)
            with pytest.raises(ProtocolError) as loser:
                await _decide(server, "approve", wire_id)
            assert loser.value.code == -32006
            gate.release.set()
            await asyncio.wait_for(cleanup, 10)
            expected = "abort"
        else:
            approve = asyncio.create_task(
                _decide(server, "approve", wire_id)
            )
            await _wait_thread_gate(gate)
            assert policy.cleanup_delegated("child") is None
            gate.release.set()
            result = await asyncio.wait_for(approve, 10)
            assert result["decision"] == "approve"
            expected = "allow"
        await server.controllers.attached().control.wait_for_approval_settlement()
        assert (await store.approval_resolution(call.id))["decision"] == expected
        rows = [entry for entry in resident_entries(store) if entry.type == "approval_resolution"]
        assert len(rows) == 1
        pending = await server.controllers.attached().control.pending_approvals()
        assert all(item["request_id"] != wire_id for item in pending)
        assert policy._delegated == {}
    finally:
        gate.release.set()
        await close_serve(server, writer)
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_first", [False, True])
async def test_same_tick_approval_reservation_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, abort_first: bool
) -> None:
    server, _reader, writer, call = await _approval_server(tmp_path)
    events: list[str] = []
    original_admit = server.controllers.attached().control._admit_controller

    def record(event: str, *args: object, **kwargs: object) -> object:
        events.append(event)
        return original_admit(event, *args, **kwargs)

    # test-contract: seam observe approval admission through the single publication route
    monkeypatch.setattr(server.controllers.attached().control, "_admit_controller", record)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        store = server.controllers.attached().runtime.opened.store
        gate = _StoreGate(store, "resolve_approval")
        gate.install(monkeypatch)
        if abort_first:
            abort = asyncio.create_task(server.controllers.attached().control._terminate_pending_approvals())
            await _wait_thread_gate(gate)
            with pytest.raises(ProtocolError) as loser:
                await _decide(server, "approve", call.id)
            assert loser.value.code == -32006
            gate.release.set()
            await await_or_fail(abort, what="abort-first terminate_pending_approvals")
        else:
            approve = asyncio.create_task(
                _decide(server, "approve", call.id)
            )
            await _wait_thread_gate(gate)
            abort = asyncio.create_task(server.controllers.attached().control._terminate_pending_approvals())
            assert not abort.done()
            gate.release.set()
            result = await await_or_fail(approve, what="resolve_approval approve")
            await await_or_fail(abort, what="terminate_pending_approvals")
            assert result["decision"] == "approve"
        assert gate.thread_ids != [threading.get_ident()]
        rows = [
            entry
            for entry in resident_entries(server.controllers.attached().runtime.opened.store)
            if entry.type == "approval_resolution"
        ]
        assert len(rows) == 1
        assert events.count("approval_end") == 1
    finally:
        gate.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cancelled_handler_before_durable_commit_does_not_cancel_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handler cancellation does not transfer into the settlement owner."""
    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        store = server.controllers.attached().runtime.opened.store
        joined_queue = asyncio.Event()

        # test-contract: seam observes queue admission before durable submission
        monkeypatch.setattr(store, "_async_write_queued", joined_queue.set)
        # Hold the write lock so the settlement parks before it can commit.
        await store._async_write_lock.acquire()
        settlement = asyncio.create_task(
            _decide(server, "approve", call.id)
        )
        try:
            await await_or_fail(joined_queue.wait(), what="approval queue admission")
            settlement.cancel()
        finally:
            store._async_write_lock.release()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(settlement, what="cancelled settlement before commit")
        await server.controllers.attached().control.wait_for_approval_settlement()
        assert (await store.approval_resolution(call.id))["decision"] == "allow"
        assert call.id not in server.controllers.attached().control._approvals.state.records
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cancelled_after_durable_commit_keeps_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deferred cancellation after the commit keeps the durable decision."""
    server, _reader, writer, call = await _approval_server(tmp_path)
    gate: _StoreGate | None = None
    try:
        await server.controllers.attached().control._event(_start_event(call))
        store = server.controllers.attached().runtime.opened.store
        ends: list[object] = []
        original_admit = server.controllers.attached().control._admit_controller

        def record_admit(event: object, *args: object, **kwargs: object) -> object:
            if event == EventDescriptor.APPROVAL_END:
                ends.append(event)
            return original_admit(event, *args, **kwargs)

        # test-contract: seam observe approval admission through the single route
        monkeypatch.setattr(server.controllers.attached().control, "_admit_controller", record_admit)
        gate = _StoreGate(store, "resolve_approval")
        gate.install(monkeypatch)
        settlement = asyncio.create_task(
            _decide(server, "approve", call.id)
        )
        await _wait_thread_gate(gate)
        settlement.cancel()
        gate.release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(settlement, what="cancelled settlement after commit")
        await server.controllers.attached().control.wait_for_approval_settlement()
        resolution = await store.approval_resolution(call.id)
        assert resolution is not None and resolution["decision"] == "allow"
        assert call.id not in server.controllers.attached().control._approvals.state.records
        assert ends.count(EventDescriptor.APPROVAL_END) == 1
    finally:
        if gate is not None:
            gate.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_always_tool_grant_waits_for_durable_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, call = await _approval_server(tmp_path)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        store = server.controllers.attached().runtime.opened.store
        gate = _StoreGate(store, "resolve_approval")

        def fail_after_gate(
            detached: ConversationStore, *args: object, **kwargs: object
        ) -> object:
            del detached, args, kwargs
            raise OSError("disk failed")

        gate.original = fail_after_gate
        gate.install(monkeypatch)
        approval = asyncio.create_task(
            _request(
                reader,
                writer,
                3,
                "approve",
                {"request_id": call.id, "scope": "always_tool"},
            )
        )
        await _wait_thread_gate(gate)
        assert server.controllers.attached().runtime.policy is not None
        assert server.controllers.attached().runtime.policy.session_allow == frozenset()
        gate.release.set()
        frames = await asyncio.wait_for(approval, 10)
        assert frames[-1]["error"]["code"] == -32000
        assert server.controllers.attached().runtime.policy.session_allow == frozenset()
    finally:
        gate.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_delegated_cleanup_during_request_history_write_publishes_no_ghost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, _foreground = await _approval_server(tmp_path)
    child = await asyncio.to_thread(ConversationStore, tmp_path / "child-history-race")
    call = ToolCall("child-history-call", "read", {"path": "input"})
    child.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    policy = server.controllers.attached().runtime.policy
    assert policy is not None
    request = ApprovalRequest(call.id, call, child_instance_id="child")
    events: list[EventDescriptor] = []
    original_publish = server.publish_session_event

    def record_publish(source, event: EventDescriptor, **fields):
        events.append(event)
        return original_publish(source, event, **fields)

    parent = server.controllers.attached().runtime.opened.store
    gate = _StoreGate(parent, "append_approval_history")
    start = None
    try:
        # The independent retention planner also uses the session event route.
        if server._retention_owner is not None:
            await server._retention_owner.stop()
        monkeypatch.setattr(server, "publish_session_event", record_publish)
        gate.install(monkeypatch)
        policy.register_delegated(request, child, child_instance_id="child")
        start = asyncio.create_task(
            server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.TOOL_APPROVAL_START,
                    tool_call=call,
                    data={"agent_instance_id": "child"},
                ),
                session_id="parent",
                background=True,
            )
        )
        await _wait_thread_gate(gate)
        cleanup = policy.cleanup_delegated("child")
        assert cleanup is not None
        gate.release.set()
        await asyncio.wait_for(asyncio.gather(start, cleanup), 10)
        await server.controllers.attached().control.wait_for_approval_settlement()

        history = [
            entry.data for entry in resident_entries(parent) if entry.type == "approval_history"
        ]
        assert [row["event"] for row in history] == [
            "approval_request",
            "approval_end",
        ]
        assert history[-1]["data"] == {
            "decision": "abort",
            "reason": "child_cleanup",
        }
        assert events == []
        assert server.controllers.attached().control.pending_approvals_now() == []
    finally:
        gate.release.set()
        try:
            if start is not None:
                await await_or_fail(
                    asyncio.gather(start, return_exceptions=True), what="approval start cleanup"
                )
        finally:
            await close_serve(server, writer)
            child.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["foreground", "delegated"])
async def test_serve_bound_approval_writes_only_through_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    server, _reader, writer, foreground = await _approval_server(tmp_path)
    child: ConversationStore | None = None
    try:
        policy = server.controllers.attached().runtime.policy
        assert policy is not None
        if path == "foreground":
            call = foreground
            store = server.controllers.attached().runtime.opened.store
            await server.controllers.attached().control._event(_start_event(call))
            abort = partial(
                policy.abort_or_winner,
                call.id,
                capability=object(),  # type: ignore[arg-type]
            )
        else:
            child = await asyncio.to_thread(ConversationStore, tmp_path / "guard-child")
            call = ToolCall("guard-child-call", "read", {"path": "input"})
            child.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call)],
            )
            child_policy = ChildApprovalPolicy(policy, child, "child", "child")
            request = ApprovalRequest(call.id, call, child_instance_id="child")
            policy.register_delegated(request, child, child_instance_id="child")
            await server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.TOOL_APPROVAL_START,
                    tool_call=call,
                    data={"agent_instance_id": "child"},
                ),
                session_id="parent",
                background=True,
            )
            store = child
            abort = partial(
                child_policy.abort_or_winner,
                call.id,
                capability=object(),  # type: ignore[arg-type]
            )

        writers: list[tuple[str, ...]] = []
        original_commit = store.resolve_approval_async

        async def record_writer(*args: object, **kwargs: object) -> object:
            writers.append(tuple(frame.function for frame in inspect.stack()))
            return await original_commit(*args, **kwargs)

        # test-contract: seam records the settlement-owned durable write
        monkeypatch.setattr(store, "resolve_approval_async", record_writer)
        assert await abort() is None
        await asyncio.sleep(0)
        await server.controllers.attached().control.wait_for_approval_settlement()

        assert writers
        assert all("persist_durably" in caller for caller in writers)
    finally:
        await close_serve(server, writer)
        if child is not None:
            child.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["foreground", "delegated"])
async def test_failed_settlement_cancellation_recovery_balances_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    server, _reader, writer, foreground = await _approval_server(tmp_path)
    child: ConversationStore | None = None
    notifications: list[str] = []
    original_admit = server.controllers.attached().control._admit_controller

    def record_admit(event: str, *args: object, **kwargs: object) -> object:
        notifications.append(event)
        return original_admit(event, *args, **kwargs)

    # test-contract: seam observe approval admission through the single publication route
    monkeypatch.setattr(server.controllers.attached().control, "_admit_controller", record_admit)
    try:
        policy = server.controllers.attached().runtime.policy
        assert policy is not None and server.controllers.attached().runtime.loop is not None
        if path == "foreground":
            call = foreground
            store = server.controllers.attached().runtime.opened.store
            authorizer = policy
            key: str | tuple[str, str] = call.id
        else:
            child = await asyncio.to_thread(ConversationStore, tmp_path / "recover-child")
            call = ToolCall("recover-child-call", "bash", {"command": "true"})
            authorizer = ChildApprovalPolicy(policy, child, "child", "child")
            store = child
            key = ("child", call.id)

        capability = server.controllers.attached().runtime.loop.tool_registry.resolve_tool_call_capability(
            call
        )
        if child is not None:
            request = await authorizer.prepare(call, capability=capability)
            assert request is not None
            child.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call, request.audit_facts(), request.audit_display())],
            )
        signal = _AbortEvent()
        authorization = asyncio.create_task(
            authorizer.authorize(call, signal, capability=capability)
        )
        if path == "delegated":
            async with asyncio.timeout(10):
                while key not in server.controllers.attached().control._approvals.state.records:
                    await asyncio.sleep(0)
        await server.controllers.attached().control._event(
            StreamEvent(
                StreamEventType.TOOL_APPROVAL_START,
                tool_call=call,
                data={"agent_instance_id": "child"} if path == "delegated" else {},
            ),
            session_id="parent" if path == "delegated" else None,
            background=path == "delegated",
        )

        original_mutation = async_writes_module.execute_mutation
        writes = 0

        def fail_twice_then_recover(
            writer: ConversationStore,
            command: object,
            expected_generation: int,
        ) -> object:
            nonlocal writes
            if type(command).__name__ == "_ResolveApprovalCommand":
                writes += 1
                if writes <= 2:
                    raise OSError("injected settlement failure")
            return original_mutation(writer, command, expected_generation)

        monkeypatch.setattr(
            async_writes_module, "execute_mutation", fail_twice_then_recover
        )
        monkeypatch.setattr(server.controllers.attached().runtime.loop, "abort", signal.set)
        request_id = server.controllers.attached().control._approvals.wire_id(key)
        with pytest.raises(ProtocolError) as error:
            await _decide(server, "approve", request_id)
        assert error.value.code == -32000
        await server.controllers.attached().control.request_approval_abort(
            call.id,
            child_instance_id="child" if path == "delegated" else None,
            reason="child_cleanup" if path == "delegated" else "turn_canceled",
        )
        assert await asyncio.wait_for(authorization, TIMEOUT) is None
        await server.controllers.attached().control.wait_for_approval_settlement()

        assert writes == 3
        assert await store.approval_resolution(call.id) == {
            "request_id": call.id,
            "decision": "abort",
            "reason": "child_cleanup" if path == "delegated" else "turn_canceled",
        }
        assert notifications.count("approval_request") == 1
        assert notifications.count("approval_end") == 1
        if path == "delegated":
            history = [
                entry.data
                for entry in resident_entries(server.controllers.attached().runtime.opened.store)
                if entry.type == "approval_history"
            ]
            assert [row["event"] for row in history] == [
                "approval_request",
                "approval_end",
            ]
    finally:
        await close_serve(server, writer)
        if child is not None:
            child.close()


async def _make_unhealthy(
    server: ZetaServer, call: ToolCall, monkeypatch: pytest.MonkeyPatch
) -> None:
    await server.controllers.attached().control._event(_start_event(call))
    monkeypatch.setattr(
        ConversationStore,
        "resolve_approval",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk failed")),
    )
    with pytest.raises(ProtocolError) as error:
        await _decide(server, "approve", call.id)
    assert error.value.code == -32000
    assert server.controllers.attached().control.unhealthy()


@pytest.mark.asyncio
async def test_protocol_1_0_persistent_approval_failure_keeps_legacy_status_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, call = await _approval_server(tmp_path)
    try:
        await _make_unhealthy(server, call, monkeypatch)
        assert server.controllers.attached().runtime.loop is not None
        monkeypatch.setattr(
            server.controllers.attached().runtime.loop,
            "transcript_index_failure",
            lambda _session_id: "disk full; pending changes will retry",
        )
        await _read_raw(reader)  # approval_request
        event = json.loads((await _read_raw(reader)).decode())
        assert event["method"] == "event"
        assert event["params"]["event"] == "error"
        assert event["params"]["error"]["code"] == "server_error"
        response = (await _request(reader, writer, 9, "status"))[-1]
        assert response == {
            "jsonrpc": "2.0",
            "id": 9,
            "result": {
                "session": response["result"]["session"],
                "state": "idle",
                "explicit_finish": False,
                "pending_approvals": [],
                "usage": {},
                "compaction_markers": 0,
            },
        }
        assert "health" not in response["result"]
        with pytest.raises(ProtocolError) as error:
            await _decide(server, "approve", call.id)
        assert error.value.code == -32000
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_observer_status_surfaces_viewed_session_health_when_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _controller_reader, controller_writer, call = await _approval_server(
        tmp_path
    )
    observer_reader, observer_writer = await asyncio.open_unix_connection(
        str(server.socket_path)
    )
    await _request(
        observer_reader,
        observer_writer,
        10,
        "hello",
        {
            "protocol_version": "1.2",
            "role": "observer",
            "features": ["serve_observers"],
        },
    )
    try:
        await _make_unhealthy(server, call, monkeypatch)
        assert server.controllers.attached().runtime.loop is not None
        monkeypatch.setattr(
            server.controllers.attached().runtime.loop,
            "transcript_index_failure",
            lambda _session_id: "disk full; pending changes will retry",
        )
        server.controllers.attached().runtime.loop.project_context_health = SimpleNamespace(
            summary=(
                "malformed_memory (p_test/memory/state.md): project memory is malformed"
            )
        )
        response = (await _request(observer_reader, observer_writer, 11, "status"))[-1]
        result = response["result"]
        assert set(result) == {
            "session",
            "state",
            "explicit_finish",
            "max_agent_depth",
            "pending_approvals",
            "usage",
            "compaction_markers",
            "transcript_index_failure",
            "project_context_health",
        }
        assert result["state"] == "idle"
        assert result["transcript_index_failure"] == (
            "disk full; pending changes will retry"
        )
        assert result["project_context_health"] == (
            "malformed_memory (p_test/memory/state.md): project memory is malformed"
        )
        mutation = (
            await _request(
                observer_reader, observer_writer, 12, "send", {"text": "nope"}
            )
        )[-1]
        assert mutation["error"]["data"]["code"] == "observer_read_only"
    finally:
        await close_serve(server, controller_writer)
        observer_writer.close()
        await observer_writer.wait_closed()


@pytest.mark.asyncio
async def test_unhealthy_session_preserves_delivery_id_idempotency_before_mutation_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, call = await _approval_server(tmp_path)
    try:
        store = server.controllers.attached().runtime.opened.store
        session_id = server.controllers.attached().runtime.session_id
        store.append_many(
            [
                (
                    "client_delivery",
                    {
                        "delivery_id": "evicted-id",
                        "method": "send",
                        "status": "delivered",
                        "outcome": {"accepted": True, "session_id": session_id},
                    },
                ),
                *[
                    (
                        "client_delivery",
                        {
                            "delivery_id": f"delivery-filler-{index}",
                            "method": "steer",
                            "status": "queued",
                            "outcome": {"accepted": True},
                        },
                    )
                    for index in range(1_000)
                ],
                (
                    "client_delivery",
                    {
                        "delivery_id": "retained-send",
                        "method": "send",
                        "status": "delivered",
                        "outcome": {"accepted": True, "session_id": session_id},
                    },
                ),
                (
                    "client_delivery",
                    {
                        "delivery_id": "retained-steer",
                        "method": "steer",
                        "status": "queued",
                        "outcome": {"accepted": True},
                    },
                ),
            ]
        )
        await _make_unhealthy(server, call, monkeypatch)
        features = frozenset({"delivery_id"})
        deliveries = server.controllers.attached().control.deliveries
        effects: list[str] = []

        async def record_message(*args: object, **kwargs: object) -> None:
            del args, kwargs
            effects.append("message")

        monkeypatch.setattr(server.controllers.attached().control, "user_message", record_message)
        monkeypatch.setattr(
            server.controllers.attached().control, "start_turn", lambda *args, **kwargs: effects.append("turn")
        )
        assert server.controllers.attached().runtime.loop is not None
        monkeypatch.setattr(
            server.controllers.attached().runtime.loop,
            "steer",
            lambda *args, **kwargs: effects.append("steer"),
        )

        assert await _deliver(
            server, "send",
            {"text": "retry", "delivery_id": "retained-send"}, features
        ) == {"accepted": True, "session_id": session_id, "duplicate": True}
        assert await _deliver(
            server, "steer",
            {"text": "retry", "delivery_id": "retained-steer"}, features
        ) == {"accepted": True, "duplicate": True}
        for method, params in (
            ("send", {"text": "retry", "delivery_id": "evicted-id"}),
            ("steer", {"text": "retry", "delivery_id": "evicted-id"}),
        ):
            with pytest.raises(ProtocolError) as error:
                await _deliver(server, method, params, features)
            assert error.value.code == -32010
        assert (
            deliveries.status({"delivery_id": "retained-send"}, features, lookup=True)["status"]
            == "delivered"
        )
        assert (
            deliveries.status({"delivery_id": "evicted-id"}, features, lookup=True)["status"]
            == "evicted"
        )
        assert (
            deliveries.status({"delivery_id": "unknown"}, features, lookup=True)["status"]
            == "unknown"
        )
        for params in (
            {"text": "new", "delivery_id": "new-id"},
            {"text": "unkeyed"},
        ):
            with pytest.raises(ProtocolError) as error:
                await _deliver(server, "send", params, features)
            assert error.value.code == -32000
        assert effects == []

        response = (
            await _request(reader, writer, 90, "resume", {"session_id": session_id})
        )[-1]
        assert "result" in response
        assert not server.controllers.attached().control.unhealthy()
        result = await _deliver(
            server, "send",
            {"text": "recovered", "delivery_id": "recovered-id"}, features
        )
        assert result == {"accepted": True, "session_id": session_id}
        assert effects == ["message", "turn"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_unhealthy_session_rejects_every_loaded_session_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = ["abort_scope", "delivery_id", "turn_context"]
    server, reader, writer, call = await _approval_server(
        tmp_path, protocol_version="1.2", features=features
    )
    try:
        await _make_unhealthy(server, call, monkeypatch)
        session_id = server.controllers.attached().runtime.session_id
        params_by_method: dict[str, dict[str, object]] = {
            "abort": {},
            "approve": {"request_id": call.id},
            "clear_steering": {},
            "deny": {"request_id": call.id},
            "fork_message": {"session_id": session_id, "message_id": "missing"},
            "rename_session": {"session_id": session_id, "name": "changed"},
            "repair_transcript": {"session_id": session_id, "confirm": True},
            "revoke_session_grants": {"clear": True},
            "send": {"text": "blocked"},
            "send_images": {"session_id": session_id, "text": "blocked", "images": []},
            "set_compaction": {"session_id": session_id, "mode": "eviction"},
            "set_settings": {
                "session_id": session_id,
                "model": server.controllers.attached().runtime.model,
                "approval_mode": "ask",
            },
            "set_turn_context": {"text": "blocked"},
            "slash_run": {"session_id": session_id, "text": "/status"},
            "steer": {"text": "blocked"},
            "switch_branch": {"session_id": session_id, "head_id": "missing"},
        }
        old_state = server.controllers.attached().runtime.state
        old_metadata = server.controllers.attached().runtime.metadata.to_dict()
        old_entries = tuple(resident_entries(server.controllers.attached().runtime.opened.store))
        for request_id, method in enumerate(params_by_method, 20):
            response = (
                await _request(
                    reader, writer, request_id, method, params_by_method[method]
                )
            )[-1]
            assert "error" in response, (method, response)
            assert response["error"]["code"] == -32000, method
            assert server.controllers.attached().runtime.state is old_state
            assert server.controllers.attached().runtime.metadata.to_dict() == old_metadata
            assert tuple(resident_entries(server.controllers.attached().runtime.opened.store)) == old_entries

        read_requests = {
            "delivery_status": {"delivery_id": "unknown"},
            "list_sessions": {},
            "model_catalog": {"session_id": session_id},
            "session_history": {"session_id": session_id},
            "session_settings": {"session_id": session_id},
            "session_tree": {"session_id": session_id},
            "slash_list": {"session_id": session_id},
            "status": {},
        }
        for request_id, (method, params) in enumerate(read_requests.items(), 50):
            response = (await _request(reader, writer, request_id, method, params))[-1]
            assert "result" in response, method

        recovered = (
            await _request(reader, writer, 70, "new_session", {"provider": "codex"})
        )[-1]
        assert "result" in recovered
        assert not server.controllers.attached().control.unhealthy()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["new_session", "missing_resume", "failed_resume"])
async def test_failed_recovery_keeps_session_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recovery: str
) -> None:
    server, reader, writer, call = await _approval_server(tmp_path)
    try:
        await _make_unhealthy(server, call, monkeypatch)
        old_state = server.controllers.attached().runtime.state
        method = "new_session" if recovery == "new_session" else "resume"
        params: dict[str, str] = {"provider": "codex"}
        if recovery == "missing_resume":
            params = {"session_id": "missing-session"}
        elif recovery == "failed_resume":
            opened = await asyncio.to_thread(
                server.controllers.attached().runtime.manager.create,
                provider="codex",
                model="offline",
                cwd=tmp_path,
            )
            params = {"session_id": opened.metadata.session_id}
            await asyncio.to_thread(opened.store.close)
        if recovery != "missing_resume":

            async def fail_setup(*args: object, **kwargs: object) -> None:
                del args, kwargs
                raise OSError("setup failed")

            # test-contract: seam patches the attached pair's private hook
            monkeypatch.setattr(server.controllers.attached().runtime, "_run_setup", fail_setup)

        response = (await _request(reader, writer, 9, method, params))[-1]
        assert "error" in response
        assert server.controllers.attached().runtime.state is old_state
        assert server.controllers.attached().control.unhealthy()
        mutation = (await _request(reader, writer, 10, "send", {"text": "blocked"}))[-1]
        assert mutation["error"]["code"] == -32000
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_unhealthy_same_session_resume_reopens_and_clears_after_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, call = await _approval_server(tmp_path)
    try:
        await _make_unhealthy(server, call, monkeypatch)
        session_id = server.controllers.attached().runtime.session_id
        old_store = server.controllers.attached().runtime.opened.store
        response = (
            await _request(reader, writer, 9, "resume", {"session_id": session_id})
        )[-1]
        assert "result" in response
        assert server.controllers.attached().runtime.session_id == session_id
        assert server.controllers.attached().runtime.opened.store is not old_store
        assert not server.controllers.attached().control.unhealthy()
        assert (await _request(reader, writer, 10, "send", {"text": "recovered"}))[-1][
            "result"
        ]["accepted"] is True
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_unhealthy_same_session_resume_failure_does_not_clear_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, reader, writer, call = await _approval_server(tmp_path)
    try:
        await _make_unhealthy(server, call, monkeypatch)
        session_id = server.controllers.attached().runtime.session_id
        # test-contract: seam patches the attached pair's private hook
        monkeypatch.setattr(
            server.controllers.attached().runtime,
            "_run_setup",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("replay failed")),
        )
        response = (
            await _request(reader, writer, 9, "resume", {"session_id": session_id})
        )[-1]
        assert response["error"]["code"] == -32000
        assert server.controllers.attached().control.unhealthy()
        assert server.controllers.attached().runtime.opened is None
        mutation = (await _request(reader, writer, 10, "send", {"text": "blocked"}))[-1]
        assert mutation["error"]["code"] == -32003
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_forced_resume_cancel_during_close_finishes_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, call = await _approval_server(tmp_path)
    old_state = server.controllers.attached().runtime.state
    assert old_state is not None
    old_store = old_state.opened.store
    session_dir = old_store.session_dir.resolve()
    entered = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()
    original_close = old_state.loop.close

    async def gated_close(*args: object, **kwargs: object) -> tuple[str, ...]:
        entered.set()
        await asyncio.wait_for(release.wait(), 10)
        result = await original_close(*args, **kwargs)
        completed.set()
        return result

    monkeypatch.setattr(old_state.loop, "close", gated_close)
    try:
        await _make_unhealthy(server, call, monkeypatch)
        resume = asyncio.create_task(
            server.controllers.attached().runtime.resume_session(old_state.session_id, force=True)
        )
        await asyncio.wait_for(entered.wait(), TIMEOUT)
        resume.cancel()
        await asyncio.sleep(0)
        assert server.controllers.attached().runtime.state is old_state
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(resume, 10)
        assert completed.is_set()
        assert server.controllers.attached().runtime.state is None
        assert old_store._closed
        assert not old_state.loop._background_child_watchers
        assert not [task for task in old_state.loop._tracked_tasks if not task.done()]
        assert old_state.loop.step_delivery is None
        mount_task = old_state.loop._mcp_mount_task
        assert mount_task is None or mount_task.done()
        reopened = await asyncio.to_thread(
            server.controllers.attached().runtime.manager.open, old_state.session_id
        )
        try:
            assert reopened.metadata.session_id == old_state.session_id
        finally:
            await asyncio.to_thread(reopened.store.close)
        # Retention can take its own session locks after the runtime releases them.
        if server._retention_owner is not None:
            await server._retention_owner.stop()
        fd_directory = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        leaked_targets = []
        for name in os.listdir(fd_directory):
            try:
                if fd_directory == "/proc/self/fd":
                    target = os.readlink(f"{fd_directory}/{name}")
                else:
                    raw = fcntl.fcntl(int(name), fcntl.F_GETPATH, b"\0" * 1024)
                    target = os.fsdecode(raw.rstrip(b"\0"))
            except OSError:
                continue
            if target == str(session_dir) or target.startswith(
                f"{session_dir}{os.sep}"
            ):
                leaked_targets.append(target)
        assert leaked_targets == []
    finally:
        release.set()
        if not old_store._closed:
            await server.controllers.attached().runtime._close_state(old_state)
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["close", "setup", "install"])
async def test_forced_resume_cancellation_at_each_boundary_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        await _make_unhealthy(server, call, monkeypatch)
        runtime = server.controllers.attached().runtime
        session_id = runtime.session_id
        original_close = runtime._close_state
        original_setup = runtime._run_setup
        cancelled = asyncio.CancelledError()

        async def cancel_close(state):
            await original_close(state)
            if boundary == "close":
                raise cancelled

        async def cancel_setup(*args, **kwargs):
            if boundary == "setup":
                raise cancelled
            return await original_setup(*args, **kwargs)

        def cancel_install(state):
            if boundary == "install":
                raise cancelled

        monkeypatch.setattr(runtime, "_close_state", cancel_close)
        monkeypatch.setattr(runtime, "_run_setup", cancel_setup)
        monkeypatch.setattr(runtime, "_bind_background_event_sink", cancel_install)
        with pytest.raises(asyncio.CancelledError):
            await runtime.resume_session(session_id, force=True)
        assert runtime.opened is None
        assert runtime.state is None
        assert server.controllers.attached().control.unhealthy()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_durable_failure_is_fail_closed_and_documented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        events: list[tuple[str, str | None]] = []
        aborted: list[bool] = []
        original_admit = server.controllers.attached().control._admit_controller

        def record_admit(event: str, *args: object, **kwargs: object) -> object:
            error = kwargs.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            events.append((event, code))
            return original_admit(event, *args, **kwargs)

        # test-contract: seam observe approval admission through the single publication route
        monkeypatch.setattr(server.controllers.attached().control, "_admit_controller", record_admit)
        assert server.controllers.attached().runtime.loop is not None
        monkeypatch.setattr(
            server.controllers.attached().runtime.loop,
            "abort",
            lambda **kwargs: aborted.append(True),
        )
        monkeypatch.setattr(
            ConversationStore,
            "resolve_approval",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk failed")),
        )
        with pytest.raises(ProtocolError) as error:
            await _decide(server, "approve", call.id)
        assert error.value.code == -32000
        assert aborted == [True]

        await server.controllers.attached().control.request_approval_abort(
            call.id,
            reason="turn_canceled",
        )
        await server.controllers.attached().control.wait_for_approval_settlement()

        assert events == [
            ("error", "server_error"),
            ("approval_end", None),
        ]
        assert server.controllers.attached().control.pending_approvals_now() == []
        assert not server.controllers.attached().control.has_pending_approvals()
        assert server.controllers.attached().control._approvals.state.records == {}
        with pytest.raises(ProtocolError) as later:
            await _decide(server, "approve", call.id)
        assert later.value.code == -32000

    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_persistent_failure_removes_many_live_child_approvals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, _call = await _approval_server(tmp_path)
    stores: list[ConversationStore] = []
    events: list[str] = []
    original_admit = server.controllers.attached().control._admit_controller

    def record_admit(event: str, *args: object, **kwargs: object) -> object:
        events.append(event)
        return original_admit(event, *args, **kwargs)

    # test-contract: seam observe approval admission through the single publication route
    monkeypatch.setattr(server.controllers.attached().control, "_admit_controller", record_admit)
    assert server.controllers.attached().runtime.loop is not None
    monkeypatch.setattr(server.controllers.attached().runtime.loop, "abort", lambda **kwargs: None)
    policy = server.controllers.attached().runtime.policy
    assert policy is not None
    try:
        for index in range(4):
            child_id = f"child-{index}"
            call = ToolCall(f"child-call-{index}", "read", {"path": "input"})
            store = await asyncio.to_thread(ConversationStore, tmp_path / child_id)
            stores.append(store)
            store.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call)],
            )
            request = ApprovalRequest(call.id, call, child_instance_id=child_id)
            policy.register_delegated(request, store, child_instance_id=child_id)
            await server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.TOOL_APPROVAL_START,
                    tool_call=call,
                    data={"agent_instance_id": child_id},
                ),
                session_id="parent",
                background=True,
            )
            monkeypatch.setattr(
                ConversationStore,
                "resolve_approval",
                lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk failed")),
            )

        first_key = ("child-0", "child-call-0")
        with pytest.raises(ProtocolError) as error:
            await _decide(
                server,
                "approve", server.controllers.attached().control._approvals.wire_id(first_key)
            )
        assert error.value.code == -32000

        for index in range(4):
            await server.controllers.attached().control.request_approval_abort(
                f"child-call-{index}",
                child_instance_id=f"child-{index}",
                reason="child_cleanup",
            )
        await server.controllers.attached().control.wait_for_approval_settlement()

        assert events.count("error") == 1
        assert events.count("approval_end") == 4
        assert not server.controllers.attached().control.has_pending_approvals()
        assert server.controllers.attached().control._approvals.state.records == {}
    finally:
        await close_serve(server, writer)
        for store in stores:
            store.close()


@pytest.mark.asyncio
async def test_legacy_status_bytes_match_main_from_resident_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = iter(range(1000, 1100))
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=next(ids)))
    monkeypatch.setattr(session_module, "_now", lambda: "2026-01-01T00:00:00+00:00")
    server, reader, writer, call = await _approval_server(tmp_path, approval_count=65)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        await _read_raw(reader)
        assert next(iter(server.connections.clients()), None) is not None
        monkeypatch.setattr(
            lifecycle, "session_snapshot", lambda client, controller: {"session_id": "fixed"}
        )
        expected = (
            Path(__file__).parent
            / "fixtures"
            / "serve_approval_status_origin_main.jsonl"
        ).read_bytes()
        writer.write(b'{"jsonrpc":"2.0","id":9,"method":"status","params":{}}\n')
        await writer.drain()
        actual = await _read_raw(reader)
        assert actual == expected
        assert b"resolution_pending" not in actual
        assert b"pending_approvals_truncated" not in actual
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_legacy_disconnect_abort_is_off_loop_and_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = (
        Path(__file__).parent
        / "fixtures"
        / "serve_approval_disconnect_origin_main.jsonl"
    ).read_bytes()
    assert expected.endswith(b"\n")
    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        store = server.controllers.attached().runtime.opened.store
        gate = _StoreGate(store, "resolve_approval")
        gate.install(monkeypatch)
        released = asyncio.create_task(server.controllers.attached().control.controller_released())
        await _wait_thread_gate(gate)
        responsive = asyncio.Event()
        asyncio.get_running_loop().call_soon(responsive.set)
        await asyncio.wait_for(responsive.wait(), TIMEOUT)
        gate.release.set()
        await asyncio.wait_for(released, 10)
        assert gate.thread_ids != [threading.get_ident()]
        resolution = await server.controllers.attached().runtime.opened.store.approval_resolution(call.id)
        actual = (json.dumps(resolution, separators=(",", ":")) + "\n").encode()
        assert actual == expected
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_bound_delegated_never_touches_policy_registry(
    tmp_path: Path,
) -> None:
    server, _reader, writer, _call = await _approval_server(tmp_path)
    child = await asyncio.to_thread(ConversationStore, tmp_path / "child")
    call = ToolCall("child-call", "read", {"path": "input"})
    child.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    request = ApprovalRequest(call.id, call, child_instance_id="child")
    policy = server.controllers.attached().runtime.policy
    assert policy is not None
    late: ConversationStore | None = None
    try:
        policy.register_delegated(request, child, child_instance_id="child")
        assert policy._delegated == {}
        cleanup = policy.cleanup_delegated("child")
        assert policy._delegated == {}
        if cleanup is not None:
            await asyncio.wait_for(cleanup, 10)

        await server.close()
        late = await asyncio.to_thread(ConversationStore, tmp_path / "late-child")
        late_call = ToolCall("late-call", "read", {"path": "late"})
        late.append_message_with_approval_requests(
            Message(MessageRole.ASSISTANT, [ToolUseContent(late_call)]),
            [(late_call.id, late_call)],
        )
        late_request = ApprovalRequest(
            late_call.id, late_call, child_instance_id="late-child"
        )
        policy.register_delegated(late_request, late, child_instance_id="late-child")
        await server.controllers.attached().control.wait_for_approval_settlement()
        assert late.approval_resolution_now(late_call.id)["decision"] == "abort"
        policy.cleanup_delegated("late-child")
        assert policy._delegated == {}
    finally:
        await close_serve(server, writer)
        if late is not None:
            late.close()
        child.close()


@pytest.mark.asyncio
async def test_slash_and_named_settings_read_serve_control_not_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        policy = server.controllers.attached().runtime.policy
        assert policy is not None and next(iter(server.connections.clients()), None) is not None
        monkeypatch.setattr(
            policy,
            "pending_requests",
            lambda: (_ for _ in ()).throw(AssertionError("store read")),
        )
        session = ServerSlashSession(server.controllers.attached().runtime)
        session._approval_control = server.controllers.attached().control
        status = session.slash_status()
        assert status.pending_approvals == ("call-1 (read)",)
        with pytest.raises(ProtocolError) as error:
            await registry.set_settings(
                next(iter(server.connections.clients()), None),
                "set-settings",
                {
                    "session_id": server.controllers.attached().runtime.session_id,
                    "model": server.controllers.attached().runtime.metadata.model,
                    "approval_mode": "ask",
                },
                server.controllers.attached(),
            )
        assert error.value.code == -32004
    finally:
        await close_serve(server, writer)


_APPROVAL_SETTLEMENT_CASES = [
    *(
        pytest.param(
            requested,
            "none",
            write,
            "foreground",
            id=f"foreground-{requested}-none-{write}",
        )
        for requested in ("allow", "always_tool", "deny")
        for write in ("ok", "raise")
    ),
    *(
        pytest.param(
            requested,
            "cancel",
            write,
            "foreground",
            id=f"foreground-{requested}-cancel-{write}",
        )
        for requested in ("allow", "always_tool", "deny")
        for write in ("ok", "raise")
    ),
    pytest.param(
        "allow", "disconnect", "ok", "foreground", id="foreground-allow-disconnect-ok"
    ),
    pytest.param("deny", "expiry", "ok", "foreground", id="foreground-deny-expiry-ok"),
    pytest.param(
        "always_tool",
        "shutdown",
        "ok",
        "foreground",
        id="foreground-always_tool-shutdown-ok",
    ),
    *(
        pytest.param(
            requested, event, "ok", "delegated", id=f"delegated-{requested}-{event}-ok"
        )
        for requested in ("allow", "deny")
        for event in ("none", "child_cleanup")
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested, competing_event, write_result, path", _APPROVAL_SETTLEMENT_CASES
)
async def test_confirmed_durable_outcome_controls_all_approval_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    competing_event: str,
    write_result: str,
    path: str,
) -> None:
    """Cover feasible ownership races; always_tool is foreground-only, and child cleanup is delegated-only."""
    server, reader, writer, foreground_call = await _approval_server(tmp_path)
    child: ConversationStore | None = None
    release = threading.Event()
    try:
        policy = server.controllers.attached().runtime.policy
        assert policy is not None
        if path == "foreground":
            call = foreground_call
            store = server.controllers.attached().runtime.opened.store
            await server.controllers.attached().control._event(_start_event(call))
            request_id = call.id
        else:
            child = await asyncio.to_thread(ConversationStore, tmp_path / "matrix-child")
            call = ToolCall("matrix-child-call", "read", {"path": "input"})
            child.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call)],
            )
            request = ApprovalRequest(call.id, call, child_instance_id="child")
            policy.register_delegated(request, child, child_instance_id="child")
            await server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.TOOL_APPROVAL_START,
                    tool_call=call,
                    data={"agent_instance_id": "child"},
                ),
                session_id="parent",
                background=True,
            )
            store = child
            request_id = server.controllers.attached().control._approvals.wire_id(request.key)

        original_resolve = store.resolve_approval
        original_writer_resolve = ConversationStore.resolve_approval
        entered = threading.Event()
        calls = 0
        writer_paths: list[tuple[str, ...]] = []

        def gated_resolve(
            detached: ConversationStore, *args: object, **kwargs: object
        ) -> bool:
            nonlocal calls
            calls += 1
            writer_paths.append(tuple(frame.function for frame in inspect.stack()))
            entered.set()
            assert release.wait(timeout=1)
            if write_result == "raise" and calls == 1:
                raise OSError("matrix write failed")
            return original_writer_resolve(detached, *args, **kwargs)

        gated_resolve.__name__ = "resolve_approval"
        monkeypatch.setattr(ConversationStore, "resolve_approval", gated_resolve)
        method = "deny" if requested == "deny" else "approve"
        params = {"request_id": request_id}
        if requested == "always_tool":
            params["scope"] = "always_tool"
        rpc = asyncio.create_task(_request(reader, writer, 40, method, params))
        assert await asyncio.to_thread(entered.wait, TIMEOUT)

        reasons = {
            "cancel": "turn_canceled",
            "disconnect": "controller_disconnected",
            "child_cleanup": "child_cleanup",
            "expiry": "grace_expired",
            "shutdown": "controller_disconnected",
        }
        if competing_event != "none":
            original_resolve(call.id, "abort", reason=reasons[competing_event])
        release.set()
        frames = await await_or_fail(rpc, what="test await")
        await server.controllers.attached().control.wait_for_approval_settlement()

        resolution = await store.approval_resolution(call.id)
        assert resolution is not None
        response = frames[-1]
        aborted = competing_event != "none" or write_result == "raise"
        assert resolution["decision"] == (
            "abort" if aborted else "deny" if requested == "deny" else "allow"
        )
        if aborted:
            # the decision lost to a durable abort: it had no effect (ZETA-242)
            assert response["error"]["code"] == -32006
        else:
            assert response["result"]["decision"] == method
        granted = policy.session_allow != frozenset()
        assert granted is (
            requested == "always_tool" and resolution["decision"] == "allow"
        )
        key = call.id if path == "foreground" else ("child", call.id)
        assert key not in server.controllers.attached().control._approvals.state.records
        assert writer_paths
        assert all("_run_committed_mutation" in caller for caller in writer_paths)
        if path == "delegated":
            history = [
                entry.data
                for entry in resident_entries(server.controllers.attached().runtime.opened.store)
                if entry.type == "approval_history"
            ]
            assert [row["event"] for row in history] == [
                "approval_request",
                "approval_end",
            ]
    finally:
        release.set()
        await close_serve(server, writer)
        if child is not None:
            child.close()


@pytest.mark.asyncio
async def test_persistent_approval_failure_aborts_session_owned_children(
    tmp_path: Path,
) -> None:
    server, _reader, writer, _foreground = await _approval_server(tmp_path)
    child = await asyncio.to_thread(ConversationStore, tmp_path / "session-child")
    call = ToolCall("session-child-call", "read", {"path": "input"})
    child.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    policy = server.controllers.attached().runtime.policy
    assert policy is not None
    request = ApprovalRequest(call.id, call, child_instance_id="child")
    policy.register_delegated(request, child, child_instance_id="child")
    try:
        await server.controllers.attached().control._event(
            StreamEvent(
                StreamEventType.TOOL_APPROVAL_START,
                tool_call=call,
                data={"agent_instance_id": "child"},
            ),
            session_id="parent",
            background=True,
        )
        await server.controllers.attached().control.controller_released()
        resolution = await child.approval_resolution(call.id)
        assert resolution is not None
        assert resolution["decision"] == "abort"
        assert resolution["reason"] in {
            "child_cleanup",
            "controller_disconnected",
        }
        assert not server.controllers.attached().control._approvals.state.records
        assert not server.controllers.attached().control.has_pending_approvals()
    finally:
        await close_serve(server, writer)
        child.close()


@pytest.mark.asyncio
async def test_concurrent_delegated_history_uses_store_durable_writer(
    tmp_path: Path,
) -> None:
    store = await asyncio.to_thread(ConversationStore, tmp_path / "concurrent-history")
    tool_call = ToolCall("concurrent-call", "read", {"path": "input"})

    async def write_pair(request_id: str) -> None:
        request = {
            "event": "approval_request",
            "request_id": request_id,
            "tool_call": tool_call.to_dict(),
            "delegated": True,
            "agent_instance_id": request_id,
        }
        end = {
            "event": "approval_end",
            "request_id": request_id,
            "tool_call": tool_call.to_dict(),
            "data": {"decision": "abort", "reason": "child_cleanup"},
            "reason": "child_cleanup",
        }
        await store.append_approval_history_async(request)
        await asyncio.wait_for(store.append_approval_history_async(end), 10)

    try:
        await asyncio.wait_for(
            asyncio.gather(write_pair("wire-a"), write_pair("wire-b")), 10
        )
        history = [
            entry.data for entry in resident_entries(store) if entry.type == "approval_history"
        ]
        assert len(history) == 4
        for request_id in ("wire-a", "wire-b"):
            rows = [row for row in history if row["request_id"] == request_id]
            assert [row["event"] for row in rows] == [
                "approval_request",
                "approval_end",
            ]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_approval_lifecycle_has_no_records_after_release(
    tmp_path: Path,
) -> None:
    server, _reader, writer, call = await _approval_server(tmp_path)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        await server.controllers.attached().control.controller_released()
        await server.controllers.attached().control.wait_for_approval_settlement()
        assert server.controllers.attached().control._approvals.state.records == {}
        assert server.controllers.attached().control._approvals.active_keys() == ()
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_persistence_failure_requests_turn_cancel_without_awaiting_reentrant_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, _call = await _approval_server(tmp_path)
    try:
        called: list[bool] = []
        monkeypatch.setattr(
            server.controllers.attached().control,
            "request_turn_failure",
            lambda: called.append(True),
        )
        server.controllers.attached().control.request_turn_failure()
        await asyncio.sleep(0)
        assert called == [True]
    finally:
        await close_serve(server, writer)


async def test_failed_delegated_request_write_settles_cleanup_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, _foreground = await _approval_server(tmp_path)
    child = await asyncio.to_thread(ConversationStore, tmp_path / "failed-start-child")
    call = ToolCall("failed-start-call", "read", {"path": "input"})
    child.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]), [(call.id, call)]
    )
    policy = server.controllers.attached().runtime.policy
    assert policy is not None
    request = ApprovalRequest(call.id, call, child_instance_id="child")
    parent = server.controllers.attached().runtime.opened.store

    async def fail_history(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("request history failed")

    monkeypatch.setattr(parent, "append_approval_history_async", fail_history)
    try:
        policy.register_delegated(request, child, child_instance_id="child")
        start = asyncio.create_task(
            server.controllers.attached().control._event(
                StreamEvent(
                    StreamEventType.TOOL_APPROVAL_START,
                    tool_call=call,
                    data={"agent_instance_id": "child"},
                ),
                session_id="parent",
                background=True,
            )
        )
        async with asyncio.timeout(10):
            while ("child", call.id) not in server.controllers.attached().control._approvals.state.records:
                await asyncio.sleep(0)
        cleanup = policy.cleanup_delegated("child")
        cleanup_task = asyncio.ensure_future(cleanup) if cleanup is not None else None
        await asyncio.wait_for(
            asyncio.gather(start, *(task for task in [cleanup_task] if task)), 10
        )

        assert await child.approval_resolution(call.id) == {
            "request_id": call.id,
            "decision": "abort",
            "reason": "child_cleanup",
        }
        assert ("child", call.id) not in server.controllers.attached().control._approvals.state.records
        history = [
            entry.data for entry in resident_entries(parent) if entry.type == "approval_history"
        ]
        assert history == []
    finally:
        await close_serve(server, writer)
        child.close()


async def _wait_controller_release(server: ZetaServer) -> None:
    for _ in range(100):
        if (
            server.connections is not None
            and server.connections.legacy_controller_holder is None
        ):
            return
        await asyncio.sleep(0)
    raise AssertionError("controller was not released")


@pytest.mark.asyncio
async def test_approval_reconnect_drop_replay_and_approve_same_id(
    tmp_path: Path,
) -> None:
    target = tmp_path / "input.txt"
    target.write_text("reconnected")
    call = ToolCall("call-1", "read", {"path": str(target)})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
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
    replay_writer: asyncio.StreamWriter | None = None
    try:
        await _request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.2", "features": ["approval_reconnect"]},
        )
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "read it"})
        request = (await _frames_until_event(reader, "approval_request"))[-1]["params"]
        assert request["request_id"] == call.id
        writer.close()
        await writer.wait_closed()
        await _wait_controller_release(server)
        assert await asyncio.wait_for(reader.read(), TIMEOUT) == b""

        replay_reader, replay_writer = await asyncio.open_unix_connection(
            str(server.socket_path)
        )
        hello = await _request(
            replay_reader,
            replay_writer,
            10,
            "hello",
            {"protocol_version": "1.2", "features": ["approval_reconnect"]},
        )
        assert hello[-1]["result"]["capabilities"]["features"] == ["approval_reconnect"]
        replay = json.loads(await _read_raw(replay_reader))["params"]
        assert replay["event"] == "approval_request"
        assert replay["request_id"] == call.id
        status = (await _request(replay_reader, replay_writer, 11, "status"))[-1]
        assert status["result"]["pending_approvals"][0]["request_id"] == call.id

        approved = await _request(
            replay_reader,
            replay_writer,
            12,
            "approve",
            {"request_id": call.id},
        )
        assert approved[-1]["result"]["request_id"] == call.id
        await _frames_until_event(replay_reader, "agent_end")
        assert (
            (await server.controllers.attached().runtime.opened.store.approval_resolution(call.id))["decision"]
            == "allow"
        )
        assert len(backend.calls) == 2
    finally:
        await close_serve(server, replay_writer or writer)


@pytest.mark.asyncio
async def test_reconnect_approval_end_waits_for_hello_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, call = await _approval_server(
        tmp_path, protocol_version="1.2", features=["approval_reconnect"]
    )
    replacement: asyncio.StreamWriter | None = None
    hello_held = asyncio.Event()
    release_hello = asyncio.Event()
    try:
        await server.controllers.attached().control._event(_start_event(call))
        writer.close()
        await await_or_fail(writer.wait_closed(), what="old controller close")
        await _wait_controller_release(server)

        assert server.connections is not None
        original_send = server.connections.send

        async def hold_hello(connection: object, payload: bytes) -> bool:
            if json.loads(payload).get("id") == 10:
                hello_held.set()
                await await_or_fail(release_hello.wait(), what="hello response release")
            return await original_send(connection, payload)

        # test-contract: seam holds the claimed controller before its real hello write
        monkeypatch.setattr(server.connections, "send", hold_hello)
        replacement_reader, replacement = await asyncio.open_unix_connection(
            str(server.socket_path)
        )
        hello_request = {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "hello",
            "params": {
                "protocol_version": "1.2",
                "features": ["approval_reconnect"],
            },
        }
        replacement.write((json.dumps(hello_request) + "\n").encode())
        await await_or_fail(replacement.drain(), what="hello request write")
        await await_or_fail(hello_held.wait(), what="held hello response")

        await await_or_fail(
            _decide(server, "deny", call.id),
            what="approval terminal admission",
        )
        release_hello.set()
        first = json.loads(
            await await_or_fail(_read_raw(replacement_reader), what="first frame")
        )
        second = json.loads(
            await await_or_fail(_read_raw(replacement_reader), what="second frame")
        )

        assert first.get("id") == 10, f"hello was not first: {first}"
        assert second["params"]["event"] == "approval_end"
        assert second["params"]["request_id"] == call.id
    finally:
        release_hello.set()
        await close_serve(server, replacement or writer)


@pytest.mark.asyncio
async def test_approval_reconnect_legacy_claim_during_grace_gets_hello_first_and_no_end_event(
    tmp_path: Path,
) -> None:
    server, _reader, writer, call = await _approval_server(
        tmp_path, protocol_version="1.2", features=["approval_reconnect"]
    )
    replacement: asyncio.StreamWriter | None = None
    try:
        await server.controllers.attached().control._event(_start_event(call))
        writer.close()
        await writer.wait_closed()
        await _wait_controller_release(server)

        replacement_reader, replacement = await asyncio.open_unix_connection(
            str(server.socket_path)
        )
        hello_request = {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "hello",
            "params": {"protocol_version": "1.2"},
        }
        replacement.write((json.dumps(hello_request) + "\n").encode())
        await replacement.drain()
        hello = await _read_raw(replacement_reader)
        assert json.loads(hello)["id"] == 10

        status_request = {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "status",
            "params": {},
        }
        replacement.write((json.dumps(status_request) + "\n").encode())
        await replacement.drain()
        status = json.loads(await _read_raw(replacement_reader))
        assert status["id"] == 11
    finally:
        await close_serve(server, replacement or writer)


@pytest.mark.asyncio
async def test_approval_reconnect_negotiated_claim_joining_expiry_gets_hello_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, call = await _approval_server(
        tmp_path, protocol_version="1.2", features=["approval_reconnect"]
    )
    replacement: asyncio.StreamWriter | None = None
    gate = _StoreGate(server.controllers.attached().runtime.opened.store, "resolve_approval")
    try:
        await server.controllers.attached().control._event(_start_event(call))
        writer.close()
        await writer.wait_closed()
        await _wait_controller_release(server)

        grace = server.controllers.attached().control._grace_task
        assert grace is not None
        grace.cancel()
        await await_or_fail(
            asyncio.gather(grace, return_exceptions=True), what="test await"
        )
        server.approval_reconnect_grace = 0
        gate.install(monkeypatch)
        # restart the grace as a release does: a fresh deadline, then the expiry.
        server.controllers.attached().control._end_grace_deadline()
        server.controllers.attached().control._grace_deadline_task = asyncio.create_task(
            server.controllers.attached().control._grace_deadline()
        )
        server.controllers.attached().control._grace_task = asyncio.create_task(server.controllers.attached().control._expire_grace())
        await _wait_thread_gate(gate)

        replacement_reader, replacement = await asyncio.open_unix_connection(
            str(server.socket_path)
        )
        hello_request = {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "hello",
            "params": {
                "protocol_version": "1.2",
                "features": ["approval_reconnect"],
            },
        }
        replacement.write((json.dumps(hello_request) + "\n").encode())
        await replacement.drain()
        gate.release.set()

        hello = json.loads(await _read_raw(replacement_reader))
        assert hello.get("id") == 10, hello
    finally:
        gate.release.set()
        await close_serve(server, replacement or writer)


@pytest.mark.asyncio
async def test_approval_reconnect_starting_claim_before_lookup_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, call = await _approval_server(
        tmp_path, protocol_version="1.2", features=["approval_reconnect"]
    )
    events: list[tuple[str, str | None]] = []
    original_admit = server.controllers.attached().control._admit_controller

    def record(event: str, session_id: str | None = None, **fields: object) -> object:
        request_id = fields.get("request_id")
        events.append((event, request_id if isinstance(request_id, str) else None))
        return original_admit(event, session_id, **fields)

    # test-contract: seam observe approval admission through the single publication route
    monkeypatch.setattr(server.controllers.attached().control, "_admit_controller", record)
    try:
        await server.controllers.attached().control._event(_start_event(call))
        await server.controllers.attached().control.controller_released(reconnect=True)
        await server.controllers.attached().control.controller_claimed(reconnect=True)
        assert events.count(("approval_request", call.id)) == 1
        await server.controllers.attached().control.controller_ready(reconnect=True)
        assert events.count(("approval_request", call.id)) == 2
        assert server.controllers.attached().control.pending_approvals_now()[0]["request_id"] == call.id
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_reconnect_expiry_aborts_once(tmp_path: Path) -> None:
    server, _reader, writer, call = await _approval_server(
        tmp_path,
        protocol_version="1.2",
        features=["approval_reconnect"],
        approval_reconnect_grace=0,
    )
    try:
        await server.controllers.attached().control._event(_start_event(call))
        await server.controllers.attached().control.controller_released(reconnect=True)
        await server.controllers.attached().control.wait_for_approval_settlement()
        rows = [
            row
            for row in resident_entries(server.controllers.attached().runtime.opened.store)
            if row.type == "approval_resolution" and row.data["request_id"] == call.id
        ]
        assert len(rows) == 1
        assert rows[0].data["reason"] == "grace_expired"
        with pytest.raises(ProtocolError) as late:
            await _decide(server, "approve", call.id)
        assert late.value.code == -32006
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_reconnect_status_during_reserved_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _reader, writer, call = await _approval_server(
        tmp_path, protocol_version="1.2", features=["approval_reconnect"]
    )
    try:
        await server.controllers.attached().control._event(_start_event(call))
        store = server.controllers.attached().runtime.opened.store
        gate = _StoreGate(store, "resolve_approval")
        gate.install(monkeypatch)
        decision = asyncio.create_task(
            _decide(server, "approve", call.id)
        )
        await _wait_thread_gate(gate)
        status = server.controllers.attached().control.pending_approvals_now(reconnect=True)
        assert status == [
            {
                **server.controllers.attached().control._approvals.observe(
                    server.controllers.attached().control._approvals.state.records[call.id].request
                ),
                "resolution_pending": "approve",
            }
        ]
        with pytest.raises(ProtocolError) as competing:
            await _decide(server, "deny", call.id)
        assert competing.value.code == -32006
        gate.release.set()
        await asyncio.wait_for(decision, 10)
    finally:
        gate.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_approval_reconnect_status_bound_is_negotiated(tmp_path: Path) -> None:
    server, _reader, writer, first = await _approval_server(
        tmp_path,
        approval_count=65,
        protocol_version="1.2",
        features=["approval_reconnect"],
    )
    try:
        after_seq = 0
        while True:
            page = await server.controllers.attached().runtime.opened.store.pending_approval_page(after_seq)
            for _request_id, tool_call in page.items:
                await server.controllers.attached().control._event(
                    _start_event(ToolCall.from_dict(dict(tool_call)))
                )
            if page.next_seq is None:
                break
            after_seq = page.next_seq
        negotiated, truncated = server.controllers.attached().control.pending_approvals_now(
            reconnect=True, include_truncated=True
        )
        assert len(negotiated) == 64
        assert truncated is True
        legacy = await server.controllers.attached().control.pending_approvals()
        assert len(legacy) == 65
        assert all("resolution_pending" not in item for item in legacy)
        assert first.id == negotiated[0]["request_id"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["approve", "deny"])
async def test_decision_write_failure_replies_with_an_error_not_an_abort_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """ZETA-242: a decision whose own write failed did not take effect, so it is an error."""
    from tests.support.serve_contract import validate_frame, validate_reply

    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent("done")])]),
            model or "offline",
        ),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await _request(reader, writer, 3, "send", {"text": "read it"})
        approval = (await _frames_until_event(reader, "approval_request"))[-1]["params"]
        resolve = ConversationStore.resolve_approval_async

        async def decision_write_fails(store, request_id, decision, **kwargs):
            # test-contract: seam — the decision write fails; the fallback abort write lands.
            if decision != "abort":
                raise OSError("disk full")
            return await resolve(store, request_id, decision, **kwargs)

        monkeypatch.setattr(ConversationStore, "resolve_approval_async", decision_write_fails)
        params = {"request_id": approval["request_id"]}
        frames = await _request(reader, writer, 4, method, params)
        reply = frames[-1]
        for frame in frames:
            validate_frame(frame)
        validate_reply(method, params, reply)
        assert "result" not in reply, f"{method} reported a decision it did not persist: {reply}"
        assert reply["error"]["code"] == -32006
        ends = _named_events(frames, "approval_end") or _named_events(
            await _frames_until_event(reader, "approval_end"), "approval_end"
        )
        assert [end["data"]["decision"] for end in ends] == ["abort"]
    finally:
        await close_serve(server, writer)
