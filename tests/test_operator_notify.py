"""Operator notifications (ZETA-619): one live signal per root turn end or new approval wait."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import select
import shlex
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.output import create_output
from rich.console import Console

from tests.support.fake_backend import FakeBackend, OfflineBackend, ScriptedTurn
from tests.support.owned import await_or_fail, close_owned_app, hang_guard
from tests.support.replay_transport import (
    ReplayClient,
    connect_replay,
    negotiate,
    replay_server,
)
from zeta.core.hooks import HookConfigError, load_hooks
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolSchema,
)
from zeta.remote.host import ObserverHost
from zeta.runtime.foreground_events import (
    ForegroundEventPublisher,
    ForegroundEventSubscription,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.runtime import ServerRuntime
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

pytest_plugins = ("tests.support.socket_fixtures",)

FINISHED = "\x1b]9;zeta: turn finished\x07\x07"
FAILED = "\x1b]9;zeta: turn failed\x07\x07"


class _FailingBackend(OfflineBackend):
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        # hostile provider text: it must never reach the terminal or the hook
        yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo("http_error", "\x1b]9;pwned\x07 secret"))


def _hook_home(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    log = tmp_path / "hook.log"
    script = f"import sys; open({str(log)!r}, 'a').write(sys.stdin.read() + '\\n')"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"
    (home / "hooks.toml").write_text(
        f'[[hook]]\nevent = "notification"\ncommand = {json.dumps(command)}\n', encoding="utf-8",
    )
    return home, log


@contextmanager
def _pty_app(loop: AgentLoop, **kwargs: object) -> Iterator[tuple[TUIApp, int]]:
    """A TUIApp whose prompt-toolkit output is a real Vt100 output on a pty; yields the master fd."""
    master, slave = os.openpty()
    stdout = os.fdopen(slave, "w", encoding="utf-8")
    try:
        with create_app_session(output=create_output(stdout=stdout)):
            app = TUIApp(
                loop, provider="codex", model="offline",
                console=Console(file=StringIO(), force_terminal=False), **kwargs,
            )
            app._active_session = app._make_session()
            yield app, master
    finally:
        stdout.close()
        os.close(master)


async def _read_master(master: int, expected: bytes) -> bytes:
    def read() -> bytes:
        data = b""
        deadline = time.monotonic() + hang_guard(10)
        while expected not in data and time.monotonic() < deadline:
            if select.select([master], [], [], 0.05)[0]:
                data += os.read(master, 4096)
        return data
    return await asyncio.to_thread(read)


async def _turn(loop: AgentLoop) -> list[StreamEvent]:
    return [event async for event in loop.run_turn("go", origin=MessageOrigin.USER)]


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["completion", "error"])
async def test_root_turn_rings_the_real_terminal_and_runs_the_hook_once(tmp_path: Path, fails: bool) -> None:
    home, log = _hook_home(tmp_path)
    hooks = load_hooks(home)
    backend = _FailingBackend() if fails else FakeBackend([ScriptedTurn(content=[TextContent("ok")])])
    with ConversationStore(tmp_path / "sessions") as store:
        loop = AgentLoop(backend, store, token_budget=1_000_000, skill_catalog=SkillCatalog.empty(), hooks=hooks)
        with _pty_app(loop) as (app, master):
            try:
                events = await _turn(loop)
                assert (StreamEventType.ERROR in {event.type for event in events}) is fails
                assert events[-1].type is StreamEventType.AGENT_END
                expected = (FAILED if fails else FINISHED).encode()
                data = await _read_master(master, expected)
                # the exact fixed bytes reach the pty, once; an error turn never also signals completion
                assert expected in data and data.count(b"\x1b]9;") == 1, data
                await hooks.close()
                payloads = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
                assert payloads == [{
                    "event": "notification", "session_id": store.session_id,
                    "kind": "error" if fails else "completion",
                }]
            finally:
                await close_owned_app(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["blocked", "broken"])
async def test_a_stuck_or_broken_terminal_never_holds_or_fails_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: str,
) -> None:
    from zeta.tui.runtime import terminal_signal

    release = threading.Event()
    entered = threading.Event()

    def write(fd: int, data: bytes) -> int:
        entered.set()
        if terminal == "broken":
            raise OSError(errno.EIO, "terminal gone")
        release.wait(hang_guard(10))
        raise OSError(errno.EIO, "released")

    # test-contract: seam the one terminal write stands in for a stuck or broken terminal
    monkeypatch.setattr(terminal_signal, "_write", write)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("one")]), ScriptedTurn(content=[TextContent("two")])])
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(backend, store, token_budget=1_000_000, skill_catalog=SkillCatalog.empty())
        with _pty_app(loop) as (app, _master):
            try:
                for _ in range(2):
                    events = await await_or_fail(_turn(loop), what="a turn while the terminal is stuck")
                    assert events[-1].type is StreamEventType.AGENT_END
                assert await asyncio.to_thread(entered.wait, hang_guard(10))
                # more signals than the bound are dropped, never queued without limit
                for _ in range(terminal_signal.MAX_PENDING * 3):
                    app._handle_background_event(
                        StreamEvent(StreamEventType.OPERATOR_NOTIFICATION, data={"kind": "approval"}),
                    )
                assert app._terminal_signaler._pending.qsize() <= terminal_signal.MAX_PENDING
            finally:
                release.set()
                await close_owned_app(app)


@pytest.mark.asyncio
async def test_a_failing_frontend_sink_never_fails_the_turn(tmp_path: Path) -> None:
    def broken(event: StreamEvent) -> None:
        raise RuntimeError("frontend went away")

    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(
            FakeBackend([ScriptedTurn(content=[TextContent("ok")])]), store,
            token_budget=1_000_000, skill_catalog=SkillCatalog.empty(),
        )
        loop.set_background_event_sink(broken)
        try:
            events = await _turn(loop)
            assert events[-1].type is StreamEventType.AGENT_END
        finally:
            await loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["raises", "cancelled"])
async def test_a_raised_root_failure_signals_error_once_and_cancellation_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    started = asyncio.Event()

    async def impl(*args: object, **kwargs: object) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(StreamEventType.AGENT_START)
        started.set()
        if ending == "raises":
            raise RuntimeError("store write failed")
        await asyncio.sleep(hang_guard(10))  # until cancelled

    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, token_budget=1_000_000, skill_catalog=SkillCatalog.empty())
        signals: list[StreamEvent] = []
        loop.set_background_event_sink(signals.append)
        # test-contract: seam stands in for a runtime step that raises before AGENT_END
        monkeypatch.setattr(loop, "_run_turn_impl", impl)
        try:
            task = asyncio.create_task(_turn(loop))
            await await_or_fail(started.wait(), what="turn start")
            if ending == "cancelled":
                task.cancel()
            with pytest.raises(RuntimeError if ending == "raises" else asyncio.CancelledError):
                await asyncio.wait_for(task, hang_guard(10))
            kinds = [event.data["kind"] for event in signals if event.type is StreamEventType.OPERATOR_NOTIFICATION]
            assert kinds == (["error"] if ending == "raises" else [])
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_a_wake_deferred_for_context_capacity_is_not_a_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.runtime.loop import agent as agent_module

    def deferred(flow: object, prepared: object, **_kwargs: object) -> str:
        flow.release_active(stopped=True)  # type: ignore[attr-defined]
        return "deferred"

    backend = FakeBackend([ScriptedTurn(content=[TextContent("never sent")])])
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(backend, store, token_budget=1_000_000, skill_catalog=SkillCatalog.empty())
        signals: list[StreamEvent] = []
        loop.set_background_event_sink(signals.append)
        # test-contract: seam no digest fits the context, so the step defers before dispatch
        monkeypatch.setattr(agent_module, "delivery_disposition", deferred)
        try:
            events = await _turn(loop)
            assert events[-1].type is StreamEventType.AGENT_END
            assert backend.calls == [], "the deferred step reached the provider"
            assert [event for event in signals if event.type is StreamEventType.OPERATOR_NOTIFICATION] == []
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_terminal_signal_needs_a_tty_and_a_known_kind(tmp_path: Path) -> None:
    from zeta.tui.runtime import terminal_signal

    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        with _pty_app(loop) as (app, master):
            try:
                app._handle_background_event(
                    StreamEvent(StreamEventType.OPERATOR_NOTIFICATION, data={"kind": "\x1b]9;x\x07"}),
                )
                app._handle_background_event(
                    StreamEvent(StreamEventType.OPERATOR_NOTIFICATION, data={"kind": "approval"}),
                )
                expected = b"\x1b]9;zeta: approval needed\x07\x07"
                data = await _read_master(master, expected)
                assert expected in data and data.count(b"\x1b]9;") == 1, data
                # never a scrollback row
                assert "approval needed" not in app._transcript.render(120)
            finally:
                await close_owned_app(app)
    pipe_read, pipe_write = os.pipe()
    try:
        signaler = terminal_signal.TerminalSignaler(pipe_write)
        signaler.signal("error")
        assert signaler._thread is None, "a non-tty output starts no writer"
    finally:
        os.close(pipe_read)
        os.close(pipe_write)


def test_notification_hook_takes_no_tool_filter(tmp_path: Path) -> None:
    (tmp_path / "hooks.toml").write_text(
        '[[hook]]\nevent = "notification"\ncommand = "true"\ntools = ["bash"]\n', encoding="utf-8",
    )
    with pytest.raises(HookConfigError, match="tools only applies to tool events"):
        load_hooks(tmp_path)


async def _frames_until(client, event: str) -> list[dict]:
    frames = []
    while True:
        frame = await client.read()
        if "id" in frame:
            continue
        frames.append(frame["params"])
        if frame["params"].get("event") == event:
            return frames


async def _frames_until_reply(client, request_id: int) -> list[dict]:
    frames = []
    while "id" not in (frame := await client.read()) or frame["id"] != request_id:
        if "id" not in frame:
            frames.append(frame["params"])
    return frames


@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated", [True, False], ids=["with-feature", "without-feature"])
async def test_serve_sends_approval_then_completion_once_and_only_with_the_feature(
    tmp_path: Path, negotiated: bool,
) -> None:
    call = ToolCall("read-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn(content=[TextContent("done")])])
    server = replay_server(tmp_path, "unix", lambda _p, model, _h: (backend, model or "offline"))
    await server.start()
    client = await connect_replay(server, "unix")
    try:
        await negotiate(client, extra=("operator_notification_v1",) if negotiated else ())
        await client.request(2, "new_session", {"provider": "codex"})
        await client.request(3, "send", {"text": "read it"})
        frames = await await_or_fail(_frames_until(client, "approval_request"), what="the approval request")
        await client.send(4, "deny", {"request_id": "read-1"})
        frames += await await_or_fail(_frames_until(client, "agent_end"), what="the turn end")
        completion = {"event": "operator_notification", "data": {"kind": "completion"}}
        # the turn-end signal is a background event: it may come just after agent_end
        if negotiated and not any(completion.items() <= frame.items() for frame in frames):
            frames += await await_or_fail(_frames_until(client, "operator_notification"), what="completion")
        # a later reply bounds the stream: any event the turn sent arrives before it
        await client.send(5, "status", {})
        frames += await await_or_fail(_frames_until_reply(client, 5), what="status")
        notices = [frame["data"] for frame in frames if frame.get("event") == "operator_notification"]
        assert notices == ([{"kind": "approval"}, {"kind": "completion"}] if negotiated else [])
    finally:
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_tui_root_observer_endpoint_forwards_the_signal_once_to_negotiated_peers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeBackend([ScriptedTurn(content=[TextContent("ok")])])
    runtime = ServerRuntime(tmp_path, provider="codex", backend_factory=lambda _p, model, _h: (backend, model or "offline"))
    publisher = ForegroundEventPublisher()
    host = app = None
    clients: list[ReplayClient] = []
    try:
        session_id = (await runtime.create_session(provider="codex")).session_id
        state = runtime.state
        assert state is not None
        # the TUI bootstrap's shape: the observer endpoint borrows the TUI's runtime and publisher
        borrowed = ServerRuntime.borrowed(
            home=tmp_path, opened=state.opened, loop=state.loop, policy=state.policy,
            project_dir=state.project_dir, repo_root=state.repo_root,
        )
        host = ObserverHost(home=tmp_path, session_id=session_id, runtime=borrowed, publisher=publisher)
        await host.start()
        app = TUIApp(
            state.loop, provider="codex", model="offline",
            console=Console(file=StringIO(), force_terminal=False), foreground_event_publisher=publisher,
            observer_host=host,
        )
        for extra in (("operator_notification_v1",), ()):
            reader, writer = await asyncio.open_unix_connection(str(host.socket))
            client = ReplayClient(reader, writer, False)
            clients.append(client)
            hello = await negotiate(client, observer=True, extra=extra, protocol_version="1.2")
            assert ("operator_notification_v1" in hello["result"]["capabilities"]["features"]) == bool(extra)
            joined = await client.request(2, "session_history_and_subscribe", {"session_id": session_id})
            assert "result" in joined, joined
        capable = clients[0]
        admitted: list[StreamEventType] = []
        admit = ForegroundEventSubscription._admit

        def record(subscription: ForegroundEventSubscription, event: StreamEvent) -> bool:
            admitted.append(event.type)
            return admit(subscription, event)

        # test-contract: seam records what enters the shared observer feed
        monkeypatch.setattr(ForegroundEventSubscription, "_admit", record)
        # the composer's path: the foreground stream goes through the borrowed publisher
        events = [event async for event in publisher.events(state.loop.run_turn("go", origin=MessageOrigin.USER))]
        assert events[-1].type is StreamEventType.AGENT_END
        await capable.event("operator_notification", match={"data": {"kind": "completion"}})
        # the notice is a sideband: it never takes (or can fill and close) the shared feed
        assert StreamEventType.OPERATOR_NOTIFICATION not in admitted and StreamEventType.AGENT_END in admitted
        assert len(publisher._subscriptions) == 1
        for client in clients:
            await client.request(3, "status", {})
            notices = [params["data"] for frame in client.wire_received
                       if (params := frame.get("params", {})).get("event") == "operator_notification"]
            assert notices == ([{"kind": "completion"}] if client is capable else [])
    finally:
        for client in clients:
            await client.close()
        if app is not None:
            await close_owned_app(app)
        if host is not None:
            await host.close()
        publisher.close()
        await runtime.close()
