"""Operator notifications (ZETA-619): one live signal per root turn end or new approval wait."""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections.abc import AsyncIterator, Sequence
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, OfflineBackend, ScriptedTurn
from tests.support.owned import await_or_fail, close_owned_app
from tests.support.replay_transport import connect_replay, negotiate, replay_server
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
from zeta.runtime.loop import AgentLoop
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


def _tty_app(loop: AgentLoop) -> tuple[TUIApp, list[str], tuple[int, int]]:
    app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), force_terminal=False))
    app._active_session = app._make_session()
    master, slave = os.openpty()
    output = app._active_session.app.output
    output.fileno = lambda: slave
    written: list[str] = []
    output.write_raw = written.append
    return app, written, (master, slave)


async def _turn(loop: AgentLoop) -> list[StreamEvent]:
    return [event async for event in loop.run_turn("go", origin=MessageOrigin.USER)]


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["completion", "error"])
async def test_root_turn_rings_the_terminal_and_runs_the_hook_once(tmp_path: Path, fails: bool) -> None:
    home, log = _hook_home(tmp_path)
    hooks = load_hooks(home)
    backend = _FailingBackend() if fails else FakeBackend([ScriptedTurn(content=[TextContent("ok")])])
    with ConversationStore(tmp_path / "sessions") as store:
        loop = AgentLoop(backend, store, token_budget=1_000_000, skill_catalog=SkillCatalog.empty(), hooks=hooks)
        app, written, fds = _tty_app(loop)
        try:
            events = await _turn(loop)
            assert (StreamEventType.ERROR in {event.type for event in events}) is fails
            # an error turn signals the error only, never also completion
            assert written == [FAILED if fails else FINISHED]
            await hooks.close()
            payloads = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
            assert payloads == [
                {"event": "notification", "session_id": store.session_id, "kind": "error" if fails else "completion"},
            ]
        finally:
            await close_owned_app(app)
            for fd in fds:
                os.close(fd)


@pytest.mark.asyncio
async def test_terminal_signal_needs_a_tty_and_a_known_kind(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        app, written, fds = _tty_app(loop)
        try:
            app._handle_background_event(StreamEvent(StreamEventType.OPERATOR_NOTIFICATION, data={"kind": "\x1b]9;x\x07"}))
            assert written == []
            app._handle_background_event(StreamEvent(StreamEventType.OPERATOR_NOTIFICATION, data={"kind": "approval"}))
            assert written == ["\x1b]9;zeta: approval needed\x07\x07"]
            written.clear()
            pipe_read, pipe_write = os.pipe()
            app._active_session.app.output.fileno = lambda: pipe_write
            try:
                app._handle_background_event(StreamEvent(StreamEventType.OPERATOR_NOTIFICATION, data={"kind": "error"}))
            finally:
                os.close(pipe_read)
                os.close(pipe_write)
            assert written == []
            # never a scrollback row
            assert "approval needed" not in app._transcript.render(120)
        finally:
            await close_owned_app(app)
            for fd in fds:
                os.close(fd)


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
