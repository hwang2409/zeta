"""Only synthetic callback inputs; failure messages never interpolate their values."""
from __future__ import annotations

import json
import secrets
from io import StringIO

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.tui_render import render_full_screen
from tests.test_server_delivery import (
    BlockingBackend,
    _connect,
    _frames_until_event,
    _request,
    _socket_path,
)
from zeta.cli.main import main
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

pytest_plugins = ("tests.support.socket_fixtures",)


@pytest.fixture
def callback():
    code = secrets.token_hex(16)
    return f"pasted http://localhost:1455/auth/callback?code={code}&state={code} after", code


def _safe(value: str | bytes, code: str, surface: str):
    # Do not give pytest assertion rewriting operands that contain the fixture value.
    if code in (value.decode() if isinstance(value, bytes) else value):
        pytest.fail(f"callback secret survived in {surface}", pytrace=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["tui", "serve"])
async def test_pasted_oauth_callback_redacted_when_ingested(tmp_path, callback, surface):
    text, code = callback
    if surface == "tui":
        store = ConversationStore(tmp_path / "sessions")
        app = TUIApp(
            AgentLoop(FakeBackend([ScriptedTurn(content=[TextContent("done")])]), store, skill_catalog=SkillCatalog.empty()),
            provider="codex", model="offline", console=Console(file=StringIO()),
        )
        session = app._make_session()
        app._active_session = session
        try:
            session.default_buffer.insert_text(text)
            await app._draft.flush_pending()
            draft = app._draft.load()
            await app._handle_prompt_value(session.default_buffer.text)
            session.default_buffer.reset()
            if app._active_task is not None:
                await await_or_fail(app._active_task, what="TUI callback turn")
            rendered = render_full_screen(session, 100, 30)
            screen = "\n".join(
                "".join(row[i].char for i in range(100))
                for row in rendered.data_buffer.values()
            )
            _safe(draft, code, "composer draft")
            _safe(screen, code, "TUI screen")
            _safe(repr(branch_messages(store)), code, "TUI transcript")
            assert "[OAuth callback redacted]" in screen
        finally:
            await app.loop.close()
    else:
        backend = BlockingBackend()
        server = ZetaServer(
            provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
            backend_factory=lambda provider, model, home: (backend, model or "offline"),
        )
        reader, writer = await _connect(server)
        try:
            await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
            await _request(reader, writer, 2, "new_session", {"provider": "codex"})
            frames = await _request(reader, writer, 3, "send", {"text": text})
            await await_or_fail(backend.started.wait(), what="serve callback turn")
            backend.release.set()
            frames.extend(await await_or_fail(
                _frames_until_event(reader, "agent_end"), what="serve callback turn end"
            ))
            store = server.controllers.attached().runtime.opened.store
            _safe(json.dumps(frames), code, "serve events")
            _safe(repr(branch_messages(store)), code, "serve transcript")
            assert "[OAuth callback redacted]" in json.dumps(frames)
        finally:
            backend.release.set()
            await close_serve(server, writer)


@pytest.mark.platform
def test_session_scrub_redacts_existing_callback_without_echo(tmp_path, monkeypatch, capsys, callback):
    text, code = callback
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="codex", model="offline", auto_project=False)
    directory = opened.store.session_dir
    try:
        opened.store.append_message(
            with_message_origin(Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER)
        )
    finally:
        opened.store.close()
        manager._storage_lease.close()
    (directory / "draft").write_text(text)
    try:
        result = main(["session", "scrub"])
    except SystemExit as exc:
        result = exc.code
    captured = capsys.readouterr()
    _safe(captured.out + captured.err, code, "scrub output")
    _safe((directory / "conversation.jsonl").read_bytes(), code, "offline transcript")
    _safe((directory / "draft").read_bytes(), code, "offline draft")
    assert result == 0
    assert b"[OAuth callback redacted]" in (directory / "conversation.jsonl").read_bytes()
