"""Only synthetic callback inputs; failure messages never interpolate their values."""
from __future__ import annotations

import fcntl
import json
import os
import secrets
import subprocess
import sys
from io import StringIO

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.support.tui_render import render_full_screen
from tests.test_server_delivery import (
    BlockingBackend,
    _connect,
    _frames_until_event,
    _request,
    _socket_path,
)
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
def test_session_scrub_redacts_existing_callback_without_echo(tmp_path, callback):
    text, code = callback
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
    cache = directory / "history-index.sqlite3"
    cache.touch(exist_ok=True)
    project = tmp_path / "projects" / ("p_" + "1" * 32)
    project.mkdir(parents=True, exist_ok=True)
    project_cache = project / "transcript-index-v6.sqlite3"
    project_cache.touch()
    transcript = directory / "conversation.jsonl"
    original_identity = _row_identity(transcript)
    result = _scrub(tmp_path)
    _safe(result.stdout + result.stderr, code, "scrub output")
    _safe((directory / "conversation.jsonl").read_bytes(), code, "offline transcript")
    _safe((directory / "draft").read_bytes(), code, "offline draft")
    assert result.returncode == 0
    assert b"[OAuth callback redacted]" in transcript.read_bytes()
    assert _row_identity(transcript) == original_identity
    assert not cache.exists()
    assert not project_cache.exists()
    scrubbed_inode = transcript.stat().st_ino
    assert _scrub(tmp_path).returncode == 0
    assert transcript.stat().st_ino == scrubbed_inode


def _row_identity(path):
    return [
        (row["id"], row["parent_id"], row["seq"], row["type"])
        for row in map(json.loads, path.read_bytes().splitlines())
    ]


@pytest.mark.platform
@pytest.mark.parametrize("refusal", ["live-writer", "runtime-lease", "symlink", "fifo"])
def test_scrub_refuses_unsafe_or_live_store_without_rewriting(tmp_path, refusal):
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="codex", model="offline", auto_project=False)
    directory = opened.store.session_dir
    opened.store.close()
    draft = directory / "draft"
    try:
        if refusal != "live-writer":
            manager._storage_lease.close()
        if refusal == "symlink":
            target = tmp_path / "untouched"
            target.write_text("unrelated")
            draft.symlink_to(target)
        elif refusal == "fifo":
            os.mkfifo(draft)
        if refusal == "runtime-lease":
            with (directory / "runtime.lease").open("rb") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = _scrub(tmp_path)
        else:
            result = _scrub(tmp_path)
        assert result.returncode == 1
        assert result.stdout == b""
        assert not list(directory.glob(".oauth-scrub-*.tmp"))
        if refusal == "symlink":
            assert draft.is_symlink()
            assert target.read_text() == "unrelated"
    finally:
        manager._storage_lease.close()



def _scrub(home):
    return subprocess.run(
        [sys.executable, "-c", "from zeta.cli.main import main; raise SystemExit(main())", "session", "scrub"],
        env={**os.environ, "ZETA_HOME": str(home)},
        capture_output=True, check=False, timeout=hang_guard(30),
    )
