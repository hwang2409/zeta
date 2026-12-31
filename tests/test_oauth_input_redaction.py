"""Only synthetic callback inputs; failure messages never interpolate their values."""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import secrets
import subprocess
import sys
from dataclasses import dataclass
from io import StringIO

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.serve_close import close_serve
from tests.support.tui_render import render_full_screen
from tests.test_server_delivery import (
    BlockingBackend,
    _connect,
    _frames_until_event,
    _request,
    _socket_path,
)
from tests.test_tui import wait_until
from zeta.core.login_flow import AuthorizationCode, CallbackContract, validate_callback
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageRole, TextContent
from zeta.runtime.loop import AgentLoop
from zeta.runtime.project_registry_state import ProjectRegistryState
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

pytest_plugins = ("tests.support.socket_fixtures",)


@dataclass(repr=False)
class Callback:
    text: str
    code: str


@pytest.fixture
def callback():
    code = secrets.token_hex(16)
    return Callback(f"pasted http://localhost:1455/auth/callback?code={code}&state={code} after", code)


def _safe(value: str | bytes, code: str, surface: str):
    # Do not give pytest assertion rewriting operands that contain the fixture value.
    if code in (value.decode() if isinstance(value, bytes) else value):
        pytest.fail(f"callback secret survived in {surface}", pytrace=False)


def _terminal_punctuation_paste(code: str) -> tuple[str, str]:
    contract = CallbackContract("localhost", 1455, "/auth/callback", code)
    # The apparent closing quote and comma are part of the code, not prose.
    auth_code = f'{code}",'
    url = f"{contract.redirect_uri}?state={code}&code={auth_code}"
    if validate_callback(contract, url) != AuthorizationCode(auth_code, code):
        pytest.fail("login must accept the terminal punctuation as code bytes", pytrace=False)
    return f'pasted "{url} after', 'pasted "[OAuth callback redacted] after'


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["tui", "serve"])
@pytest.mark.parametrize("syntax", ["plain", "bare_punctuation", "quoted_punctuation", "terminal_punctuation"])
async def test_pasted_oauth_callback_redacted_when_ingested(tmp_path, callback, surface, syntax):
    text, code = callback.text, callback.code
    expected = "pasted [OAuth callback redacted] after"
    if syntax == "terminal_punctuation":
        text, expected = _terminal_punctuation_paste(code)
    elif syntax != "plain":
        contract = CallbackContract("localhost", 1455, "/auth/callback", code)
        query = (
            f"scope=\"'`<>&code={code}&state={code}" if syntax == "bare_punctuation"
            else f'code=prefix"{code}&state={code}'
        )
        url = f"{contract.redirect_uri}?{query}"
        if not isinstance(validate_callback(contract, url), AuthorizationCode):
            pytest.fail("synthetic callback must pass the login validator", pytrace=False)
        if syntax == "quoted_punctuation":
            text = f'pasted "{url}", after'
            expected = 'pasted "[OAuth callback redacted] after'
        else:
            text = f"pasted {url} after"
    if surface == "tui":
        store = ConversationStore(tmp_path / "sessions")
        app = TUIApp(
            AgentLoop(FakeBackend([ScriptedTurn(content=[TextContent("done")])]), store, skill_catalog=SkillCatalog.empty()),
            provider="codex", model="offline", console=Console(file=StringIO()), zeta_home=tmp_path,
        )
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            async with owned_app(app) as owner:
                session = app._make_session()
                owner.task(asyncio.create_task(app.run(session)))
                await wait_until(app.interaction_ready)
                pipe.send_text("\x1b[200~" + text + "\x1b[201~")
                await wait_until(lambda: session.default_buffer.text.endswith(" after"))
                await app._draft.flush_pending()
                draft = app._draft.load()
                pipe.send_text("\r")
                await wait_until(lambda: any(m.role is MessageRole.USER for m in branch_messages(store)))

                def screen_text():
                    screen = render_full_screen(session, 100, 30)
                    return "\n".join(
                        "".join(screen.data_buffer[y][x].char for x in range(100))
                        for y in range(30)
                    )

                _safe(draft, code, "composer draft")
                if draft != expected:
                    pytest.fail("composer draft did not replace exactly the callback token", pytrace=False)
                _safe(repr(branch_messages(store)), code, "TUI transcript")
                await wait_until(lambda: expected in screen_text())
                _safe(screen_text(), code, "TUI screen")
    else:
        backend = BlockingBackend()
        server = ZetaServer(
            provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
            backend_factory=lambda provider, model, home: (backend, model or "offline"),
        )
        reader, writer = await _connect(server)
        try:
            await _request(reader, writer, 1, "hello", {
                "protocol_version": "1.2", "features": ["user_message_event"],
            })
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
            echoes = [
                frame["params"]["text"] for frame in frames
                if frame.get("params", {}).get("event") == "user_message"
            ]
            if echoes != [expected]:
                pytest.fail("serve echo did not replace exactly the callback token", pytrace=False)
        finally:
            backend.release.set()
            await close_serve(server, writer)


_CREATE_STORED_CALLBACK = """
import sys
from zeta.core.session import SessionManager
from zeta.protocol.types import Message, MessageOrigin, MessageRole, TextContent, with_message_origin

opened = SessionManager().create(provider="codex", model="offline", auto_project=False)
try:
    opened.store.append_message(with_message_origin(
        Message(MessageRole.USER, [TextContent(sys.stdin.read())]), MessageOrigin.USER,
    ))
finally:
    opened.store.close()
"""


@pytest.mark.platform
@pytest.mark.parametrize("syntax", ["plain", "terminal_punctuation"])
def test_session_scrub_redacts_existing_callback_without_echo(tmp_path, callback, syntax):
    text, code = callback.text, callback.code
    expected = "pasted [OAuth callback redacted] after"
    if syntax == "terminal_punctuation":
        text, expected = _terminal_punctuation_paste(code)
    # Use a separate process to model shutdown, including every retained lease.
    created = subprocess.run(
        [sys.executable, "-c", _CREATE_STORED_CALLBACK],
        env={**os.environ, "ZETA_HOME": str(tmp_path)}, input=text.encode(),
        capture_output=True, check=False, timeout=hang_guard(30),
    )
    _safe(created.stdout + created.stderr, code, "fixture creation")
    assert created.returncode == 0
    (directory,) = (tmp_path / "sessions").glob("[0-9a-f]*")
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
    if result.returncode == 1:
        for stage in (
            "opening the home", "checking session ownership", "invalidating project indexes",
            "rewriting session files", "home is in use",
        ):
            if stage.encode() in result.stderr:
                pytest.fail(f"scrub refused: {stage}", pytrace=False)
    transcript_bytes = transcript.read_bytes()
    draft_bytes = (directory / "draft").read_bytes()
    _safe(transcript_bytes, code, "offline transcript")
    _safe(draft_bytes, code, "offline draft")
    assert result.returncode == 0
    messages = [
        row["data"]["message"] for row in map(json.loads, transcript_bytes.splitlines())
        if row["type"] == "message"
    ]
    if [part["text"] for msg in messages for part in msg["content"]] != [expected]:
        pytest.fail("offline transcript did not replace exactly the callback token", pytrace=False)
    if draft_bytes != expected.encode():
        pytest.fail("offline draft did not replace exactly the callback token", pytrace=False)
    assert _row_identity(transcript) == original_identity
    assert not cache.exists()
    assert not project_cache.exists()
    scrubbed_inode = transcript.stat().st_ino
    assert _scrub(tmp_path).returncode == 0
    assert transcript.stat().st_ino == scrubbed_inode


def _row_identity(path):
    return [
        (row.get("id"), row.get("parent_id"), row.get("seq"), row["type"])
        for row in map(json.loads, path.read_bytes().splitlines())
    ]


@pytest.mark.platform
@pytest.mark.parametrize("refusal", ["live-writer", "runtime-lease", "symlink", "fifo"])
def test_scrub_refuses_unsafe_or_live_store_without_rewriting(tmp_path, refusal):
    manager = SessionManager(tmp_path, project_registry_state=ProjectRegistryState(None))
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


@pytest.mark.asyncio
async def test_composer_draft_redacts_at_save_not_per_keystroke(tmp_path, callback, monkeypatch):
    from zeta.runtime.loop import persistence as persistence_module

    calls = 0
    redact = persistence_module.redact_oauth_callbacks

    def counted(text: str) -> str:
        nonlocal calls
        calls += 1
        return redact(text)

    monkeypatch.setattr(persistence_module, "redact_oauth_callbacks", counted)
    draft = persistence_module.DraftPersistence(tmp_path / "draft", delay=60)
    path = tmp_path / "draft"
    try:
        for end in range(1, len(callback.text) + 1):
            draft.schedule(callback.text[:end])
        assert calls == 0, "keystrokes must not redact the whole draft"

        await await_or_fail(draft.flush_pending(), what="draft flush")
        assert calls == 1, "one debounced write redacts once"
        stored = path.read_bytes()
        _safe(stored, callback.code, "flushed draft")
        assert b"[OAuth callback redacted]" in stored

        for end in range(1, len(" more") + 1):
            draft.schedule(callback.text + " more"[:end])
        assert calls == 1
        pending = draft.pending_text
        _safe(pending, callback.code, "pending draft text")
        assert "[OAuth callback redacted]" in pending
    finally:
        await await_or_fail(draft.shutdown_pending(), what="draft shutdown flush")
    stored = path.read_bytes()
    _safe(stored, callback.code, "shutdown draft")
    assert b"[OAuth callback redacted] after more" in stored
