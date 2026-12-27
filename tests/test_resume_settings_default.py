"""A settings.toml provider or model is a default for new sessions; it never blocks a resume."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import owned_app
from tests.support.serve_close import close_serve
from tests.test_server import _connect, _request
from zeta.cli.main import build_parser
from zeta.server import ZetaServer
from zeta.tui.bootstrap import create_app

SESSION_MODEL = "gpt-5.6-luna"
HOME_SETTINGS = (
    'model = "claude-sonnet-4-6"\n',
    f'model = "{SESSION_MODEL}"\n',
    'provider = "claude"\nmodel = "claude-sonnet-4-6"\n',
    'model = "openai:local/qwen"\n[openai.endpoints.local]\nbase_url = "http://127.0.0.1:9"\nauth = "none"\n',
)


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", HOME_SETTINGS)
async def test_tui_resume_keeps_session_model_over_home_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: str,
) -> None:
    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    first = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    async with owned_app(first):
        session_id = first.loop.store.session_id
        assert first.model == SESSION_MODEL
    assert home.stat().st_mode & 0o777 == 0o700
    (home / "settings.toml").write_text(settings, encoding="utf-8")

    resumed = await asyncio.to_thread(create_app, build_parser().parse_args(["--resume", session_id]))
    async with owned_app(resumed):
        assert (resumed.provider, resumed.model) == ("codex", SESSION_MODEL)
    metadata = json.loads((home / "sessions" / session_id / "meta.json").read_text())
    assert (metadata["provider"], metadata["model"]) == ("codex", SESSION_MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", HOME_SETTINGS)
async def test_serve_resume_keeps_session_model_over_home_settings(tmp_path: Path, settings: str) -> None:
    home = tmp_path / "zeta"
    server = ZetaServer(
        home=home, cwd=tmp_path, provider="codex", port=0,
        backend_factory=lambda provider, model, home: (FakeBackend([]), model),
    )
    reader, writer = await _connect(server)
    try:
        hello = {"protocol_version": "1.2", "client_version": "1.1", "features": []}
        assert "result" in (await _request(reader, writer, 1, "hello", hello))[-1]
        created = (await _request(reader, writer, 2, "new_session", {"model": SESSION_MODEL}))[-1]
        session_id = created["result"]["session"]["session_id"]
        assert "result" in (await _request(reader, writer, 3, "new_session", {"model": SESSION_MODEL}))[-1]
        assert home.stat().st_mode & 0o777 == 0o700
        (home / "settings.toml").write_text(settings, encoding="utf-8")
        resumed = (await _request(reader, writer, 4, "resume", {"session_id": session_id}))[-1]
        assert "result" in resumed, resumed
        session = resumed["result"]["session"]
        assert (session["session_id"], session["provider"], session["model"]) == (
            session_id, "codex", SESSION_MODEL,
        )
    finally:
        await close_serve(server, writer)
