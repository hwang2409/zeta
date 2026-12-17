"""Code mode is on by default; the opt-out and a missing runtime both remove `code` and `wait`."""

from __future__ import annotations

import asyncio

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.serve_close import close_serve
from tests.support.server_client import request
from tests.test_server import _connect
from zeta.cli.main import build_parser
from zeta.tools.code import _guest
from zeta.tui.app import create_app

REINSTALL = "uv tool upgrade --reinstall zeta"


@pytest.fixture
def runtime_missing(monkeypatch):
    """An older editable tool install: the base dependency `wasmtime` is not importable."""
    _guest.missing_runtime_notice.cache_clear()
    monkeypatch.setattr(_guest, "find_spec", lambda name: None)
    yield
    _guest.missing_runtime_notice.cache_clear()


def _tool_names(registry) -> tuple[set[str], set[str]]:
    return {schema["name"] for schema in registry.schemas}, set(registry.registered_names)


async def _serve(tmp_path, settings: str):
    from zeta.server import ZetaServer

    tmp_path.mkdir(mode=0o700, exist_ok=True)
    (tmp_path / "settings.toml").write_text("[memory]\nenabled = false\n" + settings)
    server = ZetaServer(home=tmp_path, port=0, provider="codex",
                        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"))
    reader, writer = await _connect(server)
    try:
        frames = await request(reader, writer, 1, "hello", {"protocol_version": "1.2", "features": ["session_cwd"]})
        hello, = (frame["result"] for frame in frames if frame.get("id") == 1)
        await request(reader, writer, 2, "new_session", {"provider": "codex", "cwd": str(tmp_path)})
        names = _tool_names(server.controllers.attached().runtime.loop.tool_registry)
        return hello.get("notices", []), names
    finally:
        writer.close()
        await close_serve(server)


async def test_default_settings_offer_code_and_the_opt_out_removes_code_and_wait(tmp_path):
    notices, (schemas, registered) = await _serve(tmp_path / "default", "")
    assert "code" in schemas and "wait" in registered and "wait" not in schemas
    assert not any(REINSTALL in notice for notice in notices), notices

    _, (schemas, registered) = await _serve(tmp_path / "off", "[code_mode]\nenabled = false\n")
    assert "code" not in registered and "wait" not in registered


async def test_serve_without_wasmtime_starts_without_code_and_says_how_to_fix_it(tmp_path, runtime_missing):
    notices, (_, registered) = await _serve(tmp_path, "")
    assert "code" not in registered and "wait" not in registered
    assert [notice for notice in notices if REINSTALL in notice] == [_guest.RUNTIME_MISSING], notices


def test_tui_without_wasmtime_starts_without_code_and_says_how_to_fix_it(tmp_path, monkeypatch, runtime_missing):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text("[memory]\nenabled = false\n")
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    app = create_app(build_parser().parse_args(["--provider", "codex"]))
    try:
        registered = set(app.loop.tool_registry.registered_names)
        assert "code" not in registered and "wait" not in registered
        assert [notice for notice in app._startup_notices if REINSTALL in notice] == [_guest.RUNTIME_MISSING]
    finally:
        asyncio.run(app.close())
