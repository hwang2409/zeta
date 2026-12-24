"""Exercise setup through the installed CLI, a real terminal, and the serve wire."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shlex
import signal
import struct
import subprocess
import sys
import termios
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.support.account_homes import build_account_home
from tests.support.processes import (
    SPAWN_DEADLINE_SECONDS,
    open_pty,
    read_pty_until,
    reap_process,
)
from tests.support.serve_contract import ServeContract
from tests.test_first_run import _publish, _registry
from zeta.accounts import AccountId

ROOT = Path(__file__).resolve().parents[1]
_START = """
import asyncio, os, threading
from pathlib import Path
from zeta.cli.main import main
from zeta.oauth import OAuthTokens
from zeta.tui import first_run

def browser(url):
    assert threading.current_thread() is not threading.main_thread()
    assert url == 'https://example.invalid/authorize?fixture=login'
    return False

async def login(provider, pkce, *, on_authorization_url):
    assert threading.current_thread() is not threading.main_thread()
    if os.environ.get('FI_API') == 'before-url':
        Path('before-url').touch()
        await asyncio.wait_for(asyncio.Event().wait(), 20)
    on_authorization_url('https://example.invalid/authorize?fixture=login')
    if os.environ.get('FI_API') == 'timeout':
        raise TimeoutError
    if os.environ.get('FI_API') == 'hold':
        await asyncio.wait_for(asyncio.Event().wait(), 20)
    await asyncio.to_thread(provider.credential_store.save, OAuthTokens('test-token', 'test-refresh', 4000000000))

class Local:
    def raise_for_status(self): pass
    def json(self):
        return {'models':[{'name':'qwen3:4b'}]} if Path('ollama-up').exists() else {'models':[]}

def probe(url, *, timeout):
    assert threading.current_thread() is not threading.main_thread()
    assert url == 'http://ollama.invalid:11434/api/tags' and timeout > 0
    return Local()

first_run.run_login = login
first_run.webbrowser.open = browser
first_run.httpx.get = probe
raise SystemExit(main())
"""


def _env(root: Path, **overrides: str) -> dict[str, str]:
    environment = dict(os.environ)
    for key in ("ZETA_ALLOW_API_KEY", "ZETA_TEST_SCRIPTED_PROVIDER", "ANTHROPIC_API_KEY", "CODEX_HOME", "CLAUDE_CONFIG_DIR", "LINES", "COLUMNS"):
        environment.pop(key, None)
    return environment | {"HOME": str(root), "ZETA_HOME": str(root / "home"), "ZETA_ACCOUNT_HOME": str(root / "auth"),
                          "OLLAMA_HOST": "ollama.invalid:11434", "TERM": "xterm-256color"} | overrides


@contextmanager
def _terminal(root: Path, size: tuple[int, int], *args: str, **overrides: str):
    with open_pty() as (master, slave):
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", size[1], size[0], 0, 0))
        original = termios.tcgetattr(slave)
        process = subprocess.Popen([sys.executable, "-c", _START, *args], cwd=root, env=_env(root, **overrides),
                                   stdin=slave, stdout=slave, stderr=slave)
        output = bytearray()
        def see(text: str, start: int = 0) -> None:
            read_pty_until(master, text.encode(), process=process, output=output, start=start, timeout=12)
        def key(value: bytes) -> None:
            os.write(master, value)
        try:
            yield process, see, key, output
            assert reap_process(process, timeout=SPAWN_DEADLINE_SECONDS) == 0
            restored = termios.tcgetattr(slave)
            if sys.platform == "darwin":
                # Darwin sets the transient PENDIN bit as it retypes queued input.
                restored[3] &= ~0x20000000
                original[3] &= ~0x20000000
            assert restored == original
        finally:
            if process.poll() is None:
                process.kill()
                reap_process(process, timeout=SPAWN_DEADLINE_SECONDS)


def _cli(root: Path, *args: str, **overrides: str):
    return subprocess.run([sys.executable, "-c", _START, *args], cwd=root, env=_env(root, **overrides),
                          input="", capture_output=True, text=True, timeout=SPAWN_DEADLINE_SECONDS, check=False)


@pytest.mark.platform
@pytest.mark.parametrize(("size", "heading"), [((60, 16), "first-run setup"), ((40, 12), "zeta setup"), ((20, 8), "terminal too small")])
def test_full_compact_and_too_small_picker_cancel_without_writers(tmp_path, size, heading):
    with _terminal(tmp_path, size) as (_, see, key, output):
        see(heading)
        if size[0] >= 60:
            see("Ollama")
            assert b"> Claude" in output
        key(b"\x03")
        see("setup cancelled")
    assert not (tmp_path / "home").exists()
    assert not (tmp_path / "auth").exists()


@pytest.mark.platform
@pytest.mark.parametrize(("provider", "stored", "moves"), [("claude", "anthropic", 0), ("codex", "codex", 2), ("ollama", None, 4)])
def test_confirm_first_provider_runs_to_composer(tmp_path, provider, stored, moves):
    (tmp_path / "ollama-up").touch()
    with _terminal(tmp_path, (100, 25), "--no-auto-memory") as (_, see, key, output):
        see("use local models")
        key(b"\x1b[B" * moves + b"\r")
        see("enter confirm")
        mark = len(output)
        key(b"\r")
        see(" › ", mark)
        key(b"\x04")
        see("resume with:", mark)
    assert (tmp_path / "home" / "settings.toml").read_text() == f'provider = "{provider}"\n'
    assert len(list((tmp_path / "home" / "sessions").glob("*/meta.json"))) == 1
    if stored is not None:
        value = json.loads((tmp_path / "auth" / "accounts.json").read_text())
        assert value["defaults"][stored] == f"{stored}:default"


@pytest.mark.platform
@pytest.mark.parametrize("cancel", ["escape", "sigint"])
def test_browser_failure_shows_url_and_esc_or_sigint_drains_login(tmp_path, cancel):
    with _terminal(tmp_path, (92, 22), FI_API="hold") as (process, see, key, output):
        see("add another")
        key(b"\r")
        see("enter confirm")
        key(b"\r")
        see("did not open;")
        see("https://example.invalid/authorize?fixture=login")
        key(b"\x19")
        see("\x1b]52;c;")
        if cancel == "sigint":
            process.send_signal(signal.SIGINT)
        else:
            mark = len(output)
            key(b"\x1b")
            see("add another", mark)
            key(b"\x03")
        see("setup cancelled")
    assert not (tmp_path / "home").exists()
    assert {str(p.relative_to(tmp_path / "auth")) for p in (tmp_path / "auth").rglob("*") if p.is_file()} == {
        "storage-format.json", ".storage-format.lock", "account-locks/anthropic/login.lock",
        "mesh/status.fence", "mesh/status_receivers.v1.json",
    }


@pytest.mark.platform
def test_named_accounts_in_order_and_duplicate_label_stays_on_prompt(tmp_path):
    auth = tmp_path / "auth"
    account = _publish(auth, "anthropic", "first")
    _registry(auth, accounts=(account, AccountId("anthropic", "second"), AccountId("codex", "work")))
    before = (auth / "accounts.json").read_bytes()
    with _terminal(tmp_path, (100, 25)) as (_, see, key, output):
        see("codex:work — unavailable")
        screen = bytes(output)
        assert screen.index(b"> anthropic:first") < screen.index(b"anthropic:second") < screen.index(b"codex:work")
        key(b"\x1b[B\x1b[B\r")
        see("label:")
        key(b"first\r")
        see("that account label already exists")
        key(b"\x03")
        see("setup cancelled")
    assert (auth / "accounts.json").read_bytes() == before
    assert not (tmp_path / "home").exists()


def test_headless_and_non_tty_share_exact_text_and_json_recovery(tmp_path):
    auth = tmp_path / "auth"
    work = _publish(auth, "codex", "work")
    _registry(auth, accounts=(work, AccountId("codex", "stale")))
    text = _cli(tmp_path, "--provider", "codex", "--no-session", "-p", "unused")
    no_tty = _cli(tmp_path, "--provider", "codex")
    wire = _cli(tmp_path, "--provider", "codex", "-p", "unused", "--format", "json")
    assert text.returncode == no_tty.returncode == wire.returncode == 2
    assert text.stdout == no_tty.stdout == wire.stderr == ""
    assert text.stderr == no_tty.stderr
    assert "codex:work (available)" in text.stderr
    assert "codex:stale (unavailable)" in text.stderr
    assert "zeta login codex --account stale --replace; then zeta accounts default codex:stale; then zeta --provider codex" in text.stderr
    line, = wire.stdout.splitlines()
    data = json.loads(line)["data"]
    assert data["code"] == "setup_required" and data["reason"] == "account_default_missing"
    assert data["recoveries"][0] == [{"surface":"cli", "command":"zeta accounts default codex:work"},
                                     {"surface":"serve", "command":"new_session.provider=codex"}]
    assert not (tmp_path / "home").exists()
    docs = (ROOT / "docs/accounts.md").read_text()
    for command in data["recoveries"][0][:1]:
        assert f'`{command["command"]}`' in docs
    assert '`zeta --provider codex`' in docs


@pytest.mark.asyncio
async def test_real_serve_setup_refusal_leaves_attachment_and_retry_creates_one_session(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path / "auth"))
    contract = await ServeContract.start(tmp_path, "websocket", scripted_provider=False)
    try:
        client = await contract.connect("controller")
        await client.request("hello", "hello", {"protocol_version":"1.2", "features":["session_park"]})
        old = (await client.request("old", "new_session", {"provider":"ollama"}))["result"]["session"]["session_id"]
        gone = await client.request("missing", "new_session", {"provider":"codex"})
        error = gone["error"]
        assert error["message"] == "session setup is required before a session can be created"
        assert error["code"] == -32005 and error["data"]["reason"] == "login_required"
        cli = _cli(tmp_path, "--provider", "codex", "-p", "unused", "--format", "json")
        assert json.loads(cli.stdout)["data"] == error["data"]
        assert (await client.request("kept", "status"))["result"]["session"]["session_id"] == old
        assert len(list((tmp_path / "home" / "sessions").glob("*/meta.json"))) == 1
        _publish(tmp_path / "auth", "codex", "work")
        new = (await client.request("new", "new_session", {"provider":"codex"}))["result"]["session"]["session_id"]
        assert new != old
        assert len(list((tmp_path / "home" / "sessions").glob("*/meta.json"))) == 2
    finally:
        await contract.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_named_unavailable_without_default_renders_exact_recovery(tmp_path, monkeypatch):
    auth = tmp_path / "auth"
    await asyncio.to_thread(build_account_home, auth, (AccountId("codex", "work"),))
    # Registration initially sets a default; remove only that selection.
    _registry(auth, accounts=(AccountId("codex", "work"),))
    with _terminal(tmp_path, (60, 16), "--provider", "codex") as (_, see, key, _):
        see("> codex:work — unavailable")
        key(b"\r")
        see("re-login to")
        key(b"\x03")
        see("setup cancelled")
    command = "zeta login codex --account work --replace"
    default = "zeta accounts default codex:work"
    for args in ((), ("-p", "unused")):
        text = _cli(tmp_path, "--provider", "codex", *args)
        assert text.returncode == 2
        assert "codex:work (unavailable)" in text.stderr
        assert command in text.stderr and default in text.stderr
    wire = _cli(tmp_path, "--provider", "codex", "-p", "unused", "--format", "json")
    assert wire.returncode == 2
    line, = wire.stdout.splitlines()
    data = json.loads(line)["data"]
    assert data["reason"] == "account_unavailable"
    assert data["accounts"] == [{"account": "codex:work", "label": "work", "provider": "codex", "available": False}]
    assert data["recoveries"] == [[{"surface": "cli", "command": command}, {"surface": "cli", "command": default},
                                   {"surface": "serve", "command": "new_session.provider=codex"}]]
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(auth))
    contract = await ServeContract.start(tmp_path, "websocket", scripted_provider=False)
    try:
        client = await contract.connect("controller")
        await client.request("hello", "hello", {"protocol_version": "1.2"})
        response = await client.request("new", "new_session", {"provider": "codex"})
        assert response["error"]["code"] == -32005
        assert response["error"]["data"] == data
    finally:
        await contract.close()


@pytest.mark.platform
def test_ollama_failure_renders_two_copyable_commands(tmp_path):
    with _terminal(tmp_path, (100, 25), "--no-auto-memory") as (_, see, key, output):
        see("use local models")
        key(b"\x1b[B" * 4 + b"\r")
        see("enter confirm")
        key(b"\r")
        see("ollama pull qwen3:4b")
        assert b"ollama serve\x1b[0m\r\r\n" in output
        key(b"\x03")
        see("setup cancelled")


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("raw_home", ["state", "~/state"])
async def test_relative_and_tilde_zeta_home_on_launch(tmp_path, monkeypatch, raw_home):
    overrides = {"ZETA_HOME": raw_home}
    headless = _cli(tmp_path, "--provider", "codex", "-p", "unused", **overrides)
    assert headless.returncode == 2, headless.stderr
    assert "provider login is required" in headless.stderr
    with _terminal(tmp_path, (60, 16), "--provider", "codex", **overrides) as (_, see, key, _):
        see("provider login is required")
        key(b"\x03")
        see("setup cancelled")
    assert not (tmp_path / "state").exists()
    monkeypatch.setenv("HOME", str(tmp_path))
    contract = await ServeContract.start(tmp_path, "websocket", env_home_override=raw_home)
    try:
        client = await contract.connect("controller")
        await client.request("hello", "hello", {"protocol_version": "1.2"})
        assert "result" in await client.request("new", "new_session", {"provider": "codex"})
        assert len(list((tmp_path / "state" / "sessions").glob("*/meta.json"))) == 1
    finally:
        await contract.close()

@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["unsafe_mode", "symlink", "not_directory", "missing_parent", "parent_unsafe", "darwin_acl", "account_registry_conflict", "account_registry_corrupt"])
async def test_integrity_refusals_render_across_surfaces(tmp_path, monkeypatch, kind):
    if kind == "darwin_acl" and sys.platform != "darwin":
        pytest.skip("Darwin extended ACLs")
    parent = tmp_path / "parent"
    parent.mkdir(mode=0o700)
    auth = parent / "auth"
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(auth))
    contract = await ServeContract.start(tmp_path, "websocket", scripted_provider=False)
    try:
        if auth.exists():
            auth.rename(parent / "startup-auth")
        if kind == "unsafe_mode":
            auth.mkdir(mode=0o755)
        elif kind == "symlink":
            auth.symlink_to(tmp_path / "home", target_is_directory=True)
        elif kind == "not_directory":
            auth.write_text("unchanged")
        elif kind == "missing_parent":
            parent.rename(tmp_path / "moved")
        elif kind == "parent_unsafe":
            parent.chmod(0o777)
        elif kind == "darwin_acl":
            auth.mkdir(mode=0o700)
            await asyncio.to_thread(subprocess.run, ["chmod", "+a", "everyone allow list", str(auth)], check=True)
        else:
            (auth / "accounts" / "codex" / "work").mkdir(parents=True)
            auth.chmod(0o700)
            if kind == "account_registry_corrupt":
                (auth / "accounts.json").write_text("not JSON")
        client = await contract.connect("controller")
        await client.request("hello", "hello", {"protocol_version": "1.2"})
        error = (await client.request("new", "new_session"))["error"]
        with _terminal(tmp_path, (120, 25), "--provider", "codex", ZETA_ACCOUNT_HOME=str(auth)) as (_, see, key, _):
            see("manually")
            key(b"\x03")
            see("setup cancelled")
        text = _cli(tmp_path, "--provider", "codex", "-p", "unused", ZETA_ACCOUNT_HOME=str(auth))
        wire = _cli(tmp_path, "--provider", "codex", "-p", "unused", "--format", "json", ZETA_ACCOUNT_HOME=str(auth))
        assert text.returncode == wire.returncode == 1
        assert "manually" in text.stderr
        payload = json.loads(wire.stdout)["data"]
        assert payload == error["data"]
        if kind.startswith("account_registry_"):
            assert error["code"] == -32005 and payload["reason"] == kind
            assert payload["evidence"] == ["codex:work"]
        else:
            assert error["code"] == -32000 and payload["kind"] == kind
            assert payload["evidence"]["home_role"] == "account"
            flag = "-lde" if kind == "darwin_acl" else "-ldn"
            assert payload["recovery_commands"][0].startswith(f"ls {flag} -- ")
            # Local text names the refused component and why; serve carries only the reason.
            component = shlex.split(payload["recovery_commands"][0])[-1]
            assert f"{component}: {payload['evidence']['reason']}" in text.stderr
            assert f"{component}: {payload['evidence']['reason']}" in json.loads(wire.stdout)["message"]
        assert not list((tmp_path / "home" / "sessions").glob("*/meta.json"))
    finally:
        await contract.close()
