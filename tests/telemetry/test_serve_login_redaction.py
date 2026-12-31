"""Login callback secrets must not escape serve, even with telemetry and DEBUG logs on."""

import asyncio
import hashlib
import json
import logging
import threading
from dataclasses import replace
from urllib.parse import urlencode

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.telemetry.test_serve_propagation import Wire, _serve_spans, _server
from tests.telemetry.test_serve_propagation import (
    traced as traced,  # noqa: PLC0414 - pytest fixture
)
from tests.test_server import _request
from tests.test_server_observers import _observer
from zeta.accounts import remote_login
from zeta.oauth import OAuthTokens
from zeta.providers import anthropic
from zeta.providers import login as providers
from zeta.server.approval_settlement.owner import queue_traceback

STATE = "CANARYstate4f1d"
VERIFIER = "CANARYverifier4f1d"
CODE = "CANARY_code_4f1d"
FAILING_CODE = "CANARY_failing_code_4f1d"
DESCRIPTION = "CANARY_provider_description_4f1d"
EXCHANGE_TEXT = "CANARY_exchange_exception_4f1d"
REJECTED = "CANARY_rejected_url_4f1d"


@pytest.fixture
def login_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    # test-contract: seam keep the real macOS keychain out of the login under test
    monkeypatch.setattr(anthropic, "_keychain_claude_tokens", lambda: None)
    real_build = remote_login.build_login_provider
    monkeypatch.setattr(
        remote_login, "build_login_provider",
        lambda provider, home, account="default": replace(real_build(provider, home, account), callback_port=0),
    )
    monkeypatch.setattr(remote_login, "pkce_values", lambda: (VERIFIER, "challenge", STATE))
    redirects = []

    def build(state, challenge, redirect):
        redirects.append(redirect)
        return "https://authorize.invalid/?" + urlencode({"state": state})

    async def exchange(client, code, state, verifier, redirect):
        if code == FAILING_CODE:
            raise RuntimeError(f"{EXCHANGE_TEXT} {code} {verifier}")
        return OAuthTokens("access", "refresh", 4_000_000_000)

    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    return redirects


async def _flush_log_worker() -> None:
    """Serve tracebacks go through a background queue; the flush record follows them all."""
    flushed = threading.Event()

    class Flushed(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            flushed.set()

    target = logging.getLogger("tests.login_redaction_flush")
    handler = Flushed()
    target.addHandler(handler)
    try:
        queue_traceback(target, "flush", exc_info=(Exception, Exception("flush"), None))
        assert await await_or_fail(asyncio.to_thread(flushed.wait, hang_guard(10)), what="flush serve log worker")
    finally:
        target.removeHandler(handler)


@pytest.mark.asyncio
async def test_login_callback_canaries_are_absent_from_wire_logs_spans_and_home(
    tmp_path, traced, monkeypatch, caplog, capfd, login_home,
):
    caplog.set_level(logging.DEBUG)
    telemetry, memory = traced
    server = _server(tmp_path, "unix", telemetry, monkeypatch)
    wire = Wire(server, "unix")
    redirects = login_home
    observer_frames: list[dict] = []
    accepted_urls: list[str] = []
    writers = []
    await wire.open()
    writers.append(wire.writer)

    def logins():
        [client] = [client for client in server.connections.clients() if client.role != "observer"]
        return client.logins

    async def call(method, **params):
        return json.loads(await wire.rpc(method, method, params))

    async def start():
        result = (await call("login_start", provider="claude"))["result"]
        assert result["state"] == "pending" and STATE in result["authorization_url"]

    async def submit(**fields):
        url = f"{redirects[-1]}?{urlencode(fields)}"
        reply = await call("login_complete", provider="claude", callback_url=url)
        if reply.get("result") == {"state": "pending"}:
            accepted_urls.append(url)
        return reply

    async def settled():
        task = logins().attempts["claude"].task
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="login task")
        return (await call("login_status", provider="claude"))["result"]

    try:
        hello = await call("hello", protocol_version="1.2", features=["otel", "login_callback_submit_v1"])
        assert "login_callback_submit_v1" in hello["result"]["capabilities"]["features"]
        # a rejected submission, then success on the same login
        await start()
        rejected = await submit(code=REJECTED, state=STATE, extra=REJECTED)
        assert rejected["error"]["data"] == {"code": "invalid_params", "reason": "callback_url_invalid"}
        assert (await submit(code=CODE, state=STATE))["result"] == {"state": "pending"}
        assert await settled() == {"state": "succeeded"}
        # a provider error
        await start()
        assert (await submit(error="access_denied", error_description=DESCRIPTION, state=STATE))["result"]
        assert (await settled())["error"]["code"] == "login_callback_error"
        # a failed token exchange
        await start()
        assert (await submit(code=FAILING_CODE, state=STATE))["result"]
        assert (await settled())["error"]["code"] == "login_failed"
        # an observer attempt
        observer, observer_writer = await _observer(server, features=["serve_observers", "login_callback_submit_v1"])
        writers.append(observer_writer)
        await start()
        url = f"{redirects[-1]}?{urlencode({'code': CODE, 'state': STATE})}"
        observer_frames += await _request(observer, observer_writer, "observer", "login_complete", {
            "provider": "claude", "callback_url": url,
        })
        assert observer_frames[-1]["error"]["code"] == -32008
        # a cancel, then a login left pending for the disconnect below
        assert (await call("login_cancel", provider="claude"))["result"] == {"state": "cancelled"}
        await start()
    finally:
        await close_serve(server, *writers)
    await _flush_log_worker()
    assert _serve_spans(memory, "login_complete")
    assert len(accepted_urls) == 3

    frames = [json.loads(raw) for raw in wire.received] + observer_frames
    for frame in frames:
        result = frame.get("result")
        if isinstance(result, dict) and "authorization_url" in result:
            # The provider needs the state in the authorize URL; it may appear only there.
            result["authorization_url"] = ""
    out, err = capfd.readouterr()
    files = b"".join(
        path.read_bytes() for path in sorted(tmp_path.rglob("*")) if path.is_file() and not path.is_symlink()
    ).decode("utf-8", "replace")
    surfaces = {
        "wire": json.dumps(frames),
        "logs": caplog.text,
        "spans": "".join(span.to_json() for span in memory.get_finished_spans()),
        "stdout": out,
        "stderr": err,
        "home": files,
    }
    secrets = [STATE, VERIFIER, CODE, FAILING_CODE, DESCRIPTION, EXCHANGE_TEXT, REJECTED, *accepted_urls]
    for name, text in surfaces.items():
        for secret in secrets:
            assert secret not in text, name
            assert hashlib.sha256(secret.encode()).hexdigest() not in text, name
