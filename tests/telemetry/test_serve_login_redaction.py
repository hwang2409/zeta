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


USER_CODE = "CANARYUC-4F1D"
DEVICE_ID = "CANARY_device_auth_4f1d"
DEVICE_GRANT = "CANARY_device_grant_4f1d"


@pytest.mark.asyncio
async def test_remote_login_canaries_are_absent_from_wire_logs_spans_and_home(
    tmp_path, traced, monkeypatch, caplog, capfd, login_home,
):
    import httpx

    from tests.support.credentials import named_account_credentials
    from tests.test_accounts_exhaustion import _codex_token
    from zeta.core import login_flow

    caplog.set_level(logging.DEBUG)
    redirects = login_home
    real_client = httpx.AsyncClient

    def device(request):
        path = request.url.path
        if path.endswith("/usercode"):
            return httpx.Response(200, json={"device_auth_id": DEVICE_ID, "user_code": USER_CODE, "interval": "1"})
        if path.endswith("/deviceauth/token"):
            return httpx.Response(200, json={
                "authorization_code": DEVICE_GRANT, "code_challenge": "c", "code_verifier": VERIFIER,
            })
        return httpx.Response(200, json={"access_token": _codex_token("new"), "refresh_token": "r", "expires_in": 3600})

    monkeypatch.setattr(login_flow.httpx, "AsyncClient", lambda *_a, **_k: real_client(transport=httpx.MockTransport(device)))
    for provider in ("anthropic", "codex"):
        await asyncio.to_thread(
            named_account_credentials(tmp_path, provider, "work").save,
            OAuthTokens(_codex_token("old"), "refresh", 4_000_000_000),
        )
    telemetry, memory = traced
    server = _server(tmp_path, "unix", telemetry, monkeypatch)
    wire = Wire(server, "unix")
    await wire.open()
    accepted_urls: list[str] = []

    async def call(method, **params):
        return json.loads(await wire.rpc(method, method, params))

    async def settled(login_id):
        attempt = server.login_broker.attempt(login_id)
        await await_or_fail(asyncio.gather(attempt.task, return_exceptions=True), what="login attempt")
        return (await call("login_status", login_id=login_id))["result"]

    try:
        hello = await call("hello", protocol_version="1.2", features=[
            "otel", "account_list_idle_v1", "login_callback_submit_v1", "account_login_remote_v1",
        ])
        assert "account_login_remote_v1" in hello["result"]["capabilities"]["features"]
        started = (await call("login_start", account="anthropic:work", remote=True))["result"]
        rejected = f"{redirects[-1]}?{urlencode({'code': REJECTED, 'state': STATE, 'extra': REJECTED})}"
        reply = await call("login_complete", login_id=started["login_id"], callback_url=rejected)
        assert reply["error"]["data"] == {"code": "invalid_params", "reason": "callback_url_invalid"}
        good = f"{redirects[-1]}?{urlencode({'code': CODE, 'state': STATE})}"
        assert (await call("login_complete", login_id=started["login_id"], callback_url=good))["result"]
        accepted_urls.append(good)
        assert await settled(started["login_id"]) == {"state": "succeeded"}
        failing = (await call("login_start", account="anthropic:work", remote=True))["result"]
        bad = f"{redirects[-1]}?{urlencode({'code': FAILING_CODE, 'state': STATE})}"
        assert (await call("login_complete", login_id=failing["login_id"], callback_url=bad))["result"]
        accepted_urls.append(bad)
        assert (await settled(failing["login_id"]))["error"]["code"] == "login_failed"
        codex = (await call("login_start", account="codex:work", remote=True))["result"]
        assert codex["user_code"] == USER_CODE
        login_ids = [started["login_id"], failing["login_id"], codex["login_id"]]
        assert await settled(codex["login_id"]) == {"state": "succeeded"}
    finally:
        await close_serve(server, wire.writer)
    await _flush_log_worker()
    assert _serve_spans(memory, "login_complete")

    frames = [json.loads(raw) for raw in wire.received]
    for frame in frames:
        result = frame.get("result")
        if isinstance(result, dict) and "authorize_url" in result:
            # the authorize URL carries the state and the start reply carries the user code: only there
            result["authorize_url"] = ""
            result.pop("user_code", None)
    out, err = capfd.readouterr()
    files = b"".join(
        path.read_bytes() for path in sorted(tmp_path.rglob("*")) if path.is_file() and not path.is_symlink()
    ).decode("utf-8", "replace")
    surfaces = {
        "wire": json.dumps(frames), "logs": caplog.text,
        "spans": "".join(span.to_json() for span in memory.get_finished_spans()),
        "stdout": out, "stderr": err, "home": files,
    }
    secrets = [
        STATE, VERIFIER, CODE, FAILING_CODE, EXCHANGE_TEXT, REJECTED, USER_CODE, DEVICE_ID, DEVICE_GRANT,
        *accepted_urls,
    ]
    for name, text in surfaces.items():
        for secret in secrets:
            assert secret not in text, (name, secret)
            assert hashlib.sha256(secret.encode()).hexdigest() not in text, name
        if name != "wire":
            # a login id is a handle for the client that asked; it is never logged or stored
            assert not [item for item in login_ids if item in text], name
