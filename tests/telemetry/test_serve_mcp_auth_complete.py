"""Remote MCP OAuth (mcp_auth_complete_v1) through real serve RPC and the real loopback listener."""

import asyncio
import contextlib
import hashlib
import json
import logging
from itertools import count
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.telemetry.test_serve_login_redaction import _flush_log_worker
from tests.telemetry.test_serve_propagation import Wire, _server
from tests.telemetry.test_serve_propagation import (
    traced as traced,  # noqa: PLC0414 - pytest fixture
)
from tests.test_mcp_oauth import _FakeAuthServer
from tests.test_server import _request
from tests.test_server_observers import _observer
from zeta.mcp import oauth
from zeta.mcp.oauth import CallbackOutcome
from zeta.mcp.oauth_store import MCPCredentialStore, token_store_dir

FEATURES = ["otel", "mcp_management_v1", "mcp_auth_complete_v1"]
CODE = "CANARY_code_541"


class _Remote:
    """One controller connection driving remote MCP OAuth for server ``example``."""

    def __init__(self, wire: Wire) -> None:
        self.wire = wire
        self.ids = count(1)
        self.start_ids: list[str] = []

    async def call(self, method: str, params: dict | None = None) -> dict:
        request_id = f"{method}-{next(self.ids)}"
        if method == "mcp_auth_start" and (params or {}).get("remote"):
            self.start_ids.append(request_id)
        return json.loads(await self.wire.rpc(request_id, method, params))

    async def start(self) -> tuple[str, str, str]:
        reply = await self.call("mcp_auth_start", {"name": "example", "remote": True})
        data = reply["result"]["data"]
        assert data["state"] == "pending", reply
        query = parse_qs(urlparse(data["authorization_url"]).query)
        assert "redirect_uri" in query and "state" in query, "remote start must return the provider URL"
        return data["authorization_url"], query["redirect_uri"][0], query["state"][0]

    async def submit(self, url: str) -> dict:
        return await self.call("mcp_auth_complete", {"name": "example", "callback_url": url})

    async def status(self) -> str:
        return (await self.call("mcp_auth_status", {"name": "example"}))["result"]["data"]["state"]

    async def terminal(self) -> str:
        async def settle():
            while (state := await self.status()) == "pending":
                pass
            return state

        return await await_or_fail(settle(), what="MCP auth terminal state")


def _callback(redirect_uri: str, **fields: str) -> str:
    return f"{redirect_uri}?{urlencode(fields)}"


def _error(reply: dict) -> tuple[int, str]:
    assert "error" in reply, f"expected a refusal, got {reply}"
    error = reply["error"]
    return error["code"], error.get("data", {}).get("reason") or error.get("data", {}).get("code")


async def _get(redirect_uri: str, target: bytes) -> bytes:
    """Send one raw request line to the loopback listener, as a browser or a local process would."""
    parsed = urlparse(redirect_uri)

    async def send():
        reader, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
        writer.write(b"GET " + target + b" HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        try:
            await writer.drain()
            return await reader.read(-1)
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError, RuntimeError):
                await writer.wait_closed()

    return await await_or_fail(send(), what="loopback callback GET")


def _target(url: str) -> bytes:
    parsed = urlparse(url)
    return f"{parsed.path}?{parsed.query}".encode("ascii")


@contextlib.asynccontextmanager
async def _serve(tmp_path, monkeypatch, telemetry, *, provider=None, gate=None, features=FEATURES):
    """Serve with one OAuth server ``example`` backed by a fake provider; yields (remote, provider)."""
    provider = provider or _FakeAuthServer()
    real_client = httpx.AsyncClient

    async def handle(request):
        if gate is not None and request.url.path == "/token":
            await await_or_fail(gate.wait(), what="token endpoint gate")
        return await provider.handle(request)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw))
    wire = Wire(_server(tmp_path, "unix", telemetry, monkeypatch), "unix")
    await wire.open()
    remote = _Remote(wire)
    try:
        hello = await remote.call("hello", {"protocol_version": "1.2", "features": features})
        assert set(features) <= set(hello["result"]["capabilities"]["features"])
        listed = (await remote.call("mcp_server_list"))["result"]
        added = await remote.call("mcp_server_add", {"revision": listed["revision"], "mutation": {
            "name": "example", "scope": "user", "url": provider.server_url, "oauth": True, "client_id": "serve-test",
        }})
        assert "result" in added, added
        yield remote, provider
    finally:
        await close_serve(wire.server, wire.writer)


def _capture_offers(monkeypatch, **overrides) -> list:
    """Record each flow's validating offer, so a test can play the listener inside one loop step."""
    offers = []
    real = oauth.authorize

    async def authorize(**kwargs):
        ready = kwargs["submit_ready"]

        def submit_ready(offer):
            offers.append(offer)
            ready(offer)

        return await real(**{**kwargs, **overrides, "submit_ready": submit_ready})

    # test-contract: seam observe the flow's offer; serve and the listener still drive the real flow.
    monkeypatch.setattr(oauth, "authorize", authorize)
    return offers


@pytest.mark.asyncio
async def test_remote_start_returns_provider_url_and_submit_finishes(tmp_path, monkeypatch, traced):
    telemetry, _ = traced
    async with _serve(tmp_path, monkeypatch, telemetry) as (remote, provider):
        url, redirect_uri, state = await remote.start()
        # the provider URL itself, not a loopback launch route
        assert url.startswith("https://auth.test/authorize?")
        assert urlparse(redirect_uri).hostname == "127.0.0.1"
        # sent right after the start reply: the offer is already installed
        assert (await remote.submit(_callback(redirect_uri, code=CODE, state=state)))["result"] == {
            "data": {"state": "pending"},
        }
        assert await remote.terminal() == "succeeded"
        [token_request] = provider.token_requests
        assert token_request["code"] == CODE
        assert (await MCPCredentialStore(home=tmp_path).load("example")).token is not None


@pytest.mark.asyncio
async def test_rejected_callbacks_keep_the_attempt_pending(tmp_path, monkeypatch, traced, caplog):
    telemetry, _ = traced
    caplog.set_level(logging.DEBUG)
    async with _serve(tmp_path, monkeypatch, telemetry) as (remote, provider):
        _url, redirect_uri, state = await remote.start()
        other_port = urlparse(redirect_uri)._replace(netloc=f"127.0.0.1:{urlparse(redirect_uri).port + 1}").geturl()
        cases = {
            _callback(redirect_uri, code=CODE, state="wrong"): "state_mismatch",
            # percent-encoded non-ASCII state decodes to text the str compare_digest cannot take
            f"{redirect_uri}?code={CODE}&state=%C3%A9": "state_mismatch",
            f"{redirect_uri}?code={CODE}&state=é": "callback_url_invalid",
            f"{redirect_uri}?code={CODE}&state=\ud800": "callback_url_invalid",
            _callback(redirect_uri, code=CODE, state=state) + "#fragment": "callback_url_invalid",
            _callback(other_port, code=CODE, state=state): "callback_url_invalid",
            _callback(redirect_uri.replace("/callback", "/other"), code=CODE, state=state): "callback_url_invalid",
            f"{redirect_uri}?code={CODE}&state={state}&state={state}": "callback_url_invalid",
            f"{redirect_uri}?state={state}": "callback_url_invalid",
            _callback(redirect_uri, code="x" * 4096, state=state): "callback_url_invalid",
        }
        for callback, reason in cases.items():
            reply = await remote.submit(callback)
            assert _error(reply) == (-32602, reason), (reason, reply)
            assert reply["error"]["message"] == "invalid params"
            assert await remote.status() == "pending"
        assert provider.token_requests == []
        assert not [record for record in caplog.records if record.levelno >= logging.ERROR]

        assert "result" in await remote.submit(_callback(redirect_uri, code=CODE, state=state))
        assert await remote.terminal() == "succeeded"
        assert len(provider.token_requests) == 1


@pytest.mark.parametrize("exchange", ["succeeds", "fails"])
@pytest.mark.asyncio
async def test_second_submit_after_acceptance_is_already_submitted(tmp_path, monkeypatch, traced, exchange):
    telemetry, _ = traced
    provider = _FakeAuthServer()
    if exchange == "fails":
        handle = provider.handle

        async def failing(request):
            if request.url.path == "/token":
                provider.token_requests.append({})
                return httpx.Response(400, json={"error": "invalid_grant"}, request=request)
            return await handle(request)

        provider.handle = failing
    async with _serve(tmp_path, monkeypatch, telemetry, provider=provider) as (remote, provider):
        _url, redirect_uri, state = await remote.start()
        callback = _callback(redirect_uri, code=CODE, state=state)
        assert "result" in await remote.submit(callback)
        assert await remote.terminal() == ("succeeded" if exchange == "succeeds" else "failed")
        assert _error(await remote.submit(callback)) == (-32005, "mcp_auth_callback_already_submitted")
        assert len(provider.token_requests) == 1


@pytest.mark.asyncio
async def test_first_valid_callback_wins_between_listener_and_submit(tmp_path, monkeypatch, traced):
    telemetry, _ = traced
    offers = _capture_offers(monkeypatch)
    gate = asyncio.Event()
    async with _serve(tmp_path, monkeypatch, telemetry, gate=gate) as (remote, provider):
        try:
            # submit first: the listener's offer in the same flow step is refused, one exchange runs
            _url, redirect_uri, state = await remote.start()
            callback = _callback(redirect_uri, code=CODE, state=state)
            assert "result" in await remote.submit(callback)
            assert offers[-1](callback) is CallbackOutcome.ALREADY_SUBMITTED
            gate.set()
            assert await remote.terminal() == "succeeded"
            assert len(provider.token_requests) == 1

            # listener first: the browser GET wins, a later submit is refused
            _url, redirect_uri, state = await remote.start()
            callback = _callback(redirect_uri, code=CODE, state=state)
            assert (await _get(redirect_uri, _target(callback))).startswith(b"HTTP/1.1 200 ")
            assert _error(await remote.submit(callback)) == (-32005, "mcp_auth_callback_already_submitted")
            assert await remote.terminal() == "succeeded"
            assert len(provider.token_requests) == 2
        finally:
            gate.set()


@pytest.mark.asyncio
async def test_expired_attempt_refuses_late_callbacks(tmp_path, monkeypatch, traced):
    telemetry, _ = traced
    offers = _capture_offers(monkeypatch, listen_timeout=0)
    async with _serve(tmp_path, monkeypatch, telemetry) as (remote, provider):
        _url, redirect_uri, state = await remote.start()
        assert await remote.terminal() == "failed"
        callback = _callback(redirect_uri, code=CODE, state=state)
        assert _error(await remote.submit(callback)) == (-32005, "mcp_auth_expired")
        [offer] = offers
        assert offer(callback) is CallbackOutcome.EXPIRED
        assert provider.token_requests == []


@pytest.mark.asyncio
async def test_cancelled_attempt_refuses_callbacks_before_and_after_acceptance(tmp_path, monkeypatch, traced):
    telemetry, _ = traced
    gate = asyncio.Event()
    async with asyncio.timeout(hang_guard(10)):
        async with _serve(tmp_path, monkeypatch, telemetry, gate=gate) as (remote, _provider):
            try:
                _url, redirect_uri, state = await remote.start()
                assert (await remote.call("mcp_auth_cancel", {"name": "example"}))["result"]["data"] == {
                    "state": "cancelled",
                }
                assert _error(await remote.submit(_callback(redirect_uri, code=CODE, state=state))) == (
                    -32005, "mcp_auth_not_pending",
                )

                # accepted, then cancelled while the exchange waits on the gate
                _url, redirect_uri, state = await remote.start()
                callback = _callback(redirect_uri, code=CODE, state=state)
                assert "result" in await remote.submit(callback)
                assert (await remote.call("mcp_auth_cancel", {"name": "example"}))["result"]["data"] == {
                    "state": "cancelled",
                }
                assert _error(await remote.submit(callback)) == (-32005, "mcp_auth_not_pending")
                assert (await MCPCredentialStore(home=tmp_path).load("example")).token is None
            finally:
                gate.set()
                await remote.call("mcp_auth_cancel", {"name": "example"})


@pytest.mark.asyncio
async def test_another_controller_cannot_complete_the_attempt(tmp_path, monkeypatch, traced):
    telemetry, _ = traced
    features = [*FEATURES, "multi_controller"]
    async with _serve(tmp_path, monkeypatch, telemetry, features=features) as (remote, _provider):
        other = Wire(remote.wire.server, "unix")
        other.reader, other.writer = await await_or_fail(
            asyncio.open_unix_connection(str(remote.wire.server.socket_path)), what="second controller",
        )
        try:
            intruder = _Remote(other)
            assert "result" in await intruder.call("hello", {"protocol_version": "1.2", "features": features})
            _url, redirect_uri, state = await remote.start()
            callback = _callback(redirect_uri, code=CODE, state=state)
            assert _error(await intruder.submit(callback)) == (-32005, "mcp_auth_not_pending")
            assert await remote.status() == "pending"
            assert "result" in await remote.submit(callback)
            assert await remote.terminal() == "succeeded"
        finally:
            other.writer.close()


@pytest.mark.asyncio
async def test_provider_error_with_matching_state_ends_the_attempt(tmp_path, monkeypatch, traced):
    telemetry, _ = traced
    async with _serve(tmp_path, monkeypatch, telemetry) as (remote, provider):
        _url, redirect_uri, state = await remote.start()
        declined = _callback(redirect_uri, error="access_denied", state=state)
        assert (await remote.submit(declined))["result"] == {"data": {"state": "pending"}}
        assert await remote.terminal() == "failed"
        assert _error(await remote.submit(_callback(redirect_uri, code=CODE, state=state))) == (
            -32005, "mcp_auth_callback_already_submitted",
        )
        assert provider.token_requests == []


@pytest.mark.asyncio
async def test_feature_gates_and_observer_refusal(tmp_path, monkeypatch, traced):
    telemetry, _ = traced
    async with _serve(tmp_path, monkeypatch, telemetry, features=["otel", "mcp_management_v1"]) as (remote, _):
        assert remote.wire.server is not None
        missing = await remote.call("mcp_auth_complete", {"name": "example", "callback_url": "http://127.0.0.1/"})
        assert missing["error"]["code"] == -32601
        for remote_flag in (True, False):
            refused = await remote.call("mcp_auth_start", {"name": "example", "remote": remote_flag})
            assert _error(refused) == (-32602, "invalid_params")
        assert await remote.status() == "idle"
        reader, writer = await _observer(remote.wire.server, features=["serve_observers", *FEATURES])
        try:
            reply = (await _request(reader, writer, 9, "mcp_auth_complete", {"bogus": True}))[-1]
            assert reply["error"]["code"] == -32008
            assert reply["error"]["data"]["reason"] == "observer_read_only"
        finally:
            writer.close()
    hello_dropped = Wire(_server(tmp_path / "dropped", "unix", telemetry, monkeypatch), "unix")
    await hello_dropped.open()
    try:
        hello = json.loads(await hello_dropped.rpc("hello", "hello", {
            "protocol_version": "1.2", "features": ["mcp_auth_complete_v1"],
        }))
        assert "mcp_auth_complete_v1" not in hello["result"]["capabilities"]["features"]
    finally:
        await close_serve(hello_dropped.server, hello_dropped.writer)


@pytest.mark.asyncio
async def test_loopback_forgeries_cannot_end_the_attempt(tmp_path, monkeypatch, traced, caplog):
    telemetry, _ = traced
    caplog.set_level(logging.DEBUG)
    async with _serve(tmp_path, monkeypatch, telemetry) as (remote, provider):
        _url, redirect_uri, state = await remote.start()
        real = state.encode("ascii")
        for target in (
            b"/callback?error=x",
            b"/callback?error=x&state=wrong",
            b"http://evil/callback?error=x&state=" + real,
            b"//evil/callback?error=x&state=" + real,
            b"/callback?code=c&state=%C3%A9",
            b"/callback?code=c&state=\xc3\xa9",
        ):
            reply = await _get(redirect_uri, target)
            assert reply.startswith(b"HTTP/1.1 400 "), (target, reply)
            assert await remote.status() == "pending"
        assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
        assert "result" in await remote.submit(_callback(redirect_uri, code=CODE, state=state))
        assert await remote.terminal() == "succeeded"
        assert len(provider.token_requests) == 1


@pytest.mark.parametrize("resource_source", ["published-path", "configured-path", "fallback"])
@pytest.mark.asyncio
async def test_remote_url_appears_only_in_the_start_reply(
    tmp_path, monkeypatch, traced, caplog, capfd, resource_source,
):
    telemetry, memory = traced
    # test-contract: seam turn on built-in telemetry capture for this serve home.
    telemetry._capture_home = tmp_path
    caplog.set_level(logging.DEBUG)
    path_secret, query_secret = "CANARY_mcp_path_541", "CANARY_mcp_query_541"
    param_secret, client_secret = "CANARY_mcp_param_541", "CANARY_mcp_client_541"
    description = "CANARY_mcp_description_541"
    server_url = f"https://mcp.linear.test/mcp/{path_secret}"
    if resource_source == "fallback":
        # the fallback resource is the full configured URL, query included
        server_url += f"?key={query_secret}"
    resource = "https://mcp.linear.test/mcp" if resource_source == "published-path" else server_url
    endpoint = "https://auth.test/authorize"
    if resource_source == "configured-path":
        endpoint += "?provider=CANARY_mcp_provider_541"
    provider = _FakeAuthServer(
        server_url=server_url, resource=resource,
        authorization_server=server_url if resource_source == "fallback" else "https://auth.test",
    )
    provider.next_access_token = "CANARY_mcp_access_541"
    provider.next_refresh_token = "CANARY_mcp_refresh_541"
    real_client = httpx.AsyncClient

    async def handle(request):
        logging.getLogger("httpx").debug("request: %s", request.url)
        path = request.url.path
        if path.startswith("/.well-known/oauth-protected-resource"):
            if resource_source == "fallback":
                return httpx.Response(404)
            return httpx.Response(200, json={"resource": resource, "authorization_servers": ["https://auth.test"]})
        if path.startswith("/.well-known/oauth-authorization-server"):
            return httpx.Response(200, json={
                "issuer": provider.authorization_server, "authorization_endpoint": endpoint,
                "token_endpoint": "https://auth.test/token",
            })
        return await provider.handle(request)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw))
    config = tmp_path.parent / f"{tmp_path.name}-mcp.json"
    config.write_text(json.dumps({"servers": {"example": {
        "transport": "streamable-http", "url": server_url, "auth": {
            "type": "oauth", "client_id": "serve-test", "client_secret": client_secret,
            "authorization_params": {"audience": param_secret},
        },
    }}}))
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(config))
    wire = Wire(_server(tmp_path, "unix", telemetry, monkeypatch), "unix")
    await wire.open()
    remote = _Remote(wire)
    callbacks = []
    try:
        await remote.call("hello", {"protocol_version": "1.2", "features": FEATURES})
        url, redirect_uri, state = await remote.start()
        query = parse_qs(urlparse(url).query)
        assert query["resource"] == [resource] and query["audience"] == [param_secret]
        assert "client_secret" not in query and "code_verifier" not in query
        callbacks.append(_callback(redirect_uri, code=CODE, state="wrong"))
        assert _error(await remote.submit(callbacks[-1])) == (-32602, "state_mismatch")
        callbacks.append(_callback(redirect_uri, code=CODE, state=state))
        assert "result" in await remote.submit(callbacks[-1])
        assert await remote.terminal() == "succeeded"
        _url, redirect_uri, second_state = await remote.start()
        callbacks.append(_callback(redirect_uri, error="access_denied", error_description=description, state=second_state))
        assert "result" in await remote.submit(callbacks[-1])
        assert await remote.terminal() == "failed"
    finally:
        await close_serve(wire.server, wire.writer)
    await _flush_log_worker()

    [token_request] = provider.token_requests
    verifier = token_request["code_verifier"]
    assert token_request["client_secret"] == client_secret
    frames = [json.loads(raw) for raw in wire.received]
    starts = [frame for frame in frames if frame.get("id") in remote.start_ids]
    assert len(starts) == 2
    others = [frame for frame in frames if frame.get("id") not in remote.start_ids]
    out, err = capfd.readouterr()
    tokens = token_store_dir(tmp_path)
    files = b"".join(
        path.read_bytes() for path in sorted(tmp_path.rglob("*"))
        if path.is_file() and not path.is_symlink() and tokens not in path.parents
    ).decode("utf-8", "replace")
    surfaces = {
        "wire": json.dumps(others),
        "logs": caplog.text,
        "spans": "".join(span.to_json() for span in memory.get_finished_spans()),
        "stdout": out,
        "stderr": err,
        "home and capture": files,
    }
    # The start reply may carry these, because the provider needs them; nothing else may.
    url_parts = [url, state, second_state, path_secret, query_secret, param_secret, endpoint]
    never = [CODE, verifier, client_secret, description, "CANARY_mcp_access_541", "CANARY_mcp_refresh_541", *callbacks]
    for name, text in surfaces.items():
        for secret in url_parts + never:
            assert secret not in text, (name, secret)
            assert hashlib.sha256(secret.encode()).hexdigest() not in text, (name, secret)
    start_text = json.dumps(starts)
    for secret in never:
        assert secret not in start_text, secret
    assert all(frame["result"]["data"]["state"] == "pending" for frame in starts)

