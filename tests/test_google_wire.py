from __future__ import annotations

import asyncio
import hashlib
import json
from collections import deque
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.support.owned import await_or_fail
from tests.test_google_g0 import _send
from zeta.accounts import AccountId
from zeta.accounts.home import AccountHomes
from zeta.core.login_flow import run_login
from zeta.providers.google import GoogleCredentialDriver
from zeta.providers.google_wire import (
    GOOGLE_REDIRECT_URI,
    GooglePublicClientConfig,
    GoogleWire,
    GoogleWireError,
)
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, advance

_CONFIG = GooglePublicClientConfig("SYNTHETIC-test-public-client-id", "SYNTHETIC-test-public-client-field")
_ACCOUNT = AccountId("google", "fake")
_ACCESS = "synthetic-outer-access"
_REFRESH = "synthetic-outer-refresh"
_DOWN = "synthetic-downscope-access"
_ROTATED = "synthetic-rotated-refresh"
_SCOPE = "https://www.googleapis.com/auth/aicode"
_PROJECT = "fake-project"
_NEON = "gemini-4-neon-xhigh"
_ENUM = "MODEL_GEMINI_4_NEON_XHIGH"
_CLOUD = "https://daily-cloudcode-pa.googleapis.com"
_DYNAMIC = "https://fake-origin.googleapis.com"
_TOKEN = "https://oauth2.googleapis.com/token"
_IDENTITY = "https://www.googleapis.com/oauth2/v2/userinfo?alt=json"
_LOAD = _CLOUD + "/v1internal:loadCodeAssist"
_AICODE = "https://aicode.googleapis.com/v1alpha:"
_SETUP = {"cloudaicompanionProject": _PROJECT, "paidTier": {"id": "fake-tier"}, "region": "fake-region"}
_LOAD_BODY = {"metadata": {"ideType": "ANTIGRAVITY"}, "mode": "FULL_ELIGIBILITY_CHECK"}
_ID = {"id": "12345", "email": "synthetic@example.invalid", "verified_email": True}
_TOKEN_SET = {"access_token": _ACCESS, "refresh_token": _REFRESH, "expires_in": 3600, "scope": _SCOPE}
_PKCE = ("v" * 43, "c" * 43, "fake-state")


class FakeServer:
    """An in-process local ASGI server: no socket or DNS path to the logical host."""

    def __init__(self):
        self.expected = deque()
        self.transport = httpx.ASGITransport(app=self._serve)

    def reply(self, url, result, *, form=None, payload=None, bearer=None, project=None,
              status=200, content_type="application/json", gate=None):
        self.expected.append((url, result, form, payload, bearer, project, status, content_type, gate))

    async def _serve(self, scope, receive, send):
        url, result, form, payload, bearer, project, status, content_type, gate = self.expected.popleft()
        headers = dict(scope["headers"])
        query = scope["query_string"].decode()
        actual = f"{scope['scheme']}://{headers[b'host'].decode()}{scope['path']}"
        assert actual + ("?" + query if query else "") == url
        assert scope["method"] == ("GET" if form is None and payload is None else "POST")
        assert headers[b"user-agent"] == b"zeta-google-g0/1"
        assert b"x-goog-api-client" not in headers
        expected_bearer = f"Bearer {bearer}".encode() if bearer else None
        if headers.get(b"authorization") != expected_bearer:
            raise AssertionError("fake bearer mismatch")
        assert headers.get(b"x-goog-user-project") == (project.encode() if project else None)
        body = bytearray()
        while True:
            message = await receive()
            body.extend(message.get("body", b""))
            if not message.get("more_body"):
                break
        if form is not None:
            assert headers[b"content-type"] == b"application/x-www-form-urlencoded"
            expected = {key: [value] for key, value in {
                "client_id": _CONFIG.client_id, "client_secret": _CONFIG.client_secret, **form,
            }.items()}
            if parse_qs(body.decode(), keep_blank_values=True) != expected:
                raise AssertionError("fake OAuth form mismatch")
        elif payload is not None:
            assert headers[b"content-type"] == b"application/json"
            assert json.loads(body) == payload
        else:
            assert not body and b"content-type" not in headers
        if gate is not None:
            started, release = gate
            started.set()
            await await_or_fail(release.wait(), what="release fake upstream")
        if isinstance(result, Exception):
            raise result
        data = result if isinstance(result, bytes) else json.dumps(result).encode()
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", content_type.encode()), (b"location", b"https://header-canary.invalid/"),
            (b"x-goog-user-project", b"attacker-project"), (b"set-cookie", b"fake-cookie-canary"),
        ]})
        await send({"type": "http.response.body", "body": data})

    def login(self, *, identity=_ID, initial=_SETUP, final=_SETUP, gate=None):
        self.reply(_TOKEN, _TOKEN_SET, form={
            "code": "fake-code", "grant_type": "authorization_code", "redirect_uri": GOOGLE_REDIRECT_URI,
            "code_verifier": _PKCE[0],
        })
        self.reply(_IDENTITY, identity, bearer=_ACCESS)
        if initial is not None:
            self.reply(_LOAD, initial, bearer=_ACCESS, payload=_LOAD_BODY)
        if final is not None:
            self.final_load(final, gate=gate)

    def final_load(self, final, *, gate=None):
        self.reply(_LOAD, final, bearer=_ACCESS, payload={**_LOAD_BODY, "cloudaicompanionProject": _PROJECT}, gate=gate)

    def refresh(self, result, *, status=200, refresh=_REFRESH, gate=None):
        self.reply(_TOKEN, result, form={"grant_type": "refresh_token", "refresh_token": refresh}, status=status, gate=gate)

    def downscope(self, *, refresh=_REFRESH, ttl=3600, gate=None):
        self.reply(_TOKEN, {"access_token": _DOWN, "expires_in": ttl, "scope": _SCOPE}, form={
            "grant_type": "refresh_token", "refresh_token": refresh, "scope": _SCOPE,
        }, gate=gate)

    def catalog(self, *, enum=_ENUM, with_quota=True, quota_gate=None):
        other = "unregistered-model"
        ids = {_NEON: _ENUM, other: "MODEL_OTHER"}
        self.reply(_CLOUD + "/v1internal:fetchAvailableModels", {"models": {
            model: {"model": code} for model, code in ids.items()
        }}, bearer=_ACCESS, payload={"project": _PROJECT})
        self.reply(_AICODE + "fetchConfig", {
            "agySurfaceConfig": {"agentExperiences": {"defaultExperience": "neon", "experienceNames": ["other"]}},
            "availableExperiences": [
                {"name": name, "model": {"modelId": model}, "surfaceConfig": {"clientModelEnumName": code}}
                for name, model, code in [("neon", _NEON, enum), ("other", other, "MODEL_OTHER")]
            ],
        }, bearer=_DOWN, project=_PROJECT)
        self.reply(_AICODE + "fetchLicenses", {"licenses": [{"userTier": "fake-tier"}]}, bearer=_DOWN, project=_PROJECT)
        self.reply(_AICODE + "fetchQuotaStatus", {"quotaSummary": {}} if with_quota else {"quotaSummary": {"quotaReset": True}},
                   bearer=_DOWN, project=_PROJECT, gate=quota_gate)


@pytest.fixture
async def fake_owner(tmp_path):
    await asyncio.to_thread(
        advance, tmp_path, expected_epoch=0, target_epoch=FEATURE_EPOCHS[StorageFeature.GOOGLE_ACCOUNT]
    )
    server = FakeServer()
    wire = GoogleWire(_CONFIG, server.transport)
    driver = GoogleCredentialDriver(wire)
    roots = AccountHomes()
    home = await asyncio.to_thread(roots.open, tmp_path, _google_driver=driver)
    credentials = home.credentials("google", _ACCOUNT)
    try:
        yield server, wire, driver, credentials
    finally:
        await roots.close()
        await server.transport.aclose()


async def _fake_login(wire):
    return await wire.login(None, "fake-code", _PKCE[2], _PKCE[0], GOOGLE_REDIRECT_URI)


async def _save_login(server, wire, credentials):
    server.login()
    await asyncio.to_thread(credentials.save, await _fake_login(wire))


@pytest.mark.asyncio
@pytest.mark.parametrize("onboard", ["none", "poll", "fallback", "wrong-project", "cancel"])
async def test_google_callback_publishes_only_after_final_bound_load(fake_owner, onboard):
    server, _, driver, credentials = fake_owner
    final_started, release, ready = asyncio.Event(), asyncio.Event(), asyncio.Event()
    final = _SETUP if onboard != "wrong-project" else {**_SETUP, "cloudaicompanionProject": "another-project"}
    if onboard in {"poll", "fallback"}:
        server.login(initial={"allowedTiers": [{"id": "fake-tier", "isDefault": True}], "endpointUrl": _DYNAMIC}, final=None)
        request = {"bearer": _ACCESS, "payload": {"tierId": "fake-tier", "metadata": {"ideType": "ANTIGRAVITY"}}}
        origin = _DYNAMIC
        if onboard == "fallback":
            server.reply(origin + "/v1internal:onboardUser", {"error": {"code": 5, "status": "NOT_FOUND"}}, status=404, **request)
            origin = _CLOUD
        operation = "/v1internal/operations/synthetic-job"
        server.reply(origin + "/v1internal:onboardUser", {"name": operation}, **request)
        server.reply(origin + operation, {"done": True, "response": {"cloudaicompanionProject": _PROJECT}}, bearer=_ACCESS)
        server.final_load(final, gate=(final_started, release))
    else:
        server.login(final=final, gate=(final_started, release))

    def announce(url):
        parsed = urlsplit(url)
        params = parse_qs(parsed.query)
        if params.pop("client_id", None) != [_CONFIG.client_id]:
            raise AssertionError("fake client ID mismatch")
        assert (parsed.scheme, parsed.hostname, parsed.path) == ("https", "accounts.google.com", "/o/oauth2/v2/auth")
        assert params.pop("code_challenge_method") == ["S256"]
        if params.pop("state") != [_PKCE[2]] or params.pop("code_challenge") != [_PKCE[1]]:
            raise AssertionError("fake PKCE mismatch")
        assert params["redirect_uri"] == [GOOGLE_REDIRECT_URI]
        assert _SCOPE in params["scope"][0].split()
        assert "client_secret" not in params
        ready.set()

    task = asyncio.create_task(run_login(
        driver.login_provider(credentials), lambda: _PKCE,
        on_authorization_url=announce, publication_timeout_seconds=10,
    ))
    try:
        await await_or_fail(ready.wait(), what="start synthetic callback")
        response = await _send(b"GET /oauth-callback?state=fake-state&code=fake-code HTTP/1.1\r\nHost: localhost:51121\r\n\r\n")
        assert response.startswith(b"HTTP/1.1 200")
        await await_or_fail(final_started.wait(), what="make final load")
        assert not credentials.path.exists()
        if onboard == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what="cancel in final setup load")
        else:
            release.set()
            if onboard == "wrong-project":
                with pytest.raises(GoogleWireError, match="load_code_assist.*protocol"):
                    await await_or_fail(task, what="reject changed project")
            else:
                await await_or_fail(task, what="publish completed synthetic login")
        assert not server.expected
        if onboard in {"wrong-project", "cancel"}:
            assert not credentials.path.exists()
        else:
            tokens = await await_or_fail(asyncio.to_thread(credentials.read), what="read published login")
            assert tokens.provider_state.project_id == _PROJECT
            assert tokens.provider_state.account_binding == hashlib.sha256(b"antigravity-google-subject:12345").hexdigest()
            assert tokens.provider_state.region == "fake-region"
            assert tokens.email == "synthetic@example.invalid"
    finally:
        release.set()
        task.cancel()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="drain synthetic callback")


@pytest.mark.asyncio
@pytest.mark.parametrize("enum,quota,expected", [(_ENUM, True, {_NEON}), ("MODEL_WRONG", True, set()), (_ENUM, False, None)])
async def test_catalog_intersection_requires_enum_and_all_probes(fake_owner, enum, quota, expected):
    server, wire, driver, credentials = fake_owner
    await _save_login(server, wire, credentials)
    server.downscope()
    server.catalog(enum=enum, with_quota=quota)
    if expected is None:
        with pytest.raises(GoogleWireError, match="fetch_quota_status.*protocol"):
            await driver.catalog(credentials)
    else:
        assert await driver.catalog(credentials) == expected
    assert not server.expected
    payload = credentials.path.read_bytes()
    assert _DOWN.encode() not in payload and _NEON.encode() not in payload


@pytest.mark.asyncio
async def test_downscope_singleflight_cancellation_and_rotation_fence(fake_owner):
    server, wire, driver, credentials = fake_owner
    await _save_login(server, wire, credentials)
    started, release = asyncio.Event(), asyncio.Event()
    server.downscope(gate=(started, release))
    first = asyncio.create_task(driver.downscope(credentials))
    second = asyncio.create_task(driver.downscope(credentials))
    try:
        await await_or_fail(started.wait(), what="start one shared downscope")
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(first, what="cancel only one downscope waiter")
        server.refresh({"access_token": "synthetic-rotated-access", "expires_in": 3600, "refresh_token": _ROTATED})
        server.downscope(refresh=_ROTATED)
        async with httpx.AsyncClient(transport=server.transport, trust_env=False) as client:
            await credentials.refresh_existing_token(client)
        release.set()
        if await await_or_fail(second, what="retry downscope after generation changes") != _DOWN:
            raise AssertionError("fake downscope result mismatch")
        if await driver.downscope(credentials) != _DOWN:
            raise AssertionError("fake cache result mismatch")
        current = await await_or_fail(asyncio.to_thread(credentials.read), what="read rotated credentials")
        if current.refresh_token != _ROTATED:
            raise AssertionError("fake rotation was not durable")
        assert current.provider_state.project_id == _PROJECT
        assert not server.expected
        await asyncio.to_thread(credentials.store.logout, _ACCOUNT, sessions_root=credentials.store.home / "sessions")
        with pytest.raises(GoogleWireError, match="downscope.*login_required"):
            await driver.downscope(credentials)
    finally:
        release.set()
        for waiter in (first, second):
            waiter.cancel()
        await await_or_fail(asyncio.gather(first, second, return_exceptions=True), what="drain downscope waiters")


@pytest.mark.asyncio
async def test_downscope_expiry_lru_and_restart(fake_owner):
    server, wire, driver, credentials = fake_owner
    await _save_login(server, wire, credentials)
    server.downscope(ttl=300)
    with pytest.raises(GoogleWireError, match="downscope.*transient"):
        await driver.downscope(credentials)
    tokens = await await_or_fail(asyncio.to_thread(credentials.read), what="read fake account credentials")
    server.downscope()
    await driver.downscope(credentials)
    runtime = AccountHomes()
    fresh = GoogleCredentialDriver(wire)
    accounts = await asyncio.to_thread(runtime.open, credentials.store.home, _google_driver=fresh)
    try:
        server.downscope()
        await fresh.downscope(accounts.credentials("google", _ACCOUNT))
        for i in range(16):
            other = accounts.credentials("google", AccountId("google", f"fake-{i}"))
            await asyncio.to_thread(other.save, replace(tokens, expires_at=tokens.expires_at + i))
            server.downscope()
            await fresh.downscope(other)
        server.downscope()
        await fresh.downscope(accounts.credentials("google", _ACCOUNT))
        assert not server.expected
    finally:
        await runtime.close()
    with pytest.raises(GoogleWireError, match="downscope.*canceled"):
        await fresh.downscope(accounts.credentials("google", _ACCOUNT))


@pytest.mark.asyncio
@pytest.mark.parametrize("result,status,media,kind", [
    (b'{"access_token":"x","access_token":"y","expires_in":10}', 200, "application/json", "protocol"),
    (b'{"access_token":"\\ud800","expires_in":10}', 200, "application/json", "protocol"),
    (b'{"access_token":"x","expires_in":NaN}', 200, "application/json", "protocol"),
    (b'{"access_token":"x","expires_in":true}', 200, "application/json", "protocol"),
    (b'{"access_token":"x","expires_in":10}x', 200, "application/json", "protocol"),
    (b'x' * (2**20 + 1), 200, "application/json", "protocol"),
    (b'x' * (2**16 + 1), 400, "application/json", "protocol"),
    ({"error": "invalid_grant"}, 200, "application/json", "protocol"),
    ({"error": "invalid_grant", "error_description": "synthetic-content-canary"}, 400, "application/json", "login_required"),
    ({"error": "server_error"}, 503, "application/json", "transient"),
    ({"error": "other"}, 400, "application/json", "terminal"),
    ({}, 302, "application/json", "protocol"),
    ({}, 200, "text/plain", "protocol"),
    (httpx.ReadTimeout("synthetic-content-canary"), 200, "application/json", "transient"),
])
async def test_wire_errors_are_closed_and_drop_secrets(fake_owner, caplog, result, status, media, kind):
    server, wire, _, _ = fake_owner
    server.reply(_TOKEN, result, form={"grant_type": "refresh_token", "refresh_token": _REFRESH}, status=status, content_type=media)
    with pytest.raises(GoogleWireError) as failure:
        await wire.refresh(_REFRESH)
    error = failure.value
    assert (error.operation, error.kind) == ("token_refresh", kind)
    assert error.__context__ is None and error.__cause__ is None
    observed = str(error) + repr(error) + caplog.text
    if any(value in observed for value in (
        _REFRESH, _CONFIG.client_id, _CONFIG.client_secret, "synthetic-content-canary",
        "fake-cookie-canary", "header-canary.invalid", "attacker-project",
    )):
        raise AssertionError("fake canary surfaced in diagnostics")
    assert not server.expected


@pytest.mark.asyncio
async def test_google_rejects_new_subject_and_requires_login_without_erasing_rotation(fake_owner):
    from zeta.accounts.usage import read_usage

    server, wire, _, credentials = fake_owner
    await _save_login(server, wire, credentials)
    server.login(identity={**_ID, "id": "5566"})
    other = await _fake_login(wire)
    with pytest.raises(GoogleWireError, match="identity.*login_required"):
        await asyncio.to_thread(credentials.save, other)
    saved = await await_or_fail(asyncio.to_thread(credentials.read), what="read original binding after rejection")
    assert saved.provider_state.account_binding != other.provider_state.account_binding

    server.refresh({"error": "invalid_grant"}, status=400)
    async with httpx.AsyncClient(transport=server.transport, trust_env=False) as client:
        payload = credentials.path.read_bytes()
        with pytest.raises(GoogleWireError, match="token_refresh.*login_required"):
            await credentials.refresh_existing_token(client)
        if payload != credentials.path.read_bytes():
            raise AssertionError("fake credentials changed after invalid grant")
        assert read_usage(credentials.store, credentials.account).error == "authentication failed; log in again"
        server.refresh({"access_token": _ACCESS, "expires_in": 3600})
        await credentials.refresh_existing_token(client)
    current = await await_or_fail(asyncio.to_thread(credentials.read), what="read original refresh token after omission")
    if current.refresh_token != _REFRESH:
        raise AssertionError("fake refresh token was not preserved")
    assert read_usage(credentials.store, credentials.account).error is None


@pytest.mark.asyncio
async def test_catalog_retains_prior_good_result_but_never_publishes_across_refresh(fake_owner):
    server, wire, driver, credentials = fake_owner
    await _save_login(server, wire, credentials)
    server.downscope()
    server.catalog()
    assert await driver.catalog(credentials) == {_NEON}
    server.catalog(with_quota=False)
    with pytest.raises(GoogleWireError, match="fetch_quota_status.*protocol"):
        await driver.catalog(credentials)
    assert await driver.cached_models(credentials) == {_NEON}
    started, release = asyncio.Event(), asyncio.Event()
    server.catalog(enum="MODEL_WRONG", quota_gate=(started, release))
    task = asyncio.create_task(driver.catalog(credentials))
    try:
        await await_or_fail(started.wait(), what="hold fake quota response before catalog publish")
        server.refresh({"access_token": _ACCESS, "expires_in": 3600, "refresh_token": _ROTATED})
        async with httpx.AsyncClient(transport=server.transport, trust_env=False) as client:
            await credentials.refresh_existing_token(client)
        release.set()
        with pytest.raises(GoogleWireError, match="fetch_quota_status.*transient"):
            await await_or_fail(task, what="reject catalog for old generation")
        assert await driver.cached_models(credentials) is None
    finally:
        release.set()
        task.cancel()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="drain fake catalog")


@pytest.mark.asyncio
@pytest.mark.parametrize("body,operation,kind", [
    ({"allowedTiers": [{"id": "x", "isDefault": True}, {"id": "y", "isDefault": True}]}, "load_code_assist", "protocol"),
    ({"paidTier": {"id": "x"}, "currentTier": {"id": "y"}}, "load_code_assist", "protocol"),
    ({**_SETUP, "projectValidationError": {"reasonCode": "location-unknown"}}, "load_code_assist", "denied"),
    ({**_SETUP, "endpointUrl": "https://googleapis.com@localhost"}, "load_code_assist", "protocol"),
    ({**_SETUP, "ineligibleTiers": [{"tierId": "fake-tier", "reasonCode": "tier-blocked"}]}, "load_code_assist", "denied"),
    ({**_SETUP, "authMode": "enterprise"}, "load_code_assist", "protocol"),
    ({"error": {"code": 16, "status": "UNAUTHENTICATED", "message": "fake-response-content"}}, "load_code_assist", "login_required"),
])
async def test_setup_rejects_untrusted_eligibility_and_endpoints(fake_owner, body, operation, kind):
    server, wire, _, credentials = fake_owner
    server.login(initial=body, final=None)
    with pytest.raises(GoogleWireError, match=f"{operation}.*{kind}"):
        await _fake_login(wire)
    assert not credentials.path.exists()
    assert not server.expected


@pytest.mark.asyncio
async def test_google_production_credentials_refuse_before_http_or_read(fake_owner, monkeypatch):
    from zeta.accounts.home import AccountHome
    from zeta.accounts.usage import AccountUsage
    from zeta.providers.factory import credential_store
    from zeta.providers.google_unavailable import GoogleIntegrationUnavailable

    server, wire, _, credentials = fake_owner
    await _save_login(server, wire, credentials)
    store = type(credentials.store)(credentials.store.home)

    def forbidden(*args, **kwargs):
        raise AssertionError("unavailable credentials reached a read or HTTP client")

    monkeypatch.setattr(httpx, "AsyncClient", forbidden)
    monkeypatch.setattr(store, "resolve_account", forbidden)
    with pytest.raises(GoogleIntegrationUnavailable) as error:
        await asyncio.to_thread(AccountHome(store).credentials, "google", None)
    assert str(error.value) == "Google Antigravity integration is unavailable until separately provisioned and authorized."
    with pytest.raises(GoogleIntegrationUnavailable):
        credential_store("google", home=store.home, account=_ACCOUNT)
    assert await AccountUsage(store).refresh_stale() == {}
    assert not (credentials.path.parent / "usage.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("status,code,name", [
    (200, 5, "UNAUTHENTICATED"),  # Must not require login.
    (200, 404, "UNAVAILABLE"),  # Must not be retryable.
    (503, 16, "UNAUTHENTICATED"),  # Transport and envelope must agree.
])
async def test_google_load_rejects_contradictory_rpc_errors(fake_owner, status, code, name):
    server, wire, _, credentials = fake_owner
    server.login(initial=None, final=None)
    server.reply(_LOAD, {"error": {"code": code, "status": name}}, status=status,
                 bearer=_ACCESS, payload=_LOAD_BODY)
    with pytest.raises(GoogleWireError) as failure:
        await _fake_login(wire)
    assert failure.value.kind == "protocol"
    assert not credentials.path.exists()


@pytest.mark.asyncio
async def test_google_onboarding_never_falls_back_on_contradictory_rpc_error(fake_owner):
    server, wire, _, credentials = fake_owner
    server.login(initial={"currentTier": {"id": "fake-tier"}, "endpointUrl": _DYNAMIC}, final=None)
    payload = {"tierId": "fake-tier", "metadata": {"ideType": "ANTIGRAVITY"}}
    server.reply(_DYNAMIC + "/v1internal:onboardUser", {"error": {"code": 14, "status": "NOT_FOUND"}},
                 status=404, bearer=_ACCESS, payload=payload)
    server.reply(_CLOUD + "/v1internal:onboardUser", {"done": True, "response": {"cloudaicompanionProject": _PROJECT}},
                 bearer=_ACCESS, payload=payload)
    server.final_load(_SETUP)
    with pytest.raises(GoogleWireError) as failure:
        await _fake_login(wire)
    assert failure.value.kind == "protocol"
    assert len(server.expected) == 2
    assert not credentials.path.exists()
