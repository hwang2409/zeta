from __future__ import annotations

import asyncio
import json
import socket
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from tests.support.owned import await_or_fail
from zeta.accounts import AccountError, AccountId, AccountStore
from zeta.accounts import store as store_module
from zeta.accounts.home import AccountHomes
from zeta.accounts.store import AccountCredentials
from zeta.core import login_flow
from zeta.core.login_flow import (
    LoginError,
    LoginPortInUseError,
    LoginProvider,
    run_login,
)
from zeta.oauth import GoogleAccountState, OAuthTokens
from zeta.storage_format import StorageFormatError, advance, verify

_ACCOUNT = AccountId("google", "fake")
_STATE = GoogleAccountState(
    "fake-project", "fake-tier", "https://fake.googleapis.com", "a" * 64, "fake-region"
)
_TOKENS = OAuthTokens("fake-access", "fake-refresh", 0, "fake@example.invalid", provider_state=_STATE)
_HOST = "127.0.0.1"
_PORT = 51121
_REDIRECT = "http://localhost:51121/oauth-callback"
_PKCE = ("fake-verifier", "fake-challenge", "fake-state")


class _Driver:
    auth_error_type = http_error_type = RuntimeError
    provider_label = "Google"

    def bootstrap(self) -> None:
        raise AssertionError("Google must never bootstrap ambient credentials")

    def login_required_error(self, message: str) -> RuntimeError:
        return RuntimeError(message)

    async def refresh(self, token: str, client: httpx.AsyncClient) -> OAuthTokens:
        response = await client.post("https://refresh.example.invalid", json={"refresh": token})
        assert response.status_code == 200
        return OAuthTokens("rotated-access", "rotated-refresh", time.time() + 600)


def _credentials(home: Path) -> AccountCredentials:
    return AccountCredentials(AccountStore(home), _ACCOUNT, _Driver())


@pytest.mark.parametrize("old_epoch", [13, 14, 17])
def test_google_state_refuses_old_home_without_partial_account(tmp_path: Path, old_epoch: int) -> None:
    advance(tmp_path, expected_epoch=0, target_epoch=old_epoch)
    credentials = _credentials(tmp_path)
    with pytest.raises(AccountError, match=f"--expected-epoch {old_epoch} --target-epoch 18"):
        credentials.save(_TOKENS)
    assert not credentials.path.exists()
    assert credentials.store.list() == []


def test_google_state_saves_after_explicit_home_advance(tmp_path: Path) -> None:
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    advance(tmp_path, expected_epoch=17, target_epoch=18)
    assert verify(tmp_path).writer_epoch == 18
    with pytest.raises(StorageFormatError, match="newer"):
        verify(tmp_path, capability=17)
    credentials = _credentials(tmp_path)
    credentials.save(_TOKENS)
    assert _credentials(tmp_path).read() == _TOKENS
    assert list(credentials.path.parent.iterdir()) == [credentials.path]
    assert _credentials(tmp_path).store.logout(_ACCOUNT, sessions_root=tmp_path / "sessions")
    assert _credentials(tmp_path).read() is None
    assert not credentials.path.exists()


@pytest.mark.parametrize("patch", [
    {"token": "must-not-appear"}, {"version": True}, {"version": 2}, {"region": None},
    {"project_id": "x" * 129}, {"access_mode": "other"}, {"account_binding": ""},
    {"account_binding": "a" * 63}, {"account_binding": "A" * 64},
    {"account_binding": "a" * 63 + "."},
    {"auth_mode": "personal"}, {"auth_mode": "enterprise"}, {"auth_mode": "paygo"},
    {"api_endpoint": "http://fake.googleapis.com"}, {"api_endpoint": "https://example.invalid"},
    {"api_endpoint": "https://fake.googleapis.com.evil.invalid"},
    {"api_endpoint": "https://fake.googleapis.com@evil.invalid"},
    {"api_endpoint": "https://fake.googleapis.com:443"},
    {"api_endpoint": "https://fake.googleapis.com/path"},
    {"api_endpoint": "https://fake.googleapis.com?q=data"},
])
def test_google_persisted_state_is_closed(tmp_path: Path, patch: dict) -> None:
    credentials = _credentials(tmp_path)
    credentials.save(_TOKENS)
    record = _TOKENS.to_dict()
    record["provider_state"].update(patch)
    credentials.path.write_text(json.dumps(record))
    with pytest.raises(AccountError, match="^OAuth credentials are invalid; login required$"):
        credentials.read()


def test_google_duplicate_provider_state_key_is_rejected(tmp_path: Path) -> None:
    credentials = _credentials(tmp_path)
    credentials.save(_TOKENS)
    record = _TOKENS.to_dict()
    serialized = json.dumps(record).replace('"provider_state": {', '"provider_state": {"version": 2,')
    assert serialized.count('"version"') == 3
    credentials.path.write_text(serialized)
    with pytest.raises(AccountError, match="OAuth credentials are invalid"):
        credentials.read()


@pytest.mark.asyncio
async def test_google_refresh_keeps_state_after_rotation_and_restart(tmp_path: Path) -> None:
    credentials = _credentials(tmp_path)
    await asyncio.to_thread(credentials.save, _TOKENS)

    def rotate(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"refresh": "fake-refresh"}
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(rotate)) as client:
        assert await credentials.access_existing_token(client) == "rotated-access"
    stored = await await_or_fail(asyncio.to_thread(_credentials(tmp_path).read), what="read restarted credentials")
    assert stored is not None
    assert stored.refresh_token == "rotated-refresh"
    assert stored.provider_state == _STATE
    assert stored.email == _TOKENS.email


@pytest.mark.asyncio
async def test_google_forced_refresh_uses_guarded_generation_not_original_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    homes = AccountHomes()
    newer = replace(
        _TOKENS, access_token="new-access", refresh_token="new-refresh",
        expires_at=time.time() + 600, provider_state=replace(_STATE, project_id="new-project"),
    )
    try:
        root = await asyncio.to_thread(homes.open, tmp_path)
        credentials = AccountCredentials(root.store, _ACCOUNT, _Driver())
        await asyncio.to_thread(credentials.save, _TOKENS)
        snapshot = credentials._token_snapshot

        def replace_before_guard() -> OAuthTokens | None:
            observed = snapshot()
            _credentials(tmp_path).save(newer)
            return observed

        # test-contract: seam replace the generation immediately after the optimistic read.
        monkeypatch.setattr(credentials, "_token_snapshot", replace_before_guard)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: pytest.fail("refresh sent for stale generation")),
        ) as client:
            assert await credentials.refresh_existing_token(client) == "new-access"
        assert await await_or_fail(asyncio.to_thread(credentials.read), what="read fake credentials") == newer
    finally:
        await homes.close()


@pytest.mark.asyncio
async def test_google_refresh_publish_failure_keeps_existing_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    credentials = _credentials(tmp_path)
    await asyncio.to_thread(credentials.save, _TOKENS)
    stored = credentials.path.read_bytes()

    def fail_before_replace(fd: int, name: str, data: bytes) -> None:
        assert name == "oauth.json"
        raise OSError("fake publish failure")

    # test-contract: seam inject an atomic credential-publication failure, before rename.
    monkeypatch.setattr(store_module, "atomic_publish", fail_before_replace)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200)),
    ) as client:
        with pytest.raises(OSError, match="fake publish failure"):
            await credentials.access_existing_token(client)
    assert credentials.path.read_bytes() == stored
    assert await await_or_fail(asyncio.to_thread(credentials.read), what="read fake credentials") == _TOKENS


def test_google_replacement_changes_state_without_inheriting_old_display_metadata(tmp_path: Path) -> None:
    credentials = _credentials(tmp_path)
    credentials.save(_TOKENS)
    new_tokens = replace(
        _TOKENS, email=None, provider_state=replace(_STATE, region=None),
    )
    credentials.save(new_tokens)
    assert credentials.read() == new_tokens


def _request(query: str = "state=fake-state&code=fake-code", *, host: str = "localhost:51121", extra: str = "") -> bytes:
    return f"GET /oauth-callback?{query} HTTP/1.1\r\nHost: {host}\r\n{extra}\r\n".encode()


async def _send(request: bytes) -> bytes:
    async with asyncio.timeout(3):
        reader, writer = await asyncio.open_connection(_HOST, _PORT)
        try:
            writer.write(request)
            await writer.drain()
            return await reader.read()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass


@pytest.fixture
async def fake_login(tmp_path: Path):
    credentials = _credentials(tmp_path)
    ready = asyncio.Event()
    exchanged = asyncio.Event()
    release = asyncio.Event()

    def build(state: str, challenge: str, redirect: str) -> str:
        assert (state, challenge, redirect) == (_PKCE[2], _PKCE[1], _REDIRECT)
        return "https://authorization.example.invalid"

    async def exchange(client, code: str, state: str, verifier: str, redirect: str) -> OAuthTokens:
        assert (code, state, verifier, redirect) == ("fake-code", _PKCE[2], _PKCE[0], _REDIRECT)
        with pytest.raises(ConnectionRefusedError):
            await asyncio.open_connection(_HOST, _PORT)
        exchanged.set()
        await await_or_fail(release.wait(), what="release fake token exchange")
        return _TOKENS

    provider = LoginProvider(
        name="google", callback_port=_PORT, callback_path="/oauth-callback",
        build_authorization_url=build, exchange_authorization_code=exchange,
        credential_store=credentials, token_handle=lambda _: None, fixed_callback_host="localhost",
    )

    def announce(url: str) -> None:
        assert url == "https://authorization.example.invalid"
        ready.set()

    task = asyncio.create_task(run_login(provider, lambda: _PKCE, on_authorization_url=announce))
    try:
        await await_or_fail(ready.wait(), what="fixed listener starts")
        yield provider, credentials, task, exchanged, release
    finally:
        task.cancel()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="close fake callback")


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    _request(host="127.0.0.1:51121"), _request(host="LOCALHOST:51121"),
    _request(extra="Origin: null\r\n"), _request(extra="Host: localhost:51121\r\n"),
    _request("state=fake-state&state=fake-state&code=fake-code"),
    _request("state=fake-state&code=fake-code&%63ode=duplicate"),
    _request("state=fake-state&code=fake-code&error=fake-error"),
    _request("state=fake-state&code=fake-code&access_token=EXTRA_SECRET"),
    _request("state=fake-state&code="), _request("state=wrong&code=fake-code"),
    _request("state=fake-state&code=fake-code#fragment"), _request("state=fake-state&code=%ZZ"),
    _request().replace(b"GET ", b"POST "),
    _request().replace(b"/oauth-callback?", b"/wrong?"),
    _request("state=fake-state&code=" + "x" * 4096),
    _request(extra="X-Padding: " + "x" * 16384 + "\r\n"),
])
async def test_fixed_callback_rejects_untrusted_input_then_closes_before_exchange(fake_login, invalid: bytes) -> None:
    _, credentials, task, exchanged, release = fake_login
    try:
        rejected = await _send(invalid)
    except ConnectionResetError:  # overlong wire input may still be unread when the peer is closed
        rejected = b""
    assert not rejected.startswith(b"HTTP/1.1 200")
    assert not exchanged.is_set()
    assert (await _send(_request())).startswith(b"HTTP/1.1 200")
    await await_or_fail(exchanged.wait(), what="fake callback reaches exchange")
    assert not credentials.path.exists()
    release.set()
    assert await await_or_fail(task, what="fake login settles") is None
    assert await await_or_fail(asyncio.to_thread(credentials.read), what="read fake credentials") == _TOKENS


@pytest.mark.asyncio
async def test_fixed_callback_stops_after_eight_malformed_and_collision_is_typed(fake_login) -> None:
    provider, credentials, task, exchanged, _ = fake_login
    with pytest.raises(LoginPortInUseError) as collision:
        await run_login(provider, lambda: _PKCE, on_authorization_url=lambda _: pytest.fail("rewrote the callback"))
    assert collision.value.port == _PORT
    for _ in range(8):
        assert (await _send(_request("state=wrong&code=fake-code"))).startswith(b"HTTP/1.1 400")
    with pytest.raises(LoginError, match="too many invalid"):
        await await_or_fail(task, what="fake login settles")
    assert not exchanged.is_set()
    assert not credentials.path.exists()


@pytest.mark.asyncio
async def test_fixed_callback_times_out_slow_headers_before_next_connection(fake_login, monkeypatch) -> None:
    _, credentials, task, exchanged, release = fake_login
    # test-contract: seam shorten the fixed header deadline without a real five-second wait.
    monkeypatch.setattr(login_flow, "_HEADER_DEADLINE", 0.1)
    reader, writer = await asyncio.open_connection(_HOST, _PORT)
    try:
        writer.write(b"GET /oauth-callback")
        await writer.drain()
        assert await await_or_fail(reader.read(), what="slow callback connection closes") == b""
    finally:
        writer.close()
        await writer.wait_closed()
    assert (await _send(_request())).startswith(b"HTTP/1.1 200")
    await await_or_fail(exchanged.wait(), what="fake callback reaches exchange")
    release.set()
    assert await await_or_fail(task, what="fake login settles") is None
    assert credentials.path.is_file()


@pytest.mark.asyncio
async def test_fixed_callback_cancellation_during_exchange_publishes_nothing(fake_login) -> None:
    _, credentials, task, exchanged, _ = fake_login
    assert (await _send(_request())).startswith(b"HTTP/1.1 200")
    await await_or_fail(exchanged.wait(), what="fake callback reaches exchange")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="fake login settles")
    assert not credentials.path.exists()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((_HOST, _PORT))
