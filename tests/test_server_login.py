"""Native login RPCs exercise the real listener without contacting OAuth servers."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

from tests.support.login import (
    block_loop_until_publication_decision_expires,
    isolated_logins,
)
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import readline_ready
from tests.support.serve_close import close_serve
from tests.support.server_client import open_serve_tcp
from tests.support.storage_homes import initialize_storage_home
from tests.test_server import _connect, _request
from tests.test_server_observers import _observer
from zeta.accounts import AccountStore, remote_login
from zeta.core import login_flow
from zeta.core.login_flow import LoginPortInUseError, SubmitOutcome
from zeta.oauth import OAuthTokens
from zeta.providers import anthropic
from zeta.providers import login as providers
from zeta.providers.factory import credential_store
from zeta.server import ZetaServer
from zeta.server import login as server_login
from zeta.server.protocol import MethodDescriptor

LOGIN_REQUESTS = tuple(
    item.wire for item in MethodDescriptor if item.name.startswith("LOGIN_")
)


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "zeta"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("ZETA_ALLOW_API_KEY", raising=False)
    monkeypatch.setattr(anthropic, "_keychain_claude_tokens", lambda: None)
    real_build_login_provider = remote_login.build_login_provider
    monkeypatch.setattr(
        remote_login,
        "build_login_provider",
        lambda provider, home, account="default": replace(
            real_build_login_provider(provider, home, account), callback_port=0
        ),
    )
    # A missed stub must fail locally, before any HTTP request leaves the test.
    async def forbidden(*args, **kwargs):
        raise AssertionError("real OAuth exchange attempted")
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", forbidden)
    monkeypatch.setattr(providers, "exchange_codex_authorization_code", forbidden)


async def rpc(reader, writer, method, **params):
    return (await _request(reader, writer, method, method, params))[-1]


async def callback(url, params):
    parsed = urlsplit(url)
    reader, writer = await asyncio.open_connection("127.0.0.1", parsed.port)
    writer.write(f"GET {parsed.path}?{urlencode(params)} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
    await writer.drain()
    status = int((await reader.readline()).split()[1])
    await reader.read()
    writer.close()
    await writer.wait_closed()
    return status


async def connect(tmp_path, provider="claude", version="1.1", *, features=()):
    server = ZetaServer(home=tmp_path / "zeta", port=0, provider=provider)
    reader, writer = await _connect(server)
    hello = await rpc(reader, writer, "hello", protocol_version=version, features=list(features))
    return server, reader, writer, hello["result"]


@pytest.mark.parametrize("server_provider,version", [("claude", "1.0")])
async def test_login_is_hidden_and_rejected_for_legacy_protocol(tmp_path, server_provider, version):
    server, reader, writer, hello = await connect(tmp_path, server_provider, version)
    try:
        assert not set(LOGIN_REQUESTS) & set(hello["capabilities"]["requests"])
        for method in LOGIN_REQUESTS:
            result = await rpc(reader, writer, method, provider="claude")
            assert result["error"]["code"] == -32601
        assert not next(iter(server.connections.clients()), None).logins.attempts
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("negotiated", [False, True])
async def test_login_start_error_contract(tmp_path, negotiated):
    features = ["account_list_idle_v1"] if negotiated else []
    server, reader, writer, _ = await connect(tmp_path, features=features)
    try:
        invalid = (await rpc(reader, writer, "login_start", provider="unsupported"))["error"]
        assert invalid == (
            {"code": -32602, "message": "invalid params", "data": {"code": "invalid_params"}}
            if negotiated else {"code": -32602, "message": "unsupported login provider"}
        )
        with patch.object(AccountStore, "provider_login_lock") as owner:
            for failure, legacy_code in ((TypeError, -32000), (ValueError, -32602)):
                owner.side_effect = failure("owner failure")
                error = (await rpc(reader, writer, "login_start", provider="claude"))["error"]
                assert error == ({"code": -32000, "message": "unexpected server or storage failure"}
                                 if negotiated else {"code": legacy_code, "message": "owner failure"})
    finally:
        await close_serve(server, writer)


async def test_named_login_start_reports_missing_registry_with_orphan(tmp_path):
    home = tmp_path / "zeta"
    initialize_storage_home(home)
    orphan = home / "accounts" / "anthropic" / "work"
    orphan.mkdir(parents=True)
    (orphan / "oauth.json").write_bytes(b"kept")
    feature = "account_list_idle_v1"
    server, reader, writer, hello = await connect(tmp_path, features=[feature])
    try:
        assert feature in hello["capabilities"]["features"]
        assert not (home / "accounts.json").exists()
        reply = await rpc(reader, writer, "login_start", provider="claude", account="work")
        assert reply["error"] == {
            "code": -32005,
            "message": "stored state is not available to read",
            "data": {"code": "state_unavailable"},
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("provider,reference", [("claude", None), ("codex", None), ("codex", "work-label"), ("claude", "anthropic:work")])
async def test_rpc_login_persists_synthetic_exchange_and_reports_presence(tmp_path, monkeypatch, provider, reference):
    from tests.support.credentials import named_account_credentials
    from zeta.accounts import AccountId
    expected = OAuthTokens("access", "refresh", 4_000_000_000)
    captured = {}
    def build(state, challenge, redirect):
        captured.update(state=state, challenge=challenge, redirect=redirect)
        return "https://authorize.invalid/?" + urlencode({"state": state})
    async def exchange(client, code, state, verifier, redirect):
        assert code == "synthetic-code"
        assert state == captured["state"]
        assert verifier and verifier != captured["challenge"]
        assert redirect == captured["redirect"]
        return expected
    suffix = "anthropic" if provider == "claude" else "codex"
    monkeypatch.setattr(providers, f"build_{suffix}_authorization_url", build)
    monkeypatch.setattr(providers, f"exchange_{suffix}_authorization_code", exchange)
    monkeypatch.setattr(providers, "extract_account_id", lambda _: "test-account")
    features = ["account_list_idle_v1"] if reference is not None else []
    server, reader, writer, hello = await connect(tmp_path, features=features)
    try:
        assert set(LOGIN_REQUESTS) <= set(hello["capabilities"]["requests"])
        rows = (await rpc(reader, writer, "login_providers"))["result"]["providers"]
        assert rows[:2] == [{"provider": p, "credentials_present": False} for p in ("claude", "codex")]
        params = {"provider": provider, "account": "missing"}
        if reference is not None:
            default = named_account_credentials(server.home, suffix)
            named = named_account_credentials(server.home, suffix, "work")
            old = OAuthTokens("old", "old-refresh", 4_000_000_000)
            await asyncio.to_thread(default.save, old)
            await asyncio.to_thread(named.save, old)
            await asyncio.to_thread(named.store.rename, named.account, "work-label")
            invalid = await rpc(reader, writer, "login_start", **params)
            assert invalid["error"] == {
                "code": -32602, "message": "invalid params", "data": {"code": "invalid_params"},
            }
            params["account"] = reference
        result = (await rpc(reader, writer, "login_start", **params))["result"]
        assert result["state"] == "pending"
        expected_path = "/callback" if provider == "claude" else "/auth/callback"
        parsed_redirect = urlsplit(captured["redirect"])
        assert parsed_redirect.path == expected_path
        assert parsed_redirect.port is not None and parsed_redirect.port > 0
        assert parse_qs(urlsplit(result["authorization_url"]).query)["state"] == [captured["state"]]
        # a second start for the provider replaces this host's own pending attempt
        first = next(iter(server.connections.clients())).logins.attempts[provider]
        replaced = (await rpc(reader, writer, "login_start", **params))["result"]
        assert replaced["state"] == "pending" and first.task.cancelled()
        assert parse_qs(urlsplit(replaced["authorization_url"]).query)["state"] == [captured["state"]]
        # Both providers may wait at once, with independent cancellation.
        other = "codex" if provider == "claude" else "claude"
        assert (await rpc(reader, writer, "login_start", provider=other))["result"]["state"] == "pending"
        assert (await rpc(reader, writer, "login_cancel", provider=other))["result"]["state"] == "cancelled"
        assert await callback(captured["redirect"], {"code": "synthetic-code", "state": captured["state"]}) == 200
        await await_or_fail(next(iter(server.connections.clients()), None).logins.attempts[provider].task, what="login task")
        assert (await rpc(reader, writer, "login_status", provider=provider))["result"] == {"state": "succeeded"}
        saved = await asyncio.to_thread(
            credential_store, provider, home=server.home,
            account=AccountId(suffix, "work" if reference is not None else "default"),
        )
        assert await asyncio.wait_for(asyncio.to_thread(saved.read), 10) == expected
        if reference is not None:
            assert await asyncio.wait_for(asyncio.to_thread(default.read), 10) == old
        rows = (await rpc(reader, writer, "login_providers"))["result"]["providers"]
        assert next(row for row in rows if row["provider"] == provider)["credentials_present"]
        assert (await rpc(reader, writer, "status"))["result"]["state"] == "idle"
    finally:
        await close_serve(server, writer)


async def test_login_start_reports_shared_provider_lock_contention(tmp_path, monkeypatch):
    home = tmp_path / "zeta"
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    holder = await asyncio.wait_for(asyncio.create_subprocess_exec(
        sys.executable, "-c",
        "import sys\n"
        "from zeta.accounts import AccountStore\n"
        "with AccountStore(sys.argv[1]).provider_login_lock('anthropic'):\n"
        "    print('locked', flush=True)\n"
        "    sys.stdin.read()\n",
        str(home), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    ), 10)
    try:
        assert await readline_ready(holder.stdout, what="login lock holder") == b"locked\n"
        for features in ((), ("account_list_idle_v1",)):
            server, reader, writer, _ = await connect(tmp_path, features=features)
            try:
                response = await rpc(reader, writer, "login_start", provider="claude")
                if features:
                    assert response.get("error") == {
                        "code": -32005, "message": "login is already pending",
                        "data": {"code": "login_in_progress"},
                    }, response
                else:
                    assert response["result"] == {
                        "state": "failed",
                        "error": {
                            "code": "login_failed",
                            "message": "Could not complete sign-in. Please try again.",
                        },
                    }
            finally:
                await close_serve(server, writer)
    finally:
        await asyncio.wait_for(holder.communicate(), 10)


_MISSING_REGISTRY_REFUSAL = (
    "accounts.json is missing but other account directories exist; "
    "restore accounts.json before adding an account"
)


def _broken_registry_refusal(home: Path) -> str:
    return (
        f"accounts.json is unreadable: {home / 'accounts.json'}; kept it and every account directory; "
        "move it aside to a backup, then run login again or restore it from a backup, "
        "then restart zeta"
    )


@pytest.mark.parametrize(
    ("orphan_appears", "registry_state"),
    [("before_start", "missing"), ("during_browser", "missing"), ("before_start", "broken")],
)
async def test_login_refused_by_unloaded_registry_reports_the_cause(tmp_path, monkeypatch, orphan_appears, registry_state):
    home = tmp_path / "zeta"
    other = home / "accounts" / "codex" / "work"
    captured = {}
    def build(state, challenge, redirect):
        captured.update(state=state, redirect=redirect)
        if orphan_appears == "during_browser":
            other.mkdir(parents=True)
        return "https://authorize.invalid/"
    async def exchange(*args):
        return OAuthTokens("access", "refresh", 4_000_000_000)
    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    if orphan_appears == "before_start":
        initialize_storage_home(home)
        other.mkdir(parents=True)
        (other / "oauth.json").write_bytes(b"kept")
    if registry_state == "broken":
        (home / "accounts.json").write_bytes(b"{")
    server, reader, writer, _ = await connect(tmp_path)
    message = (
        _MISSING_REGISTRY_REFUSAL
        if registry_state == "missing"
        else _broken_registry_refusal(home)
    )
    expected = {"state": "failed", "error": {"code": "login_save_failed", "message": message}}
    try:
        result = (await rpc(reader, writer, "login_start", provider="claude"))["result"]
        if orphan_appears == "during_browser":
            assert result["state"] == "pending"
            assert await callback(captured["redirect"], {"code": "synthetic", "state": captured["state"]}) == 200
            await await_or_fail(next(iter(server.connections.clients()), None).logins.attempts["claude"].task, what="login task")
            result = (await rpc(reader, writer, "login_status", provider="claude"))["result"]
        assert result == expected
        if orphan_appears == "before_start":
            assert captured == {}
            assert (other / "oauth.json").read_bytes() == b"kept"
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == expected
        if registry_state == "broken":
            assert (home / "accounts.json").read_bytes() == b"{"
        else:
            assert not (home / "accounts.json").exists()
        assert not (home / "accounts" / "anthropic").exists()
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("outcome", ["cancel", "disconnect", "timeout", "exchange_timeout", "state", "denied", "exchange", "start"])
async def test_login_failures_release_listener_and_allow_retry(tmp_path, monkeypatch, outcome):
    captured = {}
    def build(state, challenge, redirect):
        captured.update(state=state, redirect=redirect)
        if outcome == "start":
            raise OSError("private detail")
        return "https://authorize.invalid/"
    async def exchange(*args):
        if outcome == "exchange_timeout":
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        raise RuntimeError("SECRET_TOKEN")
    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    server, reader, writer, _ = await connect(tmp_path)
    manager = next(iter(server.connections.clients()), None).logins
    if outcome in {"timeout", "exchange_timeout"}:
        manager.broker.timeout = 0.3
    try:
        started = (await rpc(reader, writer, "login_start", provider="claude"))["result"]
        if outcome in {"state", "denied", "exchange", "exchange_timeout"}:
            params = {"code": "synthetic", "state": captured["state"]}
            if outcome == "state":
                params["state"] = "wrong"
            if outcome == "denied":
                params = {"error": "access_denied", "state": captured["state"]}
            assert await callback(captured["redirect"], params) == (400 if outcome in {"state", "denied"} else 200)
        if outcome == "state":
            # A refused callback leaves the login waiting for the right one.
            assert (await rpc(reader, writer, "login_status", provider="claude"))["result"]["state"] == "pending"
            result = (await rpc(reader, writer, "login_cancel", provider="claude"))["result"]
            assert result == {"state": "cancelled"}
        elif outcome == "cancel":
            result = (await rpc(reader, writer, "login_cancel", provider="claude"))["result"]
            assert result == {"state": "cancelled"}
        elif outcome == "disconnect":
            await server.close()
            assert not manager.attempts
        else:
            result = await await_or_fail(manager.attempts["claude"].task, what="login task")
            expected = "login_timeout" if "timeout" in outcome else "login_callback_error" if outcome == "denied" else "login_failed"
            assert result["error"]["code"] == expected
            assert "SECRET" not in str(result)
            if outcome == "start":
                assert started == result
        # Cleanup has completed before status reports a terminal state.
        port = urlsplit(captured["redirect"]).port
        listener = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", port)
        listener.close()
        await listener.wait_closed()
        saved = await asyncio.to_thread(credential_store, "claude", home=server.home)
        assert await asyncio.wait_for(asyncio.to_thread(saved.read), 10) is None
        if outcome != "disconnect":
            monkeypatch.setattr(providers, "build_anthropic_authorization_url", lambda *args: "https://authorize.invalid/")
            retry = (await rpc(reader, writer, "login_start", provider="claude"))["result"]
            assert retry["state"] == "pending"
    finally:
        await close_serve(server, writer)


async def test_serve_login_publication_does_not_block_event_loop(
    tmp_path, monkeypatch
):
    expected = OAuthTokens("access", "refresh", 4_000_000_000)
    callback_ran = threading.Event()
    exchange_started = threading.Event()
    release_lock = threading.Event()
    lock_ready = threading.Event()
    callback_before_release: list[bool] = []
    captured = {}

    def build(state, _challenge, redirect):
        captured.update(state=state, redirect=redirect)
        return "https://authorize.invalid/"

    async def exchange(*_args):
        exchange_started.set()
        asyncio.get_running_loop().call_soon(callback_ran.set)
        return expected

    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    provider = replace(
        await asyncio.to_thread(
            providers.build_login_provider, "anthropic", tmp_path / "zeta"
        ),
        callback_port=0,
    )
    monkeypatch.setattr(remote_login, "build_login_provider", lambda *_args: provider)
    monkeypatch.setattr(remote_login, "LOGIN_PUBLICATION_TIMEOUT_SECONDS", 0.05)

    def hold_lifecycle_lock() -> None:
        with provider.credential_store.store.lifecycle_guard(
            provider.credential_store.account
        ):
            lock_ready.set()
            if not exchange_started.wait(timeout=5):
                callback_before_release.append(False)
                return
            callback_before_release.append(callback_ran.wait(timeout=1))
            if callback_before_release[-1]:
                release_lock.wait(timeout=10)

    holder = threading.Thread(target=hold_lifecycle_lock)
    holder.start()
    assert lock_ready.wait(timeout=5)
    broker = isolated_logins(tmp_path / "zeta").broker
    try:
        task = (await await_or_fail(broker.start("anthropic"), what="login start")).task
        assert await callback(
            captured["redirect"], {"code": "synthetic", "state": captured["state"]}
        ) == 200
        result = await asyncio.wait_for(task, 3)
    finally:
        release_lock.set()
        holder.join(timeout=5)

    assert not holder.is_alive()
    assert callback_before_release == [True]
    assert result == {
        "state": "failed",
        "error": {
            "code": "login_lock_timeout",
            "message": "Sign-in could not save credentials because the account is busy. Please try again.",
        },
    }


async def test_serve_login_decision_expiry_reports_failure_and_releases_locks(
    tmp_path, monkeypatch
):
    home = tmp_path / "zeta"
    expected = OAuthTokens("access", "refresh", 4_000_000_000)
    captured = {}
    loop = asyncio.get_running_loop()
    block_loop, loop_blocked = block_loop_until_publication_decision_expires(
        monkeypatch, loop
    )

    def build(state, _challenge, redirect):
        captured.update(state=state, redirect=redirect)
        return "https://authorize.invalid/"

    async def exchange(*_args):
        return expected

    provider = replace(
        await asyncio.to_thread(providers.build_login_provider, "anthropic", home),
        callback_port=0,
        build_authorization_url=build,
        exchange_authorization_code=exchange,
    )
    real_save = provider.credential_store.save

    def observed_save(*args, **kwargs):
        loop.call_soon_threadsafe(block_loop)
        assert loop_blocked.wait(timeout=1)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(provider.credential_store, "save", observed_save)
    monkeypatch.setattr(remote_login, "build_login_provider", lambda *_args: provider)
    monkeypatch.setattr(login_flow, "_PUBLICATION_DECISION_TIMEOUT_SECONDS", 0.05)
    server, reader, writer, _ = await connect(tmp_path)
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        await callback(
            captured["redirect"],
            {"code": "synthetic", "state": captured["state"]},
        )
        result = await await_or_fail(next(iter(server.connections.clients()), None).logins.attempts["claude"].task, what="login task")

        assert result == {
            "state": "failed",
            "error": {
                "code": "login_save_failed",
                "message": "Login could not be saved; try again.",
            },
        }
        assert await asyncio.wait_for(
            asyncio.to_thread(provider.credential_store.read), 1
        ) is None

        def acquire_locks() -> None:
            with provider.credential_store.store.credential_guard(
                provider.credential_store.account, timeout=0.5
            ):
                pass
            with AccountStore(home).provider_login_lock("anthropic"):
                pass

        await asyncio.wait_for(asyncio.to_thread(acquire_locks), 1)
    finally:
        await close_serve(server, writer)


async def test_cancelled_serve_login_never_publishes_and_releases_locks(
    tmp_path, monkeypatch
):
    home = tmp_path / "zeta"
    old = OAuthTokens("old-access", "old-refresh", 4_000_000_000)
    new = OAuthTokens("new-access", "new-refresh", 4_000_000_000)
    exchanged = iter((old, new))
    captured: list[dict[str, str]] = []
    save_entered = threading.Event()
    save_finished = threading.Event()
    lock_ready = threading.Event()
    release_lock = threading.Event()
    published: list[OAuthTokens] = []

    def build(state, _challenge, redirect):
        captured.append({"state": state, "redirect": redirect})
        return "https://authorize.invalid/"

    async def exchange(*_args):
        return next(exchanged)

    provider = replace(
        await asyncio.to_thread(providers.build_login_provider, "anthropic", home),
        callback_port=0,
        build_authorization_url=build,
        exchange_authorization_code=exchange,
    )
    real_save = provider.credential_store.save
    real_publish = provider.credential_store._publish

    def observed_save(*args, **kwargs):
        save_entered.set()
        try:
            return real_save(*args, **kwargs)
        finally:
            save_finished.set()

    def observed_publish(home_fd, value):
        published.append(value)
        return real_publish(home_fd, value)

    monkeypatch.setattr(provider.credential_store, "save", observed_save)
    monkeypatch.setattr(provider.credential_store, "_publish", observed_publish)
    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    monkeypatch.setattr(remote_login, "build_login_provider", lambda *_args: provider)

    def hold_lifecycle_lock() -> None:
        with provider.credential_store.store.lifecycle_guard(
            provider.credential_store.account
        ):
            lock_ready.set()
            release_lock.wait(timeout=10)

    fd_before = len(os.listdir("/dev/fd"))
    holder = threading.Thread(target=hold_lifecycle_lock)
    holder.start()
    assert lock_ready.wait(timeout=5)
    broker = isolated_logins(home).broker
    try:
        first = (await await_or_fail(broker.start("anthropic"), what="login start")).task
        assert await callback(
            captured[0]["redirect"],
            {"code": "first", "state": captured[0]["state"]},
        ) == 200
        assert await asyncio.to_thread(save_entered.wait, 5)
        first.cancel()
        assert not first.done()
        release_lock.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, 10)
        assert await asyncio.to_thread(save_finished.wait, 5)

        second = (await await_or_fail(broker.start("anthropic"), what="login start")).task
        assert await callback(
            captured[1]["redirect"],
            {"code": "second", "state": captured[1]["state"]},
        ) == 200
        assert await asyncio.wait_for(second, 3) == {"state": "succeeded"}
    finally:
        release_lock.set()
        holder.join(timeout=5)

    assert not holder.is_alive()
    assert published == [new]
    # test-contract: durability read the published credential after both workers settled
    assert await asyncio.to_thread(provider.credential_store.read) == new
    with AccountStore(home).provider_login_lock("anthropic"):
        pass
    assert len(os.listdir("/dev/fd")) == fd_before


async def test_login_port_conflict_has_specific_failure(tmp_path, monkeypatch):
    async def raise_port_conflict(*args, **kwargs):
        raise LoginPortInUseError("codex", 1455)

    monkeypatch.setattr(remote_login, "run_login", raise_port_conflict)
    attempt = await isolated_logins(tmp_path / "zeta").broker.start("codex")
    result = attempt.status()

    assert result == {
        "state": "failed",
        "error": {
            "code": "login_port_in_use",
            "message": "Codex login cannot start because port 1455 is already in use. "
            "Close any other Codex login and retry.",
        },
    }


async def test_unknown_provider_rejected_and_idle_cancel_is_safe(tmp_path):
    server, reader, writer, _ = await connect(tmp_path)
    try:
        for method in ("login_start", "login_status", "login_cancel"):
            for provider in ("fake", "unknown", ["claude"], None):
                assert (await rpc(reader, writer, method, provider=provider))["error"]["code"] == -32602
        assert (await rpc(reader, writer, "login_cancel", provider="claude"))["result"] == {"state": "idle"}
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("version,provider_error,background,status,expected", [
    ("1.1", True, False, None, "codex"),
    ("1.1", True, False, 401, "codex"),
    ("1.1", False, False, None, None),
    ("1.1", True, True, None, None),
    ("1.0", True, False, None, None),
])
async def test_login_action_uses_failed_provider_before_model_revert(tmp_path, version, provider_error, background, status, expected):
    from tests.support.fake_backend import FakeBackend
    from tests.test_server import _event
    from zeta.protocol.types import ErrorInfo, StreamEvent, StreamEventType
    from zeta.server import model_selection

    server = ZetaServer(home=tmp_path / "zeta", port=0, provider="claude", model="claude-sonnet-4-6",
                        backend_factory=lambda provider, model, home: (FakeBackend([]), model))
    reader, writer = await _connect(server)
    try:
        await rpc(reader, writer, "hello", protocol_version=version)
        created = await rpc(reader, writer, "new_session")
        assert "result" in created, created
        await model_selection.apply(server.controllers.attached().runtime, "gpt-5.4", "ask")
        await server.controllers.attached().control._event(
            StreamEvent(StreamEventType.ERROR, error=ErrorInfo(
                "http_error" if status else "auth_error", "Not a string classification hint", status, provider_error)),
            session_id=server.controllers.attached().runtime.session_id, background=background,
        )
        event = await _event(reader, "error")
        assert event["data"].get("login_provider") == expected
        if expected:
            assert server.controllers.attached().runtime.metadata.provider == (
                "codex" if status is None else "claude"
            )
    finally:
        await close_serve(server, writer)


async def test_cancel_during_provider_lock_release_reports_success(
    tmp_path, monkeypatch
):
    expected = OAuthTokens("access", "refresh", 4_000_000_000)
    captured = {}
    release_entered = threading.Event()
    release_exit = threading.Event()

    class LoginLock:
        def __enter__(self):
            return None

        def __exit__(self, *_args):
            release_entered.set()
            assert release_exit.wait(3)

    def provider_login_lock(_self, _provider):
        return LoginLock()

    def build(state, _challenge, redirect):
        captured.update(state=state, redirect=redirect)
        return "https://authorize.invalid/"

    async def exchange(*_args):
        return expected

    monkeypatch.setattr(AccountStore, "provider_login_lock", provider_login_lock)
    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    server, reader, writer, _ = await connect(tmp_path)
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        await callback(captured["redirect"], {"code": "synthetic", "state": captured["state"]})
        assert await asyncio.to_thread(release_entered.wait, 3)

        task = next(iter(server.connections.clients()), None).logins.attempts["claude"].task
        task.cancel()
        task.cancel()
        release_exit.set()

        assert (await rpc(reader, writer, "login_cancel", provider="claude"))["result"] == {"state": "succeeded"}
        assert task.cancelling() == 0
        saved = await asyncio.to_thread(credential_store, "claude", home=server.home)
        assert await asyncio.wait_for(asyncio.to_thread(saved.read), 10) == expected
    finally:
        release_exit.set()
        await close_serve(server, writer)


async def test_cancel_during_success_cleanup_reports_published_login(tmp_path, monkeypatch):
    from zeta.core import login_flow

    entered = asyncio.Event()
    release = asyncio.Event()
    original_start_server = asyncio.start_server
    captured = {}

    class DelayedClose:
        def __init__(self, listener):
            self._listener = listener
            self.sockets = listener.sockets

        def close(self):
            self._listener.close()

        async def wait_closed(self):
            # The listener closes before the exchange; only the final wait follows publication.
            entered.set()
            await await_or_fail(release.wait(), what="delayed listener close")
            await self._listener.wait_closed()

    async def start_server(callback, *args, **kwargs):
        listener = await original_start_server(callback, *args, **kwargs)
        if getattr(callback, "__name__", None) != "handle_callback":
            return listener
        return DelayedClose(listener)

    def build(state, challenge, redirect):
        captured.update(state=state, redirect=redirect)
        return "https://authorize.invalid/"

    async def exchange(*args):
        return OAuthTokens("access", "refresh", 4_000_000_000)

    monkeypatch.setattr(login_flow.asyncio, "start_server", start_server)
    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    server, reader, writer, _ = await connect(tmp_path)
    try:
        await rpc(reader, writer, "login_start", provider="claude")
        await callback(captured["redirect"], {"code": "synthetic", "state": captured["state"]})
        await asyncio.wait_for(entered.wait(), 10)
        task = next(iter(server.connections.clients()), None).logins.attempts["claude"].task
        # publication already committed, so cancellation cannot report that
        # credentials were left unchanged.
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        assert (await rpc(reader, writer, "login_cancel", provider="claude"))["result"] == {"state": "succeeded"}
        listener = await original_start_server(lambda r, w: w.close(), "127.0.0.1", urlsplit(captured["redirect"]).port)
        listener.close()
        await listener.wait_closed()
    finally:
        release.set()
        await close_serve(server, writer)


@pytest.mark.parametrize("provider,suffix", [("claude", "anthropic"), ("codex", "codex")])
async def test_serve_login_clears_the_accounts_old_auth_error(tmp_path, monkeypatch, provider, suffix):
    import httpx

    from tests.support.credentials import named_account_credentials
    from zeta.accounts import AccountId
    from zeta.accounts.usage import AccountUsage
    captured = {}
    def build(state, challenge, redirect):
        captured.update(state=state, redirect=redirect)
        return "https://authorize.invalid/?" + urlencode({"state": state})
    async def exchange(client, code, state, verifier, redirect):
        return OAuthTokens("new-access", "new-refresh", 4_000_000_000)
    monkeypatch.setattr(providers, f"build_{suffix}_authorization_url", build)
    monkeypatch.setattr(providers, f"exchange_{suffix}_authorization_code", exchange)
    monkeypatch.setattr(providers, "extract_account_id", lambda _: "test-account")
    server, reader, writer, _ = await connect(tmp_path, features=["account_list_idle_v1"])
    try:
        named = named_account_credentials(server.home, suffix, "work")
        await asyncio.to_thread(named.save, OAuthTokens("e30.e30.old", "old-refresh", 4_000_000_000))
        rejected = AccountUsage(named.store, transport=httpx.MockTransport(lambda _: httpx.Response(401)))
        await asyncio.wait_for(rejected.refresh_stale(), 10)

        async def usage_error():
            rows = (await rpc(reader, writer, "account_list"))["result"]["data"]["accounts"]
            return next(row for row in rows if row["account"] == f"{suffix}:work")["usage"]["error"]

        assert await usage_error() == "authentication failed; log in again"
        result = (await rpc(reader, writer, "login_start", provider=provider, account=f"{suffix}:work"))["result"]
        assert result["state"] == "pending"
        assert await callback(captured["redirect"], {"code": "code", "state": captured["state"]}) == 200
        await await_or_fail(next(iter(server.connections.clients())).logins.attempts[provider].task, what="login task")
        assert (await rpc(reader, writer, "login_status", provider=provider))["result"] == {"state": "succeeded"}
        assert await usage_error() is None, "a committed login must clear the old auth error"
        assert AccountId(suffix, "work") in await asyncio.to_thread(named.store.list)
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("outcome", ["succeeded", "failed", "cancelled"])
async def test_openrouter_named_login(tmp_path, monkeypatch, outcome):
    from zeta.accounts import AccountId
    from zeta.accounts.static import StaticCredentials
    from zeta.providers import openrouter_login

    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path / "zeta"))
    home = tmp_path / "zeta"
    home.mkdir(mode=0o700, exist_ok=True)
    (home / "settings.toml").write_text(f'''
[openai.endpoints.openrouter]
base_url = "{openrouter_login.BASE_URL}"
auth = "key"
catalog = "openrouter"
[openai.endpoints.local]
base_url = "http://127.0.0.1:1/v1"
auth = "key"
''')
    key = "fixture-exchange-secret"
    exchanged = []

    async def exchange(_client, code, state, verifier, redirect):
        exchanged.append((code, state, verifier, redirect))
        if outcome == "failed":
            raise login_flow.LoginError(key)
        return key

    monkeypatch.setattr(openrouter_login, "exchange_key", exchange)
    server, reader, writer, _ = await connect(tmp_path, features=["account_list_idle_v1"])
    try:
        params = {"provider": "openai", "account": "work"}
        if outcome != "succeeded":
            params["profile"] = "openrouter"
        replaced = await rpc(reader, writer, "login_start", **{**params, "account": "other"})
        assert replaced.get("result", {}).get("state") == "pending", replaced
        status = await rpc(reader, writer, "login_status", provider="openai")
        assert status["result"] == {"state": "pending"}
        # a second start for the provider replaces this host's own pending attempt
        started = await rpc(reader, writer, "login_start", **params)
        assert started.get("result", {}).get("state") == "pending", started
        url = started["result"]["authorization_url"]
        query = parse_qs(urlsplit(url).query)
        target = query["callback_url"][0]
        if outcome == "cancelled":
            cancelled = await rpc(reader, writer, "login_cancel", provider="openai")
            assert cancelled["result"] == {"state": "cancelled"}
            with pytest.raises(OSError):
                await asyncio.wait_for(callback(target, {}), hang_guard(10))
        else:
            state = parse_qs(urlsplit(target).query)["state"][0]
            assert await asyncio.wait_for(callback(target, {"code": "synthetic-callback-code", "state": state}), hang_guard(10)) == 200
            task = next(iter(server.connections.clients())).logins.attempts["openai"].task
            await asyncio.wait_for(task, hang_guard(10))
            assert len(exchanged) == 1 and exchanged[0][0] == "synthetic-callback-code"
        finished = await rpc(reader, writer, "login_status", provider="openai")
        expected = {"state": outcome}
        if outcome == "failed":
            expected["error"] = {
                "code": "login_callback_error",
                "message": "Sign-in was rejected or the browser callback was invalid. Please try again.",
            }
        assert finished["result"] == expected
        saved = StaticCredentials(AccountStore(home), AccountId("openai", "work"))
        assert await asyncio.wait_for(asyncio.to_thread(saved.read), hang_guard(10)) == (key if outcome == "succeeded" else None)
        assert key not in repr((started, status, finished))
        if outcome == "cancelled":
            assert not exchanged
            for invalid in ({"account": "../work"}, {"profile": None}, {"profile": "x" * 33},
                            {"provider": "codex", "profile": "openrouter"}):
                reply = await rpc(reader, writer, "login_start", **{**params, **invalid})
                assert reply["error"]["data"]["code"] == "invalid_params"
            for profile in ("missing", "local"):
                rejected = await rpc(reader, writer, "login_start", **{**params, "profile": profile})
                assert rejected["result"]["state"] == "failed"
                assert "authorization_url" not in rejected["result"]
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("same", [True, False])
async def test_serve_login_warns_when_the_account_is_another_name_for_one_login(tmp_path, monkeypatch, same):
    from tests.support.credentials import named_account_credentials
    email, workspace = "same.person@example.test", "Same Org"
    captured = {}
    def build(state, challenge, redirect):
        captured.update(state=state, redirect=redirect)
        return "https://authorize.invalid/?" + urlencode({"state": state})
    async def exchange(client, code, state, verifier, redirect):
        return OAuthTokens("new", "new-refresh", 4_000_000_000, email if same else "other@example.test", workspace)
    monkeypatch.setattr(providers, "build_anthropic_authorization_url", build)
    monkeypatch.setattr(providers, "exchange_anthropic_authorization_code", exchange)
    server, reader, writer, _ = await connect(tmp_path, features=["account_list_idle_v1"])
    try:
        await asyncio.to_thread(
            named_account_credentials(server.home, "anthropic").save,
            OAuthTokens("old", "old-refresh", 4_000_000_000, email, workspace),
        )
        await asyncio.to_thread(
            named_account_credentials(server.home, "anthropic", "work").save, _TOKENS,
        )
        result = (await rpc(reader, writer, "login_start", provider="claude", account="anthropic:work"))["result"]
        assert result["state"] == "pending"
        assert await callback(captured["redirect"], {"code": "code", "state": captured["state"]}) == 200
        await await_or_fail(next(iter(server.connections.clients())).logins.attempts["claude"].task, what="claude login task")
        status = (await rpc(reader, writer, "login_status", provider="claude"))["result"]
        expected = {"state": "succeeded"}
        if same:
            expected["warning"] = (
                "warning: anthropic:work signs in to the same provider account as "
                "anthropic:default; they share one usage limit, so switching between them "
                "does not help"
            )
        assert status == expected
    finally:
        await close_serve(server, writer)


SUBMIT = "login_callback_submit_v1"
_TOKENS = OAuthTokens("access", "refresh", 4_000_000_000)


def stub_login(monkeypatch, provider="claude", *, exchange=None):
    """Fake the provider's authorize URL and token exchange; record each exchange."""
    captured = {"exchanges": []}
    suffix = "anthropic" if provider == "claude" else "codex"

    def build(state, challenge, redirect):
        captured.update(state=state, redirect=redirect)
        return "https://authorize.invalid/?" + urlencode({"state": state})

    async def exchanged(client, code, state, verifier, redirect):
        captured["exchanges"].append((code, redirect))
        if exchange is not None:
            await exchange(code)
        return _TOKENS

    monkeypatch.setattr(providers, f"build_{suffix}_authorization_url", build)
    monkeypatch.setattr(providers, f"exchange_{suffix}_authorization_code", exchanged)
    monkeypatch.setattr(providers, "extract_account_id", lambda _: "test-account")
    return captured


def redirect_url(captured, **fields):
    return f"{captured['redirect']}?{urlencode(fields)}"


def controller_logins(server):
    [logins] = [client.logins for client in server.connections.clients() if client.logins.attempts]
    return logins


async def settled(server, provider="claude"):
    task = controller_logins(server).attempts[provider].task
    await await_or_fail(asyncio.gather(task, return_exceptions=True), what=f"{provider} login task")


def _not_pending():
    return {
        "code": -32005, "message": "no pending login for this provider",
        "data": {"code": "login_not_pending"},
    }


def _already_submitted():
    return {
        "code": -32005, "message": "a callback was already accepted for this login",
        "data": {"code": "login_callback_already_submitted"},
    }


def _invalid(reason=None):
    data = {"code": "invalid_params"}
    if reason is not None:
        data["reason"] = reason
    return {"code": -32602, "message": "invalid params", "data": data}


async def test_login_complete_is_hidden_without_the_feature(tmp_path, monkeypatch):
    captured = stub_login(monkeypatch)
    server, reader, writer, hello = await connect(tmp_path, features=["account_list_idle_v1"])
    try:
        assert "login_complete" not in hello["capabilities"]["requests"]
        assert SUBMIT not in hello["capabilities"]["features"]
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        url = redirect_url(captured, code="synthetic", state=captured["state"])
        reply = await rpc(reader, writer, "login_complete", provider="claude", callback_url=url)
        assert reply["error"]["code"] == -32601
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "pending"}
        assert captured["exchanges"] == []
    finally:
        await close_serve(server, writer)
    server, reader, writer, hello = await connect(tmp_path, features=[SUBMIT])
    try:
        assert SUBMIT in hello["capabilities"]["features"]
        assert "login_complete" in hello["capabilities"]["requests"]
    finally:
        await close_serve(server, writer)


@pytest.mark.parametrize("provider", ["claude", "codex"])
async def test_login_complete_finishes_pending_login(tmp_path, monkeypatch, provider):
    captured = stub_login(monkeypatch, provider)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])
    try:
        assert (await rpc(reader, writer, "login_start", provider=provider))["result"]["state"] == "pending"
        fields = {"code": "synthetic-code", "state": captured["state"]}
        if provider == "codex":
            fields["scope"] = "openid profile email offline_access"
        reply = await rpc(reader, writer, "login_complete", provider=provider, callback_url=redirect_url(captured, **fields))
        assert reply.get("result") == {"state": "pending"}
        await settled(server, provider)
        assert (await rpc(reader, writer, "login_status", provider=provider))["result"] == {"state": "succeeded"}
        assert captured["exchanges"] == [("synthetic-code", captured["redirect"])]
        saved = await asyncio.to_thread(credential_store, provider, home=server.home)
        assert await await_or_fail(asyncio.to_thread(saved.read), what="saved credentials") == _TOKENS
    finally:
        await close_serve(server, writer)


async def test_login_complete_error_contract(tmp_path, monkeypatch):
    captured = stub_login(monkeypatch)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        state = captured["state"]
        good = redirect_url(captured, code="synthetic", state=state)
        cases = [
            ({"provider": "unsupported", "callback_url": good}, _invalid()),
            ({"provider": "claude"}, _invalid()),
            ({"callback_url": good}, _invalid()),
            ({"provider": "claude", "callback_url": good, "account": "work"}, _invalid()),
            ({"provider": "claude", "callback_url": 7}, _invalid()),
            ({"provider": "claude", "callback_url": good + "x" * (4097 - len(good))}, _invalid()),
            ({"provider": "claude", "callback_url": good + "\ud800"}, _invalid("callback_url_invalid")),
            ({"provider": "claude", "callback_url": good + "\u00e9"}, _invalid("callback_url_invalid")),
            ({"provider": "claude", "callback_url": good + "#"}, _invalid("callback_url_invalid")),
            ({"provider": "claude", "callback_url": redirect_url(captured, code="synthetic")}, _invalid("callback_url_invalid")),
            ({"provider": "claude", "callback_url": "synthetic"}, _invalid("callback_url_invalid")),
            ({"provider": "claude", "callback_url": redirect_url(captured, code="synthetic", state="other-attempt")},
             _invalid("state_mismatch")),
        ]
        for params, expected in cases:
            reply = await rpc(reader, writer, "login_complete", **params)
            assert reply.get("error") == expected, params
            assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "pending"}
        assert captured["exchanges"] == []
        # The login kept waiting: the right URL still completes it.
        assert (await rpc(reader, writer, "login_complete", provider="claude", callback_url=good)).get("result") == {"state": "pending"}
        await settled(server)
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "succeeded"}
    finally:
        await close_serve(server, writer)


async def test_login_complete_requires_a_pending_login(tmp_path, monkeypatch):
    async def exchange(code):
        if code == "fails":
            raise RuntimeError("synthetic exchange failure")
    captured = stub_login(monkeypatch, exchange=exchange)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])

    async def submit(code="synthetic"):
        url = redirect_url(captured, code=code, state=captured["state"])
        return await rpc(reader, writer, "login_complete", provider="claude", callback_url=url)

    try:
        assert (await rpc(reader, writer, "login_complete", provider="claude", callback_url="http://localhost:1/callback?code=x&state=y")).get("error") == _not_pending()
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        assert (await rpc(reader, writer, "login_cancel", provider="claude"))["result"] == {"state": "cancelled"}
        assert (await submit()).get("error") == _not_pending()
        for code, terminal in (("synthetic", "succeeded"), ("fails", "failed")):
            assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
            # Another provider has no pending login even while this one waits.
            other = await rpc(reader, writer, "login_complete", provider="codex", callback_url=redirect_url(captured, code=code, state=captured["state"]))
            assert other.get("error") == _not_pending()
            assert (await submit(code)).get("result") == {"state": "pending"}
            await settled(server)
            assert (await rpc(reader, writer, "login_status", provider="claude"))["result"]["state"] == terminal
            assert (await submit(code)).get("error") == _not_pending()
        assert [code for code, _ in captured["exchanges"]] == ["synthetic", "fails"]
    finally:
        await close_serve(server, writer)


async def test_login_complete_second_submission_is_refused(tmp_path, monkeypatch):
    release = asyncio.Event()

    async def exchange(code):
        await await_or_fail(release.wait(), what="release token exchange")
    captured = stub_login(monkeypatch, exchange=exchange)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        good = redirect_url(captured, code="synthetic", state=captured["state"])
        assert (await rpc(reader, writer, "login_complete", provider="claude", callback_url=good)).get("result") == {"state": "pending"}
        for url in (good, redirect_url(captured, code="second", state=captured["state"]), "not a url"):
            reply = await rpc(reader, writer, "login_complete", provider="claude", callback_url=url)
            assert reply.get("error") == _already_submitted(), url
        release.set()
        await settled(server)
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "succeeded"}
        assert captured["exchanges"] == [("synthetic", captured["redirect"])]
    finally:
        release.set()
        await close_serve(server, writer)


async def test_login_complete_after_listener_callback_is_refused(tmp_path, monkeypatch):
    release = asyncio.Event()

    async def exchange(code):
        await await_or_fail(release.wait(), what="release token exchange")
    captured = stub_login(monkeypatch, exchange=exchange)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        status = await await_or_fail(
            callback(captured["redirect"], {"code": "listener", "state": captured["state"]}),
            what="loopback callback",
        )
        assert status == 200
        url = redirect_url(captured, code="pasted", state=captured["state"])
        reply = await rpc(reader, writer, "login_complete", provider="claude", callback_url=url)
        assert reply.get("error") == _already_submitted()
        release.set()
        await settled(server)
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "succeeded"}
        assert captured["exchanges"] == [("listener", captured["redirect"])]
    finally:
        release.set()
        await close_serve(server, writer)


async def test_login_complete_rejects_observer(tmp_path, monkeypatch):
    captured = stub_login(monkeypatch)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])
    observer, observer_writer = await _observer(server, features=["serve_observers", SUBMIT])
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        url = redirect_url(captured, code="synthetic", state=captured["state"])
        for params in ({"provider": "claude", "callback_url": url}, {"unknown": 1}):
            reply = (await _request(observer, observer_writer, "observer", "login_complete", params))[-1]
            assert reply.get("error") == {
                "code": -32008, "message": "method is unavailable to read-only observers",
                "data": {"code": "observer_read_only", "reason": "observer_read_only", "method": "login_complete"},
            }
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "pending"}
        assert captured["exchanges"] == []
    finally:
        await close_serve(server, writer, observer_writer)


async def test_login_complete_other_connection_cannot_submit(tmp_path, monkeypatch):
    captured = stub_login(monkeypatch)
    features = ["multi_controller", SUBMIT]
    server, reader, writer, _ = await connect(tmp_path, features=features)
    other, other_writer = await await_or_fail(open_serve_tcp(server), what="second controller")
    try:
        hello = await rpc(other, other_writer, "hello", protocol_version="1.1", features=features)
        assert SUBMIT in hello["result"]["capabilities"]["features"]
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        url = redirect_url(captured, code="synthetic", state=captured["state"])
        assert (await rpc(other, other_writer, "login_complete", provider="claude", callback_url=url)).get("error") == _not_pending()
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "pending"}
        assert (await rpc(reader, writer, "login_complete", provider="claude", callback_url=url)).get("result") == {"state": "pending"}
        await settled(server)
        assert (await rpc(reader, writer, "login_status", provider="claude"))["result"] == {"state": "succeeded"}
        assert captured["exchanges"] == [("synthetic", captured["redirect"])]
    finally:
        await close_serve(server, writer, other_writer)


async def test_login_complete_provider_error_fails_login(tmp_path, monkeypatch):
    captured = stub_login(monkeypatch)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        url = redirect_url(
            captured, error="access_denied", error_description="CANARY_provider_text", state=captured["state"]
        )
        assert (await rpc(reader, writer, "login_complete", provider="claude", callback_url=url)).get("result") == {"state": "pending"}
        await settled(server)
        status = (await rpc(reader, writer, "login_status", provider="claude"))["result"]
        assert status == {"state": "failed", "error": {
            "code": "login_callback_error",
            "message": "Sign-in was rejected or the browser callback was invalid. Please try again.",
        }}
        assert captured["exchanges"] == []
        assert (await rpc(reader, writer, "login_complete", provider="claude", callback_url=url)).get("error") == _not_pending()
    finally:
        await close_serve(server, writer)


async def test_disconnect_erases_pending_callback(tmp_path, monkeypatch):
    captured = stub_login(monkeypatch)
    closed = asyncio.Event()
    real_close = server_login.Logins.close

    async def close(self):
        await real_close(self)
        closed.set()
    monkeypatch.setattr(server_login.Logins, "close", close)
    server, reader, writer, _ = await connect(tmp_path, features=[SUBMIT])
    try:
        assert (await rpc(reader, writer, "login_start", provider="claude"))["result"]["state"] == "pending"
        stale = redirect_url(captured, code="synthetic", state="other-attempt")
        reply = await rpc(reader, writer, "login_complete", provider="claude", callback_url=stale)
        assert reply.get("error") == _invalid("state_mismatch")
        manager = controller_logins(server)
        attempt = manager.attempts["claude"]
        slot = attempt.slot
        writer.close()
        await await_or_fail(closed.wait(), what="disconnect closes logins")
        assert manager.attempts == {} and attempt.task.cancelled()
        url = redirect_url(captured, code="synthetic", state=captured["state"])
        assert slot.offer(url) is SubmitOutcome.NOT_OPEN
        # Erasure: the slot no longer references the state or any code.
        assert captured["state"] not in repr(vars(slot))
        port = urlsplit(captured["redirect"]).port
        listener = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", port)
        listener.close()
        await listener.wait_closed()
        assert captured["exchanges"] == []
    finally:
        await close_serve(server, writer)
