"""ZETA-630 S5: the host-owned login broker, remote login over serve, and the login clear.

Every login runs the real ``run_login`` against a fake provider token endpoint
(an ``httpx.MockTransport``); nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import threading
import time
from io import StringIO
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import httpx
import pytest
from rich.console import Console
from rich.text import Text

from tests.support.account_processes import hold_provider_login_lock
from tests.support.credentials import named_account_credentials
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.processes import wait_ready
from tests.support.serve_close import close_serve
from tests.support.server_client import open_serve_tcp
from tests.test_accounts_exhaustion import _codex_token
from tests.test_server import _connect
from tests.test_server_login import rpc
from zeta.accounts import AccountLockBusyError, AccountStore
from zeta.accounts.login import login_named_account
from zeta.accounts.pool import PoolFact, pool_wake_stamp
from zeta.accounts.pool_alert import class_exhausted
from zeta.accounts.registry import AccountId
from zeta.accounts.remote_login import LoginBroker
from zeta.core import login_flow
from zeta.core.session import SessionManager, account_home
from zeta.oauth import OAuthTokens
from zeta.providers import anthropic
from zeta.providers import login as provider_login
from zeta.server import ZetaServer
from zeta.server import login as server_login
from zeta.storage_format import advance

REMOTE = ["multi_controller", "account_list_idle_v1", "login_callback_submit_v1", "account_login_remote_v1"]
USER_CODE = "UCDE-4F1D"
NEW_ACCESS = _codex_token("fresh")


def _not_pending() -> dict:
    return {"code": -32005, "message": "no pending login for this provider", "data": {"code": "login_not_pending"}}


def _already_submitted() -> dict:
    return {
        "code": -32005, "message": "a callback was already accepted for this login",
        "data": {"code": "login_callback_already_submitted"},
    }


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fake provider auth servers; returns the token-endpoint paths each exchange hit."""
    exchanges: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/deviceauth/usercode"):
            return httpx.Response(200, json={"device_auth_id": "device-id", "user_code": USER_CODE, "interval": "1"})
        if path.endswith("/deviceauth/token"):
            return httpx.Response(200, json={
                "authorization_code": "device-grant", "code_challenge": "c", "code_verifier": "device-verifier",
            })
        exchanges.append(path)
        return httpx.Response(200, json={"access_token": NEW_ACCESS, "refresh_token": "new-refresh", "expires_in": 3600})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        login_flow.httpx, "AsyncClient", lambda *_args, **_kwargs: real_client(transport=httpx.MockTransport(answer)),
    )
    monkeypatch.setattr(provider_login, "ANTHROPIC_REDIRECT_URI", "http://localhost:0/callback")
    monkeypatch.setattr(provider_login, "DEFAULT_CODEX_REDIRECT_URI", "http://localhost:0/auth/callback")
    # test-contract: seam keep the real macOS keychain out of the login under test
    monkeypatch.setattr(anthropic, "_keychain_claude_tokens", lambda: None)
    return exchanges


def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, epoch: int | None = None) -> Path:
    """A home with anthropic:work and codex:work, both flagged ``login`` in the pool."""
    tmp_path.mkdir(mode=0o700, exist_ok=True)
    home = tmp_path / "zeta"
    advance(home, expected_epoch=0, target_epoch=epoch)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    store = AccountStore(home)
    for provider in ("anthropic", "codex"):
        named_account_credentials(home, provider, "work").save(OAuthTokens(_codex_token("old"), "old", 4_000_000_000))
        # a flag older than oauth.json is stale; these logins predate the flag
        stamp = time.time() - 120
        os.utime(store.credential_path(AccountId(provider, "work")), (stamp, stamp))
    store.pool.commit([
        PoolFact(f"{provider}:work", "login", time.time() - 60) for provider in ("anthropic", "codex")
    ])
    return home


def _login_flags(home: Path) -> dict:
    state = AccountStore(home).pool.read()
    return {} if state is None else dict(state.login)


async def _serve(home: Path, features=REMOTE):
    server = ZetaServer(home=home, port=0, provider="claude")
    reader, writer = await _connect(server)
    hello = await rpc(reader, writer, "hello", protocol_version="1.2", features=list(features))
    return server, reader, writer, hello["result"]


async def _connection(server: ZetaServer):
    reader, writer = await await_or_fail(open_serve_tcp(server), what="another controller")
    await rpc(reader, writer, "hello", protocol_version="1.2", features=REMOTE)
    return reader, writer


def _redirect(authorize_url: str, **fields: str) -> str:
    query = parse_qs(urlsplit(authorize_url).query)
    fields.setdefault("state", query["state"][0])
    return f"{query['redirect_uri'][0]}?{urlencode(fields)}"


async def _settled(server: ZetaServer, login_id: str) -> dict:
    attempt = server.login_broker.attempt(login_id)
    assert attempt is not None and attempt.task is not None
    await await_or_fail(asyncio.gather(attempt.task, return_exceptions=True), what="login attempt")
    return attempt.status()


@pytest.mark.parametrize("provider", ["anthropic", "codex"])
async def test_remote_login_through_serve_publishes_clears_the_mark_and_wakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str], provider: str,
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    wake_before = await asyncio.to_thread(pool_wake_stamp, home)
    server, reader, writer, hello = await _serve(home)
    try:
        assert "account_login_remote_v1" in hello["capabilities"]["features"]
        started = (await rpc(reader, writer, "login_start", account=f"{provider}:work", remote=True))["result"]
        login_id = started["login_id"]
        assert 0 < started["expires_at"] - time.time() <= 600
        if provider == "codex":
            # device code: the user types the code on any device; no callback is needed
            assert started["authorize_url"] == "https://auth.openai.com/codex/device"
            assert started["user_code"] == USER_CODE
        else:
            assert set(started) == {"login_id", "authorize_url", "expires_at"}
            url = _redirect(started["authorize_url"], code="synthetic-code")
            reply = await rpc(reader, writer, "login_complete", login_id=login_id, callback_url=url)
            assert reply.get("result") == {"state": "pending"}, reply
        assert await _settled(server, login_id) == {"state": "succeeded"}
        assert (await rpc(reader, writer, "login_status", login_id=login_id))["result"] == {"state": "succeeded"}
        # the attempt is closed: single use
        again = await rpc(reader, writer, "login_complete", login_id=login_id, callback_url="http://localhost:1/x?code=a&state=b")
        assert again.get("error") == _not_pending()
    finally:
        await close_serve(server, writer)
    assert len(endpoint) == 1
    saved = named_account_credentials(home, provider, "work")
    assert (await await_or_fail(asyncio.to_thread(saved.read), what="read credentials")).access_token == NEW_ACCESS
    flags = await asyncio.to_thread(_login_flags, home)
    assert f"{provider}:work" not in flags, "the login cleared the account's pool flag"
    other = "codex" if provider == "anthropic" else "anthropic"
    assert f"{other}:work" in flags, "only the logged-in account is cleared"
    assert await asyncio.to_thread(pool_wake_stamp, home) not in (None, wake_before), "pool.wake was bumped"


def _auto_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    """The browser: answer the loopback listener as soon as the authorize URL is built."""
    real_builder = provider_login.build_anthropic_authorization_url

    def authorize(state: str, challenge: str, redirect_uri: str) -> str:
        def callback() -> None:
            with urlopen(f"{redirect_uri}?{urlencode({'code': 'cli-code', 'state': state})}", timeout=5) as response:
                assert response.status == 200

        threading.Thread(target=callback, daemon=True).start()
        return real_builder(state, challenge, redirect_uri)

    monkeypatch.setattr(provider_login, "build_anthropic_authorization_url", authorize)


async def test_cli_login_clears_the_login_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    _auto_callback(monkeypatch)
    # the `zeta login anthropic --account work --replace` path: its own process, no serve
    await asyncio.to_thread(login_named_account, home, "anthropic", "work", replace_existing=True)
    assert len(endpoint) == 1
    flags = await asyncio.to_thread(_login_flags, home)
    assert "anthropic:work" not in flags and "codex:work" in flags
    assert await asyncio.to_thread(pool_wake_stamp, home) is not None


async def test_cli_login_resolves_the_class_exhausted_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    _auto_callback(monkeypatch)
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="gpt-6.2-sol", cwd=tmp_path)
    await asyncio.to_thread(opened.store.close)
    store = AccountStore(home)
    # both providers of the frontier class need a login: one item
    await asyncio.to_thread(
        class_exhausted, store, opened.store.session_dir, "frontier", ["claude-opus-5-5", "gpt-6.2-sol"],
    )
    (path,) = (home / "sessions").glob("*/attention/*.json")
    item = json.loads(path.read_bytes())
    assert item["status"] == "open" and item["kind"] == "deferred", item
    for provider in ("anthropic", "codex"):
        assert f"`zeta login {provider} --account work --replace`" in item["why"], item["why"]
        assert f"`/accounts login {provider} work`" in item["why"]
    await asyncio.to_thread(login_named_account, home, "anthropic", "work", replace_existing=True)
    raw = path.read_bytes()
    item = json.loads(raw)
    assert (item["status"], item["decision"]) == ("resolved", "accounts available again: anthropic:work")
    state = await await_or_fail(asyncio.to_thread(store.pool.read), what="read the pool")
    assert state is not None and state.alert is None
    # no token, code, callback, or user code ever reached the item
    for secret in (NEW_ACCESS, "new-refresh", "cli-code", "callback", USER_CODE):
        assert secret.encode() not in raw, secret


async def test_second_submission_and_concurrent_completes_take_one_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    release = asyncio.Event()
    real_exchange = provider_login.exchange_anthropic_authorization_code

    async def held_exchange(*args):
        await await_or_fail(release.wait(), what="release token exchange")
        return await real_exchange(*args)

    monkeypatch.setattr(provider_login, "exchange_anthropic_authorization_code", held_exchange)
    server, reader, writer, _ = await _serve(home)
    other_reader, other_writer = await _connection(server)
    try:
        started = (await rpc(reader, writer, "login_start", account="anthropic:work", remote=True))["result"]
        login_id = started["login_id"]
        url = _redirect(started["authorize_url"], code="synthetic-code")
        bad_state = _redirect(started["authorize_url"], code="x", state="other-attempt")
        refused = await rpc(reader, writer, "login_complete", login_id=login_id, callback_url=bad_state)
        assert refused["error"]["data"] == {"code": "invalid_params", "reason": "state_mismatch"}
        provider_error = _redirect(started["authorize_url"], error="")
        refused = await rpc(reader, writer, "login_complete", login_id=login_id, callback_url=provider_error)
        assert refused["error"]["data"] == {"code": "invalid_params", "reason": "callback_url_invalid"}
        replies = await await_or_fail(asyncio.gather(
            rpc(reader, writer, "login_complete", login_id=login_id, callback_url=url),
            rpc(other_reader, other_writer, "login_complete", login_id=login_id, callback_url=url),
        ), what="concurrent completes")
        assert sorted(str(reply.get("result") or reply.get("error")) for reply in replies) == sorted(
            [str({"state": "pending"}), str(_already_submitted())]
        )
        third = await rpc(other_reader, other_writer, "login_complete", login_id=login_id, callback_url=url)
        assert third.get("error") == _already_submitted()
        release.set()
        assert await _settled(server, login_id) == {"state": "succeeded"}
    finally:
        release.set()
        await close_serve(server, writer, other_writer)
    assert len(endpoint) == 1


async def test_an_attempt_expires_and_then_refuses_its_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    server, reader, writer, _ = await _serve(home)
    server.login_broker.timeout = 0.3
    try:
        started = (await rpc(reader, writer, "login_start", account="anthropic:work", remote=True))["result"]
        login_id = started["login_id"]
        assert (await _settled(server, login_id))["error"]["code"] == "login_timeout"
        url = _redirect(started["authorize_url"], code="late")
        assert (await rpc(reader, writer, "login_complete", login_id=login_id, callback_url=url)).get("error") == _not_pending()
    finally:
        await close_serve(server, writer)
    assert endpoint == []
    assert "anthropic:work" in await asyncio.to_thread(_login_flags, home)


async def test_a_new_start_cancels_only_the_brokers_own_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    server, reader, writer, _ = await _serve(home)
    try:
        first = (await rpc(reader, writer, "login_start", account="anthropic:work", remote=True))["result"]
        second = (await rpc(reader, writer, "login_start", account="anthropic:work", remote=True))["result"]
        assert first["login_id"] != second["login_id"]
        assert (await rpc(reader, writer, "login_status", login_id=first["login_id"]))["result"] == {"state": "cancelled"}
        stale = _redirect(first["authorize_url"], code="synthetic-code")
        assert (await rpc(reader, writer, "login_complete", login_id=first["login_id"], callback_url=stale)).get("error") == _not_pending()
        # the other provider is independent
        codex = (await rpc(reader, writer, "login_start", account="codex:work", remote=True))["result"]
        assert (await rpc(reader, writer, "login_status", login_id=second["login_id"]))["result"] == {"state": "pending"}
        cancelled = await rpc(reader, writer, "login_cancel", login_id=second["login_id"])
        assert cancelled["result"] == {"state": "cancelled"}
        assert await _settled(server, codex["login_id"]) == {"state": "succeeded"}
    finally:
        await close_serve(server, writer)


async def test_a_new_start_never_cancels_an_accepted_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    release = asyncio.Event()
    real_exchange = provider_login.exchange_anthropic_authorization_code

    async def held_exchange(*args):
        await await_or_fail(release.wait(), what="release token exchange")
        return await real_exchange(*args)

    monkeypatch.setattr(provider_login, "exchange_anthropic_authorization_code", held_exchange)
    server, reader, writer, _ = await _serve(home)
    try:
        started = (await rpc(reader, writer, "login_start", account="anthropic:work", remote=True))["result"]
        url = _redirect(started["authorize_url"], code="synthetic-code")
        accepted = await rpc(reader, writer, "login_complete", login_id=started["login_id"], callback_url=url)
        assert accepted["result"] == {"state": "pending"}
        again = await rpc(reader, writer, "login_start", account="anthropic:work", remote=True)
        assert again.get("error") == {
            "code": -32005, "message": "login is already pending", "data": {"code": "login_in_progress"},
        }
        release.set()
        assert await _settled(server, started["login_id"]) == {"state": "succeeded"}
    finally:
        release.set()
        await close_serve(server, writer)
    assert len(endpoint) == 1


async def test_close_during_a_replacing_start_creates_no_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    broker = LoginBroker(home)
    try:
        first = await broker.start("anthropic", "work")
        replacing = asyncio.create_task(broker.start("anthropic", "work"))
        await asyncio.sleep(0)
        # the replacing start is inside its stop of the first attempt
        assert first.operation.phase == "cancelled" and first.pending
        await await_or_fail(broker.close(), what="broker close")
        with pytest.raises(AccountLockBusyError):
            await await_or_fail(replacing, what="replacing start")
        assert broker._attempts == {}
        lock = AccountStore(account_home(home)).provider_login_lock("anthropic")
        await asyncio.to_thread(lock.__enter__)
        await asyncio.to_thread(lock.__exit__, None, None, None)
    finally:
        await broker.close()
    assert endpoint == []


async def test_a_login_held_by_another_process_is_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    holder = context.Process(
        target=hold_provider_login_lock, args=(str(account_home(home)), "anthropic", ready, release),
    )
    holder.start()
    try:
        wait_ready(ready, what="CLI login lock holder")
        server, reader, writer, _ = await _serve(home)
        try:
            busy = await rpc(reader, writer, "login_start", account="anthropic:work", remote=True)
            assert busy.get("error") == {
                "code": -32005, "message": "login is already pending", "data": {"code": "login_in_progress"},
            }
            assert not [item for item in server.login_broker._attempts.values() if item.pending]
        finally:
            await close_serve(server, writer)
    finally:
        release.set()
        await asyncio.to_thread(holder.join, hang_guard(10))
    assert holder.exitcode == 0


async def test_a_remote_attempt_survives_the_connection_that_started_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    closed = asyncio.Event()
    real_close = server_login.Logins.close

    async def close(self) -> None:
        await real_close(self)
        closed.set()

    monkeypatch.setattr(server_login.Logins, "close", close)
    server, reader, writer, _ = await _serve(home)
    later = None
    try:
        started = (await rpc(reader, writer, "login_start", account="anthropic:work", remote=True))["result"]
        writer.close()
        await await_or_fail(closed.wait(), what="the first connection closes its logins")
        later_reader, later = await _connection(server)
        url = _redirect(started["authorize_url"], code="synthetic-code")
        reply = await rpc(later_reader, later, "login_complete", login_id=started["login_id"], callback_url=url)
        assert reply.get("result") == {"state": "pending"}, reply
        assert await _settled(server, started["login_id"]) == {"state": "succeeded"}
    finally:
        await close_serve(server, *(item for item in (writer, later) if item is not None))
    assert "anthropic:work" not in await asyncio.to_thread(_login_flags, home)


async def test_remote_login_needs_the_feature_and_the_pool_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    server, reader, writer, hello = await _serve(home, features=REMOTE[:3])
    try:
        assert "account_login_remote_v1" not in hello["capabilities"]["features"]
        refused = await rpc(reader, writer, "login_start", account="anthropic:work", remote=True)
        assert refused["error"]["data"] == {"code": "invalid_params"}
        refused = await rpc(reader, writer, "login_complete", login_id="x", callback_url="http://localhost:1/")
        assert refused["error"]["data"] == {"code": "invalid_params"}
    finally:
        await close_serve(server, writer)
    server, reader, writer, hello = await _serve(home)
    try:
        for params in ({"account": "anthropic:missing"}, {"account": "openai:work"}, {"account": "work"},
                       {"account": "anthropic:work", "provider": "codex"}, {"account": "anthropic:work", "remote": False}):
            reply = await rpc(reader, writer, "login_start", **({"remote": True} | params))
            assert reply["error"]["data"] == {"code": "invalid_params"}, params
    finally:
        await close_serve(server, writer)
    assert endpoint == []
    # a home below the pool epoch never offers the feature
    old = await asyncio.to_thread(_home, tmp_path / "old", monkeypatch, epoch=30)
    server, reader, writer, hello = await _serve(old)
    try:
        assert "account_login_remote_v1" not in hello["capabilities"]["features"]
    finally:
        await close_serve(server, writer)


async def test_tui_accounts_login_runs_on_the_broker_and_clears_the_rendered_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: list[str],
) -> None:
    from tests.support.fake_backend import FakeBackend
    from zeta.accounts.session import SessionAccountContext
    from zeta.core.session import SessionManager
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tui.app import TUIApp

    home = await asyncio.to_thread(_home, tmp_path, monkeypatch)
    _auto_callback(monkeypatch)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    try:
        context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
        loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
        loop.manager = manager
        loop.session_metadata = opened.metadata
        loop.account_context = context
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
        opened_urls: list[str] = []

        async def browser(url: str) -> None:
            opened_urls.append(url)

        # test-contract: seam the browser belongs to the user; the login under test is real
        monkeypatch.setattr(app, "_open_login_browser", browser)
        async with owned_app(app):
            # test-contract: seam render the open picker card exactly as the TUI paints it.
            def card() -> str:
                output = StringIO()
                Console(file=output, force_terminal=False, width=120).print(app._picker_card())
                return Text.from_ansi(output.getvalue()).plain

            assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
            assert "login required" in card()
            # test-contract: seam dispatch the login through the real slash command table.
            result = await app._slash_commands.dispatch_async(app, "/accounts login anthropic work")
            assert result.startswith("logged in as anthropic:work"), result
            assert len(opened_urls) == 1 and urlsplit(opened_urls[0]).hostname == "claude.ai"
            assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
            rendered = card()
            assert rendered.count("login required") == 1, rendered  # codex:work only
    finally:
        await asyncio.to_thread(opened.store.close)
    assert "anthropic:work" not in await asyncio.to_thread(_login_flags, home)
