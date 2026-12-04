"""The account home owns OAuth refresh + durable publish; waiters only observe it."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest

from tests.support.owned import await_or_fail
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import AccountError, AccountId
from zeta.accounts.home import AccountHome, AccountHomes, keep_request_admission
from zeta.accounts.store import AccountCredentials
from zeta.codex import CodexHTTPError
from zeta.core.abort import AbortSignal
from zeta.oauth import OAuthTokens
from zeta.providers.codex import CodexBackend
from zeta.tools import _web_clients
from zeta.tools.websearch import codex as websearch_codex

ACCOUNT = AccountId("codex", "work")
TOKEN_URL = "https://refresh.test/token"
_REAL_CLIENT = httpx.AsyncClient


@dataclass
class Home:
    """One root's homes plus a gated OAuth endpoint that counts exchanges per loop."""

    path: Path
    homes: AccountHomes
    bound: AccountHome
    root: asyncio.AbstractEventLoop
    status: int = 200
    gate: threading.Semaphore = field(default_factory=lambda: threading.Semaphore(0))
    sent: asyncio.Queue[int] = field(default_factory=asyncio.Queue)
    exchanges: list[asyncio.AbstractEventLoop] = field(default_factory=list)
    order: list[str] = field(default_factory=list)

    def adapter(self, bound: AccountHome | None = None) -> AccountCredentials:
        credentials = (bound or self.bound).credentials("codex", ACCOUNT)
        credentials._driver.token_url = TOKEN_URL  # type: ignore[attr-defined]
        return credentials

    def client(self) -> httpx.AsyncClient:
        return _REAL_CLIENT(transport=httpx.MockTransport(self.exchange))

    async def exchange(self, request: httpx.Request) -> httpx.Response:
        assert b"grant_type=refresh_token" in request.content
        self.exchanges.append(asyncio.get_running_loop())
        number = len(self.exchanges)
        self.root.call_soon_threadsafe(self.sent.put_nowait, number)
        released = await asyncio.to_thread(self.gate.acquire, timeout=10)
        assert released, "test never released the OAuth exchange"
        self.order.append("exchange returned")
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "server_error"})
        return httpx.Response(200, json={
            "access_token": f"new-access-{number}",
            "refresh_token": f"new-refresh-{number}",
            "expires_in": 3600,
        })

    def allow(self, exchanges: int = 1) -> None:
        self.gate.release(exchanges)

    async def next_exchange(self) -> int:
        return await await_or_fail(self.sent.get(), what="OAuth exchange sent")

    async def durable(self) -> str:
        tokens = await await_or_fail(
            asyncio.to_thread(self.adapter().read, lock_timeout=10), what="durable read"
        )
        assert tokens is not None
        return tokens.refresh_token


async def own_client(
    home: Home, credentials: AccountCredentials | None = None, *, force: bool = False
) -> str:
    """Usage, CLI, and probe callers: the refresh runs on the caller's client."""

    credentials = credentials or home.adapter()
    async with home.client() as client:
        if force:  # a 401 retry refreshes even a token that looks valid
            return await credentials.refresh_token(client)
        return await credentials.access_token(client, lock_timeout=10)


def closing(home: Home) -> tuple[asyncio.Task[None], int]:
    """Start final close; report how many in-flight refreshes its stop snapshot must join."""

    draining = home.homes.begin_stop(close_request_admission=keep_request_admission).pending_count
    close = asyncio.create_task(home.homes.close())
    close.add_done_callback(lambda _done: home.order.append("home closed"))
    return close, draining


async def lent_client(home: Home, credentials: AccountCredentials | None = None) -> str:
    """Provider turns: the refresh runs on its own borrow of the backend's lease."""

    async with home.client() as client:
        backend = CodexBackend(client=client, token_store=credentials or home.adapter())
        attempt = backend.create_attempt([], [])
        try:
            return await attempt.refresh_auth()
        finally:
            await attempt.aclose()
            await backend.aclose()


def on_thread_loop(home: Home, waiter: Callable[[Home], Awaitable[str]]) -> asyncio.Task[str]:
    """TUI and serve usage sweeps run on their own loop in a worker thread."""

    return asyncio.create_task(asyncio.to_thread(asyncio.run, waiter(home)))


async def cancelled(task: asyncio.Task[str]) -> str:
    task.cancel()
    try:
        return await await_or_fail(task, what="cancelled waiter")
    except asyncio.CancelledError:
        return "cancelled"


async def outcome(task: asyncio.Task[str]) -> str:
    try:
        return await await_or_fail(task, what="waiter")
    except asyncio.CancelledError:
        return "cancelled"
    except CodexHTTPError:
        return "refresh failed"
    except AccountError as exc:
        return str(exc)


async def waiter_cancelled_before(home: Home) -> dict[str, object]:
    holder = ExitStack()
    await asyncio.to_thread(holder.enter_context, home.bound.store.lifecycle_guard(ACCOUNT))
    try:
        waiter = asyncio.create_task(own_client(home))
        for _ in range(3):
            await asyncio.sleep(0)
        before = await cancelled(waiter)
    finally:
        await asyncio.to_thread(holder.close)
    assert home.exchanges == [], "a waiter cancelled before refresh must not start one"
    home.allow()
    return {"waiters": (before, await outcome(asyncio.create_task(own_client(home))))}


async def waiter_cancelled_during(home: Home) -> dict[str, object]:
    waiter = asyncio.create_task(own_client(home))
    await home.next_exchange()
    waiter.cancel()
    await asyncio.sleep(0)
    held = not waiter.done()
    home.allow()
    return {"waiters": (await outcome(waiter),), "caller held its client": held}


async def lent_waiter_cancelled_during(home: Home) -> dict[str, object]:
    waiter = asyncio.create_task(lent_client(home))
    await home.next_exchange()
    result = await cancelled(waiter)
    assert home.order == [], "the provider caller returned before the refresh it lent to"
    home.allow()
    return {"waiters": (result,)}


async def waiter_cancelled_after(home: Home) -> dict[str, object]:
    starter = asyncio.create_task(lent_client(home))
    await home.next_exchange()
    joined = asyncio.create_task(own_client(home))
    await asyncio.sleep(0)
    async with home.homes._refreshes.reserve(home.bound.store, ACCOUNT) as task:
        assert task is not None
        # Cancel the joined waiter after the refresh settled but before it resumes.
        task.add_done_callback(lambda _done: joined.cancel())
    home.allow()
    return {"waiters": (await outcome(starter), await outcome(joined))}


async def backend_close(home: Home) -> dict[str, object]:
    async with home.client() as client:
        backend = CodexBackend(client=client, token_store=home.adapter())
        attempt = backend.create_attempt([], [])
        waiter = asyncio.create_task(attempt.refresh_auth())
        await home.next_exchange()
        backend_closed = asyncio.create_task(backend.aclose())
        await asyncio.sleep(0)
        assert not backend_closed.done(), "backend close must wait for the refresh borrow"
        waited = await cancelled(waiter)
        home.allow()
        await await_or_fail(backend_closed, what="backend close")
        # The refresh released the account lock before its transport borrow.
        at_close = await await_or_fail(
            asyncio.to_thread(home.adapter().read, lock_timeout=0), what="read at close"
        )
        await attempt.aclose()
    after = await outcome(asyncio.create_task(own_client(home)))
    assert at_close is not None
    return {"waiters": (waited, after), "read at backend close": at_close.refresh_token}


async def server_stop(home: Home) -> dict[str, object]:
    sweep = on_thread_loop(home, own_client)
    await home.next_exchange()
    close, draining = closing(home)
    home.allow()
    await await_or_fail(close, what="home close")
    result = await outcome(sweep)
    return {"waiters": (result,), "draining": draining, "order": tuple(home.order)}


async def refresh_after_stop(home: Home) -> dict[str, object]:
    home.homes.begin_stop(close_request_admission=keep_request_admission)
    home.allow(2)  # lets an unowned refresh finish, so the old base fails at the assertion
    return {"waiters": (await outcome(asyncio.create_task(lent_client(home))),
                        await outcome(asyncio.create_task(own_client(home))))}


async def aliased_adapters(home: Home) -> dict[str, object]:
    alias = home.path.parent.parent / "alias"
    alias.symlink_to(home.path.parent, target_is_directory=True)
    other = await asyncio.to_thread(home.homes.open, alias / home.path.name)
    first = asyncio.create_task(own_client(home, home.adapter(), force=True))
    await home.next_exchange()
    second = asyncio.create_task(own_client(home, home.adapter(other), force=True))
    await asyncio.sleep(0)
    home.allow(2)
    return {"waiters": (await outcome(first), await outcome(second))}


async def simultaneous_adapters(home: Home) -> dict[str, object]:
    first = asyncio.create_task(own_client(home, home.adapter(), force=True))
    second = asyncio.create_task(own_client(home, home.adapter(), force=True))
    try:
        await home.next_exchange()
    finally:
        home.allow(2)
        results = (await outcome(first), await outcome(second))
    return {"waiters": results, "exchanges": len(home.exchanges)}


async def durable_generation(home: Home, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    credentials = home.adapter()
    guard = credentials._async_guard
    waiting = asyncio.Event()
    published = asyncio.Event()

    @asynccontextmanager
    async def after_publication(*, registry: bool, timeout: float):
        waiting.set()
        await await_or_fail(published.wait(), what="external token publication")
        async with guard(registry=registry, timeout=timeout) as home_fd:
            yield home_fd

    # test-contract: seam place an external publication between the snapshot and guard
    monkeypatch.setattr(credentials, "_async_guard", after_publication)
    waiter = asyncio.create_task(own_client(home, credentials, force=True))
    try:
        await await_or_fail(waiting.wait(), what="refresh reaching credential guard")
        await asyncio.to_thread(
            home.adapter().save, OAuthTokens("external-access", "external-refresh", 4_000_000_000)
        )
    finally:
        published.set()
        home.allow()  # let a redundant base exchange finish, then assert on the result
        result = await outcome(waiter)
    return {"waiters": (result,), "durable refresh token": await home.durable()}


async def two_loops(home: Home, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    credentials = home.adapter()
    guard = credentials._async_guard
    published = asyncio.Event()
    settle = asyncio.Event()

    @asynccontextmanager
    async def pause_after_release(*, registry: bool, timeout: float):
        async with guard(registry=registry, timeout=timeout) as home_fd:
            yield home_fd
        published.set()
        await await_or_fail(settle.wait(), what="first loop settling")

    # test-contract: seam keep the first task live after releasing its filesystem guard
    monkeypatch.setattr(credentials, "_async_guard", pause_after_release)
    turn = asyncio.create_task(lent_client(home, credentials))
    try:
        await home.next_exchange()
        home.allow()
        await await_or_fail(published.wait(), what="first loop publishing")
        # The first task is still live, but this loop sees the new generation.
        sweep = on_thread_loop(home, lambda h: own_client(h, force=True))
        await home.next_exchange()
        close, draining = closing(home)
    finally:
        settle.set()
        home.allow(2)
    await await_or_fail(close, what="home close")
    return {"waiters": (await outcome(turn), await outcome(sweep)),
            "loops": len(set(home.exchanges)), "draining": draining, "order": tuple(home.order)}


async def refresh_failure(home: Home, caplog: pytest.LogCaptureFixture) -> dict[str, object]:
    home.status = 500
    starter = asyncio.create_task(lent_client(home))
    await home.next_exchange()
    joined = asyncio.create_task(lent_client(home))
    await asyncio.sleep(0)
    first = await cancelled(starter)
    home.allow()
    second = await outcome(joined)
    await asyncio.sleep(0)
    failures = [r for r in caplog.records if "credential refresh failed" in r.getMessage()]
    shielded = [r for r in caplog.records if "shielded" in r.getMessage()]
    return {"waiters": (first, second), "failure logs": len(failures), "shield logs": len(shielded)}


async def rotated_token(home: Home) -> dict[str, object]:
    waiter = asyncio.create_task(own_client(home))
    await home.next_exchange()
    # This reader waits for the refresh's account lock; it must never see the old token.
    reader = asyncio.create_task(home.durable())
    await asyncio.sleep(0)
    home.allow()
    read = await await_or_fail(reader, what="locked reader")
    return {"waiters": (await outcome(waiter),), "read at lock release": read}


async def websearch_deadline(home: Home, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    monkeypatch.setattr(
        _web_clients.httpx, "AsyncClient", lambda **kwargs: _REAL_CLIENT(
            **kwargs, transport=httpx.MockTransport(home.exchange)
        )
    )
    clients = _web_clients.SessionWebClients()
    try:
        search = asyncio.create_task(websearch_codex.search(
            "zeta", AbortSignal(), account=ACCOUNT, home=home.path,
            account_runtime=home.bound, web_clients=clients,
        ))
        await home.next_exchange()
        result = await cancelled(search)
        assert home.order == [], "a search deadline must not wait for the refresh"
        clients_closed = asyncio.create_task(clients.close())
        await asyncio.sleep(0)
        assert not clients_closed.done(), "web clients must stay open for the refresh"
        home.allow()
        await await_or_fail(clients_closed, what="web clients close")
    finally:
        home.allow(2)
        await clients.close()
    return {"waiters": (result,)}


ROWS = {
    "waiter-cancelled-before": (waiter_cancelled_before, 1, {
        "waiters": ("cancelled", "new-access-1")}),
    "waiter-cancelled-during": (waiter_cancelled_during, 1, {
        "waiters": ("cancelled",), "caller held its client": True}),
    "lent-waiter-cancelled-during": (lent_waiter_cancelled_during, 1, {
        "waiters": ("cancelled",)}),
    "waiter-cancelled-after": (waiter_cancelled_after, 1, {
        "waiters": ("new-access-1", "cancelled")}),
    "backend-close": (backend_close, 1, {
        "waiters": ("cancelled", "new-access-1"), "read at backend close": "new-refresh-1"}),
    "server-stop": (server_stop, 1, {
        "waiters": ("new-access-1",), "draining": 1,
        "order": ("exchange returned", "home closed")}),
    "refresh-after-stop": (refresh_after_stop, 0, {
        "waiters": ("account home is closing", "account home is closing")}),
    "two-aliased-adapters": (aliased_adapters, 1, {
        "waiters": ("new-access-1", "new-access-1")}),
    "simultaneous-adapters": (simultaneous_adapters, 1, {
        "waiters": ("new-access-1", "new-access-1"), "exchanges": 1}),
    "durable-generation": (durable_generation, 0, {
        "waiters": ("external-access",), "durable refresh token": "external-refresh"}),
    "two-loops": (two_loops, 2, {
        "waiters": ("new-access-1", "new-access-2"), "loops": 2, "draining": 2,
        "order": ("exchange returned", "exchange returned", "home closed")}),
    "refresh-failure": (refresh_failure, 1, {
        "waiters": ("cancelled", "refresh failed"), "failure logs": 1, "shield logs": 0}),
    "rotated-token": (rotated_token, 1, {
        "waiters": ("new-access-1",), "read at lock release": "new-refresh-1"}),
    "websearch-deadline": (websearch_deadline, 1, {"waiters": ("cancelled",)}),
}


@pytest.mark.parametrize("row", ROWS, ids=list(ROWS))
@pytest.mark.asyncio
async def test_account_home_owns_refresh_and_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, row: str
) -> None:
    scenario, refreshes, expected = ROWS[row]
    caplog.set_level(logging.INFO)
    path = tmp_path / "parent" / "home"
    await asyncio.to_thread(initialize_storage_home, path)
    homes = AccountHomes()
    home = Home(path, homes, await asyncio.to_thread(homes.open, path), asyncio.get_running_loop())
    await asyncio.to_thread(home.adapter().save, OAuthTokens("old-access", "old-refresh", 1))
    extra = {
        "refresh_failure": (caplog,), "websearch_deadline": (monkeypatch,),
        "durable_generation": (monkeypatch,), "two_loops": (monkeypatch,),
    }
    try:
        observed = await scenario(home, *extra.get(scenario.__name__, ()))
        # Only the root's final close drains; every refresh above settled on its own.
        await await_or_fail(homes.close(), what="final home close")
    finally:
        home.allow(4)
        await homes.close()

    assert observed == expected
    assert len(home.exchanges) == refreshes, "one refresh per (home runtime, loop, account)"
    assert home.order.count("exchange returned") == refreshes, "no refresh was interrupted"
    if refreshes and home.status == 200:
        assert await home.durable() == f"new-refresh-{refreshes}", "rotated token is durable"
    else:
        assert await home.durable() == expected.get("durable refresh token", "old-refresh")


def test_publication_deadline_does_not_join_daemon_or_accept_late_token(tmp_path, monkeypatch):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = AccountCredentials._write
    synthetic = OAuthTokens("expired", "fake-refresh", 1)
    rotated = OAuthTokens("late-access", "late-refresh", 4_000_000_000)
    path = tmp_path / "home"
    initialize_storage_home(path)

    def block_publication(credentials, fd, tokens):
        entered.set()
        try:
            assert release.wait(timeout=5), "test must release the fake disk"
            return original(credentials, fd, tokens)
        finally:
            finished.set()

    async def provider_refresh(self, token, client):
        assert token == synthetic.refresh_token
        return rotated

    async def run(homes):
        bound = await asyncio.to_thread(homes.open, path)
        credentials = bound.credentials("codex", ACCOUNT)
        await asyncio.to_thread(credentials.save, synthetic)
        # test-contract: seam make only rotated credential publication block.
        monkeypatch.setattr(AccountCredentials, "_write", block_publication)
        monkeypatch.setattr(AccountCredentials, "refresh", provider_refresh)
        async with _REAL_CLIENT(transport=httpx.MockTransport(lambda _: pytest.fail("network"))) as client:
            @asynccontextmanager
            async def borrow():
                yield client

            with pytest.raises(AccountError, match="token save result unknown; re-login required"):
                await await_or_fail(credentials.access_existing_attempt(client, borrow()), what="save deadline")
        await await_or_fail(homes.close(), what="logical receipt joins without the daemon")
        return credentials

    from zeta.accounts import store as account_store

    # test-contract: seam shorten this fake attempt's admitted deadline.
    monkeypatch.setattr(account_store, "OAUTH_REFRESH_TIMEOUT_SECONDS", 0.3)
    homes = AccountHomes()
    try:
        credentials = asyncio.run(run(homes))
        assert entered.is_set()
        assert not finished.is_set(), "asyncio.run joined a blocked credential write"
    finally:
        release.set()
    assert finished.wait(timeout=5)
    assert credentials.read(lock_timeout=5) == rotated

    async def refuse_late_token():
        async with _REAL_CLIENT(transport=httpx.MockTransport(lambda _: pytest.fail("network"))) as client:
            with pytest.raises(credentials.auth_error_type, match="log in first"):
                await credentials.access_existing_token(client)

    asyncio.run(refuse_late_token())


@pytest.mark.asyncio
@pytest.mark.parametrize(("stage", "replaced"), [
    ("create", False), ("file-fsync", False), ("rename", False),
    ("directory-fsync", True), ("verify", True), ("notify", True),
])
async def test_credential_fault_never_returns_unverified_attempt(tmp_path, monkeypatch, stage, replaced):
    import os
    import stat

    from zeta.accounts import publication, store

    path = tmp_path / "home"
    initialize_storage_home(path)
    original = OAuthTokens("expired", "old-refresh", 1)
    rotated = OAuthTokens("not-returned", "new-refresh", 4_000_000_000)
    hits = []
    homes = AccountHomes()

    def fail(callback, trigger=lambda *a, **kw: True):
        def call(*args, **kwargs):
            if threading.current_thread().name == "credential-publication" and trigger(*args, **kwargs):
                hits.append(stage)
                raise OSError("synthetic persistence failure")
            return callback(*args, **kwargs)
        return call

    async def refresh(self, token, client):
        assert token == original.refresh_token
        return rotated

    try:
        home = await asyncio.to_thread(homes.open, path)
        credentials = home.credentials("codex", ACCOUNT)
        await asyncio.to_thread(credentials.save, original)
        with monkeypatch.context() as faults:
            # test-contract: seam inject specific filesystem and publication completion failures.
            faults.setattr(AccountCredentials, "refresh", refresh)
            if stage == "create":
                faults.setattr(publication, "open_session_file", fail(publication.open_session_file, lambda fd, name, flags: flags & os.O_EXCL))
            elif stage == "file-fsync":
                faults.setattr(os, "fsync", fail(os.fsync, lambda fd: stat.S_ISREG(os.fstat(fd).st_mode)))
            elif stage == "rename":
                faults.setattr(os, "replace", fail(os.replace, lambda src, dest, **kw: dest == "oauth.json"))
            elif stage == "directory-fsync":
                # test-contract: seam fail the canonical file directory sync.
                faults.setattr(store, "_fsync_directory", fail(store._fsync_directory))
            elif stage == "verify":
                # test-contract: seam fail the post-rename verification.
                faults.setattr(store, "_verify_tokens", fail(store._verify_tokens))
            else:
                # test-contract: seam fail cache notification after durability.
                faults.setattr(type(credentials.store), "_credentials_changed", fail(type(credentials.store)._credentials_changed))

            async with _REAL_CLIENT(transport=httpx.MockTransport(lambda _: pytest.fail("network"))) as client:
                @asynccontextmanager
                async def borrow():
                    yield client

                with pytest.raises((AccountError, OSError)):
                    await await_or_fail(credentials.access_existing_attempt(client, borrow()), what="publication fault")
                with pytest.raises(credentials.auth_error_type, match="log in first"):
                    await await_or_fail(credentials.access_existing_attempt(client, borrow()), what="quarantine")
        assert hits == [stage], "no publication retry or second owner may write"
        assert await await_or_fail(asyncio.to_thread(credentials.read), what="read canonical credentials") == (rotated if replaced else original)
        assert not list(path.rglob(".oauth.json.*.tmp"))
    finally:
        await homes.close()
