from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from tests.support.storage_homes import initialize_storage_home
from zeta._unix_permissions import UnsafeDirectory
from zeta.accounts import AccountCredentialLockTimeoutError, AccountError, AccountId
from zeta.oauth import OAuthTokens, ProviderLoginRequiredError
from zeta.providers.codex import CodexBackend
from zeta.server.runtime import ServerRuntime


@pytest.mark.parametrize(
    ("alias", "other_provider", "shared", "retirement"),
    [
        pytest.param("same", "codex", True, None, id="same-path"),
        pytest.param("relative", "codex", True, None, id="relative-absolute"),
        pytest.param("ancestor", "codex", True, None, id="symlinked-ancestor"),
        pytest.param("different", "codex", False, None, id="different-homes"),
        pytest.param("same", "claude", True, None, id="two-providers"),
        pytest.param("same", "codex", True, "replace", id="backend-replace"),
        pytest.param("same", "codex", True, "failure", id="backend-failure"),
    ],
)
@pytest.mark.asyncio
async def test_account_home_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias, other_provider, shared, retirement
):
    monkeypatch.delenv("ZETA_ACCOUNT_HOME", raising=False)
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    monkeypatch.delenv("ZETA_ALLOW_API_KEY", raising=False)
    home = tmp_path / "parent" / "home"
    other = tmp_path / "other"
    home.parent.mkdir(mode=0o700)
    for path in (home, other):
        await asyncio.to_thread(initialize_storage_home, path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "link").symlink_to(home.parent, target_is_directory=True)
    alternate = {
        "same": home,
        "relative": Path("parent/home"),
        "ancestor": tmp_path / "link" / "home",
        "different": other,
    }[alias]
    runtime = await asyncio.to_thread(ServerRuntime, home, provider="codex")
    account = AccountId("codex", "work")
    first, _ = await asyncio.to_thread(
        runtime._build_backend, "codex", None, home, account=account
    )
    try:
        if alias == "ancestor":
            with pytest.raises(UnsafeDirectory, match=r"\(symlink\): .*/link: symlink owned by uid"):
                await asyncio.to_thread(runtime.sibling()._build_backend, "codex", None, alternate, account=account)
            return
        second, _ = await asyncio.to_thread(
            runtime.sibling()._build_backend, other_provider, None, alternate,
            account=AccountId("anthropic" if other_provider == "claude" else "codex", "work"),
        )
        try:
            assert (first.token_store.store is second.token_store.store) is shared, (
                "provider backends in one runtime must share the store for the same physical home"
            )
            if retirement:
                await _close_with_refresh(runtime, home, first, second, retirement)
        finally:
            await second.aclose()
    finally:
        await first.aclose()
        await runtime.close()
        if hasattr(runtime, "account_homes"):
            await runtime.account_homes.close()


async def _close_with_refresh(runtime, home, first, second, retirement):
    root_loop = asyncio.get_running_loop()
    worker_ready = root_loop.create_future()
    order: list[str] = []
    await asyncio.to_thread(first.token_store.save, OAuthTokens("old-access", "old-refresh", 1))

    async def run_refresh():
        worker_loop = asyncio.get_running_loop()
        release = asyncio.Event()

        async def exchange(_request):
            root_loop.call_soon_threadsafe(worker_ready.set_result, (worker_loop, release))
            await asyncio.wait_for(release.wait(), 10)
            order.append("exchange returned")
            return httpx.Response(200, json={
                "access_token": "new-access", "refresh_token": "new-refresh", "expires_in": 3600,
            })

        first.token_store._driver.token_url = "https://refresh.test/token"
        async with httpx.AsyncClient(transport=httpx.MockTransport(exchange)) as client:
            backend = CodexBackend(client=client, token_store=first.token_store)
            attempt = backend.create_attempt([], [])
            try:
                await attempt.refresh_auth()
            finally:
                await attempt.aclose()
                await backend.aclose()
        order.append("refresh joined")

    worker = asyncio.create_task(
        asyncio.to_thread(asyncio.run, run_refresh()) if retirement == "failure" else run_refresh()
    )
    close = None
    try:
        loop, release = await asyncio.wait_for(asyncio.shield(worker_ready), 10)
        if retirement == "failure":
            with pytest.raises(ProviderLoginRequiredError):
                await asyncio.to_thread(
                    runtime._build_backend, "codex", None, home,
                    account=AccountId("codex", "missing"), require_credentials=True,
                )
        # Retiring either an abandoned or replaced backend must not retire shared credentials.
        await asyncio.wait_for(second.aclose(), 10)
        assert order == []
        homes = runtime.account_homes
        close = asyncio.Task(homes.close(), loop=root_loop, eager_start=True)
        with pytest.raises(AccountError, match="account home is closing"):
            await asyncio.to_thread(homes.open, home)
        assert not close.done(), "root close must join admitted refresh work"
        close.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(close, 10)
        close = asyncio.Task(homes.close(), loop=root_loop, eager_start=True)
        assert not close.done(), "a cancelled close waiter must not drop the drain"
    finally:
        if worker_ready.done() and not worker_ready.cancelled():
            loop, release = worker_ready.result()
            loop.call_soon_threadsafe(release.set)
        await asyncio.wait_for(worker, 10)
        if close is not None:
            await asyncio.wait_for(close, 10)
    await runtime.account_homes.close()
    assert order == ["exchange returned", "refresh joined"]
    persisted = await asyncio.wait_for(asyncio.to_thread(first.token_store.read), 10)
    assert persisted is not None and persisted.refresh_token == "new-refresh"


@pytest.mark.asyncio
async def test_account_home_rejects_unverified_directory(tmp_path: Path):
    from zeta.accounts.home import AccountHomes

    home = tmp_path / "home"
    other = tmp_path / "other"
    for path in (home, other):
        await asyncio.to_thread(initialize_storage_home, path)
    homes = AccountHomes()
    try:
        bound = await asyncio.to_thread(homes.open, home)
        home.rename(tmp_path / "moved")
        home.symlink_to(other, target_is_directory=True)
        with pytest.raises(UnsafeDirectory, match="symlink"):
            await asyncio.to_thread(homes.open, home)
        home.unlink()
        other.rename(home)
        with pytest.raises(AccountError, match="account home directory was replaced"):
            await asyncio.to_thread(bound.store.list_display)

        def enter_timed_guard():
            with bound.store.lifecycle_guard(AccountId("codex", "work"), timeout=0.1):
                pytest.fail("timed guard admitted a replaced account home")

        with pytest.raises(AccountError) as error:
            await asyncio.to_thread(enter_timed_guard)
        assert not isinstance(error.value, AccountCredentialLockTimeoutError), str(error.value)
        assert str(error.value) == "account home directory was replaced"
        assert await asyncio.to_thread(homes.open, home) is not bound
    finally:
        await homes.close()
