from __future__ import annotations

import asyncio
import base64
import json
import multiprocessing
import multiprocessing.queues
import os
import signal

import httpx

from zeta.accounts import AccountCredentials, AccountId, AccountStore
from zeta.codex import CodexCredentialDriver
from zeta.oauth import OAuthTokens


def crash_logout(home: str, account: AccountId, point: str) -> None:
    store = AccountStore(home)
    if point in {"before-commit", "after-commit"}:
        original = AccountStore._write_registry

        def crash(self: AccountStore, home_fd: int, value: dict[str, object]) -> None:
            if point == "after-commit":
                original(self, home_fd, value)
            os.kill(os.getpid(), signal.SIGKILL)

        AccountStore._write_registry = crash
    elif point == "partway-cleanup":
        import zeta.accounts.logout as logout_module

        def crash(directory_fd: int, allowed: set[str]) -> None:
            if "oauth.json" in allowed:
                os.unlink("oauth.json", dir_fd=directory_fd)
                os.kill(os.getpid(), signal.SIGKILL)
            logout_module._remove_directory_files(directory_fd, allowed)

        logout_module._remove_directory_files = crash
    store.logout(account, sessions_root=store.home / "sessions")


def hold_provider_login_lock(
    home: str,
    provider: str,
    ready: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
) -> None:
    with AccountStore(home).provider_login_lock(provider):
        ready.set()
        if not release.wait(timeout=10):
            raise TimeoutError("provider login lock was not released within 10 seconds")


def hold_account_credential_lock(
    home: str,
    account: AccountId,
    ready: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
) -> None:
    with AccountStore(home).credential_guard(account):
        ready.set()
        if not release.wait(timeout=10):
            raise TimeoutError("credential lock was not released within 10 seconds")


def jwt_token(claims: dict[str, object]) -> str:
    def segment(value: dict[str, object]) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")

    return ".".join((segment({"alg": "none"}), segment(claims), "signature"))


def holder_refreshed_token() -> str:
    return jwt_token(
        {
            "exp": 4_000_000_000,
            "https://api.openai.com/auth": {"chatgpt_account_id": "holder"},
        }
    )


def refresh_for_turn_holder(
    home: str,
    started: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
    done: multiprocessing.synchronize.Event,
    result: multiprocessing.queues.Queue,
    release_bound: float,
) -> None:
    # Lives here, not in the test file: a spawn child imports its target's module,
    # and the parent's bound on reaching refresh covers that import on slow runners.
    # The turn's virtual clock decides when this production-bound refresh ends.
    credential = AccountCredentials(
        AccountStore(home), AccountId("codex", "work"), CodexCredentialDriver()
    )

    async def refresh(*_args: object) -> OAuthTokens:
        started.set()
        if not await asyncio.to_thread(release.wait, release_bound):
            raise TimeoutError("holder refresh was not released")
        return OAuthTokens(holder_refreshed_token(), "holder-refresh", 4_000_000_000)

    credential.refresh = refresh  # type: ignore[method-assign]

    async def access() -> str:
        async with httpx.AsyncClient() as client:
            return await credential.access_token(client)

    try:
        result.put(("ok", asyncio.run(access())))
    except Exception as exc:  # noqa: BLE001 - return child failure to the parent
        result.put(("error", type(exc).__name__, str(exc)))
    finally:
        done.set()
