"""One Codex side call (hosted search, image generation) across the home's Codex accounts.

The side call owns account choice, the token, the request, and usage-limit recording.
It never changes a session pin: a usage limit only moves this one call to the next
Codex account with headroom, and the recorded limit holds the account for later calls.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx

from ..accounts import AccountId, AccountStore
from ..accounts.exhaustion import classify_subscription_limit
from ..accounts.home import AccountHome
from ..accounts.status import failover_target_blocked, pick_child_account
from ..accounts.store import (
    AccountCredentials,
    credential_wait_timeout_seconds,
    refresh_client_borrow,
)
from ..accounts.usage import record_usage_snapshot
from ..codex import CODEX_API_URL, CodexHTTPError
from ..core.session import account_home
from ..telemetry.facts import Kind, OperationOutcome, ProviderTerminal, Result
from ..telemetry.final_body import observe_final_body
from ..telemetry.operation import OperationHandle
from ._web_clients import SessionWebClients

_MAX_ERROR_BODY = 64 * 1024
Reason = Literal["timeout", "transport", "status", "limited"]


class CodexSideCallError(Exception):
    """No usable reply; each tool words ``reason`` for its own result."""

    def __init__(
        self,
        reason: Reason,
        message: str = "",
        *,
        account: AccountId | None = None,
        status: int | None = None,
        body: bytes = b"",
    ) -> None:
        super().__init__(message or reason)
        self.reason = reason
        self.account = account
        self.status = status
        self.body = body


@dataclass(frozen=True)
class CodexAccounts:
    """The home's Codex accounts, with the session's own Codex pin (if any) tried first."""

    runtime: AccountHome
    preferred: AccountId | None = None

    @classmethod
    def of(
        cls,
        *,
        account: AccountId | None = None,
        home: Path | None = None,
        account_runtime: AccountHome | None = None,
    ) -> CodexAccounts:
        """Take the ``SessionAccountContext.backend_kwargs("codex")`` keys."""
        if account_runtime is None:
            account_runtime = AccountHome(AccountStore(account_home(home)))
        return cls(account_runtime, account)


async def post[T](
    accounts: CodexAccounts,
    web_clients: SessionWebClients,
    body: bytes,
    *,
    read: Callable[[httpx.Response], Awaitable[T]],
    timeout: float,
    deadline: float,
    serializer_version: str,
    adapter: str,
    model: str,
) -> T:
    """POST ``body`` to Codex and return ``read(response)`` of the first 2xx reply.

    A verified usage limit is recorded and the same body goes to the next Codex account
    with headroom; ``limited`` is raised when none is left. ``deadline`` covers every
    account. Errors raised by ``read`` pass through unchanged.
    """
    client_timeout = httpx.Timeout(timeout)
    attempt: OperationHandle | None = None
    attempt_result, terminal = Result.FAILED, ProviderTerminal.FAILED

    def bind_attempt(operation: OperationHandle) -> None:
        nonlocal attempt
        attempt = operation

    def finish_attempt() -> None:
        nonlocal attempt
        if attempt is not None:
            attempt.finish(OperationOutcome(Kind.ATTEMPT, attempt_result, terminal_code=terminal))
            attempt = None

    tried: list[AccountId] = []
    try:
        async with asyncio.timeout(deadline):
            while True:
                account = await asyncio.to_thread(_next_account, accounts, tried)
                if account is None:
                    raise await asyncio.to_thread(_all_limited, accounts.runtime.store)
                tried.append(account)
                store = await asyncio.to_thread(accounts.runtime.credentials, "codex", account)
                attempt_result, terminal = Result.FAILED, ProviderTerminal.FAILED
                # The account home owns any OAuth refresh on its own client borrow.
                async with web_clients.codex(client_timeout) as client:
                    with refresh_client_borrow(client, web_clients.codex(client_timeout)):
                        token = await store.access_token(
                            client, lock_timeout=credential_wait_timeout_seconds()
                        )
                headers = {**store.auth_headers(token), "content-type": "application/json"}
                # The body-only side-call class; no new receiver fact value.
                observe_final_body(
                    body,
                    endpoint_class="websearch",
                    serializer_version=serializer_version,
                    adapter=adapter, provider="codex", model=model,
                    on_body_only_attempt=bind_attempt,
                    logical_owner_class="model_tool",
                )
                async with web_clients.codex(client_timeout) as client, client.stream(
                    "POST", CODEX_API_URL, headers=headers, content=body
                ) as response:
                    if response.status_code >= 400:
                        terminal = ProviderTerminal.UPSTREAM_STATUS
                        error = await _http_failure(response, store)
                        if error is None:
                            finish_attempt()
                            continue
                        raise error
                    value = await read(response)
                attempt_result, terminal = Result.SUCCESS, ProviderTerminal.SUCCESS
                return value
    except asyncio.CancelledError:
        attempt_result, terminal = Result.CANCELLED, ProviderTerminal.CANCELLED
        raise
    except (httpx.TimeoutException, TimeoutError) as exc:
        terminal = ProviderTerminal.TIMEOUT
        raise CodexSideCallError("timeout") from exc
    except httpx.HTTPError as exc:
        terminal = ProviderTerminal.TRANSPORT_ERROR
        raise CodexSideCallError("transport") from exc
    finally:
        finish_attempt()


def _next_account(accounts: CodexAccounts, tried: list[AccountId]) -> AccountId | None:
    """The pin or default first, then the account selection's pick among the rest.

    Held accounts are skipped by the same rule automatic account moves use.
    """
    store = accounts.runtime.store
    now = datetime.now(UTC)
    displays = store.list_display()
    first = store.resolve_account("codex", accounts.preferred)
    if not tried and not failover_target_blocked(displays, first, now):
        return first
    skip = {first, *tried}
    usable = [
        item for item in displays
        if item.account.provider == "codex"
        and item.account not in skip
        and item.available
        and not failover_target_blocked(displays, item.account, now)
    ]
    if not usable:
        return None
    # unknown usage is no reason to skip an account; it only ranks after known headroom
    picked = pick_child_account(first, usable, now, default=store.default("codex"))
    return picked or min((item.account for item in usable), key=str)


def _all_limited(store: AccountStore) -> CodexSideCallError:
    now = datetime.now(UTC)
    resets = [
        until for item in store.list_display()
        if item.account.provider == "codex" and item.usage is not None
        and (until := item.usage.exhausted_until(now)) is not None
    ]
    when = f"; earliest reset {min(resets):%Y-%m-%d %H:%M} UTC" if resets else ""
    return CodexSideCallError("limited", f"all Codex accounts reached their usage limit{when}")


async def _http_failure(
    response: httpx.Response, store: AccountCredentials
) -> CodexSideCallError | None:
    """The error for a failed reply, or None after recording a verified usage limit."""
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk[: _MAX_ERROR_BODY - len(body)])
        if len(body) >= _MAX_ERROR_BODY:
            break
    status = response.status_code
    if status == 429:
        failure = CodexHTTPError("usage limit", status_code=status, response_body=bytes(body))
        if await asyncio.to_thread(_record_limit, store, failure):
            return None
    return CodexSideCallError(
        "status", f"Codex returned HTTP {status}",
        account=store.account, status=status, body=bytes(body),
    )


def _record_limit(store: AccountCredentials, failure: CodexHTTPError) -> bool:
    """Record a verified usage limit as the model-turn path does, so account selection holds it."""
    limit = classify_subscription_limit("codex", store.account, failure)
    if limit is None:
        return False
    now = datetime.now(UTC)
    state = limit.usage_state(now)
    assert state.snapshot is not None
    record_usage_snapshot(store.store, store.account, state.snapshot, now)
    return True
