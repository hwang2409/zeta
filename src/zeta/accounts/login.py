"""Shared named-account login entry point for CLI and interactive surfaces."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..core.login_flow import (
    LoginError,
    LoginPortInUseError,
    LoginPublicationError,
    run_login,
)
from ..core.session import account_home
from ..providers.login import LOGIN_PROVIDER_ERRORS, build_login_provider, pkce_values
from ..storage_format import StorageFormatError
from .store import AccountError, AccountId, AccountStore


def no_accounts_message(provider: str | None = None) -> str:
    if provider is None:
        return "no accounts; run zeta login <provider> --account <name>"
    return f"no {provider} accounts; run zeta login {provider} --account <name>"


def login_failure_message(exc: Exception) -> str:
    """Return a credential-safe cause and recovery action for login failures."""

    prefix = "login failed: "
    if isinstance(exc, LoginPortInUseError | LoginPublicationError | StorageFormatError):
        return prefix + str(exc)
    if isinstance(exc, AccountError):
        cause = str(exc)
        if cause == "a login for this provider is already in progress":
            cause += "; close the other login and retry"
        return prefix + cause
    if isinstance(exc, (LoginError, *LOGIN_PROVIDER_ERRORS)):
        return (
            prefix + "the provider rejected the login or returned an invalid callback; "
            "retry in a new browser window"
        )
    if isinstance(exc, OSError):
        return (
            prefix
            + "local login setup failed; check browser and account storage access, "
            "then retry"
        )
    if isinstance(exc, ValueError):
        return prefix + "invalid login settings; check the provider and account label"
    return (
        prefix
        + f"unexpected {type(exc).__name__}; retry from a fresh terminal and report "
        "this error type"
    )


@contextmanager
def named_login(
    store: AccountStore, account: AccountId, *, replace_existing: bool = False,
    migrate: bool = False,
) -> Iterator[AccountId]:
    """Hold the provider login lock through publication; call off-loop."""
    with store.provider_login_lock(account.provider):
        if migrate:
            store.migrate()
        existing = store.registered_reference(account)
        if existing is None:
            if replace_existing and not migrate:
                raise AccountError("the account no longer exists; go back and retry")
            store.refuse_orphaning_registration(account)
        elif not replace_existing:
            raise AccountError(f"account {account} already exists; use --replace")
        yield existing or account


def same_identity_warning(home: Path, account: AccountId) -> str | None:
    """Warn, never refuse, when a new login is another name for an existing provider login."""
    from .availability import same_identity_accounts

    try:
        matches = same_identity_accounts(AccountStore(account_home(home)), account)
    except (AccountError, OSError, ValueError):
        return None  # the login itself succeeded; a failed check only skips the warning
    if not matches:
        return None
    return (
        f"warning: {account} signs in to the same provider account as "
        f"{', '.join(map(str, matches))}; they share one usage limit, so switching "
        "between them does not help"
    )


def login_named_account(
    home: Path,
    provider: str,
    label: str,
    *,
    replace_existing: bool = False,
    login: Callable[..., Awaitable[Any]] = run_login,
) -> str | None:
    store = AccountStore(account_home(home))
    with named_login(store, AccountId(provider, label), replace_existing=replace_existing, migrate=True) as account:
        return asyncio.run(login(build_login_provider(provider, store.home, account.name), pkce_values))
