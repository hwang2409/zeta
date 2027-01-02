"""Shared named-account login entry point for CLI and interactive surfaces."""

from __future__ import annotations

import asyncio
import getpass
import warnings
from collections.abc import Awaitable, Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from ..config.settings import load_settings
from ..core.login_flow import (
    LoginError,
    LoginPortInUseError,
    LoginPublicationError,
    _wait_bounded_work,
    run_login,
)
from ..core.session import account_home
from ..providers.login import (
    LOGIN_PROVIDER_ERRORS,
    build_login_provider,
    build_openrouter_login,
    pkce_values,
)
from ..providers.openrouter_login import BASE_URL
from ..storage_format import StorageFormatError
from .registry import AccountExistsError
from .static import StaticCredentials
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
            raise AccountExistsError(f"account {account} already exists; use --replace")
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


def _hidden_api_key() -> str:
    with warnings.catch_warnings():
        # getpass warns before it falls back to a terminal which echoes.
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass("API key (hidden): ")
        except (getpass.GetPassWarning, EOFError):
            raise AccountError("cannot read a hidden API key; use a terminal with echo control") from None


@contextmanager
def _named_account(
    home: Path, provider: str, label: str, *, replace_existing: bool,
    profile: str | None, paste: bool,
) -> Iterator[tuple[AccountStore, AccountId]]:
    if provider != "openai" and (profile is not None or paste):
        raise AccountError("a profile and pasted keys are only supported for openai login")
    if provider == "openai" and (profile is not None or not paste):
        endpoints = load_settings(home=home).settings.openai_endpoints
        endpoint = endpoints.get(profile if profile is not None else "openrouter")
        if endpoint is None or endpoint.auth != "key":
            raise AccountError("select a configured key-auth profile, or use --paste without a profile")
        if not paste and (endpoint.catalog != "openrouter" or endpoint.base_url != BASE_URL):
            raise AccountError("OAuth requires an official OpenRouter profile; use --paste for other endpoints")
    store = AccountStore(account_home(home))
    if provider == "openai":
        store.require_openai_format()
    with named_login(
        store, AccountId(provider, label), replace_existing=replace_existing, migrate=True,
    ) as account:
        yield store, account


def import_openai_key(
    home: Path, label: str, key: str | Callable[[], str], *,
    profile: str | None = None, replace_existing: bool = False,
) -> AccountId:
    """Publish a collected key; the CLI can defer its prompt until admission."""
    with _named_account(home, "openai", label, replace_existing=replace_existing,
                        profile=profile, paste=True) as (store, account):
        StaticCredentials(store, account).save(key() if callable(key) else key)
        return account


async def oauth_named_account(
    home: Path, provider: str, label: str, *,
    replace_existing: bool = False, profile: str | None = None,
    on_authorization_url: Callable[[str], Awaitable[None] | None] | None = None,
    login: Callable[..., Awaitable[Any]] = run_login,
) -> str | None:
    """Hold the provider login lock across the callback and credential publication."""
    ownership = ExitStack()
    def prepare():
        store, account = ownership.enter_context(_named_account(
            home, provider, label, replace_existing=replace_existing, profile=profile, paste=False,
        ))
        if provider == "openai":
            return build_openrouter_login(StaticCredentials(store, account))
        return build_login_provider(provider, store.home, account.name)

    preparation = asyncio.create_task(asyncio.to_thread(prepare))
    try:
        # Do not release the lock before the worker finishes acquiring it.
        if await _wait_bounded_work(preparation):
            raise asyncio.CancelledError
        kwargs = {} if on_authorization_url is None else {"on_authorization_url": on_authorization_url}
        return await login(preparation.result(), pkce_values, **kwargs)
    finally:
        cleanup = asyncio.create_task(asyncio.to_thread(ownership.close))
        await _wait_bounded_work(cleanup)


def login_named_account(
    home: Path, provider: str, label: str, *,
    replace_existing: bool = False, profile: str | None = None, paste: bool = False,
    login: Callable[..., Awaitable[Any]] = run_login,
) -> str | None:
    if paste:
        if provider != "openai":
            raise AccountError("pasted keys are only supported for openai login")
        return str(import_openai_key(
            home, label, _hidden_api_key, profile=profile, replace_existing=replace_existing,
        ))
    return asyncio.run(oauth_named_account(
        home, provider, label, replace_existing=replace_existing, profile=profile, login=login,
    ))
