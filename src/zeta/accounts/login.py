"""Shared named-account login entry point for CLI and interactive surfaces."""

from __future__ import annotations

import asyncio
import getpass
import warnings
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from ..config.settings import load_settings
from ..core.login_flow import (
    LoginError,
    LoginPortInUseError,
    LoginPublicationError,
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
from .static import StaticCredentials
from .store import AccountError, AccountId, AccountStore


def no_accounts_message(provider: str | None = None) -> str:
    if provider is None:
        return "no accounts; run zeta login <provider> --account <name>"
    return f"no {provider} accounts; run zeta login {provider} --account <name>"


def login_failure_message(exc: Exception) -> str:
    """Return a credential-safe cause and recovery action for login failures."""

    prefix = "login failed: "
    if isinstance(exc, LoginPortInUseError | LoginPublicationError):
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


def _hidden_api_key() -> str:
    with warnings.catch_warnings():
        # getpass warns before it falls back to a terminal which echoes.
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass("API key (hidden): ")
        except (getpass.GetPassWarning, EOFError):
            raise AccountError("cannot read a hidden API key; use a terminal with echo control") from None


def login_named_account(
    home: Path,
    provider: str,
    label: str,
    *,
    replace_existing: bool = False,
    profile: str | None = None,
    paste: bool = False,
    login: Callable[..., Awaitable[Any]] = run_login,
) -> str | None:
    AccountId(provider, label)
    if provider != "openai" and (profile is not None or paste):
        raise AccountError("--profile and --paste are only for openai login")
    if provider == "openai" and (profile is not None or not paste):
        endpoints = load_settings(home=home).settings.openai_endpoints
        endpoint = endpoints.get(profile if profile is not None else "openrouter")
        if endpoint is None or endpoint.auth != "key":
            raise AccountError("select a configured key-auth endpoint with --profile, or use --paste")
        if not paste and (endpoint.catalog != "openrouter" or endpoint.base_url != BASE_URL):
            raise AccountError("OAuth requires an official OpenRouter profile; use --paste for other endpoints")
    store = AccountStore(account_home(home))
    if provider == "openai":
        store.require_openai_format()
    with store.provider_login_lock(provider):
        store.migrate()
        try:
            account = store.resolve_reference(provider, label)
        except AccountError:
            account = AccountId(provider, label)
            store.refuse_orphaning_registration(account)
        else:
            if not replace_existing:
                raise AccountError(
                    f"account {provider}:{label} already exists; use --replace"
                )
        if provider == "openai":
            credentials = StaticCredentials(store, account)
            if paste:
                credentials.save(_hidden_api_key())
                return None
            return asyncio.run(login(build_openrouter_login(credentials), pkce_values))
        return asyncio.run(
            login(build_login_provider(provider, store.home, account.name), pkce_values)
        )
