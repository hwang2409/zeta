"""Commit a named account choice, then fill the global provider if absent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..config import home_settings
from .inspection import AccountProvider
from .store import AccountError, AccountId, AccountStore


@dataclass(frozen=True, slots=True)
class Selection:
    provider: str
    notice: str | None


def select_account(
    store: AccountStore, home: Path, account: AccountId, *,
    checkpoint: Callable[[], None] | None = None, timeout: float | None = None,
) -> Selection:
    """The account default is durable even if the separate settings CAS fails."""
    if timeout is None:
        store.set_default(account)
    else:
        store.set_default(account, timeout=timeout)
    if account.provider == "openai":
        return Selection("openai", None)
    provider: AccountProvider = "claude" if account.provider == "anthropic" else "codex"
    return select_provider(home, provider, checkpoint=checkpoint)


def set_default_account(
    store: AccountStore, home: Path, reference: str, *,
    refuse_orphans: bool = False, timeout: float | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[AccountId, Selection]:
    """Resolve ``provider:name`` and commit it as the provider's default account."""
    if refuse_orphans or timeout is not None:
        account = store.resolve_qualified_reference(
            reference, refuse_orphans=refuse_orphans, timeout=timeout
        )
    else:
        account = store.resolve_qualified_reference(reference)
    return account, select_account(store, home, account, checkpoint=checkpoint, timeout=timeout)


def default_account_command(store: AccountStore, home: Path, args: str) -> str:
    """Handle ``/accounts default <provider:name>`` off the event loop."""
    requested = args.split()
    if len(requested) != 2 or requested[0] != "default":
        return "usage: /accounts default provider:name"
    try:
        account, selection = set_default_account(store, home, requested[1])
    except home_settings.HomeSettingsError as exc:
        return f"default set for {requested[1]}; could not set global provider ({exc.code})"
    except (AccountError, OSError, ValueError) as exc:
        return f"default unchanged: {exc}"
    message = f"default account for {account.provider} set to {account}"
    return f"{message} ({selection.notice})" if selection.notice else message


def select_provider(home: Path, provider: str, *, checkpoint: Callable[[], None] | None = None) -> Selection:
    for _ in range(8):
        if checkpoint is not None:
            checkpoint()
        current = home_settings.get(home)
        if current["settings_malformed"]:
            raise home_settings.HomeSettingsError("settings_malformed")
        try:
            result = home_settings.update(home, current["revision"], [{"key": "provider", "value": provider}])
        except home_settings.HomeSettingsError as exc:
            if exc.code != "stale_revision":
                raise
        else:
            configured = result["provider"]
            if configured == provider:
                return Selection(provider, None)
            notice = (f"global provider is {configured}; this launch uses {provider}"
                      if configured is not None else
                      f"global provider key was kept; this launch uses {provider}")
            return Selection(provider, notice)
    raise home_settings.HomeSettingsError("settings_busy", retryable=True)
