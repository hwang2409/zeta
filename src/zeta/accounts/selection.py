"""Commit a named account choice, then fill the global provider if absent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import home_settings
from .inspection import AccountProvider
from .store import AccountId, AccountStore


@dataclass(frozen=True, slots=True)
class Selection:
    provider: AccountProvider
    notice: str | None


def select_account(store: AccountStore, home: Path, account: AccountId) -> Selection:
    """The account default is durable even if the separate settings CAS fails."""
    provider: AccountProvider = "claude" if account.provider == "anthropic" else "codex"
    store.set_default(account)
    for _ in range(8):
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
