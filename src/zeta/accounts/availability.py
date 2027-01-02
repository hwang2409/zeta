from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..oauth import OAuthTokens
    from .store import AccountId, AccountStore


@dataclass(frozen=True, slots=True)
class AccountDisplay:
    account: AccountId
    label: str
    detail: str | None = None
    usage: Any = None
    available: bool = True
    # an opaque digest of the provider login; equal values share one usage limit.
    # it never leaves this process: not logged, not in a frame, not in account_list.
    identity: str | None = field(default=None, repr=False, compare=False)
    extra_usage_rejected: bool = False

    def __str__(self) -> str:
        return f"{self.account.provider}:{self.label}"


class ExtraUsageRejections:
    """Accounts the provider refused for spent extra usage; memory only, one per account store.

    A plan-window usage poll cannot show that extra usage is back, so an entry clears
    only when a request succeeds on that provider login (this account or another name
    of the same login). A rejected account that is never used again stays out of
    failover until the process restarts, even after a top-up; a manual /accounts
    switch or account_switch still selects it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rejected: dict[AccountId, str | None] = {}
        # the last identity read for each account, so a success can clear without I/O
        self._identities: dict[AccountId, str | None] = {}

    def reject(self, store: AccountStore, account: AccountId) -> None:
        """Record a rejection; reads the account's login, so call off-loop."""
        identity = _read_identities(store, (account,)).get(account)
        with self._lock:
            self._identities[account] = identity
            self._rejected[account] = identity

    def clear(self, account: AccountId) -> tuple[AccountId, ...]:
        """A request on ``account`` succeeded; return the accounts it cleared. Memory only."""
        with self._lock:
            identity = self._identities.get(account)
            cleared = [account] if self._rejected.pop(account, False) is not False else []
            if identity is not None:
                cleared += [key for key, value in self._rejected.items() if value == identity]
                for other in cleared:
                    self._rejected.pop(other, None)
            return tuple(cleared)

    def _observe(self, identities: Mapping[AccountId, str | None]) -> frozenset[AccountId]:
        with self._lock:
            self._identities.update(identities)
            return frozenset(self._rejected)


def catalog_display(value: Mapping[str, Any]) -> list[AccountDisplay]:
    from .store import AccountId

    return [
        AccountDisplay(
            AccountId(*key.split(":", 1)),
            value["labels"].get(key, key.split(":", 1)[1]),
        )
        for key in value["accounts"]
    ]


def list_display(store: AccountStore) -> list[AccountDisplay]:
    from .static import listed_static_key
    from .store import _listed_tokens
    from .usage import read_usage

    rows = []
    catalog = store.list_catalog()
    with store._home() as home_fd:
        for item in catalog:
            tokens = _listed_tokens(home_fd, item.account)
            details = (
                tuple(filter(None, (tokens.email, tokens.workspace))) if tokens else ()
            )
            available = (
                listed_static_key(home_fd, item.account)
                if item.account.provider == "openai" else tokens is not None
            )
            rows.append((
                item, " · ".join(details) or None, read_usage(store, item.account),
                available, _identity(item.account, tokens),
            ))
    rejected = store.extra_usage_rejections._observe(
        {row[0].account: row[4] for row in rows}
    )
    return [
        AccountDisplay(
            item.account, item.label, detail, usage, available, identity,
            item.account in rejected,
        )
        for item, detail, usage, available, identity in rows
    ]


def same_identity_accounts(store: AccountStore, account: AccountId) -> tuple[AccountId, ...]:
    """Other accounts that sign in to the same provider login as ``account``."""
    identities = _read_identities(store, tuple(item.account for item in store.list_catalog()))
    identity = identities.get(account)
    if identity is None:
        return ()
    return tuple(
        other for other, value in identities.items() if other != account and value == identity
    )


def _read_identities(
    store: AccountStore, accounts: tuple[AccountId, ...]
) -> dict[AccountId, str | None]:
    from .store import _listed_tokens

    with store._home() as home_fd:
        return {account: _identity(account, _listed_tokens(home_fd, account)) for account in accounts}


def _identity(account: AccountId, tokens: OAuthTokens | None) -> str | None:
    """A digest of the provider login; None (never equal) without both email and workspace."""
    email = (tokens.email or "").strip().casefold() if tokens else ""
    workspace = (tokens.workspace or "").strip() if tokens else ""
    if not email or not workspace:
        return None
    return hashlib.sha256(f"{account.provider}\0{email}\0{workspace}".encode()).hexdigest()
