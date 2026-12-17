"""Read account readiness without taking a writer lease or retaining credentials."""

from __future__ import annotations

import errno
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .._unix_permissions import Absent, private_dir
from ..codex import CodexAuthError, CodexCredentialDriver
from ..oauth import CredentialReadError
from ..providers.anthropic import AnthropicAuthError, AnthropicCredentialDriver
from .availability import catalog_display
from .registry import AccountError, AccountId, _AccountRegistry, _Registry
from .store import _listed_tokens, _read_tokens

AccountProvider = Literal["claude", "codex"]
RegistryState = Literal["loaded", "missing_empty", "missing_with_account_dirs", "corrupt_or_conflicting"]
_PROVIDERS: dict[AccountProvider, str] = {"claude": "anthropic", "codex": "codex"}
MAX_ACCOUNTS = 20
_MAX_EVIDENCE = 5


@dataclass(frozen=True, slots=True)
class AccountRow:
    account: str
    label: str
    provider: AccountProvider
    available: bool


@dataclass(frozen=True, slots=True)
class ProviderInventory:
    provider: AccountProvider
    has_accounts: bool
    any_available: bool
    default: AccountId | None
    default_available: bool
    legacy_available: bool
    bootstrap_available: bool


@dataclass(frozen=True, slots=True)
class Inventory:
    registry_state: RegistryState
    accounts: tuple[AccountRow, ...] = ()
    accounts_truncated: bool = False
    providers: tuple[ProviderInventory, ...] = ()
    evidence: tuple[str, ...] = ()
    evidence_truncated: bool = False


def inspect(account_home: Path, provider: AccountProvider | None) -> Inventory:
    """Inspect one or both providers, even when the account home is absent."""
    directory = private_dir(account_home, create=False)
    if isinstance(directory, Absent):
        return _inspect(None, provider)
    with directory:
        return _inspect(directory.fd, provider)


def _inspect(home_fd: int | None, provider: AccountProvider | None) -> Inventory:
    state, registry = (
        (_Registry.MISSING, {"accounts": {}, "defaults": {}, "labels": {}})
        if home_fd is None else _AccountRegistry._load_registry(home_fd)
    )
    if state is not _Registry.LOADED and home_fd is not None:
        try:
            orphans = [row for row in _AccountRegistry._list_orphan_directories(home_fd, set()) if row[0] == "accounts"]
        except OSError as exc:
            if exc.errno in (errno.EMFILE, errno.ENFILE):
                raise
            return Inventory("corrupt_or_conflicting")
        if state is _Registry.BROKEN or orphans:
            identities = set()
            invalid = False
            for _, name, label, _ in orphans:
                try:
                    account = AccountId(name, label)
                except ValueError:
                    invalid = True
                else:
                    if account.name == label:
                        identities.add(str(account))
                    else:
                        invalid = True
            return Inventory(
                "corrupt_or_conflicting" if state is _Registry.BROKEN else "missing_with_account_dirs",
                evidence=tuple(sorted(identities)[:_MAX_EVIDENCE]),
                evidence_truncated=invalid or len(identities) > _MAX_EVIDENCE,
            )
    catalog = catalog_display(registry)
    rows: list[AccountRow] = []
    providers: list[ProviderInventory] = []
    count = 0
    for runtime, stored in _PROVIDERS.items():
        if provider is not None and provider != runtime:
            continue
        default = registry["defaults"].get(stored)
        has_accounts = any_available = default_available = False
        for item in catalog:
            if item.account.provider != stored:
                continue
            assert home_fd is not None
            has_accounts = True
            count += 1
            is_default = str(item.account) == default
            # Beyond the public bound we only need availability for the default
            # and, until a positive result, aggregate availability for this provider.
            if count > MAX_ACCOUNTS and not is_default and any_available:
                continue
            available = _listed_tokens(home_fd, item.account) is not None
            any_available |= available
            if is_default:
                default_available = available
            if count <= MAX_ACCOUNTS:
                rows.append(AccountRow(str(item.account), item.label, runtime, available))
        legacy = not has_accounts and home_fd is not None and _legacy_available(home_fd, stored)
        providers.append(ProviderInventory(
            runtime, has_accounts, any_available,
            AccountId(*default.split(":", 1)) if default else None, default_available,
            legacy, not has_accounts and not legacy and _bootstrap_available(runtime),
        ))
    return Inventory("loaded" if state is _Registry.LOADED else "missing_empty",
                     tuple(rows), count > MAX_ACCOUNTS, tuple(providers))


def _legacy_available(home_fd: int, provider: str) -> bool:
    try:
        _read_tokens(home_fd, f"{provider}-oauth.json")
    except (AccountError, FileNotFoundError, OverflowError, RecursionError):
        return False
    except CredentialReadError as exc:
        if exc.errno in (errno.EMFILE, errno.ENFILE):
            raise
        return False
    return True


def _bootstrap_available(provider: AccountProvider) -> bool:
    driver = AnthropicCredentialDriver() if provider == "claude" else CodexCredentialDriver()
    try:
        return driver.bootstrap() is not None
    except (AnthropicAuthError, CodexAuthError, OverflowError, RecursionError):
        return False
    except CredentialReadError as exc:
        if exc.errno in (errno.EMFILE, errno.ENFILE):
            raise
        return False
