"""Private storage implementation for named subscription accounts."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import json
import logging
import math
import os
import secrets
import stat
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    AsyncExitStack,
    ExitStack,
    asynccontextmanager,
    contextmanager,
)
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NewType, Protocol

import httpx

from .._unix_permissions import Absent, private_dir
from ..core.session_files import (
    child_directory,
    open_session_file,
    require_off_loop_lock,
)
from ..core.thread_call import run_must_complete_thread_call, run_owned_thread_call
from ..models.catalog import (
    CatalogRoute,
    EndpointSource,
    HomeIdentity,
    forget_account_listings,
)
from ..oauth import (
    ACCOUNT_LOCK_TURN_WAIT_SECONDS,
    OAUTH_REFRESH_TIMEOUT_SECONDS,
    CredentialReadError,
    OAuthRefreshFailure,
    OAuthTokens,
    classify_oauth_refresh_failure,
    credential_file_lock,
    raise_if_out_of_files,
    raise_if_unreadable,
)
from ..storage_format import (
    FEATURE_EPOCHS,
    DeleteValue,
    ReplacedHome,
    SetValue,
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    open_writer,
)
from . import availability, pins, publication
from .files import (
    exists as _exists,
)
from .files import fsync_directory as _fsync_directory
from .files import mkdir_child_durable as _mkdir_child_durable
from .files import owned_fd as _owned_fd
from .files import (
    read_optional as _read_optional,
)
from .files import (
    read_optional_bytes as _read_optional_bytes,
)
from .home import _RefreshTasks, home_identity
from .migration_policy import LoginToKeep, UnreadableLogin, choose_login
from .publication import atomic_publish, discard_credential_temps, publish_mapping
from .registry import (
    _PROVIDERS,
    _UNSAFE_REGISTRY_WARNINGS,
    AccountError,
    AccountId,
    AccountRegistryBrokenError,
    _account_label,
    _AccountRegistry,
    _publication_record,
    _read_publication_pending,
    _Registry,
    _registry_reference_index,
    credential_filename,
    credential_files,
)
from .static import listed_static_key, parse_static_key, static_bytes

logger = logging.getLogger(__name__)


_refresh_client_borrow: ContextVar[
    tuple[httpx.AsyncClient, AbstractAsyncContextManager[httpx.AsyncClient]] | None
] = ContextVar("refresh_client_borrow", default=None)


@contextmanager
def refresh_client_borrow(
    client: httpx.AsyncClient, borrow: AbstractAsyncContextManager[httpx.AsyncClient]
) -> Iterator[None]:
    """Lend a turn's client to the store for the duration of token acquisition."""
    token = _refresh_client_borrow.set((client, borrow))
    try:
        yield
    finally:
        _refresh_client_borrow.reset(token)


def credential_wait_timeout_seconds() -> float:
    # Leave one refresh-sized interval for durable publication and lock release.
    return OAUTH_REFRESH_TIMEOUT_SECONDS * 2


class AccountCredentialLockTimeoutError(AccountError):
    """An account operation could not acquire its lifecycle lock in time."""

    code = "account_lock_timeout"
    retryable = True

    def __init__(self, account: AccountId | None = None) -> None:
        self.account = account
        message = "another process holds the account lock"
        if account is not None:
            message = f"cannot access {account}: {message}; retry the turn"
        super().__init__(message)


class AccountLockBusyError(AccountError):
    """Another holder owns the account lock."""


class AccountLoopThreadLockError(AccountError):
    """A blocking account lock was requested on an asyncio loop thread."""


class AccountStore(_AccountRegistry):
    """Own the durable account catalog, credentials, and process locks."""

    def __init__(self, home: str | Path, *, refreshes: _RefreshTasks | None = None) -> None:
        self.home = Path(home).expanduser().absolute()
        self.registry = self.home / "accounts.json"
        self.accounts = self.home / "accounts"
        self._expected_identity: tuple[int, int] | None = None
        self._refreshes = refreshes if refreshes is not None else _RefreshTasks()
        # every session and child of a serve or TUI root shares this store, so they share it
        self.extra_usage_rejections = availability.ExtraUsageRejections()

    @contextmanager
    def _home(self) -> Iterator[int]:
        try:
            lease = open_writer(self.home, expected_identity=self._expected_identity)
        except ReplacedHome as exc:
            raise AccountError("account home directory was replaced") from exc
        with lease:
            yield lease.directory_fd

    @contextmanager
    def _read_home(self) -> Iterator[int]:
        directory = private_dir(self.home, create=False)
        if isinstance(directory, Absent):
            raise FileNotFoundError(self.home)
        with directory:
            if self._expected_identity is not None and home_identity(directory.fd) != self._expected_identity:
                raise AccountError("account home directory was replaced")
            yield directory.fd

    @contextmanager
    def _lock_at(
        self, directory_fd: int, name: str, *, wait: bool = True
    ) -> Iterator[None]:
        if wait:
            require_off_loop_lock("blocking account", AccountLoopThreadLockError)
        created = not _exists(directory_fd, name)
        for attempt in range(3):
            try:
                fd = open_session_file(directory_fd, name, os.O_RDWR | os.O_CREAT)
                break
            except FileNotFoundError:
                if attempt == 2:
                    raise
        try:
            os.fchmod(fd, 0o600)
            if created:
                os.fsync(fd)
                _fsync_directory(directory_fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise AccountLockBusyError(
                    "a login for this provider is already in progress"
                ) from exc
            yield
        finally:
            os.close(fd)

    @contextmanager
    def _registry_guard(self, home_fd: int) -> Iterator[None]:
        with self._lock_at(home_fd, ".accounts.lock"):
            yield

    @contextmanager
    def _lifecycle_guard(
        self, home_fd: int, account: AccountId, *, wait: bool = True
    ) -> Iterator[None]:
        with self._account_lock(home_fd, account, "lifecycle.lock", wait=wait):
            yield

    @contextmanager
    def usage_guard(self, account: AccountId) -> Iterator[None]:
        with (
            self._home() as home_fd,
            self._account_lock(home_fd, account, "usage.lock"),
        ):
            yield

    @contextmanager
    def _account_lock(
        self, home_fd: int, account: AccountId, name: str, *, wait: bool = True
    ) -> Iterator[None]:
        with ExitStack() as stack:
            with unreadable_account_directory(account):  # e.g. a root-owned lock dir
                lock_fd = stack.enter_context(_account_lock_directory(home_fd, account))
                stack.enter_context(self._lock_at(lock_fd, name, wait=wait))
            yield

    def _read_usage_bytes(self, account: AccountId) -> bytes | None:
        try:
            with (
                self._read_home() as home_fd,
                _open_account_directory(home_fd, account) as account_fd,
            ):
                return _read_optional_bytes(account_fd, "usage.json")
        except FileNotFoundError:
            return None

    def _write_usage_bytes(self, account: AccountId, data: bytes) -> None:
        with self._home() as home_fd, ExitStack() as stack:
            if str(account) not in self._read_registry(home_fd)["accounts"]:
                return  # logged out: never recreate its directory
            try:
                account_fd = stack.enter_context(_open_account_directory(home_fd, account))
            except FileNotFoundError:
                return  # logged out after the registry read
            publish_mapping(self.home, account_fd, "usage.json", json.loads(data), atomic_publish)
            _fsync_directory(account_fd)

    @contextmanager
    def provider_login_lock(self, provider: str) -> Iterator[None]:
        if provider not in _PROVIDERS:
            raise ValueError("invalid account provider")
        with self._home() as home_fd:
            if provider == "openai":
                # The credential worker must publish into the home that admitted login.
                self._expected_identity = home_identity(home_fd)
            locks_fd = _mkdir_child_durable(home_fd, "account-locks")
            try:
                provider_fd = _mkdir_child_durable(locks_fd, provider)
                try:
                    with self._lock_at(provider_fd, "login.lock", wait=False):
                        yield
                finally:
                    os.close(provider_fd)
            finally:
                os.close(locks_fd)

    def list(self) -> list[AccountId]:
        with self._home() as home_fd, self._registry_guard(home_fd):
            return [
                AccountId(*key.split(":", 1))
                for key in self._read_registry(home_fd)["accounts"]
            ]

    def is_registered(self, account: AccountId) -> bool:
        """Read the atomic registry snapshot without a credential or registry lock."""
        try:
            with self._read_home() as home_fd:
                return str(account) in self._read_registry(home_fd)["accounts"]
        except FileNotFoundError:
            return False

    def public_identity(self, account: AccountId) -> dict[str, str]:
        """Name an already selected account without credentials or a writer lease."""
        with self._read_home() as home_fd:
            label = self._read_registry(home_fd)["labels"].get(str(account), account.name)
        return {
            "account": str(account),
            "label": label,
            "provider": "claude" if account.provider == "anthropic" else account.provider,
        }

    def list_catalog(self) -> list[availability.AccountDisplay]:
        with self._home() as home_fd:
            value = self._read_registry(home_fd)
        return availability.catalog_display(value)

    def state_rows(self) -> tuple[list[dict[str, Any]], list[str]]:
        """Project stored account status without a writer lease, refresh, or selection change."""
        from .usage import read_usage

        rows: list[dict[str, Any]] = []
        warnings: list[str] = []
        now = time.time()
        with self._read_home() as home_fd:
            try:
                registry = self._read_registry(home_fd)
            except AccountRegistryBrokenError:
                return [], ["account registry is invalid"]
            for item in availability.catalog_display(registry):
                account = item.account
                selected = registry["defaults"].get(account.provider) == str(account)
                usage = read_usage(self, account)
                tokens = _listed_tokens(home_fd, account)
                available = (
                    listed_static_key(home_fd, account)
                    if account.provider == "openai"
                    else tokens is not None and math.isfinite(tokens.expires_at) and tokens.expires_at > now
                )
                if not available:
                    status = "error"
                    warnings.append(f"{account}: credentials unavailable or expired")
                elif usage.known_exhausted():
                    status = "exhausted"
                else:
                    status = "selected" if selected else "available"
                if usage.error:
                    warnings.append(f"{account}: usage could not be checked")
                checked = usage.snapshot.captured_at if usage.snapshot else None
                rows.append({
                    "provider": account.provider, "account_id": str(account), "status": status,
                    "selected": selected, "refreshable": bool(tokens and tokens.refresh_token),
                    "last_checked_ns": int(checked.timestamp() * 1_000_000_000) if checked else None,
                })
        return rows, warnings

    def catalog_snapshot(
        self,
    ) -> tuple[str, list[availability.AccountDisplay], dict[str, str]]:
        """Read a consistent catalog without a writer lease or credential recovery."""
        from .usage import UsageState, read_usage, usage_json

        displays = []
        with (
            self._read_home() as home_fd,
            self._registry_guard(home_fd),
        ):
            registry = self._read_registry(home_fd)
            defaults = registry["defaults"]
            content = []
            for item in availability.catalog_display(registry):
                available = listed_static_key(home_fd, item.account) if item.account.provider == "openai" else (
                    _listed_tokens(home_fd, item.account) is not None)
                try:
                    usage = read_usage(self, item.account)
                except (OverflowError, RecursionError):
                    usage = UsageState(None, "usage unknown", "invalid usage response")
                displays.append(availability.AccountDisplay(
                    item.account, item.label, usage=usage, available=available,
                ))
                # Do not hash tokens or derived freshness, which can change without a file write.
                content.append((str(item.account), item.label, available, usage_json(usage)["snapshot"]))
            revision = hashlib.sha256(json.dumps((defaults, content), sort_keys=True).encode()).hexdigest()
        return revision, displays, defaults

    def list_display(self) -> list[availability.AccountDisplay]:
        return availability.list_display(self)

    def require_available(self, account: AccountId) -> None:
        if not any(
            item.account == account and item.available for item in self.list_display()
        ):
            if account.provider == "openai":
                from .static import StaticCredentials

                raise StaticCredentials(self, account).login_required_error()
            raise AccountError(
                f"account {account} is unavailable: credentials missing; "
                f"run 'zeta accounts login {account.provider} {account.name} --replace'"
            )

    def default(self, provider: str) -> AccountId | None:
        if provider not in _PROVIDERS:
            raise ValueError("invalid account provider")
        with self._home() as home_fd:
            value = self._read_registry(home_fd)["defaults"].get(provider)
            return AccountId(*value.split(":", 1)) if value else None

    def contains(self, account: AccountId, *, timeout: float | None = None) -> bool:
        with self.credential_guard(
            account,
            timeout=credential_wait_timeout_seconds() if timeout is None else timeout,
        ) as home_fd:
            return str(account) in self._read_registry(home_fd)["accounts"]

    def set_default(self, account: AccountId) -> None:
        with self._home() as home_fd, self._registry_guard(home_fd):
            value = self._read_registry(home_fd)
            if str(account) not in value["accounts"]:
                raise AccountError(f"account {account} does not exist; use /accounts")
            value["defaults"][account.provider] = str(account)
            self._write_registry(home_fd, value)

    def rename(self, account: AccountId, new_label: str) -> str:
        label = _account_label(new_label)
        with self._home() as home_fd, self._registry_guard(home_fd):
            value = self._read_registry(home_fd)
            key = str(account)
            if key not in value["accounts"]:
                raise AccountError(f"account {account} does not exist")
            if value["labels"].get(key, account.name) == label:
                return "account label unchanged"
            self._check_reference_available(value, account, label)
            if label == account.name:
                value["labels"].pop(key, None)
            else:
                value["labels"][key] = label
            self._write_registry(home_fd, value)
        return f"renamed {account} to {account.provider}:{label}"

    def logout(self, account: AccountId, *, sessions_root: Path) -> str:
        """Remove one local account while no live session pins it."""

        from .logout import (
            remove_account_directory,
            remove_account_lock_directory,
            validate_account_directory,
        )

        with self._home() as home_fd, self._registry_guard(home_fd):
            value = self._read_registry(home_fd)
            key = str(account)
            if key not in value["accounts"]:
                raise AccountError(f"account {account} does not exist")
            with self._lifecycle_guard(home_fd, account):
                if pins.live_session_pins(sessions_root, account):
                    raise AccountError(
                        f"account {account} is pinned by a live session; close it first"
                    )
                remove_account_lock_directory(home_fd, account, remove=False)
                validate_account_directory(
                    home_fd,
                    "accounts",
                    account,
                    allowed=credential_files(account.provider),
                )
                cleared_default = value["defaults"].get(account.provider) == key
                if cleared_default:
                    del value["defaults"][account.provider]
                value["accounts"].pop(key)
                value["labels"].pop(key, None)
                value["catalog_login_ids"].pop(key, None)
                self._write_registry(home_fd, value)
                forget_account_listings(self._catalog_home(home_fd), key)
                remove_account_directory(
                    home_fd,
                    "accounts",
                    account,
                    allowed=credential_files(account.provider),
                )
                remove_account_lock_directory(home_fd, account, remove=True)
        suffix = f"; cleared {account.provider} default" if cleared_default else ""
        return f"logged out {account}{suffix}"

    def resolve_qualified_reference(self, value: str) -> AccountId:
        try:
            provider, reference = value.split(":", 1)
        except (AttributeError, ValueError) as exc:
            raise AccountError("account reference must be provider:name") from exc
        return self.resolve_reference(provider, reference)

    def resolve_reference(
        self, provider: str, name_or_label: str, *, refuse_orphans: bool = False,
    ) -> AccountId:
        reference = AccountId(provider, name_or_label)
        with self._home() as home_fd, self._registry_guard(home_fd):
            registry = self._read_registry(home_fd, refuse_orphans=refuse_orphans)
            resolved = _registry_reference_index(registry).get((provider, reference.name))
        if resolved is not None:
            return resolved
        raise AccountError(f"account {reference} does not exist")

    def registered_reference(self, account: AccountId) -> AccountId | None:
        """Find an account by id or label without creating locks or storage."""
        try:
            with self._read_home() as home_fd:
                registry = self._read_registry(home_fd, refuse_orphans=True)
                return _registry_reference_index(registry).get((account.provider, account.name))
        except FileNotFoundError:
            return None

    @staticmethod
    def _check_reference_available(
        value: dict[str, Any], account: AccountId, label: str
    ) -> None:
        owner = _registry_reference_index(value).get((account.provider, label))
        if owner is not None and owner != account:
            raise AccountError(f"account {account.provider}:{label} already exists")

    def credential_path(self, account: AccountId) -> Path:
        return self.accounts / account.provider / account.name / credential_filename(account.provider)

    def resolve_account(
        self, provider: str, account: AccountId | str | None = None
    ) -> AccountId:
        """Resolve an account id, a name or label, or the global default."""

        provider = "anthropic" if provider == "claude" else provider
        if provider not in _PROVIDERS:
            raise ValueError("invalid account provider")
        if isinstance(account, str):
            account = self.resolve_reference(provider, account)
        if account is not None and account.provider != provider:
            raise ValueError("account provider does not match")
        if account is None:
            with self._home() as home_fd:
                registry = self._read_registry(home_fd, refuse_orphans=True)
            default = registry["defaults"].get(provider)
            if default is not None:
                account = AccountId(*default.split(":", 1))
            elif any(key.startswith(f"{provider}:") for key in registry["accounts"]):
                raise AccountError(f"no default account for {provider}; use zeta accounts default")
            else:
                account = AccountId(provider, "default")
        resolved = account
        with self.credential_guard(
            resolved, timeout=credential_wait_timeout_seconds()
        ) as home_fd:
            self._recover_account(home_fd, resolved)
        return resolved

    @contextmanager
    def lifecycle_guard(
        self,
        account: AccountId,
        *,
        wait: bool = True,
        timeout: float | None = None,
    ) -> Iterator[int]:
        """Hold one account's stable lifecycle lock."""

        if timeout is not None:
            try:
                with _bounded_guard(
                    lambda: self.lifecycle_guard(account, wait=False), timeout
                ) as home_fd:
                    yield home_fd
            except AccountCredentialLockTimeoutError as exc:
                raise AccountCredentialLockTimeoutError(account) from exc
            return
        with (
            self._home() as home_fd,
            self._lifecycle_guard(home_fd, account, wait=wait),
        ):
            yield home_fd

    @contextmanager
    def pin_guard(self, accounts: Mapping[str, AccountId]) -> Iterator[None]:
        """Hold registry then account locks while durable pins are published."""

        ordered = sorted(
            set(accounts.values()), key=lambda item: (item.provider, item.name)
        )
        with (
            self._home() as home_fd,
            self._registry_guard(home_fd),
            ExitStack() as stack,
        ):
            for account in ordered:
                stack.enter_context(self._lifecycle_guard(home_fd, account))
            registered = self._read_registry(home_fd)["accounts"]
            if any(str(account) not in registered for account in ordered):
                raise AccountError("account no longer exists; use /accounts")
            yield

    @contextmanager
    def credential_guard(
        self,
        account: AccountId,
        *,
        wait: bool = True,
        timeout: float | None = None,
    ) -> Iterator[int]:
        """Hold registry then lifecycle locks for account publication."""

        if timeout is not None:
            try:
                with _bounded_guard(
                    lambda: self.credential_guard(account, wait=False), timeout
                ) as home_fd:
                    yield home_fd
            except AccountCredentialLockTimeoutError as exc:
                raise AccountCredentialLockTimeoutError(account) from exc
            return
        with (
            self._home() as home_fd,
            self._lock_at(home_fd, ".accounts.lock", wait=wait),
            self._lifecycle_guard(home_fd, account, wait=wait),
        ):
            yield home_fd

    def _recover_account(self, home_fd: int, account: AccountId) -> OAuthTokens | None:
        if account.provider == "openai":
            self._recover_openai(home_fd, account)
            return None
        value = self._read_registry(home_fd)
        registered = str(account) in value["accounts"]
        try:
            with _open_account_directory(home_fd, account) as account_fd:
                pending = _read_publication_pending(account_fd)
                if registered:
                    tokens = _read_optional_tokens(account_fd, account)
                    if pending is not None:
                        _delete_publication_pending(account_fd)
                    return tokens
                if pending is None:
                    return None
                credential = _read_optional_bytes(account_fd, "oauth.json")
                if credential is None or pending != _publication_record(
                    account, credential
                ):
                    _delete_publication_pending(account_fd)
                    return None
                tokens = _tokens_from_bytes(credential)
                self._register_account(home_fd, account, value)
                _delete_publication_pending(account_fd)
                return tokens
        except FileNotFoundError:
            return None

    def require_openai_format(self) -> None:
        feature = StorageFeature.OPENAI_ACCOUNTS
        with open_writer(self.home) as lease:
            if not feature_enabled(lease.observed_epoch, feature):
                epoch = FEATURE_EPOCHS[feature]
                raise AccountError(
                    f"OpenAI accounts require stored format {epoch}; run 'zeta storage-format "
                    f"advance --expected-epoch {lease.observed_epoch} --target-epoch {epoch}'"
                )

    def _recover_openai(self, home_fd: int, account: AccountId) -> None:
        try:
            with _open_account_directory(home_fd, account) as fd:
                pending = _read_publication_pending(fd)
                if pending is None:
                    return
                value = self._read_registry(home_fd)
                if str(account) not in value["accounts"]:
                    raw = static_bytes(fd, account)
                    if raw is not None and pending == _publication_record(account, raw):
                        parse_static_key(raw)
                        self.require_openai_format()
                        self._register_account(home_fd, account, value)
                _delete_publication_pending(fd)
        except FileNotFoundError:
            pass

    def _register_account(
        self,
        home_fd: int,
        account: AccountId,
        value: dict[str, Any] | None = None,
    ) -> None:
        value = value or self._read_registry(home_fd)
        self._check_reference_available(value, account, account.name)
        key = str(account)
        self._refuse_orphaning_registration(home_fd, account)
        value["accounts"][key] = {
            "provider": account.provider,
            "name": account.name,
        }
        if self._catalog_login_ids_enabled():
            value["catalog_login_ids"][key] = secrets.token_hex(16)
        value["defaults"].setdefault(account.provider, key)
        self._write_registry(home_fd, value)

    # A catalog_login_id names one login instance for model listings. Every new
    # credential instance gets a new random one; token refreshes keep it. It is
    # never derived from a credential, and nothing here reads one.

    def _catalog_login_ids_enabled(self) -> bool:
        with open_writer(self.home, expected_identity=self._expected_identity) as lease:
            return feature_enabled(lease.observed_epoch, StorageFeature.CATALOG_LOGIN_ID)

    def _catalog_home(self, home_fd: int) -> HomeIdentity:
        device, inode = home_identity(home_fd)
        return HomeIdentity(device, inode, os.path.realpath(self.home))

    def _replace_catalog_login_id(
        self, home_fd: int, account: AccountId, value: dict[str, Any] | None = None
    ) -> None:
        """Give a registered account a new login instance before its credential is replaced.

        Hold the registry lock. The new ID is published first, so a crash before the
        credential write leaves the old credential with an unused ID: listings are lost,
        never wrongly reused.
        """
        value = value or self._read_registry(home_fd)
        if str(account) in value["accounts"] and self._catalog_login_ids_enabled():
            value["catalog_login_ids"][str(account)] = secrets.token_hex(16)
            self._write_registry(home_fd, value)
        forget_account_listings(self._catalog_home(home_fd), str(account))

    def catalog_route(
        self, account: AccountId, *, endpoint: EndpointSource | None = None
    ) -> CatalogRoute | None:
        """Read the account's current route for model listings, off the event loop.

        None means the login instance is unknown: the home is below the feature's
        epoch, the account has no ID yet, or the registry cannot be read. Callers
        then make no decision from listings. Reads only accounts.json.
        """
        try:
            with self._read_home() as home_fd:
                home = self._catalog_home(home_fd)
                login_id = self._read_registry(home_fd)["catalog_login_ids"].get(str(account))
            if login_id is None or not self._catalog_login_ids_enabled():
                return None
        except (AccountError, OSError, StorageFormatError) as exc:
            raise_if_out_of_files(exc, "account registry")
            return None
        return _catalog_route(home, account, login_id, endpoint)

    def publish_catalog_route(
        self, account: AccountId, *, endpoint: EndpointSource | None = None
    ) -> CatalogRoute | None:
        """Return the route, first giving a registered account without an ID a new one.

        For accounts registered before the feature's epoch. It holds the registry and
        lifecycle locks, rechecks the record, and never reads or refreshes a credential.
        The ID is new and random, so no listing published before can match it.
        """
        with self.credential_guard(account, timeout=credential_wait_timeout_seconds()) as home_fd:
            if not self._catalog_login_ids_enabled():
                return None
            value = self._read_registry(home_fd)
            key = str(account)
            if key not in value["accounts"]:
                return None
            if key not in value["catalog_login_ids"]:
                value["catalog_login_ids"][key] = secrets.token_hex(16)
                self._write_registry(home_fd, value)
            return _catalog_route(self._catalog_home(home_fd), account, value["catalog_login_ids"][key], endpoint)

    def migrate(self) -> tuple[str, ...]:
        warnings: list[str] = []
        with self._home() as home_fd:
            if not any(
                _exists(home_fd, name)
                for name in (
                    "anthropic-oauth.json",
                    "codex-oauth.json",
                    "accounts.json",
                    "accounts",
                    "account-locks",
                )
            ):
                return ()
            with self._lock_at(home_fd, ".accounts-migration.lock"):
                with self._keeping_unreadable(warnings), self._registry_guard(home_fd):
                    state, value = self._load_registry(home_fd)
                    if state is not _Registry.BROKEN:
                        for root, provider, name, _ in self._list_orphan_directories(
                            home_fd, set(value["accounts"])
                        ):
                            if root == "accounts" and provider == "openai":
                                with self._keeping_unreadable(warnings):
                                    try:
                                        account = AccountId(provider, name)
                                    except ValueError:
                                        continue
                                    try:
                                        with self._lifecycle_guard(home_fd, account):
                                            self._recover_openai(home_fd, account)
                                    except (AccountError, ValueError):
                                        warnings.append(f"kept {account}: pending API key could not be recovered")
                        state, value = self._load_registry(home_fd)
                    if state is _Registry.LOADED:
                        self._sweep_orphan_directories(
                            home_fd, set(value["accounts"]), warnings
                        )
                    elif (
                        state is _Registry.BROKEN
                        or self._has_unregistered_account_directories(home_fd, set())
                    ):
                        warnings.append(_UNSAFE_REGISTRY_WARNINGS[state])
                    if state is _Registry.BROKEN:
                        # Not logged: every later registry read raises this
                        # same line, so the CLI would print it twice.
                        return tuple(warnings)
                    if state is _Registry.MISSING and warnings:
                        logger.warning("%s", warnings[-1])
                for provider in ("anthropic", "codex"):
                    with self._keeping_unreadable(warnings):
                        self._migrate_provider(home_fd, provider, warnings)
        return tuple(warnings)

    def refuse_orphaning_registration(self, account: AccountId) -> None:
        """Fail before a login starts if its registration would be refused."""

        with self._home() as home_fd:
            self._refuse_orphaning_registration(home_fd, account)

    @contextmanager
    def _keeping_unreadable(self, warnings: list[str]) -> Iterator[None]:
        """The one owner of a failed read at startup: warn, keep every file, go on."""

        try:
            yield
        except OSError as exc:
            if exc.errno in (errno.EMFILE, errno.ENFILE):
                raise
            code = errno.errorcode.get(exc.errno or 0, "unknown error")
            reason = f"{code}: {os.strerror(exc.errno)}" if exc.errno else code
            warning = (
                f"kept every account file: account migration failed ({reason}); "
                "fix it, then restart zeta"
                if exc.filename is None  # e.g. ENOSPC from os.write: no path to name
                else f"kept {_failed_path(self.home, exc.filename)}: could not be read "
                f"or written ({reason}); fix its permissions, then restart zeta"
            )
            if warning not in warnings:  # each later step trips on the same path
                warnings.append(warning)
                logger.warning("%s", warning)

    def _migrate_provider(
        self, home_fd: int, provider: str, warnings: list[str]
    ) -> None:
        account = AccountId(provider, "default")
        legacy_name = f"{provider}-oauth.json"
        legacy_path = self.home / legacy_name
        with (
            self._registry_guard(home_fd),
            self._lifecycle_guard(home_fd, account),
            credential_file_lock(legacy_path),
        ):
            if self._registering_would_orphan(home_fd, account):
                return
            try:
                self._recover_account(home_fd, account)
            except AccountError:
                pass  # an unreadable account file: choose_login keeps it, a new login replaces it
            if not _exists_regular(home_fd, legacy_name):
                return
            try:
                with _open_account_directory(home_fd, account) as account_fd:
                    account_tokens = _tokens_or_unreadable(account_fd, "oauth.json")
            except FileNotFoundError:
                account_tokens = None
            keep = choose_login(account_tokens, _tokens_or_unreadable(home_fd, legacy_name))
            # read before creating the account directory: a failed read leaves no trace
            try:
                tokens = _read_tokens(home_fd, legacy_name) if keep is LoginToKeep.LEGACY else None
            except AccountError:
                problem = f"kept {legacy_path}: it is not a valid OAuth login; move it aside or delete it"
            else:
                problem = None if keep is not LoginToKeep.BOTH else (
                    f"kept {self.credential_path(account)} and {legacy_path}: "
                    "could not tell which login is newer; delete the one you do not want"
                )
            if problem is not None:
                warnings.append(f"{problem}, then restart zeta")
                logger.warning("%s", warnings[-1])
                return
            registered = str(account) in self._read_registry(home_fd)["accounts"]
            if registered and tokens is not None:
                self._replace_catalog_login_id(home_fd, account)
            with _account_directory(home_fd, account) as account_fd:
                if tokens is not None:
                    self._stage_account_tokens(account_fd, account, tokens)
                if not registered:
                    self._register_account(home_fd, account)
                _delete_publication_pending(account_fd)
            _unlink_legacy(home_fd, legacy_name)

    def _stage_account_tokens(
        self, account_fd: int, account: AccountId, tokens: OAuthTokens
    ) -> None:
        tokens = _effective_tokens(account_fd, tokens)
        _publish_tokens(self.home, account_fd, tokens)
        credential = _read_optional_bytes(account_fd, "oauth.json")
        if credential is None:
            raise AccountError("OAuth credentials are invalid; login required")
        self._stage_publication(account_fd, account, credential)
        _verify_tokens(account_fd, tokens)

    def _stage_publication(self, account_fd: int, account: AccountId, credential: bytes) -> None:
        publish_mapping(
            self.home,
            account_fd,
            "publish-pending.json",
            _publication_record(account, credential),
            atomic_publish,
        )
        _fsync_directory(account_fd)

    def _write_registry(self, home_fd: int, value: dict[str, Any]) -> None:
        try:
            _registry_reference_index(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise AccountError(
                "account registry change is invalid; accounts.json was not changed"
            ) from exc
        raw = _read_optional(home_fd, "accounts.json")
        current = json.loads(raw) if raw is not None else {}
        mutations = [
            SetValue(("version",), 1),
            SetValue(("accounts",), value["accounts"]),
            SetValue(("defaults",), value["defaults"]),
            SetValue(("labels",), value["labels"]),
        ]
        # Absent below CATALOG_LOGIN_ID's epoch: only a login there adds the field.
        if value["catalog_login_ids"] or (isinstance(current, Mapping) and "catalog_login_ids" in current):
            mutations.append(SetValue(("catalog_login_ids",), value["catalog_login_ids"]))
        if isinstance(current, Mapping):
            for field in ("accounts", "defaults", "labels", "catalog_login_ids"):
                records = current.get(field)
                if not isinstance(records, Mapping):
                    continue
                for key in records:
                    if key not in value[field] and self._owns_registry_key(field, key):
                        mutations.append(DeleteValue((field, key)))
        with open_writer(self.home) as lease:
            lease.publish_json(
                home_fd,
                "accounts.json",
                mutations,
                atomic_publish,
            )
        _fsync_directory(home_fd)

    @staticmethod
    def _owns_registry_key(field: str, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if field == "defaults":
            return key in _PROVIDERS
        # accounts, labels and catalog_login_ids are keyed by account
        try:
            account = AccountId(*key.split(":", 1))
        except (TypeError, ValueError):
            return False
        return key == str(account)


def rename_account_command(store: AccountStore, args: str) -> str:
    requested = args.split()
    if len(requested) != 3 or requested[0] != "rename":
        return "usage: /accounts [rename provider:old new-label]"
    try:
        account = store.resolve_qualified_reference(requested[1])
        return store.rename(account, requested[2])
    except (AccountError, OSError, ValueError) as exc:
        return f"account unchanged: {exc}"


class _CredentialDriver(Protocol):
    auth_error_type: type[RuntimeError]
    http_error_type: type[RuntimeError]
    provider_label: str

    def bootstrap(self) -> OAuthTokens | None: ...

    def login_required_error(self, message: str) -> RuntimeError: ...

    async def refresh(
        self, refresh_token: str, client: httpx.AsyncClient
    ) -> OAuthTokens: ...

    def auth_headers(self, token: str) -> dict[str, str]: ...


CredentialGeneration = NewType("CredentialGeneration", bytes)


@dataclass(frozen=True, slots=True)
class ExistingCredentialAttempt:
    token: str = field(repr=False)
    generation: CredentialGeneration = field(repr=False)


class CredentialGuardLease:
    """A stack acquired off-loop that can be transferred to publication exactly once."""

    def __init__(self, stack: ExitStack, home_fd: int) -> None:
        self.home_fd = home_fd
        self._stack: ExitStack | None = stack

    def transfer(self) -> Callable[[], None]:
        if self._stack is None:
            raise RuntimeError("credential guard lease already transferred")
        stack, self._stack = self._stack, None
        return stack.close

    async def aclose(self) -> None:
        if self._stack is not None:
            await run_must_complete_thread_call(self.transfer())


class AccountCredentials:
    """Own one account's credential lifecycle behind a provider-facing seam."""

    def __init__(
        self, store: AccountStore, account: AccountId, driver: _CredentialDriver
    ) -> None:
        self.store = store
        self.account = account
        self._driver = driver
        self.path = store.credential_path(account)
        self.auth_error_type = driver.auth_error_type
        self.http_error_type = driver.http_error_type
        self.provider_label = driver.provider_label

    def read(self, *, lock_timeout: float | None = None) -> OAuthTokens | None:
        timeout = credential_wait_timeout_seconds() if lock_timeout is None else lock_timeout
        with self.store.lifecycle_guard(self.account, timeout=timeout) as home_fd:
            return _read_account_tokens(home_fd, self.account)

    def save(
        self,
        tokens: OAuthTokens,
        *,
        lock_timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        with self.store.credential_guard(self.account, timeout=lock_timeout) as home_fd:
            if cancel_event is not None and cancel_event.is_set():
                return
            self._publish(home_fd, tokens)
            self.store._refreshes.login_published(self.store, self.account)
        from .usage import clear_auth_error

        # after the credential locks: a usage refresh takes usage.lock, then them
        try:
            clear_auth_error(self.store, self.account)
        except OSError:
            pass  # the login is saved; the next usage refresh rewrites the label

    def bootstrap(self) -> OAuthTokens | None:
        with self.store.credential_guard(
            self.account, timeout=credential_wait_timeout_seconds()
        ) as home_fd:
            tokens = self.store._recover_account(home_fd, self.account)
            if tokens is not None:
                return tokens
            tokens = self._driver.bootstrap()
            if tokens is not None:
                self._publish(home_fd, tokens)
            return tokens

    async def access_token(
        self,
        client: httpx.AsyncClient,
        *,
        lock_timeout: float | None = None,
    ) -> str:
        """Return a valid access token, refreshing it under the account lock.

        Each lock wait defaults to the model-turn bound; callers outside a
        turn's retry loop pass ``credential_wait_timeout_seconds()``.
        """
        timeout = ACCOUNT_LOCK_TURN_WAIT_SECONDS if lock_timeout is None else lock_timeout
        return (await self._token(client, timeout)).token

    async def refresh_token(self, client: httpx.AsyncClient) -> str:
        return (await self._token(client, ACCOUNT_LOCK_TURN_WAIT_SECONDS, refresh=True)).token

    async def access_existing_token(self, client: httpx.AsyncClient) -> str:
        """Use only the selected account; never bootstrap ambient credentials."""
        return (await self._token(client, ACCOUNT_LOCK_TURN_WAIT_SECONDS, existing=True)).token

    async def refresh_existing_token(self, client: httpx.AsyncClient) -> str:
        """Refresh a catalog account without registry lookup or bootstrap."""
        return (await self._token(client, credential_wait_timeout_seconds(), refresh=True, existing=True)).token

    async def refresh_after_401(
        self, client: httpx.AsyncClient, rejected_access: str, *, existing: bool,
    ) -> str:
        """Reuse a valid replacement for the rejected bearer, or rotate under lock."""
        timeout = credential_wait_timeout_seconds() if existing else ACCOUNT_LOCK_TURN_WAIT_SECONDS
        return (await self._token(
            client, timeout, refresh=True, existing=existing, rejected_access=rejected_access,
        )).token

    async def access_existing_attempt(
        self, client: httpx.AsyncClient, borrow: AbstractAsyncContextManager[httpx.AsyncClient],
    ) -> ExistingCredentialAttempt:
        return await self._token(client, ACCOUNT_LOCK_TURN_WAIT_SECONDS, existing=True, borrow=borrow)

    async def refresh_existing_attempt(
        self, client: httpx.AsyncClient, borrow: AbstractAsyncContextManager[httpx.AsyncClient],
        failed_generation: CredentialGeneration,
    ) -> ExistingCredentialAttempt:
        return await self._token(
            client, credential_wait_timeout_seconds(), refresh=True, existing=True,
            borrow=borrow, failed_generation=failed_generation,
        )

    async def _token(
        self,
        client: httpx.AsyncClient,
        timeout: float,
        *,
        refresh: bool = False,
        existing: bool = False,
        borrow: AbstractAsyncContextManager[httpx.AsyncClient] | None = None,
        failed_generation: CredentialGeneration | None = None,
        rejected_access: str | None = None,
    ) -> ExistingCredentialAttempt:
        owner = self.store._refreshes
        bounded = existing and borrow is not None
        async with owner.reserve(self.store, self.account) as task:
            if task is not None:
                return await owner.observe(task, join=False)
            lending = _refresh_client_borrow.get()
            if borrow is None and not existing and lending and lending[0] is client:
                borrow = lending[1]
            return await self._prepare_token(
                client, timeout, refresh, existing, borrow, failed_generation, bounded,
                rejected_access=rejected_access,
            )

    async def _prepare_token(
        self,
        client: httpx.AsyncClient,
        timeout: float,
        refresh: bool,
        existing: bool,
        borrow: AbstractAsyncContextManager[httpx.AsyncClient] | None,
        failed_generation: CredentialGeneration | None,
        bounded: bool,
        *,
        rejected_access: str | None,
    ) -> ExistingCredentialAttempt:
        owner = self.store._refreshes
        observed = None
        if refresh and failed_generation is None and rejected_access is None:
            observed = await asyncio.to_thread(self._token_snapshot)
        async with AsyncExitStack() as guard:
            if not existing and not await asyncio.to_thread(self.store.contains, self.account, timeout=timeout):
                async with self._async_guard(registry=True, timeout=timeout) as lease:
                    tokens = await run_must_complete_thread_call(lambda: self._bootstrap_locked(lease.home_fd))
                    if not refresh and tokens.is_valid():
                        return await run_must_complete_thread_call(lambda: self._existing_attempt(lease.home_fd))
                refresh = True  # Preserve the bootstrap path's refresh after reacquiring.
            lease = await guard.enter_async_context(self._async_guard(registry=False, timeout=timeout))
            if owner.requires_login(self.store, self.account):
                raise self.login_required_error()
            tokens, generation = await run_must_complete_thread_call(
                lambda: _read_account_credential(lease.home_fd, self.account)
            )
            if tokens is None:
                raise self.login_required_error()
            if rejected_access is not None:
                rotated = tokens.access_token != rejected_access
            else:
                rotated = (failed_generation is not None and failed_generation != generation
                           or observed is not None and tokens != observed)
            if tokens.is_valid() and (not refresh or rotated):
                return ExistingCredentialAttempt(tokens.access_token, generation)

            async def refresh_and_release() -> ExistingCredentialAttempt:
                async with AsyncExitStack() as transport, guard.pop_all():
                    refresh_client = client if borrow is None else await transport.enter_async_context(borrow)
                    return await self._refresh_locked(lease, tokens, refresh_client)

            task = owner.start(
                self.store, self.account, refresh_and_release(),
                bounded=bounded, network_timeout=OAUTH_REFRESH_TIMEOUT_SECONDS,
            )
            return await owner.observe(task, join=borrow is None)

    def _existing_attempt(self, home_fd: int) -> ExistingCredentialAttempt:
        tokens, generation = _read_account_credential(home_fd, self.account)
        if tokens is None:
            raise self.login_required_error()
        return ExistingCredentialAttempt(tokens.access_token, generation)

    def _token_snapshot(self) -> OAuthTokens | None:
        # Only the read under the credential guard is authoritative.
        try:
            with self.store._home() as home_fd:
                return _read_account_tokens(home_fd, self.account)
        except (AccountError, OSError):
            return None

    def _bootstrap_locked(self, home_fd: int) -> OAuthTokens:
        tokens = self.store._recover_account(home_fd, self.account)
        if tokens is None:
            tokens = self._driver.bootstrap()
            if tokens is None:
                raise self.login_required_error()
            self._publish(home_fd, tokens)
        return tokens

    async def refresh(
        self, refresh_token: str, client: httpx.AsyncClient
    ) -> OAuthTokens:
        return await self._driver.refresh(refresh_token, client)

    def auth_headers(self, token: str) -> dict[str, str]:
        return self._driver.auth_headers(token)

    def beta_header(self) -> str:
        return self._driver.beta_header()  # type: ignore[attr-defined, no-any-return]

    async def _refresh_locked(
        self, lease: CredentialGuardLease, tokens: OAuthTokens, client: httpx.AsyncClient
    ) -> ExistingCredentialAttempt:
        owner = self.store._refreshes
        remaining = owner.begin_network()
        try:
            refreshed = await asyncio.wait_for(self.refresh(tokens.refresh_token, client), timeout=remaining)
        except TimeoutError as exc:
            outcome = classify_oauth_refresh_failure(exception=exc)
            raise self.http_error_type(
                f"{self.provider_label} OAuth token refresh stalled",
                retryable=outcome is OAuthRefreshFailure.TRANSIENT,
            ) from exc
        def write() -> ExistingCredentialAttempt:
            self._write(lease.home_fd, refreshed)
            result = self._existing_attempt(lease.home_fd)
            return result

        return await owner.publish(write, lease.transfer)

    def _write(self, home_fd: int, tokens: OAuthTokens) -> None:
        with _account_directory(home_fd, self.account) as account_fd:
            discard_credential_temps(account_fd)
            tokens = _effective_tokens(account_fd, tokens)
            _publish_tokens(self.store.home, account_fd, tokens)
            _fsync_directory(account_fd)
            _verify_tokens(account_fd, tokens)

    def _publish(self, home_fd: int, tokens: OAuthTokens) -> None:
        value = self.store._read_registry(home_fd)
        self.store._check_reference_available(value, self.account, self.account.name)
        registered = str(self.account) in value["accounts"]
        if registered:
            with _account_directory(home_fd, self.account) as account_fd:
                publication.discard_unparseable_credential(account_fd, _tokens_from_bytes)
            self.store._replace_catalog_login_id(home_fd, self.account, value)
            self._write(home_fd, tokens)
            return
        self.store._refuse_orphaning_registration(home_fd, self.account)
        with _account_directory(home_fd, self.account) as account_fd:
            publication.discard_unparseable_credential(account_fd, _tokens_from_bytes)
            self.store._stage_account_tokens(account_fd, self.account, tokens)
        self.store._register_account(home_fd, self.account, value)
        with _open_account_directory(home_fd, self.account) as account_fd:
            _delete_publication_pending(account_fd)

    def login_required_error(self) -> RuntimeError:
        """Return the provider driver's missing-login error."""
        return self._driver.login_required_error(
            f"no {self.provider_label} OAuth login found; log in first"
        )

    @asynccontextmanager
    async def _async_guard(self, *, registry: bool, timeout: float) -> AsyncIterator[CredentialGuardLease]:
        guard = self.store.credential_guard if registry else self.store.lifecycle_guard

        def acquire() -> tuple[ExitStack, int]:
            stack = ExitStack()
            return stack, stack.enter_context(guard(self.account, wait=False))

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            try:
                stack, home_fd = await run_owned_thread_call(
                    acquire, lambda result: result[0].close(), close_is_thread_safe=True,
                )
            except AccountLockBusyError as exc:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise AccountCredentialLockTimeoutError(self.account) from exc
                await asyncio.sleep(min(0.05, remaining))
            else:
                break
        lease = CredentialGuardLease(stack, home_fd)
        try:
            yield lease
        finally:
            await lease.aclose()


def _catalog_route(
    home: HomeIdentity, account: AccountId, login_id: str, endpoint: EndpointSource | None
) -> CatalogRoute | None:
    if (endpoint is None) == (account.provider == "openai"):
        return None
    provider = "claude" if account.provider == "anthropic" else account.provider
    return CatalogRoute(home, provider, str(account), login_id, endpoint)


@contextmanager
def _bounded_guard(
    guard: Callable[[], AbstractContextManager[int]], timeout: float
) -> Iterator[int]:
    require_off_loop_lock("bounded account", AccountLoopThreadLockError)
    deadline = time.monotonic() + timeout
    while True:
        stack = ExitStack()
        try:
            home_fd = stack.enter_context(guard())
        except AccountLockBusyError as exc:
            stack.close()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AccountCredentialLockTimeoutError() from exc
            time.sleep(min(0.05, remaining))
        except BaseException:
            stack.close()
            raise
        else:
            break
    try:
        yield home_fd
    finally:
        stack.close()


@contextmanager
def _account_lock_directory(home_fd: int, account: AccountId) -> Iterator[int]:
    with ExitStack() as stack:
        locks_fd = stack.enter_context(
            _owned_fd(_mkdir_child_durable(home_fd, "account-locks"))
        )
        provider_fd = stack.enter_context(
            _owned_fd(_mkdir_child_durable(locks_fd, account.provider))
        )
        account_fd = stack.enter_context(
            _owned_fd(_mkdir_child_durable(provider_fd, account.name))
        )
        yield account_fd


@contextmanager
def unreadable_account_directory(account: AccountId) -> Iterator[None]:
    """The one owner of a failed open of one account's directory: a read error naming it.

    A missing directory and descriptor exhaustion keep their meaning (see raise_if_unreadable).
    """
    try:
        yield
    except OSError as exc:
        raise_if_unreadable(exc, f"account {account} directory")
        raise


@contextmanager
def _account_directory(home_fd: int, account: AccountId) -> Iterator[int]:
    with ExitStack() as stack:
        with unreadable_account_directory(account):
            accounts_fd = stack.enter_context(
                _owned_fd(_mkdir_child_durable(home_fd, "accounts"))
            )
            provider_fd = stack.enter_context(
                _owned_fd(_mkdir_child_durable(accounts_fd, account.provider))
            )
            account_fd = stack.enter_context(
                _owned_fd(_mkdir_child_durable(provider_fd, account.name))
            )
        if account.provider == "openai":
            _check_static_directories(home_fd, accounts_fd, provider_fd, account_fd)
        yield account_fd


@contextmanager
def _open_account_directory(home_fd: int, account: AccountId) -> Iterator[int]:
    with ExitStack() as stack:
        with unreadable_account_directory(account):
            accounts_fd = stack.enter_context(child_directory(home_fd, "accounts"))
            provider_fd = stack.enter_context(
                child_directory(accounts_fd, account.provider)
            )
            account_fd = stack.enter_context(child_directory(provider_fd, account.name))
        if account.provider == "openai":
            _check_static_directories(home_fd, accounts_fd, provider_fd, account_fd)
        yield account_fd


def _check_static_directories(*directories: int) -> None:
    for fd in directories:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise AccountError("API key directories must be owned by the current user and private (0700)")


def _token_bytes(tokens: OAuthTokens) -> bytes:
    return (json.dumps(tokens.to_dict(), separators=(",", ":")) + "\n").encode()


def _delete_publication_pending(directory_fd: int) -> None:
    try:
        os.unlink("publish-pending.json", dir_fd=directory_fd)
    except FileNotFoundError:
        return
    _fsync_directory(directory_fd)


def _effective_tokens(directory_fd: int, tokens: OAuthTokens) -> OAuthTokens:
    current = _read_optional_bytes(directory_fd, "oauth.json")
    if current is None or (tokens.email is not None and tokens.workspace is not None):
        return tokens
    previous = _tokens_from_bytes(current)
    return replace(
        tokens,
        email=tokens.email or previous.email,
        workspace=tokens.workspace or previous.workspace,
    )


def _publish_tokens(home: Path, directory_fd: int, tokens: OAuthTokens) -> None:
    publish_mapping(home, directory_fd, "oauth.json", tokens.to_dict(), atomic_publish)


def _verify_tokens(directory_fd: int, expected: OAuthTokens) -> None:
    if _read_tokens(directory_fd, "oauth.json") != expected:
        raise AccountError("account credential verification failed")


def _read_account_tokens(home_fd: int, account: AccountId) -> OAuthTokens | None:
    return _read_account_credential(home_fd, account)[0]


def _read_account_credential(home_fd: int, account: AccountId) -> tuple[OAuthTokens | None, CredentialGeneration]:
    try:
        with _open_account_directory(home_fd, account) as account_fd:
            credential = _read_optional_bytes(account_fd, "oauth.json")
            if credential is not None:
                tokens = _tokens_from_bytes(credential)
                return tokens, CredentialGeneration(hashlib.sha256(credential).digest())
    except FileNotFoundError:
        pass
    except AccountError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise_if_unreadable(exc, "OAuth credentials file")
        raise AccountError("OAuth credentials are invalid; login required") from exc
    return None, CredentialGeneration(b"")


def _listed_tokens(home_fd: int, account: AccountId) -> OAuthTokens | None:
    """Read one account's tokens for a listing: a bad or unreadable login lists it unavailable."""
    if account.provider == "openai":
        return None
    try:
        return _read_account_tokens(home_fd, account)
    except CredentialReadError as exc:
        if exc.errno in (errno.EMFILE, errno.ENFILE):
            raise  # nothing was read, so no account's state is known
        return None
    except (AccountError, ValueError, OverflowError, RecursionError):
        return None


def _read_tokens(directory_fd: int, name: str) -> OAuthTokens:
    try:
        credential = _read_optional_bytes(directory_fd, name)
        if credential is None:
            raise FileNotFoundError(name)
        return _tokens_from_bytes(credential)
    except AccountError:
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise_if_unreadable(exc, "OAuth credentials file")
        raise AccountError("OAuth credentials are invalid; login required") from exc


def _tokens_or_unreadable(
    directory_fd: int, name: str
) -> OAuthTokens | None | UnreadableLogin:
    try:
        credential = _read_optional_bytes(directory_fd, name)
        return None if credential is None else _tokens_from_bytes(credential)
    except (AccountError, OSError):
        return UnreadableLogin.TOKENS


def _read_optional_tokens(directory_fd: int, account: AccountId) -> OAuthTokens | None:
    try:
        credential = _read_optional_bytes(directory_fd, "oauth.json")
    except OSError as exc:
        raise_if_unreadable(exc, "OAuth credentials file")
        if exc.errno == errno.ELOOP:  # a symlinked login is a bad login, as in _read_tokens
            raise AccountError("OAuth credentials are invalid; login required") from exc
        raise
    return None if credential is None else _tokens_from_bytes(credential)


def _children(directory: Path) -> list[Path]:
    try:
        return [] if directory.is_symlink() else list(directory.iterdir())
    except OSError:  # missing, unreadable, or a file
        return []


def _failed_path(home: Path, name: str) -> Path:
    """Reads go through dir_fd, so an error names only the last component; find it."""

    roots = [home / "accounts", home / "account-locks"]
    providers = [root / provider for root in roots for provider in _PROVIDERS]
    accounts = [path for provider in providers for path in _children(provider)]
    files = [path for account in accounts for path in _children(account)]
    matches = [
        path
        for path in (home / name, *roots, *providers, *accounts, *files)
        if path.name == name and os.path.lexists(path)
    ]
    # the same name can sit in several trees: the unreadable one failed
    return next(
        (path for path in matches if not os.access(path, os.R_OK)),
        matches[0] if matches else home / name,
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate OAuth credential field")
    return value


def _tokens_from_bytes(credential: bytes) -> OAuthTokens:
    try:
        value = json.loads(credential, object_pairs_hook=_unique_object)
        if not isinstance(value, Mapping):
            raise TypeError
        return OAuthTokens.from_mapping(value, error_type=AccountError)
    except (AccountError, ValueError, TypeError, RecursionError, OverflowError):
        raise AccountError("OAuth credentials are invalid; login required") from None


def _exists_regular(directory_fd: int, name: str) -> bool:
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise AccountError("OAuth credentials are invalid; login required")
    return True


def _unlink_legacy(home_fd: int, name: str) -> None:
    _unlink_legacy_file(home_fd, name)
    _fsync_directory(home_fd)


def _unlink_legacy_file(home_fd: int, name: str) -> None:
    os.unlink(name, dir_fd=home_fd)
