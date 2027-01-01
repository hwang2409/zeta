"""The non-refreshing credential for a named OpenAI-compatible account."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import stat
from typing import TYPE_CHECKING, Protocol

from ..core.session_files import SessionFileTooLarge, read_session_file
from ..oauth import raise_if_out_of_files
from ._credential_identity import _credential_selection, credential_fingerprint
from .catalog_login import CatalogRouteSnapshot
from .files import fsync_directory
from .publication import atomic_publish, publish_mapping
from .registry import (
    AccountError,
    AccountId,
    AccountUnavailableError,
    credential_filename,
)

if TYPE_CHECKING:
    from .store import AccountStore


MAX_API_KEY_LENGTH = 4096


class _Cancellation(Protocol):
    def is_set(self) -> bool: ...


def valid_api_key(value: object) -> bool:
    return (
        type(value) is str and 0 < len(value) <= MAX_API_KEY_LENGTH
        and all("!" <= character <= "~" for character in value)
    )


def static_bytes(fd: int, account: AccountId) -> bytes | None:
    def private(info: os.stat_result) -> None:
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise AccountError("API key file must be owned by the current user and private (0600)")

    try:
        return read_session_file(fd, credential_filename(account.provider), limit=64 * 1024, check=private)
    except FileNotFoundError:
        return None
    except SessionFileTooLarge:
        raise AccountError("API key file is invalid; sign in or import a key again") from None


def parse_static_key(raw: bytes) -> tuple[str, bool]:
    try:
        value = json.loads(raw) if len(raw) <= 64 * 1024 else None
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict) or not valid_api_key(value.get("key")):
        raise AccountError("API key file is invalid; sign in or import a key again")
    rejected = value.get("rejected", False)
    if type(rejected) is not bool:
        raise AccountError("API key file is invalid; sign in or import a key again")
    return value["key"], rejected


def listed_static_key(home_fd: int, account: AccountId) -> bool:
    from .store import _open_account_directory

    try:
        with _open_account_directory(home_fd, account) as fd:
            raw = static_bytes(fd, account)
            return raw is not None and not parse_static_key(raw)[1]
    except OSError as exc:
        raise_if_out_of_files(exc, "API key file")
        return False
    except (ValueError, AccountError):
        return False


class StaticCredentials(CatalogRouteSnapshot):
    def __init__(self, store: AccountStore, account: AccountId) -> None:
        if account.provider != "openai":
            raise ValueError("static credentials require an openai account")
        self.store = store
        self.account = account
        self.path = store.credential_path(account)

    def read(self, *, lock_timeout: float | None = None) -> str | None:
        from .store import _open_account_directory, credential_wait_timeout_seconds

        selection = _credential_selection.get()
        try:
            with (
                self.store.credential_guard(self.account, timeout=(
                    credential_wait_timeout_seconds() if lock_timeout is None else lock_timeout
                )) as home_fd,
                _open_account_directory(home_fd, self.account) as fd,
            ):
                if selection is not None:
                    selection.record(credential_fingerprint(self))
                if str(self.account) not in self.store._read_registry(home_fd)["accounts"]:
                    return None
                raw = static_bytes(fd, self.account)
                if raw is not None:
                    key, rejected = parse_static_key(raw)
                    if not rejected:
                        return key
        except FileNotFoundError:
            if selection is not None:
                selection.record(None)
        except (OSError, ValueError) as exc:
            if isinstance(exc, OSError):
                raise_if_out_of_files(exc, "API key file")
            raise self.login_required_error() from None
        return None

    def login_required_error(self) -> AccountError:
        return AccountUnavailableError(
            f"account {self.account} is unavailable; sign in again or run "
            f"'zeta login openai --account {self.account.name} --paste --replace'"
        )

    async def access_token(self) -> str:
        key = await asyncio.to_thread(self.read)
        if key is None:
            raise self.login_required_error()
        return key

    def save(self, key: str, *, lock_timeout: float | None = None, cancel_event: _Cancellation | None = None) -> None:
        from .store import (
            _account_directory,
            _delete_publication_pending,
            credential_wait_timeout_seconds,
        )

        if not valid_api_key(key):
            raise AccountError("invalid API key; paste a single key without whitespace")
        with self.store.credential_guard(
            self.account, timeout=credential_wait_timeout_seconds() if lock_timeout is None else lock_timeout,
        ) as home_fd:
            self.store.require_openai_format()
            value = self.store._read_registry(home_fd)
            self.store._check_reference_available(value, self.account, self.account.name)
            registering = str(self.account) not in value["accounts"]
            if registering:
                self.store._refuse_orphaning_registration(home_fd, self.account)
            if cancel_event is not None and cancel_event.is_set():
                return
            with _account_directory(home_fd, self.account) as fd:
                static_bytes(fd, self.account)  # reject unsafe files before publication
                if registering:
                    raw = (json.dumps({"key": key, "rejected": False}) + "\n").encode()
                    self.store._stage_publication(fd, self.account, raw)
                    atomic_publish(fd, credential_filename(self.account.provider), raw)
                    fsync_directory(fd)
                else:
                    self.store._replace_catalog_login_id(home_fd, self.account, value)
                    self._write(fd, {"key": key, "rejected": False})
                raw = static_bytes(fd, self.account)
                if raw is None or parse_static_key(raw) != (key, False):
                    raise AccountError("API key publication could not be verified")
                if registering:
                    self.store._register_account(home_fd, self.account, value)
                _delete_publication_pending(fd)
        self._recapture_catalog_route()

    def reject(self, key: str) -> None:
        """Mark only the currently stored key, not a replacement made in flight."""
        from .store import _open_account_directory, credential_wait_timeout_seconds

        try:
            with self.store.credential_guard(
                self.account, timeout=credential_wait_timeout_seconds()
            ) as home_fd:
                if str(self.account) not in self.store._read_registry(home_fd)["accounts"]:
                    return
                with _open_account_directory(home_fd, self.account) as fd:
                    raw = static_bytes(fd, self.account)
                    if raw is not None:
                        current, rejected = parse_static_key(raw)
                        if not rejected and hmac.compare_digest(current, key):
                            self._write(fd, {"rejected": True})
        except FileNotFoundError:
            pass

    def _write(self, fd: int, fields: dict) -> None:
        publish_mapping(
            self.store.home, fd, credential_filename(self.account.provider), fields, atomic_publish,
        )
        fsync_directory(fd)
