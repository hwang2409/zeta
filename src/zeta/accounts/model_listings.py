"""Per-account model listings cached on disk: ``accounts/<provider>/<name>/models.json``.

One file per account serves every process on the machine. A writer holds
``account-locks/<provider>/<name>/models.lock`` (try-lock, never waits) and
replaces the whole file. A reader trusts a file only when it is exactly this
format for the reader's own route (home, account, login instance); anything
else is no listing, so admission admits. Nothing here reads a credential, and
the file holds model ids and nonsecret metadata only.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from ..core.session_files import SessionFileTooLarge, unlink_session_file
from ..models.catalog import (
    CatalogRoute,
    ModelListing,
    publish_newer_listing,
    retain_current_logins,
)
from ..oauth import raise_if_out_of_files
from ..storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    open_writer,
    reject_unknown_keys,
    require_closed_variant,
)
from .files import fsync_directory, read_optional_bytes
from .publication import atomic_publish
from .registry import MODEL_LISTING_FILE, MODEL_LISTING_LOCK, AccountError, AccountId
from .store import AccountLockBusyError, AccountStore, _open_account_directory

logger = logging.getLogger(__name__)

MAX_LISTING_BYTES = 256 * 1024
MAX_LISTED_MODELS = 1000
# Later than this past the reader's clock is a foreign or broken writer, not skew.
_FUTURE_SKEW_SECONDS = 60.0
# A listing loaded from disk decides only briefly unless a listing sync keeps it current.
HYDRATED_WINDOW_SECONDS = 30.0
_SOURCE = re.compile(r"[0-9a-f]{64}")
_MAX_ETAG_CHARS = 512


@dataclass(frozen=True, slots=True)
class ListedModel:
    id: str
    rank: int | None = None
    listed: bool = True


@dataclass(frozen=True, slots=True)
class ListingAttempt:
    started_at: float
    outcome: str
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CachedListing:
    """One account login's listing as stored; ``source`` is the sha256 of what was fetched."""

    route: CatalogRoute
    source: str
    complete: bool
    checked_at: float
    expires_at: float
    models: tuple[ListedModel, ...]
    etag: str | None = None
    attempt: ListingAttempt | None = None

    def listing(self, *, expires_at: float | None = None) -> ModelListing:
        return ModelListing(
            self.route.provider,
            frozenset(model.id for model in self.models),
            self.route,
            self.complete,
            self.checked_at,
            self.expires_at if expires_at is None else expires_at,
            frozenset(model.id for model in self.models if not model.listed),
        )


def _account(route: CatalogRoute) -> AccountId:
    provider, _, name = route.account.partition(":")
    return AccountId(provider, name)


def listings_enabled(store: AccountStore) -> bool:
    with open_writer(store.home, expected_identity=store._expected_identity) as lease:
        return feature_enabled(lease.observed_epoch, StorageFeature.MODEL_LISTING)


def _cacheable(store: AccountStore, route: CatalogRoute) -> bool:
    # openai-compatible listings are per endpoint and keep their own cache.
    return route.endpoint is None and listings_enabled(store)


@contextmanager
def listing_lock(store: AccountStore, account: AccountId) -> Iterator[None]:
    """Hold the account's ``models.lock`` without waiting; AccountLockBusyError when another holds it.

    One holder on the machine fetches and writes an account's listing at a time.
    """

    with store._home() as home_fd, store._account_lock(home_fd, account, MODEL_LISTING_LOCK, wait=False):
        yield


def write_cached_listing(store: AccountStore, cached: CachedListing, *, locked: bool = False) -> bool:
    """Replace the account's ``models.json``; False when nothing was written.

    Never waits for ``models.lock``: another writer holding it means this one skips;
    ``locked`` means the caller already holds it through ``listing_lock``. Waits briefly
    for the registry lock, so it runs off the event loop.
    Writes nothing below MODEL_LISTING's epoch, for a logged-out account, or for
    a login that is no longer current.
    """

    route = cached.route
    account = _account(route)
    try:
        if not _cacheable(store, route) or not _current(store, route):
            return False  # checked before the lock, so a logged-out account gets no lock directory
        with ExitStack() as stack:
            if not locked:
                stack.enter_context(listing_lock(store, account))
            home_fd = stack.enter_context(store._home())
            # logout removes the directory under this guard: check and publish as one step
            stack.enter_context(store._registry_guard(home_fd))
            if store._catalog_home(home_fd) != route.home or (
                store._read_registry(home_fd)["catalog_login_ids"].get(str(account)) != route.login_id
            ):
                return False
            account_fd = stack.enter_context(_open_account_directory(home_fd, account))
            atomic_publish(account_fd, MODEL_LISTING_FILE, _encode(cached))
            fsync_directory(account_fd)
        return True
    except AccountLockBusyError:
        return False
    except FileNotFoundError:
        return False  # logged out after the registry read
    except (AccountError, OSError, ValueError) as exc:
        raise_if_out_of_files(exc, "model listing")
        logger.warning("model listing write failed: %s", type(exc).__name__)
        return False


def _current(store: AccountStore, route: CatalogRoute) -> bool:
    with store._read_home() as home_fd:
        return (
            store._catalog_home(home_fd) == route.home
            and store._read_registry(home_fd)["catalog_login_ids"].get(route.account) == route.login_id
        )


def read_cached_listing(
    store: AccountStore, route: CatalogRoute, *, now: float | None = None
) -> CachedListing | None:
    """The stored listing for exactly ``route``, or None. Never raises for bad content."""

    account = _account(route)
    try:
        if not _cacheable(store, route):
            return None
        with store._read_home() as home_fd:
            if store._catalog_home(home_fd) != route.home:
                return None
            with _open_account_directory(home_fd, account) as account_fd:
                raw = read_optional_bytes(account_fd, MODEL_LISTING_FILE, limit=MAX_LISTING_BYTES)
    except FileNotFoundError:
        return None
    except SessionFileTooLarge:
        raw = b""  # it can never parse within the bound
    except (AccountError, OSError, ValueError) as exc:
        raise_if_out_of_files(exc, "model listing")
        logger.warning("model listing read failed: %s", type(exc).__name__)
        return None
    if raw is None:
        return None
    value = _parse(raw)
    if value is None:
        _discard_unparseable(store, account)
        return None
    try:
        return _decode(value, route, time.time() if now is None else now)
    except (KeyError, TypeError, ValueError):
        return None  # foreign: another version, login, or home; the next write replaces it


def hydrate_listing(store: AccountStore, route: CatalogRoute, *, now: float | None = None) -> None:
    """Publish the route's stored listing into this process, capped to a short decisive window.

    Off the event loop, when a backend captures its route. A process with no
    listing sync may refuse from the file only for ``HYDRATED_WINDOW_SECONDS``.
    """

    now = time.time() if now is None else now
    cached = read_cached_listing(store, route, now=now)
    if cached is None:
        return
    expires_at = min(cached.expires_at, now + HYDRATED_WINDOW_SECONDS)
    if cached.complete and expires_at <= cached.checked_at:
        return  # checked slightly in the future: it cannot decide before the cap ends
    publish_newer_listing(cached.listing(expires_at=expires_at))


def sync_current_logins(store: AccountStore) -> dict[AccountId, tuple[CatalogRoute, CachedListing | None]]:
    """Make this process's listings match the home: drop replaced logins, load stored windows.

    Listings of logins another process replaced or removed are dropped. Each current
    login's stored listing is published with its full decisive window, so a process
    that runs this sync may refuse from a listing another process fetched. Returns
    each current anthropic or codex login's route and stored listing.
    """

    try:
        with store._read_home() as home_fd:
            home = store._catalog_home(home_fd)
            registry = store._read_registry(home_fd)
            current = dict(registry["catalog_login_ids"])
            registered = set(registry["accounts"])
    except FileNotFoundError:
        return {}
    except (AccountError, OSError, StorageFormatError) as exc:
        raise_if_out_of_files(exc, "account registry")
        return {}  # an unreadable registry decides nothing; the next sync retries
    retain_current_logins(home, current)
    routes: dict[AccountId, tuple[CatalogRoute, CachedListing | None]] = {}
    for key, login_id in current.items():
        provider, _, name = key.partition(":")
        if provider not in {"anthropic", "codex"} or key not in registered:
            continue
        try:
            account = AccountId(provider, name)
            route = CatalogRoute(home, "claude" if provider == "anthropic" else provider, key, login_id)
        except (AccountError, ValueError):
            continue
        cached = read_cached_listing(store, route)
        if cached is not None:
            publish_newer_listing(cached.listing())
        routes[account] = (route, cached)
    return routes


def unlink_cached_listing(home_fd: int, account: AccountId) -> None:
    """Remove the account's listing file; its login is being replaced."""

    try:
        with _open_account_directory(home_fd, account) as account_fd:
            unlink_session_file(account_fd, MODEL_LISTING_FILE)
    except FileNotFoundError:
        return


def _discard_unparseable(store: AccountStore, account: AccountId) -> None:
    """Under the try-lock, unlink the file only if it still does not parse."""

    try:
        with store._home() as home_fd, ExitStack() as stack:
            if str(account) not in store._read_registry(home_fd)["accounts"]:
                return
            stack.enter_context(store._account_lock(home_fd, account, MODEL_LISTING_LOCK, wait=False))
            account_fd = stack.enter_context(_open_account_directory(home_fd, account))
            try:
                raw = read_optional_bytes(account_fd, MODEL_LISTING_FILE, limit=MAX_LISTING_BYTES)
            except SessionFileTooLarge:
                raw = b""
            if raw is not None and _parse(raw) is None:
                unlink_session_file(account_fd, MODEL_LISTING_FILE)
    except FileNotFoundError:
        return
    except (AccountError, OSError, ValueError) as exc:
        raise_if_out_of_files(exc, "model listing")
        if not isinstance(exc, AccountLockBusyError):
            logger.warning("model listing cleanup failed: %s", type(exc).__name__)


def _parse(raw: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _encode(cached: CachedListing) -> bytes:
    route = cached.route
    attempt = cached.attempt
    value = {
        "version": 1,
        "account": route.account,
        "login_id": route.login_id,
        "home": {"device": route.home.device, "inode": route.home.inode, "path": route.home.path},
        "source": cached.source,
        "complete": cached.complete,
        "checked_at": cached.checked_at,
        "expires_at": cached.expires_at,
        "etag": cached.etag,
        "models": [{"id": m.id, "rank": m.rank, "listed": m.listed} for m in cached.models],
        "attempt": None if attempt is None else {
            "started_at": attempt.started_at, "outcome": attempt.outcome, "error": attempt.error,
        },
    }
    # Validate what is written exactly as a reader would, so no writer publishes a foreign file.
    _decode(value, route, cached.checked_at)
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _time(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("invalid listing time")
    return float(value)


def _decode(value: dict[str, Any], route: CatalogRoute, now: float) -> CachedListing:
    reject_unknown_keys(value, "account_model_listing")
    require_closed_variant("account_model_listing.version", value["version"])
    if (
        value["account"] != route.account
        or value["login_id"] != route.login_id
        or _home(value["home"]) != (route.home.device, route.home.inode, route.home.path)
    ):
        raise ValueError("listing is for another route")
    source, complete, etag = value["source"], value["complete"], value["etag"]
    if type(source) is not str or not _SOURCE.fullmatch(source) or type(complete) is not bool:
        raise ValueError("invalid listing source")
    if etag is not None and (type(etag) is not str or not etag.isprintable() or len(etag) > _MAX_ETAG_CHARS):
        raise ValueError("invalid listing etag")
    checked_at, expires_at = _time(value["checked_at"]), _time(value["expires_at"])
    if expires_at <= checked_at or checked_at > now + _FUTURE_SKEW_SECONDS:
        raise ValueError("invalid listing window")
    entries = value["models"]
    if type(entries) is not list or len(entries) > MAX_LISTED_MODELS:
        raise ValueError("invalid listing models")
    models = tuple(_model(entry) for entry in entries)
    cached = CachedListing(
        route, source, complete, checked_at, expires_at, models, etag, _attempt(value["attempt"]),
    )
    if len(cached.listing().models) != len(models):
        raise ValueError("listing holds an invalid or repeated model id")
    return cached


def _home(value: object) -> tuple[int, int, str]:
    if type(value) is not dict:
        raise ValueError("invalid listing home")
    reject_unknown_keys(value, "account_model_listing.home")
    device, inode, path = value["device"], value["inode"], value["path"]
    if type(device) is not int or type(inode) is not int or type(path) is not str:
        raise ValueError("invalid listing home")
    return device, inode, path


def _model(entry: object) -> ListedModel:
    if type(entry) is not dict:
        raise ValueError("invalid listed model")
    reject_unknown_keys(entry, "account_model_listing.model")
    model_id, rank, listed = entry["id"], entry["rank"], entry["listed"]
    if type(model_id) is not str or (rank is not None and (type(rank) is not int or rank < 0)) or type(listed) is not bool:
        raise ValueError("invalid listed model")
    return ListedModel(model_id, rank, listed)


def _attempt(value: object) -> ListingAttempt | None:
    if value is None:
        return None
    if type(value) is not dict:
        raise ValueError("invalid listing attempt")
    reject_unknown_keys(value, "account_model_listing.attempt")
    outcome = require_closed_variant("account_model_listing.attempt_outcome", value["outcome"])
    error = value["error"]
    if error is not None:
        require_closed_variant("account_model_listing.attempt_error", error)
    return ListingAttempt(_time(value["started_at"]), str(outcome), error)
