"""AccountStore's owner of catalog_login_ids, the login instances that key model listings."""

from __future__ import annotations

import os
import secrets
from typing import Any

from ..models.catalog import (
    CatalogRoute,
    EndpointSource,
    HomeIdentity,
    forget_account_listings,
)
from ..oauth import raise_if_out_of_files
from ..storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    open_writer,
)
from .home import home_identity
from .registry import AccountError, AccountId


class _CatalogLoginIds:
    """Mixed into AccountStore, which provides the home, registry, and lock methods used here.

    A catalog_login_id names one login instance for model listings. Every new
    credential instance gets a new random one; token refreshes keep it. It is
    never derived from a credential, and nothing here reads one.
    """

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
        never wrongly reused. The old login's ``models.json`` is removed too.
        """
        from .model_listings import unlink_cached_listing

        value = value or self._read_registry(home_fd)
        registered = str(account) in value["accounts"]
        if registered and self._catalog_login_ids_enabled():
            value["catalog_login_ids"][str(account)] = secrets.token_hex(16)
            self._write_registry(home_fd, value)
        if registered:
            unlink_cached_listing(home_fd, account)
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
        from .store import credential_wait_timeout_seconds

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


class CatalogRouteSnapshot:
    """Mixed into a credential owner: its login's listing route, captured off the event loop.

    Request-time admission reads only ``catalog_route``, so it does no I/O. None (not
    captured, or an unknown login) admits. A login this owner saves captures again. A
    login replaced in this process forgets its listings at once; one replaced in another
    process is dropped by the listing sync, and until then a stale snapshot may still
    match the old login's listing.
    """

    store: Any
    account: AccountId
    catalog_route: CatalogRoute | None = None
    _route_endpoint: EndpointSource | None = None

    def capture_catalog_route(self, endpoint: EndpointSource | None = None) -> None:
        """Off the event loop, when the backend is built: read the account's current route.

        Also loads that route's cached listing from disk into this process.
        """
        from .model_listings import hydrate_listing

        self._route_endpoint = endpoint
        self.catalog_route = self.store.catalog_route(self.account, endpoint=endpoint)
        if self.catalog_route is not None:
            hydrate_listing(self.store, self.catalog_route)

    def _recapture_catalog_route(self) -> None:
        if self.catalog_route is not None:
            self.capture_catalog_route(self._route_endpoint)


def _catalog_route(
    home: HomeIdentity, account: AccountId, login_id: str, endpoint: EndpointSource | None
) -> CatalogRoute | None:
    if (endpoint is None) == (account.provider == "openai"):
        return None
    provider = "claude" if account.provider == "anthropic" else account.provider
    return CatalogRoute(home, provider, str(account), login_id, endpoint)
