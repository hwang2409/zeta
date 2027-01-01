"""Per-account models.json: gated, whole-file, route-exact, and dropped with its login."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import pytest

from tests.support.credentials import (
    FixtureAccountCredentials,
    named_account_credentials,
)
from tests.support.owned import hang_guard
from zeta.accounts import AccountId, AccountStore, model_listings
from zeta.accounts import logout as logout_files
from zeta.accounts.model_listings import (
    MAX_LISTING_BYTES,
    CachedListing,
    ListedModel,
    hydrate_listing,
    listing_lock,
    read_cached_listing,
    sync_current_logins,
    write_cached_listing,
)
from zeta.accounts.registry import MODEL_LISTING_LOCK
from zeta.accounts.static import StaticCredentials
from zeta.codex import CodexCredentialDriver
from zeta.models import catalog
from zeta.models.catalog import (
    CatalogRoute,
    EndpointSource,
    model_refusal,
    publish_listing,
)
from zeta.oauth import OAuthTokens

ACCOUNT = AccountId("codex", "work1")
ENDPOINT = EndpointSource("alpha", "generic", "https://models.example/v1")


@pytest.fixture(autouse=True)
def _listings(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate the process-wide listings from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})


def tokens(name: str) -> OAuthTokens:
    return OAuthTokens(f"{name}-access", f"{name}-refresh", 9_999_999_999)


def cached(route: CatalogRoute, *models: str) -> CachedListing:
    now = time.time()
    return CachedListing(route, "a" * 64, True, now, now + 2700, tuple(ListedModel(m) for m in models))


def listing_file(home: Path, account: AccountId = ACCOUNT) -> Path:
    return home / "accounts" / account.provider / account.name / "models.json"


def logged_in(home: Path) -> tuple[AccountStore, CatalogRoute]:
    named_account_credentials(home, "codex", "work1").save(tokens("one"))
    store = AccountStore(home)
    route = store.catalog_route(ACCOUNT)
    assert route is not None
    return store, route


@pytest.mark.parametrize(
    ("mutate", "unlinked"),
    [
        pytest.param(lambda v: b"{not json", True, id="bad-json"),
        pytest.param(lambda v: b" " * (MAX_LISTING_BYTES + 1), True, id="oversize"),
        pytest.param(lambda v: {**v, "version": 2}, False, id="version-2"),
        pytest.param(lambda v: {**v, "future-field": True}, False, id="unknown-key"),
        pytest.param(lambda v: {**v, "login_id": "f" * 32}, False, id="other-login"),
        pytest.param(lambda v: {**v, "home": {**v["home"], "inode": v["home"]["inode"] + 1}}, False, id="other-home"),
        pytest.param(
            lambda v: {**v, "checked_at": time.time() + 3600, "expires_at": time.time() + 7200},
            False, id="future-checked-at",
        ),
        pytest.param(
            lambda v: {**v, "models": [{"id": f"gpt-{i}", "rank": i, "listed": True} for i in range(1001)]},
            False, id="too-many-ids",
        ),
        pytest.param(
            lambda v: {**v, "models": [*v["models"], {"id": "bad id", "rank": None, "listed": True}]},
            False, id="bad-id",
        ),
    ],
)
def test_models_json_corrupt_or_foreign_admits(tmp_path: Path, mutate, unlinked: bool) -> None:
    store, route = logged_in(tmp_path)
    assert write_cached_listing(store, cached(route, "gpt-a"))
    hydrate_listing(store, route)
    assert model_refusal(route, "gpt-b") is not None, "the valid file must refuse, or the cases below prove nothing"
    changed = mutate(json.loads(listing_file(tmp_path).read_bytes()))
    listing_file(tmp_path).write_bytes(changed if isinstance(changed, bytes) else json.dumps(changed).encode())
    catalog._LISTINGS = {}

    assert read_cached_listing(store, route) is None
    hydrate_listing(store, route)

    assert model_refusal(route, "gpt-b") is None, "corrupt or foreign content must admit"
    assert listing_file(tmp_path).exists() is not unlinked, "only content that does not parse is unlinked"


_OLD_EPOCH_WRITE = """
import json, sys, time
from pathlib import Path
from tests.support.credentials import named_account_credentials
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.model_listings import CachedListing, ListedModel, read_cached_listing, write_cached_listing
from zeta.models.catalog import CatalogRoute
from zeta.oauth import OAuthTokens
from zeta.storage_format import advance

home = Path(sys.argv[1])
advance(home, expected_epoch=0, target_epoch=29)
named_account_credentials(home, "codex", "work1").save(OAuthTokens("a", "r", 9_999_999_999))
store = AccountStore(home)
with store._home() as home_fd:
    route = CatalogRoute(store._catalog_home(home_fd), "codex", "codex:work1", "0" * 32)
now = time.time()
listing = CachedListing(route, "a" * 64, True, now, now + 2700, (ListedModel("gpt-a"),))
print(json.dumps([
    store.catalog_route(AccountId("codex", "work1")) is None,
    write_cached_listing(store, listing),
    read_cached_listing(store, route) is None,
]))
"""


def test_models_json_not_written_below_epoch(tmp_path: Path) -> None:
    # A separate process owns the epoch-29 writer (main's epoch before this port), as for the
    # catalog login id gate; a hand-built route stands in for one the home cannot publish yet.
    result = subprocess.run(
        (sys.executable, "-c", _OLD_EPOCH_WRITE, str(tmp_path)),
        capture_output=True, text=True, timeout=hang_guard(60), cwd=Path(__file__).parents[1], check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [True, False, True], "epoch 29 has no route and writes no model listing file"
    assert not listing_file(tmp_path).exists()
    assert not (tmp_path / "account-locks" / "codex" / "work1" / "models.lock").exists()


def test_relogin_unlinks_listing_and_sync_drops_old_login(tmp_path: Path) -> None:
    named_account_credentials(tmp_path, "codex", "work1").save(tokens("one"))
    # Two stores on one home stand in for two processes.
    store_a, store_b = AccountStore(tmp_path), AccountStore(tmp_path)
    owner_b = FixtureAccountCredentials(store_b, ACCOUNT, CodexCredentialDriver())
    owner_b.capture_catalog_route()
    old = owner_b.catalog_route
    assert old is not None
    old_listing = cached(old, "gpt-a")
    assert write_cached_listing(store_b, old_listing)
    owner_b.capture_catalog_route()
    assert model_refusal(old, "gpt-b") is not None, "B hydrates the shared file at route capture"

    FixtureAccountCredentials(store_a, ACCOUNT, CodexCredentialDriver()).save(tokens("two"))

    assert not listing_file(tmp_path).exists(), "a relogin removes the old login's file"
    # A's in-process forget reached B's memory too; restore what B's process would still hold.
    publish_listing(old_listing.listing())
    assert model_refusal(old, "gpt-b") is not None
    sync_current_logins(store_b)
    assert owner_b.catalog_route == old, "B's backend keeps its stale route"
    assert model_refusal(old, "gpt-b") is None, "the sync drops the replaced login's listing, so B admits"
    assert not write_cached_listing(store_b, old_listing), "a stale writer cannot publish the old login"
    assert not listing_file(tmp_path).exists()


def test_save_recaptures_route(tmp_path: Path) -> None:
    owner = named_account_credentials(tmp_path, "codex", "work1")
    owner.save(tokens("one"))
    owner.capture_catalog_route()
    first = owner.catalog_route
    assert first is not None
    publish_listing(cached(first, "gpt-a").listing())
    assert model_refusal(first, "gpt-b") is not None

    owner.save(tokens("two"))

    assert owner.catalog_route is not None and owner.catalog_route.login_id != first.login_id
    assert owner.catalog_route == AccountStore(tmp_path).catalog_route(ACCOUNT)
    assert model_refusal(first, "gpt-b") is None, "the old login's listing is gone"

    account = AccountId("openai", "key")
    static = StaticCredentials(AccountStore(tmp_path), account)
    static.save("sk-" + "1" * 40)
    static.capture_catalog_route(ENDPOINT)
    before = static.catalog_route
    assert before is not None
    static.save("sk-" + "2" * 40)
    assert static.catalog_route is not None and static.catalog_route.login_id != before.login_id
    assert static.catalog_route.endpoint == ENDPOINT, "the recapture keeps the endpoint"


def test_logout_removes_models_files(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path)
    assert write_cached_listing(store, cached(route, "gpt-a"))
    locks = tmp_path / "account-locks" / "codex" / "work1"
    assert listing_file(tmp_path).exists() and (locks / "models.lock").exists()

    store.logout(ACCOUNT, sessions_root=tmp_path / "sessions")

    assert not listing_file(tmp_path).parent.exists()
    assert not locks.exists()


def test_logout_waits_for_a_listing_publish_in_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # ZETA-648: serve starts the listing refresher, which writes a failed attempt for every
    # registered account while a client may already log one of them out.
    store, route = logged_in(tmp_path)
    parked, release = threading.Event(), threading.Event()
    publish = model_listings.atomic_publish

    def parked_publish(directory_fd: int, name: str, data: bytes) -> None:
        # test-contract: seam hold the refresher's publish while its temporary file exists
        temporary = f".{name}.parked.tmp"
        os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory_fd))
        parked.set()
        release.wait(hang_guard())
        os.unlink(temporary, dir_fd=directory_fd)
        publish(directory_fd, name, data)

    monkeypatch.setattr(model_listings, "atomic_publish", parked_publish)
    with ThreadPoolExecutor(2) as pool:
        try:
            writer = pool.submit(write_cached_listing, store, cached(route, "gpt-a"))
            assert parked.wait(hang_guard()), "the listing publish never started"
            logout = pool.submit(store.logout, ACCOUNT, sessions_root=tmp_path / "sessions")
            wait((logout,), timeout=0.5)  # a logout that does not wait fails here, during the publish
        finally:
            release.set()
        assert writer.result(hang_guard()), "the publish that held the registry lock first completes"
        logout_error = logout.exception(hang_guard())
    assert logout_error is None, f"logout must wait for the publish, not fail on it: {logout_error!r}"
    assert not listing_file(tmp_path).parent.exists()
    assert not (tmp_path / "account-locks" / "codex" / "work1").exists()


def test_logout_removes_a_lock_file_opened_during_its_removal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, _ = logged_in(tmp_path)
    locks = tmp_path / "account-locks" / "codex" / "work1"
    remove_files = logout_files._remove_directory_files
    opened: list[str] = []

    def refresher_opens_lock(directory_fd: int, allowed: set[str]) -> None:
        remove_files(directory_fd, allowed)
        if MODEL_LISTING_LOCK in allowed and not opened:
            with listing_lock(store, ACCOUNT):
                opened.append(MODEL_LISTING_LOCK)

    # test-contract: seam a listing refresher takes models.lock after the unlink, before the rmdir
    monkeypatch.setattr(logout_files, "_remove_directory_files", refresher_opens_lock)
    try:
        store.logout(ACCOUNT, sessions_root=tmp_path / "sessions")
    except OSError as exc:
        raise AssertionError(f"a lock file opened during logout must not fail it: {exc!r}") from exc

    assert opened == [MODEL_LISTING_LOCK], "the refresher must have opened its lock mid-removal"
    assert not locks.exists()


def test_hydrated_listing_decides_30s_until_a_sync_loads_its_window(tmp_path: Path) -> None:
    store, route = logged_in(tmp_path)
    listing = cached(route, "gpt-a")
    assert write_cached_listing(store, listing)
    now = listing.checked_at

    hydrate_listing(store, route, now=now)

    assert model_refusal(route, "gpt-b", now=now + 29) is not None
    assert model_refusal(route, "gpt-b", now=now + 31) is None, "with no sync, a hydrated listing decides 30 s at most"
    sync_current_logins(store)
    assert model_refusal(route, "gpt-b", now=now + 31) is not None, "the sync loads the stored decisive window"
    assert model_refusal(route, "gpt-b", now=listing.expires_at) is None
