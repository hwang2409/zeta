"""Every advisory writer into accounts/<provider>/<name>/ against logout (ZETA-648)."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.support.credentials import named_account_credentials
from tests.support.owned import hang_guard
from zeta.accounts import AccountId, AccountStore, account_files, model_listings
from zeta.accounts import logout as logout_files
from zeta.accounts import store as account_store
from zeta.accounts.model_listings import (
    CachedListing,
    ListedModel,
    read_cached_listing,
    write_cached_listing,
)
from zeta.accounts.registry import MODEL_LISTING_LOCK
from zeta.accounts.usage import UsageSnapshot, record_usage_snapshot
from zeta.models import catalog
from zeta.oauth import OAuthTokens

ACCOUNT = AccountId("codex", "work1")


@pytest.fixture(autouse=True)
def _listings(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate the process-wide listings from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})


def account_dir(home: Path) -> Path:
    return home / "accounts" / ACCOUNT.provider / ACCOUNT.name


def logged_in(home: Path):
    named_account_credentials(home, "codex", "work1").save(OAuthTokens("one-access", "one-refresh", 9_999_999_999))
    store = AccountStore(home)
    route = store.catalog_route(ACCOUNT)
    assert route is not None
    return store, route


def usage_publish(store: AccountStore, route, home: Path) -> Callable[[], object]:
    now = datetime.now(UTC)
    return lambda: record_usage_snapshot(store, ACCOUNT, UsageSnapshot(now, "usage_endpoint", ()), now)


def listing_publish(store: AccountStore, route, home: Path) -> Callable[[], object]:
    now = time.time()
    listing = CachedListing(route, "a" * 64, True, now, now + 2700, (ListedModel("gpt-a"),))
    return lambda: write_cached_listing(store, listing)


def listing_discard(store: AccountStore, route, home: Path) -> Callable[[], object]:
    (account_dir(home) / "models.json").write_bytes(b"{not json")
    return lambda: read_cached_listing(store, route)


def _parked(operation: Callable, parked: threading.Event, release: threading.Event) -> Callable:
    def run(directory_fd: int, name: str, *args) -> object:
        # a half-done write: its temporary file sits in the account directory
        temporary = f".{name}.parked.tmp"
        os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory_fd))
        parked.set()
        release.wait(hang_guard())
        os.unlink(temporary, dir_fd=directory_fd)
        return operation(directory_fd, name, *args)

    return run


# (writer, module, the file operation that writer parks in)
WRITERS = [
    pytest.param(usage_publish, account_store, "atomic_publish", id="usage-publish"),
    pytest.param(listing_publish, model_listings, "atomic_publish", id="listing-publish"),
    pytest.param(listing_discard, model_listings, "unlink_session_file", id="listing-discard"),
]


@pytest.mark.parametrize("when", ["before", "during", "after", "after-directory-left"])
@pytest.mark.parametrize(("writer", "module", "operation"), WRITERS)
def test_logout_against_every_account_directory_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer, module, operation: str, when: str
) -> None:
    store, route = logged_in(tmp_path)
    write = writer(store, route, tmp_path)

    def logout() -> None:
        store.logout(ACCOUNT, sessions_root=tmp_path / "sessions")

    if when == "before":
        write()
        logout()
    elif when == "after":
        logout()
        write()
    elif when == "after-directory-left":
        logout()
        account_dir(tmp_path).mkdir(mode=0o700)  # a strict removal that failed left it behind
        write()
        assert not store.is_registered(ACCOUNT)
        assert not list(account_dir(tmp_path).iterdir()), "no writer writes into an unregistered account directory"
        return
    else:
        parked, release = threading.Event(), threading.Event()
        # test-contract: seam hold the writer inside its file operation while logout runs
        monkeypatch.setattr(module, operation, _parked(getattr(module, operation), parked, release))
        pool = ThreadPoolExecutor(2)
        try:
            writing = pool.submit(write)
            assert parked.wait(hang_guard()), "the write never started"
            logging_out = pool.submit(logout)
            wait((logging_out,), timeout=0.5)  # a logout that does not wait fails here, mid-write
        finally:
            release.set()
            # a deadlocked writer or logout fails the bounded waits below instead of hanging the exit
            pool.shutdown(wait=False, cancel_futures=True)
        writing.result(hang_guard())
        logout_error = logging_out.exception(hang_guard())
        assert logout_error is None, f"logout must wait for the write, not fail on it: {logout_error!r}"

    assert not store.is_registered(ACCOUNT)
    assert not account_dir(tmp_path).exists(), "logout leaves no account directory and no writer recreates it"


def test_logout_leaves_a_lock_directory_that_stays_in_use_to_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _ = logged_in(tmp_path)
    remove_files = logout_files._remove_directory_files

    def refresher_reopens_lock(directory_fd: int, allowed: set[str]) -> None:
        remove_files(directory_fd, allowed)
        if MODEL_LISTING_LOCK in allowed:
            with model_listings.listing_lock(store, ACCOUNT):
                pass

    # test-contract: seam a refresher reopens models.lock after every unlink, before each rmdir
    monkeypatch.setattr(logout_files, "_remove_directory_files", refresher_reopens_lock)
    try:
        message = store.logout(ACCOUNT, sessions_root=tmp_path / "sessions")
    except OSError as exc:
        raise AssertionError(f"the lock directory holds no data; it must not fail a committed logout: {exc!r}") from exc

    assert message.startswith(f"logged out {ACCOUNT}")
    assert not account_dir(tmp_path).exists()
    assert not store.is_registered(ACCOUNT)


@pytest.mark.parametrize(
    ("writer", "written"),
    [
        pytest.param(usage_publish, "usage.json", id="usage-publish"),
        pytest.param(listing_publish, "models.json", id="listing-publish"),
    ],
)
def test_a_writer_skips_rather_than_waits_on_a_stuck_registry_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer, written: str
) -> None:
    store, route = logged_in(tmp_path)
    write = writer(store, route, tmp_path)
    monkeypatch.setattr(account_files, "ACCOUNT_FILE_WAIT_SECONDS", 0.2)
    pool = ThreadPoolExecutor(1)
    try:
        with store.credential_guard(ACCOUNT):  # its own lock file description: the writer cannot take it
            writing = pool.submit(write)
            done, _ = wait((writing,), timeout=hang_guard())
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # releasing the registry unparks a parked writer
    assert done, "the writer parked on the registry instead of skipping the advisory write"
    writing.result(hang_guard())
    assert not (account_dir(tmp_path) / written).exists(), "an advisory write is skipped while the registry stays locked"
