"""Catalog login identity: one opaque ID per login instance, kept across refreshes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from tests.support.account_homes import home_snapshot
from tests.support.credentials import named_account_credentials
from tests.support.owned import hang_guard
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.registry import AccountRegistryBrokenError
from zeta.accounts.static import StaticCredentials
from zeta.models import catalog
from zeta.models.catalog import (
    CatalogRoute,
    EndpointSource,
    HomeIdentity,
    ModelListing,
    model_refusal,
    publish_listing,
)
from zeta.oauth import OAuthTokens
from zeta.storage_format import advance

ACCOUNT = AccountId("codex", "work1")
ENDPOINT = EndpointSource("alpha", "generic", "https://models.example/v1")
OPAQUE = re.compile(r"[0-9a-f]{32}")


@pytest.fixture(autouse=True)
def _listings(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate the process-wide listings from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})


def tokens(name: str) -> OAuthTokens:
    return OAuthTokens(f"{name}-access", f"{name}-refresh", 9_999_999_999)


def registry(home: Path) -> dict[str, object]:
    return json.loads((home / "accounts.json").read_text())


def login_id(home: Path, account: AccountId = ACCOUNT) -> object:
    return registry(home)["catalog_login_ids"].get(str(account))


def decisive(route: CatalogRoute, *models: str) -> None:
    publish_listing(ModelListing(route.provider, frozenset(models), route, True, 1.0, 9_999_999_999.0))


def test_new_login_publishes_random_id_and_exact_route(tmp_path: Path) -> None:
    named_account_credentials(tmp_path, "codex", "work1").save(tokens("same"))
    named_account_credentials(tmp_path, "codex", "work2").save(tokens("same"))
    named_account_credentials(tmp_path, "anthropic", "work1").save(tokens("same"))

    first = login_id(tmp_path)
    route = AccountStore(tmp_path).catalog_route(ACCOUNT)

    assert isinstance(first, str) and OPAQUE.fullmatch(first)
    assert registry(tmp_path)["accounts"][str(ACCOUNT)] == {"provider": "codex", "name": "work1"}, (
        "account entries keep the exact shape releases before the stored-format gate read"
    )
    assert login_id(tmp_path, AccountId("codex", "work2")) != first, (
        "equal credentials must still get distinct login IDs"
    )
    stat = os.stat(tmp_path)
    assert route == CatalogRoute(
        HomeIdentity(stat.st_dev, stat.st_ino, os.path.realpath(tmp_path)), "codex", "codex:work1", first
    )
    claude = AccountStore(tmp_path).catalog_route(AccountId("anthropic", "work1"))
    assert claude is not None and (claude.provider, claude.account) == ("claude", "anthropic:work1")
    assert AccountStore(tmp_path).catalog_route(ACCOUNT, endpoint=ENDPOINT) is None
    assert AccountStore(tmp_path).catalog_route(AccountId("codex", "absent")) is None


def test_refresh_keeps_login_id_and_relogin_replaces_it_and_drops_listings(tmp_path: Path) -> None:
    credentials = named_account_credentials(tmp_path, "codex", "work1")
    credentials.save(OAuthTokens("old-access", "old-refresh", 1.0))
    store = AccountStore(tmp_path)
    first = store.catalog_route(ACCOUNT)
    assert first is not None
    decisive(first, "gpt-a")
    credentials._driver.token_url = "https://refresh.test/token"

    def refresh(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "new-access", "refresh_token": "new-refresh", "expires_in": 3600})

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(refresh)) as client:
            return await credentials.refresh_token(client)

    assert asyncio.run(run()) == "new-access"
    assert store.catalog_route(ACCOUNT) == first, "a token refresh must keep the login instance"
    assert model_refusal(first, "gpt-b") is not None

    credentials.save(tokens("relogin"))

    second = store.catalog_route(ACCOUNT)
    assert second is not None and second.login_id != first.login_id
    assert model_refusal(first, "gpt-b") is None, "a replaced login must drop its listings"


def test_static_key_replacement_replaces_login_id_and_route_needs_endpoint(tmp_path: Path) -> None:
    account = AccountId("openai", "key")
    store = AccountStore(tmp_path)
    StaticCredentials(store, account).save("sk-" + "1" * 40)
    first = store.catalog_route(account, endpoint=ENDPOINT)

    StaticCredentials(store, account).save("sk-" + "2" * 40)

    second = store.catalog_route(account, endpoint=ENDPOINT)
    assert first is not None and second is not None
    assert (second.provider, second.endpoint) == ("openai", ENDPOINT)
    assert second.login_id != first.login_id
    assert store.catalog_route(account) is None


_OLD_EPOCH_LOGIN = """
import json, sys
from pathlib import Path
from tests.support.credentials import named_account_credentials
from tests.support.owned import hang_guard
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.registry import AccountRegistryBrokenError
from zeta.oauth import OAuthTokens
from zeta.storage_format import advance

home = Path(sys.argv[1])
advance(home, expected_epoch=0, target_epoch=28)
named_account_credentials(home, "codex", "work1").save(OAuthTokens("old-access", "old-refresh", 9_999_999_999))
store = AccountStore(home)
print(json.dumps([store.catalog_route(AccountId("codex", "work1")), store.publish_catalog_route(AccountId("codex", "work1"))]))
"""


def test_old_epoch_writes_no_id_then_lazy_publication_tags_without_reading_credentials(tmp_path: Path) -> None:
    # A separate process owns the epoch-28 writer, so this process can advance the idle home.
    result = subprocess.run(
        (sys.executable, "-c", _OLD_EPOCH_LOGIN, str(tmp_path)),
        capture_output=True, text=True, timeout=hang_guard(60), cwd=Path(__file__).parents[1], check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [None, None], "an old-epoch home has no login identity"
    assert "catalog_login_ids" not in registry(tmp_path), "an old-epoch home must not get the new field"
    advance(tmp_path, expected_epoch=28, target_epoch=29)
    account_files = home_snapshot(tmp_path / "accounts")
    store = AccountStore(tmp_path)
    assert store.catalog_route(ACCOUNT) is None, "an untagged login stays unknown until published"

    route = store.publish_catalog_route(ACCOUNT)

    assert route is not None and route == store.catalog_route(ACCOUNT)
    assert route.login_id == login_id(tmp_path)
    assert store.publish_catalog_route(ACCOUNT) == route, "publication is idempotent"
    assert store.publish_catalog_route(AccountId("codex", "absent")) is None
    assert home_snapshot(tmp_path / "accounts") == account_files, "credentials must be untouched"


def test_logout_drops_account_listings(tmp_path: Path) -> None:
    named_account_credentials(tmp_path, "codex", "work1").save(tokens("one"))
    named_account_credentials(tmp_path, "codex", "work2").save(tokens("two"))
    store = AccountStore(tmp_path)
    kept = store.catalog_route(AccountId("codex", "work2"))
    gone = store.catalog_route(ACCOUNT)
    assert kept is not None and gone is not None
    decisive(kept, "gpt-a")
    decisive(gone, "gpt-a")

    store.logout(ACCOUNT, sessions_root=tmp_path / "sessions")

    assert model_refusal(gone, "gpt-b") is None
    assert model_refusal(kept, "gpt-b") is not None


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param("not-opaque", id="malformed-id"),
        pytest.param(7, id="non-string-id"),
    ],
)
def test_malformed_stored_id_is_an_unknown_login_and_logout_removes_ids(tmp_path: Path, stored: object) -> None:
    named_account_credentials(tmp_path, "codex", "work1").save(tokens("one"))
    named_account_credentials(tmp_path, "codex", "work2").save(tokens("two"))
    value = registry(tmp_path)
    value["catalog_login_ids"][str(ACCOUNT)] = stored
    value["catalog_login_ids"]["codex:absent"] = "c" * 32
    value["future-field"] = True
    (tmp_path / "accounts.json").write_text(json.dumps(value))
    store = AccountStore(tmp_path)

    assert store.catalog_route(ACCOUNT) is None
    assert store.list() == [ACCOUNT, AccountId("codex", "work2")]

    store.logout(AccountId("codex", "work2"), sessions_root=tmp_path / "sessions")

    assert registry(tmp_path)["catalog_login_ids"] == {}
    assert registry(tmp_path)["future-field"] is True


def test_unreadable_registry_is_an_unknown_login_not_an_error(tmp_path: Path) -> None:
    named_account_credentials(tmp_path, "codex", "work1").save(tokens("one"))
    (tmp_path / "accounts.json").write_text("not json\n")
    store = AccountStore(tmp_path)

    with pytest.raises(AccountRegistryBrokenError):
        store.list()
    assert store.catalog_route(ACCOUNT) is None
