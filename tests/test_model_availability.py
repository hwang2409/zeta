"""Pure model listing lookup: only a fresh complete listing for the exact route refuses."""

from __future__ import annotations

import pytest

from zeta.models import catalog
from zeta.models.catalog import (
    CatalogRoute,
    EndpointSource,
    HomeIdentity,
    ModelListing,
    forget_account_listings,
    model_refusal,
    publish_listing,
)
from zeta.protocol.terminal_error import CATALOG_REASON, catalog_terminal_error

HOME = HomeIdentity(1, 100, "/homes/a")
OTHER_HOME = HomeIdentity(1, 200, "/homes/b")
LOGIN = "a" * 32
RELOGIN = "b" * 32
NOW = 1_000_000.0


@pytest.fixture(autouse=True)
def _listings(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate the process-wide listings from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})


def route(account: str = "codex:work1", *, home: HomeIdentity = HOME, login: str = LOGIN) -> CatalogRoute:
    return CatalogRoute(home, "codex", account, login)


def complete(route: CatalogRoute, *models: str, checked: float = NOW - 10, expires: float = NOW + 10) -> ModelListing:
    return ModelListing(route.provider, frozenset(models), route, True, checked, expires)


@pytest.mark.parametrize(
    "published",
    [
        pytest.param(None, id="no-listing"),
        pytest.param(ModelListing("codex", frozenset({"gpt-a"}), route()), id="advisory"),
        pytest.param(complete(route(), "gpt-a", checked=NOW - 20, expires=NOW), id="expired"),
        pytest.param(complete(route(), "gpt-a", checked=NOW + 1, expires=NOW + 20), id="checked-later"),
        pytest.param(complete(route("codex:work2"), "gpt-a"), id="other-account-only"),
        pytest.param(complete(route(home=OTHER_HOME), "gpt-a"), id="other-home-only"),
        pytest.param(complete(route(login=RELOGIN), "gpt-a"), id="other-login-only"),
    ],
)
def test_refusal_admits_without_fresh_complete_listing_for_route(published: ModelListing | None) -> None:
    if published is not None:
        publish_listing(published)

    assert model_refusal(route(), "gpt-missing", now=NOW) is None


def test_refusal_admits_unknown_route_and_listed_exact_ids() -> None:
    publish_listing(complete(route(), "gpt-a", "vendor/model:tag"))

    assert model_refusal(None, "gpt-missing", now=NOW) is None
    assert model_refusal(route(), "vendor/model:tag", now=NOW) is None
    assert model_refusal(route(), "vendor/model", now=NOW) is not None, "membership must be exact"


def test_refusal_names_account_available_and_other_accounts_in_same_home() -> None:
    publish_listing(complete(route(), "gpt-b", "gpt-a"))
    publish_listing(complete(route("codex:work2"), "gpt-wanted"))
    publish_listing(complete(route("codex:work3", home=OTHER_HOME), "gpt-wanted"))
    publish_listing(ModelListing("codex", frozenset({"gpt-wanted"}), route("codex:work4")))

    refusal = model_refusal(route(), "gpt-wanted", now=NOW)

    assert refusal is not None
    assert (refusal.account, refusal.available, refusal.available_on) == (
        "codex:work1", ("gpt-a", "gpt-b"), ("codex:work2",)
    )


def test_relogin_route_does_not_reuse_previous_login_listing() -> None:
    publish_listing(complete(route(), "gpt-a"))

    assert model_refusal(route(), "gpt-b", now=NOW) is not None
    assert model_refusal(route(login=RELOGIN), "gpt-b", now=NOW) is None


def test_endpoint_profile_and_source_are_part_of_the_route() -> None:
    def openai(profile: str, base_url: str) -> CatalogRoute:
        return CatalogRoute(HOME, "openai", "openai:key", LOGIN, EndpointSource(profile, "generic", base_url))

    first = openai("alpha", "https://one.example/v1")
    publish_listing(complete(first, "openai:alpha/m"))

    assert model_refusal(first, "openai:alpha/other", now=NOW) is not None
    assert model_refusal(openai("beta", "https://one.example/v1"), "openai:alpha/other", now=NOW) is None
    assert model_refusal(openai("alpha", "https://two.example/v1"), "openai:alpha/other", now=NOW) is None


def test_malformed_id_downgrades_whole_listing_to_advisory() -> None:
    listing = complete(route(), "gpt-a", "bad name")
    publish_listing(listing)

    assert listing.models == frozenset({"gpt-a"}) and not listing.complete
    assert model_refusal(route(), "gpt-missing", now=NOW) is None


def test_message_first_line_is_catalog_text_and_names_are_bounded() -> None:
    models = [f"gpt-{index:02d}" for index in range(15)] + ["m" * 200]
    publish_listing(complete(route(), *models))

    refusal = model_refusal(route(), "bad\nname", now=NOW)

    assert refusal is not None
    first, detail = refusal.message().split("\n")
    assert first == catalog_terminal_error(CATALOG_REASON)["message"]
    assert "codex:work1 cannot use <invalid model name>" in detail
    assert "gpt-11 and 4 more." in detail and "gpt-12" not in detail
    assert refusal.available[-1] == "m" * 200, "the refusal keeps full IDs"


def test_publish_is_copy_on_write_and_forget_drops_one_account_in_one_home() -> None:
    publish_listing(complete(route(), "gpt-a"))
    snapshot = catalog._LISTINGS
    publish_listing(complete(route("codex:work2"), "gpt-a"))
    publish_listing(complete(route(home=OTHER_HOME), "gpt-a"))
    publish_listing(ModelListing("codex", frozenset({"gpt-advisory"})))

    forget_account_listings(HomeIdentity(1, 100, "/moved/a"), "codex:work1")

    assert list(snapshot) == [("codex", route())]
    assert {key[1] for key in catalog._LISTINGS} == {route("codex:work2"), route(home=OTHER_HOME), None}


def test_listing_names_route_and_suggest_without_refusing() -> None:
    publish_listing(ModelListing("codex", frozenset({"live-only"})))

    assert catalog.provider_for_model("live-only") == "codex"
    assert "live-only" in catalog.known_model_names()


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: CatalogRoute(HOME, "claude", "codex:work1", LOGIN), id="account-provider"),
        pytest.param(lambda: CatalogRoute(HOME, "codex", "codex:work1", "not-opaque"), id="login-id"),
        pytest.param(lambda: CatalogRoute(HOME, "openai", "openai:key", LOGIN), id="openai-without-endpoint"),
        pytest.param(lambda: ModelListing("codex", frozenset({"gpt-a"}), None, True, NOW, NOW + 1), id="complete-without-route"),
        pytest.param(lambda: ModelListing("codex", frozenset(), route(), True, NOW, None), id="complete-without-expiry"),
        pytest.param(lambda: ModelListing("claude", frozenset(), route()), id="listing-provider"),
    ],
)
def test_route_and_listing_reject_inexact_shapes(build) -> None:
    with pytest.raises(ValueError):
        build()
