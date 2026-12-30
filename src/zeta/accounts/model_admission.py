"""Fail-fast model admission: which account serves a model, and whether its listing refuses it.

Selecting an account and capturing its catalog route read the home, so they run
off the event loop. The decision itself is ``model_refusal``, a pure memory lookup
that refuses only on a fresh complete listing for that exact route; an unknown
route admits. Request paths use ``serving_refusal``, which only reads memory.
"""

from __future__ import annotations

from pathlib import Path

from ..config.settings import OpenAIEndpoint, load_settings
from ..models.catalog import (
    CatalogRoute,
    EndpointSource,
    ModelUnavailable,
    OpenAIModelName,
    may_refuse,
    model_refusal,
)
from .registry import AccountError, AccountId
from .static import StaticCredentials
from .store import AccountStore


def openai_endpoint(home: Path, model: str | None) -> OpenAIEndpoint:
    profile = OpenAIModelName.parse(model or "").profile
    endpoint = load_settings(home=home).settings.openai_endpoints.get(profile)
    if endpoint is None:
        raise ValueError("OpenAI endpoint profile is not configured")
    return endpoint


def select_new_account(
    store: AccountStore, home: Path, provider: str, model: str | None
) -> tuple[AccountId, bool]:
    """The account a session without a pin for this provider would use, and whether it is registered."""
    reference = openai_endpoint(home, model).account if provider == "openai" else None
    selected = store.resolve_account(provider, reference)
    registered = store.contains(selected)
    if provider == "openai" and not registered:
        raise StaticCredentials(store, selected).login_required_error()
    return selected, registered


def account_refusal(
    store: AccountStore, home: Path, provider: str, model: str, account: AccountId | None
) -> ModelUnavailable | None:
    """Refuse ``model`` only when ``account``'s fresh complete listing omits it."""
    if account is None or not may_refuse(provider):
        return None  # no fresh complete listing can decide: read nothing
    try:
        endpoint = None
        if provider == "openai":
            settings = openai_endpoint(home, model)
            endpoint = EndpointSource(OpenAIModelName.parse(model).profile, settings.catalog, settings.base_url)
        route = store.catalog_route(account, endpoint=endpoint)
    except (AccountError, OSError, ValueError):
        return None  # an unknown route never refuses
    return model_refusal(route, model)


def backend_account(backend: object) -> AccountId | None:
    """The account a built backend sends with, read from its credential owner; None when it has none."""
    account = getattr(getattr(backend, "token_store", None), "account", None)
    return account if isinstance(account, AccountId) else None


def serving_refusal(backend: object) -> ModelUnavailable | None:
    """The refusal for the backend that would serve the next request, or None to admit.

    Pure: one in-memory lookup on the route its credential owner captured when the
    backend was built. A resident owner serves through its active backend; one not
    resolved yet, or a credential with no captured route, admits.
    """
    serving = getattr(backend, "active_backend", backend)
    route = getattr(getattr(serving, "token_store", None), "catalog_route", None)
    model = getattr(serving, "model", None)
    if not isinstance(route, CatalogRoute) or not isinstance(model, str):
        return None
    return model_refusal(route, model)
