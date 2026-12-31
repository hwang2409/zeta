"""Fail-fast model admission: which account serves a model, and whether its listing refuses it.

Selecting an account and capturing its catalog route read the home, so they run
off the event loop. The decision itself is ``model_refusal``, a pure memory lookup
that refuses only on a fresh complete listing for that exact route; an unknown
route admits. Request paths use ``serving_refusal``, which only reads memory.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Literal

from ..config.settings import OpenAIEndpoint, load_settings
from ..models.catalog import (
    CatalogRoute,
    EndpointSource,
    ModelSuccessor,
    ModelUnavailable,
    ModelUnavailableError,
    OpenAIModelName,
    may_refuse,
    model_refusal,
    model_successor,
)
from ..protocol.terminal_error import MODEL_NOT_FOUND
from ..protocol.types import ErrorInfo, StreamEvent, StreamEventType
from .model_listings import hydrate_listing
from .registry import AccountError, AccountId
from .static import StaticCredentials
from .store import AccountStore

# A provider refusal or an opened model picker fetches only a listing at least this old,
# compared under models.lock with the shared file's check time, so the limit holds machine-wide.
WAKE_MIN_AGE_SECONDS = 60.0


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
    """Refuse ``model`` only when ``account``'s fresh complete listing omits it.

    Off the event loop. A process that has published no decisive listing yet (a new
    serve or root that built no backend) first loads the route's stored listing, so
    the file another process fetched decides here too.
    """
    if account is None:
        return None
    try:
        endpoint = None
        if provider == "openai":
            settings = openai_endpoint(home, model)
            endpoint = EndpointSource(OpenAIModelName.parse(model).profile, settings.catalog, settings.base_url)
        route = store.catalog_route(account, endpoint=endpoint)
        if route is not None and not may_refuse(provider):
            hydrate_listing(store, route)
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


def wake_listing_refresh(backend: object) -> None:
    """Ask the home's listing refresher to refetch the serving account's listing if it is a minute old.

    Pure and safe on the event loop: it reads the backend's credential owner and
    sets a wake. No-op for a backend without a named account or a process without a refresher.
    """
    serving = getattr(backend, "active_backend", backend)
    owner = getattr(serving, "token_store", None)
    account = getattr(owner, "account", None)
    wake = getattr(getattr(owner, "store", None), "wake_listing", None)
    if isinstance(account, AccountId) and callable(wake):
        wake(account, WAKE_MIN_AGE_SECONDS)


def wake_on_provider_refusal(backend: object, error: ErrorInfo, source: object) -> None:
    """A provider's own ``model_not_found`` wakes the listing refresh; a local refusal never does.

    A local refusal (the pre-turn gate or the dispatch backstop) is decided from the
    listing itself, so a refetch could not change it and would only load the provider.
    """
    if error.provider_error and error.code == MODEL_NOT_FOUND and not isinstance(source, ModelUnavailableError):
        wake_listing_refresh(backend)


SuccessorSource = Literal["profile", "settings", "default"]
_NOTICED: set[tuple[str, str]] = set()
_NOTICED_LOCK = threading.Lock()


def successor_event(successor: ModelSuccessor, source: SuccessorSource) -> StreamEvent | None:
    """The ``model_successor`` notice, only the first time this process substitutes this pair."""
    key = (successor.configured, successor.successor)
    with _NOTICED_LOCK:
        if key in _NOTICED:
            return None
        _NOTICED.add(key)
    return StreamEvent(StreamEventType.MODEL_SUCCESSOR, data={
        "configured_model": successor.configured,
        "successor_model": successor.successor,
        "provider": successor.provider,
        "source": source,
        "account": successor.account,
    })


def configured_model(model: str, source: SuccessorSource) -> tuple[str, StreamEvent | None]:
    """The model a configured default runs on: itself, or its successor when no account can serve it.

    Pure: reads published listings only (see ``model_successor`` for the rule). Only a
    configured default comes here; a model a user or client named keeps its refusal.
    The event is the notice to show, or None when nothing changed or it was shown before.
    """
    successor = model_successor(model)
    if successor is None:
        return model, None
    return successor.successor, successor_event(successor, source)
