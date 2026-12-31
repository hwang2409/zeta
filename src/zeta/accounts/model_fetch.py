"""Fetch each account's model listing through its own credential owner and keep it current.

One ``AccountRefresher`` per home runs ``refresh_listings`` every 30 s, at once on
start, and on a wake (a saved login, a provider ``model_not_found``, an opened model
picker); every 5 min and on a wake it also publishes the advisory ollama and
openai-compatible names. Each run syncs this process with the shared ``models.json``
files, then fetches the listings older than their wake's ``min_age`` (5 min by
default). ``models.lock`` is a try-lock, so one fetch serves every process on the
machine. A fetch uses only the account's OAuth bearer from ``AccountCredentials``
(the single-refresh owner): never an API key, and the token never leaves the request
header. A failure keeps what was stored, admits, and logs only its type or label.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import httpx

from ..codex import CODEX_CATALOG_CLIENT_VERSION, CODEX_MODELS_URL
from ..models.catalog import (
    _MODEL_ID,
    CatalogRoute,
    ModelListing,
    publish_listing,
    publish_newer_listing,
)
from ..oauth import CredentialReadError, raise_if_out_of_files
from .model_listings import (
    MAX_LISTED_MODELS,
    CachedListing,
    ListedModel,
    ListingAttempt,
    listing_lock,
    listings_enabled,
    read_cached_listing,
    sync_current_logins,
    write_cached_listing,
)
from .registry import AccountError
from .store import AccountLockBusyError

if TYPE_CHECKING:
    from .refresher import AccountRefresher
    from .registry import AccountId
    from .store import AccountCredentials, AccountStore

logger = logging.getLogger(__name__)

CLAUDE_MODELS_URL = "https://api.anthropic.com/v1/models"
SYNC_SECONDS = 30.0
REFRESH_AFTER_SECONDS = 300.0  # the codex CLI's own model cache TTL
DECISIVE_SECONDS = 45 * 60.0
REQUEST_TIMEOUT_SECONDS = 10.0
OLLAMA_TIMEOUT_SECONDS = 1.0
ACCOUNT_TIMEOUT_SECONDS = 30.0
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_CLAUDE_PAGES = 5
_CLAUDE_PAGE_SIZE = 1000
_FAILURE_BACKOFF = {"auth_failed": 3600.0, "rate_limited": 900.0}
_DEFAULT_BACKOFF = 60.0
_DATED = re.compile(r"(?P<base>claude-[a-z0-9.-]+?)-(?P<date>20\d{6})")
_FAMILY_MAJOR = re.compile(r"claude-[a-z]+-\d+")


class _Failed(Exception):
    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


@dataclass(frozen=True, slots=True)
class _Fetched:
    models: tuple[ListedModel, ...]
    complete: bool
    etag: str | None = None
    not_modified: bool = False


def listing_refresher(store: AccountStore) -> AccountRefresher:
    """The home's listing refresher; its first run is at once, so a new root has listings early."""
    from .refresher import AccountRefresher

    advisory_at: list[float] = []

    async def cycle(wakes: Mapping[AccountId, float]) -> None:
        await refresh_listings(store, wakes)
        now = time.time()
        if wakes or not advisory_at or now - advisory_at[0] >= REFRESH_AFTER_SECONDS:
            advisory_at[:] = [now]
            await refresh_advisory_listings(store)

    return AccountRefresher(cycle, period=SYNC_SECONDS, first_delay=0.0, name="model listing refresher")


async def refresh_listings(
    store: AccountStore, wakes: Mapping[AccountId, float], *, transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """One run: sync this process with the shared files, then fetch the due accounts in turn.

    Runs on the refresher's private loop on a worker thread; file steps still go to
    their own threads, as stored-format locks refuse any loop thread.
    """
    from .home import AccountHome

    routes = await asyncio.to_thread(sync_current_logins, store)
    if not routes or not await asyncio.to_thread(listings_enabled, store):
        return  # below MODEL_LISTING's epoch nothing could be stored, so nothing is fetched
    now = time.time()
    due = [
        (account, route) for account, (route, cached) in routes.items()
        if _due(cached, now, wakes.get(account, REFRESH_AFTER_SECONDS))
    ]
    if not due:
        return
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS), transport=transport, follow_redirects=False,
    ) as client:
        for account, route in due:
            credentials = AccountHome(store).credentials(account.provider, account)
            cached = await refresh_listing(
                store, credentials, client, route, min_age=wakes.get(account, REFRESH_AFTER_SECONDS),
            )
            if cached is not None:
                publish_newer_listing(cached.listing())


async def refresh_advisory_listings(
    store: AccountStore, *, transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Publish the ollama and openai-compatible names as advisory listings: they add names, never refuse.

    Only a home that uses them is asked: ollama when its URL is configured or it is
    the default provider, openai-compatible endpoints when any is configured. No
    credential is sent: ollama is local, and openai-compatible model lists are public
    and keep their own per-endpoint cache. A failed read keeps what was published.
    """
    from ..config.settings import load_settings
    from ..providers.ollama import ollama_endpoint
    from ..providers.openai_catalog import refresh_openai_catalog

    settings = (await asyncio.to_thread(load_settings, home=store.home)).settings
    configured = os.environ.get("ZETA_OLLAMA_BASE_URL") or settings.ollama_base_url or os.environ.get("OLLAMA_HOST")
    if configured or settings.provider == "ollama":  # a home that never uses ollama sends nothing
        await _refresh_ollama_listing(os.environ.get("ZETA_OLLAMA_BASE_URL") or ollama_endpoint(settings.ollama_base_url), transport)
    if settings.openai_endpoints:
        names = await asyncio.to_thread(refresh_openai_catalog, store.home, settings.openai_endpoints)
        publish_listing(ModelListing("openai", frozenset(names)))


async def _refresh_ollama_listing(base: str, transport: httpx.AsyncBaseTransport | None) -> None:
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(OLLAMA_TIMEOUT_SECONDS), transport=transport, trust_env=False, follow_redirects=False,
    ) as client:
        try:
            response = await client.get(f"{base.rstrip('/')}/api/tags")
            entries = _json(response.content).get("models") if response.status_code == 200 else None
        except (httpx.HTTPError, _Failed) as exc:
            logger.debug("ollama model list skipped: %s", type(exc).__name__)
            return
    if type(entries) is list:
        names = {entry.get("name") for entry in entries if type(entry) is dict}
        publish_listing(ModelListing("ollama", frozenset(name for name in names if _valid_id(name))))


async def refresh_listing(
    store: AccountStore,
    credentials: AccountCredentials,
    client: httpx.AsyncClient,
    route: CatalogRoute,
    *,
    min_age: float = REFRESH_AFTER_SECONDS,
) -> CachedListing | None:
    """Fetch and store ``route``'s listing unless it is fresh; return what is now stored.

    ``route`` is the login read before the token is taken: if another login replaced
    it before the write, the result is discarded and None is returned. None also
    means another holder of ``models.lock`` is fetching, or nothing could be stored.
    """
    account = credentials.account
    lock = ExitStack()
    try:
        # every file step runs on a worker thread: stored-format and account locks refuse a loop thread
        await asyncio.to_thread(lock.enter_context, listing_lock(store, account))
        try:
            now = time.time()
            cached = await asyncio.to_thread(read_cached_listing, store, route, now=now)
            if not _due(cached, now, min_age):
                return cached  # another process fetched while this one waited for its turn
            result = await _fetch_result(credentials, client, route, cached, now)
            return result if await asyncio.to_thread(write_cached_listing, store, result, locked=True) else None
        finally:
            await asyncio.shield(asyncio.to_thread(lock.close))
    except AccountLockBusyError:
        return None
    except FileNotFoundError:
        return None  # logged out during the run
    except (AccountError, OSError) as exc:
        raise_if_out_of_files(exc, "model listing")
        logger.info("model listing refresh skipped: %s", type(exc).__name__)
        return None


async def _fetch_result(
    credentials: AccountCredentials,
    client: httpx.AsyncClient,
    route: CatalogRoute,
    cached: CachedListing | None,
    now: float,
) -> CachedListing:
    source = _source(route.provider)
    previous = cached if cached is not None and cached.source == source else None
    fetch = _fetch_codex if route.provider == "codex" else _fetch_claude
    try:
        fetched = await asyncio.wait_for(fetch(credentials, client, previous), ACCOUNT_TIMEOUT_SECONDS)
    except _Failed as exc:
        error = exc.error
    except (httpx.HTTPError, TimeoutError):
        error = "network"
    except CredentialReadError as exc:
        raise_if_out_of_files(exc, "account credential")
        error = "provider_error"
    except RuntimeError as exc:  # the credential owner's auth, refresh, and lock failures
        error = _token_failure(exc)
    else:
        attempt = ListingAttempt(now, "succeeded")
        if fetched.not_modified:
            assert previous is not None
            return replace(previous, checked_at=now, expires_at=now + DECISIVE_SECONDS, attempt=attempt)
        return CachedListing(
            route, source, fetched.complete, now, now + DECISIVE_SECONDS, fetched.models, fetched.etag, attempt,
        )
    logger.info("model listing fetch failed: %s", error)
    attempt = ListingAttempt(now, "failed", error)
    if cached is not None:
        return replace(cached, attempt=attempt)  # keep the stored listing and its window
    return CachedListing(route, source, False, now, now + 1.0, (), None, attempt)


def _due(cached: CachedListing | None, now: float, min_age: float) -> bool:
    if cached is None:
        return True
    attempt = cached.attempt
    if attempt is not None and attempt.outcome == "failed":
        return now - attempt.started_at >= _FAILURE_BACKOFF.get(attempt.error or "", _DEFAULT_BACKOFF)
    return now - cached.checked_at >= min_age


def _source(provider: str) -> str:
    fetched = (
        f"{CODEX_MODELS_URL}?client_version={CODEX_CATALOG_CLIENT_VERSION}"
        if provider == "codex"
        else CLAUDE_MODELS_URL
    )
    return hashlib.sha256(fetched.encode()).hexdigest()


async def _get(
    credentials: AccountCredentials,
    client: httpx.AsyncClient,
    url: str,
    headers: Mapping[str, str],
    params: Mapping[str, str],
) -> tuple[httpx.Response, bytes | None]:
    """GET with the owner's bearer, refreshing once through the owner after a 401.

    The body is None when it is larger than ``MAX_BODY_BYTES``.
    """
    token = await credentials.access_existing_token(client)
    response, body = await _send(credentials, client, url, token, headers, params)
    if response.status_code == 401:
        token = await credentials.refresh_after_401(client, token, existing=True)
        response, body = await _send(credentials, client, url, token, headers, params)
    if response.status_code in {401, 403}:
        raise _Failed("auth_failed")
    if response.status_code == 429:
        raise _Failed("rate_limited")
    if response.status_code not in {200, 304}:
        raise _Failed("provider_error")
    return response, body


async def _send(
    credentials: AccountCredentials,
    client: httpx.AsyncClient,
    url: str,
    token: str,
    headers: Mapping[str, str],
    params: Mapping[str, str],
) -> tuple[httpx.Response, bytes | None]:
    sent = {**credentials.auth_headers(token), **headers}
    for name in ("content-type", "openai-beta"):  # a GET has no body and no responses beta
        sent.pop(name, None)

    async def read() -> tuple[httpx.Response, bytes | None]:
        async with client.stream("GET", url, headers=sent, params=params) as response:
            if response.status_code != 200:
                return response, b""
            chunks: list[bytes] = []
            size = 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_BODY_BYTES:
                    return response, None
                chunks.append(chunk)
            return response, b"".join(chunks)

    return await asyncio.wait_for(read(), REQUEST_TIMEOUT_SECONDS)


def _json(body: bytes) -> dict[str, Any]:
    try:
        value = json.loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _Failed("invalid_response") from None
    if type(value) is not dict:
        raise _Failed("invalid_response")
    return value


def _valid_id(value: object) -> bool:
    return type(value) is str and _MODEL_ID.fullmatch(value) is not None


async def _fetch_codex(
    credentials: AccountCredentials, client: httpx.AsyncClient, previous: CachedListing | None,
) -> _Fetched:
    """Every slug the account's codex catalog lists, hidden ones included.

    Only a body whose every entry parses keeps its ETag, and may be complete; a 304
    renews only such a stored listing of the same source, the only one whose ETag is sent.
    """
    renewable = previous if previous is not None and previous.etag else None
    headers = {"accept": "application/json"}
    if renewable is not None:
        headers["if-none-match"] = renewable.etag  # type: ignore[assignment]
    response, body = await _get(
        credentials, client, CODEX_MODELS_URL, headers, {"client_version": CODEX_CATALOG_CLIENT_VERSION},
    )
    if response.status_code == 304:
        if renewable is None:
            raise _Failed("invalid_response")
        return _Fetched(renewable.models, renewable.complete, renewable.etag, not_modified=True)
    if body is None:
        return _Fetched((), False)
    entries = _json(body).get("models")
    if type(entries) is not list:
        raise _Failed("invalid_response")
    models: dict[str, ListedModel] = {}
    complete = True
    for entry in entries:
        slug = entry.get("slug") if type(entry) is dict else None
        if not _valid_id(slug):
            complete = False
            continue
        priority = entry.get("priority")
        rank = priority if type(priority) is int and priority >= 0 else None
        models.setdefault(slug, ListedModel(slug, rank, entry.get("visibility") == "list"))
    listed, complete = _capped(tuple(models.values()), complete)
    complete = complete and bool(listed)  # an empty body cannot refuse anything
    return _Fetched(listed, complete, _etag(response) if complete else None)


async def _fetch_claude(
    credentials: AccountCredentials, client: httpx.AsyncClient, previous: CachedListing | None,
) -> _Fetched:
    """Every page of ``/v1/models``, with each dated id's aliases added.

    Always advisory in item 1: documented aliases outside the dated-id rule would be
    refused wrongly by an exact match.
    """
    del previous
    headers = {
        "accept": "application/json",
        "anthropic-version": "2023-06-01",
        "anthropic-beta": credentials.beta_header(),
        "user-agent": "claude-code",
    }
    ids: list[str] = []
    after: str | None = None
    for _page in range(MAX_CLAUDE_PAGES):
        params = {"limit": str(_CLAUDE_PAGE_SIZE)} | ({} if after is None else {"after_id": after})
        try:
            response, body = await _get(credentials, client, CLAUDE_MODELS_URL, headers, params)
        except _Failed:
            if not ids:
                raise
            break  # a later page failed: keep what was read, advisory
        if response.status_code != 200 or body is None:
            if not ids:
                raise _Failed("invalid_response")
            break
        value = _json(body)
        data = value.get("data")
        if type(data) is not list:
            raise _Failed("invalid_response")
        ids.extend(entry["id"] for entry in data if type(entry) is dict and _valid_id(entry.get("id")))
        after = value.get("last_id")
        if value.get("has_more") is not True or not _valid_id(after):
            break
    models: dict[str, ListedModel] = {}
    for rank, model_id in enumerate(ids):
        for name in (model_id, *_aliases(model_id)):
            models.setdefault(name, ListedModel(name, rank))
    listed, _complete = _capped(tuple(models.values()), True)
    return _Fetched(listed, False, None)


def _aliases(model_id: str) -> tuple[str, ...]:
    """``X-YYYYMMDD`` is also requested as ``X``; ``claude-opus-4`` as ``claude-opus-4-0``; 3.x as ``X-latest``."""
    dated = _DATED.fullmatch(model_id)
    if dated is None:
        return ()
    base = dated["base"]
    aliases = [base]
    if _FAMILY_MAJOR.fullmatch(base):
        aliases.append(f"{base}-0")
    if base.startswith("claude-3"):
        aliases.append(f"{base}-latest")
    return tuple(aliases)


def _capped(models: tuple[ListedModel, ...], complete: bool) -> tuple[tuple[ListedModel, ...], bool]:
    if len(models) > MAX_LISTED_MODELS:
        return models[:MAX_LISTED_MODELS], False
    return models, complete


def _etag(response: httpx.Response) -> str | None:
    etag = response.headers.get("etag")
    if etag is None or not etag.isprintable() or len(etag) > 512:
        return None
    return etag


def _token_failure(exc: RuntimeError) -> str:
    from ..codex import CodexAuthError, CodexHTTPError
    from ..providers.anthropic_errors import AnthropicAuthError, AnthropicHTTPError

    if isinstance(exc, (CodexAuthError, AnthropicAuthError)):
        return "auth_failed"
    if isinstance(exc, (CodexHTTPError, AnthropicHTTPError)):
        if exc.status_code is None:
            return "network"
        return "rate_limited" if exc.status_code == 429 else "provider_error"
    return "provider_error"
