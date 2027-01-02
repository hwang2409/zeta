"""Which models each provider serves, and how to map a model back to a provider.

This is plain data, kept out of the providers package so the tool layer can read
it too: tools must not import providers, but the agent tool has to advertise the
models a child may run on.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..protocol.terminal_error import CATALOG_REASON, MODEL_NOT_FOUND, catalog_terminal_error


PROVIDERS = frozenset({"claude", "codex", "ollama", "openai"})
REMOVED_PROVIDER_ERROR = (
    "the fake provider was removed; choose claude, codex, ollama or openai"
)


DEFAULT_MODELS: dict[str, str] = {
    "ollama": "qwen3:4b",
    "claude": "claude-sonnet-4-6",
    "codex": "gpt-5.6-luna",
}


PROVIDER_MODELS: dict[str, frozenset[str]] = {
    "ollama": frozenset({"qwen3:4b", "qwen3:4b-instruct"}),
    "claude": frozenset(
        {
            "claude-fable-5",
            "claude-haiku-4-5",
            "claude-haiku-4-5-20251001",
            "claude-opus-4-5",
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-opus-5-5",
            "claude-sonnet-4-5-20250929",
            "claude-sonnet-4-6",
            "claude-sonnet-5",
        }
    ),
    "codex": frozenset(
        {
            "codex-auto-review",
            "gpt-5.6-luna",
            "gpt-reserve",
        }
    ),
}


ENDPOINT_SLUG = re.compile(r"[a-z0-9_-]{1,32}")
_REMOTE_ID = re.compile(r"[A-Za-z0-9_.:@+/-]{1,512}")
_ROUTABLE_MODEL_NAME = re.compile(r"[A-Za-z0-9_.:@+/-]{1,256}")
UNKNOWN_OPENAI_WINDOW = 8_192
UNKNOWN_OPENAI_CONTEXT = "unknown context; using 8,192 tokens"


@dataclass(frozen=True, slots=True)
class OpenAIModelName:
    profile: str
    remote_id: str

    def __post_init__(self) -> None:
        if not ENDPOINT_SLUG.fullmatch(self.profile) or not _REMOTE_ID.fullmatch(
            self.remote_id
        ) or any(part in {"", ".", ".."} for part in self.remote_id.split("/")):
            raise ValueError("expected openai:<profile>/<remote-model-id>")

    @classmethod
    def parse(cls, model: str) -> OpenAIModelName:
        prefix, _, remainder = model.partition(":")
        profile, _, remote_id = remainder.partition("/")
        if prefix != "openai":
            raise ValueError("expected openai:<profile>/<remote-model-id>")
        return cls(profile, remote_id)

    def __str__(self) -> str:
        return f"openai:{self.profile}/{self.remote_id}"


def model_display_name(model: str) -> str:
    """Compact label for a canonical OpenAI name; never use it for routing."""
    if model.startswith("openai:"):
        try:
            name = OpenAIModelName.parse(model)
        except ValueError:
            pass
        else:
            return f"{name.profile}/{name.remote_id}"
    return model


@dataclass(frozen=True, slots=True)
class OpenAIModelMetadata:
    context_window: int | None = None
    input_modalities: tuple[str, ...] = ("text",)
    tools: bool = False
    supported_parameters: tuple[str, ...] = ()
    max_completion_tokens: int | None = None
    input_price: str | None = None
    output_price: str | None = None
    stream_usage: bool = True

    @property
    def window(self) -> int:
        return self.context_window or UNKNOWN_OPENAI_WINDOW

    @property
    def warning(self) -> str | None:
        return UNKNOWN_OPENAI_CONTEXT if self.context_window is None else None


_OPENAI_METADATA: dict[str, OpenAIModelMetadata] = {}


def publish_openai_metadata(metadata: dict[str, OpenAIModelMetadata]) -> None:
    # The same snapshot owns metadata lookups and selectable names.
    global _OPENAI_METADATA
    _OPENAI_METADATA = metadata.copy()


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD price per million tokens for one model."""

    input: float
    output: float
    cache_read: float
    cache_write: float | None


def openai_model_metadata(model: str) -> OpenAIModelMetadata:
    return _OPENAI_METADATA.get(model, OpenAIModelMetadata())


def openai_model_pricing(model: str) -> ModelPricing | None:
    meta = openai_model_metadata(model)
    if meta.input_price is None or meta.output_price is None:
        return None
    try:
        inp, out = float(meta.input_price) * 1_000_000, float(meta.output_price) * 1_000_000
    except ValueError:
        return None
    if math.isfinite(inp) and math.isfinite(out) and inp >= 0 and out >= 0:
        return ModelPricing(inp, out, inp, None)
    return None


def validate_provider(provider: str) -> str:
    """Return a supported provider or raise a stable configuration error."""

    if provider == "fake":
        raise ValueError(REMOVED_PROVIDER_ERROR)
    if provider not in PROVIDERS:
        raise ValueError(
            f"unknown provider {provider!r}; choose claude, codex, ollama or openai"
        )
    return provider


def default_model(provider: str) -> str | None:
    """Return the built-in default model for a provider, if it has one."""

    return DEFAULT_MODELS.get(provider)


@dataclass(frozen=True, slots=True)
class HomeIdentity:
    """One zeta home: its directory identity in this process and its resolved path on disk."""

    device: int
    inode: int
    path: str


@dataclass(frozen=True, slots=True)
class EndpointSource:
    """An OpenAI-compatible endpoint profile and the source its model list comes from."""

    profile: str
    catalog: str
    base_url: str

    def __post_init__(self) -> None:
        if not ENDPOINT_SLUG.fullmatch(self.profile) or not self.catalog or not self.base_url:
            raise ValueError("invalid endpoint source")


_ACCOUNT_PROVIDERS = {"claude": "anthropic", "codex": "codex", "openai": "openai"}
_ACCOUNT_NAME = re.compile(r"[a-z0-9_-]{1,32}")
CATALOG_LOGIN_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class CatalogRoute:
    """The exact route a model listing describes: home, account, login instance, endpoint.

    ``login_id`` is the account's opaque ``catalog_login_id``: random, stable across
    token refreshes, replaced by every new login. A route is a snapshot taken off the
    event loop: captured once when the backend is built and again after its owner
    saves a login.
    """

    home: HomeIdentity
    provider: str
    account: str
    login_id: str
    endpoint: EndpointSource | None = None

    def __post_init__(self) -> None:
        stored, _, name = self.account.partition(":")
        if (
            _ACCOUNT_PROVIDERS.get(self.provider) != stored
            or not _ACCOUNT_NAME.fullmatch(name)
            or not CATALOG_LOGIN_ID.fullmatch(self.login_id)
            or (self.endpoint is None) == (self.provider == "openai")
        ):
            raise ValueError("invalid catalog route")


_MODEL_ID = re.compile(r"[A-Za-z0-9_.:@+/-]{1,600}")


@dataclass(frozen=True, slots=True)
class ModelListing:
    """Model IDs one source reports.

    Only a ``complete`` listing for a route can refuse a model: its publisher asserts
    it holds every request ID the route accepts, aliases included. A listing without
    a route only adds names for routing and suggestions. A malformed ID is dropped and
    makes the whole listing advisory. ``hidden`` names listed IDs the source does not
    show to users: they still route and admit, but are never suggested or picked as a
    successor.
    """

    provider: str
    models: frozenset[str]
    route: CatalogRoute | None = None
    complete: bool = False
    checked_at: float | None = None
    expires_at: float | None = None
    hidden: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        validate_provider(self.provider)
        if self.route is not None and self.route.provider != self.provider:
            raise ValueError("listing route serves another provider")
        if self.complete and (
            self.route is None
            or self.checked_at is None
            or self.expires_at is None
            or not math.isfinite(self.checked_at)
            or not math.isfinite(self.expires_at)
            or self.expires_at <= self.checked_at
        ):
            raise ValueError("a complete listing needs a route and a finite check window")
        given = frozenset(self.models)
        valid = frozenset(model for model in given if isinstance(model, str) and _MODEL_ID.fullmatch(model))
        object.__setattr__(self, "models", valid)
        object.__setattr__(self, "hidden", frozenset(self.hidden) & valid)
        if valid != given:
            object.__setattr__(self, "complete", False)

    def decisive(self, now: float) -> bool:
        return (
            self.complete
            and self.checked_at is not None
            and self.expires_at is not None
            and self.checked_at <= now < self.expires_at
        )


_LISTINGS: dict[tuple[str, CatalogRoute | None], ModelListing] = {}
_LISTINGS_LOCK = threading.Lock()


def publish_listing(listing: ModelListing) -> None:
    """Replace the listing for its provider and route; readers keep their snapshot."""

    global _LISTINGS
    with _LISTINGS_LOCK:
        _LISTINGS = {**_LISTINGS, (listing.provider, listing.route): listing}


def publish_newer_listing(listing: ModelListing) -> bool:
    """Publish unless the same provider and route already has a listing at least as new.

    A later check wins; for the same check, the longer decisive window wins, so a
    listing sync can extend a window that a short hydrate capped.
    """

    global _LISTINGS
    with _LISTINGS_LOCK:
        current = _LISTINGS.get((listing.provider, listing.route))
        if (
            current is not None
            and current.checked_at is not None
            and (
                listing.checked_at is None
                or current.checked_at > listing.checked_at
                or (
                    current.checked_at == listing.checked_at
                    and (listing.expires_at or 0.0) <= (current.expires_at or 0.0)
                )
            )
        ):
            return False
        _LISTINGS = {**_LISTINGS, (listing.provider, listing.route): listing}
        return True


def retain_current_logins(home: HomeIdentity, current: Mapping[str, str]) -> None:
    """Drop the home's routed listings whose login is not ``current[account]``.

    ``current`` maps each registered account to its catalog_login_id. A login
    replaced or removed by another process is dropped here; an account missing
    from ``current`` has no current login, so all its listings go.
    """

    global _LISTINGS
    with _LISTINGS_LOCK:
        _LISTINGS = {
            key: listing for key, listing in _LISTINGS.items()
            if listing.route is None
            or (listing.route.home.device, listing.route.home.inode) != (home.device, home.inode)
            or current.get(listing.route.account) == listing.route.login_id
        }


def forget_account_listings(home: HomeIdentity, account: str) -> None:
    """Drop every listing of an account in a home, for example after its login is replaced."""

    global _LISTINGS
    with _LISTINGS_LOCK:
        _LISTINGS = {
            key: listing for key, listing in _LISTINGS.items()
            if listing.route is None
            or (listing.route.home.device, listing.route.home.inode, listing.route.account)
            != (home.device, home.inode, account)
        }


def may_refuse(provider: str, *, now: float | None = None) -> bool:
    """Whether any fresh complete listing for ``provider`` exists; without one nothing can refuse.

    Pure and cheap, so request paths can skip capturing a route when no listing decides.
    """

    listings = _LISTINGS
    if not listings:
        return False
    now = time.time() if now is None else now
    return any(
        listing.provider == provider and listing.route is not None and listing.decisive(now)
        for listing in listings.values()
    )


def live_model_names(provider: str) -> frozenset[str]:
    """Every name a published listing for ``provider`` reports, advisory or complete."""
    return frozenset().union(
        *(listing.models for listing in _LISTINGS.values() if listing.provider == provider)
    )


_SHOWN_MODELS = 12
_SHOWN_MODEL_CHARS = 80


def _shown(model: str) -> str:
    if not _MODEL_ID.fullmatch(model):
        return "<invalid model name>"
    return model if len(model) <= _SHOWN_MODEL_CHARS else model[: _SHOWN_MODEL_CHARS - 3] + "..."


@dataclass(frozen=True, slots=True)
class ModelUnavailable:
    """A local refusal: a fresh complete listing for the serving route omits the model."""

    model: str
    account: str
    available: tuple[str, ...]
    available_on: tuple[str, ...]
    checked_at: float

    def message(self) -> str:
        shown = ", ".join(_shown(model) for model in self.available[:_SHOWN_MODELS]) or "none"
        if len(self.available) > _SHOWN_MODELS:
            shown += f" and {len(self.available) - _SHOWN_MODELS} more"
        checked = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(self.checked_at))
        detail = (
            f"{self.account} cannot use {_shown(self.model)} (model list checked {checked}). "
            f"available on {self.account}: {shown}."
        )
        if self.available_on:
            detail += f" also available on: {', '.join(self.available_on)}."
        return f"{catalog_terminal_error(CATALOG_REASON)['message']}\n{detail}"

    def wire_data(self) -> dict[str, object]:
        """Bounded public projection: no credential, no provider text, at most 12 names."""
        return {
            "reason": CATALOG_REASON,
            "model": _shown(self.model),
            "account": self.account,
            "available_models": [_shown(model) for model in self.available[:_SHOWN_MODELS]],
            "available_count": len(self.available),
            "available_on": list(self.available_on[:_SHOWN_MODELS]),
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.checked_at)),
        }


class ModelUnavailableError(ValueError):
    """A local admission refusal: the serving account's fresh complete listing omits the model.

    Raised before any session, child, or backend state changes. The decision is
    local, never a provider response, so it must not trigger a listing refresh.
    """

    code = MODEL_NOT_FOUND

    def __init__(self, refusal: ModelUnavailable) -> None:
        super().__init__(refusal.message())
        self.refusal = refusal


def model_refusal(
    route: CatalogRoute | None, model: str, *, now: float | None = None
) -> ModelUnavailable | None:
    """Refuse only when the route's fresh complete listing lacks the exact model ID.

    Pure: reads published listings only. An unknown route, a missing, advisory or
    expired listing, or a listed model admits.
    """

    if route is None:
        return None
    listings = _LISTINGS
    listing = listings.get((route.provider, route))
    now = time.time() if now is None else now
    if listing is None or not listing.decisive(now) or model in listing.models:
        return None
    available_on = sorted(
        other.route.account
        for other in listings.values()
        if other.route is not None
        and other.route.account != route.account
        and (other.route.home, other.route.provider, other.route.endpoint)
        == (route.home, route.provider, route.endpoint)
        and other.decisive(now)
        and model in other.models
    )
    checked_at = now if listing.checked_at is None else listing.checked_at
    return ModelUnavailable(
        model, route.account, tuple(sorted(listing.models)), tuple(available_on), checked_at
    )


def _decisive_listings(provider: str, now: float) -> list[ModelListing]:
    return [
        listing for listing in _LISTINGS.values()
        if listing.provider == provider and listing.route is not None and listing.decisive(now)
    ]


def refused_everywhere(provider: str, model: str, *, now: float | None = None) -> bool:
    """Whether ``provider`` has a fresh complete listing and none of them lists ``model``.

    Pure. This is "unavailable": refused by ``model_refusal`` on every account of the
    provider whose listing decides. No decisive listing (unknown, stale, or advisory) never refuses.
    """

    decisive = _decisive_listings(provider, time.time() if now is None else now)
    return bool(decisive) and not any(model in listing.models for listing in decisive)


_VERSION_TOKEN = re.compile(r"\d+(?:\.\d+)*")
_FAMILY_TOKEN = re.compile(r"[a-z]+")
_DATE_TOKEN = re.compile(r"\d{8}")
_VENDOR_PREFIXES = frozenset({"gpt", "claude"})


def model_family(model: str) -> tuple[tuple[str, ...], tuple[int, ...], int] | None:
    """The tier family, numeric version, and release date of a native model name, or None.

    The name splits on ``-`` after its vendor prefix (``gpt``, ``claude``). A trailing
    8-digit token is the date (0 when absent), never part of the version. The other
    numeric tokens are the version, read part by part (``5.6`` is (5, 6); trailing
    zero parts drop, so the alias ``claude-opus-4-0`` is version (4,)); the word
    tokens are the tier family: ``gpt-5.6-sol`` is (("sol",), (5, 6), 0) and
    ``claude-opus-4-20250514`` is (("opus",), (4,), 20250514). Rank by (version, date).
    A name with any other token, no family word, or no version has no family.
    """

    prefix, *tokens = model.split("-")
    if prefix not in _VENDOR_PREFIXES:
        return None
    date = 0
    if tokens and _DATE_TOKEN.fullmatch(tokens[-1]):
        date = int(tokens.pop())
    family: list[str] = []
    version: list[int] = []
    for token in tokens:
        if _VERSION_TOKEN.fullmatch(token):
            version.extend(int(part) for part in token.split("."))
        elif _FAMILY_TOKEN.fullmatch(token):
            family.append(token)
        else:
            return None
    while len(version) > 1 and version[-1] == 0:
        version.pop()
    if not family or not version:
        return None
    return tuple(family), tuple(version), date


@dataclass(frozen=True, slots=True)
class ModelSuccessor:
    """The model a configured default runs on because no account can serve it."""

    configured: str
    successor: str
    provider: str
    account: str


def model_successor(model: str, *, now: float | None = None) -> ModelSuccessor | None:
    """The successor of a configured default that is unavailable, or None to keep the refusal.

    The rule: only when ``refused_everywhere`` holds for the model's provider, pick from
    that provider's fresh complete listings the model with the same tier family
    (``model_family``) and the highest (version, date), never a hidden one and never across
    providers. ``account`` names the first account (by name) whose listing holds it.
    Pure. Callers apply it only to configured defaults (a profile ``model``,
    a ``[model_classes]`` entry, settings ``model`` or ``memory_model``, ``DEFAULT_MODELS``),
    never to a model a user or client named.
    """

    family = model_family(model)
    if family is None:
        return None
    try:
        provider = provider_for_model(model)
    except ValueError:
        return None
    decisive = _decisive_listings(provider, time.time() if now is None else now)
    if not decisive or any(model in listing.models for listing in decisive):
        return None
    best: tuple[tuple[int, ...], int, str] | None = None
    for listing in decisive:
        for name in listing.models - listing.hidden:
            candidate = model_family(name)
            if candidate is not None and candidate[0] == family[0] and (
                best is None or (candidate[1], candidate[2], name) > best
            ):
                best = (candidate[1], candidate[2], name)
    if best is None:
        return None
    successor = best[2]
    account = min(
        listing.route.account for listing in decisive
        if listing.route is not None and successor in listing.models
    )
    return ModelSuccessor(model, successor, provider, account)


def _newest_first(names: Iterable[str]) -> list[str]:
    """Versioned names by (version, date) newest first, then the rest; ties by name."""

    def rank(name: str) -> tuple[bool, tuple[int, ...], int]:
        family = model_family(name)
        return (False, (), 0) if family is None else (True, family[1], family[2])

    return sorted(sorted(names), key=rank, reverse=True)


def suggested_model_names(providers: Iterable[str], *, now: float | None = None) -> tuple[str, ...]:
    """Models to suggest for ``providers``: their published listings, newest version first.

    A provider with no published listing falls back to its static table. Hidden
    listed models and models ``refused_everywhere`` are left out. Pure and
    deterministic for the same listings, so a tool schema built from it stays stable.
    """

    now = time.time() if now is None else now
    names: list[str] = []
    for provider in dict.fromkeys(providers):
        listings = [listing for listing in _LISTINGS.values() if listing.provider == provider]
        shown = (
            set().union(*(listing.models - listing.hidden for listing in listings))
            if listings else set(PROVIDER_MODELS.get(provider, ()))
        )
        names.extend(_newest_first(
            name for name in shown if not refused_everywhere(provider, name, now=now)
        ))
    return tuple(names)


def known_model_names(*, include_openai: bool = False) -> list[str]:
    """Return every known static or successfully loaded live model, sorted.

    OpenAI-compatible names come only with ``include_openai``, as their metadata does.
    """

    live = (
        listing.models for listing in _LISTINGS.values() if include_openai or listing.provider != "openai"
    )
    return sorted(set().union(*PROVIDER_MODELS.values(), *live, _OPENAI_METADATA if include_openai else ()))


def provider_for_model(model: str) -> str:
    """Return the provider serving a model, or raise naming the valid choices.

    Backed by the static table and the published listings only: no I/O, so a
    tool call can always absorb it.
    """

    if model.startswith("openai:"):
        OpenAIModelName.parse(model)
        return "openai"
    for provider, models in PROVIDER_MODELS.items():
        if model in models or model in live_model_names(provider):
            return provider
    if ":" in model:
        return "ollama"
    if model.startswith("claude-"):
        return "claude"
    if model.startswith("gpt-") or (
        len(model) > 1 and model[0] == "o" and model[1].isdigit()
    ):
        return "codex"
    choices = ", ".join(known_model_names())
    raise ValueError(f"unknown model {model!r}; choose one of: {choices}")


def is_routable_model(model: str) -> bool:
    """Memory only: a bounded name that routes to a provider; availability is checked off-loop later."""
    if not _ROUTABLE_MODEL_NAME.fullmatch(model):
        return False
    if model.startswith("openai:"):
        return model in known_model_names(include_openai=True)  # a configured endpoint profile
    try:
        provider_for_model(model)
    except ValueError:
        return False
    return True


__all__ = [
    "DEFAULT_MODELS",
    "PROVIDERS",
    "PROVIDER_MODELS",
    "REMOVED_PROVIDER_ERROR",
    "CatalogRoute",
    "EndpointSource",
    "HomeIdentity",
    "ModelListing",
    "ModelSuccessor",
    "ModelUnavailable",
    "ModelUnavailableError",
    "default_model",
    "forget_account_listings",
    "is_routable_model",
    "known_model_names",
    "live_model_names",
    "may_refuse",
    "model_family",
    "model_refusal",
    "model_successor",
    "provider_for_model",
    "publish_listing",
    "refused_everywhere",
    "suggested_model_names",
    "validate_provider",
]
