"""Runtime provider model catalogs used by the terminal UI."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..models.catalog import PROVIDER_MODELS, update_live_catalog
from ..protocol._fast_json import loads as _json_loads

if TYPE_CHECKING:
    from ..accounts import SessionAccountContext


MODEL_CATALOGS: dict[str, frozenset[str]] = {}
_MODEL_CATALOG_TIMEOUT = 2.0
_WRONG_PROVIDER_PREFIXES = {
    "claude": ("gpt-", "o1", "o3", "o4", "gemini-", "llama-"),
    "codex": ("claude-", "gemini-", "llama-"),
    "ollama": (),
}
_WHITESPACE_RE = re.compile(r"\s")
_MODEL_NAME_KEYS = ("id", "slug", "model", "name")


def validate_model_name(provider: str, model: str) -> None:
    if not model or _WHITESPACE_RE.search(model) is not None:
        raise ValueError("model must be one nonempty word")
    if model.startswith(_WRONG_PROVIDER_PREFIXES.get(provider, ())):
        raise ValueError(f"model {model!r} has a wrong-provider prefix for {provider}")


def known_models(provider: str, catalog: Iterable[str] | None = None) -> tuple[str, ...]:
    """Return the provider's static table merged with a loaded catalog, sorted.

    The static table answers instantly; the live catalog (network for claude,
    the CLI cache for codex) is folded in whenever it has arrived.
    """

    names = set(PROVIDER_MODELS.get(provider, ()))
    names.update(MODEL_CATALOGS.get(provider, ()))
    names.update(catalog or ())
    return tuple(sorted(names))


def match_models(query: str, choices: Iterable[str]) -> tuple[str, ...]:
    """Return the choices containing ``query`` case-insensitively, in order."""

    needle = query.strip().lower()
    if not needle:
        return tuple(choices)
    return tuple(name for name in choices if needle in name.lower())


def _model_names_from_payload(payload: Any) -> frozenset[str] | None:
    if not isinstance(payload, dict):
        return None
    entries = payload.get("data")
    if entries is None and "data" not in payload:
        entries = payload.get("models")
    if not isinstance(entries, list):
        return None
    names: set[str] = set()
    for item in entries:
        if isinstance(item, str):
            if item:
                names.add(item)
        elif isinstance(item, dict):
            for key in _MODEL_NAME_KEYS:
                value = item.get(key)
                if isinstance(value, str):
                    if value:
                        names.add(value)
                    break
    return frozenset(names)


def _load_codex_model_catalog() -> frozenset[str] | None:
    configured_home = os.environ.get("CODEX_HOME")
    home = Path.home()
    codex_home = Path(configured_home) if configured_home else home / ".codex"
    candidates = (
        codex_home / "models_cache.json",
        codex_home / "models.json",
        home / ".config" / "codex" / "models.json",
        Path(__file__).with_name("models.json"),
    )
    for path in candidates:
        try:
            payload = _json_loads(path.read_bytes())
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(payload, list):
            payload = {"data": payload}
        catalog = _model_names_from_payload(payload)
        if catalog is not None:
            return catalog
    return None


def _load_ollama_model_catalog() -> frozenset[str] | None:
    import httpx

    try:
        response = httpx.get(
            os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            + "/api/tags",
            timeout=1.0,
        )
        response.raise_for_status()
        return _model_names_from_payload(response.json())
    except (OSError, ValueError, TypeError, httpx.HTTPError):
        return None


def _load_claude_model_catalog(
    account_context: SessionAccountContext | None,
) -> frozenset[str] | None:
    if account_context is not None and account_context.auth_mode == "api-key":
        return None
    import httpx

    from ..core.session import env_home
    from ..providers.factory import credential_store

    backend_kwargs = (
        {"home": env_home()}
        if account_context is None
        else account_context.backend_kwargs("claude")
    )
    try:
        token_store = credential_store("claude", **backend_kwargs)
        assert token_store is not None
        tokens = token_store.read() or token_store.bootstrap()
        if tokens is None or not tokens.is_valid():
            return None
        response = httpx.get(
            "https://api.anthropic.com/v1/models",
            headers={
                "accept": "application/json",
                "anthropic-version": "2023-06-01",
                "authorization": f"Bearer {tokens.access_token}",
            },
            timeout=_MODEL_CATALOG_TIMEOUT,
        )
        response.raise_for_status()
        return _model_names_from_payload(response.json())
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        httpx.HTTPError,
    ):
        return None


def load_model_catalog(
    provider: str,
    *,
    account_context: SessionAccountContext | None = None,
) -> frozenset[str] | None:
    """Load a provider catalog, returning None when it cannot be obtained."""

    if provider == "codex":
        catalog = _load_codex_model_catalog()
    elif provider == "ollama":
        catalog = _load_ollama_model_catalog()
    elif provider == "claude":
        catalog = _load_claude_model_catalog(account_context)
    else:
        return None
    if catalog is not None:
        update_live_catalog(provider, catalog)
    return catalog
