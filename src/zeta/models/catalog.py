"""Which models each provider serves, and how to map a model back to a provider.

This is plain data, kept out of the providers package so the tool layer can read
it too: tools must not import providers, but the agent tool has to advertise the
models a child may run on.
"""

from __future__ import annotations


PROVIDERS = frozenset({"claude", "codex", "ollama"})
REMOVED_PROVIDER_ERROR = (
    "the fake provider was removed; choose claude, codex or ollama"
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
            "gpt-5.3-codex-spark",
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-5.5",
            "gpt-5.6-luna",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-reserve",
        }
    ),
}


def validate_provider(provider: str) -> str:
    """Return a supported provider or raise a stable configuration error."""

    if provider == "fake":
        raise ValueError(REMOVED_PROVIDER_ERROR)
    if provider not in PROVIDERS:
        raise ValueError(
            f"unknown provider {provider!r}; choose claude, codex or ollama"
        )
    return provider


def default_model(provider: str) -> str | None:
    """Return the built-in default model for a provider, if it has one."""

    return DEFAULT_MODELS.get(provider)


_LIVE_MODELS: dict[str, frozenset[str]] = {}


def _build_model_to_provider() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for provider, models in PROVIDER_MODELS.items():
        for model in models:
            mapping.setdefault(model, provider)
        for model in _LIVE_MODELS.get(provider, ()):
            mapping.setdefault(model, provider)
    return mapping


_MODEL_TO_PROVIDER: dict[str, str] = _build_model_to_provider()
_KNOWN_MODELS_CACHE: tuple[str, ...] = tuple(sorted(_MODEL_TO_PROVIDER))


def update_live_catalog(provider: str, models: frozenset[str]) -> None:
    """Publish a successful live catalog for other model consumers."""

    global _MODEL_TO_PROVIDER, _KNOWN_MODELS_CACHE
    if _LIVE_MODELS.get(provider) == models:
        return
    _LIVE_MODELS[provider] = models
    _MODEL_TO_PROVIDER = _build_model_to_provider()
    _KNOWN_MODELS_CACHE = tuple(
        sorted(
            model
            for group in (*PROVIDER_MODELS.values(), *_LIVE_MODELS.values())
            for model in group
        )
    )


def known_model_names() -> list[str]:
    """Return every known static or successfully loaded live model, sorted."""

    return list(_KNOWN_MODELS_CACHE)


def provider_for_model(model: str) -> str:
    """Return the provider serving a model, or raise naming the valid choices.

    Backed by the static table above rather than tui.models.load_model_catalog:
    that one reaches the network for claude and returns None whenever it fails,
    neither of which a tool call can absorb.
    """

    provider = _MODEL_TO_PROVIDER.get(model)
    if provider is not None:
        return provider
    if ":" in model:
        return "ollama"
    if model.startswith("claude-"):
        return "claude"
    if model.startswith("gpt-") or (
        len(model) > 1 and model[0] == "o" and model[1].isdigit()
    ):
        return "codex"
    choices = ", ".join(_KNOWN_MODELS_CACHE)
    raise ValueError(f"unknown model {model!r}; choose one of: {choices}")


__all__ = [
    "DEFAULT_MODELS",
    "PROVIDERS",
    "PROVIDER_MODELS",
    "REMOVED_PROVIDER_ERROR",
    "default_model",
    "known_model_names",
    "provider_for_model",
    "update_live_catalog",
    "validate_provider",
]
