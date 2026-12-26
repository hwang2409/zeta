"""Which models each provider serves, and how to map a model back to a provider.

This is plain data, kept out of the providers package so the tool layer can read
it too: tools must not import providers, but the agent tool has to advertise the
models a child may run on.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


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


ENDPOINT_SLUG = re.compile(r"[a-z0-9_-]{1,32}")
_REMOTE_ID = re.compile(r"[A-Za-z0-9_.:@+/-]{1,512}")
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


_LIVE_MODELS: dict[str, frozenset[str]] = {}


def update_live_catalog(provider: str, models: frozenset[str]) -> None:
    """Publish a successful live catalog for other model consumers."""

    _LIVE_MODELS[provider] = models


def known_model_names(*, include_openai: bool = False) -> list[str]:
    """Return every known static or successfully loaded live model, sorted."""

    models = (*PROVIDER_MODELS.values(), *_LIVE_MODELS.values())
    return sorted(set().union(*models, _OPENAI_METADATA if include_openai else ()))


def provider_for_model(model: str) -> str:
    """Return the provider serving a model, or raise naming the valid choices.

    Backed by the static table above rather than tui.models.load_model_catalog:
    that one reaches the network for claude and returns None whenever it fails,
    neither of which a tool call can absorb.
    """

    if model.startswith("openai:"):
        OpenAIModelName.parse(model)
        return "openai"
    for provider, models in PROVIDER_MODELS.items():
        if model in models or model in _LIVE_MODELS.get(provider, ()):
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
