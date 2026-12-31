"""Model names the terminal UI offers: the static table plus every published listing."""

from __future__ import annotations

from collections.abc import Iterable

from ..models.catalog import PROVIDER_MODELS, OpenAIModelName, live_model_names, refused_everywhere

_WRONG_PROVIDER_PREFIXES = {
    "claude": ("gpt-", "o1", "o3", "o4", "gemini-", "llama-"),
    "codex": ("claude-", "gemini-", "llama-"),
    "ollama": (),
}


def validate_model_name(provider: str, model: str) -> None:
    if not model or any(character.isspace() for character in model):
        raise ValueError("model must be one nonempty word")
    if provider == "openai":
        OpenAIModelName.parse(model)
    if model.startswith(_WRONG_PROVIDER_PREFIXES.get(provider, ())):
        raise ValueError(f"model {model!r} has a wrong-provider prefix for {provider}")


def known_models(provider: str) -> tuple[str, ...]:
    """The provider's static table merged with its published listings, sorted.

    A name no account of the provider can serve (every fresh complete listing omits
    it) is left out. Pure: the account home's listing refresher publishes the live names.
    """

    names = {*PROVIDER_MODELS.get(provider, ()), *live_model_names(provider)}
    return tuple(sorted(name for name in names if not refused_everywhere(provider, name)))


def match_models(query: str, choices: Iterable[str]) -> tuple[str, ...]:
    """Return the choices containing ``query`` case-insensitively, in order."""

    needle = query.strip().lower()
    return tuple(name for name in choices if needle in name.lower())
