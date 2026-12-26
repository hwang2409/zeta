"""Keys for durable named-account selections and switch boundaries."""

from ..models.catalog import ENDPOINT_SLUG, OpenAIModelName


def account_provider(provider: str) -> str | None:
    if provider == "claude":
        return "anthropic"
    return provider if provider in {"anthropic", "codex", "openai"} else None


def account_pin_key(provider: str, model: str | None) -> str | None:
    if provider == "openai":
        return f"openai:{OpenAIModelName.parse(model or '').profile}"
    return account_provider(provider)


def pin_key_provider(key: str) -> str | None:
    if key in {"anthropic", "codex"}:
        return key
    provider, _, profile = key.partition(":")
    if provider == "openai" and ENDPOINT_SLUG.fullmatch(profile):
        return provider
    return None
