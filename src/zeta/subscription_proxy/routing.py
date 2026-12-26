"""Resolve explicit account routes without inspecting credential state."""

from ..accounts import AccountId, AccountStore
from ..models.catalog import PROVIDER_MODELS
from ..providers.anthropic import MODEL_MAX_OUTPUT_TOKENS
from .errors import Fault, Rejected


def route(model: str, store: AccountStore, *, max_tokens: int = 0) -> tuple[AccountId, str]:
    provider, colon, rest = model.partition(":")
    name, slash, remote = rest.partition("/")
    if provider != "claude" or not colon or not slash or not remote or "/" in remote or ":" in rest:
        raise Rejected()
    try:
        account = AccountId("anthropic", name)
    except ValueError:
        raise Rejected() from None
    if account.name != name:
        raise Rejected()
    if remote not in PROVIDER_MODELS["claude"] or remote not in MODEL_MAX_OUTPUT_TOKENS:
        raise Rejected(Fault.NOT_FOUND)
    if max_tokens > MODEL_MAX_OUTPUT_TOKENS[remote]:
        raise Rejected()
    if not store.is_registered(account):
        raise Rejected(Fault.NOT_FOUND)
    return account, remote
