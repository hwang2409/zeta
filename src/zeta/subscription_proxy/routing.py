"""Resolve explicit account routes without inspecting credential state."""

from ..accounts import AccountId, AccountStore
from ..models.catalog import PROVIDER_MODELS
from ..providers.anthropic import MODEL_MAX_OUTPUT_TOKENS
from ..providers.google_wire import _MODEL_ID
from .errors import Fault, Rejected


def google_route_identity(model: str) -> tuple[AccountId, str]:
    if type(model) is not str or len(model) > 296 or not model.isascii() or "%" in model:
        raise Rejected()
    provider, _, rest = model.partition(":")
    name, _, remote = rest.partition("/")
    if provider != "google" or remote in (".", "..") or _MODEL_ID.fullmatch(remote) is None:
        raise Rejected()
    return _account("google", name), remote


def _account(provider: str, name: str) -> AccountId:
    try:
        account = AccountId(provider, name)
    except ValueError:
        raise Rejected() from None
    if account.name != name:
        raise Rejected()
    return account


def _claude_route(model: str, max_tokens: int) -> tuple[AccountId, str]:
    provider, colon, rest = model.partition(":")
    name, slash, remote = rest.partition("/")
    if provider != "claude" or not colon or not slash or not remote or "/" in remote or ":" in rest:
        raise Rejected()
    account = _account("anthropic", name)
    if remote not in PROVIDER_MODELS["claude"] or remote not in MODEL_MAX_OUTPUT_TOKENS:
        raise Rejected(Fault.NOT_FOUND)
    if max_tokens > MODEL_MAX_OUTPUT_TOKENS[remote]:
        raise Rejected()
    return account, remote


def route(model: str, store: AccountStore, *, google: bool = False, max_tokens: int = 0) -> tuple[AccountId, str]:
    account, remote = google_route_identity(model) if google else _claude_route(model, max_tokens)
    if not store.is_registered(account):
        raise Rejected(Fault.NOT_FOUND)
    return account, remote
