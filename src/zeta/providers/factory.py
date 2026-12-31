"""Build a completion backend for a network provider.

The agent tool lets a child run on a different model than its parent, so backend
construction has to be reachable from outside the TUI, where it used to live.

Only real providers are built here. Test backends are injected at the runtime
composition seam and are not part of this module.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..accounts import (
    AccountCredentials,
    AccountId,
    AccountStore,
)
from ..accounts.home import AccountHome
from ..config.settings import load_settings
from ..core.session import account_home, env_home
from ..core.slash import context_window
from ..models.catalog import (
    EndpointSource,
    OpenAIModelName,
    openai_model_metadata,
    provider_for_model,
)
from ..protocol.types import CompletionBackend
from .anthropic import (
    AnthropicApiKeyCredential,
    AnthropicAuthError,
    AnthropicBackend,
    AnthropicCredential,
)
from .codex import DEFAULT_CODEX_MODEL, CodexBackend
from .completion import MAX_STALL_RETRIES, TRANSPORT_IDLE_SECONDS
from .ollama import (
    DEFAULT_OLLAMA_MODEL,
    OllamaBackend,
    model_context_window,
    ollama_endpoint,
)
from .openai_compat import OpenAICompatBackend

DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"

# Opt-in gate for ZETA-87 API-key auth: a bare ANTHROPIC_API_KEY must never,
# on its own, change how an interactive session authenticates (plenty of
# developers have it exported for unrelated tools), so a session only uses it
# once this is also set explicitly.
API_KEY_OPT_IN_VAR = "ZETA_ALLOW_API_KEY"


def credential_store(
    provider: str,
    *,
    home: str | Path | None = None,
    account: AccountId | None = None,
    account_runtime: AccountHome | None = None,
) -> AccountCredentials | None:
    """Return the account credential adapter, or None for credential-free providers."""

    if provider not in {"claude", "codex"}:
        return None
    if account_runtime is None:
        account_runtime = AccountHome(AccountStore(account_home(home)))
    return account_runtime.credentials(provider, account)


def _anthropic_credential(
    runtime_home: Path, account: AccountId | None, account_runtime: AccountHome | None
) -> AnthropicCredential:
    """Pick Claude's credential source, defaulting to subscription OAuth.

    API-key auth is opt-in only: it exists for evaluation (see
    docs/design.md ZETA-87), never as an implicit fallback for an interactive
    session that merely has ANTHROPIC_API_KEY set in its environment.
    """

    if os.environ.get(API_KEY_OPT_IN_VAR) != "1":
        credential = credential_store(
            "claude", home=runtime_home, account=account, account_runtime=account_runtime
        )
        assert credential is not None
        return credential
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise AnthropicAuthError(
            f"{API_KEY_OPT_IN_VAR}=1 is set but ANTHROPIC_API_KEY is empty; "
            "either set ANTHROPIC_API_KEY to use API-key auth, or unset "
            f"{API_KEY_OPT_IN_VAR} and run `zeta login` for subscription OAuth"
        )
    return AnthropicApiKeyCredential(api_key)


def child_credential_error(
    store: AccountCredentials | None, provider: str
) -> str | None:
    if store is None:
        return None
    tokens = store.read() or store.bootstrap()
    if tokens is None:
        return f"agent error: not logged in to {provider}; run zeta login --provider {provider}"
    return None


def load_anthropic_oauth_compat(home: Path) -> bool:
    return load_settings(home=home).settings.anthropic_oauth_compat is True


def build_backend(
    provider: str,
    model: str | None,
    *,
    home: str | Path | None = None,
    stall_seconds: float | None = None,
    stall_retries: int | None = None,
    require_credentials: bool = False,
    ollama_base_url: str | None = None,
    token_budget: int | None = None,
    account: AccountId | None = None,
    account_runtime: AccountHome | None = None,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
    registered_account_only: bool = False,
    oauth_compat_setting: bool | None = None,
) -> tuple[CompletionBackend, str]:
    """Build a network provider backend and report the model it settled on."""

    if provider != "claude" and (
        max_output_tokens is not None or thinking_budget is not None or registered_account_only
        or oauth_compat_setting is not None
    ):
        raise ValueError("Claude-only backend options")
    if registered_account_only and (account is None or account_runtime is None or require_credentials):
        raise ValueError("an explicit registered account runtime is required")
    runtime_home = Path(home) if home is not None else env_home()
    stall_kwargs = {
        "stall_seconds": (
            TRANSPORT_IDLE_SECONDS if stall_seconds is None else stall_seconds
        ),
        "stall_retries": (
            MAX_STALL_RETRIES if stall_retries is None else stall_retries
        ),
    }
    if provider == "claude":
        credential = (
            credential_store("claude", account=account, account_runtime=account_runtime)
            if registered_account_only
            else _anthropic_credential(runtime_home, account, account_runtime)
        )
        assert credential is not None
        if isinstance(credential, AccountCredentials):
            credential.capture_catalog_route()
        selected_model = model or DEFAULT_CLAUDE_MODEL
        if require_credentials:
            _require_credentials(credential)
        if oauth_compat_setting is None:
            oauth_compat_setting = load_anthropic_oauth_compat(runtime_home)
        return AnthropicBackend(
            model=selected_model,
            max_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            registered_account_only=registered_account_only,
            token_store=credential,
            diagnostics_path=runtime_home / "logs" / "stream-diagnostics.jsonl",
            oauth_compat_setting=oauth_compat_setting,
            **stall_kwargs,
        ), selected_model
    if provider == "codex":
        credential = credential_store(
            "codex", home=runtime_home, account=account, account_runtime=account_runtime
        )
        assert credential is not None
        credential.capture_catalog_route()
        if require_credentials:
            _require_credentials(credential)
        selected_model = model or DEFAULT_CODEX_MODEL
        return CodexBackend(
            model=selected_model,
            token_store=credential,
            diagnostics_path=runtime_home / "logs" / "stream-diagnostics.jsonl",
            **stall_kwargs,
        ), selected_model
    if provider == "openai":
        if model is None:
            raise ValueError("OpenAI-compatible backend requires a canonical model name")
        name = OpenAIModelName.parse(model)
        endpoint = load_settings(home=runtime_home).settings.openai_endpoints.get(name.profile)
        if endpoint is None:
            raise ValueError("OpenAI endpoint profile is not configured")
        credential = None
        if endpoint.auth == "key":
            account_runtime = account_runtime or AccountHome(AccountStore(account_home(runtime_home)))
            credential = account_runtime.static_credentials(account, reference=endpoint.account)
            credential.capture_catalog_route(EndpointSource(name.profile, endpoint.catalog, endpoint.base_url))
            if require_credentials and credential.read() is None:
                raise credential.login_required_error()
        return OpenAICompatBackend(
            model=model, base_url=endpoint.base_url, credential=credential,
            capabilities=openai_model_metadata(model), **stall_kwargs,
        ), model
    if provider == "ollama":
        selected_model = model or DEFAULT_OLLAMA_MODEL
        configured_url = load_settings(home=runtime_home).settings.ollama_base_url
        base_url = (
            ollama_base_url
            or os.environ.get("ZETA_OLLAMA_BASE_URL")
            or ollama_endpoint(configured_url)
        )
        window = context_window("ollama", selected_model)
        if window is None:
            window = model_context_window(selected_model, base_url)
        requested_budget = token_budget or window
        effective_budget = min(requested_budget, window)
        return OllamaBackend(
            model=selected_model,
            base_url=base_url,
            stall_seconds=stall_kwargs["stall_seconds"],
            stall_retries=stall_kwargs["stall_retries"],
            diagnostics_path=runtime_home / "logs" / "stream-diagnostics.jsonl",
            token_budget=effective_budget,
            model_context_window=window,
        ), selected_model
    raise ValueError(f"unsupported provider: {provider}")


def _require_credentials(
    credential: AnthropicCredential | AccountCredentials,
) -> None:
    """Check local login availability without refreshing or sending a request."""
    if (
        isinstance(credential, AccountCredentials)
        and credential.read() is None
        and credential.bootstrap() is None
    ):
        raise credential.login_required_error()


__all__ = [
    "API_KEY_OPT_IN_VAR",
    "DEFAULT_CLAUDE_MODEL",
    "DEFAULT_CODEX_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "build_backend",
    "child_credential_error",
    "credential_store",
    "provider_for_model",
]
