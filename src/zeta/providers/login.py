"""Shared provider wiring for CLI and native-client OAuth login."""

from pathlib import Path
from urllib.parse import urlsplit

from ..accounts import AccountId
from ..accounts.static import StaticCredentials
from ..codex import complete_device_code, request_device_code
from ..core.login_flow import DeviceLogin, LoginProvider
from ..oauth import OAuthTokens, build_pkce_parameters
from . import openrouter_login
from .anthropic import (
    DEFAULT_REDIRECT_URI as ANTHROPIC_REDIRECT_URI,
)
from .anthropic import (
    build_authorization_url as build_anthropic_authorization_url,
)
from .anthropic import (
    exchange_authorization_code as exchange_anthropic_authorization_code,
)
from .anthropic_errors import AnthropicAuthError, AnthropicHTTPError
from .codex import (
    DEFAULT_CODEX_REDIRECT_URI,
    CodexAuthError,
    CodexHTTPError,
    extract_account_id,
)
from .codex import (
    build_authorization_url as build_codex_authorization_url,
)
from .codex import (
    exchange_authorization_code as exchange_codex_authorization_code,
)
from .factory import credential_store

LOGIN_PROVIDER_ERRORS = (
    AnthropicAuthError,
    AnthropicHTTPError,
    CodexAuthError,
    CodexHTTPError,
)


def pkce_values() -> tuple[str, str, str]:
    parameters = build_pkce_parameters()
    return parameters.verifier, parameters.challenge, parameters.state


def _no_handle(tokens: OAuthTokens) -> str | None:
    del tokens
    return None


def _redirect_contract(redirect_uri: str) -> tuple[int, str]:
    parsed = urlsplit(redirect_uri)
    if parsed.port is None or not parsed.path:
        raise ValueError(f"invalid login redirect URI: {redirect_uri}")
    return parsed.port, parsed.path


def build_login_provider(
    provider: str, home: Path, account: str = "default"
) -> LoginProvider[OAuthTokens]:
    if provider == "anthropic":
        callback_port, callback_path = _redirect_contract(ANTHROPIC_REDIRECT_URI)
        return LoginProvider(
            name="anthropic",
            callback_port=callback_port,
            callback_path=callback_path,
            build_authorization_url=build_anthropic_authorization_url,
            exchange_authorization_code=exchange_anthropic_authorization_code,
            credential_store=credential_store(
                "claude", home=home, account=AccountId("anthropic", account)
            ),
            token_handle=_no_handle,
        )
    if provider == "codex":
        callback_port, callback_path = _redirect_contract(DEFAULT_CODEX_REDIRECT_URI)
        return LoginProvider(
            name="codex",
            callback_port=callback_port,
            callback_path=callback_path,
            build_authorization_url=build_codex_authorization_url,
            exchange_authorization_code=exchange_codex_authorization_code,
            credential_store=credential_store(
                "codex", home=home, account=AccountId("codex", account)
            ),
            token_handle=lambda tokens: extract_account_id(tokens.access_token),
            device_login=DeviceLogin(request_device_code, complete_device_code),
        )
    raise ValueError(f"unsupported login provider: {provider}")


def build_openrouter_login(credentials: StaticCredentials) -> LoginProvider[str]:
    return LoginProvider(
        name="openrouter",
        callback_port=0,
        callback_path=openrouter_login.CALLBACK_PATH,
        build_authorization_url=openrouter_login.authorize_url,
        exchange_authorization_code=openrouter_login.exchange_key,
        credential_store=credentials,
        token_handle=lambda key: None,
    )
