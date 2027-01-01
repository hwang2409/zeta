"""Shared Codex authentication and request primitives.

This neutral module is used by the Codex provider and side-call tools. It imports
neither package so request authentication has one owner without crossing seams.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from .core.http_privacy import UpstreamResponse
from .oauth import (
    OAuthRefreshFailure,
    OAuthTokens,
    ProviderLoginRequiredError,
    classify_oauth_refresh_failure,
    raise_if_unreadable,
)


class CodexBackendError(RuntimeError):
    """Base class for errors that the agent loop can report."""

    code = "backend_error"


class CodexAuthError(CodexBackendError):
    """Raised when ChatGPT subscription credentials are missing or invalid."""

    code = "auth_error"

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CodexLoginRequiredError(CodexAuthError, ProviderLoginRequiredError):
    """Raised when no Codex OAuth login is available."""


class CodexHTTPError(CodexBackendError):
    """Raised when the ChatGPT backend returns an unsuccessful response."""

    code = "http_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        response_body: bytes | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.response_body = response_body
        self.retryable = retryable


class CodexStreamError(CodexBackendError):
    """Raised when a Responses SSE stream violates its lifecycle contract."""

    code = "stream_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
        retry_reason: str | None = None,
        is_stall: bool = False,
    ) -> None:
        super().__init__(message)
        if type(code) is str and code:
            self.code = code
        self.status_code = status_code if type(status_code) is int else None
        self.retryable = retryable
        self.retry_reason = retry_reason
        self.is_stall = is_stall
        self.diagnostic_context: dict[str, object] = {}


CODEX_API_URL = "https://chatgpt.com/backend-api/codex/responses"
CODEX_MODELS_URL = "https://chatgpt.com/backend-api/codex/models"
# The catalog hides models whose minimum client version is above the request's, so a
# version above every release lists them all and never goes stale. Probe 2026-12-30:
# 0.174.0, 1.0.0, 99.0.0, and 999.0.0 list the same slugs on every account; 0.100.0 lists 1.
CODEX_CATALOG_CLIENT_VERSION = "999.0.0"
CODEX_ISSUER = "https://auth.openai.com"
CODEX_AUTHORIZE_URL = "https://auth.openai.com/oauth/authorize"
CODEX_TOKEN_URL = "https://auth.openai.com/oauth/token"
CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
CODEX_OAUTH_SCOPES = "openid profile email offline_access"
DEFAULT_CODEX_REDIRECT_URI = "http://localhost:1455/auth/callback"
DEFAULT_CODEX_MODEL = "gpt-5.6-luna"
JWT_AUTH_CLAIM = "https://api.openai.com/auth"


def build_authorization_url(
    state: str,
    code_challenge: str,
    redirect_uri: str = DEFAULT_CODEX_REDIRECT_URI,
) -> str:
    """Build the ChatGPT plan OAuth PKCE authorization URL."""

    if not state or not code_challenge or not redirect_uri:
        raise CodexAuthError("Codex OAuth PKCE parameters are incomplete")
    params = {
        "client_id": CODEX_CLIENT_ID,
        "response_type": "code",
        "scope": CODEX_OAUTH_SCOPES,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
        "state": state,
        "originator": "codex_cli_rs",
        "redirect_uri": redirect_uri,
    }
    return f"{CODEX_AUTHORIZE_URL}?{urlencode(params)}"


async def exchange_authorization_code(
    client: httpx.AsyncClient,
    code: str,
    state: str,
    code_verifier: str,
    redirect_uri: str,
    *,
    token_url: str = CODEX_TOKEN_URL,
) -> OAuthTokens:
    """Exchange a ChatGPT plan authorization code for OAuth tokens."""

    if not code or not state or not code_verifier or not redirect_uri:
        raise CodexAuthError("Codex OAuth code exchange parameters are incomplete")
    return await _token_request(client, token_url, {
        "grant_type": "authorization_code",
        "client_id": CODEX_CLIENT_ID,
        "code": code,
        "state": state,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
    })


async def _token_request(client: httpx.AsyncClient, token_url: str, data: dict[str, str]) -> OAuthTokens:
    try:
        response = await client.post(token_url, data=data, headers={"accept": "application/json"})
    except httpx.HTTPError as exc:
        raise CodexAuthError("Codex OAuth code exchange failed") from exc
    if response.status_code >= 400:
        raise CodexHTTPError(
            f"Codex OAuth code exchange failed with HTTP {response.status_code}"
        )
    try:
        value = response.json()
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CodexAuthError("Codex OAuth code response is invalid") from exc
    if not isinstance(value, Mapping):
        raise CodexAuthError("Codex OAuth code response is invalid")
    access = _first_string(value, "access_token", "accessToken", "access")
    refresh = _first_string(value, "refresh_token", "refreshToken", "refresh")
    expires_in = value.get("expires_in", value.get("expiresIn"))
    if not access or not refresh or type(expires_in) not in {int, float}:
        raise CodexAuthError("Codex OAuth code response is invalid")
    identity = _first_string(value, "id_token", "idToken")
    claims = _jwt_payload(identity) if identity else {}
    email = _first_string(claims, "email")
    workspace = _first_string(claims, "organization_name", "workspace")
    return OAuthTokens(
        access,
        refresh,
        time.time() + float(expires_in) - 300,
        email,
        workspace,
    )


@dataclass(frozen=True, slots=True)
class DeviceCode:
    """One device authorization; the user code and id are never shown in a repr."""

    verification_url: str
    user_code: str = field(repr=False)
    device_auth_id: str = field(repr=False)
    interval: float


async def request_device_code(
    client: httpx.AsyncClient, *, issuer: str = CODEX_ISSUER,
) -> DeviceCode:
    """Ask for a device user code (the flow ``codex login --device-auth`` uses)."""

    try:
        response = await client.post(
            f"{issuer}/api/accounts/deviceauth/usercode", json={"client_id": CODEX_CLIENT_ID},
            headers={"accept": "application/json"},
        )
    except httpx.HTTPError as exc:
        raise CodexAuthError("Codex device code request failed") from exc
    if response.status_code >= 400:
        raise CodexHTTPError(f"Codex device code request failed with HTTP {response.status_code}")
    try:
        value = response.json()
    except (TypeError, ValueError) as exc:
        raise CodexAuthError("Codex device code response is invalid") from exc
    if not isinstance(value, Mapping):
        raise CodexAuthError("Codex device code response is invalid")
    user_code = _first_string(value, "user_code", "usercode")
    device_auth_id = _first_string(value, "device_auth_id")
    try:
        interval = float(str(value.get("interval", 5)).strip())
    except ValueError:
        interval = 5.0
    interval = min(max(interval, 1.0), 30.0) if math.isfinite(interval) else 5.0
    if not user_code or not device_auth_id or not user_code.isascii() or len(user_code) > 64:
        raise CodexAuthError("Codex device code response is invalid")
    return DeviceCode(f"{issuer}/codex/device", user_code, device_auth_id, interval)


async def complete_device_code(
    client: httpx.AsyncClient, device: DeviceCode, *, issuer: str = CODEX_ISSUER,
) -> OAuthTokens:
    """Poll until the user approves the code, then exchange the issued code; the caller bounds the time."""

    while True:
        try:
            response = await client.post(
                f"{issuer}/api/accounts/deviceauth/token",
                json={"device_auth_id": device.device_auth_id, "user_code": device.user_code},
                headers={"accept": "application/json"},
            )
        except httpx.HTTPError as exc:
            raise CodexAuthError("Codex device code poll failed") from exc
        if response.status_code in {403, 404}:
            await asyncio.sleep(device.interval)
            continue
        if response.status_code >= 400:
            raise CodexHTTPError(f"Codex device code poll failed with HTTP {response.status_code}")
        try:
            value = response.json()
        except (TypeError, ValueError) as exc:
            raise CodexAuthError("Codex device code grant is invalid") from exc
        code = _first_string(value, "authorization_code") if isinstance(value, Mapping) else None
        verifier = _first_string(value, "code_verifier") if isinstance(value, Mapping) else None
        if not code or not verifier:
            raise CodexAuthError("Codex device code grant is invalid")
        return await _token_request(client, f"{issuer}/oauth/token", {
            "grant_type": "authorization_code",
            "client_id": CODEX_CLIENT_ID,
            "code": code,
            "redirect_uri": f"{issuer}/deviceauth/callback",
            "code_verifier": verifier,
        })


def _first_string(value: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        candidate = value.get(key)
        if type(candidate) is str and candidate:
            return candidate
    return None


def _extract_codex_tokens(value: Any) -> OAuthTokens:
    if not isinstance(value, Mapping):
        raise TypeError("Codex credentials are not an object")
    nested = value.get("tokens")
    if isinstance(nested, Mapping):
        value = nested
    access = _first_string(value, "access_token", "accessToken", "access")
    refresh = _first_string(value, "refresh_token", "refreshToken", "refresh")
    if not access or not refresh:
        raise ValueError("Codex credentials are incomplete")
    payload = _jwt_payload(access)
    expiry = payload.get("exp")
    expires_at = (
        float(expiry)
        if type(expiry) in {int, float} and math.isfinite(float(expiry))
        else 0.0
    )
    return OAuthTokens(access, refresh, expires_at)


def _codex_auth_path() -> Path | None:
    if codex_home := os.environ.get("CODEX_HOME"):
        return Path(codex_home) / "auth.json"
    if "ZETA_HOME" not in os.environ:
        return Path.home() / ".codex" / "auth.json"
    return None


class CodexCredentialDriver:
    """Read Codex bootstrap credentials and implement provider OAuth behavior."""

    auth_error_type = CodexAuthError
    http_error_type = CodexHTTPError
    provider_label = "Codex"

    def login_required_error(self, message: str) -> CodexLoginRequiredError:
        return CodexLoginRequiredError(message)

    def __init__(self, *, token_url: str = CODEX_TOKEN_URL) -> None:
        self.token_url = token_url

    def bootstrap(self) -> OAuthTokens | None:
        auth_path = _codex_auth_path()
        if auth_path is None or not auth_path.exists():
            return None
        try:
            with auth_path.open() as handle:
                return _extract_codex_tokens(json.load(handle))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise_if_unreadable(exc, "Codex auth file")
            raise CodexAuthError("Codex credentials could not be read") from exc

    async def refresh(
        self, refresh_token: str, client: httpx.AsyncClient
    ) -> OAuthTokens:
        try:
            response = await client.post(
                self.token_url,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": CODEX_CLIENT_ID,
                },
                headers={"accept": "application/json"},
            )
        except httpx.HTTPError as exc:
            outcome = classify_oauth_refresh_failure(exception=exc)
            raise CodexHTTPError(
                "Codex OAuth token refresh failed",
                retryable=outcome is OAuthRefreshFailure.TRANSIENT,
            ) from exc
        if response.status_code >= 400:
            try:
                response_body = response.json()
            except (TypeError, ValueError, json.JSONDecodeError):
                response_body = None
            outcome = classify_oauth_refresh_failure(
                status_code=response.status_code, response_body=response_body
            )
            message = (
                f"Codex OAuth token refresh failed with HTTP {response.status_code}"
            )
            error = (
                CodexLoginRequiredError(message, status_code=response.status_code)
                if outcome is OAuthRefreshFailure.LOGIN_REQUIRED else
                CodexHTTPError(message, status_code=response.status_code,
                               retryable=outcome is OAuthRefreshFailure.TRANSIENT)
            )
            error.upstream_response = UpstreamResponse(response.status_code)
            raise error
        invalid = CodexAuthError("Codex OAuth token response is invalid")
        invalid.upstream_response = UpstreamResponse(response.status_code)
        try:
            value = response.json()
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise invalid from exc
        if not isinstance(value, Mapping):
            raise invalid
        access = _first_string(value, "access_token", "accessToken", "access")
        refresh = _first_string(value, "refresh_token", "refreshToken", "refresh")
        expires_in = value.get("expires_in", value.get("expiresIn"))
        refresh_keys = ("refresh_token", "refreshToken", "refresh")
        refresh_present = any(key in value for key in refresh_keys)
        if (
            not access
            or type(expires_in) not in {int, float}
            or (refresh_present and not refresh)
        ):
            raise invalid
        return OAuthTokens(
            access,
            refresh or refresh_token,
            time.time() + float(expires_in) - 300,
        )

    def auth_headers(self, token: str) -> dict[str, str]:
        return {
            "accept": "text/event-stream",
            "authorization": f"Bearer {token}",
            "chatgpt-account-id": extract_account_id(token),
            "content-type": "application/json",
            "originator": "zeta",
            "openai-beta": "responses=experimental",
            "user-agent": "zeta/0.1",
        }


def extract_account_id(access_token: str) -> str:
    """Derive the ChatGPT account id from the access token claim."""

    try:
        payload = _jwt_payload(access_token)
        account = payload[JWT_AUTH_CLAIM]["chatgpt_account_id"]
    except (
        KeyError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        binascii.Error,
        json.JSONDecodeError,
    ):
        raise CodexAuthError("Codex access token has no ChatGPT account id") from None
    if type(account) is not str or not account:
        raise CodexAuthError("Codex access token has no ChatGPT account id")
    return account


def _jwt_payload(access_token: str) -> Mapping[str, Any]:
    parts = access_token.split(".")
    if len(parts) != 3:
        raise ValueError
    encoded = parts[1] + "=" * (-len(parts[1]) % 4)
    payload = json.loads(base64.urlsafe_b64decode(encoded).decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError
    return payload


__all__ = [
    "CODEX_API_URL",
    "DEFAULT_CODEX_MODEL",
    "DEFAULT_CODEX_REDIRECT_URI",
    "CodexAuthError",
    "CodexBackendError",
    "CodexCredentialDriver",
    "CodexHTTPError",
    "CodexLoginRequiredError",
    "CodexStreamError",
    "build_authorization_url",
    "exchange_authorization_code",
    "extract_account_id",
]
