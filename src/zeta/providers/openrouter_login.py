"""OpenRouter's PKCE flow issues a static key, not a refresh token."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urlencode

import httpx

from ..accounts.static import valid_api_key
from ..core.http_privacy import private_http_io
from ..core.login_flow import LoginError

BASE_URL = "https://openrouter.ai/api/v1"
CALLBACK_PATH = "/callback"


def authorize_url(state: str, challenge: str, redirect_uri: str) -> str:
    # OpenRouter appends the code to callback_url; bind state to that URL.
    return "https://openrouter.ai/auth?" + urlencode({
        "callback_url": redirect_uri + "?" + urlencode({"state": state}),
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })


async def exchange_key(
    client: httpx.AsyncClient, code: str, state: str, verifier: str, redirect_uri: str,
) -> str:
    del state, redirect_uri  # The shared loopback receiver has already checked state.
    try:
        with private_http_io():
            async with asyncio.timeout(15), client.stream(
                "POST", BASE_URL + "/auth/keys",
                json={"code": code, "code_verifier": verifier, "code_challenge_method": "S256"},
                follow_redirects=False,
            ) as response:
                if not response.is_success:
                    raise LoginError(f"OpenRouter key exchange failed (HTTP {response.status_code})")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > 64 * 1024:
                        raise LoginError("OpenRouter returned an invalid key response")
                    body.extend(chunk)
    except (httpx.HTTPError, TimeoutError):
        raise LoginError("OpenRouter key exchange failed; try again") from None
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        raise LoginError("OpenRouter returned an invalid key response") from None
    key = value.get("key") if isinstance(value, dict) else None
    if not valid_api_key(key):
        raise LoginError("OpenRouter returned an invalid key response")
    return key
