"""OAuth 2.1 authorization-code + PKCE flow for MCP HTTP servers.

Follows the MCP authorization spec (draft 2025-06-18): the client discovers
the protected-resource metadata, then the authorization-server metadata,
optionally registers dynamically, then runs an authorization-code + PKCE
S256 flow against a localhost redirect. Tokens land in
``~/.zeta/mcp-tokens`` via :mod:`.oauth_store`; the PKCE verifier is never
persisted.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import http
import logging
import re
import secrets
import sys
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import httpx

from .config import RESERVED_AUTHORIZATION_PARAMS
from .oauth_store import MCPOAuthToken

logger = logging.getLogger(__name__)

OAUTH_LISTEN_TIMEOUT_SECONDS = 300.0
_REDIRECT_REQUEST_TIMEOUT_SECONDS = 10.0
DEFAULT_CLIENT_NAME = "zeta"
DEFAULT_REDIRECT_PATH = "/callback"
_MAX_SERVER_TEXT_LENGTH = 256
_MAX_OAUTH_URL_LENGTH = 2048


class MCPOAuthError(RuntimeError):
    """Raised when the OAuth flow fails."""


class MCPOAuthStateError(MCPOAuthError):
    """Raised when the redirect state parameter does not match."""


class MCPOAuthDeniedError(MCPOAuthError):
    """Raised for a provider error callback whose state matched."""


class MCPOAuthTimeoutError(MCPOAuthError):
    """Raised when no valid callback arrived before the listen deadline."""


class CallbackOutcome(Enum):
    """What one offered callback URL did to the attempt; never carries input text."""

    ACCEPTED = auto()
    DECLINED = auto()
    STATE_MISMATCH = auto()
    MALFORMED = auto()
    ALREADY_SUBMITTED = auto()
    EXPIRED = auto()
    NOT_OPEN = auto()


CallbackOffer = Callable[[str], CallbackOutcome]
MAX_CALLBACK_URL_LENGTH = 4096


class MCPOAuthTokenEndpointError(MCPOAuthError):
    """Raised when the token endpoint answers with an HTTP error status."""

    def __init__(self, message: str, status_code: int, body: object) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


BrowserOpener = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class AuthServerMetadata:
    """Subset of RFC 8414 metadata this client uses."""

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str | None
    scopes_supported: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProtectedResourceMetadata:
    """Result of the /.well-known/oauth-protected-resource probe."""

    resource: str
    authorization_server: str | None


def _terminal_safe_server_text(value: str) -> str:
    return "".join(
        character
        for character in value
        if ord(character) >= 32 and not 127 <= ord(character) <= 159
    )[:_MAX_SERVER_TEXT_LENGTH]


def _validate_oauth_url(value: str, label: str) -> None:
    if len(value) > _MAX_OAUTH_URL_LENGTH:
        raise MCPOAuthError(
            f"MCP OAuth: {label} must be at most {_MAX_OAUTH_URL_LENGTH} characters"
        )
    if any(
        character.isspace() or ord(character) < 32 or 127 <= ord(character) <= 159
        for character in value
    ):
        raise MCPOAuthError(
            f"MCP OAuth: {label} must not contain control or whitespace characters"
        )
    parsed = urlparse(value)
    if (
        parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise MCPOAuthError(
            f"MCP OAuth: {label} must be a complete URL without credentials"
        )
    if parsed.fragment:
        raise MCPOAuthError(f"MCP OAuth: {label} must not contain a fragment")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise MCPOAuthError(f"MCP OAuth: {label} must use https (except loopback)")


_ENCODED_DOT = re.compile(r"%2e", re.IGNORECASE)
_ENCODED_SEPARATOR = re.compile(r"%(?:2f|5c)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _UnavailableResourceMetadata:
    error: MCPOAuthError
    cause: Exception | None = None


def _has_ambiguous_url_parts(value: str) -> bool:
    parsed = urlparse(value)
    if parsed.username is not None or "?" in value or "#" in value:
        return True
    path = parsed.path
    if "\\" in path or "//" in path or _ENCODED_SEPARATOR.search(path):
        return True
    return any(
        _ENCODED_DOT.sub(".", segment) in {".", ".."} for segment in path.split("/")
    )


def _resource_covers_server(resource: str, server_url: str) -> bool:
    if resource == server_url:
        return True
    if "?" in resource or "#" in resource or urlparse(resource).username is not None:
        return False
    if _has_ambiguous_url_parts(resource) or _has_ambiguous_url_parts(server_url):
        return False
    try:
        resource_url = httpx.URL(resource)
        server = httpx.URL(server_url)
    except (TypeError, ValueError):
        return False
    if (
        resource_url.scheme != server.scheme
        or resource_url.raw_host != server.raw_host
        or resource_url.port != server.port
    ):
        return False
    resource_path = resource_url.path
    server_path = server.path
    return server_path == resource_path or (
        resource_path == "/" or server_path.startswith(resource_path + "/")
    )


async def _fetch_resource_metadata(
    metadata_url: str, http_client: httpx.AsyncClient
) -> dict[str, object] | _UnavailableResourceMetadata:
    try:
        response = await http_client.get(
            metadata_url, timeout=10.0, follow_redirects=False
        )
    except httpx.HTTPError as exc:
        return _UnavailableResourceMetadata(
            MCPOAuthError(
                f"MCP OAuth: could not reach protected-resource metadata: {exc}"
            ),
            exc,
        )
    if response.status_code >= 300:
        return _UnavailableResourceMetadata(
            MCPOAuthError(
                "MCP OAuth: protected-resource metadata returned HTTP "
                f"{response.status_code}"
            )
        )
    try:
        data = response.json()
    except ValueError as exc:
        return _UnavailableResourceMetadata(
            MCPOAuthError("MCP OAuth: protected-resource metadata was not JSON"),
            exc,
        )
    if type(data) is not dict:
        return _UnavailableResourceMetadata(
            MCPOAuthError("MCP OAuth: protected-resource metadata was not an object")
        )
    resource = data.get("resource")
    if type(resource) is not str or not resource:
        return _UnavailableResourceMetadata(
            MCPOAuthError("MCP OAuth: protected-resource metadata missing resource")
        )
    return data


def _parse_resource_metadata(
    data: dict[str, object], server_url: str
) -> ProtectedResourceMetadata:
    resource = data["resource"]
    assert isinstance(resource, str)
    _validate_oauth_url(resource, "resource")
    if not _resource_covers_server(resource, server_url):
        safe_resource = _terminal_safe_server_text(resource)
        raise MCPOAuthError(
            "MCP OAuth: protected-resource metadata resource does not match "
            f"the MCP server URL ({safe_resource!r} != {server_url!r})"
        )
    servers = data.get("authorization_servers")
    server: str | None = None
    if type(servers) is list and servers:
        first = servers[0]
        if type(first) is str:
            _validate_oauth_url(first, "authorization server")
            server = first
    return ProtectedResourceMetadata(resource, server)


async def discover_protected_resource(
    server_url: str,
    *,
    http_client: httpx.AsyncClient,
    resource_metadata_url: str | None = None,
) -> ProtectedResourceMetadata:
    """Probe the MCP server for RFC 9728 protected-resource metadata."""

    parsed = urlparse(server_url)
    root_url = urljoin(
        f"{parsed.scheme}://{parsed.netloc}",
        "/.well-known/oauth-protected-resource",
    )
    path = parsed.path.lstrip("/")
    path_url = f"{root_url}/{path}" if path else root_url
    metadata_urls = (
        (resource_metadata_url,)
        if resource_metadata_url is not None
        else dict.fromkeys((path_url, root_url))
    )
    for metadata_url in metadata_urls:
        result = await _fetch_resource_metadata(metadata_url, http_client)
        if isinstance(result, _UnavailableResourceMetadata):
            if resource_metadata_url is not None:
                if result.cause is not None:
                    raise result.error from result.cause
                raise result.error
            logger.debug("MCP OAuth: protected-resource probe failed: %s", result.error)
            continue
        return _parse_resource_metadata(result, server_url)
    return ProtectedResourceMetadata(server_url, None)


async def discover_auth_server(
    authorization_server_url: str,
    *,
    http_client: httpx.AsyncClient,
) -> AuthServerMetadata:
    """Fetch RFC 8414 authorization-server metadata."""

    _validate_oauth_url(authorization_server_url, "authorization server URL")
    parsed = urlparse(authorization_server_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    metadata_url = f"{base}/.well-known/oauth-authorization-server{parsed.path}"
    try:
        response = await http_client.get(metadata_url, timeout=10.0)
    except httpx.HTTPError as exc:
        raise MCPOAuthError(
            f"MCP OAuth: could not reach authorization-server metadata: {exc}"
        ) from exc
    if response.status_code >= 400:
        raise MCPOAuthError(
            f"MCP OAuth: authorization-server metadata returned HTTP "
            f"{response.status_code}"
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise MCPOAuthError(
            "MCP OAuth: authorization-server metadata was not JSON"
        ) from exc
    if type(data) is not dict:
        raise MCPOAuthError(
            "MCP OAuth: authorization-server metadata was not an object"
        )
    issuer = data.get("issuer")
    auth_endpoint = data.get("authorization_endpoint")
    token_endpoint = data.get("token_endpoint")
    if (
        type(issuer) is not str
        or type(auth_endpoint) is not str
        or type(token_endpoint) is not str
    ):
        raise MCPOAuthError(
            "MCP OAuth: metadata missing issuer, authorization_endpoint, "
            "or token_endpoint"
        )
    _validate_oauth_url(issuer, "issuer")
    if issuer != authorization_server_url:
        safe_issuer = _terminal_safe_server_text(issuer)
        raise MCPOAuthError(
            "MCP OAuth: authorization-server metadata issuer does not match "
            f"the authorization server URL ({safe_issuer!r} != {authorization_server_url!r})"
        )
    _validate_oauth_url(auth_endpoint, "authorization_endpoint")
    _validate_oauth_url(token_endpoint, "token_endpoint")
    methods = data.get("code_challenge_methods_supported")
    if type(methods) is list and "S256" not in methods:
        raise MCPOAuthError(
            "MCP OAuth: authorization server does not advertise PKCE S256"
        )
    registration = data.get("registration_endpoint")
    if registration is not None:
        if type(registration) is not str:
            raise MCPOAuthError("MCP OAuth: registration_endpoint must be a URL")
        _validate_oauth_url(registration, "registration_endpoint")
    scopes = data.get("scopes_supported") or ()
    scope_tuple: tuple[str, ...] = ()
    if type(scopes) is list:
        scope_tuple = tuple(item for item in scopes if type(item) is str)
    return AuthServerMetadata(
        issuer=issuer,
        authorization_endpoint=auth_endpoint,
        token_endpoint=token_endpoint,
        registration_endpoint=registration if type(registration) is str else None,
        scopes_supported=scope_tuple,
    )


async def register_client(
    metadata: AuthServerMetadata,
    redirect_uri: str,
    *,
    http_client: httpx.AsyncClient,
    client_name: str = DEFAULT_CLIENT_NAME,
) -> tuple[str, str | None]:
    """Register a public client dynamically (RFC 7591) at the auth server."""

    if metadata.registration_endpoint is None:
        raise MCPOAuthError(
            "MCP OAuth: authorization server has no registration_endpoint "
            "and no client is preregistered"
        )
    payload = {
        "client_name": client_name,
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }
    try:
        response = await http_client.post(
            metadata.registration_endpoint, json=payload, timeout=10.0
        )
    except httpx.HTTPError as exc:
        raise MCPOAuthError(
            f"MCP OAuth: dynamic client registration failed: {exc}"
        ) from exc
    if response.status_code >= 400:
        raise MCPOAuthError(
            f"MCP OAuth: dynamic client registration returned HTTP "
            f"{response.status_code}"
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise MCPOAuthError("MCP OAuth: registration response was not JSON") from exc
    client_id = data.get("client_id")
    if type(client_id) is not str or not client_id:
        raise MCPOAuthError("MCP OAuth: registration response missing client_id")
    secret = data.get("client_secret")
    return client_id, secret if type(secret) is str else None


def generate_pkce() -> tuple[str, str]:
    """Return (verifier, challenge) for PKCE S256."""

    verifier = _b64url(secrets.token_bytes(32))
    challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def build_authorization_url(
    metadata: AuthServerMetadata,
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    resource: str,
    scope: str | None = None,
    authorization_params: dict[str, str] | None = None,
) -> str:
    """Build the authorization request URL with PKCE + resource params."""

    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "resource": resource,
    }
    if scope:
        params["scope"] = scope
    if authorization_params:
        reserved = sorted(
            key
            for key in authorization_params
            if key.casefold() in RESERVED_AUTHORIZATION_PARAMS
        )
        if reserved:
            names = ", ".join(reserved)
            raise MCPOAuthError(
                f"MCP OAuth: authorization parameters cannot override reserved parameters: {names}"
            )
        params.update(authorization_params)
    separator = "&" if "?" in metadata.authorization_endpoint else "?"
    return f"{metadata.authorization_endpoint}{separator}{urlencode(params)}"


@dataclass(slots=True)
class _RedirectPayload:
    offer: CallbackOffer | None = field(default=None, repr=False)
    launch: tuple[str, str, float] | None = field(default=None, repr=False)
    writers: set[asyncio.StreamWriter] = field(default_factory=set, repr=False)


async def _close_redirect_listener(
    server: asyncio.base_events.Server, payload: _RedirectPayload
) -> None:
    # wait_closed() waits for open connections, so close idle ones first.
    payload.launch = None
    server.close()
    for writer in tuple(payload.writers):
        writer.close()
    try:
        await server.wait_closed()
    except (OSError, RuntimeError):
        pass


async def start_redirect_listener(
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    path: str = DEFAULT_REDIRECT_PATH,
) -> tuple[asyncio.base_events.Server, str, _RedirectPayload]:
    """Bind a localhost TCP listener that offers each callback GET to ``payload.offer``.

    Returns the server handle, the fully qualified redirect URI, and the
    payload. Until an offer is installed, the callback path answers 503.
    """

    payload = _RedirectPayload()
    redirect_uri = ""

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        payload.writers.add(writer)
        try:
            await asyncio.wait_for(serve(reader, writer), _REDIRECT_REQUEST_TIMEOUT_SECONDS)
        except TimeoutError:
            writer.close()
        finally:
            payload.writers.discard(writer)

    async def serve(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request_line = await reader.readline()
        except (ConnectionError, asyncio.IncompleteReadError):
            request_line = b""
        if not request_line:
            writer.close()
            return
        try:
            method, target, _version = request_line.decode("latin-1").split(" ", 2)
        except ValueError:
            _write_response(writer, 400, "bad request")
            await _drain_and_close(writer)
            return
        while True:
            try:
                header = await reader.readline()
            except (ConnectionError, asyncio.IncompleteReadError):
                header = b""
            if header in {b"", b"\r\n", b"\n"}:
                break
        if method.upper() != "GET":
            _write_response(writer, 405, "method not allowed")
            await _drain_and_close(writer)
            return
        if not target.startswith("/"):
            # An absolute-form target names another origin; never offer it.
            _write_response(writer, 400, "bad request")
            await _drain_and_close(writer)
            return
        if payload.launch is not None:
            launch_path, location, deadline = payload.launch
            if target == launch_path and asyncio.get_running_loop().time() < deadline:
                payload.launch = None
                _write_response(writer, 302, "", location=location)
                await _drain_and_close(writer)
                return
        parsed = urlparse(target)
        if parsed.path != path:
            _write_response(writer, 404, "not found")
            await _drain_and_close(writer)
            return
        if payload.offer is None:
            _write_response(writer, 503, "paste the callback URL into zeta")
            await _drain_and_close(writer)
            return
        outcome = payload.offer(urljoin(redirect_uri, target))
        if outcome is CallbackOutcome.ACCEPTED:
            _write_response(writer, 200, "Authorization received. You can close this tab and return to zeta.")
        elif outcome is CallbackOutcome.DECLINED:
            [error] = parse_qs(parsed.query, keep_blank_values=True)["error"]
            _write_response(writer, 200, f"Authorization failed: {_terminal_safe_server_text(error)}")
        elif outcome in (CallbackOutcome.STATE_MISMATCH, CallbackOutcome.MALFORMED):
            _write_response(writer, 400, "authorization callback rejected")
        else:
            _write_response(writer, 409, "authorization callback is no longer accepted")
        await _drain_and_close(writer)

    server = await asyncio.start_server(handle, host=host, port=port)
    sockets = server.sockets or ()
    if not sockets:
        server.close()
        raise MCPOAuthError("MCP OAuth: could not bind localhost listener")
    bound_port = sockets[0].getsockname()[1]
    redirect_uri = f"http://{host}:{bound_port}{path}"
    return server, redirect_uri, payload


def _validate_callback_url(
    callback_url: str,
    *,
    redirect_uri: str,
    expected_state: str,
) -> str:
    try:
        callback = urlparse(callback_url)
        redirect = urlparse(redirect_uri)
        callback_origin = (
            callback.scheme.lower(),
            callback.hostname,
            callback.port,
            callback.path,
        )
        redirect_origin = (
            redirect.scheme.lower(),
            redirect.hostname,
            redirect.port,
            redirect.path,
        )
    except ValueError as exc:
        raise MCPOAuthError("MCP OAuth: authorization callback URL is invalid") from exc
    if (
        callback_origin != redirect_origin
        or callback.username is not None
        or callback.password is not None
        or callback.fragment
    ):
        raise MCPOAuthError(
            "MCP OAuth: authorization callback URL does not match the redirect URI"
        )
    params = parse_qs(callback.query, keep_blank_values=True)
    state = _single_callback_param(params, "state")
    assert state is not None
    # Compare bytes: str compare_digest raises TypeError on non-ASCII input.
    if not hmac.compare_digest(state.encode("utf-8", "surrogatepass"), expected_state.encode("ascii")):
        raise MCPOAuthStateError(
            "MCP OAuth: authorization redirect state did not match"
        )
    error = _single_callback_param(params, "error", required=False)
    if error is not None:
        description = _single_callback_param(
            params, "error_description", required=False
        )
        safe_error = _terminal_safe_server_text(error)
        safe_description = (
            _terminal_safe_server_text(description) if description else ""
        )
        detail = f": {safe_description}" if safe_description else ""
        raise MCPOAuthDeniedError(f"MCP OAuth: authorization denied: {safe_error}{detail}")
    code = _single_callback_param(params, "code")
    assert code is not None
    return code


def _single_callback_param(
    params: dict[str, list[str]], key: str, *, required: bool = True
) -> str | None:
    values = params.get(key, [])
    if not values and not required:
        return None
    if len(values) != 1 or not values[0]:
        requirement = "exactly one" if values else "one"
        raise MCPOAuthError(
            f"MCP OAuth: authorization callback requires {requirement} {key} parameter"
        )
    return values[0]


def _write_response(
    writer: asyncio.StreamWriter,
    status: int,
    body: str,
    *,
    location: str | None = None,
) -> None:
    payload = body.encode("utf-8")
    try:
        reason = http.HTTPStatus(status).phrase
    except ValueError:
        reason = "Unknown"
    status_line = f"HTTP/1.1 {status} {reason}\r\n"
    headers = (
        f"Content-Type: text/plain; charset=utf-8\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n"
    )
    if location is not None:
        headers += f"Location: {location}\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\n"
    writer.write((status_line + headers + "\r\n").encode("ascii") + payload)


async def _drain_and_close(writer: asyncio.StreamWriter) -> None:
    try:
        await writer.drain()
    except (ConnectionError, RuntimeError):
        pass
    writer.close()
    try:
        await writer.wait_closed()
    except (ConnectionError, RuntimeError):
        pass


async def exchange_code_for_token(
    metadata: AuthServerMetadata,
    *,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    client_id: str,
    client_secret: str | None,
    resource: str,
    http_client: httpx.AsyncClient,
) -> dict[str, object]:
    """Exchange the authorization code for a token response."""

    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "code_verifier": code_verifier,
        "resource": resource,
    }
    if client_secret is not None:
        data["client_secret"] = client_secret
    return await _post_token_request(metadata.token_endpoint, data, http_client)


async def refresh_access_token(
    *,
    token_endpoint: str,
    refresh_token: str,
    client_id: str,
    client_secret: str | None,
    resource: str,
    http_client: httpx.AsyncClient,
) -> dict[str, object]:
    """Exchange a refresh token for a fresh access token."""

    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
        "resource": resource,
    }
    if client_secret is not None:
        data["client_secret"] = client_secret
    return await _post_token_request(token_endpoint, data, http_client)


async def _post_token_request(
    endpoint: str,
    data: dict[str, str],
    http_client: httpx.AsyncClient,
) -> dict[str, object]:
    try:
        response = await http_client.post(
            endpoint,
            data=data,
            headers={
                "accept": "application/json",
                "content-type": "application/x-www-form-urlencoded",
            },
            timeout=10.0,
        )
    except httpx.HTTPError as exc:
        raise MCPOAuthError(f"MCP OAuth: token request failed: {exc}") from exc
    if response.status_code >= 400:
        try:
            body: object = response.json()
        except ValueError:
            body = None
        raise MCPOAuthTokenEndpointError(
            f"MCP OAuth: token endpoint returned HTTP {response.status_code}",
            response.status_code,
            body,
        )
    try:
        value = response.json()
    except ValueError as exc:
        raise MCPOAuthError("MCP OAuth: token response was not JSON") from exc
    if type(value) is not dict:
        raise MCPOAuthError("MCP OAuth: token response was not an object")
    return value


def token_from_response(
    response: dict[str, object],
    *,
    fallback_refresh_token: str | None,
    metadata: AuthServerMetadata,
    client_id: str,
    client_secret: str | None,
    redirect_uri: str,
    resource: str,
    now: float | None = None,
) -> MCPOAuthToken:
    """Fold a token endpoint response into the persistable token bundle."""

    access = response.get("access_token")
    if type(access) is not str or not access:
        raise MCPOAuthError("MCP OAuth: token response missing access_token")
    token_type = response.get("token_type") or "Bearer"
    if type(token_type) is not str:
        raise MCPOAuthError("MCP OAuth: token_type must be a string")
    refresh = response.get("refresh_token")
    refresh_value: str | None
    if type(refresh) is str and refresh:
        refresh_value = refresh
    else:
        refresh_value = fallback_refresh_token
    expires_in = response.get("expires_in")
    expires_at: float | None = None
    if type(expires_in) in {int, float}:
        expires_at = (now if now is not None else time.time()) + float(expires_in)  # type: ignore[arg-type]
    scope_value = response.get("scope")
    return MCPOAuthToken(
        access_token=access,
        refresh_token=refresh_value,
        expires_at=expires_at,
        token_type=token_type,
        scope=scope_value if type(scope_value) is str else None,
        authorization_server=metadata.issuer,
        token_endpoint=metadata.token_endpoint,
        authorization_endpoint=metadata.authorization_endpoint,
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
        resource=resource,
    )


async def authorize(
    *,
    server_name: str,
    server_url: str,
    client_id: str | None = None,
    client_secret: str | None = None,
    callback_port: int = 0,
    scopes: tuple[str, ...] | None = None,
    resource_metadata_url: str | None = None,
    authorization_server_url: str | None = None,
    authorization_params: dict[str, str] | None = None,
    no_browser: bool = False,
    http_client: httpx.AsyncClient | None = None,
    browser_opener: BrowserOpener | None = None,
    launch_ready: Callable[[str], None] | None = None,
    submit_ready: Callable[[CallbackOffer], None] | None = None,
    on_accept: Callable[[], None] | None = None,
    remote: bool = False,
    listen_timeout: float = OAUTH_LISTEN_TIMEOUT_SECONDS,
) -> MCPOAuthToken:
    """Drive the browser flow and return the resulting token candidate.

    If supplied, launch_ready receives a one-use loopback URL, or with
    ``remote`` the provider authorization URL itself. submit_ready receives
    the validating callback offer before launch_ready runs; on_accept runs
    once when the first valid callback (code or provider error) is taken.
    """

    owns_client = http_client is None
    if http_client is None:
        http_client = httpx.AsyncClient(timeout=10.0)
    listener: asyncio.base_events.Server | None = None
    payload: _RedirectPayload | None = None
    slot: asyncio.Future[str] | None = None
    try:
        if launch_ready is not None:
            _validate_oauth_url(server_url, "server URL")
        resource_meta = await discover_protected_resource(
            server_url,
            http_client=http_client,
            resource_metadata_url=resource_metadata_url,
        )
        auth_server = authorization_server_url or resource_meta.authorization_server or server_url
        metadata = await discover_auth_server(auth_server, http_client=http_client)
        listener, redirect_uri, payload = await start_redirect_listener(
            **({"port": callback_port} if callback_port else {})
        )
        if client_id is None:
            client_id, client_secret = await register_client(
                metadata, redirect_uri, http_client=http_client
            )
        verifier, challenge = generate_pkce()
        state = secrets.token_urlsafe(24)
        requested_scopes = metadata.scopes_supported if scopes is None else scopes
        scope = " ".join(requested_scopes) if requested_scopes else None
        url = build_authorization_url(
            metadata,
            client_id=client_id,
            redirect_uri=redirect_uri,
            state=state,
            code_challenge=challenge,
            resource=resource_meta.resource,
            scope=scope,
            authorization_params=authorization_params,
        )
        if no_browser and launch_ready is None:
            # The paste is the only consumer here; the listener answers 503.
            print(f"Open this URL to authorize {server_name}:\n{url}", file=sys.stderr)
            callback_url = await asyncio.to_thread(
                input, "Paste the full callback URL: "
            )
            await _close_redirect_listener(listener, payload)
            listener = None
            code = _validate_callback_url(
                callback_url.strip(),
                redirect_uri=redirect_uri,
                expected_state=state,
            )
        else:
            slot = asyncio.get_running_loop().create_future()
            expired = False

            def offer(callback_url: str) -> CallbackOutcome:
                # Synchronous: the first valid callback from either producer wins.
                if expired:
                    return CallbackOutcome.EXPIRED
                if slot.cancelled():
                    return CallbackOutcome.NOT_OPEN
                if slot.done():
                    return CallbackOutcome.ALREADY_SUBMITTED
                if len(callback_url) > MAX_CALLBACK_URL_LENGTH or not (
                    callback_url.isascii() and callback_url.isprintable()
                ):
                    return CallbackOutcome.MALFORMED
                try:
                    code = _validate_callback_url(
                        callback_url.strip(), redirect_uri=redirect_uri, expected_state=state,
                    )
                except MCPOAuthStateError:
                    return CallbackOutcome.STATE_MISMATCH
                except MCPOAuthDeniedError as exc:
                    slot.set_exception(exc)
                    if on_accept is not None:
                        on_accept()
                    return CallbackOutcome.DECLINED
                except MCPOAuthError:
                    return CallbackOutcome.MALFORMED
                slot.set_result(code)
                if on_accept is not None:
                    on_accept()
                return CallbackOutcome.ACCEPTED

            payload.offer = offer
            if submit_ready is not None:
                submit_ready(offer)
            if launch_ready is not None and remote:
                launch_ready(url)
            elif launch_ready is not None:
                launch_path = f"/launch/{secrets.token_urlsafe(24)}"
                deadline = asyncio.get_running_loop().time() + listen_timeout
                payload.launch = (launch_path, str(httpx.URL(url)), deadline)
                launch_ready(urljoin(redirect_uri, launch_path))
            else:
                opener = browser_opener or _default_browser_opener
                try:
                    await asyncio.to_thread(opener, url)
                except Exception as exc:  # noqa: BLE001 - defensive: report but keep waiting
                    logger.warning(
                        "MCP OAuth: browser opener failed for %s: %s", server_name, exc
                    )
            try:
                # asyncio.wait, not wait_for: the slot stays uncancelled, so offers
                # in the close window below see EXPIRED, not ALREADY_SUBMITTED.
                done, _ = await asyncio.wait({slot}, timeout=listen_timeout)
                if not done:
                    expired = True
                    raise MCPOAuthTimeoutError(
                        f"MCP OAuth: no redirect received after {listen_timeout:.0f}s"
                    )
            finally:
                await _close_redirect_listener(listener, payload)
                listener = None
            code = slot.result()
        response = await exchange_code_for_token(
            metadata,
            code=code,
            redirect_uri=redirect_uri,
            code_verifier=verifier,
            client_id=client_id,
            client_secret=client_secret,
            resource=resource_meta.resource,
            http_client=http_client,
        )
        token = token_from_response(
            response,
            fallback_refresh_token=None,
            metadata=metadata,
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            resource=resource_meta.resource,
        )
        return token
    finally:
        if slot is not None:
            if slot.done() and not slot.cancelled():
                slot.exception()  # Mark a decline retrieved on every exit path.
            slot.cancel()  # Later offers get NOT_OPEN.
        if listener is not None and payload is not None:
            await _close_redirect_listener(listener, payload)
        if owns_client:
            await http_client.aclose()


def _default_browser_opener(url: str) -> None:
    if not webbrowser.open(url, new=1, autoraise=True):
        logger.info("MCP OAuth: open this URL to authorize: %s", url)


__all__ = [
    "OAUTH_LISTEN_TIMEOUT_SECONDS",
    "AuthServerMetadata",
    "BrowserOpener",
    "CallbackOffer",
    "CallbackOutcome",
    "MCPOAuthDeniedError",
    "MCPOAuthError",
    "MCPOAuthStateError",
    "MCPOAuthTimeoutError",
    "MCPOAuthTokenEndpointError",
    "ProtectedResourceMetadata",
    "authorize",
    "build_authorization_url",
    "discover_auth_server",
    "discover_protected_resource",
    "exchange_code_for_token",
    "generate_pkce",
    "refresh_access_token",
    "register_client",
    "start_redirect_listener",
    "token_from_response",
]
