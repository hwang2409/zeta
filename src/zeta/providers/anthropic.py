"""Anthropic Messages backend and Claude subscription OAuth support."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx

from ..accounts.store import AccountCredentials
from ..core.http_privacy import UpstreamResponse, response_from_error
from ..oauth import OAuthTokens, _display_metadata
from .anthropic_payload import (
    _validate_thinking_parameters,
    build_messages_payload as _build_messages_payload,
)
from ..protocol.harness_data import is_harness_notification, marked
from ..oauth import (
    OAuthRefreshFailure,
    ProviderLoginRequiredError,
    classify_oauth_refresh_failure,
    raise_if_unreadable,
)
from ..telemetry.final_body import observe_final_body
from .anthropic_errors import (
    AnthropicAuthError,
    AnthropicBackendError,
    AnthropicHTTPError,
    AnthropicStreamError,
    http_error as _http_error,
    error_body_type,
    public_error_type,
)
from .completion import (
    MAX_STALL_RETRIES,
    TRANSPORT_IDLE_SECONDS,
    CompletionControl,
    CompletionRun,
    complete as own_completion,
    is_completion_sentinel,
)
from .stream_attempt import (
    AuthIteratorProviderAttempt,
    ProviderAttempt,
    report_attempt_usage,
    report_provider_record,
)
from .must_complete_close import task_is_cancelling
from .stream_diagnostics import Cause, StreamDiagnostics
from .stream_errors import decode_stream_error
from ..telemetry.attempt_output import AttemptOutput
from .transport import (
    HTTPClientLease,
    SSEEventAccumulator,
    StreamProgressDiagnostics,
    build_response_error,
    cleanup_transport,
    close_transport_resources,
    is_control_exception,
    request_error,
    sse_lines,
)
from ..protocol.usage import normalize_usage
from ..protocol.types import (
    CompletionBackend,
    ContentBlock,
    Message,
    MessageRole,
    RedactedThinkingContent,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolSchema,
    ToolUseContent,
)


CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
AUTHORIZE_URL = "https://claude.ai/oauth/authorize"
TOKEN_URL = "https://platform.claude.com/v1/oauth/token"
API_URL = "https://api.anthropic.com/v1/messages"
# Request bodies above this size go to the official endpoint gzip-compressed.
# Level 1 keeps ~92% of level 6's byte savings at under half its CPU on real bodies.
REQUEST_GZIP_MIN_BYTES = 16 * 1024
REQUEST_GZIP_LEVEL = 1
# Set once the endpoint rejects a gzip body; identity bodies for the rest of the process.
_request_gzip_rejected = False
DEFAULT_REDIRECT_URI = "http://localhost:53692/callback"
OAUTH_BETA = "oauth-2025-04-20"
CLAUDE_CODE_BETA = "claude-code-20250219"
INTERLEAVED_THINKING_BETA = "interleaved-thinking-2025-05-14"
DEFAULT_MAX_TOKENS = 16_384
DEFAULT_THINKING_BUDGET = 8_192

# Published max output tokens per Claude model, from the docs.anthropic.com
# model overview (read 2026-11-12). Keyed by canonical model ids and the
# documented dated aliases. An unknown model keeps the conservative
# DEFAULT_MAX_TOKENS / DEFAULT_THINKING_BUDGET.
MODEL_MAX_OUTPUT_TOKENS: dict[str, int] = {
    "claude-opus-4-5": 64_000,
    "claude-opus-4-6": 128_000,
    "claude-opus-4-7": 128_000,
    "claude-opus-4-8": 128_000,
    "claude-opus-5": 128_000,
    "claude-opus-5-5": 128_000,
    "claude-sonnet-4-5": 64_000,
    "claude-sonnet-4-6": 128_000,
    "claude-sonnet-5": 128_000,
    "claude-haiku-4-5": 64_000,
    "claude-fable-5": 128_000,
    # documented dated model ids
    "claude-sonnet-4-5-20250929": 64_000,
    "claude-haiku-4-5-20251001": 64_000,
}


def model_output_limits(model: str) -> tuple[int, int]:
    """Return (max_tokens, thinking_budget) for a Claude model.

    max_tokens is the model's published output limit. thinking_budget is half
    of it: that leaves the other half for the answer, and keeps the same ratio
    as the 16,384 / 8,192 fallback used for an unknown model.
    """
    limit = MODEL_MAX_OUTPUT_TOKENS.get(model)
    if limit is None:
        return DEFAULT_MAX_TOKENS, DEFAULT_THINKING_BUDGET
    return limit, limit // 2
OAUTH_SCOPES = (
    "org:create_api_key user:profile user:inference user:sessions:claude_code "
    "user:mcp_servers user:file_upload"
)
BILLING_HEADER_SALT = "59cf53e54c78"
CLAUDE_CODE_VERSION = "2.1.280"  # Explicit compatibility snapshot, not current CLI.
CLAUDE_CODE_CCH = "00000"  # First-party cch in the 2.1.280 snapshot.


def _first_user_text(messages: Sequence[Message]) -> str:
    """Return text from the first original user turn, including an empty turn.

    Eviction can drop every typed turn. Then use the first harness
    notification as sent on the wire, so a wake turn keeps the billing block.
    """
    typed = [
        m for m in messages if m.role is MessageRole.USER and not m.metadata.get("zeta_event")
    ]
    if typed:
        return next((b.text for b in typed[0].content if isinstance(b, TextContent)), "")
    for message in messages:
        if message.role is MessageRole.SYSTEM and is_harness_notification(message):
            text = next((b.text for b in message.content if isinstance(b, TextContent)), "")
            if text:
                return marked(text)
    return ""


def _javascript_char_at(value: str, index: int) -> str:
    encoded = value.encode("utf-16-le", errors="surrogatepass")
    offset = index * 2
    if offset + 2 > len(encoded):
        return "0"
    return encoded[offset : offset + 2].decode("utf-16-le", errors="surrogatepass")


def build_billing_header_value(message_text: str) -> str | None:
    if not message_text:
        return None
    sampled = "".join(_javascript_char_at(message_text, index) for index in (4, 7, 20))
    # Node's Buffer.from(value, "utf8") emits U+FFFD for each lone UTF-16
    # surrogate; Python's errors="replace" emits '?', so normalize explicitly.
    sampled = sampled.encode("utf-16-le", errors="surrogatepass").decode(
        "utf-16-le", errors="replace"
    )
    suffix = hashlib.sha256(
        f"{BILLING_HEADER_SALT}{sampled}{CLAUDE_CODE_VERSION}".encode()
    ).hexdigest()[:3]
    return (
        "x-anthropic-billing-header: "
        f"cc_version={CLAUDE_CODE_VERSION}.{suffix}; "
        f"cc_entrypoint=sdk-cli; cch={CLAUDE_CODE_CCH};"
    )


def _oauth_compat_enabled(
    credential: AnthropicCredential, *, setting_enabled: bool
) -> bool:
    if isinstance(credential, AnthropicApiKeyCredential):
        return False
    # env 1/0 overrides the setting; any other value (incl. unset) falls back.
    env = os.environ.get("ZETA_ANTHROPIC_OAUTH_COMPAT")
    return env == "1" or (env != "0" and setting_enabled)


def _first_string(value: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        candidate = value.get(key)
        if type(candidate) is str and candidate:
            return candidate
    return None


def _credential_candidates() -> tuple[Path, ...]:
    claude_config_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    if not claude_config_dir and "ZETA_HOME" in os.environ:
        return ()
    claude_dir = (
        Path(claude_config_dir) if claude_config_dir else Path.home() / ".claude"
    )
    return (claude_dir / ".credentials.json", claude_dir / "credentials.json")


def _keychain_claude_tokens() -> OAuthTokens | None:
    if sys.platform != "darwin":
        return None
    try:
        result = subprocess.run(
            [
                "security",
                "find-generic-password",
                "-s",
                "Claude Code-credentials",
                "-w",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            env={"PATH": os.defpath},
            text=True,
            timeout=2,
        )
    except OSError as exc:
        raise_if_unreadable(exc, "macOS keychain")
        return None  # no `security` tool: no keychain to read
    except subprocess.SubprocessError:
        return None
    if result.returncode != 0 or not isinstance(result.stdout, str) or not result.stdout.strip():
        return None
    try:
        return _extract_claude_tokens(json.loads(result.stdout))
    except (AnthropicAuthError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _extract_claude_tokens(value: Any) -> OAuthTokens:
    if not isinstance(value, Mapping):
        raise ValueError("Claude credentials are not an object")
    nested = value.get("claudeAiOauth")
    if isinstance(nested, Mapping):
        return OAuthTokens.from_mapping(nested, error_type=AnthropicAuthError)
    nested = value.get("oauth")
    if isinstance(nested, Mapping):
        return OAuthTokens.from_mapping(nested, error_type=AnthropicAuthError)
    return OAuthTokens.from_mapping(value, error_type=AnthropicAuthError)


class AnthropicCredential(Protocol):
    """What AnthropicBackend needs from a Claude credential source.

    Subscription OAuth and opt-in API-key auth
    (AnthropicApiKeyCredential) both implement this so the request path stays
    ignorant of which one it was handed.
    """

    async def access_token(self, client: httpx.AsyncClient) -> str: ...

    async def refresh_token(self, client: httpx.AsyncClient) -> str: ...

    def auth_headers(self, token: str) -> dict[str, str]: ...

    def beta_header(self) -> str: ...


class AnthropicLoginRequiredError(AnthropicAuthError, ProviderLoginRequiredError):
    """Raised when no Claude OAuth login is available."""


class AnthropicCredentialDriver:
    """Read Claude bootstrap credentials and implement provider OAuth behavior."""

    auth_error_type = AnthropicAuthError
    http_error_type = AnthropicHTTPError
    provider_label = "Claude"

    def login_required_error(self, message: str) -> AnthropicAuthError:
        return AnthropicLoginRequiredError(message)

    def __init__(self, *, token_url: str = TOKEN_URL) -> None:
        self.token_url = token_url

    def bootstrap(self) -> OAuthTokens | None:
        for candidate in _credential_candidates():
            if not candidate.exists():
                continue
            try:
                with candidate.open() as handle:
                    return _extract_claude_tokens(json.load(handle))
            except self.auth_error_type:
                raise
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise_if_unreadable(exc, "Claude credentials file")
                raise self.auth_error_type(
                    f"{self.provider_label} credentials could not be read"
                ) from exc
        if "ZETA_HOME" not in os.environ and not os.environ.get("CLAUDE_CONFIG_DIR"):
            return _keychain_claude_tokens()
        return None

    async def refresh(self, refresh_token: str, client: httpx.AsyncClient) -> OAuthTokens:
        try:
            response = await client.post(
                self.token_url,
                json={
                    "grant_type": "refresh_token",
                    "client_id": CLIENT_ID,
                    "refresh_token": refresh_token,
                },
                headers={"accept": "application/json"},
            )
        except httpx.HTTPError as exc:
            outcome = classify_oauth_refresh_failure(exception=exc)
            raise self.http_error_type(
                f"{self.provider_label} OAuth token refresh failed",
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
                f"{self.provider_label} OAuth token refresh failed with HTTP "
                f"{response.status_code}"
            )
            error = (
                AnthropicLoginRequiredError(message, status_code=response.status_code)
                if outcome is OAuthRefreshFailure.LOGIN_REQUIRED else
                self.http_error_type(message, status_code=response.status_code,
                                     retryable=outcome is OAuthRefreshFailure.TRANSIENT)
            )
            error.upstream_response = UpstreamResponse(response.status_code, error_body_type(response_body))
            raise error
        try:
            return _tokens_from_response(response.json(), refresh_token)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            error = self.auth_error_type(f"{self.provider_label} OAuth token response is invalid")
            error.upstream_response = UpstreamResponse(response.status_code)
            raise error from exc

    def auth_headers(self, token: str) -> dict[str, str]:
        return {"authorization": f"Bearer {token}"}

    def beta_header(self) -> str:
        return f"{CLAUDE_CODE_BETA},{OAUTH_BETA},{INTERLEAVED_THINKING_BETA}"


@dataclass(slots=True)
class AnthropicApiKeyCredential:
    """Static `ANTHROPIC_API_KEY` credential, opt-in only (see docs/design.md).

    Evaluation only: no refresh is possible for a static key, so a
    401 must surface a clear "check your key" error instead of attempting the
    OAuth refresh-on-401 dance from ZETA-11.
    """

    api_key: str = field(repr=False)

    async def access_token(self, client: httpx.AsyncClient) -> str:
        del client
        return self.api_key

    async def refresh_token(self, client: httpx.AsyncClient) -> str:
        del client
        raise AnthropicAuthError(
            "Anthropic API key was rejected (HTTP 401); check ANTHROPIC_API_KEY",
            status_code=401,
        )

    def auth_headers(self, token: str) -> dict[str, str]:
        return {"x-api-key": token}

    def beta_header(self) -> str:
        return f"{CLAUDE_CODE_BETA},{INTERLEAVED_THINKING_BETA}"


def build_authorization_url(
    state: str,
    code_challenge: str,
    redirect_uri: str = DEFAULT_REDIRECT_URI,
) -> str:
    """Build the Claude Pro/Max PKCE authorization URL."""

    if not state or not code_challenge or not redirect_uri:
        raise AnthropicAuthError("Claude OAuth PKCE parameters are incomplete")
    return f"{AUTHORIZE_URL}?{urlencode({'code': 'true', 'client_id': CLIENT_ID, 'response_type': 'code', 'scope': OAUTH_SCOPES, 'code_challenge': code_challenge, 'code_challenge_method': 'S256', 'state': state, 'redirect_uri': redirect_uri})}"


async def exchange_authorization_code(
    client: httpx.AsyncClient,
    code: str,
    state: str,
    code_verifier: str,
    redirect_uri: str,
    *,
    token_url: str = TOKEN_URL,
) -> OAuthTokens:
    if not code or not state or not code_verifier or not redirect_uri:
        raise AnthropicAuthError("Claude OAuth code exchange parameters are incomplete")
    try:
        response = await client.post(
            token_url,
            json={
                "grant_type": "authorization_code",
                "client_id": CLIENT_ID,
                "code": code,
                "state": state,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            },
            headers={"accept": "application/json"},
        )
    except httpx.HTTPError as exc:
        raise AnthropicAuthError("Claude OAuth code exchange failed") from exc
    if response.status_code >= 400:
        raise AnthropicHTTPError(
            f"Claude OAuth code exchange failed with HTTP {response.status_code}"
        )
    try:
        return _tokens_from_response(response.json(), None)
    except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise AnthropicAuthError("Claude OAuth code response is invalid") from exc


def _tokens_from_response(value: Any, fallback_refresh: str | None) -> OAuthTokens:
    if not isinstance(value, Mapping):
        raise ValueError("token response is not an object")
    access_token = _first_string(value, "access_token", "accessToken", "access")
    refresh_token = _first_string(value, "refresh_token", "refreshToken", "refresh")
    expires_in = value.get("expires_in", value.get("expiresIn"))
    if not access_token or not (refresh_token or fallback_refresh):
        raise ValueError("token response is incomplete")
    if type(expires_in) not in {int, float}:
        raise ValueError("token response expiry is invalid")
    email, workspace = _display_metadata(value)
    return OAuthTokens(
        access_token,
        refresh_token or fallback_refresh or "",
        time.time() + float(expires_in) - 300,
        email,
        workspace,
    )


@dataclass(slots=True)
class _BlockState:
    kind: str
    text_parts: list[str] = field(default_factory=list)
    signature_parts: list[str] = field(default_factory=list)
    call_id: str = ""
    name: str = ""
    input_json_parts: list[str] = field(default_factory=list)
    initial_input: dict[str, Any] | None = None
    redacted_data: str = ""


def _default_diagnostics_path(token_store: AnthropicCredential) -> Path:
    """Reuse the OAuth store's home directory; a static key has no home of its own."""

    home = getattr(token_store, "path", None)
    base = home.parent if isinstance(home, Path) else Path.home() / ".zeta"
    return base / "logs" / "stream-diagnostics.jsonl"


class AnthropicBackend(CompletionBackend):
    """One-completion Anthropic Messages streaming backend."""

    provider = "claude"

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-4-6",
        max_tokens: int | None = None,
        thinking_budget: int | None = None,
        base_url: str = API_URL,
        token_store: AnthropicCredential | None = None,
        client: httpx.AsyncClient | None = None,
        diagnostics_path: str | Path | None = None,
        stall_seconds: float = TRANSPORT_IDLE_SECONDS,
        stall_retries: int = MAX_STALL_RETRIES,
        oauth_compat_setting: bool = False,
        registered_account_only: bool = False,
    ) -> None:
        default_max_tokens, default_thinking_budget = model_output_limits(model)
        if max_tokens is None:
            max_tokens = default_max_tokens
            if thinking_budget is None:
                thinking_budget = default_thinking_budget
        elif thinking_budget is None:
            thinking_budget = max_tokens // 2
        _validate_thinking_parameters(max_tokens, thinking_budget)
        self.model = model
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.base_url = base_url.rstrip("/")
        if token_store is None:
            from .factory import credential_store

            token_store = credential_store("claude")
            assert token_store is not None
        if registered_account_only and not isinstance(token_store, AccountCredentials):
            raise ValueError("registered account credentials required")
        self._registered_account_only = registered_account_only
        self.token_store = token_store
        self.client = client
        self._lease = HTTPClientLease(client, trust_env=not registered_account_only)
        self.diagnostics_path = None if registered_account_only else (
            Path(diagnostics_path)
            if diagnostics_path is not None
            else _default_diagnostics_path(self.token_store)
        )
        self.stall_seconds, self.stall_retries = stall_seconds, stall_retries
        self.oauth_compat_setting = oauth_compat_setting

    def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        return own_completion(
            self,
            messages,
            tool_schemas,
            control=control,
            transport_idle=self.stall_seconds,
            max_stall_retries=self.stall_retries,
        )

    def create_attempt(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        token: str | None = None,
    ) -> ProviderAttempt:
        store = self.token_store
        sent_access: str | None = None
        before_bearer_error: BaseException | None = None

        def remember_access(access: str) -> None:
            nonlocal sent_access
            sent_access = access

        async def refresh() -> str:
            if not isinstance(store, AccountCredentials):
                return await self._lease.refresh(store.refresh_token)
            if before_bearer_error is not None:
                raise before_bearer_error
            rejected_access = sent_access
            assert rejected_access is not None
            return await self._lease.refresh(lambda client: store.refresh_after_401(
                client, rejected_access, existing=self._registered_account_only,
            ))

        def map_error(error: BaseException) -> BaseException:
            nonlocal before_bearer_error
            if (
                isinstance(store, AccountCredentials)
                and sent_access is None
                and getattr(error, "status_code", None) == 401
            ):
                # A failure obtaining access is not a rejection by Messages.
                before_bearer_error = error
                return error
            if (
                token is not None
                and isinstance(error, AnthropicAuthError)
                and error.status_code == 401
            ):
                return AnthropicAuthError(
                    "Anthropic authentication failed after token refresh; run `zeta login`",
                    status_code=401,
                )
            return error

        return AuthIteratorProviderAttempt(
            self._complete_once(
                messages, tool_schemas, token=token, remember_access=remember_access,
            ),
            refresh,
            map_error,
        )

    @property
    def connection_setup_count(self) -> int:
        return self._lease.connection_setup_count

    def retire(self) -> None:
        self._lease.retire()

    async def aclose(self, *, report_failure=None):
        self._lease.start_close()
        return await close_transport_resources(
            self._lease.aclose(report_failure), report_failure=report_failure
        )

    async def _complete_once(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        token: str | None = None,
        probe: bool = False,
        remember_access: Callable[[str], None] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        async with self._lease.borrow("anthropic completion") as client:
            events = self._complete_once_with_client(
                client, messages, tool_schemas, token=token, probe=probe,
                remember_access=remember_access,
            )
            try:
                async for event in events:
                    yield event
            finally:
                await events.aclose()

    async def _complete_once_with_client(
        self,
        client: httpx.AsyncClient,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        token: str | None = None,
        probe: bool = False,
        remember_access: Callable[[str], None] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        stream_context = None
        response: httpx.Response | None = None
        completed = False
        observation: AttemptOutput | None = None
        status = None
        primary_exception: BaseException | None = None
        try:
            if token is None:
                store = self.token_store
                access = (
                    store.access_existing_token
                    if self._registered_account_only and isinstance(store, AccountCredentials)
                    else store.access_token
                )
                token = await access(client) if probe else await self._lease.turn_token(access)
            payload = {
                "model": self.model, "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 1, "stream": True,
            } if probe else build_request_payload(
                messages,
                tool_schemas,
                model=self.model,
                max_tokens=self.max_tokens,
                thinking_budget=self.thinking_budget,
                normalize_history=not self._registered_account_only,
            )
            oauth_compat = _oauth_compat_enabled(
                self.token_store, setting_enabled=self.oauth_compat_setting
            )
            if oauth_compat:
                billing_header = build_billing_header_value(_first_user_text(messages))
                if billing_header is not None:
                    payload["system"] = [
                        {"type": "text", "text": billing_header},
                        *payload.get("system", []),
                    ]
            headers = {
                "accept": "text/event-stream",
                "anthropic-beta": self.token_store.beta_header(),
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "user-agent": (
                    f"claude-cli/{CLAUDE_CODE_VERSION}"
                    if oauth_compat
                    else "zeta/0.1"
                ),
                **({"x-app": "cli"} if oauth_compat else {}),
                **self.token_store.auth_headers(token),
            }
            body = serialize_request_payload(payload)
            stream_started_at = time.monotonic()
            observation = observe_final_body(
                body,
                endpoint_class="probe" if probe else "messages",
                serializer_version="anthropic-messages-v1",
                adapter="anthropic-messages", provider=self.provider, model=self.model,
            )
            account = getattr(self.token_store, "account", None)
            authorization = headers.get("authorization", "")
            if remember_access is not None and authorization.startswith("Bearer "):
                remember_access(authorization.removeprefix("Bearer "))
            gzip_body = self._gzips_request(body)
            # Off the event loop: image-heavy bodies take ~20 ms per MB (zlib releases the GIL).
            compressed = (
                await asyncio.to_thread(gzip.compress, body, REQUEST_GZIP_LEVEL, mtime=0) if gzip_body else b""
            )
            while True:
                stream_context = client.stream(
                    "POST",
                    self.base_url,
                    headers={**headers, "content-encoding": "gzip"} if gzip_body else headers,
                    content=compressed if gzip_body else body,
                )
                response = await stream_context.__aenter__()
                status = response.status_code
                if not gzip_body or status not in (400, 415):
                    break
                error, rejects_gzip = await _gzip_rejection(response, account)
                if not rejects_gzip:
                    raise error
                _reject_request_gzip()
                # cleanup_transport closes only a live response; this one is closed here.
                response = None
                await stream_context.__aexit__(None, None, None)
                gzip_body = False
            try:
                if response.status_code >= 400:
                    raise await build_response_error(
                        response,
                        lambda status, body, headers: _http_error(
                            status, body, headers, account=account
                        ),
                    )
                async for event in _decode_response(
                    response,
                    diagnostics_path=self.diagnostics_path,
                    observation=observation,
                    model=self.model,
                    stream_started_at=stream_started_at,
                    messages_events=self._registered_account_only,
                ):
                    completed = is_completion_sentinel(event)
                    if self._registered_account_only and event.type is StreamEventType.MESSAGE_END:
                        event = replace(event, upstream_response=UpstreamResponse(status))
                    if observation is not None:
                        observation.event(event)
                    yield event
            except AnthropicBackendError as exc:
                primary_exception = exc
            except httpx.HTTPError as exc:
                primary_exception = request_error(exc, AnthropicHTTPError)
            except GeneratorExit as exc:
                # the owner closes a completed response: the success path.
                primary_exception = None if completed else exc
            except BaseException as exc:
                if task_is_cancelling() and not is_control_exception(exc):
                    primary_exception = asyncio.CancelledError()
                    primary_exception.__cause__ = exc
                else:
                    primary_exception = exc
        except httpx.HTTPError as exc:
            primary_exception = request_error(exc, AnthropicHTTPError)
        except BaseException as exc:
            primary_exception = exc
        finally:
            try:
                primary_exception = await cleanup_transport(
                    stream_context=stream_context,
                    response=response,
                    client=client,
                    owns_client=False,
                    primary_exception=primary_exception,
                    http_error_type=AnthropicHTTPError,
                    diagnostics_path=self.diagnostics_path,
                    provider="claude",
                )
            except BaseException as exc:
                primary_exception = exc
                raise
            finally:
                if observation is not None:
                    observation.finish_provider(primary_exception, completed=completed)
            if primary_exception is not None:
                if status is not None and isinstance(primary_exception, Exception):
                    facts = response_from_error(primary_exception)
                    if facts is None:
                        kind = getattr(primary_exception, "anthropic_error_type", None)
                        primary_exception.upstream_response = UpstreamResponse(status, kind)
                raise primary_exception

    def _gzips_request(self, body: bytes) -> bool:
        return (
            not _request_gzip_rejected
            and self.base_url == API_URL
            and len(body) > REQUEST_GZIP_MIN_BYTES
        )

    def _record_retry_exhausted(self, error: RuntimeError, retries: int) -> None:
        if self.diagnostics_path is None:
            return
        StreamDiagnostics.record_retry_exhausted(
            self.diagnostics_path,
            error,
            provider="claude",
            retries=retries,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MessagesEvent(StreamEvent):
    """Decoded wire facts for the standalone Messages proxy, not session events."""

    frame: dict[str, Any]


async def _decode_response(
    response: httpx.Response,
    *,
    diagnostics_path: Path | None = None,
    observation: AttemptOutput | None = None,
    model: str | None = None,
    stream_started_at: float | None = None,
    messages_events: bool = False,
) -> AsyncIterator[StreamEvent]:
    decoder = SSEEventAccumulator("Anthropic", AnthropicStreamError, observation)
    blocks: dict[int, _BlockState] = {}
    active_blocks: set[int] = set()
    stopped_blocks: set[int] = set()
    usage: dict[str, Any] = {}
    stop_reason: str | None = None
    has_stop_sequence = False
    finished = False
    progress = StreamProgressDiagnostics()
    message_state = "not-started"
    started_at = time.monotonic() if stream_started_at is None else stream_started_at
    last_event_at = started_at
    bytes_received = 0
    sse_events_received = 0
    diagnostics = (
        StreamDiagnostics(
            diagnostics_path,
            provider="claude",
            headers=getattr(response, "headers", {}),
            model=model,
            started_at=started_at,
        )
        if diagnostics_path is not None
        else None
    )

    def salvage(cause: Cause) -> StreamEvent:
        open_blocks = set(active_blocks)
        open_block_count = len(open_blocks)
        closed_block_count = len(stopped_blocks)
        active_blocks.clear()
        translated = _finish_message(
            blocks,
            truncated=True,
            open_blocks=open_blocks,
        )
        if diagnostics is not None:
            diagnostics.record(
                cause,
                bytes_received=bytes_received,
                sse_events_received=sse_events_received,
                last_event_at=last_event_at,
                max_progress_gap_s=progress.maximum_gap_s(),
                open_blocks=open_block_count,
                closed_blocks=closed_block_count,
                stop_reason=stop_reason,
            )
        return with_message_facts(translated)

    def with_message_facts(event: StreamEvent) -> StreamEvent:
        normalized_usage = normalize_usage(usage)
        report_attempt_usage(normalized_usage, terminal=not event.data.get("truncated"))
        data = {**event.data, "usage": normalized_usage, "stop_reason": stop_reason}
        if has_stop_sequence:
            data["has_stop_sequence"] = True
        return StreamEvent(event.type, message=event.message, data=data)

    def process_record(record: tuple[str, dict[str, Any]]) -> StreamEvent | None:
        nonlocal message_state, stop_reason, has_stop_sequence
        event, payload = record
        event_type = payload.get("type", event)
        truncation_counts = None
        incomplete_tool_name = None
        if event_type == "message_stop" and active_blocks:
            truncation_counts = (len(active_blocks), len(stopped_blocks))
            incomplete_tool_name = next(
                (
                    blocks[index].name
                    for index in sorted(active_blocks, reverse=True)
                    if blocks[index].kind == "tool_use"
                ),
                None,
            )
        if type(event_type) is str:
            message_state = _advance_message_state(message_state, event_type)
        translated = _translate_event(
            event, payload, blocks, active_blocks, stopped_blocks, usage,
            messages_events=messages_events,
        )
        if (
            translated is not None
            and translated.type is StreamEventType.MESSAGE_END
            and stop_reason == "max_tokens"
            and incomplete_tool_name is not None
        ):
            translated = StreamEvent(
                translated.type,
                message=translated.message,
                data={
                    **translated.data,
                    "incomplete_tool_name": incomplete_tool_name,
                },
            )
        if translated is None and payload.get("type") == "message_delta":
            delta = payload.get("delta")
            if not isinstance(delta, Mapping):
                raise AnthropicStreamError("Anthropic message delta is invalid")
            stop_reason = delta.get("stop_reason")
            has_stop_sequence |= delta.get("stop_sequence") is not None
        if (
            translated is not None
            and translated.type is StreamEventType.MESSAGE_END
            and translated.data.get("truncated")
        ):
            open_count, closed_count = truncation_counts or (
                len(active_blocks),
                len(stopped_blocks),
            )
            if diagnostics is not None:
                diagnostics.record(
                    "message_stop",
                    bytes_received=bytes_received,
                    sse_events_received=sse_events_received,
                    last_event_at=last_event_at,
                    max_progress_gap_s=progress.maximum_gap_s(),
                    open_blocks=open_count,
                    closed_blocks=closed_count,
                    stop_reason=stop_reason,
                )
        return translated

    def process_provider_error(
        record: tuple[str, dict[str, Any]],
    ) -> tuple[StreamEvent | None, AnthropicStreamError | None]:
        event, payload = record
        event_type = payload.get("type", event)
        if event_type != "error":
            return process_record(record), None
        try:
            return process_record(record), None
        except AnthropicStreamError as exc:
            if message_state == "not-started":
                raise
            if message_state == "stopped":
                return None, None
            return salvage(type(exc)), exc

    def translate(record: tuple[str, dict[str, Any]]) -> tuple[StreamEvent | None, AnthropicStreamError | None]:
        try:
            return process_provider_error(record)
        except AnthropicStreamError:
            if observation is not None:
                observation.observe("rejected", {"event": record[0], "payload": record[1]})
            raise

    try:
        async for line in sse_lines(response):
            bytes_received += len(line.encode()) + 1
            record = decoder.feed(line)
            if record is None:
                continue
            report_provider_record(record[1].get("type", record[0]))
            progress.observe(record)
            sse_events_received += 1
            last_event_at = time.monotonic()
            translated, provider_error = translate(record)
            if translated is None:
                continue
            if translated.type is StreamEventType.MESSAGE_END:
                translated = with_message_facts(translated)
                finished = True
            yield translated
            if provider_error is not None:
                raise provider_error
    except httpx.HTTPError as exc:
        if finished or message_state == "not-started":
            raise
        yield salvage(type(exc))
        raise AnthropicStreamError(
            "Anthropic stream disconnected before message completion"
        ) from exc

    record = decoder.finish(eof=True)
    if record is not None:
        report_provider_record(record[1].get("type", record[0]))
        progress.observe(record)
        sse_events_received += 1
        last_event_at = time.monotonic()
        translated, provider_error = translate(record)
        if translated is not None:
            if translated.type is StreamEventType.MESSAGE_END:
                translated = with_message_facts(translated)
                yield translated
                if provider_error is not None:
                    raise provider_error
                return
            yield translated
            if provider_error is not None:
                raise provider_error
    if not finished:
        if message_state == "not-started":
            raise AnthropicStreamError("Anthropic stream ended before message_start")
        yield salvage("clean-eof")
        raise AnthropicStreamError(
            "Anthropic stream ended before message completion", retryable=True
        )


def _translate_event(
    event: str,
    payload: Mapping[str, Any],
    blocks: dict[int, _BlockState],
    active_blocks: set[int],
    stopped_blocks: set[int],
    usage: dict[str, Any],
    *,
    messages_events: bool = False,
) -> StreamEvent | None:
    event_type = payload.get("type", event)
    if type(event_type) is not str:
        raise AnthropicStreamError("Anthropic SSE event type is invalid")
    if event_type == "error":
        detail = payload.get("error")
        if not isinstance(detail, Mapping):
            raise AnthropicStreamError("Anthropic stream error payload is invalid")
        error = decode_stream_error(detail, include_message=True)
        failure = AnthropicStreamError(
            error.message,
            code=error.code,
            status_code=error.status_code,
            retryable=error.retry_reason is not None,
            retry_reason=error.retry_reason,
        )
        failure.anthropic_error_type = public_error_type(detail)
        raise failure
    if event_type == "message_start":
        message = payload.get("message", {})
        if isinstance(message, Mapping):
            initial_usage = message.get("usage")
            if initial_usage is None:
                pass
            elif isinstance(initial_usage, Mapping):
                usage.update(initial_usage)
                report_attempt_usage(normalize_usage(usage))
            else:
                raise AnthropicStreamError("Anthropic message usage is invalid")
            if messages_events:
                return MessagesEvent(StreamEventType.MESSAGE_START, frame={"usage": normalize_usage(usage)})
            return StreamEvent(
                StreamEventType.MESSAGE_START,
                data={key: message[key] for key in ("id", "model", "role") if key in message},
            )
        raise AnthropicStreamError("Anthropic message_start is invalid")
    if event_type == "content_block_start":
        index = _index(payload)
        if index in blocks:
            raise AnthropicStreamError("Anthropic content block index is duplicated")
        block = payload.get("content_block")
        if not isinstance(block, Mapping):
            raise AnthropicStreamError("Anthropic content block is invalid")
        kind = block.get("type")
        if kind == "text":
            blocks[index] = _BlockState("text")
        elif kind == "thinking":
            blocks[index] = _BlockState("thinking")
        elif kind == "redacted_thinking":
            data = block.get("data")
            if type(data) is not str or not data:
                raise AnthropicStreamError("Anthropic redacted thinking is invalid")
            blocks[index] = _BlockState("redacted_thinking", redacted_data=data)
        elif kind == "tool_use":
            initial_input = block.get("input")
            if initial_input is not None and not isinstance(initial_input, Mapping):
                raise AnthropicStreamError("Anthropic tool input is invalid")
            call_id = block.get("id")
            name = block.get("name")
            if type(call_id) is not str or not call_id:
                raise AnthropicStreamError("Anthropic tool call id is invalid")
            if type(name) is not str or not name:
                raise AnthropicStreamError("Anthropic tool call name is invalid")
            blocks[index] = _BlockState(
                "tool_use",
                call_id=call_id,
                name=name,
                initial_input=(
                    dict(initial_input)
                    if isinstance(initial_input, Mapping)
                    else None
                ),
            )
        else:
            raise AnthropicStreamError("unsupported Anthropic content block type")
        active_blocks.add(index)
        if messages_events:
            block_state = blocks[index]
            public_block: dict[str, Any] = {"type": block_state.kind}
            if kind == "text":
                public_block["text"] = ""
            elif kind == "tool_use":
                public_block.update(id=block_state.call_id, name=block_state.name, input=block_state.initial_input or {})
            return MessagesEvent(StreamEventType.MESSAGE_UPDATE, frame={
                "type": "content_block_start", "index": index, "content_block": public_block,
            })
        if kind == "redacted_thinking":
            return StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=RedactedThinkingContent(data),
                data={"index": index},
            )
        return None
    if event_type == "content_block_delta":
        index = _index(payload)
        if index in stopped_blocks:
            raise AnthropicStreamError(
                f"Anthropic delta references stopped block index: {index}"
            )
        if index not in active_blocks:
            raise AnthropicStreamError(
                f"Anthropic delta references unknown block index: {index}"
            )
        block = blocks.get(index)
        if block is None:
            raise AnthropicStreamError(
                f"Anthropic delta references unknown block index: {index}"
            )
        delta = payload.get("delta")
        if not isinstance(delta, Mapping):
            raise AnthropicStreamError("Anthropic content delta is invalid")
        kind = delta.get("type")
        if kind == "text_delta":
            if block.kind != "text":
                raise AnthropicStreamError("Anthropic text delta has the wrong block type")
            text = _required_string(delta, "text")
            block.text_parts.append(text)
            if messages_events:
                return MessagesEvent(StreamEventType.MESSAGE_UPDATE, delta=text, frame={
                    "type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text},
                })
            return StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=text)
        if kind == "thinking_delta":
            if block.kind != "thinking":
                raise AnthropicStreamError(
                    "Anthropic thinking delta has the wrong block type"
                )
            text = _required_string(delta, "thinking")
            block.text_parts.append(text)
            return StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                content=ThinkingContent(text),
                data={"index": index},
            )
        if kind == "signature_delta":
            if block.kind != "thinking":
                raise AnthropicStreamError("Anthropic signature is outside thinking")
            signature = _required_string(delta, "signature")
            block.signature_parts.append(signature)
            return StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                data={"thinking_signature_delta": signature, "index": index},
            )
        if kind == "input_json_delta":
            if block.kind != "tool_use":
                raise AnthropicStreamError(
                    "Anthropic tool delta has the wrong block type"
                )
            partial = _required_string(delta, "partial_json")
            block.input_json_parts.append(partial)
            call = ToolCall(block.call_id, block.name, {})
            if messages_events:
                return MessagesEvent(
                    StreamEventType.MESSAGE_UPDATE,
                    tool_call=call,
                    data={"tool_call_delta": partial, "index": index},
                    frame={
                        "type": "content_block_delta", "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": partial},
                    },
                )
            return StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                tool_call=call,
                data={"tool_call_delta": partial, "index": index},
            )
        raise AnthropicStreamError("unsupported Anthropic content delta type")
    if event_type == "content_block_stop":
        index = _index(payload)
        if index in stopped_blocks:
            raise AnthropicStreamError(
                f"Anthropic content block stop is duplicated: {index}"
            )
        if index not in active_blocks:
            raise AnthropicStreamError(
                f"Anthropic content block stop references unknown index: {index}"
            )
        active_blocks.remove(index)
        stopped_blocks.add(index)
        block = blocks[index]
        if messages_events:
            return MessagesEvent(
                StreamEventType.MESSAGE_UPDATE,
                data={"tool_call_completed": True, "index": index} if block.kind == "tool_use" else {},
                frame={"type": "content_block_stop", "index": index},
            )
        if block.kind == "tool_use":
            return StreamEvent(
                StreamEventType.MESSAGE_UPDATE,
                data={"tool_call_completed": True, "index": index},
            )
        return None
    if event_type == "message_delta":
        delta = payload.get("delta")
        if not isinstance(delta, Mapping):
            raise AnthropicStreamError("Anthropic message delta is invalid")
        stop_reason = delta.get("stop_reason")
        if stop_reason is not None and type(stop_reason) is not str:
            raise AnthropicStreamError("Anthropic stop reason is invalid")
        message_usage = payload.get("usage")
        if message_usage is None:
            pass
        elif isinstance(message_usage, Mapping):
            usage.update(message_usage)
            report_attempt_usage(normalize_usage(usage))
        else:
            raise AnthropicStreamError("Anthropic message usage is invalid")
        return None
    if event_type == "message_stop":
        truncated = bool(active_blocks)
        open_blocks = set(active_blocks)
        if truncated:
            active_blocks.clear()
            stopped_blocks.update(blocks)
        return _finish_message(
            blocks,
            truncated=truncated,
            open_blocks=open_blocks,
        )

    return None


def _finish_message(
    blocks: Mapping[int, _BlockState],
    *,
    truncated: bool,
    open_blocks: set[int],
) -> StreamEvent:
    content: list[ContentBlock] = []
    dropped_tool_calls = 0
    for index in sorted(blocks):
        block = blocks[index]
        if block.kind == "text":
            text = "".join(block.text_parts)
            if index in open_blocks and not text:
                continue
            content.append(TextContent(text))
        elif block.kind == "thinking":
            text = "".join(block.text_parts)
            if index in open_blocks:
                content.append(ThinkingContent(text))
            else:
                signature = "".join(block.signature_parts)
                if not signature:
                    raise AnthropicStreamError(
                        "Anthropic thinking block is missing its signature"
                    )
                content.append(ThinkingContent(text, signature))
        elif block.kind == "redacted_thinking":
            content.append(RedactedThinkingContent(block.redacted_data))
        else:
            input_json = "".join(block.input_json_parts)
            if index in open_blocks:
                if not input_json or not _is_complete_object(input_json):
                    dropped_tool_calls += 1
                    continue
                arguments = _parse_complete_object(input_json)
            elif input_json:
                arguments = _parse_complete_object(input_json)
            else:
                arguments = block.initial_input or {}
            if not block.call_id or not block.name:
                raise AnthropicStreamError("Anthropic tool call is incomplete")
            content.append(ToolUseContent(ToolCall(block.call_id, block.name, arguments)))
    data: dict[str, Any] = {}
    if truncated:
        data["truncated"] = True
        if dropped_tool_calls:
            data["dropped_tool_calls"] = dropped_tool_calls
    return StreamEvent(
        StreamEventType.MESSAGE_END,
        message=Message(MessageRole.ASSISTANT, content),
        data=data,
    )


_PRESTART_CONTENT_EVENTS = frozenset(
    {
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    }
)
_EVENT_TYPE_MAX_CHARS = 64


def _bounded_event_type(event_type: str) -> str:
    """Return a length-bounded event type for use in diagnostics/messages."""

    if len(event_type) <= _EVENT_TYPE_MAX_CHARS:
        return event_type
    return event_type[:_EVENT_TYPE_MAX_CHARS] + "..."


def _advance_message_state(state: str, event_type: str) -> str:
    if event_type == "done":
        return state
    if state == "stopped":
        raise AnthropicStreamError("Anthropic event follows message_stop")
    if event_type == "message_start":
        if state != "not-started":
            raise AnthropicStreamError("Anthropic message_start is duplicated")
        return "started"
    if state == "not-started":
        if event_type == "error":
            return state
        if event_type in _PRESTART_CONTENT_EVENTS:
            # A known content event before message_start is a genuine protocol
            # violation, but nothing has been emitted yet, so it is safe to
            # retry the request from scratch. Name the (fixed, non-arbitrary)
            # event type, bounded, so the failure is diagnosable.
            raise AnthropicStreamError(
                "Anthropic event precedes message_start: "
                f"{_bounded_event_type(event_type)}",
                retryable=True,
            )
        # ``ping`` keepalives may be dispersed throughout the response and new
        # event types may appear over API versions; ignore both before
        # message_start rather than failing the turn. They still count as
        # liveness (see the sse_events_received/last_event_at bookkeeping in the
        # decode loop) exactly as they do after message_start.
        return state
    if event_type == "message_stop":
        return "stopped"
    return state


def _index(payload: Mapping[str, Any]) -> int:
    index = payload.get("index")
    if type(index) is not int or index < 0:
        raise AnthropicStreamError("Anthropic content block index is invalid")
    return index


def _required_string(value: Mapping[str, Any], key: str) -> str:
    result = value.get(key)
    if type(result) is not str:
        raise AnthropicStreamError(f"Anthropic delta field {key} is invalid")
    return result


def _is_complete_object(value: str) -> bool:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict)


def _parse_complete_object(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise AnthropicStreamError("Anthropic tool arguments are invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise AnthropicStreamError("Anthropic tool arguments are not an object")
    return parsed


def build_messages_payload(
    messages: Sequence[Message],
    tool_schemas: Sequence[ToolSchema],
    *,
    model: str,
    max_tokens: int,
    thinking_budget: int = DEFAULT_THINKING_BUDGET,
    normalize_history: bool = True,
) -> dict[str, Any]:
    try:
        return _build_messages_payload(
            messages,
            tool_schemas,
            model=model,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            normalize_history=normalize_history,
        )
    except ValueError as exc:
        raise AnthropicHTTPError(str(exc)) from exc


def build_request_payload(
    messages: Sequence[Message],
    tool_schemas: Sequence[ToolSchema],
    *,
    model: str,
    max_tokens: int,
    thinking_budget: int = DEFAULT_THINKING_BUDGET,
    normalize_history: bool = True,
) -> dict[str, Any]:
    payload = build_messages_payload(
        messages,
        tool_schemas,
        model=model,
        max_tokens=max_tokens,
        thinking_budget=thinking_budget,
        normalize_history=normalize_history,
    )
    # ponytail: four cache slots are reserved for tools, system, and two turn boundaries.
    identity = {
        "type": "text",
        "text": "You are Claude Code, Anthropic's official CLI for Claude.",
    }
    payload["system"] = [identity, *payload.get("system", [])]
    return payload


async def _gzip_rejection(
    response: httpx.Response, account: Any
) -> tuple[AnthropicBackendError, bool]:
    """Build the HTTP error; say whether it rejects the request's Content-Encoding."""
    captured = bytearray()

    def build(status_code: int, error_body: bytes, headers: Mapping[str, str]):
        captured.extend(error_body)
        return _http_error(status_code, error_body, headers, account=account)

    error = await build_response_error(response, build)
    return error, b"content-encoding" in bytes(captured).lower()


def _reject_request_gzip() -> None:
    global _request_gzip_rejected
    _request_gzip_rejected = True


def serialize_request_payload(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
