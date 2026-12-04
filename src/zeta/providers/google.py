"""Synthetic Google credential and completion ownership."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx

from ..core.login_flow import LoginProvider
from ..core.upstream_response import UpstreamResponse
from ..protocol.tool_batches import validate_tool_batches
from ..protocol.types import MessageRole, TextContent, ToolUseContent
from ..runtime._async_close import CloseOutcome
from .completion import (
    MAX_STALL_RETRIES,
    TRANSPORT_IDLE_SECONDS,
    AuthIteratorProviderAttempt,
    complete,
)
from .google_unavailable import GOOGLE_LOGIN_LABEL
from .google_wire import (
    _CALL_ID,
    _FIELD_CAP,
    _FUNCTION_NAME,
    _GENERATION_CAP,
    GoogleWire,
    GoogleWireError,
    _compact,
    _generation_json,
    _Invalid,
    _matching,
    _shape,
    generation_events,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from ..accounts import AccountCredentials, AccountId, AccountStore
    from ..oauth import GoogleAccountState, OAuthTokens
    from ..protocol.types import Message, StreamEvent, ToolSchema
    from .completion import CompletionControl, CompletionRun, ProviderAttempt

_STATIC_MODELS = frozenset({"gemini-4-neon-xhigh"})
_SAFETY_SECONDS = 300
type _GenerationKey = tuple[AccountId, bytes]
type _Catalog = tuple[bytes, frozenset[str], frozenset[str]]


@dataclass(frozen=True, slots=True, repr=False)
class _GoogleAttemptContext:
    account: AccountId
    account_binding: str
    credential_generation: bytes
    access_token: str
    downscoped_token: str
    provider_state: GoogleAccountState
    project: str
    endpoint: str
    model: str


@dataclass(frozen=True, slots=True)
class _Downscoped:
    token: str = field(repr=False)
    expires_at: float

    def usable(self) -> bool:
        return self.expires_at > time.monotonic() + _SAFETY_SECONDS


def _generation(tokens: OAuthTokens) -> bytes:
    payload = json.dumps(tokens.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).digest()


class GoogleCredentialDriver:
    provider_label = GOOGLE_LOGIN_LABEL
    auth_error_type = http_error_type = GoogleWireError

    def __init__(self, wire: GoogleWire) -> None:
        self._wire = wire
        self._tokens: OrderedDict[_GenerationKey, _Downscoped] = OrderedDict()
        self._pending: dict[tuple[_GenerationKey, str], asyncio.Task] = {}
        self._catalogs: dict[AccountId, _Catalog] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._store: AccountStore | None = None

    def bind(self, store: AccountStore) -> None:
        if self._store is not None:
            raise ValueError("Google credential driver already has an account home")
        self._store = store

    def _check_owner(self, credentials: AccountCredentials) -> None:
        if credentials.store is not self._store or credentials.account.provider != "google":
            raise ValueError("Google credential driver requires its own Google account")

    def login_provider(self, credentials: AccountCredentials) -> LoginProvider[OAuthTokens]:
        self._check_owner(credentials)
        return LoginProvider(
            name="google", callback_port=51121, callback_path="/oauth-callback",
            fixed_callback_host="localhost", build_authorization_url=self._wire.authorization_url,
            exchange_authorization_code=self._wire.login, credential_store=credentials,
            token_handle=lambda _tokens: None,
        )

    def bootstrap(self) -> None:
        return None

    def login_required_error(self, _message: str) -> GoogleWireError:
        return GoogleWireError("token_refresh", "login_required")

    async def refresh(self, refresh_token: str, _client: httpx.AsyncClient) -> OAuthTokens:
        return await self._wire.refresh(refresh_token)

    async def _refresh_existing(self, credentials: AccountCredentials) -> str:
        self._check_open()
        # The shared refresh owner requires a client; only the injected wire can send.
        async with httpx.AsyncClient(transport=httpx.AsyncBaseTransport(), trust_env=False) as unused:
            try:
                return await credentials.refresh_existing_token(unused)
            except GoogleWireError as error:
                raise GoogleCompletionError(error) from None

    def auth_headers(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def credentials_changed(self, account: AccountId) -> None:
        # Account publication and removal can run on the credential owner's worker thread.
        if self._loop is not None and not self._closed:
            self._loop.call_soon_threadsafe(self._prune, account, None)

    def _prune(self, account: AccountId, generation: bytes | None) -> None:
        for key, cached in tuple(self._tokens.items()):
            if (account == key[0] and generation != key[1]) or not cached.usable():
                del self._tokens[key]
        if (catalog := self._catalogs.get(account)) is not None and catalog[0] != generation:
            del self._catalogs[account]

    def _check_open(self) -> None:
        loop = asyncio.get_running_loop()
        if self._closed or self._loop not in (None, loop):
            raise GoogleWireError("downscope", "canceled")
        self._loop = loop

    async def _exchange(
        self, credentials: AccountCredentials, key: _GenerationKey, snapshot: OAuthTokens
    ) -> _Downscoped | None:
        try:
            token, ttl = await self._wire.downscope(snapshot.refresh_token)
        except GoogleWireError as exc:
            if exc.kind == "login_required":
                await credentials.note_google_login_required(snapshot)
            raise
        result = _Downscoped(token, time.monotonic() + ttl)
        async with credentials.credential_snapshot() as current:
            if current is None or _generation(current) != key[1]:
                self._prune(key[0], _generation(current) if current is not None else None)
                return None
            self._check_open()
            if not result.usable():
                raise GoogleWireError("downscope", "transient")
            self._tokens[key] = result
            self._tokens.move_to_end(key)
            if len(self._tokens) > 16:
                self._tokens.popitem(last=False)
            return result

    def _settled(self, key, task: asyncio.Task) -> None:
        del self._pending[key]
        if not task.cancelled():
            task.exception()

    async def _downscope(self, credentials: AccountCredentials) -> tuple[_Downscoped, OAuthTokens, bytes]:
        self._check_owner(credentials)
        self._check_open()
        for _ in range(2):
            async with credentials.credential_snapshot() as snapshot:
                self._check_open()
                if snapshot is None:
                    self._prune(credentials.account, None)
                    raise GoogleWireError("downscope", "login_required")
                generation = _generation(snapshot)
                key = (credentials.account, generation)
                self._prune(*key)
                if (cached := self._tokens.get(key)) is not None:
                    self._tokens.move_to_end(key)
                    return cached, snapshot, generation
                task = self._singleflight((key, "token"), lambda key=key, snapshot=snapshot: self._exchange(credentials, key, snapshot))
            result = await self._observe(task)
            if result is not None:
                async with credentials.credential_snapshot() as current:
                    self._check_open()
                    if current is not None and _generation(current) == generation and result.usable():
                        return result, snapshot, generation
        raise GoogleWireError("downscope", "transient")

    async def downscope(self, credentials: AccountCredentials) -> str:
        result, _, _ = await self._downscope(credentials)
        return result.token

    def _singleflight(self, key, operation):
        task = self._pending.get(key)
        if task is None:
            task = asyncio.create_task(operation())
            self._pending[key] = task
            task.add_done_callback(lambda finished: self._settled(key, finished))
        return task

    async def _fetch_catalog(self, credentials, token, snapshot, generation) -> _Catalog | None:
        assert snapshot.provider_state is not None
        try:
            models, licenses = await self._wire.catalog(
                snapshot.access_token, token.token, snapshot.provider_state.project_id,
            )
        except GoogleWireError as exc:
            if exc.kind == "login_required":
                await credentials.note_google_login_required(snapshot)
            raise
        async with credentials.credential_snapshot() as current:
            self._check_open()
            actual = _generation(current) if current is not None else None
            self._prune(credentials.account, actual)
            if actual != generation or not token.usable():
                return None
            entry = generation, models & _STATIC_MODELS, licenses
            self._catalogs[credentials.account] = entry
            return entry

    async def _catalog(self, credentials, token, snapshot, generation, *, cached):
        account = credentials.account
        entry = self._catalogs.get(account)
        if cached and entry is not None and entry[0] == generation:
            return entry
        task = self._singleflight(((account, generation), "catalog"), lambda: self._fetch_catalog(
            credentials, token, snapshot, generation,
        ))
        return await self._observe(task)

    async def _observe[T](self, task: asyncio.Task[T]) -> T:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if caller is not None and not caller.cancelling():
                self._check_open()
            raise

    async def catalog(self, credentials: AccountCredentials) -> frozenset[str]:
        result = await self._catalog(credentials, *await self._downscope(credentials), cached=False)
        if result is None:
            raise GoogleWireError("fetch_quota_status", "transient")
        return result[1]

    @asynccontextmanager
    async def attempt_context(self, credentials: AccountCredentials, requested_model: str) -> AsyncIterator[_GoogleAttemptContext]:
        account = credentials.account
        for _ in range(2):
            token, snapshot, generation = await self._downscope(credentials)
            state = snapshot.provider_state
            assert state is not None  # the credential owner reads Google state for this account only
            catalog = await self._catalog(credentials, token, snapshot, generation, cached=True)
            if catalog is None:
                continue
            async with credentials.credential_snapshot() as current:
                self._check_open()
                actual = _generation(current) if current is not None else None
                self._prune(account, actual)
                if (
                    actual != generation or current is None or current.provider_state != state
                    or not token.usable() or self._catalogs.get(account) is not catalog
                ):
                    continue
                if requested_model not in catalog[1]:
                    raise GoogleModelNotFound
                yield _GoogleAttemptContext(
                    account, state.account_binding, generation, snapshot.access_token,
                    token.token, state, state.project_id, state.api_endpoint, requested_model,
                )
                return
        raise GoogleWireError("fetch_quota_status", "transient")

    async def cached_models(self, credentials: AccountCredentials) -> frozenset[str] | None:
        self._check_owner(credentials)
        self._check_open()
        async with credentials.credential_snapshot() as current:
            self._check_open()
            self._prune(credentials.account, _generation(current) if current is not None else None)
            entry = self._catalogs.get(credentials.account)
            return entry[1] if entry is not None else None

    async def close(self) -> None:
        self._closed = True
        self._tokens.clear()
        self._catalogs.clear()
        pending = tuple(self._pending.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


class GoogleModelNotFound(Exception):
    """The current safe catalog does not authorize this model."""


class GoogleRequestInvalid(ValueError):
    """Canonical input cannot be represented by the closed generation contract."""


class GoogleCompletionError(RuntimeError):
    provider_error = True

    def __init__(self, error: GoogleWireError) -> None:
        super().__init__("Google completion failed")
        self.status_code = 401 if error.kind == "login_required" else (
            403 if error.kind == "denied" else 429 if error.kind == "transient" and error.http_status == 429 else None
        )
        self.retryable = error.kind == "transient"
        self.upstream_response = error.upstream_response


def _part(block):
    if isinstance(block, TextContent) and type(block.text) is str and block.path is None and block.size is None:
        return {"text": block.text}
    if isinstance(block, ToolUseContent):
        call = block.tool_call
        if type(call.arguments) is not dict or len(_compact(call.arguments)) > _FIELD_CAP:
            raise _Invalid
        return {"functionCall": {"id": _matching(call.id, _CALL_ID), "name": _matching(call.name, _FUNCTION_NAME), "args": call.arguments}}
    raise _Invalid


def _results(calls, results):
    return {"role": "user", "parts": [{"functionResponse": {
        "id": call.id, "name": call.name, "response": {"result": results[call.id]},
    }} for call in calls]}


def _result_text(message):
    result = message.tool_result
    if (
        result is None or type(result.content) is not str or result.is_error or result.is_canceled
        or result.structured_content is not None or result.content_blocks is not None
        or result.lifecycle_projection is not None or message.content != [TextContent(result.content)]
    ):
        raise _Invalid
    return result.tool_call_id, result.content


def _message_parts(message):
    if message.tool_result is not None or not 1 <= len(message.content) <= 256:
        raise _Invalid
    parts = [_part(block) for block in message.content]
    calls = [block.tool_call for block in message.content if isinstance(block, ToolUseContent)]
    if message.role is MessageRole.ASSISTANT:
        if calls and len(calls) != len(parts):
            raise _Invalid
    elif message.role not in (MessageRole.SYSTEM, MessageRole.USER) or calls:
        raise _Invalid
    return parts, calls


def _content(messages):
    if not 1 <= len(messages) <= 1024 or sum(len(msg.content) for msg in messages) > 4096:
        raise _Invalid
    if not validate_tool_batches(messages):
        raise _Invalid
    system, contents, results = [], [], {}
    calls = []
    for msg in messages:
        if msg.role is MessageRole.TOOL_RESULT:
            key, text = _result_text(msg)
            results[key] = text
            continue
        if results:
            contents.append(_results(calls, results))
            results.clear()
        parts, calls = _message_parts(msg)
        if msg.role is MessageRole.SYSTEM:
            if contents:
                raise _Invalid
            system.extend(parts)
        else:
            contents.append({"role": "model" if msg.role is MessageRole.ASSISTANT else "user", "parts": parts})
    if results:
        contents.append(_results(calls, results))
    if not contents or len(system) > 256:
        raise _Invalid
    return contents, system


def _prepare(messages, tools):
    try:
        contents, system = _content(messages)
        request = {"contents": contents, "generationConfig": {"candidateCount": 1}}
        if system:
            request["systemInstruction"] = {"parts": system}
        if tools:
            declarations = [_shape(dict(tool), "name parameters", "description") for tool in tools]
            names = {_matching(tool["name"], _FUNCTION_NAME) for tool in declarations}
            if len(tools) > 256 or len(names) != len(tools) or any(
                type(tool["parameters"]) is not dict or type(tool.get("description", "")) is not str for tool in declarations
            ):
                raise _Invalid
            request["tools"] = [{"functionDeclarations": declarations}]
        encoded = _compact(_generation_json(request, 1))
        # Project authority is at most 128 ASCII bytes; other metadata is fixed-size.
        if len(encoded) + 128 + len(_compact({
            "project": "", "model": next(iter(_STATIC_MODELS)), "sessionId": "s" * 37,
            "requestId": "r" * 36, "request": None,
        })) - len(b"null") > _GENERATION_CAP:
            raise _Invalid
        return encoded
    except (ValueError, TypeError, RecursionError):
        raise GoogleRequestInvalid from None


class GoogleBackend:
    """Canonical completion over one synthetic credential owner and model."""

    provider = "google"
    connection_setup_count = 0  # the account driver borrows the injected transport

    def __init__(
        self, credentials: AccountCredentials, driver: GoogleCredentialDriver, model: str, *,
        stall_seconds: float = TRANSPORT_IDLE_SECONDS, stall_retries: int = MAX_STALL_RETRIES,
    ) -> None:
        driver._check_owner(credentials)
        self._credentials = credentials
        self._driver = driver
        self.model = model
        self._stall_seconds = stall_seconds
        self._stall_retries = stall_retries
        self._retired = False

    def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema], *,
        control: CompletionControl, stream: bool = False,
    ) -> CompletionRun:
        if self._retired:
            raise RuntimeError("Google backend retired")
        prepared = _prepare(messages, tool_schemas)
        return complete(_GoogleCompletion(self, prepared, stream), messages, tool_schemas, control=control,
                        transport_idle=self._stall_seconds, max_stall_retries=self._stall_retries)

    def retire(self) -> None:
        self._retired = True

    async def aclose(self, *, report_failure=None) -> CloseOutcome:
        self.retire()
        return CloseOutcome(())

    async def _refresh(self) -> str:
        return await self._driver._refresh_existing(self._credentials)


class _GoogleCompletion:
    provider = "google"

    def __init__(self, backend: GoogleBackend, prepared: bytes, stream: bool) -> None:
        self._backend = backend
        self._stream = stream
        self._prepared = prepared
        self._session = f"sess_{uuid4().hex}"

    def create_attempt(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema], token: str | None = None,
    ) -> ProviderAttempt:
        def map_error(error):
            return GoogleCompletionError(error) if isinstance(error, GoogleWireError) else error

        return AuthIteratorProviderAttempt(self._events(), self._backend._refresh, map_error)

    async def _events(self) -> AsyncIterator[StreamEvent]:
        backend = self._backend
        wire = backend._driver._wire
        operation = "stream_generate_content" if self._stream else "generate_content"
        send = wire.stream_generate_content if self._stream else wire.generate_content
        response = None
        try:
            async with AsyncExitStack() as stack:
                async with backend._driver.attempt_context(backend._credentials, backend.model) as context:
                    deadline = asyncio.get_running_loop().time() + 30
                    pending = send(context, self._session, self._prepared)
                    stack.push_async_callback(_close_generation, pending)
                async with asyncio.timeout_at(deadline):
                    response = await pending
                facts = UpstreamResponse(response.status_code)
                async with aclosing(generation_events(response, stream=self._stream)) as events:
                    while True:
                        async with asyncio.timeout_at(deadline):
                            event = await anext(events, None)
                        if event is None:
                            break
                        yield replace(event, upstream_response=facts)
                return
        except (TimeoutError, OSError, httpx.HTTPError):
            kind = "transient"
        except (ValueError, RecursionError):
            kind = "protocol"
        error = GoogleWireError(operation, kind)
        if response is not None:
            error.upstream_response = UpstreamResponse(response.status_code)
        raise error


async def _close_generation(pending):
    if not pending.done():
        pending.cancel()
    response, = await asyncio.gather(pending, return_exceptions=True)
    if isinstance(response, httpx.Response):
        await response.aclose()
