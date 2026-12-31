"""MCP streamable-http transport."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TypeVar

import httpx

from ..core.abort import AbortSignal
from ..oauth import OAuthRefreshFailure, classify_oauth_refresh_failure
from ..tools._spill import SpillStore
from .client import (
    MCPAuthRequiredError,
    MCPCanceled,
    MCPClient,
    MCPError,
    MCPHTTPError,
    MCPPrompt,
    MCPProtocolError,
    MCPRequestError,
    MCPResource,
    MCPTool,
    MCPTransportError,
    caller_trace_context,
    canceled_result,
    detached_result,
    initialize_params,
    make_error_result,
    parse_rpc_response,
    prompt_text_from_result,
    prompts_from_result,
    require_capability,
    resource_content_from_result,
    resources_from_result,
    tools_from_result,
    traced_params,
    translate_call_result,
)
from .config import MCPServerConfig, mcp_env_reference
from .envelope import (
    MCPCallEnvelope,
    MCPCallLimits,
    MCPTransientQuotaError,
    MCPWireLimitError,
    _format_wire_limit,
)
from .forms import FORM_OPERATION, FormConnection
from .oauth import (
    MCPOAuthError,
    MCPOAuthTokenEndpointError,
    _resource_covers_server,
    refresh_access_token,
)
from .oauth_store import (
    CredentialSnapshot,
    MCPCredentialStore,
    MCPCredentialStoreError,
    MCPOAuthToken,
    SaveDisposition,
    public_credential_store_error,
)
from .pagination import drain_pages
from .resources import RESOURCE_MAX_BYTES

logger = logging.getLogger(__name__)
HTTP_TIMEOUT_SECONDS = 10.0
MAX_RESPONSE_BYTES = 2 * RESOURCE_MAX_BYTES
MAX_LIST_ITEMS = 10_000
MAX_LIST_PAGES = 1_000
MAX_ERROR_DETAIL_BYTES = 8192
MAX_SSE_EVENT_ID_BYTES = 8192
NOTIFICATION_RECONNECT_INITIAL_SECONDS = 0.1
NOTIFICATION_RECONNECT_MAX_SECONDS = 5.0
NOTIFICATION_STREAM_HEALTHY_SECONDS = 5.0
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

OAUTH_HINT = "run /mcp auth {name} to reauthorize"

T = TypeVar("T")


def _consume_task_exception(task: asyncio.Task[object]) -> None:
    if not task.cancelled():
        task.exception()


@dataclass(slots=True)
class _ActiveRequest:
    task: asyncio.Task[dict[str, object]] | None = None
    response: httpx.Response | None = None
    forms: FormConnection | None = None
    session_retired: bool = False


class _Sealed(MCPHTTPError):
    """A sealed client refused to send a new request with the gone headers."""

    def __init__(self) -> None:
        super().__init__(0, "the client that provides this server disconnected")


class StreamableHTTPMCPClient(MCPClient):
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        client: httpx.AsyncClient | None = None,
        home: str | None = None,
        spill_store: SpillStore | None = None,
        limits: MCPCallLimits | None = None,
        form_enabled: bool = False,
    ) -> None:
        self.config = config
        self._form_enabled = form_enabled
        self._forms = self._new_form_connection(False)
        self._client = client or httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS)
        self._owns_client = client is None
        self._session_id: str | None = None
        self._notification_event_id: bytes | None = None
        self.protocol_version: str | None = None
        self.capabilities: dict[str, object] | None = None
        self._next_id = 0
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        # sealed: requests already sent finish; nothing new is sent.
        self._sealed = False
        self._failure_sink: Callable[[str], None] | None = None
        self._notification_sink: Callable[[str], None] | None = None
        self._notification_task: asyncio.Task[None] | None = None
        self._active_requests: dict[asyncio.Task[object], _ActiveRequest] = {}
        self._deadline_cleanups: set[asyncio.Task[None]] = set()
        self._home = home
        self._spill_store = spill_store or SpillStore()
        self._limits = limits or MCPCallLimits()
        self._spill_store.configure_transient_limit(self._limits.max_wire_bytes)
        self._owns_spill_store = spill_store is None
        self._token_lock = asyncio.Lock()
        self._session_needs_initialize = False
        self._session_recovery_task: asyncio.Task[None] | None = None
        self._credential_store = MCPCredentialStore(home=home)

    def set_failure_sink(self, sink: Callable[[str], None] | None) -> None:
        self._failure_sink = sink

    def set_notification_sink(self, sink: Callable[[str], None] | None) -> None:
        self._notification_sink = sink

    async def connect(self) -> None:
        if self._closed:
            raise MCPHTTPError(0, "MCP HTTP client is closed")
        if self._sealed:
            raise _Sealed()
        if self._session_recovery_task is None and not self._session_needs_initialize:
            self._start_session(notify=False)
        await self._await_session_ready()

    async def _initialize_session(self) -> None:
        result = await self._request(
            "initialize", initialize_params(elicitation=self._form_enabled), recover_session=False
        )
        protocol_version = result.get("protocolVersion")
        if type(protocol_version) is not str or not protocol_version:
            raise MCPProtocolError("MCP initialize response omitted protocolVersion")
        self.protocol_version = protocol_version
        self._forms.enabled = self._form_enabled and protocol_version == "2025-06-18"
        capabilities = result.get("capabilities")
        self.capabilities = dict(capabilities) if type(capabilities) is dict else None
        await self._send_notification(
            "notifications/initialized", {}, recover_session=False
        )

    async def list_tools(self) -> list[MCPTool]:
        return await _drain_pages(
            self._request, "tools/list", tools_from_result, "tools/list"
        )

    async def list_prompts(self) -> list[MCPPrompt]:
        require_capability(self.capabilities, "prompts", self.config.name)
        return await _drain_pages(
            self._request, "prompts/list", prompts_from_result, "prompts/list"
        )

    async def list_resources(
        self, abort_signal: AbortSignal | None = None
    ) -> list[MCPResource]:
        require_capability(self.capabilities, "resources", self.config.name)
        return await _drain_pages(
            self._request,
            "resources/list",
            resources_from_result,
            "resources/list",
            abort_signal=abort_signal,
        )

    async def read_resource(self, uri: str, abort_signal: AbortSignal | None = None):
        require_capability(self.capabilities, "resources", self.config.name)
        result = await self._request("resources/read", {"uri": uri}, abort_signal)
        return resource_content_from_result(result)

    async def get_prompt(self, name: str, arguments: Mapping[str, str]) -> str:
        require_capability(self.capabilities, "prompts", self.config.name)
        try:
            result = await self._request(
                "prompts/get", {"name": name, "arguments": dict(arguments)}
            )
            return prompt_text_from_result(result)
        except MCPTransportError as exc:
            if self._failure_sink is not None:
                self._failure_sink(str(exc))
            raise

    async def call_tool(
        self, name: str, arguments: Mapping[str, object], abort_signal: AbortSignal
    ):
        try:
            result = await self._request(
                "tools/call", {"name": name, "arguments": dict(arguments)}, abort_signal
            )
        except MCPCanceled:
            return canceled_result()
        except _Sealed:
            return detached_result(self.config.name, started=True)
        except MCPWireLimitError:
            return make_error_result(
                f"MCP tool {self.config.name}__{name} exceeded the "
                f"{_format_wire_limit(self._limits.max_wire_bytes)} response limit"
            )
        except MCPTransientQuotaError:
            return make_error_result(
                f"MCP tool {self.config.name}__{name} could not buffer the response "
                "because the session spill budget is full"
            )
        except MCPCredentialStoreError as exc:
            error = public_credential_store_error(exc)
            if self._failure_sink is not None:
                self._failure_sink(error["text"])
            result = make_error_result(error["text"])
            result["structuredContent"] = {"credential_store_error": error}
            return result
        except MCPRequestError as exc:
            return make_error_result(str(exc))
        except MCPError as exc:
            if self._failure_sink is not None:
                self._failure_sink(str(exc))
            return make_error_result(str(exc))
        except Exception as exc:  # noqa: BLE001 - remote failures become tool results
            if self._failure_sink is not None:
                self._failure_sink(str(exc))
            return make_error_result(str(exc))
        operation = FORM_OPERATION.get()
        if operation is not None and operation.delivery_unknown:
            return make_error_result("MCP form answer delivery is unknown; it was not retried")
        return translate_call_result(result)

    def seal(self) -> None:
        """Send nothing new with these headers: stop the notification stream and
        session recovery. Requests already sent keep running until ``close``."""
        self._sealed = True
        self._forms.close()
        self._stop_task(self._session_recovery_task)
        self._stop_task(self._notification_task)

    @staticmethod
    def _stop_task(task: asyncio.Task[None] | None) -> None:
        # A second cancel could interrupt response cleanup already in progress.
        if task is not None and not task.done() and not task.cancelling():
            task.cancel()

    async def close(self) -> None:
        if self._close_task is None:
            self._closed = True
            self.seal()
            self._close_task = asyncio.create_task(self._close())
            self._close_task.add_done_callback(_consume_task_exception)
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        owned_tasks = {
            task
            for task in (self._notification_task, self._session_recovery_task)
            if task is not None
        }
        if owned_tasks:
            await asyncio.gather(*owned_tasks, return_exceptions=True)
        self._notification_task = None
        self._session_recovery_task = None
        await self._drain_active_requests()
        if self._owns_client:
            await self._client.aclose()
        if self._owns_spill_store:
            self._spill_store.close()

    async def _drain_active_requests(self) -> None:
        active_tasks = tuple(
            state.task
            for state in self._active_requests.values()
            if state.task is not None
        )
        for task in active_tasks:
            task.cancel()
        if active_tasks or self._deadline_cleanups:
            await asyncio.gather(
                *active_tasks, *tuple(self._deadline_cleanups), return_exceptions=True
            )

    def deadline_exceeded(self, owner: asyncio.Task[object]) -> None:
        """Close only the timed-out HTTP response and retain cleanup ownership."""

        state = self._active_requests.get(owner)
        if state is None or state.task is None:
            return
        cleanup = asyncio.create_task(self._cleanup_deadline_request(state))
        self._deadline_cleanups.add(cleanup)
        cleanup.add_done_callback(self._deadline_cleanups.discard)

    async def _cleanup_deadline_request(self, state: _ActiveRequest) -> None:
        task = state.task
        if task is None:
            return
        task.cancel()
        response = state.response
        if response is not None:
            try:
                await asyncio.wait_for(response.aclose(), HTTP_TIMEOUT_SECONDS)
            except Exception:
                logger.warning(
                    "failed to close an MCP HTTP deadline response", exc_info=True
                )
        try:
            await asyncio.wait_for(
                asyncio.shield(asyncio.gather(task, return_exceptions=True)),
                HTTP_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning("timed out joining an MCP HTTP deadline request")

    async def _request(
        self,
        method: str,
        params: Mapping[str, object],
        abort_signal: AbortSignal | None = None,
        *,
        recover_session: bool = True,
    ) -> dict[str, object]:
        if self._closed:
            raise MCPHTTPError(0, "MCP HTTP client is closed")
        if self._sealed:
            raise _Sealed()
        self._next_id += 1
        request_id = self._next_id
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": traced_params(method, params, request_id, self.protocol_version),
        }
        owner = asyncio.current_task()
        if owner is None:
            raise RuntimeError("MCP HTTP request requires an asyncio task")
        state = _ActiveRequest()
        request_task = asyncio.create_task(
            self._send_with_auth(
                payload, request_id, state, recover_session=recover_session
            )
        )
        state.task = request_task
        self._active_requests[owner] = state
        if abort_signal is None:
            try:
                return await request_task
            finally:
                self._active_requests.pop(owner, None)
        abort_task = asyncio.create_task(abort_signal.wait())
        try:
            done, _ = await asyncio.wait(
                (request_task, abort_task), return_when=asyncio.FIRST_COMPLETED
            )
            if abort_task in done and request_task not in done:
                request_task.cancel()
                await asyncio.gather(request_task, return_exceptions=True)
                raise MCPCanceled()
            return await request_task
        except asyncio.CancelledError:
            request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)
            raise
        finally:
            self._active_requests.pop(owner, None)
            if not abort_task.done():
                abort_task.cancel()
            await asyncio.gather(abort_task, return_exceptions=True)

    async def _send_with_auth(
        self,
        payload: Mapping[str, object],
        request_id: int,
        state: _ActiveRequest,
        *,
        recover_session: bool = True,
    ) -> dict[str, object]:
        return await self._with_auth(
            lambda token: self._send(
                payload,
                request_id,
                state,
                token,
                recover_session=recover_session,
            )
        )

    async def _with_auth(
        self, send: Callable[[MCPOAuthToken | None], Awaitable[T]]
    ) -> T:
        if self.config.auth_type != "oauth":
            return await send(None)
        snapshot = await self._credential_store.load(self.config.name)
        if self._sealed:
            raise _Sealed()
        if snapshot.token is None:
            raise self._auth_error(
                MCPHTTPError(401, "authorization required"), reauthorize=False
            )
        if snapshot.token.refresh_error is not None:
            # a rejected refresh was persisted; only /mcp auth can replace this token
            raise self._auth_error(MCPHTTPError(401, snapshot.token.refresh_error))
        self._require_covered(snapshot.token)
        try:
            return await send(snapshot.token)
        except MCPHTTPError as exc:
            if exc.status_code != 401:
                raise
            if self._sealed:
                # a refresh would resend with the gone client's headers.
                raise _Sealed() from exc
            if not await self._refresh_token_once(exc, snapshot):
                raise self._auth_error(exc)
            retry = await self._credential_store.load(self.config.name)
            if retry.token is None:
                raise self._auth_error(exc)
            self._require_covered(retry.token)
            return await send(retry.token)

    def _require_covered(self, token: MCPOAuthToken) -> None:
        # the store is keyed by name; a changed url must not receive another origin's token
        if not _resource_covers_server(token.resource, self.config.url):
            raise self._auth_error(
                MCPHTTPError(401, "stored login is for a different server URL")
            )

    async def _refresh_token_once(
        self, exc: MCPHTTPError, sent: CredentialSnapshot
    ) -> bool:
        async with self._token_lock:
            current = await self._credential_store.load(self.config.name)
            if current.token is None:
                return False
            if current.generation != sent.generation:
                return True
            token = current.token
            if token.refresh_token is None:
                return False
            try:
                response = await refresh_access_token(
                    token_endpoint=token.token_endpoint,
                    refresh_token=token.refresh_token,
                    client_id=token.client_id,
                    client_secret=self.config.client_secret or token.client_secret,
                    resource=token.resource,
                    http_client=self._client,
                )
                access = response.get("access_token")
                if type(access) is not str or not access:
                    raise MCPOAuthError("refresh response missing access_token")
            except MCPOAuthError as error:
                if (
                    isinstance(error, MCPOAuthTokenEndpointError)
                    and classify_oauth_refresh_failure(
                        status_code=error.status_code, response_body=error.body
                    )
                    is OAuthRefreshFailure.LOGIN_REQUIRED
                ):
                    marked = await self._credential_store.save_if_current(
                        self.config.name,
                        current.generation,
                        replace(token, refresh_error=str(error)),
                    )
                    # stale: another writer (a new login) won, so retry with its token
                    return (
                        marked.disposition is SaveDisposition.STALE
                        and marked.snapshot.token is not None
                    )
                after_failure = await self._credential_store.load(self.config.name)
                return (
                    after_failure.token is not None
                    and after_failure.generation != current.generation
                )
            import time as _time

            expires_at: float | None = None
            expires_in = response.get("expires_in")
            if type(expires_in) in {int, float}:
                expires_at = _time.time() + float(expires_in)  # type: ignore[arg-type]
            refresh_value = response.get("refresh_token")
            new_refresh = (
                refresh_value
                if type(refresh_value) is str and refresh_value
                else token.refresh_token
            )
            scope_value = response.get("scope")
            token_type_value = response.get("token_type") or token.token_type
            candidate = replace(
                token,
                access_token=access,
                refresh_token=new_refresh,
                expires_at=expires_at,
                scope=scope_value if type(scope_value) is str else token.scope,
                token_type=(
                    token_type_value
                    if type(token_type_value) is str
                    else token.token_type
                ),
                refresh_error=None,
            )
            saved = await self._credential_store.save_if_current(
                self.config.name, current.generation, candidate
            )
            return saved.disposition is not SaveDisposition.DELETED

    def _auth_error(
        self, exc: MCPHTTPError, *, reauthorize: bool = True
    ) -> MCPAuthRequiredError:
        hint = OAUTH_HINT.format(name=self.config.name)
        return MCPAuthRequiredError(
            f"MCP OAuth token refresh failed ({exc}); {hint}",
            reauthorize=reauthorize,
        )

    @contextlib.asynccontextmanager
    async def _checked_stream(
        self,
        method: str,
        oauth_token: MCPOAuthToken | None,
        *,
        accept: str,
        content_type: str | None = None,
        extra_headers: Mapping[str, str | bytes] = (),
        json: object = None,
        timeout: httpx.Timeout | None = None,
    ) -> AsyncIterator[httpx.Response]:
        headers, secrets = self._auth_headers(oauth_token)
        redact = partial(_redact, secrets=secrets)
        headers["accept"] = accept
        if content_type is not None:
            headers["content-type"] = content_type
        if self._session_id is not None:
            headers["mcp-session-id"] = self._session_id
        if self.protocol_version is not None:
            headers["mcp-protocol-version"] = self.protocol_version
        headers.update(extra_headers)
        transport_error: str | None = None
        try:
            async with self._client.stream(
                method,
                self.config.url,
                headers=headers,
                json=json,
                timeout=self._client.timeout if timeout is None else timeout,
            ) as response:
                if response.status_code == 401:
                    detail = "" if self._form_enabled else redact(await _response_detail(response))
                    raise MCPHTTPError(401, detail or "unauthorized")
                if response.status_code >= 400:
                    detail = "" if self._form_enabled else redact(await _response_detail(response))
                    raise MCPHTTPError(response.status_code, detail or "request failed")
                yield response
        except httpx.HTTPError as exc:
            transport_error = "MCP transport request failed" if self._form_enabled else redact(str(exc))
        if transport_error is not None:
            raise MCPHTTPError(
                0, transport_error or "MCP transport request failed"
            )

    def _request_timeout(self, method: str) -> httpx.Timeout | None:
        if method != "tools/call":
            return None
        # the actor's call deadline owns a slow tool; the read limit is only a
        # backstop, so it must outlast the deadline and never fire first.
        return httpx.Timeout(
            HTTP_TIMEOUT_SECONDS,
            read=self._limits.deadline_seconds + HTTP_TIMEOUT_SECONDS,
        )

    async def _send(
        self,
        payload: Mapping[str, object],
        request_id: int,
        state: _ActiveRequest,
        oauth_token: MCPOAuthToken | None,
        *,
        recover_session: bool = True,
    ) -> dict[str, object]:
        if recover_session:
            await self._await_session_ready()
        carried_session_id = self._session_id
        forms = state.forms = self._forms
        operation = FORM_OPERATION.get() if payload["method"] == "tools/call" else None
        complete = False
        recovery = None
        forms.sent(request_id, operation)
        try:
            async with self._checked_stream(
                "POST",
                oauth_token,
                accept="application/json, text/event-stream",
                content_type="application/json",
                extra_headers=caller_trace_context(str(payload["method"])),
                json=dict(payload),
                timeout=self._request_timeout(str(payload["method"])),
            ) as response:
                if state.session_retired:
                    raise MCPProtocolError("MCP HTTP session was retired")
                state.response = response
                session_id = response.headers.get("mcp-session-id")
                if forms is self._forms and session_id is not None and session_id != carried_session_id:
                    if payload["method"] != "initialize":
                        forms.close()
                        self._forms = self._new_form_connection(forms.enabled)
                    self._session_id = session_id
                    self._notification_event_id = None
                if "text/event-stream" in response.headers.get("content-type", ""):
                    send = partial(self._send_form_response, forms, self._session_id, oauth_token)

                    def dispatch(event: _SSEEvent) -> bool:
                        handled = forms.dispatch(event.value, send, parent=request_id, wire_bytes=event.wire_bytes)
                        if state.session_retired:
                            raise MCPProtocolError("MCP HTTP session was retired")
                        return handled

                    def mark_complete() -> bool:
                        nonlocal complete
                        complete = True
                        return operation is not None and operation.contaminated

                    return await _read_sse_response(
                        response, request_id, self._spill_store, self._limits,
                        self._notification_sink, dispatch=dispatch, on_result=mark_complete,
                    )
                try:
                    value = await _read_json_body(response, self._spill_store, self._limits)
                except (ValueError, RecursionError) as exc:
                    raise MCPProtocolError("MCP HTTP response was not JSON") from exc
                complete = type(value) is dict and "method" not in value
                return parse_rpc_response(value, request_id, private=operation is not None and operation.contaminated)
        except asyncio.CancelledError:
            if state.session_retired:
                raise MCPProtocolError("MCP HTTP session was retired") from None
            raise
        except MCPHTTPError as exc:
            if state.session_retired:
                raise MCPProtocolError("MCP HTTP session was retired") from None
            if exc.status_code != 404 or carried_session_id is None or payload["method"] == "initialize":
                raise
            retry = recover_session and state.response is None and not (operation and operation.contaminated)
            recovery = self._retire_session(forms, triggering_post=state, restart=retry)
            if not retry:
                raise
        finally:
            forms.ended(request_id, delivered_result=complete)
            state.response = None
            state.forms = None
        if recovery is not None:
            await asyncio.shield(recovery)
        if self._sealed or self._closed:
            raise _Sealed()
        return await self._send(payload, request_id, state, oauth_token, recover_session=False)

    async def _send_form_response(
        self, forms: FormConnection, session_id: str | None,
        token: MCPOAuthToken | None, payload: dict,
    ) -> None:
        if (forms is not self._forms or forms.closed or session_id != self._session_id
                or self._sealed or self._closed):
            raise MCPProtocolError("MCP form owner is no longer connected")
        headers, _ = self._auth_headers(token)
        headers.update({"accept": "application/json, text/event-stream", "content-type": "application/json"})
        if session_id is not None:
            headers["mcp-session-id"] = session_id
        if self.protocol_version is not None:
            headers["mcp-protocol-version"] = self.protocol_version
        async with self._client.stream(
            "POST", self.config.url, headers=headers, json=payload,
            timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False,
        ) as response:
            # The form job retires this generation on any failed reply. Do not
            # start recovery here: retirement first cancels the linked POSTs.
            # Never read or log the response body on this lane.
            if response.status_code != 202:
                raise MCPProtocolError("MCP form response was not acknowledged")

    def _new_form_connection(self, enabled: bool) -> FormConnection:
        forms = FormConnection(enabled, lambda: self._retire_session(forms))
        return forms

    async def _await_session_ready(self) -> None:
        recovery = self._session_recovery_task
        if self._session_needs_initialize and (recovery is None or recovery.done()):
            recovery = self._retire_session(self._forms)
        if recovery is not None:
            await asyncio.shield(recovery)

    def _retire_session(
        self, forms: FormConnection, *, triggering_post: _ActiveRequest | None = None,
        restart: bool = True,
    ) -> asyncio.Task[None] | None:
        """Retire all lanes of this exact generation before starting recovery."""
        recovery = self._session_recovery_task
        if forms is not self._forms:
            return recovery  # a late 404 may join recovery, but cannot start it
        if self._closed or self._sealed:
            return None
        forms.close()
        current = asyncio.current_task()
        for state in self._active_requests.values():
            if state is not triggering_post and state.forms is forms and state.task is not None:
                state.session_retired = True
                if state.task is not current:
                    state.task.cancel()
        self._session_needs_initialize = True
        if recovery is not None and not recovery.done():
            return recovery
        if not restart:
            # A failed retry retires the generation but does not start a loop.
            # The next caller can open a fresh generation.
            self._stop_task(self._notification_task)
            return None
        return self._start_session()

    def _start_session(self, *, notify: bool = True) -> asyncio.Task[None]:
        self._session_needs_initialize = True
        recovery = asyncio.create_task(self._open_session(notify=notify))
        recovery.add_done_callback(_consume_task_exception)
        self._session_recovery_task = recovery
        return recovery

    async def _open_session(self, *, notify: bool) -> None:
        listener = self._notification_task
        if listener is not None:
            self._stop_task(listener)
            # If seal stops recovery mid-join, leave the listener tracked for
            # close, without propagating a second cancel into its cleanup.
            await asyncio.wait({listener})
            _consume_task_exception(listener)
            self._notification_task = None
        if self._closed or self._sealed:
            return
        self._session_id = None
        self._notification_event_id = None
        self._forms = self._new_form_connection(False)
        await self._initialize_session()
        if self._closed or self._sealed:
            return
        self._session_needs_initialize = False
        self._notification_task = asyncio.create_task(self._listen_notifications())
        if notify and self._notification_sink is not None:
            self._notification_sink("notifications/tools/list_changed")

    async def _listen_notifications(self) -> None:
        delay = NOTIFICATION_RECONNECT_INITIAL_SECONDS
        while not (self._closed or self._sealed or self._session_needs_initialize):
            owner = None

            async def listen(token: MCPOAuthToken | None) -> bool:
                nonlocal owner
                owner = self._forms if self._session_id is not None else None
                return await self._listen_notification_stream(token)

            try:
                healthy = await self._with_auth(listen)
            except asyncio.CancelledError:
                raise
            except MCPHTTPError as exc:
                if exc.status_code == 404 and owner is not None:
                    if owner is not self._forms:
                        continue
                    # Recovery joins this task before opening the next GET.
                    self._retire_session(owner)
                    return
                if exc.status_code == 405:
                    return
                if exc.status_code not in {0, 408, 429} and exc.status_code < 500:
                    if self._failure_sink is not None:
                        self._failure_sink(str(exc))
                    return
                logger.debug("MCP HTTP notification stream ended", exc_info=True)
            except Exception as exc:  # noqa: BLE001 - report terminal stream failures
                if self._failure_sink is not None:
                    self._failure_sink(str(exc))
                return
            else:
                if healthy:
                    delay = NOTIFICATION_RECONNECT_INITIAL_SECONDS
            if self._closed or self._sealed:
                return
            await asyncio.sleep(delay)
            delay = min(delay * 2, NOTIFICATION_RECONNECT_MAX_SECONDS)

    async def _listen_notification_stream(
        self, oauth_token: MCPOAuthToken | None
    ) -> bool:
        session_id = self._session_id
        if session_id is None:
            return False
        last_event_id = self._notification_event_id
        extra_headers = {"mcp-session-id": session_id}
        if last_event_id:
            extra_headers["last-event-id"] = last_event_id
        forms = self._forms
        send = partial(self._send_form_response, forms, session_id, oauth_token)
        async with self._checked_stream(
            "GET",
            oauth_token,
            accept="text/event-stream",
            extra_headers=extra_headers,
            # A quiet stream is healthy: only connect and write are bounded.
            timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS, read=None),
        ) as response:
            if response.headers.get("mcp-session-id", session_id) != session_id:
                return False
            started = asyncio.get_running_loop().time()
            delivered = False
            events = _iter_sse_event_records(response, self._spill_store, self._limits)
            async with contextlib.aclosing(events):
                async for event in events:
                    if self._session_id != session_id or self._forms is not forms or forms.closed:
                        return delivered
                    if event.event_id and event.event_id == last_event_id:
                        continue
                    delivered = True
                    if event.event_id is not None:
                        last_event_id = event.event_id
                        self._notification_event_id = event.event_id
                    # GET has no tools/call parent under MCP 2025-06-18.
                    if not forms.dispatch(event.value, send, wire_bytes=event.wire_bytes):
                        _dispatch_sse_notification(event.value, self._notification_sink)
            return delivered or (
                asyncio.get_running_loop().time() - started
                >= NOTIFICATION_STREAM_HEALTHY_SECONDS
            )

    async def _send_notification(
        self,
        method: str,
        params: Mapping[str, object],
        *,
        recover_session: bool = True,
    ) -> None:
        if recover_session:
            await self._await_session_ready()
        await self._with_auth(
            lambda token: self._send_notification_raw(method, params, token)
        )

    async def _send_notification_raw(
        self,
        method: str,
        params: Mapping[str, object],
        oauth_token: MCPOAuthToken | None,
    ) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": dict(params)}
        async with self._checked_stream(
            "POST",
            oauth_token,
            accept="application/json, text/event-stream",
            content_type="application/json",
            json=payload,
        ):
            pass

    def _auth_headers(
        self, oauth_token: MCPOAuthToken | None
    ) -> tuple[dict[str, str], list[str]]:
        """Return the request headers and every secret they carry, for redaction."""
        secrets: list[str] = []

        def resolve(value: str) -> str:
            def replace(match: re.Match[str]) -> str:
                variable = match.group(1)
                try:
                    resolved = mcp_env_reference(variable, self.config.project_env_passthrough)
                except ValueError as exc:
                    raise MCPHTTPError(0, str(exc)) from None
                if resolved is None:
                    raise MCPHTTPError(
                        0, f"missing environment variable for MCP header: {variable}"
                    )
                secrets.append(resolved)
                return resolved

            return _ENV_PATTERN.sub(replace, value)

        headers = {name: resolve(value) for name, value in self.config.headers.items()}
        secrets.extend(headers.values())
        if self.config.auth_type == "bearer" and self.config.auth_token is not None:
            headers["authorization"] = f"Bearer {self.config.auth_token}"
            secrets.append(self.config.auth_token)
        elif self.config.auth_type == "oauth" and oauth_token is not None:
            scheme = oauth_token.token_type
            if scheme.casefold() == "bearer":
                scheme = "Bearer"
            headers["authorization"] = f"{scheme} {oauth_token.access_token}"
            secrets.append(oauth_token.access_token)
        return headers, secrets


def _redact(message: str, *, secrets: list[str]) -> str:
    # longest first, so a secret that contains another is masked whole
    for secret in sorted(secrets, key=len, reverse=True):
        if secret:
            message = message.replace(secret, "[redacted]")
    return message


async def _drain_pages(
    request,
    method: str,
    parser,
    label: str,
    *,
    abort_signal: AbortSignal | None = None,
) -> list:
    if abort_signal is not None:
        request = partial(request, abort_signal=abort_signal)
    return await drain_pages(
        request,
        method,
        parser,
        label,
        max_pages=MAX_LIST_PAGES,
        max_items=MAX_LIST_ITEMS,
    )


async def _read_json_body(
    response: httpx.Response,
    spill_store: SpillStore,
    limits: MCPCallLimits,
) -> object:
    """Read decoded JSON bytes with a hard aggregate cap."""
    envelope = MCPCallEnvelope(limits, spill_store)
    try:
        async for chunk in response.aiter_bytes(chunk_size=65_536):
            await envelope.append(chunk)
        return await envelope.finish_json()
    finally:
        await envelope.close()


async def _response_detail(response: httpx.Response) -> str:
    body = await _read_capped_bytes(response, MAX_ERROR_DETAIL_BYTES)
    try:
        value = json.loads(body)
    except ValueError:
        return body.decode(errors="replace")[:1024]
    if type(value) is dict:
        error = value.get("error")
        if type(error) is dict and type(error.get("message")) is str:
            return error["message"]
        message = value.get("message")
        if type(message) is str:
            return message
    return str(value)


async def _read_capped_bytes(response: httpx.Response, cap: int) -> bytes:
    """Read at most ``cap`` bytes from a response, discarding the rest."""

    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        remaining = cap - total
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            total = cap
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


async def _read_sse_response(
    response: httpx.Response,
    request_id: int,
    spill_store: SpillStore,
    limits: MCPCallLimits,
    notification_sink: Callable[[str], None] | None = None,
    *,
    dispatch: Callable[[_SSEEvent], bool] | None = None,
    on_result: Callable[[], bool] | None = None,
) -> dict[str, object]:
    async with contextlib.aclosing(_iter_sse_event_records(response, spill_store, limits, aggregate_call=True)) as events:
        async for event in events:
            if dispatch is not None and dispatch(event):
                continue
            value = event.value
            if (type(value) is dict and "method" not in value
                    and type(value.get("id")) is int and value["id"] == request_id):
                return parse_rpc_response(value, request_id, private=on_result is not None and on_result())
            _dispatch_sse_notification(value, notification_sink)
    raise MCPProtocolError("MCP SSE response ended before the result")


def _dispatch_sse_notification(
    value: object, notification_sink: Callable[[str], None] | None
) -> None:
    if type(value) is not dict or "id" in value or type(value.get("method")) is not str:
        return
    method = value["method"]
    if notification_sink is not None:
        notification_sink(method)


@dataclass(frozen=True)
class _SSEEvent:
    value: object
    event_id: bytes | None
    wire_bytes: int


async def _iter_sse_events(
    response: httpx.Response,
    spill_store: SpillStore,
    limits: MCPCallLimits,
    *,
    aggregate_call: bool = False,
) -> AsyncIterator[object]:
    async for event in _iter_sse_event_records(
        response, spill_store, limits, aggregate_call=aggregate_call
    ):
        yield event.value


async def _iter_sse_event_records(
    response: httpx.Response,
    spill_store: SpillStore,
    limits: MCPCallLimits,
    *,
    aggregate_call: bool = False,
) -> AsyncIterator[_SSEEvent]:
    """Parse SSE JSON events without materializing oversized fields."""

    envelope = MCPCallEnvelope(limits, spill_store)
    has_data_line = False
    event_id: bytes | None = None
    event_wire_bytes = 0
    call_wire_bytes = 0

    def charge(byte_count: int) -> None:
        nonlocal event_wire_bytes, call_wire_bytes
        event_wire_bytes += byte_count
        if event_wire_bytes > limits.max_wire_bytes:
            raise MCPWireLimitError(
                "MCP HTTP notification event exceeded the "
                f"{_format_wire_limit(limits.max_wire_bytes)} response limit"
            )
        if aggregate_call:
            call_wire_bytes += byte_count
            if call_wire_bytes > limits.max_wire_bytes:
                raise MCPWireLimitError

    async def append_data(data: bytes, *, start_line: bool = False) -> None:
        nonlocal has_data_line
        if start_line:
            if has_data_line:
                await envelope.append(b"\n")
            has_data_line = True
        if data:
            await envelope.append(data)

    async def parse_event() -> _SSEEvent:
        nonlocal envelope, event_id, has_data_line
        try:
            value = await envelope.finish_json()
        except ValueError:
            # A call result must parse; a non-JSON notification frame (a ping) is skipped.
            if aggregate_call:
                raise MCPProtocolError("Invalid MCP SSE JSON event") from None
            logger.debug("MCP HTTP notification stream: skipped a non-JSON event")
            value = None
        await envelope.close()
        parsed = _SSEEvent(value, event_id, envelope.total)
        envelope = MCPCallEnvelope(limits, spill_store)
        has_data_line = False
        event_id = None
        return parsed

    line_prefix = bytearray()
    line_is_data = False
    line_is_id = False
    line_ignored = False
    stripping_whitespace = True
    id_value = bytearray()
    id_valid = True
    id_at_start = True

    async def feed_data(data: bytes) -> None:
        nonlocal stripping_whitespace
        if stripping_whitespace:
            offset = 0
            while offset < len(data) and chr(data[offset]).isspace():
                offset += 1
            data = data[offset:]
            if data:
                stripping_whitespace = False
        await append_data(data)

    def feed_id(data: bytes) -> None:
        nonlocal id_at_start, id_valid
        if id_at_start and data:
            id_at_start = False
            if data.startswith(b" "):
                data = data[1:]
        if b"\x00" in data or len(id_value) + len(data) > MAX_SSE_EVENT_ID_BYTES:
            id_valid = False
            return
        if id_valid:
            id_value.extend(data)

    async def feed_line(data: bytes, *, end_line: bool) -> bool:
        nonlocal event_id, line_is_data, line_is_id, line_ignored
        nonlocal stripping_whitespace
        if not line_is_data and not line_is_id and not line_ignored:
            needed = 5 - len(line_prefix)
            line_prefix.extend(data[:needed])
            data = data[needed:]
            if len(line_prefix) >= 3 and line_prefix[:3] == b"id:":
                line_is_id = True
                data = bytes(line_prefix[3:]) + data
                line_prefix.clear()
            elif len(line_prefix) == 5:
                if line_prefix == b"data:":
                    line_is_data = True
                    stripping_whitespace = True
                    await append_data(b"", start_line=True)
                else:
                    line_ignored = True
        if line_is_data:
            await feed_data(data)
        elif line_is_id:
            feed_id(data)
        if not end_line:
            return False
        if line_is_id and id_valid:
            try:
                id_value.decode("utf-8")
            except UnicodeDecodeError:
                pass
            else:
                event_id = bytes(id_value)
        return (
            not line_is_data and not line_is_id and not line_ignored and not line_prefix
        )

    def reset_line() -> None:
        nonlocal id_at_start, id_valid, line_is_data, line_is_id, line_ignored
        nonlocal stripping_whitespace
        line_prefix.clear()
        line_is_data = False
        line_is_id = False
        line_ignored = False
        stripping_whitespace = True
        id_value.clear()
        id_valid = True
        id_at_start = True

    pending_cr = False
    pending_blank = False

    try:
        chunks = response.aiter_bytes()
        async for raw_chunk in chunks:
            for offset in range(0, len(raw_chunk), 65_536):
                window = raw_chunk[offset : offset + 65_536]
                position = 0
                if pending_cr:
                    pending_cr = False
                    if window.startswith(b"\n"):
                        charge(1)
                        position = 1
                    if pending_blank:
                        pending_blank = False
                        if has_data_line:
                            yield await parse_event()
                        event_wire_bytes = 0
                while position < len(window):
                    cr = window.find(b"\r", position)
                    lf = window.find(b"\n", position)
                    delimiters = [index for index in (cr, lf) if index >= 0]
                    if not delimiters:
                        charge(len(window) - position)
                        await feed_line(window[position:], end_line=False)
                        break
                    delimiter = min(delimiters)
                    next_position = delimiter + 1
                    if window[delimiter] == 13:
                        if next_position < len(window) and window[next_position] == 10:
                            next_position += 1
                        elif next_position == len(window):
                            pending_cr = True
                    charge(next_position - position)
                    blank = await feed_line(window[position:delimiter], end_line=True)
                    reset_line()
                    position = next_position
                    if blank:
                        if pending_cr:
                            pending_blank = True
                        else:
                            if has_data_line:
                                yield await parse_event()
                            event_wire_bytes = 0
        if pending_blank:
            if has_data_line:
                yield await parse_event()
            event_wire_bytes = 0
        if line_prefix or line_is_data or line_is_id or line_ignored:
            await feed_line(b"", end_line=True)
        if has_data_line:
            yield await parse_event()
    finally:
        await envelope.close()


__all__ = ["StreamableHTTPMCPClient"]
