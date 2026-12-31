"""Shared async transport cleanup and exception precedence."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, ClassVar, TypeVar
from uuid import uuid4

import httpx

from ..accounts.store import AccountCredentials, refresh_client_borrow
from ..codex import CODEX_API_URL
from ..core.http_privacy import UpstreamResponse
from ..runtime._async_close import (
    CloseFailureReporter,
    CloseOutcome,
    close_transport_resources,
    is_control_exception,
    merge_exception,
)
from ..runtime._async_close import (
    cleanup_failure_context as _cleanup_failure_context,
)
from ..runtime._async_close import (
    report_loop_cleanup_failure as _report_loop_cleanup_failure,
)
from ..runtime._async_close import (
    retain_background_closes as _retain_background_closes,
)
from ..runtime.offload import JoinedLifetime
from ..telemetry.attempt_output import (
    AttemptOutput,
    bind_transport_output,
    finish_output,
    finish_provider_output,
    observe_record,
    reject_sse_text,
)
from ..telemetry.final_body import observe_final_body
from .must_complete_close import MustCompleteClose, task_is_cancelling
from .stream_attempt import report_transport_activity
from .stream_diagnostics import StreamDiagnostics

ErrorT = TypeVar("ErrorT", bound=RuntimeError)
DEFAULT_STREAM_STALL_SECONDS = 90.0  # Transport idle, including missing keepalives.
# Long hidden reasoning is normal; diagnostics will let us safely tighten this later.
MODEL_PROGRESS_STALL_SECONDS = 15 * 60.0
DEFAULT_STREAM_STALL_RETRIES = 2
_BACKGROUND_CLEANUP_REPORT_TASKS: set[asyncio.Task[object]] = set()
_MAX_BACKGROUND_CLEANUP_REPORTS = 16
_dropped_cleanup_reports = 0
# how long a lease close waits for open borrows before it closes the client anyway
LEASE_DRAIN_BOUND = 30.0


async def _report_cleanup_failure(
    error: BaseException,
    *,
    stage: str,
    index: int,
    primary_exception: BaseException | None = None,
    diagnostics_path: Path | None = None,
    provider: str = "provider",
    local_effects: ProviderLocalEffects | None = None,
) -> None:
    if diagnostics_path is None:
        _report_loop_cleanup_failure(
            error,
            stage=stage,
            index=index,
            primary_exception=primary_exception,
        )
        return
    context = _cleanup_failure_context(
        error,
        stage=stage,
        index=index,
        primary_exception=primary_exception,
    )

    def start_write() -> Awaitable[None]:
        return StreamDiagnostics.record_cleanup_failure(
            diagnostics_path,
            provider=provider,
            stage=stage,
            index=index,
            exception_type=str(context["exception_type"]),
            primary_outcome=str(context["primary_outcome"]),
        )

    try:
        if local_effects is None:
            await start_write()
        else:
            await local_effects.run_coroutine(start_write)
    except LocalEffectClosedError:
        return
    except BaseException as diagnostic_error:
        if is_control_exception(diagnostic_error):
            raise merge_exception(primary_exception, diagnostic_error)
        _report_loop_cleanup_failure(
            diagnostic_error,
            stage=f"{stage}_diagnostic",
            index=index,
            primary_exception=primary_exception,
        )


def _schedule_cleanup_failure(
    error: BaseException,
    *,
    stage: str,
    index: int,
    primary_exception: BaseException | None,
    diagnostics_path: Path | None,
    provider: str,
    local_effects: ProviderLocalEffects | None = None,
) -> None:
    global _dropped_cleanup_reports
    if diagnostics_path is None:
        _report_loop_cleanup_failure(
            error,
            stage=stage,
            index=index,
            primary_exception=primary_exception,
        )
        return
    if local_effects is not None and local_effects.sealed:
        return
    if len(_BACKGROUND_CLEANUP_REPORT_TASKS) >= _MAX_BACKGROUND_CLEANUP_REPORTS:
        _dropped_cleanup_reports += 1
        _report_loop_cleanup_failure(
            RuntimeError(),
            stage=f"{stage}_diagnostic_dropped",
            index=_dropped_cleanup_reports,
            primary_exception=primary_exception,
        )
        return

    def start_report() -> Awaitable[None]:
        return _report_cleanup_failure(
            error,
            stage=stage,
            index=index,
            primary_exception=primary_exception,
            diagnostics_path=diagnostics_path,
            provider=provider,
        )

    if local_effects is not None:
        task = local_effects.schedule(start_report)
        if task is None:
            return
    else:
        task = asyncio.create_task(start_report())
        _retain_background_closes((task,), None)
    _BACKGROUND_CLEANUP_REPORT_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_CLEANUP_REPORT_TASKS.discard)


# no provider window is longer than a year; a larger Retry-After is a bad header, not a wait
_MAX_RETRY_AFTER_SECONDS = 366 * 86400.0


def retry_after_seconds(headers: Mapping[str, str] | None) -> float | None:
    if headers is None:
        return None
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return parsed if 0 <= parsed <= _MAX_RETRY_AFTER_SECONDS else None


class SSEEventAccumulator[ErrorT: RuntimeError]:
    """Accumulate one JSON SSE event while preserving provider error types."""

    __slots__ = ("data", "error_type", "event", "observation", "provider")

    def __init__(self, provider: str, error_type: type[ErrorT],
                 observation: AttemptOutput | None = None) -> None:
        self.provider = provider
        self.observation = observation
        self.error_type = error_type
        self.event = "message"
        self.data: list[str] = []

    def feed(self, line: str) -> tuple[str, dict[str, Any]] | None:
        if not line:
            return self.finish()
        if line.startswith(":"):
            return None
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            self.event = value
        elif field == "data":
            self.data.append(value)
        return None

    def finish(self, *, eof: bool = False) -> tuple[str, dict[str, Any]] | None:
        if not self.data:
            self.event = "message"
            return None
        event = self.event
        value = "\n".join(self.data)
        self.event = "message"
        self.data = []
        if value == "[DONE]":
            return event, {"type": "done"}
        try:
            payload = json.loads(value)
        except (json.JSONDecodeError, TypeError) as exc:
            reject_sse_text(self.observation, value, eof=eof)
            raise self.error_type(f"{self.provider} returned invalid SSE JSON") from exc
        if not isinstance(payload, dict):
            observe_record(self.observation, "rejected", {"event": event, "payload": payload})
            raise self.error_type(f"{self.provider} SSE payload is not an object")
        return event, payload


class LocalEffectClosedError(RuntimeError):
    """Refuse to start a new provider-local write after close sealed admission."""


class ProviderLocalEffects:
    """Own started provider-local writes through cancellation and close.

    New writes are refused once close seals admission; any write already
    started is joined through waiter cancellation and again on close so it
    cannot outlive the owning backend or role claim.
    """

    __slots__ = ("_close_task", "_effects", "_name", "_sealed")

    def __init__(self, name: str = "provider local effect") -> None:
        self._name = name
        self._effects: set[asyncio.Task[Any]] = set()
        self._sealed = False
        self._close_task: asyncio.Task[None] | None = None

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def active_count(self) -> int:
        return len(self._effects)

    def _track[R](self, task: asyncio.Task[R]) -> asyncio.Task[R]:
        self._effects.add(task)
        task.add_done_callback(self._effects.discard)
        return task

    async def run[**P, R](
        self, call: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        return await self.run_coroutine(
            lambda: asyncio.to_thread(call, *args, **kwargs)
        )

    async def run_coroutine[R](
        self, start: Callable[[], Awaitable[R]]
    ) -> R:
        if self._sealed:
            raise LocalEffectClosedError(f"{self._name} owner is closed")
        task = self._track(asyncio.create_task(start()))
        lifetime = JoinedLifetime()
        await lifetime.join(self._name, task)
        lifetime.finish()
        return task.result()

    def schedule[R](
        self, start: Callable[[], Awaitable[R]]
    ) -> asyncio.Task[R] | None:
        if self._sealed:
            return None
        task = self._track(asyncio.create_task(start()))
        task.add_done_callback(self._consume_scheduled_exception)
        return task

    @staticmethod
    def _consume_scheduled_exception(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is None or is_control_exception(error):
            return
        _report_loop_cleanup_failure(error, stage="provider_local_effect", index=0)

    async def close(self) -> None:
        self._sealed = True
        if not self._effects and self._close_task is None:
            return
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._drain(tuple(self._effects)))
        lifetime = JoinedLifetime()
        await lifetime.join(f"{self._name} close", self._close_task)
        lifetime.finish()

    @staticmethod
    async def _drain(pending: tuple[asyncio.Task[Any], ...]) -> None:
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


class HTTPClientLease:
    """Own one completion client and drain active borrows before closing it."""

    __slots__ = (
        "_background_reporter_registered",
        "_borrowers",
        "_close",
        "_drained",
        "_local_effects",
        "_retired",
        "client",
        "connection_setup_count",
        "owned",
    )

    def __init__(
        self, configured: httpx.AsyncClient | None, *, timeout: object = None, trust_env: bool = True
    ) -> None:
        self.owned = configured is None
        self.client = configured or httpx.AsyncClient(timeout=timeout, trust_env=trust_env)
        self.connection_setup_count = int(self.owned)
        self._borrowers: Counter[str] = Counter()
        self._background_reporter_registered = False
        self._close = MustCompleteClose(
            "http client", LEASE_DRAIN_BOUND, self._open_borrows
        )
        self._drained = asyncio.Event()
        self._drained.set()
        self._local_effects = ProviderLocalEffects("provider local effect")
        self._retired = False

    @property
    def _active_borrows(self) -> int:
        return self._borrowers.total()

    @contextlib.asynccontextmanager
    async def borrow(self, borrower: str) -> AsyncIterator[httpx.AsyncClient]:
        if self._retired:
            raise RuntimeError("completion backend is retired")
        self._borrowers[borrower] += 1
        self._drained.clear()
        try:
            yield self.client
        finally:
            self._borrowers[borrower] -= 1
            if not +self._borrowers:
                self._borrowers.clear()
                self._drained.set()

    def retire(self) -> None:
        self._retired = True

    def _open_borrows(self) -> str:
        names = ", ".join(sorted(+self._borrowers))
        return f"borrows still open: {names}" if names else ""

    async def _close_owned(self) -> None:
        try:
            # test-contract: seam the close owner bounds this drain
            await self._drained.wait()
        finally:
            # the drain ended or the owner's bound cancelled it: close the
            # client either way (the owner names any borrow that never ended).
            if self.owned:
                await self.client.aclose()

    def start_close(self) -> None:
        self.retire()
        self._close.start(self._close_owned)

    async def run_local_effect[**P, R](
        self, call: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """Run one provider-local persistent write owned through cancellation and close."""
        return await self._local_effects.run(call, *args, **kwargs)

    async def close_local_effects(self) -> None:
        """Seal local-write admission and join every already-started write."""
        await self._local_effects.close()

    async def aclose(
        self, report_failure: CloseFailureReporter | None = None
    ) -> None:
        self.start_close()
        assert self._close.task is not None
        try:
            await self._close.wait()
        except asyncio.CancelledError:
            if report_failure is not None and not self._background_reporter_registered:
                self._background_reporter_registered = True
                _retain_background_closes((self._close.task,), report_failure)
            raise
        finally:
            await self._local_effects.close()

    async def aclose_owner(
        self, *, report_failure: CloseFailureReporter | None = None
    ) -> CloseOutcome:
        """Close the transport lease, then seal and join started local writes."""
        self.start_close()
        try:
            return await close_transport_resources(
                self.aclose(report_failure), report_failure=report_failure
            )
        finally:
            await self._local_effects.close()

    async def close_after_network(self) -> None:
        """Close transport after the caller drains network, not logical publication."""
        self.start_close()
        self._close.abort()
        try:
            await self._close.wait()
        finally:
            await self._local_effects.close()

    async def refresh(
        self, refresh_token: Callable[[httpx.AsyncClient], Awaitable[str]]
    ) -> str:
        async with self.borrow("token refresh"):
            return await self.turn_token(refresh_token)

    async def turn_token(
        self, get_token: Callable[[httpx.AsyncClient], Awaitable[str]]
    ) -> str:
        """Acquire a token during a caller borrow, with a separate borrow for OAuth."""
        with refresh_client_borrow(self.client, self.borrow("OAuth refresh")):
            return await get_token(self.client)


def http_error_detail(body: bytes) -> Mapping[str, Any] | None:
    """Return structured HTTP error detail, never lossy display text."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    detail = payload.get("error") if isinstance(payload, Mapping) else None
    return detail if isinstance(detail, Mapping) else None


HTTP_ERROR_BODY_LIMIT = 8192


async def build_response_error[ErrorT: RuntimeError](
    response: httpx.Response,
    build: Callable[[int, bytes, Mapping[str, str]], ErrorT],
    limit: int = HTTP_ERROR_BODY_LIMIT,
) -> ErrorT:
    """Build a provider error from a bounded streaming response body."""

    body = bytearray()
    async for chunk in response.aiter_bytes():
        report_transport_activity()
        body.extend(chunk[: limit - len(body)])
        if len(body) >= limit:
            break
    return build(response.status_code, bytes(body), response.headers)


class StreamProgressDiagnostics:
    """Measure decoded model gaps without owning any deadline."""

    __slots__ = ("last_at", "max_gap_s")

    _NON_PROGRESS_EVENTS: ClassVar[frozenset[str]] = frozenset(
        {"keepalive", "ping", "response.in_progress", "response.metadata"}
    )

    def __init__(self) -> None:
        self.last_at = time.monotonic()
        self.max_gap_s = 0.0

    def observe(self, record: tuple[str, dict[str, Any]]) -> None:
        event, payload = record
        if payload.get("type", event) not in self._NON_PROGRESS_EVENTS:
            now = time.monotonic()
            self.max_gap_s = max(self.max_gap_s, now - self.last_at)
            self.last_at = now

    def maximum_gap_s(self) -> float:
        return max(self.max_gap_s, time.monotonic() - self.last_at)


async def sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Report wire activity even when no complete SSE record is ready."""
    async for line in response.aiter_lines():
        report_transport_activity()
        yield line








def request_error[ErrorT: RuntimeError](
    cause: httpx.HTTPError, error_type: type[ErrorT]
) -> ErrorT:
    error = error_type("request failed")
    error.__cause__ = cause
    return error



async def _close_response(
    close: Awaitable[object],
    response: object,
    client: object,
    aborted: bool,
    report_failure: Callable[[BaseException], None],
) -> object:
    """Close a response; an aborted or cut close also releases its connection.

    An abort cancels the stream again while httpcore closes it, and that cut
    close can leave the response's pooled connection ACTIVE with nobody
    using it: its socket stays open (the provider keeps generating) and the
    pool keeps the slot until the client closes. A close that ends while its
    connection is still ACTIVE therefore closes that connection; the pool
    then removes it at its next request.
    """
    cut = True
    try:
        result = await close
        cut = False
        return result
    finally:
        if aborted or cut:
            _release_connection(client, response, report_failure)


def _release_connection(
    client: object, response: object, report_failure: Callable[[BaseException], None]
) -> None:
    """Close an ACTIVE connection the response left behind; nobody waits for it.

    Only an aborted or cut close calls this, and such a close never makes the
    connection idle, so an ACTIVE connection here is still this response's
    own: no other request can hold it.
    """
    connection = _pooled_connection(client, response)
    if connection is not None and not (connection.is_idle() or connection.is_closed()):
        _retain_background_closes(
            (asyncio.ensure_future(connection.aclose()),),
            lambda _index, error: report_failure(error),
        )


def _pooled_connection(client: object, response: object) -> Any:
    """Return the httpcore pool connection that carries ``response``, if any.

    httpx exposes no public path from a response to its pool connection. This
    reads httpx's ``_transport_for_url`` and ``AsyncHTTPTransport._pool`` and
    httpcore's ``AsyncHTTPConnection._connection._network_stream`` (pinned in
    pyproject.toml; tests/test_ollama.py fails if they move), then uses only
    the public connection interface. An HTTP/2 connection carries other
    streams too, so only an HTTP/1.1 connection qualifies.
    """
    if getattr(response, "http_version", None) != "HTTP/1.1":
        return None
    extensions = getattr(response, "extensions", None)
    network = extensions.get("network_stream") if isinstance(extensions, Mapping) else None
    transport_for_url = getattr(client, "_transport_for_url", None)
    if network is None or transport_for_url is None:
        return None
    pool = getattr(transport_for_url(response.request.url), "_pool", None)  # type: ignore[attr-defined]
    for connection in getattr(pool, "connections", ()):
        carried = getattr(getattr(connection, "_connection", None), "_network_stream", None)
        if carried is network:
            return connection
    return None


async def cleanup_transport[ErrorT: RuntimeError](
    *,
    stream_context: object | None,
    response: object | None,
    client: object,
    owns_client: bool,
    primary_exception: BaseException | None,
    http_error_type: type[ErrorT],
    diagnostics_path: Path | None = None,
    provider: str = "provider",
    lease: HTTPClientLease | None = None,
) -> BaseException | None:
    """Close one request while preserving and diagnosing its primary outcome."""

    local_effects = lease._local_effects if lease is not None else None
    closes: list[Awaitable[object]] = []
    resources: list[str] = []
    if response is not None and stream_context is not None:
        closes.append(
            _close_response(
                stream_context.__aexit__(  # type: ignore[attr-defined]
                    type(primary_exception) if primary_exception else None,
                    primary_exception,
                    primary_exception.__traceback__ if primary_exception else None,
                ),
                response,
                client,
                primary_exception is not None and is_control_exception(primary_exception),
                lambda error: schedule_failure(0, error),
            )
        )
        resources.append("response")
    if owns_client:
        closes.append(client.aclose())  # type: ignore[attr-defined]
        resources.append("client")

    def schedule_failure(index: int, error: BaseException) -> None:
        diagnostic_error = (
            request_error(error, http_error_type)
            if isinstance(error, httpx.HTTPError)
            else error
        )
        _schedule_cleanup_failure(
            diagnostic_error,
            stage=resources[index],
            index=index,
            primary_exception=primary_exception,
            diagnostics_path=diagnostics_path,
            provider=provider,
            local_effects=local_effects,
        )

    try:
        outcome = await close_transport_resources(
            *closes, report_failure=schedule_failure
        )
    except asyncio.CancelledError as exc:
        raise merge_exception(primary_exception, exc)
    for failure in outcome.failures:
        if is_control_exception(failure.error):
            primary_exception = merge_exception(primary_exception, failure.error)
        else:
            diagnostic_error = (
                request_error(failure.error, http_error_type)
                if isinstance(failure.error, httpx.HTTPError)
                else failure.error
            )
            await _report_cleanup_failure(
                diagnostic_error,
                stage=resources[failure.index],
                index=failure.index,
                primary_exception=primary_exception,
                diagnostics_path=diagnostics_path,
                provider=provider,
                local_effects=local_effects,
            )
    if task_is_cancelling():
        primary_exception = merge_exception(primary_exception, asyncio.CancelledError())
    if isinstance(primary_exception, asyncio.CancelledError):
        raise primary_exception
    return primary_exception


CODEX_STREAM_BYTES = 64 * 1024 * 1024
_CODEX_AUTH = {401, 403}
_CODEX_TRANSIENT = {408, 429, 500, 502, 503, 504}
_CODEX_STATUSES = {400, 409} | _CODEX_AUTH | _CODEX_TRANSIENT


class CodexResponseRejected(ValueError):
    """The raw response did not satisfy the closed upstream envelope."""


def _codex_response_headers_valid(response: httpx.Response) -> bool:
    fields = {key: response.headers.get_list(key) for key in (
        "Content-Type", "Content-Encoding", "Content-Length", "Transfer-Encoding", "Retry-After",
    )}
    if fields["Content-Encoding"] or any(len(values) > 1 for values in fields.values()):
        return False
    length, transfer = fields["Content-Length"], fields["Transfer-Encoding"]
    if length and (not length[0].isascii() or not length[0].isdecimal() or len(length[0]) > 8 or int(length[0]) > CODEX_STREAM_BYTES):
        return False
    if (length and transfer) or (response.http_version == "HTTP/1.1" and not (length or transfer)):
        return False
    if transfer and transfer[0].lower() != "chunked":
        return False
    if response.status_code != 200:
        return response.status_code in _CODEX_STATUSES
    media = response.headers.get("content-type", "").lower().split(";")
    return media[0].strip() == "text/event-stream" and [x.strip() for x in media[1:]] in ([], ["charset=utf-8"])


class CodexResponsesTransport:
    """Build the one raw Responses exchange shared by Codex callers."""

    @staticmethod
    @contextlib.asynccontextmanager
    async def stream(
        client: httpx.AsyncClient, url: str, headers: Mapping[str, str], session_id: str, payload: bytes,
        *, header_timeout: float | None = None,
        endpoint_class: str = "responses",
        serializer_version: str = "codex-responses-v1",
        model: str | None = None,
        observe_attempt: Callable[[AttemptOutput | None], None] | None = None,
    ) -> AsyncIterator[httpx.Response]:
        # Build the request directly: client defaults, cookies and auth are not part of Responses.
        request = httpx.Request("POST", url, headers={**headers, "session-id": session_id}, content=payload)
        observation = observe_final_body(
            payload,
            endpoint_class=endpoint_class,
            serializer_version=serializer_version,
            adapter="codex-responses", provider="codex", model=model,
        )
        observation = bind_transport_output(observation, observe_attempt)
        primary = None
        try:
            async with asyncio.timeout(header_timeout):
                response = await client.send(request, auth=None, stream=True, follow_redirects=False)
            try:
                yield response
            finally:
                await response.aclose()
        except BaseException as exc:
            primary = exc
            raise
        finally:
            finish_provider_output(observation, primary, completed=primary is None)

    @staticmethod
    async def passthrough(
        client: httpx.AsyncClient, credentials: AccountCredentials,
        borrow: AbstractAsyncContextManager[httpx.AsyncClient], payload: bytes,
        consume: Callable[[httpx.Response, AttemptOutput | None], Awaitable[None]], closing: Callable[[], bool],
    ) -> int | None:
        """Consume a successful raw stream once, or return a closed final HTTP status."""
        if closing():
            return None
        async with asyncio.timeout(1800):
            attempt = await credentials.access_existing_attempt(client, borrow)
            session = str(uuid4())
            for retried in (False, True):
                if closing():
                    return None
                status = None
                observation: AttemptOutput | None = None
                terminal = "transport_error"

                def bind_observation(value: AttemptOutput | None) -> None:
                    nonlocal observation
                    observation = value

                try:
                    async with CodexResponsesTransport.stream(
                        client, CODEX_API_URL, credentials.auth_headers(attempt.token), session, payload,
                        header_timeout=30,
                        endpoint_class="raw_proxy",
                        serializer_version="codex-raw-proxy-v1",
                        observe_attempt=bind_observation,
                    ) as response:
                        status = response.status_code
                        if not _codex_response_headers_valid(response):
                            terminal = "header_rejected"
                            raise CodexResponseRejected
                        if status == 200:
                            await consume(response, observation)
                            terminal = "success"
                            return None
                        if retried or closing() or status not in (_CODEX_TRANSIENT | _CODEX_AUTH):
                            if not response.is_stream_consumed:
                                async for _ in response.aiter_raw(chunk_size=65_536):
                                    break
                            terminal = "upstream_status"
                            return status
                        terminal = "auth_replay" if status in _CODEX_AUTH else "transient_replay"
                except asyncio.CancelledError:
                    terminal = "cancelled"
                    raise
                except Exception as exc:
                    if status is not None:
                        exc.upstream_response = UpstreamResponse(status)
                    elif isinstance(exc, httpx.ConnectError) and not (retried or closing()):
                        terminal = "connect_replay"
                        continue
                    raise
                finally:
                    finish_output(observation, terminal)
                if status in _CODEX_AUTH and not closing():
                    attempt = await credentials.refresh_existing_attempt(client, borrow, attempt.generation)
        return None
