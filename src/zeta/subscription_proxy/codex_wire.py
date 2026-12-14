"""One generation-fenced raw Responses exchange for a bound proxy account."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from uuid import uuid4

import httpx

from ..accounts import AccountError
from ..accounts.store import AccountCredentialLockTimeoutError, AccountCredentials
from ..codex import CodexAuthError
from ..core.http_privacy import UpstreamResponse, response_from_error
from ..providers.transport import (
    CodexResponseRejected,
    CodexResponsesTransport,
    HTTPClientLease,
)
from ..telemetry.final_body import (
    current_capture_home,
    current_logical_call,
    logical_call_scope,
    process_generation,
)
from ..telemetry.owner import ProxyOwner
from ..telemetry.recorder import ObservationRecorder
from .errors import Reason, record_failure
from .responses import InvalidResponses, validated_sse

_ERRORS = {
    "invalid_request": (400, "Invalid Responses request."),
    "local_auth": (401, "Local authentication failed."),
    "account_auth": (401, "Codex account authentication failed."),
    "account_not_found": (404, "Codex account was not found."),
    "profile_mismatch": (409, "Codex account profile does not match."),
    "request_too_large": (413, "Responses request is too large."),
    "busy": (429, "Subscription proxy is busy."),
    "local_failure": (500, "Subscription proxy failed."),
    "bad_upstream": (502, "Codex response was invalid."),
    "upstream_unavailable": (503, "Codex service is unavailable."),
    "upstream_timeout": (504, "Codex request timed out."),
}
_UPSTREAM = {
    400: "invalid_request", 401: "account_auth", 403: "account_auth", 408: "upstream_timeout",
    409: "profile_mismatch", 429: "busy", 500: "upstream_unavailable", 502: "upstream_unavailable",
    503: "upstream_unavailable", 504: "upstream_timeout",
}


async def send_error(writer: asyncio.StreamWriter, code: str) -> None:
    status, text = _ERRORS[code]
    body = f'{{"error":{{"code":"{code}","message":"{text}"}}}}\n'.encode("ascii")
    headers = (
        f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(headers + body)
    async with asyncio.timeout(5):
        await writer.drain()


class CodexWire:
    def __init__(
        self,
        credentials: AccountCredentials,
        *,
        _client: httpx.AsyncClient | None = None,
        capture_home: Path | None = None,
        capture_socket_path: Path | None = None,
    ) -> None:
        self._credentials = credentials
        self._lease = HTTPClientLease(_client, timeout=httpx.Timeout(60, connect=10), trust_env=False)
        self._capture_home = capture_home
        self._capture_socket_path = capture_socket_path

    async def close_after_network(self) -> None:
        await self._lease.close_after_network()

    async def exchange(
        self,
        payload: bytes,
        writer: asyncio.StreamWriter,
        closing: Callable[[], bool],
        *,
        request_id: str | None = None,
    ) -> None:
        committed = False

        async def consume(response: httpx.Response) -> None:
            nonlocal committed
            committed = True
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")
            async for frame in validated_sse(response.aiter_bytes()):
                for offset in range(0, len(frame), 128 * 1024):
                    writer.write(frame[offset : offset + 128 * 1024])
                    async with asyncio.timeout(5):
                        await writer.drain()

        req_id = request_id or f"req_{uuid4().hex}"
        recorder: ObservationRecorder | None = None
        sock = self._capture_socket_path
        if self._capture_home is not None:
            recorder = ObservationRecorder.for_owner(
                self._capture_home, ProxyOwner(process_generation(), req_id)
            )
        elif (bound := current_capture_home()) is not None:
            home, bound_sock = bound
            sock = sock or bound_sock
            recorder = ObservationRecorder.for_owner(
                home, ProxyOwner(process_generation(), req_id)
            )
        elif (active := current_logical_call()) is not None:
            sock = sock or active.socket_path
            if isinstance(active.recorder.owner, ProxyOwner) and request_id is None:
                recorder = active.recorder
                req_id = active.group_id
            else:
                recorder = ObservationRecorder.for_owner(
                    active.recorder.home, ProxyOwner(process_generation(), req_id)
                )

        try:
            with logical_call_scope(
                recorder=recorder,
                logical_owner_class="proxy_raw",
                group_id=req_id,
                socket_path=sock,
            ):
                async with self._lease.borrow("codex response") as client:
                    status = await CodexResponsesTransport.passthrough(
                        client, self._credentials, self._lease.borrow("codex refresh"), payload, consume, closing,
                    )
            if status is None:
                return
            code = _UPSTREAM[status]
            response_facts = UpstreamResponse(status)
            reason = None
        except Exception as exc:  # noqa: BLE001 - no secret-bearing errors cross the wire.
            response_facts = response_from_error(exc)
            reason = None
            if isinstance(exc, AccountCredentialLockTimeoutError):
                code, reason = "busy", Reason.BACKEND
            elif isinstance(exc, (AccountError, CodexAuthError)):
                code, reason = "account_auth", Reason.BACKEND
            elif isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                code = "upstream_timeout"
            elif isinstance(exc, httpx.ConnectError):
                code = "upstream_unavailable"
            elif isinstance(exc, (InvalidResponses, CodexResponseRejected)):
                code, reason = "bad_upstream", Reason.STREAM_PARSE
            elif isinstance(exc, httpx.HTTPError):
                code = "bad_upstream"
            else:
                code, reason = "local_failure", Reason.INTERNAL
            if response_facts is not None and not 200 <= response_facts.status < 300:
                reason = None  # the provider answered with a failure status
        record_failure(response_facts, reason=reason)
        if not committed and not closing() and not writer.is_closing():
            await send_error(writer, code)
