"""One generation-fenced raw Responses exchange for a bound proxy account."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from http import HTTPStatus
from uuid import uuid4

import httpx

from ..accounts import AccountError
from ..accounts.store import AccountCredentialLockTimeoutError, AccountCredentials
from ..codex import CODEX_API_URL, CodexAuthError
from ..providers.transport import CodexResponsesTransport, HTTPClientLease
from .responses import STREAM, InvalidResponses, validated_sse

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
_TRANSIENT = {408, 429, 500, 502, 503, 504}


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


def _valid_headers(response: httpx.Response) -> bool:
    fields = {key: response.headers.get_list(key) for key in (
        "Content-Type", "Content-Encoding", "Content-Length", "Transfer-Encoding", "Retry-After",
    )}
    if fields["Content-Encoding"] or any(len(values) > 1 for values in fields.values()):
        return False
    length, transfer = fields["Content-Length"], fields["Transfer-Encoding"]
    if length and (not length[0].isascii() or not length[0].isdecimal() or len(length[0]) > 8 or int(length[0]) > STREAM):
        return False
    if (length and transfer) or (response.http_version == "HTTP/1.1" and not (length or transfer)):
        return False
    if transfer and transfer[0].lower() != "chunked":
        return False
    if response.status_code != 200:
        return response.status_code in _UPSTREAM
    media = response.headers.get("content-type", "").lower().split(";")
    return media[0].strip() == "text/event-stream" and [x.strip() for x in media[1:]] in ([], ["charset=utf-8"])


class CodexWire:
    def __init__(self, credentials: AccountCredentials, *, _client: httpx.AsyncClient | None = None) -> None:
        self._credentials = credentials
        self._lease = HTTPClientLease(_client, timeout=httpx.Timeout(60, connect=10), trust_env=False)

    async def close_after_network(self) -> None:
        await self._lease.close_after_network()

    async def exchange(self, payload: bytes, writer: asyncio.StreamWriter, closing: Callable[[], bool]) -> None:
        committed = False
        code = "local_failure"
        try:
            if closing():
                return
            async with asyncio.timeout(1800), self._lease.borrow("codex response") as client:
                attempt = await self._credentials.access_existing_attempt(client, self._lease.borrow("codex refresh"))
                session = str(uuid4())
                for retry in range(2):
                    if closing():
                        return
                    status = None
                    try:
                        request = CodexResponsesTransport.stream(
                            client, CODEX_API_URL, self._credentials.auth_headers(attempt.token), session, payload,
                        )
                        response = await asyncio.wait_for(request.__aenter__(), timeout=30)
                        try:
                            status = response.status_code
                            if not _valid_headers(response):
                                code = "bad_upstream"
                                break
                            if status == 200:
                                committed = True
                                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")
                                async for frame in validated_sse(response.aiter_bytes(chunk_size=16_384)):
                                    for offset in range(0, len(frame), 128 * 1024):
                                        writer.write(frame[offset : offset + 128 * 1024])
                                        async with asyncio.timeout(5):
                                            await writer.drain()
                                return
                            code = _UPSTREAM[status]
                            if retry or closing() or status not in _TRANSIENT | {401, 403}:
                                if not response.is_stream_consumed:
                                    async for _ in response.aiter_raw(chunk_size=65_536):
                                        break
                                break
                        finally:
                            await request.__aexit__(None, None, None)
                    except httpx.ConnectError:
                        if committed:
                            return
                        code = "upstream_unavailable"
                        if retry or closing():
                            break
                    if status in {401, 403} and not closing():
                        attempt = await self._credentials.refresh_existing_attempt(
                            client, self._lease.borrow("codex refresh"), attempt.generation,
                        )
                    if closing():
                        break
        except AccountCredentialLockTimeoutError:
            code = "busy"
        except (AccountError, CodexAuthError):
            code = "account_auth"
        except (TimeoutError, httpx.TimeoutException):
            code = "upstream_timeout"
        except (httpx.HTTPError, InvalidResponses):
            code = "bad_upstream"
        except Exception:  # noqa: BLE001 - no secret-bearing errors cross the wire.
            code = "local_failure"
        if not committed and not closing() and not writer.is_closing():
            await send_error(writer, code)
