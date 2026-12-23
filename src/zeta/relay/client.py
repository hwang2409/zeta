"""Async relay runner interface. The caller owns all retry and reconnect policy."""
from __future__ import annotations

import json
import re
from codecs import BOM_UTF8
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Self

import httpx

from .address import valid_address
from .credential import BEARER, ID, Credential, validate_origin
from .message import AUTHORITY_CAPABILITY, AUTHORITY_FIELD, valid_authority_carrier

KINDS = frozenset({"bug_report", "change_request", "question", "info", "reply"})
_MAX_CURSOR = 2**63 - 1
_MAX_REQUEST = 70 * 1024
# Even ASCII-escaped JSON control characters expand by at most six bytes each.
_MAX_LINE = 6 * _MAX_REQUEST
_LINE_END = re.compile(rb"\r\n?|\n")
_CODES = frozenset({
    "unauthorized", "address_in_use", "join_limit", "recipient_not_joined", "id_conflict",
    "cursor_not_issued", "capacity", "busy", "request_too_large", "invalid_request",
    "machine_slug_in_use", "forbidden", "capability_unavailable", "idempotency_conflict",
})


class RelayError(Exception):
    """An unsuccessful HTTP response from the relay."""

    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code if code in _CODES else "unexpected_response"
        super().__init__(f"relay returned HTTP {status} ({self.code})")


class RelayProtocolError(Exception):
    """The relay returned malformed data."""


class RelayTransportError(Exception):
    """The HTTP exchange failed without a usable response."""


@dataclass(frozen=True)
class Join:
    join_id: str
    address: str
    bearer: str = field(repr=False)
    lease_expires_at: datetime
    capabilities: tuple[str, ...] = ()


@dataclass(frozen=True)
class AddressPage:
    items: tuple[str, ...]
    next_cursor: str | None


@dataclass(frozen=True)
class Sent:
    id: str
    expires_at: datetime
    created: bool


@dataclass(frozen=True)
class Message:
    id: str
    from_address: str
    from_session_id: str
    to: str
    to_session_id: str
    kind: str
    title: str
    body: str
    in_reply_to: str | None
    created_at: datetime
    expires_at: datetime
    authority_envelope: str | None = field(default=None, repr=False)
    wire_created_at: str | None = field(default=None, compare=False, repr=False)


def _object(raw: bytes) -> dict[str, Any]:
    try:
        result = json.loads(raw.decode("utf-8"))
        if isinstance(result, dict):
            return result
    except (ValueError, RecursionError):
        pass
    raise RelayProtocolError("invalid relay JSON response")


def _check_status(response: httpx.Response, *expected: int) -> None:
    if response.status_code not in expected:
        code = {401: "unauthorized", 403: "forbidden"}.get(response.status_code, "unexpected_response")
        try:
            value = _object(response.content).get("code")
            if isinstance(value, str) and value in _CODES:
                code = value
        except RelayProtocolError:
            pass
        raise RelayError(response.status_code, code)


def _matched(row: dict, name: str, pattern: re.Pattern[str]) -> str:
    value = row.get(name)
    if isinstance(value, str) and pattern.fullmatch(value):
        return value
    raise RelayProtocolError(f"invalid relay {name}")


def _address(row: dict, name: str) -> str:
    value = row.get(name)
    if isinstance(value, str) and valid_address(value):
        return value
    raise RelayProtocolError(f"invalid relay {name} address")


def _timestamp(row: dict, name: str) -> datetime:
    value = row.get(name)
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z", value):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    raise RelayProtocolError(f"invalid relay {name} timestamp")


def _valid_text(kind: str, title: str, body: str) -> bool:
    try:
        title.encode("utf-8")
        return kind in KINDS and 1 <= len(title) <= 200 and len(body.encode("utf-8")) <= 65536
    except UnicodeError:
        return False


def _capabilities(value: object) -> tuple[str, ...]:
    if (not isinstance(value, list) or len(value) > 16
            or not all(isinstance(name, str) and 1 <= len(name) <= 64 and name.isascii() for name in value)
            or value != sorted(set(value))):
        return ()
    return tuple(value)


def _message(row: dict, *, authority: bool) -> Message:
    envelope = None
    if authority and AUTHORITY_FIELD in row:
        envelope = row[AUTHORITY_FIELD]
        if not valid_authority_carrier(envelope):
            raise RelayProtocolError("invalid relay authority carrier")
    kind, title, body = row.get("kind"), row.get("title"), row.get("body")
    if not all(isinstance(value, str) for value in (kind, title, body)) or not _valid_text(kind, title, body):
        raise RelayProtocolError("invalid relay message content")
    if "in_reply_to" not in row:
        raise RelayProtocolError("missing relay in_reply_to")
    reply = None if row["in_reply_to"] is None else _matched(row, "in_reply_to", ID)
    return Message(
        _matched(row, "id", ID), _address(row, "from"), _matched(row, "from_session_id", ID),
        _address(row, "to"), _matched(row, "to_session_id", ID), kind, title, body, reply,
        _timestamp(row, "created_at"), _timestamp(row, "expires_at"), envelope, row["created_at"],
    )


async def _lines(response: httpx.Response) -> AsyncIterator[bytes]:
    pending = bytearray()
    first_line = True
    ended_with_cr = False
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        # A CR already ended the previous line; skip its LF if split across chunks.
        start = int(ended_with_cr and chunk.startswith(b"\n"))
        ended_with_cr = chunk.endswith(b"\r")
        for end in _LINE_END.finditer(chunk, start):
            pending.extend(chunk[start:end.start()])
            line = bytes(pending)
            if first_line:
                line = line.removeprefix(BOM_UTF8)
                first_line = False
            if len(line) > _MAX_LINE:
                raise RelayProtocolError("oversized relay stream line")
            pending.clear()
            start = end.end()
            yield line
        pending.extend(chunk[start:])
        if len(pending) > _MAX_LINE + (len(BOM_UTF8) if first_line else 0):
            raise RelayProtocolError("oversized relay stream line")
    if pending and not (first_line and pending == BOM_UTF8):
        raise RelayProtocolError("incomplete relay stream line")


async def _frames(response: httpx.Response, *, authority: bool) -> AsyncIterator[tuple[int, Message]]:
    fields: dict[bytes, bytes] = {}
    last_cursor = 0
    async for line in _lines(response):
        if line.startswith(b":") or (not line and not fields):
            continue
        if not line:
            cursor = _cursor(fields)
            if cursor <= last_cursor:
                raise RelayProtocolError("relay stream cursors must increase")
            last_cursor = cursor
            yield cursor, _message(_object(fields[b"data"]), authority=authority)
            fields.clear()
            continue
        key, separator, value = line.partition(b":")
        if not separator or key not in (b"id", b"event", b"data") or key in fields:
            raise RelayProtocolError("unexpected relay stream field")
        fields[key] = value.removeprefix(b" ")
    if fields:
        raise RelayProtocolError("incomplete relay stream frame")


def _cursor(fields: dict[bytes, bytes]) -> int:
    value = fields.get(b"id", b"")
    if fields.get(b"event") == b"message" and b"data" in fields and re.fullmatch(rb"[0-9]{1,19}", value):
        cursor = int(value)
        if 0 < cursor <= _MAX_CURSOR:
            return cursor
    raise RelayProtocolError("invalid relay message frame")


def _http(server: str, transport: httpx.AsyncBaseTransport | None) -> httpx.AsyncClient:
    validate_origin(server)
    # No redirects or ambient proxies for credential-bearing requests.
    return httpx.AsyncClient(base_url=server, transport=transport, trust_env=False, timeout=20)


async def _request(
    http: httpx.AsyncClient, method: str, path: str, expected: tuple[int, ...], **kwargs: Any,
) -> tuple[dict[str, Any], int]:
    try:
        response = await http.request(method, path, **kwargs)
    except (httpx.HTTPError, httpx.InvalidURL):
        pass
    else:
        _check_status(response, *expected)
        return _object(response.content), response.status_code
    # Do not chain an exception containing the request or its headers/body.
    raise RelayTransportError("relay HTTP request failed")


async def exchange_enrollment(
    server: str, slug: str, token: str, *, transport: httpx.AsyncBaseTransport | None = None,
) -> Credential:
    async with _http(server, transport) as http:
        data, _ = await _request(http, "POST", "/relay/api/enroll", (201,), json={"slug": slug, "token": token})
    if data.get("slug") != slug:
        raise RelayProtocolError("enrolled relay slug does not match")
    return Credential(server, _matched(data, "machine_id", ID), slug, _matched(data, "bearer", BEARER))


def _auth(bearer: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {bearer}"}


class RelayClient:
    """Own one HTTP connection pool; pass a Join explicitly to pin each request's auth."""

    def __init__(self, credential: Credential, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._credential = credential
        self._http = _http(credential.server, transport)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        try:
            await self._http.aclose()
        except httpx.HTTPError:
            pass
        else:
            return
        raise RelayTransportError("relay HTTP close failed")

    async def join(self, project_id: str, session_id: str, name: str) -> Join:
        request = {"project_id": project_id, "session_id": session_id, "name": name}
        try:
            health = await self._health()
        except (RelayError, RelayTransportError, RelayProtocolError):
            health = {}
        offered = (AUTHORITY_CAPABILITY,) if AUTHORITY_CAPABILITY in _capabilities(health.get("capabilities")) else ()
        if offered:
            request["capabilities"] = list(offered)
        data, _ = await _request(
            self._http, "POST", "/relay/api/join", (201,), headers=_auth(self._credential.bearer),
            json=request,
        )
        address = _address(data, "address")
        if address != f"{self._credential.slug}/{project_id}/{name}":
            raise RelayProtocolError("joined relay address does not match")
        echo = _capabilities(data.get("capabilities"))
        return Join(
            _matched(data, "join_id", ID), address, _matched(data, "bearer", BEARER),
            _timestamp(data, "lease_expires_at"), offered if echo == offered else (),
        )

    async def renew(self, join: Join) -> datetime:
        data, _ = await _request(self._http, "POST", "/relay/api/renew", (200,), headers=_auth(join.bearer))
        return _timestamp(data, "lease_expires_at")

    async def leave(self, join: Join) -> None:
        data, _ = await _request(self._http, "POST", "/relay/api/leave", (200,), headers=_auth(join.bearer))
        if data.get("ok") is not True:
            raise RelayProtocolError("invalid relay leave response")

    async def addresses(self, join: Join, *, limit: int = 50, cursor: str | None = None) -> AddressPage:
        params: dict[str, int | str] = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor
        data, _ = await _request(
            self._http, "GET", "/relay/api/addresses", (200,), headers=_auth(join.bearer), params=params,
        )
        items, next_cursor = data.get("items"), data.get("next_cursor")
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise RelayProtocolError("invalid relay address page")
        if "next_cursor" not in data or (next_cursor is not None and not isinstance(next_cursor, str)):
            raise RelayProtocolError("invalid relay page cursor")
        return AddressPage(tuple(_address(item, "address") for item in items), next_cursor)

    async def send(
        self, join: Join, id: str, to: str, kind: str, title: str, body: str,
        in_reply_to: str | None = None, *, authority_envelope: str | None = None,
    ) -> Sent:
        if not ID.fullmatch(id) or (in_reply_to is not None and not ID.fullmatch(in_reply_to)):
            raise RelayError(422, "invalid_request")
        if not _valid_text(kind, title, body):
            raise RelayError(422, "invalid_request")
        request = {"id": id, "to": to, "kind": kind, "title": title, "body": body, "in_reply_to": in_reply_to}
        if authority_envelope is not None:
            if not valid_authority_carrier(authority_envelope):
                raise RelayError(422, "invalid_request")
            if AUTHORITY_CAPABILITY not in join.capabilities:
                raise RelayError(409, "capability_unavailable")
            request[AUTHORITY_FIELD] = authority_envelope
        try:
            content = json.dumps(
                request,
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")
        except UnicodeError:
            content = None
        if content is None:
            raise RelayError(422, "invalid_request")
        if len(content) > _MAX_REQUEST:
            raise RelayError(413, "request_too_large")
        data, status = await _request(
            self._http, "POST", "/relay/api/send", (200, 201),
            headers={**_auth(join.bearer), "Content-Type": "application/json"}, content=content,
        )
        if data.get("id") != id:
            raise RelayProtocolError("sent relay id does not match")
        return Sent(id, _timestamp(data, "expires_at"), status == 201)

    async def stream(
        self, join: Join, *, on_open: Callable[[], None] | None = None,
    ) -> AsyncIterator[tuple[int, Message]]:
        try:
            async with self._http.stream("GET", "/relay/api/stream", headers=_auth(join.bearer)) as response:
                if response.status_code != 200:
                    await response.aread()
                    _check_status(response, 200)
                if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/event-stream":
                    raise RelayProtocolError("relay stream must be text/event-stream")
                if on_open is not None:
                    on_open()
                async for frame in _frames(response, authority=AUTHORITY_CAPABILITY in join.capabilities):
                    yield frame
            return
        except (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError):
            pass
        raise RelayTransportError("relay HTTP stream failed")

    async def ack(self, join: Join, cursor: int) -> int:
        data, _ = await _request(self._http, "POST", "/relay/api/ack", (200,), headers=_auth(join.bearer), json={"cursor": cursor})
        acked = data.get("acked_cursor")
        if type(acked) is not int or not cursor <= acked <= _MAX_CURSOR:
            raise RelayProtocolError("invalid relay ack cursor")
        return acked

    async def healthz(self) -> str:
        return (await self._health())["status"]

    async def _health(self) -> dict[str, Any]:
        data, _ = await _request(self._http, "GET", "/relay/healthz", (200,))
        if data.get("status") != "ok":
            raise RelayProtocolError("invalid relay health response")
        return data
