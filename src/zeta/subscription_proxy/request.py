"""Bounded HTTP/1.1 framing and closed JSON decoding."""

import asyncio
import hmac
import json
import math
import re
from collections import deque
from enum import Enum
from time import monotonic

from .errors import Fault, Rejected

REQUEST_LINE = 4 * 1024
HEADER_LINE = 8 * 1024
HEADERS = 32 * 1024
HEADER_COUNT = 64
BODY = 8 * 1024 * 1024
DEPTH = 64
STRING = 1024 * 1024
HEADER_SECONDS = 5
BODY_SECONDS = 30
IDLE_SECONDS = 5
AUTH_ATTEMPTS = 8
AUTH_WINDOW = 60
_TOKEN = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
class Kind(Enum):
    RESPONSES = b"/v1/responses"
    MESSAGES = b"/v1/messages"


_JSON_HEADERS = {b"host", b"content-type", b"content-length", b"connection"}
_FORBIDDEN = {
    b"origin", b"transfer-encoding", b"content-encoding", b"upgrade",
    b"trailer", b"te", b"expect", b"proxy-connection",
}


async def _line(reader: asyncio.StreamReader, limit: int, prefix: bytes = b"") -> bytes:
    try:
        raw = prefix + await reader.readuntil(b"\n")
    except (asyncio.LimitOverrunError, asyncio.IncompleteReadError):
        raise Rejected() from None
    if len(raw) > limit or not raw.endswith(b"\r\n"):
        raise Rejected()
    return raw[:-2]


async def target(reader: asyncio.StreamReader, first: bytes, *, codex: bool = False) -> Kind:
    line = await _line(reader, REQUEST_LINE, first)
    fields = line.split(b" ")
    if len(fields) != 3 or not all(fields):
        raise Rejected()
    method, path, version = fields
    if codex:
        if (method, path, version) == (b"POST", Kind.RESPONSES.value, b"HTTP/1.1"):
            return Kind.RESPONSES
        raise Rejected()
    if (method, path, version) == (b"POST", Kind.MESSAGES.value, b"HTTP/1.1"):
        return Kind.MESSAGES
    raise Rejected()


def _authenticated(headers: dict[bytes, list[bytes]], kind: Kind, bearer: bytes) -> bool:
    auth, api_key = headers.get(b"authorization", []), headers.get(b"x-api-key", [])
    return (
        len(auth) == 1 and not api_key and hmac.compare_digest(auth[0], b"Bearer " + bearer)
        or kind is Kind.MESSAGES and len(api_key) == 1 and not auth and hmac.compare_digest(api_key[0], bearer)
    )


async def envelope(
    reader: asyncio.StreamReader, kind: Kind, host: bytes, bearer: bytes,
    invalid_auth: deque[float],
) -> tuple[int, bool]:
    headers: dict[bytes, list[bytes]] = {}
    size = 0
    for count in range(HEADER_COUNT + 1):
        line = await _line(reader, HEADER_LINE)
        size += len(line) + 2
        if size > HEADERS:
            raise Rejected()
        if not line:
            break
        key, colon, value = line.partition(b":")
        if count == HEADER_COUNT or not colon or not _TOKEN.fullmatch(key):
            raise Rejected()
        if any(byte < 32 and byte != 9 or byte == 127 for byte in value):
            raise Rejected()
        if kind is Kind.RESPONSES and (key.lower() in headers or value != b" " + value.strip(b" \t")):
            raise Rejected()
        headers.setdefault(key.lower(), []).append(value.strip(b" \t"))
    if headers.get(b"host") != [host] or headers.keys() & _FORBIDDEN:
        raise Rejected()
    connection = headers.get(b"connection", [])
    if connection and [value.lower() for value in connection] not in ([b"close"], [b"keep-alive"]):
        raise Rejected()
    now = monotonic()
    while invalid_auth and invalid_auth[0] <= now - AUTH_WINDOW:
        invalid_auth.popleft()
    if len(invalid_auth) >= AUTH_ATTEMPTS:
        raise Rejected(Fault.BUSY)
    if not _authenticated(headers, kind, bearer):
        invalid_auth.append(now)
        raise Rejected(Fault.AUTH)
    if kind is Kind.RESPONSES:
        return _responses_length(headers), True
    if headers.get(b"content-type") != [b"application/json"]:
        raise Rejected()
    if (
        headers.get(b"anthropic-version") != [b"2023-06-01"]
        or any(key.startswith(b"anthropic-") and key != b"anthropic-version" for key in headers)
    ):
        raise Rejected()
    length = headers.get(b"content-length", [])
    if len(length) != 1 or not length[0].isdigit():
        raise Rejected()
    digits = length[0].lstrip(b"0") or b"0"
    if len(digits) > len(str(BODY)) or int(digits) > BODY:
        raise Rejected(Fault.LARGE)
    return int(digits), bool(connection and connection[0].lower() == b"close")


def _responses_length(headers: dict[bytes, list[bytes]]) -> int:
    if headers.keys() - (_JSON_HEADERS | {b"authorization", b"accept", b"user-agent"}):
        raise Rejected()
    content_type = headers.get(b"content-type", [b""])[0].lower().split(b";")
    if content_type[0].strip() != b"application/json" or [p.strip() for p in content_type[1:]] not in ([], [b"charset=utf-8"]):
        raise Rejected()
    if headers.get(b"accept", [b"*/*"])[0] not in {b"*/*", b"text/event-stream"}:
        raise Rejected()
    if len(headers.get(b"user-agent", [b""])[0]) > 512:
        raise Rejected()
    length = headers.get(b"content-length", [b""])[0]
    if re.fullmatch(rb"[1-9][0-9]*", length) is None:
        raise Rejected()
    if len(length) > 7 or int(length) > BODY:
        raise Rejected(Fault.LARGE)
    return int(length)


def _object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Rejected()
    return result


def _constant(_: str) -> None:
    raise Rejected()


def check_json(value: object, depth: int = 0) -> None:
    if isinstance(value, (list, dict)) and depth >= DEPTH:
        raise Rejected()
    if isinstance(value, dict):
        for key, child in value.items():
            check_json(key, depth + 1)
            check_json(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            check_json(child, depth + 1)
    elif isinstance(value, str):
        if len(value.encode("utf-8")) > STRING:
            raise Rejected()
    elif type(value) is float:
        if not math.isfinite(value):
            raise Rejected()
    elif value is not None and type(value) not in (bool, int):
        raise Rejected()


def decode_json(raw: bytes) -> object:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant)
        check_json(value)
        return value
    except (ValueError, RecursionError):
        raise Rejected() from None


async def body(reader: asyncio.StreamReader, length: int, *, raw: bool = False) -> object:
    try:
        async with asyncio.timeout(BODY_SECONDS):
            payload = await reader.readexactly(length)
            return payload if raw else decode_json(payload)
    except asyncio.IncompleteReadError:
        raise Rejected() from None
