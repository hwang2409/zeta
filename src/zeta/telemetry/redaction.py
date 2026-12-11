"""The sole conversion from observation values to canonical telemetry bytes."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

from ..memory.safety import REDACTED_SECRET, redact_secrets

MAX_CONTENT_BYTES = 8 * 1024 * 1024
_MAX_ITEMS = 100_000
_MAX_DEPTH = 40
REPRESENTATION_VERSION = 1
_OMITTED = "[content omitted]"
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s<>\"']+", re.IGNORECASE)
_KEY = re.compile(
    r"(?:auth(?:orization)?|bearer|credential|cookie|token|password|passwd|secret|"
    r"privatekey|apikey|accesskey|sessionkey|clientkey|sshkey|envkey|headers?)",
    re.IGNORECASE,
)
_ASSIGNMENT = re.compile(
    r"(?P<key>\b[A-Za-z_][\w.-]*)[\"']?\s*[:=]\s*"
    r"(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,;]+)"
)
_HEADER = re.compile(r"(?im)^([ \t+\-]*[\w-]+):[^\r\n]*(?:\r?\n[ \t]+[^\r\n]*)*")
_AUTH = re.compile(r"(?i)\b(?:basic|bearer)\s+[A-Za-z0-9._~+/=-]+")
_PRIVATE = re.compile(r"(?is)-----BEGIN [^-\r\n]*PRIVATE KEY-----.*?(?:-----END [^-\r\n]*PRIVATE KEY-----|\Z)")


@dataclass(frozen=True, slots=True)
class CanonicalContent:
    data: bytes
    hash: str


def _sensitive(key: str) -> bool:
    # Token counts are harmless, but over-redacting a name is preferable to
    # leaking an unknown credential family or a vendor-specific header.
    return bool(_KEY.search(re.sub(r"[^a-zA-Z]", "", unquote(key))))


def _pairs(value: str) -> list[tuple[str, str]]:
    return parse_qsl(value, keep_blank_values=True, strict_parsing=True,
                     errors="strict", max_num_fields=_MAX_ITEMS)


def _url(match: re.Match[str]) -> str:
    try:
        url = urlsplit(match[0])
        query = urlencode([
            (redact_secrets(key), REDACTED_SECRET if _sensitive(key) else redact_secrets(value))
            for key, value in _pairs(url.query)
        ])
        # OAuth and other clients also put unlabelled credentials in fragments.
        fragment = quote(REDACTED_SECRET) if url.fragment else ""
        return urlunsplit((url.scheme, redact_secrets(url.netloc.rsplit("@", 1)[-1]),
                           quote(redact_secrets(unquote(url.path)), safe="/@:+-._~"), query, fragment))
    except ValueError:
        return REDACTED_SECRET


def _plain(value: str) -> str:
    value = _AUTH.sub(REDACTED_SECRET, value)
    value = _ASSIGNMENT.sub(lambda m: REDACTED_SECRET if _sensitive(m["key"]) else m[0], value)
    return redact_secrets(value)


def _text(value: str) -> str:
    value = _PRIVATE.sub(REDACTED_SECRET, value)
    value = _HEADER.sub(lambda m: REDACTED_SECRET if _sensitive(m[1]) else m[0], value)
    parts = []
    cursor = 0
    for match in _URL.finditer(value):
        parts.append(_plain(value[cursor:match.start()]))
        parts.append(_url(match))
        cursor = match.end()
    parts.append(_plain(value[cursor:]))
    return "".join(parts)


def _json(value: str) -> object:
    # Bound container depth and token separators before the decoder builds a tree.
    depth = separators = 0
    quoted = escaped = False
    for char in value:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            separators += 1
            if depth > _MAX_DEPTH:
                raise ValueError("content nesting exceeded")
        elif char in "]}":
            depth -= 1
        elif char in ",:":
            separators += 1
        if separators > _MAX_ITEMS:
            raise ValueError("content item budget exceeded")
    return json.loads(value, object_pairs_hook=_object)


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate content keys")
    return result


def canonicalize(value: object, *, media_type: str | None = None) -> CanonicalContent:
    """Redact recursively, then serialize/hash. Malformed or excessive input fails closed."""
    remaining = MAX_CONTENT_BYTES
    items = _MAX_ITEMS

    def spend(size: int) -> None:
        nonlocal remaining, items
        remaining -= size
        items -= 1
        if remaining < 0 or items < 0:
            raise ValueError("content budget exceeded")

    def walk(item: object, depth: int) -> object:
        if depth > _MAX_DEPTH:
            raise ValueError("content nesting exceeded")
        spend(1)
        if isinstance(item, str):
            spend(len(item))
            # Tool/ACP blocks may embed a complete JSON document in a string.
            if item.lstrip().startswith(("{", "[")) and item not in {REDACTED_SECRET, _OMITTED}:
                parsed = _json(item)
                return json.dumps(walk(parsed, depth + 1), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            return _text(item)
        if item is None or type(item) is bool or type(item) is int:
            return item
        if type(item) is float and math.isfinite(item):
            return item
        if type(item) is dict:
            result = {}
            label = item.get("name", item.get("key"))
            named_secret = isinstance(label, str) and _sensitive(label)
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("invalid content key")
                spend(len(key) + 1)
                safe_key = _text(key)
                if safe_key in result:
                    raise ValueError("content key collision")
                hide = _sensitive(key) or (named_secret and key == "value")
                result[safe_key] = REDACTED_SECRET if hide else walk(child, depth + 1)
            return result
        if type(item) in (list, tuple):
            result = []
            hide_next = False
            for child in item:
                option = isinstance(child, str) and child.startswith("-") and _sensitive(child.partition("=")[0])
                result.append(REDACTED_SECRET if hide_next or (option and "=" in child) else walk(child, depth + 1))
                hide_next = option and "=" not in child
            return result
        raise ValueError("unsupported content value")

    try:
        if isinstance(value, bytes):
            media = (media_type or "").partition(";")[0].lower().strip()
            if len(value) > MAX_CONTENT_BYTES:
                raise ValueError("content budget exceeded")
            if media == "application/json" or media.endswith("+json"):
                value = _json(value.decode("utf-8"))
            elif media == "application/x-www-form-urlencoded":
                value = [[key, REDACTED_SECRET if _sensitive(key) else part]
                         for key, part in _pairs(value.decode("ascii"))]
            elif media == "text/plain":
                value = value.decode("utf-8")
            else:
                value = {"size": len(value), "media_type": "application/octet-stream",
                         "sha256_of_redacted_marker": hashlib.sha256(_OMITTED.encode()).hexdigest()}
        data = json.dumps(walk(value, 0), ensure_ascii=True, allow_nan=False,
                          sort_keys=True, separators=(",", ":")).encode("ascii")
        if len(data) > MAX_CONTENT_BYTES:
            raise ValueError("content budget exceeded")
    except (ValueError, RecursionError, OverflowError):
        data = b'"[content omitted]"'
    return CanonicalContent(data, hashlib.sha256(data).hexdigest())
