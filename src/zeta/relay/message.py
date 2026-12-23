"""Wire shape shared by relay inbox imports."""

from __future__ import annotations

import datetime as dt
import re

AUTHORITY_CAPABILITY = "relay_authority_envelope_v1"
AUTHORITY_FIELD = "authority_envelope"

MESSAGE_FIELDS = frozenset({
    "id", "from", "from_session_id", "to", "to_session_id", "kind", "title",
    "body", "in_reply_to", "created_at", "expires_at",
})
_ADDRESS = re.compile(r"(?=[a-z0-9-]{1,32}/)[a-z0-9]+(?:-[a-z0-9]+)*/([A-Za-z0-9_.-]{1,128})/[A-Za-z0-9_-]{1,32}")
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?Z")


def address_project(address: object) -> str | None:
    """Return the project in a valid relay address, or None for invalid syntax."""
    match = _ADDRESS.fullmatch(address) if isinstance(address, str) else None
    if match is None or match[1] in {".", ".."}:
        return None
    return match[1]


def is_timestamp(value: object) -> bool:
    if not isinstance(value, str) or _TIMESTAMP.fullmatch(value) is None:
        return False
    try:
        dt.datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def valid_authority_carrier(value: object) -> bool:
    if not isinstance(value, str) or not 1 <= len(value) <= 8192:
        return False
    try:
        return len(value.encode("utf-8")) <= 8192
    except UnicodeEncodeError:
        return False
