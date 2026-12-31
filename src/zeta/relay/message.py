"""Wire shape shared by relay inbox imports."""

from __future__ import annotations

import datetime as dt
import hashlib
import re

MESSAGE_FIELDS = frozenset({
    "id", "from", "from_session_id", "to", "to_session_id", "kind", "title",
    "body", "in_reply_to", "created_at", "expires_at",
})
# Negotiated per relay join; the relay stores the field and projects it only to joins that accepted it.
REPLY_CAUSE_CAPABILITY = "relay_reply_cause_v1"
REPLY_CAUSE_FIELD = "reply_cause"
_ADDRESS = re.compile(r"(?=[a-z0-9-]{1,32}/)[a-z0-9]+(?:-[a-z0-9]+)*/([A-Za-z0-9_.-]{1,128})/[A-Za-z0-9_-]{1,32}")
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?Z")


_ASSIGNMENT_ID = re.compile(r"[0-9a-f]{32}")


def has_message_fields(record: object) -> bool:
    """True for a relay wire message: exactly its fields, plus the optional reply cause."""
    return isinstance(record, dict) and record.keys() in (MESSAGE_FIELDS, MESSAGE_FIELDS | {REPLY_CAUSE_FIELD})


def resident_reply_id(assignment_id: str) -> str:
    """Return the deterministic 32-hex relay reply ID for one resident assignment ID."""
    if type(assignment_id) is not str or _ASSIGNMENT_ID.fullmatch(assignment_id) is None:
        raise ValueError("invalid resident assignment id")
    return hashlib.sha256(f"zeta-resident-reply-v1:{assignment_id}".encode("ascii")).hexdigest()[:32]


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
