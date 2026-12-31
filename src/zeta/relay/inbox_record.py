"""Map one relay wire message to the local inbox record it becomes."""

from __future__ import annotations

from typing import Any

from ..project_inbox import (
    BODY_SPILL_BYTES,
    RELAY_ORIGIN,
    SCHEMA_VERSION,
    InboxError,
    _id,
    is_message_id,
    validate_inbox_record,
)
from ..protocol.terminal_error import read_provider_cause
from .message import (
    REPLY_CAUSE_FIELD,
    address_project,
    has_message_fields,
    is_timestamp,
    resident_reply_id,
)


def local_relay_record(
    record: dict[str, Any], *, recipient_project: str, recipient_session: str, store_cause: bool,
) -> dict[str, Any]:
    """Validate one relay message for the joined project and session; return its inbox record."""
    if not has_message_fields(record):
        raise InboxError("invalid relay message fields")
    target = address_project(record["to"])
    if target is None or target != recipient_project or record["to_session_id"] != recipient_session:
        raise InboxError("relay message target does not match the joined project and session")
    if not all(is_timestamp(record[field]) for field in ("created_at", "expires_at")):
        raise InboxError("invalid relay message timestamp")
    message_id = _id(record["id"])
    local = validate_inbox_record({
        "schema_version": SCHEMA_VERSION,
        "id": message_id,
        "origin": RELAY_ORIGIN,
        "relay_message_id": message_id,
        "from": {"project": record["from"], "session": record["from_session_id"]},
        "to_project": recipient_project,
        "to_session": recipient_session,
        **{field: record[field] for field in ("kind", "title", "body", "in_reply_to", "created_at")},
        **(_reply_cause(record) if store_cause else {}),
    }, f"{message_id}.json")
    try:
        local["title"].encode("utf-8")
        body_bytes = local["body"].encode("utf-8")
    except UnicodeEncodeError:
        raise InboxError("relay message text must be valid UTF-8") from None
    if len(local["title"]) > 200 or len(body_bytes) > BODY_SPILL_BYTES:
        raise InboxError("relay title or body exceeds its size limit")
    return local


def _reply_cause(record: dict[str, Any]) -> dict[str, Any]:
    """Keep a valid cause only on a resident terminal reply."""
    cause = read_provider_cause(record.get(REPLY_CAUSE_FIELD))
    reply_to = record["in_reply_to"]
    if (
        cause is None
        or record["kind"] != "reply"
        or not isinstance(reply_to, str)
        or not is_message_id(reply_to)
        or record["id"] != resident_reply_id(reply_to)
    ):
        return {}
    return {REPLY_CAUSE_FIELD: cause.to_wire()}
