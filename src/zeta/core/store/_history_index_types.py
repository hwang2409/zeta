"""Types, exceptions, and JSON helpers for the derived session history index."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from zeta.protocol._fast_json import dumps_bytes as _json_dumps_bytes

from ...agent.receipt import encode_json
from ..checkpoints import ConversationEntry

_SORTED_JSON_ENCODE = json.JSONEncoder(
    ensure_ascii=True, separators=(",", ":"), sort_keys=True
).encode
_ORDERED_JSON_ENCODE = json.JSONEncoder(
    ensure_ascii=True, separators=(",", ":")
).encode


def _encode_ascii_json_bytes(value: object) -> bytes:
    encoded = _json_dumps_bytes(value, sort_keys=True)
    if encoded.isascii():
        return encoded
    return encode_json(value)


class HistoryIndexError(RuntimeError):
    """base class for derived history index failures."""


class HistoryIndexClosedError(HistoryIndexError):
    """the index has been closed and cannot be reopened."""


class HistoryIndexUnavailableError(HistoryIndexError):
    """the disposable index is missing, corrupt, or unavailable."""


class HistoryIndexThreadSafetyError(HistoryIndexError):
    """sqlite cannot safely be used by the store's executor threads."""

    def __init__(self, observed: int, *, required: int = 3) -> None:
        super().__init__(f"sqlite threadsafety {observed}; required {required}")
        self.observed = observed
        self.required = required


class StaleHistorySnapshot(HistoryIndexError):
    """the authoritative transcript changed during a history request."""


class InvalidHistoryPageRequest(HistoryIndexError):
    """the caller supplied a cursor outside the indexed history."""


@dataclass(frozen=True, slots=True)
class IndexedApprovalState:
    request_entry_id: str
    tool_call: Mapping[str, object]
    decision: str | None


@dataclass(frozen=True, slots=True)
class IndexedApprovalResolution:
    data: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class IndexedPendingApprovalPage:
    items: tuple[tuple[str, Mapping[str, object]], ...]
    next_seq: int | None


@dataclass(frozen=True, slots=True)
class IndexedHistoryPage:
    groups: tuple[tuple[ConversationEntry, ...], ...]
    start: int
    total: int
    approval_calls: Mapping[str, object]
    endpoint: str | None
    repair_generation: str | None
    nested_anchors: frozenset[str] = frozenset()


_SCHEMA_BEFORE_ROW_HISTORY = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value BLOB NOT NULL)",
    (
        "CREATE TABLE IF NOT EXISTS entries ("
        "seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, parent_id TEXT, "
        "lane TEXT NOT NULL, type TEXT NOT NULL, data BLOB NOT NULL, "
        "history_group INTEGER, tui_group INTEGER)"
    ),
    "CREATE INDEX IF NOT EXISTS entries_parent ON entries(parent_id)",
    "CREATE INDEX IF NOT EXISTS entries_type ON entries(type)",
    "CREATE INDEX IF NOT EXISTS entries_history_group ON entries(history_group,seq)",
    "CREATE INDEX IF NOT EXISTS entries_tui_group ON entries(tui_group,seq)",
    (
        "CREATE TABLE IF NOT EXISTS approval_calls ("
        "request_id TEXT PRIMARY KEY, tool_call BLOB NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS accepted_messages ("
        "delivery_id TEXT PRIMARY KEY, message BLOB NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS message_tool_calls ("
        "entry_seq INTEGER NOT NULL, tool_ordinal INTEGER NOT NULL, "
        "entry_id TEXT NOT NULL, call_id TEXT NOT NULL, call_data BLOB NOT NULL, "
        "PRIMARY KEY(entry_seq,tool_ordinal))"
    ),
    (
        "CREATE INDEX IF NOT EXISTS message_tool_calls_lookup "
        "ON message_tool_calls(call_id,entry_seq)"
    ),
)

_SCHEMA_AFTER_ROW_HISTORY = (
    (
        "CREATE TABLE IF NOT EXISTS active_approval_requests ("
        "request_id TEXT PRIMARY KEY, request_seq INTEGER NOT NULL, "
        "request_entry_id TEXT NOT NULL, tool_call BLOB NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS active_approval_resolutions ("
        "request_id TEXT PRIMARY KEY, decision TEXT NOT NULL, data BLOB NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS warm_rows ("
        "seq INTEGER PRIMARY KEY, byte_offset INTEGER NOT NULL, "
        "byte_length INTEGER NOT NULL, facts BLOB)"
    ),
)
