"""Operation evidence and content contracts shared by the serve and TUI adapters (``telemetry_content_v1``)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict

from ...read_page import InvalidParams, Key, Resume, resume
from . import _id

EVIDENCE_SCHEMA = "telemetry_operation_evidence.v1"
EVIDENCE_ORDER = (Key("opened_ns", int), Key("series_id", str))
_KEYS = {"session_id", "operation_id", "cursor", "limit"}
CONTENT_SCHEMA = "telemetry_content.v1"
_CONTENT_KEYS = {"session_id", "operation_id", "relation", "series_id", "unit", "offset", "limit"}
# Every series id is a producer attempt, activity, effect, or ACP id: the capture header's own charset.
_SERIES_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
CONTENT_LIMIT_DEFAULT = 65_536
CONTENT_LIMIT_MIN = 1_024
# Canonical text has no raw control bytes, so JSON escaping at most doubles it: 512 KiB < the 1 MiB frame.
CONTENT_LIMIT_MAX = 262_144
_SQLITE_MAX = 2**63 - 1
# The cursor pins the owner as a 63-bit integer: a full sha256 integer would print as a digest-length digit run.
FINGERPRINT_BITS = 63

type Relation = Literal["request", "output", "activity", "effect", "child_process", "child_prompt"]
type EvidenceState = Literal[
    "pending", "missing", "kind_conflict", "open", "process_lost", "receipt_only", "incomplete", "complete", "reclaimed",
]
RELATIONS: tuple[Relation, ...] = ("request", "output", "activity", "effect", "child_process", "child_prompt")
STATES: tuple[EvidenceState, ...] = (
    "pending", "missing", "kind_conflict", "open", "process_lost", "receipt_only", "incomplete", "complete", "reclaimed",
)


class EvidenceItem(TypedDict):
    relation: Relation
    series_id: str
    child_run_id: str | None
    state: EvidenceState
    terminal: str | None
    reason: str | None
    units: int
    opened_ns: int | None
    reclaim_may_affect: bool


class EvidencePage(TypedDict):
    schema: Literal["telemetry_operation_evidence.v1"]
    session_id: str
    owner_state: Literal["live", "deleted"]
    operation_id: str
    operation_kind: str | None
    join_coverage: Literal["linked", "before_join_identity"] | None
    reclaim_may_affect: bool
    primary: list[EvidenceItem]
    items: list[EvidenceItem]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class EvidenceQuery:
    session_id: str
    operation_id: str
    limit: int
    cursor: Resume


def parse_evidence(params: Mapping[str, object]) -> EvidenceQuery:
    """Validate ``telemetry_operation_evidence`` params; raise ``InvalidParams``."""
    if not set(params) <= _KEYS or "operation_id" not in params:
        raise InvalidParams("unknown or missing evidence params")
    session, operation = _id(params.get("session_id")), _id(params["operation_id"])
    limit = params.get("limit", 50)
    if type(limit) is not int or not 1 <= limit <= 100:
        raise InvalidParams("invalid evidence limit")
    raw = params.get("cursor")
    if "cursor" in params and not isinstance(raw, str):
        raise InvalidParams("invalid cursor")
    try:
        cursor = resume(raw, (EVIDENCE_SCHEMA, session, operation), (0,), EVIDENCE_ORDER)
    except RecursionError:
        raise InvalidParams("invalid cursor") from None
    if cursor.position is not None and (cursor.pinned[0] >= 2**FINGERPRINT_BITS or cursor.emitted == 0):
        raise InvalidParams("invalid cursor")
    return EvidenceQuery(session, operation, limit, cursor)


class EvidenceNotFound(LookupError):
    """The one refusal for a content reference: absent, not this owner's, or not readable (no oracle)."""

    def __init__(self, operation_id: str, relation: str, series_id: str) -> None:
        super().__init__(operation_id)
        self.operation_id, self.relation, self.series_id = operation_id, relation, series_id


class ContentChunk(TypedDict):
    schema: Literal["telemetry_content.v1"]
    session_id: str
    owner_state: Literal["live", "deleted"]
    operation_id: str
    relation: Relation
    series_id: str
    unit: int
    units: int | None
    state: Literal["available", "missing", "corrupt", "deleted"]
    representation: Literal["canonical_v2"] | None
    total_bytes: int | None
    offset: int
    text: str | None
    next_offset: int | None


@dataclass(frozen=True, slots=True)
class ContentQuery:
    """A content reference ``(session, operation, relation, series, unit)`` plus a byte window; no digest."""

    session_id: str
    operation_id: str
    relation: Relation
    series_id: str
    unit: int
    offset: int
    limit: int


def parse_content(params: Mapping[str, object]) -> ContentQuery:
    """Validate ``telemetry_content`` params; raise ``InvalidParams``."""
    if not set(params) <= _CONTENT_KEYS or not {"operation_id", "relation", "series_id"} <= params.keys():
        raise InvalidParams("unknown or missing content params")
    session, operation = _id(params.get("session_id")), _id(params["operation_id"])
    relation, series = params["relation"], params["series_id"]
    if relation not in RELATIONS or not isinstance(series, str) or not _SERIES_ID.fullmatch(series):
        raise InvalidParams("invalid content relation or series")
    unit, offset = params.get("unit", 0), params.get("offset", 0)
    limit = params.get("limit", CONTENT_LIMIT_DEFAULT)
    if (type(unit) is not int or type(offset) is not int or type(limit) is not int
            or not 0 <= unit <= _SQLITE_MAX or not 0 <= offset <= _SQLITE_MAX
            or not CONTENT_LIMIT_MIN <= limit <= CONTENT_LIMIT_MAX):
        raise InvalidParams("invalid content unit, offset, or limit")
    return ContentQuery(session, operation, relation, series, unit, offset, limit)  # type: ignore[arg-type]
