"""Operation evidence contract shared by the serve and TUI adapters (``telemetry_content_v1``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict

from ...read_page import InvalidParams, Key, Resume, resume
from . import _id

EVIDENCE_SCHEMA = "telemetry_operation_evidence.v1"
EVIDENCE_ORDER = (Key("opened_ns", int), Key("series_id", str))
_KEYS = {"session_id", "operation_id", "cursor", "limit"}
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
