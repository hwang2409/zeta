"""Owner-checked evidence listing for one stored operation (``telemetry_operation_evidence``).

Every join is an exact producer identity: the attempt id (request and output), the activity id
(native activity and its effects), and the child run id (ACP series). ``tool_call_id`` is never a key.
States are read-time states: a ``missing`` row can, rarely, become present on a later read when a late
frame commits (a request transform in a long backlog, or frames still queued on the producer's writer).
Every function here blocks; serve calls it in its read executor and the TUI in its slash worker.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from ...read_page import InvalidParams, TooLarge
from ...session_incarnation import current_owner
from ..final_body import attempt_has_output
from ..owner import SessionOwner
from ..viewer import OperationNotFound
from ..viewer.evidence import (
    EVIDENCE_ORDER,
    EVIDENCE_SCHEMA,
    FINGERPRINT_BITS,
    EvidenceItem,
    EvidencePage,
    EvidenceQuery,
    EvidenceState,
    Relation,
    parse_evidence,
)
from .page import keyset_page
from .reader import Fits, _snapshot

# A missing row is loss only after the producer has had this long to send it.
EVIDENCE_SETTLE_NS = 60 * 10**9
# Reclaim may have taken a series whose start is within this of the floor: output ordinal 0 can commit
# just before the attempt's started_wall, and started_wall (producer anchor) and created_ns (receiver
# wall clock) are different clocks.
RECLAIM_FLOOR_MARGIN_NS = 60 * 10**9

_OPERATION_SQL = """SELECT operation_id, operation_sequence, operation_kind, start_offset, started_wall,
    terminal_kind, completeness FROM fact_operations JOIN fact_generations USING (generation)
    WHERE owner_scope='session' AND owner_id=? AND incarnation=? AND operation_id=?"""
_RECORDS_SQL = """SELECT record_kind, subtype, offset_ns, scalar_json FROM fact_records
    WHERE operation_id=? ORDER BY ordinal"""
# The ACCEPTED spawn operation of a child run is the only child operation that starts before its content.
_SPAWN_START_SQL = """SELECT min(o.started_wall) FROM fact_operations o INDEXED BY fact_owner_page
    JOIN fact_records l ON l.operation_id=o.operation_id AND l.record_kind='link' AND l.subtype='child'
    JOIN fact_records d ON d.operation_id=o.operation_id AND d.record_kind='decision' AND d.subtype='accepted'
    WHERE o.owner_scope='session' AND o.owner_id=? AND o.incarnation=? AND o.operation_kind='child'
    AND json_extract(l.scalar_json, '$.identity')=?"""
_SERIES_SQL = """SELECT o.group_id AS series_id, o.series_kind, o.child_run_id, o.terminal, o.incomplete_reason,
    o.next_ordinal, c.created_ns AS opened_ns FROM output_attempts o JOIN content_observations c
    ON c.source_session_id=o.source_session_id AND c.source_incarnation_id=o.source_incarnation_id
    AND c.group_id=o.group_id AND c.kind='attempt_output' AND c.ordinal=0
    WHERE o.source_session_id=? AND o.source_incarnation_id=?"""
_BY_GROUP = f"{_SERIES_SQL} AND o.group_id=?"
_BY_ACTIVITY = f"{_SERIES_SQL} AND o.tool_activity_id=?"
_BY_CHILD = f"{_SERIES_SQL} AND o.child_run_id=?"
_REQUEST_SQL = """SELECT created_ns FROM content_attempts
    WHERE source_session_id=? AND source_incarnation_id=? AND attempt_id=?"""
_TERMINAL_SQL = "SELECT status FROM capture_terminals WHERE session=? AND owner=? AND attempt=?"
_INDEXED_RELATION: dict[str, Relation] = {"effect": "effect", "acp_process": "child_process", "acp_prompt": "child_prompt"}


class TelemetryEvidenceReader:
    """Evidence of one operation of the current root session owner; the client never names an owner."""

    def __init__(self, home: Path, *, now_ns: Callable[[], int] = time.time_ns) -> None:
        self._home = home
        self._now_ns = now_ns

    def operation_evidence(self, params: Mapping[str, object], fits: Fits) -> EvidencePage:
        query = parse_evidence(params)
        owner: SessionOwner | None = None

        def read(db: sqlite3.Connection) -> EvidencePage | None:
            nonlocal owner
            owner = current_owner(self._home, query.session_id)
            if owner is None:
                return None
            return _evidence(db, owner, query, fits, self._now_ns())

        try:
            result = _snapshot(self._home, read)
        except (InvalidParams, OperationNotFound, TooLarge):
            if owner is None or owner.liveness(self._home) == "live":
                raise
        else:
            if result is not None and owner is not None and owner.liveness(self._home) == "live":
                return result
        return _page(query, "deleted", None, None, False, [], [], None)


def _page(query: EvidenceQuery, owner_state, kind, coverage, reclaim, primary, items, cursor) -> EvidencePage:
    return {
        "schema": EVIDENCE_SCHEMA, "session_id": query.session_id, "owner_state": owner_state,
        "operation_id": query.operation_id, "operation_kind": kind, "join_coverage": coverage,
        "reclaim_may_affect": reclaim, "primary": primary, "items": items, "next_cursor": cursor,
    }


def _evidence(db: sqlite3.Connection, owner: SessionOwner, query: EvidenceQuery, fits: Fits, now_ns: int) -> EvidencePage:
    key = (owner.source_session_id, owner.source_incarnation_id)
    fingerprint = int.from_bytes(sha256(owner.source_incarnation_id.encode("ascii")).digest()[:8], "big") >> (64 - FINGERPRINT_BITS)
    start = query.cursor
    if start.position is None:
        start = replace(start, pinned=(fingerprint,))
    elif start.pinned != (fingerprint,):
        raise InvalidParams("invalid cursor")
    op = db.execute(_OPERATION_SQL, (*key, query.operation_id)).fetchone()
    if op is None:
        raise OperationNotFound(query.operation_id)
    join_since, floor = db.execute(
        "SELECT join_identity_since_sequence, content_reclaimed_through_ns FROM viewer_meta",
    ).fetchone()
    records = db.execute(_RECORDS_SQL, (query.operation_id,)).fetchall()
    links: dict[str, str] = {}
    versions: dict[str, object] = {}
    for record in records:
        if record["record_kind"] in ("link", "version"):
            value = json.loads(record["scalar_json"])
            target = links if record["record_kind"] == "link" else versions
            target.setdefault(record["subtype"], value.get("identity" if target is links else "value"))
    linked = op["operation_sequence"] > join_since
    anchor = op["started_wall"] - op["start_offset"]
    settled = _settled(op, records, anchor, now_ns)

    def may_affect(start_wall: int | None) -> bool:
        # Unknown start (no ACCEPTED spawn operation links the run): any reclaim may have taken it.
        return floor > 0 and (start_wall is None or floor >= start_wall - RECLAIM_FLOOR_MARGIN_NS)

    direct = may_affect(op["started_wall"])
    absent: EvidenceState = "missing" if direct or settled else "pending"
    primary: list[EvidenceItem] = []
    indexed: tuple[str, str] | None = None
    indexed_reclaim = False
    kind = op["operation_kind"]
    if kind == "provider_attempt" and (attempt := links.get("attempt")) is not None:
        primary.append(_request(db, key, attempt, absent, direct))
        endpoint = versions.get("endpoint")
        if isinstance(endpoint, str) and attempt_has_output(endpoint):
            accepted = ("provider_attempt",) if linked else ("provider_attempt", None)
            row = db.execute(_BY_GROUP, (*key, attempt)).fetchone()
            primary.append(_item("output", attempt, row, accepted, absent, direct))
    elif kind == "tool" and linked and (activity := links.get("activity")) is not None:
        row = db.execute(_BY_GROUP, (*key, activity)).fetchone()
        primary.append(_item("activity", activity, row, ("native_tool",), absent, direct))
        indexed, indexed_reclaim = (_BY_ACTIVITY, activity), direct
    elif kind == "child" and linked and (run := links.get("child")) is not None:
        spawn = db.execute(_SPAWN_START_SQL, (*key, run)).fetchone()[0]
        indexed, indexed_reclaim = (_BY_CHILD, run), may_affect(spawn)
    coverage = "linked" if linked else "before_join_identity"
    reclaim = indexed_reclaim or any(item["reclaim_may_affect"] for item in primary)

    def shape(items: list[EvidenceItem], cursor: str | None) -> EvidencePage:
        return _page(query, "live", kind, coverage, reclaim, primary, items, cursor)

    if indexed is None:
        result = shape([], None)
        if not fits(result):
            raise TooLarge("one operation's evidence does not fit the frame")
        return result
    sql, identity = indexed
    return keyset_page(
        db, sql, [*key, identity], EVIDENCE_ORDER, start, limit=query.limit, fits=fits, shape=shape,
        project=lambda rows: [
            _item(_INDEXED_RELATION[row["series_kind"]], row["series_id"], row, (row["series_kind"],), "missing", indexed_reclaim)
            for row in rows
        ],
    )


def _settled(op: sqlite3.Row, records: list[sqlite3.Row], anchor: int, now_ns: int) -> bool:
    """Whether the producer has had time to send every frame of this operation (§5.2 of the design)."""
    if op["completeness"] == "process_loss":
        return True  # the producer is dead: nothing more can arrive
    terminal = next((r["offset_ns"] for r in records if r["record_kind"] == "terminal"), None)
    if terminal is not None:
        return now_ns >= anchor + terminal + EVIDENCE_SETTLE_NS
    if op["completeness"] == "telemetry_loss" and records:
        # A loss operation is never swept to process_loss; settle it at its last committed record.
        return now_ns >= anchor + max(r["offset_ns"] for r in records) + EVIDENCE_SETTLE_NS
    return False


def _request(db: sqlite3.Connection, key: tuple[str, str], attempt: str, absent: EvidenceState,
             reclaim: bool) -> EvidenceItem:
    content = db.execute(_REQUEST_SQL, (*key, attempt)).fetchone()
    status = db.execute(_TERMINAL_SQL, (*key, attempt)).fetchone()
    return _series_state("request", attempt, content, None if status is None else status[0], (), absent, reclaim)


def _item(relation: Relation, series_id: str, row: sqlite3.Row | None, accepted: tuple[str | None, ...],
          absent: EvidenceState, reclaim: bool) -> EvidenceItem:
    return _series_state(relation, series_id, row, None, accepted, absent, reclaim)


def _series_state(relation: Relation, series_id: str, row: sqlite3.Row | None, request_status: str | None,
                  accepted: tuple[str | None, ...], absent: EvidenceState, reclaim: bool) -> EvidenceItem:
    """The only mapping from stored rows to evidence states.

    ``absent`` is ``missing`` when reclaim may have taken the row or the operation is settled, else
    ``pending``: the reclaim test comes first, so a reclaimed ordinal 0 never shows as pending.
    """
    terminal = reason = child = opened = None
    units = 0
    state: EvidenceState
    if relation == "request":
        terminal = request_status
        if row is not None:
            state, units, opened = "complete", 1, row["created_ns"]
        elif request_status is None:
            state = absent
        elif request_status != "available":
            state, reason = "incomplete", request_status
        else:
            state = "reclaimed"  # committed, then the soft cap reclaimed its content
    elif row is None:
        state = absent
    else:
        terminal, child, opened = row["terminal"], row["child_run_id"], row["opened_ns"]
        if row["series_kind"] not in accepted:
            state = "kind_conflict"  # no content is ever served for it
        else:
            units, reason = row["next_ordinal"], row["incomplete_reason"]
            if terminal is None:
                state = "open"
            elif terminal == "process_lost":
                state = "process_lost"
            elif units == 0:
                state = "receipt_only"
            elif reason is not None:
                state = "incomplete"
            else:
                state = "complete"
    return {
        "relation": relation, "series_id": series_id, "child_run_id": child, "state": state, "terminal": terminal,
        "reason": reason, "units": units, "opened_ns": opened, "reclaim_may_affect": reclaim,
    }
