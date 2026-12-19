"""Owner-checked evidence of one stored operation: the listing (``telemetry_operation_evidence``) and its
verified content slices (``telemetry_content``).

Every join is an exact producer identity: the attempt id (request and output), the activity id
(native activity and its effects), and the child run id (ACP series). ``tool_call_id`` is never a key.
States are read-time states: a ``missing`` row can, rarely, become present on a later read when a late
frame commits (a request transform in a long backlog, or frames still queued on the producer's writer).
A content reference is ``(session, operation, relation, series, unit)``: every read re-derives it from the
operation's stored link facts through ``_series_for``, the same function the listing uses, and the blob key
never leaves this module. Every function here blocks; serve calls it in its read executor and the TUI in its slash worker.
"""

from __future__ import annotations

import json
import sqlite3
import time
import zlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from ...read_page import InvalidParams, TooLarge
from ...session_incarnation import current_owner
from ..final_body import attempt_has_output
from ..owner import SessionOwner
from ..viewer import OperationNotFound
from ..viewer.evidence import (
    CONTENT_SCHEMA,
    EVIDENCE_ORDER,
    EVIDENCE_SCHEMA,
    FINGERPRINT_BITS,
    ContentChunk,
    ContentQuery,
    EvidenceItem,
    EvidenceNotFound,
    EvidencePage,
    EvidenceQuery,
    EvidenceState,
    Relation,
    parse_content,
    parse_evidence,
)
from . import content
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
_BLOB = "b.hash, b.codec, b.representation_version, b.uncompressed_bytes, b.compressed_bytes"
_REQUEST_BLOB_SQL = f"""SELECT {_BLOB} FROM content_attempts a LEFT JOIN content_blobs b ON b.hash=a.blob_hash
    WHERE a.source_session_id=? AND a.source_incarnation_id=? AND a.attempt_id=?"""
_UNIT_BLOB_SQL = f"""SELECT {_BLOB} FROM output_refs r LEFT JOIN content_blobs b ON b.hash=r.blob_hash
    WHERE r.source_session_id=? AND r.source_incarnation_id=? AND r.group_id=? AND r.kind='attempt_output'
    AND r.ordinal=?"""
_TERMINAL_SQL = "SELECT status FROM capture_terminals WHERE session=? AND owner=? AND attempt=?"
_INDEXED_RELATION: dict[str, Relation] = {"effect": "effect", "acp_process": "child_process", "acp_prompt": "child_prompt"}


class _Relations(NamedTuple):
    """The exact relations of one operation, from its stored link and version facts."""

    direct: tuple[tuple[Relation, str, tuple[str | None, ...]], ...]  # (relation, series id, accepted kinds)
    indexed: tuple[str, str] | None  # (SQL, link identity) of its effect or child-series set


class _Operation(NamedTuple):
    row: sqlite3.Row
    records: list[sqlite3.Row]
    linked: bool
    relations: _Relations


class _Series(NamedTuple):
    row: sqlite3.Row | None  # None: expected by a link fact, not stored
    accepted: tuple[str | None, ...]


class TelemetryEvidenceReader:
    """Evidence of one operation of the current root session owner; the client never names an owner."""

    def __init__(self, home: Path, *, now_ns: Callable[[], int] = time.time_ns) -> None:
        self._home = home
        self._now_ns = now_ns

    def operation_evidence(self, params: Mapping[str, object], fits: Fits) -> EvidencePage:
        query = parse_evidence(params)
        page = self._owned(query.session_id, lambda db, owner: _evidence(db, owner, query, fits, self._now_ns()))
        return _page(query, "deleted", None, None, False, [], [], None) if page is None else page

    def content(self, params: Mapping[str, object], fits: Fits) -> ContentChunk:
        query = parse_content(params)
        chunk = self._owned(query.session_id, lambda db, owner: _content(db, owner, query, fits))
        return _chunk(query, "deleted", None, "deleted") if chunk is None else chunk

    def _owned[T](self, session_id: str, read: Callable[[sqlite3.Connection, SessionOwner], T]) -> T | None:
        """``read`` for the current owner, or None when the owner is gone before or after the read."""
        owner: SessionOwner | None = None

        def run(db: sqlite3.Connection) -> T | None:
            nonlocal owner
            owner = current_owner(self._home, session_id)
            return None if owner is None else read(db, owner)

        try:
            result = _snapshot(self._home, run)
        except (InvalidParams, OperationNotFound, EvidenceNotFound, TooLarge):
            if owner is None or owner.liveness(self._home) == "live":
                raise
        else:
            if result is not None and owner is not None and owner.liveness(self._home) == "live":
                return result
        return None


def _page(query: EvidenceQuery, owner_state, kind, coverage, reclaim, primary, items, cursor) -> EvidencePage:
    return {
        "schema": EVIDENCE_SCHEMA, "session_id": query.session_id, "owner_state": owner_state,
        "operation_id": query.operation_id, "operation_kind": kind, "join_coverage": coverage,
        "reclaim_may_affect": reclaim, "primary": primary, "items": items, "next_cursor": cursor,
    }


def _chunk(query: ContentQuery, owner_state, units, state, total=None, text=None, next_offset=None) -> ContentChunk:
    return {
        "schema": CONTENT_SCHEMA, "session_id": query.session_id, "owner_state": owner_state,
        "operation_id": query.operation_id, "relation": query.relation, "series_id": query.series_id,
        "unit": query.unit, "units": units, "state": state,
        "representation": "canonical_v2" if state == "available" else None,
        "total_bytes": total, "offset": query.offset, "text": text, "next_offset": next_offset,
    }


def _load(db: sqlite3.Connection, key: tuple[str, str], operation_id: str) -> _Operation | None:
    op = db.execute(_OPERATION_SQL, (*key, operation_id)).fetchone()
    if op is None:
        return None
    (join_since,) = db.execute("SELECT join_identity_since_sequence FROM viewer_meta").fetchone()
    records = db.execute(_RECORDS_SQL, (operation_id,)).fetchall()
    links: dict[str, str] = {}
    versions: dict[str, object] = {}
    for record in records:
        if record["record_kind"] in ("link", "version"):
            value = json.loads(record["scalar_json"])
            target = links if record["record_kind"] == "link" else versions
            target.setdefault(record["subtype"], value.get("identity" if target is links else "value"))
    linked = op["operation_sequence"] > join_since
    return _Operation(op, records, linked, _relations(op["operation_kind"], links, versions, linked))


def _relations(kind: str, links: Mapping[str, str], versions: Mapping[str, object], linked: bool) -> _Relations:
    """Per operation kind: its direct series and its indexed set (design §5.1)."""
    if kind == "provider_attempt" and (attempt := links.get("attempt")) is not None:
        request: tuple[Relation, str, tuple[str | None, ...]] = ("request", attempt, ())
        endpoint = versions.get("endpoint")
        if not (isinstance(endpoint, str) and attempt_has_output(endpoint)):
            return _Relations((request,), None)
        accepted = ("provider_attempt",) if linked else ("provider_attempt", None)
        return _Relations((request, ("output", attempt, accepted)), None)
    if not linked:
        return _Relations((), None)
    if kind == "tool" and (activity := links.get("activity")) is not None:
        return _Relations((("activity", activity, ("native_tool",)),), (_BY_ACTIVITY, activity))
    if kind == "child" and (run := links.get("child")) is not None:
        return _Relations((), (_BY_CHILD, run))
    return _Relations((), None)


def _series_for(db: sqlite3.Connection, key: tuple[str, str], relations: _Relations, relation: Relation,
                series_id: str) -> _Series | None:
    """One series the operation's evidence lists, or None: the listing and content authorization both use it."""
    for direct in relations.direct:
        if direct[:2] == (relation, series_id):
            return _direct(db, key, direct)
    if relations.indexed is not None:
        sql, identity = relations.indexed
        row = db.execute(f"{sql} AND o.group_id=?", (*key, identity, series_id)).fetchone()
        if row is not None and _INDEXED_RELATION.get(row["series_kind"]) == relation:
            return _Series(row, (row["series_kind"],))
    return None


def _direct(db: sqlite3.Connection, key: tuple[str, str], direct: tuple[Relation, str, tuple[str | None, ...]]) -> _Series:
    relation, series_id, accepted = direct
    return _Series(db.execute(_REQUEST_SQL if relation == "request" else _BY_GROUP, (*key, series_id)).fetchone(), accepted)


def _evidence(db: sqlite3.Connection, owner: SessionOwner, query: EvidenceQuery, fits: Fits, now_ns: int) -> EvidencePage:
    key = (owner.source_session_id, owner.source_incarnation_id)
    fingerprint = int.from_bytes(sha256(owner.source_incarnation_id.encode("ascii")).digest()[:8], "big") >> (64 - FINGERPRINT_BITS)
    start = query.cursor
    if start.position is None:
        start = replace(start, pinned=(fingerprint,))
    elif start.pinned != (fingerprint,):
        raise InvalidParams("invalid cursor")
    operation = _load(db, key, query.operation_id)
    if operation is None:
        raise OperationNotFound(query.operation_id)
    op, relations = operation.row, operation.relations
    (floor,) = db.execute("SELECT content_reclaimed_through_ns FROM viewer_meta").fetchone()

    def may_affect(start_wall: int | None) -> bool:
        # Unknown start (no ACCEPTED spawn operation links the run): any reclaim may have taken it.
        return floor > 0 and (start_wall is None or floor >= start_wall - RECLAIM_FLOOR_MARGIN_NS)

    direct = may_affect(op["started_wall"])
    settled = _settled(op, operation.records, op["started_wall"] - op["start_offset"], now_ns)
    absent: EvidenceState = "missing" if direct or settled else "pending"
    primary: list[EvidenceItem] = []
    for direct_relation in relations.direct:
        relation, series_id, _ = direct_relation
        series = _direct(db, key, direct_relation)
        status = db.execute(_TERMINAL_SQL, (*key, series_id)).fetchone() if relation == "request" else None
        primary.append(_series_state(relation, series_id, series.row, None if status is None else status[0],
                                     series.accepted, absent, direct))
    indexed_reclaim = False
    if relations.indexed is not None and op["operation_kind"] == "child":
        indexed_reclaim = may_affect(db.execute(_SPAWN_START_SQL, (*key, relations.indexed[1])).fetchone()[0])
    elif relations.indexed is not None:
        indexed_reclaim = direct
    coverage = "linked" if operation.linked else "before_join_identity"
    reclaim = indexed_reclaim or any(item["reclaim_may_affect"] for item in primary)

    def shape(items: list[EvidenceItem], cursor: str | None) -> EvidencePage:
        return _page(query, "live", op["operation_kind"], coverage, reclaim, primary, items, cursor)

    if relations.indexed is None:
        result = shape([], None)
        if not fits(result):
            raise TooLarge("one operation's evidence does not fit the frame")
        return result
    sql, identity = relations.indexed
    return keyset_page(
        db, sql, [*key, identity], EVIDENCE_ORDER, start, limit=query.limit, fits=fits, shape=shape,
        project=lambda rows: [
            _series_state(_INDEXED_RELATION[row["series_kind"]], row["series_id"], row, None, (row["series_kind"],),
                          "missing", indexed_reclaim)
            for row in rows
        ],
    )


def _content(db: sqlite3.Connection, owner: SessionOwner, query: ContentQuery, fits: Fits) -> ContentChunk:
    """One verified slice of one unit of a listed series; every refusal is the same ``EvidenceNotFound``."""
    key = (owner.source_session_id, owner.source_incarnation_id)
    operation = _load(db, key, query.operation_id)
    series = None if operation is None else _series_for(db, key, operation.relations, query.relation, query.series_id)
    item = None if series is None or series.row is None else _series_state(
        query.relation, query.series_id, series.row, None, series.accepted, "missing", False)
    if item is None or item["state"] == "kind_conflict" or query.unit >= item["units"]:
        raise EvidenceNotFound(query.operation_id, query.relation, query.series_id)
    state, total, window = _unit_window(db, key, query)
    if state != "available":
        return _chunk(query, "live", item["units"], state)
    if window and window[0] & 0xC0 == 0x80:
        raise InvalidParams("content offset is inside a character")
    end = len(window) if len(window) <= query.limit else _char_boundary(window, query.limit)
    try:
        text = window[:end].decode("utf-8")
    except UnicodeDecodeError:  # verified bytes that are not UTF-8: the stored unit is not canonical text
        return _chunk(query, "live", item["units"], "corrupt")
    next_offset = query.offset + end if query.offset + end < total else None
    result = _chunk(query, "live", item["units"], "available", total, text, next_offset)
    if not fits(result):
        raise TooLarge("one content slice does not fit the frame")
    return result


def _unit_window(db: sqlite3.Connection, key: tuple[str, str], query: ContentQuery) -> tuple[str, int, bytes]:
    """The verified window of one authorized unit, read one byte past ``limit``, as ``(state, total, window)``.

    The blob key stays inside this function. ``state`` is ``missing`` or ``corrupt`` with an empty window
    when nothing can be served; an offset past the end of a present unit is ``InvalidParams``.
    """
    if query.relation == "request":  # one unit: the request body
        blob = db.execute(_REQUEST_BLOB_SQL, (*key, query.series_id)).fetchone()
    else:
        blob = db.execute(_UNIT_BLOB_SQL, (*key, query.series_id, query.unit)).fetchone()
    if blob is None or blob["hash"] is None:  # the batch or its blob row is gone
        return "missing", 0, b""
    total = blob["uncompressed_bytes"]
    if query.offset > total:
        raise InvalidParams("content offset is past the end of the unit")
    try:
        if blob["codec"] != "zlib" or blob["representation_version"] != 2:
            raise ValueError("not a canonical v2 blob")
        # One byte past the limit shows whether the cut falls inside a character.
        window = content.read_v2_slice(db, blob["hash"], total, blob["compressed_bytes"], query.offset, query.limit + 1)
    except content._MissingBlobPayload:
        return "missing", total, b""
    except (ValueError, zlib.error):  # hash, size, or framing: never served
        return "corrupt", total, b""
    return "available", total, window


def _char_boundary(window: bytes, end: int) -> int:
    """Move ``end`` back to the start of the UTF-8 character it falls in."""
    while end > 0 and window[end] & 0xC0 == 0x80:
        end -= 1
    return end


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
