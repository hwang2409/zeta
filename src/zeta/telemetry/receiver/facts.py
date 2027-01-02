"""SQLite adapter for scalar facts; all mutations run on the receiver writer."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from ..capture_control import ControlRefused
from ..facts import (
    MAX_OPERATION_BYTES,
    Anchor,
    Batch,
    Decision,
    DecisionFact,
    Dimension,
    FactOwner,
    Kind,
    Operation,
    OperationOutcome,
    OwnerTransitionSpec,
    Record,
    Result,
    Scalar,
    VersionFact,
    canonical,
    scalar,
    validate_member,
    validate_owner,
)
from ..owner import (
    HomeOwner,
    SessionOwner,
    owner_liveness,
    owner_scope,
    owner_storage_key,
)
from .process import _read_home_id

SCHEMA = (
    """CREATE TABLE fact_generations (
        generation TEXT PRIMARY KEY, home_id TEXT NOT NULL, pid INTEGER NOT NULL,
        birth TEXT NOT NULL, wall_ns INTEGER NOT NULL, monotonic_ns INTEGER NOT NULL,
        process_kind TEXT NOT NULL, predecessor TEXT, anchor_sequence INTEGER NOT NULL UNIQUE,
        order_state TEXT NOT NULL
    ) STRICT""",
    """CREATE TABLE fact_operations (
        operation_id TEXT PRIMARY KEY, owner_scope TEXT NOT NULL CHECK(owner_scope IN ('session','home','project','proxy','probe')),
        owner_id TEXT NOT NULL, incarnation TEXT NOT NULL,
        subject_id TEXT, subject_incarnation TEXT,
        generation TEXT NOT NULL REFERENCES fact_generations,
        operation_sequence INTEGER NOT NULL UNIQUE, operation_kind TEXT NOT NULL,
        parent_id TEXT, turn_id TEXT, turn_number INTEGER,
        start_offset INTEGER NOT NULL, started_wall INTEGER NOT NULL,
        terminal_kind TEXT, completeness TEXT NOT NULL,
        last_ordinal INTEGER NOT NULL
    ) STRICT""",
    """CREATE TABLE fact_records (
        operation_id TEXT NOT NULL REFERENCES fact_operations ON DELETE CASCADE,
        ordinal INTEGER NOT NULL CHECK(ordinal BETWEEN 0 AND 255),
        record_kind TEXT NOT NULL, subtype TEXT NOT NULL, offset_ns INTEGER NOT NULL CHECK(offset_ns >= 0),
        scalar_json TEXT NOT NULL CHECK(length(scalar_json) BETWEEN 2 AND 16384),
        PRIMARY KEY(operation_id, ordinal)
    ) STRICT""",
    "CREATE INDEX fact_owner_page ON fact_operations(owner_scope, owner_id, incarnation, operation_sequence, operation_id)",
    """CREATE INDEX fact_turn_page ON fact_operations(owner_scope, owner_id, incarnation, turn_id,
        operation_sequence, operation_id) WHERE turn_id IS NOT NULL""",
    """CREATE INDEX fact_parent_page ON fact_operations(owner_scope, owner_id, incarnation, parent_id,
        operation_sequence, operation_id) WHERE parent_id IS NOT NULL""",
    "CREATE INDEX fact_subject ON fact_operations(subject_id, subject_incarnation)",
)


def liveness(owner: FactOwner, home: Path) -> str:
    if not isinstance(owner, HomeOwner):
        return owner_liveness(owner, home)
    try:
        return 'live' if _read_home_id(home / 'telemetry' / 'home-id') == owner.home_id else 'content_invalid'
    except (OSError, RuntimeError):
        return 'content_invalid'


def _sequence(db: sqlite3.Connection) -> int:
    return db.execute('UPDATE viewer_meta SET committed_sequence=committed_sequence+1 RETURNING committed_sequence').fetchone()[0]


def _anchor(db: sqlite3.Connection, home: Path, batch: Batch) -> None:
    a = batch.anchor
    home_id = _read_home_id(home / 'telemetry' / 'home-id')
    identity = (home_id, a.pid, canonical(a.birth), a.wall_ns, a.monotonic_ns, a.process_kind, a.predecessor)
    prior = db.execute('SELECT home_id,pid,birth,wall_ns,monotonic_ns,process_kind,predecessor FROM fact_generations WHERE generation=?',
                       (a.generation,)).fetchone()
    if prior is not None:
        if tuple(prior) != identity:
            raise ValueError('generation anchor conflict')
        return
    order = 'observed_only'
    if a.predecessor is not None:
        valid = db.execute('SELECT 1 FROM fact_generations WHERE generation=? AND home_id=?',
                           (a.predecessor, home_id)).fetchone()
        order = 'causal_predecessor' if valid and a.predecessor != a.generation else 'unknown_order'
    db.execute('INSERT INTO fact_generations VALUES (?,?,?,?,?,?,?,?,?,?)', (a.generation, *identity, _sequence(db), order))


def _key(owner: FactOwner) -> tuple[str, str, str]:
    return owner_scope(owner), *owner_storage_key(owner)


def _open(db: sqlite3.Connection, batch: Batch, spec: Operation | OwnerTransitionSpec) -> None:
    validate_owner(batch.owner, spec.kind)
    subject = spec.subject_owner
    parent, turn, number = (spec.parent_id, spec.turn_id, spec.turn_number) if isinstance(spec, Operation) else (None, None, None)
    db.execute('''INSERT INTO fact_operations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''', (
        batch.operation_id, *_key(batch.owner), *(owner_storage_key(subject) if subject else (None, None)),
        batch.anchor.generation, _sequence(db), spec.kind, parent, turn, number, batch.started_ns,
        batch.anchor.wall_ns + batch.started_ns, None, 'open', -1,
    ))


def _insert(db: sqlite3.Connection, batch: Batch, home: Path) -> tuple[str | None, int]:
    record, uncertain = batch.record, batch.uncertain
    operation_id = batch.operation_id
    row = db.execute('''SELECT owner_scope,owner_id,incarnation,generation,start_offset,operation_kind,
                               completeness,last_ordinal,terminal_kind
                        FROM fact_operations WHERE operation_id=?''', (operation_id,)).fetchone()
    if row is None and (record is None or record.ordinal != 0):
        # Capacity can evict an opening before its age cutoff. Never resurrect it.
        if uncertain is not None:
            return 'facts_expired_report', 0
        raise ValueError('opening not retained')
    _anchor(db, home, batch)
    identity = (*_key(batch.owner), batch.anchor.generation, batch.started_ns)
    if row is None:
        if not isinstance(record.fact, (Operation, OwnerTransitionSpec)) or record.offset_ns != batch.started_ns:
            raise ValueError('invalid opening')
        _open(db, batch, record.fact)
        kind, completeness, committed, terminal = record.fact.kind, 'open', -1, None
    else:
        if tuple(row[:5]) != identity:
            raise ValueError('operation identity conflict')
        kind, completeness, committed, terminal = Kind(row[5]), *row[6:]
    previous = db.execute('SELECT offset_ns FROM fact_records WHERE operation_id=? AND ordinal=?',
                          (operation_id, committed)).fetchone()
    offset = previous[0] if previous else batch.started_ns
    if record is not None:
        fact = record.fact
        tag, data = scalar(fact)
        subtype = (fact.kind.value if isinstance(fact, (Operation, OwnerTransitionSpec, OperationOutcome))
                   else tag)
        # Subtypes are closed typed dimensions, not arbitrary scalar values.
        if tag in ('decision', 'phase', 'version', 'link'):
            subtype = getattr(fact, {'decision': 'trigger', 'phase': 'name', 'version': 'dimension', 'link': 'kind'}[tag])
        payload = ('open' if tag == 'owner_transition' else tag, subtype, record.offset_ns, data)
        if record.ordinal <= committed:
            stored = db.execute('SELECT record_kind,subtype,offset_ns,scalar_json FROM fact_records WHERE operation_id=? AND ordinal=?',
                                (operation_id, record.ordinal)).fetchone()
            if stored is None or tuple(stored) != payload:
                db.execute("UPDATE fact_operations SET completeness='telemetry_loss' WHERE operation_id=?", (operation_id,))
                return 'facts_idempotence_conflict', 0
            return None, 0
    if record is None and uncertain.last <= committed:
        return None, 0
    inserted = 0
    if uncertain is not None and uncertain.last > committed:
        if (uncertain.first > committed + 1 or committed < 0 or terminal is not None
                or uncertain.offset_ns < offset or record is not None and uncertain.last >= record.ordinal):
            raise ValueError('invalid reconciliation suffix')
        db.executemany('INSERT INTO fact_records VALUES (?,?,?,?,?,?)', (
            (operation_id, ordinal, 'loss', 'uncertain', uncertain.offset_ns, '{}')
            for ordinal in range(committed + 1, uncertain.last + 1)
        ))
        inserted += uncertain.last - committed
        committed, offset, completeness = uncertain.last, uncertain.offset_ns, 'telemetry_loss'
    if record is not None:
        if record.ordinal != committed + 1 or record.offset_ns < offset or terminal is not None:
            raise ValueError('invalid fact position')
        if isinstance(record.fact, (Operation, OwnerTransitionSpec)) != (record.ordinal == 0):
            raise ValueError('unexpected opening')
        validate_member(kind, record.fact, record.offset_ns, batch.started_ns)
        used = db.execute('SELECT COALESCE(SUM(length(scalar_json)),0) FROM fact_records WHERE operation_id=?',
                          (operation_id,)).fetchone()[0]
        if used + len(payload[-1]) > MAX_OPERATION_BYTES:
            raise ValueError('fact operation budget')
        db.execute('INSERT INTO fact_records VALUES (?,?,?,?,?,?)', (operation_id, record.ordinal, *payload))
        inserted += 1
        committed = record.ordinal
        if isinstance(record.fact, OperationOutcome):
            terminal = record.fact.result
            if completeness == 'open':
                completeness = 'complete'
    db.execute('UPDATE fact_operations SET last_ordinal=?,completeness=?,terminal_kind=? WHERE operation_id=?',
               (committed, completeness, terminal, operation_id))
    return None, inserted


def commit(db: sqlite3.Connection, home: Path, batch: Batch, cutoff: int, *, admits_raw: Callable[[], bool]) -> tuple[str | None, int]:
    db.execute('BEGIN IMMEDIATE')
    try:
        if batch.anchor.wall_ns + batch.started_ns < cutoff:
            db.rollback()
            return ('facts_expired_report' if batch.uncertain is not None else 'facts_expired_record'), 0
        state = liveness(batch.owner, home)
        if state != 'live':
            raise ControlRefused(state)
        if not admits_raw() and batch.anchor.wall_ns + batch.started_ns >= cutoff:
            raise ControlRefused('capacity_refused')
        result = _insert(db, batch, home)
        state = liveness(batch.owner, home)
        if state != 'live':
            raise ControlRefused(state)
        db.commit()
        return result
    except ControlRefused:
        db.rollback()
        raise
    except (TypeError, ValueError, KeyError) as exc:
        db.rollback()
        raise ControlRefused('content_invalid') from exc
    except BaseException:
        db.rollback()
        raise


def last_operation_sequence(db: sqlite3.Connection) -> int:
    return db.execute('SELECT COALESCE(MAX(operation_sequence), 0) FROM fact_operations').fetchone()[0]


def prune(db: sqlite3.Connection, cutoff: int) -> int:
    return _prune(db, 'started_wall < ?', cutoff)


def prune_through(db: sqlite3.Connection, sequence: int) -> int:
    return _prune(db, 'operation_sequence <= ?', sequence)


def _prune(db: sqlite3.Connection, predicate: str, value: int) -> int:
    # Limit operation count as one operation can carry up to 256 records.
    with db:
        deleted = db.execute(f'''DELETE FROM fact_operations WHERE operation_id IN (
            SELECT operation_id FROM fact_operations WHERE {predicate} ORDER BY operation_sequence LIMIT 16
        )''', (value,)).rowcount
        db.execute('''DELETE FROM fact_generations WHERE generation IN (
            SELECT g.generation FROM fact_generations g WHERE NOT EXISTS (
                SELECT 1 FROM fact_operations o WHERE o.generation=g.generation
            ) LIMIT 16
        )''')
    return deleted


def page(db: sqlite3.Connection, owner: FactOwner, after: tuple[int, str], limit: int,
         turn_id: str | None, parent_operation_id: str | None) -> list[dict]:
    match turn_id, parent_operation_id:
        case str(), None:
            where, values = 'AND turn_id=?', (turn_id,)
        case None, str():
            where, values = 'AND parent_id=?', (parent_operation_id,)
        case _:
            where, values = '', ()
    rows = db.execute(f'''SELECT o.*, g.order_state, g.anchor_sequence, g.wall_ns, g.monotonic_ns
        FROM fact_operations o JOIN fact_generations g USING (generation)
        WHERE owner_scope=? AND owner_id=? AND incarnation=? {where}
        AND (operation_sequence,operation_id) > (?,?) ORDER BY operation_sequence,operation_id LIMIT ?
    ''', (*_key(owner), *values, *after, limit)).fetchall()
    operations = {row['operation_id']: {**dict(row), 'records': []} for row in rows}
    for row in _records(db, tuple(operations)):
        operations[row['operation_id']]['records'].append(row)
    return list(operations.values())


def _records(db: sqlite3.Connection, operation_ids: tuple[str, ...]) -> Iterator[dict]:
    if operation_ids:
        marks = ','.join('?' for _ in operation_ids)
        for record in db.execute(f'''SELECT * FROM fact_records WHERE operation_id IN ({marks})
            ORDER BY operation_id,ordinal''', operation_ids):
            row = dict(record)
            row['scalar'] = json.loads(row.pop('scalar_json'))
            yield row


@lru_cache(maxsize=1)
def _receiver_anchor(pid: int) -> Anchor:
    from ..attempt_output import _birth

    wall, monotonic = time.time_ns(), time.monotonic_ns()
    return Anchor(uuid4().hex, pid, _birth(pid), wall, monotonic, 'receiver')


def receiver_anchor() -> tuple[Anchor, int]:
    anchor = _receiver_anchor(os.getpid())
    return anchor, time.monotonic_ns() - anchor.monotonic_ns


def owner_transition(db: sqlite3.Connection, home: Path, subject: SessionOwner, current: SessionOwner | None) -> None:
    """Project a stale owner observation in the caller's purge transaction."""
    from hashlib import sha256

    try:
        owner = HomeOwner(_read_home_id(home / 'telemetry' / 'home-id'))
    except (OSError, RuntimeError):
        return
    key = 'owner-transition', owner.home_id, owner_storage_key(subject), owner_storage_key(current) if current else None
    operation_id = sha256(canonical(key).encode()).hexdigest()[:32]
    if db.execute('SELECT 1 FROM fact_operations WHERE operation_id=?', (operation_id,)).fetchone():
        return
    anchor, offset = receiver_anchor()
    spec = OwnerTransitionSpec(subject, current, time.time_ns())
    outcome = OperationOutcome(spec.kind, Result.SOURCE_ABSENT if current is None else Result.SOURCE_REPLACED)
    batch = Batch(owner, operation_id, anchor, offset, Record(0, offset, spec))
    _insert(db, batch, home)
    _insert(db, Batch(owner, operation_id, anchor, offset, Record(1, offset, outcome)), home)


def sweep(db: sqlite3.Connection, home: Path, after: int) -> int | None:
    """Advance a bounded maintenance cursor over exact owner and process identities."""
    from ...session_incarnation import current_owner
    from ...tools._shared._external_identity import identity
    from .content import session_gone

    rows = db.execute('''SELECT operation_sequence, operation_id, owner_scope, owner_id, incarnation,
                                pid, birth, terminal_kind, completeness
                         FROM fact_operations JOIN fact_generations USING (generation)
                         WHERE operation_sequence > ? ORDER BY operation_sequence LIMIT 16''', (after,)).fetchall()
    for _, operation, scope, owner_id, incarnation, pid, birth, terminal, completeness in rows:
        if scope == 'session':
            subject = SessionOwner(owner_id, incarnation)
            current = current_owner(home, owner_id)
            if current is None and not session_gone(subject, home):
                current = subject  # a transient error hid a live session: keep its facts this pass
            if current != subject:
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    db.execute('DELETE FROM fact_operations WHERE operation_id=?', (operation,))
                    # Keep purge independent of whether an observation can be written.
                    db.execute('SAVEPOINT owner_fact')
                    try:
                        owner_transition(db, home, subject, current)
                    except (sqlite3.Error, OSError, ValueError):
                        db.execute('ROLLBACK TO owner_fact')
                    finally:
                        db.execute('RELEASE owner_fact')
                continue
        birth = tuple(json.loads(birth))
        if terminal is None and completeness == 'open' and birth:
            try:
                actor = identity(pid)
            except OSError:
                continue
            if actor is None or actor.zombie or actor.birth != birth:
                db.execute("UPDATE fact_operations SET completeness='process_loss' WHERE operation_id=?", (operation,))
    return rows[-1][0] if rows else None


def internal(db: sqlite3.Connection, home: Path, kind: Kind, facts: tuple[Scalar, ...],
             *, result: Result = Result.SUCCESS) -> None:
    """Write a finite receiver observation on the same writer as external batches."""
    try:
        owner = HomeOwner(_read_home_id(home / 'telemetry' / 'home-id'))
    except FileNotFoundError:
        return  # The home has not enabled a receiver identity.
    anchor, offset = receiver_anchor()
    operation_id = uuid4().hex
    with db:
        db.execute('BEGIN IMMEDIATE')
        for ordinal, fact in enumerate((Operation(kind), *facts, OperationOutcome(kind, result))):
            _insert(db, Batch(owner, operation_id, anchor, offset, Record(ordinal, offset, fact)), home)


def startup(db: sqlite3.Connection, home: Path, schema_version: int) -> None:
    import sys

    from ..health import build_identity

    version, sha = build_identity()
    platform = sys.platform if sys.platform in {'linux', 'darwin'} else None
    provenance = (
        VersionFact(Dimension.ZETA, version),
        VersionFact(Dimension.BUILD, sha, None if sha is not None else 'unavailable'),
        VersionFact(Dimension.DIRTY, reason='not_observable'),
        VersionFact(Dimension.PYTHON, '.'.join(map(str, sys.version_info[:3]))),
        VersionFact(Dimension.PLATFORM, platform, None if platform is not None else 'not_observable'),
    )
    # Invalid installation metadata must not suppress the schema startup facts.
    versions = []
    for fact in provenance:
        try:
            scalar(fact)
        except (ValueError, TypeError):
            fact = VersionFact(fact.dimension, reason='unavailable')
        versions.append(fact)
    internal(db, home, Kind.RESTART, (
        *versions,
        VersionFact(Dimension.FACT_SCHEMA, 1),
        VersionFact(Dimension.TELEMETRY_SCHEMA, schema_version),
        VersionFact(Dimension.PAGE_SIZE, db.execute('PRAGMA page_size').fetchone()[0]),
    ))


def sandbox_ready(db: sqlite3.Connection, home: Path) -> None:
    import sys

    # CaptureWorker.start() can succeed only after the descriptor policy takes.
    backend = {'darwin': 'darwin_descriptor_only', 'linux': 'linux_descriptor_only'}.get(sys.platform)
    value = (VersionFact(Dimension.SANDBOX, backend) if backend is not None
             else VersionFact(Dimension.SANDBOX, reason='not_observable'))
    internal(db, home, Kind.RESTART, (value,))


def capacity(db: sqlite3.Connection, home: Path, before, after) -> None:
    from ..health import CapacityState

    if before.capacity_state == after.capacity_state:
        return
    trigger = {
        CapacityState.REFUSING: Decision.CAPACITY_REFUSED,
        CapacityState.RECLAIMING: Decision.RECLAIM,
        CapacityState.RECLAIM_STALLED: Decision.STALL,
        CapacityState.AVAILABLE: Decision.RESUME,
    }[after.capacity_state]
    internal(db, home, Kind.RECLAIM, (DecisionFact(trigger, before.used_bytes, after.used_bytes),))


def checkpoint(db: sqlite3.Connection, home: Path, *, succeeded: bool, busy: bool,
               before: int | None, after: int | None, deleted_rows: int | None = None,
               reclaimed_pages: int | None = None) -> None:
    internal(db, home, Kind.RECLAIM, (
        DecisionFact(Decision.CHECKPOINT_BUSY if busy else Decision.CHECKPOINT, before, after,
                     deleted_rows=deleted_rows, reclaimed_pages=reclaimed_pages),
    ), result=Result.SUCCESS if succeeded else Result.REFUSED if busy else Result.FAILED)
