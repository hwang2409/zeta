"""Control transactions; called only on the receiver SQLite writer thread."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..capture_control import (
    CONTROL_COUNTER_MAX,
    DAY_NS,
    INIT_NS,
    Batch,
    ControlRefused,
)
from ..owner import owner_from_storage_key, owner_liveness

SCHEMA = (
    "CREATE TABLE capture_clock (singleton INTEGER PRIMARY KEY CHECK(singleton=1), high_water INTEGER NOT NULL)",
    """CREATE TABLE capture_incarnations (
        id TEXT PRIMARY KEY, token_hash BLOB, init_expires INTEGER NOT NULL,
        established INTEGER NOT NULL DEFAULT 0, expires INTEGER NOT NULL,
        watermark BLOB NOT NULL DEFAULT X'0000000000000000', replay_until INTEGER,
        closed INTEGER NOT NULL DEFAULT 0, drained BLOB
    ) WITHOUT ROWID""",
    "CREATE INDEX capture_expiry ON capture_incarnations(expires)",
    "CREATE INDEX capture_initialization ON capture_incarnations(init_expires) WHERE token_hash IS NOT NULL",
    "CREATE INDEX capture_replay ON capture_incarnations(replay_until) WHERE replay_until IS NOT NULL",
    """CREATE TABLE capture_commits (
        incarnation TEXT NOT NULL REFERENCES capture_incarnations(id) ON DELETE CASCADE,
        sequence BLOB NOT NULL, safe_payload_hash BLOB NOT NULL, committed_at INTEGER NOT NULL,
        PRIMARY KEY(incarnation,sequence)
    ) WITHOUT ROWID""",
    """CREATE TABLE capture_control_counts (
        day INTEGER NOT NULL, reason TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY(day,reason)
    ) WITHOUT ROWID""",
    """CREATE TABLE capture_terminals (
        session TEXT NOT NULL, owner TEXT NOT NULL, attempt TEXT NOT NULL,
        status TEXT NOT NULL, committed_at INTEGER NOT NULL, PRIMARY KEY(session,owner,attempt)
    ) WITHOUT ROWID""",
    "CREATE INDEX capture_terminal_age ON capture_terminals(committed_at)",
)


@dataclass(frozen=True, slots=True)
class Request:
    action: str
    incarnation: str = ""
    token: str | None = None
    seq: int = 0
    batch: Batch | None = None
    fault: Callable[[str, dict[str, object]], None] | None = None


def _advance_time(db: sqlite3.Connection, now: int) -> None:
    result = db.execute("SELECT high_water FROM capture_clock WHERE singleton=1").fetchone()
    if result and now < result[0]:
        raise ControlRefused("clock_regressed")
    if not result or now > result[0]:
        db.execute("INSERT INTO capture_clock VALUES(1,?) ON CONFLICT DO UPDATE SET high_water=excluded.high_water", (now,))


def _retire(db: sqlite3.Connection, now: int) -> None:
    db.execute("DELETE FROM capture_incarnations WHERE expires<=? OR replay_until<=?",
               (now - DAY_NS, now))
    db.execute("DELETE FROM capture_incarnations WHERE token_hash IS NOT NULL AND init_expires<=? AND established=0", (now,))
    db.execute("UPDATE capture_incarnations SET token_hash=NULL WHERE token_hash IS NOT NULL AND init_expires<=?", (now,))


def _apply(db: sqlite3.Connection, home: Path, batch: Batch, now: int) -> None:
    for entry in batch.entries:
        owner = owner_from_storage_key(entry.session, entry.owner)
        if owner_liveness(owner, home) == "live":
            key = (entry.session, entry.owner, entry.attempt)
            committed = db.execute(
                "SELECT 1 FROM content_attempts WHERE source_session_id=? AND source_incarnation_id=? AND attempt_id=?",
                key,
            ).fetchone()
            if not committed and entry.status == "available":
                raise ControlRefused("control_invalid")
            # A disconnect after content commit does not undo that commit.
            status = "available" if committed else entry.status
            db.execute("INSERT OR IGNORE INTO capture_terminals VALUES(?,?,?,?,?)", (*key, status, now))
    db.executemany("""INSERT INTO capture_control_counts VALUES(?,?,?) ON CONFLICT(day,reason)
                   DO UPDATE SET count=count+min(excluded.count,?-count)""",
                   ((now // DAY_NS, reason, count, CONTROL_COUNTER_MAX) for reason, count in batch.counters))


def apply_receiver_terminals(
    db: sqlite3.Connection, home: Path, entries: tuple[tuple[str, str, str, str], ...], now: int,
) -> None:
    """Write receiver-decided capture terminals ``(session, owner, attempt, status)`` in one transaction.

    The rule is ``_apply``'s: no row for an owner that is gone, and committed content wins.
    Liveness is read once per owner.
    """
    live: dict[tuple[str, str], bool] = {}
    with db:
        db.execute("BEGIN IMMEDIATE")
        for session, owner_id, attempt, status in entries:
            if (session, owner_id) not in live:
                live[(session, owner_id)] = owner_liveness(owner_from_storage_key(session, owner_id), home) == "live"
            if not live[(session, owner_id)]:
                continue
            key = (session, owner_id, attempt)
            committed = db.execute(
                "SELECT 1 FROM content_attempts WHERE source_session_id=? AND source_incarnation_id=? AND attempt_id=?",
                key,
            ).fetchone()
            db.execute("INSERT OR IGNORE INTO capture_terminals VALUES(?,?,?,?,?)",
                       (*key, "available" if committed else status, now))


def _command(db: sqlite3.Connection, home: Path, request: Request, now: int) -> dict:
    action = request.action
    if action == "sweep":
        db.execute("DELETE FROM capture_control_counts WHERE day<?", (now // DAY_NS - 89,))
        db.execute("DELETE FROM capture_terminals WHERE committed_at<=?", (now - 90 * DAY_NS,))
        return {}
    if action == "lease":
        incarnation, token = secrets.token_hex(16), secrets.token_hex(16)
        db.execute("INSERT INTO capture_incarnations(id,token_hash,init_expires,expires) VALUES(?,?,?,?)",
                   (incarnation, hashlib.sha256(token.encode()).digest(), now + INIT_NS, now + 89 * DAY_NS))
        return {"incarnation": incarnation, "token": token, "init_expires_at": now + INIT_NS}
    incarnation = request.incarnation
    row = db.execute("""SELECT token_hash, init_expires, established, expires, watermark, replay_until, closed, drained
                        FROM capture_incarnations WHERE id=?""", (incarnation,)).fetchone()
    if action == "new":
        if not row or row[0] is None or not hmac.compare_digest(row[0], hashlib.sha256(request.token.encode()).digest()):
            raise ControlRefused("control_invalid_lease")
        if not row[2]:
            db.execute("UPDATE capture_incarnations SET established=1 WHERE id=?", (incarnation,))
    elif not row or not row[2]:
        if action == "resume":
            return {"history_state": "control_outcome_unknown", "watermark": 0, "retire_at": None}
        raise ControlRefused("control_outcome_unknown")
    _, _, _, expires, watermark_raw, replay_until, closed, drained = row
    watermark = int.from_bytes(watermark_raw)
    if now >= expires and replay_until is None:
        if action == "resume":
            return {"history_state": "control_history_lost", "watermark": watermark, "retire_at": None}
        raise ControlRefused("control_history_lost")
    if action in {"resume", "new"}:
        return {"history_state": "current", "watermark": watermark, "retire_at": expires}
    if action == "batch":
        batch = request.batch
        if batch is None or batch.incarnation != incarnation:
            raise ControlRefused("control_invalid")
        sequence = batch.seq.to_bytes(8)
        saved = db.execute("SELECT safe_payload_hash FROM capture_commits WHERE incarnation=? AND sequence=?",
                           (incarnation, sequence)).fetchone()
        if saved:
            if not hmac.compare_digest(saved[0], batch.safe_hash):
                raise ControlRefused("control_conflict")
            if (now >= expires or closed) and (replay_until is None or batch.seq != watermark or not batch.final):
                raise ControlRefused("control_closed")
        else:
            if replay_until is not None or closed:
                raise ControlRefused("control_closed")
            if batch.seq != watermark + 1:
                raise ControlRefused("control_gap")
            if batch.final and drained != watermark_raw:
                raise ControlRefused("control_final_requires_drain")
            _apply(db, home, batch, now)
            db.execute("INSERT INTO capture_commits VALUES(?,?,?,?)", (incarnation, sequence, batch.safe_hash, now))
            deadline = min(now + DAY_NS, expires + DAY_NS) if batch.final else None
            db.execute("UPDATE capture_incarnations SET watermark=?, replay_until=? WHERE id=?",
                       (sequence, deadline, incarnation))
        return {"incarnation": incarnation, "seq": batch.seq}
    if action == "close" and replay_until is not None and request.seq == watermark:
        if not closed:
            db.execute("UPDATE capture_incarnations SET closed=1 WHERE id=?", (incarnation,))
        return {"last_seq": watermark}
    if action in {"drain", "raw"} and replay_until is None and not closed and (request.seq == watermark or action == "raw" and request.seq < watermark):
        if action == "drain" and drained != watermark_raw:
            db.execute("UPDATE capture_incarnations SET drained=? WHERE id=?", (watermark_raw, incarnation))
        return {"watermark": watermark}
    raise ControlRefused("control_gap")


def transact(db: sqlite3.Connection, home: Path, request: Request, clock: Callable[[], int]) -> dict:
    info = {"action": request.action, "incarnation": request.incarnation, "seq": request.seq}
    if request.fault:
        request.fault("before_control_transaction", info)
    db.execute("BEGIN IMMEDIATE")
    try:
        now = clock()
        _advance_time(db, now)
        _retire(db, now)
        db.execute("SAVEPOINT capture_effects")
        try:
            result = _command(db, home, request, now)
        except ControlRefused:
            db.execute("ROLLBACK TO capture_effects")
            db.commit()  # retirement and clock remain authoritative even on refusal
            raise
        if request.fault:
            request.fault("before_control_commit", info)
        # If the fault cut crossed expiry, roll back all effects, then observe time again.
        if clock() < now or (request.action == "batch" and clock() // 10**9 != now // 10**9):
            db.rollback()
            return transact(db, home, Request(request.action, request.incarnation, request.token,
                                              request.seq, request.batch), clock)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    if request.fault:
        request.fault("after_control_commit", info)
    return result
