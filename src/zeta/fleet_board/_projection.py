"""Incremental disposable projection of committed root history facts."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path

from ..core import session_files
from ..core.store._child_runs import child_run_segments
from ..core.store._history_index import HistoryIndex, HistoryIndexError

_NAME = 'fleet-board-v1.sqlite3'
PROJECTION_VERSION = 2
_BATCH = 2048
_RELEVANT = ('child_run_started', 'notification', 'notification_ack')
_IDLE_ISSUES = frozenset({'decision', 'blocker', 'scheduler_stall', 'repository_stall'})
_HOLD_AUTO_RECOVERY = {'recovering_hold': True, 'unrecovering_hold': False}
_COMPLETION_CATEGORIES = frozenset({'completed', 'canceled', 'blocked', 'failed', 'lost'})


@dataclass(frozen=True, slots=True)
class SourceWatermark:
    sequence: int
    row_id: str | None
    digest: str
    repair_generation: str | None
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_index(cls, facts: dict[str, object]) -> SourceWatermark:
        return cls(*(facts[key] for key in (
            'last_seq', 'last_id', 'prefix_digest', 'repair_generation', 'st_dev',
            'st_ino', 'byte_boundary', 'mtime_ns', 'ctime_ns',
        )))

    def current(self, directory_fd: int) -> bool:
        fd = session_files.open_session_file(directory_fd, 'conversation.jsonl', os.O_RDONLY)
        try:
            stat = os.fstat(fd)
            return (self.device, self.inode, self.size, self.mtime_ns, self.ctime_ns) == (
                stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
            )
        finally:
            os.close(fd)


class SourceNotCurrent(Exception):
    pass


@contextmanager
def committed_history(path: Path, fd: int) -> Iterator[tuple[sqlite3.Connection, SourceWatermark]]:
    """Pin one validated history index view and check its authoritative file boundary."""
    index = HistoryIndex(path, fd, observer=True)
    with index._tui_snapshot() as (history, facts):
        watermark = SourceWatermark.from_index(facts)
        tip = history.execute('SELECT seq,id FROM entries ORDER BY seq DESC LIMIT 1').fetchone()
        expected = (watermark.sequence, watermark.row_id) if watermark.sequence else None
        if tip != expected or not watermark.current(fd):
            raise SourceNotCurrent
        yield history, watermark


@contextmanager
def database(path: Path, fd: int, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    if write:
        session_files.ensure_private_file(fd, _NAME, read_only=False)
    elif not session_files.regular_file_exists(fd, _NAME):
        raise FileNotFoundError(_NAME)
    uri = (path.absolute() / _NAME).as_uri() + ('?mode=rw' if write else '?mode=ro')
    with closing(sqlite3.connect(uri, uri=True, timeout=0.25 if write else 0)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        yield db
        if write:
            db.commit()


def _prepare(db: sqlite3.Connection) -> None:
    db.execute('CREATE TABLE IF NOT EXISTS source (singleton INTEGER PRIMARY KEY CHECK(singleton=1), '
               'watermark TEXT NOT NULL, through INTEGER NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS child (child_id TEXT PRIMARY KEY, '
               'lifecycle TEXT, hold TEXT, issue TEXT, terminal INTEGER NOT NULL DEFAULT 0)')
    db.execute('CREATE TABLE IF NOT EXISTS question (child_id TEXT NOT NULL, question_id TEXT NOT NULL, '
               'row_id TEXT NOT NULL UNIQUE, seq INTEGER NOT NULL, acknowledged INTEGER NOT NULL, '
               'PRIMARY KEY(child_id,question_id))')
    db.execute('CREATE INDEX IF NOT EXISTS question_latest ON question(child_id,seq DESC)')


def projection_version(db: sqlite3.Connection) -> int:
    return int(db.execute('PRAGMA user_version').fetchone()[0])


def checkpoint(db: sqlite3.Connection) -> tuple[SourceWatermark, int] | None:
    row = db.execute('SELECT watermark,through FROM source WHERE singleton=1').fetchone()
    return (SourceWatermark(*json.loads(row[0])), row[1]) if row is not None else None


def _latest(db: sqlite3.Connection, child: str, column: str, value: tuple | None) -> None:
    db.execute(f'UPDATE child SET {column}=? WHERE child_id=?',
               (json.dumps(value) if value is not None else None, child))


def _fold(db: sqlite3.Connection, root: str, seq: int, row_id: str, kind: str, data: dict) -> None:
    if kind == 'notification_ack':
        # A delivery acknowledgement consumes model input, not the open card.
        db.execute('UPDATE question SET acknowledged=1 WHERE row_id=?', (data.get('notification_id'),))
        return
    notice = data.get('kind', 'agent_completion') if kind == 'notification' else kind
    if notice not in {
        'child_run_started', 'agent_completion', 'child_recovered', 'child_suspended',
        'child_idle', 'child_hold', 'child_stall', 'child_question', 'child_question_withdrawn',
    }:
        return
    child = data.get('run_id' if kind == 'child_run_started' else 'child_instance_id')
    try:
        child_run_segments(root, child)
    except ValueError:
        return  # Forked ancestry and non-descendant notifications aren't this root's facts.
    db.execute('INSERT OR IGNORE INTO child(child_id) VALUES(?)', (child,))
    if db.execute('SELECT terminal FROM child WHERE child_id=?', (child,)).fetchone()[0]:
        return  # A run ID is never reused or revived after a terminal receipt.
    source = (seq, row_id)
    match notice:
        case 'child_run_started' | 'child_recovered' | 'child_suspended':
            state = {'child_run_started': 'starting', 'child_recovered': 'running',
                     'child_suspended': 'suspended'}[notice]
            _latest(db, child, 'lifecycle', (*source, state, None))
            if notice == 'child_recovered':
                _latest(db, child, 'hold', None)
                _latest(db, child, 'issue', None)
        case 'agent_completion':
            status = {'error': 'failed', 'completed': 'completed', 'canceled': 'canceled'}.get(data.get('status'))
            raw_category = data.get('child_category')
            category = raw_category if type(raw_category) is str and raw_category in _COMPLETION_CATEGORIES else None
            reported = data.get('report_status')
            if reported not in ('done', 'blocked', 'failed'):
                reported = None
            state = (status or 'completed') if category == 'blocked' else (category or status)
            if state is not None:
                _latest(db, child, 'lifecycle', (*source, state, reported))
                db.execute('UPDATE child SET terminal=1 WHERE child_id=?', (child,))
                _latest(db, child, 'hold', None)
                blocked = category == 'blocked' or (category is None and reported == 'blocked')
                _latest(db, child, 'issue', (*source, 'blocked') if blocked else None)
                db.execute('DELETE FROM question WHERE child_id=?', (child,))
        case 'child_hold':
            reason = data.get('reason')
            switch = data.get('provider_switch')
            raw_category = data.get('child_category')
            auto = _HOLD_AUTO_RECOVERY.get(raw_category) if type(raw_category) is str else None
            if isinstance(switch, dict) and switch.get('state') in ('moved', 'switched'):
                _latest(db, child, 'hold', None)
            elif reason in ('rate_limit', 'subscription_limit') or auto is not None:
                hold_kind = reason if reason in ('rate_limit', 'subscription_limit') else 'provider_hold'
                until = data.get('until')
                until = until if isinstance(until, str) and len(until) <= 64 and until.isprintable() else None
                _latest(db, child, 'hold', (*source, hold_kind, until, auto))
        case 'child_stall':
            _latest(db, child, 'issue', (*source, 'stall'))
        case 'child_question' | 'child_question_withdrawn':
            question = data.get('question_id')
            if not isinstance(question, str) or not 1 <= len(question) <= 256 or not question.isprintable():
                return
            if notice == 'child_question':
                db.execute('INSERT INTO question VALUES(?,?,?,?,0) '
                           'ON CONFLICT(child_id,question_id) DO UPDATE SET '
                           'row_id=excluded.row_id,seq=excluded.seq,acknowledged=0', (child, question, row_id, seq))
            else:
                db.execute('DELETE FROM question WHERE child_id=? AND question_id=?', (child, question))
        case 'child_idle':
            # Only fold closed typed categories; legacy idle is catalog-only and
            # never inferred from message text or disposition flags.
            raw_category = data.get('child_category')
            if type(raw_category) is str:
                if raw_category == 'idle':
                    _latest(db, child, 'lifecycle', (*source, 'idle', None))
                elif raw_category in _IDLE_ISSUES:
                    _latest(db, child, 'issue', (*source, raw_category))


def _batch(
    history: sqlite3.Connection, target: SourceWatermark,
    previous: tuple[SourceWatermark, int] | None,
) -> tuple[bool, int, list[tuple[int, str, str, str]]]:
    through = 0
    reset = False
    if previous is not None:
        old, through = previous
        prefix = (old.device, old.inode, old.repair_generation) == (
            target.device, target.inode, target.repair_generation,
        )
        if old != target:
            prefix = prefix and old.size < target.size and old.sequence < target.sequence and (
                old.sequence == 0 or history.execute('SELECT id FROM entries WHERE seq=? AND tui_group IS NOT NULL', (old.sequence,)).fetchone() == (old.row_id,)
            )
        if not prefix:
            through = 0
            reset = True
    end = min(through + _BATCH, target.sequence)
    rows = history.execute('SELECT seq,id,type,data FROM entries NOT INDEXED WHERE seq>? AND seq<=? AND tui_group IS NOT NULL '
                           'AND type IN (?,?,?) ORDER BY seq', (through, end, *_RELEVANT)).fetchall()
    return reset, end, rows


def _apply(path: Path, fd: int) -> bool:
    with database(path, fd, write=True) as db:
        _prepare(db)
        previous = checkpoint(db)
        version_ok = projection_version(db) == PROJECTION_VERSION
        # Release the shared history snapshot before folding or committing the
        # board. A history writer need not wait for the projection's own writes.
        with committed_history(path, fd) as (history, target):
            reset, end, rows = _batch(history, target, previous if version_ok else None)
        if reset or not version_ok:
            for table in ('child', 'question'):
                db.execute(f'DELETE FROM {table}')
        for seq, row_id, kind, payload in rows:
            _fold(db, path.name, seq, row_id, kind, json.loads(payload))
        if not target.current(fd):
            # Roll the transaction back; don't replace a newer projection with stale work.
            raise SourceNotCurrent
        db.execute(f'PRAGMA user_version = {PROJECTION_VERSION}')
        db.execute('INSERT OR REPLACE INTO source VALUES(1,?,?)', (json.dumps(astuple(target)), end))
        return end == target.sequence


def advance_board(root_path: Path, identity: tuple[int, int] | None = None) -> bool | None:
    """One batch: True at the tip, False after progress, None on an unavailable source."""
    try:
        with session_files.session_directory(root_path.parent, root_path.name, lifetime=True) as (_, fd):
            stat = os.fstat(fd)
            if identity is not None and identity != (stat.st_dev, stat.st_ino):
                return None
            return _apply(root_path, fd)
    except (HistoryIndexError, OSError, ValueError, KeyError, TypeError, sqlite3.Error, SourceNotCurrent):
        return None


def refresh_board(root_path: Path) -> bool:
    """Off-loop only. Advance at most one batch from the verified history index.

    False means more batches or newer/unavailable history; never rebuild the
    transcript here. Published writable roots maintain this projection automatically.
    """
    return advance_board(root_path) is True
