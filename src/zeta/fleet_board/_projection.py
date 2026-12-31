"""Incremental disposable projection of committed root history facts."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from .._unix_permissions import Absent, private_dir
from ..core import session_files
from ..core.store._child_runs import child_run_segments
from ..core.store._history_index import HistoryIndex, HistoryIndexError
from ..core.store._history_rebuild import catch_up_history
from ._ci import child_components

# A home-level derived cache, one file per root, never inside a session tree:
# retention, fork copy, remote sync and deletion leases never see board work.
_CACHE = 'fleet-board-v1'
_SUFFIX = '.sqlite3'
_LOCK_SUFFIX = '.lock'
PROJECTION_VERSION = 5
ROOT_TRANSCRIPT = ''
SOURCE_LIMIT = 256  # Unsealed lead transcripts and unindexed live children per root.
_BATCH = 2048
# One read's advance budget: at most this many passes (one batch per
# transcript each) and this much time; whatever is left reads PARTIAL.
ADVANCE_PASSES = 8
ADVANCE_SECONDS = 1.0
# A second reader of the same root waits for the first read to finish.
LOCK_SECONDS = 2.0
# Every zeta access is serialized by the board lock; this only bounds a foreign SQLite client.
_BUSY_TIMEOUT = 0.25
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


def board_path(root_path: Path) -> Path:
    """``<home>/fleet-board-v1/<root>.sqlite3`` for ``<home>/sessions/<root>``."""
    root_path = root_path.absolute()
    return root_path.parent.parent / _CACHE / (root_path.name + _SUFFIX)


@contextmanager
def board_lock(root_path: Path, *, create: bool = True, wait: float = LOCK_SECONDS) -> Iterator[bool]:
    """The root board's one owner: hold the per-root lock, or yield False after ``wait`` seconds.

    Take it before pinning the session directory, so a deletion's discard
    either runs first (the pin fails) or waits for this read to finish.
    """
    cache = board_path(root_path)
    supply = private_dir(cache.parent, create=create)
    if isinstance(supply, Absent):
        yield False
        return
    name = root_path.name + _LOCK_SUFFIX
    with supply as directory:
        session_files.ensure_private_file(directory.fd, name, read_only=False)
        fd = session_files.open_session_file(directory.fd, name, os.O_RDWR)
    try:
        yield session_files.flock_with_deadline(fd, wait)
    finally:
        os.close(fd)  # Releases the lock.


def discard_board(sessions_dir: Path, session_id: str) -> None:
    """Drop a deleted root's disposable board; a missing cache is already gone."""
    path = board_path(sessions_dir / session_id)
    try:
        # A read that already pinned the root finishes first. The event loop
        # never waits; a busy lock still discards, and that read's late write
        # is an unread orphan.
        with board_lock(sessions_dir / session_id, create=False, wait=0 if _on_loop() else LOCK_SECONDS):
            supply = private_dir(path.parent, create=False)
            if isinstance(supply, Absent):
                return
            with supply as directory:
                for name in (path.name, path.name + '-journal', session_id + _LOCK_SUFFIX):
                    session_files.unlink_session_file(directory.fd, name)
    except (OSError, ValueError):
        pass  # Disposable: an orphan is never read and resets on a reused id.


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@contextmanager
def database(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    # SQLite opens its journal by pathname: keep it in a verified owner-only directory.
    cache = board_path(path)
    supply = private_dir(cache.parent, create=write)
    if isinstance(supply, Absent):
        raise FileNotFoundError(cache.name)
    with supply as directory:
        if write:
            session_files.ensure_private_file(directory.fd, cache.name, read_only=False)
        elif not session_files.regular_file_exists(directory.fd, cache.name):
            raise FileNotFoundError(cache.name)
    uri = cache.as_uri() + ('?mode=rw' if write else '?mode=ro')
    with closing(sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        yield db
        if write:
            db.commit()


def _prepare(db: sqlite3.Connection) -> None:
    if projection_version(db) != PROJECTION_VERSION:
        for table in ('source', 'child', 'question'):
            db.execute(f'DROP TABLE IF EXISTS {table}')
    # One checkpoint per indexed transcript: '' is the root, otherwise the full
    # ID of a descendant lead whose transcript holds its own children's facts.
    db.execute('CREATE TABLE IF NOT EXISTS source (transcript TEXT PRIMARY KEY, '
               'watermark TEXT, through INTEGER NOT NULL DEFAULT 0, sealed INTEGER NOT NULL DEFAULT 0, revision TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS child (child_id TEXT PRIMARY KEY, '
               'lifecycle TEXT, hold TEXT, issue TEXT, terminal_rank INTEGER)')
    db.execute('CREATE TABLE IF NOT EXISTS question (child_id TEXT NOT NULL, question_id TEXT NOT NULL, '
               'row_id TEXT NOT NULL UNIQUE, seq INTEGER NOT NULL, depth INTEGER NOT NULL, '
               'acknowledged INTEGER NOT NULL, withdrawn INTEGER NOT NULL, '
               'PRIMARY KEY(child_id,question_id))')
    db.execute('CREATE INDEX IF NOT EXISTS question_latest ON question(child_id,depth,seq DESC) WHERE withdrawn=0')
    db.execute(f'PRAGMA user_version = {PROJECTION_VERSION}')
    db.execute("INSERT OR IGNORE INTO source(transcript) VALUES('')")


def projection_version(db: sqlite3.Connection) -> int:
    return int(db.execute('PRAGMA user_version').fetchone()[0])


def checkpoint(db: sqlite3.Connection, transcript: str = ROOT_TRANSCRIPT) -> tuple[SourceWatermark, int] | None:
    row = db.execute('SELECT watermark,through FROM source WHERE transcript=?', (transcript,)).fetchone()
    return (SourceWatermark(*json.loads(row[0])), row[1]) if row is not None and row[0] is not None else None


def open_sources(db: sqlite3.Connection) -> list[tuple[str, tuple[SourceWatermark, int] | None]]:
    """Unsealed descendant transcripts, deepest first, at most one over the limit."""
    rows = db.execute("SELECT transcript,watermark,through FROM source WHERE transcript<>'' AND sealed=0 "
                      'ORDER BY length(transcript) DESC, transcript LIMIT ?', (SOURCE_LIMIT + 1,)).fetchall()
    return [(t, (SourceWatermark(*json.loads(w)), n) if w is not None else None) for t, w, n in rows]


def has_children(directory_fd: int) -> bool:
    """A session that ever opened a child store has an ``agents`` directory."""
    try:
        return stat.S_ISDIR(os.stat('agents', dir_fd=directory_fd, follow_symlinks=False).st_mode)
    except FileNotFoundError:
        return False


def _latest(db: sqlite3.Connection, child: str, column: str, depth: int, value: tuple | None) -> None:
    # Ownership can only move up the original ancestry. Rows within one
    # owner's transcript arrive in sequence order; sequence numbers from
    # different owners are incomparable. Keep the rank even for a clear.
    db.execute(f"UPDATE child SET {column}=? WHERE child_id=? "
               f"AND ({column} IS NULL OR json_extract({column}, '$[0]')>=?)",
               (json.dumps((depth, value)), child, depth))


def _merge_completion(
    db: sqlite3.Connection, child: str, depth: int, source: tuple[int, str], data: dict,
) -> None:
    status = {'error': 'failed', 'completed': 'completed', 'canceled': 'canceled'}.get(data.get('status'))
    raw_category = data.get('child_category')
    category = raw_category if type(raw_category) is str and raw_category in _COMPLETION_CATEGORIES else None
    reported = data.get('report_status')
    if reported not in ('done', 'blocked', 'failed'):
        reported = None
    state = (status or 'completed') if category == 'blocked' else (category or status)
    if state is None:
        return
    blocked = category == 'blocked' or (category is None and reported == 'blocked')
    # Model-visible receipts outrank display mirrors. Canonical delivery can
    # only reroute up the validated ancestry: pick the shallowest recipient,
    # then its first receipt. Compare sequence only within that transcript.
    rank = int(data.get('display_only') is True)
    updated = db.execute(
        "UPDATE child SET terminal_rank=?,lifecycle=?,hold=NULL,issue=? WHERE child_id=? AND ("
        "terminal_rank IS NULL OR (?,?,?) < (terminal_rank,json_extract(lifecycle,'$[0]'),"
        "json_extract(lifecycle,'$[1][0]')))",
        (rank, json.dumps((depth, (*source, state, reported))),
         json.dumps((depth, (*source, 'blocked'))) if blocked else None, child, rank, depth, source[0]),
    )
    if updated.rowcount:
        db.execute('DELETE FROM question WHERE child_id=?', (child,))


def _fold(
    db: sqlite3.Connection, root: str, transcript: str, seq: int, row_id: str, kind: str, data: dict,
    leads: Callable[[str], bool],
) -> None:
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
        child_run_segments(transcript or root, child)
    except ValueError:
        # Forked ancestry and non-descendant notifications aren't this root's
        # facts; a lead's transcript speaks only for its own descendants.
        return
    db.execute('INSERT OR IGNORE INTO child(child_id) VALUES(?)', (child,))
    if notice == 'child_run_started' and leads(child):
        db.execute('INSERT OR IGNORE INTO source(transcript) VALUES(?)', (child,))
    if notice != 'agent_completion' and db.execute(
        'SELECT terminal_rank IS NOT NULL FROM child WHERE child_id=?', (child,),
    ).fetchone() == (1,):
        return  # A run ID is never reused or revived after a terminal receipt.
    depth = transcript.count(':')
    source = (seq, row_id)
    match notice:
        case 'child_run_started' | 'child_recovered' | 'child_suspended':
            state = {'child_run_started': 'starting', 'child_recovered': 'running',
                     'child_suspended': 'suspended'}[notice]
            _latest(db, child, 'lifecycle', depth, (*source, state, None))
            if notice == 'child_recovered':
                _latest(db, child, 'hold', depth, None)
                _latest(db, child, 'issue', depth, None)
        case 'agent_completion':
            _merge_completion(db, child, depth, source, data)
        case 'child_hold':
            reason = data.get('reason')
            switch = data.get('provider_switch')
            raw_category = data.get('child_category')
            auto = _HOLD_AUTO_RECOVERY.get(raw_category) if type(raw_category) is str else None
            if isinstance(switch, dict) and switch.get('state') in ('moved', 'switched'):
                _latest(db, child, 'hold', depth, None)
            elif reason in ('rate_limit', 'subscription_limit') or auto is not None:
                hold_kind = reason if reason in ('rate_limit', 'subscription_limit') else 'provider_hold'
                until = data.get('until')
                until = until if isinstance(until, str) and len(until) <= 64 and until.isprintable() else None
                _latest(db, child, 'hold', depth, (*source, hold_kind, until, auto))
        case 'child_stall':
            _latest(db, child, 'issue', depth, (*source, 'stall'))
        case 'child_question' | 'child_question_withdrawn':
            question = data.get('question_id')
            if not isinstance(question, str) or not 1 <= len(question) <= 256 or not question.isprintable():
                return
            # Keep withdrawals so an older question in the spawner's
            # transcript cannot reopen the card on a later replay batch.
            db.execute('INSERT INTO question VALUES(?,?,?,?,?,0,?) '
                       'ON CONFLICT(child_id,question_id) DO UPDATE SET '
                       'row_id=excluded.row_id,seq=excluded.seq,depth=excluded.depth,'
                       'acknowledged=0,withdrawn=excluded.withdrawn WHERE excluded.depth<=question.depth',
                       (child, question, row_id, seq, depth, notice == 'child_question_withdrawn'))
        case 'child_idle':
            # Only fold closed typed categories; legacy idle is catalog-only and
            # never inferred from message text or disposition flags.
            raw_category = data.get('child_category')
            if type(raw_category) is str:
                if raw_category == 'idle':
                    _latest(db, child, 'lifecycle', depth, (*source, 'idle', None))
                elif raw_category in _IDLE_ISSUES:
                    _latest(db, child, 'issue', depth, (*source, raw_category))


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


def _reset(db: sqlite3.Connection) -> None:
    # Facts from every transcript share rows, so any rewritten prefix replays all.
    for table in ('child', 'question', 'source'):
        db.execute(f'DELETE FROM {table}')
    db.execute("INSERT INTO source(transcript) VALUES('')")


@contextmanager
def transcript_directory(root_fd: int, root: str, transcript: str) -> Iterator[int]:
    if transcript == ROOT_TRANSCRIPT:
        yield root_fd
        return
    with session_files.descend_directory(root_fd, child_components(root, transcript)) as fd:
        yield fd


def _seal_if_settled(db: sqlite3.Connection, transcript: str) -> None:
    # A terminal lead's store is drained: later facts about its children land at
    # a live ancestor, so its fully indexed transcript needs no further checks.
    if transcript != ROOT_TRANSCRIPT and db.execute(
        'SELECT terminal_rank IS NOT NULL FROM child WHERE child_id=?', (transcript,),
    ).fetchone() == (1,):
        db.execute('UPDATE source SET sealed=1 WHERE transcript=?', (transcript,))


def leads(root_fd: int, root: str, child: str) -> bool:
    try:
        with transcript_directory(root_fd, root, child) as fd:
            return has_children(fd)
    except (OSError, ValueError):
        return False


def unindexed_live_children(db: sqlite3.Connection) -> list[str]:
    """Nonterminal children whose transcript isn't a source yet, at most one over the limit."""
    return [child for (child,) in db.execute(
        'SELECT child_id FROM child WHERE terminal_rank IS NULL AND child_id NOT IN (SELECT transcript FROM source) '
        'ORDER BY child_id LIMIT ?', (SOURCE_LIMIT + 1,),
    )]


def _advance(
    db: sqlite3.Connection, path: Path, root_fd: int, transcript: str,
    previous: tuple[SourceWatermark, int] | None,
) -> bool | None | Literal['reset']:
    """One batch of one transcript: True at its tip, False after progress, None unavailable."""
    root = path.name
    try:
        with transcript_directory(root_fd, root, transcript) as fd:
            if previous is not None and previous[1] == previous[0].sequence and previous[0].current(fd):
                _seal_if_settled(db, transcript)
                return True
            source_path = path.joinpath(*child_components(root, transcript)) if transcript else path
            # Release the shared history snapshot before folding or committing the
            # board. A history writer need not wait for the projection's own writes.
            with committed_history(source_path, fd) as (history, target):
                reset, end, rows = _batch(history, target, previous)
            if reset:
                _reset(db)
                return 'reset'
            db.execute('SAVEPOINT fold')
            for seq, row_id, kind, payload in rows:
                _fold(db, root, transcript, seq, row_id, kind, json.loads(payload),
                      lambda child: leads(root_fd, root, child))
            if not target.current(fd):
                # Don't replace a newer projection with stale work.
                db.execute('ROLLBACK TO fold')
                db.execute('RELEASE fold')
                return None
            db.execute('UPDATE source SET watermark=?,through=? WHERE transcript=?',
                       (json.dumps(astuple(target)), end, transcript))
            db.execute("UPDATE source SET revision=? WHERE transcript=''", (uuid4().hex,))
            db.execute('RELEASE fold')
    except (HistoryIndexError, OSError, ValueError, KeyError, TypeError, SourceNotCurrent):
        return None
    if end == target.sequence:
        _seal_if_settled(db, transcript)
        return True
    return False


def _root_present(path: Path, fd: int) -> bool:
    """The pinned root is still the named one: a deletion's discard may have given up waiting."""
    try:
        named = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    pinned = os.fstat(fd)
    return (named.st_dev, named.st_ino) == (pinned.st_dev, pinned.st_ino)


def _apply(path: Path, fd: int) -> bool | None | list[str]:
    """One batch per source; return stalled sources to catch up when no source progressed."""
    if not _root_present(path, fd):
        return None  # Never recreate a discarded root's board.
    with database(path, write=True) as db:
        _prepare(db)
        unindexed = unindexed_live_children(db)
        for child in unindexed[:SOURCE_LIMIT]:
            if leads(fd, path.name, child):
                db.execute('INSERT OR IGNORE INTO source(transcript) VALUES(?)', (child,))
        sources = open_sources(db)
        selected = sources[:SOURCE_LIMIT]
        outcomes = []
        for transcript, previous in [*selected, (ROOT_TRANSCRIPT, checkpoint(db))]:
            outcome = _advance(db, path, fd, transcript, previous)
            if outcome == 'reset':
                return False  # A rewritten prefix replays every transcript.
            outcomes.append(outcome)
        known = {transcript for transcript, _ in sources}
        if False in outcomes or any(transcript not in known for transcript, _ in open_sources(db)):
            return False  # Progress, or a newly started lead to index.
        complete = len(sources) <= SOURCE_LIMIT and len(unindexed) <= SOURCE_LIMIT
        if complete and all(outcomes):
            return True
        # Any stalled source may only lag its log: a live store's on-loop
        # append leaves its index behind until the owner's next off-loop commit.
        return [transcript for (transcript, _), outcome in zip(
            [*selected, (ROOT_TRANSCRIPT, None)], outcomes, strict=True) if outcome is None]


def _pass(root_path: Path, fd: int, deadline: float) -> bool | None:
    """One batch per transcript: True at every tip, False after progress, None when stalled.

    A stall (lock contention, a busy or missing source) ends this read's
    advance; the next read tries again.
    """
    try:
        outcome = _apply(root_path, fd)
        if not isinstance(outcome, list):
            return outcome
        # No board write transaction during validation. Try stalled
        # transcripts in order until one recovers or the read's deadline
        # passes; busy or unavailable sources do not block siblings.
        for transcript in outcome:
            if time.monotonic() >= deadline:
                break
            try:
                with transcript_directory(fd, root_path.name, transcript) as child_fd:
                    path = root_path.joinpath(*child_components(root_path.name, transcript)) if transcript else root_path
                    recovered = catch_up_history(path, child_fd)
                    if recovered is True:
                        # Continue only if the index can actually be consumed.
                        # Failed or raced recovery must not spin.
                        with committed_history(path, child_fd):
                            return False
            except (HistoryIndexError, OSError, ValueError, KeyError, TypeError, sqlite3.Error, SourceNotCurrent):
                continue
        return None
    except (HistoryIndexError, OSError, ValueError, KeyError, TypeError, sqlite3.Error, SourceNotCurrent):
        return None


def advance_board(root_path: Path, fd: int, *, seconds: float = ADVANCE_SECONDS) -> None:
    """Advance the projection within one read's budget; the caller holds ``board_lock``.

    ``fd`` pins the root directory without a session lease. A stalled
    finished transcript's catch-up takes its runtime lease non-blocking; while
    held, a resume of that session fails as in use. The full parse runs before
    the lease, so the hold covers only the new log bytes and the index write
    (a whole-index rebuild when the index does not extend). Stops at every
    tip, on contention or failure, or when the pass or ``seconds`` budget runs out.
    """
    deadline = time.monotonic() + seconds
    for _ in range(ADVANCE_PASSES):
        if _pass(root_path, fd, deadline) is not False or time.monotonic() >= deadline:
            return
