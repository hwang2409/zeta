"""The board's one owner: each read advances the projection a bounded step, then pages it."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from ..core import session_files
from ..core.child_runs import NONTERMINAL_AGENT_STATES, TERMINAL_AGENT_STATES
from ..core.session_execution import execution_owner_state
from ..core.store._history_index import HistoryIndexError
from ._ci import CiSnapshot, child_components, snapshots
from ._projection import (
    ADVANCE_SECONDS,
    LOCK_SECONDS,
    PROJECTION_VERSION,
    SOURCE_LIMIT,
    SourceNotCurrent,
    SourceWatermark,
    advance_board,
    board_lock,
    checkpoint,
    committed_history,
    database,
    leads,
    open_sources,
    projection_version,
    transcript_directory,
    unindexed_live_children,
)

BOARD_PAGE_LIMIT = 32
_QUESTION_LIMIT = 8
_SNAPSHOT_LIMIT = 512 * 1024
_TERMINAL_BOARD_STATES = TERMINAL_AGENT_STATES | frozenset({'lost'})


class BoardStatus(StrEnum):
    CURRENT = 'current'
    PARTIAL = 'partial'
    UNAVAILABLE = 'unavailable'


@dataclass(frozen=True, slots=True)
class RowSource:
    sequence: int
    row_id: str


@dataclass(frozen=True, slots=True)
class Lifecycle:
    state: str
    source: RowSource | None
    report_status: Literal['done', 'blocked', 'failed'] | None
    owned: bool | None


@dataclass(frozen=True, slots=True)
class Hold:
    kind: Literal['rate_limit', 'subscription_limit', 'provider_retry', 'provider_hold']
    active: bool | None
    until: str | None
    source: RowSource | None
    automatic_recovery: bool | None = None


@dataclass(frozen=True, slots=True)
class Question:
    question_id: str
    source: RowSource
    # Legacy acknowledgements do not tell us whether the child got an answer.
    pending: bool | None


@dataclass(frozen=True, slots=True)
class Issue:
    kind: Literal['blocked', 'blocker', 'decision', 'stall', 'scheduler_stall', 'repository_stall']
    source: RowSource


@dataclass(frozen=True, slots=True)
class ChildBoardEntry:
    child_instance_id: str
    lifecycle: Lifecycle | None
    questions: tuple[Question, ...]
    questions_truncated: bool
    hold: Hold | None
    issue: Issue | None
    ci: tuple[CiSnapshot, ...]
    incomplete: frozenset[Literal['lifecycle', 'questions', 'hold', 'ci']]


@dataclass(frozen=True, slots=True)
class BoardCursor:
    watermark: SourceWatermark
    after_child: str
    revision: str


@dataclass(frozen=True, slots=True)
class BoardPage:
    root_session_id: str
    status: BoardStatus
    watermark: SourceWatermark | None
    projected_through: int | None
    children: tuple[ChildBoardEntry, ...] = ()
    next_cursor: BoardCursor | None = None


def _decode(value: str | None) -> tuple[RowSource, str, str | None] | None:
    if value is None:
        return None
    seq, row, kind, detail = json.loads(value)
    return RowSource(seq, row), kind, detail


def _decode_hold(value: str | None) -> Hold | None:
    if value is None:
        return None
    raw = json.loads(value)
    seq, row, kind, until = raw[:4]
    auto = raw[4] if len(raw) > 4 else None
    return Hold(kind, None, until, RowSource(seq, row), auto)


def _latest_question_states(path: Path, fd: int) -> dict[str, str]:
    """Latest bounded window of typed child question transitions, never messages."""
    try:
        with committed_history(path, fd) as (history, watermark):
            result: dict[str, str] = {}
            for (payload,) in history.execute(
                "SELECT data FROM (SELECT data,tui_group FROM entries WHERE type='child_question_state' "
                'ORDER BY seq DESC LIMIT 64) WHERE tui_group IS NOT NULL'
            ):
                data = json.loads(payload)
                result.setdefault(data['question_id'], data['state'])
            return result if watermark.current(fd) else {}
    except (HistoryIndexError, SourceNotCurrent, OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        return {}


def _questions(db: sqlite3.Connection, child: str) -> list[Question]:
    return [Question(q, RowSource(seq, row), None if ack else True)
            for q, seq, row, ack in db.execute(
                'SELECT question_id,seq,row_id,acknowledged FROM question WHERE child_id=? '
                'AND withdrawn=0 ORDER BY depth,seq DESC LIMIT ?', (child, _QUESTION_LIMIT + 1),
            )]


def _child(
    db: sqlite3.Connection, path: Path, root_fd: int,
    child: str, lifecycle_data: str | None, hold_data: str | None, issue_data: str | None,
) -> ChildBoardEntry:
    lifecycle_fact = _decode(lifecycle_data)
    life = Lifecycle(lifecycle_fact[1], lifecycle_fact[0], lifecycle_fact[2], None) if lifecycle_fact else None
    hold = _decode_hold(hold_data)
    issue = None
    if issue_data is not None:
        seq, row, kind = json.loads(issue_data)
        issue = Issue(kind, RowSource(seq, row))
    questions = _questions(db, child)
    truncated_questions = len(questions) > _QUESTION_LIMIT
    ci = ()
    incomplete = set()
    components = child_components(path.name, child)
    try:
        with session_files.descend_directory(root_fd, components) as fd:
            live = json.loads(session_files.read_session_file(fd, 'agent_lifecycle.json', limit=_SNAPSHOT_LIMIT))
            if live.get('handle') != child or live.get('state') not in NONTERMINAL_AGENT_STATES | TERMINAL_AGENT_STATES:
                raise ValueError('child lifecycle identity or state changed')
            state = live['state']
            owned = execution_owner_state(fd) if state in NONTERMINAL_AGENT_STATES else None
            if life is None or life.state not in _TERMINAL_BOARD_STATES:
                life = Lifecycle(state, None, life.report_status if life else None, owned in ('owned', 'external'))
            account = live.get('account_status')
            held = account.get('held') if isinstance(account, dict) and type(account.get('held')) is bool else None
            if state == 'suspended' and live.get('suspension_reason') == 'provider_unavailable':
                retrying = {'retrying': True, 'stopped': False}.get(live.get('retry_state'))
                next_retry = live.get('next_retry_at') if retrying else None
                if not isinstance(next_retry, str) or not next_retry.isprintable() or len(next_retry) > 64:
                    next_retry = None
                hold = Hold('provider_retry', True, next_retry, None, retrying)
            elif life.state in _TERMINAL_BOARD_STATES or held is False:
                hold = None
            elif held is True:
                hold = Hold(hold.kind, True, hold.until, hold.source, hold.automatic_recovery) if hold else Hold('provider_hold', True, None, None)
            if questions and life.state not in _TERMINAL_BOARD_STATES:
                states = _latest_question_states(path.joinpath(*components), fd)
                questions = [Question(q.question_id, q.source, True if states.get(q.question_id) == 'pending' else q.pending)
                             for q in questions if states.get(q.question_id) not in ('answered', 'withdrawn')]
            if life.state in _TERMINAL_BOARD_STATES:
                questions = []
                truncated_questions = False
            try:
                _, ci = snapshots(fd, path.name, child)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                incomplete.add('ci')
    except (OSError, ValueError, AttributeError, TypeError):
        incomplete.update(('lifecycle', 'hold', 'questions', 'ci'))
    if hold is not None and hold.active is None:
        incomplete.add('hold')
    if any(q.pending is None for q in questions):
        incomplete.add('questions')
    return ChildBoardEntry(child, life, tuple(questions[:_QUESTION_LIMIT]),
                           truncated_questions, hold, issue, ci, frozenset(incomplete))


def _matches_committed_history(path: Path, fd: int, expected: SourceWatermark) -> bool:
    try:
        with committed_history(path, fd) as (_, source):
            return source == expected
    except (HistoryIndexError, SourceNotCurrent, OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        return False


def _descendants_current(db: sqlite3.Connection, root: str, root_fd: int) -> bool:
    """Every open lead transcript is indexed to its file, and no live child has an unindexed one.

    Bounded by the projection's own tables: one stat per open lead and live child.
    """
    sources = open_sources(db)
    unindexed = unindexed_live_children(db)
    if len(sources) > SOURCE_LIMIT or len(unindexed) > SOURCE_LIMIT:
        return False
    for transcript, mark in sources:
        if mark is None or mark[1] != mark[0].sequence:
            return False
        try:
            with transcript_directory(root_fd, root, transcript) as fd:
                if not mark[0].current(fd):
                    return False
        except (OSError, ValueError):
            return False
    return not any(leads(root_fd, root, child) for child in unindexed)


def read_board(
    root_path: Path, *, cursor: BoardCursor | None = None, limit: int = BOARD_PAGE_LIMIT,
    lock_wait: float = LOCK_SECONDS, advance_seconds: float = ADVANCE_SECONDS,
) -> BoardPage:
    """Off-loop only. Advance the root's projection within a bounded budget, then read one page.

    ``lock_wait`` bounds the wait for another read of this root and
    ``advance_seconds`` the advance step; either running out reads PARTIAL.

    The only board writer: no store or session lifecycle starts board work, so
    a root nobody reads never writes a board. CURRENT means the projection
    reached every source's committed tip in this read; PARTIAL carries the
    watermark it reached. Cursor scope is the exact root and transcript
    snapshot; discard it if the page is not current. Child lifecycle and CI
    are independent live snapshots. An empty CI tuple means no evidence yet,
    not a passing PR.
    """
    if type(limit) is not int or not 1 <= limit <= BOARD_PAGE_LIMIT:
        raise ValueError('invalid board page limit')
    session_files.require_off_loop_lock('fleet board')
    root = root_path.name
    try:
        with board_lock(root_path, wait=lock_wait) as held:
            if not held:  # Another read of this root is still running.
                return BoardPage(root, BoardStatus.PARTIAL, None, None)
            with (
                session_files.session_root(root_path.parent) as sessions_fd,
                session_files.child_directory(sessions_fd, root) as fd,
            ):
                advance_board(root_path, fd, seconds=advance_seconds)
                return _page(root_path, fd, cursor, limit)
    except sqlite3.OperationalError as exc:
        if _busy(exc):  # Only a foreign SQLite client can hold the board busy.
            return BoardPage(root, BoardStatus.PARTIAL, None, None)
    except (OSError, ValueError, TypeError, sqlite3.Error):
        pass
    return BoardPage(root, BoardStatus.UNAVAILABLE, None, None)


def _busy(exc: sqlite3.Error) -> bool:
    return getattr(exc, 'sqlite_errorcode', 0) & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _page(root_path: Path, fd: int, cursor: BoardCursor | None, limit: int) -> BoardPage:
    root = root_path.name
    with database(root_path) as db:
        mark = checkpoint(db)
        if mark is None:  # The root's history is not indexed to its file yet.
            return BoardPage(root, BoardStatus.PARTIAL, None, None)
        watermark, through = mark
        version_ok = projection_version(db) == PROJECTION_VERSION
        if (not version_ok or through != watermark.sequence or not watermark.current(fd)
                or cursor is not None and cursor.watermark != watermark):
            return BoardPage(root, BoardStatus.PARTIAL, watermark, through if version_ok else 0)
        revision, = db.execute("SELECT revision FROM source WHERE transcript=''").fetchone()
        if cursor is not None and cursor.revision != revision:
            return BoardPage(root, BoardStatus.PARTIAL, watermark, through)
        rows = db.execute("SELECT child_id,json_extract(lifecycle,'$[1]'),json_extract(hold,'$[1]'),"
                          "json_extract(issue,'$[1]') FROM child WHERE child_id>? "
                          'ORDER BY child_id LIMIT ?', (cursor.after_child if cursor else '', limit + 1)).fetchall()
        children = tuple(_child(db, root_path, fd, *row) for row in rows[:limit])
        if (not _matches_committed_history(root_path, fd, watermark)
                or not _descendants_current(db, root, fd)):
            return BoardPage(root, BoardStatus.PARTIAL, watermark, through)
        next_cursor = BoardCursor(watermark, rows[limit - 1][0], revision) if len(rows) > limit else None
        return BoardPage(root, BoardStatus.CURRENT, watermark, through, children, next_cursor)
