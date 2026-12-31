"""Contract tests for the child board and its durable CI fact writer."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.core.session_metadata import SessionMetadata
from zeta.core.store import ConversationStore
from zeta.fleet_board import (
    BoardStatus,
    CiCheck,
    CiCheckState,
    CiPublishResult,
    CiScope,
    Issue,
    RowSource,
    publish_ci,
    read_board,
    read_ci,
    refresh_board,
    reserve_ci,
)
from zeta.fleet_board._projection import RETRY, advance_board, board_path
from zeta.storage_format import open_writer

pytestmark = pytest.mark.platform  # Pinned session folders, atomic files and flock.

NOW = '2026-12-30T12:00:00+00:00'
A, B = 'a' * 40, 'b' * 40


def _root(home: Path) -> Path:
    with open_writer(home):
        pass
    root = home / 'sessions' / 'root'
    root.mkdir(parents=True, exist_ok=True)
    meta = SessionMetadata(
        version=1, session_id='root', created_at=NOW, updated_at=NOW,
        provider='openai', model='test', cwd=str(home), retained_tail=10, compaction_budget=10_000,
    )
    (root / 'meta.json').write_text(json.dumps(meta.to_dict()))
    return root


def _child(root: Path, child_id: str, **fields: object) -> Path:
    path = root
    for segment in child_id.split(':')[1:]:
        path = path / 'agents' / segment
    path.mkdir(parents=True, exist_ok=True)
    (path / 'agent_lifecycle.json').write_text(json.dumps({'handle': child_id, 'state': 'running', **fields}))
    return path


def test_board_refresh_is_separate_and_cursor_is_snapshot_scoped(tmp_path: Path) -> None:
    root = _root(tmp_path)
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        assert read_board(root).status is BoardStatus.UNAVAILABLE
        store.append_child_run_started('root:2', None, None, 'private task', NOW)
        store.append_child_run_started('root:1', None, None, 'private task', NOW)
        assert refresh_board(root)
        page = read_board(root, limit=1)
        assert page.status is BoardStatus.CURRENT
        assert [child.child_instance_id for child in page.children] == ['root:1']
        assert page.next_cursor is not None
        second = read_board(root, cursor=page.next_cursor, limit=1)
        assert [child.child_instance_id for child in second.children] == ['root:2']
        row = store.append_child_run_started('root:3', None, None, 'private task', NOW)
        assert read_board(root).status is BoardStatus.PARTIAL
        assert refresh_board(root)
        current = read_board(root)
        assert current.watermark is not None
        assert (current.projected_through, current.watermark.row_id) == (row.seq, row.id)
        assert read_board(root, cursor=page.next_cursor).status is BoardStatus.PARTIAL


def test_board_keeps_questions_holds_and_ci_independent(tmp_path: Path) -> None:
    root = _root(tmp_path)
    child = 'root:1:2'
    path = _child(root, child, account_status={'held': True})
    scope = CiScope(root.name, child, 'owner/repo', 12, A)
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        question, hold = store.append_many((
            ('notification', {'origin': 'notification', 'kind': 'child_question',
                              'child_instance_id': child, 'question_id': 'q1', 'status': 'pending',
                              'question': 'private question', 'description': 'question', 'text': 'private message'}),
            ('notification', {'origin': 'notification', 'kind': 'child_hold', 'status': 'held',
                              'child_instance_id': child, 'child_session_path': str(path), 'description': 'private task',
                              'until': NOW, 'provider': 'test', 'reason': 'rate_limit', 'retry_after': 120,
                              'text': 'private hold details'}),
        ))
        publish_ci(tmp_path, reserve_ci(tmp_path, scope), observed_head=A,
                   checks=(CiCheck('actions/build', 1, CiCheckState.PENDING),))
        assert refresh_board(root)
        (entry,) = read_board(root).children
        assert entry.child_instance_id == child
        assert entry.hold is not None and entry.hold.active is True
        assert entry.hold.source is not None and entry.hold.source.row_id == hold.id
        assert [(q.question_id, q.pending) for q in entry.questions] == [('q1', True)]
        assert entry.ci[0].checks[0].state is CiCheckState.PENDING
        assert 'private' not in repr(entry)

        store.append_many((('notification_ack', {'notification_id': question.id}),))
        store._sync_history_index(())
        _child(root, child, account_status={'held': False})
        assert refresh_board(root)
        (entry,) = read_board(root).children
        assert entry.hold is None
        assert len(entry.questions) == 1 and entry.questions[0].pending is None
        assert 'questions' in entry.incomplete
        assert entry.ci[0].checks[0].state is CiCheckState.PENDING


def test_ci_orders_head_observations_and_run_identity_separately(tmp_path: Path) -> None:
    root = _root(tmp_path)
    _child(root, 'root:1')
    scope = CiScope('root', 'root:1', 'Owner/Repo', 5, A)
    assert read_ci(tmp_path, scope) is None
    before = reserve_ci(tmp_path, scope)
    current = reserve_ci(tmp_path, scope)
    check = 'actions/build'
    assert publish_ci(tmp_path, current, observed_head=A,
                      checks=(CiCheck(check, 10, CiCheckState.FAILED),)) is CiPublishResult.CURRENT
    refresh = reserve_ci(tmp_path, scope)
    publish_ci(tmp_path, refresh, observed_head=A,
               checks=(CiCheck(check, 8, CiCheckState.PASSED),))
    regress = reserve_ci(tmp_path, scope)
    publish_ci(tmp_path, regress, observed_head=A,
               checks=(CiCheck(check, 10, CiCheckState.PENDING),))
    view = read_ci(tmp_path, scope)
    assert view is not None and view.checks == (CiCheck(check, 10, CiCheckState.FAILED),)
    assert publish_ci(tmp_path, before, observed_head=A,
                      checks=(CiCheck(check, 11, CiCheckState.QUEUED),)) is CiPublishResult.CURRENT
    view = read_ci(tmp_path, scope)
    assert view is not None and view.checks == (CiCheck(check, 11, CiCheckState.QUEUED),)
    assert view.generation == regress.generation

    late = reserve_ci(tmp_path, scope)
    changed = reserve_ci(tmp_path, scope)
    assert publish_ci(tmp_path, changed, observed_head=B) is CiPublishResult.SUPERSEDED
    assert publish_ci(tmp_path, late, observed_head=A,
                      checks=(CiCheck(check, 12, CiCheckState.PASSED),)) is CiPublishResult.STALE
    new_scope = CiScope('root', 'root:1', 'owner/repo', 5, B)
    publish_ci(tmp_path, reserve_ci(tmp_path, new_scope), observed_head=B,
               checks=(CiCheck(check, 13, CiCheckState.PENDING),))
    view = read_ci(tmp_path, scope)
    assert view is not None and view.superseded and view.observed_head == B and not view.checks
    new = read_ci(tmp_path, new_scope)
    assert new is not None and new.checks == (CiCheck(check, 13, CiCheckState.PENDING),)


def test_ci_rejects_wrong_handle_and_wrong_head(tmp_path: Path) -> None:
    root = _root(tmp_path)
    _child(root, 'root:10', handle='root:1')
    wrong = CiScope('root', 'root:10', 'owner/repo', 5, A)
    with pytest.raises(ValueError, match='does not own'):
        reserve_ci(tmp_path, wrong)
    _child(root, 'root:10')
    reservation = reserve_ci(tmp_path, wrong)
    with pytest.raises(ValueError, match='expected head'):
        publish_ci(tmp_path, reservation, observed_head=B, checks=(CiCheck('actions/build', 1, CiCheckState.PASSED),))
    assert read_ci(tmp_path, wrong) is None


def test_board_folds_typed_idle_categories_and_ignores_legacy_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Child-idle source-writer schema updates land in a separate slice; allow new contract keys here.
    monkeypatch.setattr('zeta.core.store._validation.reject_unknown_keys', lambda *_args, **_kwargs: None)
    root = _root(tmp_path)
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        idle_row, _note_row, decision_row, blocker_row, sched_row, repo_row, stall_row, _legacy_row, mirror_row = (
            store.append_many((
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:1', 'child_session_path': str(root / 'agents' / '1'),
                                  'description': 'idle child', 'text': 'BLOCKED: ignore text',
                                  'child_category': 'idle', 'child_disposition': 'board_only'}),
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:2', 'child_session_path': str(root / 'agents' / '2'),
                                  'description': 'note child', 'text': 'decision needed in text only',
                                  'child_category': 'note', 'child_disposition': 'board_only'}),
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:3', 'child_session_path': str(root / 'agents' / '3'),
                                  'description': 'decision child', 'text': 'private decision text',
                                  'child_category': 'decision'}),
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:4', 'child_session_path': str(root / 'agents' / '4'),
                                  'description': 'blocker child', 'text': 'private blocker text',
                                  'child_category': 'blocker'}),
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:5', 'child_session_path': str(root / 'agents' / '5'),
                                  'description': 'sched stall', 'text': 'private sched text',
                                  'child_category': 'scheduler_stall'}),
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:6', 'child_session_path': str(root / 'agents' / '6'),
                                  'description': 'repo stall', 'text': 'private repo text',
                                  'child_category': 'repository_stall'}),
                ('notification', {'origin': 'notification', 'kind': 'child_stall', 'status': 'stalled',
                                  'child_instance_id': 'root:7', 'child_session_path': str(root / 'agents' / '7'),
                                  'description': 'typed stall', 'last_progress_at': NOW,
                                  'stalled_seconds': 300, 'text': 'private stall text'}),
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:8', 'child_session_path': str(root / 'agents' / '8'),
                                  'description': 'legacy idle', 'text': 'BLOCKED: need a decision',
                                  'display_only': True}),
                ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                                  'child_instance_id': 'root:3:1', 'child_session_path': str(root / 'agents' / '3' / 'agents' / '1'),
                                  'description': 'grandchild mirror', 'text': 'private mirror text',
                                  'child_category': 'decision', 'display_only': True}),
            ))
        )
        # Acking an actionable notice must not clear the issue or treat ack as resolution.
        store.append_many((
            ('notification_ack', {'notification_id': decision_row.id}),
            ('notification_ack', {'notification_id': blocker_row.id}),
        ))
        store._sync_history_index(())
        assert refresh_board(root)
        board = {entry.child_instance_id: entry for entry in read_board(root).children}
        assert board['root:1'].lifecycle is not None
        assert board['root:1'].lifecycle.state == 'idle'
        assert board['root:1'].lifecycle.source == RowSource(idle_row.seq, idle_row.id)
        assert board['root:1'].issue is None
        assert board['root:2'].lifecycle is None and board['root:2'].issue is None
        assert board['root:3'].issue == Issue('decision', RowSource(decision_row.seq, decision_row.id))
        assert board['root:4'].issue == Issue('blocker', RowSource(blocker_row.seq, blocker_row.id))
        assert board['root:5'].issue == Issue('scheduler_stall', RowSource(sched_row.seq, sched_row.id))
        assert board['root:6'].issue == Issue('repository_stall', RowSource(repo_row.seq, repo_row.id))
        assert board['root:7'].issue == Issue('stall', RowSource(stall_row.seq, stall_row.id))
        assert board['root:8'].lifecycle is None and board['root:8'].issue is None
        assert board['root:3:1'].issue == Issue('decision', RowSource(mirror_row.seq, mirror_row.id))
        assert 'private' not in repr(board)


def test_board_folds_typed_hold_categories_and_preserves_legacy(tmp_path: Path) -> None:
    root = _root(tmp_path)
    p1 = _child(root, 'root:1', account_status={'held': True})
    p2 = _child(root, 'root:2', account_status={'held': True})
    p3 = _child(root, 'root:3', account_status={'held': True})
    p4 = _child(root, 'root:4', account_status={'held': True})
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        rec, unrec, legacy, _ = store.append_many((
            ('notification', {'origin': 'notification', 'kind': 'child_hold', 'status': 'held',
                              'child_instance_id': 'root:1', 'child_session_path': str(p1), 'description': 'h1',
                              'until': NOW, 'provider': 'test', 'reason': 'rate_limit', 'retry_after': 60,
                              'text': 'private', 'child_category': 'recovering_hold',
                              'child_disposition': 'board_only'}),
            ('notification', {'origin': 'notification', 'kind': 'child_hold', 'status': 'held',
                              'child_instance_id': 'root:2', 'child_session_path': str(p2), 'description': 'h2',
                              'until': NOW, 'provider': 'test', 'reason': 'subscription_limit', 'retry_after': 600,
                              'text': 'private', 'child_category': 'unrecovering_hold', 'display_only': True}),
            ('notification', {'origin': 'notification', 'kind': 'child_hold', 'status': 'held',
                              'child_instance_id': 'root:3', 'child_session_path': str(p3), 'description': 'h3',
                              'until': NOW, 'provider': 'test', 'reason': 'rate_limit', 'retry_after': 60,
                              'text': 'private'}),
            ('notification', {'origin': 'notification', 'kind': 'child_hold', 'status': 'held',
                              'child_instance_id': 'root:4', 'child_session_path': str(p4), 'description': 'h4',
                              'until': NOW, 'provider': 'test', 'reason': 'rate_limit', 'retry_after': 60,
                              'text': 'private', 'child_category': 'unrecovering_hold',
                              'provider_switch': {'state': 'moved'}}),
        ))
        assert refresh_board(root)
        board = {entry.child_instance_id: entry for entry in read_board(root).children}
        assert board['root:1'].hold is not None
        assert board['root:1'].hold.active is True
        assert board['root:1'].hold.automatic_recovery is True
        assert board['root:1'].hold.source == RowSource(rec.seq, rec.id)
        assert board['root:2'].hold is not None
        assert board['root:2'].hold.active is True
        assert board['root:2'].hold.automatic_recovery is False
        assert board['root:2'].hold.source == RowSource(unrec.seq, unrec.id)
        assert board['root:3'].hold is not None
        assert board['root:3'].hold.active is True
        assert board['root:3'].hold.automatic_recovery is None
        assert board['root:3'].hold.source == RowSource(legacy.seq, legacy.id)
        assert board['root:4'].hold is not None and board['root:4'].hold.kind == 'provider_hold'
        assert board['root:4'].hold.source is None


def test_board_folds_typed_completion_categories_and_lost_terminal(tmp_path: Path) -> None:
    root = _root(tmp_path)
    p1 = _child(root, 'root:1', state='completed')
    p2 = _child(root, 'root:2', state='canceled')
    p3 = _child(root, 'root:3', state='completed')
    p4 = _child(root, 'root:4', state='failed')
    p5 = _child(root, 'root:5', state='running', account_status={'held': True})
    p6 = _child(root, 'root:6', state='completed')
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        store.append_many((
            ('notification', {'origin': 'notification', 'kind': 'child_question',
                              'child_instance_id': 'root:5', 'question_id': 'q-lost', 'status': 'pending',
                              'question': 'private', 'description': 'q', 'text': 'private'}),
            ('notification', {'origin': 'notification', 'kind': 'child_hold', 'status': 'held',
                              'child_instance_id': 'root:5', 'child_session_path': str(p5), 'description': 'h',
                              'until': NOW, 'provider': 'test', 'reason': 'rate_limit', 'retry_after': 60,
                              'text': 'private', 'child_category': 'unrecovering_hold'}),
        ))
        c1, c2, c3, c4, c5, c6 = store.append_many((
            ('notification', {'origin': 'notification', 'kind': 'agent_completion', 'status': 'completed',
                              'child_instance_id': 'root:1', 'child_session_path': str(p1), 'description': 'd1',
                              'text': 'private', 'child_category': 'completed', 'child_disposition': 'board_only'}),
            ('notification', {'origin': 'notification', 'kind': 'agent_completion', 'status': 'canceled',
                              'child_instance_id': 'root:2', 'child_session_path': str(p2), 'description': 'd2',
                              'text': 'private', 'child_category': 'canceled', 'child_disposition': 'board_only'}),
            ('notification', {'origin': 'notification', 'kind': 'agent_completion', 'status': 'completed',
                              'child_instance_id': 'root:3', 'child_session_path': str(p3), 'description': 'd3',
                              'text': 'private', 'report_status': 'blocked', 'summary': 'blocked',
                              'child_category': 'blocked'}),
            ('notification', {'origin': 'notification', 'kind': 'agent_completion', 'status': 'error',
                              'child_instance_id': 'root:4', 'child_session_path': str(p4), 'description': 'd4',
                              'text': 'private', 'child_category': 'failed'}),
            ('notification', {'origin': 'notification', 'kind': 'agent_completion', 'status': 'error',
                              'child_instance_id': 'root:5', 'child_session_path': str(p5), 'description': 'd5',
                              'text': 'private', 'child_category': 'lost'}),
            ('notification', {'origin': 'notification', 'kind': 'agent_completion', 'status': 'completed',
                              'child_instance_id': 'root:6', 'child_session_path': str(p6), 'description': 'd6',
                              'text': 'private', 'report_status': 'blocked', 'summary': 'blocked on upstream'}),
        ))
        assert refresh_board(root)
        board = {entry.child_instance_id: entry for entry in read_board(root).children}
        assert board['root:1'].lifecycle is not None and board['root:1'].lifecycle.state == 'completed'
        assert board['root:1'].lifecycle.source == RowSource(c1.seq, c1.id)
        assert board['root:1'].issue is None
        assert board['root:2'].lifecycle is not None and board['root:2'].lifecycle.state == 'canceled'
        assert board['root:2'].lifecycle.source == RowSource(c2.seq, c2.id)
        assert board['root:2'].issue is None
        assert board['root:3'].lifecycle is not None and board['root:3'].lifecycle.state == 'completed'
        assert board['root:3'].lifecycle.source == RowSource(c3.seq, c3.id)
        assert board['root:3'].issue == Issue('blocked', RowSource(c3.seq, c3.id))
        assert board['root:4'].lifecycle is not None and board['root:4'].lifecycle.state == 'failed'
        assert board['root:4'].lifecycle.source == RowSource(c4.seq, c4.id)
        assert board['root:4'].issue is None
        assert board['root:5'].lifecycle is not None and board['root:5'].lifecycle.state == 'lost'
        assert board['root:5'].lifecycle.source == RowSource(c5.seq, c5.id)
        assert board['root:5'].hold is None and board['root:5'].questions == () and board['root:5'].issue is None
        assert board['root:6'].issue == Issue('blocked', RowSource(c6.seq, c6.id))


def test_board_rebuilds_stale_projection_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr('zeta.core.store._validation.reject_unknown_keys', lambda *_args, **_kwargs: None)
    root = _root(tmp_path)
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        row, = store.append_many((
            ('notification', {'origin': 'notification', 'kind': 'child_idle', 'status': 'child_idle',
                              'child_instance_id': 'root:1', 'child_session_path': str(root / 'agents' / '1'),
                              'description': 'd', 'text': 'private', 'child_category': 'blocker'}),
        ))
        assert refresh_board(root)
        with sqlite3.connect(board_path(root)) as db:
            db.execute('PRAGMA user_version = 0')
            db.execute("UPDATE child SET issue = NULL WHERE child_id = 'root:1'")
            db.commit()
        stale = read_board(root)
        assert stale.status is BoardStatus.PARTIAL and stale.projected_through == 0
        assert refresh_board(root)
        rebuilt = read_board(root)
        assert rebuilt.status is BoardStatus.CURRENT
        assert rebuilt.children[0].issue == Issue('blocker', RowSource(row.seq, row.id))


def _ask(child: str, question: str) -> tuple[str, dict]:
    return ('notification', {'origin': 'notification', 'kind': 'child_question', 'child_instance_id': child,
                             'question_id': question, 'status': 'pending', 'question': 'private question',
                             'description': 'question', 'text': 'private message'})


def _refreshed(root: Path, *, batches: int = 4) -> None:
    for _ in range(batches):  # Root, then each newly found lead transcript.
        if refresh_board(root):
            return
    raise AssertionError('board did not reach every transcript tip')


def test_grandchild_facts_in_a_lead_transcript_reach_the_root_board(tmp_path: Path) -> None:
    root = _root(tmp_path)
    lead_id, grandchild = 'root:1', 'root:1:2'
    _child(root, lead_id)
    path = _child(root, grandchild, account_status={'held': True})
    scope = CiScope(root.name, grandchild, 'owner/repo', 7, A)
    with (
        ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store,
        ConversationStore(root / 'agents', session_id='1', cwd=tmp_path) as lead,
    ):
        store.append_child_run_started(lead_id, None, None, 'private task', NOW)
        lead.append_child_run_started(grandchild, lead_id, None, 'private task', NOW)
        question, hold = lead.append_many((
            _ask(grandchild, 'q1'),
            ('notification', {'origin': 'notification', 'kind': 'child_hold', 'status': 'held',
                              'child_instance_id': grandchild, 'child_session_path': str(path),
                              'description': 'private task', 'until': NOW, 'provider': 'test',
                              'reason': 'rate_limit', 'retry_after': 120, 'text': 'private hold details'}),
        ))
        lead._sync_history_index(())
        publish_ci(tmp_path, reserve_ci(tmp_path, scope), observed_head=A,
                   checks=(CiCheck('actions/build', 1, CiCheckState.FAILED),))
        _refreshed(root)
        page = read_board(root)
        assert page.status is BoardStatus.CURRENT
        board = {entry.child_instance_id: entry for entry in page.children}
        assert set(board) == {lead_id, grandchild}, 'an active grandchild is missing from the root board'
        entry = board[grandchild]
        assert [(q.question_id, q.pending, q.source.row_id) for q in entry.questions] == [('q1', True, question.id)]
        assert entry.hold is not None and entry.hold.active is True and entry.hold.source is not None
        assert entry.hold.source.row_id == hold.id
        assert entry.ci[0].checks[0].state is CiCheckState.FAILED
        assert 'private' not in repr(page)

        # A lead commit the board has not indexed is partial, never CURRENT.
        lead.append_many((('notification', {'origin': 'notification', 'kind': 'child_question_withdrawn',
                                            'child_instance_id': grandchild, 'question_id': 'q1',
                                            'status': 'withdrawn', 'description': 'question',
                                            'text': 'private withdrawal'}),))
        lead._sync_history_index(())
        assert read_board(root).status is BoardStatus.PARTIAL
        _refreshed(root)
        (entry,) = [e for e in read_board(root).children if e.child_instance_id == grandchild]
        assert entry.questions == ()

        # Replay from committed history alone rebuilds the same nested facts.
        board_path(root).unlink()
        _refreshed(root)
        page = read_board(root)
        assert page.status is BoardStatus.CURRENT
        board = {entry.child_instance_id: entry for entry in page.children}
        assert board[grandchild].hold is not None and board[grandchild].questions == ()
        assert board[grandchild].ci[0].checks[0].state is CiCheckState.FAILED

        # A live child that opened its own child store but isn't indexed yet is partial.
        store.append_child_run_started('root:3', None, None, 'private task', NOW)
        _refreshed(root)
        _child(root, 'root:3:1')
        assert read_board(root).status is BoardStatus.PARTIAL


def test_handoff_replay_matches_incremental_across_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # test-contract: complexity a cold pass reaches the new owner before the old owner's stall.
    monkeypatch.setattr('zeta.fleet_board._projection._BATCH', 1)
    root = _root(tmp_path)
    lead_id, child = 'root:1', 'root:1:2'
    lead_path = _child(root, lead_id)
    child_path = _child(root, child)
    (child_path / 'agent_lifecycle.json').unlink()  # Read the projected lifecycle, not a live overlay.
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        with ConversationStore(root / 'agents', session_id='1', cwd=tmp_path) as lead:
            store.append_child_run_started(lead_id, None, None, 'offline', NOW)
            lead.append_child_run_started(child, lead_id, None, 'offline', NOW)
            lead.append_many((('notification', {
                'origin': 'notification', 'kind': 'child_stall', 'status': 'stalled',
                'child_instance_id': child, 'child_session_path': str(child_path),
                'description': 'offline', 'last_progress_at': NOW, 'stalled_seconds': 300, 'text': 'stall',
            }),))
            _refreshed(root)
            before = next(c for c in read_board(root).children if c.child_instance_id == child)
            assert before.issue is not None and before.issue.kind == 'stall'

        # After handoff, the original ancestry in the run ID is unchanged, but
        # recovery goes to the adopter's transcript, not the spawner's.
        recovered, _ = store.append_many((
            ('notification', {'origin': 'notification', 'kind': 'child_recovered', 'episode': 1,
                              'logical_id': f'child-recovered:{child}:1', 'display_only': True,
                              'child_instance_id': child, 'child_session_path': str(child_path),
                              'description': 'offline', 'text': 'recovered'}),
            ('notification', {'origin': 'notification', 'kind': 'agent_completion', 'status': 'completed',
                              'child_instance_id': lead_id, 'child_session_path': str(lead_path),
                              'description': 'offline', 'text': 'finished'}),
        ))
        _refreshed(root)
        incremental = read_board(root)
        entry = next(c for c in incremental.children if c.child_instance_id == child)
        assert entry.lifecycle is not None and entry.lifecycle.source == RowSource(recovered.seq, recovered.id)
        assert entry.issue is None

        board_path(root).unlink()
        _refreshed(root)
        rebuilt = read_board(root)
        assert rebuilt.children == incremental.children, 'cold replay restored a pre-adoption fact'


def test_cursor_rejects_descendant_only_advancement(tmp_path: Path) -> None:
    root = _root(tmp_path)
    lead_id, child = 'root:1', 'root:1:2'
    _child(root, child)
    with (
        ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store,
        ConversationStore(root / 'agents', session_id='1', cwd=tmp_path) as lead,
    ):
        store.append_child_run_started(lead_id, None, None, 'offline', NOW)
        lead.append_child_run_started(child, lead_id, None, 'offline', NOW)
        _refreshed(root)
        first = read_board(root, limit=1)
        assert first.next_cursor is not None
        assert read_board(root, cursor=first.next_cursor).status is BoardStatus.CURRENT

        lead.append_many((_ask(child, 'new-question'),))
        _refreshed(root)
        current = read_board(root, limit=1)
        assert current.status is BoardStatus.CURRENT and current.watermark == first.watermark
        stale = read_board(root, cursor=first.next_cursor)
        assert stale.status is BoardStatus.PARTIAL and not stale.children, 'old cursor accepted a new lead snapshot'
        assert current.next_cursor is not None
        (entry,) = read_board(root, cursor=current.next_cursor).children
        assert [q.question_id for q in entry.questions] == ['new-question']


@pytest.mark.parametrize(('delivery', 'target'), [
    pytest.param(('mirror', 'owner'), 'owner', id='mirror-first'),
    pytest.param(('owner', 'mirror'), 'owner', id='owner-first'),
    pytest.param(('owner', 'mirror', 'reroute'), 'reroute', id='owner-rerouted-to-root'),
])
def test_terminal_receipt_provenance_survives_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivery: tuple[str, ...], target: str,
) -> None:
    # test-contract: complexity root can fold its mirror before the lead reaches its receipt.
    monkeypatch.setattr('zeta.fleet_board._projection._BATCH', 1)
    root = _root(tmp_path)
    lead_id, child = 'root:1', 'root:1:2'
    path = _child(root, child)
    (path / 'agent_lifecycle.json').unlink()
    completion = {
        'origin': 'notification',
        'child_instance_id': child, 'child_session_path': str(path),
        'description': 'offline', 'text': 'finished',
    }
    with (
        ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store,
        ConversationStore(root / 'agents', session_id='1', cwd=tmp_path) as lead,
    ):
        store.append_child_run_started(lead_id, None, None, 'offline', NOW)
        lead.append_child_run_started(child, lead_id, None, 'offline', NOW)
        _refreshed(root)
        blocked = {'child_category': 'blocked', 'report_status': 'blocked', 'summary': 'blocked on upstream'}
        rows = {}
        winner = None
        for recipient in delivery:
            owner, facts = {
                'mirror': (store, {'display_only': True, 'child_category': 'completed'}),
                'owner': (lead, blocked),
                # Rerouting keeps the completion payload, but upgrades the root mirror.
                'reroute': (store, {**blocked, 'orphaned_from': lead_id}),
            }[recipient]
            (rows[recipient],) = owner.append_many((('notification', {
                **completion, **facts, 'kind': 'agent_completion', 'status': 'completed',
            }),))
            if winner is None or recipient != 'mirror':
                winner = recipient
            _refreshed(root)
            entry = next(c for c in read_board(root).children if c.child_instance_id == child)
            assert entry.lifecycle is not None and entry.lifecycle.state == 'completed'
            assert entry.lifecycle.source == RowSource(rows[winner].seq, rows[winner].id), (
                'incremental board chose a less authoritative terminal receipt'
            )

        # A recovery can clear nonterminal issues, but cannot clear this terminal blocker.
        store.append_many((('notification', {
            **completion, 'kind': 'child_recovered', 'display_only': True,
            'episode': 1, 'logical_id': f'child-recovered:{child}:1',
        }), _ask(child, 'late-question')))
        expected = RowSource(rows[target].seq, rows[target].id)
        for phase in ('incremental', 'cold replay'):
            if phase == 'cold replay':
                board_path(root).unlink()
            _refreshed(root, batches=8)  # One row per batch, including the late facts.
            page = read_board(root)
            assert page.status is BoardStatus.CURRENT
            entry = next(c for c in page.children if c.child_instance_id == child)
            assert entry.lifecycle is not None and entry.lifecycle.state == 'completed'
            assert entry.lifecycle.source == expected, f'{phase} chose a less authoritative terminal receipt'
            assert entry.issue == Issue('blocked', expected), f'{phase} lost the winning blocker provenance'
            assert entry.questions == ()


def test_live_board_waits_out_a_concurrent_board_commit(tmp_path: Path) -> None:
    root = _root(tmp_path)
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        store.append_child_run_started('root:1', None, None, 'private task', NOW)
        assert refresh_board(root)
        locked = threading.Event()

        def commit() -> None:
            # A board writer's commit holds the exclusive lock for one batch.
            with sqlite3.connect(board_path(root), timeout=0) as writer:
                writer.execute('BEGIN EXCLUSIVE')
                locked.set()
                # test-contract: latency hold the commit lock while the reader starts.
                time.sleep(0.2)
                writer.rollback()

        thread = threading.Thread(target=commit)
        thread.start()
        try:
            assert locked.wait(hang_guard())
            assert read_board(root).status is BoardStatus.CURRENT, 'live root read as unavailable during a commit'
        finally:
            thread.join(hang_guard())


def test_board_commit_blocked_by_a_reader_retries(tmp_path: Path) -> None:
    root = _root(tmp_path)
    with ConversationStore(root.parent, session_id=root.name, cwd=tmp_path) as store:
        store.append_child_run_started('root:1', None, None, 'private task', NOW)
        assert refresh_board(root)
        store.append_child_run_started('root:2', None, None, 'private task', NOW)
        with sqlite3.connect(board_path(root), timeout=0) as reader:
            reader.execute('BEGIN')
            reader.execute('SELECT count(*) FROM source').fetchone()
            assert advance_board(root) == RETRY, 'reader contention stopped board maintenance'
            reader.rollback()
        assert refresh_board(root)
        assert read_board(root).status is BoardStatus.CURRENT
