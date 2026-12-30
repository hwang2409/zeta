"""Contract tests for the child board and its durable CI fact writer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zeta.core.session_metadata import SessionMetadata
from zeta.core.store import ConversationStore
from zeta.fleet_board import (
    BoardStatus,
    CiCheck,
    CiCheckState,
    CiPublishResult,
    CiScope,
    publish_ci,
    read_board,
    read_ci,
    refresh_board,
    reserve_ci,
)

pytestmark = pytest.mark.platform  # Pinned session folders, atomic files and flock.

NOW = '2026-12-30T12:00:00+00:00'
A, B = 'a' * 40, 'b' * 40


def _root(home: Path) -> Path:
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
