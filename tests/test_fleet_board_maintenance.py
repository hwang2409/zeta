"""The shared root lifecycle maintains the board without a board reader."""

from __future__ import annotations

import asyncio
import fcntl
import json
import threading
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.fleet_board import (
    BoardPage,
    BoardStatus,
    CiCheck,
    CiCheckState,
    CiScope,
    _maintenance,
    _projection,
    publish_ci,
    read_board,
    refresh_board,
    reserve_ci,
)

pytestmark = pytest.mark.platform
NOW = '2026-12-30T12:00:00+00:00'


async def _current(root: Path, sequence: int, ready: threading.Event) -> BoardPage:
    assert await asyncio.to_thread(ready.wait, hang_guard())
    page = await asyncio.to_thread(read_board, root)
    assert page.status is BoardStatus.CURRENT and page.projected_through == sequence
    return page


async def test_commits_coalesce_while_projection_advances_in_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    finished_batch = threading.Event()
    continue_batches = threading.Event()
    ready = threading.Event()
    outcomes = []
    worker_ids = set()
    advance = _maintenance.advance_board

    # test-contract: seam pause the worker outside both SQLite transactions.
    def gated_advance(path, identity):
        worker_ids.add(threading.get_ident())
        if not entered.is_set():
            entered.set()
            if not release.wait(hang_guard()):
                raise TimeoutError('first projection batch was not released')
        outcome = advance(path, identity)
        outcomes.append(outcome)
        if len(outcomes) == 1:
            finished_batch.set()
            if not continue_batches.wait(hang_guard()):
                raise TimeoutError('projection continuation was not released')
        if outcome is True:
            ready.set()
        return outcome

    monkeypatch.setattr(_maintenance, 'advance_board', gated_advance)
    # test-contract: complexity exercise several projection batches with five rows.
    monkeypatch.setattr(_projection, '_BATCH', 2)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store = opened.store
    root = store.session_dir
    try:
        assert await asyncio.to_thread(entered.wait, hang_guard())
        for i in range(1, 6):
            row = await store.append_child_run_started_async(f'{root.name}:{i}', None, None, 'offline', NOW)
        assert (await asyncio.to_thread(read_board, root)).status is BoardStatus.UNAVAILABLE
        release.set()
        assert await asyncio.to_thread(finished_batch.wait, hang_guard())
        partial = await asyncio.to_thread(read_board, root)
        assert partial.status is BoardStatus.PARTIAL and partial.projected_through == 2
        assert len(worker_ids) == 1 and threading.get_ident() not in worker_ids
        continue_batches.set()
        page = await _current(root, row.seq, ready)
        assert outcomes == [False, False, True]
        assert {c.child_instance_id for c in page.children} == {f'{root.name}:{i}' for i in range(1, 6)}

        # Sync commit from a loop skips history SQLite on that thread. The
        # maintenance signal still catches up the shared index without a read.
        ready.clear()
        row = store.append_child_run_started(f'{root.name}:6', None, None, 'offline', NOW)
        page = await _current(root, row.seq, ready)
        assert page.watermark is not None and page.watermark.row_id == row.id
    finally:
        release.set()
        continue_batches.set()
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize('corrupt', [False, True], ids=['missing', 'corrupt'])
async def test_restart_republishes_after_history_loss(
    tmp_path: Path, corrupt: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ready = threading.Event()
    advance = _maintenance.advance_board

    # test-contract: seam signal once the board transaction commits.
    def observe_advance(path, identity):
        outcome = advance(path, identity)
        if outcome is True:
            ready.set()
        return outcome

    monkeypatch.setattr(_maintenance, 'advance_board', observe_advance)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    root = opened.store.session_dir
    try:
        await _current(root, 0, ready)
        ready.clear()
        row = await opened.store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
        await _current(root, row.seq, ready)
    finally:
        await asyncio.to_thread(opened.store.close)

    history = root / 'history-index.sqlite3'
    if corrupt:
        history.write_bytes(b'not a sqlite database')
    else:
        history.unlink()
    stale = await asyncio.to_thread(read_board, root)
    assert stale.status is BoardStatus.PARTIAL and not stale.children
    assert history.exists() is corrupt  # The reader never repairs anything.

    ready.clear()
    reopened = await asyncio.to_thread(manager.open, root.name)
    try:
        page = await _current(root, row.seq, ready)
        assert [child.child_instance_id for child in page.children] == [f'{root.name}:1']
        assert page.watermark is not None and page.watermark.row_id == row.id
    finally:
        await asyncio.to_thread(reopened.store.close)


def _lifecycle(root: Path, child_id: str) -> Path:
    path = root
    for segment in child_id.split(':')[1:]:
        path = path / 'agents' / segment
    path.mkdir(parents=True, exist_ok=True)
    (path / 'agent_lifecycle.json').write_text(json.dumps({'handle': child_id, 'state': 'running'}))
    return path


async def _board_until(root: Path, ready: threading.Event, done) -> BoardPage:
    page = await asyncio.to_thread(read_board, root)
    for _ in range(20):
        if page.status is BoardStatus.CURRENT and done(page):
            return page
        # The projection signals only when it reaches every tip; no signal means no more progress.
        if not await asyncio.to_thread(ready.wait, hang_guard()):
            break
        ready.clear()
        page = await asyncio.to_thread(read_board, root)
    return page


async def test_live_lead_commits_reach_the_root_board_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ready = threading.Event()
    advance = _maintenance.advance_board

    # test-contract: seam signal once the board reaches every transcript tip.
    def observe_advance(path, identity):
        outcome = advance(path, identity)
        if outcome is True:
            ready.set()
        return outcome

    monkeypatch.setattr(_maintenance, 'advance_board', observe_advance)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store = opened.store
    root = store.session_dir
    lead_id, grandchild = f'{root.name}:1', f'{root.name}:1:2'
    scope = CiScope(root.name, grandchild, 'owner/repo', 3, 'c' * 40)

    def has_question(page: BoardPage) -> bool:
        entry = {e.child_instance_id: e for e in page.children}.get(grandchild)
        return entry is not None and [(q.question_id, q.pending) for q in entry.questions] == [('q1', True)] \
            and bool(entry.ci)

    lead = None
    try:
        _lifecycle(root, lead_id)
        await store.append_child_run_started_async(lead_id, None, None, 'offline', NOW)
        lead = await asyncio.to_thread(
            ConversationStore, root / 'agents', session_id='1', cwd=tmp_path,
            _storage_lease=store._storage_lease, _owner_surface='child',
        )
        _lifecycle(root, grandchild)  # The lead opened its child's store.
        await lead.append_child_run_started_async(grandchild, lead_id, None, 'offline', NOW)
        # An on-loop commit defers the lead's history index to the board worker.
        lead.append_many((('notification', {
            'origin': 'notification', 'kind': 'child_question', 'child_instance_id': grandchild,
            'question_id': 'q1', 'status': 'pending', 'question': 'private', 'description': 'question',
            'text': 'private'}),))
        home = root.parent.parent
        await asyncio.to_thread(lambda: publish_ci(
            home, reserve_ci(home, scope), observed_head='c' * 40,
            checks=(CiCheck('actions/build', 1, CiCheckState.PENDING),)))
        page = await _board_until(root, ready, has_question)
        assert page.status is BoardStatus.CURRENT and has_question(page), \
            'a live grandchild question is missing from a CURRENT root board'
    finally:
        if lead is not None:
            await asyncio.to_thread(lead.close)
        await asyncio.to_thread(store.close)

    (root / 'fleet-board-v1.sqlite3').unlink()
    ready.clear()
    reopened = await asyncio.to_thread(manager.open, root.name)
    try:
        page = await _board_until(root, ready, has_question)
        assert page.status is BoardStatus.CURRENT and has_question(page), \
            'restart replay lost the grandchild question'
    finally:
        await asyncio.to_thread(reopened.store.close)


async def test_restart_recovers_finished_lead_history_without_opening_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settled = threading.Event()
    advance = _maintenance.advance_board

    # test-contract: seam signal on the last batch, including a stuck projection.
    def observe_advance(path, identity):
        outcome = advance(path, identity)
        if outcome is not False:
            settled.set()
        return outcome

    monkeypatch.setattr(_maintenance, 'advance_board', observe_advance)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store = opened.store
    root = store.session_dir
    lead_id, child = f'{root.name}:1', f'{root.name}:1:2'
    lead_path = _lifecycle(root, lead_id)
    _lifecycle(root, child)
    try:
        await store.append_child_run_started_async(lead_id, None, None, 'offline', NOW)
        lead = await asyncio.to_thread(
            ConversationStore, root / 'agents', session_id='1', cwd=tmp_path,
            _storage_lease=store._storage_lease, _owner_surface='child',
        )
        try:
            await lead.append_child_run_started_async(child, lead_id, None, 'offline', NOW)
        finally:
            await asyncio.to_thread(lead.close)
        settled.clear()
        store.append_many((('notification', {
            'origin': 'notification', 'kind': 'agent_completion', 'status': 'completed',
            'child_instance_id': lead_id, 'child_session_path': str(lead_path),
            'description': 'offline', 'text': 'finished',
        }),))
        def terminal(page: BoardPage) -> bool:
            return any(entry.child_instance_id == lead_id and entry.lifecycle is not None
                       and entry.lifecycle.state == 'completed' for entry in page.children)

        assert terminal(await _board_until(root, settled, terminal))
    finally:
        await asyncio.to_thread(store.close)

    journal = lead_path / 'conversation.jsonl'
    lease = lead_path / 'runtime.lease'
    originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in (journal, lease)}
    history = lead_path / 'history-index.sqlite3'
    history.unlink()
    (root / 'fleet-board-v1.sqlite3').unlink(missing_ok=True)
    assert not await asyncio.to_thread(refresh_board, root)  # Rediscover the lead.
    for lock_path in (lease, lead_path / '.lock'):
        with lock_path.open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not await asyncio.to_thread(refresh_board, root)
            assert not history.exists(), f'recovery raced a writer holding {lock_path.name}'
    settled.clear()
    reopened = await asyncio.to_thread(manager.open, root.name)
    try:
        assert await asyncio.to_thread(settled.wait, hang_guard())
        page = await asyncio.to_thread(read_board, root)
        assert page.status is BoardStatus.CURRENT, 'finished lead with missing history left the board partial'
        assert {entry.child_instance_id for entry in page.children} == {lead_id, child}
        assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in originals} == originals
    finally:
        await asyncio.to_thread(reopened.store.close)


@pytest.mark.parametrize('retain_lease', [False, True], ids=['last-owner', 'retained-owner'])
async def test_board_recovers_finished_lead_after_runtime_unlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retain_lease: bool,
) -> None:
    entered, advance_now, worker_idle, current = (threading.Event() for _ in range(4))
    closing, unlock_now, busy = (threading.Event() for _ in range(3))
    recover = _projection.recover_closed_history
    advance, run = _maintenance.advance_board, _maintenance.BoardMaintenance._run

    # test-contract: seam park the worker before any projection, then wait for it
    # to consume every pre-unlock signal and go idle before allowing release.
    def gated_advance(path, identity):
        entered.set()
        assert advance_now.wait(hang_guard())
        outcome = advance(path, identity)
        if outcome is True:
            current.set()
        return outcome

    def observe_run(board):
        try:
            run(board)
        finally:
            worker_idle.set()

    def observe_recovery(path, fd):
        outcome = recover(path, fd)
        if outcome is None:
            busy.set()
        return outcome

    monkeypatch.setattr(_maintenance, 'advance_board', gated_advance)
    # test-contract: seam observe worker exhaustion before runtime unlock.
    monkeypatch.setattr(_maintenance.BoardMaintenance, '_run', observe_run)
    monkeypatch.setattr(_projection, 'recover_closed_history', observe_recovery)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    lead_id, child = f'{root.name}:1', f'{root.name}:1:2'
    lead_path = _lifecycle(root, lead_id)
    _lifecycle(root, child)
    lead = retained = close_task = None
    try:
        assert await asyncio.to_thread(entered.wait, hang_guard())
        await store.append_child_run_started_async(lead_id, None, None, 'offline', NOW)
        lead = await asyncio.to_thread(
            ConversationStore, root / 'agents', session_id='1', cwd=tmp_path,
            _storage_lease=store._storage_lease, _owner_surface='child',
        )
        await lead.append_child_run_started_async(child, lead_id, None, 'offline', NOW)
        history = lead_path / 'history-index.sqlite3'
        history.unlink()
        journal = lead_path / 'conversation.jsonl'
        original = journal.read_bytes(), journal.stat().st_mtime_ns
        await asyncio.to_thread(store.append_many, (('notification', {
            'origin': 'notification', 'kind': 'agent_completion', 'status': 'completed',
            'child_instance_id': lead_id, 'child_session_path': str(lead_path),
            'description': 'offline', 'text': 'finished',
        }),))

        lease = lead.execution_lease
        retained = lease.retain() if retain_lease else None
        close = type(lease).close

        # test-contract: seam force the recovery attempt before the closing
        # owner's actual flock release, not just before store.close returns.
        def gated_close(owner, *args, **kwargs):
            if owner is lease and not closing.is_set():
                closing.set()
                assert unlock_now.wait(hang_guard())
            return close(owner, *args, **kwargs)

        monkeypatch.setattr(type(lease), 'close', gated_close)
        close_task = asyncio.create_task(asyncio.to_thread(lead.close))
        assert await asyncio.to_thread(closing.wait, hang_guard())
        with (lead_path / '.lock').open('r+b') as append_lock:
            fcntl.flock(append_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            advance_now.set()
            assert await asyncio.to_thread(worker_idle.wait, hang_guard())
            page = await asyncio.to_thread(read_board, root)
            assert busy.is_set() and page.status is BoardStatus.PARTIAL and not history.exists()
        unlock_now.set()
        await asyncio.wait_for(asyncio.shield(close_task), hang_guard())
        if retained is not None:
            # Closing the store did not unlock the retained runtime lease.
            with (lead_path / 'runtime.lease').open('r+b') as probe, pytest.raises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await asyncio.to_thread(retained.close)
        assert await asyncio.to_thread(current.wait, hang_guard()), 'board did not recover after runtime unlock'
        page = await asyncio.to_thread(read_board, root)
        assert page.status is BoardStatus.CURRENT
        assert {entry.child_instance_id for entry in page.children} == {lead_id, child}
        assert (journal.read_bytes(), journal.stat().st_mtime_ns) == original
    finally:
        advance_now.set()
        unlock_now.set()
        if close_task is not None:
            await asyncio.wait_for(asyncio.shield(close_task), hang_guard())
        if retained is not None:
            await asyncio.to_thread(retained.close)
        if lead is not None:
            await asyncio.to_thread(lead.close)
        await asyncio.to_thread(store.close)
