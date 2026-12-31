"""The board is a pull projection: only a read advances it, within a bounded budget."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, hang_guard
from zeta import fleet_board
from zeta.core import history_status
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.core.store._history_rebuild import catch_up_history, history_index_ready
from zeta.fleet_board import (
    BoardPage,
    BoardStatus,
    CiCheck,
    CiCheckState,
    CiScope,
    _projection,
    publish_ci,
    read_board,
    reserve_ci,
)
from zeta.protocol.types import Message, MessageRole, TextContent

pytestmark = pytest.mark.platform
NOW = '2026-12-30T12:00:00+00:00'


async def _read(root: Path) -> BoardPage:
    return await asyncio.to_thread(read_board, root)


async def _current(root: Path, *, reads: int = 4) -> BoardPage:
    """Read until CURRENT; each read advances at most its own budget."""
    for _ in range(reads):
        page = await _read(root)
        if page.status is BoardStatus.CURRENT:
            return page
    raise AssertionError(f'board stayed {page.status.value} after {reads} reads')


def _lifecycle(root: Path, child_id: str) -> Path:
    path = root
    for segment in child_id.split(':')[1:]:
        path = path / 'agents' / segment
    path.mkdir(parents=True, exist_ok=True)
    (path / 'agent_lifecycle.json').write_text(json.dumps({'handle': child_id, 'state': 'running'}))
    return path


def _completion(lead_id: str, lead_path: Path) -> tuple[tuple[str, dict], ...]:
    return (('notification', {
        'origin': 'notification', 'kind': 'agent_completion', 'status': 'completed',
        'child_instance_id': lead_id, 'child_session_path': str(lead_path),
        'description': 'offline', 'text': 'finished',
    }),)


async def _finished_lead(manager: SessionManager, tmp_path: Path) -> tuple[ConversationStore, Path, str, str, Path]:
    """An open root whose lead started one grandchild, closed, and then finished."""
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    lead_id, child = f'{root.name}:1', f'{root.name}:1:2'
    lead_path = _lifecycle(root, lead_id)
    _lifecycle(root, child)
    await store.append_child_run_started_async(lead_id, None, None, 'offline', NOW)
    lead = await asyncio.to_thread(
        ConversationStore, root / 'agents', session_id='1', cwd=tmp_path,
        _storage_lease=store._storage_lease, _owner_surface='child',
    )
    try:
        await lead.append_child_run_started_async(child, lead_id, None, 'offline', NOW)
    finally:
        await asyncio.to_thread(lead.close)
    return store, root, lead_id, child, lead_path


async def test_sessions_nobody_reads_never_write_a_board(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    try:
        lead_path = _lifecycle(root, f'{root.name}:1')
        await store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
        await asyncio.to_thread(store.append_many, _completion(f'{root.name}:1', lead_path))
    finally:
        await asyncio.to_thread(store.close)
    reopened = await asyncio.to_thread(manager.open, root.name)
    await asyncio.to_thread(reopened.store.close)
    assert not (tmp_path / 'fleet-board-v1').exists(), 'a store lifecycle wrote board state nobody read'

    page = await _current(root, reads=1)
    assert [entry.child_instance_id for entry in page.children] == [f'{root.name}:1']
    assert _projection.board_path(root).is_file()


async def test_reads_advance_in_bounded_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # test-contract: complexity one two-row batch per read exercises several reads with five rows.
    monkeypatch.setattr(_projection, '_BATCH', 2)
    monkeypatch.setattr(_projection, 'ADVANCE_PASSES', 1)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store = opened.store
    root = store.session_dir
    try:
        for i in range(1, 6):
            row = await store.append_child_run_started_async(f'{root.name}:{i}', None, None, 'offline', NOW)
        reached = []
        page = await _read(root)
        while page.status is BoardStatus.PARTIAL:
            assert page.watermark is not None and page.watermark.row_id == row.id
            reached.append(page.projected_through)
            page = await _read(root)
        assert page.status is BoardStatus.CURRENT and page.projected_through == row.seq
        assert reached == list(range(2, row.seq, 2)), 'a read exceeded its batch budget'
        assert {c.child_instance_id for c in page.children} == {f'{root.name}:{i}' for i in range(1, 6)}

        # A sync commit on the loop leaves the live history index behind its
        # file: the read itself catches the index up, with no later commit.
        monkeypatch.setattr(_projection, 'ADVANCE_PASSES', 8)
        store.append_child_run_started(f'{root.name}:6', None, None, 'offline', NOW)
        page = await _current(root, reads=1)
        assert page.watermark is not None and page.watermark.sequence == row.seq + 1
        assert f'{root.name}:6' in {c.child_instance_id for c in page.children}
        row = await store.append_child_run_started_async(f'{root.name}:7', None, None, 'offline', NOW)
        page = await _current(root, reads=1)
        assert page.watermark is not None and page.watermark.row_id == row.id
        assert {f'{root.name}:6', f'{root.name}:7'} <= {c.child_instance_id for c in page.children}
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize('corrupt', [False, True], ids=['missing', 'corrupt'])
async def test_restart_republishes_after_history_loss(tmp_path: Path, corrupt: bool) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    root = opened.store.session_dir
    try:
        await _current(root, reads=1)
        row = await opened.store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
        assert (await _current(root, reads=1)).projected_through == row.seq
    finally:
        await asyncio.to_thread(opened.store.close)

    history = root / 'history-index.sqlite3'
    if corrupt:
        history.write_bytes(b'not a sqlite database')
    else:
        history.unlink()
    stale = await _read(root)
    assert stale.status is BoardStatus.PARTIAL and not stale.children
    assert history.exists() is corrupt  # The reader never repairs a root's own index.

    reopened = await asyncio.to_thread(manager.open, root.name)
    try:
        page = await _current(root, reads=1)
        assert [child.child_instance_id for child in page.children] == [f'{root.name}:1']
        assert page.watermark is not None and page.watermark.row_id == row.id
    finally:
        await asyncio.to_thread(reopened.store.close)


async def test_live_lead_commits_reach_the_root_board_and_replay(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store = opened.store
    root = store.session_dir
    lead_id, grandchild = f'{root.name}:1', f'{root.name}:1:2'
    scope = CiScope(root.name, grandchild, 'owner/repo', 3, 'c' * 40)
    question = (('notification', {
        'origin': 'notification', 'kind': 'child_question', 'child_instance_id': grandchild,
        'question_id': 'q1', 'status': 'pending', 'question': 'private', 'description': 'question',
        'text': 'private'}),)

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
        await asyncio.to_thread(lead.append_many, question)
        home = root.parent.parent
        await asyncio.to_thread(lambda: publish_ci(
            home, reserve_ci(home, scope), observed_head='c' * 40,
            checks=(CiCheck('actions/build', 1, CiCheckState.PENDING),)))
        page = await _current(root)
        assert has_question(page), 'a live grandchild question is missing from a CURRENT root board'
    finally:
        if lead is not None:
            await asyncio.to_thread(lead.close)
        await asyncio.to_thread(store.close)

    _projection.board_path(root).unlink()
    reopened = await asyncio.to_thread(manager.open, root.name)
    try:
        page = await _current(root)
        assert has_question(page), 'restart replay lost the grandchild question'
    finally:
        await asyncio.to_thread(reopened.store.close)


async def test_read_recovers_finished_lead_history_without_opening_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = SessionManager(tmp_path)
    store, root, lead_id, child, lead_path = await _finished_lead(manager, tmp_path)
    try:
        await asyncio.to_thread(store.append_many, _completion(lead_id, lead_path))
        page = await _current(root)
        assert any(entry.child_instance_id == lead_id and entry.lifecycle is not None
                   and entry.lifecycle.state == 'completed' for entry in page.children)
    finally:
        await asyncio.to_thread(store.close)

    journal = lead_path / 'conversation.jsonl'
    lease = lead_path / 'runtime.lease'
    originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in (journal, lease)}
    history = lead_path / 'history-index.sqlite3'
    history.unlink()
    _projection.board_path(root).unlink()
    for lock_path in (lease, lead_path / '.lock'):
        with lock_path.open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert (await _read(root)).status is BoardStatus.PARTIAL
            assert not history.exists(), f'recovery raced a writer holding {lock_path.name}'
    page = await _current(root)
    assert {entry.child_instance_id for entry in page.children} == {lead_id, child}
    assert history.exists(), 'the read did not recover the finished lead index'
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in originals} == originals


@pytest.mark.parametrize('retain_lease', [False, True], ids=['last-owner', 'retained-owner'])
async def test_board_recovers_finished_lead_after_runtime_unlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retain_lease: bool,
) -> None:
    closing, unlock_now = threading.Event(), threading.Event()
    recoveries: list[bool | None] = []
    recover = _projection.catch_up_history

    def observe_recovery(path, fd):
        outcome = recover(path, fd)
        recoveries.append(outcome)
        return outcome

    # test-contract: seam observe recovery contention while the runtime still holds its lease.
    monkeypatch.setattr(_projection, 'catch_up_history', observe_recovery)
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    lead_id, child = f'{root.name}:1', f'{root.name}:1:2'
    lead_path = _lifecycle(root, lead_id)
    _lifecycle(root, child)
    lead = retained = close_task = None
    try:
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
        await asyncio.to_thread(store.append_many, _completion(lead_id, lead_path))

        lease = lead.execution_lease
        retained = lease.retain() if retain_lease else None
        close = type(lease).close

        # test-contract: seam force the read before the closing owner's actual
        # flock release, not just before store.close returns.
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
            page = await _read(root)
            assert None in recoveries and page.status is BoardStatus.PARTIAL and not history.exists()
        unlock_now.set()
        await await_or_fail(asyncio.shield(close_task), what='lead close')
        if retained is not None:
            # Closing the store did not unlock the retained runtime lease.
            with (lead_path / 'runtime.lease').open('r+b') as probe, pytest.raises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert (await _read(root)).status is BoardStatus.PARTIAL
            await asyncio.to_thread(retained.close)
        page = await _current(root)
        assert {entry.child_instance_id for entry in page.children} == {lead_id, child}
        assert (journal.read_bytes(), journal.stat().st_mtime_ns) == original
    finally:
        unlock_now.set()
        if close_task is not None:
            await await_or_fail(asyncio.shield(close_task), what='lead close')
        if retained is not None:
            await asyncio.to_thread(retained.close)
        if lead is not None:
            await asyncio.to_thread(lead.close)
        await asyncio.to_thread(store.close)


async def test_closed_lead_recovers_when_append_lock_releases_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    lead_id, child = f'{root.name}:1', f'{root.name}:1:2'
    lead_path = _lifecycle(root, lead_id)
    _lifecycle(root, child)
    lead = None
    try:
        await store.append_child_run_started_async(lead_id, None, None, 'offline', NOW)
        lead = await asyncio.to_thread(
            ConversationStore, root / 'agents', session_id='1', cwd=tmp_path,
            _storage_lease=store._storage_lease, _owner_surface='child',
        )
        await lead.append_child_run_started_async(child, lead_id, None, 'offline', NOW)
        history = lead_path / 'history-index.sqlite3'
        history.unlink()
        journal = lead_path / 'conversation.jsonl'
        lease = lead_path / 'runtime.lease'
        await asyncio.to_thread(store.append_many, _completion(lead_id, lead_path))

        # Hold only .lock across runtime unlock, as a remote_sync snapshot can.
        with (lead_path / '.lock').open('r+b') as append_lock:
            fcntl.flock(append_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await asyncio.to_thread(lead.close)
            lead = None
            with lease.open('r+b') as probe:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(probe, fcntl.LOCK_UN)
            originals = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in (journal, lease)}
            page = await _read(root)
            assert page.status is BoardStatus.PARTIAL and not history.exists()

        page = await _current(root)
        assert {entry.child_instance_id for entry in page.children} == {lead_id, child}
        assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in originals} == originals
    finally:
        if lead is not None:
            await asyncio.to_thread(lead.close)
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize('failure', ['missing-lock', 'missing-lease', 'corrupt-journal'])
async def test_permanent_unavailable_closed_lead_stays_partial_without_spinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    recoveries: list[bool | None] = []
    recover = _projection.catch_up_history

    def observe_recovery(path, fd):
        outcome = recover(path, fd)
        recoveries.append(outcome)
        return outcome

    # test-contract: seam count recovery attempts per read.
    monkeypatch.setattr(_projection, 'catch_up_history', observe_recovery)
    manager = SessionManager(tmp_path)
    store, root, lead_id, _, lead_path = await _finished_lead(manager, tmp_path)
    try:
        (lead_path / 'history-index.sqlite3').unlink()
        if failure == 'missing-lock':
            (lead_path / '.lock').unlink()
        elif failure == 'missing-lease':
            (lead_path / 'runtime.lease').unlink()
        else:
            (lead_path / 'conversation.jsonl').write_bytes(b'not json\n')
        await asyncio.to_thread(store.append_many, _completion(lead_id, lead_path))
        for reads in (1, 2):
            page = await _read(root)
            assert page.status is BoardStatus.PARTIAL
            assert recoveries == [False] * reads, 'a permanently broken lead spun inside one read'
    finally:
        await asyncio.to_thread(store.close)


async def test_concurrent_reads_serialize_and_never_read_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    entered, release = threading.Event(), threading.Event()
    advance = _projection.advance_board

    def parked_advance(path, fd, **budget):
        if not entered.is_set():
            entered.set()
            if not release.wait(hang_guard()):
                raise TimeoutError('parked board read was not released')
        return advance(path, fd, **budget)

    # test-contract: seam park the first read inside the board lock.
    monkeypatch.setattr('zeta.fleet_board._read.advance_board', parked_advance)
    try:
        row = await store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
        first = asyncio.create_task(_read(root))
        assert await asyncio.to_thread(entered.wait, hang_guard())
        # test-contract: latency a second read waits past the lock deadline.
        monkeypatch.setattr(_projection, 'LOCK_SECONDS', 0.05)
        busy = await _read(root)
        assert busy.status is BoardStatus.PARTIAL, 'a live root read as unavailable while another read held it'
        release.set()
        page = await await_or_fail(first, what='first board read')
        assert page.status is BoardStatus.CURRENT and page.projected_through == row.seq
    finally:
        release.set()
        await asyncio.to_thread(store.close)


async def test_reads_stay_out_of_the_session_and_never_hold_it_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release, discarding = threading.Event(), threading.Event(), threading.Event()
    apply = _projection._apply
    discard = fleet_board.discard_board

    def observe_discard(sessions_dir, session_id):
        discarding.set()
        return discard(sessions_dir, session_id)

    def gated_apply(path, fd):
        if not entered.is_set():
            entered.set()
            if not release.wait(hang_guard()):
                raise TimeoutError('parked board batch was not released')
        return apply(path, fd)

    manager = SessionManager(tmp_path)
    idle = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    idle_root = idle.store.session_dir
    try:
        await _current(idle_root, reads=1)
    finally:
        await asyncio.to_thread(idle.store.close)
    # The board is a home-level cache: nothing in the session tree, and deletion drops it.
    assert [path.name for path in idle_root.iterdir() if path.name.startswith('fleet-board')] == []
    assert _projection.board_path(idle_root).is_file()
    await asyncio.to_thread(manager.delete, idle_root.name)
    assert not _projection.board_path(idle_root).exists()

    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    root = opened.store.session_dir
    # test-contract: seam park one read batch inside its pinned directory until deletion starts.
    monkeypatch.setattr(_projection, '_apply', gated_apply)
    # test-contract: seam signal when deletion reaches the board discard.
    monkeypatch.setattr(fleet_board, 'discard_board', observe_discard)
    read = None
    try:
        await opened.store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
        read = asyncio.create_task(_read(root))
        assert await asyncio.to_thread(entered.wait, hang_guard())
    finally:
        await asyncio.to_thread(opened.store.close)
    try:
        # A read in progress must not make the session look in use; the
        # deletion's discard waits for it, so no board outlives the root.
        delete = asyncio.create_task(asyncio.to_thread(manager.delete, root.name))
        assert await asyncio.to_thread(discarding.wait, hang_guard()), 'deletion did not reach the board discard'
        assert not root.exists() and not read.done()
        release.set()
        await await_or_fail(delete, what='delete during a board read')
        await await_or_fail(read, what='parked board read')
        assert not root.exists()
        assert not _projection.board_path(root).exists(), 'a board read outlived its deleted root'
    finally:
        release.set()
        if read is not None:
            await await_or_fail(read, what='parked board read')


async def _live_lead(manager: SessionManager, tmp_path: Path) -> tuple[ConversationStore, ConversationStore, Path, str, str]:
    """A live root whose live lead started one grandchild; both hold their runtime lease."""
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    lead_id, child = f'{root.name}:1', f'{root.name}:1:2'
    _lifecycle(root, lead_id)
    _lifecycle(root, child)
    await store.append_child_run_started_async(lead_id, None, None, 'offline', NOW)
    lead = await asyncio.to_thread(
        ConversationStore, root / 'agents', session_id='1', cwd=tmp_path,
        _storage_lease=store._storage_lease, _owner_surface='child',
    )
    await lead.append_child_run_started_async(child, lead_id, None, 'offline', NOW)
    return store, lead, root, lead_id, child


def _lease_held(session: Path) -> bool:
    with (session / 'runtime.lease').open('r+b') as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(probe, fcntl.LOCK_UN)
        return False


def _turn(text: str) -> Message:
    return Message(MessageRole.ASSISTANT, [TextContent(text)])


async def test_live_lead_on_loop_append_reads_current_without_another_commit(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    store, lead, root, lead_id, child = await _live_lead(manager, tmp_path)
    try:
        assert {e.child_instance_id for e in (await _current(root)).children} == {lead_id, child}
        # A child loop writes each turn message synchronously on the event loop.
        lead.append_message(_turn('waiting for my worker'))
        assert _lease_held(lead.session_dir), 'the lead must still be live'
        journal = lead.session_dir / 'conversation.jsonl'
        committed = journal.read_bytes()
        page = await _current(root, reads=2)
        assert {e.child_instance_id for e in page.children} == {lead_id, child}, 'the live lead lost its grandchild'
        assert journal.read_bytes() == committed, 'a board read wrote the lead transcript'
    finally:
        await asyncio.to_thread(lead.close)
        await asyncio.to_thread(store.close)


async def test_live_root_on_loop_append_reads_current(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    try:
        _lifecycle(root, f'{root.name}:1')
        await store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
        await _current(root, reads=1)
        store.append_message(_turn('root turn'))
        assert _lease_held(root)
        page = await _current(root, reads=2)
        assert [e.child_instance_id for e in page.children] == [f'{root.name}:1']
        assert page.watermark is not None and page.watermark.sequence == store._history_index_facts()['last_seq']
    finally:
        await asyncio.to_thread(store.close)


async def test_closed_root_with_lagging_index_is_repaired_by_a_read(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    try:
        _lifecycle(root, f'{root.name}:1')
        await store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
        history = root / 'history-index.sqlite3'
        indexed = history.read_bytes()
        store.append_message(_turn('last root turn'))
        rows = store._history_index_facts()['last_seq']
    finally:
        await asyncio.to_thread(store.close)
    # The runtime died before any off-loop commit caught its index up.
    history.write_bytes(indexed)
    assert not _lease_held(root)
    page = await _current(root, reads=2)
    assert [e.child_instance_id for e in page.children] == [f'{root.name}:1']
    assert page.watermark is not None and page.watermark.sequence == rows


async def test_owner_appends_after_an_external_catch_up(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path)
    store, lead, root, lead_id, child = await _live_lead(manager, tmp_path)
    second = f'{root.name}:1:3'
    history = lead.session_dir / 'history-index.sqlite3'

    def stored() -> tuple[dict[str, object], tuple[int, int]]:
        with closing(sqlite3.connect(f'file:{history}?mode=ro', uri=True)) as db:
            facts, projection = history_status.stored_facts(db), history_status.load(db)
        assert facts is not None and projection is not None
        return facts, projection[:2]

    try:
        await _current(root)
        # On-loop rows the owner never indexes itself, including a counted checkpoint.
        lead.append_message(_turn('before the read'))
        lead.append_checkpoint('external')
        await _current(root, reads=2)  # The read catches the live lead's index up.
        assert stored()[1] == (0, 1) and not lead._history_index.available

        # The owner appends again on the loop, then its next read catches up
        # only the suffix after the boundary another writer indexed.
        lead.append_message(_turn('after the read'))
        assert await asyncio.to_thread(history_index_ready, lead)
        projection = lead.slash_status_projection()
        assert projection is not None and projection[:2] == (0, 1), \
            'the owner folded its stale status projection over rows another writer indexed'

        # An off-loop commit, then the owner's own history read and the board.
        _lifecycle(root, second)
        await lead.append_child_run_started_async(second, lead_id, None, 'offline', NOW)
        latest = await asyncio.to_thread(lead.tui_history_index_page, {'backward': True, 'before': None})
        assert latest is not None and latest.groups[-1][-1].type == 'child_run_started'
        assert lead._history_index.available, 'the owner did not accept the externally advanced index'
        facts, counts = stored()
        assert {key: facts[key] for key in history_status.facts(lead._history_index_facts())} \
            == history_status.facts(lead._history_index_facts())
        assert counts == lead.slash_status_projection()[:2] == (0, 1)
        page = await _current(root, reads=2)
        assert {e.child_instance_id for e in page.children} == {lead_id, child, second}
    finally:
        await asyncio.to_thread(lead.close)
        await asyncio.to_thread(store.close)


async def test_board_read_after_discard_timeout_never_recreates_the_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    advance = _projection.advance_board

    def parked_advance(path, fd, **budget):
        if not entered.is_set():
            entered.set()
            if not release.wait(hang_guard()):
                raise TimeoutError('parked board read was not released')
        return advance(path, fd, **budget)

    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    root = opened.store.session_dir
    read = None
    try:
        await opened.store.append_child_run_started_async(f'{root.name}:1', None, None, 'offline', NOW)
    finally:
        await asyncio.to_thread(opened.store.close)
    # test-contract: seam park the read inside the board lock before its first write pass.
    monkeypatch.setattr('zeta.fleet_board._read.advance_board', parked_advance)
    # test-contract: latency the deletion's discard gives up on the busy board lock.
    monkeypatch.setattr(_projection, 'LOCK_SECONDS', 0.05)
    try:
        read = asyncio.create_task(_read(root))
        assert await asyncio.to_thread(entered.wait, hang_guard())
        await asyncio.to_thread(manager.delete, root.name)
        assert not root.exists() and not _projection.board_path(root).exists()
        release.set()
        page = await await_or_fail(read, what='parked board read')
        assert page.status is not BoardStatus.CURRENT
        assert not _projection.board_path(root).exists(), 'a read recreated a discarded root board'
    finally:
        release.set()
        if read is not None:
            await await_or_fail(read, what='parked board read')
async def test_live_catch_up_parses_the_transcript_before_taking_the_append_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The owner's on-loop appends block on .lock, so a reader must not hold it
    # for a whole-transcript parse: only the suffix is read under the lock.
    manager = SessionManager(tmp_path)
    opened = await asyncio.to_thread(manager.create, provider='codex', model='offline', cwd=tmp_path)
    store, root = opened.store, opened.store.session_dir
    full_loads: list[bool] = []
    original = ConversationStore._load_full
    reader = threading.get_ident()

    def append_lock_held() -> bool:
        with (root / '.lock').open('r+b') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(probe, fcntl.LOCK_UN)
            return False

    def spy(self: ConversationStore, *args: object, **kwargs: object) -> None:
        if threading.get_ident() == reader:
            full_loads.append(append_lock_held())
        return original(self, *args, **kwargs)

    try:
        def prefix() -> None:
            for turn in range(64):
                store.append_message(_turn(f'prefix {turn}'))
        await asyncio.to_thread(prefix)
        store.append_message(_turn('on-loop suffix'))  # Leaves the index behind.
        assert _lease_held(root)

        def catch_up() -> bool | None:
            nonlocal reader
            reader = threading.get_ident()
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                return catch_up_history(root, fd)
            finally:
                os.close(fd)

        # test-contract: complexity only the suffix load may run while .lock is held
        monkeypatch.setattr(ConversationStore, '_load_full', spy)
        assert await asyncio.to_thread(catch_up) is True
        assert full_loads == [False], f'full transcript parses under the append lock: {full_loads}'
    finally:
        await asyncio.to_thread(store.close)
