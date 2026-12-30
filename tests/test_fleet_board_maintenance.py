"""The shared root lifecycle maintains the board without a board reader."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.core.session import SessionManager
from zeta.fleet_board import (
    BoardPage,
    BoardStatus,
    _maintenance,
    _projection,
    read_board,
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
