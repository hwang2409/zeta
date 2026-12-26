from __future__ import annotations

import asyncio
import fcntl
import os
import threading
from pathlib import Path

import pytest

import zeta.session_retention.transaction as transaction_module
from tests.support.owned import hang_guard
from tests.support.retention_owner import _age_tree, _create_closed, _run_sweep
from tests.support.storage_homes import initialize_storage_home
from zeta.core.session import SessionManager
from zeta.locking import RETENTION_HOME_ID, domain_lock_name
from zeta.session_retention import (
    RetentionPlanner,
    read_retention_history,
    retention_authority,
)
from zeta.session_retention.activation import make_retention_owner
from zeta.session_retention.handshake import planner_request_pending
from zeta.storage_format import open_writer


def _exclusive_free(path: str) -> bool:
    # flock binds to the open file description, so this fresh fd conflicts with the
    # planner's planner-active lock in this process exactly as another process would
    fd = os.open(path, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


async def _armed_home(tmp_path: Path) -> tuple[Path, SessionManager, str, object]:
    home = tmp_path / "home"
    initialize_storage_home(home)
    (home / "storage-format.json").write_text('{"writer_epoch":11}\n')
    manager = SessionManager(home)
    session_id = await asyncio.to_thread(_create_closed, manager, [], name="old")
    _age_tree(home / "sessions" / session_id, days=100)
    lease = await asyncio.to_thread(open_writer, home)

    def seed() -> None:
        with RetentionPlanner(home, lease) as planner:
            result, _reasons = _run_sweep(planner)
        assert result.complete
        assert retention_authority(home, lease, days=lambda: 30).applied

    await asyncio.to_thread(seed)
    return home, manager, session_id, lease


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", ["user", "stop"])
async def test_real_transaction_checkpoint_yield_has_no_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request_kind: str
) -> None:
    home, manager, session_id, lease = await _armed_home(tmp_path)
    checkpoint = threading.Event()
    second_checkpoint = threading.Event()
    second_continue = threading.Event()
    request_seen = threading.Event()
    stop_seen = threading.Event()
    charge_calls = 0
    original_charge = transaction_module._Budget.charge

    def charge(budget, size=0):
        nonlocal charge_calls
        charge_calls += 1
        if charge_calls == 1:
            checkpoint.set()
            if request_kind == "user":
                assert request_seen.wait(hang_guard())
            else:
                assert stop_seen.wait(hang_guard())
            raise transaction_module.TransactionYield
        elif charge_calls == 2:
            second_checkpoint.set()
            assert second_continue.wait(hang_guard()), "second transaction charge did not receive stop"
        return original_charge(budget, size)

    monkeypatch.setattr(transaction_module._Budget, "charge", charge)
    probes: list[bool] = []
    original_close = RetentionPlanner.close
    active_path = home / ".domain-locks" / domain_lock_name(RETENTION_HOME_ID, "planner-active")

    def close(planner):
        probe_index = len(probes)
        if charge_calls == 1 and probe_index < 2:
            probes.append(False)
        free = _exclusive_free(str(active_path))
        if probes and probe_index < len(probes):
            probes[probe_index] = not free
        return original_close(planner)

    monkeypatch.setattr(RetentionPlanner, "close", close)
    baseline_rows = read_retention_history(home)
    owner = make_retention_owner(home, lease, lambda: 30)
    episodes: list[object] = []
    original_episode = owner._run_episode

    def record_episode():
        result = original_episode()
        episodes.append(result)
        return result

    owner._run_episode = record_episode
    published: list[object] = []
    owner.set_publish(lambda projection: published.append(projection))
    owner.start()
    opened = None
    request_fd = None
    try:
        await asyncio.wait_for(asyncio.to_thread(checkpoint.wait, hang_guard()), hang_guard())
        if request_kind == "user":
            request_fd = os.open(
                home / ".domain-locks" / domain_lock_name(RETENTION_HOME_ID, "user-open-request"),
                os.O_RDWR,
            )
            # bounded: a timeout leaves the fd open only until finally closes it,
            # which drops the lock if the thread got it late
            await asyncio.wait_for(
                asyncio.to_thread(fcntl.flock, request_fd, fcntl.LOCK_SH), hang_guard()
            )
            assert await asyncio.to_thread(planner_request_pending, home)
            request_seen.set()
            open_task = asyncio.create_task(asyncio.to_thread(manager.open, session_id))
            opened = await asyncio.wait_for(open_task, hang_guard())
            opened.store.close()
            fcntl.flock(request_fd, fcntl.LOCK_UN)
            owner.wake()
            assert await asyncio.wait_for(
                asyncio.to_thread(second_checkpoint.wait, hang_guard()), hang_guard()
            ), (
                "second transaction charge did not reach its checkpoint"
            )
            owner._stop.set()
            second_continue.set()
            await owner.stop()
        else:
            stop_task = asyncio.create_task(owner.stop())
            stop_seen.set()
            await asyncio.wait_for(stop_task, hang_guard())

        assert episodes
        assert probes
        assert all(probes)
        rows = read_retention_history(home)
        new_rows = rows[len(baseline_rows) :]
        assert all(
            row.get("mode") not in {"yielded", "none"} for row in new_rows
        ), [(row.get("mode"), row.get("errors")) for row in new_rows]
        assert all(not row.get("errors") for row in new_rows), [
            (row.get("mode"), row.get("errors")) for row in new_rows
        ]
        assert all(
            (item.get("mode") if isinstance(item, dict) else getattr(item, "mode", None))
            not in {"yielded", "none"}
            for item in published
        )
        if request_kind == "stop":
            assert len(rows) == 1
            assert not published
    finally:
        if request_fd is not None:
            os.close(request_fd)
        if opened is not None:
            opened.store.close()
        await owner.stop()
        await asyncio.to_thread(lease.close)
