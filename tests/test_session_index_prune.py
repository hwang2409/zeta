"""Idle history-index prune: what it removes, what it keeps, and how it yields."""

from __future__ import annotations

import asyncio
import fcntl
import os
import threading
import time
import uuid
from pathlib import Path

import pytest

import zeta.session_retention.index_prune as prune_module
from tests.support.owned import hang_guard
from tests.support.storage_homes import initialize_storage_home
from tests.test_store import _index_answers, _index_tables, message
from zeta.core.session_execution import retention_access
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.session_retention import Yielded, read_retention_history
from zeta.session_retention.activation import RetentionActivationOwner
from zeta.session_retention.handshake import (
    ensure_handshake_files,
    planner_active,
    planner_request_pending,
)
from zeta.session_retention.index_prune import prune_idle_indexes

_DAY_NS = 86_400 * 1_000_000_000
_INDEX = "history-index.sqlite3"


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    initialize_storage_home(home)
    (home / "storage-format.json").write_text('{"writer_epoch":11}\n')
    ensure_handshake_files(home)
    return home


def _write(root: Path, session_id: str) -> Path:
    store = ConversationStore(root, session_id=session_id)
    try:
        store.append_message(message(MessageRole.USER, "needle"))
        call = ToolCall("call-1", "read", {"path": "needle.txt"})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult("call-1", "body"))
        )
        assert store._history_index.available
    finally:
        store.close()
    directory = root / session_id
    assert (directory / _INDEX).is_file()
    return directory


def _root(home: Path) -> Path:
    return _write(home / "sessions", uuid.uuid4().hex)


def _age(directory: Path, days: float, *names: str) -> None:
    """Move the mtime of ``names`` (default: every file in this store dir) ``days`` back."""
    old = time.time_ns() - int(days * _DAY_NS)
    for name in names or [p.name for p in directory.iterdir() if p.is_file()]:
        os.utime(directory / name, ns=(old, old), follow_symlinks=False)


def _comparable_tables(store: ConversationStore) -> dict[str, object]:
    # meta holds the log's stat facts, which the aging utime changes by design
    return {name: rows for name, rows in _index_tables(store).items() if name != "meta"}


def _sweep(home: Path, **kwargs) -> prune_module.PruneResult:
    kwargs.setdefault("yield_check", lambda: None)
    return prune_idle_indexes(home, now_ns=time.time_ns(), **kwargs)


def test_idle_closed_session_loses_its_index_and_rebuilds_the_same(tmp_path: Path) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    sessions = home / "sessions"
    store = ConversationStore(sessions, session_id=directory.name, _must_exist=True)
    try:
        expected = (_comparable_tables(store), _index_answers(store))
    finally:
        store.close()
    (directory / f"{_INDEX}.rebuild").write_bytes(b"leftover")
    _age(directory, 30)
    size = sum((directory / name).stat().st_size for name in (_INDEX, f"{_INDEX}.rebuild"))

    result = _sweep(home)

    assert (result.removed, result.bytes, result.in_use, result.errors) == (1, size, 0, 0)
    assert result.yielded is None
    assert not (directory / _INDEX).exists() and not (directory / f"{_INDEX}.rebuild").exists()
    assert (directory / "conversation.jsonl").is_file()
    reopened = ConversationStore(sessions, session_id=directory.name, _must_exist=True)
    try:
        assert reopened._history_index.available
        assert (_comparable_tables(reopened), _index_answers(reopened)) == expected
    finally:
        reopened.close()


def test_refilled_index_of_an_old_session_survives(tmp_path: Path) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    _age(directory, 30)
    # the index was just rebuilt or refilled: the log is old, the index is fresh
    os.utime(directory / _INDEX)

    assert _sweep(home).removed == 0
    assert (directory / _INDEX).is_file()


@pytest.mark.parametrize("days", [6.0, 1.0])
def test_recent_log_keeps_its_index(tmp_path: Path, days: float) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    _age(directory, 30, _INDEX)
    _age(directory, days, "conversation.jsonl")

    assert _sweep(home).removed == 0
    assert (directory / _INDEX).is_file()


@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "observer"])
def test_open_store_keeps_its_index_and_counts_in_use(tmp_path: Path, read_only: bool) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    store = ConversationStore(
        home / "sessions", session_id=directory.name, _must_exist=True, _read_only=read_only
    )
    try:
        _age(directory, 30)
        size = (directory / _INDEX).stat().st_size
        result = _sweep(home)
        assert (result.removed, result.in_use, result.in_use_bytes) == (0, 1, size)
        assert (directory / _INDEX).is_file()
    finally:
        store.close()


@pytest.mark.platform
def test_open_during_held_window_succeeds_and_sweep_yields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    _age(directory, 30)
    entered, release = threading.Event(), threading.Event()
    real_lease_file = prune_module._lease_file

    def parked_lease_file(stack, fd, name):
        # the sweep holds the dir EX here; park it until the opener waits
        if name == ".lock" and not entered.is_set():
            entered.set()
            assert release.wait(hang_guard())
        return real_lease_file(stack, fd, name)

    # test-contract: seam park the sweep between its dir lock and its unlink
    monkeypatch.setattr(prune_module, "_lease_file", parked_lease_file)
    requested = threading.Event()
    real_existing_lock = retention_access._existing_lock

    def observed_existing_lock(lock_home: Path, domain: str) -> int | None:
        fd = real_existing_lock(lock_home, domain)
        if domain == "user-open-request" and fd is not None:
            # the opener's next step, taken here so the test sees it: a second
            # shared flock on the same fd is a no-op for the opener.
            fcntl.flock(fd, fcntl.LOCK_SH)
            requested.set()
        return fd

    # test-contract: seam observe the opener asking the active sweep to yield
    monkeypatch.setattr(retention_access, "_existing_lock", observed_existing_lock)
    outcome: list[object] = []

    def sweep() -> None:
        try:
            with planner_active(home):
                outcome.append(
                    _sweep(home, yield_check=lambda: "user" if planner_request_pending(home) else None)
                )
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            outcome.append(exc)

    opened: list[object] = []

    def open_store() -> None:
        try:
            store = ConversationStore(home / "sessions", session_id=directory.name, _must_exist=True)
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            opened.append(exc)
        else:
            opened.append(store)

    sweeper = threading.Thread(target=sweep)
    opener = threading.Thread(target=open_store)
    sweeper.start()
    try:
        assert entered.wait(hang_guard())
        opener.start()
        assert requested.wait(hang_guard()), "the opener never asked the sweep to yield"
        assert planner_request_pending(home)
    finally:
        release.set()
        sweeper.join(hang_guard())
        if opener.ident is not None:
            opener.join(hang_guard())
    try:
        assert len(outcome) == 1 and isinstance(outcome[0], prune_module.PruneResult), outcome
        assert outcome[0].yielded == "user"
        assert outcome[0].cursor == (directory.name,)
        assert len(opened) == 1 and isinstance(opened[0], ConversationStore), opened
        assert opened[0]._history_index.available
    finally:
        for store in opened:
            if isinstance(store, ConversationStore):
                store.close()


def test_idle_child_of_live_root_is_pruned_and_root_kept(tmp_path: Path) -> None:
    home = _home(tmp_path)
    root = _root(home)
    child = _write(root / "agents", "1")
    grandchild = _write(child / "agents", "2")
    live = ConversationStore(home / "sessions", session_id=root.name, _must_exist=True)
    try:
        _age(child, 30)
        _age(grandchild, 30)
        _age(root, 30)
        result = _sweep(home)
    finally:
        live.close()
    assert (result.removed, result.in_use) == (2, 1)
    assert (root / _INDEX).is_file()
    assert not (child / _INDEX).exists() and not (grandchild / _INDEX).exists()


def test_held_retention_flight_is_skipped_without_error(tmp_path: Path) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    _age(directory, 30)
    # retention's flight holds the store's dir EX on its own descriptor
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = _sweep(home)
    finally:
        os.close(fd)
    assert (result.removed, result.in_use, result.errors) == (0, 1, 0)
    assert (directory / _INDEX).is_file()


def test_yield_resumes_at_cursor_and_skip_only_scan_polls(tmp_path: Path) -> None:
    home = _home(tmp_path)
    first, second = sorted((_root(home) for _ in range(2)), key=lambda path: path.name)
    _age(first, 30)
    _age(second, 30)
    asked = iter(["user"])
    result = _sweep(home, yield_check=lambda: next(asked, None))
    assert (result.removed, result.yielded, result.cursor) == (1, "user", (first.name,))
    assert not (first / _INDEX).exists() and (second / _INDEX).is_file()

    resumed = _sweep(home, cursor=result.cursor)
    assert (resumed.removed, resumed.yielded) == (1, None)
    assert not (second / _INDEX).exists()

    # no dir is idle: the scan still polls once per 64 dirs
    sessions = home / "sessions"
    for index in range(130):
        (sessions / f"{index:032x}").mkdir()
    polls: list[int] = []
    scan = _sweep(home, yield_check=lambda: polls.append(1))
    assert scan.removed == 0 and len(polls) == 132 // 64


def test_sweep_creates_no_lock_or_index_file(tmp_path: Path) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    for name in (".lock", "runtime.lease"):
        (directory / name).unlink(missing_ok=True)
    (directory / _INDEX).unlink()
    (directory / f"{_INDEX}-wal").write_bytes(b"x")
    bare = home / "sessions" / uuid.uuid4().hex
    bare.mkdir()
    (bare / "conversation.jsonl").write_bytes(b"{}\n")
    _age(directory, 30)
    _age(bare, 30)
    before = {path.name for path in directory.iterdir()}

    result = _sweep(home)

    assert result.removed == 1
    assert {path.name for path in directory.iterdir()} == before - {f"{_INDEX}-wal"}
    assert [path.name for path in bare.iterdir()] == ["conversation.jsonl"]


def test_dir_without_log_is_skipped(tmp_path: Path) -> None:
    home = _home(tmp_path)
    directory = home / "sessions" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    (directory / _INDEX).write_bytes(b"index")
    _age(directory, 30)
    assert _sweep(home).removed == 0
    assert (directory / _INDEX).is_file()


def test_side_files_of_an_idle_dir_are_removed(tmp_path: Path) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    side = [f"{_INDEX}{suffix}" for suffix in ("-wal", "-shm", "-journal", ".rebuild", ".rebuild-journal")]
    for name in side:
        (directory / name).write_bytes(b"side")
    _age(directory, 30)
    assert _sweep(home).removed == 1
    assert not any((directory / name).exists() for name in (_INDEX, *side))


def test_bad_dirs_are_skipped_counted_and_sweep_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _home(tmp_path)
    vanished, symlinked, healthy = sorted((_root(home) for _ in range(3)), key=lambda p: p.name)
    (symlinked / ".lock").unlink(missing_ok=True)
    (symlinked / ".lock").symlink_to(symlinked / "conversation.jsonl")
    sessions = home / "sessions"
    (sessions / "stray-file").write_text("x")
    (sessions / ".staging").mkdir()
    for directory in (vanished, symlinked, healthy):
        _age(directory, 30)
    real_flock_nb = prune_module._flock_nb

    def vanish_then_lock(fd):
        # the session is deleted between the scan and the lock
        if os.fstat(fd).st_ino == vanished.stat().st_ino and (vanished / "conversation.jsonl").exists():
            for path in vanished.iterdir():
                path.unlink()
        return real_flock_nb(fd)

    # test-contract: seam a retention or user delete lands between scan and lock
    monkeypatch.setattr(prune_module, "_flock_nb", vanish_then_lock)
    result = _sweep(home)
    assert (result.removed, result.errors, result.yielded) == (1, 2, None)
    assert (symlinked / _INDEX).is_file()
    assert not (healthy / _INDEX).exists()


def test_owner_episode_survives_bad_dirs_and_publishes_nothing(tmp_path: Path) -> None:
    home = _home(tmp_path)
    symlinked, healthy = sorted((_root(home) for _ in range(2)), key=lambda p: p.name)
    (symlinked / ".lock").unlink(missing_ok=True)
    (symlinked / ".lock").symlink_to(symlinked / "conversation.jsonl")
    _age(symlinked, 30)
    _age(healthy, 30)
    built: list[object] = []
    owner = RetentionActivationOwner(lambda: built.append(1), lambda: 0, home=home)
    try:
        projections, failure = owner._run_episode()
    finally:
        asyncio.run(owner.stop())
    assert (projections, failure, built) == ([], None, [])
    assert not (healthy / _INDEX).exists()
    assert read_retention_history(home) == ()


def test_days_zero_prunes_without_a_planner_and_activation_off_does_nothing(
    tmp_path: Path,
) -> None:
    home = _home(tmp_path)
    directory = _root(home)
    _age(directory, 30)
    off = RetentionActivationOwner(lambda: pytest.fail("planner built"), lambda: 0, home=home, activation_enabled=False)
    try:
        assert off._run_episode() == ([], None)
    finally:
        asyncio.run(off.stop())
    assert (directory / _INDEX).is_file()

    on = RetentionActivationOwner(lambda: pytest.fail("planner built"), lambda: 0, home=home)
    try:
        assert on._run_episode() == ([], None)
    finally:
        asyncio.run(on.stop())
    assert not (directory / _INDEX).exists()


def test_owner_prune_yield_keeps_cursor_and_skips_retention_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _home(tmp_path)
    first, second = sorted((_root(home) for _ in range(2)), key=lambda p: p.name)
    _age(first, 30)
    _age(second, 30)
    passes: list[int] = []

    class Planner:
        enabled = True

        def close(self) -> None:
            pass

    def run_pass(planner, days, yield_check=None):
        passes.append(days)
        return Yielded("stop")

    owner = RetentionActivationOwner(Planner, lambda: 30, home=home, run_pass=run_pass)
    asked = iter(["user"])
    # test-contract: seam a user open arrives right after the first pruned dir
    monkeypatch.setattr(owner, "_yield_reason", lambda: next(asked, None))
    try:
        assert owner._run_episode() == ([], Yielded("user"))
        assert passes == [] and owner._prune_cursor == (first.name,)
        assert (second / _INDEX).is_file()
        assert owner._run_episode() == ([], Yielded("stop"))
        assert passes == [30] and owner._prune_cursor is None
        assert not (second / _INDEX).exists()
    finally:
        asyncio.run(owner.stop())

