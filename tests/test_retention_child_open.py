"""Child-store openers take retention's yield path like root openers."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import threading
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from tests.support.storage_homes import initialize_storage_home
from zeta.core.session_files import SessionInUseError, session_directory
from zeta.core.store import ConversationStore
from zeta.session_retention.handshake import (
    ensure_handshake_files,
    planner_active,
    planner_request_pending,
)
from zeta.storage_format import open_writer


class _SweepHolder:
    """A retention pass holding one store dir, as the index sweep does.

    It takes ``planner_active``, then the dir ``EX`` (and with ``full`` the
    existing ``.lock`` and ``runtime.lease`` ``EX``), and releases them as
    soon as a user open is pending. flock binds to the open file
    description, so these fresh fds conflict with the store's own fds as
    with a planner in another process.
    """

    def __init__(
        self, home: Path, directory: Path, *, full: bool = False, yields: bool = True
    ) -> None:
        self._home = home
        self._directory = directory
        self._full = full
        self._yields = yields
        self.held = threading.Event()
        self.saw_request = False
        self.error: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        assert self.held.wait(hang_guard()), "sweep holder never took its locks"
        assert self.error is None, self.error

    def _run(self) -> None:
        fds: list[int] = []
        try:
            with planner_active(self._home):
                fds.append(os.open(self._directory, os.O_RDONLY | os.O_DIRECTORY))
                fcntl.flock(fds[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
                if self._full:
                    for name in (".lock", "runtime.lease"):
                        # existing files only: the sweep never creates lock files
                        fds.append(os.open(self._directory / name, os.O_RDONLY))
                        fcntl.flock(fds[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.held.set()
                while not (self._yields and planner_request_pending(self._home)):
                    # test-contract: latency a pass polls its yield check; the opener waits <= 2 s for it
                    if self._stop.wait(0.001):
                        return
                self.saw_request = True
                while fds:
                    os.close(fds.pop())
        except BaseException as error:  # noqa: BLE001 - reported by release()
            self.error = error
            self.held.set()
        finally:
            while fds:
                os.close(fds.pop())

    def release(self) -> None:
        self._stop.set()
        self._thread.join(hang_guard())
        assert not self._thread.is_alive(), "sweep holder did not stop"
        assert self.error is None, self.error


def _home_with_child(tmp_path: Path):
    """A real home with a closed root, a live root, and its closed child store."""
    home = tmp_path / "home"
    initialize_storage_home(home)
    ensure_handshake_files(home)
    lease = open_writer(home)
    ConversationStore(home / "sessions", session_id="idle", _storage_lease=lease).close()
    root = ConversationStore(home / "sessions", session_id="root", _storage_lease=lease)
    try:
        agents = root.session_dir / "agents"
        agents.mkdir()
        child = ConversationStore(agents, session_id="1", _storage_lease=lease)
        child.close()
    except BaseException:
        root.close()
        lease.close()
        raise
    return home, lease, root, agents


def _open_child(agents: Path, lease, *, read_only: bool, session_id: str = "1") -> str:
    try:
        store = ConversationStore(
            agents, session_id=session_id, _storage_lease=lease,
            _read_only=read_only, _must_exist=True,
        )
    except SessionInUseError as exc:
        return f"refused: {exc}"
    store.close()
    return "opened"


@pytest.mark.platform
def test_child_open_waits_for_retention_yield(tmp_path: Path) -> None:
    home, lease, root, agents = _home_with_child(tmp_path)
    holder = None
    try:
        holder = _SweepHolder(home, agents / "1")
        assert _open_child(agents, lease, read_only=True) == "opened"
        holder.release()
        assert holder.saw_request, "the child open never asked retention to yield"
    finally:
        if holder is not None:
            holder.release()
        root.close()
        lease.close()


@pytest.mark.platform
def test_writable_child_open_waits_out_the_full_sweep_lock_set(tmp_path: Path) -> None:
    home, lease, root, agents = _home_with_child(tmp_path)
    holder = None
    try:
        holder = _SweepHolder(home, agents / "1", full=True)
        assert _open_child(agents, lease, read_only=False) == "opened"
        holder.release()
        assert holder.saw_request, "the child open never asked retention to yield"
    finally:
        if holder is not None:
            holder.release()
        root.close()
        lease.close()


@pytest.mark.platform
def test_grandchild_open_waits_for_retention_yield(tmp_path: Path) -> None:
    home, lease, root, agents = _home_with_child(tmp_path)
    holder = None
    try:
        grandchildren = agents / "1" / "agents"
        grandchildren.mkdir()
        ConversationStore(grandchildren, session_id="g", _storage_lease=lease).close()
        holder = _SweepHolder(home, grandchildren / "g")
        assert _open_child(grandchildren, lease, read_only=True, session_id="g") == "opened"
        holder.release()
        assert holder.saw_request, "the grandchild open never asked retention to yield"
    finally:
        if holder is not None:
            holder.release()
        root.close()
        lease.close()


@pytest.mark.platform
def test_child_open_when_retention_never_yields_is_session_in_use(tmp_path: Path) -> None:
    home, lease, root, agents = _home_with_child(tmp_path)
    holder = None
    try:
        holder = _SweepHolder(home, agents / "1", yields=False)
        outcome = "opened"
        try:
            # waits out the 2 s product deadline, then refuses
            with session_directory(agents, "1", lifetime=True):
                pass
        except SessionInUseError:
            outcome = "refused"
        except RuntimeError as exc:
            outcome = f"runtime error: {exc}"
        assert outcome == "refused", outcome
    finally:
        if holder is not None:
            holder.release()
        root.close()
        lease.close()


@pytest.mark.platform
def test_child_open_with_retention_activation_off_refuses_at_once(tmp_path: Path) -> None:
    home, lease, root, agents = _home_with_child(tmp_path)
    holder = None
    try:
        holder = _SweepHolder(home, agents / "1")
        # below the activation epoch the yield path is off: the old refusal stays
        (home / "storage-format.json").write_text(json.dumps({"writer_epoch": 10}))
        assert _open_child(agents, lease, read_only=True).startswith("refused")
        holder.release()
        assert not holder.saw_request
    finally:
        if holder is not None:
            holder.release()
        root.close()
        lease.close()


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.retention_on_loop_allowed
@pytest.mark.parametrize("target", ["root", "child"])
async def test_on_loop_open_during_retention_keeps_typed_refusal(
    tmp_path: Path, target: str
) -> None:
    home, lease, root, agents = await asyncio.to_thread(_home_with_child, tmp_path)
    parent, name = (home / "sessions", "idle") if target == "root" else (agents, "1")
    holder = None
    try:
        holder = await asyncio.to_thread(_SweepHolder, home, parent / name)
        outcome = "opened"
        try:
            with session_directory(parent, name, lifetime=True):
                pass
        except SessionInUseError:
            outcome = "refused"
        except RuntimeError as exc:
            outcome = f"runtime error: {exc}"
        assert outcome == "refused", outcome
        await asyncio.to_thread(holder.release)
        assert not holder.saw_request
    finally:
        if holder is not None:
            await asyncio.to_thread(holder.release)
        await asyncio.to_thread(root.close)
        lease.close()
