"""Keep a lock record for interrupted tool calls; never signal recovered processes.

The tool inherits the lock fd. Recovery uses the lock and open file holders
only to decide whether to block resume, not as proof of signal identity.
Records live under ``$ZETA_HOME/run/tool-processes``, outside the session tree.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from ...core.process_env import subprocess_env
from ...core.session import env_home
from ...core.session_files import SessionError

if TYPE_CHECKING:
    from ...core.store import ConversationStore

# Above the shell's own redirections (the bash tool binds fd 3).
_MIN_RECORD_FD = 10


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def _session_records(session_dir: Path) -> Path:
    return env_home() / "run" / "tool-processes" / _digest(str(session_dir))


def _record_path(session_dir: Path, call_id: str) -> Path:
    return _session_records(session_dir) / f"{_digest(call_id)}.lock"


def _write(fd: int, value: dict[str, object]) -> None:
    data = json.dumps(value).encode()
    os.ftruncate(fd, 0)
    os.pwrite(fd, data, 0)


class ToolProcessRecord:
    """The parent's handle on one record; pass ``fd`` to the spawned command."""

    def __init__(self, path: Path, fd: int, call_id: str) -> None:
        self.path = path
        self.fd = fd
        self._call_id = call_id

    def set_pgid(self, pgid: int) -> None:
        try:
            _write(self.fd, {"call_id": self._call_id, "pgid": pgid, "stopping": False})
        except OSError:
            # The call still runs; a record without a group makes recovery block instead of guessing.
            pass

    def close_parent_fd(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def remove(self) -> None:
        """Remove the record once the command was reaped or never spawned."""
        self.close_parent_fd()
        self.path.unlink(missing_ok=True)
        try:
            self.path.parent.rmdir()
        except OSError:
            pass


def open_record(session_dir: Path, call_id: str) -> ToolProcessRecord:
    path = _record_path(session_dir, call_id)
    for attempt in range(3):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            opened = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
            break
        except FileNotFoundError:
            # Another call's unlink removed the empty directory between mkdir and open.
            if attempt == 2:
                raise
    try:
        fd = fcntl.fcntl(opened, fcntl.F_DUPFD_CLOEXEC, _MIN_RECORD_FD)
    finally:
        os.close(opened)
    try:
        # Never wait: a busy lock means a live process from an earlier use of this call id.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _write(fd, {"call_id": call_id, "pgid": None, "stopping": False})
    except BaseException:
        os.close(fd)
        raise
    return ToolProcessRecord(path, fd, call_id)


def _proc_holders(fd: int) -> set[int]:
    target = os.fstat(fd)
    found = set()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            names = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for name in names:
            try:
                info = os.stat(f"/proc/{pid}/fd/{name}")
            except OSError:
                continue
            if (info.st_dev, info.st_ino) == (target.st_dev, target.st_ino):
                found.add(int(pid))
                break
    return found


def _lsof_holders(path: Path) -> set[int]:
    # A service PATH often lacks /usr/sbin, where macOS keeps lsof.
    lsof = shutil.which("lsof") or next(
        (candidate for candidate in ("/usr/sbin/lsof", "/usr/bin/lsof") if os.access(candidate, os.X_OK)), None,
    )
    if lsof is None:
        return set()
    try:
        listed = subprocess.run(
            [lsof, "-t", "--", str(path)], capture_output=True, text=True, timeout=10, check=False,
            env=subprocess_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {int(pid) for pid in listed.stdout.split() if pid.isdigit()}


def _holders(fd: int, path: Path) -> list[int]:
    """Return other processes that hold an fd on the record open as ``fd``."""
    found = _proc_holders(fd) if os.path.isdir("/proc/self/fd") else _lsof_holders(path)
    return sorted(found - {os.getpid()})


def _try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


class OrphanedToolProcessError(SessionError):
    """Resume would overlap a command whose process identity cannot be proven."""


_ENDED_NOTE = (
    "tool execution canceled: zeta crashed while this command ran. the command ended before "
    "recovery, and its output and exit status were lost. it may have finished; check its "
    "effects before you run it again."
)


def _check_record(path: Path) -> bool:
    """Return whether the record exists and is clear; refuse an outstanding holder."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        free = _try_lock(fd)
        # On some network homes, an inherited fd is visible even if flock is not inherited.
        holders = _holders(fd, path)
        if not holders and (free or _try_lock(fd)):
            return True
        found = ", ".join(f"pid {pid}" for pid in holders)
        raise OrphanedToolProcessError(
            "a command from before the crash could not be stopped: process identity is unproven "
            f"(lock {path}{'; observed ' + found if found else ''}). "
            "no signal was sent. verify the holder has exited before resuming."
        )
    finally:
        os.close(fd)


def check_interrupted_tool_processes(store: ConversationStore) -> dict[str, str]:
    """Return canceled-result notes, or block resume while a record may still be held."""
    if not _session_records(store.session_dir).is_dir():
        return {}
    return {
        call_id: _ENDED_NOTE
        for call_id in store.unresolved_tool_call_ids()
        if _check_record(_record_path(store.session_dir, call_id))
    }


def sweep(session_dir: Path) -> None:
    """Remove this session's records that no live process holds any more."""
    directory = _session_records(session_dir)
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return
    for name in names:
        path = directory / name
        try:
            fd = os.open(path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            if _try_lock(fd):
                path.unlink(missing_ok=True)
        finally:
            os.close(fd)
    try:
        directory.rmdir()
    except OSError:
        pass
