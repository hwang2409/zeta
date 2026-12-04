"""Find and stop a tool process tree that outlived a killed zeta.

Before a tool command spawns, zeta takes an exclusive ``flock`` on a record file
and passes that fd to the command. The parent closes its copy after spawn, so
the lock stays held exactly while some process of the tool tree is alive, also
after ``kill -9`` of zeta. Recovery probes the lock: free means nothing is left;
busy means some fd holders are our orphans, found by the file's inode and kept
to the recorded session, so an unrelated opener of the file is never signalled.

Records live under ``$ZETA_HOME/run/tool-processes``, outside the session tree.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from ...core.process_env import subprocess_env
from ...core.session import env_home
from ...core.session_files import SessionError
from . import _external_launcher

if TYPE_CHECKING:
    from ...core.store import ConversationStore

_STOP_TIMEOUT_SECONDS = 5.0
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


@dataclass(frozen=True, slots=True)
class Outcome:
    kind: Literal["none", "exited", "stopped", "unstoppable"]
    groups: tuple[int, ...] = ()
    path: Path | None = None
    holders: tuple[int, ...] = ()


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


def _tree_groups(holders: list[int], pgid: int | None) -> set[int]:
    """Return the process groups of holders in our tool tree; other openers are never ours to stop."""
    groups = set()
    for holder in holders:
        try:
            group, session = os.getpgid(holder), os.getsid(holder)
        except OSError:
            continue
        # The tool runs in its own session led by the recorded pid.
        if pgid is not None and pgid in (group, session):
            groups.add(group)
    groups.discard(os.getpgrp())
    return groups


def _try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _signal_groups(groups: set[int], signum: int) -> None:
    for group in groups:
        try:
            os.killpg(group, signum)
        except OSError:
            pass


def _stop_orphan(session_dir: Path, call_id: str) -> Outcome:
    """Stop what is left of a recorded tool call; only ``stop_orphaned_tool_processes`` calls this."""
    path = _record_path(session_dir, call_id)
    try:
        fd = os.open(path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    except FileNotFoundError:
        return Outcome("none")
    try:
        try:
            saved = json.loads(os.pread(fd, 4096, 0))
            pgid = saved["pgid"] if isinstance(saved["pgid"], int) else None
            stopping = saved["stopping"] is True
        except (OSError, ValueError, TypeError, KeyError):
            pgid, stopping = None, False
        free = _try_lock(fd)
        # A held fd also counts, because flock on some network homes is not inherited.
        groups = _tree_groups(_holders(fd, path), pgid)
        if not groups and not free:
            # The last holder may have exited between the probe and the scan.
            free = _try_lock(fd)
        if not groups:
            # A free lock means the tree is gone; a busy one held by nobody we may signal cannot be stopped.
            if free:
                return Outcome("stopped" if stopping else "exited", (pgid,) if pgid else (), path)
            return Outcome("unstoppable", (pgid,) if pgid else (), path, tuple(_holders(fd, path)))
        shown = tuple(sorted(groups))
        _write(fd, {"call_id": call_id, "pgid": pgid, "stopping": True})
        _signal_groups(groups, signal.SIGTERM)
        time.sleep(0.1)
        # Scan again, so a group that already exited (its id may be reused) is not killed.
        _signal_groups(_tree_groups(_holders(fd, path), pgid), signal.SIGKILL)
        deadline = time.monotonic() + _STOP_TIMEOUT_SECONDS
        while True:
            free = free or _try_lock(fd)
            if free and not _tree_groups(_holders(fd, path), pgid):
                return Outcome("stopped", shown, path)
            if time.monotonic() >= deadline:
                return Outcome("unstoppable", shown, path, tuple(_holders(fd, path)))
            time.sleep(0.05)
    finally:
        os.close(fd)


class OrphanedToolProcessError(SessionError):
    """A command from before the crash still runs and could not be stopped, so the session must not run."""


_STOPPED_NOTE = (
    "tool execution canceled: zeta crashed while this command ran. recovery stopped its leftover "
    "processes (process group {groups}) before resuming. the command may have partly run; "
    "check its effects before you run it again."
)
_ENDED_NOTE = (
    "tool execution canceled: zeta crashed while this command ran. the command ended before "
    "recovery, and its output and exit status were lost. it may have finished; check its "
    "effects before you run it again."
)


def _executable_name(pid: int) -> str:
    # The name only: argv can carry expanded secrets; the pid in the message lets the user inspect the rest.
    try:
        listed = subprocess.run(
            ["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True, timeout=10, check=False,
            env=subprocess_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown command"
    return os.path.basename(listed.stdout.strip()) or "unknown command"


def _refusal(outcome: Outcome) -> str:
    groups = ", ".join(map(str, outcome.groups)) or "unknown"
    found = "; ".join(f"pid {pid}: {_executable_name(pid)}" for pid in outcome.holders)
    how = (
        f"stop it (kill -9 {' '.join(map(str, outcome.holders))}), then resume again"
        if outcome.holders else f"find what holds it (lsof {outcome.path}), stop that process, then resume again"
    )
    return (
        "a command from before the crash is still running and could not be stopped "
        f"(process group {groups}{'; ' + found if found else ''}; lock {outcome.path}). {how}"
    )


def stop_orphaned_tool_processes(store: ConversationStore) -> dict[str, str]:
    """Stop the leftover processes of the session's interrupted tool calls before it runs again.

    The one owner of orphan stopping: every resume path calls this first. It blocks, so run it off
    the event loop. Returns a canceled-result note per call id; raises ``OrphanedToolProcessError``
    when a holder cannot be stopped.
    """
    if not _session_records(store.session_dir).is_dir():
        return {}
    notes = {}
    for call_id in store.unresolved_tool_call_ids():
        outcome = _stop_orphan(store.session_dir, call_id)
        if outcome.kind == "unstoppable":
            raise OrphanedToolProcessError(_refusal(outcome))
        if outcome.kind == "stopped":
            notes[call_id] = _STOPPED_NOTE.format(groups=", ".join(map(str, outcome.groups)) or "unknown")
        elif outcome.kind == "exited":
            notes[call_id] = _ENDED_NOTE
    return notes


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


class ExternalTreeUnproven(RuntimeError):
    def __init__(self) -> None:
        super().__init__("external_tree_unproven: cannot prove process tree ownership or exit; manual cleanup required")


@dataclass(frozen=True, slots=True)
class ExternalProcessRecord:
    run_id: str
    harness: str
    pid: int
    pgid: int
    sid: int
    birth: tuple[int, ...]

    @classmethod
    def parse(cls, data: object) -> ExternalProcessRecord:
        if not isinstance(data, dict) or data.keys() != cls.__dataclass_fields__.keys():
            raise ExternalTreeUnproven()
        ids = [data[key] for key in ("pid", "pgid", "sid")]
        birth = data["birth"]
        if (any(type(pid) is not int or pid <= 1 for pid in ids) or len(set(ids)) != 1
                or not isinstance(birth, (list, tuple)) or len(birth) not in {1, 2}
                or any(type(i) is not int or i < 0 for i in birth)
                or any(type(data[key]) is not str or not 0 < len(data[key]) <= 256
                       for key in ("run_id", "harness"))):
            raise ExternalTreeUnproven()
        return cls(**{**data, "birth": tuple(birth)})

    def matches(self, item: _external_launcher.Identity | None) -> bool:
        return item is not None and (item.pid, item.pgid, item.sid, item.birth) == (
            self.pid, self.pgid, self.sid, self.birth,
        )


def _external_record_path(session_dir: Path) -> Path:
    return session_dir / "external-process.lock"


def _read_external_record(fd: int) -> ExternalProcessRecord:
    try:
        return ExternalProcessRecord.parse(json.loads(os.pread(fd, 4096, 0)))
    except (OSError, ValueError) as exc:
        raise ExternalTreeUnproven() from exc


class ExternalLaunch:
    """The release pipe stays exclusively in the parent until the descriptor commits."""

    def __init__(self, session_dir: Path, run_id: str, harness: str) -> None:
        self.path = _external_record_path(session_dir)
        self.run_id = run_id
        self.harness = harness
        self._fds = ExitStack()

    def __enter__(self) -> Self:
        if not _external_launcher.supported():
            raise ExternalTreeUnproven()
        try:
            self.record = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            self._fds.callback(os.close, self.record)
            fcntl.flock(self.record, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.ready, self.launch_ready = self._pipe()
            self.release, self.parent_release = self._pipe()
        except OSError as exc:
            self._fds.close()
            raise ExternalTreeUnproven() from exc
        return self

    def _pipe(self) -> tuple[int, int]:
        read, write = os.pipe()
        self._fds.callback(os.close, read)
        self._fds.callback(os.close, write)
        return read, write

    def __exit__(self, *_: object) -> None:
        self._fds.close()

    def command(self, argv: tuple[str, ...]) -> tuple[str, ...]:
        return (sys.executable, "-I", "-S", _external_launcher.__file__,
                *map(str, self.pass_fds), self.run_id, self.harness, *argv)

    @property
    def pass_fds(self) -> tuple[int, int, int]:
        return self.record, self.launch_ready, self.release

    def verify(self, pid: int, timeout: float) -> ExternalProcessRecord:
        try:
            if not select.select([self.ready], [], [], timeout)[0] or os.read(self.ready, 1) != b"1":
                raise ExternalTreeUnproven()
            record = _read_external_record(self.record)
            if ((record.pid, record.run_id, record.harness) != (pid, self.run_id, self.harness)
                    or not record.matches(_external_launcher.identity(pid))):
                raise ExternalTreeUnproven()
            fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            return record
        except (OSError, ValueError, IndexError) as exc:
            raise ExternalTreeUnproven() from exc

    def allow_exec(self) -> None:
        os.write(self.parent_release, b"1")


def _group_members(
    record: ExternalProcessRecord, known: set[tuple[int, tuple[int, ...]]],
) -> set[tuple[int, tuple[int, ...]]]:
    processes = _external_launcher.census(record.pgid)
    members = set()
    for item in processes.values():
        if item.zombie:
            continue
        key = (item.pid, item.birth)
        if (item.pgid, item.sid) == (record.pgid, record.sid):
            members.add(key)
            continue
        ancestor = item
        seen = {item.pid}
        while ancestor is not None:
            if ((ancestor.pid, ancestor.birth) in known
                    or ancestor.sid == record.sid or ancestor.pgid == record.pgid):
                raise ExternalTreeUnproven()
            if ancestor.parent in seen:
                break
            seen.add(ancestor.parent)
            ancestor = processes.get(ancestor.parent)
    return members


def stop_external_process(
    session_dir: Path, record: ExternalProcessRecord | None, *, exited: bool = False,
) -> None:
    """Attribute TERM to the leader and KILL only to exact surviving snapshot members."""
    path = _external_record_path(session_dir)
    try:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            if record is None:
                return  # A clean shutdown cleared the checkpoint and the lock.
            raise
        try:
            if record is None or _read_external_record(fd) != record:
                raise ExternalTreeUnproven()
            leader = _external_launcher.identity(record.pid)
            leader_key = (record.pid, record.birth)
            if exited:
                if leader is not None or _group_members(record, {leader_key}):
                    raise ExternalTreeUnproven()
                path.unlink()
                return
            if not record.matches(leader):
                raise ExternalTreeUnproven()
            deadline = time.monotonic() + _STOP_TIMEOUT_SECONDS
            before = _group_members(record, {leader_key})
            if (leader_key not in before or not record.matches(_external_launcher.identity(record.pid))
                    or time.monotonic() >= deadline):
                raise ExternalTreeUnproven()
            os.killpg(record.pgid, signal.SIGTERM)
            time.sleep(0.1)
            after = _group_members(record, before)
            if time.monotonic() >= deadline or after and not after & before:
                raise ExternalTreeUnproven()
            for pid, birth in sorted(after & before):
                current = _external_launcher.identity(pid)
                if current is None or current.zombie or current.birth != birth:
                    continue
                if (current.pgid, current.sid) != (record.pgid, record.sid) or time.monotonic() >= deadline:
                    raise ExternalTreeUnproven()
                os.kill(pid, signal.SIGKILL)
            while True:
                members = _group_members(record, before)
                if time.monotonic() >= deadline:
                    raise ExternalTreeUnproven()
                if not members:
                    # An fd holder outside the census can disprove exit, never establish it.
                    if not _try_lock(fd):
                        raise ExternalTreeUnproven()
                    break
                time.sleep(0.05)
            path.unlink()
        finally:
            os.close(fd)
    except (OSError, ValueError, IndexError) as exc:
        raise ExternalTreeUnproven() from exc
