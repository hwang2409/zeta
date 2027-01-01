"""Drop the derived history index of store dirs idle for a week (cache eviction).

A missing index is a valid state: a writable open rebuilds it from the log. The sweep
takes retention's lock set (dir, ``.lock``, ``runtime.lease``; all non-blocking, never
created), so it touches only stores that no process has open, and it never touches a log.
"""

from __future__ import annotations

import errno
import fcntl
import os
import stat
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..core.session_files import SessionError, SessionInUseError
from ..core.store.session_scrub import _HISTORY_CACHE
from . import RetentionPlannerError
from ._helpers import _TRANSCRIPT_NAME, _flock_nb, _lease_file

IDLE_NS = 7 * 86_400 * 1_000_000_000
# poll for a user open or a stop at least this often, also in a scan that skips every dir
_YIELD_EVERY = 64
_INDEX_NAME = "history-index.sqlite3"

Cursor = tuple[str, ...]
YieldReason = Literal["user", "stop"]


@dataclass(frozen=True)
class PruneResult:
    removed: int  # store dirs whose index files were removed
    bytes: int
    in_use: int  # idle store dirs skipped because a process holds them
    in_use_bytes: int
    errors: int  # store dirs skipped for an unsafe entry or an I/O error
    cursor: Cursor | None  # last finished store dir; resume point when yielded
    yielded: YieldReason | None


def prune_idle_indexes(
    home: str | Path, *, now_ns: int, idle_ns: int = IDLE_NS,
    cursor: Cursor | None = None,
    yield_check: Callable[[], YieldReason | None],
) -> PruneResult:
    """Remove history-index files of every idle, unopened store dir under ``home``.

    Walks root stores and their ``agents/**`` children in sorted order. Returns early with
    ``yielded`` and a resume ``cursor`` when ``yield_check`` asks; never raises for one dir.
    """
    sweep = _Sweep(now_ns - idle_ns, cursor, yield_check)
    try:
        sessions = os.open(
            Path(home) / "sessions", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
    except FileNotFoundError:
        return sweep.result(None)
    except OSError:
        sweep.errors += 1
        return sweep.result(None)
    try:
        reason = sweep.walk(sessions, ())
    finally:
        os.close(sessions)
    return sweep.result(reason)


class _Sweep:
    def __init__(
        self, cutoff_ns: int, cursor: Cursor | None,
        yield_check: Callable[[], YieldReason | None],
    ) -> None:
        self._cutoff_ns = cutoff_ns
        self._resume = cursor
        self._yield_check = yield_check
        self._seen = 0
        self.cursor = cursor
        self.removed = self.bytes = self.in_use = self.in_use_bytes = self.errors = 0

    def result(self, reason: YieldReason | None) -> PruneResult:
        return PruneResult(
            self.removed, self.bytes, self.in_use, self.in_use_bytes, self.errors,
            self.cursor, reason,
        )

    def walk(self, parent: int, prefix: Cursor) -> YieldReason | None:
        try:
            names = sorted(os.listdir(parent))
        except OSError:
            self.errors += 1
            return None
        resume = self._resume
        for name in names:
            if name.startswith("."):
                continue
            comps = (*prefix, name)
            # sorted preorder == tuple order: a subtree before the cursor is finished
            on_path = resume is not None and resume[: len(comps)] == comps
            if resume is not None and not on_path and comps < resume:
                continue
            self._seen += 1
            if self._seen % _YIELD_EVERY == 0 and (reason := self._yield_check()):
                return reason
            try:
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            except OSError as exc:
                if exc.errno not in {errno.ENOTDIR, errno.ELOOP, errno.ENOENT}:
                    self.errors += 1
                continue
            try:
                if not on_path:
                    held = self._store(fd)
                    self.cursor = comps
                    if held and (reason := self._yield_check()):
                        return reason
                if reason := self._children(fd, comps):
                    return reason
            finally:
                os.close(fd)
        return None

    def _children(self, fd: int, comps: Cursor) -> YieldReason | None:
        try:
            agents = os.open("agents", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        except OSError as exc:
            if exc.errno not in {errno.ENOTDIR, errno.ELOOP, errno.ENOENT}:
                self.errors += 1
            return None
        try:
            return self.walk(agents, (*comps, "agents"))
        finally:
            os.close(agents)

    def _idle_log(self, fd: int) -> tuple[int, int] | None:
        """The log's identity when log and index are both older than the cutoff."""
        log = os.stat(_TRANSCRIPT_NAME, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(log.st_mode):
            return None
        newest = log.st_mtime_ns
        try:
            # a refill or catch-up moves the index mtime: the index lives a week more
            newest = max(newest, os.stat(_INDEX_NAME, dir_fd=fd, follow_symlinks=False).st_mtime_ns)
        except FileNotFoundError:
            pass
        return (log.st_dev, log.st_ino) if newest < self._cutoff_ns else None

    def _store(self, fd: int) -> bool:
        """Prune one store dir; True when it was idle and its locks were tried."""
        try:
            names = os.listdir(fd)
            if _TRANSCRIPT_NAME not in names or not any(map(_HISTORY_CACHE.fullmatch, names)):
                return False
            idle = self._idle_log(fd)
            if idle is None:
                return False
            with ExitStack() as stack:
                try:
                    _flock_nb(fd)
                    stack.callback(fcntl.flock, fd, fcntl.LOCK_UN)
                    _lease_file(stack, fd, ".lock")
                    _lease_file(stack, fd, "runtime.lease")
                except SessionInUseError:
                    self.in_use += 1
                    self.in_use_bytes += _cache_bytes(fd)
                    return True
                if os.fstat(fd).st_nlink == 0 or self._idle_log(fd) != idle:
                    return True
                unlinked = False
                for name in os.listdir(fd):
                    if not _HISTORY_CACHE.fullmatch(name):
                        continue
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        continue
                    os.unlink(name, dir_fd=fd)
                    unlinked = True
                    self.bytes += info.st_size
                self.removed += unlinked
            return True
        except (OSError, SessionError, RetentionPlannerError):
            self.errors += 1
            return False


def _cache_bytes(fd: int) -> int:
    total = 0
    try:
        for name in os.listdir(fd):
            if _HISTORY_CACHE.fullmatch(name):
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
    except OSError:
        pass
    return total
