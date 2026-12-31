"""Yield retention's exclusive pass before a blocked user lock acquisition."""

from __future__ import annotations

import asyncio
import fcntl
import os
import stat
import time
from collections.abc import Callable
from pathlib import Path

from ...locking import RETENTION_HOME_ID, domain_lock_name
from ...storage_format import StorageFeature, feature_enabled, verify


class RetentionYieldError(RuntimeError):
    """Retention did not release the requested resource in time."""


_WAIT_DEADLINE = 2.0


def _existing_lock(home: Path, domain: str) -> int | None:
    path = Path(home) / ".domain-locks" / domain_lock_name(RETENTION_HOME_ID, domain)
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise OSError("retention lock must be a regular, unshared file")
    return fd


def _active(home: Path) -> int | None:
    fd = _existing_lock(home, "planner-active")
    if fd is None:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return None


def _enabled(home: Path, observed_epoch: int | None) -> bool:
    if observed_epoch is not None:
        return feature_enabled(observed_epoch, StorageFeature.SESSION_RETENTION_ACTIVATION)
    try:
        epoch = verify(home).writer_epoch
    except (FileNotFoundError, OSError, ValueError):
        return False
    return feature_enabled(epoch, StorageFeature.SESSION_RETENTION_ACTIVATION)


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def retention_home(root: Path) -> Path:
    """Return the home whose retention gate covers stores under ``root``.

    A root store lives in ``<home>/sessions``; a child store in
    ``<home>/sessions/<id>/agents`` (nested once per level). Stripping the
    ``<id>/agents`` levels lets child openers take the same yield path as
    root openers instead of refusing on a missing home manifest.
    """
    root = Path(root)
    while root.name == "agents" and root.parent.name:
        root = root.parent.parent
    return root.parent


def acquire_after_retention_yield(
    home: Path,
    acquire: Callable[[], object],
    blocked: Callable[[BaseException], BaseException],
    *,
    observed_epoch: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    wait: Callable[[float], None] = time.sleep,
    timeout: float = _WAIT_DEADLINE,
) -> object:
    """Retry one refused primitive while giving an active planner one chance."""
    try:
        return acquire()
    except BlockingIOError as exc:
        first = exc
        if not _enabled(home, observed_epoch):
            raise blocked(first) from first

    # a planner pass may end, and a new one start, between a refusal and the
    # active check: retry while no planner shows, and refuse only after the
    # last try so a fresh pass still gets the yield path below.
    refused = first
    for _ in range(3):
        active_fd = _active(home)
        if active_fd is not None:
            break
        try:
            return acquire()
        except BlockingIOError as exc:
            refused = exc
    else:
        raise blocked(refused) from refused
    # an event-loop thread must not wait: it keeps the typed refusal it got
    # before the yield path existed, which its caller already handles.
    if _on_loop():
        os.close(active_fd)
        raise blocked(refused) from refused
    request_fd = _existing_lock(home, "user-open-request")
    if request_fd is None:
        os.close(active_fd)
        raise blocked(refused) from refused
    try:
        fcntl.flock(request_fd, fcntl.LOCK_SH)
        try:
            fcntl.flock(active_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            deadline = clock() + timeout
            while True:
                try:
                    fcntl.flock(active_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    remaining = deadline - clock()
                    if remaining <= 0:
                        break
                    # poll: the planner yields at its next check, not at the deadline.
                    wait(min(0.01, remaining))
        try:
            return acquire()
        except BlockingIOError as second:
            try:
                fcntl.flock(active_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as still_active:
                raise RetentionYieldError(
                    "retention did not yield to user open"
                ) from still_active
            raise blocked(second) from second
    finally:
        fcntl.flock(request_fd, fcntl.LOCK_UN)
        os.close(request_fd)
        fcntl.flock(active_fd, fcntl.LOCK_UN)
        os.close(active_fd)
