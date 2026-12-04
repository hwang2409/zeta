"""Cross-process coordination for retention previews and user opens."""

from __future__ import annotations

import fcntl
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ..core.session_files import require_off_loop_lock
from ..locking import RETENTION_HOME_ID, domain_lock_name, open_created


def _lock_file(home: Path, name: str) -> int:
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    home_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            os.mkdir(".domain-locks", mode=0o700, dir_fd=home_fd)
        except FileExistsError:
            pass
        locks_fd = os.open(
            ".domain-locks", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=home_fd
        )
        try:
            fd = open_created(
                name,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
                dir_fd=locks_fd,
            )
        finally:
            os.close(locks_fd)
    finally:
        os.close(home_fd)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise OSError("retention lock must be a regular, unshared file")
    return fd


_PLANNER_ACTIVE_LOCK = domain_lock_name(RETENTION_HOME_ID, "planner-active")
_USER_OPEN_REQUEST_LOCK = domain_lock_name(RETENTION_HOME_ID, "user-open-request")
_PLANNER_PROBE_LOCK = domain_lock_name(RETENTION_HOME_ID, "planner-probe")
_DOMAIN_LOCK_NAMES = {
    "planner-active": _PLANNER_ACTIVE_LOCK,
    "user-open-request": _USER_OPEN_REQUEST_LOCK,
    "planner-probe": _PLANNER_PROBE_LOCK,
}


def _lock_name(domain: str) -> str:
    return _DOMAIN_LOCK_NAMES.get(domain) or domain_lock_name(RETENTION_HOME_ID, domain)


def _fd(home: Path, domain: str) -> int:
    return _lock_file(home, _lock_name(domain))


def ensure_handshake_files(home: Path) -> None:
    """Create every retention lock file once, at owner start, so no later request creates one."""
    for domain in ("planner-active", "user-open-request", "planner-probe"):
        fd = _fd(home, domain)
        os.close(fd)


def _existing_handshake_file(home: Path, domain: str) -> int:
    path = os.path.join(os.fspath(home), ".domain-locks", _lock_name(domain))
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise OSError("retention lock must be a regular, unshared file")
    return fd


@contextmanager
def planner_active(home: Path) -> Iterator[None]:
    fd = _existing_handshake_file(home, "planner-active")
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def planner_request_pending(home: Path) -> bool:
    home_str = os.fspath(home)
    path = os.path.join(home_str, ".domain-locks", _USER_OPEN_REQUEST_LOCK)
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return False
    try:
        require_off_loop_lock("retention probe")
        # probers queue here, so one prober's brief LOCK_EX never reads as a user open to another
        probe_path = os.path.join(home_str, ".domain-locks", _PLANNER_PROBE_LOCK)
        try:
            probe_fd = os.open(probe_path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
            info = os.fstat(probe_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                os.close(probe_fd)
                raise OSError("retention lock must be a regular, unshared file")
        except FileNotFoundError:
            probe_fd = _lock_file(Path(home), _PLANNER_PROBE_LOCK)
        try:
            fcntl.flock(probe_fd, fcntl.LOCK_EX)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        finally:
            os.close(probe_fd)
    finally:
        os.close(fd)
