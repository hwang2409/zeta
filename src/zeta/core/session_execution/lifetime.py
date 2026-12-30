"""Read-only kernel lifetime checks for published root execution epochs."""

import fcntl
import os
import struct
import sys
import threading
from contextlib import suppress
from weakref import WeakValueDictionary

from ..fsio import write_all
from ..session_files import open_session_file

RUNTIME_LIFETIME_NAME = "runtime.live"
RUNTIME_LIFETIME_STAGE = ".runtime.live.tmp"
# Darwin orders struct flock differently from Linux. Both use 64-bit off_t
# on the supported runtimes; include the trailing padding/sysid on Linux.
_FLOCK = struct.Struct("@qqihh" if sys.platform == "darwin" else "@hh4xqqii")


_ROOT_GUARDS: WeakValueDictionary[tuple[int, int], threading.Lock] = WeakValueDictionary()
_ROOT_GUARDS_LOCK = threading.Lock()


def marker_guard(identity: tuple[int, int]) -> threading.Lock:
    """Serialize marker publication and descriptor opening per session directory.

    Only off-loop callers take the returned lock. The guard map lock never
    waits on those callers or covers filesystem work.
    """
    with _ROOT_GUARDS_LOCK:
        guard = _ROOT_GUARDS.get(identity)
        if guard is None:
            guard = _ROOT_GUARDS[identity] = threading.Lock()
        return guard


def publish(directory_fd: int, epoch: str, surface: str) -> int:
    """Publish an immutable epoch on a fresh inode, locked until fd close or exit."""
    # Only the session flock owner can publish. A crash before rename may leave
    # the staging name, but never publishes a half-written epoch.
    with suppress(FileNotFoundError):
        os.unlink(RUNTIME_LIFETIME_STAGE, dir_fd=directory_fd)
    fd = open_session_file(directory_fd, RUNTIME_LIFETIME_STAGE, os.O_RDWR | os.O_CREAT | os.O_EXCL)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_all(fd, f"{epoch} {surface}".encode("ascii"))
        os.replace(RUNTIME_LIFETIME_STAGE, RUNTIME_LIFETIME_NAME,
                   src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    except BaseException:
        os.close(fd)
        with suppress(FileNotFoundError):
            os.unlink(RUNTIME_LIFETIME_STAGE, dir_fd=directory_fd)
        raise
    return fd


def open_marker(directory_fd: int) -> int:
    return open_session_file(directory_fd, RUNTIME_LIFETIME_NAME, os.O_RDONLY)


def probe(fd: int, expected_epoch: str | None) -> tuple[str, str] | None:
    """Inspect a pinned external marker; never acquire a lock, even on a dead marker."""
    try:
        epoch, _, surface = os.read(fd, 48).decode("ascii").partition(" ")
        if len(epoch) != 32 or (expected_epoch is not None and epoch != expected_epoch):
            return None
        if sys.platform == "darwin":
            query = _FLOCK.pack(0, 0, 0, fcntl.F_RDLCK, os.SEEK_SET)
            type_index = 3
        else:
            query = _FLOCK.pack(fcntl.F_RDLCK, os.SEEK_SET, 0, 0, 0, 0)
            type_index = 0
        result = _FLOCK.unpack(fcntl.fcntl(fd, fcntl.F_GETLK, query))
        return (epoch, surface) if result[type_index] == fcntl.F_WRLCK else None
    finally:
        os.close(fd)
