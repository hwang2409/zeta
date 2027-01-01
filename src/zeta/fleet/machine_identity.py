"""The owner of $ZETA_HOME/.machine-id, also used by the stdlib-only SSH peer."""

from __future__ import annotations

import fcntl
import os
import secrets
import stat
from contextlib import suppress
from pathlib import Path

_LOCK_FLAGS = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
_LOCK_OPEN_ATTEMPTS = 16
_READ_ATTEMPTS = 16


class MachineIdError(OSError):
    """The home identity could not be read or safely published."""


def valid_machine_id(value: object) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def _owned_regular(info: os.stat_result) -> int:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
        raise MachineIdError("unsafe machine identity file")
    return stat.S_IMODE(info.st_mode)


def _read_id(home_fd: int, *, repair_mode: bool = False) -> str | None:
    # A concurrent publish can replace .machine-id after this open; the opened
    # inode then has no link. That is a stale read, not an unsafe file: reopen
    # the name. Publishers hold the lock, so the locked read settles at once.
    for _ in range(_READ_ATTEMPTS):
        try:
            fd = os.open(".machine-id", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=home_fd)
        except FileNotFoundError:
            return None
        try:
            info = os.fstat(fd)
            if info.st_nlink == 0:
                continue
            mode = _owned_regular(info)
            raw = os.read(fd, 257)
            value = raw.decode("ascii", errors="replace").strip()
            if len(raw) == 257 or not valid_machine_id(value):
                return None
            if mode != 0o600:
                if not repair_mode:
                    return None
                os.fchmod(fd, 0o600)
            return value
        finally:
            os.close(fd)
    return None


def _publish_id(home_fd: int, value: str) -> None:
    stage = f".machine-id.{secrets.token_hex(16)}.tmp"
    fd = os.open(stage, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=home_fd)
    try:
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="ascii", closefd=False) as stream:
                stream.write(value + "\n")
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(stage, ".machine-id", src_dir_fd=home_fd, dst_dir_fd=home_fd)
        os.fsync(home_fd)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(stage, dir_fd=home_fd)


def _open_lock(home_fd: int) -> int:
    # macOS openat(O_CREAT) can fail with ENOENT while another process creates
    # the same name; the lock is then present, so a retry opens it. A missing
    # home keeps failing and the last error propagates.
    for _ in range(_LOCK_OPEN_ATTEMPTS - 1):
        with suppress(FileNotFoundError):
            return os.open(".machine-id.lock", _LOCK_FLAGS, 0o600, dir_fd=home_fd)
    return os.open(".machine-id.lock", _LOCK_FLAGS, 0o600, dir_fd=home_fd)


def ensure_machine_id(home: Path) -> str:
    """Read or install the home ID, preserving usable identities with old modes."""
    home = home.expanduser().absolute()
    try:
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
        home_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if (value := _read_id(home_fd)) is not None:
                return value
            lock = _open_lock(home_fd)
            try:
                if _owned_regular(os.fstat(lock)) != 0o600:
                    os.fchmod(lock, 0o600)
                fcntl.flock(lock, fcntl.LOCK_EX)
                if (value := _read_id(home_fd, repair_mode=True)) is not None:
                    return value
                value = secrets.token_hex(16)
                _publish_id(home_fd, value)
                return value
            finally:
                os.close(lock)
        finally:
            os.close(home_fd)
    except OSError as exc:
        raise MachineIdError("cannot read machine identity") from exc
