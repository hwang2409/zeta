"""Pin private directories, read single-link files, and publish by durable replacement."""

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

_NOFOLLOW = os.O_CLOEXEC | os.O_NOFOLLOW


@contextmanager
def open_directory(directory: Path | str, *, label: str, error: type[Exception],
                   parent_fd: int | None = None) -> Iterator[int]:
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno in (errno.ENOTDIR, errno.ELOOP):
            raise error(f"{label} must be a directory, not a symlink") from None
        raise
    try:
        _require_owner_mode(os.fstat(fd), f"{label} directory", 0o700, error)
        yield fd
    finally:
        os.close(fd)


def _require_owner_mode(info: os.stat_result, name: str, mode: int, error: type[Exception]) -> None:
    if info.st_uid != os.getuid():
        raise error(f"{name} must be owned by the current user")
    if stat.S_IMODE(info.st_mode) != mode:
        raise error(f"{name} must have mode {mode:04o}")


@contextmanager
def open_file(directory: int, filename: str, *, label: str, error: type[Exception]) -> Iterator[BinaryIO]:
    """Open the credential file only when it is safe to read or replace; never parse it."""
    try:
        fd = os.open(filename, os.O_RDONLY | os.O_NONBLOCK | _NOFOLLOW, dir_fd=directory)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise error(f"{label} must not be a symlink") from None
        raise
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise error(f"{label} must be a single-link regular file")
        _require_owner_mode(info, label, 0o600, error)
        yield file


def publish(directory: int, filename: str, data: bytes) -> None:
    temporary = f".{filename}.{os.urandom(16).hex()}.tmp"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _NOFOLLOW, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "wb") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, filename, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)
