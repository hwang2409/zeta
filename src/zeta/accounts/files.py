"""Small account-storage file operations."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from ..core.session_files import read_session_file


def read_optional_bytes(directory_fd: int, name: str, *, limit: int | None = None) -> bytes | None:
    try:
        return read_session_file(directory_fd, name, limit=limit)
    except FileNotFoundError:
        return None


def read_optional(directory_fd: int, name: str) -> str | None:
    raw = read_optional_bytes(directory_fd, name)
    return None if raw is None else raw.decode()


def exists(directory_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


@contextmanager
def owned_fd(fd: int) -> Iterator[int]:
    try:
        yield fd
    finally:
        os.close(fd)


def mkdir_child_durable(parent_fd: int, name: str) -> int:
    created = False
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        created = True
    except FileExistsError:
        pass
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        if created:
            os.fchmod(fd, 0o700)
            fsync_directory(fd)
            fsync_directory(parent_fd)
        return fd
    except BaseException:
        os.close(fd)
        raise


def fsync_directory(directory_fd: int) -> None:
    os.fsync(directory_fd)
