"""Local session identity. Publishers own the staged directory; readers take no lease."""

from __future__ import annotations

import os
import re
import secrets
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SIDECAR = ".session-incarnation"
_TEMP = SIDECAR + ".tmp"
LOCAL_NAMES = frozenset({SIDECAR, _TEMP})
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _same(left, right):
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _component(value: str) -> bool:
    return isinstance(value, str) and bool(value) and value not in {".", ".."} and not (
        "/" in value or "\x00" in value
    )


def _valid(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


@dataclass(frozen=True, slots=True)
class SessionOwner:
    """A top-level owner, shared unchanged by all child runs."""

    source_session_id: str
    source_incarnation_id: str

    def __post_init__(self) -> None:
        if not _component(self.source_session_id) or not _valid(self.source_incarnation_id):
            raise ValueError("invalid session owner")

    def liveness(self, home: Path) -> str:
        current = current_owner(home, self.source_session_id)
        if current is None:
            return "source_absent"
        return "live" if current == self else "source_replaced"


@contextmanager
def _directory(name, parent=None):
    fd = os.open(name, _DIRECTORY, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _read(directory: int, *, durable: bool = False) -> str:
    fd = os.open(SIDECAR, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("unsafe session incarnation sidecar")
        value = stream.read(34)
        if not re.fullmatch(rb"[0-9a-f]{32}\n", value):
            raise ValueError("malformed session incarnation sidecar")
        if durable:
            os.fsync(fd)
        current = os.stat(SIDECAR, dir_fd=directory, follow_symlinks=False)
        if not _same(info, current) or current.st_nlink != 1 or current.st_mode != info.st_mode:
            raise ValueError("session incarnation sidecar changed")
    return value[:-1].decode("ascii")


def current_owner(home: Path, session_id: str) -> SessionOwner | None:
    """Capture the current root identity, or fail closed on absent/unsafe state."""
    if not _component(session_id):
        return None
    try:
        with (
            _directory(home) as home_fd,
            _directory("sessions", home_fd) as parent,
            _directory(session_id, parent) as directory,
        ):
            value = _read(directory)
            for fd, name, ancestor in ((directory, session_id, parent), (parent, "sessions", home_fd), (home_fd, home, None)):
                if not _same(os.fstat(fd), os.stat(name, dir_fd=ancestor, follow_symlinks=False)):
                    return None
            return SessionOwner(session_id, value)
    except (OSError, ValueError):
        return None


def _create(directory):
    # The caller has exclusive publication authority. A crash can leave only
    # an ignored temporary name or a complete sidecar, never a partial sidecar.
    try:
        os.unlink(_TEMP, dir_fd=directory)
    except FileNotFoundError:
        pass
    fd = os.open(_TEMP, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(secrets.token_hex(16).encode("ascii") + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(_TEMP, SIDECAR, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        try:
            os.unlink(_TEMP, dir_fd=directory)
        except FileNotFoundError:
            pass
    os.fsync(directory)


def create_incarnation(staging):
    """Create a fresh, durable sidecar in a privately staged top-level root."""
    with _directory(staging) as directory:
        try:
            os.stat(SIDECAR, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            _create(directory)
        else:
            raise FileExistsError("staged session already has an incarnation")


def migrate_incarnations(home: Path) -> None:
    """Called under the exclusive home writer lock, before enabling the feature."""
    with _directory(home) as home_fd, _migrating_sessions(home_fd) as parent:
        if parent is None:
            return
        for name in sorted(os.listdir(parent)):
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise ValueError("unsafe session root during incarnation migration")
            if not stat.S_ISDIR(info.st_mode):
                continue
            # Interrupted remote installs are not published roots.
            if name.startswith(".") and (".incoming-" in name or ".replaced-" in name):
                continue
            with _directory(name, parent) as directory:
                try:
                    _read(directory, durable=True)
                except FileNotFoundError:
                    _create(directory)
                else:
                    os.fsync(directory)
        os.fsync(parent)


@contextmanager
def _migrating_sessions(home_fd: int):
    try:
        fd = os.open("sessions", _DIRECTORY, dir_fd=home_fd)
    except FileNotFoundError:
        yield None
    else:
        try:
            yield fd
        finally:
            os.close(fd)


def remote_publication_source() -> str:
    """Ship the same publication implementation to Python 3.8 SSH hosts."""
    import inspect

    return (
        "\nimport os, secrets\nfrom contextlib import contextmanager\n"
        f"SIDECAR = {SIDECAR!r}\n_TEMP = {_TEMP!r}\nLOCAL_NAMES = {set(LOCAL_NAMES)!r}\n"
        "_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW\n"
        + "\n".join(inspect.getsource(fn) for fn in (_directory, _create, create_incarnation))
    )
