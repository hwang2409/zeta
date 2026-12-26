"""The one managed owner of ``$ZETA_HOME/AGENTS.md``: strict reads, CAS writes/deletes, and composition seeding.

A revision is the lowercase SHA-256 hex digest of the file's exact UTF-8 bytes.
Reads use a pinned home directory descriptor and ``O_NOFOLLOW`` bounded descriptor
I/O (capped at 128 KiB), rejecting symlinks, non-regular files, hard links with
``st_nlink > 1``, oversized files, growth past the cap during read, and invalid
UTF-8.

Writes and deletes take ``$ZETA_HOME/.home-instruction.lock`` with the library
250 ms deadline, reread under the lock, enforce exact-revision compare-and-set,
and publish atomically with mode ``0600``.

Every function blocks (file descriptors, locks, and fsync); call it off the
event loop.
"""

from __future__ import annotations

import errno
import hashlib
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..core.session_files import (
    SessionError,
    SessionFileTooLarge,
    flock_with_deadline,
    open_session_file,
    read_session_file,
    require_off_loop_lock,
    unlink_session_file,
    write_session_file,
    write_session_file_if_absent,
)
from ..memory.safety import REDACTED_SECRET
from ..project_schema import MAX_MEMORY_FILE_SIZE
from ..prompts import load_packaged_identity

FILENAME = "AGENTS.md"
LOCK_NAME = ".home-instruction.lock"
MAX_HOME_INSTRUCTION_BYTES = MAX_MEMORY_FILE_SIZE


@dataclass(frozen=True, slots=True)
class HomeInstruction:
    """One immutable strict read of ``$ZETA_HOME/AGENTS.md``."""

    raw: bytes
    text: str
    revision: str


class HomeInstructionError(Exception):
    """A refused managed home-instruction operation; ``code`` is the stable reason."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def validate_document(document: str) -> bytes:
    """Validate UTF-8, byte cap, and redaction marker before taking any lock."""
    if REDACTED_SECRET in document:
        raise HomeInstructionError("contains_redaction_marker")
    try:
        raw = document.encode("utf-8")
    except UnicodeError:
        raise HomeInstructionError("invalid_document") from None
    if len(raw) > MAX_HOME_INSTRUCTION_BYTES:
        raise HomeInstructionError("document_too_large")
    return raw


def read(home: Path) -> HomeInstruction:
    """Strictly read ``$ZETA_HOME/AGENTS.md`` without creating or seeding anything."""
    with _open_home(home, create=False) as home_fd:
        if home_fd is None:
            raise HomeInstructionError("resource_not_found")
        instruction = _read_fd(home_fd)
    if instruction is None:
        raise HomeInstructionError("resource_not_found")
    return instruction


def write(home: Path, *, revision: str | None, document: str) -> str:
    """Create (``revision is None``) or CAS-replace ``$ZETA_HOME/AGENTS.md``; return new revision."""
    raw = validate_document(document)
    if revision is not None and not _home_exists(home):
        raise HomeInstructionError("resource_not_found")
    with _locked_home(home, create=revision is None) as home_fd:
        current = _read_fd(home_fd)
        _check_revision(current, revision)
        if current is None:
            if not write_session_file_if_absent(home_fd, FILENAME, raw):
                raise HomeInstructionError("stale_revision")
        else:
            write_session_file(home_fd, FILENAME, raw)
    return hashlib.sha256(raw).hexdigest()


def delete(home: Path, *, revision: str) -> None:
    """Delete ``$ZETA_HOME/AGENTS.md`` only if its exact revision still matches."""
    if not _home_exists(home):
        raise HomeInstructionError("resource_not_found")
    with _locked_home(home, create=False) as home_fd:
        current = _read_fd(home_fd)
        _check_revision(current, revision)
        unlink_session_file(home_fd, FILENAME)


def read_or_seed_for_composition(home: Path) -> HomeInstruction:
    """Strictly read ``$ZETA_HOME/AGENTS.md``, atomically seeding packaged identity if absent."""
    with _open_home(home, create=False) as home_fd:
        if home_fd is not None:
            current = _read_fd(home_fd)
            if current is not None:
                return current
    with _locked_home(home, create=True) as home_fd:
        current = _read_fd(home_fd)
        if current is not None:
            return current
        packaged_raw = load_packaged_identity().encode("utf-8")
        write_session_file_if_absent(home_fd, FILENAME, packaged_raw)
        seeded = _read_fd(home_fd)
        if seeded is None:
            raise HomeInstructionError("resource_not_found")
        return seeded


def _home_exists(home: Path) -> bool:
    try:
        os.lstat(home)
    except FileNotFoundError:
        return False
    return True


def _check_revision(current: HomeInstruction | None, revision: str | None) -> None:
    if revision is None:
        if current is not None:
            raise HomeInstructionError("stale_revision")
        return
    if current is None:
        raise HomeInstructionError("resource_not_found")
    if current.revision != revision:
        raise HomeInstructionError("stale_revision")


@contextmanager
def _open_home(home: Path, *, create: bool) -> Iterator[int | None]:
    if create:
        try:
            home.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            raise HomeInstructionError("unsafe_path") from None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EEXIST):
                raise HomeInstructionError("unsafe_path") from None
            raise
    try:
        base = home.resolve(strict=True)
    except FileNotFoundError:
        if not create:
            yield None
            return
        raise
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise HomeInstructionError("unsafe_path") from None
        raise
    try:
        home_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        if not create:
            yield None
            return
        raise
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise HomeInstructionError("unsafe_path") from None
        raise
    try:
        yield home_fd
    finally:
        os.close(home_fd)


@contextmanager
def _locked_home(home: Path, *, create: bool) -> Iterator[int]:
    require_off_loop_lock("home instruction")
    with ExitStack() as stack:
        home_fd = stack.enter_context(_open_home(home, create=create))
        if home_fd is None:
            raise HomeInstructionError("resource_not_found")
        try:
            lock_fd = open_session_file(home_fd, LOCK_NAME, os.O_RDWR | os.O_CREAT)
        except SessionError:
            raise HomeInstructionError("unsafe_path") from None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR):
                raise HomeInstructionError("unsafe_path") from None
            raise
        stack.callback(os.close, lock_fd)
        if not flock_with_deadline(lock_fd):
            raise HomeInstructionError("busy")
        yield home_fd


def _read_fd(home_fd: int) -> HomeInstruction | None:
    try:
        raw = read_session_file(
            home_fd, FILENAME, limit=MAX_HOME_INSTRUCTION_BYTES
        )
    except FileNotFoundError:
        return None
    except SessionFileTooLarge:
        raise HomeInstructionError("result_too_large") from None
    except SessionError:
        raise HomeInstructionError("unsafe_path") from None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR):
            raise HomeInstructionError("unsafe_path") from None
        raise
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HomeInstructionError("unsafe_path") from None
    return HomeInstruction(
        raw=raw,
        text=text,
        revision=hashlib.sha256(raw).hexdigest(),
    )


__all__ = [
    "FILENAME",
    "LOCK_NAME",
    "MAX_HOME_INSTRUCTION_BYTES",
    "HomeInstruction",
    "HomeInstructionError",
    "delete",
    "read",
    "read_or_seed_for_composition",
    "validate_document",
    "write",
]
