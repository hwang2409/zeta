"""Offline removal of pasted OAuth callbacks from stored session text."""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO

from ..._unix_permissions import Absent, private_dir
from ...input_redaction import redact_oauth_callbacks
from ...locking._lease_release import drain_releases
from ...storage_format import (
    _LOCK,
    StorageFormatError,
    _read_manifest,
    writer_epoch,
)
from ..checkpoints import ConversationEntry, load_session_json
from ..session_execution import RUNTIME_LEASE_NAME
from ..session_files import open_session_file
from ._log import SCHEMA
from .eviction_view import _deflate, _inflate

# Only product-owned session shapes, never arbitrary files or credential stores.
_JSON_FILES = {"meta.json", "session_state.json", "agent_lifecycle.json"}
_ROOT_ID = re.compile(r"[0-9a-f]{32}\Z")
_CHILD_ID = re.compile(r"[0-9]+\Z")
_PROJECT_ID = re.compile(r"p_[0-9a-f]{32}\Z")
_HISTORY_CACHE = re.compile(r"history-index\.sqlite3(?:\.rebuild)?(?:-(?:wal|shm|journal))?\Z")
_PROJECT_CACHE = re.compile(
    r"(?:\.?transcript-index-v\d+\.sqlite3(?:\.(?:rebuild|dirty))?"
    r"|\.transcript-index\.[\w-]+\.sqlite3)(?:-(?:wal|shm|journal))?\Z"
)
_PROJECT_LOCK = re.compile(r"\.transcript-index-v\d+\.sqlite3\.lock\Z")
_MAX_RECORD = 128 * 1024 * 1024


class SessionScrubError(ValueError):
    """The stored home could not be completely scrubbed."""


def scrub_sessions(home: Path) -> int:
    """Return the number of rewritten files, or fail without exposing source data.

    Exclusive home ownership covers cooperative writers. Also hold each store's
    directory and existing runtime lease, and each project's existing index locks.
    A failure can leave earlier files scrubbed; a retry needs no backup or journal.
    """
    stage = "opening the home"
    try:
        with (
            _offline_maintenance(home) as home_fd,
            _directory(home_fd, "sessions", optional=True) as sessions,
        ):
            stage = "checking session ownership"
            _require_no_quarantined_sessions(home_fd)
            # Refuse unsafe sources/owners before invalidating even a cache.
            for _ in _sessions(sessions, _check_store):
                pass
            stage = "invalidating project indexes"
            with _invalidate_projects(home_fd):
                stage = "rewriting session files"
                return sum(_sessions(sessions, _scrub_store))
    except SessionScrubError:
        raise
    except BlockingIOError:
        raise SessionScrubError(f"home is in use while {stage}; stop all zeta writers and retry") from None
    except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        raise SessionScrubError(
            f"scrub stopped while {stage}: incompatible, unsafe, or unreadable storage; "
            "some files may already be scrubbed"
        ) from None


@contextmanager
def _offline_maintenance(home: Path) -> Iterator[int]:
    """Pin an existing compatible home and exclude all storage writers."""
    drain_releases()
    directory = private_dir(home.absolute(), create=False)
    if isinstance(directory, Absent):
        raise StorageFormatError("stored-format home is missing")
    with directory:
        fd = os.open(_LOCK, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory.fd)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.geteuid() or info.st_mode & 0o077
            ):
                raise StorageFormatError("stored-format lock is not private")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if _read_manifest(home, directory.fd) > writer_epoch():
                raise StorageFormatError("stored format is newer than this writer")
            yield directory.fd
        finally:
            os.close(fd)


def _require_no_quarantined_sessions(home_fd: int) -> None:
    # Retention owns quarantined generations and their recorded fingerprints.
    with _directory(home_fd, "session-trash", optional=True) as trash:
        if trash is not None and any(_ROOT_ID.fullmatch(name) for name in os.listdir(trash)):
            raise SessionScrubError("finish pending session retention before scrubbing")


def _private(info: os.stat_result) -> None:
    if info.st_uid != os.geteuid() or info.st_mode & 0o022 or not info.st_nlink:
        raise ValueError("unsafe storage ownership")


def _fingerprint(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _check_named(directory: int, name: str, expected: os.stat_result) -> None:
    current = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if _fingerprint(current) != _fingerprint(expected):
        raise ValueError("scrub source changed")


@contextmanager
def _file(directory: int, name: str, *, optional: bool = False, flags: int = os.O_RDONLY) -> Iterator[int | None]:
    try:
        fd = open_session_file(directory, name, flags)
    except FileNotFoundError:
        if not optional:
            raise
        yield None
        return
    try:
        _private(os.fstat(fd))
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _directory(parent: int, name: str, *, optional: bool = False) -> Iterator[int | None]:
    # A missing child is optional only at acquisition, not inside the operation.
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    except FileNotFoundError:
        if not optional:
            raise
        yield None
        return
    try:
        info = os.fstat(fd)
        _private(info)
        current = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("scrub directory changed")
        yield fd
    finally:
        os.close(fd)


def _lock(fd: int) -> None:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _sessions(root: int | None, visit: Callable[[int], int], *, child: bool = False) -> Iterator[int]:
    if root is None:
        return
    for name in sorted(os.listdir(root)):
        if name.startswith(".") or (child and not _CHILD_ID.fullmatch(name)):
            # Ignore private staging, as normal session enumeration does.
            continue
        with _directory(root, name) as directory:
            assert directory is not None
            _lock(directory)
            with _file(directory, RUNTIME_LEASE_NAME, optional=True, flags=os.O_RDWR) as execution:
                if execution is not None:
                    _lock(execution)
                yield visit(directory)
                with _directory(directory, "agents", optional=True) as agents:
                    yield from _sessions(agents, visit, child=True)


def _check_store(directory: int) -> int:
    for name in os.listdir(directory):
        # Recovery evidence is immutable and hash-linked. Refuse rather than
        # silently leave an unsanitized copy or invalidate recovery receipts.
        if name.startswith(("conversation.quarantine.", "conversation.recovery.")):
            raise SessionScrubError("scrub refused: home has retained transcript recovery evidence")
        if name in _JSON_FILES or name in {"draft", "conversation.jsonl"} or _HISTORY_CACHE.fullmatch(name):
            with _file(directory, name):
                pass
    return 0


@contextmanager
def _invalidate_projects(home_fd: int) -> Iterator[None]:
    with _directory(home_fd, "projects", optional=True) as projects, ExitStack() as pins:
        directories = []
        for project in sorted(os.listdir(projects)) if projects is not None else ():
            if not _PROJECT_ID.fullmatch(project):
                continue
            directory = pins.enter_context(_directory(projects, project))
            assert directory is not None
            names = os.listdir(directory)
            if not any(_PROJECT_CACHE.fullmatch(name) for name in names):
                continue
            for name in sorted(names):
                if _PROJECT_LOCK.fullmatch(name):
                    fd = pins.enter_context(_file(directory, name, flags=os.O_RDWR))
                    assert fd is not None
                    _lock(fd)
            directories.append(directory)
        for directory in directories:
            _drop_caches(directory, _PROJECT_CACHE)
        yield


def _drop_caches(directory: int, pattern: re.Pattern[str]) -> None:
    changed = False
    for name in os.listdir(directory):
        if pattern.fullmatch(name):
            with _file(directory, name) as fd:
                assert fd is not None
                _check_named(directory, name, os.fstat(fd))
                os.unlink(name, dir_fd=directory)
                changed = True
    if changed:
        os.fsync(directory)


def _scrub_store(directory: int) -> int:
    # Remove derived copies first, so an interrupted rewrite cannot leave an
    # apparently usable index pointed at a newly sanitized transcript.
    _drop_caches(directory, _HISTORY_CACHE)
    return sum(
        _rewrite(directory, name)
        for name in ("conversation.jsonl", "draft", *sorted(_JSON_FILES))
    )


def _redact(value):
    if isinstance(value, str):
        return redact_oauth_callbacks(value)
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, dict):
        if any(redact_oauth_callbacks(key) != key for key in value):
            raise ValueError("callback in a stored key")
        return {key: _redact(item) for key, item in value.items()}
    return value


def _records(stream: BinaryIO, name: str) -> Iterator[tuple[bytes, bytes]]:
    if name != "conversation.jsonl":
        before = stream.read(_MAX_RECORD + 1)
        if len(before) > _MAX_RECORD:
            raise ValueError("oversized session document")
        if name == "draft":
            try:
                value = load_session_json(before)
            except ValueError as exc:
                if not isinstance(exc.__cause__, json.JSONDecodeError):
                    raise
                text = before.decode("utf-8")
                yield before, redact_oauth_callbacks(text).encode("utf-8")
                return
        else:
            value = load_session_json(before)
        if not isinstance(value, dict):
            raise ValueError("unrecognized session document")
        updated = _redact(value)
        yield before, before if updated == value else _encode(updated)
        return
    first = True
    while before := stream.readline(_MAX_RECORD + 1):
        if len(before) > _MAX_RECORD or not before.endswith(b"\n"):
            raise ValueError("oversized or incomplete transcript row")
        value = load_session_json(before)
        if not isinstance(value, dict):
            raise TypeError("unrecognized transcript row")
        if first:
            first = False
            header = value.get("data")
            if value.get("type") != "header" or not isinstance(header, dict) or header.get("schema") != SCHEMA:
                raise ValueError("unsupported transcript header")
            yield before, before
            continue
        entry = ConversationEntry.from_dict(value)
        updated = {**value, "data": _redact(value["data"])}
        if entry.type == "compaction" and "view_zlib" in entry.data:
            items = _inflate(entry.data["view_zlib"])
            if items is None:
                raise ValueError("unreadable compressed transcript view")
            cleaned = _redact(items)
            if cleaned != items:
                updated["data"]["view_zlib"] = _deflate(cleaned)
        yield before, before if updated == value else _encode(updated)


def _encode(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")


def _rewrite(directory: int, name: str) -> bool:
    with _file(directory, name, optional=True) as fd:
        if fd is None:
            return False
        original = os.fstat(fd)
        with os.fdopen(fd, "rb", closefd=False) as source:
            # Don't create a second file for unchanged sources. Scan through EOF
            # so malformed documents refuse before staging any replacement.
            changed = False
            for before, after in _records(source, name):
                changed |= before != after
            if not changed:
                return False
            source.seek(0)
            temporary = f".oauth-scrub-{secrets.token_hex(16)}.tmp"
            target_fd = open_session_file(directory, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            staged = os.fstat(target_fd)
            staging_identity = (staged.st_dev, staged.st_ino)
            try:
                with os.fdopen(target_fd, "wb") as target:
                    os.fchmod(target.fileno(), 0o600)
                    for _, after in _records(source, name):
                        target.write(after)
                    target.flush()
                    os.fsync(target.fileno())
                    _check_named(directory, temporary, os.fstat(target.fileno()))
                    _check_named(directory, name, original)
                    os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
                    os.fsync(directory)
            finally:
                try:
                    current = os.stat(temporary, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    if (current.st_dev, current.st_ino) == staging_identity:
                        os.unlink(temporary, dir_fd=directory)
            return True
