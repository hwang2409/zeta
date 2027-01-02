"""Pinned session directories and cooperative lifetime leases."""

from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import os
import stat
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, fields
from pathlib import Path
from typing import BinaryIO

from ..locking import (
    RETENTION_HOME_ID,
    domain_authority,
    open_created,
    shape_lock,
)
from ..locking._lease_release import drain_releases
from ..locking.poll import LockPollBackoff
from ..storage_format import (
    StorageFeature,
    WriterLease,
    feature_enabled,
)


class SessionError(ValueError):
    """Raised when a session cannot be accessed safely."""


class SessionFileIntegrityError(SessionError):
    """Raised when a session file is not regular or has another hard link."""


class SessionFileTooLarge(SessionError):
    """Raised when a whole-file read exceeds its byte limit."""


class SessionNotFoundError(SessionError):
    """Raised when the requested session does not exist."""


class SessionIdAmbiguousError(SessionError):
    """Raised when a session id prefix matches more than one session."""

    def __init__(self, message: str, candidates: tuple[str, ...]) -> None:
        super().__init__(message)
        self.candidates = candidates


class SessionFileReplaced(SessionError):
    """Raised when read retries keep opening an unlinked session file."""


class SessionInUseError(SessionError):
    """Raised when an open store or metadata operation prevents deletion."""


class SessionReferenceUnavailable(SessionError):
    """Raised when retention is removing a referenced session."""


_READ_RETRIES = 3
SESSION_REFERENCE_GENERATION = "session-reference-generation"
REFERENCES_DOMAIN = "references"
# A leaf lock: writes can nest this under the destination directory lease.
GENERATION_DOMAIN = "references-generation"


def reservation_path(home: Path, session_id: str) -> Path:
    """Durable reservation marker a deleter writes before removing a session."""
    return home / "session-trash" / "reservations" / f"{session_id}.json"


def quarantine_path(home: Path, session_id: str) -> Path:
    """Directory a deleter moves a session into while removing it."""
    return home / "session-trash" / session_id


@dataclass(frozen=True)
class SessionReferenceAuthority:
    """Proof that one outer publication owns reference admission."""

    gate: SessionReferenceGate
    session_ids: frozenset[str]
    def validate(self, session_ids: tuple[str, ...] | list[str]) -> None:
        self.gate.validate(session_ids)

    def mark_installed(self, session_ids: tuple[str, ...]) -> None:
        if not self.session_ids.issuperset(session_ids):
            raise SessionError("install is outside the owned reference authority")
        self.validate(session_ids)
        if session_ids:
            self.gate.bump_generation()


class SessionReferenceGate:
    """Coordinate all durable session references with retention."""

    def __init__(self, home: Path, lease: WriterLease) -> None:
        self.home = Path(home)
        self.lease = lease

    def _enabled(self) -> bool:
        return feature_enabled(self.lease.observed_epoch, StorageFeature.SESSION_RETENTION)

    @contextmanager
    def _locked(
        self, *, exclusive: bool, unavailable_id: str | None = None,
        timeout: float | None = None, transferable: bool = False,
    ):
        if not self._enabled():
            yield self
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop = False
        else:
            on_loop = True
        if exclusive and on_loop:
            raise SessionError(
                "exclusive session reference authority requested on an asyncio event-loop thread"
            )
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        with ExitStack() as authority:
            try:
                enter = lambda: authority.enter_context(
                    domain_authority(
                        self.home,
                        RETENTION_HOME_ID,
                        REFERENCES_DOMAIN,
                        exclusive=exclusive,
                        nonblocking=on_loop or timeout is not None or transferable,
                        transferable=transferable,
                    )
                )
                if exclusive:
                    enter()
                else:
                    from .session_execution.retention_access import (
                        acquire_after_retention_yield,
                    )

                    acquire_after_retention_yield(
                        self.home,
                        enter,
                        lambda exc: SessionReferenceUnavailable(
                            f"session reference unavailable: {unavailable_id or 'unknown'} is being deleted"
                        ),
                        observed_epoch=self.lease.observed_epoch,
                    )
            except BlockingIOError as exc:
                if timeout is None or on_loop or not _retry_until(enter, timeout):
                    session_id = unavailable_id or "unknown"
                    raise SessionReferenceUnavailable(
                        f"session reference unavailable: {session_id} is being deleted"
                    ) from exc
            except OSError as exc:
                raise SessionError(
                    "session reference authority is unsafe or unavailable"
                ) from exc
            yield self

    @contextmanager
    def _shared(
        self,
        *,
        installed_ids: tuple[str, ...],
        referenced_ids: tuple[str, ...],
    ):
        with self._admit((*installed_ids, *referenced_ids)) as authority:
            authority.mark_installed(installed_ids)
            yield authority

    @contextmanager
    def _admit(self, ids: tuple[str, ...], *, transferable: bool = False):
        with self._locked(
            exclusive=False, unavailable_id=ids[0] if ids else None,
            transferable=transferable,
        ):
            self.validate(ids)
            yield SessionReferenceAuthority(self, frozenset(ids))

    def exclusive(self, *, session_id: str | None = None, timeout: float | None = None):
        return self._locked(exclusive=True, unavailable_id=session_id, timeout=timeout)

    def validate(self, session_ids: tuple[str, ...] | list[str]) -> None:
        if not self._enabled():
            return
        for session_id in session_ids:
            _component(session_id)
            reservation = reservation_path(self.home, session_id)
            quarantined = quarantine_path(self.home, session_id)
            if reservation.exists() or quarantined.exists():
                raise SessionReferenceUnavailable(
                    f"session reference unavailable: {session_id} is being deleted"
                )

    def bump_generation(self) -> int:
        if not self._enabled():
            return 0
        # writers hold the references gate only shared: serialize the
        # read-modify-write so two bumps never write back the same value.
        with domain_authority(
            self.home, RETENTION_HOME_ID, GENERATION_DOMAIN, exclusive=True, leaf=True
        ):
            value = read_reference_generation(self.home)
            if value > 2**63 - 2:
                raise SessionError("session reference generation is out of range")
            value += 1
            path = self.home / SESSION_REFERENCE_GENERATION
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    os.write(fd, f"{value}\n".encode("ascii"))
                    os.fsync(fd)
                finally:
                    os.close(fd)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            directory_fd = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        return value


def _retry_until(enter: Callable[[], object], timeout: float) -> bool:
    """Poll a nonblocking ``enter`` until it succeeds or ``timeout`` passes."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            enter()
            return True
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.01, remaining))


def read_reference_generation(home: Path) -> int:
    """Return the reference generation without touching its admission gate."""
    try:
        fd = os.open(
            Path(home) / SESSION_REFERENCE_GENERATION,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
        )
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise SessionError("session reference generation is unsafe") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SessionError("session reference generation is unsafe")
        raw = os.read(fd, 32).decode("ascii", "replace")
    finally:
        os.close(fd)
    if not raw.endswith("\n") or not raw[:-1].isdigit():
        raise SessionError("session reference generation is malformed")
    return int(raw[:-1])


@contextmanager
def reference_publication(
    home: Path,
    lease: WriterLease,
    *,
    installed_ids: tuple[str, ...] = (),
    referenced_ids: tuple[str, ...] = (),
):
    """Enter reference admission once for one complete public transaction."""
    gate = SessionReferenceGate(home, lease)
    with gate._shared(
        installed_ids=installed_ids,
        referenced_ids=referenced_ids,
    ) as authority:
        yield authority


def copy_session_metadata(target, source) -> None:
    for metadata_field in fields(source):
        if metadata_field.name != "_execution_lease":
            setattr(
                target,
                metadata_field.name,
                copy.deepcopy(getattr(source, metadata_field.name)),
            )


def mutate_session_metadata(
    manager,
    session_id: str,
    update,
    *,
    lock_timeout: float | None,
    execution_lease,
    authority,
    before_release,
):
    updated = None

    def release() -> None:
        if before_release is not None:
            assert updated is not None
            before_release(updated)

    with (
        manager._execution_owner(session_id, execution_lease),
        manager._metadata_lock(
            session_id,
            timeout=lock_timeout,
            authority=authority,
            after_shape=release,
        ) as directory_fd,
    ):
        current = manager._read(session_id, directory_fd=directory_fd)
        updated = update(current)
        manager._write_unlocked(updated, directory_fd=directory_fd)
    assert updated is not None
    return updated


@contextmanager
def session_metadata_lock(
    sessions_dir: Path,
    session_id: str,
    *,
    blocking: bool,
    timeout: float | None,
    authority,
    after_shape: Callable[[], None] | None,
    loop_error: type[SessionError],
):
    if blocking:
        require_off_loop_lock("session metadata", loop_error)
    if timeout is not None:
        poll = LockPollBackoff(timeout, clock=time.monotonic)
        while True:
            with session_metadata_lock(
                sessions_dir,
                session_id,
                blocking=False,
                timeout=None,
                authority=authority,
                after_shape=after_shape,
                loop_error=loop_error,
            ) as directory_fd:
                if directory_fd is not None:
                    yield directory_fd
                    return
            delay = poll.next_delay()
            if delay is None:
                raise SessionError("session metadata lock acquisition timed out")
            time.sleep(delay)
    with (
        authority or nullcontext(),
        session_root(sessions_dir) as root_fd,
        child_directory(root_fd, session_id) as directory_fd,
    ):
        try:
            lock_fd = open_session_file(
                directory_fd, ".meta.lock", os.O_RDWR | os.O_CREAT
            )
        except OSError as exc:
            raise SessionError("session metadata lock could not be opened") from exc
        try:
            try:
                fcntl.flock(
                    lock_fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                )
            except BlockingIOError:
                yield None
                return
            with shape_lock():
                yield directory_fd
            if after_shape is not None:
                after_shape()
        finally:
            os.close(lock_fd)

def require_off_loop_lock(
    kind: str, error: Callable[[str], BaseException] = RuntimeError
) -> None:
    """Reject file-lock acquisition on an asyncio event-loop thread."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise error(f"{kind} lock requested on an asyncio event-loop thread")


def flock_with_deadline(fd: int, seconds: float = 0.25, poll: float = 0.01) -> bool:
    """Take an exclusive flock on ``fd``, polling for at most ``seconds``; False when it stays held."""

    deadline = time.monotonic() + seconds
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll)


@contextmanager
def session_directory(
    root: Path,
    session_id: str,
    *,
    exclusive: bool = False,
    lifetime: bool = False,
):
    """Never create directories; lease the pinned directory inode itself.

    Shared leases cover store lifetimes and metadata mutations. Deletion needs
    an exclusive lease. Closing the descriptors (including on process death)
    releases the lease without leaving a stale lock file. A lifetime lease
    yields no root descriptor: every open store would otherwise pin its parent.
    """
    with ExitStack() as cleanup:
        cleanup.enter_context(nullcontext() if lifetime else shape_lock())
        root_scope = cleanup.enter_context(ExitStack())
        try:
            _component(session_id)
            root_fd = root_scope.enter_context(session_root(root))
            session_fd = cleanup.enter_context(child_directory(root_fd, session_id))
            if exclusive:
                drain_releases()  # a store this process dropped must not refuse deletion
            try:
                from .session_execution.retention_access import (
                    acquire_after_retention_yield,
                    retention_home,
                )

                acquire_after_retention_yield(
                    retention_home(root),
                    lambda: fcntl.flock(
                        session_fd,
                        (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB,
                    ),
                    lambda exc: SessionInUseError(
                        "session is currently open or in use"
                    ),
                )
            except BlockingIOError as exc:
                raise SessionInUseError("session is currently open or in use") from exc
            # A waiter must not operate on an inode that deletion already removed.
            if os.fstat(session_fd).st_nlink == 0:
                raise SessionNotFoundError(f"session {session_id} was not found")
        except FileNotFoundError as exc:
            raise SessionNotFoundError(f"session {session_id} was not found") from exc
        except OSError as exc:
            raise SessionError(
                f"session {session_id} could not be accessed: {exc.strerror}"
            ) from exc
        if lifetime:
            root_scope.close()
            root_fd = None
        # Translate acquisition errors only; preserve the caller's domain errors.
        yield root_fd, session_fd


def _component(name: str) -> None:
    if not name or name in {".", ".."} or "/" in name or "\x00" in name:
        raise SessionError("session filename must be one path component")


@contextmanager
def descend_directory(parent_fd: int, components: tuple[str, ...]):
    with ExitStack() as cleanup:
        directory_fd = parent_fd
        for component in components:
            directory_fd = cleanup.enter_context(child_directory(directory_fd, component))
        yield directory_fd


def _open_child_directory(parent_fd: int, name: str, *, create: bool = False) -> int:
    """Open one validated child without following symbolic links."""
    _component(name)
    if create:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        except FileExistsError:
            pass
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)


@contextmanager
def child_directory(parent_fd: int, name: str, *, create: bool = False):
    """Pin a child without following symbolic links, including during creation."""
    fd = _open_child_directory(parent_fd, name, create=create)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def session_root(path: Path, *, create: bool = False):
    """Resolve nested child-store roots from the first sessions directory."""
    path = path.absolute()
    parts = path.parts
    # The home above sessions is trusted; every component beneath it is not.
    split = parts.index("sessions") if "sessions" in parts else len(parts) - 1
    anchor = Path(*parts[:split])
    if create:
        anchor.mkdir(parents=True, exist_ok=True)
    fd = os.open(anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in parts[split:]:
            child_fd = _open_child_directory(fd, name, create=create)
            parent_fd = fd
            fd = child_fd
            try:
                os.close(parent_fd)
            except OSError:
                try:
                    os.close(parent_fd)
                finally:
                    raise
        yield fd
    finally:
        os.close(fd)


def read_session_file(
    directory_fd: int,
    name: str,
    *,
    limit: int | None = None,
    check: Callable[[os.stat_result], None] | None = None,
) -> bytes:
    """Read a complete published copy, including after exhausted replace retries.

    ``check`` may reject the opened inode before reading any bytes. A bounded
    read rejects both an oversized stat and any excess bytes observed during I/O.
    """
    fd = _open_session_file(directory_fd, name, os.O_RDONLY, whole_read=True)
    try:
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with handle as stream:
        if limit is None and check is None:
            return stream.read()
        info = os.fstat(fd)
        if check is not None:
            check(info)
        if limit is None:
            return stream.read()
        return _read_bounded(stream, name, info.st_size, limit)


def _read_bounded(handle: BinaryIO, name: str, size: int, limit: int) -> bytes:
    if size > limit:
        raise SessionFileTooLarge(f"session file exceeds {limit} bytes: {name}")
    data = handle.read(size + 1)
    if len(data) <= size:
        return data

    # The file grew after fstat. Continue in chunks without allocating the cap.
    chunks = [data]
    total = len(data)
    while total <= limit:
        chunk = handle.read(min(64 * 1024, limit + 1 - total))
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        total += len(chunk)
    raise SessionFileTooLarge(f"session file exceeds {limit} bytes: {name}")


def write_session_file(
    directory_fd: int,
    name: str,
    data: bytes,
    *,
    sync: bool = True,
    sync_directory: bool | None = None,
) -> None:
    """Publish bytes atomically within a pinned directory."""
    if sync_directory is None:
        sync_directory = sync
    with stage_session_file(
        directory_fd, name, data, sync=sync, sync_directory=sync_directory,
    ) as publish:
        publish()


@contextmanager
def stage_session_file(
    directory_fd: int, name: str, data: bytes, *,
    sync: bool = True, sync_directory: bool = True,
) -> Iterator[Callable[[], None]]:
    """Stage privately; call publish once under the caller's fence, or discard on exit."""
    _component(name)
    temporary = f".{name}.{uuid.uuid4().hex}.tmp"
    fd = open_session_file(
        directory_fd, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL
    )
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream as handle:
            handle.write(data)
            handle.flush()
            if sync:
                os.fsync(handle.fileno())

        def publish() -> None:
            os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
            if sync_directory:
                os.fsync(directory_fd)

        yield publish
    finally:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass


def write_session_file_if_absent(
    directory_fd: int, name: str, data: bytes
) -> bool:
    """Atomically publish bytes only when the destination does not exist."""
    _component(name)
    temporary = f".{name}.{uuid.uuid4().hex}.tmp"
    fd = open_session_file(
        directory_fd, temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL
    )
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(
                temporary,
                name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileExistsError:
            return False
        os.fsync(directory_fd)
        return True
    finally:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass


def write_json_file(
    directory_fd: int, name: str, value: object, *, sync: bool = True
) -> None:
    write_session_file(
        directory_fd,
        name,
        (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode(),
        sync=sync,
    )


def unlink_session_file(
    directory_fd: int, name: str, *, sync_missing: bool = False
) -> None:
    """Unlink one session file and durably publish the directory change."""
    _component(name)
    try:
        os.unlink(name, dir_fd=directory_fd)
    except FileNotFoundError:
        if not sync_missing:
            return
    os.fsync(directory_fd)


# Registry records use the same pinned atomic primitive as session metadata.
def atomic_publish_file(
    directory_fd: int, name: str, data: bytes, *, sync_directory: bool = True
) -> None:
    write_session_file(
        directory_fd, name, data, sync_directory=sync_directory
    )


def open_session_file(directory_fd: int, name: str, flags: int) -> int:
    """Open one regular, unshared file without following a link or blocking on a FIFO."""
    return _open_session_file(directory_fd, name, flags, whole_read=False)


def _open_session_file(directory_fd: int, name: str, flags: int, *, whole_read: bool) -> int:
    _component(name)
    for attempt in range(_READ_RETRIES):
        fd = open_created(
            name,
            (flags & ~os.O_TRUNC) | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
            dir_fd=directory_fd,
        )
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise SessionFileIntegrityError(f"session file must be a regular file: {name}")
            if info.st_nlink > 1:
                raise SessionFileIntegrityError(
                    f"session file {name} has link count {info.st_nlink}: "
                    "another hard link to this file exists. "
                    "Remove that copy, never the session's own file."
                )
            if info.st_nlink == 0:
                read_only = flags & os.O_ACCMODE == os.O_RDONLY
                if read_only and attempt + 1 < _READ_RETRIES:
                    os.close(fd)
                    continue
                if whole_read:
                    # Session files are published by atomic replace, so a replaced inode is
                    # one complete earlier version. Linux path lookup can keep returning it
                    # until the writer's rename finishes, however often the open is retried.
                    return fd
                error = f"session file was replaced while opening: {name}"
                if read_only:
                    raise SessionFileReplaced(error)
                raise SessionError(error)
            if flags & os.O_TRUNC:
                os.ftruncate(fd, 0)
            return fd
        except BaseException:
            os.close(fd)
            raise
    raise AssertionError("unreachable")


def regular_file_exists(directory_fd: int, name: str) -> bool:
    """Check for a regular file without following symlinks."""
    _component(name)
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode)


def ensure_private_file(directory_fd: int, name: str, *, read_only: bool) -> None:
    """Set a session file to 0600, creating it only for a writer."""
    flags = os.O_RDONLY if read_only else os.O_RDWR | os.O_CREAT
    fd = open_session_file(directory_fd, name, flags)
    try:
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)


def copy_session_tree(source_fd: int, destination_fd: int) -> None:
    """Copy a tree through pinned descriptors; never follow links in either tree.

    Git runs in private scratch space because it has no no-follow file API.
    Its persistent tree crosses this boundary only as directories and regular,
    unshared files. Remove stale entries without following nested links.
    """
    import shutil

    names = set(os.listdir(source_fd))
    for name in set(os.listdir(destination_fd)) - names:
        info = os.stat(name, dir_fd=destination_fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            shutil.rmtree(name, dir_fd=destination_fd)
        else:
            os.unlink(name, dir_fd=destination_fd)
    for name in names:
        info = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            with (
                child_directory(source_fd, name) as source_child,
                child_directory(destination_fd, name, create=True) as destination_child,
            ):
                copy_session_tree(source_child, destination_child)
        else:
            write_session_file(destination_fd, name, read_session_file(source_fd, name))
