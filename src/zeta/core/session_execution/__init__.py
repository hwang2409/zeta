"""Exclusive, epoch-bound ownership for mutable session runtimes."""

from __future__ import annotations

import fcntl
import json
import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from ...locking import execution_lock
from ...storage_format import RegistryLock, WriterLease, drain_releases
from ..checkpoints import ConversationIntegrityError
from ..fsio import write_all
from ..session_files import SessionInUseError, open_session_file
from .retention_access import acquire_after_retention_yield

RUNTIME_LEASE_NAME = "runtime.lease"
OwnerSurface = Literal["tui", "headless", "serve", "child", "recovery"]


def parse_owner_surface(value: object) -> OwnerSurface | None:
    return value if type(value) is str and value in get_args(OwnerSurface) else None


class StaleSessionOwnerError(ConversationIntegrityError):
    """Raised when a released session capability attempts a mutation."""


class SessionOwnedError(SessionInUseError):
    """Raised when another runtime exclusively owns a session."""

    def __init__(
        self,
        session_id: str,
        *,
        owner_surface: str | None = None,
        owner_pid: int | None = None,
        owner_epoch: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.owner_surface = owner_surface
        self.owner_pid = owner_pid
        self.owner_epoch = owner_epoch
        detail = ""
        if owner_surface is not None and owner_pid is not None:
            detail = f" ({owner_surface} pid {owner_pid})"
        elif owner_surface is not None:
            detail = f" ({owner_surface})"
        elif owner_pid is not None:
            detail = f" (pid {owner_pid})"
        super().__init__(
            f"session {session_id} is active in another zeta process{detail}"
        )


@dataclass(frozen=True, slots=True)
class OwnerHint:
    surface: OwnerSurface
    pid: int = field(default_factory=os.getpid)


@dataclass(slots=True)
class _OwnedLease:
    fd: int
    identity: tuple[int, int]
    epoch: str
    pid: int
    refs: int
    state: Literal["owned", "recovery", "releasing"]
    adopted_surface: OwnerSurface | None = None
    mutation_lock: threading.RLock = field(default_factory=threading.RLock)
    active_runtimes: int = 0
    relay_owner: object | None = None
    relay_lock: threading.Lock = field(default_factory=threading.Lock)


_REGISTRY: dict[tuple[int, int], _OwnedLease] = {}
_REGISTRY_LOCK = RegistryLock()


def _read_owner_hint(fd: int) -> tuple[OwnerSurface | None, int | None, str | None]:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 4096)
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, None, None
    if type(value) is not dict:
        return None, None, None
    surface = parse_owner_surface(value.get("surface"))
    pid = value.get("pid")
    epoch = value.get("execution_epoch")
    if type(pid) is not int or pid <= 0:
        pid = None
    if type(epoch) is not str or len(epoch) != 32:
        epoch = None
    return surface, pid, epoch


def session_owner(directory_fd: int) -> tuple[OwnerSurface | None, int] | None:
    """Read the live owner's (surface, pid) hint without taking the execution lock."""

    try:
        fd = open_session_file(directory_fd, RUNTIME_LEASE_NAME, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        surface, pid, _epoch = _read_owner_hint(fd)
    finally:
        os.close(fd)
    if pid is None or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    return surface, pid


def session_owner_status(directory_fd: int) -> tuple[bool, int | None]:
    """Read the diagnostic owner hint without taking the execution lock."""

    owner = session_owner(directory_fd)
    return (False, None) if owner is None else (True, owner[1])


def execution_owner_state(
    directory_fd: int,
) -> Literal["owned", "recovery", "external"] | None:
    """Inspect kernel-backed ownership without trusting a reusable pid."""

    stat = os.fstat(directory_fd)
    identity = (stat.st_dev, stat.st_ino)
    with _REGISTRY_LOCK:
        local = _REGISTRY.get(identity)
        if (
            local is not None
            and local.pid == os.getpid()
            and local.state in {"owned", "recovery"}
        ):
            return local.state
    try:
        fd = open_session_file(directory_fd, RUNTIME_LEASE_NAME, os.O_RDWR)
    except FileNotFoundError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "external"
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def _publish_owner(fd: int, owner: OwnerHint, epoch: str) -> None:
    record = json.dumps(
        {
            "execution_epoch": epoch,
            "pid": owner.pid,
            "process_start": None,
            "surface": owner.surface,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    write_all(fd, record)


class SessionExecutionLease:
    """One capability for a process's exclusive session execution lock."""

    def __init__(self, owned: _OwnedLease, epoch: str) -> None:
        self._owned = owned
        self.epoch = epoch
        self._closed = False
        self._runtime_active = False

    @classmethod
    def acquire(
        cls,
        directory_fd: int,
        *,
        session_id: str,
        owner: OwnerHint,
        recovery: bool = False,
        require_unowned: bool = False,
        home: Path | None = None,
    ) -> SessionExecutionLease:
        """Acquire immediately or raise a typed refusal without mutating the session."""

        # the loop may do non-waiting local file ops; anything that can wait or fsyncs goes off-loop
        drain_releases()  # a lease this process dropped must not refuse its next owner
        stat = os.fstat(directory_fd)
        identity = (stat.st_dev, stat.st_ino)
        with _REGISTRY_LOCK:
            local = _REGISTRY.get(identity)
            if local is not None and local.pid != os.getpid():
                os.close(local.fd)
                del _REGISTRY[identity]
                local = None
            if local is not None:
                if local.state not in {"owned", "recovery"} or require_unowned:
                    raise SessionOwnedError(session_id)
                if local.adopted_surface is not None and owner != OwnerHint(local.adopted_surface, local.pid):
                    raise SessionOwnedError(session_id, owner_surface=local.adopted_surface,
                                            owner_pid=local.pid, owner_epoch=local.epoch)
                local.refs += 1
                return cls(local, local.epoch)
            fd = open_session_file(
                directory_fd,
                RUNTIME_LEASE_NAME,
                os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0),
            )
            os.set_inheritable(fd, False)
            try:
                with execution_lock():
                    acquire_after_retention_yield(
                        home or Path("."),
                        lambda: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB),
                        lambda exc: SessionOwnedError(session_id),
                    )
            except BlockingIOError as exc:
                surface, pid, epoch = _read_owner_hint(fd)
                os.close(fd)
                raise SessionOwnedError(
                    session_id,
                    owner_surface=surface,
                    owner_pid=pid,
                    owner_epoch=epoch,
                ) from exc
            except SessionOwnedError:
                surface, pid, epoch = _read_owner_hint(fd)
                os.close(fd)
                raise SessionOwnedError(
                    session_id,
                    owner_surface=surface,
                    owner_pid=pid,
                    owner_epoch=epoch,
                ) from None
            except BaseException:
                os.close(fd)
                raise
            epoch = uuid.uuid4().hex
            try:
                _publish_owner(fd, owner, epoch)
            except BaseException:
                os.close(fd)
                raise
            owned = _OwnedLease(
                fd=fd,
                identity=identity,
                epoch=epoch,
                pid=os.getpid(),
                refs=1,
                state="recovery" if recovery else "owned",
            )
            _REGISTRY[identity] = owned
            return cls(owned, epoch)

    def handoff(self, directory_fd: int, owner: OwnerHint, commit, send) -> None:
        """Reserve an unused lease, commit its proof, then transfer the description.

        Once reserved, the handoff consumes this lease even if commit or send
        fails. Closing our descriptor must not unlock a child's transferred copy.
        """
        directory = os.fstat(directory_fd)
        with _REGISTRY_LOCK:
            owned = self._owned
            if (owned.identity != (directory.st_dev, directory.st_ino)
                    or self._closed or owned.epoch != self.epoch or _REGISTRY.get(owned.identity) is not owned
                    or owned.refs != 1 or owned.active_runtimes or owned.relay_owner is not None
                    or owned.state != "owned" or owner.surface not in {"headless", "tui"}
                    or owner.pid <= 0 or owner.pid == os.getpid()):
                raise StaleSessionOwnerError("session execution capability cannot be transferred")
            fd = owned.fd

            def prove_current_file():
                try:
                    current = os.stat(RUNTIME_LEASE_NAME, dir_fd=directory_fd, follow_symlinks=False)
                    held = os.fstat(fd)
                except OSError:
                    raise StaleSessionOwnerError("session execution capability cannot be proved") from None
                if not os.path.samestat(held, current) or held.st_nlink != 1:
                    raise StaleSessionOwnerError("session execution capability was replaced")

            prove_current_file()
            self._closed = True
            owned.refs = 0
            owned.state = "releasing"
        try:
            commit(self.epoch)
            prove_current_file()
            _publish_owner(fd, owner, self.epoch)
            os.fsync(fd)
            prove_current_file()
            send(fd)
        finally:
            # A failed send can be ambiguous. Never unlock or reuse a
            # description a child might already hold.
            with _REGISTRY_LOCK:
                owned.fd = -1
                del _REGISTRY[owned.identity]
                os.close(fd)

    @classmethod
    def adopt_handoff(cls, directory_fd: int, fd: int, epoch: str, owner: OwnerHint) -> SessionExecutionLease:
        """Accept a received FD on success; the caller closes it on failure."""
        if owner.pid != os.getpid() or owner.surface not in {"headless", "tui"}:
            raise StaleSessionOwnerError("invalid session handoff owner")
        os.set_inheritable(fd, False)
        info = os.fstat(directory_fd)
        identity = info.st_dev, info.st_ino
        with _REGISTRY_LOCK:
            if identity in _REGISTRY:
                raise StaleSessionOwnerError("session execution capability already exists")
            probe = open_session_file(directory_fd, RUNTIME_LEASE_NAME, os.O_RDWR)
            try:
                if not os.path.samestat(os.fstat(fd), os.fstat(probe)):
                    raise StaleSessionOwnerError("session execution capability has wrong inode")
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise StaleSessionOwnerError("session execution capability was not held")
                # This succeeds only on the exact description holding the lock.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if _read_owner_hint(fd) != (owner.surface, owner.pid, epoch):
                    raise StaleSessionOwnerError("session execution capability has wrong owner")
                if not os.path.samestat(os.fstat(probe), os.stat(RUNTIME_LEASE_NAME, dir_fd=directory_fd,
                                                               follow_symlinks=False)):
                    raise StaleSessionOwnerError("session execution capability was replaced")
                owned = _OwnedLease(fd, identity, epoch, owner.pid, 1, "owned", adopted_surface=owner.surface)
                _REGISTRY[identity] = owned
                return cls(owned, epoch)
            finally:
                os.close(probe)

    @classmethod
    def retain_resident(cls, directory_fd: int) -> SessionExecutionLease | None:
        """Retain this process's resident owner, if one exists."""

        stat = os.fstat(directory_fd)
        identity = (stat.st_dev, stat.st_ino)
        with _REGISTRY_LOCK:
            owned = _REGISTRY.get(identity)
            if (
                owned is None
                or owned.pid != os.getpid()
                or owned.state not in {"owned", "recovery"}
            ):
                return None
            owned.refs += 1
            return cls(owned, owned.epoch)

    @classmethod
    @contextmanager
    def recover(
        cls, directory_fd: int, *, session_id: str, owner: OwnerHint
    ) -> Iterator[SessionExecutionLease | None]:
        """Try to acquire recovery ownership, returning none for a live owner."""

        try:
            lease = cls.acquire(
                directory_fd,
                session_id=session_id,
                owner=owner,
                recovery=True,
            )
        except SessionOwnedError:
            yield None
            return
        try:
            yield lease
        finally:
            lease.close()

    def __deepcopy__(self, memo: dict[int, object]) -> SessionExecutionLease:
        """Metadata snapshots carry this process capability by reference."""

        memo[id(self)] = self
        return self

    def retain(self) -> SessionExecutionLease:
        """Return another capability retaining this exact kernel lock and epoch."""

        self.assert_owned(self.epoch)
        with _REGISTRY_LOCK:
            self._owned.refs += 1
        return type(self)(self._owned, self.epoch)

    def assert_owned(self, epoch: str | None = None) -> None:
        """Fence mutations made by closed, releasing, or replaced capabilities."""

        owned = self._owned
        expected = self.epoch if epoch is None else epoch
        with _REGISTRY_LOCK:
            if (
                self._closed
                or owned.state not in {"owned", "recovery"}
                or expected != owned.epoch
                or _REGISTRY.get(owned.identity) is not owned
            ):
                raise StaleSessionOwnerError("session execution capability is stale")

    def assert_adopted(self, directory_fd: int, surface: OwnerSurface) -> None:
        """Prove this live capability was transferred for the pinned session."""
        self.assert_owned()
        directory = os.fstat(directory_fd)
        with _REGISTRY_LOCK:
            owned = self._owned
            if (self._closed or owned.state != "owned" or owned.pid != os.getpid()
                    or owned.adopted_surface != surface or owned.identity != (directory.st_dev, directory.st_ino)):
                raise StaleSessionOwnerError("session execution capability was not adopted for this session")

    @contextmanager
    def serialize_mutation(self) -> Iterator[None]:
        """Serialize mutations made through capabilities retained by this process."""

        self.assert_owned()
        with execution_lock(), self._owned.mutation_lock:
            self.assert_owned()
            yield

    def claim_relay(self, owner: object) -> bool:
        """Only one of the retained in-process capabilities may own the relay."""
        with self._owned.relay_lock:
            if self._owned.relay_owner is not None:
                return False
            self._owned.relay_owner = owner
            return True

    def release_relay(self, owner: object) -> None:
        with self._owned.relay_lock:
            if self._owned.relay_owner is owner:
                self._owned.relay_owner = None

    def activate_runtime(self) -> None:
        """Mark this retained capability as one active runtime."""

        with self._owned.mutation_lock:
            self.assert_owned()
            if not self._runtime_active:
                self._owned.active_runtimes += 1
                self._runtime_active = True

    @contextmanager
    def resume_runtime(self) -> Iterator[bool]:
        """Compose only for the first runtime, then publish this one as active."""

        with self.serialize_mutation():
            should_compose = self._owned.active_runtimes == 0
            try:
                yield should_compose
            finally:
                self.activate_runtime()

    def close(self) -> None:
        """Release this capability and close the lock after its last retained owner."""

        with _REGISTRY_LOCK:
            if self._closed:
                return
            self._closed = True
            owned = self._owned
            if self._runtime_active:
                owned.active_runtimes -= 1
                self._runtime_active = False
            owned.refs -= 1
            if owned.refs:
                return
            owned.state = "releasing"
            fd = owned.fd
            try:
                os.ftruncate(fd, 0)
            except OSError:
                pass
            fcntl.flock(fd, fcntl.LOCK_UN)
            if _REGISTRY.get(owned.identity) is owned:
                del _REGISTRY[owned.identity]
            owned.fd = -1
        os.close(fd)


class StoreRuntimeLeaseMixin:
    """Expose the store's execution capability to mutation and recovery seams."""

    _runtime_lease: SessionExecutionLease | None

    def _open_execution_lease(
        self,
        directory_fd: int,
        session_id: str,
        execution_lease: SessionExecutionLease | None,
        owner_surface: OwnerSurface,
        recovery_owner: bool,
    ) -> SessionExecutionLease:
        if execution_lease is not None:
            return execution_lease.retain()
        return SessionExecutionLease.acquire(
            directory_fd,
            session_id=session_id,
            owner=OwnerHint(owner_surface),
            recovery=recovery_owner,
            home=self._storage_lease.home,
        )

    @property
    def observed_storage_epoch(self) -> int:
        return self._storage_lease.observed_epoch

    @property
    def execution_lease(self) -> SessionExecutionLease:
        if self._runtime_lease is None:
            raise ConversationIntegrityError("read-only store has no execution lease")
        return self._runtime_lease

    def assert_execution_owner(self) -> None:
        self.execution_lease.assert_owned()

    def activate_runtime_lease(self) -> None:
        self.execution_lease.activate_runtime()

    @contextmanager
    def prompt_resume_lease(self) -> Iterator[bool]:
        with self.execution_lease.resume_runtime() as should_compose:
            yield should_compose

    @contextmanager
    def orphan_recovery_lease(self) -> Iterator[bool]:
        if self._runtime_lease is None:
            raise ConversationIntegrityError("read-only store has no execution lease")
        self._runtime_lease.assert_owned()
        yield self._runtime_lease._owned.state == "recovery"


def close_store_leases(
    runtime_lease: SessionExecutionLease | None,
    directory_lease: ExitStack,
    storage_lease: WriterLease,
) -> None:
    if runtime_lease is not None:
        runtime_lease.close()
    directory_lease.close()
    storage_lease.close()
