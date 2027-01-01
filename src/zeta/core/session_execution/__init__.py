"""Exclusive, epoch-bound ownership for mutable session runtimes."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ...locking import execution_lock
from ...locking._lease_release import RegistryLock, drain_releases
from ...storage_format import WriterLease
from ..checkpoints import ConversationIntegrityError
from ..fsio import write_all
from ..session_files import SessionError, SessionInUseError, open_session_file
from . import lifetime
from .retention_access import acquire_after_retention_yield

RUNTIME_LEASE_NAME = "runtime.lease"
# An off-loop opener waits this long for a history refill to release a closed
# session; it is sized above the largest measured refill (~2.5 s per 120 MB).
_REFILL_WAIT = 15.0
_REFILL_POLL = 0.02
RUNTIME_FILES = (RUNTIME_LEASE_NAME, lifetime.RUNTIME_LIFETIME_NAME, lifetime.RUNTIME_LIFETIME_STAGE)
OwnerSurface = Literal["tui", "headless", "serve", "child", "recovery"]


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
        owner_refill: bool = False,
    ) -> None:
        self.session_id = session_id
        self.owner_surface = owner_surface
        self.owner_pid = owner_pid
        self.owner_epoch = owner_epoch
        self.owner_refill = owner_refill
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
    # A history-index refill of a closed session: a transient owner that
    # off-loop openers wait out instead of reporting the session as active.
    refill: bool = False


@dataclass(slots=True)
class _OwnedLease:
    fd: int
    identity: tuple[int, int]
    epoch: str
    pid: int
    refs: int
    state: Literal["owned", "recovery", "releasing"]
    exclusive: bool
    surface: OwnerSurface = "tui"
    mutation_lock: threading.RLock = field(default_factory=threading.RLock)
    active_runtimes: int = 0
    lifetime_fd: int | None = None
    relay_owner: object | None = None
    relay_lock: threading.Lock = field(default_factory=threading.Lock)
    refill: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionLeaseProbe:
    """Result of observing the lifetime of an exact active root owner."""

    live: bool
    state: Literal["owned", "external"] | None = None
    surface: OwnerSurface | None = None
    epoch: str | None = None


_REGISTRY: dict[tuple[int, int], _OwnedLease] = {}
_REGISTRY_LOCK = RegistryLock()


def _read_owner_record(fd: int) -> dict | None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 4096)
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if type(value) is dict else None


def _refill_epoch(fd: int) -> str | None:
    """The record's epoch when it names a history refill, else None."""
    value = _read_owner_record(fd)
    if value is None or value.get("refill") is not True:
        return None
    epoch = value.get("execution_epoch")
    return epoch if type(epoch) is str else None


def _read_owner_hint(fd: int) -> tuple[OwnerSurface | None, int | None, str | None]:
    value = _read_owner_record(fd)
    if value is None:
        return None, None, None
    surface = value.get("surface")
    pid = value.get("pid")
    epoch = value.get("execution_epoch")
    if surface not in {"tui", "headless", "serve", "child", "recovery"}:
        surface = None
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
    """Inspect kernel-backed ownership without trusting a reusable pid.

    The probe takes a shared lock: only an owner's exclusive lock refuses it,
    so overlapping observers never see each other as an external owner.
    """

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
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return "external"
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def live_execution_owner_state(
    directory_fd: int,
) -> Literal["owned", "recovery", "external"] | None:
    """``execution_owner_state`` for liveness: a history refill is not live.

    A refill holds the lease of a closed session for a few seconds; a caller
    that decides whether the session's owner will handle work treats it as
    closed (and its lease acquisition waits the refill out).
    """

    state = execution_owner_state(directory_fd)
    if state is None:
        return None
    stat = os.fstat(directory_fd)
    with _REGISTRY_LOCK:
        local = _REGISTRY.get((stat.st_dev, stat.st_ino))
        if local is not None and local.pid == os.getpid():
            return None if local.refill else state
    try:
        fd = open_session_file(directory_fd, RUNTIME_LEASE_NAME, os.O_RDONLY)
    except FileNotFoundError:
        return state
    try:
        return None if _refill_epoch(fd) is not None else state
    finally:
        os.close(fd)


def _active_root(owned: _OwnedLease, expected_epoch: str | None) -> bool:
    return (
        owned.state == "owned"
        and owned.active_runtimes > 0
        and owned.surface in {"tui", "serve", "headless"}
        and (expected_epoch is None or owned.epoch == expected_epoch)
    )


def publish_runtime_lifetime(directory_fd: int, *, epoch: str, surface: OwnerSurface) -> bool:
    """Off-loop: publish proof only for this process's activated, exact root lease."""
    info = os.fstat(directory_fd)
    identity = (info.st_dev, info.st_ino)
    with lifetime.marker_guard(identity):
        with _REGISTRY_LOCK:
            local = _REGISTRY.get(identity)
            if (local is None or local.pid != os.getpid()
                    or local.surface != surface or not _active_root(local, epoch)):
                return False
            if local.lifetime_fd is not None:
                return True
            # Pin the writer flock during publication, even if the last runtime
            # closes. A later process must not race this publisher or its stage.
            local.refs += 1
        marker_fd = None
        try:
            marker_fd = lifetime.publish(directory_fd, epoch, surface)
            with _REGISTRY_LOCK:
                if not _active_root(local, epoch):
                    return False
                local.lifetime_fd, marker_fd = marker_fd, None
            return True
        finally:
            try:
                if marker_fd is not None:
                    os.close(marker_fd)
            finally:
                _release_reference(local)


def probe_runtime_execution_lease(
    directory_fd: int, *, expected_epoch: str | None = None
) -> ExecutionLeaseProbe:
    """Off-loop: check exact root liveness without competing for runtime.lease."""
    info = os.fstat(directory_fd)
    identity = (info.st_dev, info.st_ino)
    with lifetime.marker_guard(identity):
        # POSIX record locks are process-owned; closing any fd for our own
        # marker inode would release its lock. Check local ownership and pin
        # the external marker before a local publisher can expose a new inode.
        with _REGISTRY_LOCK:
            local = _REGISTRY.get(identity)
            if local is not None and local.pid == os.getpid():
                if _active_root(local, expected_epoch):
                    return ExecutionLeaseProbe(True, "owned", local.surface, local.epoch)
                return ExecutionLeaseProbe(False)
        try:
            fd = lifetime.open_marker(directory_fd)
        except (OSError, SessionError):
            return ExecutionLeaseProbe(False)
    # Local publication always uses a fresh inode, so a parked F_GETLK or
    # the subsequent close cannot affect that publication or delay resume.
    try:
        proof = lifetime.probe(fd, expected_epoch)
    except (OSError, UnicodeError):
        proof = None
    if proof is not None:
        epoch, surface = proof
        if surface in ("tui", "serve", "headless"):
            return ExecutionLeaseProbe(True, "external", surface, epoch)
    return ExecutionLeaseProbe(False)


def _publish_owner(fd: int, owner: OwnerHint, epoch: str) -> None:
    fields: dict[str, object] = {
        "execution_epoch": epoch,
        "pid": owner.pid,
        "process_start": None,
        "surface": owner.surface,
    }
    if owner.refill:
        fields["refill"] = True
    record = json.dumps(
        fields,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    write_all(fd, record)


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _wait_for_refill(directory_fd: int, epoch: str | None, deadline: float) -> None:
    """Poll, without locking, until the refill's record is gone or the deadline."""

    while True:
        time.sleep(_REFILL_POLL)
        if epoch is None or time.monotonic() >= deadline:
            return
        try:
            fd = open_session_file(directory_fd, RUNTIME_LEASE_NAME, os.O_RDONLY)
        except FileNotFoundError:
            return
        try:
            if _refill_epoch(fd) != epoch:
                return
        finally:
            os.close(fd)


def _release_reference(owned: _OwnedLease) -> None:
    with _REGISTRY_LOCK:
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
        """Acquire immediately or raise a typed refusal without mutating the session.

        ``require_unowned`` also prevents other local callers from sharing the
        lease (a history refill excepted: a real owner here takes it over).

        A history refill of a closed session is the one owner an off-loop
        caller waits for (up to ``_REFILL_WAIT``): the session is closed, so a
        refusal would be a false "active" report. On-loop callers and every
        other owner keep the immediate refusal.
        """

        deadline: float | None = None
        refill_epoch: str | None = None
        while True:
            try:
                return cls._acquire_now(
                    directory_fd,
                    session_id=session_id,
                    owner=owner,
                    recovery=recovery,
                    require_unowned=require_unowned,
                    home=home,
                )
            except SessionOwnedError as exc:
                if owner.refill or _on_loop():
                    raise  # a refill never waits, and the loop never blocks
                if exc.owner_refill:
                    refill_epoch = exc.owner_epoch
                elif refill_epoch is not None and exc.owner_surface is None:
                    # a refill truncates its record before it unlocks: one
                    # empty refusal right after it is that refill ending.
                    refill_epoch = None
                else:
                    raise
                now = time.monotonic()
                if deadline is None:
                    deadline = now + _REFILL_WAIT
                if now >= deadline:
                    raise
                _wait_for_refill(directory_fd, refill_epoch, deadline)

    @classmethod
    def _acquire_now(
        cls,
        directory_fd: int,
        *,
        session_id: str,
        owner: OwnerHint,
        recovery: bool,
        require_unowned: bool,
        home: Path | None,
    ) -> SessionExecutionLease:
        # the loop may do non-waiting local file ops; anything that can wait or fsyncs goes off-loop
        drain_releases()  # a lease this process dropped must not refuse its next owner
        stat = os.fstat(directory_fd)
        identity = (stat.st_dev, stat.st_ino)
        with ExitStack() as inherited, _REGISTRY_LOCK:
            local = _REGISTRY.get(identity)
            if local is not None and local.pid != os.getpid():
                os.close(local.fd)
                if local.lifetime_fd is not None:
                    inherited.callback(os.close, local.lifetime_fd)
                del _REGISTRY[identity]
                local = None
            if local is not None:
                if local.state not in {"owned", "recovery"} or local.exclusive or require_unowned:
                    raise SessionOwnedError(
                        session_id,
                        owner_epoch=local.epoch if local.refill else None,
                        owner_refill=local.refill,
                    )
                if local.refill:
                    # a real owner in this process takes over the refill's lock:
                    # from now on other openers must see a normal owner.
                    _publish_owner(local.fd, owner, local.epoch)
                    local.refill = False
                    local.surface = owner.surface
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
                    if owner.refill:
                        # background work: refuse at once, never make a planner yield
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    else:
                        acquire_after_retention_yield(
                            home or Path("."),
                            lambda: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB),
                            lambda exc: SessionOwnedError(session_id),
                        )
            except BlockingIOError as exc:
                surface, pid, epoch = _read_owner_hint(fd)
                refill = _refill_epoch(fd) is not None
                os.close(fd)
                raise SessionOwnedError(
                    session_id,
                    owner_surface=surface,
                    owner_pid=pid,
                    owner_epoch=epoch,
                    owner_refill=refill,
                ) from exc
            except SessionOwnedError:
                surface, pid, epoch = _read_owner_hint(fd)
                refill = _refill_epoch(fd) is not None
                os.close(fd)
                raise SessionOwnedError(
                    session_id,
                    owner_surface=surface,
                    owner_pid=pid,
                    owner_epoch=epoch,
                    owner_refill=refill,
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
                # a refill is never exclusive: a real owner here takes it over
                exclusive=require_unowned and not owner.refill,
                surface=owner.surface,
                refill=owner.refill,
            )
            _REGISTRY[identity] = owned
            return cls(owned, epoch)

    @classmethod
    def retain_resident(cls, directory_fd: int) -> SessionExecutionLease | None:
        """Retain this process's shareable resident owner, if one exists."""

        stat = os.fstat(directory_fd)
        identity = (stat.st_dev, stat.st_ino)
        with _REGISTRY_LOCK:
            owned = _REGISTRY.get(identity)
            if (
                owned is None
                or owned.pid != os.getpid()
                or owned.exclusive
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

    @property
    def owner_surface(self) -> OwnerSurface:
        return self._owned.surface

    @property
    def is_active_owned(self) -> bool:
        """Whether this capability holds a live, activated, non-recovery lease."""

        owned = self._owned
        with _REGISTRY_LOCK:
            return (
                not self._closed
                and owned.pid == os.getpid()
                and owned.state == "owned"
                and owned.active_runtimes > 0
                and self.epoch == owned.epoch
                and _REGISTRY.get(owned.identity) is owned
            )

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
            with _REGISTRY_LOCK:
                if not self._runtime_active and not self._closed:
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
            marker_fd = None
            if not owned.active_runtimes:
                marker_fd, owned.lifetime_fd = owned.lifetime_fd, None
        # The reference still pins the writer (and keeps probes from opening
        # this inode) until the detached marker fd is closed. No marker guard
        # is needed: any concurrent publication uses a different inode.
        try:
            if marker_fd is not None:
                os.close(marker_fd)
        finally:
            _release_reference(owned)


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
