"""Durable role record and exclusive claim authority.

A caller must authorize the project/role before obtaining a claim and bind each
Permit to the current principal and action. This module does not start or join controllers. Claim operations are
synchronous, off-loop and thread-affine; the lifetime may be closed off-thread
after the caller transfers it to a runtime that performs no further claim operations.
"""

from __future__ import annotations

import fcntl
import os
import stat
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from operator import attrgetter
from pathlib import Path

from ..core.session_execution import (
    OwnerHint,
    OwnerSurface,
    SessionExecutionLease,
    SessionOwnedError,
)
from ..core.session_files import (
    SessionError,
    atomic_publish_file,
    read_session_file,
    require_off_loop_lock,
)
from ..locking import execution_lock, format_lock
from ..project_registry import ProjectRegistry
from ..project_schema import validate_project_id
from ..storage_format import StorageFeature, feature_enabled
from ..watch.effects import WatchEffects
from ..watch.polling import RateLimited
from ._validation import (
    RoleConflict,
    RoleError,
    check_id,
    check_revision,
    resolve_role,
    role_name_id,
)
from .lane_commands import (
    CreateLane,
    EditQueue,
    LaneCommand,
    LanePermit,
    TransferLane,
    intent_hash,
    source_access,
    transition,
)
from .records import (
    MAX_RECORD_BYTES,
    Handoff,
    LaneMutationReceipt,
    RoleRecord,
    RoleRef,
    canonical_refs,
    check_operation_id,
    decode,
    encode,
)
from .references import (
    Permit,
    RoleBrief,
    authorize_roots,
    open_roots,
    render_brief,
    resolve_refs,
)
from .watch_handoff import (
    RoleWatches,
    require_transfer_continuity,
    retired_transfers,
    strict_store,
    watch_refs,
)

__all__ = [
    "LaneConflict",
    "LaneMutationAck",
    "RoleBusy",
    "RoleClaim",
    "RoleConflict",
    "RoleError",
    "RoleRecord",
    "RoleRef",
    "SwitchAck",
    "brief",
    "claim_role",
    "hosting_key",
    "mutate_lane",
    "read_roles",
    "resolve_role",
]

_NAME = "durable_roles.json"
_DOMAIN = "durable-roles"
_local_lock = threading.Lock()
_local_claims: set[tuple[int, int, str]] = set()


class RoleBusy(RoleError):
    """A fresh claim or switch cannot take exclusive ownership now."""


@dataclass(frozen=True, slots=True)
class SwitchAck:
    """Minimal acknowledgement for an authorized role switch or exact replay."""

    role_id: str
    current_root: str
    generation: int
    revision: int
    handoff: Handoff


@dataclass(frozen=True, slots=True)
class LaneMutationAck:
    """Minimal acknowledgement for an authorized lane mutation or exact replay."""

    role_id: str
    lane_id: str
    revision: int
    operation_id: str
    intent_hash: str


def _switch_ack(record: RoleRecord) -> SwitchAck:
    return SwitchAck(
        role_id=record.role_id,
        current_root=record.current_root,
        generation=record.generation,
        revision=record.revision,
        handoff=record.handoff,
    )


def _lane_ack(record: RoleRecord, lane_id: str, receipt: LaneMutationReceipt) -> LaneMutationAck:
    return LaneMutationAck(
        role_id=record.role_id,
        lane_id=lane_id,
        revision=record.revision,
        operation_id=receipt.operation_id,
        intent_hash=receipt.intent_hash,
    )


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _private_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or stat.S_IMODE(info.st_mode) & 0o077 or info.st_uid != os.geteuid()
    ):
        raise RoleError("unsafe durable role file")


def _read_document(fd: int, project_id: str) -> dict[str, RoleRecord]:
    """Read authoritative role records while holding the project role domain lock."""
    try:
        raw = read_session_file(fd, _NAME, limit=MAX_RECORD_BYTES, check=_private_file)
    except FileNotFoundError:
        return {}
    except (SessionError, OSError):
        raise RoleError("invalid durable role document") from None
    return decode(project_id, raw)


@contextmanager
def claim_role(
    registry: ProjectRegistry, project_id: str, role_id: str, *, name: str | None = None,
) -> Iterator[RoleClaim]:
    """Keep one role flock for the entire context; independent contenders fail immediately.

    `name` (from `resolve_role`) is stored when this claim's switch creates or
    names the role.
    """
    require_off_loop_lock("durable role claim", RoleError)
    validate_project_id(project_id)
    check_id(role_id)
    if name is not None and role_name_id(name) != role_id:
        raise RoleError("role name does not match its id")
    lock_name = f".durable-role-{role_id}.lock"
    with ExitStack() as lifetime:
        with format_lock():
            writer = registry._storage_lease.retain()
        lifetime.callback(writer.close)
        # Use the existing named domain protocol. The role document's version
        # gates its own format; the shared role feature epoch is not wired yet.
        if not feature_enabled(writer.observed_epoch, StorageFeature.PROJECT_LOCKS):
            raise RoleError("durable roles require named project locks")
        projects_fd, _ = registry._open_root()
        try:
            directory_fd = registry._validated_project_fd(projects_fd, project_id)
        finally:
            os.close(projects_fd)
        lifetime.callback(os.close, directory_fd)
        identity = _identity(os.fstat(directory_fd))
        key = (*identity, role_id)
        with _local_lock:
            if key in _local_claims:
                raise RoleBusy("role_busy")
            _local_claims.add(key)
        try:
            lock_fd = registry._open_named_lock(directory_fd, lock_name)
            try:
                _private_file(os.fstat(lock_fd))
                try:
                    with execution_lock():
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RoleBusy("role_busy") from exc
                # Never unlink the lock file. Closing releases the kernel claim.
                claim = RoleClaim(registry, project_id, role_id, identity, lock_name, lock_fd, writer.home, name)
                try:
                    yield claim
                finally:
                    claim._active = False
            finally:
                os.close(lock_fd)
        finally:
            with _local_lock:
                _local_claims.remove(key)


class RoleClaim:
    def __init__(
        self, registry: ProjectRegistry, project_id: str, role_id: str,
        identity: tuple[int, int], lock_name: str, lock_fd: int, home: Path, name: str | None = None,
    ) -> None:
        self._registry = registry
        self._project_id = project_id
        self._role_id = role_id
        self._name = name
        self._identity = identity
        self._lock_name = lock_name
        self._lock_identity = _identity(os.fstat(lock_fd))
        self._home = home
        self._owner = (os.getpid(), threading.get_ident())
        self._active = True

    def _check_active(self) -> None:
        if not self._active or self._owner != (os.getpid(), threading.get_ident()):
            raise RoleConflict("stale role claim")

    def _check_claim(self, fd: int) -> None:
        self._check_active()
        if _identity(os.fstat(fd)) != self._identity:
            raise RoleConflict("role project changed during claim")
        info = os.stat(self._lock_name, dir_fd=fd, follow_symlinks=False)
        _private_file(info)
        if _identity(info) != self._lock_identity:
            raise RoleConflict("role lock changed during claim")

    @contextmanager
    def _document(self, *, exclusive: bool) -> Iterator[tuple[int, dict[str, RoleRecord]]]:
        self._check_active()
        with _role_document(self._registry, self._project_id, exclusive=exclusive) as (fd, roles):
            self._check_claim(fd)
            yield fd, roles

    def read(self) -> RoleRecord | None:
        with self._document(exclusive=False) as (_, roles):
            return roles.get(self._role_id)

    def _confirm_replay(self, expected: RoleRecord) -> SwitchAck:
        with self._document(exclusive=True) as (fd, roles):
            if roles.get(self._role_id) != expected:
                raise RoleConflict("role CAS conflict")
            os.fsync(fd)
        return _switch_ack(expected)

    def switch(
        self,
        *,
        expected: RoleRecord | None,
        switch_id: str,
        new_root: str,
        refs: tuple[RoleRef, ...],
        permit: Permit,
    ) -> SwitchAck:
        """Adopt or replace exactly expected without opening a runtime.

        Retry while its resulting revision is current. The target root must
        already exist; bind pins the roots, settles watch transfers and CASes.
        """
        record = self.switch_record(expected, switch_id, new_root, refs)
        self._check_active()
        # Authorize the request before reading stored state so denied retries
        # cannot distinguish private role mutations from a current replay.
        authorize_roots(self.anchors(record), record.handoff.refs, permit)
        current = self.read()
        if current is not None and current.handoff.switch_id == switch_id:
            if current != record:
                raise RoleConflict("role CAS conflict")
            return self._confirm_replay(record)
        if current != expected:
            raise RoleConflict("role CAS conflict")
        with ExitStack() as lifetime:
            self.bind(lifetime, record, permit, surface="recovery", switch_from=(expected,))
        return _switch_ack(record)

    def switch_record(
        self, expected: RoleRecord | None, switch_id: str, new_root: str, refs: tuple[RoleRef, ...],
    ) -> RoleRecord:
        if expected is not None and (type(expected) is not RoleRecord or expected.role_id != self._role_id):
            raise RoleConflict("invalid expected role")
        previous = expected.current_root if expected else None
        canonical = canonical_refs(refs)
        carried = set(expected.handoff.refs) if expected else set()
        # Only an incoming transfer may retire; bind proves it closed under the same CAS.
        if not {ref for ref in carried if ref.kind != "watch_transfer"}.issubset(canonical):
            raise RoleConflict("replacement would drop carried references")
        if any(ref.source_root != (previous or new_root) for ref in canonical if ref not in carried):
            raise RoleConflict("new references must belong to the explicit source root")
        return RoleRecord(
            self._role_id, new_root, expected.generation + 1 if expected else 1,
            Handoff(switch_id, previous or new_root, previous, canonical),
            revision=expected.revision + 1 if expected else 1,
            lanes=expected.lanes if expected else (),
            name=expected.name if expected is not None and expected.name is not None else self._name,
        )

    def bind_successor(
        self, lifetime: ExitStack, switch: tuple[RoleRecord | None, str, tuple[RoleRef, ...]], new_root: str,
        permit: Permit, *, surface: OwnerSurface, watch_effects: WatchEffects | None = None,
    ) -> tuple[RoleRecord, dict[str, SessionExecutionLease]]:
        """Bind the staged successor of `switch` = (expected, switch_id, refs).

        A lane commit that wins the CAS (same generation, new revision) is
        reread and the switch retried with fresh leases, the same switch id and
        the same staged root, at most three times. A changed generation or
        handoff conflicts.
        """
        expected, switch_id, refs = switch
        for _ in range(3):
            record = self.switch_record(expected, switch_id, new_root, refs)
            with ExitStack() as attempt:
                try:
                    leases = self.bind(
                        attempt, record, permit, surface=surface, switch_from=(expected,), watch_effects=watch_effects,
                    )
                except RoleConflict:
                    fresh = self.read()
                    if (
                        expected is None or fresh is None or hosting_key(fresh) != hosting_key(expected)
                        or fresh.revision == expected.revision
                    ):
                        raise
                    expected = fresh
                    continue
                lifetime.enter_context(attempt.pop_all())
                return record, leases
        raise RoleConflict("role CAS conflict")

    @staticmethod
    def anchors(record: RoleRecord) -> tuple[str, ...]:
        return (record.handoff.source_root, record.current_root)

    def bind(
        self, lifetime: ExitStack, record: RoleRecord, permit: Permit, *, surface: OwnerSurface,
        switch_from: tuple[RoleRecord | None] | None = None, watch_effects: WatchEffects | None = None,
    ) -> dict[str, SessionExecutionLease]:
        """Pin the exact generation's roots before CAS; the caller owns all leases.

        A runtime keeps the same stack (including the claim) through activation
        and join. A retry takes fresh leases even if the CAS already committed.
        """
        anchors, refs = self.anchors(record), record.handoff.refs
        if switch_from is not None and record != self.switch_record(
            switch_from[0], record.handoff.switch_id, record.current_root, refs,
        ):
            raise RoleConflict("invalid role successor")
        authorize_roots(anchors, refs, permit)
        current = self.read()
        # Lane commits change only revision and lanes, without the claim. Hosting
        # compares the hosting key, so a concurrent lane commit never fails a
        # plain open and a plain open never republishes (erases) it. A committed
        # switch replay has equal keys and takes the plain path.
        switching = switch_from is not None and hosting_key(current) != hosting_key(record)
        if record.role_id != self._role_id or (
            hosting_key(current) != hosting_key(record) if not switching else (
                hosting_key(current) != hosting_key(switch_from[0])
                or (current is not None and current.revision != switch_from[0].revision)
            )
        ):
            raise RoleConflict("role CAS conflict")
        # The previous anchor is needed for the transition, not for a cold
        # incarnation after commit when no reference retains it.
        owned_roots = anchors if switching else (record.current_root,)
        fds = lifetime.enter_context(open_roots(self._home, self._project_id, owned_roots, refs, permit))
        leases = {}
        child_sources = {ref.source_root for ref in refs if ref.kind == "child"}
        for root, root_fd in fds.items():
            try:
                lease = SessionExecutionLease.acquire(
                    root_fd, session_id=root, owner=OwnerHint(surface),
                    private=True, child_source=root != record.current_root and root in child_sources,
                    home=self._home,
                )
            except SessionOwnedError as exc:
                raise RoleBusy("role source or target is busy") from exc
            lifetime.callback(lease.close)
            leases[root] = lease
        resolve_refs(fds, refs, self._project_id)
        protected = watch_refs(record)
        if protected and (watch_effects is None or watch_effects.resolve_reference is None or current is None):
            raise RoleError("role reference unavailable")
        with ExitStack() as publication:
            if switching and current is not None:
                root = current.current_root
                leases[root].assert_owned()
                try:
                    original = publication.enter_context(strict_store(self._registry._storage_lease, root, fds[root]))
                except (OSError, ValueError):
                    raise RoleBusy("role_busy") from None
                if original.delivery_fold.staged_watch_inputs:
                    raise RoleBusy("role_busy")
                lease = self._registry._storage_lease
                authorize_roots((), retired_transfers(current, record), permit)
                try:
                    require_transfer_continuity(lease, self._project_id, current, record, original)
                    if protected:
                        assert watch_effects is not None
                        watches = RoleWatches(self._project_id, record, permit, watch_effects, lease)
                        publication.enter_context(watches.publish(current, original, fds))
                except (OSError, ValueError, RateLimited, TypeError, RecursionError):
                    raise RoleError("role reference unavailable") from None
            authorize_roots(anchors, refs, permit)
            for lease in leases.values():
                lease.assert_owned()
            with self._document(exclusive=True) as (fd, roles):
                latest = roles.get(self._role_id)
                if switching:
                    if (None if latest is None else latest.revision) != (None if current is None else current.revision):
                        raise RoleConflict("role CAS conflict")
                    _publish(fd, self._project_id, roles, record)
                else:
                    if hosting_key(latest) != hosting_key(current):
                        raise RoleConflict("role CAS conflict")
                    os.fsync(fd)
        return leases


def hosting_key(record: RoleRecord | None) -> tuple[str, str, int, Handoff] | None:
    """What hosting depends on; lane commits never change it."""
    if record is None:
        return None
    return record.role_id, record.current_root, record.generation, record.handoff


@contextmanager
def _role_document(
    registry: ProjectRegistry, project_id: str, *, exclusive: bool,
) -> Iterator[tuple[int, dict[str, RoleRecord]]]:
    """The one claim-free path to the role document: the domain lock, nothing else held under it."""
    require_off_loop_lock("durable role document", RoleError)
    validate_project_id(project_id)
    if not feature_enabled(registry._storage_lease.observed_epoch, StorageFeature.PROJECT_LOCKS):
        raise RoleError("durable roles require named project locks")
    with registry._project_lock(project_id, _DOMAIN, exclusive=exclusive) as fd:
        yield fd, _read_document(fd, project_id)


def read_roles(registry: ProjectRegistry, project_id: str) -> dict[str, RoleRecord]:
    """A snapshot of every role in the project; no claim. Call off-loop."""
    with _role_document(registry, project_id, exclusive=False) as (_, roles):
        return roles


def _publish(fd: int, project_id: str, roles: dict[str, RoleRecord], record: RoleRecord) -> None:
    roles[record.role_id] = record
    atomic_publish_file(fd, _NAME, encode(project_id, roles), sync_directory=True)


class LaneConflict(RoleConflict):
    """A full-replacement intent lost its CAS. It is never retried; this carries the fresh state."""

    def __init__(self, revision: int, queue: tuple[str, ...] | None) -> None:
        super().__init__("role CAS conflict")
        self.revision = revision
        self.queue = queue


def mutate_lane(
    registry: ProjectRegistry,
    project_id: str,
    role_id: str,
    *,
    lane_id: str,
    expected_revision: int,
    operation_id: str,
    command: LaneCommand,
    permit: LanePermit,
) -> LaneMutationAck:
    """Commit one typed lane intent, or acknowledge the latest matching retry.

    Use <role-id>:<expected-revision>:<32 lowercase hex nonce> and retain
    the exact request for retries. Every accepted intent consumes a
    revision, even if its state transition is a no-op. Once the role has
    changed again, retrying an older operation conflicts. This returns a
    minimal acknowledgement, never a full role snapshot or permission to
    replay effects. A transfer atomically updates both roles and
    acknowledges the source role revision.

    The trusted adapter must authorize the exact command, resolve ticket
    IDs, and verify any worktree, spawn or stopped/finish facts at their
    existing owners before permitting the intent. A typed fact alone is
    not proof. The role store performs no execution or original record I/O.
    """
    check_id(role_id)
    check_id(lane_id)
    check_revision(expected_revision)
    check_operation_id(operation_id, role_id, expected_revision)
    receipt = LaneMutationReceipt(operation_id, intent_hash(lane_id, command))
    transfer = command if isinstance(command, TransferLane) else None
    target_id = transfer.owner_role if transfer is not None else None
    if target_id == role_id:
        raise RoleConflict("lane already belongs to this role")
    with _role_document(registry, project_id, exclusive=False) as (_, roles):
        current = roles.get(role_id)
        target = roles.get(target_id) if target_id is not None else None
    if current is None or (target_id is not None and target is None):
        raise RoleError("lane role unavailable")
    access = [(current, current.current_root, None)]
    if target is not None:
        access.append((target, target.current_root, None))
    source = source_access(command)
    if source is not None:
        root, ref = source
        if root != current.current_root:
            access.append((current, root, None))
        if ref is not None:
            access.append((current, root, ref))
    if any(permit(role.role_id, lane_id, command, root, ref) is not True for role, root, ref in access):
        raise RoleError("lane mutation unavailable")

    # Claim-free: the domain lock and the revision CAS are the only authority.
    # A transfer CASes and publishes both roles under this one exclusive lock.
    with _role_document(registry, project_id, exclusive=True) as (fd, roles):
        latest = roles.get(role_id)
        if latest != current or (target is not None and roles.get(target.role_id) != target):
            raise _lane_conflict(command, latest, lane_id)
        if current.lane_receipt is not None and current.lane_receipt.operation_id == operation_id:
            if current.lane_receipt != receipt:
                raise RoleConflict("lane operation intent mismatch")
            os.fsync(fd)
            return _lane_ack(current, lane_id, receipt)
        if current.revision != expected_revision or (
            target is not None and transfer is not None and target.revision != transfer.expected_revision
        ):
            raise _lane_conflict(command, current, lane_id)

        lanes = {lane.lane_id: lane for lane in current.lanes}
        lane = lanes.get(lane_id)
        if isinstance(command, CreateLane):
            if lane is not None or command.lane.lane_id != lane_id or command.lane.owner_role != current.role_id:
                raise RoleConflict("invalid new lane identity or owner")
            lane = command.lane
        else:
            if lane is None:
                raise RoleConflict("lane is not owned by this role")
            lane = transition(lane, command, current.current_root)
        if target is not None:
            del lanes[lane_id]
            roles[target.role_id] = replace(
                target, revision=target.revision + 1,
                lanes=tuple(sorted((*target.lanes, lane), key=attrgetter("lane_id"))), lane_receipt=None,
            )
        else:
            lanes[lane_id] = lane
        next_record = replace(
            current, revision=current.revision + 1,
            lanes=tuple(lanes[key] for key in sorted(lanes)), lane_receipt=receipt,
        )
        _publish(fd, project_id, roles, next_record)
        return _lane_ack(next_record, lane_id, receipt)


def _lane_conflict(command: LaneCommand, latest: RoleRecord | None, lane_id: str) -> RoleConflict:
    if not isinstance(command, EditQueue) or latest is None:
        return RoleConflict("role CAS conflict")
    lane = next((lane for lane in latest.lanes if lane.lane_id == lane_id), None)
    return LaneConflict(latest.revision, None if lane is None else lane.queue)


def brief(registry: ProjectRegistry, project_id: str, role_id: str, permit: Permit) -> RoleBrief:
    """Render a bounded role brief from the original records; no claim. Call off-loop."""
    check_id(role_id)
    record = read_roles(registry, project_id).get(role_id)
    if record is None:
        raise RoleError("role does not exist")
    refs = record.handoff.refs
    with open_roots(registry._storage_lease.home, project_id, (record.current_root,), refs, permit) as fds:
        facts = resolve_refs(fds, refs, project_id)
    return render_brief(record, facts)
