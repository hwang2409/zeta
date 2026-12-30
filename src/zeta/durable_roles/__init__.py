"""Independent durable-role checkpoint; not wired to runtime or any surface.

A caller must authorize the project/role before obtaining a claim and bind each
Permit to the current principal and action. This module neither joins a live
controller nor starts one. Claims are synchronous, off-loop and thread-affine.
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

from ..core.session_execution import OwnerHint, SessionExecutionLease, SessionOwnedError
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
from ._validation import RoleConflict, RoleError, check_id, check_revision
from .lane_commands import (
    CreateLane,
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

__all__ = [
    "LaneMutationAck",
    "RoleBusy",
    "RoleConflict",
    "RoleError",
    "RoleRecord",
    "RoleRef",
    "SwitchAck",
    "claim_role",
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
def claim_role(registry: ProjectRegistry, project_id: str, role_id: str) -> Iterator[_RoleClaim]:
    """Keep one role flock for the entire context; independent contenders fail immediately."""
    require_off_loop_lock("durable role claim", RoleError)
    validate_project_id(project_id)
    check_id(role_id)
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
                claim = _RoleClaim(registry, project_id, role_id, identity, lock_name, lock_fd, writer.home)
                try:
                    yield claim
                finally:
                    claim._active = False
            finally:
                os.close(lock_fd)
        finally:
            with _local_lock:
                _local_claims.remove(key)


class _RoleClaim:
    def __init__(
        self, registry: ProjectRegistry, project_id: str, role_id: str,
        identity: tuple[int, int], lock_name: str, lock_fd: int, home: Path,
    ) -> None:
        self._registry = registry
        self._project_id = project_id
        self._role_id = role_id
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
        with self._registry._project_lock(self._project_id, _DOMAIN, exclusive=exclusive) as fd:
            self._check_claim(fd)
            yield fd, _read_document(fd, self._project_id)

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
        """Adopt or replace exactly expected; retry while its resulting revision is current.

        The target root must already exist. Replacement contains the full set
        of explicit carried refs; this checkpoint has no ref settlement path.
        """
        if expected is not None and (type(expected) is not RoleRecord or expected.role_id != self._role_id):
            raise RoleConflict("invalid expected role")
        previous = expected.current_root if expected else None
        canonical = canonical_refs(refs)
        carried = set(expected.handoff.refs) if expected else set()
        if not carried.issubset(canonical):
            raise RoleConflict("replacement would drop carried references")
        if any(ref.source_root != (previous or new_root) for ref in canonical if ref not in carried):
            raise RoleConflict("new references must belong to the explicit source root")
        next_record = RoleRecord(
            self._role_id, new_root, expected.generation + 1 if expected else 1,
            Handoff(switch_id, previous or new_root, previous, canonical),
            revision=expected.revision + 1 if expected else 1,
            lanes=expected.lanes if expected else (),
        )
        anchors = (previous, new_root) if previous is not None else (new_root,)
        self._check_active()
        # Authorize the request before reading stored state so denied retries
        # cannot distinguish private role mutations from a current replay.
        authorize_roots(anchors, canonical, permit)
        current = self.read()
        if current is not None and current.handoff.switch_id == switch_id:
            if current != next_record:
                raise RoleConflict("role CAS conflict")
            return self._confirm_replay(next_record)
        if current != expected:
            raise RoleConflict("role CAS conflict")

        # Pin originals and take *fresh* execution leases in root order, without
        # holding the project-domain lock. A resident owner is not our owner.
        with open_roots(self._home, self._project_id, anchors, canonical, permit) as fds, ExitStack() as execution:
            leases = []
            for root, root_fd in fds.items():
                try:
                    lease = SessionExecutionLease.acquire(
                        root_fd, session_id=root, owner=OwnerHint("recovery"),
                        require_unowned=True, home=self._home,
                    )
                except SessionOwnedError as exc:
                    raise RoleBusy("role source or target is busy") from exc
                execution.callback(lease.close)
                leases.append(lease)
            resolve_refs(fds, canonical, self._project_id)
            for lease in leases:
                lease.assert_owned()
            with self._document(exclusive=True) as (fd, roles):
                if roles.get(self._role_id) != expected:
                    raise RoleConflict("role CAS conflict")
                self._publish(fd, roles, next_record)
            return _switch_ack(next_record)

    def mutate_lane(
        self,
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
        check_id(lane_id)
        check_revision(expected_revision)
        check_operation_id(operation_id, self._role_id, expected_revision)
        receipt = LaneMutationReceipt(operation_id, intent_hash(lane_id, command))
        transfer = command if isinstance(command, TransferLane) else None
        target_id = transfer.owner_role if transfer is not None else None
        if target_id == self._role_id:
            raise RoleConflict("lane already belongs to this role")
        with self._document(exclusive=False) as (_, roles):
            current = roles.get(self._role_id)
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

        with ExitStack() as claims:
            destination = (
                claims.enter_context(claim_role(self._registry, self._project_id, target.role_id))
                if target is not None else None
            )
            with self._document(exclusive=True) as (fd, roles):
                if destination is not None:
                    destination._check_claim(fd)
                if roles.get(self._role_id) != current or (target is not None and roles.get(target.role_id) != target):
                    raise RoleConflict("role CAS conflict")
                if current.lane_receipt is not None and current.lane_receipt.operation_id == operation_id:
                    if current.lane_receipt != receipt:
                        raise RoleConflict("lane operation intent mismatch")
                    os.fsync(fd)
                    return _lane_ack(current, lane_id, receipt)
                if current.revision != expected_revision or (
                    target is not None and transfer is not None and target.revision != transfer.expected_revision
                ):
                    raise RoleConflict("role CAS conflict")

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
                self._publish(fd, roles, next_record)
                return _lane_ack(next_record, lane_id, receipt)

    def _publish(self, fd: int, roles: dict[str, RoleRecord], record: RoleRecord) -> None:
        roles[self._role_id] = record
        atomic_publish_file(fd, _NAME, encode(self._project_id, roles), sync_directory=True)

    def brief(self, permit: Permit) -> RoleBrief:
        record = self.read()
        if record is None:
            raise RoleError("role does not exist")
        refs = record.handoff.refs
        with open_roots(self._home, self._project_id, (record.current_root,), refs, permit) as fds:
            facts = resolve_refs(fds, refs, self._project_id)
        return render_brief(record, facts)
