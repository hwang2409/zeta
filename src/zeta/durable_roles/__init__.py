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
from .records import (
    MAX_RECORD_BYTES,
    Handoff,
    RoleConflict,
    RoleError,
    RoleRecord,
    RoleRef,
    canonical_refs,
    check_id,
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

__all__ = ["RoleBusy", "RoleConflict", "RoleError", "RoleRecord", "RoleRef", "claim_role"]

_NAME = "durable_roles.json"
_DOMAIN = "durable-roles"
_local_lock = threading.Lock()
_local_claims: set[tuple[int, int, str]] = set()


class RoleBusy(RoleError):
    """A fresh claim or switch cannot take exclusive ownership now."""


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _private_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or stat.S_IMODE(info.st_mode) & 0o077 or info.st_uid != os.geteuid()
    ):
        raise RoleError("unsafe durable role file")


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

    @contextmanager
    def _document(self, *, exclusive: bool) -> Iterator[tuple[int, dict[str, RoleRecord]]]:
        if not self._active or self._owner != (os.getpid(), threading.get_ident()):
            raise RoleConflict("stale role claim")
        with self._registry._project_lock(self._project_id, _DOMAIN, exclusive=exclusive) as fd:
            if _identity(os.fstat(fd)) != self._identity:
                raise RoleConflict("role project changed during claim")
            info = os.stat(self._lock_name, dir_fd=fd, follow_symlinks=False)
            _private_file(info)
            if _identity(info) != self._lock_identity:
                raise RoleConflict("role lock changed during claim")
            try:
                raw = read_session_file(fd, _NAME, limit=MAX_RECORD_BYTES, check=_private_file)
            except FileNotFoundError:
                roles = {}
            except (SessionError, OSError):
                raise RoleError("invalid durable role document") from None
            else:
                roles = decode(self._project_id, raw)
            yield fd, roles

    def read(self) -> RoleRecord | None:
        with self._document(exclusive=False) as (_, roles):
            return roles.get(self._role_id)

    def _confirm_replay(
        self,
        expected: RoleRecord,
        anchors: tuple[str, ...],
        canonical: tuple[RoleRef, ...],
        permit: Permit,
    ) -> RoleRecord:
        authorize_roots(anchors, canonical, permit)
        with self._document(exclusive=True) as (fd, roles):
            if roles.get(self._role_id) != expected:
                raise RoleConflict("role CAS conflict")
            os.fsync(fd)
        return expected

    def switch(
        self,
        *,
        expected: RoleRecord | None,
        switch_id: str,
        new_root: str,
        refs: tuple[RoleRef, ...],
        permit: Permit,
    ) -> RoleRecord:
        """Adopt with expected=None or replace exactly expected; retry the latest switch.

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
        )
        anchors = (previous, new_root) if previous is not None else (new_root,)
        current = self.read()
        if current is not None and current.handoff.switch_id == switch_id:
            if current != next_record:
                raise RoleConflict("role CAS conflict")
            return self._confirm_replay(next_record, anchors, canonical, permit)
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
                roles[self._role_id] = next_record
                atomic_publish_file(fd, _NAME, encode(self._project_id, roles), sync_directory=True)
            return next_record

    def brief(self, permit: Permit) -> RoleBrief:
        record = self.read()
        if record is None:
            raise RoleError("role does not exist")
        refs = record.handoff.refs
        with open_roots(self._home, self._project_id, (record.current_root,), refs, permit) as fds:
            facts = resolve_refs(fds, refs, self._project_id)
        return render_brief(record, facts)
