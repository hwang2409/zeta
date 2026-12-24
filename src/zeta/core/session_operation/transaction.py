"""The operation transaction behind SessionManager's create and open seams."""

from __future__ import annotations

import asyncio
import fcntl
import os
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ...config.tool_policy import ToolPolicy
from ...storage_format import StorageFeature, feature_enabled
from ..session_execution import RUNTIME_LEASE_NAME, execution_owner_state
from ..session_files import (
    SessionError,
    atomic_publish_file,
    child_directory,
    open_session_file,
    session_root,
)
from ..session_metadata import OpenedSession
from ..session_publication import (
    run_owned_operation_transaction,
    run_owned_publication_transaction,
)
from ..session_tree_budget import SessionTreeBudget
from . import (
    OPERATION_FILE,
    InitialSessionSettings,
    OperationArtifact,
    SessionGeneration,
    SessionGenerationChangedError,
    SessionOperationCollisionError,
    SessionOperationConflictError,
    _decode_operation,
    prove_directory,
    read_operation,
)

if TYPE_CHECKING:
    from ..session import SessionManager

GENERATION_RECLASSIFY_LIMIT = 3


@dataclass(frozen=True, slots=True)
class PreparedInitialSession:
    """Initial artifact values plus ordinary metadata for the winning create only."""

    settings: InitialSessionSettings
    project_id: str | None = None
    tool_allow: tuple[str, ...] | None = None
    tool_deny: tuple[str, ...] = ()
    tool_allow_layers: tuple[tuple[str, ...], ...] = ()
    compaction_budget: int = 200_000
    budget_pinned: bool = False

    def narrow_tools(self, upper_bound: ToolPolicy) -> PreparedInitialSession:
        """Persist the intersection through SessionManager's ordinary metadata owner."""
        local = ToolPolicy.create(self.tool_allow, self.tool_deny, allow_layers=self.tool_allow_layers)
        policy = local.narrowed_by(upper_bound)
        return replace(self, tool_allow=policy.allow, tool_deny=policy.deny,
                       tool_allow_layers=policy.allow_layers)


@dataclass(slots=True)
class OpenedOperationSession:
    opened: OpenedSession
    generation: SessionGeneration
    duplicate: bool
    _owned: bool

    def take_opened(self) -> OpenedSession:
        """Transfer the pinned store to runtime composition, never a borrowed store."""
        if not self._owned:
            raise SessionGenerationChangedError("session operation generation changed; retry")
        self._owned = False
        return self.opened

    @property
    def owns_store(self) -> bool:
        return self._owned

    def matches(self, opened: OpenedSession) -> bool:
        store = opened.store
        return store.directory_fd >= 0 and store.directory_identity == self.generation.directory

    def close(self) -> None:
        if self._owned:
            self._owned = False
            self.opened.store.close()


def check_epoch(manager: SessionManager) -> None:
    if not feature_enabled(manager.observed_storage_epoch, StorageFeature.IDEMPOTENT_NEW_SESSION):
        raise SessionError("idempotent session creation requires an advanced storage epoch")


@contextmanager
def pin_directory(manager, session_id):
    """Pin without taking lifetime rank; absence means ENOENT, not an unsafe entry."""
    with ExitStack() as stack:
        try:
            root = stack.enter_context(session_root(manager.sessions_dir))
            fd = stack.enter_context(child_directory(root, session_id))
        except FileNotFoundError:
            fd = None
        except OSError as exc:
            raise SessionError("session directory is unsafe or unavailable") from exc
        yield fd


def prove(manager, session_id, fd, expected):
    prove_directory(manager.sessions_dir, session_id, fd)
    current, artifact = read_operation(session_id, fd)
    if current != expected:
        raise SessionGenerationChangedError("session operation generation changed; retry")
    return artifact


def finalize(manager, opened, expected, *, mesh_row=None):
    """One durable pending -> complete transition; complete never reapplies settings."""
    from ...authority.session import finalization_proof
    from ...authority.store import require_lock

    if feature_enabled(manager.observed_storage_epoch, StorageFeature.MESH_AUTHORITY):
        require_lock()
    session_id = expected.session_id
    store = opened.store
    fd = store.directory_fd
    artifact = prove(manager, session_id, fd, expected)
    assert artifact is not None
    check_epoch(manager)
    if artifact.identity.session_id != session_id:
        raise SessionOperationCollisionError("session operation does not own this ID")
    with session_root(manager.sessions_dir) as root_fd:
        os.fsync(root_fd)
    if artifact.state == "complete":
        # A previous publisher may have died after replace and before fsync.
        with finalization_proof(manager, session_id, fd, artifact, mesh_row):
            os.fsync(fd)
            prove(manager, session_id, fd, expected)
        return opened, expected

    settings = artifact.settings
    complete = replace(artifact, state="complete")
    complete_bytes = complete.encode()
    with store.execution_lease.serialize_mutation():
        with manager._metadata_lock(session_id) as meta_fd:
            assert meta_fd is not None
            if not os.path.samestat(os.fstat(fd), os.fstat(meta_fd)):
                raise SessionGenerationChangedError("session metadata generation changed; retry")
            metadata = manager._read(session_id, directory_fd=meta_fd)
            if (metadata.provider, metadata.model, metadata.cwd) != (
                settings.provider, settings.model, settings.cwd,
            ) or metadata.approval_mode not in (None, settings.approval_mode):
                raise SessionOperationCollisionError("pending initial session settings differ")
            if metadata.approval_mode is None:
                metadata.approval_mode = settings.approval_mode
                manager._write_unlocked(metadata, directory_fd=meta_fd)
        metadata._execution_lease = store.execution_lease
        if mesh_row is None:
            SessionTreeBudget(manager.home, session_id, store.execution_lease.epoch)._initialize(
                settings.session_tree_budget, window_policy=settings.session_tree_budget_window,
                assignment_limit=settings.assignment_limit,
                pinned=(manager.observed_storage_epoch, fd),
            )
        with finalization_proof(manager, session_id, fd, artifact, mesh_row) if mesh_row else nullcontext():
            prove(manager, session_id, fd, expected)
            atomic_publish_file(fd, OPERATION_FILE, complete_bytes)
            generation, saved = read_operation(session_id, fd)
            if saved != complete:
                raise SessionGenerationChangedError("session operation generation changed; retry")
            prove(manager, session_id, fd, generation)
    return OpenedSession(metadata, store), generation


def _recover_published(manager, session_id, fd, authority, generation, artifact, resident):
    """Recover a matching artifact, borrowing only a resident of the proved generation."""
    borrowed = (
        resident is not None and resident.store.directory_fd >= 0
        and resident.store.directory_identity == generation.directory
    )
    if borrowed and artifact.state == "complete":
        # Use the transaction's own descriptor for proof: the
        # resident may finish retiring during this worker call.
        with session_root(manager.sessions_dir) as root_fd:
            os.fsync(root_fd)
        os.fsync(fd)
        prove(manager, session_id, fd, generation)
        if resident.store.directory_fd >= 0:
            return OpenedOperationSession(resident, generation, True, False)
    if borrowed and artifact.state == "pending":
        opened, generation = finalize(manager, resident, generation)
    else:
        borrowed = False
        opened, generation = manager._open_published(session_id, fd, authority, generation)
    return OpenedOperationSession(opened, generation, True, not borrowed)


async def create_or_recover(manager, identity, prepare, resident):
    check_epoch(manager)
    session_id = identity.session_id
    prepared = None

    from ...authority.session import OperationReserved, operation_guard, reserved

    def transaction(attempt, state=None):
        if reserved(state, session_id) is not None:
            raise OperationReserved("operation_reserved")
        authority = attempt.reference(manager.home, session_id)
        with pin_directory(manager, session_id) as fd:
            if fd is not None:
                generation, artifact = read_operation(session_id, fd)
                if artifact is not None and artifact.identity.operation_digest != identity.operation_digest:
                    raise SessionOperationCollisionError("session ID belongs to another operation")
                try:
                    metadata = manager._read(session_id, directory_fd=fd)
                except SessionError:
                    if not _incomplete(manager, session_id, fd, attempt, artifact,
                                       discard=prepared is not None):
                        raise
                else:
                    if metadata.session_id != session_id or artifact is None:
                        raise SessionOperationCollisionError("session ID belongs to another generation")
                    if artifact.identity != identity:
                        raise SessionOperationConflictError("session operation request differs")
                    return _recover_published(manager, session_id, fd, authority, generation, artifact, resident)
        if prepared is None:
            return None
        creation, artifact, pending = prepared
        settings = artifact.settings
        opened = manager.create(
            provider=settings.provider, model=settings.model, cwd=settings.cwd,
            project_id=creation.project_id, auto_project=False,
            tool_allow=creation.tool_allow, tool_deny=creation.tool_deny,
            tool_allow_layers=creation.tool_allow_layers, compaction_budget=creation.compaction_budget,
            budget_pinned=creation.budget_pinned,
            _session_id=session_id, _publication_attempt=attempt, _pending_operation=pending,
        )
        try:
            generation, saved = read_operation(session_id, opened.store.directory_fd)
            if saved != artifact:
                raise SessionGenerationChangedError("session operation generation changed; retry")
            opened, generation = finalize(manager, opened, generation)
            return OpenedOperationSession(opened, generation, False, True)
        except BaseException:
            opened.store.close()
            raise

    async def classify():
        for index in range(GENERATION_RECLASSIFY_LIMIT):
            try:
                if feature_enabled(manager.observed_storage_epoch, StorageFeature.MESH_AUTHORITY):
                    return await run_owned_operation_transaction(
                        manager.home, manager._storage_lease, session_id,
                        guard=lambda: operation_guard(manager, nonblocking=True), body=transaction,
                        close_on_cancel=lambda result: result.close() if result is not None else None,
                    )
                return await run_owned_publication_transaction(
                    manager.home, manager._storage_lease, session_id, body=transaction,
                    close_on_cancel=lambda result: result.close() if result is not None else None,
                )
            except SessionGenerationChangedError:
                if index == GENERATION_RECLASSIFY_LIMIT - 1:
                    raise

    result = await classify()
    if result is not None:
        return result
    error = None
    try:
        creation = await asyncio.to_thread(prepare)
        artifact = OperationArtifact(identity, creation.settings, "pending")
        pending = artifact.encode()
        # The complete literal occupies one extra byte; reserve it before mutation.
        replace(artifact, state="complete").encode()
        _decode_operation(pending)
        prepared = creation, artifact, pending
    except Exception as exc:  # noqa: BLE001 - only re-raise if the durable path is still absent
        error = exc
    result = await classify()
    if result is not None:
        return result
    assert error is not None
    raise error


def _incomplete(manager, session_id, fd, attempt, artifact, *, discard):
    """Remove only a dead claim whose metadata was never published."""
    names = set(os.listdir(fd))
    if "meta.json" in names or (artifact is not None and artifact.state != "pending"):
        return False
    if names and "runtime.lease" not in names:
        return False
    if execution_owner_state(fd) is not None:
        return False
    if not discard:
        return True
    lease_fd = open_session_file(fd, RUNTIME_LEASE_NAME, os.O_RDWR | os.O_CREAT)
    try:
        try:
            fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        manager._delete_generation(session_id, attempt, expected=os.fstat(fd))
        return True
    finally:
        os.close(lease_fd)
