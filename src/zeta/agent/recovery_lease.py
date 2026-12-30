"""Runtime-lease ownership for child-tree recovery."""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..core.agent_state import (
    BrokenAgentLifecycle,
    LoadedAgentLifecycle,
    read_agent_lifecycle_state,
)
from ..core.session_execution import SessionOwnedError
from ..core.store import ConversationIntegrityError, ConversationStore

if TYPE_CHECKING:
    from ..core.delivery_tool_policy import PolicyRevision
    from ..core.session_execution import OwnerSurface
    from ..runtime.loop import AgentLoop
    from .source_recovery import SourceRecovery

_LOGGER = logging.getLogger(__name__)


class AgentLoopForRecovery(Protocol):
    store: ConversationStore
    _background_owner: Any
    _children_recovered: bool
    manager: Any


class _RecoveryOwner:
    def __init__(self, notification_store: ConversationStore) -> None:
        self.notification_store = notification_store


class _DetachedRecoveryLoop:
    def __init__(self, store: ConversationStore, notification_store: ConversationStore) -> None:
        self.store = store
        self._background_owner = _RecoveryOwner(notification_store)


def open_child_store(
    store: ConversationStore, path: Path, *, surface: OwnerSurface | None = None,
) -> ConversationStore | None:
    try:
        parts = path.relative_to(store.session_dir).parts
    except ValueError:
        return None
    if (
        len(parts) < 2
        or len(parts) % 2
        or any(parts[index] != "agents" for index in range(0, len(parts), 2))
        or any(not parts[index].isdigit() for index in range(1, len(parts), 2))
    ):
        return None
    return ConversationStore(
        path.parent,
        session_id=path.name,
        cwd=store.cwd,
        _storage_lease=store._storage_lease,
        _owner_surface=surface or "recovery",
        _must_exist=surface is not None,
        _child_source=surface is not None,
        _recovery_owner=True,
    )


def acquire_recovery_subtree(
    parent_store: ConversationStore,
    child_path: Path,
    leases: ExitStack,
    recovery_stores: dict[Path, ConversationStore],
    *, retained: set[ConversationStore] | None = None,
    source: SourceRecovery | None = None,
) -> bool:
    """Lease a complete child subtree before any recovery mutation.

    A child whose files cannot be read is left as it is (marker and all) and
    logged: recovery cannot decide its outcome, and startup must not fail.
    """

    try:
        child_store = open_child_store(
            parent_store, child_path,
            surface=source._background_owner.child_owner_surface if source is not None else None,
        )
    except SessionOwnedError:
        return False
    except (OSError, ConversationIntegrityError) as exc:
        _LOGGER.warning("child recovery skipped for %s: %s", child_path, exc)
        return False
    if child_store is None:
        return source is None
    if retained is None:
        leases.enter_context(child_store)
    else:
        def release() -> None:
            if child_store not in retained:
                child_store.close()
        leases.callback(release)
    if not leases.enter_context(child_store.orphan_recovery_lease()):
        return False
    lifecycle = read_agent_lifecycle_state(
        child_store.directory_fd, child_store.agent_lifecycle_path
    )
    if isinstance(lifecycle, BrokenAgentLifecycle):
        _LOGGER.warning(
            "child recovery skipped for %s: broken agent_lifecycle.json (%s)",
            child_path,
            lifecycle.reason,
        )
        return False
    if source is not None and isinstance(lifecycle, LoadedAgentLifecycle):
        relative = child_path.relative_to(source.root_session_dir)
        handle = ":".join((source.source.root_id, *relative.parts[1::2]))
        if lifecycle.value.get("handle") != handle:
            return False
    recovery_stores[child_path] = child_store
    return all(
        (source is None or source.admit(child_store, key, marker))
        and acquire_recovery_subtree(
            child_store,
            Path(marker["child_session_path"]),
            leases,
            recovery_stores, retained=retained, source=source,
        )
        for key, marker in child_store.agent_children().items()
    )


def bootstrap_agent_children(loop: AgentLoopForRecovery, home_epoch: int) -> None:
    """Repair restart state before the opened store reaches the event loop.

    The child tree is repaired post-order: a resumed child is canceled and is
    never re-presented, so its unresolved approvals are stale and are aborted,
    and the delegated end is written on the root session history. The resumed session's own
    foreground approvals are NOT touched here: the runtime re-presents every
    durable unresolved foreground request from the store
    (``_pending_approvals_projection`` in server/approval_lifecycle.py), so they
    stay open and answerable after resume.
    """

    from .background_lifecycle import recover_agent_children

    recover_agent_children(loop, home_epoch)
    loop._children_recovered = not loop.store.child_recovery_enabled


def _has_recovery_work(loop: AgentLoopForRecovery) -> bool:
    return bool(loop.store.agent_children()) or any(
        entry.data.get("kind") == "child_question"
        for entry in loop.store.agent_notifications()
    )


async def _close_sources(loop: AgentLoop, sources: tuple[SourceRecovery, ...]) -> None:
    results = await asyncio.gather(*(
        source.close(loop) for source in sources
    ), return_exceptions=True)
    first_error: BaseException | None = None
    for result in results:
        if isinstance(result, BaseException):
            if first_error is None:
                first_error = result
            else:
                message = f"another child recovery source close also failed: {result!r}"
                first_error.add_note(message)
                _LOGGER.warning("%s", message, exc_info=result)
    if first_error is not None:
        raise first_error


async def activate_agent_children(loop: AgentLoop) -> None:
    await _activate_tree(loop)
    if loop._child_recovery_sources:
        async with loop._source_recovery_lock:
            if loop._closed:
                return
            newly_claimed: list[SourceRecovery] = []
            try:
                for source in loop._child_recovery_sources:
                    was_claimed = source.is_claimed_by(loop)
                    try:
                        await source.claim(loop, loop.store.execution_lease.surface)
                    finally:
                        if not was_claimed and source.is_claimed_by(loop):
                            newly_claimed.append(source)
                    await _activate_tree(source, source=source)
            except BaseException as exc:
                if newly_claimed:
                    from .background_lifecycle import _complete_despite_cancellation

                    try:
                        await _complete_despite_cancellation(
                            asyncio.create_task(_close_sources(loop, tuple(newly_claimed)))
                        )
                    except BaseException as cleanup_error:
                        message = f"child recovery source rollback also failed: {cleanup_error!r}"
                        exc.add_note(message)
                        _LOGGER.warning("%s", message, exc_info=cleanup_error)
                raise


async def close_child_recovery_sources(loop: AgentLoop) -> None:
    from .background_lifecycle import _complete_despite_cancellation

    async def join() -> None:
        async with loop._source_recovery_lock:
            await _close_sources(loop, loop._child_recovery_sources)

    if await _complete_despite_cancellation(asyncio.create_task(join())):
        raise asyncio.CancelledError


async def _activate_tree(
    loop: AgentLoop | SourceRecovery, *, source: SourceRecovery | None = None,
) -> None:
    if not loop._children_recovered:
        if source is not None or _has_recovery_work(loop):
            bounds = await recover_agent_children_off_loop(loop, source=source)
            if loop.store.child_recovery_enabled:
                from .resume_child import resume_agent_children

                owners = await loop._background_owner.deferred_policies.resolve(bounds)
                await resume_agent_children(loop, {
                    bound: owners[bound.causal_policy_id]
                    for bound in bounds if bound.causal_policy_id in owners
                }, source=source)
        loop._children_recovered = True


async def recover_agent_children_off_loop(
    loop: AgentLoop | SourceRecovery, *, source: SourceRecovery | None = None,
) -> set[PolicyRevision]:
    """Repair orphaned child trees without lease or close work on the loop."""

    from .background_lifecycle import (
        _complete_despite_cancellation,
        _recover_agent_children,
    )

    root = loop.store
    notification = loop._background_owner.notification_store
    # The whole recovered tree shares the root writer lease, so one observed
    # home epoch (from the session manager) selects every restart reason. A loop
    # built without a manager (test builders) aborts reasonlessly, which is the
    # safe old behavior.
    manager = getattr(loop, "manager", None)
    home_epoch = (
        root.observed_storage_epoch if source is not None else
        manager.observed_storage_epoch if manager is not None else 0
    )

    stop_recovery = threading.Event()
    # A structural copy taken on the owner thread; the worker reads only the log tail since it.
    root_state = root._snapshot_log_state()

    def recover() -> set[PolicyRevision]:
        if source is not None:
            source.assert_authorized()
        with ConversationStore(
            root.root_dir,
            session_id=root.session_id,
            cwd=root.cwd,
            _validated_log_state=root_state,
            _storage_lease=root._storage_lease,
            _execution_lease=root.execution_lease,
        ) as worker_root:
            if notification is root:
                return _recover_agent_children(
                    _DetachedRecoveryLoop(worker_root, worker_root),
                    home_epoch,
                    should_stop=stop_recovery.is_set, source=source,
                )
            with ConversationStore(
                notification.root_dir,
                session_id=notification.session_id,
                cwd=notification.cwd,
                _storage_lease=notification._storage_lease,
                _execution_lease=notification.execution_lease,
            ) as worker_notification:
                return _recover_agent_children(
                    _DetachedRecoveryLoop(worker_root, worker_notification),
                    home_epoch,
                    should_stop=stop_recovery.is_set,
                )

    async def complete_recovery() -> set[PolicyRevision]:
        bounds = await root._to_thread_store(recover)
        await root._refresh_off_loop()
        if notification is not root:
            await notification._refresh_off_loop()
        return bounds

    recovery = asyncio.create_task(complete_recovery())
    try:
        return await asyncio.shield(recovery)
    except asyncio.CancelledError:
        stop_recovery.set()
        await _complete_despite_cancellation(recovery)
        raise
