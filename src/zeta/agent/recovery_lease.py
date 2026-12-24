"""Runtime-lease ownership for child-tree recovery."""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..core.agent_state import BrokenAgentLifecycle, read_agent_lifecycle_state
from ..core.session_execution import SessionOwnedError
from ..core.store import ConversationIntegrityError, ConversationStore

if TYPE_CHECKING:
    from ..core.delivery_tool_policy import PolicyRevision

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


def open_child_store(store: ConversationStore, path: Path) -> ConversationStore | None:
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
        _owner_surface="recovery",
        _recovery_owner=True,
    )


def _open_owner(root, path, stores, leases):
    from ..authority import wire as w

    for store in stores:
        if store.session_dir == path and not store._closed:
            return store
    store = open_child_store(root, path)
    w.require(store is not None, "wake_source_unavailable")
    leases.enter_context(store)
    w.require(leases.enter_context(store.orphan_recovery_lease()), "wake_source_unavailable")
    return store


def settle_child_occurrence(root, target, identity, stores=(), *, owners=None):
    """Complete one terminal occurrence under the already-held status fence."""
    from ..authority import wire as w
    from ..mesh_status.occurrence import (
        child_owners,
        child_state,
        settlement,
        split_child_copies,
    )

    owners = child_owners(root) if owners is None else owners
    copies = owners.get(identity)
    if copies is None:
        return False
    w.require(not tuple(split_child_copies({identity: copies})), "wake_source_unavailable")
    (target_path, marker), *receipts = sorted(copies, key=lambda item: len(item[0].parts))
    if target_path != target.session_dir:
        w.require(any(path == target.session_dir for path, _ in receipts), "wake_source_unavailable")
        return True  # a receipt never settles or deletes itself
    outcome = child_state(target_path, identity, marker)
    w.require(outcome in {"completed", "failed", "cancelled"}, "wake_source_unavailable")
    row = settlement(marker["wake_origin"]["origin_turn_id"], "child", identity, outcome)
    if root.session_dir == target_path:
        root = target
    from ..mesh_status.occurrence import owner_session_id

    w.require(":" not in owner_session_id(root.session_dir), "wake_source_unavailable")
    with ExitStack() as leases:
        receipt = None
        if receipts:
            (source_path, source_marker), = receipts
            source = _open_owner(root, source_path, stores, leases)
            receipt = source, source_marker["wake_origin"]
        with root._append_lock():
            prior = [root.entry(ref).data for ref in root._resident_rows.rows if ref.type == "wake_occurrence"]
            w.require(any(item["op"] == "begin" and item["turn_id"] == row["turn_id"] for item in prior),
                      "wake_source_unavailable")
            matches = [item for item in prior if item["op"] == "settle" and item["kind"] == "child"
                       and item["id"] == identity]
            w.require(all(item == row for item in matches), "occurrence_conflict")
            if not matches:
                root._append_many_unlocked([("wake_occurrence", row)])
            if root is target and not receipt:
                target._remove_agent_child_unlocked(identity, marker["wake_origin"])
                return True
        # Never leave a receipt without its target, even if the process dies
        # after either cleanup write. No session writers overlap.
        if receipt:
            source, origin = receipt
            with source._append_lock():
                source._remove_agent_child_unlocked(identity, origin)
        with target._append_lock():
            target._remove_agent_child_unlocked(identity, marker["wake_origin"])
        return True


def repair_child_transfer_prefixes(root: ConversationStore) -> None:
    """Reconcile transfer and terminal prefixes before any child can run."""
    from ..mesh_status import store as status_store
    from ..mesh_status.occurrence import child_owners, child_state, split_child_copies

    lease = root._storage_lease
    if not status_store.enabled(lease.observed_epoch) or not any(
        "wake_origin" in marker for marker in root.agent_children().values()
    ):
        return
    with status_store.authority_fence(lease.home, lease.observed_epoch, pinned_fd=lease.directory_fd):
        owners = child_owners(root)
        with ExitStack() as leases:
            stores = [root]
            for identity, source_path, target_path in tuple(split_child_copies(owners)):
                source = _open_owner(root, source_path, stores, leases)
                stores.append(source)
                target = _open_owner(root, target_path, stores, leases)
                stores.append(target)
                source.transfer_agent_child(target, identity)
            owners = child_owners(root)
            for identity, copies in owners.items():
                path, marker = min(copies, key=lambda item: len(item[0].parts))
                if child_state(path, identity, marker) in {"completed", "failed", "cancelled"}:
                    target = _open_owner(root, path, stores, leases)
                    stores.append(target)
                    settle_child_occurrence(root, target, identity, stores, owners=owners)


def acquire_recovery_subtree(
    parent_store: ConversationStore,
    child_path: Path,
    leases: ExitStack,
    recovery_stores: dict[Path, ConversationStore],
    *, retained: set[ConversationStore] | None = None,
) -> bool:
    """Lease a complete child subtree before any recovery mutation.

    A child whose files cannot be read is left as it is (marker and all) and
    logged: recovery cannot decide its outcome, and startup must not fail.
    """

    try:
        child_store = open_child_store(parent_store, child_path)
    except SessionOwnedError:
        return False
    except ConversationIntegrityError as exc:
        _LOGGER.warning("child recovery skipped for %s: %s", child_path, exc)
        return False
    if child_store is None:
        return True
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
    recovery_stores[child_path] = child_store
    from ..mesh_status.occurrence import child_transfer

    return all(
        acquire_recovery_subtree(
            child_store,
            Path(marker["child_session_path"]),
            leases,
            recovery_stores, retained=retained,
        )
        for marker in child_store.agent_children().values() if child_transfer(marker) is None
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


async def activate_agent_children(loop: AgentLoopForRecovery) -> None:
    if not loop._children_recovered:
        if _has_recovery_work(loop):
            bounds = await recover_agent_children_off_loop(loop)
            if loop.store.child_recovery_enabled:
                from .resume_child import resume_agent_children

                owners = await loop._background_owner.deferred_policies.resolve(bounds)
                await resume_agent_children(loop, {
                    bound: owners[bound.causal_policy_id]
                    for bound in bounds if bound.causal_policy_id in owners
                })
        loop._children_recovered = True


async def recover_agent_children_off_loop(loop: AgentLoopForRecovery) -> set[PolicyRevision]:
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
    home_epoch = manager.observed_storage_epoch if manager is not None else 0

    stop_recovery = threading.Event()
    # A structural copy taken on the owner thread; the worker reads only the log tail since it.
    root_state = root._snapshot_log_state()

    def recover() -> set[PolicyRevision]:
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
                    should_stop=stop_recovery.is_set,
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
