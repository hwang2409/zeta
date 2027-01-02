"""Shared lifecycle helpers for background agent children."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from ..context_eviction.notification_lanes import PendingQuestionSnapshot
from ..core.delivery_tool_policy import DeliveryPolicyBinding
from ..core.delivery_tool_policy._deferred import DeferredPolicies
from ..core.session_execution import OwnerSurface
from ..core.session_files import SessionFileIntegrityError
from ..core.store import ConversationEntry, ConversationStore
from ..protocol.types import ErrorInfo, StreamEvent, StreamEventType
from ..providers.recovery_schedule import ProviderRecoveryCoordinator
from .child_run_owner import ChildRunTransitionOwner
from .conversation_channel import ConversationChannel
from .finish_gate import CausalEpisodeRegistry

if TYPE_CHECKING:
    from ..tools._shared.process import BackgroundTaskRegistry
    from ..watch.effects import WatchEffects

# The confirm makes two child store writes; on a loaded host it took up to 2.4 s.
AGENT_CANCEL_CONFIRM_TIMEOUT_SECONDS = 10.0
_CHILD_REGISTRATION_SHUTDOWN_TIMEOUT = 5.0


@dataclass(frozen=True)
class CancellationRequest:
    """Durable cancellation confirmation and its eventual cleanup."""

    confirmation: asyncio.Task[bool]
    cleanup: asyncio.Task[None]


@dataclass(frozen=True)
class CancellationOutcome:
    """Result of waiting briefly for durable cancellation ownership."""

    status: Literal["confirmed", "unconfirmed", "failed", "already_finished"]
    error: str | None = None


@dataclass(frozen=True)
class _CancellationConfirmation:
    instance_id: str
    task: asyncio.Task[bool] | asyncio.Task[None]


@dataclass
class _ChildLeases:
    visible: bool
    task_registry: BackgroundTaskRegistry | None = None
    store_closed: bool = False
    # Weak: the leases must not extend the loop's life; release breaks its cycles.
    loop: weakref.ref[Any] | None = None


def _close_stacks(stacks: list[ExitStack]) -> None:
    """Close every stack, newest first; a failure is raised after all ran."""
    with ExitStack() as all_stacks:
        for stack in stacks:
            all_stacks.push(stack)


class BackgroundAgentOwner:
    """Own cancellation and watcher state for one complete agent tree."""

    def __init__(
        self,
        notification_store: ConversationStore,
        *,
        finish_gate_max_turns: int = 8,
        finish_gate_timeout: float = 600,
        finish_gate_task_timeout: float = 3600,
    ) -> None:
        if type(finish_gate_max_turns) is not int or finish_gate_max_turns < 1:
            raise ValueError("finish_gate_max_turns must be a positive integer")
        if (
            not isinstance(finish_gate_timeout, (int, float))
            or isinstance(finish_gate_timeout, bool)
            or not finish_gate_timeout > 0
        ):
            raise ValueError("finish_gate_timeout must be positive")
        if (
            not isinstance(finish_gate_task_timeout, (int, float))
            or isinstance(finish_gate_task_timeout, bool)
            or not finish_gate_task_timeout > 0
        ):
            raise ValueError("finish_gate_task_timeout must be positive")
        self.notification_store = notification_store
        self.child_owner_surface: OwnerSurface | None = None
        # The host's watch authority for this tree; `None` keeps external watches closed.
        self.watch_effects: WatchEffects | None = None
        self.deferred_policies = DeferredPolicies(notification_store)
        self.provider_recovery = ProviderRecoveryCoordinator()
        self._child_recovery_enabled = notification_store.child_recovery_enabled
        self.finish_gate_max_turns = finish_gate_max_turns
        self.finish_gate_timeout = float(finish_gate_timeout)
        # This internal bound lets tasks outlive a turn but stops abandoned tasks
        # that never exit; it is not a user setting.
        self.finish_gate_task_timeout = float(finish_gate_task_timeout)
        # Receipts and adopted descendants can outlive their immediate loop.
        # Each child's leases are released once its store closes; root
        # shutdown releases any left after all watchers joined.
        self._stores: dict[ConversationStore, _ChildLeases] = {}
        self._leases: dict[ConversationStore, ExitStack] = {}
        self._pending_stores: set[ConversationStore] = set()
        self._store_close_tasks: set[asyncio.Task[Any]] = set()
        self._store_close_stores: dict[asyncio.Task[Any], ConversationStore] = {}
        self._observed_close_failures: set[asyncio.Task[Any]] = set()
        self._setup_tasks: set[asyncio.Task[Any]] = set()
        self._setup_closed = False
        self._registrations: set[asyncio.Task[Any]] = set()
        self._lifecycle_generation = 0
        self._ready_views: set[ConversationStore] = set()
        self._runs: dict[str, ChildRunTransitionOwner] = {}
        self._cancellation_tasks: set[asyncio.Task[Any]] = set()
        self._cancellers: dict[
            str, Callable[[], CancellationRequest | asyncio.Task[None] | None]
        ] = {}
        self._watchers: dict[str, asyncio.Task[Any]] = {}
        self._parent_stores: dict[str, ConversationStore] = {}
        self._child_stores: dict[str, ConversationStore] = {}
        self.project_context_loops: dict[str, Any] = {}
        self._loops_by_run: dict[str, Any] = {}
        self._descriptions: dict[str, str] = {}
        # idle children that published their stall, with their own wake check
        self._stalled: dict[str, Callable[[], bool]] = {}
        self._canceling = False
        self._cancel_requested: set[str] = set()
        self._cancel_confirmations: dict[
            str, asyncio.Task[bool] | asyncio.Task[None]
        ] = {}
        self._parent_ids: dict[str, str | None] = {}
        self._original_parent_ids: dict[str, str | None] = {}
        self._wake_callback: Callable[[], None] | None = None
        self._watch_change_listeners: set[Callable[[], None]] = set()
        self.first_storage_failure: SessionFileIntegrityError | None = None
        self.event_sink: Callable[[StreamEvent], None] | None = None
        self.causal_episodes = CausalEpisodeRegistry()
        self.conversation_channel = ConversationChannel(self, notification_store)

    def report_storage_failure(self, error: SessionFileIntegrityError) -> None:
        if self.first_storage_failure is not None:
            return
        self.first_storage_failure = error
        self.publish_event(StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("session_storage_integrity", str(error)),
        ))

    def publish_event(self, event: StreamEvent) -> None:
        """Publish through the root's background sink; every child sink forwards there."""
        if self.event_sink is not None:
            self.event_sink(event)

    def show_recovered_receipt(self, entry: ConversationEntry) -> None:
        self.conversation_channel.publish_client_frame(entry)

    def _notify_frontend(self) -> None:
        if self._wake_callback is not None:
            self._wake_callback()

    def set_wake_callback(self, callback: Callable[[], None] | None) -> None:
        self._wake_callback = callback
        self.conversation_channel.set_root_wake(callback)

    def notify_wake(self) -> None:
        """Wake the frontend after a durable completion notification."""
        self._notify_frontend()

    def register_watch_change_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._watch_change_listeners.add(callback)
        return lambda: self._watch_change_listeners.discard(callback)

    def watch_changed(self) -> None:
        for listener in tuple(self._watch_change_listeners):
            listener()

    def start_child_setup[Result](
        self, setup: Callable[[], Coroutine[Any, Any, Result]],
    ) -> asyncio.Task[Result]:
        """Own child setup until it hands off to a registered run or exits."""
        if self._setup_closed:
            raise asyncio.CancelledError

        task = asyncio.create_task(setup())
        self._setup_tasks.add(task)
        task.add_done_callback(self._setup_tasks.discard)
        return task

    def register_child_setup(
        self, registration: Callable[[], Coroutine[Any, Any, ChildRunTransitionOwner]],
    ) -> asyncio.Task[ChildRunTransitionOwner]:
        if self._setup_closed:
            raise asyncio.CancelledError
        task = asyncio.create_task(registration())
        self._registrations.add(task)

        def finished(task: asyncio.Task[Any]) -> None:
            self._registrations.discard(task)

        task.add_done_callback(finished)
        return task

    def create_cancellation_task[TaskResult](
        self, awaitable: Awaitable[TaskResult]
    ) -> asyncio.Task[TaskResult]:
        """Keep cancellation work alive for the lifetime of the agent tree."""

        task = asyncio.create_task(awaitable)
        self._cancellation_tasks.add(task)
        task.add_done_callback(self._cancellation_tasks.discard)
        return task

    def cancel(self, instance_id: str, reason: str) -> bool:
        """Request cancellation of one child for ``reason`` and of its owned descendants."""
        if instance_id not in self._cancellers:
            return False
        self.cancel_subtree(instance_id, reason)
        return True

    async def cancel_and_wait(self, instance_id: str, reason: str) -> CancellationOutcome:
        """Request cancellation for ``reason`` and briefly await durable confirmation."""
        if instance_id not in self._cancellers:
            return CancellationOutcome("already_finished")
        confirmations = self.cancel_subtree(instance_id, reason)
        if not confirmations:
            return CancellationOutcome("confirmed")
        done, pending = await asyncio.wait(
            [confirmation.task for confirmation in confirmations],
            timeout=AGENT_CANCEL_CONFIRM_TIMEOUT_SECONDS,
        )
        by_task = {confirmation.task: confirmation for confirmation in confirmations}
        error: str | None = None
        unconfirmed = bool(pending)
        requested_confirmed = False
        for confirmation in confirmations:
            if confirmation.task not in done:
                continue
            # An unregistered child ended on its own path (its finish won) and
            # may have closed its store under this request; that is no failure.
            finished = confirmation.instance_id not in self._cancellers
            try:
                confirmed = confirmation.task.result()
            except asyncio.CancelledError:
                if not finished:
                    error = error or "cancellation confirmation was canceled"
                confirmed = False
            except Exception as exc:  # noqa: BLE001 - confirmation failures are data
                if not finished:
                    error = error or str(exc)
                confirmed = False
            if confirmation.instance_id == instance_id:
                requested_confirmed = confirmed is True
            if confirmed is False and finished:
                continue
            if confirmed is False:
                self._cancel_requested.discard(confirmation.instance_id)
                if (
                    self._cancel_confirmations.get(confirmation.instance_id)
                    is confirmation.task
                ):
                    self._cancel_confirmations.pop(confirmation.instance_id, None)
                unconfirmed = True
        for task in pending:
            self._cancel_requested.discard(by_task[task].instance_id)
        if error is not None:
            return CancellationOutcome("failed", error)
        if not requested_confirmed and instance_id not in self._cancellers:
            return CancellationOutcome("already_finished")
        if unconfirmed:
            return CancellationOutcome("unconfirmed")
        return CancellationOutcome("confirmed")

    def _subtree_ids(self, instance_id: str) -> set[str]:
        selected = {instance_id}
        changed = True
        while changed:
            changed = False
            for child, parent in self._parent_ids.items():
                if child not in selected and parent in selected:
                    selected.add(child)
                    changed = True
        return selected

    def _request_cancellation(
        self, instance_id: str, reason: str
    ) -> _CancellationConfirmation | None:
        confirmation = self._cancel_confirmations.get(instance_id)
        if instance_id not in self._cancel_requested:
            self._cancel_requested.add(instance_id)
            if confirmation is None:
                if (run := self._runs.get(instance_id)) is not None:
                    run.record_cancel_reason(reason)
                result = self._cancellers[instance_id]()
                if isinstance(result, CancellationRequest):
                    confirmation = result.confirmation
                elif isinstance(result, asyncio.Task):
                    confirmation = result
                if confirmation is not None:
                    self._cancel_confirmations[instance_id] = confirmation
        if confirmation is None:
            return None
        return _CancellationConfirmation(instance_id, confirmation)

    def cancel_subtree(
        self, instance_id: str, reason: str = "parent_cancelled", *, include_self: bool = True,
    ) -> tuple[_CancellationConfirmation, ...]:
        """Cancel ``instance_id`` for ``reason``; its descendants get ``parent_cancelled``."""
        selected = self._subtree_ids(instance_id)
        if not include_self:
            selected.discard(instance_id)
        return tuple(
            confirmation
            for child in tuple(self._cancellers)
            if child in selected
            for confirmation in (
                self._request_cancellation(child, reason if child == instance_id else "parent_cancelled"),
            )
            if confirmation is not None
        )

    async def wait_for_descendant_watchers(self, instance_id: str) -> None:
        """Keep the parent's routing alive through descendant publication."""

        descendants = self._subtree_ids(instance_id)
        watchers = tuple(
            watcher
            for child, watcher in self._watchers.items()
            if child != instance_id and child in descendants
        )
        await asyncio.gather(*watchers, return_exceptions=True)

    def owns_running(self, instance_id: str) -> bool:
        return instance_id in self._cancellers

    def original_parent_instance_id(self, instance_id: str) -> str | None:
        return self._original_parent_ids.get(instance_id)

    def description(self, instance_id: str) -> str:
        return self._descriptions.get(instance_id, "background task")

    def conversation_stores(self) -> tuple[ConversationStore, ...]:
        live = (
            store for store, leases in self._stores.items()
            if leases.visible and not leases.store_closed
        )
        stores = [self.notification_store, *live, *self._parent_stores.values()]
        return tuple(dict.fromkeys(stores))

    def track_store(self, store: ConversationStore, *, visible: bool = True) -> None:
        """Own a store's cleanup; recovery can defer broadcast admission to attach_loop."""
        self._stores[store] = _ChildLeases(visible)
        self.leases(store).enter_context(store)

    def track_task_directory(self, store: ConversationStore, registry: BackgroundTaskRegistry) -> None:
        """Install construction's task-directory fallback before the loop can start."""
        self._stores[store].task_registry = registry
        self.leases(store).callback(registry.release_directory)

    def leases(self, store: ConversationStore) -> ExitStack:
        """Return the stack of objects released after ``store`` closes.

        Its entries pin the child's runtime (store, tool registry, loop), so
        it is dropped as soon as the store's close succeeds, not at root exit.
        """

        return self._leases.setdefault(store, ExitStack())

    def close_leases(self) -> None:
        """Release every lease whose store never closed; the shutdown safety net."""

        stacks = list(self._leases.values())
        self._leases.clear()
        self._stores.clear()
        self._pending_stores.clear()
        _close_stacks(stacks)

    def finish_store(self, store: ConversationStore) -> None:
        """Schedule a finished child store; close it once nothing references it."""

        self.mark_store_finished(store)
        self.release_unused_stores()

    def mark_store_finished(self, store: ConversationStore) -> None:
        self._pending_stores.add(store)

    def release_unused_stores(self) -> None:
        """Close stores no longer needed by an active adopted descendant.

        The remaining leases are a final safety net for shutdown. Normally,
        however, completed children must release their descriptor immediately;
        a nested descendant keeps its ancestor store pinned until adoption or
        that descendant's own completion.
        """

        referenced = {*self._parent_stores.values(), *self._child_stores.values()}
        for store in self._stores:
            if store not in self._pending_stores or store in referenced:
                continue
            existing = next(
                (
                    task
                    for task, task_store in self._store_close_stores.items()
                    if task_store is store
                ),
                None,
            )
            if existing is not None:
                # Retry only a failure that wait_for_store_closes already raised;
                # an unobserved failure must still reach its waiter.
                if existing not in self._observed_close_failures:
                    continue
                self._observed_close_failures.discard(existing)
                self._store_close_tasks.discard(existing)
                self._store_close_stores.pop(existing, None)
            close_task = asyncio.create_task(
                self._close_released_store(store, self.conversation_channel.released_deliveries(store)),
                name=f"close child store {store.session_id}",
            )
            self._store_close_tasks.add(close_task)
            self._store_close_stores[close_task] = store

    async def _close_released_store(
        self, store: ConversationStore, deliveries: tuple[asyncio.Future[Any], ...],
    ) -> None:
        if deliveries:
            # wait, not gather: canceling the close must not cancel the producer.
            await asyncio.wait(deliveries)
        await store._to_thread_store(store.close)
        leases = self._stores[store]
        leases.store_closed = True
        stack = None
        # The registry joins its process and task-exit producers before releasing
        # this directory. If runtime close failed, keep the shutdown fallback.
        if leases.task_registry is None or leases.task_registry.directory_released:
            del self._stores[store]
            stack = self._leases.pop(store, None)
        self._pending_stores.discard(store)
        task = asyncio.current_task()
        assert task is not None
        try:
            if stack is not None:
                # The store is closed; this drops what pins the child's runtime.
                await self.notification_store._to_thread_store(stack.close)
                if leases.loop is not None and (loop := leases.loop()) is not None:
                    loop.drop_reference_cycles()
        finally:
            self._store_close_stores.pop(task, None)
            self._store_close_tasks.discard(task)

    def notification_lifecycle_changed(self) -> None:
        self.notification_store._assert_owner_thread()
        self._lifecycle_generation += 1

    def notification_recovery_ready(self, store: ConversationStore) -> None:
        store._assert_owner_thread()
        self._ready_views.add(store)

    def pending_for_view(self, store: ConversationStore, include_pending: bool) -> PendingQuestionSnapshot:
        store._assert_owner_thread()
        ready = store in self._ready_views
        if include_pending and not ready:
            raise RuntimeError("notification recovery is not ready for context assembly")
        pending = frozenset()
        if include_pending:
            target = self.conversation_channel._target_for_store(store)
            pending = frozenset(
                (handle, q["question_id"]) for handle, owner in self._runs.items()
                for q in owner.pending_questions() if target in q["ancestor_target_ids"]
            ) | self.conversation_channel.pending_legacy_for_view(store)
        return PendingQuestionSnapshot(int(ready), self._lifecycle_generation, pending, ready)

    def run_transition(self, run_id: str) -> ChildRunTransitionOwner | None:
        return self._runs.get(run_id)

    def begin_run(
        self,
        instance_id: str,
        store: ConversationStore,
        tool_call_id: str,
        setup_task: asyncio.Task[Any],
        prepare_cancel: Callable[[], Awaitable[None]],
        *,
        parent_store: ConversationStore,
        parent_instance_id: str | None,
        description: str | None,
        explicit_finish: bool,
        background: bool,
        delivery_policy: DeliveryPolicyBinding | None = None,
    ) -> ChildRunTransitionOwner:
        owner = ChildRunTransitionOwner(
            store, tool_call_id, explicit_finish=explicit_finish, background=background,
            delivery_policy=delivery_policy,
        )
        owner.attach_setup(self, setup_task, prepare_cancel)
        owner.run_id = instance_id
        # Before register: a child of an ended parent is canceled there and records its reason.
        self._runs[instance_id] = owner
        self.register(
            instance_id, partial(owner.request_cancel, "parent_cancelled"), setup_task,
            parent_store=parent_store, parent_instance_id=parent_instance_id,
            active_store=store, description=description,
        )
        self.notification_lifecycle_changed()
        if self._setup_closed and owner.recoverable:
            owner.quiesce()
        return owner

    def finish_child_setup(self, task: asyncio.Task[Any]) -> None:
        self._setup_tasks.discard(task)

    def attach_run_watcher(self, instance_id: str, watcher: asyncio.Task[Any]) -> None:
        self._watchers[instance_id] = watcher

    def register(
        self,
        instance_id: str,
        cancel: Callable[[], CancellationRequest | asyncio.Task[None] | None],
        watcher: asyncio.Task[Any],
        parent_store: ConversationStore | None = None,
        description: str | None = None,
        active_store: ConversationStore | None = None,
        parent_instance_id: str | None = None,
    ) -> None:
        self._cancellers[instance_id] = cancel
        self._watchers[instance_id] = watcher
        if parent_store is not None:
            self._parent_stores[instance_id] = parent_store
        self._parent_ids[instance_id] = parent_instance_id
        self._original_parent_ids[instance_id] = parent_instance_id
        if active_store is not None:
            self._child_stores[instance_id] = active_store
        if description is not None:
            self._descriptions[instance_id] = description
        # A child whose parent child has ended or is canceling starts canceled.
        # The live parent edge decides, not the id: a child re-homed at restart
        # keeps its id but runs under a surviving ancestor.
        if parent_instance_id is not None and (
            parent_instance_id not in self._cancellers
            or parent_instance_id in self._cancel_requested
        ):
            self._request_cancellation(instance_id, "parent_cancelled")

    def running_cwds(self, excluding: str) -> tuple[str, ...]:
        """The starting directory of every other child run whose store is still active."""
        return tuple(str(store.cwd) for child, store in self._child_stores.items() if child != excluding)

    def attach_loop(self, loop: Any) -> None:
        """Record a built child loop for project-context reads; ``unregister`` drops it."""
        if (leases := self._stores.get(loop.store)) is not None:
            leases.visible = True
            leases.loop = weakref.ref(loop)
        self.project_context_loops[loop.store.session_id] = loop
        if loop.agent_instance_id is not None:
            self._loops_by_run[loop.agent_instance_id] = loop

    def loop_for_run(self, run_id: str) -> Any | None:
        return self._loops_by_run.get(run_id)

    def store_for_run(self, run_id: str) -> ConversationStore | None:
        return self._child_stores.get(run_id)

    def unregister(self, instance_id: str) -> None:
        """Release every registration of one child; synchronous and idempotent."""
        self.conversation_channel.release(instance_id)
        if self._runs.pop(instance_id, None) is not None:
            self.notification_lifecycle_changed()
        self._cancellers.pop(instance_id, None)
        self._watchers.pop(instance_id, None)
        self._parent_stores.pop(instance_id, None)
        self._loops_by_run.pop(instance_id, None)
        if (store := self._child_stores.pop(instance_id, None)) is not None:
            self.project_context_loops.pop(store.session_id, None)
            self._ready_views.discard(store)
        self._descriptions.pop(instance_id, None)
        self._stalled.pop(instance_id, None)
        parent_id = self._parent_ids.pop(instance_id, None)
        self._original_parent_ids.pop(instance_id, None)
        self._cancel_requested.discard(instance_id)
        self._cancel_confirmations.pop(instance_id, None)
        self.causal_episodes.release_member(instance_id)
        if parent_id is not None:
            # The completion notice wakes the parent before this unregister, so a
            # parent waiting for owned work must re-check after the child leaves.
            self.conversation_channel.wake(parent_id)

    def adopt(
        self,
        instance_id: str,
        parent_store: ConversationStore,
        parent_instance_id: str | None = None,
    ) -> None:
        if instance_id in self._watchers:
            self._parent_stores[instance_id] = parent_store
            self._parent_ids[instance_id] = parent_instance_id
    def controls_child(self, parent: ConversationStore, child: str) -> bool:
        watcher = self._watchers.get(child)
        return bool(
            watcher and not watcher.done() and self._parent_stores.get(child) is parent
        )
    def parent_edge(
        self,
        instance_id: str,
        default_store: ConversationStore,
        default_instance_id: str | None = None,
    ) -> tuple[ConversationStore, str | None]:
        return (
            self._parent_stores.get(instance_id, default_store),
            self._parent_ids.get(instance_id, default_instance_id),
        )

    def parent_store(self, instance_id: str, default: ConversationStore) -> ConversationStore:
        return self.parent_edge(instance_id, default)[0]

    async def close_children(self, *, join_registrations: bool = False) -> None:
        """Stop admission and cancel and join the whole child tree.

        A failure does not stop the join: the caller closes the child-store
        leases next, so every watcher must end first. The first failure is
        raised after the join. A registration still stuck at the timeout is
        not waited on unless releasing an exclusive role claim; otherwise its
        setup is canceled and the timeout is raised.
        """
        self._setup_closed = True
        if not self._child_recovery_enabled:
            self.cancel_all()
            await self.wait()
            return
        for owner in self._runs.values():
            owner.quiesce()
        await self.provider_recovery.close()
        errors: list[Exception] = []
        pending: set[asyncio.Task[Any]] = set()
        # asyncio.wait never propagates shutdown cancellation into a marker commit.
        if self._registrations:
            _, pending = await asyncio.wait(
                tuple(self._registrations),
                timeout=None if join_registrations else _CHILD_REGISTRATION_SHUTDOWN_TIMEOUT,
            )
            if pending:
                errors.append(TimeoutError("child registration did not settle at shutdown"))
        owned_setups = set(self._watchers.values())
        for setup in self._setup_tasks - owned_setups:
            setup.cancel()
        current = asyncio.current_task()
        remaining = {child for child, watcher in self._watchers.items() if watcher is not current}
        while remaining:
            leaves = remaining - {self._parent_ids.get(child) for child in remaining}
            assert leaves, "child ownership cycle"
            for child in leaves:
                if child not in self._watchers:
                    continue  # it finished and unregistered while an earlier leaf was joined
                watcher = self._watchers.get(child)
                owner = self._runs.get(child)
                if owner is not None and owner.recoverable:
                    try:
                        await owner.suspend()
                    except Exception as error:  # noqa: BLE001 - raised after the join
                        errors.append(error)
                else:
                    self._request_cancellation(child, "session_shutdown")
                if watcher is not None and watcher is not current:
                    await asyncio.gather(asyncio.shield(watcher), return_exceptions=True)
            remaining -= leaves
        if not pending:  # wait() joins setups too, and a stuck registration holds its setup
            await self.wait()
        if errors:
            for later in errors[1:]:
                errors[0].add_note(f"another child suspension also failed: {later!r}")
            raise errors[0]

    def cancel_all(self) -> None:
        if self._canceling:
            return
        self._canceling = True
        try:
            for setup in tuple(self._setup_tasks):
                if not setup.done() and not setup.cancelling():
                    setup.cancel()
            for instance_id in tuple(self._cancellers):
                self._request_cancellation(instance_id, "session_abort")
        finally:
            self._canceling = False

    @property
    def running(self) -> bool:
        return bool(self._cancellers)

    @property
    def active_descriptions(self) -> tuple[str, ...]:
        return tuple(self._descriptions.values())

    @property
    def active_instance_ids(self) -> frozenset[str]:
        return frozenset(self._cancellers)

    def owned_running(self, parent_instance_id: str) -> tuple[tuple[str, str], ...]:
        return tuple(
            (instance_id, self._descriptions.get(instance_id, "background task"))
            for instance_id in self._cancellers
            if self._parent_ids.get(instance_id) == parent_instance_id
        )

    def mark_stalled(self, instance_id: str, can_wake_again: Callable[[], bool]) -> None:
        """Record an idle child that published its stall; it waits until cleared."""
        self._stalled[instance_id] = can_wake_again

    def clear_stalled(self, instance_id: str) -> None:
        self._stalled.pop(instance_id, None)

    def owned_wake_sources(self, parent_instance_id: str) -> tuple[tuple[str, str], ...]:
        """Owned children that run or can still wake; a stalled idle child cannot."""
        return tuple(
            (child, description)
            for child, description in self.owned_running(parent_instance_id)
            if (check := self._stalled.get(child)) is None or check()
        )

    def owns_wake_source(self, parent_instance_id: str) -> bool:
        return bool(self.owned_wake_sources(parent_instance_id))

    async def wait_for_store_closes(self) -> None:
        """Wait until all scheduled child-store lease releases finish."""

        while self._store_close_tasks:
            close_tasks = tuple(self._store_close_tasks)
            try:
                # Shield: close tasks are shared, so one canceled waiter must not
                # cancel the release that other waiters are gathering.
                await asyncio.gather(*map(asyncio.shield, close_tasks))
            except Exception:
                self._observed_close_failures.update(
                    task
                    for task in close_tasks
                    if task.done() and not task.cancelled() and task.exception() is not None
                )
                raise
            # A completed task can still be registered when its done callbacks
            # have not run. Do not loop on a gather that returns synchronously.
            self._store_close_tasks.difference_update(close_tasks)

    async def wait(self) -> None:
        current = asyncio.current_task()
        while True:
            setups = self._setup_tasks - {current}
            for instance_id, watcher in tuple(self._watchers.items()):
                if watcher.done():
                    self.unregister(instance_id)
            watchers = tuple(
                watcher for watcher in self._watchers.values() if watcher is not current
            )
            # Snapshot watchers before setup drains: they can unregister during cleanup.
            if setups:
                await asyncio.wait(setups)
            if watchers:
                await asyncio.gather(*watchers, return_exceptions=True)
            elif not setups:
                await self.wait_for_store_closes()
                return
