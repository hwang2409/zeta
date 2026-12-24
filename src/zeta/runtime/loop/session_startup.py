"""Start one resident session and recover its tree before provider work."""

from __future__ import annotations

import asyncio
import itertools
import logging
import os
from collections.abc import Callable

from ...agent import recovery_lease
from ...core.checkpoints.mutation import ConversationDedupeConflict
from ...core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    BudgetEnableBusy,
    ExternalHarnessBudgetRefusal,
    SessionTreeBudget,
    format_resident_assignment_status,
)
from ...core.session_tree_budget.ledger import (
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
    BudgetConflict,
    BudgetError,
    BudgetLimits,
    BudgetSnapshot,
    BudgetUpdate,
    BudgetWindowPolicy,
    BudgetWindowSnapshot,
    compare_budget_config,
)
from ...protocol.types import StreamEvent, StreamEventType
from ...storage_format import (
    StorageFeature,
    feature_enabled,
    open_writer,
    storage_upgrade,
)

logger = logging.getLogger(__name__)
# Seconds before each re-drain of a window outbox that a drain could not deliver; the last repeats.
_WINDOW_REDRAIN_DELAYS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)


class SessionStartupMixin:
    _budget_window_redrain: asyncio.Task[None] | None = None

    async def prepare_session_tree_budget(self) -> SessionTreeBudget | None:
        return await self.configure_session_tree_budget()

    def _budget_tree_busy(self, busy: Callable[[], bool] | None) -> bool:
        return bool(
            (busy is not None and busy())
            or self.store.agent_children()
            or self.has_running_work
            or self.notification_turn_state != "idle"
            or (self.memory_reconciler is not None and self.memory_reconciler.reconciling)
        )

    async def configure_session_tree_budget(
        self, limits: BudgetLimits | None = None, *, window_policy: BudgetWindowPolicy | None = None,
        assignment_limit: int | None = None, busy: Callable[[], bool] | None = None,
    ) -> SessionTreeBudget | None:
        admission = self.context_assembler.request_admission
        if self._budget_startup is None:
            if limits is not None or assignment_limit is not None:
                raise BudgetEnableBusy("session tree is not an idle root")
            return admission.tree_budget
        async with self._budget_startup:
            owner = admission.tree_budget
            if owner is None and (self._budget_home is not None or limits is not None):
                execution = self.store.execution_lease
                candidate = SessionTreeBudget(
                    self.store.session_dir.parent.parent, self.store.session_id, execution.epoch,
                )
                if limits is not None:
                    current = await candidate.snapshot()
                    upgrading = (
                        current is not None
                        and assignment_limit is not None
                        and isinstance(current, BudgetWindowSnapshot)
                        and current.assignments is None
                    )
                    if current is not None:
                        compare_budget_config(
                            current, limits, window_policy,
                            assignment_limit=assignment_limit, allow_resident_upgrade=upgrading,
                        )
                    if (current is None or upgrading) and self._budget_tree_busy(busy):
                        raise BudgetEnableBusy("session tree is not idle")
                    if upgrading:
                        await candidate.recover(execution)
                    # The startup lock also gates memory dispatch. Install the durable
                    # owner even if publication completes as the RPC is canceled.
                    try:
                        await candidate.create(
                            limits, window_policy=window_policy, assignment_limit=assignment_limit,
                        )
                    finally:
                        if (snapshot := await candidate.snapshot()) is not None:
                            self._bind_budget(candidate, snapshot)
                if (snapshot := await candidate.recover(execution)) is not None:
                    self._bind_budget(candidate, snapshot)
                self._budget_home = None
            elif limits is not None:
                current = await owner.snapshot()
                upgrading = (
                    current is not None
                    and assignment_limit is not None
                    and isinstance(current, BudgetWindowSnapshot)
                    and current.assignments is None
                )
                if current is not None:
                    compare_budget_config(
                        current, limits, window_policy,
                        assignment_limit=assignment_limit, allow_resident_upgrade=upgrading,
                    )
                if (current is None or upgrading) and self._budget_tree_busy(busy):
                    raise BudgetEnableBusy("session tree is not idle")
                snapshot = await owner.create(
                    limits, window_policy=window_policy, assignment_limit=assignment_limit,
                )
                self._bind_budget(owner, snapshot)
            owner = admission.tree_budget
        if limits is not None and owner is not None and owner.on_window_events is not None:
            await owner.snapshot()
        return owner

    async def slash_resident_budget(
        self, args: str, *, busy: Callable[[], bool] | None = None,
    ) -> str:
        tokens = args.split()
        if not tokens:
            try:
                owner = await self.prepare_session_tree_budget()
                snapshot = await owner.snapshot() if owner is not None else self.session_tree_budget_snapshot
            except BudgetError as exc:
                return f"resident budget unavailable: {exc}"
            if snapshot is not None:
                self.session_tree_budget_snapshot = snapshot
            assignments = snapshot.assignments if isinstance(snapshot, BudgetWindowSnapshot) else None
            return format_resident_assignment_status(assignments, header=True)
        if tokens != ["enable"]:
            return "usage: /resident-budget [enable]"
        if self._budget_startup is None:
            return "resident budget requires an idle top-level root session"
        home = self.store.session_dir.parent.parent
        def _home_epoch() -> int:
            with open_writer(home) as writer:
                return writer.observed_epoch
        epoch = await asyncio.to_thread(_home_epoch)
        if not feature_enabled(epoch, StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1):
            upgrade = storage_upgrade(epoch)
            return upgrade.notice() if upgrade is not None else "resident session tree budget requires an advanced storage epoch"
        try:
            owner = await self.configure_session_tree_budget(
                RESIDENT_LIMITS,
                window_policy=RESIDENT_WINDOW_POLICY,
                assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
                busy=busy,
            )
        except BudgetEnableBusy as exc:
            return f"resident budget unchanged: {exc}"
        except BudgetConflict:
            return "resident budget conflict: existing session tree budget configuration is immutable"
        except BudgetError as exc:
            return f"resident budget unavailable: {exc}"
        snapshot = await owner.snapshot() if owner is not None else self.session_tree_budget_snapshot
        if snapshot is not None:
            self.session_tree_budget_snapshot = snapshot
        assignments = snapshot.assignments if isinstance(snapshot, BudgetWindowSnapshot) else None
        return format_resident_assignment_status(assignments, header=True)

    def _bind_budget(self, owner: SessionTreeBudget, snapshot: BudgetSnapshot | BudgetWindowSnapshot) -> None:
        self.session_tree_budget_snapshot = snapshot
        owner.on_update = self._publish_budget_update
        if self._activated and isinstance(snapshot, BudgetWindowSnapshot):
            owner.on_window_events = self._drain_budget_window_events
        self.context_assembler.request_admission.tree_budget = owner

    async def _drain_budget_window_events(self, pending: tuple[dict, ...]) -> None:
        if not await self._deliver_budget_window_events(pending):
            self._schedule_budget_window_redrain()

    async def _deliver_budget_window_events(self, pending: tuple[dict, ...]) -> bool:
        """Append, publish, then acknowledge each event in outbox order; False leaves the rest pending."""
        owner = self.context_assembler.request_admission.tree_budget
        assert owner is not None
        for event in pending:
            try:
                delta = await self.store.append_budget_window_event_async(event)
            except ConversationDedupeConflict:
                raise
            except Exception:
                logger.warning("could not append session tree budget window event", exc_info=True)
                return False
            if delta.duplicate is False:
                (entry,) = delta.committed_entries
                try:
                    self._publish_background_event(StreamEvent(
                        StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED, data=entry.data, row_seq=entry.seq,
                    ))
                except Exception:
                    logger.warning("could not publish session tree budget window event", exc_info=True)
            try:
                await owner._ack_window_event(event["event_id"])
            except BudgetError:
                logger.warning("could not acknowledge session tree budget window event", exc_info=True)
                return False
        return True

    def _schedule_budget_window_redrain(self) -> None:
        # A quiet session has no later budget update to drain the outbox; close cancels this tracked task.
        if self._closed or (self._budget_window_redrain is not None and not self._budget_window_redrain.done()):
            return
        self._budget_window_redrain = self._create_task(self._redrain_budget_window_events())

    async def _redrain_budget_window_events(self) -> None:
        owner = self.context_assembler.request_admission.tree_budget
        assert owner is not None
        for attempt in itertools.count():
            await self._budget_window_redrain_wait(_WINDOW_REDRAIN_DELAYS[min(attempt, len(_WINDOW_REDRAIN_DELAYS) - 1)])
            try:
                pending = await owner._pending_window_events()
                if not pending or (
                    await self._deliver_budget_window_events(pending) and not await owner._pending_window_events()
                ):
                    return
            except BudgetError:
                logger.warning("could not read session tree budget window outbox", exc_info=True)
            except ConversationDedupeConflict:
                # A different row holds this event id; retrying cannot resolve it.
                logger.warning("session tree budget window event conflicts with its stored row", exc_info=True)
                return

    async def _budget_window_redrain_wait(self, delay: float) -> None:
        """Test seam: the backoff before the next outbox drain."""
        await asyncio.sleep(delay)

    def _publish_budget_update(self, update: BudgetUpdate) -> None:
        if update.snapshot is None:
            return
        self.session_tree_budget_snapshot = update.snapshot
        if isinstance(update.snapshot, BudgetWindowSnapshot):
            return
        for crossing in update.crossings:
            self._publish_background_event(StreamEvent(
                StreamEventType.SESSION_TREE_BUDGET_CHANGED,
                data={
                    "transition": crossing.transition, "metric": crossing.metric,
                    "source_session_id": crossing.source.session_id, "source_kind": crossing.source.kind,
                    "session_tree_budget": update.snapshot.to_wire(),
                },
            ))

    async def check_external_child_budget(self) -> None:
        if await self.prepare_session_tree_budget() is not None:
            raise ExternalHarnessBudgetRefusal()

    async def activate(self) -> None:
        """Run frontend startup hooks after the frontend installs its sinks."""
        if self._activated:
            return
        budget = await self.prepare_session_tree_budget()
        if self._activated:
            return
        self.store.bind_owner_thread()
        if self.mesh_status_owner is not None:
            await self.store.recover_wake_occurrences()
        self._activated = True
        if budget is not None and isinstance(self.session_tree_budget_snapshot, BudgetWindowSnapshot):
            budget.on_window_events = self._drain_budget_window_events
            await budget.snapshot()
        from ...attention_replies import AttentionReplies

        def recover_attention():
            try:
                os.stat("attention", dir_fd=self.store.directory_fd)
            except FileNotFoundError:
                return
            return AttentionReplies(
                self.store.session_dir.parent.parent, self.store.session_id,
                registry_state=self.tool_registry.project_registry_state,
                on_inbox_visible=self.notify_project_inbox_publication,
            ).recover()

        await asyncio.to_thread(recover_attention)
        await self._ensure_step_delivery()
        # a session restored on a held account arms its release before any wake
        self._notification_hold.refresh(self)
        for item in self._pending_task_recovery:
            await self.tool_registry.background_tasks.deliver_recovered_exit(item)
        self._pending_task_recovery = ()
        await self._recover_nested_approvals()
        await recovery_lease.activate_agent_children(self)
        self._background_owner.notification_recovery_ready(self.store)
        self.session_start()
        if self.mesh_status_owner is not None and self.store.delivery_fold.wake_retry_batch() is not None:
            self._background_owner.notify_wake()
        account_runtime = getattr(getattr(self, "account_context", None), "account_runtime", None)
        if account_runtime is not None:
            account_runtime.start_usage_refresh()
        if self.memory_reconciler is not None:
            self.memory_reconciler.activity()
        await self._activate_project_inbox()
        await self._activate_relay()
        # Render now; MCP-dependent operations await the background connection.
        if not self._mcp_mount_attempted and self._mcp_mount_task is None:
            self._mcp_mount_task = asyncio.create_task(self._mount_mcp_servers())
