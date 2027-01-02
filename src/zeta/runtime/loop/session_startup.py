"""Start one resident session and recover its tree before provider work."""

from __future__ import annotations

import asyncio
import itertools
import logging
import os
import uuid
from collections.abc import Callable
from typing import Any

from ...agent import recovery_lease
from ...core.checkpoints.mutation import ConversationDedupeConflict
from ...core.session_tree_budget import (
    NO_CEILING,
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
    BudgetConfig,
    BudgetConflict,
    BudgetEnableBusy,
    BudgetError,
    BudgetLedgerFullConflict,
    BudgetLimits,
    BudgetMutationResult,
    BudgetNotConfiguredError,
    BudgetOperationLimitError,
    BudgetRecovery,
    BudgetSnapshot,
    BudgetUpdate,
    BudgetWindowPolicy,
    BudgetWindowSnapshot,
    ExternalHarnessBudgetRefusal,
    SessionTreeBudget,
    compare_budget_config,
    format_resident_assignment_status,
    resident_limits,
)
from ...protocol.types import StreamEvent, StreamEventType
from ...storage_format import (
    StorageFeature,
    feature_enabled,
    open_writer,
    storage_upgrade,
)
from ..offload import JoinedLifetime, await_joined_offload, join_offload
from .resume_notice import announce_resume

logger = logging.getLogger(__name__)
# Seconds before each re-drain of a window outbox that a drain could not deliver; the last repeats.
_WINDOW_REDRAIN_DELAYS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
_RESIDENT_FLAGS = ("no-assignment-ceiling", "no-token-ceiling")
_RESIDENT_USAGE = "usage: /resident-budget [enable [no-assignment-ceiling] [no-token-ceiling]]"


def _resident_target(tokens: list[str]) -> tuple[BudgetLimits, int] | None:
    """The resident ceilings `/resident-budget enable [no-...]` asks for; the default caps both."""
    flags = tokens[1:]
    if tokens[:1] != ["enable"] or len(set(flags)) != len(flags) or any(f not in _RESIDENT_FLAGS for f in flags):
        return None
    return (
        resident_limits(token_ceiling="no-token-ceiling" not in flags),
        NO_CEILING if "no-assignment-ceiling" in flags else RESIDENT_ASSIGNMENT_LIMIT,
    )


def _resident_status(snapshot: BudgetSnapshot | BudgetWindowSnapshot | None) -> str:
    if not isinstance(snapshot, BudgetWindowSnapshot):
        return format_resident_assignment_status(None, header=True)
    return format_resident_assignment_status(snapshot.assignments, header=True, token_limit=snapshot.limits.tokens)


class SessionStartupMixin:
    _budget_window_redrain: asyncio.Task[None] | None = None
    _child_recovery_sources: tuple[Any, ...] = ()
    _role_opened: Any = None
    _role_activation: asyncio.Task[None] | None = None
    _role_close: asyncio.Task[None] | None = None
    # The host's upgrade fence (`RoleHost`), set by a host that has one; lanes start nothing while it is paused.
    role_host: Any = None
    _lane_supervisor: Any = None
    # A serve host's work-changed sink (any thread): the lane supervisor calls it when its `live` flips.
    work_changed_sink: Callable[[], None] | None = None
    _lane_notices: tuple[str, ...] = ()
    _recovery_source: Any = None

    def show_model_notice(self, event: StreamEvent | None) -> None:
        """Show a ``model_successor`` notice now, or at the next turn start when no frontend listens yet."""
        if event is None:
            return
        if self._background_event_sink is not None:
            self._background_event_sink(event)
        else:
            self._model_notices.append(event)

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
                    current = await candidate.durable_state()
                    snapshot = current.projection
                    upgrading = (
                        snapshot is not None
                        and assignment_limit is not None
                        and isinstance(snapshot, BudgetWindowSnapshot)
                        and snapshot.assignments is None
                    )
                    if snapshot is not None:
                        compare_budget_config(
                            snapshot, limits, window_policy,
                            assignment_limit=assignment_limit, allow_resident_upgrade=upgrading,
                        )
                    if (current.state in ("absent", "cleared") or upgrading) and self._budget_tree_busy(busy):
                        raise BudgetEnableBusy("session tree is not idle")
                    if upgrading or current.state == "cleared":
                        await candidate.recover(execution)
                    # The startup lock also gates memory dispatch. Install the durable
                    # owner even if publication completes as the RPC is canceled.
                    try:
                        await candidate.create(
                            limits, window_policy=window_policy, assignment_limit=assignment_limit,
                        )
                    finally:
                        recovery = await candidate.durable_state()
                        if recovery.owner_required:
                            self._bind_budget(candidate, recovery)
                recovery = await candidate.recover(execution)
                if recovery.owner_required:
                    self._bind_budget(candidate, recovery)
                self._budget_home = None
            elif limits is not None:
                current = await owner.durable_state()
                snapshot = current.projection
                upgrading = (
                    snapshot is not None
                    and assignment_limit is not None
                    and isinstance(snapshot, BudgetWindowSnapshot)
                    and snapshot.assignments is None
                )
                if snapshot is not None:
                    compare_budget_config(
                        snapshot, limits, window_policy,
                        assignment_limit=assignment_limit, allow_resident_upgrade=upgrading,
                    )
                if (current.state in ("absent", "cleared") or upgrading) and self._budget_tree_busy(busy):
                    raise BudgetEnableBusy("session tree is not idle")
                if current.state == "cleared":
                    # Drain the cleared root's outbox first; create refuses a non-empty one.
                    await owner.snapshot()
                await owner.create(
                    limits, window_policy=window_policy, assignment_limit=assignment_limit,
                )
                recovery = await owner.durable_state()
                if current.state == "cleared" and assignment_limit is not None:
                    # v4 revision N becomes v3 revision 0: the only path where the revision goes down.
                    self._budget_config_revision = -1
                self._bind_budget(owner, recovery)
            owner = admission.tree_budget
        if limits is not None and owner is not None and owner.on_window_events is not None:
            await owner.snapshot()
        return owner

    async def set_session_tree_budget(
        self,
        operation_id: str,
        request: BudgetConfig | None,
    ) -> BudgetMutationResult:
        """Replace or clear this root's budget, reconcile resident state, and publish one event."""
        owner = await self.prepare_session_tree_budget()
        if owner is None:
            raise BudgetNotConfiguredError("session tree budget is not configured")
        result = await owner.set_config(operation_id, request)
        if result.committed:
            try:
                self._publish_background_event(StreamEvent(
                    StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED,
                    data=result.event_data(),
                ))
            except Exception:
                logger.warning("could not publish session tree budget config change event", exc_info=True)
        return result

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
            return _resident_status(snapshot)
        target = _resident_target(tokens)
        if target is None:
            return _RESIDENT_USAGE
        if self._budget_startup is None:
            return "resident budget requires an idle top-level root session"
        limits, assignment_limit = target
        home = self.store.session_dir.parent.parent
        def _home_epoch() -> int:
            with open_writer(home) as writer:
                return writer.observed_epoch
        epoch = await asyncio.to_thread(_home_epoch)
        uncapped = assignment_limit == NO_CEILING or limits.token_limit == NO_CEILING
        feature = (
            StorageFeature.SESSION_TREE_BUDGET_RESIDENT_CEILINGS if uncapped
            else StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1
        )
        if not feature_enabled(epoch, feature):
            upgrade = storage_upgrade(epoch)
            return upgrade.notice() if upgrade is not None else "resident session tree budget requires an advanced storage epoch"
        try:
            owner = await self.prepare_session_tree_budget()
            current = None if owner is None else (await owner.durable_state()).projection
            if isinstance(current, BudgetWindowSnapshot) and current.assignments is not None:
                # A resident root: change only a real difference, so a repeated
                # enable writes no receipt and emits no event.
                if (BudgetLimits.from_counters(current.limits), current.assignments.limit) != target:
                    try:
                        await self.set_session_tree_budget(
                            uuid.uuid4().hex, BudgetConfig(limits, RESIDENT_WINDOW_POLICY, assignment_limit),
                        )
                    except BudgetLedgerFullConflict:
                        return "resident budget conflict: the budget ledger has no room for this change"
                    except BudgetConflict:
                        return "resident budget conflict: today's use is above the default ceiling"
            else:
                if isinstance(current, BudgetWindowSnapshot) and uncapped:
                    # A version-2 root upgrades only to the default ceilings; the
                    # chosen ceilings follow as one change in the same command.
                    owner = await self.configure_session_tree_budget(
                        RESIDENT_LIMITS, window_policy=RESIDENT_WINDOW_POLICY,
                        assignment_limit=RESIDENT_ASSIGNMENT_LIMIT, busy=busy,
                    )
                    try:
                        await self.set_session_tree_budget(
                            uuid.uuid4().hex, BudgetConfig(limits, RESIDENT_WINDOW_POLICY, assignment_limit),
                        )
                    except BudgetError as exc:
                        return f"resident budget enabled with default ceilings; change failed: {exc}"
                else:
                    owner = await self.configure_session_tree_budget(
                        limits, window_policy=RESIDENT_WINDOW_POLICY, assignment_limit=assignment_limit, busy=busy,
                    )
        except BudgetEnableBusy as exc:
            return f"resident budget unchanged: {exc}"
        except BudgetConflict:
            return "resident budget conflict: existing session tree budget configuration is immutable"
        except BudgetOperationLimitError:
            return "resident budget unchanged: this root has used its 64 budget changes"
        except BudgetError as exc:
            return f"resident budget unavailable: {exc}"
        snapshot = await owner.snapshot() if owner is not None else self.session_tree_budget_snapshot
        if snapshot is not None:
            self.session_tree_budget_snapshot = snapshot
        return _resident_status(snapshot)

    def _bind_budget(self, owner: SessionTreeBudget, recovery: BudgetRecovery) -> None:
        self._reconcile_budget_state(recovery)
        owner.on_update = self._publish_budget_update
        owner.on_reconcile = self._reconcile_budget_state
        if self._activated:
            owner.on_window_events = self._drain_budget_window_events
        self.context_assembler.request_admission.tree_budget = owner

    def _reconcile_budget_state(self, recovery: BudgetRecovery) -> None:
        if recovery.configuration_revision < self._budget_config_revision:
            return
        self._budget_config_revision = recovery.configuration_revision
        self.session_tree_budget_snapshot = recovery.projection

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
        if update.configuration_revision is not None and update.configuration_revision < self._budget_config_revision:
            return
        if update.snapshot is not None and (
            update.configuration_revision is None or update.configuration_revision == self._budget_config_revision
        ):
            self.session_tree_budget_snapshot = update.snapshot
        for crossing in update.crossings:
            crossing_snap = crossing.snapshot if crossing.snapshot is not None else update.snapshot
            if not isinstance(crossing_snap, BudgetSnapshot):
                continue
            self._publish_background_event(StreamEvent(
                StreamEventType.SESSION_TREE_BUDGET_CHANGED,
                data={
                    "transition": crossing.transition, "metric": crossing.metric,
                    "source_session_id": crossing.source.session_id, "source_kind": crossing.source.kind,
                    "session_tree_budget": crossing_snap.to_wire(),
                },
            ))

    async def check_external_child_budget(self) -> None:
        owner = await self.prepare_session_tree_budget()
        if owner is not None and (await owner.durable_state()).state == "active":
            raise ExternalHarnessBudgetRefusal()

    async def activate(self) -> None:
        """Run frontend startup hooks after the frontend installs its sinks."""
        if self._role_opened is None:
            await self._activate_session()
        elif self._role_close is None:
            if self._role_activation is None:
                self._role_activation = asyncio.create_task(self._activate_role())
            await self._role_activation

    async def _activate_role(self) -> None:
        for prepare in self._role_opened.sources:
            source, cancelled = await join_offload(prepare, self.tool_registry.enforce_approvals)
            self._child_recovery_sources += (source,)
            if cancelled is not None:
                raise cancelled
        await self._activate_session()
        from ...durable_roles.lane_supervisor import start_lane_supervisor

        start_lane_supervisor(self)

    async def _close_role_producers(self, lifetime: JoinedLifetime, background_task_cause: str) -> None:
        # Role teardown must still quiesce root producers if an earlier component failed.
        await lifetime.step("role project recovery close", self._close_project_context_recovery())
        if self.memory_reconciler is not None:
            await lifetime.step("role memory close", self.memory_reconciler.close())
        self._background_owner.set_wake_callback(None)
        self._notification_hold.close()
        await lifetime.step("role relay close", self._close_relay())
        await lifetime.step("role transcript refresh close", self._drain_transcript_refreshes())
        self.tool_registry.background_tasks.begin_shutdown(background_task_cause)
        await lifetime.step(
            "role root child close", self._background_owner.close_children(join_registrations=True),
        )

    async def _activate_session(self) -> None:
        if self._activated:
            return
        if self.one_shot and self.memory_reconciler is not None:
            # before any recovery step can append: a one-shot exits after its turn, so it
            # extracts only its own rows and leaves a large backlog to the next long-lived owner
            self.memory_reconciler.own_rows_only()
        budget = await self.prepare_session_tree_budget()
        if self._activated:
            return
        self.store.bind_owner_thread()
        self._activated = True
        resumed = self.agent_depth == 0 and bool(self.store.branch_refs())
        if budget is not None:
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

        await await_joined_offload(recover_attention)
        flow = await self._ensure_step_delivery()
        # a session restored on a held account arms its release before any wake
        self._notification_hold.refresh(self)
        for item in self._pending_task_recovery:
            await self.tool_registry.background_tasks.deliver_recovered_exit(item)
        self._pending_task_recovery = ()
        await self._recover_nested_approvals()
        reattached = await recovery_lease.activate_agent_children(self)
        self._background_owner.notification_recovery_ready(self.store)
        if resumed:
            await announce_resume(self, reattached)
        await self._activate_fleet_receiver(flow)
        self.session_start()
        account_runtime = getattr(getattr(self, "account_context", None), "account_runtime", None)
        if account_runtime is not None:
            account_runtime.start_refresh()
        if self.memory_reconciler is not None:
            self.memory_reconciler.activity()
        await self._activate_project_inbox()
        await self._activate_relay()
        await self._activate_fleet_presence()
        # Render now; MCP-dependent operations await the background connection.
        if not self._mcp_mount_attempted and self._mcp_mount_task is None:
            self._mcp_mount_task = asyncio.create_task(self._mount_mcp_servers())
