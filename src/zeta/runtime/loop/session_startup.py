"""Start one resident session and recover its tree before provider work."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable

from ...agent import recovery_lease
from ...core.session_tree_budget import (
    BudgetEnableBusy,
    BudgetLimits,
    BudgetUpdate,
    ExternalHarnessBudgetRefusal,
    SessionTreeBudget,
)
from ...protocol.types import StreamEvent, StreamEventType


class SessionStartupMixin:
    async def prepare_session_tree_budget(self) -> SessionTreeBudget | None:
        return await self.configure_session_tree_budget()

    async def configure_session_tree_budget(
        self, limits: BudgetLimits | None = None, *, busy: Callable[[], bool] | None = None,
    ) -> SessionTreeBudget | None:
        admission = self.context_assembler.request_admission
        if self._budget_startup is None:
            if limits is not None:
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
                    if current is None and (
                        (busy is not None and busy()) or self.store.agent_children()
                        or self.has_running_work or self.notification_turn_state != "idle"
                        or (self.memory_reconciler is not None and self.memory_reconciler.reconciling)
                    ):
                        raise BudgetEnableBusy("session tree is not idle")
                    # The startup lock also gates memory dispatch. Install the durable
                    # owner even if publication completes as the RPC is canceled.
                    try:
                        await candidate.create(limits)
                    finally:
                        if (snapshot := await candidate.snapshot()) is not None:
                            self.session_tree_budget_snapshot = snapshot
                            candidate.on_update = self._publish_budget_update
                            admission.tree_budget = candidate
                if (snapshot := await candidate.recover(execution)) is not None:
                    self.session_tree_budget_snapshot = snapshot
                    candidate.on_update = self._publish_budget_update
                    admission.tree_budget = candidate
                self._budget_home = None
            elif limits is not None:
                await owner.create(limits)
            return admission.tree_budget

    def _publish_budget_update(self, update: BudgetUpdate) -> None:
        if update.snapshot is None:
            return
        self.session_tree_budget_snapshot = update.snapshot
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
        await self.prepare_session_tree_budget()
        if self._activated:
            return
        self.store.bind_owner_thread()
        self._activated = True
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
        for item in self._pending_task_recovery:
            await self.tool_registry.background_tasks.deliver_recovered_exit(item)
        self._pending_task_recovery = ()
        await self._recover_nested_approvals()
        await recovery_lease.activate_agent_children(self)
        self._background_owner.notification_recovery_ready(self.store)
        self.session_start()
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
