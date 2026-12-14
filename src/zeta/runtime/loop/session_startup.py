"""Start one resident session and recover its tree before provider work."""

from __future__ import annotations

import asyncio
import os

from ...agent import recovery_lease
from ...core.session_tree_budget import ExternalHarnessBudgetRefusal, SessionTreeBudget


class SessionStartupMixin:
    async def prepare_session_tree_budget(self) -> SessionTreeBudget | None:
        admission = self.context_assembler.request_admission
        if self._budget_home is not None:
            assert self._budget_startup is not None
            async with self._budget_startup:
                if self._budget_home is not None:
                    execution = self.store.execution_lease
                    owner = SessionTreeBudget(self._budget_home, self.store.session_id, execution.epoch)
                    if await owner.recover(execution) is not None:
                        admission.tree_budget = owner
                    self._budget_home = None
        return admission.tree_budget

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
