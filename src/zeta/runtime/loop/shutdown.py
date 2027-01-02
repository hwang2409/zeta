"""The close steps an agent loop runs after its producers stop."""

from __future__ import annotations

import asyncio

from ...agent.pending_delivery import SHUTDOWN_DELIVERY_TIMEOUT_SECONDS


class LoopShutdownMixin:
    async def _close_delivery_resources(
        self, *, background_task_cause: str
    ) -> tuple[str, ...]:
        killed: tuple[str, ...] = ()
        try:
            self.tool_registry.background_tasks.begin_shutdown(background_task_cause)
            killed = await self.tool_registry.close()
            late_tasks = tuple(self._tracked_tasks)
            if late_tasks:
                done, pending = await asyncio.wait(
                    late_tasks, timeout=SHUTDOWN_DELIVERY_TIMEOUT_SECONDS
                )
                if pending:
                    for task in pending:
                        task.cancel()
                    if (error := self._background_owner.first_storage_failure) is not None:
                        raise error
                    raise RuntimeError("shutdown delivery admission timed out")
                for task in done:
                    # A late task cancelled with its turn is shutdown, not a close failure.
                    if not task.cancelled():
                        task.result()
        finally:
            if self.agent_depth == 0:
                await self._background_owner.wait_for_store_closes()
                if self.step_delivery is not None:
                    await self._background_owner.conversation_channel.unregister_delivery_flow(
                        None
                    )
                    self.step_delivery = None
                await self.store._to_thread_store(
                    self._background_owner.close_leases
                )
                # Last: a wake is advisory, so its close never skips store closes or leases.
                await self._close_project_inbox_wake()
        return killed
    async def _close_runtime_tasks(self, cancel_background: bool) -> None:
        tracked_tasks = tuple(
            task
            for task in self._tracked_tasks
            if cancel_background
            or task not in self._background_child_watchers.values()
        )
        for task in tracked_tasks:
            task.cancel()
        await asyncio.gather(*tracked_tasks, return_exceptions=True)
        if self.hooks is not None:
            await self.hooks.close()
        if self._mcp_mount_task is not None and not self._mcp_mount_task.done():
            self._mcp_mount_task.cancel()
            await asyncio.gather(self._mcp_mount_task, return_exceptions=True)
        await self.close_mcp_management()
        if self._mcp_mount is not None:
            await self._mcp_mount.close()
            self._mcp_mount = None
