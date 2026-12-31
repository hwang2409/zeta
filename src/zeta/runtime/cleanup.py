"""Release a frontend's session resources, including partial activation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import TYPE_CHECKING, Any

from .offload import JoinedLifetime

if TYPE_CHECKING:
    from ..core.checkpoints.workspace import WorkspaceSnapshotStore
    from .loop import AgentLoop


async def close_session(
    loop: AgentLoop,
    snapshots: WorkspaceSnapshotStore | None = None,
    *,
    before_store_close: Callable[[], None] | None = None,
) -> None:
    """Stop writers before releasing either independent storage lease."""
    if getattr(loop, "_role_opened", None) is not None:
        if loop._role_close is None:
            loop._role_close = asyncio.create_task(_close_role(loop, snapshots, before_store_close))
        lifetime = JoinedLifetime()
        await lifetime.join("role runtime close", _wait_role_close(loop._role_close))
        lifetime.finish()
        return
    try:
        await loop.close()
    finally:
        try:
            loop.tool_registry.background_tasks.begin_shutdown(
                "runtime cleanup fallback"
            )
            await loop.tool_registry.background_tasks.close()
        finally:
            try:
                if before_store_close is not None:
                    before_store_close()
            finally:
                try:
                    if snapshots is not None:
                        await asyncio.to_thread(snapshots.close)
                finally:
                    await asyncio.to_thread(loop.store.close)


async def _wait_role_close(task: asyncio.Task[None]) -> None:
    await task


async def _close_role(loop, snapshots, before_store_close) -> None:
    lifetime = JoinedLifetime()
    if (activation := loop._role_activation) is not None:
        if not activation.done():
            activation.cancel()
        await asyncio.gather(activation, return_exceptions=True)
    from ..durable_roles.lane_supervisor import close_lane_supervisor

    await lifetime.step("lane supervisor close", close_lane_supervisor(loop))
    await lifetime.step("role runtime shutdown", loop.close())
    for source in loop._child_recovery_sources:
        await lifetime.step("role source tool registry close", source.tool_registry.close())
        await lifetime.step("role source producer join", source.source.owner.wait())
    tasks = loop.tool_registry.background_tasks
    await lifetime.step("role root producer join", loop._background_owner.wait())
    tasks.begin_shutdown("runtime cleanup fallback")
    await lifetime.step("role runtime background tasks", tasks.close())
    try:
        if before_store_close is not None:
            before_store_close()
    except BaseException as exc:  # noqa: BLE001 - finish releasing all owned resources
        lifetime.record("role frontend cleanup", exc)
    if snapshots is not None:
        await lifetime.step("role snapshots close", asyncio.to_thread(snapshots.close))
    if (homes := loop._role_opened.owned_homes) is not None:
        await lifetime.step("role source accounts close", homes.close())
    await lifetime.step("role stores and claim close", asyncio.to_thread(loop._role_opened.close))
    lifetime.finish()


class DeferredCancellation:
    """Record caller cancellation without canceling the cleanup it is waiting for."""

    def __init__(self) -> None:
        self.cancelled = False

    async def finish(self, awaitable: Awaitable[Any]) -> Any:
        task = asyncio.ensure_future(awaitable)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                self.cancelled = True
        return task.result()


class CloseOnce:
    """Run one root close; its failure reaches exactly one report.

    A waiter that receives the failure owns its report. When the close ends
    and no waiter is left to receive it (every waiter was cancelled),
    ``report`` gets it once.
    """

    def __init__(
        self,
        close: Coroutine[Any, Any, None],
        report: Callable[[BaseException], None],
    ) -> None:
        self._task = asyncio.create_task(close)
        self._report = report
        self._waiters = 0
        self._owned = False
        self._task.add_done_callback(lambda _task: self._report_unowned())

    def done(self) -> bool:
        return self._task.done()

    async def wait(self, *, finish_before_cancel: bool) -> None:
        """Wait for the close; ``finish_before_cancel`` holds a cancel until it ends."""
        cancelled: asyncio.CancelledError | None = None
        self._waiters += 1
        try:
            while not self._task.done():
                try:
                    await asyncio.wait((self._task,))
                except asyncio.CancelledError as exc:
                    if not finish_before_cancel:
                        raise
                    cancelled = cancelled or exc
            if cancelled is None:
                self._owned = True
        finally:
            self._waiters -= 1
            self._report_unowned()
        if cancelled is not None:
            raise cancelled
        self._task.result()

    def _report_unowned(self) -> None:
        task = self._task
        if self._owned or self._waiters or not task.done() or task.cancelled():
            return
        self._owned = True
        if (error := task.exception()) is not None:
            self._report(error)
