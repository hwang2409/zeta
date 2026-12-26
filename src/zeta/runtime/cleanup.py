"""Release a frontend's session resources, including partial activation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import TYPE_CHECKING, Any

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
