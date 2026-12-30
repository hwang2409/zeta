"""Bind collection and logical acceptance to an active session runtime."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..core.store._child_runs import child_run_segments
from ..session_incarnation import current_owner
from .collector import WatchCollector
from .dispatch import RECONCILE_SECONDS, WatchDispatch
from .references import WatchOwner
from .service import WatchAccess, WatchService

if TYPE_CHECKING:
    from ..agent.pending_delivery import StepDeliveryFlow

_LOG = logging.getLogger(__name__)


class RuntimeWatches:
    """One destination reconciler; the root runtime also runs discovery.

    The repo election still arbitrates discovery from other host runtimes.
    Closing the runtime joins both loops before the store loses its lease.
    """

    def __init__(
        self, flow: StepDeliveryFlow, session_id: str, run_id: str | None,
        refresh: Callable[[], None],
    ) -> None:
        self.flow = flow
        self.session_id = session_id
        self.run_id = run_id
        self._refresh = refresh
        self.service: WatchService | None = None
        self.pending_count = 0
        self._stop = asyncio.Event()
        self._tasks: tuple[asyncio.Task[None], ...] = ()

    async def start(self) -> None:
        lease = self.flow.store._storage_lease
        root = await asyncio.to_thread(current_owner, lease.home, self.session_id)
        if root is None or self._stop.is_set():
            return
        owner = WatchOwner(root, self.run_id)
        access = WatchAccess("host", False, self._can_read_child)
        self.service = WatchService(lease, owner, access)
        dispatch = WatchDispatch(owner, lease, self.flow, access.permits)
        await self._reconcile(dispatch)
        if self._stop.is_set():
            return
        self._tasks = (asyncio.create_task(self._deliver(dispatch)),)
        if self.run_id is None:
            self._tasks += (asyncio.create_task(self._collect(WatchCollector(lease))),)

    def _can_read_child(self, handle: str) -> bool:
        try:
            parts = child_run_segments(self.session_id, handle)
            parent = child_run_segments(self.session_id, self.run_id)
            return len(parts) > len(parent) and parts[:len(parent)] == parent
        except ValueError:
            return False

    async def _reconcile(self, dispatch: WatchDispatch) -> None:
        try:
            count = await dispatch.reconcile()
        except (OSError, ValueError):
            _LOG.warning("watch destination could not be reconciled", exc_info=True)
            return
        if count != self.pending_count:
            self.pending_count = count
            if self.run_id is not None:
                self._refresh()

    async def _tick(self, seconds: float) -> bool:
        try:
            async with asyncio.timeout(seconds):
                await self._stop.wait()
        except TimeoutError:
            return True
        return False

    async def _deliver(self, dispatch: WatchDispatch) -> None:
        while await self._tick(RECONCILE_SECONDS):
            await self._reconcile(dispatch)

    async def _collect(self, collector: WatchCollector) -> None:
        try:
            while not self._stop.is_set():
                try:
                    await asyncio.to_thread(collector.step)
                except (OSError, ValueError):
                    _LOG.warning("watch discovery could not be reconciled", exc_info=True)
                await self._tick(5)
        finally:
            await asyncio.to_thread(collector.close)

    async def close(self) -> None:
        self._stop.set()
        await asyncio.gather(*self._tasks)
