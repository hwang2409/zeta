"""Own AutoMemory offloads and the storage lease they can use."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from ..runtime.offload import JoinedLifetime
from ..storage_format import WriterLease

_LOG = logging.getLogger(__name__)


class AutoMemoryStorage:
    """Keep local effects live through waiter cancellation, but not past close."""

    def __init__(self, lease: WriterLease) -> None:
        self.lease = lease
        self._effects: set[asyncio.Task[Any]] = set()
        self._sealed = False
        self._close_task: asyncio.Task[None] | None = None

    def _start[**P, R](self, call: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> asyncio.Task[R]:
        if self._sealed:
            raise RuntimeError("automatic memory storage is closed")
        task = asyncio.create_task(asyncio.to_thread(call, *args, **kwargs))
        self._effects.add(task)
        task.add_done_callback(self._effects.discard)
        return task

    async def run[**P, R](self, call: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        lifetime = JoinedLifetime()
        task = self._start(call, *args, **kwargs)
        await lifetime.join("automatic memory storage effect", task)
        lifetime.finish()
        return task.result()

    def record_diagnostic[**P](self, call: Callable[P, None], /, *args: P.args, **kwargs: P.kwargs) -> None:
        if self._sealed:
            return

        def report(task: asyncio.Task[None]) -> None:
            if not task.cancelled() and (error := task.exception()) is not None:
                _LOG.warning("memory diagnostics row was not written: %s", type(error).__name__)

        self._start(call, *args, **kwargs).add_done_callback(report)

    async def close(self, worker: asyncio.Task[None] | None, grace_seconds: float) -> None:
        """Stop the producer, seal admission, and release only after local work settles."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._shutdown(worker, grace_seconds))
        lifetime = JoinedLifetime()
        await lifetime.join("automatic memory close", self._close_task)
        lifetime.finish()

    async def _shutdown(self, worker: asyncio.Task[None] | None, grace_seconds: float) -> None:
        lifetime = JoinedLifetime()
        if worker is not None:
            await lifetime.step("automatic memory worker stop", self._stop_worker(worker, grace_seconds))
        self._sealed = True
        # Awaited effects report to their caller; diagnostics report to the logger.
        await asyncio.gather(*self._effects, return_exceptions=True)
        await lifetime.step("automatic memory lease close", asyncio.to_thread(self.lease.close))
        lifetime.finish()

    @staticmethod
    async def _stop_worker(worker: asyncio.Task[None], grace_seconds: float) -> None:
        done, _ = await asyncio.wait({worker}, timeout=grace_seconds)
        if not done:
            worker.cancel()
        (outcome,) = await asyncio.gather(worker, return_exceptions=True)
        if isinstance(outcome, BaseException) and not worker.cancelled():
            raise outcome
