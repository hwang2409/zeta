"""One periodic background job for an account home, off the event loop, with a bounded stop."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .registry import AccountId

logger = logging.getLogger(__name__)

STOP_WAIT_SECONDS = 5.0

# The job gets the accounts woken since its last run, each with the youngest data age that
# still satisfies the wake: a listing checked less than ``min_age`` seconds ago is fresh enough.
Job = Callable[[Mapping["AccountId", float]], Awaitable[None]]


class AccountRefresher:
    """Run ``job`` every ``period`` seconds and on ``wake``, one run at a time.

    Each run is ``asyncio.run`` on a worker thread, so file locks and requests never
    block the caller's loop. ``stop`` cancels a run in flight; ``join`` waits a bounded time.
    """

    def __init__(self, job: Job, *, period: float, first_delay: float, name: str) -> None:
        self._job = job
        self._period = period
        self._first_delay = first_delay
        self._name = name
        self._lock = threading.Lock()
        self._stopped = False
        self._wakes: dict[AccountId, float] = {}
        self._woken: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
        self._task: asyncio.Task[None] | None = None
        self._run: asyncio.Future[None] | None = None
        self._inner: tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]] | None = None

    def start(self) -> None:
        """Start the periodic job once; later calls and calls after stop do nothing."""
        if self._task is None and not self._stopped:
            loop = asyncio.get_running_loop()
            with self._lock:
                self._woken = (loop, asyncio.Event())
            self._task = loop.create_task(self._periodic(), name=self._name)

    def wake(self, account: AccountId, *, min_age: float) -> None:
        """Run the job soon for ``account``; safe from any thread, a no-op before start or after stop."""
        with self._lock:
            if self._stopped or self._woken is None:
                return
            previous = self._wakes.get(account)
            self._wakes[account] = min_age if previous is None else min(previous, min_age)
            loop, woken = self._woken
        try:
            loop.call_soon_threadsafe(woken.set)
        except RuntimeError:
            pass  # the owning loop closed; nothing runs any more

    def stop(self) -> None:
        """Cancel the periodic task and any run in flight without waiting."""
        with self._lock:
            self._stopped = True
            if self._inner is not None:
                loop, task = self._inner
                loop.call_soon_threadsafe(task.cancel)
        if self._task is not None:
            self._task.cancel()

    async def join(self) -> None:
        """Wait a bounded time for the run thread; a stuck lock wait ends on its own timeout."""
        pending = {future for future in (self._task, self._run) if future is not None}
        if pending:
            await asyncio.wait(pending, timeout=STOP_WAIT_SECONDS)

    async def _periodic(self) -> None:
        assert self._woken is not None
        woken = self._woken[1]
        delay = self._first_delay
        while True:
            try:
                await asyncio.wait_for(woken.wait(), delay)
            except TimeoutError:
                pass
            woken.clear()
            delay = self._period
            with self._lock:
                wakes, self._wakes = self._wakes, {}
            self._run = run = asyncio.ensure_future(asyncio.to_thread(asyncio.run, self._call(wakes)))
            run.add_done_callback(_consume_result)
            try:
                await asyncio.shield(run)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed run must not end the refresher
                # the type only: an exception message can carry response text
                logger.warning("%s failed: %s", self._name, type(exc).__name__)

    async def _call(self, wakes: Mapping[AccountId, float]) -> None:
        with self._lock:
            if self._stopped:
                return
            self._inner = (asyncio.get_running_loop(), asyncio.current_task())  # type: ignore[assignment]
        try:
            await self._job(wakes)
        finally:
            with self._lock:
                self._inner = None


def _consume_result(future: asyncio.Future[None]) -> None:
    # the periodic task may be cancelled first; nothing else reads this result
    if not future.cancelled():
        future.exception()
