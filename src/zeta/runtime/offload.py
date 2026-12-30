"""Cancellation-safe adapters for synchronous runtime work."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

_LOGGER = logging.getLogger(__name__)


class JoinedLifetime:
    """Retain the first outcome while joining every owned cleanup step.

    Record cancellation at request time and failures where they are caught,
    including nested cleanup. The order does not depend on which task wakes first.
    """

    def __init__(self) -> None:
        self.error: BaseException | None = None

    def record(self, stage: str, error: BaseException) -> None:
        if self.error is None:
            self.error = error
        elif error is not self.error:
            message = f"{stage} also failed: {error!r}"
            self.error.add_note(message)
            _LOGGER.warning("%s", message, exc_info=error)

    async def step[T](self, stage: str, work: Awaitable[T]) -> T | None:
        try:
            return await work
        except BaseException as exc:  # noqa: BLE001 - report after lifetime cleanup
            self.record(stage, exc)
            return None

    async def join[T](self, stage: str, work: Awaitable[T]) -> T | None:
        task = asyncio.create_task(self.step(stage, work))
        waiter = _JoinWaiter(self, stage)

        def wake(_task: asyncio.Task[T | None]) -> None:
            if not waiter.done():
                waiter.set_result(None)

        task.add_done_callback(wake)
        while not task.done():
            try:
                await waiter
            except asyncio.CancelledError as exc:
                if not waiter.cancelled():
                    # The worker already finished and signaled, but we hadn't resumed.
                    self.record(stage, exc)
                waiter = _JoinWaiter(self, stage)
        return task.result()

    def finish(self) -> None:
        if self.error is not None:
            raise self.error


class _JoinWaiter(asyncio.Future[None]):
    """Shield the worker while observing cancellation before the waiter wakes."""

    def __init__(self, lifetime: JoinedLifetime, stage: str) -> None:
        super().__init__()
        self._lifetime = lifetime
        self._stage = stage

    def cancel(self, msg: object = None) -> bool:
        # Task.cancel calls this synchronously. A runnable worker may report a
        # failure before the awaiting task gets its CancelledError.
        if not super().cancel(msg):
            return False
        error = asyncio.CancelledError() if msg is None else asyncio.CancelledError(msg)
        self._lifetime.record(self._stage, error)
        return True


async def join_offload[**P, R](
    call: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> tuple[R, asyncio.CancelledError | None]:
    """Run one thread call, drain through cancellation, and return any deferred cancel."""
    worker = asyncio.create_task(asyncio.to_thread(call, *args, **kwargs))
    first_cancel: asyncio.CancelledError | None = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as exc:
            if first_cancel is None:
                first_cancel = exc
    try:
        result = worker.result()
    except BaseException:
        if first_cancel is not None:
            raise first_cancel
        raise
    return result, first_cancel


async def await_joined_offload[**P, R](
    call: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> R:
    """Run one thread call and never let cancellation detach its worker."""
    result, first_cancel = await join_offload(call, *args, **kwargs)
    if first_cancel is not None:
        raise first_cancel
    return result
