"""Cancellation-safe adapters for synchronous runtime work."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

_LOGGER = logging.getLogger(__name__)


class JoinedLifetime:
    """Retain the first outcome while joining every owned cleanup step.

    The waiter records cancellation; the joined task records its own failure
    before it finishes. Neither needs the other to return normally, and nested
    cleanup can record directly into the same outcome.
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
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                self.record(stage, exc)
        return task.result()

    def finish(self) -> None:
        if self.error is not None:
            raise self.error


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
