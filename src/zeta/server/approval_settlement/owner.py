"""One owner for approval lifecycle background tasks."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from collections.abc import Callable, Coroutine
from functools import partial
from types import TracebackType
from typing import Any

ApprovalKey = str | tuple[str, str]

logger = logging.getLogger(__name__)
_CANCELLED_CLEANUP_TIMEOUT = 1.0


_log_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
_log_start = threading.Lock()
_log_worker: threading.Thread | None = None


def _write_tracebacks() -> None:
    while True:
        write = _log_queue.get()
        try:
            write()
        except Exception:  # noqa: BLE001, S110 - a broken handler must not stop later records
            pass
        finally:
            del write


ExcInfo = tuple[type[BaseException], BaseException, TracebackType | None]


def queue_traceback(
    target: logging.Logger, message: str, *args: object,
    exc_info: ExcInfo, extra: dict[str, object] | None = None,
) -> None:
    """Keep synchronous log handlers off the serve loop and its shutdown path."""
    if not target.isEnabledFor(logging.ERROR):
        return
    global _log_worker
    if _log_worker is None:
        with _log_start:
            if _log_worker is None:
                worker = threading.Thread(target=_write_tracebacks, name="zeta-serve-log", daemon=True)
                worker.start()
                _log_worker = worker
    _log_queue.put(partial(target.error, message, *args, exc_info=exc_info, extra=extra))


class TaskOwner:
    """Create, observe, and bounded-drain approval lifecycle tasks."""

    def __init__(self) -> None:
        self._tasks: dict[asyncio.Task[object], ApprovalKey] = {}

    @property
    def tasks(self) -> dict[asyncio.Task[object], ApprovalKey]:
        return self._tasks

    def start[T](
        self, key: ApprovalKey, operation: Coroutine[Any, Any, T], kind: str,
        *, disposition: asyncio.Future[bool] | None = None,
    ) -> asyncio.Task[T]:
        # True transfers the traceback to a caller, not proof that a sink wrote it.
        task = asyncio.create_task(operation)
        self._tasks[task] = key
        task.add_done_callback(lambda task: self._finished(task, kind, disposition))
        return task

    def _finished(
        self, task: asyncio.Task[object], kind: str,
        disposition: asyncio.Future[bool] | None,
    ) -> None:
        key = self._tasks.pop(task)
        if task.cancelled() or (error := task.exception()) is None:
            return
        report = partial(
            queue_traceback, logger, "approval settlement task failed",
            exc_info=(type(error), error, error.__traceback__),
            extra={"approval_key": key, "cause": repr(error), "kind": kind},
        )
        if disposition is None:
            report()
        elif disposition.done():
            if not disposition.result():
                report()
        else:
            disposition.add_done_callback(lambda reply: None if reply.result() else report())

    async def join(self, *tasks: asyncio.Task[Any]) -> bool:
        """Wait for owned tasks; each failure stays with ``_finished``'s one report.

        Return whether every task returned. A cancelled caller gets CancelledError
        and the tasks keep running.
        """
        await asyncio.wait(tasks)
        return not any(task.cancelled() or task.exception() is not None for task in tasks)

    async def drain(self, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while self._tasks and (remaining := deadline - loop.time()) > 0:
            await asyncio.wait(tuple(self._tasks), timeout=remaining)
        if not self._tasks:
            return
        stuck = tuple(self._tasks)
        logger.error(
            "approval settlement tasks stuck during close",
            extra={"approval_keys": [self._tasks[task] for task in stuck]},
        )
        for task in stuck:
            task.cancel()
        # The deadline is spent; give cancelled tasks their own bound to run cleanup.
        await asyncio.wait(stuck, timeout=_CANCELLED_CLEANUP_TIMEOUT)
