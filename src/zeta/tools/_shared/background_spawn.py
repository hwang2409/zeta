"""Own a spawned process until the background registry can accept it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection, Sequence
from typing import Any

from .tool_spawn import ToolProcess, create_tool_subprocess_shell


async def create_subprocess_shell_in_fd(
    command: str, directory_fd: int, **kwargs: object
) -> ToolProcess:
    """Run a shell in an inherited, identity-verified directory."""

    kwargs.pop("cwd", None)
    return await create_tool_subprocess_shell(
        command, cwd_fd=directory_fd, **kwargs
    )


async def _terminate_processes(
    processes: Sequence[ToolProcess],
    term_grace: float,
    *,
    finish: Callable[[Awaitable[Any]], Awaitable[Any]] | None = None,
    after_signal: Callable[[], None] | None = None,
) -> None:
    """Stop owned shells; process-table entries are never signal targets."""
    if not processes:
        return
    stops = asyncio.gather(*(process.stop(term_grace) for process in processes))
    if after_signal is not None:
        after_signal()
    await (finish(stops) if finish is not None else stops)


async def _terminate_process(
    process: ToolProcess,
    term_grace: float,
    close_stdin: Callable[[], Awaitable[object]] | None = None,
) -> None:
    cancellation = _DeferredCancellation()
    if close_stdin is not None:
        await cancellation.finish(close_stdin())
    await _terminate_processes(
        (process,), term_grace, finish=cancellation.finish
    )
    if cancellation.cancelled:
        raise asyncio.CancelledError


class _DeferredCancellation:
    """Record caller cancellation without canceling work that still owns a child."""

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


class BackgroundSpawnCleanupError(RuntimeError):
    """An unregistered process could not be confirmed terminated and reaped."""


class BackgroundSpawnNotAdmittedError(RuntimeError):
    """A spawned process was cleaned up because its registry no longer accepted it."""


async def spawn_background(
    spawn: Awaitable[ToolProcess],
    *,
    require_open: Callable[[], None],
    term_grace: float,
    cleanup_timeout: float,
) -> ToolProcess:
    """Finish creation even when the caller cancels, then accept or reap it."""

    cancellation = _DeferredCancellation()
    process = await cancellation.finish(spawn)
    try:
        if cancellation.cancelled:
            raise asyncio.CancelledError
        require_open()
    except BaseException as admission_error:
        # Keep ownership through repeated caller cancellation. Event-loop
        # teardown can cancel the cleanup task itself; retry its idempotent
        # cleanup rather than releasing the registry's pending-start token.
        cleanup = _DeferredCancellation()
        while True:
            try:
                await cleanup.finish(
                    _terminate_unregistered(process, term_grace, cleanup_timeout)
                )
                break
            except asyncio.CancelledError:
                cleanup.cancelled = True
            except Exception as exc:
                raise BackgroundSpawnCleanupError(
                    f"could not clean up background process group {process.pid}"
                ) from exc
        if cleanup.cancelled:
            raise asyncio.CancelledError
        if isinstance(admission_error, asyncio.CancelledError):
            raise
        raise BackgroundSpawnNotAdmittedError(
            f"zeta stopped the spawned task before registry admission: {admission_error}"
        ) from admission_error
    return process


async def _terminate_unregistered(
    process: ToolProcess, term_grace: float, cleanup_timeout: float,
) -> None:
    if process.stdin is not None:
        process.stdin.close()

    async def drain(reader: asyncio.StreamReader | None) -> None:
        if reader is not None:
            while await reader.read(65_536):
                pass

    readers = [
        asyncio.create_task(drain(reader))
        for reader in (process.stdout, process.stderr)
        if reader is not None
    ]
    try:
        await asyncio.wait_for(
            asyncio.gather(process.stop(term_grace), *readers), timeout=cleanup_timeout,
        )
    finally:
        for reader in readers:
            if not reader.done():
                reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)


async def _kill_and_reap(
    process: ToolProcess,
    process_tasks: Sequence[asyncio.Task[object]],
    *,
    close_pipes: Collection[int] = (),
) -> None:
    cancellation = _DeferredCancellation()
    await cancellation.finish(process.stop(0.1))
    # A descendant outside the process group can keep the parent's pipes open.
    if 0 in close_pipes and process.stdin is not None and not process.stdin.is_closing():
        process.stdin.transport.abort()
    for fd in close_pipes:
        pipe = process._transport.get_pipe_transport(fd) if fd else None
        if pipe is not None and not pipe.is_closing():
            pipe.close()
    for task in process_tasks:
        if not task.done():
            task.cancel()
    await cancellation.finish(asyncio.gather(*process_tasks, return_exceptions=True))
    if cancellation.cancelled:
        raise asyncio.CancelledError
