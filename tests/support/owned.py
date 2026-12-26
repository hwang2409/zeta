from __future__ import annotations

import asyncio
import io
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractContextManager, ExitStack, asynccontextmanager
from pathlib import Path
from typing import TypeVar

import pytest

from zeta.tui.app import TUIApp

T = TypeVar("T")

# GitHub macOS runners stall 2-3x longer than ubuntu (ZETA-386); RUNNER_OS is unset locally.
HANG_SCALE = 3.0 if os.environ.get("RUNNER_OS") == "macOS" else 1.0


def hang_guard(seconds: float = 10) -> float:
    """Scale a hang guard (not a latency contract) for the current runner."""
    return seconds * HANG_SCALE


async def _cancel_and_drain(
    tasks: list[asyncio.Future[object]],
    *,
    timeout: float = 10,
    what: str = "test tasks",
) -> None:
    unique = list(dict.fromkeys(tasks))
    for task in unique:
        if not task.done():
            task.cancel()
    if not unique:
        return

    timeout = hang_guard(timeout)
    done, pending = await asyncio.wait(unique, timeout=timeout)
    # test-contract: seam no public task-drain seam exposes only completed tasks
    await asyncio.gather(*done, return_exceptions=True)
    if pending:
        names = ", ".join(
            sorted(
                task.get_name() if isinstance(task, asyncio.Task) else repr(task)
                for task in pending
            )
        )
        raise AssertionError(f"{what} did not stop within {timeout:g} s: {names}")


async def await_or_fail[T](
    awaitable: Awaitable[T],
    *,
    timeout: float = 10,
    what: str | Callable[[], str],
) -> T:
    if timeout < 10:
        raise ValueError("timeout must be at least 10 s")
    timeout = hang_guard(timeout)

    future = asyncio.ensure_future(awaitable)
    done, _ = await asyncio.wait([future], timeout=timeout)
    if done:
        return future.result()

    if callable(what):
        what = what()
    task_stacks = io.StringIO()
    for task in asyncio.all_tasks():
        if not task.done():
            task.print_stack(file=task_stacks)
    task_dump = task_stacks.getvalue()
    print(task_dump, file=sys.__stderr__, flush=True)
    timeout_error = TimeoutError(f"{what} did not finish within {timeout:g} s")
    timeout_error.add_note(task_dump)
    try:
        await _cancel_and_drain([future], timeout=10, what=what)
    except AssertionError as cleanup_error:
        timeout_error.add_note(str(cleanup_error))
    try:
        pytest.fail(
            f"hang: {what} did not finish within {timeout:g} s",
            pytrace=False,
        )
    except pytest.fail.Exception as failure:
        raise failure from timeout_error


async def navigate_to(app: TUIApp, path: Path) -> None:
    """Move the TUI view to `path` through the transition owner the picker uses.

    A view set by hand (`current_path`, `_path_stack`) leaves the transcript
    owner on the old path; the periodic navigation refresh then starts its own
    activation and can commit or roll back the view under an assertion.
    """
    task = app._agent_navigation.transcript_control.activate(path)
    assert task is not None, f"navigation to {path.name} did not start"
    await await_or_fail(task, what=f"navigation to {path.name}")
    assert app._agent_navigation.current_path == path


async def close_owned_app(app: TUIApp) -> None:
    """Cancel an app's active task, then close the app."""
    # test-contract: seam test cleanup owns the private active provider task.
    task = app._active_task
    pending_closed_loop_error: AssertionError | None = None
    if task is not None and not task.done():
        current_loop = asyncio.get_running_loop()
        if task.get_loop() is current_loop:
            await _cancel_and_drain(
                [task],
                timeout=10,
                what="owned app active task",
            )
        elif not task.get_loop().is_closed():
            task.cancel()
        else:
            traceback = getattr(task, "_source_traceback", None)
            site = "unknown"
            if traceback:
                site = traceback.format()[-1].strip()
            pending_closed_loop_error = AssertionError(
                "TUIApp active task still pending on a closed event loop: "
                f"{task!r} (created at {site})"
            )
    await app.close()
    if pending_closed_loop_error is not None:
        raise pending_closed_loop_error


class AppOwner:
    def __init__(self, app: TUIApp | None) -> None:
        self._apps = [app] if app is not None else []
        self._tasks: list[asyncio.Task[object]] = []
        self._release: list[Callable[[], object]] = []
        self._contexts = ExitStack()

    def task(self, task: asyncio.Task[T]) -> asyncio.Task[T]:
        self._tasks.append(task)  # type: ignore[arg-type]
        return task

    def release_with(self, callback: Callable[[], object]) -> None:
        self._release.append(callback)

    def enter_context(self, context: AbstractContextManager[T]) -> T:
        return self._contexts.enter_context(context)

    async def close(self) -> None:
        first_error: BaseException | None = None

        async def attempt(action: Callable[[], object]) -> None:
            nonlocal first_error
            try:
                result = action()
                if asyncio.iscoroutine(result):
                    # test-contract: complexity cleanup callbacks own their deadline
                    await result
            except BaseException as exc:  # noqa: BLE001 - cleanup must continue
                if first_error is None:
                    first_error = exc
                else:
                    first_error.add_note(
                        f"additional cleanup error: {type(exc).__name__}: {exc}"
                    )

        for release in self._release:
            await attempt(release)

        await attempt(
            lambda: _cancel_and_drain(
                self._tasks,
                timeout=10,
                what="owned app tasks",
            )
        )
        await attempt(self._contexts.close)
        for app in reversed(self._apps):
            await attempt(lambda app=app: close_owned_app(app))

        if first_error is not None:
            raise first_error


@asynccontextmanager
async def owned_app(app: TUIApp | None = None) -> AsyncIterator[AppOwner]:
    owner = AppOwner(app)
    try:
        yield owner
    except BaseException as primary:
        try:
            await owner.close()
        except BaseException as cleanup:  # noqa: BLE001 - report cleanup second
            primary.add_note(f"cleanup error: {type(cleanup).__name__}: {cleanup}")
            for note in getattr(cleanup, "__notes__", []):
                primary.add_note(note)
        raise
    else:
        await owner.close()
