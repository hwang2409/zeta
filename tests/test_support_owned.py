import asyncio
import selectors
from collections.abc import Awaitable

import pytest

from tests.support.owned import await_or_fail, owned_app


class _VirtualClockSelector(selectors.DefaultSelector):
    """Poll without blocking; advance the clock by the timer wait when no fd is ready.

    It does not see thread-pool work or a child process that has not written
    yet, and it jumps over both.
    """

    # shortcut: valid only for tests that use events, tasks, and timers; upgrade it before reusing it for threads, subprocesses, or MCP.

    now = 0.0

    def select(self, timeout: float | None = None):  # type: ignore[override]
        events = super().select(None if timeout is None else 0)
        if not events and timeout:
            self.now += timeout
        return events


class _VirtualClockLoop(asyncio.SelectorEventLoop):
    """Loop whose timers fire without real waiting when no callback or fd is ready."""

    def __init__(self) -> None:
        self._clock = _VirtualClockSelector()
        super().__init__(self._clock)

    def time(self) -> float:
        return self._clock.now


def _run_on_virtual_clock(scenario: Awaitable[None]) -> float:
    """Run the scenario and return the loop time its deadlines consumed."""
    with asyncio.Runner(loop_factory=_VirtualClockLoop) as runner:
        loop = runner.get_loop()
        start = loop.time()
        runner.run(scenario)
        return loop.time() - start


@pytest.mark.asyncio
async def test_await_or_fail_returns_value() -> None:
    async def value() -> str:
        return "done"

    assert await await_or_fail(value(), what="value") == "done"


@pytest.mark.asyncio
async def test_await_or_fail_rejects_short_deadline() -> None:
    async def value() -> str:
        return "done"

    coroutine = value()
    try:
        with pytest.raises(ValueError, match="at least 10 s"):
            await await_or_fail(coroutine, timeout=0, what="value")
    finally:
        coroutine.close()


@pytest.mark.asyncio
async def test_await_or_fail_has_no_short_deadline_escape() -> None:
    async def value() -> str:
        return "done"

    explicit = value()
    unpacked = value()
    try:
        with pytest.raises(TypeError, match="allow_short"):
            await await_or_fail(
                explicit, timeout=10, what="value", allow_short=(not False)
            )
        with pytest.raises(TypeError, match="allow_short"):
            await await_or_fail(
                unpacked,
                timeout=10,
                what="value",
                **{"allow_short": True},  # noqa: PIE804 - regression covers unpacking
            )
    finally:
        explicit.close()
        unpacked.close()


def test_await_or_fail_names_wait_that_never_finishes() -> None:
    async def scenario() -> None:
        never = asyncio.Event()

        with pytest.raises(
            pytest.fail.Exception, match="hang: readiness did not finish"
        ):
            await await_or_fail(never.wait(), what="readiness")

    assert _run_on_virtual_clock(scenario()) == 10


def test_await_or_fail_bounds_cancel_ignoring_task() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def ignore_cancel() -> None:
            started.set()
            while not release.is_set():
                try:
                    # test-contract: complexity simulates a task that ignores cancellation
                    await release.wait()
                except asyncio.CancelledError:
                    continue

        task = asyncio.create_task(ignore_cancel(), name="cancel-ignoring-task")
        try:
            await asyncio.wait_for(started.wait(), timeout=10)
            with pytest.raises(
                pytest.fail.Exception, match="hang: worker did not finish"
            ) as caught:
                await await_or_fail(task, what="worker")
        finally:
            release.set()
            await asyncio.wait_for(task, timeout=10)

        cause = caught.value.__cause__
        assert isinstance(cause, TimeoutError)
        assert any("cancel-ignoring-task" in note for note in cause.__notes__)

    assert _run_on_virtual_clock(scenario()) == 20


def test_owned_app_keeps_body_failure_primary_when_task_will_not_cancel() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        task: asyncio.Task[None] | None = None

        async def ignore_cancel() -> None:
            started.set()
            while not release.is_set():
                try:
                    # test-contract: complexity simulates a task that ignores cancellation
                    await release.wait()
                except asyncio.CancelledError:
                    continue

        try:
            with pytest.raises(RuntimeError, match="body failed") as caught:
                async with owned_app() as owner:
                    task = owner.task(
                        asyncio.create_task(ignore_cancel(), name="ignores-cancel")
                    )
                    await asyncio.wait_for(started.wait(), timeout=10)
                    raise RuntimeError("body failed")
        finally:
            release.set()
            if task is not None:
                await asyncio.wait_for(task, timeout=10)

        notes = getattr(caught.value, "__notes__", [])
        assert any("owned app tasks" in note for note in notes)
        assert any("ignores-cancel" in note for note in notes)

    assert _run_on_virtual_clock(scenario()) == 10
