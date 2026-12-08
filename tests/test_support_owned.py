import asyncio
import os
import selectors
import subprocess
import sys
from collections.abc import Awaitable
from pathlib import Path

import pytest

from tests.support import owned
from tests.support.owned import await_or_fail, hang_guard, owned_app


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

    assert _run_on_virtual_clock(scenario()) == hang_guard(10)


def test_await_or_fail_waits_and_reports_the_scaled_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owned, "HANG_SCALE", 3.0)
    assert hang_guard(10) == 30

    async def scenario() -> None:
        with pytest.raises(
            pytest.fail.Exception, match=r"hang: readiness did not finish within 30 s$"
        ):
            await await_or_fail(asyncio.Event().wait(), what="readiness")

    assert _run_on_virtual_clock(scenario()) == 30


@pytest.mark.parametrize(
    ("runner_os", "scale"), [("macOS", 3.0), ("Linux", 1.0), (None, 1.0)]
)
def test_hang_scale_follows_runner_os(runner_os: str | None, scale: float) -> None:
    env = {k: v for k, v in os.environ.items() if k != "RUNNER_OS"}
    if runner_os is not None:
        env["RUNNER_OS"] = runner_os
    result = subprocess.run(
        [sys.executable, "-c", "from tests.support.owned import HANG_SCALE; print(HANG_SCALE)"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=hang_guard(30),
        check=True,
    )
    assert float(result.stdout) == scale


def test_runner_os_reaches_test_workers() -> None:
    # home_guard strips only ZETA_* variables; a stripped RUNNER_OS would silently undo the scale.
    if os.environ.get("GITHUB_ACTIONS") == "true":
        assert os.environ.get("RUNNER_OS") in {"Linux", "macOS", "Windows"}
    assert owned.HANG_SCALE == (3.0 if os.environ.get("RUNNER_OS") == "macOS" else 1.0)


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

    assert _run_on_virtual_clock(scenario()) == hang_guard(20)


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
