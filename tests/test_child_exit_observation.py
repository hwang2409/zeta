from __future__ import annotations

import asyncio
import errno
import os
import sys
from contextlib import suppress
from threading import Event

import pytest

from tests.support.owned import await_or_fail
from tests.support.processes import wait_pid_exited
from zeta.core.process import shell
from zeta.core.process.shell import create_tool_subprocess_shell


@pytest.mark.asyncio
async def test_stop_reaps_a_child_after_natural_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "darwin":
        monkeypatch.delattr(os, "waitid", raising=False)

    process = await create_tool_subprocess_shell("exit 23")
    await wait_pid_exited(process.pid)
    try:
        await await_or_fail(process.stop(0), what="stop after natural child exit")
        assert process.returncode == 23
        with pytest.raises(ChildProcessError):
            await asyncio.to_thread(os.waitpid, process.pid, os.WNOHANG)
    finally:
        if process.returncode is None:
            # Reap the known-exited child if the watcher regresses.
            with suppress(ChildProcessError):
                await asyncio.to_thread(os.waitpid, process.pid, os.WNOHANG)


@pytest.mark.parametrize("operation", ["wait", "stop"])
@pytest.mark.asyncio
async def test_process_reports_observation_failure_and_reaps(
    monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    fail_observer = Event()

    def fail_observation(pid: int) -> None:
        if not fail_observer.wait(10):
            raise TimeoutError("observer failure gate did not open")
        raise OSError(errno.EMFILE, "exit observer failed")

    # test-contract: seam fail the observer after the launcher has started the command.
    monkeypatch.setattr(shell, "observe_child_exit", fail_observation)
    try:
        process = await create_tool_subprocess_shell("exec sleep 30")
    finally:
        fail_observer.set()
    try:
        with pytest.raises(OSError, match="exit observer failed") as caught:
            if operation == "wait":
                await await_or_fail(process.wait(), what="wait after exit observer failure")
            else:
                await await_or_fail(process.stop(0), what="stop after exit observer failure")
        assert caught.value.errno == errno.EMFILE
    finally:
        with suppress(OSError):
            await await_or_fail(process.stop(0), what="cleanup after exit observer failure")
    assert process.returncode is not None
    with pytest.raises(ChildProcessError):
        await asyncio.to_thread(os.waitpid, process.pid, os.WNOHANG)
