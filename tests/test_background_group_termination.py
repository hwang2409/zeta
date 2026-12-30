from __future__ import annotations

import os
import shlex
import signal
import sys

import pytest

from tests.support.owned import await_or_fail
from tests.support.processes import wait_pid_exited
from zeta.core.process.shell import create_tool_subprocess_shell


@pytest.mark.asyncio
async def test_owned_group_escalation_stops_term_ignoring_descendant() -> None:
    child = (
        "import os,signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(os.getpid(), flush=True); signal.pause()"
    )
    leader = f"import subprocess,sys; subprocess.call([sys.executable, '-c', {child!r}])"
    process = await create_tool_subprocess_shell("exec " + shlex.join([sys.executable, "-c", leader]))
    try:
        assert process.stdout is not None
        pid = int(await await_or_fail(process.stdout.readline(), what="descendant ready"))
        await await_or_fail(process.stop(0), what="stop group")
        await wait_pid_exited(pid)
        assert await await_or_fail(process.wait(), what="wait for leader") < 0
    finally:
        await await_or_fail(process.stop(0), what="cleanup group")


@pytest.mark.asyncio
async def test_cancel_group_survivor_is_unconfirmed_without_snapshot() -> None:
    # The survivor announces readiness, drops the inherited output pipe, and
    # stays alive after the leader is reaped. EOF cannot prove it has stopped.
    child = (
        'import os,signal; print(os.getpid(), flush=True); '
        'os.close(1); os.close(2); signal.pause()'
    )
    leader = f'import subprocess,sys; subprocess.Popen([sys.executable, "-c", {child!r}])'
    process = await create_tool_subprocess_shell("exec " + shlex.join([sys.executable, "-c", leader]))
    pid = None
    try:
        assert process.stdout is not None
        pid = int(await await_or_fail(process.stdout.readline(), what="survivor ready"))
        assert await await_or_fail(process.wait(), what="reap leader") == 0
        assert await await_or_fail(process.stop(0), what="verify group stop") is False
    finally:
        if pid is not None:
            # This exact child cannot exit before the test signals it.
            os.kill(pid, signal.SIGKILL)
            await wait_pid_exited(pid)
        process.close_pipes()
        await await_or_fail(process.stop(0), what="cleanup group")
