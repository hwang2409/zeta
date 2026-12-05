from __future__ import annotations

import shlex
import sys

import pytest

from tests.support.owned import await_or_fail
from tests.support.processes import wait_pid_exited
from zeta.tools._shared.tool_spawn import create_tool_subprocess_shell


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
