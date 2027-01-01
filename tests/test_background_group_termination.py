from __future__ import annotations

import asyncio
import os
import shlex
import signal
import sys
import time
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.support.processes import read_pid_file, wait_pid_exited
from zeta.core.process.shell import ToolProcess, create_tool_subprocess_shell
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools._shared.process import BackgroundTaskRegistry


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


# The stop grace exists only to SIGKILL survivors. Darwin answers signal 0 to a group whose only
# member is the unreaped leader with EPERM, so a group that exited on SIGTERM finishes at once.
# Linux counts the zombie leader as a member and keeps the full grace there.
_LONG_GRACE = 5.0
_exits_on_term_darwin = pytest.mark.skipif(
    sys.platform != "darwin", reason="Linux keeps the full grace for a zombie-leader group"
)


def _assert_group_gone(pgid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)


@pytest.mark.platform
@_exits_on_term_darwin
@pytest.mark.asyncio
async def test_task_kill_of_group_that_exits_on_term_skips_the_grace(tmp_path: Path) -> None:
    registry = BackgroundTaskRegistry(term_grace=_LONG_GRACE)
    pid_file = tmp_path / "leader.pid"
    try:
        task_id, _ = await registry.start(f"echo $$ > {shlex.quote(str(pid_file))}; exec sleep 30", tmp_path)
        pgid = await read_pid_file(pid_file)
        started = time.monotonic()
        result = await await_or_fail(registry.kill(task_id, cause="test stop"), what="task_kill")
        elapsed = time.monotonic() - started
        assert result["exit_code"] == -signal.SIGTERM
        assert result["killed_by_this_call"] is True
        # test-contract: latency the stop must not wait out the force-kill grace after the group exited
        assert elapsed < _LONG_GRACE / 2, f"task_kill waited {elapsed:.2f}s for an exited group"
        _assert_group_gone(pgid)
    finally:
        await await_or_fail(registry.close(), what="close registry")


@pytest.mark.platform
@_exits_on_term_darwin
@pytest.mark.asyncio
async def test_bash_abort_of_group_that_exits_on_term_skips_the_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = ToolProcess.stop

    async def long_grace_stop(self: ToolProcess, grace: float) -> None:
        await stop(self, _LONG_GRACE)

    monkeypatch.setattr(ToolProcess, "stop", long_grace_stop)
    pid_file = tmp_path / "leader.pid"
    with ConversationStore(tmp_path / "session", cwd=tmp_path) as store:
        registry = ToolRegistry(tmp_path, session_store=store, skill_catalog=SkillCatalog.empty())
        try:
            registry.start_batch()
            command = f"echo $$ > {shlex.quote(str(pid_file))}; exec sleep 30"
            call = asyncio.create_task(registry.execute(ToolCall("bash-abort", "bash", {"command": command})))
            pgid = await read_pid_file(pid_file)
            started = time.monotonic()
            registry.abort()
            await await_or_fail(call, what="aborted bash")
            elapsed = time.monotonic() - started
            # test-contract: latency the stop must not wait out the force-kill grace after the group exited
            assert elapsed < _LONG_GRACE / 2, f"bash abort waited {elapsed:.2f}s for an exited group"
            _assert_group_gone(pgid)
        finally:
            await await_or_fail(registry.close(), what="close registry")


@pytest.mark.platform
@pytest.mark.asyncio
async def test_stop_keeps_the_grace_for_a_term_ignoring_member_then_kills_it() -> None:
    grace = 0.3
    member = "import os,signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(os.getpid(), flush=True); signal.pause()"
    # The leader exits on SIGTERM at once; the member ignores it and needs the SIGKILL.
    leader = f"import subprocess,sys,time; subprocess.Popen([sys.executable, '-c', {member!r}]); time.sleep(30)"
    process = await create_tool_subprocess_shell("exec " + shlex.join([sys.executable, "-c", leader]))
    try:
        assert process.stdout is not None
        member_pid = int(await await_or_fail(process.stdout.readline(), what="member ready"))
        started = time.monotonic()
        await await_or_fail(process.stop(grace), what="stop group")
        elapsed = time.monotonic() - started
        # test-contract: latency a live member keeps the full grace before the SIGKILL
        assert elapsed >= grace, f"stop escalated after {elapsed:.3f}s while a member was alive"
        assert await await_or_fail(process.wait(), what="leader status") == -signal.SIGTERM
        await wait_pid_exited(member_pid)
    finally:
        await await_or_fail(process.stop(0), what="cleanup group")
