"""Signals require ownership of the unreaped tool leader."""

import asyncio
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.support.owned import await_or_fail
from zeta.agent.resume_child import repair_interrupted_child
from zeta.core.process import shell as tool_spawn
from zeta.core.process.shell import create_tool_subprocess_shell
from zeta.tools._shared import tool_process_record


def test_recovery_never_signals_group_reaped_after_holder_scan(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
    session_dir = tmp_path / "session"
    record = tool_process_record.open_record(session_dir, "call")
    with subprocess.Popen(["cat"], stdin=subprocess.PIPE, pass_fds=(record.fd,), start_new_session=True) as leader:
        record.set_pgid(leader.pid)
        record.close_parent_fd()
        get_session = os.getsid
        signals = []

        def session_then_reap(pid):
            session = get_session(pid)
            leader.stdin.close()
            leader.wait(timeout=10)
            return session

        def observe_signal(pgid, signum):
            signals.append((pgid, signum, leader.returncode))

        # Intercept every signal so no recycled group can actually be touched.
        # test-contract: seam leader exit + reap at the last old identity check.
        monkeypatch.setattr(tool_process_record, "_holders", lambda fd, path: [leader.pid])
        monkeypatch.setattr(os, "getsid", session_then_reap)
        monkeypatch.setattr(os, "killpg", observe_signal)

        async def commit(command):
            pass

        store = SimpleNamespace(
            session_dir=session_dir, unresolved_tool_call_ids=lambda: ["call"],
            delegated_unmatched_requests=lambda _: (), _commit_storage_command=commit,
        )
        try:
            asyncio.run(repair_interrupted_child(store, store, "run"))
        except tool_process_record.OrphanedToolProcessError:
            pass
        finally:
            leader.stdin.close()
            leader.wait(timeout=10)
        assert signals == [], "recovery attempted to signal a group after its leader was reaped"


@pytest.mark.asyncio
@pytest.mark.parametrize("row", [
    "natural_exit", "stop", "duplicate", "cancel_stop", "cancel_wait", "restart", "group_denied",
    "cancel_stdio", "fail_stdio", "cancel_readiness", "fail_readiness", "publish_error",
])
async def test_owned_shell_lifecycle(row, tmp_path, monkeypatch):
    # Environment loading precedes ownership; it has no child to reap.
    # Watcher registration errors and pre-release owner loss also have real launcher tests.
    signaled = []
    reaped = []
    published = []
    killpg, kill, waitpid = os.killpg, os.kill, os.waitpid
    leader_signals = []

    def on_spawn(pid):
        published.append(pid)
        if row == "cancel_stdio":
            asyncio.current_task().cancel()
        if row == "publish_error":
            raise ValueError("record publication failed")

    post_reap = []

    def observe_group(pgid, signum):
        if pgid in published and pgid in reaped:
            # Stop may probe a reaped group with signal 0 until it is gone; nothing may be delivered.
            post_reap.append(signum)
            assert signum == 0, "signal was attempted after reaping the leader"
        elif pgid in published:
            signaled.append(signum)
            if row == "group_denied":
                raise PermissionError
            if signum == signal.SIGTERM and row == "cancel_stop":
                asyncio.current_task().cancel()
        return killpg(pgid, signum)

    def observe_leader(pid, signum):
        if pid in published:
            assert pid not in reaped, "leader signal was attempted after reaping"
            if signum != signal.SIGCONT:  # Darwin releases the stopped command; not a stop signal.
                leader_signals.append(signum)
        return kill(pid, signum)

    def observe_reap(pid, options):
        result = waitpid(pid, options)
        if pid in published and result[0] == pid:
            reaped.append(pid)
        return result

    # test-contract: seam the OS calls to record ordering without forcing PID reuse.
    monkeypatch.setattr(os, "killpg", observe_group)
    monkeypatch.setattr(os, "kill", observe_leader)
    monkeypatch.setattr(os, "waitpid", observe_reap)
    command = "exit 7" if row == "natural_exit" else "trap '' TERM; echo ready; exec cat"
    if row in {"fail_stdio", "fail_readiness", "cancel_readiness", "publish_error", "cancel_stdio"}:
        if row == "fail_stdio":
            async def fail_stdio(*args):
                raise OSError("stdio setup failed")

            # test-contract: seam failure while wiring subprocess stdout.
            monkeypatch.setattr(asyncio.get_running_loop(), "connect_read_pipe", fail_stdio)
        if row in {"fail_readiness", "cancel_readiness"}:
            async def fail_readiness(*, process):
                if row == "cancel_readiness":
                    raise asyncio.CancelledError
                raise OSError("readiness failed")

            # test-contract: seam readiness error or cancel after stdio is published.
            monkeypatch.setattr(tool_spawn, "_release", fail_readiness)
        expected = {
            "publish_error": ValueError, "fail_readiness": OSError, "fail_stdio": OSError,
            "cancel_stdio": asyncio.CancelledError, "cancel_readiness": asyncio.CancelledError,
        }
        with pytest.raises(expected[row]):
            await await_or_fail(create_tool_subprocess_shell(command, on_spawn=on_spawn), what="failed spawn")
        assert reaped == published and len(reaped) == 1
        if sys.platform == "darwin" and row != "publish_error":
            # Darwin resumes the command in its own session before the first await, so cleanup kills its group.
            assert signaled == [signal.SIGKILL]
        else:
            assert not signaled  # The owned process group was not proven before release.
        assert all(sig == signal.SIGKILL for sig in leader_signals)
        return

    record = None
    if row == "restart":
        monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
        record = tool_process_record.open_record(tmp_path, "call")

    def publish(pid):
        on_spawn(pid)
        if record is not None:
            record.set_pgid(pid)

    process = await create_tool_subprocess_shell(
        command, stdin=asyncio.subprocess.PIPE, on_spawn=publish,
        pass_fds=() if record is None else (record.fd,),
    )
    try:
        if row == "natural_exit":
            assert await await_or_fail(process.wait(), what="natural exit") == 7
        else:
            assert process.stdout is not None
            assert await await_or_fail(process.stdout.readline(), what="shell ready") == b"ready\n"
            if record is not None:
                record.close_parent_fd()
                before = record.path.read_bytes()
                store = SimpleNamespace(session_dir=tmp_path, unresolved_tool_call_ids=lambda: ["call"])
                with pytest.raises(tool_process_record.OrphanedToolProcessError, match="identity is unproven"):
                    await asyncio.to_thread(tool_process_record.check_interrupted_tool_processes, store)
                assert not signaled and process.returncode is None
                assert record.path.read_bytes() == before
            if row == "cancel_wait":
                loop = asyncio.get_running_loop()
                waiting = asyncio.create_task(asyncio.wait_for(process.wait(), 10))
                loop.call_soon(waiting.cancel)
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(waiting, what="cancel wait")
            if row == "duplicate":
                await await_or_fail(asyncio.gather(process.stop(0), process.stop(0)), what="duplicate stop")
            elif row == "cancel_stop":
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(process.stop(0), what="cancel stop waiter")
            else:
                await await_or_fail(process.stop(0), what="stop group")
        await await_or_fail(process.stop(0), what="duplicate stop after reap")
        assert reaped == published and len(reaped) == 1
        assert signaled == ([] if row == "natural_exit" else [signal.SIGTERM, signal.SIGKILL])
        assert leader_signals == (signaled if row == "group_denied" else [])
        # Stop proves the group empty after every reap, natural exit included, with signal 0 only.
        assert set(post_reap) == {0}
    finally:
        await await_or_fail(process.stop(0), what="cleanup group")
        if process.stdin is not None:
            process.stdin.close()
        if record is not None:
            record.remove()
