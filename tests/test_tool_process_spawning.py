from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.support.processes import _pid_state, kill_group_if_present, read_pid_file
from zeta.core.process import shell as tool_spawn
from zeta.core.process.shell import create_tool_subprocess_shell
from zeta.tools._shared import tool_process_record

_SENTINEL = "ATFORK_ESCAPE"


def test_process_recovery_lsof_does_not_inherit_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lsof = tmp_path / "lsof"
    lsof.write_text('#!/bin/sh\nif [ "${GH_TOKEN+x}" ]; then echo 1; else echo 123; fi\n')
    lsof.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    monkeypatch.setenv("GH_TOKEN", "fake-gh-token")

    assert tool_process_record._lsof_holders(tmp_path / "record") == {123}


@pytest.mark.parametrize("spawn_path", ["bash", "run_background", "approved_cwd"])
def test_shell_spawn_does_not_leak_atfork_stderr_to_parent_fd2(
    tmp_path: Path, spawn_path: str
) -> None:
    helper = textwrap.dedent(
        f"""
        import asyncio
        import json
        import os
        from pathlib import Path

        from zeta.protocol.types import ToolCall
        from zeta.skills import SkillCatalog
        from zeta.tools import ToolRegistry
        from zeta.tools._shared.background_spawn import create_subprocess_shell_in_fd

        os.register_at_fork(
            after_in_child=lambda: os.write(2, b"{_SENTINEL}\\n")
        )

        async def main():
            root = Path({str(tmp_path)!r})
            if {spawn_path!r} == "approved_cwd":
                cwd_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    process = await create_subprocess_shell_in_fd(
                        "printf child-output",
                        cwd_fd,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        env=os.environ.copy(),
                        niceness=10,
                    )
                    stdout, stderr = await process.communicate()
                    output = stdout.decode()
                    child_stderr = stderr.decode()
                finally:
                    os.close(cwd_fd)
            else:
                registry = ToolRegistry(
                    root, skill_catalog=SkillCatalog.empty()
                )
                try:
                    result = await registry.execute(
                        ToolCall("spawn", {spawn_path!r}, {{"command": "printf child-output"}})
                    )
                    if {spawn_path!r} == "bash":
                        output = result["structuredContent"]["stdout"]
                    else:
                        task_id = result["structuredContent"]["task_id"]
                        await registry.background_tasks.wait(task_id)
                        result = await registry.execute(
                            ToolCall("output", "task_output", {{"task_id": task_id}})
                        )
                        output = result["structuredContent"]["output"]
                    child_stderr = ""
                finally:
                    await registry.close()
            print(json.dumps({{"output": output, "stderr": child_stderr}}))

        asyncio.run(main())
        """
    )

    completed = subprocess.run(
        [sys.executable, "-c", helper],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    result = json.loads(completed.stdout)
    assert result == {"output": "child-output", "stderr": ""}


@pytest.mark.asyncio
async def test_watcher_start_failure_prevents_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline_fds = len(os.listdir("/dev/fd"))

    class BrokenWatcher:
        def __init__(self, *, target, daemon):
            pass

        def start(self):
            raise RuntimeError("watcher start failed")

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("spawned a child without a watcher")

    # test-contract: seam fail to start the watcher before a child can be created.
    monkeypatch.setattr(tool_spawn, "Thread", BrokenWatcher)
    monkeypatch.setattr(os, "posix_spawn", unexpected_spawn)
    with pytest.raises(RuntimeError, match="watcher start failed"):
        await create_tool_subprocess_shell("sleep 30", stdin=asyncio.subprocess.DEVNULL)

    assert len(os.listdir("/dev/fd")) == baseline_fds


async def _assert_owned_command_contract() -> None:
    """The command leads its own session, holds only passed fds, and has default SIGPIPE/SIGXFSZ."""
    inherited_read, inherited_write = os.pipe()
    try:
        probe_command = shlex.join(
            [
                sys.executable,
                "-c",
                textwrap.dedent(
                    """
                    import fcntl, json, os, signal
                    open_fds = []
                    for fd in range(3, 256):
                        try:
                            fcntl.fcntl(fd, fcntl.F_GETFD)
                        except OSError:
                            continue
                        open_fds.append(fd)
                    print(json.dumps({
                        "is_session_leader": os.getsid(0) == os.getpid(),
                        "open_fds": open_fds,
                        "sigpipe_default": int(os.environ["ZETA_TEST_SIGPIPE_STATUS"]) == 128 + signal.SIGPIPE,
                        "sigxfsz_default": not hasattr(signal, "SIGXFSZ") or int(os.environ["ZETA_TEST_SIGXFSZ_STATUS"]) == 128 + signal.SIGXFSZ,
                    }))
                    """
                ),
            ]
        )
        command = (
            "sh -c 'kill -s PIPE $$'; ZETA_TEST_SIGPIPE_STATUS=$?; "
            "sh -c 'kill -s XFSZ $$'; ZETA_TEST_SIGXFSZ_STATUS=$?; "
            "export ZETA_TEST_SIGPIPE_STATUS ZETA_TEST_SIGXFSZ_STATUS; "
            f"exec {probe_command}"
        )
        process: asyncio.subprocess.Process | None = None
        spawn_error: BaseException | None = None
        try:
            process = await asyncio.wait_for(
                create_tool_subprocess_shell(command, pass_fds=(inherited_read,)),
                10,
            )
        except (NotImplementedError, RuntimeError, TimeoutError) as exc:
            spawn_error = exc
        assert spawn_error is None, "spawn must accept the session-leader request"
        assert process is not None
        stdout, stderr = await asyncio.wait_for(process.communicate(), 10)
        assert process.returncode == 0, stderr.decode()
        assert json.loads(stdout) == {
            "is_session_leader": True,
            "open_fds": [inherited_read],
            "sigpipe_default": True,
            "sigxfsz_default": True,
        }
    finally:
        os.close(inherited_read)
        os.close(inherited_write)


@pytest.mark.asyncio
async def test_tool_command_runs_owned_in_its_bound_directory(tmp_path: Path) -> None:
    await _assert_owned_command_contract()
    # The bound directory is a descriptor: a rename after it was opened does not move the command.
    bound = tmp_path / "bound"
    bound.mkdir()
    cwd_fd = os.open(bound, os.O_RDONLY | os.O_DIRECTORY)
    try:
        bound.rename(tmp_path / "moved")
        process = await await_or_fail(
            create_tool_subprocess_shell('echo "$$ $(pwd -P)"', cwd_fd=cwd_fd), what="spawn"
        )
    finally:
        os.close(cwd_fd)
    stdout, stderr = await await_or_fail(process.communicate(), what="command output")
    assert process.returncode == 0, stderr.decode()
    pid, directory = stdout.decode().strip().split(" ", 1)
    assert int(pid) == process.pid, "the spawned pid must be the command itself"
    assert Path(directory) == (tmp_path / "moved").resolve(), "the command must run in the bound directory"


@pytest.mark.skipif(sys.platform == "darwin", reason="Darwin spawns the command itself, with no launcher")
@pytest.mark.parametrize(
    ("spawn_path", "scenario"),
    [
        (spawn_path, scenario)
        for spawn_path in ("native_setsid", "launcher_setsid")
        for scenario in ("success", "launcher_failure", "readiness_cancellation")
    ],
)
@pytest.mark.asyncio
async def test_tool_spawn_paths_preserve_process_contract(
    monkeypatch: pytest.MonkeyPatch, spawn_path: str, scenario: str
) -> None:
    await asyncio.to_thread(lambda: None)
    baseline_fds = len(os.listdir("/dev/fd"))
    spawned_pids: list[int] = []
    spawn_attempts: list[bool] = []
    real_posix_spawn = os.posix_spawn

    def controlled_posix_spawn(
        path: str,
        argv: list[str] | tuple[str, ...],
        env: dict[str, str] | Mapping[str, str],
        **kwargs: object,
    ) -> int:
        uses_setsid = kwargs.get("setsid") is True
        spawn_attempts.append(uses_setsid)
        if spawn_path == "launcher_setsid" and uses_setsid:
            raise NotImplementedError(
                "posix_spawn: setsid unavailable on this platform"
            )
        try:
            pid = real_posix_spawn(path, argv, env, **kwargs)  # type: ignore[arg-type]
        except NotImplementedError:
            assert spawn_path == "native_setsid" and uses_setsid
            kwargs.pop("setsid")
            pid = real_posix_spawn(path, argv, env, **kwargs)  # type: ignore[arg-type]
        spawned_pids.append(pid)
        return pid

    # test-contract: seam reset the process-wide capability decision between rows
    monkeypatch.setattr(
        tool_spawn, "_POSIX_SPAWN_SETSID_SUPPORTED", None, raising=False
    )
    monkeypatch.setattr(os, "posix_spawn", controlled_posix_spawn)

    if scenario == "success":
        await _assert_owned_command_contract()
    elif scenario == "launcher_failure":
        # test-contract: seam force failure before the private readiness byte
        monkeypatch.setattr(tool_spawn, "_LAUNCHER", "raise SystemExit(1)")
        spawn_error: BaseException | None = None
        try:
            await asyncio.wait_for(
                create_tool_subprocess_shell("printf unreachable"), 10
            )
        except (NotImplementedError, RuntimeError, TimeoutError) as exc:
            spawn_error = exc
        assert isinstance(spawn_error, RuntimeError), (
            "launcher failure must be reported after the child starts"
        )
        assert str(spawn_error) == "tool subprocess launcher failed to start"
    else:
        marker_read, marker_write = os.pipe()
        operation: asyncio.Task[asyncio.subprocess.Process] | None = None
        marker: asyncio.Task[bytes] | None = None
        # test-contract: seam hold the private launcher at its readiness boundary
        monkeypatch.setattr(
            tool_spawn,
            "_LAUNCHER",
            """
import os, signal, sys
source, _target = map(int, sys.argv[5].split(':'))
os.write(source, b'1')
signal.pause()
""",
        )
        try:
            operation = asyncio.create_task(
                create_tool_subprocess_shell(
                    "printf unreachable", pass_fds=(marker_write,)
                )
            )
            marker = asyncio.create_task(asyncio.to_thread(os.read, marker_read, 1))
            done, _pending = await asyncio.wait(
                {operation, marker}, timeout=10, return_when=asyncio.FIRST_COMPLETED
            )
            assert marker in done, "spawn must reach launcher readiness"
            assert marker.result() == b"1"
            operation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(operation, 10)
        finally:
            if operation is not None and not operation.done():
                operation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(operation, 10)
            if marker is not None and not marker.done():
                os.close(marker_write)
                await asyncio.wait_for(marker, 10)
            os.close(marker_read)
            try:
                os.close(marker_write)
            except OSError:
                pass

    assert spawned_pids
    child_pid = spawned_pids[-1]
    if scenario != "success":
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        with pytest.raises(ChildProcessError):
            await asyncio.wait_for(
                asyncio.to_thread(os.waitpid, child_pid, os.WNOHANG), 10
            )
    assert spawn_attempts == (
        [True] if spawn_path == "native_setsid" else [True, False]
    )
    assert len(os.listdir("/dev/fd")) == baseline_fds


@pytest.mark.asyncio
async def test_launcher_exit_before_failure_preserves_spawn_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_after_reap(*, process):
        os.kill(process.pid, signal.SIGKILL)  # The held command dies before it is released.
        await asyncio.wait_for(process.wait_reaped(), 10)
        assert process.returncode is not None
        raise RuntimeError("tool subprocess launcher failed to start")

    # test-contract: seam the readiness failure after the real spawn owner reaps.
    monkeypatch.setattr(tool_spawn, "_release", fail_after_reap)
    with pytest.raises(RuntimeError, match="tool subprocess launcher failed to start"):
        await create_tool_subprocess_shell("sleep 30")


@pytest.mark.skipif(sys.platform == "darwin", reason="Darwin spawns the command itself, stopped, with no launcher")
@pytest.mark.asyncio
async def test_launcher_runs_nothing_when_zeta_dies_before_its_go_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "ran"

    async def die_after_ready(*, process) -> None:
        # zeta reads the ready byte and dies before it sends the go byte.
        loop = asyncio.get_running_loop()
        assert await asyncio.wait_for(
            loop.run_in_executor(None, os.read, process.ready.fileno(), 1), 10
        ) == b"1"
        process.ready.close()

    # test-contract: seam zeta dies between the launcher's ready byte and its go byte.
    monkeypatch.setattr(tool_spawn, "_release", die_after_ready)
    process = await asyncio.wait_for(
        create_tool_subprocess_shell(f"echo ran > {shlex.quote(str(marker))}"), 10
    )
    try:
        assert await asyncio.wait_for(process.wait(), 10) == 1
    finally:
        if process.returncode is None:
            process.kill()
            await asyncio.wait_for(process.wait(), 10)
    assert not marker.exists(), "the launcher ran the command without zeta's go byte"


@pytest.mark.asyncio
async def test_on_spawn_runs_before_the_go_byte_lets_the_command_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "ran"
    events: list[str] = []
    real_wait = tool_spawn._release

    async def record_go(*, process) -> None:
        events.append("go")
        await real_wait(process=process)

    def on_spawn(pid: int) -> None:
        events.append(f"on_spawn ran={marker.exists()}")

    # test-contract: seam record when zeta lets the launcher run the command.
    monkeypatch.setattr(tool_spawn, "_release", record_go)
    process = await asyncio.wait_for(
        create_tool_subprocess_shell(f"touch {shlex.quote(str(marker))}", on_spawn=on_spawn), 10
    )
    try:
        assert await asyncio.wait_for(process.wait(), 10) == 0
    finally:
        if process.returncode is None:
            process.kill()
            await asyncio.wait_for(process.wait(), 10)
    assert events == ["on_spawn ran=False", "go"], "the command could run before on_spawn recorded its pid"
    assert marker.exists()


def _darwin_status(pid: int) -> int:
    import ctypes

    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = ctypes.create_string_buffer(tool_spawn._PROC_BSDINFO_SIZE)
    assert libproc.proc_pidinfo(pid, 3, ctypes.c_uint64(0), info, len(info)) == len(info)
    return int.from_bytes(info.raw[4:8], sys.byteorder)


@pytest.mark.skipif(sys.platform != "darwin", reason="only Darwin spawns the command itself stopped")
@pytest.mark.asyncio
async def test_command_without_prepare_runs_before_zeta_first_yields() -> None:
    # A zeta that dies after on_spawn must not leave the command stopped: recovery never sends SIGCONT.
    statuses: list[int] = []
    loop = asyncio.get_running_loop()

    def on_spawn(pid: int) -> None:
        loop.call_soon(lambda: statuses.append(_darwin_status(pid)))

    process = await await_or_fail(create_tool_subprocess_shell("sleep 30", on_spawn=on_spawn), what="spawn")
    try:
        assert statuses and statuses[0] != 4, f"command was still stopped (SSTOP) at zeta's first yield: {statuses}"
    finally:
        process.kill()
        await await_or_fail(process.wait(), what="killed command exit")


@pytest.mark.asyncio
async def test_command_with_embedded_nul_runs_nothing(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    # A truncated argv would run `touch <marker>` instead of the approved text.
    with pytest.raises(ValueError, match="null byte"):
        await await_or_fail(create_tool_subprocess_shell(f"touch {shlex.quote(str(marker))}\0suffix"), what="spawn")
    assert not marker.exists()


@pytest.mark.asyncio
async def test_stop_returns_only_after_killed_group_members_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_signal = tool_spawn._SpawnedProcess._signal

    def slow_member_exit(process: tool_spawn._SpawnedProcess, signum: int) -> None:
        if signum != signal.SIGKILL:
            return real_signal(process, signum)
        os.kill(process.pid, signal.SIGKILL)
        process._loop.call_later(0.3, kill_group_if_present, process.pid)

    # test-contract: seam a loaded host finishes killing a group member after the leader (ZETA-135).
    monkeypatch.setattr(tool_spawn._SpawnedProcess, "_signal", slow_member_exit)
    pid_file = tmp_path / "member.pid"
    process = await create_tool_subprocess_shell(
        f"trap '' TERM; sleep 120 & echo $! > {shlex.quote(str(pid_file))}; wait", cwd=tmp_path,
    )
    member = None
    try:
        member = await read_pid_file(pid_file)
        await await_or_fail(process.stop(0.1), what="stop the tool group")
        state = _pid_state(member)
        assert state is None or state.startswith("Z"), f"group member {member} still {state} after stop"
    finally:
        if member is not None:
            kill_group_if_present(process.pid)
        await await_or_fail(process.wait(), what="reap the leader")
