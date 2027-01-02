"""Spawn and own tool processes without running code in a forked Python child."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import errno
import json
import logging
import os
import signal
import socket
import subprocess
import sys
from asyncio import unix_events
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from threading import Thread
from typing import IO, Any

from ..process_env import subprocess_env
from .child_exit import observe_child_exit
from .os_sandbox import OsSandbox

logger = logging.getLogger(__name__)

_LAUNCHER_START_TIMEOUT_SECONDS = 10.0
# Allow signaled members to exit after the leader has been reaped.
_GROUP_EXIT_SECONDS = 1.0
_GROUP_POLL_SECONDS = 0.005
_PROC_PGRP_ONLY = 2
_PROC_BSDINFO_SIZE = 136
_SZOMB = 5
_POSIX_SPAWN_SETSID_SUPPORTED: bool | None = None
# Python ignores these; a tool command gets the default actions back.
_DEFAULT_SIGNALS = tuple(
    signum for signum in (signal.SIGPIPE, getattr(signal, "SIGXFSZ", None)) if signum is not None
)

# Linux runs every tool command through this launcher; Darwin spawns the command
# itself, stopped (``darwin_spawn``). Landlock must be applied inside the child.
_LAUNCHER = """
import errno, json, os, signal, sys
try:
    os.setsid()
except PermissionError:
    if os.getsid(0) != os.getpid() or os.getpgrp() != os.getpid():
        raise
cwd_fd = int(sys.argv[1])
ready_fd = int(sys.argv[2])
niceness = int(sys.argv[3])
try:
    current = os.getpriority(os.PRIO_PROCESS, 0)
    os.setpriority(os.PRIO_PROCESS, 0, min(19, current + niceness))
except (AttributeError, OSError):
    pass
os.fchdir(cwd_fd)
os.close(cwd_fd)
report_exec_error = sys.argv[-1] == "report-exec-error"
if report_exec_error:
    sys.argv.pop()
    os.set_inheritable(ready_fd, False)
inherited_targets = {ready_fd}
for inherited_fd in sys.argv[5:]:
    source, target = map(int, inherited_fd.split(':'))
    os.dup2(source, target)
    os.close(source)
    inherited_targets.add(target)
for inherited_fd in os.listdir('/dev/fd'):
    fd = int(inherited_fd)
    if fd > 2 and fd not in inherited_targets:
        try:
            os.close(fd)
        except OSError:
            pass
for signum in (signal.SIGPIPE, getattr(signal, 'SIGXFSZ', None)):
    if signum is not None:
        signal.signal(signum, signal.SIG_DFL)
os.write(ready_fd, b'1')
# Run nothing until zeta has recorded this process; if zeta died first, EOF ends the launcher here.
if os.read(ready_fd, 1) != b'1':
    os._exit(1)
(executable, *argv), landlock = json.loads(sys.argv[4])
if landlock is not None:
    # The child write sandbox (Linux): grant each root, then restrict this process and every
    # descendant. A root that vanished since the scope was built is skipped (fewer writes).
    import ctypes, stat, struct
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    def checked(result):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result
    try:
        rights, file_rights, grants = landlock
        checked(libc.prctl(ctypes.c_int(38), ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)))
        attr = struct.pack('=Q', rights)
        ruleset = checked(libc.syscall(ctypes.c_long(444), attr, ctypes.c_long(len(attr)), ctypes.c_long(0)))
        for grant in grants:
            try:
                fd = os.open(grant, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                mode = os.fstat(fd).st_mode
                if stat.S_ISDIR(mode) or stat.S_ISREG(mode):
                    rule = struct.pack('=Qi', rights if stat.S_ISDIR(mode) else file_rights, fd)
                    checked(libc.syscall(ctypes.c_long(445), ctypes.c_long(ruleset), ctypes.c_long(1), rule, ctypes.c_long(0)))
            finally:
                os.close(fd)
        checked(libc.syscall(ctypes.c_long(446), ctypes.c_long(ruleset), ctypes.c_long(0)))
        os.close(ruleset)
    except OSError as error:
        # Fail closed: a child whose scope reads "on" never runs unrestricted.
        os.write(2, f'zeta sandbox: landlock failed: {error}\\n'.encode())
        os._exit(126)
if not report_exec_error:
    os.close(ready_fd)
    os.execvpe(executable, argv, os.environ)
try:
    os.execvpe(executable, argv, os.environ)
except OSError as exc:
    status = 127 if exc.errno in (errno.ENOENT, errno.ENOTDIR) else 126
    os.write(ready_fd, bytes((status,)))
    os._exit(status)
"""


class ToolExecError(OSError):
    """The launcher reached exec, but the requested executable could not run."""

    def __init__(self, exit_code: int) -> None:
        self.exit_code = exit_code
        super().__init__("executable not found" if exit_code == 127 else "executable could not run")


class _SpawnedProcess:
    def __init__(
        self,
        pid: int,
        *,
        stdin: IO[bytes] | None,
        stdout: IO[bytes] | None,
        stderr: IO[bytes] | None,
        ready: IO[bytes] | None,
    ) -> None:
        self.pid = pid
        self.stdin = stdin
        self.stdout = stdout
        self.stderr = stderr
        self.ready = ready
        self.returncode: int | None = None
        self.reaped = False

        self.group_ready = False
        self.report_exec_error = False
        self._force: asyncio.TimerHandle | None = None
        self.prepare: Callable[[int], Awaitable[None]] | None = None
        self._killed = False

    def watch(self, transport: _ToolSubprocessTransport) -> None:
        self._transport = transport
        self._loop = asyncio.get_running_loop()
        self._exited = self._loop.create_future()
        self.leader_exited = asyncio.Event()

    def _wait_for_exit(self) -> None:
        try:
            observe_child_exit(self.pid)
        except ChildProcessError:
            self._loop.call_soon_threadsafe(self._finish_reap, None)
        except OSError as error:
            # Retire event-loop signaling before the worker reaps on observer failure.
            retired: Future[None] = Future()
            self._loop.call_soon_threadsafe(self._retire_signaling, retired)
            retired.result()
            self._loop.call_soon_threadsafe(self._finish_reap, self._wait_status(), error)
        else:
            self._loop.call_soon_threadsafe(self._observed_exit)

    def _retire_signaling(self, retired: Future[None]) -> None:
        try:
            self.kill()
        finally:
            retired.set_result(None)

    def _observed_exit(self) -> None:
        self.leader_exited.set()
        self._finish_stop_if_group_gone()
        self._reap_if_finished()

    def _finish_stop_if_group_gone(self) -> None:
        # The stop grace exists only to SIGKILL survivors. While the leader is unreaped its pgid
        # stays pinned, and Darwin answers signal 0 with EPERM once no live member is left, so
        # escalate now instead of waiting out the timer. Linux counts the zombie leader as a
        # member, so there a stop keeps the full grace as before.
        if self._force is None or not self.group_ready or not self.leader_exited.is_set():
            return
        try:
            os.killpg(self.pid, 0)
        except (ProcessLookupError, PermissionError):
            self._escalate()

    def _reap_if_finished(self) -> None:
        # Prepared execs also retain their group after EOF, until an explicit stop.
        if (
            self.leader_exited.is_set()
            and self.returncode is None
            and self._force is None
            and (self._killed or (self.prepare is None and self._transport.output_disconnected()))
        ):
            self._reap()

    def _wait_status(self) -> int | None:
        try:
            return os.waitpid(self.pid, 0)[1]
        except ChildProcessError:
            return None

    def _reap(self) -> None:
        self._finish_reap(self._wait_status())

    def _finish_reap(self, status: int | None, error: OSError | None = None) -> None:
        self.leader_exited.set()
        if self._force is not None:
            self._force.cancel()
            self._force = None
        self.reaped = status is not None
        self.returncode = os.waitstatus_to_exitcode(status) if self.reaped else 255
        if error is not None:
            # Close even inherited pipes, after asyncio finishes connecting them.
            self._transport._call(self._transport.close)
        self._transport._process_exited(self.returncode)
        if not self._exited.done():
            if error is None:
                self._exited.set_result(None)
            else:
                self._exited.set_exception(error)

    async def wait_reaped(self) -> None:
        await _join_cleanup(self._exited)

    def poll(self) -> int | None:
        return self.returncode

    def _signal(self, signum: int) -> None:
        # Only the loop signals. Reaping cannot begin until signaling is retired.
        if self.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                if self.group_ready:
                    try:
                        os.killpg(self.pid, signum)
                        return
                    except PermissionError:
                        # Darwin can reject a signal to a group with no live members.
                        # Only the same unreaped leader is safe as a fallback.
                        pass
                os.kill(self.pid, signum)

    def kill(self) -> None:
        if self.returncode is not None or self._killed:
            return
        self._killed = True
        try:
            self._signal(signal.SIGKILL)
        finally:
            if self._force is not None:
                self._force.cancel()
                self._force = None
            self._reap_if_finished()

    def _escalate(self) -> None:
        try:
            self.kill()
        except OSError as exc:
            if not self._exited.done():
                self._exited.set_exception(exc)

    def begin_stop(self, grace: float) -> asyncio.Future[None]:
        if self.returncode is None and self._force is None and not self._killed:
            self._signal(signal.SIGTERM)
            self._force = self._loop.call_later(grace, self._escalate)
            self._finish_stop_if_group_gone()
        return self._exited


class ToolProcess(asyncio.subprocess.Process):
    async def wait_leader_exit(self) -> None:
        """Observe exit without releasing ownership of the process group."""
        await self._transport.owner.leader_exited.wait()

    async def wait(self) -> int:
        await asyncio.shield(self._transport.owner._exited)
        return await super().wait()

    async def stop(self, grace: float) -> bool:
        """Stop the pinned group. True requires leader reap and no live group members."""
        owner = self._transport.owner
        await asyncio.shield(owner.begin_stop(grace))
        return owner.reaped and owner.group_ready and await _wait_group_gone(self.pid)

    def close_pipes(self) -> None:
        """Discard local stdio after stopping, even if descendants hold it open."""
        if self.stdin is not None:
            if self.stdin.transport.get_write_buffer_size():
                self.stdin.transport.abort()
            else:
                self.stdin.close()
        for fd in (1, 2):
            if pipe := self._transport.get_pipe_transport(fd):
                pipe.close()


class _ToolSubprocessTransport(unix_events._UnixSubprocessTransport):  # type: ignore[attr-defined]
    def output_disconnected(self) -> bool:
        return all(pipe is not None and pipe.disconnected for fd, pipe in self._pipes.items() if fd != 0)

    def _pipe_connection_lost(self, fd: int, exc: BaseException | None) -> None:
        super()._pipe_connection_lost(fd, exc)
        if fd != 0:
            self.owner._reap_if_finished()

    def _start(
        self,
        args: Sequence[str],
        shell: bool,
        stdin: int,
        stdout: int,
        stderr: int,
        bufsize: int,
        **kwargs: Any,
    ) -> None:
        del shell, bufsize
        self.owner = self._proc = _posix_spawn(args, stdin, stdout, stderr, **kwargs)


def _group_has_no_live_members(pgid: int) -> bool:
    # Darwin can report EPERM for a group with only zombies. Enumerate the
    # group without exec (sandboxed hosts may deny /bin/ps); failure is not proof.
    try:
        if sys.platform == "darwin":
            return not any(_darwin_live(pid) for pid in _darwin_group_pids(pgid))
        if sys.platform == "linux":
            return not any(_linux_live_member(pid, pgid) for pid in filter(str.isdigit, os.listdir("/proc")))
    except OSError:
        pass
    return False


def _darwin_group_pids(pgid: int) -> list[int]:
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    buffer = (ctypes.c_int * 4096)()
    size = libproc.proc_listpids(_PROC_PGRP_ONLY, ctypes.c_uint32(pgid), buffer, ctypes.sizeof(buffer))
    if size < 0 or size >= ctypes.sizeof(buffer):
        raise OSError("cannot list process group")
    return [pid for pid in buffer[: size // ctypes.sizeof(ctypes.c_int)] if pid > 0]


def _darwin_live(pid: int) -> bool:
    # PROC_PIDTBSDINFO: pbi_status is the second uint32; a zombie fails with ESRCH or reports SZOMB.
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = ctypes.create_string_buffer(_PROC_BSDINFO_SIZE)
    ctypes.set_errno(0)
    if libproc.proc_pidinfo(pid, 3, ctypes.c_uint64(0), info, _PROC_BSDINFO_SIZE) != _PROC_BSDINFO_SIZE:
        if ctypes.get_errno() == errno.ESRCH:
            return False
        raise OSError("cannot read process status")
    return int.from_bytes(info.raw[4:8], sys.byteorder) != _SZOMB


def _linux_live_member(pid: str, pgid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as file:
            fields = file.read().rsplit(b") ", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        # The process exited between listing /proc and reading its stat.
        return False
    return int(fields[2]) == pgid and fields[0] not in {b"Z", b"X"}


async def _wait_group_gone(pgid: int) -> bool:
    # Signal 0 only: the group ID is no longer pinned after the leader was reaped.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _GROUP_EXIT_SECONDS
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            # Darwin can answer EPERM while a signaled member is still exiting, so a live
            # member found here is not final until the deadline.
            if await asyncio.to_thread(_group_has_no_live_members, pgid):
                return True
        if loop.time() >= deadline:
            if await asyncio.to_thread(_group_has_no_live_members, pgid):
                return True
            logger.warning("tool process group %d still has unverified members", pgid)
            return False
        await asyncio.sleep(_GROUP_POLL_SECONDS)


async def _join_cleanup(future: asyncio.Future[None]) -> None:
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            # Startup is already unwinding; don't abandon pipes or the leader.
            continue
    future.result()


async def create_tool_subprocess_shell(
    command: str,
    *,
    cwd: str | Path | None = None,
    cwd_fd: int | None = None,
    stdin: int = asyncio.subprocess.DEVNULL,
    stdout: int = asyncio.subprocess.PIPE,
    stderr: int = asyncio.subprocess.PIPE,
    pass_fds: Sequence[int] = (),
    env: Mapping[str, str] | None = None,
    niceness: int = 0,
    on_spawn: Callable[[int], None] | None = None,
    sandbox: OsSandbox | None = None,
) -> ToolProcess:
    """Start a shell; ``on_spawn`` gets the pid before it may run; ``sandbox`` bounds its writes."""
    argv: tuple[str, ...] = ("/bin/sh", "sh", "-c", command)
    landlock = None
    if sandbox is not None:
        argv, landlock = sandbox.launch(argv)
    return await _create_tool_subprocess(
        argv, cwd=cwd, cwd_fd=cwd_fd, stdin=stdin, stdout=stdout, stderr=stderr, pass_fds=pass_fds,
        env=env, niceness=niceness, on_spawn=on_spawn, landlock=landlock,
    )


async def create_tool_subprocess_exec(
    argv: Sequence[str], *, cwd: str | None = None, cwd_fd: int | None = None,
    env: Mapping[str, str], pass_fds: Sequence[int] = (),
    prepare: Callable[[int], Awaitable[None]] | None = None, limit: int,
    stdin: int = asyncio.subprocess.PIPE,
) -> ToolProcess:
    """Commit ownership before exec; caller must explicitly stop the owned group."""
    return await _create_tool_subprocess(
        (argv[0], *argv), cwd=cwd, cwd_fd=cwd_fd, env=env, pass_fds=pass_fds,
        stdin=stdin, prepare=prepare, limit=limit,
    )


async def create_tool_subprocess_argv(
    argv: Sequence[str],
    *,
    cwd_fd: int,
    pass_fds: Sequence[int],
    env: Mapping[str, str],
    niceness: int,
    on_spawn: Callable[[int], None] | None,
    sandbox: OsSandbox | None = None,
) -> ToolProcess:
    """Start owned argv in a bound cwd; raise ToolExecError on OS exec failure; ``sandbox`` bounds writes."""
    command: tuple[str, ...] = (argv[0], *argv)
    landlock = None
    if sandbox is not None:
        command, landlock = sandbox.launch(command)
    return await _create_tool_subprocess(
        command, cwd=None, cwd_fd=cwd_fd, env=env,
        pass_fds=pass_fds,
        stdin=asyncio.subprocess.DEVNULL, niceness=niceness, on_spawn=on_spawn,
        report_exec_error=True, landlock=landlock,
    )


async def _create_tool_subprocess(
    argv: Sequence[str], *, cwd: str | Path | None, env: Mapping[str, str] | None,
    pass_fds: Sequence[int], cwd_fd: int | None = None, stdin: int,
    stdout: int = asyncio.subprocess.PIPE, stderr: int = asyncio.subprocess.PIPE,
    niceness: int = 0, on_spawn: Callable[[int], None] | None = None,
    prepare: Callable[[int], Awaitable[None]] | None = None, limit: int = asyncio.streams._DEFAULT_LIMIT,
    report_exec_error: bool = False,
    landlock: list[object] | None = None,
) -> ToolProcess:
    if env is None:
        env = await asyncio.to_thread(subprocess_env)
    if signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN:
        raise OSError("tool subprocesses require reaping; SIGCHLD is ignored")
    if cwd_fd is None:
        directory = os.fspath(cwd if cwd is not None else os.getcwd())
        owned_cwd_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        cwd_fd = owned_cwd_fd
    else:
        owned_cwd_fd = None
    try:
        loop = asyncio.get_running_loop()
        protocol = asyncio.subprocess.SubprocessStreamProtocol(limit, loop)
        waiter = loop.create_future()
        child: Future[_SpawnedProcess | None] = Future()

        def watch_child() -> None:
            if (process := child.result()) is not None:
                process._wait_for_exit()

        # Fail before spawning if there is no thread to observe the child.
        Thread(target=watch_child, daemon=True).start()
        try:
            transport = _ToolSubprocessTransport(
                loop,
                protocol,
                tuple(argv),
                False,
                stdin,
                stdout,
                stderr,
                0,
                waiter=waiter,
                cwd_fd=cwd_fd,
                pass_fds=tuple(pass_fds),
                report_exec_error=report_exec_error,
                env=dict(env),
                niceness=niceness,
                landlock=landlock,
            )
            proc = transport.owner
            proc.prepare = prepare
            proc.report_exec_error = report_exec_error
            proc.watch(transport)
        except BaseException:
            child.set_result(None)
            raise
        child.set_result(proc)
        try:
            if on_spawn is not None:
                on_spawn(proc.pid)
            if proc.ready is None and prepare is None:
                # Darwin: resume before any await, so a zeta that dies from here on never
                # leaves a stopped, unrecoverable command. Its pipes already exist.
                _resume_stopped(proc)
            await asyncio.shield(waiter)
            await _release(process=proc)
        except BaseException:
            if proc.ready is not None:
                proc.ready.close()
            # Finish pipe setup before closing; transport.close only closes connected pipes.
            with contextlib.suppress(Exception):
                await _join_cleanup(waiter)
            transport.close()
            await proc.wait_reaped()
            raise
        return ToolProcess(transport, protocol, loop)
    finally:
        if owned_cwd_fd is not None:
            os.close(owned_cwd_fd)


async def _read_launcher_byte(fd: int) -> bytes:
    loop = asyncio.get_running_loop()
    ready = loop.create_future()

    def consume_byte() -> None:
        loop.remove_reader(fd)
        if not ready.done():
            try:
                ready.set_result(os.read(fd, 1))
            except OSError as exc:
                ready.set_exception(exc)

    loop.add_reader(fd, consume_byte)
    try:
        async with asyncio.timeout(_LAUNCHER_START_TIMEOUT_SECONDS):
            return await ready
    finally:
        loop.remove_reader(fd)


async def _release(*, process: _SpawnedProcess) -> None:
    """Let the owned command run, after ``on_spawn`` and ``prepare`` have seen its pid."""
    await (_release_stopped(process) if process.ready is None else _release_launcher(process))


def _resume_stopped(process: _SpawnedProcess) -> None:
    process.group_ready = True
    if process.returncode is None:
        # Unreaped, so the pid still names this child.
        os.kill(process.pid, signal.SIGCONT)


async def _release_stopped(process: _SpawnedProcess) -> None:
    # Darwin: the command itself was spawned stopped in its own session. Without
    # ``prepare`` it was already resumed before the first await (see _create_tool_subprocess).
    if process.prepare is None:
        return
    process.group_ready = True
    if process.returncode is not None:
        raise RuntimeError("tool subprocess lost ownership before exec")
    await process.prepare(process.pid)
    _resume_stopped(process)


async def _release_launcher(process: _SpawnedProcess) -> None:
    assert process.ready is not None
    fd = process.ready.fileno()
    try:
        try:
            ready_byte = await _read_launcher_byte(fd)
        except TimeoutError:
            raise RuntimeError("tool subprocess launcher failed to start") from None
        if ready_byte != b"1":
            raise RuntimeError("tool subprocess launcher failed to start")
        process.group_ready = True
        if process.prepare is not None:
            if process.returncode is not None:
                raise RuntimeError("tool subprocess launcher lost ownership before exec")
            await process.prepare(process.pid)
            os.write(fd, b"1")
            return
        with contextlib.suppress(OSError):
            # A launcher that already died reports through its exit status.
            os.write(fd, b"1")
        if process.report_exec_error:
            # After go, the same socket carries only a bounded exec error. At
            # successful exec the kernel closes the launcher end; Bash never sees it.
            try:
                failure = await _read_launcher_byte(fd)
            except TimeoutError:
                raise RuntimeError("tool subprocess launcher did not finish exec") from None
            if failure:
                if failure[0] not in (126, 127):
                    raise RuntimeError("invalid tool subprocess exec status")
                raise ToolExecError(failure[0])
    finally:
        process.ready.close()


class _PipeOwner:
    def __init__(self, stdin: int, stdout: int, stderr: int, *, handshake: bool) -> None:
        self.opened: set[int] = set()
        self.parent_stdin: IO[bytes] | None = None
        self.parent_stdout: IO[bytes] | None = None
        self.parent_stderr: IO[bytes] | None = None
        self.parent_ready: IO[bytes] | None = None
        self.child_ready = -1
        if handshake:
            # Two-way: the launcher says ready, then waits for zeta's go byte.
            parent_ready, self.child_ready = (end.detach() for end in socket.socketpair())
            self.opened.update((parent_ready, self.child_ready))
            self.parent_ready = os.fdopen(parent_ready, "rb", buffering=0)
            self.opened.remove(parent_ready)
        if stdin == subprocess.PIPE:
            child_stdin, parent_stdin = os.pipe()
            self.opened.update((child_stdin, parent_stdin))
            self.parent_stdin = os.fdopen(parent_stdin, "wb", buffering=0)
            self.opened.remove(parent_stdin)
        else:
            child_stdin = os.dup(stdin) if stdin >= 0 else os.open(os.devnull, os.O_RDONLY)
            self.opened.add(child_stdin)
        self.child_stdin = child_stdin

        if stdout == subprocess.PIPE:
            parent_stdout, self.child_stdout = os.pipe()
            self.opened.update((parent_stdout, self.child_stdout))
            self.parent_stdout = os.fdopen(parent_stdout, "rb", buffering=0)
            self.opened.remove(parent_stdout)
        else:
            self.child_stdout = os.open(os.devnull, os.O_WRONLY)
            self.opened.add(self.child_stdout)
        if stderr == subprocess.PIPE:
            parent_stderr, self.child_stderr = os.pipe()
            self.opened.update((parent_stderr, self.child_stderr))
            self.parent_stderr = os.fdopen(parent_stderr, "rb", buffering=0)
            self.opened.remove(parent_stderr)
        else:
            self.child_stderr = self.child_stdout

    def transfer(self, pid: int) -> _SpawnedProcess:
        process = _SpawnedProcess(
            pid,
            stdin=self.parent_stdin,
            stdout=self.parent_stdout,
            stderr=self.parent_stderr,
            ready=self.parent_ready,
        )
        self.parent_stdin = self.parent_stdout = self.parent_stderr = None
        self.parent_ready = None
        self.close()
        return process

    def close(self) -> None:
        for stream in (
            self.parent_stdin,
            self.parent_stdout,
            self.parent_stderr,
            self.parent_ready,
        ):
            if stream is not None:
                stream.close()
        for fd in self.opened:
            try:
                os.close(fd)
            except OSError:
                pass
        self.opened.clear()


def _file_actions(
    owner: _PipeOwner, inherited: tuple[int, ...], child_fds: tuple[int, ...]
) -> list[tuple[int, int, int]]:
    actions = [
        (os.POSIX_SPAWN_DUP2, owner.child_stdin, 0),
        (os.POSIX_SPAWN_DUP2, owner.child_stdout, 1),
        (os.POSIX_SPAWN_DUP2, owner.child_stderr, 2),
        *(
            (os.POSIX_SPAWN_DUP2, source, target)
            for source, target in zip(inherited, child_fds, strict=True)
        ),
    ]
    actions.extend((os.POSIX_SPAWN_CLOSE, fd) for fd in owner.opened)
    return actions


def _posix_spawn(
    args: Sequence[str],
    stdin: int,
    stdout: int,
    stderr: int,
    *,
    cwd_fd: int,
    pass_fds: Sequence[int],
    env: Mapping[str, str],
    report_exec_error: bool,
    niceness: int,
    landlock: list[object] | None,
) -> _SpawnedProcess:
    if any((b"\0" in arg if isinstance(arg, bytes) else "\0" in arg) for arg in args):
        raise ValueError("embedded null byte")
    if stdin < 0 and stdin not in (subprocess.PIPE, subprocess.DEVNULL):
        raise ValueError("tool subprocess stdin must be a descriptor, PIPE or DEVNULL")
    if stdout not in (subprocess.PIPE, subprocess.DEVNULL):
        raise ValueError("tool subprocess stdout must be PIPE or DEVNULL")
    if stderr not in (subprocess.PIPE, subprocess.STDOUT):
        raise ValueError("tool subprocess stderr must be PIPE or STDOUT")
    if sys.platform == "darwin":
        if landlock is not None:
            raise ValueError("landlock rules exist only on Linux")
        return _spawn_stopped(
            args, stdin, stdout, stderr, cwd_fd=cwd_fd, pass_fds=pass_fds, env=env,
            report_exec_error=report_exec_error, niceness=niceness,
        )

    owner: _PipeOwner | None = None
    try:
        owner = _PipeOwner(stdin, stdout, stderr, handshake=True)
        inherited = (cwd_fd, owner.child_ready, *pass_fds)
        unavailable = {0, 1, 2, *owner.opened, *inherited}
        child_fds = tuple(
            fd
            for fd in range(3, 3 + len(unavailable) + len(inherited))
            if fd not in unavailable
        )[: len(inherited)]
        spawn_args = (
            sys.executable, "-I", "-S", "-c", _LAUNCHER,
            str(child_fds[0]),
            str(child_fds[1]),
            str(niceness),
            json.dumps([list(args), landlock]),
            *(
                f"{source}:{target}"
                for source, target in zip(child_fds[2:], pass_fds, strict=True)
            ),
            *(("report-exec-error",) if report_exec_error else ()),
        )
        spawn_kwargs = {
            "file_actions": _file_actions(owner, inherited, child_fds),
            "setsigdef": _DEFAULT_SIGNALS,
        }
        global _POSIX_SPAWN_SETSID_SUPPORTED
        if _POSIX_SPAWN_SETSID_SUPPORTED is not False:
            try:
                pid = os.posix_spawn(
                    spawn_args[0], spawn_args, env, setsid=True, **spawn_kwargs
                )
            except NotImplementedError:
                _POSIX_SPAWN_SETSID_SUPPORTED = False
            else:
                _POSIX_SPAWN_SETSID_SUPPORTED = True
                return owner.transfer(pid)
        pid = os.posix_spawn(spawn_args[0], spawn_args, env, **spawn_kwargs)
        return owner.transfer(pid)
    except BaseException:
        if owner is not None:
            owner.close()
        raise


def _spawn_stopped(
    args: Sequence[str],
    stdin: int,
    stdout: int,
    stderr: int,
    *,
    cwd_fd: int,
    pass_fds: Sequence[int],
    env: Mapping[str, str],
    report_exec_error: bool,
    niceness: int,
) -> _SpawnedProcess:
    from . import darwin_spawn

    owner = _PipeOwner(stdin, stdout, stderr, handshake=False)
    try:
        try:
            pid = darwin_spawn.spawn_stopped(
                args, env,
                dup2=((owner.child_stdin, 0), (owner.child_stdout, 1), (owner.child_stderr, 2)),
                inherit=tuple(pass_fds), cwd_fd=cwd_fd, sigdefault=_DEFAULT_SIGNALS,
            )
        except OSError as exc:
            if not report_exec_error:
                raise
            raise ToolExecError(127 if exc.errno in (errno.ENOENT, errno.ENOTDIR) else 126) from None
        if niceness:
            # The child is stopped, so it runs nothing at its old priority.
            with contextlib.suppress(OSError):
                current = os.getpriority(os.PRIO_PROCESS, pid)
                os.setpriority(os.PRIO_PROCESS, pid, min(19, current + niceness))
        return owner.transfer(pid)
    except BaseException:
        owner.close()
        raise
