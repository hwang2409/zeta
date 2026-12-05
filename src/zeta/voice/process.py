"""one owned child process group; every blocking call runs on a worker thread."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Protocol

from ..core.process_env import subprocess_env
from ..core.thread_call import run_must_complete_thread_call

TERMINATE_SECONDS = 2.0
KILL_SECONDS = 2.0


class StdoutSink(Protocol):
    """Receives stdout chunks on the reader thread; ``close`` runs at EOF."""

    def write(self, chunk: bytes) -> None: ...
    def close(self) -> None: ...


class OwnedProcess:
    """Own the only reap and serialize stop requests for one voice leader."""

    def __init__(self, popen: subprocess.Popen[bytes], capture: bool) -> None:
        self._popen = popen
        self._capture = capture
        self.stdout = bytearray()
        self.stderr = bytearray()
        self._readers: list[threading.Thread] = []
        self._stop_lock = threading.Lock()
        self._ownership = threading.Lock()
        self._exited = threading.Event()
        self._result: Future[int] = Future()

    @property
    def pid(self) -> int:
        return self._popen.pid

    @classmethod
    async def spawn(
        cls,
        argv: Sequence[str],
        *,
        stdout_sink: StdoutSink | None = None,
        stdout_limit: int = 64 * 1024,
        stderr_limit: int = 64 * 1024,
        capture: bool = False,
    ) -> OwnedProcess:
        launch = list(argv)
        if capture:
            supervisor = Path(__file__).with_name("_capture_supervisor.py")
            launch = [sys.executable, "-I", str(supervisor), str(TERMINATE_SECONDS), *launch]
        spawn = functools.partial(cls._spawn_blocking, launch, stdout_sink, stdout_limit, stderr_limit, capture)
        return await run_stoppable(lambda _stop: spawn(), cleanup=lambda process: process._kill_blocking())

    @classmethod
    def _spawn_blocking(
        cls, argv: list[str], sink: StdoutSink | None, stdout_limit: int, stderr_limit: int, capture: bool
    ) -> OwnedProcess:
        popen = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=subprocess_env(),
            start_new_session=True,
        )
        process = cls(popen, capture)
        assert popen.stdout is not None and popen.stderr is not None
        stdout = sink or _BoundedBuffer(process.stdout, stdout_limit)
        for stream, target in ((popen.stdout, stdout), (popen.stderr, _BoundedBuffer(process.stderr, stderr_limit))):
            reader = threading.Thread(target=_pump, args=(stream, target), name="zeta-voice-pipe", daemon=True)
            reader.start()
            process._readers.append(reader)
        threading.Thread(target=process._observe_and_reap, name="zeta-voice-reap", daemon=True).start()
        return process

    def _observe_and_reap(self) -> None:
        try:
            os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOWAIT)
            with self._ownership:
                _, status = os.waitpid(self.pid, 0)
                code = os.waitstatus_to_exitcode(status)
                self._popen.returncode = code
                self._exited.set()
                self._close_stdin()
        except OSError as exc:
            with self._ownership:
                self._exited.set()  # no further signals if ownership cannot be proved
                self._close_stdin()
            self._result.set_exception(exc)
            return
        for reader in self._readers:
            reader.join()
        self._result.set_result(code)

    async def wait(self) -> int:
        """Wait for exit and drained pipes without giving away ownership on cancellation."""
        return await asyncio.shield(asyncio.wrap_future(self._result))

    async def request_stop(self, command: bytes, grace: float) -> int:
        """Ask the child to finish cleanly, then stop it on deadline."""
        return await run_must_complete_thread_call(functools.partial(self._stop_blocking, command, grace))

    def _stop_blocking(self, command: bytes, grace: float) -> int:
        with self._stop_lock:
            with self._ownership:
                stdin = self._popen.stdin
                if not self._exited.is_set() and stdin is not None:
                    with contextlib.suppress(OSError):
                        stdin.write(command)
                        stdin.flush()
            if not self._exited.wait(grace):
                self._terminate()
        return self._result.result()

    async def kill(self) -> None:
        await run_must_complete_thread_call(self._kill_blocking)

    def _kill_blocking(self) -> None:
        with self._stop_lock:
            self._terminate()
        self._result.result()

    def _terminate(self) -> None:
        try:
            if self._capture:
                # Never kill the supervisor out from under its own child.
                with self._ownership:
                    self._close_stdin()
                if self._exited.wait(TERMINATE_SECONDS + KILL_SECONDS):
                    return
            else:
                for sig, deadline in ((signal.SIGTERM, TERMINATE_SECONDS), (signal.SIGKILL, KILL_SECONDS)):
                    with self._ownership:
                        if self._exited.is_set():
                            return
                        # macOS can stop finding a signalable member before it is reaped.
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.killpg(self.pid, sig)
                    if self._exited.wait(deadline):
                        return
            raise RuntimeError(f"voice child pid {self.pid} did not exit by the SIGKILL deadline")
        finally:
            with self._ownership:
                self._close_stdin()

    def _close_stdin(self) -> None:
        if self._popen.stdin is not None:
            with contextlib.suppress(OSError):
                self._popen.stdin.close()


async def run_stoppable[T](
    function: Callable[[threading.Event], T], *, cleanup: Callable[[T], None] | None = None
) -> T:
    """Run blocking work on a thread; on cancel, set its stop event and wait for it.

    Cancellation propagates only after the thread returns and ``cleanup`` (also
    off-loop) has released whatever it produced.
    """
    stop = threading.Event()
    worker = asyncio.get_running_loop().run_in_executor(None, function, stop)
    cancelled = False
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled = True
            stop.set()
    if not cancelled:
        return worker.result()
    if cleanup is not None and worker.exception() is None:
        await run_must_complete_thread_call(functools.partial(cleanup, worker.result()))
    raise asyncio.CancelledError


class _BoundedBuffer:
    def __init__(self, target: bytearray, limit: int) -> None:
        self._target = target
        self._limit = limit

    def write(self, chunk: bytes) -> None:
        self._target.extend(chunk[: max(0, self._limit - len(self._target))])

    def close(self) -> None:
        return None


def _pump(stream: object, sink: StdoutSink) -> None:
    read: Callable[[int], bytes] = stream.read1  # type: ignore[attr-defined]
    try:
        while chunk := read(64 * 1024):
            sink.write(chunk)
    finally:
        sink.close()
        stream.close()  # type: ignore[attr-defined]
