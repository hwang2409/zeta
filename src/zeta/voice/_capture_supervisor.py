"""Stay alive until the ffmpeg we spawned exits, even if zeta dies."""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor

from ..core.process.child_exit import observe_child_exit

_INTERVAL = 0.05


def _signal(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def _stop(pid: int, term_grace: float, exited: Future[None]) -> None:
    if exited.done():
        return
    _signal(pid, signal.SIGTERM)
    try:
        exited.result(timeout=term_grace)
    except TimeoutError:
        _signal(pid, signal.SIGKILL)


def _supervise(argv: list[str], term_grace: float) -> int:
    # Control stdin belongs only to the supervisor. ffmpeg gets its own stdin
    # for graceful stop and inherits just the PCM and diagnostics pipes.
    child = subprocess.Popen(argv, stdin=subprocess.PIPE, start_new_session=True)
    assert child.stdin is not None
    pid = child.pid
    with ThreadPoolExecutor(max_workers=1) as observer:
        # Observe off-thread so the owner can still service control EOF.
        exited = observer.submit(observe_child_exit, pid)
        try:
            while not exited.done():
                readable, _, _ = select.select([0], [], [], _INTERVAL)
                if not readable:
                    continue
                command = os.read(0, 1)
                if not command:
                    break
                if command == b"q" and not child.stdin.closed:
                    with contextlib.suppress(OSError):
                        child.stdin.write(command)
                    with contextlib.suppress(OSError):
                        child.stdin.close()
        finally:
            try:
                _stop(pid, term_grace, exited)
                exited.result()
            except OSError as exc:
                if not isinstance(exc, ChildProcessError):
                    _signal(pid, signal.SIGKILL)
                raise
            finally:
                with contextlib.suppress(OSError):
                    child.stdin.close()
                _, status = os.waitpid(pid, 0)
                child.returncode = code = os.waitstatus_to_exitcode(status)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    try:
        sys.exit(_supervise(sys.argv[2:], float(sys.argv[1])))
    except OSError as exc:
        sys.exit(str(exc))
