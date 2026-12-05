"""Stay alive until the ffmpeg we spawned exits, even if zeta dies."""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess
import sys
import time

_INTERVAL = 0.05
_WAITABLE = os.WEXITED | os.WNOWAIT | os.WNOHANG


def _stop(pid: int, term_grace: float) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + term_grace
    while os.waitid(os.P_PID, pid, _WAITABLE) is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
            break
        time.sleep(min(remaining, _INTERVAL))


def _supervise(argv: list[str], term_grace: float) -> int:
    # Control stdin belongs only to the supervisor. ffmpeg gets its own stdin
    # for graceful stop and inherits just the PCM and diagnostics pipes.
    child = subprocess.Popen(argv, stdin=subprocess.PIPE, start_new_session=True)
    assert child.stdin is not None
    pid = child.pid
    try:
        while os.waitid(os.P_PID, pid, _WAITABLE) is None:
            readable, _, _ = select.select([0], [], [], _INTERVAL)
            if not readable:
                continue
            command = os.read(0, 1)
            if not command:
                _stop(pid, term_grace)
                break
            if command == b"q" and not child.stdin.closed:
                with contextlib.suppress(OSError):
                    child.stdin.write(command)
                with contextlib.suppress(OSError):
                    child.stdin.close()
    except BaseException:
        _stop(pid, term_grace)
        raise
    finally:
        _, status = os.waitpid(pid, 0)
        child.returncode = code = os.waitstatus_to_exitcode(status)
        with contextlib.suppress(OSError):
            child.stdin.close()
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    try:
        sys.exit(_supervise(sys.argv[2:], float(sys.argv[1])))
    except OSError as exc:
        sys.exit(str(exc))
