"""A parked host that cannot reopen through its handoff starts as an ordinary launch.

A failure between park and host startup never ends the host: it leaves
`run/upgrade/<attempt>.<generation>.failed.json` (the stage, the exception class,
and a short message; never argv or environment) and then runs its same command
without the handoff. That ordinary launch keeps every launch fence: the install
lock and the recovery refusal.
"""

from __future__ import annotations

import os
import time
from contextlib import suppress
from pathlib import Path
from typing import NoReturn

from . import _receipt
from .hooks import FALLBACK_ENV, HANDOFF_ENV

FAILED = ".failed.json"
_EXEC_SECONDS = 5.0  # a tool reinstall can replace the launcher while we exec it


def record(home: Path | None, key: str | None, stage: str, error: BaseException) -> None:
    """Best effort: a failure to record never stops the fallback."""
    if home is None:
        return
    pid = os.getpid()
    message = (str(error).splitlines() or [""])[0][:200]
    with suppress(OSError, ValueError, TypeError), _receipt.home_dir(home) as (fd, _), \
            _receipt.records(fd, create=True) as records:
        _receipt.replace(records, f"{key or f'unknown.{pid}'}{FAILED}",
                         {"pid": pid, "stage": stage, "error": type(error).__name__, "message": message})


def exec_ordinary(command: tuple[str, ...] | list[str]) -> NoReturn:
    """Replace this process with `command` as an ordinary launch; raises OSError if it cannot."""
    env = {key: value for key, value in os.environ.items() if key != HANDOFF_ENV}
    env[FALLBACK_ENV] = "1"
    deadline = time.monotonic() + _EXEC_SECONDS
    while True:
        try:
            os.execve(command[0], command, env)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)
