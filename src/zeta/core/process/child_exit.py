"""Observe direct-child exit without releasing ownership of the PID."""

import os
import select
from contextlib import closing


def observe_child_exit(pid: int) -> None:
    """Block off-loop until the caller's still-unreaped child exits."""
    if hasattr(os, "waitid"):
        while True:
            event = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
            if event.si_code != os.CLD_STOPPED:
                return
            # Darwin can report stops despite WEXITED; clear only the stop status.
            os.waitid(os.P_PID, pid, os.WSTOPPED | os.WNOHANG)
    else:
        with closing(select.kqueue()) as queue:
            event = select.kevent(pid, filter=select.KQ_FILTER_PROC, fflags=select.KQ_NOTE_EXIT)
            try:
                queue.control([event], 1)
            except ProcessLookupError:
                # NOTE_EXIT registration can lose to exit, but the owner still pins the PID.
                pass
