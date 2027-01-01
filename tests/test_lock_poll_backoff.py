from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.project_locking import ProjectLockingMixin


def test_backoff_doubles_from_one_ms_to_cap_and_stops_at_deadline() -> None:
    from zeta.locking.poll import LockPollBackoff

    now = [100.0]
    poll = LockPollBackoff(0.2, clock=lambda: now[0])
    delays = []
    while (delay := poll.next_delay()) is not None:
        delays.append(delay)
        now[0] += delay
    assert delays[:7] == pytest.approx([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.05])
    assert max(delays) == pytest.approx(0.05)
    # the last sleep is cut so the loop wakes exactly at the deadline, not past it
    assert now[0] == pytest.approx(100.2)
    assert sum(delays) == pytest.approx(0.2)
    assert poll.next_delay() is None


def test_backoff_gives_no_sleep_when_the_timeout_is_already_spent() -> None:
    from zeta.locking.poll import LockPollBackoff

    assert LockPollBackoff(0, clock=lambda: 5.0).next_delay() is None


_HOLDER = """
import fcntl, os, select, sys, time
fd = os.open(sys.argv[1], os.O_RDWR)
fcntl.flock(fd, fcntl.LOCK_EX)
print("held", flush=True)
# release on the waiter's "go", or after 10 s so a blocking waiter cannot deadlock the test
select.select([sys.stdin], [], [], 10)
time.sleep(0.005)
fcntl.flock(fd, fcntl.LOCK_UN)
print("released", flush=True)
"""


@pytest.mark.platform
def test_lock_waiter_retries_on_the_backoff_schedule_while_another_process_holds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.locking.poll import LOCK_POLL_CAP_SECONDS, LOCK_POLL_FIRST_SECONDS

    # Record the waiter's sleeps instead of timing it: wall time after the
    # release depends on runner load, but the retry schedule does not. Only
    # this thread's sleeps count, and the holder is told to release from the
    # waiter's first sleep, so the waiter has always failed once by then.
    sleeps: list[float] = []
    real_sleep = time.sleep
    waiter = threading.get_ident()
    release = []

    def recording_sleep(seconds: float) -> None:
        if threading.get_ident() == waiter:
            if not sleeps:
                release[0]()
            sleeps.append(seconds)
        real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", recording_sleep)
    path = tmp_path / ".lock"
    path.write_bytes(b"")
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    fd = os.open(path, os.O_RDWR)
    try:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == "held"
        stdin = holder.stdin

        def tell_holder_to_release() -> None:
            stdin.write("go\n")
            stdin.flush()

        release.append(tell_holder_to_release)
        ProjectLockingMixin._acquire_lock_with_timeout(
            fd, fcntl.LOCK_EX, timeout_seconds=5.0
        )
        assert holder.stdout.readline().strip() == "released"
        fcntl.flock(fd, fcntl.LOCK_UN)
        # The waiter really contended (the holder had the lock), and it retried
        # on the backoff schedule: 1 ms, doubling, capped at 50 ms. So after any
        # release it tries again within one step of that schedule, however long
        # the holder took on a loaded runner; a fixed poll interval fails here.
        assert sleeps, "the waiter never had to wait for the holder"
        want = [
            min(LOCK_POLL_FIRST_SECONDS * 2**step, LOCK_POLL_CAP_SECONDS)
            for step in range(len(sleeps))
        ]
        assert sleeps == pytest.approx(want)
    finally:
        os.close(fd)
        holder.kill()
        holder.wait(hang_guard())
        for stream in (holder.stdin, holder.stdout):
            if stream is not None:
                stream.close()
