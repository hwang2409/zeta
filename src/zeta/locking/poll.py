"""Backoff schedule for nonblocking lock retry loops with one deadline."""

from __future__ import annotations

from collections.abc import Callable

LOCK_POLL_FIRST_SECONDS = 0.001
LOCK_POLL_CAP_SECONDS = 0.05


class LockPollBackoff:
    """Give the next sleep of a ``LOCK_NB`` retry loop, or ``None`` at the deadline.

    Sleeps start at 1 ms and double up to ``cap``, so a waiter on a lock held for
    about 1 ms retries within a few ms instead of a fixed poll interval. A sleep
    never runs past the deadline. The caller keeps its own clock and sleep
    (``time.sleep``, ``asyncio.sleep``, or an event wait) and its own error.
    """

    __slots__ = ("_cap", "_clock", "_delay", "deadline")

    def __init__(
        self,
        timeout: float,
        *,
        clock: Callable[[], float],
        cap: float = LOCK_POLL_CAP_SECONDS,
    ) -> None:
        self._clock = clock
        self._cap = cap
        self._delay = min(LOCK_POLL_FIRST_SECONDS, cap)
        self.deadline = clock() + timeout

    def next_delay(self) -> float | None:
        remaining = self.deadline - self._clock()
        if remaining <= 0:
            return None
        delay = min(self._delay, remaining)
        self._delay = min(self._delay * 2, self._cap)
        return delay
