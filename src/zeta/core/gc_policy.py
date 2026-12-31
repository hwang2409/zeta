"""Garbage-collector policy for the long-lived interactive TUI process."""

from __future__ import annotations

import atexit
import gc
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# A full rescan reclaims cycles that died while frozen; doing it only after the
# heap grows by half bounds that garbage without paying a whole-heap pause on
# every full collection.
RESCAN_GROWTH = 1.5
# Allocated blocks count only small objects: a dead cycle that holds a large
# bytes or str payload adds almost none. Rescanning on every Nth growth check
# anyway bounds that garbage too, at a fraction of the old rescan rate.
RESCAN_EVERY_CHECKS = 4

_exit_freeze_registered = False


def freeze_heap_at_exit() -> None:
    """Keep interpreter finalization from scanning the whole heap for cycles.

    Py_Finalize runs cyclic collections over every survivor; on a long session
    that is most of the exit time. Freezing at atexit time leaves module
    teardown, refcount deallocation, atexit handlers, weakref.finalize hooks and
    the std stream flush unchanged. Only cycles still alive at exit are not
    collected, so nothing at exit may rely on a cycle's finalizer: close and
    flush explicitly. Registered once per process; a later atexit handler still
    runs after the freeze, and its own new garbage is still collected.
    """

    global _exit_freeze_registered
    if not _exit_freeze_registered:
        atexit.register(gc.freeze)
        _exit_freeze_registered = True


class _FreezeAfterFullCollection:
    """Freeze the survivors of each full collection so the next one scans only new objects."""

    def __init__(self) -> None:
        self.baseline = 0  # allocated blocks after the last whole-heap scan
        self.budget = 0  # survivors to freeze before the next growth check
        self.survivors = 0
        self.checks = 0  # growth checks since the last whole-heap scan

    def __call__(self, phase: str, info: dict[str, Any]) -> None:
        if phase != "stop" or info["generation"] != 2:
            return
        if self.baseline and self.survivors > self.budget:
            # Most frozen survivors are freed again soon, so their count is not
            # growth. Allocated blocks are: they include cycles that died while
            # frozen. The check walks pool headers, so it runs only per budget.
            self.survivors = 0
            self.checks += 1
            if (
                self.checks >= RESCAN_EVERY_CHECKS
                or sys.getallocatedblocks() > self.baseline * RESCAN_GROWTH
            ):
                # The next full collection scans the whole heap and freezes again.
                gc.unfreeze()
                self.baseline = 0
                return
        # After a full collection every survivor is in generation 2. Count only
        # them: gc.get_freeze_count() walks the whole frozen heap on each call.
        survivors = len(gc.get_objects(generation=2))
        gc.freeze()
        if self.baseline:
            self.survivors += survivors
        else:
            self.baseline = sys.getallocatedblocks()
            self.checks = 0
            self.budget = int(survivors * (RESCAN_GROWTH - 1))


@contextmanager
def tui_heap_policy() -> Iterator[None]:
    """Keep full collections proportional to recent growth, not to the session heap.

    Long sessions retain millions of objects (child loops, transcripts), so a
    default full collection blocks the TUI for seconds. Freezing what survived
    a full collection keeps later ones short. Cycles that die while frozen wait
    for a whole-heap rescan, which runs when allocated blocks grow by half or
    at the latest on every RESCAN_EVERY_CHECKS-th survivor-budget check. So the
    objects frozen between rescans stay under about twice the survivors of the
    last whole-heap scan, whatever payload they hold.
    """

    policy = _FreezeAfterFullCollection()
    gc.callbacks.append(policy)
    try:
        yield
    finally:
        gc.callbacks.remove(policy)
        gc.unfreeze()
