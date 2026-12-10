"""Garbage-collector policy for the long-lived interactive TUI process."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# A full rescan reclaims cycles that died while frozen; doing it only after the
# frozen set grows by half bounds that garbage without paying a whole-heap
# pause on every full collection.
RESCAN_GROWTH = 1.5


class _FreezeAfterFullCollection:
    """Freeze the survivors of each full collection so the next one scans only new objects."""

    def __init__(self) -> None:
        self.baseline = 0
        self.frozen = 0

    def __call__(self, phase: str, info: dict[str, Any]) -> None:
        if phase != "stop" or info["generation"] != 2:
            return
        if self.baseline and self.frozen > self.baseline * RESCAN_GROWTH:
            # The running sum also counts frozen survivors that were freed
            # since; take the real count before paying for a whole-heap scan.
            self.frozen = gc.get_freeze_count()
            if self.frozen > self.baseline * RESCAN_GROWTH:
                # The next full collection scans the whole heap and freezes again.
                gc.unfreeze()
                self.baseline = self.frozen = 0
                return
        # After a full collection every survivor is in generation 2. Count only
        # them: gc.get_freeze_count() walks the whole frozen heap on each call.
        self.frozen += len(gc.get_objects(generation=2))
        gc.freeze()
        if not self.baseline:
            self.baseline = self.frozen


@contextmanager
def tui_heap_policy() -> Iterator[None]:
    """Keep full collections proportional to recent growth, not to the session heap.

    Long sessions retain millions of objects (child loops, transcripts), so a
    default full collection blocks the TUI for seconds. Freezing what survived
    a full collection keeps later ones short; the bounded rescan keeps cycles
    that die while frozen from growing memory without limit.
    """

    policy = _FreezeAfterFullCollection()
    gc.callbacks.append(policy)
    try:
        yield
    finally:
        gc.callbacks.remove(policy)
        gc.unfreeze()
