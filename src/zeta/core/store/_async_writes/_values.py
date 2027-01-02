"""Value types the async durable writer passes between its owner and the worker."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ...checkpoints.mutation import CommittedDelta


@dataclass(frozen=True, slots=True)
class _ResidentMutationBaseline:
    generation: int
    cursor: tuple[tuple[int, int, int] | None, int, int | None, bytes | None, bytes]
    patch: Mapping[str, object]
    child_markers: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _SubmittedMutationOutcome:
    prelude: CommittedDelta[Any] | None
    delta: CommittedDelta[Any] | None
    error: BaseException | None
    receipts: Any
    # The durable writer's child-marker changes; the owner merges them per key.
    child_markers: Mapping[str, Any] | None = None


class _AsyncWriteLock(asyncio.Lock):
    def __init__(self, owner: Any) -> None:
        super().__init__()
        # Weak: the store owns this lock, and a strong back-reference made
        # every store a cycle that only a full collection frees.
        self._owner = weakref.ref(owner)

    async def acquire(self) -> bool:
        if self.locked() and (owner := self._owner()) is not None:
            owner._async_write_queued()
        return await super().acquire()
