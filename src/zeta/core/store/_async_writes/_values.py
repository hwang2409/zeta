"""Value types the async durable writer passes between its owner and the worker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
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
    def __init__(self, queued: Callable[[], None]) -> None:
        super().__init__()
        self._queued = queued

    async def acquire(self) -> bool:
        if self.locked():
            self._queued()
        return await super().acquire()
