"""Finish-only host transaction. No controller, request reader, or command entry here."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, Protocol
from uuid import uuid4

from . import _waiter, lifecycle

if TYPE_CHECKING:
    from ..storage_format import WriterLease


class HostFence(Protocol):
    """Reversible admission and complete writer inventory on the owning loop.

    A quiet inventory must remain quiet while fenced. Return None for unknown
    owners or host-wide work that still has not joined, not an empty inventory.
    Closing admission must still permit settlements of already-admitted work.
    """

    def close_admission(self) -> None: ...

    def reopen_admission(self) -> None: ...

    def inventory(self) -> tuple[lifecycle.RootDrain, ...] | None: ...


@dataclass(slots=True)
class FinishedHost:
    proof: lifecycle.FinishProof
    home: Path
    _pin: WriterLease

    def abandon(self, fence: HostFence) -> None:
        """The ordinary close could not start: keep running, unparked and admitting."""
        try:
            fence.reopen_admission()
        finally:
            self._pin.close()

    def park_after_close(self, *, command: tuple[str, ...], deadline: float) -> NoReturn:
        """Called only after the ordinary host lifecycle and every close returned cleanly."""
        self._pin.close()
        _waiter.exec_waiter(home=self.home, handoff=self.proof.handoff, command=command, deadline=deadline)


async def finish_host(
    *, home: Path, surface: lifecycle.Surface, attempt: lifecycle.Attempt,
    fence: HostFence, deadline: float, recoverable: lifecycle.RecoverableStateCheck | None = None,
) -> FinishedHost | None:
    """Under coordinator launch admission, close the fence and try natural finish.

    A negative result reopens admission without cancelling any work. Success
    keeps it closed and returns the lease pin for the normal close/exec path.
    The caller must not cancel this operation to implement an ordinary deadline.
    """
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        return None
    if lifecycle._actual_build() != attempt.old_build or lifecycle.identify_home(home) != attempt.home:
        return None
    from ..storage_format import StorageFormatError, open_writer

    try:
        # Retain the host's already held lease; on the loop this never takes a new one.
        pin = open_writer(home, expected_identity=attempt.home[1:])
    except StorageFormatError:
        return None  # no held lease: this is not a live writer host
    # Set only while a receipt write may have started; that generation never reopens.
    keep_closed = False
    fence.close_admission()
    try:
        handoff = lifecycle.Handoff(attempt.attempt_id, surface, *lifecycle.process_identity(), uuid4().hex)
        while (remaining := deadline - time.monotonic()) > 0:
            roots = fence.inventory()
            if roots and all(root.is_quiet() for root in roots):
                proof = await lifecycle.prove_finish(home=home, attempt=attempt, handoff=handoff,
                                                    roots=roots, deadline=deadline, recoverable=recoverable)
                if proof is None:  # a declined/failed adapter is not a timed retry
                    return None
                if fence.inventory() != roots:
                    return None
                if time.monotonic() >= deadline:
                    return None
                keep_closed = True
                try:
                    await asyncio.to_thread(lifecycle.publish_finish, home=home, proof=proof)
                except lifecycle.StaleProof:
                    keep_closed = False  # refused before any write
                    return None
                return FinishedHost(proof, home, pin)
            await asyncio.sleep(min(remaining, 0.05))
    finally:
        if not keep_closed:
            try:
                fence.reopen_admission()
            finally:
                pin.close()
    return None
