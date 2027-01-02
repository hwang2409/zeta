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


REASONS_SHOWN = 3
REASON_CHARS = 300
# A host blocked only by work that will not clear by itself (a root turn, an approval, an open
# fork) gives up after this long instead of holding its wakes for the whole drain window.
HARD_GRACE_SECONDS = 90.0


@dataclass(frozen=True, slots=True)
class Blocker:
    """One condition that keeps a host from proving quiet. The reason is short and names
    the condition, never tool arguments or user text. `hard`: it does not clear by itself
    soon, so waiting out the drain window for it only delays the fleet."""

    reason: str
    hard: bool = False


@dataclass(frozen=True, slots=True)
class Blocked:
    """What kept a host from proving quiet."""

    blockers: tuple[Blocker, ...]

    @classmethod
    def because(cls, reason: str) -> Blocked:
        return cls((Blocker(reason),))

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(blocker.reason for blocker in self.blockers)

    @property
    def hard(self) -> bool:
        return bool(self.blockers) and all(blocker.hard for blocker in self.blockers)

    def text(self) -> str | None:
        """One bounded line for the declined record; `;` is stripped, since reports split hosts on `"; "`."""
        reasons = [" ".join(reason.replace(";", " ").split()) for reason in self.reasons]
        reasons = [reason for reason in reasons if reason]
        if not reasons:
            return None
        shown = reasons[:REASONS_SHOWN]
        if len(reasons) > REASONS_SHOWN:
            shown.append(f"+{len(reasons) - REASONS_SHOWN} more")
        text = ", ".join(shown)
        return text if len(text) <= REASON_CHARS else text[:REASON_CHARS - 3] + "..."


class HostFence(Protocol):
    """Reversible admission and complete writer inventory on the owning loop.

    A quiet inventory must remain quiet while fenced. Return `Blocked`, naming
    each condition, for unknown owners or host-wide work that still has not
    joined, not an empty inventory.
    Closing admission must still permit settlements of already-admitted work;
    new user input or a serve request that arrives while fenced declines the
    drain and reopens admission; a root wake waits for the reopen instead.
    """

    def close_admission(self) -> None: ...

    def reopen_admission(self) -> None: ...

    def declined(self) -> str | None:
        """Why new work declined this drain since `close_admission`, or None."""

    async def refresh(self) -> None:
        """Read the file-backed facts `inventory` needs (root owners) off the loop."""

    def inventory(self) -> tuple[lifecycle.RootDrain, ...] | Blocked:
        """On the loop, no I/O. An empty tuple is a positive snapshot of a host with no roots."""


def incarnations(home: Path, session_ids: tuple[str, ...]) -> dict[str, str | None]:
    """For `HostFence.refresh`: each root's current owner incarnation (file reads)."""
    from ..session_incarnation import current_owner

    return {
        session_id: None if (owner := current_owner(home, session_id)) is None else owner.source_incarnation_id
        for session_id in session_ids
    }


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
) -> FinishedHost | Blocked:
    """Under coordinator launch admission, close the fence and try natural finish.

    A negative result reopens admission without cancelling any work and names
    what blocked the finish: the last blocking inventory at the deadline, or
    earlier once only hard blockers have been left for `HARD_GRACE_SECONDS`.
    Success keeps admission closed and returns the lease pin for the normal
    close/exec path. The caller must not cancel this operation to implement an
    ordinary deadline.
    """
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        return Blocked.because("drain window already closed")
    if lifecycle._actual_build() != attempt.old_build or lifecycle.identify_home(home) != attempt.home:
        return Blocked.because("host build or home differs from the upgrade")
    from ..storage_format import StorageFormatError, open_writer

    try:
        # Retain the host's already held lease; on the loop this never takes a new one.
        pin = open_writer(home, expected_identity=attempt.home[1:])
    except StorageFormatError:
        return Blocked.because("no writer lease held")  # this is not a live writer host
    published = False
    blocked = Blocked(())
    hard_since: float | None = None
    fence.close_admission()
    try:
        handoff = lifecycle.Handoff(attempt.attempt_id, surface, *lifecycle.process_identity(), uuid4().hex)
        while (remaining := deadline - time.monotonic()) > 0 and fence.declined() is None:
            await fence.refresh()
            roots = fence.inventory()
            if isinstance(roots, Blocked):
                blocked = roots
                now = time.monotonic()
                hard_since = (hard_since or now) if roots.hard else None
                if hard_since is not None and now - hard_since >= HARD_GRACE_SECONDS:
                    return roots  # not new work: only work that will not end soon is left
            elif loud := tuple(Blocker(f"root {root.root.session_id[:8]} not quiet")
                               for root in roots if not root.is_quiet()):
                blocked = Blocked(loud)
            else:
                proof = await lifecycle.prove_finish(home=home, attempt=attempt, handoff=handoff,
                                                    roots=roots, deadline=deadline, recoverable=recoverable)
                if proof is None:  # a declined/failed adapter is not a timed retry
                    return Blocked.because("finish proof refused")
                if (declined := fence.declined()) is not None:
                    return Blocked.because(declined)
                if fence.inventory() != roots:
                    return Blocked.because("work started during the finish proof")
                if time.monotonic() >= deadline:
                    return Blocked.because("drain window closed during the finish proof")
                try:
                    await asyncio.to_thread(lifecycle.publish_finish, home=home, proof=proof)
                except lifecycle.StaleProof:
                    return Blocked.because("finish proof went stale")
                if (declined := fence.declined()) is not None:
                    return Blocked.because(declined)  # new work won during the write: the record is inert, as below
                # Any other failure or a cancel also reopens: a finish record that may
                # exist is inert, since only this host's waiter can add the parked
                # acknowledgment the coordinator needs, and this host never parks.
                published = True
                return FinishedHost(proof, home, pin)
            await asyncio.sleep(min(remaining, 0.05))
        if (declined := fence.declined()) is not None:
            return Blocked.because(declined)
    finally:
        if not published:
            try:
                fence.reopen_admission()
            finally:
                pin.close()
    return blocked
