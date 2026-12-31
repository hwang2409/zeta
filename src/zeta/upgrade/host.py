"""One process's upgrade participation: drain, ordinary close, park, and reopen.

The host layer supplies its fence, its ordinary close, and (for serve) how to
resume one root. This module owns the order: a positive finish proof first,
then the ordinary close, then the waiter exec, and on relaunch the exact roots
before any admission. It never cancels work, signals a process, or guesses a root.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from . import _waiter, drain, hooks, lifecycle, reopen

_finished: tuple[drain.FinishedHost, float] | None = None


async def drain_host(
    *, home: Path, surface: lifecycle.Surface, attempt: lifecycle.Attempt, fence: drain.HostFence,
    close: Callable[[], None], drain_deadline: float, park_deadline: float,
    recoverable: lifecycle.RecoverableStateCheck | None = None,
) -> bool:
    """Prove natural finish, then request this host's ordinary close.

    A negative result leaves the host running with admission reopened. A
    positive one keeps admission closed and arms `park_finished` for the
    post-close seam; the close itself must not cancel work, since none is left.
    A close request that fails reopens admission: a finish proof without a
    parked acknowledgment never authorizes the upgrade.
    """
    global _finished
    if _finished is not None:
        raise RuntimeError("upgrade host already finished")
    finished = await drain.finish_host(home=home, surface=surface, attempt=attempt, fence=fence,
                                       deadline=drain_deadline, recoverable=recoverable)
    if finished is None:
        return False
    # No await since the proof: from here new work waits for the relaunch instead of declining.
    hooks.finish_drain()
    try:
        close()
    except BaseException:
        finished.abandon(fence)
        raise
    _finished = (finished, park_deadline)
    return True


def park_finished(*, command: tuple[str, ...]) -> None:
    """At the ordinary post-close seam: exec the waiter if this host finished.

    Returns only for an ordinary close. `command` is this host's own relaunch
    command; the waiter runs it unchanged on either attempt outcome.
    """
    if _finished is None:
        return
    finished, deadline = _finished
    try:
        finished.park_after_close(command=command, deadline=deadline)
    except lifecycle.RecoveryRequired:
        print("zeta: upgrade recovery required; host not relaunched", file=sys.stderr)
        raise SystemExit(1) from None


def enter_handoff() -> None:
    """Trusted console entry with an inherited handoff: pin the launch and arm reopen."""
    handoff = _waiter.take_handoff()
    if handoff is None:
        return
    if not lifecycle._capture_launch(inherited_handoff=handoff):
        raise SystemExit("zeta: upgrade recovery required; launch does not match the parked host")
    _arm_startup()


def _arm_startup() -> None:
    # Input stays refused and new turns held until every proven root is restored.
    hooks._close_for_reopen()
    hooks._startup = _Startup()


class _Startup:
    def __init__(self) -> None:
        self._tui: tuple[Path, lifecycle.ReopenClaim] | None = None

    @contextmanager
    def tui_opening(self, home: Path, session_id: str) -> Iterator[None]:
        # The relaunch opens its one root through the ordinary --resume path.
        claims = lifecycle.pending_reopens(home=home, surface="tui")
        if self._tui is not None or len(claims) != 1 or claims[0].root.session_id != session_id:
            raise lifecycle.RecoveryRequired(f"upgrade recovery required for session {session_id}")
        with reopen.opening_root(home=home, claim=claims[0]):
            yield
        self._tui = (home, claims[0])

    async def reopen_tui(self) -> None:
        if self._tui is None:
            raise lifecycle.RecoveryRequired("upgrade recovery required; the TUI did not open its proven root")
        home, verified = self._tui

        async def activate(claim: lifecycle.ReopenClaim) -> None:
            if claim != verified:
                raise lifecycle.RecoveryRequired(f"upgrade recovery required for session {claim.root.session_id}")

        await reopen.reopen_roots(home=home, surface="tui", activate=activate)
        _restored()

    async def reopen_serve(self, home: Path, reopen_root: hooks.ReopenRoot) -> None:
        async def activate(claim: lifecycle.ReopenClaim) -> None:
            await reopen_root(claim.root.session_id)

        await reopen.reopen_roots(home=home, surface="serve", activate=activate)
        _restored()


def _restored() -> None:
    # Disarm first: a later open in this process (a discussion fork resumes its
    # own id through the same TUI path) is ordinary startup, not a claimed root.
    hooks._startup = None
    hooks.reopen_admission()
