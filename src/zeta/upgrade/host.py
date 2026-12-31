"""One process's upgrade participation: drain, ordinary close, park, and reopen.

The host layer supplies its fence, its ordinary close, and (for serve) how to
resume one root. This module owns the order: a positive finish proof first,
then the ordinary close, then the waiter exec, and on relaunch the exact roots
before any admission. It never cancels work, signals a process, or guesses a root.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from . import _waiter, drain, hooks, lifecycle, reopen


class ServeReopen(Protocol):
    home: Path

    async def reopen_upgrade_root(self, session_id: str) -> None: ...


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
    """
    global _finished
    if _finished is not None:
        raise RuntimeError("upgrade host already finished")
    finished = await drain.finish_host(home=home, surface=surface, attempt=attempt, fence=fence,
                                       deadline=drain_deadline, recoverable=recoverable)
    if finished is None:
        return False
    _finished = (finished, park_deadline)
    close()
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
    hooks._startup_reopen = _reopen


async def _reopen(surface: str, host: object) -> None:
    match surface:
        case "tui":
            await _reopen_tui(host)
        case "serve":
            await _reopen_serve(host)
        case _:
            raise lifecycle.RecoveryRequired("upgrade handoff names an unknown surface")


async def _reopen_tui(app) -> None:
    # The relaunch already opened its root through the ordinary --resume path.
    store = app.loop.store
    home, session_id = Path(store.root_dir).parent, store.session_id

    async def activate(claim: lifecycle.ReopenClaim) -> None:
        if claim.root.session_id != session_id:
            raise lifecycle.RecoveryRequired(f"upgrade recovery required for session {claim.root.session_id}")
        reopen.verify_opened_root(home=home, session_id=session_id)

    await reopen.reopen_roots(home=home, surface="tui", activate=activate)


async def _reopen_serve(server: ServeReopen) -> None:
    async def activate(claim: lifecycle.ReopenClaim) -> None:
        await server.reopen_upgrade_root(claim.root.session_id)

    await reopen.reopen_roots(home=server.home, surface="serve", activate=activate)
