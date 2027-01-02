"""One process's upgrade participation: drain, ordinary close, park, and reopen.

The host layer supplies its fence, its ordinary close, and (for serve) how to
resume one root. This module owns the order: a positive finish proof first,
then the ordinary close, then the waiter exec, and on relaunch the exact roots
before any admission. It never cancels work, signals a process, or guesses a root.
A relaunch that cannot reopen through its handoff never ends the host: it records
why and continues as an ordinary launch of the same command.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Literal

from . import _fallback, _launch, _waiter, drain, hooks, lifecycle, reopen

_finished: tuple[drain.FinishedHost, float] | None = None


async def drain_host(
    *, home: Path, surface: lifecycle.Surface, attempt: lifecycle.Attempt, fence: drain.HostFence,
    close: Callable[[], None], drain_deadline: float, park_deadline: float,
    recoverable: lifecycle.RecoverableStateCheck | None = None,
) -> Literal[True] | drain.Blocked:
    """Prove natural finish, then request this host's ordinary close.

    A negative result names what blocked it and leaves the host running with
    admission reopened (held wakes then run). A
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
    if isinstance(finished, drain.Blocked):
        return finished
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
    command; the waiter runs it unchanged on either attempt outcome. If the waiter
    cannot start, the host runs `command` as an ordinary launch instead of ending.
    """
    if _finished is None:
        return
    finished, deadline = _finished
    try:
        finished.park_after_close(command=command, deadline=deadline)
    except (lifecycle.RecoveryRequired, *lifecycle._INVALID) as exc:
        _fallback.record(finished.home, finished.proof.handoff.key, "park", exc)
        if command and (program := _waiter._program(command[0])) is not None:
            with suppress(OSError):
                _fallback.exec_ordinary((program, *command[1:]))
        print("zeta: upgrade recovery required; host not relaunched", file=sys.stderr)
        raise SystemExit(1) from None


def enter_handoff() -> None:
    """Trusted console entry with an inherited handoff: pin the launch and arm reopen.

    A handoff this launch cannot use is dropped: the process starts as an ordinary launch.
    """
    try:
        handoff = _waiter.take_handoff()
    except lifecycle.RecoveryRequired as exc:
        _fall_back(_launch._home(), None, "handoff", exc, early=True)
        return
    if handoff is None:
        return
    if not lifecycle._inherit_handoff(handoff):
        _fall_back(_launch._home(), handoff, "launch",
                   lifecycle.RecoveryRequired("launch does not match the parked host"), early=True)
        return
    _arm_startup()


def _fall_back(home: Path | None, handoff: lifecycle.Handoff | None, stage: str, error: BaseException, *,
               early: bool = False) -> None:
    """Record why the handoff failed, drop it, and continue as an ordinary launch.

    An ordinary launch keeps its fences: before the host starts (`early`), an image
    that waited on the install lock re-execs once; a home that needs recovery stops.
    """
    home = home or _launch._home()
    _fallback.record(home, None if handoff is None else handoff.key, stage, error)
    lifecycle.drop_handoff()
    _restored()
    if early and _launch._waited:
        _launch.reexec()
    _launch._refuse_recovery(home)


def _arm_startup() -> None:
    # Input stays refused and new turns held until every proven root is restored.
    hooks._close_for_reopen()
    hooks._startup = _Startup()


class _Startup:
    def __init__(self) -> None:
        self._tui: tuple[Path, lifecycle.ReopenClaim] | None = None

    @contextmanager
    def tui_opening(self, home: Path, session_id: str) -> Iterator[None]:
        # The relaunch opens its one root through the ordinary --resume path; on a
        # failure that path opens it as an ordinary launch would.
        with ExitStack() as opening:
            try:
                claims = lifecycle.pending_reopens(home=home, surface="tui")
                if self._tui is not None or len(claims) != 1 or claims[0].root.session_id != session_id:
                    raise lifecycle.RecoveryRequired(f"upgrade recovery required for session {session_id}")
                handoff = claims[0].handoff
                opening.enter_context(reopen.opening_root(
                    home=home, claim=claims[0],
                    fall_back=lambda error: _fall_back(home, handoff, "tui_verify", error)))
            except lifecycle.RecoveryRequired as exc:
                _fall_back(home, lifecycle.current_handoff(), "tui_open", exc)
                yield
                return
            yield
        self._tui = (home, claims[0])

    async def reopen_tui(self) -> None:
        handoff = lifecycle.current_handoff()
        try:
            if self._tui is None:
                raise lifecycle.RecoveryRequired("upgrade recovery required; the TUI did not open its proven root")
            home, verified = self._tui

            async def activate(claim: lifecycle.ReopenClaim) -> None:
                if claim != verified:
                    raise lifecycle.RecoveryRequired(f"upgrade recovery required for session {claim.root.session_id}")

            await reopen.reopen_roots(home=home, surface="tui", activate=activate)
        except lifecycle.RecoveryRequired as exc:
            _fall_back(None if self._tui is None else self._tui[0], handoff, "tui_reopen", exc)
            return
        _restored()

    async def reopen_serve(self, home: Path, reopen_root: hooks.ReopenRoot) -> None:
        async def activate(claim: lifecycle.ReopenClaim) -> None:
            await reopen_root(claim.root.session_id)

        handoff = lifecycle.current_handoff()
        try:
            await reopen.reopen_roots(home=home, surface="serve", activate=activate)
        except lifecycle.RecoveryRequired as exc:
            _fall_back(home, handoff, "serve_reopen", exc)
            return
        _restored()


def _restored() -> None:
    # Disarm first: a later open in this process (a discussion fork resumes its
    # own id through the same TUI path) is ordinary startup, not a claimed root.
    hooks._startup = None
    hooks.reopen_admission()
