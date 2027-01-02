"""TUI participation in a verified upgrade drain.

The drain closes TUI input admission, waits for a positive idle snapshot of the
one visible root, and then takes the ordinary `/restart` close. The CLI's
post-close seam parks the process instead of exec'ing the restart command.
A hidden discussion fork, a draft, queued input, or any running or held work is
not quiet, so the drain times out, reopens admission, and names each condition.
So is an owner that writes outside the gate while it has work (a retention
episode, an armed idle compaction, a queued memory extraction); one waiting with
nothing queued is idle. New input during the drain declines it at once; a wake
waits for the reopen instead.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal

from ...runtime.loop.upgrade_drain import drain_blockers
from ...upgrade import drain, hooks, host, lifecycle, watch


class _TUIFence:
    def __init__(self, app: Any, home: Path, parked_leads: frozenset[str]) -> None:
        self._app = app
        self._home = home
        self._parked_leads = parked_leads
        self._incarnations: dict[str, str | None] = {}

    async def refresh(self) -> None:
        self._incarnations = await asyncio.to_thread(
            drain.incarnations, self._home, (self._app.loop.store.session_id,))

    def session_ids(self) -> tuple[str, ...]:
        return (self._app.loop.store.session_id,)

    def close_admission(self) -> None:
        hooks.close_admission()

    def reopen_admission(self) -> None:
        hooks.reopen_admission()

    def declined(self) -> str | None:
        return hooks.drain_declined()

    def inventory(self) -> tuple[lifecycle.RootDrain, ...] | drain.Blocked:
        app = self._app
        controller = app._fork_controller
        if controller is None:
            return drain.Blocked.because("no session controller")
        loop = app.loop
        session_id = loop.store.session_id
        retention = getattr(app, "_retention_owner", None)  # attached by the CLI lifecycle
        blockers = [drain.Blocker(reason, hard) for busy, reason, hard in (
            (hooks.admission_held(), "work held at admission", False),
            (controller.visible is not app, "discussion fork open", True),
            (app._startup_replay_active, "startup replay", False),
            (app._startup_submissions, "startup input queued", False),
            (app.ephemeral_root is not None, "ephemeral session open", True),
            (not controller.visible.composer_empty, "composer draft", True),
            (app._pending_attachments, "pending attachment", True),
            (not app._submissions.quiet, "input or wake queued", False),
            (retention is not None and not retention.idle, "retention episode running", False),
        ) if busy]
        blockers += drain_blockers(
            loop, turn_running=app.active,
            approvals=(approval.request.tool_call.name for approval in controller.pending_approvals))
        if blockers:
            return drain.Blocked(tuple(blockers))
        incarnation = self._incarnations.get(session_id)
        if incarnation is None:
            return drain.Blocked.because(f"root {session_id[:8]} owner unknown")
        kind = "parked_recoverable" if session_id in self._parked_leads else "finished"
        # committed and children_terminal are the positive idle checks above
        return (lifecycle.RootDrain(lifecycle.Root(session_id, incarnation), hooks.admission_closed(), True, True, (),
                                    kind),)


async def drain_tui(
    app: Any, *, home: Path, attempt: lifecycle.Attempt, drain_deadline: float, park_deadline: float,
    recoverable: lifecycle.RecoverableStateCheck | None = None, parked_leads: Collection[str] = (),
) -> Literal[True] | drain.Blocked:
    """Run on the TUI loop. True means the ordinary close is under way and the host will park."""
    controller = app._fork_controller
    if controller is None:
        return drain.Blocked(("no session controller",))
    return await host.drain_host(
        home=home, surface="tui", attempt=attempt, fence=_TUIFence(app, home, frozenset(parked_leads)),
        close=controller.request_restart, drain_deadline=drain_deadline, park_deadline=park_deadline,
        recoverable=recoverable,
    )


def start_watch(app: Any, home: Path) -> asyncio.Task[None] | None:
    """After startup on the main runtime: take part in upgrades of `home` until close."""
    controller = app._fork_controller
    if controller is None or controller.main is not app or app.ephemeral_root is not None:
        return None
    home = home.resolve()
    notice = app._handle_background_notice

    async def take(request: watch.Request) -> Literal[True] | drain.Blocked:
        target = request.attempt.target_build.sha[:12]
        notice(f"upgrade to {target} requested: this session reopens there once its work finishes; "
               "background updates wait until then")
        drained = await drain_tui(app, home=home, attempt=request.attempt, drain_deadline=request.drain_deadline,
                                  park_deadline=request.park_deadline)
        if isinstance(drained, drain.Blocked):
            notice(f"upgrade skipped: {drained.text() or 'this session could not drain'}; "
                   "this session keeps running on this build")
        return drained

    return asyncio.create_task(
        watch.watch(home=home, surface="tui", fence=_TUIFence(app, home, frozenset()), drain_host=take))
