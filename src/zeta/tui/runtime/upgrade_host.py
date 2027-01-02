"""TUI participation in a verified upgrade drain.

The drain closes TUI input admission, waits for a positive idle snapshot of the
one visible root, and then takes the ordinary `/restart` close. The CLI's
post-close seam parks the process instead of exec'ing the restart command.
A hidden discussion fork, a draft, queued input, or any running or held work is
not quiet, so the drain times out and reopens admission instead. So is an
owner that writes outside the gate while it has work (a retention episode, an
armed idle compaction, a queued memory extraction); one waiting with nothing
queued is idle. New input or a new turn during the drain declines it at once.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from pathlib import Path
from typing import Any

from ...upgrade import drain, hooks, host, lifecycle, release, watch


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

    def inventory(self) -> tuple[lifecycle.RootDrain, ...] | None:
        app = self._app
        controller = app._fork_controller
        loop = app.loop
        retention = getattr(app, "_retention_owner", None)  # attached by the CLI lifecycle
        memory = loop.memory_reconciler
        if (
            hooks.admission_held()
            or controller is None
            or controller.visible is not app  # a discussion fork is open above the root
            or controller.restart_has_running_work
            or controller.pending_approvals
            or not controller.visible.composer_empty
            or app._pending_attachments
            or app._startup_replay_active
            or app._startup_submissions
            or app.ephemeral_root is not None
            or not app._submissions.quiet
            or loop.notification_turn_state != "idle"
            or loop.tool_registry.background_tasks.exit_delivery_pending
            or (retention is not None and not retention.idle)
            or not _joined(loop.idle_compaction._task)
            or (memory is not None and not memory.idle)
        ):
            return None
        session_id = loop.store.session_id
        incarnation = self._incarnations.get(session_id)
        if incarnation is None:
            return None
        kind = "parked_recoverable" if session_id in self._parked_leads else "finished"
        root = lifecycle.Root(session_id, incarnation)
        # committed and children_terminal are the positive idle checks above
        return (lifecycle.RootDrain(root, hooks.admission_closed(), True, True, (), kind),)


def _joined(task: asyncio.Task[object] | None) -> bool:
    # A waiting owner can start a write at any moment; only an absent or ended one is idle.
    return task is None or task.done()


async def drain_tui(
    app: Any, *, home: Path, attempt: lifecycle.Attempt, drain_deadline: float, park_deadline: float,
    recoverable: lifecycle.RecoverableStateCheck | None = None, parked_leads: Collection[str] = (),
) -> bool:
    """Run on the TUI loop. True means the ordinary close is under way and the host will park."""
    controller = app._fork_controller
    if controller is None:
        return False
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

    async def drain(request: watch.Request) -> bool:
        target = request.attempt.target_build.sha[:12]
        notice(f"upgrade to {target} requested: this session reopens there once its work finishes")
        drained = await drain_tui(app, home=home, attempt=request.attempt, drain_deadline=request.drain_deadline,
                                  park_deadline=request.park_deadline)
        if not drained:
            reason = hooks.drain_declined()
            notice("upgrade skipped: this session still had work, input, or an open fork" if reason is None
                   else f"upgrade declined: {reason}; this session keeps running on this build")
        return drained

    fence = _TUIFence(app, home, frozenset())
    return asyncio.create_task(watch.watch(
        home=home, surface="tui", fence=fence, drain_host=drain,
        release=lambda ask: release_tui(app, fence, ask)))


def release_tui(app: Any, fence: _TUIFence, ask: release.Ask) -> release.Answer:
    """A take-over request for the one root, on the TUI loop.

    Only the drain's positive idle snapshot (no turn, approval, child, task,
    draft, or open fork) lets go: the TUI then takes its ordinary exit and
    prints where the session went. A busy TUI is never interrupted.
    """
    if app.moved_to is not None:
        return release.Answer("released")  # the exit is under way; the root leaves presence at the close
    if hooks.admission_closed() or fence.inventory() is None:
        work = _work(app)
        return release.Answer("waiting", work) if ask.when == "idle" else release.Answer("declined", work, "busy")
    app.moved_to = "the browser" if ask.by == "serve" else "another terminal"
    app.request_exit()
    return release.Answer("released")


def _work(app: Any) -> dict[str, object]:
    loop = app.loop
    controller = app._fork_controller
    owner = loop._background_owner
    return {
        "turn": bool(app.active or loop.notification_turn_state != "idle"),
        "approvals": 0 if controller is None else len(controller.pending_approvals),
        "children": 0 if owner is None else len(owner.active_instance_ids),
        "tasks": loop.tool_registry.background_tasks.running_count,
    }
