"""TUI participation in a verified upgrade drain.

The drain closes TUI input admission, waits for a positive idle snapshot of the
one visible root, and then takes the ordinary `/restart` close. The CLI's
post-close seam parks the process instead of exec'ing the restart command.
A hidden discussion fork, a draft, queued input, or any running or held work is
not quiet, so the drain times out and reopens admission instead. So is a live
owner that writes outside the gate (retention episodes, idle compaction, the
memory worker): without a join it is unproven, not idle.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection
from pathlib import Path
from typing import Any

from ...session_incarnation import current_owner
from ...upgrade import hooks, host, lifecycle


class _TUIFence:
    def __init__(self, app: Any, home: Path, parked_leads: frozenset[str]) -> None:
        self._app = app
        self._home = home
        self._parked_leads = parked_leads

    def close_admission(self) -> None:
        hooks.close_admission()

    def reopen_admission(self) -> None:
        hooks.reopen_admission()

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
            or (retention is not None and not _joined(retention.task))
            or not _joined(loop.idle_compaction._task)
            or (memory is not None and not _joined(memory._worker_task))
        ):
            return None
        store = loop.store
        owner = current_owner(self._home, store.session_id)
        if owner is None:
            return None
        kind = "parked_recoverable" if store.session_id in self._parked_leads else "finished"
        root = lifecycle.Root(store.session_id, owner.source_incarnation_id)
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
