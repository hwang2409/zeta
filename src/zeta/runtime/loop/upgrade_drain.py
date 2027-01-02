"""What keeps one root runtime from an upgrade drain: the classifier both host fences share.

Each blocker names its condition in a short reason, never tool arguments or user
text; a child description is model text, so it is bounded and stripped. A hard
blocker does not end by itself soon (a root turn, an approval pending an answer);
the rest are short-lived or end on their own.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any

from ...upgrade.drain import Blocker

DESCRIPTION_CHARS = 40


def drain_blockers(loop: Any, *, turn_running: bool, approvals: Iterable[str | None]) -> tuple[Blocker, ...]:
    """On the loop, no I/O. `turn_running` and `approvals` (tool names, or None when the
    surface does not know it) are the surface's view of the root's own turn."""
    root = f"root {loop.store.session_id[:8]}"
    background = loop.tool_registry.background_tasks
    memory = loop.memory_reconciler
    blockers = [Blocker(f"{root} turn running", hard=True)] if turn_running else []
    blockers += [Blocker(f"{root} approval pending" + ("" if name is None else f": {_bounded(name)}"), hard=True)
                 for name in approvals]
    if (state := loop.notification_turn_state) != "idle":
        blockers.append(Blocker(f"{root} notification turn {state}"))
    children = dict(loop._background_owner.running_children)
    children.update((instance_id, None) for instance_id in loop._background_child_cancellers
                    if instance_id not in children)
    blockers += [Blocker(f"child {instance_id[:8]}{_described(description)} running")
                 for instance_id, description in children.items()]
    if tasks := background.running_count:
        blockers.append(Blocker(f"background task running ({tasks})"))
    if background.exit_delivery_pending:
        blockers.append(Blocker("task exit being delivered"))
    if not _joined(loop.idle_compaction._task):
        blockers.append(Blocker("idle compaction running"))
    if memory is not None and not memory.idle:
        blockers.append(Blocker("memory extraction queued"))
    return tuple(blockers)


def _described(description: str | None) -> str:
    return "" if not description or not (text := _bounded(description)) else f' "{text}"'


def _bounded(text: str) -> str:
    # `;` splits hosts in a report; quotes would end the quoted description.
    words = " ".join(text.replace(";", " ").replace('"', "'").split())
    return words if len(words) <= DESCRIPTION_CHARS else words[:DESCRIPTION_CHARS - 3] + "..."


def _joined(task: asyncio.Task[object] | None) -> bool:
    # A waiting owner can start a write at any moment; only an absent or ended one is idle.
    return task is None or task.done()
