"""The one transcript line a root gets after a restart re-attaches its tree."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ...protocol.types import StreamEvent, StreamEventType, harness_notice
from ..offload import await_joined_offload

if TYPE_CHECKING:
    from ...core.session_execution import SessionExecutionLease
    from ...storage_format import WriterLease
    from ...watch.effects import WatchEffects
    from ...watch.references import WatchOwner
    from .agent import AgentLoop

_LOG = logging.getLogger(__name__)
RESUME_EVENT = "session_resumed"


def _blocked(effects: WatchEffects | None, owner: WatchOwner, spec: dict) -> bool:
    """A GitHub watch that this host has no watch authority for."""
    from ...watch.authority import WatchAccessRefused
    from ...watch.effects import external_selector

    if spec.get("selector") not in {"gh_run", "pr_checks"}:
        return False
    if effects is None:
        return True
    try:
        return effects.resolve(owner, external_selector(spec)) is None
    except (WatchAccessRefused, OSError, ValueError):
        return True


def _resume_line(
    lease: WriterLease, execution: SessionExecutionLease, session_id: str, children: int,
    effects: WatchEffects | None,
) -> str | None:
    """The line to append, or None; the execution lease's claim is the one trigger."""
    from ...telemetry.health import build_identity
    from ...watch.references import pending_watches

    try:
        # The root's bounded reference index covers the root and every child run.
        rows = list(pending_watches(lease, session_id))
    except (OSError, ValueError):
        _LOG.warning("pending watches could not be counted for the resume line", exc_info=True)
        rows = []
    blocked = sum(_blocked(effects, owner, row.spec) for owner, row in rows)
    if not execution.claim_resume_notice(children=children, watches=len(rows)):
        return None
    _, sha = build_identity()
    return resume_line(sha, children, len(rows) - blocked, blocked)


def resume_line(sha: str | None, children: int, watches: int, blocked: int = 0) -> str:
    line = f"resumed on {sha[:7] if sha else 'unknown'}, {children} children re-attached, {watches} watches re-armed"
    # K: watches that wait for a host with GitHub watch authority.
    return f"{line}, {blocked} blocked" if blocked else line


async def announce_resume(loop: AgentLoop, children: int) -> None:
    """Append the resume line when a root's activation decides it carries information."""
    store = loop.store
    owner = getattr(loop, "_background_owner", None)
    text = await await_joined_offload(
        _resume_line, store._storage_lease, store.execution_lease, store.session_id, children,
        getattr(owner, "watch_effects", None),
    )
    if text is None:
        return
    message = harness_notice("session", text, event=RESUME_EVENT)
    entry = await loop._append_turn_message(message)
    loop._publish_background_event(StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={"kind": "harness_notice", "notification_id": entry.id, "text": message.content[0].text},
        row_seq=entry.seq,
    ))


__all__ = ["RESUME_EVENT", "announce_resume", "resume_line"]
