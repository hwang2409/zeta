"""The one transcript line a root gets after a restart re-attaches its tree."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ...protocol.types import StreamEvent, StreamEventType, harness_notice
from ..offload import await_joined_offload

if TYPE_CHECKING:
    from ...core.session_execution import SessionExecutionLease
    from ...storage_format import WriterLease
    from .agent import AgentLoop

_LOG = logging.getLogger(__name__)
RESUME_EVENT = "session_resumed"


def _resume_line(
    lease: WriterLease, execution: SessionExecutionLease, session_id: str, children: int,
) -> str | None:
    """The line to append, or None; the execution lease's claim is the one trigger."""
    from ...telemetry.health import build_identity
    from ...watch.references import pending_watches

    try:
        # The root's bounded reference index covers the root and every child run.
        watches = sum(1 for _ in pending_watches(lease, session_id))
    except (OSError, ValueError):
        _LOG.warning("pending watches could not be counted for the resume line", exc_info=True)
        watches = 0
    if not execution.claim_resume_notice(children=children, watches=watches):
        return None
    _, sha = build_identity()
    return resume_line(sha, children, watches)


def resume_line(sha: str | None, children: int, watches: int) -> str:
    return f"resumed on {sha[:7] if sha else 'unknown'}, {children} children re-attached, {watches} watches re-armed"


async def announce_resume(loop: AgentLoop, children: int) -> None:
    """Append the resume line when a root's activation decides it carries information."""
    store = loop.store
    text = await await_joined_offload(
        _resume_line, store._storage_lease, store.execution_lease, store.session_id, children,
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
