"""The one transcript line a root gets after a restart re-attaches its tree."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ...protocol.types import StreamEvent, StreamEventType, harness_notice
from ..offload import await_joined_offload

if TYPE_CHECKING:
    from ...storage_format import WriterLease
    from .agent import AgentLoop

_LOG = logging.getLogger(__name__)
RESUME_EVENT = "session_resumed"


def _resume_facts(lease: WriterLease, session_id: str) -> tuple[str | None, int]:
    from ...telemetry.health import build_identity
    from ...watch.references import pending_watches

    _, sha = build_identity()
    try:
        # The root's bounded reference index covers the root and every child run.
        watches = sum(1 for _ in pending_watches(lease, session_id))
    except (OSError, ValueError):
        _LOG.warning("pending watches could not be counted for the resume line", exc_info=True)
        watches = 0
    return sha, watches


def resume_line(sha: str | None, children: int, watches: int) -> str:
    return f"resumed on {sha[:7] if sha else 'unknown'}, {children} children re-attached, {watches} watches re-armed"


async def announce_resume(loop: AgentLoop, children: int) -> None:
    """Append the resume line once per execution-lease incarnation of a resumed root."""
    store = loop.store
    if not store.execution_lease.claim_resume_notice():
        return
    sha, watches = await await_joined_offload(_resume_facts, store._storage_lease, store.session_id)
    message = harness_notice("session", resume_line(sha, children, watches), event=RESUME_EVENT)
    entry = await loop._append_turn_message(message)
    loop._publish_background_event(StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={"kind": "harness_notice", "notification_id": entry.id, "text": message.content[0].text},
        row_seq=entry.seq,
    ))


__all__ = ["RESUME_EVENT", "announce_resume", "resume_line"]
