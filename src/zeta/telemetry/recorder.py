"""Ownership admission for session-scoped observation workers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..session_incarnation import SessionOwner, current_owner


@dataclass(frozen=True, slots=True)
class ObservationRecorder:
    """A root binding shared unchanged by its child observation adapters."""

    _home: Path
    _owner: SessionOwner

    @classmethod
    def capture(cls, home: Path, root_session_id: str) -> ObservationRecorder | None:
        """Bind once, off-loop, while opening and holding the root session.

        No safe incarnation means no recorder. Do not retry capture for queued
        work: a new publication at this id belongs to a different recorder.
        """
        owner = current_owner(home, root_session_id)
        return None if owner is None else cls(home, owner)

    def submit_on_worker(self, send: Callable[[SessionOwner], None]) -> str:
        """Check before invoking the worker's redaction/submission operation.

        Return the drop reason or 'submitted'. The receiver must still check
        the exact owner: deletion can race after worker admission.
        """
        state = self._owner.liveness(self._home)
        if state != "live":
            return state
        send(self._owner)
        return "submitted"
