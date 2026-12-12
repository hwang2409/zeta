"""Ownership admission and immutable-body capture seam for session-scoped observers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..session_incarnation import SessionOwner, current_owner
from .capture_client import (
    MAX_CHUNK_BYTES,
    CaptureFacts,
    CaptureHandle,
    FinalBodyLease,
    start_capture,
)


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

    def begin_final_body(
        self,
        owner: SessionOwner,
        attempt: str,
        body_ref: FinalBodyLease,
        facts: CaptureFacts,
        *,
        socket_path: Path | None = None,
        chunk_size: int = MAX_CHUNK_BYTES,
        chunk_sizes: tuple[int, ...] | None = None,
    ) -> CaptureHandle:
        """Start two-pass capture over one immutable transport body lease.

        Never copies the whole body or blocks on redaction/receiver I/O.
        """
        if owner != self._owner:
            body_ref.release()
            raise ValueError("owner does not match bound ObservationRecorder")
        return start_capture(
            home=self._home,
            owner=owner,
            attempt_id=attempt,
            body_ref=body_ref,
            facts=facts,
            socket_path=socket_path,
            chunk_size=chunk_size,
            chunk_sizes=chunk_sizes,
        )
