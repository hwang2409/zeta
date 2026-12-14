"""Ownership admission and immutable-body capture seam for session-scoped observers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ..session_incarnation import current_owner
from .attempt_output import AttemptOutput
from .capture_client import (
    MAX_CHUNK_BYTES,
    CaptureFacts,
    CaptureHandle,
    FinalBodyLease,
    start_capture,
)
from .owner import CaptureOwner, owner_liveness, owner_scope


@dataclass(frozen=True, slots=True)
class ObservationRecorder:
    """An immutable owner binding shared unchanged by its child observation adapters."""

    _home: Path
    _owner: CaptureOwner

    @property
    def home(self) -> Path:
        return self._home

    @property
    def owner(self) -> CaptureOwner:
        return self._owner

    @classmethod
    def capture(cls, home: Path, root_session_id: str) -> ObservationRecorder | None:
        """Bind once, off-loop, while opening and holding the root session.

        No safe incarnation means no recorder. Do not retry capture for queued
        work: a new publication at this id belongs to a different recorder.
        """
        owner = current_owner(home, root_session_id)
        return None if owner is None else cls(home, owner)

    @classmethod
    def for_owner(cls, home: Path, owner: CaptureOwner) -> ObservationRecorder:
        """Bind one validated typed owner from the closed owner union."""
        owner_scope(owner)
        return cls(home, owner)

    def submit_on_worker(self, send: Callable[[CaptureOwner], None]) -> str:
        """Check before invoking the worker's redaction/submission operation.

        Return the drop reason or 'submitted'. The receiver must still check
        the exact owner: deletion can race after worker admission.
        """
        state = owner_liveness(self._owner, self._home)
        if state != "live":
            return state
        send(self._owner)
        return "submitted"

    def begin_attempt_output(
        self, attempt: str, facts: CaptureFacts, *, socket_path: Path | None = None,
        on_unavailable: Callable[[], None] | None = None,
    ) -> AttemptOutput:
        """Open an ordered output series owned by this recorder's exact source."""
        return AttemptOutput(self._home, self._owner, attempt, {
            "group_id": facts.group_id, "attempt_ordinal": facts.attempt_ordinal,
        }, socket_path, on_unavailable)

    def begin_activity(
        self, kind: Literal["native_tool", "acp_prompt", "acp_process"], identity: object,
    ) -> AttemptOutput:
        """Open a bounded series on the output lane, independent of input capture slots."""
        return AttemptOutput(self._home, self._owner, uuid4().hex, {
            "activity": kind, "identity": identity,
        }, None, None, activity=True)

    def begin_final_body(
        self,
        owner: CaptureOwner,
        attempt: str,
        body_ref: FinalBodyLease,
        facts: CaptureFacts,
        *,
        socket_path: Path | None = None,
        on_unavailable: Callable[[], None] | None = None,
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
            on_unavailable=on_unavailable,
            chunk_size=chunk_size,
            chunk_sizes=chunk_sizes,
        )
