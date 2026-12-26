"""Ownership admission and immutable-body capture seam for session-scoped observers."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self
from uuid import uuid4

from ..session_incarnation import current_owner
from .attempt_output import AttemptOutput
from .capture_client import (
    MAX_CHUNK_BYTES,
    CaptureFacts,
    CaptureHandle,
    FinalBodyLease,
    SeriesJoin,
    start_capture,
)
from .capture_sender import sender_for
from .effects import EffectHandle, EffectLink, EffectSpec, _open_effect
from .facts import OperationSpec
from .operation import OperationHandle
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

    def begin_operation(self, spec: OperationSpec, *, socket_path: Path | None = None,
                        on_unavailable: Callable[[], None] | None = None) -> OperationHandle:
        """Offer a bounded operation under this recorder's immutable owner."""
        return OperationHandle(self._home, self._owner, spec, socket_path, on_unavailable=on_unavailable)

    @staticmethod
    def begin_home_operation(home: Path, spec: OperationSpec) -> OperationHandle:
        """Resolve durable home identity on the shared worker after admission."""
        return OperationHandle(home, None, spec)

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
    ) -> AttemptOutput | None:
        """Open an ordered output series owned by this recorder's exact source."""
        return self._open_series(SeriesJoin("provider_attempt"), attempt, {
            "group_id": facts.group_id, "attempt_ordinal": facts.attempt_ordinal,
        }, socket_path, on_unavailable)

    def begin_activity(self, series: SeriesJoin, identity: object) -> AttemptOutput | None:
        """Open a bounded series on the output lane, independent of input capture slots."""
        return self._open_series(series, uuid4().hex, {"activity": series.kind, "identity": identity}, None, None)

    def _open_series(self, series: SeriesJoin, attempt: str, opening: object, socket_path: Path | None,
                     on_unavailable: Callable[[], None] | None) -> AttemptOutput | None:
        """An invalid join identity loses only this series' capture, never the caller's work."""
        try:
            series.validate()
        except ValueError:
            sender_for(self._home).count("content_invalid")
            return None
        return AttemptOutput(self._home, self._owner, attempt, opening, socket_path, on_unavailable, series=series)

    def begin_effect(self, spec: EffectSpec, *, link: EffectLink) -> EffectHandle:
        """Offer an effect linked to the native tool activity that owns it."""
        return _open_effect(self._home, self._owner, spec, link)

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


class Activity:
    """Own one optional activity series and its terminal receipt."""

    def __init__(self, recorder: ObservationRecorder | None, series: SeriesJoin, identity: object) -> None:
        self.output = recorder.begin_activity(series, identity) if recorder is not None else None
        self.id = self.output.attempt_id if self.output is not None else None
        self.outcome = "success"

    @classmethod
    def disabled(cls) -> Activity:
        """A placeholder with no series, for a holder that has no join identity yet."""
        activity = cls.__new__(cls)
        activity.output, activity.id, activity.outcome = None, None, "success"
        return activity

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _type: type[BaseException] | None, exc: BaseException | None,
                 _traceback: TracebackType | None) -> None:
        self.finish(self.outcome if exc is None else self.failure_outcome(exc))

    def failure_outcome(self, exc: BaseException) -> str:
        if isinstance(exc, asyncio.CancelledError):
            return "cancelled"
        if isinstance(exc, GeneratorExit):
            return "generator_closed"
        return self.outcome if self.outcome != "success" else "failed"

    def observe(self, name: str, value: object) -> None:
        if self.output is not None:
            self.output.observe(name, value)

    def digest(self, name: str, text: str) -> None:
        if self.output is not None:
            self.output.digest(name, text)

    def finish(self, terminal: str) -> None:
        output, self.output = self.output, None
        if output is not None:
            output.finish(terminal)

    def finish_process(self, terminal: str, code: int | None) -> None:
        self.observe("process_exit", code)
        self.finish(terminal)

    def tool_result(self, result: dict[str, object]) -> None:
        self.observe("result", result)
        self.outcome = "cancelled" if result.get("isCanceled") else "failed" if result.get("isError") else "success"
