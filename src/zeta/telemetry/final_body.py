"""Centralized final-body capture adapter and logical-call provenance context."""

from __future__ import annotations

import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .capture_client import BytesBodyRef, CaptureFacts, CaptureHandle
from .recorder import ObservationRecorder

_PROCESS_GENERATION = secrets.token_hex(16)


def process_generation() -> str:
    """Return this process's random 128-bit lowercase hex generation."""
    return _PROCESS_GENERATION


def new_call_id(prefix: str = "call") -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


class LogicalCallContext:
    """One logical model-call (or probe/model_tool) provenance scope.

    Allocates a distinct attempt id and monotonic attempt ordinal for every
    actual HTTP send, including provider retries and raw passthrough replays.
    """

    __slots__ = (
        "_lock",
        "_next_ordinal",
        "group_id",
        "logical_owner_class",
        "recorder",
        "socket_path",
    )

    def __init__(
        self,
        recorder: ObservationRecorder,
        logical_owner_class: str,
        *,
        group_id: str | None = None,
        socket_path: Path | None = None,
    ) -> None:
        self.recorder = recorder
        self.logical_owner_class = logical_owner_class
        self.group_id = group_id or new_call_id()
        self.socket_path = socket_path
        self._lock = threading.Lock()
        self._next_ordinal = 0

    def next_attempt(self) -> tuple[str, int]:
        with self._lock:
            ordinal = self._next_ordinal
            self._next_ordinal += 1
        prefix = self.group_id[:80]
        return f"{prefix}-a{ordinal}-{secrets.token_hex(6)}", ordinal


_CURRENT_CALL: ContextVar[LogicalCallContext | None] = ContextVar(
    "zeta_telemetry_logical_call", default=None
)
_CAPTURE_HOME: ContextVar[tuple[Path, Path | None] | None] = ContextVar(
    "zeta_telemetry_capture_home", default=None
)


def current_logical_call() -> LogicalCallContext | None:
    return _CURRENT_CALL.get()


def current_capture_home() -> tuple[Path, Path | None] | None:
    """Return ``(home, socket_path)`` bound by an enclosing capture-home scope, if any."""
    return _CAPTURE_HOME.get()


@contextmanager
def capture_home_scope(
    home: Path | None, *, socket_path: Path | None = None
) -> Iterator[None]:
    """Bind a capture home for non-session owners (such as background recovery probes)."""
    if home is None:
        yield
        return
    token = _CAPTURE_HOME.set((home, socket_path))
    try:
        yield
    finally:
        _CAPTURE_HOME.reset(token)


@contextmanager
def use_logical_call(call: LogicalCallContext | None) -> Iterator[None]:
    token = _CURRENT_CALL.set(call)
    try:
        yield
    finally:
        _CURRENT_CALL.reset(token)


@contextmanager
def logical_call_scope(
    *,
    recorder: ObservationRecorder | None,
    logical_owner_class: str,
    group_id: str | None = None,
    socket_path: Path | None = None,
) -> Iterator[LogicalCallContext | None]:
    """Enter one logical-call provenance scope for all provider attempts inside it."""
    if recorder is None:
        yield None
        return
    call = LogicalCallContext(
        recorder,
        logical_owner_class,
        group_id=group_id,
        socket_path=socket_path,
    )
    token = _CURRENT_CALL.set(call)
    try:
        yield call
    finally:
        _CURRENT_CALL.reset(token)


def observe_final_body(
    body: bytes,
    *,
    method: str = "POST",
    endpoint_class: str,
    media_type: str = "application/json",
    serializer_version: str,
    logical_owner_class: str | None = None,
    kind: str = "provider_attempt",
    call: LogicalCallContext | None = None,
    recorder: ObservationRecorder | None = None,
    group_id: str | None = None,
    socket_path: Path | None = None,
) -> CaptureHandle | None:
    """Offer the exact frozen transport ``bytes`` to capture without copying or waiting.

    Telemetry failure, queueing, transform, or terminal commit never blocks or
    alters the provider request.
    """
    if type(body) is not bytes:
        raise TypeError("final body capture requires exact immutable bytes")
    active = call if call is not None else _CURRENT_CALL.get()
    target_recorder = recorder if recorder is not None else (
        None if active is None else active.recorder
    )
    if target_recorder is None:
        return None
    owner_class = (
        logical_owner_class
        if logical_owner_class is not None
        else (active.logical_owner_class if active is not None else "session")
    )
    if (
        active is not None
        and recorder is None
        and (group_id is None or group_id == active.group_id)
    ):
        attempt_id, attempt_ordinal = active.next_attempt()
        resolved_group_id = active.group_id
    else:
        resolved_group_id = group_id or new_call_id()
        attempt_ordinal = 0
        attempt_id = f"{resolved_group_id[:80]}-a0-{secrets.token_hex(6)}"
    target_socket = (
        socket_path
        if socket_path is not None
        else (active.socket_path if active is not None else None)
    )
    lease = BytesBodyRef(body)
    try:
        facts = CaptureFacts(
            method=method,
            endpoint_class=endpoint_class,
            media_type=media_type,
            serializer_version=serializer_version,
            wire_bytes=len(body),
            logical_owner_class=owner_class,
            attempt_ordinal=attempt_ordinal,
            group_id=resolved_group_id,
            kind=kind,
        )
        return target_recorder.begin_final_body(
            target_recorder.owner,
            attempt_id,
            lease,
            facts,
            socket_path=target_socket,
        )
    except Exception:  # noqa: BLE001 - telemetry capture must never block or alter provider sends
        lease.release()
        return None


__all__ = [
    "LogicalCallContext",
    "capture_home_scope",
    "current_capture_home",
    "current_logical_call",
    "logical_call_scope",
    "new_call_id",
    "observe_final_body",
    "process_generation",
    "use_logical_call",
]
