"""Centralized final-body capture adapter and logical-call provenance context."""

from __future__ import annotations

import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from .attempt_output import AttemptOutput, outage_counter
from .capture_client import BytesBodyRef, CaptureFacts
from .effects import EffectHandle, EffectLink, EffectSpec
from .facts import (
    Decision,
    DecisionFact,
    Dimension,
    Kind,
    LinkFact,
    Operation,
    VersionFact,
)
from .recorder import ObservationRecorder

if TYPE_CHECKING:
    from .operation import OperationHandle

_PROCESS_GENERATION = secrets.token_hex(16)


def process_generation() -> str:
    """Return this process's random 128-bit lowercase hex generation."""
    return _PROCESS_GENERATION


class LogicalCallContext:
    """One logical model-call (or probe/model_tool) provenance scope.

    Allocates a distinct attempt id and monotonic attempt ordinal for every
    actual HTTP send, including provider retries and raw passthrough replays.
    """

    __slots__ = (
        "_assistant_reset",
        "_lock",
        "_next_ordinal",
        "_opening_outage",
        "_previous_attempt",
        "group_id",
        "logical_owner_class",
        "output",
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
        self.group_id = group_id or f"call_{secrets.token_hex(12)}"
        self.socket_path = socket_path
        self._lock = threading.Lock()
        self._next_ordinal = 0
        self._previous_attempt: str | None = None
        self._opening_outage: Callable[[], None] | None = None
        self._assistant_reset = False
        self.output: AttemptOutput | None = None

    def open_budget_attempt(self) -> Callable[[], None]:
        """Share outage accounting between budget admission and the first send."""
        with self._lock:
            self._opening_outage = outage_counter(self.recorder.home)
            return self._opening_outage

    def body_outage_counter(self) -> Callable[[], None]:
        with self._lock:
            counter, self._opening_outage = self._opening_outage, None
        return counter if counter is not None else outage_counter(self.recorder.home)

    def note_assistant_reset(self) -> None:
        with self._lock:
            self._assistant_reset = True

    def next_attempt(self) -> tuple[str, int, str | None, bool]:
        with self._lock:
            ordinal = self._next_ordinal
            self._next_ordinal += 1
            prefix = self.group_id[:80]
            attempt = f"{prefix}-a{ordinal}-{secrets.token_hex(6)}"
            previous, reset = self._previous_attempt, self._assistant_reset
            self._previous_attempt = attempt
            self.output = None
            self._assistant_reset = False
            return attempt, ordinal, previous, reset


_CURRENT_CALL: ContextVar[LogicalCallContext | None] = ContextVar(
    "zeta_telemetry_logical_call", default=None
)
_CAPTURE_HOME: ContextVar[tuple[Path, Path | None] | None] = ContextVar(
    "zeta_telemetry_capture_home", default=None
)
_TOOL_OBSERVATION: ContextVar[tuple[ObservationRecorder, EffectLink] | None] = ContextVar(
    "zeta_telemetry_tool_observation", default=None
)


def current_tool_recorder() -> ObservationRecorder | None:
    scope = _TOOL_OBSERVATION.get()
    return scope[0] if scope is not None else None


def current_effect_link() -> EffectLink | None:
    scope = _TOOL_OBSERVATION.get()
    return scope[1] if scope is not None else None


def begin_current_effect(spec: EffectSpec) -> EffectHandle:
    scope = _TOOL_OBSERVATION.get()
    return scope[0].begin_effect(spec, link=scope[1]) if scope is not None else EffectHandle()


@contextmanager
def tool_observation_scope(recorder: ObservationRecorder | None, activity_id: str | None,
                           tool_call_id: str) -> Iterator[None]:
    """Bind the native activity and its recorder for the real handler invocation."""
    scope = (recorder, EffectLink(activity_id, tool_call_id)) if recorder is not None and activity_id is not None else None
    token = _TOOL_OBSERVATION.set(scope)
    try:
        yield
    finally:
        _TOOL_OBSERVATION.reset(token)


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
    call = (
        LogicalCallContext(recorder, logical_owner_class, group_id=group_id, socket_path=socket_path)
        if recorder is not None
        else None
    )
    with use_logical_call(call):
        yield call


# Codex side calls: their tool reads the reply itself, so only the request body is captured.
_BODY_ONLY_ENDPOINTS = frozenset({"websearch", "image_generation"})


def attempt_has_output(endpoint_class: str) -> bool:
    """Whether an attempt of this endpoint class opens an output series (one rule for producer and readers)."""
    return endpoint_class not in _BODY_ONLY_ENDPOINTS


def observe_final_body(
    body: bytes,
    *,
    endpoint_class: str,
    serializer_version: str,
    adapter: str,
    provider: str,
    model: str | None,
    on_body_only_attempt: Callable[[OperationHandle], None] | None = None,
    logical_owner_class: str | None = None,
) -> AttemptOutput | None:
    """Offer the existing transport bytes without waiting for capture or commit."""
    active = current_logical_call()
    if active is None:
        return None
    output: AttemptOutput | None = None
    try:
        on_unavailable = active.body_outage_counter()
        lease = BytesBodyRef(body)
        try:
            attempt_id, ordinal, previous, reset = active.next_attempt()
            facts = CaptureFacts(
                method="POST",
                endpoint_class=endpoint_class,
                media_type="application/json",
                serializer_version=serializer_version,
                wire_bytes=len(body),
                logical_owner_class=logical_owner_class or active.logical_owner_class,
                attempt_ordinal=ordinal,
                group_id=active.group_id,
            )
            active.recorder.begin_final_body(
                active.recorder.owner, attempt_id, lease, facts,
                socket_path=active.socket_path, on_unavailable=on_unavailable,
            )
        except Exception:
            lease.release()
            raise
        if attempt_has_output(endpoint_class):
            output = active.recorder.begin_attempt_output(
                attempt_id, facts, socket_path=active.socket_path, on_unavailable=on_unavailable,
            )
            active.output = output
        operation = active.recorder.begin_operation(
            Operation(Kind.ATTEMPT, attempt_ordinal=facts.attempt_ordinal),
            socket_path=active.socket_path, on_unavailable=on_unavailable,
        )
        if output is not None:
            output.observe_operation(operation)
        operation.link(LinkFact('call', active.group_id))
        operation.link(LinkFact('attempt', attempt_id))
        for fact in (
            VersionFact(Dimension.ENDPOINT, facts.endpoint_class),
            VersionFact(Dimension.SERIALIZER, facts.serializer_version),
            VersionFact(Dimension.METHOD, facts.method),
            VersionFact(Dimension.MEDIA_TYPE, facts.media_type),
            VersionFact(Dimension.ADAPTER, adapter),
            VersionFact(Dimension.PROVIDER, provider),
            VersionFact(Dimension.MODEL, model) if model is not None
            else VersionFact(Dimension.MODEL, reason='not_observable'),
        ):
            operation.version(fact)
        if previous is not None:
            operation.link(LinkFact('predecessor', previous))
            operation.decision(DecisionFact(Decision.REPLAY, assistant_reset=reset))
            if output is not None:
                output.observe("replay", {"previous_attempt": previous, "assistant_reset": reset})
        if on_body_only_attempt is not None:
            on_body_only_attempt(operation)
        return output
    except Exception:  # noqa: BLE001 - capture must not alter provider sends
        if output is not None:
            # Free its live slot and drain hold; no terminal follows an output the stream never sees.
            if active.output is output:
                active.output = None
            output.discard()
        return None


__all__ = [
    "LogicalCallContext",
    "begin_current_effect",
    "capture_home_scope",
    "current_capture_home",
    "current_effect_link",
    "current_logical_call",
    "current_tool_recorder",
    "logical_call_scope",
    "observe_final_body",
    "process_generation",
    "tool_observation_scope",
    "use_logical_call",
]
