"""Pure compare-and-transition rules; the durable owner must hold its lock.

Nothing here proves platform observations, authenticates receipts, or writes storage.
The caller must build those witnesses through the corresponding owners before commit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal

from ..authority.wire import MAX_INTEGER, digest, pattern
from ..core.session_operation import OperationIdentity
from ..project_schema import validate_project_id
from ..relay.address import valid_address
from .request import Control, ControlAction, RequestIdentity


class State(StrEnum):
    RESERVED = "reserved"
    SESSION_READY = "session_ready"
    STARTING = "starting"
    PROCESS_READY = "process_ready"
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"
    CRASHED = "crashed"
    UNAVAILABLE = "unavailable"
    RETIRING = "retiring"


class Publication(StrEnum):
    NONE = "none"
    NOT_PUBLISHED = "not_published"
    PUBLISHING = "publishing"
    COMMITTED = "published_committed"


class Failure(StrEnum):
    SETUP_REQUIRED = "setup_required"
    POLICY_REFUSED = "policy_refused"
    PROJECT_UNAVAILABLE = "project_unavailable"
    PROFILE_UNAVAILABLE = "profile_unavailable"
    LAUNCHER_UNAVAILABLE = "launcher_unavailable"
    CONFIGURATION_CHANGED = "configuration_changed"
    SESSION_CONFLICT = "session_conflict"
    WORKTREE_CONFLICT = "worktree_conflict"
    PROCESS_START_FAILED = "process_start_failed"
    PROCESS_EXITED = "process_exited"
    STOP_TIMEOUT = "stop_timeout"
    STATE_UNAVAILABLE = "state_unavailable"


class Refusal(StrEnum):
    OPERATION_CONFLICT = "operation_conflict"
    REVISION_CONFLICT = "revision_conflict"
    OPERATION_BUSY = "operation_busy"
    ALREADY_STOPPED = "already_stopped"
    NOT_QUIESCENT = "not_quiescent"
    SPAWN_RETIRED = "spawn_retired"
    STATE_UNAVAILABLE = "state_unavailable"


class TransitionRefused(ValueError):
    def __init__(self, reason: Refusal):
        self.reason = reason
        super().__init__(reason)


_TERMINAL = frozenset({State.STOPPED, State.FAILED, State.CRASHED, State.UNAVAILABLE})
_FORWARD = {
    State.RESERVED: {State.SESSION_READY, State.FAILED, State.UNAVAILABLE},
    State.SESSION_READY: {State.STARTING, State.FAILED, State.UNAVAILABLE},
    State.STARTING: {State.PROCESS_READY, State.FAILED, State.UNAVAILABLE},
    State.PROCESS_READY: {State.READY, State.CRASHED, State.UNAVAILABLE},
    State.READY: {State.CRASHED, State.UNAVAILABLE},
    State.STOPPING: {State.CRASHED, State.UNAVAILABLE},
}


@dataclass(frozen=True, slots=True)
class Lifecycle:
    state: State
    revision: int
    generation: int
    publication: Publication
    was_ready: bool = False
    failure: Failure | None = None

    @classmethod
    def reserve(cls, *, initial_work: bool) -> Lifecycle:
        return cls(State.RESERVED, 1, 0, Publication.NOT_PUBLISHED if initial_work else Publication.NONE)

    def _cas(self, revision: int) -> None:
        if type(revision) is not int or self.revision != revision:
            raise TransitionRefused(Refusal.REVISION_CONFLICT)
        if revision >= MAX_INTEGER:
            raise TransitionRefused(Refusal.STATE_UNAVAILABLE)

    def _update(self, **changes) -> Lifecycle:
        return replace(self, revision=self.revision + 1, **changes)

    def advance(self, revision: int, state: State, *, failure: Failure | None = None) -> Lifecycle:
        self._cas(revision)
        if (not isinstance(state, State) or state not in _FORWARD.get(self.state, ())
                or (failure is not None and not isinstance(failure, Failure))
                or (state in _TERMINAL) != (failure is not None)
                or (state == State.CRASHED and failure != Failure.PROCESS_EXITED)
                or (state == State.UNAVAILABLE and failure != Failure.STATE_UNAVAILABLE)):
            raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
        if state == State.READY and self.publication not in (Publication.NONE, Publication.COMMITTED):
            raise TransitionRefused(Refusal.OPERATION_BUSY)
        return self._update(state=state, generation=self.generation + (state == State.STARTING),
                            failure=failure, was_ready=self.was_ready or state == State.PROCESS_READY)

    def publication_started(self, revision: int) -> Lifecycle:
        self._cas(revision)
        if self.state != State.PROCESS_READY or self.publication != Publication.NOT_PUBLISHED:
            raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
        return self._update(publication=Publication.PUBLISHING)

    def publication_committed(self, revision: int) -> Lifecycle:
        self._cas(revision)
        if self.publication != Publication.PUBLISHING:
            raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
        return self._update(publication=Publication.COMMITTED)

    def begin_control(
        self, request: Control, *, quiescent: bool = False, old_process_and_lease_absent: bool = False,
    ) -> Lifecycle:
        self._cas(request.expected_revision)
        if self.state == State.RETIRING:
            raise TransitionRefused(Refusal.SPAWN_RETIRED)
        if request.action == "stop":
            if self.state == State.STOPPED:
                raise TransitionRefused(Refusal.ALREADY_STOPPED)
            if self.state not in (State.READY, State.CRASHED):
                raise TransitionRefused(Refusal.OPERATION_BUSY)
            if not quiescent:
                raise TransitionRefused(Refusal.NOT_QUIESCENT)
            return self._update(state=State.STOPPING, failure=None)
        if request.action != "restart":
            raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
        if self.state not in (State.CRASHED, State.STOPPED) or self.publication == Publication.PUBLISHING:
            raise TransitionRefused(Refusal.OPERATION_BUSY)
        if not old_process_and_lease_absent:
            raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
        return self._update(state=State.STARTING, generation=self.generation + 1, failure=None)

    def finish_stop(self, revision: int, *, process_and_lease_absent: bool) -> Lifecycle:
        self._cas(revision)
        if self.state != State.STOPPING:
            raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
        if not process_and_lease_absent:
            return self if self.failure == Failure.STOP_TIMEOUT else self._update(failure=Failure.STOP_TIMEOUT)
        return self._update(state=State.STOPPED, failure=None)

    def retire(self, revision: int, *, process_and_lease_absent: bool, initial_work_absent: bool) -> tuple[
        Lifecycle, Literal["none", "never_published", "published_committed"],
    ]:
        self._cas(revision)
        if self.state not in _TERMINAL or not process_and_lease_absent or self.publication == Publication.PUBLISHING:
            raise TransitionRefused(Refusal.OPERATION_BUSY)
        if self.publication == Publication.NOT_PUBLISHED:
            if not initial_work_absent:
                raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
            return self._update(state=State.RETIRING), "never_published"
        return self._update(state=State.RETIRING), (
            "none" if self.publication == Publication.NONE else "published_committed"
        )


@dataclass(frozen=True, slots=True)
class ReceiptJoin:
    """Identity of the existing receipt and its exact carrier; no second receipt."""

    receipt_id: str
    operation_key_digest: str
    payload_digest: str
    effect_digest: str
    carrier_id: str
    body_digest: str

    def __post_init__(self) -> None:
        for item in (self.receipt_id, self.payload_digest):
            digest(item)
        for item in (self.operation_key_digest, self.effect_digest, self.body_digest):
            pattern(item, r"[0-9a-f]{64}")
        pattern(self.carrier_id, r"[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class ReservationIdentity:
    request: RequestIdentity
    outer: ReceiptJoin

    def prove_retry(self, other: ReservationIdentity) -> None:
        if self != other:
            raise TransitionRefused(Refusal.OPERATION_CONFLICT)


@dataclass(frozen=True, slots=True)
class ControlResult:
    """Exact terminal outcome without request text or platform-specific process proof."""

    action: ControlAction
    revision: int
    generation: int
    outcome: Literal["stopped", "ready"] | Failure | Refusal

    def __post_init__(self) -> None:
        if self.action not in ("stop", "restart"):
            raise ValueError("invalid control action")
        if (type(self.revision) is not int or not 1 <= self.revision <= MAX_INTEGER
                or type(self.generation) is not int or not 0 <= self.generation <= self.revision):
            raise ValueError("invalid control result revision or generation")
        if not isinstance(self.outcome, (Failure, Refusal)) and (
            self.outcome != ("stopped" if self.action == "stop" else "ready") or not self.generation
        ):
            raise ValueError("invalid control result")


@dataclass(frozen=True, slots=True)
class ControlReplay:
    identity: ReservationIdentity
    result: ControlResult

    def exact_result(self, retry: ReservationIdentity) -> ControlResult:
        self.identity.prove_retry(retry)
        return self.result


def derive_relay_address(node_slug: str, project_id: str, identity: OperationIdentity) -> str:
    validate_project_id(project_id)
    pattern(identity.session_id, r"[0-9a-f]{32}")
    address = f"{node_slug}/{project_id}/{identity.session_id}"
    if not valid_address(address):
        raise TransitionRefused(Refusal.STATE_UNAVAILABLE)
    return address
