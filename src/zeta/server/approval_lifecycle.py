"""Server-owned wire identity and terminal state for approvals."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from ..core.approval import ApprovalPolicy, ApprovalRequest, child_instance_in_subtree
from ..core.context_parts.code_audit import nested_call_data
from ..core.store import ConversationStore
from ..protocol.types import StreamEvent, StreamEventType, ToolCall
from ..storage_format import APPROVAL_RESOLUTION_REASONS
from . import approval_settlement, event_contract
from .approval_settlement.approval_grants import (
    ApprovalRecord,
    GrantPublication,
    _ApprovalTarget,
    finish_grant,
)
from .approval_settlement.owner import TaskOwner
from .connections import Admission
from .protocol import (
    FRAME_CANCEL_GRACE,
    ApprovalDecision,
    ErrorDescriptor,
    EventDescriptor,
    ProtocolError,
    bound_reconnect_approvals,
)
from .session_replay.rows import DELEGATED, WRITE_FAILED, RowFacts

Admit = Callable[..., Admission]
Offload = Callable[[Callable[[], object]], Awaitable[object]]

logger = logging.getLogger(__name__)

APPROVAL_SETTLEMENT_CLOSE_TIMEOUT = FRAME_CANCEL_GRACE


def _abort_reason(disposition: str) -> str:
    """Map a record disposition to the stored reason of its abort.

    A close ("abort") or a reconnect grace means the controller is gone, as a
    controller close writes; "active" or "external" aborts a canceled turn.
    """
    if disposition in APPROVAL_RESOLUTION_REASONS:
        return disposition
    if disposition in {"abort", "grace", "reclaiming"}:
        return "controller_disconnected"
    return "turn_canceled"


ApprovalKey = str | tuple[str, str]


def approval_key(event: StreamEvent) -> ApprovalKey:
    """A child's approval is keyed by its instance, since request ids repeat across children."""
    raw_request_id = event.tool_call.id if event.tool_call is not None else ""
    child_id = event.data.get("agent_instance_id")
    if isinstance(child_id, str) and raw_request_id:
        return child_id, raw_request_id
    return raw_request_id


@dataclass(frozen=True, slots=True)
class SessionHealth:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ApprovalMachineState:
    """Immutable live approval projection for one loaded serve session."""

    generation: int = 0
    records: Mapping[ApprovalKey, ApprovalRecord] = MappingProxyType({})
    health: SessionHealth | None = None


@dataclass(frozen=True, slots=True)
class Register:
    request: ApprovalRequest
    store: ConversationStore
    child_instance_id: str


@dataclass(frozen=True, slots=True)
class Start:
    stream_event: StreamEvent
    session_id: str | None
    wire_event: EventDescriptor


@dataclass(frozen=True, slots=True)
class Decide:
    method: ApprovalDecision
    request_id: str
    scope: str
    # hands the deciding request's session use to the settlement task
    transfer: Callable[[asyncio.Future[Any]], None]


@dataclass(frozen=True, slots=True)
class ExternalEnd:
    key: ApprovalKey
    session_id: str | None
    data: Mapping[str, object]
    suppress_write_errors: bool = False


@dataclass(frozen=True, slots=True)
class Cancel:
    request_id: str
    child_instance_id: str | None = None
    reason: str = "turn_canceled"


@dataclass(frozen=True, slots=True)
class CleanupChild:
    child_instance_id: str


@dataclass(frozen=True, slots=True)
class Terminate:
    foreground_only: bool = False
    suppress_write_errors: bool = False
    reason: str = "controller_disconnected"


@dataclass(frozen=True, slots=True)
class BeginGrace:
    pass


@dataclass(frozen=True, slots=True)
class Reclaim:
    pass


@dataclass(frozen=True, slots=True)
class Ready:
    pass


@dataclass(frozen=True, slots=True)
class Expire:
    pass


@dataclass(frozen=True, slots=True)
class Replace:
    pass


@dataclass(frozen=True, slots=True)
class Close:
    pass


ApprovalEvent = (
    Register
    | Start
    | Decide
    | ExternalEnd
    | Cancel
    | CleanupChild
    | Terminate
    | BeginGrace
    | Reclaim
    | Ready
    | Expire
    | Replace
    | Close
)


class _Completed:
    def __init__(self, value: object = None) -> None:
        self._value = value

    def __await__(self):
        async def result() -> object:
            return self._value

        return result().__await__()


class _Deferred:
    """An awaitable that builds its coroutine when awaited, so a caller may drop it."""

    def __init__(self, operation: Callable[[], Coroutine[Any, Any, object]]) -> None:
        self._operation = operation

    def __await__(self):
        return self._operation().__await__()


def approval_display_fields(request: ApprovalRequest) -> dict[str, object]:
    """Return immutable trusted display facts for an approval request."""

    fields: dict[str, object] = {}
    if request.action is not None:
        fields["approval_action"] = request.action
    display = request.audit_display()
    if display:
        fields["approval_display"] = display
    return fields


class ApprovalLifecycle:
    """Own stable approval IDs and make terminal events exactly once."""

    def __init__(
        self,
        *,
        request_turn_failure: Callable[[], None],
        policy: Callable[[], ApprovalPolicy | None],
        session_id: Callable[[], str | None],
        parent_store: Callable[[], ConversationStore | None],
        offload: Offload,
        is_closing: Callable[[], bool],
        admit: Admit | None = None,
        grant_published: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._admit = admit or (lambda *_args, **_kwargs: Admission("admitted"))
        self._request_turn_failure = request_turn_failure
        self._policy = policy
        self._session_id = session_id
        self._parent_store = parent_store
        self._offload = offload
        self._is_closing = is_closing
        self._grant_published = grant_published
        self._state = ApprovalMachineState()
        self._task_owner = TaskOwner()

    @property
    def _settlement_tasks(self) -> dict[asyncio.Task[object], ApprovalKey]:
        return self._task_owner.tasks

    @property
    def state(self) -> ApprovalMachineState:
        return self._state

    def _swap(
        self,
        records: Mapping[ApprovalKey, ApprovalRecord],
        *,
        health: SessionHealth | None | object = ...,
        generation: int | None = None,
    ) -> None:
        next_health = self._state.health if health is ... else health
        assert next_health is None or isinstance(next_health, SessionHealth)
        self._state = ApprovalMachineState(
            self._state.generation if generation is None else generation,
            MappingProxyType(dict(records)),
            next_health,
        )

    def _put(self, record: ApprovalRecord) -> ApprovalRecord:
        records = dict(self._state.records)
        records[record.target.key] = record
        self._swap(records)
        return record

    def _next_token(self) -> int:
        return max((item.token for item in self._state.records.values()), default=0) + 1

    def _remove(self, key: ApprovalKey) -> None:
        records = dict(self._state.records)
        records.pop(key, None)
        self._swap(records)

    def _change(self, record: ApprovalRecord, **changes: object) -> ApprovalRecord:
        current = self._state.records.get(record.target.key)
        if current is None or current.token != record.token:
            return record
        return self._put(replace(current, **changes))

    def _owns(self, record: ApprovalRecord) -> bool:
        current = self._state.records.get(record.target.key)
        return current is not None and (
            current.generation == record.generation and current.token == record.token
        )

    def _reserve_record(
        self,
        record: ApprovalRecord,
        disposition: str,
        *,
        keep_starting: bool = False,
    ) -> ApprovalRecord:
        if record.phase not in {"starting", "pending"}:
            raise ValueError(f"cannot reserve approval {record.phase}")
        if keep_starting:
            if record.phase != "starting" or record.disposition != "active":
                raise ValueError(f"cannot reserve approval {record.phase}")
            return self._change(record, disposition=disposition)
        return self._change(record, phase="settling", disposition=disposition)

    def _mark_pending(self, record: ApprovalRecord) -> ApprovalRecord:
        if record.phase != "starting" or record.disposition not in {
            "active",
            "grace",
            "reclaiming",
        }:
            raise ValueError(f"cannot mark approval {record.phase} as pending")
        return self._change(record, phase="pending")

    def _externalize(self, record: ApprovalRecord) -> ApprovalRecord:
        if record.phase != "starting" or record.disposition != "active":
            raise ValueError(f"cannot externalize approval {record.phase}")
        return self._change(record, disposition="external")

    def _health_abort(self, record: ApprovalRecord, disposition: str) -> ApprovalRecord:
        if record.phase != "settling":
            raise ValueError(f"cannot update health abort from {record.phase}")
        return self._change(record, disposition=disposition)

    def _fail(self, health: SessionHealth) -> None:
        self._swap(self._state.records, health=health)

    async def _report_persistence_failure(
        self, record: ApprovalRecord, message: str
    ) -> None:
        self._fail(SessionHealth("approval_persistence_failed", message))
        with contextlib.suppress(ConnectionError, OSError):
            self._admit(
                EventDescriptor.ERROR,
                self._session_id(),
                error={"code": "server_error", "message": message},
                data={"request_id": record.wire_id},
            )
        self._request_turn_failure()

    def _replace_state(self) -> None:
        for record in self._state.records.values():
            # every record ends here: its gate is released with no decision
            self._release_gate(record, None)
        self._swap({}, health=None, generation=self._state.generation + 1)

    def transition(self, event: ApprovalEvent) -> Awaitable[object]:
        """Run one typed lifecycle event, including its durable operation."""

        async def close() -> object:
            await self._terminate_approval_records(
                foreground_only=False,
                suppress_write_errors=True,
                reason=_abort_reason("abort"),
            )
            self._swap(self._state.records)
            return None

        match event:
            case Register(request, store, child_instance_id):
                self._register_delegated(request, store, child_instance_id)
                return _Completed()
            case Start(stream_event, session_id, wire_event):
                return self._start_approval(stream_event, session_id, wire_event)
            case Decide(method, request_id, scope, transfer):
                return self.resolve_approval(method, request_id, scope, transfer)
            case ExternalEnd(key, session_id, data, suppress_write_errors):
                return self._end_approval(
                    key,
                    session_id,
                    data=dict(data),
                    suppress_write_errors=suppress_write_errors,
                )
            case Cancel(request_id, child_instance_id, reason):
                key: ApprovalKey = (
                    (child_instance_id, request_id)
                    if child_instance_id is not None
                    else request_id
                )
                return self._settle_canceled_approval(key, reason)
            case CleanupChild(child_instance_id):
                cleanup = self._cleanup_delegated(child_instance_id)
                return cleanup if cleanup is not None else _Completed()
            case Terminate(foreground_only, suppress_write_errors, reason):
                return self._terminate_approval_records(
                    foreground_only=foreground_only,
                    suppress_write_errors=suppress_write_errors,
                    reason=reason,
                )
            case BeginGrace():
                self._set_grace("grace")
                return _Completed()
            case Reclaim():
                self._set_grace("reclaiming")
                return _Completed()
            case Ready():
                return self._ready_reclaimed()
            case Expire():
                return self._expire_grace()
            case Replace():
                self._replace_state()
                return _Completed()
            case Close():
                return close()
            case _ as unreachable:
                raise AssertionError(
                    f"unhandled approval lifecycle event: {unreachable!r}"
                )

    def observe(
        self,
        request: ApprovalRequest,
        *,
        fields: dict[str, object] | None = None,
        live: bool = True,
    ) -> dict[str, object]:
        """Return the wire projection for one tracked request."""
        record = self._state.records.get(request.key)
        request_id = record.wire_id if record is not None else self.wire_id(request.key)
        return {
            "request_id": request_id,
            "tool_call": request.tool_call.to_dict(),
            "delegated": request.child_instance_id is not None,
            **(
                {"agent_instance_id": request.child_instance_id}
                if request.child_instance_id is not None
                else {}
            ),
            **({"harness": request.harness} if request.harness else {}),
            **({"label": request.label} if request.label is not None else {}),
            **({"warning": request.warning} if live and request.warning is not None else {}),
            **(nested_call_data(request.tool_call.id, record.code_parent_id)
               if live and record is not None and record.code_parent_id is not None else {}),
            **(fields or {}),
        }

    def core_key(self, request_id: str) -> ApprovalKey:
        for key, record in self._state.records.items():
            if record.wire_id == request_id:
                return key
        return request_id

    def wire_id(self, key: ApprovalKey) -> str:
        record = self._state.records.get(key)
        if record is not None:
            return record.wire_id
        return key if isinstance(key, str) else f"approval-{uuid4().hex}"

    def end(
        self, key: ApprovalKey, *, data: dict[str, object] | None = None
    ) -> dict[str, object] | None:
        record = self._state.records.get(key)
        if record is None or record.request is None:
            return None
        terminal = data or {}
        return {
            "request_id": record.wire_id,
            "tool_call": record.request.tool_call.to_dict(),
            "data": terminal,
            **({"reason": terminal["reason"]} if "reason" in terminal else {}),
        }

    def active_keys(self) -> tuple[ApprovalKey, ...]:
        return tuple(self._state.records)

    def prune_ended(self) -> None:
        return

    def pending_approvals_now(
        self,
        *,
        reconnect: bool = False,
        include_truncated: bool = False,
    ) -> list[dict[str, object]] | tuple[list[dict[str, object]], bool]:
        """Return the loop-owned visible projection without touching a store."""

        visible = [
            {
                **self.observe(record.request),
                **approval_display_fields(record.request),
                **(
                    {"resolution_pending": self._resolution_pending(record)}
                    if reconnect and record.phase == "settling"
                    else {}
                ),
            }
            for record in self._state.records.values()
            if record.phase in ({"pending", "settling"} if reconnect else {"pending"})
            and record.request is not None
        ]
        if not reconnect:
            return visible
        bounded, truncated = bound_reconnect_approvals(visible)
        return (bounded, truncated) if include_truncated else bounded

    @staticmethod
    def _resolution_pending(record: ApprovalRecord) -> str:
        return {
            "allow": "approve",
            "deny": "deny",
            "grace_expired": "expire",
        }.get(record.disposition, "abort")

    def _set_grace(self, disposition: str) -> None:
        for record in tuple(self._state.records.values()):
            if record.phase in {"starting", "pending"} and record.disposition in {
                "active",
                "grace",
            }:
                self._change(record, disposition=disposition)

    async def _ready_reclaimed(self) -> None:
        replay: list[tuple[str, str | None, dict[str, object]]] = []
        for record in tuple(self._state.records.values()):
            if record.disposition != "reclaiming":
                continue
            record = self._change(record, disposition="active")
            if record.phase == "pending" and record.request is not None:
                replay.append(
                    (
                        event_contract.STREAM_EVENT_WIRE_EVENTS[
                            StreamEventType.TOOL_APPROVAL_START
                        ],
                        self._session_id(),
                        self.observe(
                            record.request,
                            fields=approval_display_fields(record.request),
                        ),
                    )
                )
        for event, session_id, payload in replay:
            self._admit(event, session_id, **payload)

    async def _expire_grace(self) -> None:
        for record in tuple(self._state.records.values()):
            if record.disposition in {"grace", "reclaiming"}:
                self._change(record, disposition="active")
        await self._terminate_approval_records(
            foreground_only=False,
            suppress_write_errors=True,
            reason="grace_expired",
        )

    def pending_approval_labels(self) -> tuple[str, ...]:
        return tuple(
            f"{request.key} ({request.label or request.tool_call.name})"
            for record in self._state.records.values()
            if record.phase == "pending" and (request := record.request) is not None
        )

    def has_pending_approvals(self) -> bool:
        return any(
            record.phase in {"starting", "pending", "settling"}
            for record in self._state.records.values()
        )

    async def pending_approvals(self) -> list[dict[str, object]]:
        """Build the legacy strict projection off-loop with unchanged fields."""

        return await self._pending_approvals_projection()

    async def _pending_approvals_projection(self) -> list[dict[str, object]]:
        policy = self._policy()
        if policy is None or self._state.health is not None:
            return []
        foreground = policy.store
        delegated = tuple(
            record.target
            for record in self._state.records.values()
            if isinstance(record.target.key, tuple)
        )

        pending: list[tuple[str, ToolCall]] = []
        after_seq = 0
        while True:
            page = foreground.pending_approval_page_now(after_seq)
            pending.extend((k, ToolCall.from_dict(dict(v))) for k, v in page.items)
            if page.next_seq is None:
                break
            after_seq = page.next_seq
        requests = [
            policy.request_from_store(
                request_id, tool_call, label=await policy.display_label(tool_call)
            )
            for request_id, tool_call in pending
        ]
        for target in delegated:
            state = target.store.approval_state_now(target.store_request_id)
            if state is not None and state[1] is None and target.request is not None:
                requests.append(target.request)
        return [
            {**self.observe(item), **approval_display_fields(item)} for item in requests
        ]

    def clear_approvals(self) -> None:
        self.transition(Replace())

    def session_replaced(self) -> None:
        self.transition(Replace())

    async def wait_for_approval_settlement(
        self, timeout: float = APPROVAL_SETTLEMENT_CLOSE_TIMEOUT
    ) -> None:
        await self._task_owner.drain(timeout)

    def _start_settlement[T](
        self,
        record: ApprovalRecord | ApprovalKey,
        operation: Coroutine[Any, Any, T],
        kind: str = "settlement",
        *, disposition: asyncio.Future[bool] | None = None,
    ) -> asyncio.Task[T]:
        key = record.target.key if isinstance(record, ApprovalRecord) else record
        return self._task_owner.start(key, operation, kind, disposition=disposition)

    def _install_abort(self, record: ApprovalRecord, reason: str) -> asyncio.Task[object]:
        task = self._start_settlement(record, self._settle_record(record, "abort", reason))
        self._change(record, settlement=task)
        return task

    def _new_record(self, target: _ApprovalTarget) -> ApprovalRecord:
        token = self._next_token()
        return self._put(
            ApprovalRecord(
                target=target,
                wire_id=self.wire_id(target.key),
                generation=self._state.generation,
                token=token,
                request=target.request,
                admitted=asyncio.Future(),
                disposition="abort" if self._is_closing() else "active",
            )
        )

    def register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        child_instance_id: str,
    ) -> None:
        self.transition(Register(request, store, child_instance_id))

    def _register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        child_instance_id: str,
    ) -> None:
        key: ApprovalKey = (child_instance_id, request.request_id)
        exact = replace(request, child_instance_id=child_instance_id)
        history_store = self._parent_store()
        target = _ApprovalTarget(key, store, request.request_id, exact, history_store)
        record = self._state.records.get(key)
        if record is None:
            record = self._new_record(target)
        elif record.phase == "starting":
            record = self._change(record, target=target, request=exact)
        else:
            return
        if record.disposition == "external":
            task = self._start_settlement(record, self._finish_external(record))
            self._change(record, settlement=task)
        elif record.disposition != "active" or self._is_closing():
            # an active record reaches here only because the close began
            reason = _abort_reason(
                "abort" if record.disposition == "active" else record.disposition
            )
            self._install_abort(self._reserve_record(record, reason), reason)

    def cleanup_delegated(self, child_instance_id: str) -> Awaitable[object] | None:
        cleanup = self.transition(CleanupChild(child_instance_id))
        return None if isinstance(cleanup, _Completed) else cleanup

    def _cleanup_delegated(self, child_instance_id: str) -> Awaitable[object] | None:
        settlements: list[asyncio.Task[object]] = []
        starts: list[ApprovalKey] = []
        for key, record in tuple(self._state.records.items()):
            if not isinstance(key, tuple) or not child_instance_in_subtree(
                key[0], child_instance_id):
                continue
            if (reserved := self._reserve(record, "child_cleanup")) is not None:
                if reserved.phase == "starting":
                    if reserved.settlement is not None:
                        settlements.append(reserved.settlement)
                        starts.append(key)
                    continue
                task = self._start_settlement(
                    reserved, self._settle_record(reserved, "abort", "child_cleanup")
                )
                self._change(reserved, settlement=task)
                settlements.append(task)
        if not settlements:
            return None
        return self._join_cleanup(settlements, starts)

    async def _join_cleanup(
        self, settlements: list[asyncio.Task[object]], starts: list[ApprovalKey]
    ) -> bool:
        joined = await self._task_owner.join(*settlements)
        # a start that ended without finishing handed its record to an owned abort
        handed = [
            record.settlement
            for key in starts
            if (record := self._state.records.get(key)) is not None
            and record.settlement is not None
            and not record.settlement.done()
        ]
        return await self._task_owner.join(*handed) and joined if handed else joined

    def _reserve(self, record: ApprovalRecord, decision: str) -> ApprovalRecord | None:
        if record.phase == "starting":
            if record.disposition != "active":
                return None
            return self._reserve_record(record, decision, keep_starting=True)
        if record.phase != "pending":
            return None
        record = self._change(record, token=self._next_token())
        return self._reserve_record(record, decision)

    async def resolve_approval(
        self,
        method: str,
        request_id: str,
        scope: str,
        transfer: Callable[[asyncio.Future[Any]], None],
    ) -> tuple[dict[str, object], ApprovalKey]:
        policy = self._policy()
        if policy is None:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
        if scope == "always_tool" and not policy.persistent_grants_allowed:
            raise ProtocolError(
                ErrorDescriptor.INVALID_PARAMS, "persistent approval grants are disabled"
            )
        self.reject_if_unhealthy()
        core_key = self.core_key(request_id)
        record = await self._record_for_decision(core_key, policy)
        if record is None or record.phase != "pending" or record.request is None:
            raise ProtocolError(
                ErrorDescriptor.APPROVAL_UNAVAILABLE,
                f"approval request not found or already resolved: {request_id}",
            )
        pending = record.request
        if scope == "always_tool" and pending.child_instance_id is not None:
            raise ProtocolError(
                ErrorDescriptor.INVALID_PARAMS,
                "scope 'always_tool' is unavailable for delegated approvals",
            )
        if scope == "always_tool":
            try:
                pending.always_allow_rule()
            except ValueError as exc:
                raise ProtocolError(
                    ErrorDescriptor.INVALID_PARAMS,
                    f"cannot always allow approval request: {exc}",
                ) from exc
        decision = "allow" if method is ApprovalDecision.APPROVE else "deny"
        record = self._reserve(record, decision)
        if record is None:
            raise ProtocolError(
                ErrorDescriptor.APPROVAL_UNAVAILABLE,
                f"approval request not found or already resolved: {request_id}",
            )
        record = (
            self._change(record, grant=pending) if scope == "always_tool" else record
        )
        request = approval_settlement.settlement_request()
        settlement = self._start_settlement(
            record, self._settle_record(record, decision),
            disposition=request.begin() if request is not None else None,
        )
        self._change(record, settlement=settlement)
        transfer(settlement)
        outcome = await approval_settlement.settlement_outcome(
            record.admitted, settlement, request,
        )
        if isinstance(outcome, approval_settlement.SettlementFailure):
            if isinstance(outcome.error, OSError):
                raise ProtocolError(
                    ErrorDescriptor.INTERNAL_ERROR, f"approval persistence failed: {outcome.error}"
                ) from outcome.error
            raise outcome.error
        if outcome.value["decision"] != decision:
            # a durable abort (a competing one, or the fail-closed abort after this
            # write failed) ended the request; its approval_end reports the abort
            raise ProtocolError(
                ErrorDescriptor.APPROVAL_UNAVAILABLE,
                f"approval request not found or already resolved: {request_id}",
            )
        result: dict[str, object] = {
            "accepted": True,
            "request_id": request_id,
            "decision": method.value,
        }
        if scope != "once":
            result["scope"] = scope
        return result, core_key

    def reject_if_unhealthy(self) -> None:
        health = self._state.health
        if health is not None:
            raise ProtocolError(
                ErrorDescriptor.APPROVAL_PERSISTENCE_FAILED,
                "approval persistence failed",
            )

    async def _record_for_decision(
        self, core_key: ApprovalKey, policy: ApprovalPolicy
    ) -> ApprovalRecord | None:
        record = self._state.records.get(core_key)
        if record is not None or not isinstance(core_key, str) or self._state.health is not None:
            # an unhealthy session's pending durable rows are not live approvals: a
            # write-failed end already ended its row live-only, so it is not rebuilt
            return record
        record = self._new_record(_ApprovalTarget(core_key, policy.store, core_key))
        with self._owned_start(record):
            token = record.token
            generation = record.generation
            state = record.target.store.approval_state_now(core_key)
            label = None if state is None else await policy.display_label(state[0])
            current = self._state.records.get(core_key)
            if (
                current is None
                or current.token != token
                or generation != self._state.generation
                or state is None
                or state[1] is not None
            ):
                self._end_record(record)
                return None
            record = current
            if record.disposition != "active":
                reason = _abort_reason(record.disposition)
                # the decision lost to this abort either way: the caller sees the
                # approval as unavailable, and the abort's owner reports its failure
                await self._task_owner.join(
                    self._install_abort(self._reserve_record(record, reason), reason)
                )
                return None
            request = policy.request_from_store(core_key, state[0], label=label)
            record = self._change(record, request=request)
            record = self._mark_pending(record)
            record = self._change(record, published=True)
            self.observe(request)
            return record

    async def _settle_record(
        self,
        record: ApprovalRecord,
        decision: str,
        reason: str | None = None,
    ) -> dict[str, str]:
        """Settle one record and release its gate on every exit but a health retry."""
        try:
            resolution = await self._settle_durably(record, decision, reason)
        except Exception as exc:
            # a failed finish already ended the record; an unexpected store error
            # keeps it settling, and its failed gate answers later aborts
            self._release_gate(record, exc)
            raise
        if resolution is None:
            # the record stays settling: the health retry's write-failed end ends it
            raise OSError("approval decision could not be persisted")
        # a finish already ended the record; a write-failed finish that never ran did not
        self._release_gate(record, resolution)
        return resolution

    async def _settle_durably(
        self,
        record: ApprovalRecord,
        decision: str,
        reason: str | None,
    ) -> dict[str, str] | None:
        """Persist and publish one decision; None leaves the owned record to a health retry."""
        token = record.token
        generation = record.generation
        target = record.target
        result = await approval_settlement.finish_despite_cancellation(
            lambda: approval_settlement.persist_durably(
                target.store, target.store_request_id, decision, reason
            )
        )
        resolution = result.resolution
        current = self._state.records.get(target.key)
        owns_record = (
            current is not None
            and generation == self._state.generation
            and token == current.token
        )
        if resolution is None:
            if not owns_record:
                raise OSError("approval decision could not be persisted")
            # a gone delegated child store publishes live-only, not a session fail
            if decision == "abort" and (self.state.health is not None or isinstance(target.key, tuple)):
                synthetic = {
                    "request_id": target.store_request_id,
                    "decision": "abort",
                    "reason": reason or "turn_canceled",
                }
                # no resolution row was written: the end is live-only (WRITE_FAILED)
                finish = self._start_settlement(
                    record, self._finish_record(record, synthetic, WRITE_FAILED)
                )
                await approval_settlement.finish_despite_cancellation(
                    lambda: self._task_owner.join(finish)
                )
                return synthetic
            await self._report_persistence_failure(
                record, "approval decision could not be persisted"
            )
            record = self._health_abort(record, reason or "turn_canceled")
            self._change(record, settlement=None)
            return None
        if owns_record:
            await approval_settlement.finish_despite_cancellation(
                lambda: self._finish_record(record, resolution)
            )
        return resolution

    def request_approval_abort(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[dict[str, str] | None]:
        """Route a serve-bound cancellation through the settlement owner."""
        key: ApprovalKey = (
            (child_instance_id, request_id)
            if child_instance_id is not None
            else request_id
        )
        gate: asyncio.Future[dict[str, str] | None] | None = self._begin_cancel(key, reason)
        if gate is None:
            settlement = self.transition(Cancel(request_id, child_instance_id, reason))
            assert not isinstance(settlement, _Completed)
            gate = self._start_settlement(key, settlement)
        return _Deferred(lambda: self._abort_outcome(gate))

    async def settle_rule_allow(self, request_id: str) -> dict[str, str] | None:
        """Allow one open foreground row that the current rules now allow.

        The core re-checks a row stored with its model reply after an /always
        answer. A client may have seen it pending on reconnect, so it settles
        here and publishes its approval_end. None leaves the row to the core's
        ask: a record already settling, an unhealthy session, or a failed write.
        """
        policy = self._policy()
        record = None if policy is None else await self._record_for_decision(request_id, policy)
        # a record still starting belongs to its start owner; the core asks instead
        record = None if record is None or record.phase != "pending" else self._reserve(record, "allow")
        if record is None:
            return None
        settlement = self._start_settlement(record, self._settle_record(record, "allow"))
        self._change(record, settlement=settlement)
        if not await self._task_owner.join(settlement):
            return None
        return settlement.result()

    async def _abort_outcome(
        self, gate: asyncio.Future[dict[str, str] | None]
    ) -> dict[str, str] | None:
        """Wait for an abort without cancelling its shared gate or logging its error.

        A cancelled waiter leaves the gate alone (a shield would log the gate's
        error once more on CPython 3.14.4). The store's error text stays in the
        settlement owner's one report.
        """
        if not await self._task_owner.join(gate) and not gate.cancelled():
            raise ProtocolError(
                ErrorDescriptor.APPROVAL_PERSISTENCE_FAILED, "approval persistence failed"
            ) from gate.exception()
        # a gate cancelled by close raises CancelledError here, as an awaited gate did
        return gate.result()

    def _end_record(
        self,
        record: ApprovalRecord,
        outcome: dict[str, str] | Exception | None = None,
    ) -> None:
        """End one record: release its gate once with the outcome, then drop it if current.

        Every exit of a record comes here (or to Replace), published or not, so
        no settlement route can leave an abort's waiter on an open gate. A
        builder that exits before it hands its record off comes through
        ``_owned_start``.
        """
        self._release_gate(record, outcome)
        if self._owns(record):
            current = self._state.records[record.target.key]
            if current.terminal_watchdog is not None:
                current.terminal_watchdog.cancel()
            self._remove(record.target.key)

    @staticmethod
    def _release_gate(
        record: ApprovalRecord, outcome: dict[str, str] | Exception | None
    ) -> None:
        if record.admitted.done():
            return
        if isinstance(outcome, Exception):
            record.admitted.set_exception(outcome)
            # the settlement's owner reports the error; a gate nobody awaits stays silent
            record.admitted.exception()
        else:
            record.admitted.set_result(outcome)

    def _begin_cancel(
        self, key: ApprovalKey, reason: str
    ) -> asyncio.Future[dict[str, str]] | None:
        record = self._state.records.get(key)
        if record is None:
            return None
        if (
            record.phase == "settling"
            and self.state.health is not None
            and (record.settlement is None or record.settlement.done())
        ):
            record = self._health_abort(record, reason)
        else:
            reserved = self._reserve(record, reason)
            if reserved is None:
                return record.admitted
            record = reserved
        if record.phase == "starting":
            return record.admitted
        self._install_abort(record, reason)
        return record.admitted

    async def _settle_canceled_approval(
        self, key: ApprovalKey, reason: str
    ) -> dict[str, str] | None:
        admitted = self._begin_cancel(key, reason)
        policy = self._policy()
        # A durable request recovered after a restart has no live record yet;
        # build it as a decision would, so the abort publishes its end.
        if (
            admitted is None
            and isinstance(key, str)
            and policy is not None
            and await self._record_for_decision(key, policy) is not None
        ):
            admitted = self._begin_cancel(key, reason)
        if admitted is None:
            return None
        # a cancelled caller leaves the gate alone, as in _abort_outcome
        if not await self._task_owner.join(admitted) and not admitted.cancelled():
            # the settlement that failed the gate is its one report; the core
            # falls back to the durable state
            return None
        return admitted.result()

    async def _finish_external(self, record: ApprovalRecord) -> None:
        resolution = record.target.store.approval_resolution_now(
            record.target.store_request_id
        )
        if resolution is not None:
            await self._finish_record(record, resolution)
        else:
            self._end_record(record)

    async def _append_delegated_history(
        self, record: ApprovalRecord, payload: dict[str, object] | None
    ) -> OSError | asyncio.CancelledError | None:
        if payload is None or not record.history_published:
            return None
        assert record.target.history_store is not None
        try:
            await record.target.history_store.append_approval_history_async(
                {"event": "approval_end", **payload}
            )
        except OSError as exc:
            logger.warning("delegated approval history write failed", exc_info=True)
            return exc
        except asyncio.CancelledError as exc:
            logger.warning("delegated approval history write cancelled", exc_info=True)
            return exc
        return None

    def _release_terminal(self, record: ApprovalRecord) -> Admission | None:
        terminal = record.terminal
        if terminal is None or record.terminal_result is not None:
            return record.terminal_result
        _, session_id, fields = terminal
        result = self._admit(EventDescriptor.TOOL_END, session_id, **fields)
        self._change(record, terminal_result=result, terminal=None)
        if record.terminal_watchdog is not None:
            record.terminal_watchdog.cancel()
        if record.live_end is not None:
            self._end_record(record)
        return result

    async def _terminal_bound(self, key: ApprovalKey, token: int) -> None:
        try:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=30)
        except TimeoutError:
            record = self._state.records.get(key)
            if record is None or record.token != token or record.terminal is None:
                return
            logger.warning(
                "approval terminal order bound exceeded", extra={"approval_key": key}
            )
            self._release_terminal(record)
        except asyncio.CancelledError:
            return

    def release_or_hold_terminal(
        self,
        key: ApprovalKey,
        session_id: str | None,
        fields: dict[str, object],
    ) -> bool:
        """Own the matching delegated terminal and admit it exactly once."""
        record = self._state.records.get(key)
        if record is None or not isinstance(key, tuple):
            return False
        if record.terminal_result is not None:
            return True
        if record.live_end is not None:
            result = self._admit(EventDescriptor.TOOL_END, session_id, **fields)
            self._change(record, terminal_result=result, terminal=None)
            self._end_record(record)
            return True
        record = self._change(
            record,
            terminal=(EventDescriptor.TOOL_END, session_id, fields),
        )
        if record.terminal_watchdog is None:
            task = self._start_settlement(
                key, self._terminal_bound(key, record.token), "terminal watchdog"
            )
            self._change(record, terminal_watchdog=task)
        return True

    async def _finish_record(
        self, record: ApprovalRecord, resolution: dict[str, str], row: RowFacts | None = None
    ) -> None:
        current = self._state.records.get(record.target.key)
        if (
            current is None
            or current.token != record.token
            or current.live_end is not None
        ):
            # whoever ended or superseded this record released its gate
            return
        owner = asyncio.current_task()
        assert owner is not None
        if (
            current.publication_owner is not None
            and current.publication_owner is not owner
        ):
            return
        record = self._change(current, publication_owner=owner)
        grant_cancelled = False
        outcome: dict[str, str] | Exception = resolution
        try:
            grant_cancelled = await self._publish_end(record, resolution, row)
        except Exception as exc:
            # approve reports the error; the gate carries it to an abort's waiter
            outcome = exc
            raise
        finally:
            # an unpublished record has no end to publish, but its gate still opens
            self._end_record(record, outcome)
        # approval_end is already published after a cancelled history await; do not
        # retry it. Only a deferred grant-publication cancellation is propagated.
        if grant_cancelled:
            raise asyncio.CancelledError

    async def _publish_end(
        self, record: ApprovalRecord, resolution: dict[str, str], row: RowFacts | None
    ) -> bool:
        """Publish one grant change and one approval_end; return a deferred grant cancel."""
        grant_cancelled = False
        if resolution["decision"] == "allow" and record.grant is not None:
            policy = self._policy()
            if policy is not None:
                publication = GrantPublication(policy, self._grant_published)
                committed, published, grant_cancelled = await finish_grant(
                    publication,
                    record.grant,
                    record.grant_committed,
                    record.grant_event_published,
                    start_task=lambda operation, forwarded: self._start_settlement(
                        record, operation, "grant publication", disposition=forwarded,
                    ),
                )
                record = self._change(
                    record,
                    grant_committed=committed,
                    grant_event_published=published,
                )
        data: dict[str, object] = {
            key: value for key, value in resolution.items() if key != "request_id"
        }
        payload = self.end(record.target.key, data=data)
        history_outcome = await self._append_delegated_history(record, payload)
        current = self._state.records.get(record.target.key)
        if current is not None and current.token == record.token:
            record = current
        if payload is not None and record.published:
            if record.code_parent_id is not None:
                payload.update(nested_call_data(record.target.store_request_id, record.code_parent_id))
            if isinstance(record.target.key, tuple):
                terminal = record.terminal
                session_id = self._session_id()
                written = history_outcome is None and record.history_published
                end_result = self._admit(
                    EventDescriptor.APPROVAL_END, session_id,
                    replay_row=replace(DELEGATED if written else WRITE_FAILED, agent=record.target.key[0]),
                    **payload,
                )
                terminal_result = (
                    self._admit(EventDescriptor.TOOL_END, session_id, **terminal[2])
                    if terminal is not None
                    else None
                )
                record = self._change(record, live_end=end_result)
                if terminal is not None:
                    record = self._change(
                        record, terminal_result=terminal_result, terminal=None
                    )
            else:
                admission = self._admit(
                    event_contract.STREAM_EVENT_WIRE_EVENTS[
                        StreamEventType.TOOL_APPROVAL_END
                    ],
                    session_id=self._session_id(),
                    replay_row=row,
                    **payload,
                )
                record = self._change(record, live_end=admission)
        elif isinstance(record.target.key, tuple):
            self._release_terminal(record)
        if isinstance(history_outcome, OSError):
            await self._report_persistence_failure(
                record, "approval history could not be persisted"
            )
        return grant_cancelled

    async def _start_approval(
        self, event: StreamEvent, session_id: str | None, wire_event: EventDescriptor
    ) -> None:
        raw_request_id = event.tool_call.id if event.tool_call else ""
        key = approval_key(event)
        policy = self._policy()
        if policy is None:
            return
        record = self._state.records.get(key)
        if record is None:
            record = self._new_record(
                _ApprovalTarget(key, policy.store, raw_request_id)
            )
        code_parent_id = event.data.get("code_parent_id")
        record = self._change(
            record, settlement=asyncio.current_task(),
            code_parent_id=code_parent_id if isinstance(code_parent_id, str) else None,
        )
        token = record.token
        generation = record.generation
        target = record.target

        with self._owned_start(record):
            durable_state = target.store.approval_state_now(
                target.store_request_id
            )
            # Look the label up before the ownership check, so a stale record is dropped.
            label = None if durable_state is None else await policy.display_label(durable_state[0])
            current = self._state.records.get(key)
            if (
                current is None
                or current.token != token
                or generation != self._state.generation
            ):
                return
            await self._complete_approval_start(
                current,
                durable_state,
                label,
                policy,
                token,
                generation,
                session_id,
                wire_event,
            )

    async def _complete_approval_start(
        self,
        record: ApprovalRecord,
        durable_state: tuple[ToolCall, str | None] | None,
        label: str | None,
        policy: ApprovalPolicy,
        token: int,
        generation: int,
        session_id: str | None,
        wire_event: EventDescriptor,
    ) -> None:
        target = record.target
        if durable_state is None:
            self._end_record(record)
            self._admit(
                EventDescriptor.ERROR,
                session_id,
                error={
                    "code": "approval_context_missing",
                    "message": "approval request is unavailable; denying live approval",
                },
                data={"request_id": target.store_request_id},
            )
            return
        if durable_state[1] is not None:
            self._end_record(record)
            return
        request = target.request or policy.request_from_store(
            target.store_request_id, durable_state[0], label=label
        )
        record = self._change(record, request=request)
        payload = self.observe(request, fields=approval_display_fields(request))
        if isinstance(target.key, tuple) and target.history_store is not None:
            try:
                await target.history_store.append_approval_history_async(
                    {"event": "approval_request", **self.observe(request, fields=approval_display_fields(request), live=False)}
                )
            except OSError:
                if (settlement := self._end_start(target.key, token)) is not None:
                    await self._task_owner.join(settlement)
                return
            record = self._change(record, history_published=True)
        current = self._state.records.get(target.key)
        if (
            current is None
            or current.token != token
            or generation != self._state.generation
        ):
            return
        record = current
        if record.disposition == "external":
            resolution = target.store.approval_resolution_now(target.store_request_id)
            if resolution is not None:
                # an owned finish: a cancelled start leaves it to end the record
                finish = self._start_settlement(record, self._finish_record(record, resolution))
                self._change(record, settlement=finish)
                await self._task_owner.join(finish)
            else:
                self._end_record(record)
            return
        if record.disposition in {"grace", "reclaiming"}:
            record = self._mark_pending(record)
            self._change(record, settlement=None)
            return
        if record.disposition != "active":
            reason = _abort_reason(record.disposition)
            record = self._reserve_record(record, reason)
            settlement = self._start_settlement(
                record, self._settle_record(record, "abort", reason)
            )
            self._change(record, settlement=settlement)
            await self._task_owner.join(settlement)
            return
        record = self._mark_pending(record)
        self._change(record, settlement=None, published=True)
        self._admit(wire_event, session_id, **payload)

    @contextlib.contextmanager
    def _owned_start(self, record: ApprovalRecord) -> Iterator[None]:
        """Own a starting record for the coroutine that builds it.

        The builder hands the record off by marking it pending, reserving it for
        a settlement, or ending it. Any other exit (a return, an error, or a
        cancel at any await) ends it here, so no gate stays open on a record
        that nobody will finish.
        """
        try:
            yield
        finally:
            self._end_start(record.target.key, record.token)

    def _end_start(self, key: ApprovalKey, token: int) -> asyncio.Task[object] | None:
        """End a start that cannot finish; return the owned abort that ends it, if any."""
        current = self._state.records.get(key)
        if (
            current is None
            or current.token != token
            or current.phase != "starting"
            # the builder handed the record to an owned settlement, which ends it
            or current.settlement not in {None, asyncio.current_task()}
        ):
            return None
        if current.disposition == "active" and isinstance(key, str):
            # no abort waits: the durable request stays pending, and a later
            # decision or abort rebuilds the record from it
            self._end_record(current)
            return None
        # a delegated record cannot be rebuilt, and a reserved abort waits on it
        reason = _abort_reason(current.disposition)
        return self._install_abort(self._reserve_record(current, reason), reason)

    async def _end_approval(
        self,
        key: ApprovalKey,
        session_id: str | None,
        *,
        data: dict[str, object] | None = None,
        suppress_write_errors: bool = False,
    ) -> None:
        del session_id, data, suppress_write_errors
        record = self._state.records.get(key)
        if record is None:
            return
        if record.phase == "starting":
            if record.disposition == "active":
                self._externalize(record)
            return
        if record.phase != "pending" and record.phase != "settling":
            return
        settlement = self._settlement_for_end(record)
        if settlement is not None:
            # the settlement is the one publisher; return after it admitted
            # approval_end, so the pump publishes this tool's next event after it
            await self._task_owner.join(settlement)

    def _end_stale_approvals(self, session_id: str | None) -> None:
        del session_id
        for record in tuple(self._state.records.values()):
            if record.phase in {"pending", "settling"}:
                self._settlement_for_end(record)

    def _settlement_for_end(
        self, record: ApprovalRecord
    ) -> asyncio.Task[object] | None:
        """Return the one task that publishes this record's end; start it if none is live."""
        if record.settlement is not None and not record.settlement.done():
            return record.settlement
        if record.live_end is not None:
            return None
        resolution = record.target.store.approval_resolution_now(
            record.target.store_request_id
        )
        if resolution is None:
            return None
        if record.phase == "pending":
            record = self._reserve_record(record, resolution["decision"])
        task = self._start_settlement(record, self._finish_record(record, resolution))
        self._change(record, settlement=task)
        return task

    async def _terminate_approval_records(
        self,
        *,
        foreground_only: bool,
        suppress_write_errors: bool,
        reason: str,
    ) -> None:
        settlements = [
            settlement
            for key, record in tuple(self._state.records.items())
            if not foreground_only or isinstance(key, str)
            if (settlement := self._reserve_termination(record, reason)) is not None
        ]
        if (
            settlements
            and not await self._task_owner.join(*settlements)
            and not suppress_write_errors
        ):
            # each settlement's owner reported its failure; the caller learns only that it failed
            raise ProtocolError(
                ErrorDescriptor.APPROVAL_PERSISTENCE_FAILED, "approval persistence failed"
            )
        await self.wait_for_approval_settlement()

    def _reserve_termination(
        self, record: ApprovalRecord, reason: str
    ) -> asyncio.Task[object] | None:
        record = self._reserve(record, reason)
        if record is None or record.phase == "starting":
            return None
        return self._install_abort(record, reason)
