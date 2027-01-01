"""Resident trusted-assignment admission, execution barrier, and bounded reconciliation."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from ..agent.pending_delivery import (
    NotificationInput,
    PreparedRequest,
    StepDeliveryFlow,
    WakeInputs,
)
from ..core.checkpoints import ConversationEntry
from ..core.session import SessionError, SessionMetadata
from ..core.session_tree_budget import (
    BudgetError,
    RelayEnvelope,
    ReplyIntent,
    ResidentReconciliation,
    ResidentReplyReason,
)
from ..core.thread_call import run_must_complete_thread_call
from ..fleet.provenance import FLEET_NOTIFICATION_KIND
from ..host_wake import PollPace
from ..project_errors import ProjectRegistryError
from ..project_inbox import (
    RELAY_ORIGIN,
    InboxBusyError,
    InboxError,
    ProjectInbox,
)
from ..project_inbox_provenance import decorate, is_trusted
from ..project_inbox_sent.notifications import NEUTRAL_INBOX_TEXT
from ..protocol.terminal_error import ProviderCause
from ..protocol.types import ErrorInfo, StreamEventType
from ..relay.client import RelayError, RelayProtocolError, RelayTransportError
from ..state_snapshot import timestamp_ns
from ..storage_format import StorageFeature, feature_enabled
from .backend import provider_failure_cause

if TYPE_CHECKING:
    from .runtime import ResidentSession

_POLL_INTERVAL_SECONDS = 2.0
# Bound the number of accepted sends that can need stable-ID replay after a crash.
_TERMINAL_BATCH_SIZE = 32
_CLOSED_ERROR_CODE_RE = re.compile(r"[a-z0-9_]{1,64}\Z")
_PROVIDER_UNAVAILABLE_CODES = frozenset({
    "provider_credentials_unavailable",
    "provider_auth_failed",
    "provider_offline",
})
_RELAY_TRANSIENT_ERRORS = (RuntimeError, RelayError, RelayProtocolError, RelayTransportError)

_TERMINAL_REPLY_TITLES: dict[ResidentReplyReason, str] = {
    "assignment_limit": "Resident assignment limit reached",
    "token_limit": "Resident token limit reached",
    "provider_unavailable": "Resident provider unavailable",
    "ledger_capacity": "Resident ledger capacity reserved",
    "outcome_unknown": "Resident assignment outcome unknown",
}


def terminal_reply_title(reason: ResidentReplyReason) -> str:
    """Return a deterministic bounded ASCII title for one closed resident refusal reason."""
    return _TERMINAL_REPLY_TITLES[reason]


def _closed_error_code(error: ErrorInfo | None) -> str:
    if error is not None and type(error.code) is str and _CLOSED_ERROR_CODE_RE.fullmatch(error.code):
        return error.code
    return "runtime_error"


class _InboxIntegrityError(RuntimeError):
    """Conflicting inbox claimer, outcome, or missing record during resident reconciliation."""


class _AuthorityRevokedError(RuntimeError):
    """Raised inside the locked barrier guard when sender authority was revoked before start."""

    def __init__(self, revoked_ids: tuple[str, ...]) -> None:
        self.revoked_ids = revoked_ids
        super().__init__(f"sender authority revoked before execution barrier: {revoked_ids!r}")


@dataclass(frozen=True, slots=True)
class _TrustedCandidate:
    message_id: str
    sender_address: str
    sender_session: str
    created_at: str
    created_ns: int

    def refusal_envelope(self, reason: ResidentReplyReason) -> RelayEnvelope:
        return RelayEnvelope(
            to=self.sender_address,
            in_reply_to=self.message_id,
            title=terminal_reply_title(reason),
        )


@dataclass(frozen=True, slots=True)
class _InboxRecordState:
    status: Literal["new", "claimed", "done"]
    record: dict[str, Any]
    trusted: bool

    @property
    def sender_address(self) -> str:
        return str(self.record["from"]["project"])

    @property
    def sender_session(self) -> str:
        return str(self.record["from"]["session"])

    @property
    def created_ns(self) -> int:
        created = self.record.get("created_at")
        if isinstance(created, str):
            with suppress(Exception):
                return timestamp_ns(created)
        return 0

    def envelope(
        self, assignment_id: str, reason: ResidentReplyReason, cause: ProviderCause | None = None
    ) -> RelayEnvelope:
        return RelayEnvelope(
            to=self.sender_address,
            in_reply_to=assignment_id,
            title=terminal_reply_title(reason),
            cause=cause,
        )


@dataclass(slots=True)
class _TurnObservation:
    first_error: ErrorInfo | None = None
    # The provider's own reset from a subscription-limit event, when it gave one.
    limit_resets_at: datetime | None = None
    turn_count: int = 0
    provider_progressed: bool = False
    tool_started: bool = False
    completed_cleanly: bool = False


@dataclass(slots=True)
class _TurnBarrierState:
    started_ids: list[str] = field(default_factory=list)
    started_set: set[str] = field(default_factory=set)
    states_by_id: dict[str, _InboxRecordState] = field(default_factory=dict)
    revoked_ids: set[str] = field(default_factory=set)
    fleet_started: bool = False
    completed_existing: bool = False
    retry_pass: bool = False
    fatal_error: BaseException | None = None
    transient_error: BaseException | None = None

    def record_started(
        self, ids: tuple[str, ...], states: Mapping[str, _InboxRecordState]
    ) -> None:
        for aid in ids:
            if aid not in self.started_set:
                self.started_set.add(aid)
                self.started_ids.append(aid)
            if aid in states:
                self.states_by_id[aid] = states[aid]


@dataclass(frozen=True, slots=True)
class _TurnClassification:
    outcome: str
    error_code: str | None
    refusal_reason: ResidentReplyReason | None


@dataclass(frozen=True, slots=True)
class _BarrierCandidates:
    starting_ids: tuple[str, ...]
    states: dict[str, _InboxRecordState]
    already_done_ids: tuple[str, ...]
    blocked_ids: frozenset[str]
    revoked_ids: frozenset[str]


def _extract_selected_inbox_entries(
    prepared: PreparedRequest, flow: StepDeliveryFlow
) -> tuple[tuple[ConversationEntry, ...], tuple[str, ...]]:
    """Read exact inbox notifications staged by StepDeliveryFlow for this provider request."""
    staged_ids = frozenset(prepared.notification_ids)
    entries: list[ConversationEntry] = []
    message_ids: list[str] = []
    seen: set[str] = set()
    for entry in flow.active_publications.notifications:
        if entry.id not in staged_ids or entry.data.get("kind") != "project_inbox":
            continue
        entries.append(entry)
        for mid in entry.data.get("message_ids", ()):
            if isinstance(mid, str) and mid not in seen:
                seen.add(mid)
                message_ids.append(mid)
    return tuple(entries), tuple(message_ids)


def _evaluate_reserved_record(
    aid: str,
    state: _InboxRecordState | None,
    cached_state: _InboxRecordState | None,
    *,
    session_id: str,
    completed_ids: frozenset[str],
) -> Literal["ready", "finish_done", "revoked"]:
    """Validate one reserved inbox assignment without mutating state."""
    if state is None:
        if aid in completed_ids:
            return "finish_done"
        detail = (
            f"reserved assignment {aid} is missing from project inbox"
            if cached_state is None
            else f"reserved assignment {aid} disappeared before execution"
        )
        raise _InboxIntegrityError(detail)
    if state.status == "done":
        if state.record.get("claimer_session") != session_id:
            raise _InboxIntegrityError(
                f"reserved assignment {aid} was completed by another session"
            )
        return "finish_done"
    if state.status == "claimed" and state.record.get("claimer_session") != session_id:
        raise _InboxIntegrityError(f"reserved assignment {aid} is claimed by another session")
    if aid in completed_ids:
        return "finish_done"
    return "ready" if state.trusted else "revoked"


def _verify_relay_trust_locked(
    metadata: SessionMetadata,
    *,
    project_id: str,
    session_id: str,
    states_by_id: Mapping[str, _InboxRecordState],
    ids: Sequence[str],
    relay_senders_enabled: bool,
) -> tuple[str, ...]:
    """Revalidate exact zeta-559 relay sender trust under a held session metadata lock."""
    if not relay_senders_enabled:
        return tuple(ids)
    if metadata.project_id != project_id or metadata.parent_session_id is not None:
        return tuple(ids)
    allowed_senders = metadata.relay_assignment_senders
    revoked: list[str] = []
    for aid in ids:
        record = states_by_id[aid].record
        sender = record.get("from")
        sender_address = sender.get("project") if isinstance(sender, dict) else None
        trusted = (
            record.get("origin") == RELAY_ORIGIN
            and record.get("to_project") == project_id
            and record.get("to_session") == session_id
            and type(sender_address) is str
            and sender_address in allowed_senders
        )
        if not trusted:
            revoked.append(aid)
    return tuple(revoked)


def _classify_pre_dispatch_refusal(
    error_code: str | None,
    *,
    no_provider_request_started: bool,
    dispatch_unchanged: bool,
) -> _TurnClassification | None:
    if not no_provider_request_started or error_code is None:
        return None
    if error_code == "session_tree_budget_capacity_reserved":
        return _TurnClassification("refused", error_code, "ledger_capacity")
    if error_code == "session_tree_budget_exhausted":
        return _TurnClassification("refused", error_code, "token_limit")
    if error_code in _PROVIDER_UNAVAILABLE_CODES and dispatch_unchanged:
        return _TurnClassification("refused", error_code, "provider_unavailable")
    return None


def _classify_turn_result(
    observation: _TurnObservation,
    *,
    completed_ids: frozenset[str],
    started_ids: tuple[str, ...],
    cancelled_ordinarily: bool,
    unhandled_error: BaseException | None,
    dispatch_before: int,
    dispatch_after: int,
) -> _TurnClassification:
    """Classify one started turn into completed, pre-dispatch refusal, or outcome_unknown."""
    if cancelled_ordinarily:
        return _TurnClassification("canceled", "turn_canceled", "outcome_unknown")
    if unhandled_error is not None:
        return _TurnClassification("failed", "runtime_error", "outcome_unknown")
    if observation.completed_cleanly and all(aid in completed_ids for aid in started_ids):
        return _TurnClassification("completed", None, None)

    error_code = (
        _closed_error_code(observation.first_error)
        if observation.first_error is not None
        else None
    )
    no_provider_request_started = (
        observation.turn_count <= 1
        and not observation.provider_progressed
        and not observation.tool_started
    )
    pre_dispatch = _classify_pre_dispatch_refusal(
        error_code,
        no_provider_request_started=no_provider_request_started,
        dispatch_unchanged=dispatch_after == dispatch_before,
    )
    if pre_dispatch is not None:
        return pre_dispatch
    if error_code == "session_tree_budget_capacity_reserved":
        return _TurnClassification("refused", error_code, "outcome_unknown")
    if error_code is None and observation.completed_cleanly:
        return _TurnClassification("failed", "turn_incomplete", "outcome_unknown")
    return _TurnClassification("failed", error_code or "runtime_error", "outcome_unknown")


def _turn_failure_cause(
    observation: _TurnObservation,
    classification: _TurnClassification,
    *,
    degraded_cause: ProviderCause | None,
) -> ProviderCause | None:
    """Return the typed provider cause of a failed turn, or None for every non-provider ending."""
    error = observation.first_error
    if (
        error is None
        or classification.outcome == "canceled"
        or classification.refusal_reason not in {"provider_unavailable", "outcome_unknown"}
        or error.code.startswith("session_tree_budget")
    ):
        return None
    if error.code in _PROVIDER_UNAVAILABLE_CODES:
        return degraded_cause
    return provider_failure_cause(error, resets_at=observation.limit_resets_at)


def _limit_reset(data: Mapping[str, Any]) -> datetime | None:
    reset = data.get("resets_at")
    if data.get("reset_known") is not True or not isinstance(reset, str):
        return None
    with suppress(ValueError):
        return datetime.fromisoformat(reset)
    return None


def _scan_new_trusted_assignments_sync(
    inbox: ProjectInbox,
    project_id: str,
    session_id: str,
) -> tuple[_TrustedCandidate, ...]:
    """Scan new inbox records off-loop and return locked zeta-559 trusted relay assignments in stable order."""
    target = inbox._resolve_project(project_id)
    inbox._ensure_directories(target.project_id)
    invalid: list[dict[str, str]] = []
    with inbox._directories(target.project_id, create=True) as dirs:
        inbox._recover_stale(
            *dirs[:3], bodies_fd=dirs[3], inbox_fd=dirs[5], invalid=invalid
        )
        records = inbox._read_directory(
            dirs[0], dirs[3], status="new", invalid=invalid, resolve_body=False
        )
    # Lock order: release inbox lock before acquiring session metadata locks via decorate().
    delegations = inbox._delegations(target.project_id)
    candidates: list[_TrustedCandidate] = []
    for record in records:
        if record.get("origin") != RELAY_ORIGIN or record.get("to_session") != session_id:
            continue
        decorated = decorate(
            inbox.registry, target.project_id, record, delegations, inbox.sessions_root
        )
        if decorated.get("origin") != RELAY_ORIGIN or not is_trusted(decorated):
            continue
        sender = decorated["from"]
        created_at = str(decorated["created_at"])
        candidates.append(
            _TrustedCandidate(
                message_id=str(decorated["id"]),
                sender_address=str(sender["project"]),
                sender_session=str(sender["session"]),
                created_at=created_at,
                created_ns=timestamp_ns(created_at),
            )
        )
    candidates.sort(key=lambda item: (item.created_ns, item.message_id))
    return tuple(candidates)


def _inspect_inbox_record_sync(
    inbox: ProjectInbox,
    project_id: str,
    assignment_id: str,
    *,
    recover_stale: bool = False,
) -> _InboxRecordState | None:
    if recover_stale:
        target = inbox._resolve_project(project_id)
        inbox._ensure_directories(target.project_id)
        invalid: list[dict[str, str]] = []
        with inbox._directories(target.project_id, create=True) as dirs:
            inbox._recover_stale(
                *dirs[:3], bodies_fd=dirs[3], inbox_fd=dirs[5], invalid=invalid
            )
    return _inspect_inbox_records_sync(inbox, project_id, (assignment_id,)).get(assignment_id)


def _inspect_inbox_records_sync(
    inbox: ProjectInbox,
    project_id: str,
    assignment_ids: Sequence[str],
) -> dict[str, _InboxRecordState]:
    """Read many records under one inbox lock; ids that are gone are absent."""
    found = inbox.messages(project_id, assignment_ids, resolve_body=False)
    # Lock order: the inbox lock is released before decorate() takes session metadata locks.
    states: dict[str, _InboxRecordState] = {}
    for aid, (status, record) in found.items():
        decorated = inbox.decorate(project_id, record)
        states[aid] = _InboxRecordState(
            status=status,  # type: ignore[arg-type]
            record=decorated,
            trusted=decorated.get("origin") == RELAY_ORIGIN and is_trusted(decorated),
        )
    return states


class ResidentExecutionOwner:
    """Internal coordinator for trusted-assignment admission, start barrier, and reconciliation."""

    def __init__(
        self,
        session: ResidentSession,
        *,
        poll_interval: float = _POLL_INTERVAL_SECONDS,
    ) -> None:
        self._session = session
        self._wake_event = asyncio.Event()
        # S1 keeps the resident period; the pace only adds the cooldown after a
        # degraded pass, so its own failing writes cannot wake it in a loop.
        self._pace = PollPace(poll_interval)
        self._pass_degraded = False
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._supervisor_task: asyncio.Task[None] | None = None
        self._started_reconciliation_done = False
        self._stalled_assignments: dict[str, WakeInputs] = {}
        self._wake_account: tuple[str, str | None, int] | None = None
        # Trusted assignments the last admission batch deferred for ledger capacity (health only).
        self.deferred_assignments = 0

    def _inbox(self) -> ProjectInbox:
        scanner = getattr(self._session.loop, "_inbox_scanner", None)
        if scanner is not None:
            return scanner.inbox
        registry = self._session._manager.project_registry
        assert registry is not None
        return ProjectInbox(registry, sessions_root=self._session._home / "sessions")

    def _stopping(self) -> bool:
        return self._session._shutdown_latched or self._session._admission_closed

    @property
    def idle_event(self) -> asyncio.Event:
        return self._idle_event

    def wake(self) -> None:
        if self._stopping():
            return
        if self._supervisor_task is not None and not self._supervisor_task.done():
            self._idle_event.clear()
        self._wake_event.set()

    def start(self) -> None:
        if self._supervisor_task is not None or self._session._shutdown_latched:
            return
        self._idle_event.clear()
        self._wake_event.set()
        self._supervisor_task = asyncio.create_task(self._supervisor_loop())

    async def stop(self) -> None:
        task = self._supervisor_task
        self._supervisor_task = None
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        self._idle_event.set()

    async def reconcile_startup(self) -> None:
        """Perform one bounded reconciliation pass over pre-existing records before new admission."""
        if self._stopping():
            return
        try:
            records = await self._session.budget.resident_reconciliation()
        except BudgetError:
            self._session._fail_runtime_budget()
            raise
        if not records:
            self._started_reconciliation_done = True
            return

        ordered = await self._order_reconciliation_records(records)
        relay_send_blocked = False
        for offset in range(0, len(ordered), _TERMINAL_BATCH_SIZE):
            if self._stopping():
                return
            work: dict[str, ReplyIntent | RelayEnvelope] = {}
            finished: list[str] = []
            for rec, state in ordered[offset : offset + _TERMINAL_BATCH_SIZE]:
                aid = rec.assignment_id
                if rec.state == "started":
                    # No failure data survives a crash, so a recovered row has no cause.
                    envelope = self._started_terminal_envelope(aid, state, None, "outcome_unknown")
                    if envelope is None:
                        finished.append(aid)
                    else:
                        work[aid] = envelope
                elif (intent := rec.reply_intent()) is not None:
                    work[aid] = intent
            if finished:
                await self._finish_and_ack(finished)
            relay_send_blocked = await self._publish_and_reconcile_terminal(
                work, "outcome_unknown", relay_send_blocked=relay_send_blocked
            )
        self._started_reconciliation_done = True

    async def _order_reconciliation_records(
        self, records: tuple[ResidentReconciliation, ...]
    ) -> list[tuple[ResidentReconciliation, _InboxRecordState | None]]:
        states = await asyncio.to_thread(
            _inspect_inbox_records_sync,
            self._inbox(),
            self._session.project_id,
            [rec.assignment_id for rec in records],
        )
        inspected: list[tuple[int, str, ResidentReconciliation, _InboxRecordState | None]] = []
        for rec in records:
            state = states.get(rec.assignment_id)
            order_ns = self._reconciliation_order_ns(rec, state)
            inspected.append((order_ns, rec.assignment_id, rec, state))
        inspected.sort(key=lambda item: (item[0], item[1]))
        return [(rec, state) for _, _, rec, state in inspected]

    @staticmethod
    def _reconciliation_order_ns(
        rec: ResidentReconciliation, state: _InboxRecordState | None
    ) -> int:
        if state is not None:
            return state.created_ns
        fallback_ts = rec.reserved_at or rec.reply_intent_at or ""
        if not fallback_ts:
            return 0
        with suppress(Exception):
            return timestamp_ns(fallback_ts)
        return 0

    def _started_terminal_envelope(
        self,
        aid: str,
        state: _InboxRecordState | None,
        cached_state: _InboxRecordState | None,
        reason: ResidentReplyReason,
        cause: ProviderCause | None = None,
    ) -> RelayEnvelope | None:
        if state is not None and state.status == "done":
            if state.record.get("claimer_session") != self._session.session_id:
                raise _InboxIntegrityError(f"assignment {aid} was completed by another session")
            return None
        if aid in self._session.loop.store.delivery_fold.completed_inbox_message_ids:
            return None
        resolved = state if state is not None else cached_state
        if resolved is None:
            raise _InboxIntegrityError(f"started assignment {aid} is missing from project inbox")
        if resolved.status == "claimed" and resolved.record.get("claimer_session") != self._session.session_id:
            raise _InboxIntegrityError(f"started assignment {aid} is claimed by another session")
        return resolved.envelope(aid, reason, cause)

    async def _publish_and_reconcile_terminal(
        self,
        work: Mapping[str, ReplyIntent | RelayEnvelope],
        reason: ResidentReplyReason,
        *,
        relay_send_blocked: bool = False,
    ) -> bool:
        if self._stopping() or not work:
            return relay_send_blocked
        envelopes = {aid: value for aid, value in work.items() if isinstance(value, RelayEnvelope)}
        staged = {}
        if envelopes:
            try:
                staged = await self._session.budget.stage_terminal_replies(reason, envelopes)
            except BudgetError:
                self._session._fail_runtime_budget()
                raise
            await self._ack_stale_inbox_notifications(set(staged))
        intents = tuple(value if isinstance(value, ReplyIntent) else staged[aid] for aid, value in work.items())
        relay_send_blocked, _ = await self._reconcile_terminal_batch(
            intents, relay_send_blocked=relay_send_blocked
        )
        return relay_send_blocked

    async def _reconcile_terminal_batch(
        self,
        intents: Sequence[ReplyIntent],
        *,
        relay_send_blocked: bool = False,
    ) -> tuple[bool, bool]:
        if self._stopping() or not intents:
            return relay_send_blocked, False
        inbox = self._inbox()
        session = self._session
        # Keep the first occurrence, including its position in relay order.
        unique: dict[str, ReplyIntent] = {}
        for intent in intents:
            unique.setdefault(intent.assignment_id, intent)
        outcomes = {aid: intent.body_code for aid, intent in unique.items()}
        try:
            done = await run_must_complete_thread_call(
                lambda: inbox.claim_resident_replies(session.project_id, session.session_id, outcomes)
            )
        except InboxBusyError:
            self._mark_inbox_degraded()
            return True, False
        except InboxError as exc:
            raise _InboxIntegrityError(str(exc)) from exc

        accepted: list[str] = []
        ready: dict[str, str] = {}
        for aid, intent in unique.items():
            if self._stopping():
                break
            if intent.relay_accepted_at is None:
                if aid not in done:
                    if relay_send_blocked:
                        continue
                    if not await self._dispatch_reply_intent(intent):
                        relay_send_blocked = True
                        continue
                accepted.append(aid)
            ready[aid] = intent.body_code

        # Until acceptance commits, a crash can replay the immutable relay IDs.
        # Afterward, the inbox batch is local-only, even if no done row survived.
        if accepted:
            try:
                await session.budget.mark_replies_accepted(accepted)
            except BudgetError:
                session._fail_runtime_budget()
                raise

        progressed = bool(accepted)
        if ready:
            try:
                await run_must_complete_thread_call(
                    lambda: inbox.complete_resident_replies(
                        session.project_id, session.session_id, ready
                    )
                )
            except InboxBusyError:
                self._mark_inbox_degraded()
            except InboxError as exc:
                raise _InboxIntegrityError(str(exc)) from exc
            else:
                await self._finish_and_ack(ready)
                self._clear_inbox_degraded()
                progressed = True
        return relay_send_blocked, progressed

    async def _dispatch_reply_intent(self, intent: ReplyIntent) -> bool:
        if not self._relay_is_live():
            self._session._refresh_health()
            return False
        sent_ok = await self._send_terminal_reply(intent)
        self._session._set_relay_send_degraded(not sent_ok)
        return sent_ok

    def _relay_is_live(self) -> bool:
        relay_status = self._session.loop.relay_status()
        return relay_status is not None and relay_status.get("state") == "live"

    async def _send_terminal_reply(self, intent: ReplyIntent) -> bool:
        if self._session._shutdown_latched:
            return False
        try:
            sent = await self._session.loop.relay_bridge.send(
                intent.to,
                intent.kind,
                intent.title,
                intent.body,
                in_reply_to=intent.in_reply_to,
                message_id=intent.reply_id,
                reply_cause=intent.cause,
            )
        except _RELAY_TRANSIENT_ERRORS:
            return False
        return sent.get("id") == intent.reply_id

    async def _supervisor_loop(self) -> None:
        try:
            while not self._stopping():
                # Keep one live snapshot for the entire run of productive passes.
                # A wake or a pass that made progress is not a quiet boundary.
                with self._session._health_publisher.defer():
                    while True:
                        self._wake_event.clear()
                        self._idle_event.clear()
                        self._pass_degraded = False
                        progressed, fatal = await self._run_pass_guarded()
                        if fatal or self._stopping():
                            return
                        # A degraded pass never re-runs at once, even when woken
                        # (its own inbox writes may have woken it): cool down.
                        if not progressed and (
                            self._pass_degraded or not self._wake_event.is_set()
                        ):
                            break
                await self._wait_for_wake()
        finally:
            self._idle_event.set()

    async def _run_pass_guarded(self) -> tuple[bool, bool]:
        try:
            return await self._run_pass(), False
        except asyncio.CancelledError:
            raise
        except BudgetError:
            self._session._fail_runtime_budget()
            return False, True
        except _InboxIntegrityError:
            self._session._fail_runtime_inbox_integrity()
            return False, True
        except (InboxError, ProjectRegistryError, OSError):
            self._mark_inbox_degraded()
            return False, False

    async def _wait_for_wake(self) -> None:
        self._pace.passed(found=False, retry=False, failed=self._pass_degraded)
        self._idle_event.set()
        await self._pace.wait(self._wake_event, None)

    async def _run_pass(self) -> bool:
        if self._stopping():
            return False

        records = await self._session.budget.resident_reconciliation()
        self._stalled_assignments = {
            rec.assignment_id: self._stalled_assignments[rec.assignment_id]
            for rec in records
            if rec.state == "reserved" and rec.assignment_id in self._stalled_assignments
        }
        try:
            if records:
                ordered = await self._order_reconciliation_records(records)
                if await self._drain_terminal_records(ordered):
                    return True
                if self._stopping():
                    return False
                if await self._drain_reserved_records(ordered):
                    return True

            if await self._scan_and_admit():
                return True
        except (InboxError, ProjectRegistryError, OSError):
            # Inbox recovery/admission and fleet input have different owners.
            # The regular dispatch barrier still checks any selected inbox items.
            self._mark_inbox_degraded()
        if self._stopping():
            return False
        loop = self._session.loop
        flow = loop.step_delivery
        # Fleet is an information-only wake, not an assignment reservation,
        # charge or reply. Use the same account hold gate as other root wakes.
        if (
            flow is not None and flow.has_pending_edge
            and any(entry.data.get("kind") == FLEET_NOTIFICATION_KIND
                    for entry in loop.store.delivery_fold.active_notifications.values())
            and loop.schedule_notification_turn()
        ):
            return await self._execute_notification_turn(_TurnBarrierState(), fleet_only=True)
        return False

    async def _drain_terminal_records(
        self, ordered: list[tuple[ResidentReconciliation, _InboxRecordState | None]]
    ) -> bool:
        """Drain relay_accepted locally first, then reply_intent when relay is live."""
        if await self._drain_reconciliation_state(
            ordered, target_state="relay_accepted"
        ):
            return True
        if self._stopping() or not self._relay_is_live():
            return False
        return await self._drain_reconciliation_state(
            ordered, target_state="reply_intent"
        )

    async def _drain_reconciliation_state(
        self,
        ordered: list[tuple[ResidentReconciliation, _InboxRecordState | None]],
        *,
        target_state: Literal["relay_accepted", "reply_intent"],
    ) -> bool:
        records = [rec for rec, _ in ordered if rec.state == target_state]
        progressed = False
        for offset in range(0, len(records), _TERMINAL_BATCH_SIZE):
            if self._stopping():
                break
            blocked, batch_progressed = await self._reconcile_terminal_batch(
                self._reply_intents(records[offset : offset + _TERMINAL_BATCH_SIZE])
            )
            progressed |= batch_progressed
            if blocked:
                break
        return progressed

    async def _drain_reserved_records(
        self, ordered: list[tuple[ResidentReconciliation, _InboxRecordState | None]]
    ) -> bool:
        for rec, state in ordered:
            if self._stopping():
                return False
            if rec.state != "reserved":
                continue
            if await self._process_reserved(rec, state):
                return True
        return False

    async def _scan_and_admit(self) -> bool:
        if self._stopping():
            return False
        inbox = self._inbox()
        candidates = await asyncio.to_thread(
            _scan_new_trusted_assignments_sync,
            inbox,
            self._session.project_id,
            self._session.session_id,
        )
        self._clear_inbox_degraded()
        completed = self._session.loop.store.delivery_fold.completed_inbox_message_ids
        in_flight = self._session.loop._inbox_delivery_in_flight or ()
        filtered = [
            item
            for item in candidates
            if item.message_id not in completed and item.message_id not in in_flight
        ]
        if not filtered:
            if self.deferred_assignments:
                self.deferred_assignments = 0
                self._session._refresh_health()
            return False
        ids = [item.message_id for item in filtered]
        refusal_envelopes = {
            item.message_id: item.refusal_envelope("assignment_limit")
            for item in filtered
        }
        batch = await self._session.budget.admit_assignments(
            ids, refusal_envelopes=refusal_envelopes
        )
        deferred = sum(item.status == "capacity_deferred" for item in batch.items)
        if deferred != self.deferred_assignments:
            self.deferred_assignments = deferred
            self._session._refresh_health()
        return any(item.status in {"admitted", "limit_refused"} for item in batch.items)

    async def _process_reserved(
        self,
        rec: ResidentReconciliation,
        cached_state: _InboxRecordState | None,
    ) -> bool:
        aid = rec.assignment_id
        decision, state = await self._preflight_reserved(aid, cached_state)
        if decision == "progressed":
            return True
        if decision != "run" or state is None or self._stopping():
            return False

        loop = self._session.loop
        flow = await loop._ensure_step_delivery()
        if self._stalled_assignments.get(aid) == flow.wake_inputs():
            return False

        # Publish ordinary durable inbox notification (deduped if already present from prior boot).
        await self._publish_reserved_notification(aid, state)
        if self._stopping():
            return False

        if not loop.schedule_notification_turn():
            return False
        self._stalled_assignments.pop(aid, None)
        self._session._set_inbox_turn_state("scheduled")
        barrier_state = _TurnBarrierState()
        attempted = flow.wake_inputs()
        progressed = await self._execute_notification_turn(barrier_state)
        # A changed receipt or rejected authority proof is not a stalled attempt.
        if (
            not progressed and attempted and attempted == flow.wake_inputs()
            and not barrier_state.revoked_ids and not loop.notification_gated and not self._stopping()
        ):
            self._stalled_assignments[aid] = attempted
        return progressed

    async def _preflight_reserved(
        self,
        aid: str,
        cached_state: _InboxRecordState | None,
    ) -> tuple[Literal["run", "progressed", "skip"], _InboxRecordState | None]:
        """Validate reserved record, pre-barrier token exhaustion, and lazy provider readiness."""
        state = await asyncio.to_thread(
            _inspect_inbox_record_sync,
            self._inbox(),
            self._session.project_id,
            aid,
        )
        completed_ids = self._session.loop.store.delivery_fold.completed_inbox_message_ids
        verdict = _evaluate_reserved_record(
            aid,
            state,
            cached_state,
            session_id=self._session.session_id,
            completed_ids=completed_ids,
        )
        if verdict == "finish_done":
            await self._mark_started((aid,))
            await self._finish_and_ack((aid,))
            return "progressed", None
        if verdict == "revoked" or state is None:
            self._stalled_assignments.pop(aid, None)
            await self._ack_stale_inbox_notifications({aid})
            return "skip", None

        # Pre-barrier token exhaustion check (never crosses `started`, zero provider calls).
        snapshot = await self._session.verify_budget_integrity()
        if snapshot.used.tokens >= snapshot.limits.tokens:
            await self._publish_and_reconcile_terminal(
                {aid: state.envelope(aid, "token_limit")}, "token_limit"
            )
            return "progressed", None

        # Pre-barrier lazy off-loop provider/credential resolution (never crosses `started`).
        owner = self._session.backend_owner
        resolution = await owner.prepare_for_turn()
        context = owner.active_account_context
        account = (
            (owner.model, context.active_provider, context.switch_sequence)
            if context is not None else (owner.model, None, 0)
        )
        if account != self._wake_account or not resolution.ready:
            self._stalled_assignments.clear()
            self._wake_account = account
        if not resolution.ready:
            await self._publish_and_reconcile_terminal(
                {aid: state.envelope(aid, "provider_unavailable", resolution.cause)}, "provider_unavailable"
            )
            return "progressed", None

        return "run", state

    async def _publish_reserved_notification(
        self, assignment_id: str, state: _InboxRecordState
    ) -> None:
        flow = await self._session.loop._ensure_step_delivery()
        await flow.produce(
            NotificationInput(
                "inbox",
                {
                    "project_id": self._session.project_id,
                    "message_ids": [assignment_id],
                    "message_senders": [
                        {
                            "message_id": assignment_id,
                            "sender": {
                                "project": state.sender_address,
                                "session": state.sender_session,
                            },
                        }
                    ],
                    "description": "project inbox",
                    "status": "new",
                    "text": NEUTRAL_INBOX_TEXT,
                },
                dedupe_key=self._session.project_id,
            )
        )
        if not flow.has_pending_edge:
            flow.wake("notification")

    async def _admit_dispatch_barrier(
        self,
        prepared: PreparedRequest,
        flow: StepDeliveryFlow,
        barrier_state: _TurnBarrierState,
    ) -> bool:
        """Final pre-dispatch barrier: admit only staged receipt assignments under locked authority proof."""
        if self._stopping():
            return False
        try:
            return await self._admit_dispatch_barrier_inner(prepared, flow, barrier_state)
        except (BudgetError, _InboxIntegrityError) as exc:
            barrier_state.fatal_error = exc
            return False
        except (InboxError, ProjectRegistryError, OSError) as exc:
            barrier_state.transient_error = exc
            return False

    async def _admit_dispatch_barrier_inner(
        self,
        prepared: PreparedRequest,
        flow: StepDeliveryFlow,
        barrier_state: _TurnBarrierState,
    ) -> bool:
        selected_entries, selected_ids = _extract_selected_inbox_entries(prepared, flow)
        pending_ids = tuple(
            mid for mid in selected_ids if mid not in barrier_state.started_set
        )
        if not pending_ids:
            if barrier_state.started_set:
                return True
            # Only explicit fleet input can open this non-assignment path.
            # A selected inbox record must always pass the assignment barrier.
            is_fleet_wake = prepared.prompt_id is None and not selected_entries and any(
                entry.id in prepared.notification_ids and entry.data.get("kind") == FLEET_NOTIFICATION_KIND
                for entry in flow.active_publications.notifications
            )
            if not (barrier_state.fleet_started or is_fleet_wake) or self._stopping():
                return False
            snapshot = await self._session.verify_budget_integrity()
            if snapshot.limits.tokens is not None and snapshot.used.tokens >= snapshot.limits.tokens:
                return False
            if not barrier_state.fleet_started:
                resolution = await self._session.backend_owner.prepare_for_turn()
                if not resolution.ready or self._stopping():
                    return False
                barrier_state.fleet_started = True
            return True

        candidates = await self._validate_barrier_candidates(pending_ids)
        await self._finish_already_done_barrier_ids(candidates.already_done_ids, barrier_state)
        if candidates.blocked_ids:
            barrier_state.revoked_ids.update(candidates.revoked_ids)
            if candidates.starting_ids:
                barrier_state.retry_pass = True
            await self._ack_matching_entries(selected_entries, candidates.blocked_ids)
            return False
        if not candidates.starting_ids:
            await self._ack_notification_entries(selected_entries)
            return False
        if self._stopping():
            return False

        snapshot = await self._session.verify_budget_integrity()
        if snapshot.used.tokens >= snapshot.limits.tokens:
            barrier_state.retry_pass = True
            return False

        admitted, revoked = await self._commit_started_with_authority_proof(
            candidates.starting_ids, candidates.states
        )
        if not admitted:
            if revoked:
                barrier_state.revoked_ids.update(revoked)
                await self._ack_matching_entries(selected_entries, frozenset(revoked))
            return False

        first_start = not barrier_state.started_set
        barrier_state.record_started(candidates.starting_ids, candidates.states)
        if first_start:
            self._session._begin_turn_tracking()
        return True

    async def _finish_already_done_barrier_ids(
        self, ids: tuple[str, ...], barrier_state: _TurnBarrierState
    ) -> None:
        if not ids:
            return
        await self._mark_started(ids)
        await self._finish_assignments(ids)
        barrier_state.completed_existing = True

    async def _validate_barrier_candidates(
        self, pending_ids: tuple[str, ...]
    ) -> _BarrierCandidates:
        reconciliation = await self._session.budget.resident_reconciliation()
        reserved_ids = {row.assignment_id for row in reconciliation if row.state == "reserved"}
        completed_ids = self._session.loop.store.delivery_fold.completed_inbox_message_ids
        inbox = self._inbox()
        starting: list[str] = []
        states: dict[str, _InboxRecordState] = {}
        already_done: list[str] = []
        blocked: set[str] = set()
        revoked: set[str] = set()

        for mid in pending_ids:
            state = await asyncio.to_thread(
                _inspect_inbox_record_sync, inbox, self._session.project_id, mid
            )
            if mid not in reserved_ids:
                done_by_us = (
                    mid in completed_ids
                    or (
                        state is not None
                        and state.status == "done"
                        and state.record.get("claimer_session") == self._session.session_id
                    )
                )
                if not done_by_us:
                    blocked.add(mid)
                continue
            verdict = _evaluate_reserved_record(
                mid,
                state,
                None,
                session_id=self._session.session_id,
                completed_ids=completed_ids,
            )
            if verdict == "finish_done":
                already_done.append(mid)
            elif verdict == "revoked" or state is None:
                blocked.add(mid)
                revoked.add(mid)
            else:
                starting.append(mid)
                states[mid] = state

        return _BarrierCandidates(
            starting_ids=tuple(starting),
            states=states,
            already_done_ids=tuple(already_done),
            blocked_ids=frozenset(blocked),
            revoked_ids=frozenset(revoked),
        )

    async def _commit_started_with_authority_proof(
        self,
        starting_ids: tuple[str, ...],
        states: Mapping[str, _InboxRecordState],
    ) -> tuple[bool, tuple[str, ...]]:
        """Hold session metadata lock across authority revalidation and reserved->started commit."""
        loop = self._session.loop
        relay_meta_lock = getattr(loop, "_relay_metadata_lock", None)
        manager = self._session._manager
        session_id = self._session.session_id
        project_id = self._session.project_id
        registry = manager.project_registry
        relay_senders_enabled = registry is not None and feature_enabled(
            registry.observed_storage_epoch, StorageFeature.RELAY_ASSIGNMENT_SENDERS
        )

        @contextmanager
        def _authority_guard() -> Iterator[None]:
            try:
                lock_cm = manager._metadata_lock(session_id)
                directory_fd = lock_cm.__enter__()
            except (SessionError, OSError) as exc:
                raise _AuthorityRevokedError(starting_ids) from exc
            try:
                assert directory_fd is not None
                try:
                    metadata = manager._read(session_id, directory_fd=directory_fd)
                except (SessionError, OSError) as exc:
                    raise _AuthorityRevokedError(starting_ids) from exc
                revoked = _verify_relay_trust_locked(
                    metadata,
                    project_id=project_id,
                    session_id=session_id,
                    states_by_id=states,
                    ids=starting_ids,
                    relay_senders_enabled=relay_senders_enabled,
                )
                if revoked:
                    raise _AuthorityRevokedError(revoked)
                yield
            finally:
                lock_cm.__exit__(None, None, None)

        async def _run_commit() -> tuple[bool, tuple[str, ...]]:
            if self._stopping():
                return False, ()
            try:
                await self._mark_started(starting_ids, authority_guard=_authority_guard)
            except _AuthorityRevokedError as exc:
                return False, exc.revoked_ids
            return True, ()

        if relay_meta_lock is not None:
            async with relay_meta_lock:
                return await _run_commit()
        return await _run_commit()

    async def _execute_notification_turn(
        self, barrier_state: _TurnBarrierState, *, fleet_only: bool = False
    ) -> bool:
        loop = self._session.loop
        dispatch_before = self._session.backend_owner.dispatch_count
        observation = _TurnObservation()

        async def before_dispatch(
            prepared: PreparedRequest, flow: StepDeliveryFlow
        ) -> bool:
            if fleet_only:
                fleet_ids = {
                    entry.id for entry in flow.active_publications.notifications
                    if entry.data.get("kind") == FLEET_NOTIFICATION_KIND
                }
                if prepared.prompt_id is not None or not fleet_ids.issuperset(prepared.notification_ids):
                    return False
            return await self._admit_dispatch_barrier(prepared, flow, barrier_state)

        turn_task = asyncio.create_task(
            self._consume_notification_turn(loop, observation, before_dispatch, fleet_only=fleet_only)
        )
        cancelled_ordinarily, unhandled_error = await self._run_turn_task(
            turn_task, barrier_state
        )

        if barrier_state.fatal_error is not None:
            raise barrier_state.fatal_error
        if barrier_state.transient_error is not None:
            raise barrier_state.transient_error

        # Shutdown deferral: retain `started` on disk; never initiate terminal send after latch.
        if self._session._shutdown_latched:
            if barrier_state.started_set:
                self._session._finish_turn_tracking(outcome="interrupted", error_code=None)
            return False

        started_ids = tuple(barrier_state.started_ids)
        if not started_ids:
            return barrier_state.completed_existing or barrier_state.retry_pass

        # Verify live budget storage first so a lost/corrupted ledger always fails closed (exit 70).
        await self._session.verify_budget_integrity()

        classification = _classify_turn_result(
            observation,
            completed_ids=loop.store.delivery_fold.completed_inbox_message_ids,
            started_ids=started_ids,
            cancelled_ordinarily=cancelled_ordinarily,
            unhandled_error=unhandled_error,
            dispatch_before=dispatch_before,
            dispatch_after=self._session.backend_owner.dispatch_count,
        )
        if classification.refusal_reason is None:
            await self._finish_assignments(started_ids)
        else:
            await self._settle_started_assignments(
                started_ids,
                barrier_state.states_by_id,
                fallback_reason=classification.refusal_reason,
                cause=None if unhandled_error is not None else _turn_failure_cause(
                    observation, classification,
                    degraded_cause=self._session.backend_owner.provider_cause,
                ),
            )
        self._session._finish_turn_tracking(
            outcome=classification.outcome,
            error_code=classification.error_code,
        )
        return True

    async def _consume_notification_turn(
        self,
        loop: Any,
        observation: _TurnObservation,
        before_dispatch: Any,
        *,
        fleet_only: bool,
    ) -> _TurnObservation:
        async for event in loop.run_notification_turn(before_dispatch=before_dispatch, fleet_only=fleet_only):
            if event.type is StreamEventType.TURN_START:
                observation.turn_count += 1
            elif event.type in {
                StreamEventType.MESSAGE_START,
                StreamEventType.MESSAGE_UPDATE,
                StreamEventType.MESSAGE_END,
            }:
                observation.provider_progressed = True
            elif event.type is StreamEventType.TOOL_EXECUTION_START:
                observation.tool_started = True
            elif event.type is StreamEventType.ACCOUNT_LIMIT:
                observation.limit_resets_at = _limit_reset(event.data)
            elif event.type is StreamEventType.ERROR:
                if observation.first_error is None:
                    observation.first_error = event.error
            elif event.type is StreamEventType.AGENT_END:
                observation.completed_cleanly = (
                    observation.first_error is None and not loop._abort_admitted
                )
        return observation

    def _finish_tracking_if_started(
        self,
        barrier_state: _TurnBarrierState,
        *,
        outcome: str,
        error_code: str | None,
    ) -> None:
        if barrier_state.started_set:
            self._session._finish_turn_tracking(outcome=outcome, error_code=error_code)

    async def _run_turn_task(
        self,
        turn_task: asyncio.Task[_TurnObservation],
        barrier_state: _TurnBarrierState,
    ) -> tuple[bool, BaseException | None]:
        self._session._notification_task = turn_task
        cancelled_ordinarily = False
        unhandled_error: BaseException | None = None
        try:
            await turn_task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if self._session._shutdown_latched or (current is not None and current.cancelling()):
                self._finish_tracking_if_started(
                    barrier_state, outcome="interrupted", error_code=None
                )
                raise
            cancelled_ordinarily = True
        except BudgetError:
            self._session._fail_runtime_budget()
            self._finish_tracking_if_started(
                barrier_state, outcome="failed", error_code="assignment_budget_unreadable"
            )
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            unhandled_error = exc
        finally:
            if self._session._notification_task is turn_task:
                self._session._notification_task = None
            if not self._session._shutdown_latched:
                self._session._set_inbox_turn_state("idle")
        return cancelled_ordinarily, unhandled_error

    async def _settle_started_assignments(
        self,
        turn_ids: tuple[str, ...],
        states_by_id: dict[str, _InboxRecordState],
        *,
        fallback_reason: ResidentReplyReason,
        cause: ProviderCause | None,
    ) -> None:
        relay_send_blocked = False
        inbox = self._inbox()
        for offset in range(0, len(turn_ids), _TERMINAL_BATCH_SIZE):
            if self._stopping():
                return
            work: dict[str, ReplyIntent | RelayEnvelope] = {}
            finished: list[str] = []
            for aid in turn_ids[offset : offset + _TERMINAL_BATCH_SIZE]:
                state = await asyncio.to_thread(
                    _inspect_inbox_record_sync, inbox, self._session.project_id, aid
                )
                envelope = self._started_terminal_envelope(
                    aid, state, states_by_id.get(aid), fallback_reason, cause
                )
                if envelope is None:
                    finished.append(aid)
                else:
                    work[aid] = envelope
            if self._stopping():
                return
            if finished:
                await self._finish_and_ack(finished)
            relay_send_blocked = await self._publish_and_reconcile_terminal(
                work, fallback_reason, relay_send_blocked=relay_send_blocked
            )

    async def _finish_and_ack(self, assignment_ids: Iterable[str]) -> None:
        ids = tuple(assignment_ids)
        await self._finish_assignments(ids)
        await self._ack_stale_inbox_notifications(set(ids))

    async def _ack_notification_entries(
        self, entries: Sequence[ConversationEntry]
    ) -> None:
        active = self._session.loop.store.delivery_fold.active_notifications
        for entry in entries:
            if entry.id in active:
                await self._session.loop.store.record_agent_notification_delivery_async(
                    entry.id, acknowledged=True
                )

    async def _ack_matching_entries(
        self, entries: Sequence[ConversationEntry], target_ids: frozenset[str]
    ) -> None:
        matching = [
            entry
            for entry in entries
            if any(
                isinstance(mid, str) and mid in target_ids
                for mid in entry.data.get("message_ids", ())
            )
        ]
        await self._ack_notification_entries(matching)

    async def _ack_stale_inbox_notifications(self, terminal_ids: set[str]) -> None:
        if not terminal_ids:
            return
        active = list(self._session.loop.store.delivery_fold.active_notifications.values())
        for entry in active:
            if entry.data.get("kind") != "project_inbox":
                continue
            msg_ids = entry.data.get("message_ids")
            if (
                isinstance(msg_ids, list)
                and msg_ids
                and all(isinstance(mid, str) and mid in terminal_ids for mid in msg_ids)
            ):
                await self._session.loop.store.record_agent_notification_delivery_async(
                    entry.id, acknowledged=True
                )

    @staticmethod
    def _reply_intents(records: Sequence[ResidentReconciliation]) -> tuple[ReplyIntent, ...]:
        return tuple(intent for rec in records if (intent := rec.reply_intent()) is not None)

    async def _mark_started(
        self, ids: tuple[str, ...], *, authority_guard: Any | None = None
    ) -> None:
        try:
            await self._session.budget.mark_assignments_started(
                ids, authority_guard=authority_guard
            )
        except BudgetError:
            self._session._fail_runtime_budget()
            raise

    async def _finish_assignments(self, assignment_ids: Sequence[str]) -> None:
        try:
            await self._session.budget.finish_assignments(assignment_ids)
        except BudgetError:
            self._session._fail_runtime_budget()
            raise

    def _mark_inbox_degraded(self) -> None:
        self._pass_degraded = True
        self._session.loop._project_inbox_health_state = "degraded"
        if self._session._inbox_reason is None:
            self._session._inbox_reason = "project_inbox_error"
        self._session._refresh_health()

    def _clear_inbox_degraded(self) -> None:
        if self._session.loop._project_inbox_health_state != "healthy":
            self._session.loop._project_inbox_health_state = "healthy"
        if self._session._inbox_reason == "project_inbox_error":
            self._session._inbox_reason = None
        self._session._refresh_health()


__all__ = [
    "ResidentExecutionOwner",
    "_InboxIntegrityError",
    "terminal_reply_title",
]
