"""Resident trusted-assignment admission, execution barrier, and bounded reconciliation."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ..agent.pending_delivery import (
    NotificationInput,
    PreparedRequest,
    StepDeliveryFlow,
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
from ..project_errors import ProjectRegistryError
from ..project_inbox import (
    RELAY_ORIGIN,
    InboxBusyError,
    InboxError,
    ProjectInbox,
)
from ..project_inbox_provenance import decorate, is_trusted
from ..project_inbox_sent.notifications import NEUTRAL_INBOX_TEXT
from ..protocol.types import ErrorInfo, StreamEventType
from ..relay.client import RelayError, RelayProtocolError, RelayTransportError
from ..state_snapshot import timestamp_ns
from ..storage_format import StorageFeature, feature_enabled

if TYPE_CHECKING:
    from .runtime import ResidentSession

_POLL_INTERVAL_SECONDS = 2.0
# Bound the number of accepted sends that can need stable-ID replay after a crash.
_REPLY_ACCEPTANCE_BATCH_SIZE = 32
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

    def envelope(self, assignment_id: str, reason: ResidentReplyReason) -> RelayEnvelope:
        return RelayEnvelope(
            to=self.sender_address,
            in_reply_to=assignment_id,
            title=terminal_reply_title(reason),
        )


@dataclass(slots=True)
class _TurnObservation:
    first_error: ErrorInfo | None = None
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
    found = inbox.message(project_id, assignment_id, resolve_body=False)
    if found is None:
        return None
    status, record = found
    decorated = inbox.decorate(project_id, record)
    trusted = decorated.get("origin") == RELAY_ORIGIN and is_trusted(decorated)
    return _InboxRecordState(
        status=status,  # type: ignore[arg-type]
        record=decorated,
        trusted=trusted,
    )


def _matches_resident_done(
    record: dict[str, Any],
    *,
    session_id: str,
    expected_outcome: str,
) -> bool:
    return (
        record.get("claimer_session") == session_id
        and record.get("outcome") == expected_outcome
        and record.get("reply") is None
        and record.get("reply_id") is None
    )


def _ensure_claimed_or_done_sync(
    inbox: ProjectInbox,
    project_id: str,
    assignment_id: str,
    session_id: str,
    expected_outcome: str,
) -> Literal["claimed", "already_done"]:
    found = inbox.message(project_id, assignment_id, resolve_body=False)
    if found is None:
        raise _InboxIntegrityError(
            f"inbox assignment {assignment_id} is missing during reconciliation"
        )
    status, record = found
    if status == "done":
        if _matches_resident_done(
            record, session_id=session_id, expected_outcome=expected_outcome
        ):
            return "already_done"
        raise _InboxIntegrityError(
            f"inbox assignment {assignment_id} has conflicting completed result"
        )
    if status == "claimed":
        if record.get("claimer_session") != session_id:
            raise _InboxIntegrityError(
                f"inbox assignment {assignment_id} is claimed by another session"
            )
        return "claimed"
    claimed = inbox.claim(project_id, assignment_id, session_id)
    if claimed is not None:
        return "claimed"
    # Re-check after a race: either claimed by us or completed with our exact outcome.
    found_after = inbox.message(project_id, assignment_id, resolve_body=False)
    if found_after is None:
        raise _InboxIntegrityError(
            f"inbox assignment {assignment_id} disappeared during claim"
        )
    status_after, record_after = found_after
    if status_after == "claimed" and record_after.get("claimer_session") == session_id:
        return "claimed"
    if status_after == "done" and _matches_resident_done(
        record_after, session_id=session_id, expected_outcome=expected_outcome
    ):
        return "already_done"
    raise _InboxIntegrityError(
        f"inbox assignment {assignment_id} has conflicting claimer or outcome"
    )


def _complete_inbox_sync(
    inbox: ProjectInbox,
    project_id: str,
    assignment_id: str,
    session_id: str,
    outcome: str,
) -> None:
    try:
        inbox.done_with_outcome(project_id, assignment_id, session_id, outcome, reply=None)
    except InboxBusyError:
        raise
    except InboxError as exc:
        raise _InboxIntegrityError(str(exc)) from exc


class ResidentExecutionOwner:
    """Internal coordinator for trusted-assignment admission, start barrier, and reconciliation."""

    def __init__(
        self,
        session: ResidentSession,
        *,
        poll_interval: float = _POLL_INTERVAL_SECONDS,
    ) -> None:
        self._session = session
        self._poll_interval = poll_interval
        self._wake_event = asyncio.Event()
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._supervisor_task: asyncio.Task[None] | None = None
        self._started_reconciliation_done = False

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
        for rec, state in ordered:
            if self._stopping():
                return
            if rec.state == "started":
                relay_send_blocked = await self._reconcile_startup_started(
                    rec, state, relay_send_blocked=relay_send_blocked
                )
            elif rec.state in {"reply_intent", "relay_accepted"}:
                relay_send_blocked, _progressed = await self._reconcile_terminal_batch(
                    (rec,), relay_send_blocked=relay_send_blocked
                )
        self._started_reconciliation_done = True

    async def _order_reconciliation_records(
        self, records: tuple[ResidentReconciliation, ...]
    ) -> list[tuple[ResidentReconciliation, _InboxRecordState | None]]:
        inbox = self._inbox()
        inspected: list[tuple[int, str, ResidentReconciliation, _InboxRecordState | None]] = []
        for rec in records:
            state = await asyncio.to_thread(
                _inspect_inbox_record_sync,
                inbox,
                self._session.project_id,
                rec.assignment_id,
            )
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

    async def _reconcile_startup_started(
        self,
        rec: ResidentReconciliation,
        state: _InboxRecordState | None,
        *,
        relay_send_blocked: bool,
    ) -> bool:
        aid = rec.assignment_id
        completed_ids = self._session.loop.store.delivery_fold.completed_inbox_message_ids
        if state is not None and state.status == "done":
            if state.record.get("claimer_session") != self._session.session_id:
                raise _InboxIntegrityError(
                    f"completed assignment {aid} was claimed by another session"
                )
            await self._finish_and_ack(aid)
            return relay_send_blocked

        if aid in completed_ids:
            await self._finish_and_ack(aid)
            return relay_send_blocked

        if state is None:
            raise _InboxIntegrityError(
                f"started assignment {aid} is missing from project inbox"
            )
        if state.status == "claimed" and state.record.get("claimer_session") != self._session.session_id:
            raise _InboxIntegrityError(
                f"started assignment {aid} is claimed by another session"
            )

        return await self._stage_and_reconcile_terminal(
            aid,
            "outcome_unknown",
            state.envelope(aid, "outcome_unknown"),
            relay_send_blocked=relay_send_blocked,
        )

    async def _stage_and_reconcile_terminal(
        self,
        assignment_id: str,
        reason: ResidentReplyReason,
        envelope: RelayEnvelope,
        *,
        relay_send_blocked: bool = False,
    ) -> bool:
        await self._stage_terminal_reply(assignment_id, reason, envelope)
        await self._ack_stale_inbox_notifications({assignment_id})
        updated = await self._find_reconciliation_record(assignment_id)
        if updated is None:
            return relay_send_blocked
        relay_send_blocked, _progressed = await self._reconcile_terminal_batch(
            (updated,), relay_send_blocked=relay_send_blocked
        )
        return relay_send_blocked

    async def _reconcile_terminal_batch(
        self,
        records: Sequence[ResidentReconciliation],
        *,
        relay_send_blocked: bool = False,
    ) -> tuple[bool, bool]:
        accepted: list[str] = []
        ready: list[tuple[str, ReplyIntent, bool]] = []
        inbox = self._inbox()
        session = self._session
        claim_busy = False
        for rec in records:
            if self._stopping():
                break
            intent = rec.reply_intent()
            if intent is None:
                continue
            aid = rec.assignment_id
            try:
                claim_status = await asyncio.to_thread(
                    _ensure_claimed_or_done_sync,
                    inbox,
                    session.project_id,
                    aid,
                    session.session_id,
                    intent.body_code,
                )
            except InboxBusyError:
                claim_busy = True
                if rec.state == "reply_intent":
                    # Do not send a later reply ahead of a busy inbox item.
                    relay_send_blocked = True
                    break
                continue

            already_done = claim_status == "already_done"
            if rec.state == "reply_intent":
                if not already_done:
                    if self._stopping() or relay_send_blocked:
                        break
                    if not await self._dispatch_reply_intent(intent):
                        relay_send_blocked = True
                        break
                accepted.append(aid)
            ready.append((aid, intent, already_done))

        # The only shared durability boundary: these immutable replies were all
        # accepted (or already done). Until this commit, a crash replays the same
        # relay IDs. After it, none of these rows needs another remote send.
        if accepted:
            try:
                await session.budget.mark_replies_accepted(accepted)
            except BudgetError:
                session._fail_runtime_budget()
                raise

        progressed = bool(accepted)
        for aid, intent, already_done in ready:
            if not already_done:
                try:
                    await asyncio.to_thread(
                        _complete_inbox_sync,
                        inbox,
                        session.project_id,
                        aid,
                        session.session_id,
                        intent.body_code,
                    )
                except InboxBusyError:
                    self._mark_inbox_degraded()
                    continue
            # Keep cleanup per item: do not let subsequent completions prune
            # the done record needed to recover this row after a crash.
            await self._finish_and_ack(aid)
            self._clear_inbox_degraded()
            progressed = True
        if claim_busy:
            self._mark_inbox_degraded()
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
                        progressed, fatal = await self._run_pass_guarded()
                        if fatal or self._stopping():
                            return
                        if not progressed and not self._wake_event.is_set():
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
        self._idle_event.set()
        with suppress(TimeoutError):
            await asyncio.wait_for(self._wake_event.wait(), timeout=self._poll_interval)

    async def _run_pass(self) -> bool:
        if self._stopping():
            return False

        records = await self._session.budget.resident_reconciliation()
        if records:
            ordered = await self._order_reconciliation_records(records)
            if await self._drain_terminal_records(ordered):
                return True
            if self._stopping():
                return False
            if await self._drain_reserved_records(ordered):
                return True

        return await self._scan_and_admit()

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
        batch_size = _REPLY_ACCEPTANCE_BATCH_SIZE if target_state == "reply_intent" else 1
        for offset in range(0, len(records), batch_size):
            if self._stopping():
                break
            blocked, batch_progressed = await self._reconcile_terminal_batch(
                records[offset : offset + batch_size]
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
            return False
        ids = [item.message_id for item in filtered]
        refusal_envelopes = {
            item.message_id: item.refusal_envelope("assignment_limit")
            for item in filtered
        }
        batch = await self._session.budget.admit_assignments(
            ids, refusal_envelopes=refusal_envelopes
        )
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

        # Publish ordinary durable inbox notification (deduped if already present from prior boot).
        await self._publish_reserved_notification(aid, state)
        if self._stopping():
            return False

        loop = self._session.loop
        if not loop.schedule_notification_turn():
            return False
        self._session._set_inbox_turn_state("scheduled")
        return await self._execute_notification_turn()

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
            await self._finish_and_ack(aid)
            return "progressed", None
        if verdict == "revoked" or state is None:
            await self._ack_stale_inbox_notifications({aid})
            return "skip", None

        # Pre-barrier token exhaustion check (never crosses `started`, zero provider calls).
        snapshot = await self._session.verify_budget_integrity()
        if snapshot.used.tokens >= snapshot.limits.tokens:
            await self._stage_and_reconcile_terminal(
                aid, "token_limit", state.envelope(aid, "token_limit")
            )
            return "progressed", None

        # Pre-barrier lazy off-loop provider/credential resolution (never crosses `started`).
        resolution = await self._session.backend_owner.prepare_for_turn()
        if not resolution.ready:
            await self._stage_and_reconcile_terminal(
                aid, "provider_unavailable", state.envelope(aid, "provider_unavailable")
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
            # A receipt can contain only non-inbox notifications. Only an
            # already-started turn may dispatch without a new assignment.
            return bool(barrier_state.started_set)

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
        for mid in ids:
            await self._mark_started((mid,))
            await self._finish_assignment(mid)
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

    async def _execute_notification_turn(self) -> bool:
        loop = self._session.loop
        dispatch_before = self._session.backend_owner.dispatch_count
        barrier_state = _TurnBarrierState()
        observation = _TurnObservation()

        async def before_dispatch(
            prepared: PreparedRequest, flow: StepDeliveryFlow
        ) -> bool:
            return await self._admit_dispatch_barrier(prepared, flow, barrier_state)

        turn_task = asyncio.create_task(
            self._consume_notification_turn(loop, observation, before_dispatch)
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
            for aid in started_ids:
                await self._finish_assignment(aid)
        else:
            await self._settle_started_assignments(
                started_ids,
                barrier_state.states_by_id,
                fallback_reason=classification.refusal_reason,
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
    ) -> _TurnObservation:
        async for event in loop.run_notification_turn(before_dispatch=before_dispatch):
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
    ) -> None:
        completed_ids = self._session.loop.store.delivery_fold.completed_inbox_message_ids
        relay_send_blocked = False
        for aid in turn_ids:
            if self._session._shutdown_latched:
                return
            relay_send_blocked = await self._settle_one_started_assignment(
                aid,
                states_by_id,
                completed_ids=completed_ids,
                fallback_reason=fallback_reason,
                relay_send_blocked=relay_send_blocked,
            )

    async def _settle_one_started_assignment(
        self,
        aid: str,
        states_by_id: Mapping[str, _InboxRecordState],
        *,
        completed_ids: frozenset[str],
        fallback_reason: ResidentReplyReason,
        relay_send_blocked: bool,
    ) -> bool:
        state = await asyncio.to_thread(
            _inspect_inbox_record_sync,
            self._inbox(),
            self._session.project_id,
            aid,
        )
        if state is not None and state.status == "done":
            if state.record.get("claimer_session") != self._session.session_id:
                raise _InboxIntegrityError(
                    f"assignment {aid} was completed by another session"
                )
            await self._finish_and_ack(aid)
            return relay_send_blocked
        if aid in completed_ids:
            await self._finish_and_ack(aid)
            return relay_send_blocked

        resolved = state if state is not None else states_by_id.get(aid)
        if resolved is None:
            raise _InboxIntegrityError(
                f"started assignment {aid} is missing from project inbox"
            )
        if (
            resolved.status == "claimed"
            and resolved.record.get("claimer_session") != self._session.session_id
        ):
            raise _InboxIntegrityError(
                f"started assignment {aid} is claimed by another session"
            )
        return await self._stage_and_reconcile_terminal(
            aid,
            fallback_reason,
            resolved.envelope(aid, fallback_reason),
            relay_send_blocked=relay_send_blocked,
        )

    async def _finish_and_ack(self, assignment_id: str) -> None:
        await self._finish_assignment(assignment_id)
        await self._ack_stale_inbox_notifications({assignment_id})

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

    async def _find_reconciliation_record(
        self, assignment_id: str
    ) -> ResidentReconciliation | None:
        records = await self._session.budget.resident_reconciliation()
        for row in records:
            if row.assignment_id == assignment_id:
                return row
        return None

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

    async def _stage_terminal_reply(
        self,
        assignment_id: str,
        reason: ResidentReplyReason,
        envelope: RelayEnvelope,
    ) -> ReplyIntent:
        try:
            return await self._session.budget.stage_terminal_reply(
                assignment_id, reason, envelope
            )
        except BudgetError:
            self._session._fail_runtime_budget()
            raise

    async def _finish_assignment(self, assignment_id: str) -> None:
        try:
            await self._session.budget.finish_assignment(assignment_id)
        except BudgetError:
            self._session._fail_runtime_budget()
            raise

    def _mark_inbox_degraded(self) -> None:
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
