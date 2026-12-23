"""Resident trusted-assignment admission, execution barrier, and bounded reconciliation."""

from __future__ import annotations

import asyncio
import re
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ..agent.pending_delivery import NotificationInput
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

if TYPE_CHECKING:
    from .runtime import ResidentSession

_POLL_INTERVAL_SECONDS = 2.0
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

    @property
    def idle_event(self) -> asyncio.Event:
        return self._idle_event

    def wake(self) -> None:
        if self._session._shutdown_latched or self._session._admission_closed:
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
        if self._session._shutdown_latched or self._session._admission_closed:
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
            if self._session._shutdown_latched or self._session._admission_closed:
                return
            if rec.state == "reserved":
                # Pre-existing reserved work runs on the supervisor loop ahead of new scans.
                continue
            if rec.state == "started":
                relay_send_blocked = await self._reconcile_startup_started(
                    rec, state, relay_send_blocked=relay_send_blocked
                )
            elif rec.state in {"reply_intent", "relay_accepted"}:
                relay_send_blocked, _progressed = await self._reconcile_terminal_record(
                    rec, relay_send_blocked=relay_send_blocked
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
            if state is not None:
                order_ns = state.created_ns
            else:
                fallback_ts = rec.reserved_at or rec.reply_intent_at or ""
                try:
                    order_ns = timestamp_ns(fallback_ts) if fallback_ts else 0
                except Exception:  # noqa: BLE001
                    order_ns = 0
            inspected.append((order_ns, rec.assignment_id, rec, state))
        inspected.sort(key=lambda item: (item[0], item[1]))
        return [(rec, state) for _, _, rec, state in inspected]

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
            # Authoritative inbox done without turn_end: remove record, zero replay, zero outcome_unknown.
            await self._finish_assignment(aid)
            await self._ack_stale_inbox_notifications({aid})
            return relay_send_blocked

        if aid in completed_ids:
            # Completed turn_end already durably recorded delivered inbox IDs.
            await self._finish_assignment(aid)
            await self._ack_stale_inbox_notifications({aid})
            return relay_send_blocked

        if state is None:
            raise _InboxIntegrityError(
                f"started assignment {aid} is missing from project inbox"
            )
        if state.status == "claimed" and state.record.get("claimer_session") != self._session.session_id:
            raise _InboxIntegrityError(
                f"started assignment {aid} is claimed by another session"
            )

        envelope = state.envelope(aid, "outcome_unknown")
        await self._stage_terminal_reply(aid, "outcome_unknown", envelope)
        await self._ack_stale_inbox_notifications({aid})
        updated = await self._find_reconciliation_record(aid)
        if updated is None:
            return relay_send_blocked
        relay_send_blocked, _progressed = await self._reconcile_terminal_record(
            updated, relay_send_blocked=relay_send_blocked
        )
        return relay_send_blocked

    async def _reconcile_terminal_record(
        self,
        rec: ResidentReconciliation,
        *,
        relay_send_blocked: bool,
    ) -> tuple[bool, bool]:
        intent = rec.reply_intent()
        if intent is None:
            return relay_send_blocked, False
        aid = rec.assignment_id
        inbox = self._inbox()
        try:
            claim_status = await asyncio.to_thread(
                _ensure_claimed_or_done_sync,
                inbox,
                self._session.project_id,
                aid,
                self._session.session_id,
                intent.body_code,
            )
        except InboxBusyError:
            self._mark_inbox_degraded()
            return relay_send_blocked, False

        if claim_status == "already_done":
            if rec.state == "reply_intent":
                await self._mark_relay_accepted(aid)
            await self._finish_assignment(aid)
            await self._ack_stale_inbox_notifications({aid})
            self._clear_inbox_degraded()
            return relay_send_blocked, True

        progressed = False
        if rec.state == "reply_intent":
            if self._session._shutdown_latched or relay_send_blocked:
                return relay_send_blocked, False
            relay_status = self._session.loop.relay_status()
            if relay_status is None or relay_status.get("state") != "live":
                self._session._refresh_health()
                return True, False
            sent_ok = await self._send_terminal_reply(intent)
            if not sent_ok:
                self._session._set_relay_send_degraded(True)
                return True, False
            self._session._set_relay_send_degraded(False)
            await self._mark_relay_accepted(aid)
            progressed = True

        # Now in relay_accepted: local inbox completion requires no remote delivery.
        try:
            await asyncio.to_thread(
                _complete_inbox_sync,
                inbox,
                self._session.project_id,
                aid,
                self._session.session_id,
                intent.body_code,
            )
        except InboxBusyError:
            self._mark_inbox_degraded()
            return relay_send_blocked, progressed

        await self._finish_assignment(aid)
        await self._ack_stale_inbox_notifications({aid})
        self._clear_inbox_degraded()
        return relay_send_blocked, True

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
            while not self._session._shutdown_latched and not self._session._admission_closed:
                self._wake_event.clear()
                self._idle_event.clear()
                progressed = False
                try:
                    progressed = await self._run_pass()
                except asyncio.CancelledError:
                    raise
                except BudgetError:
                    self._session._fail_runtime_budget()
                    return
                except _InboxIntegrityError:
                    self._session._fail_runtime_inbox_integrity()
                    return
                except (InboxError, ProjectRegistryError, OSError):
                    self._mark_inbox_degraded()
                    progressed = False

                if self._session._shutdown_latched or self._session._admission_closed:
                    return
                if progressed or self._wake_event.is_set():
                    continue
                self._idle_event.set()
                try:
                    await asyncio.wait_for(
                        self._wake_event.wait(), timeout=self._poll_interval
                    )
                except TimeoutError:
                    continue
        finally:
            self._idle_event.set()

    async def _run_pass(self) -> bool:
        if self._session._shutdown_latched or self._session._admission_closed:
            return False

        # 1. Reconcile durable terminal intents and accepted replies first (frees capacity).
        records = await self._session.budget.resident_reconciliation()
        progressed = False
        if records:
            ordered = await self._order_reconciliation_records(records)
            relay_send_blocked = False
            for rec, _state in ordered:
                if self._session._shutdown_latched or self._session._admission_closed:
                    return False
                if rec.state == "relay_accepted":
                    relay_send_blocked, item_progressed = await self._reconcile_terminal_record(
                        rec, relay_send_blocked=relay_send_blocked
                    )
                    if item_progressed:
                        progressed = True
            if progressed:
                return True

            relay_status = self._session.loop.relay_status()
            relay_live = relay_status is not None and relay_status.get("state") == "live"
            if relay_live:
                for rec, _state in ordered:
                    if self._session._shutdown_latched or self._session._admission_closed:
                        return False
                    if rec.state == "reply_intent":
                        relay_send_blocked, item_progressed = await self._reconcile_terminal_record(
                            rec, relay_send_blocked=relay_send_blocked
                        )
                        if item_progressed:
                            progressed = True
                        if relay_send_blocked:
                            break
                if progressed:
                    return True

            # 2. Process the first runnable reserved assignment in stable order (one per turn).
            for rec, state in ordered:
                if self._session._shutdown_latched or self._session._admission_closed:
                    return False
                if rec.state != "reserved":
                    continue
                handled = await self._process_reserved(rec, state)
                if handled:
                    return True

        # 3. Scan new trusted inbox records in stable (created_at, message_id) order and admit prefix.
        return await self._scan_and_admit()

    async def _scan_and_admit(self) -> bool:
        if self._session._shutdown_latched or self._session._admission_closed:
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
        inbox = self._inbox()
        # Re-read under locked zeta-559 projection right before execution so concurrent
        # sender revocation never widens trust.
        state = await asyncio.to_thread(
            _inspect_inbox_record_sync,
            inbox,
            self._session.project_id,
            aid,
        )
        if state is None:
            if aid in self._session.loop.store.delivery_fold.completed_inbox_message_ids:
                await self._mark_started((aid,))
                await self._finish_assignment(aid)
                await self._ack_stale_inbox_notifications({aid})
                return True
            if cached_state is None:
                raise _InboxIntegrityError(
                    f"reserved assignment {aid} is missing from project inbox"
                )
            raise _InboxIntegrityError(
                f"reserved assignment {aid} disappeared before execution"
            )

        if state.status == "done":
            if state.record.get("claimer_session") != self._session.session_id:
                raise _InboxIntegrityError(
                    f"reserved assignment {aid} was completed by another session"
                )
            await self._mark_started((aid,))
            await self._finish_assignment(aid)
            await self._ack_stale_inbox_notifications({aid})
            return True

        if state.status == "claimed" and state.record.get("claimer_session") != self._session.session_id:
            raise _InboxIntegrityError(
                f"reserved assignment {aid} is claimed by another session"
            )

        if aid in self._session.loop.store.delivery_fold.completed_inbox_message_ids:
            await self._mark_started((aid,))
            await self._finish_assignment(aid)
            await self._ack_stale_inbox_notifications({aid})
            return True

        if not state.trusted:
            # Sender authorization was revoked before execution; never widen trust.
            await self._ack_stale_inbox_notifications({aid})
            return False

        # Pre-barrier token exhaustion check (never crosses `started`, zero provider calls).
        snapshot = await self._session.verify_budget_integrity()
        if snapshot.used.tokens >= snapshot.limits.tokens:
            envelope = state.envelope(aid, "token_limit")
            await self._stage_terminal_reply(aid, "token_limit", envelope)
            await self._ack_stale_inbox_notifications({aid})
            updated = await self._find_reconciliation_record(aid)
            if updated is not None:
                await self._reconcile_terminal_record(updated, relay_send_blocked=False)
            return True

        # Pre-barrier lazy off-loop provider/credential resolution (never crosses `started`).
        resolution = await self._session.backend_owner.prepare_for_turn()
        if not resolution.ready:
            envelope = state.envelope(aid, "provider_unavailable")
            await self._stage_terminal_reply(aid, "provider_unavailable", envelope)
            await self._ack_stale_inbox_notifications({aid})
            updated = await self._find_reconciliation_record(aid)
            if updated is not None:
                await self._reconcile_terminal_record(updated, relay_send_blocked=False)
            return True

        if self._session._shutdown_latched or self._session._admission_closed:
            return False

        # Publish ordinary durable inbox notification (deduped if already present from prior boot).
        await self._publish_reserved_notification(aid, state)

        if self._session._shutdown_latched or self._session._admission_closed:
            return False

        loop = self._session.loop
        if not loop.schedule_notification_turn():
            return False
        self._session._set_inbox_turn_state("scheduled")

        # Collect every reserved assignment represented by active inbox notifications for this turn.
        turn_ids = await self._collect_reserved_turn_ids(aid)
        if self._session._shutdown_latched or self._session._admission_closed:
            loop.cancel_scheduled_notification_turn()
            self._session._set_inbox_turn_state("idle")
            return False

        # Execution-start barrier: commit reserved -> started atomically BEFORE provider admission.
        await self._mark_started(turn_ids)

        return await self._execute_started_turn(turn_ids, {aid: state})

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

    async def _collect_reserved_turn_ids(self, primary_id: str) -> tuple[str, ...]:
        reconciliation = await self._session.budget.resident_reconciliation()
        reserved_ids = {row.assignment_id for row in reconciliation if row.state == "reserved"}
        ordered: list[str] = []
        seen: set[str] = set()
        for entry in self._session.loop.store.agent_notifications():
            if entry.data.get("kind") != "project_inbox":
                continue
            for mid in entry.data.get("message_ids", ()):
                if isinstance(mid, str) and mid in reserved_ids and mid not in seen:
                    seen.add(mid)
                    ordered.append(mid)
        if primary_id in reserved_ids and primary_id not in seen:
            ordered.append(primary_id)
        return tuple(ordered)

    async def _execute_started_turn(
        self,
        turn_ids: tuple[str, ...],
        states_by_id: dict[str, _InboxRecordState],
    ) -> bool:
        loop = self._session.loop
        dispatch_before = self._session.backend_owner.dispatch_count
        self._session._begin_turn_tracking()
        observation = _TurnObservation()

        async def _consume_turn() -> _TurnObservation:
            async for event in loop.run_notification_turn():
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

        turn_task = asyncio.create_task(_consume_turn())
        self._session._notification_task = turn_task
        cancelled_ordinarily = False
        unhandled_error: BaseException | None = None
        try:
            await turn_task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if self._session._shutdown_latched or (current is not None and current.cancelling()):
                self._session._finish_turn_tracking(outcome="interrupted", error_code=None)
                raise
            cancelled_ordinarily = True
        except BudgetError:
            self._session._fail_runtime_budget()
            self._session._finish_turn_tracking(
                outcome="failed", error_code="assignment_budget_unreadable"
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

        # Shutdown deferral: retain `started` on disk; never initiate terminal send after latch.
        if self._session._shutdown_latched:
            self._session._finish_turn_tracking(outcome="interrupted", error_code=None)
            return False

        # Verify live budget storage first so a lost/corrupted ledger always fails closed (exit 70).
        await self._session.verify_budget_integrity()

        dispatch_after = self._session.backend_owner.dispatch_count
        no_provider_request_started = (
            observation.turn_count <= 1
            and not observation.provider_progressed
            and not observation.tool_started
        )
        first_error = observation.first_error
        error_code = _closed_error_code(first_error) if first_error is not None else None

        if cancelled_ordinarily:
            await self._settle_started_assignments(
                turn_ids,
                states_by_id,
                fallback_reason="outcome_unknown",
            )
            self._session._finish_turn_tracking(outcome="canceled", error_code="turn_canceled")
            return True

        if unhandled_error is not None:
            await self._settle_started_assignments(
                turn_ids,
                states_by_id,
                fallback_reason="outcome_unknown",
            )
            self._session._finish_turn_tracking(outcome="failed", error_code="runtime_error")
            return True

        # Check normal completed turn-end vs known pre-dispatch refusal vs failure/unknown.
        if (
            observation.completed_cleanly
            and all(
                aid in loop.store.delivery_fold.completed_inbox_message_ids
                for aid in turn_ids
            )
        ):
            for aid in turn_ids:
                await self._finish_assignment(aid)
            self._session._finish_turn_tracking(outcome="completed", error_code=None)
            return True

        # Classify pre-dispatch refusal ONLY when we have proof zero provider requests began.
        refusal_reason: ResidentReplyReason | None = None
        turn_outcome = "failed"
        recorded_code = error_code or "runtime_error"

        if (
            error_code == "session_tree_budget_capacity_reserved"
            and no_provider_request_started
        ):
            refusal_reason = "ledger_capacity"
            turn_outcome = "refused"
            recorded_code = "session_tree_budget_capacity_reserved"
        elif (
            error_code == "session_tree_budget_exhausted"
            and no_provider_request_started
        ):
            refusal_reason = "token_limit"
            turn_outcome = "refused"
            recorded_code = "session_tree_budget_exhausted"
        elif (
            error_code in _PROVIDER_UNAVAILABLE_CODES
            and no_provider_request_started
            and dispatch_after == dispatch_before
        ):
            refusal_reason = "provider_unavailable"
            turn_outcome = "refused"
            recorded_code = error_code
        else:
            refusal_reason = "outcome_unknown"
            if error_code == "session_tree_budget_capacity_reserved":
                turn_outcome = "refused"
                recorded_code = "session_tree_budget_capacity_reserved"
            elif error_code is None and observation.completed_cleanly:
                recorded_code = "turn_incomplete"

        await self._settle_started_assignments(
            turn_ids,
            states_by_id,
            fallback_reason=refusal_reason,
        )
        self._session._finish_turn_tracking(outcome=turn_outcome, error_code=recorded_code)
        return True

    async def _settle_started_assignments(
        self,
        turn_ids: tuple[str, ...],
        states_by_id: dict[str, _InboxRecordState],
        *,
        fallback_reason: ResidentReplyReason,
    ) -> None:
        inbox = self._inbox()
        completed_ids = self._session.loop.store.delivery_fold.completed_inbox_message_ids
        relay_send_blocked = False
        for aid in turn_ids:
            if self._session._shutdown_latched:
                return
            state = await asyncio.to_thread(
                _inspect_inbox_record_sync,
                inbox,
                self._session.project_id,
                aid,
            )
            if state is not None and state.status == "done":
                if state.record.get("claimer_session") != self._session.session_id:
                    raise _InboxIntegrityError(
                        f"assignment {aid} was completed by another session"
                    )
                await self._finish_assignment(aid)
                await self._ack_stale_inbox_notifications({aid})
                continue
            if aid in completed_ids:
                await self._finish_assignment(aid)
                await self._ack_stale_inbox_notifications({aid})
                continue
            if state is None:
                state = states_by_id.get(aid)
            if state is None:
                raise _InboxIntegrityError(
                    f"started assignment {aid} is missing from project inbox"
                )
            if (
                state.status == "claimed"
                and state.record.get("claimer_session") != self._session.session_id
            ):
                raise _InboxIntegrityError(
                    f"started assignment {aid} is claimed by another session"
                )
            envelope = state.envelope(aid, fallback_reason)
            await self._stage_terminal_reply(aid, fallback_reason, envelope)
            await self._ack_stale_inbox_notifications({aid})
            updated = await self._find_reconciliation_record(aid)
            if updated is not None:
                relay_send_blocked, _progressed = await self._reconcile_terminal_record(
                    updated, relay_send_blocked=relay_send_blocked
                )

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

    async def _mark_started(self, ids: tuple[str, ...]) -> None:
        try:
            await self._session.budget.mark_assignments_started(ids)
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

    async def _mark_relay_accepted(self, assignment_id: str) -> None:
        try:
            await self._session.budget.mark_relay_accepted(assignment_id)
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
