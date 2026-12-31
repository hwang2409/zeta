"""Version-3 resident assignment budget value types, validation, reply rendering, and capacity projection."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any, Literal, get_args

from ...protocol.terminal_error import ProviderCause, read_provider_cause
from ...relay.message import address_project, resident_reply_id

if TYPE_CHECKING:
    from . import _WindowLedger

RESIDENT_ASSIGNMENT_LIMIT = 200
RESIDENT_TOKEN_LIMIT = 5_000_000
# The stored "no ceiling" value for a resident assignment or token limit (the ledger's max limit).
NO_CEILING = 2**63 - 1
# Turns that may run beside every reserved or started row while ids are admitted without an assignment ceiling.
_TURN_RESERVE_SLACK = 64
_MAX_RESIDENT_RECONCILIATION = 512
_MAX_RESIDENT_RECORD_BYTES = 768
_MAX_RESIDENT_TITLE_BYTES = 64
_MAX_RELAY_ADDRESS_BYTES = 194

ResidentReconciliationState = Literal["reserved", "started", "reply_intent", "relay_accepted"]
ResidentReplyReason = Literal[
    "assignment_limit",
    "token_limit",
    "provider_unavailable",
    "ledger_capacity",
    "outcome_unknown",
]
AssignmentAdmissionStatus = Literal["admitted", "duplicate", "limit_refused", "capacity_deferred"]

RESIDENT_RECONCILIATION_STATES = frozenset(get_args(ResidentReconciliationState))
RESIDENT_REPLY_REASONS = frozenset(get_args(ResidentReplyReason))

_UUID = re.compile(r"[0-9a-f]{32}")
_DAY = timedelta(days=1)
_RESERVED_KEYS = frozenset({"assignment_id", "state", "reserved_at"})
_STARTED_KEYS = frozenset({"assignment_id", "state", "reserved_at", "started_at"})
_REPLY_INTENT_BASE_KEYS = frozenset({
    "assignment_id", "state", "reply_intent_at", "reply_id",
    "to", "in_reply_to", "kind", "title", "body_code", "window_id",
})
_RELAY_ACCEPTED_BASE_KEYS = _REPLY_INTENT_BASE_KEYS | {"relay_accepted_at"}
# Only provider failures carry a typed cause; budget refusals never do.
_CAUSE_REASONS = frozenset({"provider_unavailable", "outcome_unknown"})
_PROVENANCE_KEY_SETS = (
    frozenset(),
    frozenset({"reserved_at"}),
    frozenset({"reserved_at", "started_at"}),
)


def canonical_record_bytes(record: Mapping[str, Any]) -> bytes:
    """Return canonical ASCII JSON bytes for one reconciliation record."""
    return json.dumps(record, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("ascii")


def _valid_relay_address(value: object) -> bool:
    if type(value) is not str or not value.isascii() or len(value) > _MAX_RELAY_ADDRESS_BYTES:
        return False
    return address_project(value) is not None


def _valid_title(value: object) -> bool:
    if type(value) is not str or not 1 <= len(value) <= _MAX_RESIDENT_TITLE_BYTES:
        return False
    return all(0x20 <= ord(ch) <= 0x7E for ch in value)


def _valid_window_id(value: object) -> date | None:
    if type(value) is not str or len(value) != 10:
        return None
    try:
        day = date.fromisoformat(value)
    except ValueError:
        return None
    if day == date.max or day.isoformat() != value:
        return None
    return day


def render_resident_reply_body(body_code: ResidentReplyReason, window_id: str) -> str:
    """Deterministically render terminal resident reply text from closed code and UTC window."""
    if _valid_window_id(window_id) is None:
        raise ValueError("invalid resident reply window_id")
    if body_code == "assignment_limit":
        return f"resident assignment limit ({RESIDENT_ASSIGNMENT_LIMIT}) reached for UTC day {window_id}"
    if body_code == "token_limit":
        return f"resident token limit ({RESIDENT_TOKEN_LIMIT:,}) reached for UTC day {window_id}"
    if body_code == "provider_unavailable":
        return f"resident provider unavailable for UTC day {window_id}"
    if body_code == "ledger_capacity":
        return f"resident budget ledger capacity reserved for UTC day {window_id}"
    if body_code == "outcome_unknown":
        return (
            f"resident assignment execution interrupted before completion for UTC day {window_id}; "
            "outcome unknown"
        )
    raise ValueError("invalid resident reply body_code")


@dataclass(frozen=True, slots=True)
class ResidentAssignmentSnapshot:
    """Exact shared assignment-budget projection for status, serve, and resident health."""

    window_id: str
    starts_at: str
    ends_at: str
    limit: int
    used: int
    remaining: int
    reconciling: int

    def to_wire(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_wire(cls, value: object) -> ResidentAssignmentSnapshot:
        if type(value) is not dict or value.keys() != {
            "window_id", "starts_at", "ends_at", "limit", "used", "remaining", "reconciling",
        }:
            raise ValueError("invalid resident assignment snapshot")
        window = value["window_id"]
        day = _valid_window_id(window)
        if day is None:
            raise ValueError("invalid resident assignment snapshot window_id")
        starts_at = f"{window}T00:00:00Z"
        ends_at = f"{(day + _DAY).isoformat()}T00:00:00Z"
        limit = value["limit"]
        used = value["used"]
        remaining = value["remaining"]
        reconciling = value["reconciling"]
        if (
            value["starts_at"] != starts_at
            or value["ends_at"] != ends_at
            or type(limit) is not int or limit not in (RESIDENT_ASSIGNMENT_LIMIT, NO_CEILING)
            or type(used) is not int or not 0 <= used <= limit
            or type(remaining) is not int or remaining != limit - used
            or type(reconciling) is not int or not 0 <= reconciling <= _MAX_RESIDENT_RECONCILIATION
        ):
            raise ValueError("invalid resident assignment snapshot values")
        return cls(window, starts_at, ends_at, limit, used, remaining, reconciling)


def project_assignment_snapshot(ledger: _WindowLedger) -> ResidentAssignmentSnapshot:
    """Project the current assignment budget of a validated v3 ledger."""
    window = ledger.current
    bucket = ledger.windows[window]
    day = _valid_window_id(window)
    assert day is not None and bucket.assignment_ids is not None and ledger.assignment_limit is not None
    used = len(bucket.assignment_ids)
    return ResidentAssignmentSnapshot(
        window_id=window,
        starts_at=f"{window}T00:00:00Z",
        ends_at=f"{(day + _DAY).isoformat()}T00:00:00Z",
        limit=ledger.assignment_limit,
        used=used,
        remaining=ledger.assignment_limit - used,
        reconciling=len(ledger.reconciliation),
    )


@dataclass(frozen=True, slots=True)
class RelayEnvelope:
    """Immutable relay reply envelope supplied when staging a terminal resident reply."""

    to: str
    in_reply_to: str
    title: str
    kind: Literal["reply"] = "reply"
    cause: ProviderCause | None = None

    def __post_init__(self) -> None:
        if (
            not _valid_relay_address(self.to)
            or type(self.in_reply_to) is not str or _UUID.fullmatch(self.in_reply_to) is None
            or self.kind != "reply"
            or not _valid_title(self.title)
            or (self.cause is not None and not isinstance(self.cause, ProviderCause))
        ):
            raise ValueError("invalid resident relay reply envelope")


@dataclass(frozen=True, slots=True)
class ReplyIntent:
    """Committed immutable terminal reply intent with deterministic reply ID and body."""

    assignment_id: str
    reply_id: str
    to: str
    in_reply_to: str
    kind: Literal["reply"]
    title: str
    body_code: ResidentReplyReason
    window_id: str
    body: str
    reply_intent_at: str
    relay_accepted_at: str | None = None
    cause: ProviderCause | None = None


@dataclass(frozen=True, slots=True)
class ResidentReconciliation:
    """One active resident reconciliation row from version-3 session_tree_budget.json."""

    assignment_id: str
    state: ResidentReconciliationState
    reserved_at: str | None = None
    started_at: str | None = None
    reply_intent_at: str | None = None
    relay_accepted_at: str | None = None
    reply_id: str | None = None
    to: str | None = None
    in_reply_to: str | None = None
    kind: Literal["reply"] | None = None
    title: str | None = None
    body_code: ResidentReplyReason | None = None
    window_id: str | None = None
    cause: ProviderCause | None = None

    def to_stored(self) -> dict[str, Any]:
        row: dict[str, Any] = {"assignment_id": self.assignment_id, "state": self.state}
        if self.reserved_at is not None:
            row["reserved_at"] = self.reserved_at
        if self.started_at is not None:
            row["started_at"] = self.started_at
        if self.state in {"reply_intent", "relay_accepted"}:
            assert (
                self.reply_intent_at is not None
                and self.reply_id is not None
                and self.to is not None
                and self.in_reply_to is not None
                and self.kind is not None
                and self.title is not None
                and self.body_code is not None
                and self.window_id is not None
            )
            row.update({
                "reply_intent_at": self.reply_intent_at,
                "reply_id": self.reply_id,
                "to": self.to,
                "in_reply_to": self.in_reply_to,
                "kind": self.kind,
                "title": self.title,
                "body_code": self.body_code,
                "window_id": self.window_id,
            })
            if self.state == "relay_accepted":
                assert self.relay_accepted_at is not None
                row["relay_accepted_at"] = self.relay_accepted_at
            if self.cause is not None:
                row["cause"] = self.cause.to_wire()
        return row

    def reply_intent(self) -> ReplyIntent | None:
        if self.state not in {"reply_intent", "relay_accepted"}:
            return None
        assert (
            self.reply_id is not None
            and self.to is not None
            and self.in_reply_to is not None
            and self.kind is not None
            and self.title is not None
            and self.body_code is not None
            and self.window_id is not None
            and self.reply_intent_at is not None
        )
        return ReplyIntent(
            assignment_id=self.assignment_id,
            reply_id=self.reply_id,
            to=self.to,
            in_reply_to=self.in_reply_to,
            kind=self.kind,
            title=self.title,
            body_code=self.body_code,
            window_id=self.window_id,
            body=render_resident_reply_body(self.body_code, self.window_id),
            reply_intent_at=self.reply_intent_at,
            relay_accepted_at=self.relay_accepted_at,
            cause=self.cause,
        )

    @classmethod
    def from_stored(cls, value: Mapping[str, Any]) -> ResidentReconciliation:
        return cls(
            assignment_id=value["assignment_id"],
            state=value["state"],
            reserved_at=value.get("reserved_at"),
            started_at=value.get("started_at"),
            reply_intent_at=value.get("reply_intent_at"),
            relay_accepted_at=value.get("relay_accepted_at"),
            reply_id=value.get("reply_id"),
            to=value.get("to"),
            in_reply_to=value.get("in_reply_to"),
            kind=value.get("kind"),
            title=value.get("title"),
            body_code=value.get("body_code"),
            window_id=value.get("window_id"),
            cause=read_provider_cause(value.get("cause")),
        )


def validate_reconciliation_record(
    record: object,
    current_window_id: str,
    is_timestamp: Any,
) -> dict[str, Any]:
    """Validate one stored resident_reconciliation row fail-closed and enforce 768-byte bound."""
    if type(record) is not dict:
        raise ValueError("invalid resident reconciliation record")
    assignment_id = record.get("assignment_id")
    state = record.get("state")
    if (
        type(assignment_id) is not str
        or _UUID.fullmatch(assignment_id) is None
        or type(state) is not str
        or state not in RESIDENT_RECONCILIATION_STATES
    ):
        raise ValueError("invalid resident reconciliation identity or state")

    keys = frozenset(record.keys())
    if state == "reserved":
        if keys != _RESERVED_KEYS:
            raise ValueError("invalid reserved reconciliation keys")
        reserved_at = record["reserved_at"]
        if not is_timestamp(reserved_at) or reserved_at[:10] > current_window_id:
            raise ValueError("invalid reserved_at timestamp")
    elif state == "started":
        if keys != _STARTED_KEYS:
            raise ValueError("invalid started reconciliation keys")
        reserved_at, started_at = record["reserved_at"], record["started_at"]
        if (
            not is_timestamp(reserved_at)
            or not is_timestamp(started_at)
            or reserved_at > started_at
            or started_at[:10] > current_window_id
        ):
            raise ValueError("invalid started reconciliation timestamps")
    else:
        base_keys = _REPLY_INTENT_BASE_KEYS if state == "reply_intent" else _RELAY_ACCEPTED_BASE_KEYS
        if not base_keys <= keys or (keys - base_keys - {"cause"}) not in _PROVENANCE_KEY_SETS:
            raise ValueError("invalid reply reconciliation keys")
        reply_intent_at = record["reply_intent_at"]
        if not is_timestamp(reply_intent_at) or reply_intent_at[:10] > current_window_id:
            raise ValueError("invalid reply_intent_at timestamp")
        reserved_at = record.get("reserved_at")
        started_at = record.get("started_at")
        if reserved_at is not None and (not is_timestamp(reserved_at) or reserved_at > reply_intent_at):
            raise ValueError("invalid reserved_at timestamp")
        if started_at is not None and (
            reserved_at is None or not is_timestamp(started_at) or not (reserved_at <= started_at <= reply_intent_at)
        ):
            raise ValueError("invalid started_at timestamp")
        if state == "relay_accepted":
            accepted_at = record["relay_accepted_at"]
            if (
                not is_timestamp(accepted_at)
                or accepted_at < reply_intent_at
                or accepted_at[:10] > current_window_id
            ):
                raise ValueError("invalid relay_accepted_at timestamp")
        if (
            record["in_reply_to"] != assignment_id
            or record["reply_id"] != resident_reply_id(assignment_id)
            or not _valid_relay_address(record["to"])
            or record["kind"] != "reply"
            or not _valid_title(record["title"])
            or type(record["body_code"]) is not str
            or record["body_code"] not in RESIDENT_REPLY_REASONS
            or _valid_window_id(record["window_id"]) is None
            or record["window_id"] > current_window_id
        ):
            raise ValueError("invalid reply reconciliation fields")
        if "cause" in keys:
            cause = read_provider_cause(record["cause"])
            if cause is None or cause.to_wire() != record["cause"] or record["body_code"] not in _CAUSE_REASONS:
                raise ValueError("invalid reply reconciliation cause")

    if len(canonical_record_bytes(record)) > _MAX_RESIDENT_RECORD_BYTES:
        raise ValueError("resident reconciliation record exceeds 768-byte bound")
    return record


def validate_reconciliation_list(
    records: object,
    current_window_id: str,
    is_timestamp: Any,
) -> list[dict[str, Any]]:
    """Validate the full canonical resident_reconciliation list."""
    if type(records) is not list or len(records) > _MAX_RESIDENT_RECONCILIATION:
        raise ValueError("invalid resident reconciliation list")
    previous_id = ""
    validated: list[dict[str, Any]] = []
    for item in records:
        row = validate_reconciliation_record(item, current_window_id, is_timestamp)
        aid = row["assignment_id"]
        if previous_id and aid <= previous_id:
            raise ValueError("resident reconciliation records must be strictly sorted and unique")
        previous_id = aid
        validated.append(row)
    return validated


def validate_assignment_ids(ids: object, limit: int) -> list[str]:
    """Validate the current UTC bucket's canonical ascending unique 32-hex assignment_ids."""
    if type(ids) is not list or len(ids) > limit:
        raise ValueError("invalid resident assignment_ids")
    previous = ""
    for item in ids:
        if type(item) is not str or _UUID.fullmatch(item) is None:
            raise ValueError("invalid resident assignment_id entry")
        if previous and item <= previous:
            raise ValueError("resident assignment_ids must be strictly sorted and unique")
        previous = item
    return ids


def format_count(used: int, limit: int) -> str:
    """One shared rendering of a used count against its ceiling, or of a metric with no ceiling."""
    return f"{used} (no ceiling)" if limit == NO_CEILING else f"{used}/{limit}"


def ceiling_percent(snapshot: Any) -> int | None:
    """Highest used percent over the metrics that have a ceiling; None when none has one."""
    percents = [
        getattr(snapshot.used, metric) * 100 // limit
        for metric in ("requests", "tokens", "provider_turns")
        if (limit := getattr(snapshot.limits, metric)) != NO_CEILING
    ]
    return max(percents) if percents else None


def _resident_ceilings(assignments: ResidentAssignmentSnapshot, token_limit: int | None) -> str:
    missing = [
        name for name, uncapped in (
            ("no assignment ceiling", assignments.limit == NO_CEILING),
            ("no token ceiling", token_limit == NO_CEILING),
        ) if uncapped
    ]
    return f", {', '.join(missing)}" if missing else ""


def format_resident_assignment_status(
    assignments: ResidentAssignmentSnapshot | None,
    *,
    header: bool = True,
    token_limit: int | None = None,
) -> str:
    """Shared plain-text renderer for /resident-budget and /status assignment state."""
    if assignments is None:
        return "resident budget: not enabled" if header else ""
    remaining = "" if assignments.limit == NO_CEILING else f" (remaining {assignments.remaining})"
    lines = [
        (
            f"resident budget: enabled ({assignments.window_id} UTC{_resident_ceilings(assignments, token_limit)})"
            if header else f"  assignments ({assignments.window_id} UTC):"
        ),
        f"  window: {assignments.starts_at} .. {assignments.ends_at}",
        f"  assignments: {format_count(assignments.used, assignments.limit)}{remaining}",
        f"  reconciling: {assignments.reconciling}",
    ]
    return "\n".join(lines)


def format_budget_status_lines(budget: Any, *, parent_status: bool = False) -> tuple[str, ...]:
    """Render viewed-session budget lines for /status; child views never inherit resident assignments."""
    label = "root budget" if parent_status else "budget"
    lines = [
        f"{label}: {budget.state}",
        f"  requests: {format_count(budget.used.requests, budget.limits.requests)}",
        f"  tokens: {format_count(budget.used.tokens, budget.limits.tokens)}",
        f"  provider turns: {format_count(budget.used.provider_turns, budget.limits.provider_turns)}",
        f"  in flight: {budget.in_flight}",
    ]
    assignments = None if parent_status else getattr(budget, "assignments", None)
    if assignments is not None:
        lines.extend(format_resident_assignment_status(assignments, header=False).splitlines())
    return tuple(lines)


_RENEWAL_BUCKET_BYTES = len(
    ',"9999-12-30":{"updated_at":"9999-12-30T23:59:59.999999Z",'
    '"used":{"provider_turns":0,"requests":0,"tokens":0}}'
)


def project_publication_bytes(
    ledger: _WindowLedger, raw: bytes, extra_reconciliation: int, *,
    max_attempt_tokens: int, invalid: Callable[[], Exception],
) -> int:
    """Own all v3 capacity reservations for a candidate canonical publication."""
    existing = len(ledger.reconciliation)
    active = existing + extra_reconciliation
    if active > _MAX_RESIDENT_RECONCILIATION:
        raise invalid()
    projected = len(raw)
    for row in ledger.reconciliation:
        encoded_len = len(canonical_record_bytes(row))
        if encoded_len > _MAX_RESIDENT_RECORD_BYTES:
            raise invalid()
        projected += _MAX_RESIDENT_RECORD_BYTES - encoded_len
    projected += extra_reconciliation * _MAX_RESIDENT_RECORD_BYTES
    projected += max(0, active - 1) - max(0, existing - 1)

    # An outbox renewal is already counted in raw. It cannot pay for the next
    # bucket/event pair, even when it describes the current UTC window.
    # A backlog that cannot fit both the next event and a fresh reservation
    # fails closed at publication; no unacknowledged event is discarded.
    renewals = len(ledger.markers) + bool(active)
    if renewals:
        projected += renewals * _worst_case_renewal_bytes(ledger)
    return projected + _settlement_headroom_bytes(ledger, max_attempt_tokens)

def _worst_case_renewal_bytes(ledger: _WindowLedger) -> int:
    """Return the exact worst-case byte growth of one UTC-day rollover bucket and renewal event."""
    renewal_snap = ledger._snapshot(
        "9999-12-30", dict.fromkeys(ledger.limits, 0), 0, "9999-12-30T23:59:59.999999Z",
    )
    renewal_event = ledger._event_payload(
        "renewal", renewal_snap, previous_window_id="0001-01-01", skipped_windows=date.max.toordinal(),
    )
    return _RENEWAL_BUCKET_BYTES + len(canonical_record_bytes(renewal_event)) + 1

def _settlement_headroom_bytes(ledger: _WindowLedger, max_attempt_tokens: int) -> int:
    headroom = 0
    by_window: dict[str, list[dict[str, str]]] = {}
    for marker in ledger.markers:
        by_window.setdefault(marker["window_id"], []).append(marker)
    for window_id, window_markers in by_window.items():
        bucket = ledger.windows[window_id]
        count = len(window_markers)
        max_tokens = bucket.used["tokens"] + count * max_attempt_tokens
        headroom += len(str(max_tokens)) - len(str(bucket.used["tokens"]))
        worst_marker = max(
            window_markers,
            key=lambda item: len(item["source_session_id"]) + len(item["source_kind"]),
        )
        detail = {"metric": "tokens", "source_session_id": worst_marker["source_session_id"],
                  "source_kind": worst_marker["source_kind"]}
        exhausted_snap = ledger._snapshot(
            window_id, {**bucket.used, "tokens": max_tokens}, count, "9999-12-30T23:59:59.999999Z",
        )
        for threshold in ledger.policy.warning_percents:
            if bucket.used["tokens"] * 100 < ledger.limits["tokens"] * threshold:
                warn_tokens = (ledger.limits["tokens"] * threshold + 99) // 100
                warn_snap = ledger._snapshot(
                    window_id,
                    {**bucket.used, "tokens": max(bucket.used["tokens"], warn_tokens)},
                    count,
                    "9999-12-30T23:59:59.999999Z",
                )
                warn_size = max(
                    len(canonical_record_bytes(ledger._event_payload(
                        "warning", snap, threshold_percent=threshold, **detail
                    )))
                    for snap in (warn_snap, exhausted_snap)
                )
                headroom += warn_size + 1
        if bucket.used["tokens"] < ledger.limits["tokens"]:
            exhausted_size = len(canonical_record_bytes(
                ledger._event_payload("exhausted", exhausted_snap, **detail)
            ))
            headroom += exhausted_size + 1
    return headroom

def _require_v3(ledger: Any, error_factory: Any) -> None:
    if ledger is None or getattr(ledger, "version", None) != 3:
        raise error_factory("resident assignment budget is not configured")


def _sorted_insert(rows: list[dict[str, Any]], row: dict[str, Any]) -> int:
    aid = row["assignment_id"]
    for idx, existing in enumerate(rows):
        if existing["assignment_id"] > aid:
            rows.insert(idx, row)
            return idx
    rows.append(row)
    return len(rows) - 1


def _sorted_insert_str(items: list[str], value: str) -> int:
    for idx, existing in enumerate(items):
        if existing > value:
            items.insert(idx, value)
            return idx
    items.append(value)
    return len(items) - 1


def _build_reply_intent_row(
    assignment_id: str,
    reason: ResidentReplyReason,
    envelope: RelayEnvelope,
    reply_intent_at: str,
    window_id: str,
    *,
    reserved_at: str | None = None,
    started_at: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "assignment_id": assignment_id,
        "state": "reply_intent",
        "reply_intent_at": reply_intent_at,
        "reply_id": resident_reply_id(assignment_id),
        "to": envelope.to,
        "in_reply_to": envelope.in_reply_to,
        "kind": envelope.kind,
        "title": envelope.title,
        "body_code": reason,
        "window_id": window_id,
    }
    if envelope.cause is not None and reason in _CAUSE_REASONS:
        row["cause"] = envelope.cause.to_wire()
    if reserved_at is not None:
        row["reserved_at"] = reserved_at
    if started_at is not None:
        row["started_at"] = started_at
    return row


def apply_admit_assignments(
    ledger: Any,
    ids: Any,
    refusal_envelopes: Mapping[str, RelayEnvelope] | None,
    *,
    is_timestamp: Any,
    error_factory: Any,
    item_cls: Any,
    batch_cls: Any,
) -> Any:
    _require_v3(ledger, error_factory)
    if isinstance(ids, (str, bytes)):
        raise error_factory("invalid resident assignment ids")
    id_list = list(ids)
    for aid in id_list:
        if type(aid) is not str or _UUID.fullmatch(aid) is None:
            raise error_factory("invalid resident assignment id")
    if refusal_envelopes is not None:
        for key, env in refusal_envelopes.items():
            if type(key) is not str or _UUID.fullmatch(key) is None or not isinstance(env, RelayEnvelope) or env.in_reply_to != key:
                raise error_factory("invalid resident refusal envelope")

    bucket = ledger.windows[ledger.current]
    assert bucket.assignment_ids is not None and ledger.assignment_limit is not None
    if ledger.assignment_limit == NO_CEILING:
        return _admit_without_ceiling(ledger, id_list, item_cls=item_cls, batch_cls=batch_cls)
    current_ids = set(bucket.assignment_ids)
    by_id = {row["assignment_id"]: row for row in ledger.reconciliation}
    now_ts = max(ledger._observed_at, bucket.updated_at)

    results: list[Any] = []
    seen_in_batch: set[str] = set()
    staged = 0
    hypothetical_over_limit = 0
    stopped = False

    for aid in id_list:
        if stopped:
            results.append(item_cls(aid, "capacity_deferred", None))
            continue
        if aid in seen_in_batch or aid in current_ids or aid in by_id:
            seen_in_batch.add(aid)
            rec = ResidentReconciliation.from_stored(by_id[aid]) if aid in by_id else None
            results.append(item_cls(aid, "duplicate", rec))
            continue
        if len(bucket.assignment_ids) < ledger.assignment_limit:
            row = {"assignment_id": aid, "state": "reserved", "reserved_at": now_ts}
            id_pos = _sorted_insert_str(bucket.assignment_ids, aid)
            row_pos = _sorted_insert(ledger.reconciliation, row)
            if ledger.can_publish(extra_reconciliation=hypothetical_over_limit):
                current_ids.add(aid)
                by_id[aid] = row
                seen_in_batch.add(aid)
                ledger.dirty = True
                ledger.tick(ledger.current)
                staged += 1
                results.append(item_cls(aid, "admitted", ResidentReconciliation.from_stored(row)))
            else:
                del bucket.assignment_ids[id_pos]
                del ledger.reconciliation[row_pos]
                stopped = True
                results.append(item_cls(aid, "capacity_deferred", None))
        elif refusal_envelopes is not None and aid in refusal_envelopes:
            row = _build_reply_intent_row(
                aid, "assignment_limit", refusal_envelopes[aid], now_ts, ledger.current,
            )
            try:
                validate_reconciliation_record(row, ledger.current, is_timestamp)
            except ValueError as exc:
                raise error_factory(str(exc)) from None
            row_pos = _sorted_insert(ledger.reconciliation, row)
            if ledger.can_publish(extra_reconciliation=hypothetical_over_limit):
                by_id[aid] = row
                seen_in_batch.add(aid)
                ledger.dirty = True
                ledger.tick(ledger.current)
                staged += 1
                results.append(item_cls(aid, "limit_refused", ResidentReconciliation.from_stored(row)))
            else:
                del ledger.reconciliation[row_pos]
                stopped = True
                results.append(item_cls(aid, "capacity_deferred", None))
        else:
            if ledger.can_publish(extra_reconciliation=hypothetical_over_limit + 1):
                hypothetical_over_limit += 1
                seen_in_batch.add(aid)
                staged += 1
                results.append(item_cls(aid, "limit_refused", None))
            else:
                stopped = True
                results.append(item_cls(aid, "capacity_deferred", None))

    return batch_cls(tuple(results), project_assignment_snapshot(ledger), staged, ledger.snapshot())


def turn_reserve_bytes(ledger: _WindowLedger, max_attempt_tokens: int) -> tuple[int, int]:
    """Bytes kept free for turn markers while ids are admitted without an assignment ceiling.

    Each reserved or started row, plus a fixed slack, may hold one in-flight
    marker: the marker itself, its UTC rollover reservation, and its counter
    and settlement growth. Window warning and exhaustion events are added once.
    Returns the reserve and the bytes one more reserved row adds to it.
    """
    rows = sum(row["state"] in ("reserved", "started") for row in ledger.reconciliation)
    marker = {
        "id": "f" * 32, "owner_incarnation": "f" * 32, "source_session_id": "f" * 128,
        "source_kind": "notification", "created_at": "9999-12-30T23:59:59.999999Z", "window_id": "9999-12-30",
    }
    digits = len(str(max_attempt_tokens)) + 2 * len(str(NO_CEILING))
    per_marker = len(canonical_record_bytes(marker)) + 1 + _worst_case_renewal_bytes(ledger) + digits
    window = ledger._snapshot(
        ledger.current, dict.fromkeys(ledger.limits, NO_CEILING), 0, "9999-12-30T23:59:59.999999Z",
    )
    detail = {"metric": "tokens", "source_session_id": marker["source_session_id"],
              "source_kind": marker["source_kind"]}
    events = sum(
        len(canonical_record_bytes(ledger._event_payload("warning", window, threshold_percent=p, **detail))) + 1
        for p in ledger.policy.warning_percents
    ) + len(canonical_record_bytes(ledger._event_payload("exhausted", window, **detail))) + 1
    return (rows + _TURN_RESERVE_SLACK) * per_marker + events, per_marker


def _admit_without_ceiling(ledger: _WindowLedger, id_list: list[str], *, item_cls: Any, batch_cls: Any) -> Any:
    """Admit ids with no assignment ceiling: one exact projection per batch, then exact per-id growth.

    An id is admitted only while the projection plus the turn reserve fits the
    ledger, so a flood defers (the inbox item stays new) before turns starve.
    """
    from . import _MAX_ATTEMPT_TOKENS, _MAX_BYTES, _invalid

    bucket = ledger.windows[ledger.current]
    assert bucket.assignment_ids is not None
    current_ids = set(bucket.assignment_ids)
    by_id = {row["assignment_id"]: row for row in ledger.reconciliation}
    now_ts = max(ledger._observed_at, bucket.updated_at)
    raw = ledger.encode_checked()[0]
    projected = project_publication_bytes(ledger, raw, 0, max_attempt_tokens=_MAX_ATTEMPT_TOKENS, invalid=_invalid)
    reserve, per_marker = turn_reserve_bytes(ledger, _MAX_ATTEMPT_TOKENS)
    renewal = _worst_case_renewal_bytes(ledger)
    added: list[str] = []
    results: list[Any] = []
    stopped = False
    for aid in id_list:
        if stopped:
            results.append(item_cls(aid, "capacity_deferred", None))
            continue
        if aid in current_ids or aid in by_id:
            rec = ResidentReconciliation.from_stored(by_id[aid]) if aid in by_id else None
            results.append(item_cls(aid, "duplicate", rec))
            continue
        rows = len(ledger.reconciliation)
        # Exact growth: the quoted id (plus a comma), one reserved row at its full
        # reservation (plus a comma), and the first row's rollover reservation.
        growth = 34 + bool(current_ids) + _MAX_RESIDENT_RECORD_BYTES + bool(rows) + (0 if rows else renewal)
        if rows >= _MAX_RESIDENT_RECONCILIATION or projected + growth + reserve + per_marker > _MAX_BYTES:
            stopped = True
            results.append(item_cls(aid, "capacity_deferred", None))
            continue
        row = {"assignment_id": aid, "state": "reserved", "reserved_at": now_ts}
        _sorted_insert(ledger.reconciliation, row)
        added.append(aid)
        current_ids.add(aid)
        by_id[aid] = row
        projected += growth
        reserve += per_marker
        results.append(item_cls(aid, "admitted", ResidentReconciliation.from_stored(row)))
    if added:
        bucket.assignment_ids = sorted(current_ids)
        ledger.dirty = True
        ledger.tick(ledger.current)
    return batch_cls(tuple(results), project_assignment_snapshot(ledger), len(added), ledger.snapshot())


def apply_mark_started(ledger: Any, ids: Any, *, is_timestamp: Any, error_factory: Any) -> Any:
    _require_v3(ledger, error_factory)
    if isinstance(ids, (str, bytes)):
        raise error_factory("invalid resident assignment ids")
    id_list = list(ids)
    if not id_list:
        raise error_factory("resident execution barrier requires at least one assignment id")
    for aid in id_list:
        if type(aid) is not str or _UUID.fullmatch(aid) is None:
            raise error_factory("invalid resident assignment id")
    unique_ids = set(id_list)
    by_id = {row["assignment_id"]: index for index, row in enumerate(ledger.reconciliation)}
    for aid in unique_ids:
        index = by_id.get(aid)
        if index is None or ledger.reconciliation[index]["state"] != "reserved":
            raise error_factory(f"cannot start assignment {aid}: not in reserved state")
    now_ts = max(ledger._observed_at, ledger.windows[ledger.current].updated_at)
    for aid in sorted(unique_ids):
        index = by_id[aid]
        prev = ledger.reconciliation[index]
        started_row = {
            "assignment_id": aid,
            "state": "started",
            "reserved_at": prev["reserved_at"],
            "started_at": max(prev["reserved_at"], now_ts),
        }
        try:
            validate_reconciliation_record(started_row, ledger.current, is_timestamp)
        except ValueError as exc:
            raise error_factory(str(exc)) from None
        ledger.reconciliation[index] = started_row
    ledger.dirty = True
    ledger.tick(ledger.current)
    return ledger.snapshot()


def apply_stage_terminal_reply(
    ledger: Any,
    assignment_id: str,
    reason: ResidentReplyReason,
    envelope: RelayEnvelope,
    *,
    is_timestamp: Any,
    error_factory: Any,
) -> ReplyIntent:
    _require_v3(ledger, error_factory)
    if (
        type(assignment_id) is not str
        or _UUID.fullmatch(assignment_id) is None
        or type(reason) is not str
        or reason not in RESIDENT_REPLY_REASONS
        or not isinstance(envelope, RelayEnvelope)
        or envelope.in_reply_to != assignment_id
    ):
        raise error_factory("invalid resident terminal reply arguments")
    rid = resident_reply_id(assignment_id)
    for index, row in enumerate(ledger.reconciliation):
        if row["assignment_id"] != assignment_id:
            continue
        if row["state"] in {"reply_intent", "relay_accepted"}:
            if (
                row["reply_id"] != rid
                or row["to"] != envelope.to
                or row["in_reply_to"] != envelope.in_reply_to
                or row["kind"] != envelope.kind
                or row["title"] != envelope.title
                or row["body_code"] != reason
            ):
                raise error_factory("conflicting resident terminal reply intent")
            intent = ResidentReconciliation.from_stored(row).reply_intent()
            assert intent is not None
            return intent
        prev_ts = row.get("started_at") or row["reserved_at"]
        now_ts = max(ledger._observed_at, ledger.windows[ledger.current].updated_at, prev_ts)
        updated = _build_reply_intent_row(
            assignment_id,
            reason,
            envelope,
            now_ts,
            ledger.current,
            reserved_at=row.get("reserved_at"),
            started_at=row.get("started_at"),
        )
        try:
            validate_reconciliation_record(updated, ledger.current, is_timestamp)
        except ValueError as exc:
            raise error_factory(str(exc)) from None
        ledger.reconciliation[index] = updated
        ledger.dirty = True
        ledger.tick(ledger.current)
        intent = ResidentReconciliation.from_stored(updated).reply_intent()
        assert intent is not None
        return intent

    if reason != "assignment_limit":
        raise error_factory("cannot stage terminal reply without active reconciliation row")
    if len(ledger.reconciliation) >= _MAX_RESIDENT_RECONCILIATION:
        raise error_factory("resident reconciliation capacity reached")
    now_ts = max(ledger._observed_at, ledger.windows[ledger.current].updated_at)
    new_row = _build_reply_intent_row(assignment_id, reason, envelope, now_ts, ledger.current)
    try:
        validate_reconciliation_record(new_row, ledger.current, is_timestamp)
    except ValueError as exc:
        raise error_factory(str(exc)) from None
    _sorted_insert(ledger.reconciliation, new_row)
    ledger.dirty = True
    ledger.tick(ledger.current)
    intent = ResidentReconciliation.from_stored(new_row).reply_intent()
    assert intent is not None
    return intent


def apply_mark_replies_accepted(
    ledger: Any, assignment_ids: Sequence[str], *, is_timestamp: Any, error_factory: Any,
) -> Any:
    _require_v3(ledger, error_factory)
    if not all(type(aid) is str and _UUID.fullmatch(aid) for aid in assignment_ids):
        raise error_factory("invalid resident assignment id")
    pending = set(assignment_ids)
    updates = {}
    now_ts = max(ledger._observed_at, ledger.windows[ledger.current].updated_at)
    for index, row in enumerate(ledger.reconciliation):
        if row["assignment_id"] not in pending:
            continue
        pending.remove(row["assignment_id"])
        if row["state"] == "relay_accepted":
            continue
        if row["state"] != "reply_intent":
            raise error_factory(f"cannot mark relay accepted from state {row['state']}")
        updated = {
            **row,
            "state": "relay_accepted",
            "relay_accepted_at": max(now_ts, row["reply_intent_at"]),
        }
        try:
            validate_reconciliation_record(updated, ledger.current, is_timestamp)
        except ValueError as exc:
            raise error_factory(str(exc)) from None
        updates[index] = updated
    if pending:
        raise error_factory("resident reconciliation record not found")
    if updates:
        for index, row in updates.items():
            ledger.reconciliation[index] = row
        ledger.dirty = True
        ledger.tick(ledger.current)
    return ledger.snapshot()


def apply_finish_assignments(
    ledger: Any, assignment_ids: Sequence[str], *, error_factory: Any,
) -> Any:
    _require_v3(ledger, error_factory)
    if not all(type(aid) is str and _UUID.fullmatch(aid) for aid in assignment_ids):
        raise error_factory("invalid resident assignment id")
    finished = set(assignment_ids)
    remaining = []
    for row in ledger.reconciliation:
        if row["assignment_id"] not in finished:
            remaining.append(row)
        elif row["state"] not in {"started", "relay_accepted"}:
            raise error_factory(f"cannot finish assignment in state {row['state']}")
    if len(remaining) != len(ledger.reconciliation):
        ledger.reconciliation[:] = remaining
        ledger.dirty = True
        ledger.tick(ledger.current)
    return ledger.snapshot()
