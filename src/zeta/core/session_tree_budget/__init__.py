"""Internal, durable admission and observed usage for one native session tree."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

from ...protocol.usage import PERSISTED_USAGE_KEYS, TOKEN_USAGE_KEYS
from ...storage_format import (
    ACCEPTED_KEY_SETS,
    StorageFeature,
    feature_enabled,
    open_writer,
)
from ..session_execution import SessionExecutionLease
from ..session_files import (
    SessionError,
    atomic_publish_file,
    open_session_file,
    read_session_file,
    session_directory,
)
from ..thread_call import run_must_complete_thread_call
from ._resident import (
    _MAX_RESIDENT_RECONCILIATION,
    _MAX_RESIDENT_RECORD_BYTES,
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_TOKEN_LIMIT,
    AssignmentAdmissionStatus,
    RelayEnvelope,
    ReplyIntent,
    ResidentAssignmentSnapshot,
    ResidentReconciliation,
    ResidentReplyReason,
    apply_admit_assignments,
    apply_finish_assignment,
    apply_mark_relay_accepted,
    apply_mark_started,
    apply_stage_terminal_reply,
    canonical_record_bytes,
    validate_assignment_ids,
    validate_reconciliation_list,
)
from ._resident import (
    RESIDENT_RECONCILIATION_STATES as RESIDENT_RECONCILIATION_STATES,
)
from ._resident import (
    RESIDENT_REPLY_REASONS as RESIDENT_REPLY_REASONS,
)
from ._resident import (
    ResidentReconciliationState as ResidentReconciliationState,
)
from ._resident import (
    format_budget_status_lines as format_budget_status_lines,
)
from ._resident import (
    format_resident_assignment_status as format_resident_assignment_status,
)
from ._resident import (
    render_resident_reply_body as render_resident_reply_body,
)
from ._resident import (
    resident_reply_id as resident_reply_id,
)

_SIDECAR = "session_tree_budget.json"
_LOCK = ".session-tree-budget.lock"
_MAX_BYTES = 1024 * 1024
_MAX_LIMIT = 2**63 - 1
# Usage components fit signed 64 bits, but their sum and the ledger need not.
_MAX_ATTEMPT_TOKENS = len(TOKEN_USAGE_KEYS) * _MAX_LIMIT
_WARNING_PERCENT = 80
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SOURCE_ID = re.compile(r"[A-Za-z0-9_:-]{1,128}")
_UUID = re.compile(r"[0-9a-f]{32}")
_EVENT_ID = re.compile(r"[0-9a-f]{64}")
_DAY = timedelta(days=1)

BudgetMetric = Literal["requests", "tokens", "provider_turns"]
BudgetPurpose = Literal["foreground", "background", "notification", "compaction", "memory"]
BudgetState = Literal["active", "warning", "exhausted"]
CrossingKind = Literal["warning", "exhausted"]
_METRICS = get_args(BudgetMetric)
_CROSSINGS = get_args(CrossingKind)
# Kinds that run beside a session's agent loop. Each gets its own in-flight
# slot; foreground, background, and notification turns share one.
_BACKGROUND_SLOTS = frozenset({"compaction", "memory"})


def _attempt_slot(session_id: str, kind: str) -> tuple[str, str]:
    """The one-in-flight key: at most one unsettled attempt per session per slot."""
    return session_id, kind if kind in _BACKGROUND_SLOTS else "foreground"


class BudgetError(SessionError):
    """The root ledger could not be safely used."""


class BudgetEnableBusy(BudgetError):
    """The existing tree cannot safely begin accounting at zero."""


class BudgetConflict(BudgetError):
    def __init__(
        self,
        limits: BudgetLimits,
        policy: BudgetWindowPolicy | None = None,
        *,
        window_conflict: bool = False,
        assignment_limit: int | None = None,
    ) -> None:
        super().__init__("session tree budget limits are immutable")
        self.limits = limits
        self.policy = policy
        self.assignment_limit = assignment_limit
        self.window_conflict = window_conflict or policy is not None or assignment_limit is not None


class BudgetRefusal(BudgetError):
    def __init__(self, reason: Literal["exhausted", "in_flight"], snapshot: BudgetSnapshot | BudgetWindowSnapshot):
        super().__init__(
            "session tree usage budget exhausted" if reason == "exhausted"
            else "session tree budget admission refused: in_flight"
        )
        self.code = (
            "session_tree_budget_exhausted" if reason == "exhausted"
            else "session_tree_budget_in_flight"
        )
        self.provider_error = False
        self.reason = reason
        self.snapshot = snapshot


class BudgetCapacityRefusal(BudgetError):
    """Typed pre-dispatch refusal when version-3 active-row or settlement reservation blocks publication."""

    def __init__(self, snapshot: BudgetSnapshot | BudgetWindowSnapshot) -> None:
        super().__init__("session tree budget capacity reserved")
        self.code = "session_tree_budget_capacity_reserved"
        self.reason = "resident_reservation"
        self.provider_error = False
        self.snapshot = snapshot


class ExternalHarnessBudgetRefusal(BudgetError):
    code = "session_tree_budget_external_harness"

    def __init__(self) -> None:
        super().__init__("external harness child refused: session tree usage budget is configured")


class BudgetUsageError(BudgetError):
    """Invalid observed usage; the attempt was retired without adding tokens."""


def _count(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


class UtcWindowClock(Protocol):
    def utc_now(self) -> datetime: ...


class _SystemUtcClock:
    def utc_now(self) -> datetime:
        return datetime.now(UTC)


def _validate_window_policy(kind: object, values: object) -> None:
    if (type(kind) is not str or kind != "utc_day"
            or type(values) is not tuple or not 1 <= len(values) <= 8
            or not all(_count(v, 1, 99) for v in values)
            or any(values[i - 1] >= values[i] for i in range(1, len(values)))):
        raise _invalid()


def _window_policy_parts(value: object) -> tuple[str, tuple[int, ...]]:
    row = _object(value, "kind", "warning_percents")
    if type(row["warning_percents"]) is not list:
        raise _invalid()
    return row["kind"], tuple(row["warning_percents"])


@dataclass(frozen=True, slots=True)
class BudgetWindowPolicy:
    warning_percents: tuple[int, ...]
    kind: Literal["utc_day"] = "utc_day"

    def __post_init__(self) -> None:
        _validate_window_policy(self.kind, self.warning_percents)

    @classmethod
    def from_mapping(cls, value: object) -> BudgetWindowPolicy:
        kind, percents = _window_policy_parts(value)
        return cls(percents, kind)

    def to_wire(self) -> dict[str, Any]:
        return {"kind": self.kind, "warning_percents": list(self.warning_percents)}


@dataclass(frozen=True, slots=True)
class BudgetCounters:
    requests: int
    tokens: int
    provider_turns: int


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    request_limit: int
    token_limit: int
    provider_turn_limit: int

    def __post_init__(self) -> None:
        if not all(_count(value, 1, _MAX_LIMIT) for value in asdict(self).values()):
            raise BudgetError("invalid session tree budget limits")

    @classmethod
    def from_mapping(cls, value: object) -> BudgetLimits:
        return cls(**_object(value, "request_limit", "token_limit", "provider_turn_limit"))

    @classmethod
    def from_counters(cls, counters: BudgetCounters) -> BudgetLimits:
        return cls(counters.requests, counters.tokens, counters.provider_turns)

    def _counters(self) -> BudgetCounters:
        return BudgetCounters(self.request_limit, self.token_limit, self.provider_turn_limit)


RESIDENT_LIMITS = BudgetLimits(_MAX_LIMIT, RESIDENT_TOKEN_LIMIT, _MAX_LIMIT)
RESIDENT_WINDOW_POLICY = BudgetWindowPolicy((80,))
_RESIDENT_LIMIT_DICT = asdict(RESIDENT_LIMITS._counters())


def _validate_resident_config(
    limits: BudgetLimits | None,
    window_policy: BudgetWindowPolicy | None,
    assignment_limit: int | None,
) -> None:
    if assignment_limit is None:
        return
    if (
        not _count(assignment_limit, RESIDENT_ASSIGNMENT_LIMIT, RESIDENT_ASSIGNMENT_LIMIT)
        or limits != RESIDENT_LIMITS
        or window_policy != RESIDENT_WINDOW_POLICY
    ):
        raise BudgetError("invalid resident session tree budget configuration")


@dataclass(frozen=True, slots=True)
class BudgetSource:
    session_id: str
    kind: BudgetPurpose

    def __post_init__(self) -> None:
        if (not _matches(self.session_id, _SOURCE_ID) or type(self.kind) is not str
                or self.kind not in get_args(BudgetPurpose)):
            raise BudgetError("invalid session tree budget source")


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    root_session_id: str
    state: BudgetState
    warning_percent: int
    limits: BudgetCounters
    used: BudgetCounters
    remaining: BudgetCounters
    exhausted: tuple[BudgetMetric, ...]
    in_flight: int
    updated_at: str

    def to_wire(self) -> dict[str, Any]:
        return {**asdict(self), "exhausted": list(self.exhausted)}

    @classmethod
    def from_wire(cls, value: object) -> BudgetSnapshot:
        row = _object(value, "root_session_id", "state", "warning_percent", "limits", "used",
                      "remaining", "exhausted", "in_flight", "updated_at")
        limits, used, remaining = (_object(row[key], *_METRICS) for key in ("limits", "used", "remaining"))
        if (not _matches(row["root_session_id"], _ID) or not _timestamp(row["updated_at"])
                or not _count(row["warning_percent"], _WARNING_PERCENT, _WARNING_PERCENT)
                or not _count(row["in_flight"], 0, _MAX_LIMIT)
                or not all(_count(v, 1, _MAX_LIMIT) for v in limits.values())
                or not all(_count(v, 0, limits[m] if m != "tokens" else _MAX_LIMIT * _MAX_ATTEMPT_TOKENS)
                           for m, v in used.items())
                or row["in_flight"] > used["requests"]
                or not all(_count(remaining[m], max(0, limits[m] - used[m]), max(0, limits[m] - used[m]))
                           for m in _METRICS)):
            raise _invalid()
        crossed = _crossed(used, limits)
        exhausted = crossed["exhausted"]
        state = "exhausted" if exhausted else "warning" if crossed["warning"] else "active"
        if row["state"] != state or row["exhausted"] != exhausted:
            raise _invalid()
        return cls(row["root_session_id"], state, _WARNING_PERCENT, BudgetCounters(**limits),
                   BudgetCounters(**used), BudgetCounters(**remaining), tuple(exhausted),
                   row["in_flight"], row["updated_at"])

    @property
    def percent(self) -> int:
        return max(getattr(self.used, metric) * 100 // getattr(self.limits, metric) for metric in _METRICS)


@dataclass(frozen=True, slots=True)
class BudgetWindowSnapshot:
    root_session_id: str
    state: BudgetState
    kind: Literal["utc_day"]
    window_id: str
    starts_at: str
    ends_at: str
    warning_percents: tuple[int, ...]
    limits: BudgetCounters
    used: BudgetCounters
    remaining: BudgetCounters
    exhausted: tuple[BudgetMetric, ...]
    in_flight: int
    updated_at: str
    next_warning_percent: int | None
    assignments: ResidentAssignmentSnapshot | None = None

    def to_wire(self, *, include_assignments: bool = False) -> dict[str, Any]:
        wire = {
            **asdict(self),
            "exhausted": list(self.exhausted),
            "warning_percents": list(self.warning_percents),
        }
        if include_assignments and self.assignments is not None:
            wire["assignments"] = self.assignments.to_wire()
        else:
            wire.pop("assignments", None)
        return wire

    @property
    def percent(self) -> int:
        return max(getattr(self.used, metric) * 100 // getattr(self.limits, metric) for metric in _METRICS)

    @classmethod
    def from_wire(cls, value: object) -> BudgetWindowSnapshot:
        if type(value) is not dict:
            raise _invalid()
        root, window, stamp = (value.get(k) for k in ("root_session_id", "window_id", "updated_at"))
        _window_date(window)
        limits, used = (_object(value.get(k), *_METRICS) for k in ("limits", "used"))
        in_flight = value.get("in_flight")
        policy = BudgetWindowPolicy.from_mapping({k: value.get(k) for k in ("kind", "warning_percents")})
        if (not _matches(root, _ID) or not _timestamp(stamp) or not _count(in_flight, 0, _MAX_LIMIT)
                or not all(_count(v, 1, _MAX_LIMIT) for v in limits.values())):
            raise _invalid()
        _Bucket(used, stamp).validate(window, stamp[:10], limits, in_flight)
        assignments: ResidentAssignmentSnapshot | None = None
        if "assignments" in value:
            try:
                assignments = ResidentAssignmentSnapshot.from_wire(value["assignments"])
            except ValueError:
                raise _invalid() from None
            if (
                limits != _RESIDENT_LIMIT_DICT
                or policy != RESIDENT_WINDOW_POLICY
                or assignments.window_id != window
            ):
                raise _invalid()
        snapshot = _WindowLedger(root, limits, policy, window, {}, [], [])._snapshot(
            window, used, in_flight, stamp, assignments=assignments,
        )
        if _ledger_bytes(value, canonical=True) != _ledger_bytes(
            snapshot.to_wire(include_assignments=assignments is not None), canonical=True
        ):
            raise _invalid()
        return snapshot


@dataclass(frozen=True, slots=True)
class AssignmentAdmissionItem:
    assignment_id: str
    status: AssignmentAdmissionStatus
    reconciliation: ResidentReconciliation | None = None


@dataclass(frozen=True, slots=True)
class AssignmentAdmissionBatch:
    items: tuple[AssignmentAdmissionItem, ...]
    assignments: ResidentAssignmentSnapshot
    available_reconciliation: int
    window_snapshot: BudgetWindowSnapshot


def compare_budget_config(
    snapshot: BudgetSnapshot | BudgetWindowSnapshot,
    limits: BudgetLimits | None,
    window_policy: BudgetWindowPolicy | None,
    *,
    assignment_limit: int | None = None,
    allow_resident_upgrade: bool = False,
) -> None:
    current = BudgetLimits.from_counters(snapshot.limits)
    policy = BudgetWindowPolicy(snapshot.warning_percents) if isinstance(snapshot, BudgetWindowSnapshot) else None
    current_assignment_limit = (
        snapshot.assignments.limit
        if isinstance(snapshot, BudgetWindowSnapshot) and snapshot.assignments is not None
        else None
    )
    if (
        allow_resident_upgrade
        and assignment_limit is not None
        and current_assignment_limit is None
        and limits == current
        and window_policy == policy
    ):
        return
    if limits != current or window_policy != policy or assignment_limit != current_assignment_limit:
        raise BudgetConflict(
            current,
            policy,
            window_conflict=(
                window_policy is not None
                or policy is not None
                or assignment_limit is not None
                or current_assignment_limit is not None
            ),
            assignment_limit=current_assignment_limit,
        )


@dataclass(frozen=True, slots=True)
class BudgetCrossing:
    metric: BudgetMetric
    transition: CrossingKind
    source: BudgetSource


@dataclass(frozen=True, slots=True)
class BudgetUpdate:
    snapshot: BudgetSnapshot | BudgetWindowSnapshot | None
    crossings: tuple[BudgetCrossing, ...] = ()


def parse_crossing(value: object) -> tuple[BudgetCrossing, BudgetSnapshot]:
    row = _object(value, "transition", "metric", "source_session_id", "source_kind", "session_tree_budget")
    snapshot = BudgetSnapshot.from_wire(row["session_tree_budget"])
    transition, metric = row["transition"], row["metric"]
    if transition not in _CROSSINGS or metric not in _METRICS:
        raise _invalid()
    if metric not in _crossed(asdict(snapshot.used), asdict(snapshot.limits))[transition]:
        raise _invalid()
    return BudgetCrossing(metric, transition, BudgetSource(row["source_session_id"], row["source_kind"])), snapshot


@dataclass(frozen=True, slots=True)
class TurnLease:
    _owner: SessionTreeBudget
    source: BudgetSource
    update: BudgetUpdate

    async def admit_attempt(self) -> AttemptLease:
        return await self._owner.admit_attempt(self)


@dataclass(frozen=True, slots=True)
class AttemptLease:
    _owner: SessionTreeBudget
    _id: str | None
    source: BudgetSource
    update: BudgetUpdate

    async def settle(self, usage: Mapping[str, Any] | None) -> BudgetUpdate:
        return await self._owner.settle_attempt(self, usage)


def _invalid() -> BudgetError:
    return BudgetError("invalid session tree budget data")


def _object(value: object, *keys: str) -> dict[str, Any]:
    if type(value) is not dict or value.keys() != set(keys):
        raise _invalid()
    return value


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _invalid()
    return result


def _matches(value: object, pattern: re.Pattern[str]) -> bool:
    return type(value) is str and pattern.fullmatch(value) is not None


def _stamp(now: datetime) -> str:
    return now.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _timestamp(value: object) -> bool:
    if type(value) is not str or len(value) != 27 or not value.endswith("Z"):
        return False
    try:
        return _stamp(datetime.fromisoformat(value)) == value
    except ValueError:
        return False


def _crossed(used: dict, limits: dict) -> dict[str, list[BudgetMetric]]:
    return {
        "warning": [m for m in _METRICS if used[m] * 100 >= limits[m] * _WARNING_PERCENT],
        "exhausted": [m for m in _METRICS if used[m] >= limits[m]],
    }


@dataclass(slots=True)
class _Ledger:
    root: str
    limits: dict[str, int]
    used: dict[str, int]
    markers: list[dict[str, str]]
    updated_at: str
    dirty: bool = field(init=False, default=False)

    @classmethod
    def parse(cls, value: object, root: str) -> _Ledger:
        data = _object(value, "version", "root_session_id", "limits", "used",
                       "in_flight_attempts", "crossed", "updated_at")
        updated_at = data["updated_at"]
        if (not _count(data["version"], 1, 1) or data["root_session_id"] != root
                or not _timestamp(updated_at)):
            raise _invalid()
        limits = _object(data["limits"], *_METRICS)
        used = _object(data["used"], *_METRICS)
        markers = data["in_flight_attempts"]
        if (not all(_count(v, 1, _MAX_LIMIT) for v in limits.values())
                or not _count(used["requests"], 0, limits["requests"])
                or not _count(used["provider_turns"], 0, limits["provider_turns"])
                or (used["requests"] and not used["provider_turns"])
                or type(markers) is not list or len(markers) > used["requests"]
                or not _count(used["tokens"], 0,
                              (used["requests"] - len(markers)) * _MAX_ATTEMPT_TOKENS)
                or data["crossed"] != _crossed(used, limits)):
            raise _invalid()
        slots, ids = set(), set()
        for marker in markers:
            item = _object(marker, "id", "owner_incarnation", "source_session_id",
                           "source_kind", "created_at")
            source = BudgetSource(item["source_session_id"], item["source_kind"])
            if (not _matches(item["id"], _UUID) or not _matches(item["owner_incarnation"], _UUID)
                    or not _timestamp(item["created_at"]) or item["created_at"] > updated_at
                    or _attempt_slot(source.session_id, source.kind) in slots or item["id"] in ids):
                raise _invalid()
            slots.add(_attempt_slot(source.session_id, source.kind))
            ids.add(item["id"])
        return cls(root, limits, used, markers, updated_at)

    def encode(self) -> bytes:
        data = {
            "version": 1, "root_session_id": self.root, "limits": self.limits,
            "used": self.used, "in_flight_attempts": self.markers,
            "crossed": _crossed(self.used, self.limits), "updated_at": self.updated_at,
        }
        return _ledger_bytes(data)

    def encode_checked(self) -> tuple[bytes, int]:
        raw = self.encode()
        return raw, len(raw)

    def tick(self, now: datetime) -> str:
        self.dirty = True
        self.updated_at = max(self.updated_at, _stamp(now))
        return self.updated_at

    def snapshot(self) -> BudgetSnapshot:
        crossed = _crossed(self.used, self.limits)
        exhausted = tuple(crossed["exhausted"])
        return BudgetSnapshot(
            self.root, "exhausted" if exhausted else "warning" if crossed["warning"] else "active",
            _WARNING_PERCENT, BudgetCounters(**self.limits), BudgetCounters(**self.used),
            BudgetCounters(**{m: max(0, self.limits[m] - self.used[m]) for m in _METRICS}),
            exhausted, len(self.markers), self.updated_at,
        )

    def charge(self, metric: BudgetMetric, amount: int, source: BudgetSource) -> BudgetUpdate:
        before = _crossed(self.used, self.limits)
        self.used[metric] += amount
        after = _crossed(self.used, self.limits)
        return BudgetUpdate(self.snapshot(), tuple(
            BudgetCrossing(m, kind, source)
            for m in _METRICS for kind in _CROSSINGS
            if m in after[kind] and m not in before[kind]
        ))


def _raw_ledger_bytes(data: dict, *, canonical: bool = False) -> bytes:
    return (json.dumps(data, separators=(",", ":"), sort_keys=canonical) + "\n").encode()


def _ledger_bytes(data: dict, *, canonical: bool = False) -> bytes:
    encoded = _raw_ledger_bytes(data, canonical=canonical)
    if len(encoded) > _MAX_BYTES:
        raise BudgetError("session tree budget ledger exceeds size limit")
    return encoded


def _window_date(value: object) -> date:
    if type(value) is str and len(value) == 10:
        try:
            day = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            # Every admitted day must have a representable exclusive end.
            if day != date.max and day.isoformat() == value:
                return day
    raise _invalid()


def _window_event_id(root: str, window: str, transition: str, detail: dict) -> str:
    identity = (root, window, transition, detail.get("metric"),
                detail.get("threshold_percent"), detail.get("previous_window_id"))
    return hashlib.sha256(b"zeta.session_tree_budget_windows_v1\0" + json.dumps(
        identity, separators=(",", ":"),
    ).encode()).hexdigest()


_V2_KEYS = ACCEPTED_KEY_SETS["zeta.session_tree_budget_windows_v1"] - {"resident_reconciliation"}
_V3_KEYS = ACCEPTED_KEY_SETS["zeta.session_tree_budget_windows_v1"]
_RENEWAL_BUCKET_BYTES = len(
    ',"9999-12-30":{"updated_at":"9999-12-30T23:59:59.999999Z",'
    '"used":{"provider_turns":0,"requests":0,"tokens":0}}'
)


@dataclass(slots=True)
class _Bucket:
    used: dict[str, int]
    updated_at: str
    assignment_ids: list[str] | None = None

    def validate(self, window: str, current: str, limits: dict, in_flight: int) -> None:
        if (not _timestamp(self.updated_at) or not window <= self.updated_at[:10] <= current
                or not _count(self.used["requests"], in_flight, limits["requests"])
                or not _count(self.used["provider_turns"], 0, limits["provider_turns"])
                or not _count(self.used["tokens"], 0,
                              (self.used["requests"] - in_flight) * _MAX_ATTEMPT_TOKENS)):
            raise _invalid()

    def to_stored(self) -> dict[str, Any]:
        row: dict[str, Any] = {"used": self.used, "updated_at": self.updated_at}
        if self.assignment_ids is not None:
            row["assignment_ids"] = self.assignment_ids
        return row


@dataclass(slots=True)
class _WindowLedger:
    root: str
    limits: dict[str, int]
    policy: BudgetWindowPolicy
    current: str
    windows: dict[str, _Bucket]
    markers: list[dict[str, str]]
    outbox: list[dict[str, Any]]
    version: int = 2
    assignment_limit: int | None = None
    reconciliation: list[dict[str, Any]] = field(default_factory=list)
    dirty: bool = field(init=False, default=False)
    _observed_at: str = field(init=False, default="")

    @classmethod
    def initial(cls, root: str, limits: dict[str, int], policy: BudgetWindowPolicy,
                now: datetime) -> _WindowLedger:
        current = now.date().isoformat()
        _window_date(current)
        return cls(root, limits, policy, current,
                   {current: _Bucket(dict.fromkeys(_METRICS, 0), _stamp(now))}, [], [])

    @classmethod
    def initial_resident(cls, root: str, now: datetime) -> _WindowLedger:
        current = now.date().isoformat()
        _window_date(current)
        return cls(
            root,
            dict(_RESIDENT_LIMIT_DICT),
            RESIDENT_WINDOW_POLICY,
            current,
            {current: _Bucket(dict.fromkeys(_METRICS, 0), _stamp(now), assignment_ids=[])},
            [],
            [],
            version=3,
            assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
            reconciliation=[],
        )

    @classmethod
    def parse(cls, value: object, root: str) -> _WindowLedger:
        if type(value) is not dict:
            raise _invalid()
        version = value.get("version")
        if _count(version, 2, 2):
            data = _object(value, *_V2_KEYS)
        elif _count(version, 3, 3):
            data = _object(value, *_V3_KEYS)
        else:
            raise _invalid()
        if data["root_session_id"] != root:
            raise _invalid()
        if version == 2:
            config = _object(data["config"], "limits", "policy")
            assignment_limit = None
        else:
            config = _object(data["config"], "limits", "policy", "assignment_limit")
            assignment_limit = config["assignment_limit"]
            if not _count(assignment_limit, RESIDENT_ASSIGNMENT_LIMIT, RESIDENT_ASSIGNMENT_LIMIT):
                raise _invalid()
        limits = _object(config["limits"], *_METRICS)
        policy = BudgetWindowPolicy.from_mapping(config["policy"])
        if version == 3 and (limits != _RESIDENT_LIMIT_DICT or policy != RESIDENT_WINDOW_POLICY):
            raise _invalid()
        current, windows, markers, outbox = (
            data[k] for k in ("current_window_id", "windows", "in_flight_attempts", "outbox")
        )
        _window_date(current)
        if (not all(_count(v, 1, _MAX_LIMIT) for v in limits.values())
                or type(windows) is not dict or current not in windows
                or type(markers) is not list or type(outbox) is not list):
            raise _invalid()
        buckets = {}
        for window, bucket in windows.items():
            _window_date(window)
            if window > current:
                raise _invalid()
            if version == 3 and window == current:
                row = _object(bucket, "used", "updated_at", "assignment_ids")
                try:
                    assignment_ids = validate_assignment_ids(row["assignment_ids"])
                except ValueError:
                    raise _invalid() from None
                buckets[window] = _Bucket(
                    _object(row["used"], *_METRICS), row["updated_at"], assignment_ids=list(assignment_ids),
                )
            else:
                row = _object(bucket, "used", "updated_at")
                buckets[window] = _Bucket(_object(row["used"], *_METRICS), row["updated_at"])
        reconciliation: list[dict[str, Any]] = []
        if version == 3:
            try:
                reconciliation = validate_reconciliation_list(
                    data["resident_reconciliation"], current, _timestamp,
                )
            except ValueError:
                raise _invalid() from None
        ledger = cls(
            root, limits, policy, current, buckets, markers, outbox,
            version=version, assignment_limit=assignment_limit, reconciliation=reconciliation,
        )
        counts, latest_marker = ledger._validate_markers()
        for window, bucket in buckets.items():
            bucket.validate(window, current, limits, counts.get(window, 0))
            if counts.get(window, 0) and bucket.updated_at < latest_marker[window]:
                raise _invalid()
        referenced = ledger._validate_outbox()
        if buckets.keys() != {current, *counts, *referenced}:
            raise _invalid()
        if version == 3:
            raw, projected = ledger.encode_checked()
            if len(raw) > _MAX_BYTES or projected > _MAX_BYTES:
                raise _invalid()
        return ledger

    def _validate_markers(self) -> tuple[dict[str, int], dict[str, str]]:
        slots, ids = set(), set()
        counts, latest = {}, {}
        for marker in self.markers:
            item = _object(marker, "id", "owner_incarnation", "source_session_id",
                           "source_kind", "created_at", "window_id")
            source = BudgetSource(item["source_session_id"], item["source_kind"])
            window, created = item["window_id"], item["created_at"]
            _window_date(window)
            if (window not in self.windows or not _timestamp(created) or created[:10] != window
                    or not _matches(item["id"], _UUID) or not _matches(item["owner_incarnation"], _UUID)
                    or _attempt_slot(source.session_id, source.kind) in slots or item["id"] in ids):
                raise _invalid()
            slots.add(_attempt_slot(source.session_id, source.kind))
            ids.add(item["id"])
            counts[window] = counts.get(window, 0) + 1
            latest[window] = max(latest.get(window, ""), created)
        return counts, latest

    def _validate_outbox(self) -> set[str]:
        ids, renewals, referenced = set(), set(), set()
        for event in self.outbox:
            snapshot = parse_window_event(event)
            window, event_id = snapshot.window_id, event["event_id"]
            bucket = self.windows.get(window)
            if (bucket is None or snapshot.root_session_id != self.root or snapshot.limits != BudgetCounters(**self.limits)
                    or snapshot.warning_percents != self.policy.warning_percents or event_id in ids
                    or not snapshot.updated_at <= bucket.updated_at
                    or any(getattr(snapshot.used, m) > bucket.used[m] for m in _METRICS)):
                raise _invalid()
            if event["transition"] == "renewal":
                if window in renewals:
                    raise _invalid()
                renewals.add(window)
            ids.add(event_id)
            referenced.add(window)
        return referenced

    def _payload(self) -> dict[str, Any]:
        config: dict[str, Any] = {"limits": self.limits, "policy": self.policy.to_wire()}
        if self.version == 3:
            assert self.assignment_limit is not None
            config["assignment_limit"] = self.assignment_limit
        payload: dict[str, Any] = {
            "version": self.version,
            "root_session_id": self.root,
            "config": config,
            "current_window_id": self.current,
            "windows": {k: v.to_stored() for k, v in self.windows.items()},
            "in_flight_attempts": self.markers,
            "outbox": self.outbox,
        }
        if self.version == 3:
            payload["resident_reconciliation"] = self.reconciliation
        return payload

    def encode(self) -> bytes:
        return _ledger_bytes(self._payload(), canonical=True)

    def encode_checked(self, *, extra_reconciliation: int = 0) -> tuple[bytes, int]:
        if self.version != 3:
            raw = self.encode()
            return raw, len(raw)
        raw = _raw_ledger_bytes(self._payload(), canonical=True)
        return raw, self._project_v3_publication(raw, extra_reconciliation)

    def can_publish(self, *, extra_reconciliation: int) -> bool:
        try:
            raw, projected = self.encode_checked(extra_reconciliation=extra_reconciliation)
        except BudgetError:
            return False
        return len(raw) <= _MAX_BYTES and projected <= _MAX_BYTES

    def _project_v3_publication(self, raw: bytes, extra_reconciliation: int) -> int:
        """Own all v3 capacity reservations for a candidate canonical publication."""
        existing = len(self.reconciliation)
        active = existing + extra_reconciliation
        if active > _MAX_RESIDENT_RECONCILIATION:
            raise _invalid()
        projected = len(raw)
        for row in self.reconciliation:
            encoded_len = len(canonical_record_bytes(row))
            if encoded_len > _MAX_RESIDENT_RECORD_BYTES:
                raise _invalid()
            projected += _MAX_RESIDENT_RECORD_BYTES - encoded_len
        projected += extra_reconciliation * _MAX_RESIDENT_RECORD_BYTES
        projected += max(0, active - 1) - max(0, existing - 1)

        # An outbox renewal is already counted in raw. It cannot pay for the next
        # bucket/event pair, even when it describes the current UTC window.
        # A backlog that cannot fit both the next event and a fresh reservation
        # fails closed at publication; no unacknowledged event is discarded.
        renewals = len(self.markers) + bool(active)
        if renewals:
            projected += renewals * self._worst_case_renewal_bytes()
        return projected + self._settlement_headroom_bytes()

    def _worst_case_renewal_bytes(self) -> int:
        """Return the exact worst-case byte growth of one UTC-day rollover bucket and renewal event."""
        renewal_snap = self._snapshot(
            "9999-12-30", dict.fromkeys(_METRICS, 0), 0, "9999-12-30T23:59:59.999999Z",
        )
        renewal_event = self._event_payload(
            "renewal", renewal_snap, previous_window_id="0001-01-01", skipped_windows=date.max.toordinal(),
        )
        return _RENEWAL_BUCKET_BYTES + len(canonical_record_bytes(renewal_event)) + 1

    def _settlement_headroom_bytes(self) -> int:
        headroom = 0
        by_window: dict[str, list[dict[str, str]]] = {}
        for marker in self.markers:
            by_window.setdefault(marker["window_id"], []).append(marker)
        for window_id, window_markers in by_window.items():
            bucket = self.windows[window_id]
            count = len(window_markers)
            max_tokens = bucket.used["tokens"] + count * _MAX_ATTEMPT_TOKENS
            headroom += len(str(max_tokens)) - len(str(bucket.used["tokens"]))
            worst_marker = max(
                window_markers,
                key=lambda item: len(item["source_session_id"]) + len(item["source_kind"]),
            )
            source = BudgetSource(worst_marker["source_session_id"], worst_marker["source_kind"])
            detail = {"metric": "tokens", "source_session_id": source.session_id, "source_kind": source.kind}
            exhausted_snap = self._snapshot(
                window_id, {**bucket.used, "tokens": max_tokens}, count, "9999-12-30T23:59:59.999999Z",
            )
            for threshold in self.policy.warning_percents:
                if bucket.used["tokens"] * 100 < self.limits["tokens"] * threshold:
                    warn_tokens = (self.limits["tokens"] * threshold + 99) // 100
                    warn_snap = self._snapshot(
                        window_id,
                        {**bucket.used, "tokens": max(bucket.used["tokens"], warn_tokens)},
                        count,
                        "9999-12-30T23:59:59.999999Z",
                    )
                    warn_size = max(
                        len(canonical_record_bytes(self._event_payload(
                            "warning", snap, threshold_percent=threshold, **detail
                        )))
                        for snap in (warn_snap, exhausted_snap)
                    )
                    headroom += warn_size + 1
            if bucket.used["tokens"] < self.limits["tokens"]:
                exhausted_size = len(canonical_record_bytes(
                    self._event_payload("exhausted", exhausted_snap, **detail)
                ))
                headroom += exhausted_size + 1
        return headroom

    def advance(self, now: datetime) -> None:
        self._observed_at = _stamp(now)
        day = now.date().isoformat()
        if day <= self.current:
            return
        skipped = (_window_date(day) - _window_date(self.current)).days - 1
        previous, self.current = self.current, day
        if self.version == 3:
            self.windows[previous].assignment_ids = None
            self.windows[day] = _Bucket(dict.fromkeys(_METRICS, 0), self._observed_at, assignment_ids=[])
        else:
            self.windows[day] = _Bucket(dict.fromkeys(_METRICS, 0), self._observed_at)
        self.dirty = True
        self._emit("renewal", self.snapshot(), previous_window_id=previous, skipped_windows=skipped)

    def prune(self) -> None:
        keep = {self.current, *(m["window_id"] for m in self.markers),
                *(e["window_id"] for e in self.outbox)}
        self.windows = {key: self.windows[key] for key in keep}

    @property
    def used(self) -> dict[str, int]:
        return self.windows[self.current].used

    def tick(self, window: str) -> str:
        self.dirty = True
        bucket = self.windows[window]
        bucket.updated_at = max(bucket.updated_at, self._observed_at)
        return bucket.updated_at

    def assignment_snapshot(self) -> ResidentAssignmentSnapshot | None:
        if self.version != 3:
            return None
        bucket = self.windows[self.current]
        assert bucket.assignment_ids is not None and self.assignment_limit is not None
        start, end = self.current, (_window_date(self.current) + _DAY).isoformat()
        used = len(bucket.assignment_ids)
        return ResidentAssignmentSnapshot(
            window_id=self.current,
            starts_at=f"{start}T00:00:00Z",
            ends_at=f"{end}T00:00:00Z",
            limit=self.assignment_limit,
            used=used,
            remaining=self.assignment_limit - used,
            reconciling=len(self.reconciliation),
        )

    def snapshot(self, window: str | None = None) -> BudgetWindowSnapshot:
        window = window or self.current
        bucket = self.windows[window]
        assignments = self.assignment_snapshot() if window == self.current else None
        return self._snapshot(
            window,
            bucket.used,
            sum(m["window_id"] == window for m in self.markers),
            bucket.updated_at,
            assignments=assignments,
        )

    def _snapshot(
        self,
        window: str,
        used: dict,
        in_flight: int,
        stamp: str,
        *,
        assignments: ResidentAssignmentSnapshot | None = None,
    ) -> BudgetWindowSnapshot:
        exhausted = tuple(m for m in _METRICS if used[m] >= self.limits[m])
        percent = max(used[m] * 100 // self.limits[m] for m in _METRICS)
        start, end = window, (_window_date(window) + _DAY).isoformat()
        return BudgetWindowSnapshot(
            self.root, "exhausted" if exhausted else "warning" if percent >= self.policy.warning_percents[0]
            else "active", self.policy.kind, window, f"{start}T00:00:00Z", f"{end}T00:00:00Z",
            self.policy.warning_percents, BudgetCounters(**self.limits), BudgetCounters(**used),
            BudgetCounters(**{m: max(0, self.limits[m] - used[m]) for m in _METRICS}),
            exhausted, in_flight, stamp,
            next((p for p in self.policy.warning_percents if p > percent), None) if not exhausted else None,
            assignments=assignments,
        )

    def _event_payload(self, transition: str, snapshot: BudgetWindowSnapshot, **detail: Any) -> dict[str, Any]:
        return {
            "transition": transition,
            "event_id": _window_event_id(self.root, snapshot.window_id, transition, detail),
            "window_id": snapshot.window_id,
            "session_tree_budget_window": snapshot.to_wire(),
            **detail,
        }

    def _emit(self, transition: str, snapshot: BudgetWindowSnapshot, **detail: Any) -> None:
        self.outbox.append(self._event_payload(transition, snapshot, **detail))

    def charge(self, metric: BudgetMetric, amount: int, source: BudgetSource,
               window: str | None = None) -> BudgetUpdate:
        window = window or self.current
        self.tick(window)
        used, limit = self.windows[window].used, self.limits[metric]
        before = used[metric]
        used[metric] += amount
        snapshot = self.snapshot(window)
        detail = {"metric": metric, "source_session_id": source.session_id, "source_kind": source.kind}
        for threshold in self.policy.warning_percents:
            if before * 100 < limit * threshold <= used[metric] * 100:
                self._emit("warning", snapshot, threshold_percent=threshold, **detail)
        if before < limit <= used[metric]:
            self._emit("exhausted", snapshot, **detail)
        return BudgetUpdate(self.snapshot() if window != self.current else snapshot)


WINDOW_EVENT_ROW = "session_tree_budget_window_event"
WINDOW_EVENT_KEY = "zeta.session_tree_budget_window_event_v1"


def parse_window_event(value: object) -> BudgetWindowSnapshot:
    if type(value) is not dict:
        raise _invalid()
    if value.keys() - ACCEPTED_KEY_SETS["zeta.session_tree_budget_window_event_v1"]:
        raise _invalid()
    transition = value.get("transition")
    match transition:
        case "renewal":
            extra = ("previous_window_id", "skipped_windows")
        case "warning":
            extra = ("metric", "threshold_percent", "source_session_id", "source_kind")
        case "exhausted":
            extra = ("metric", "source_session_id", "source_kind")
        case _:
            raise _invalid()
    row = _object(value, "transition", "event_id", "window_id", "session_tree_budget_window", *extra)
    if type(row["session_tree_budget_window"]) is dict and "assignments" in row["session_tree_budget_window"]:
        raise _invalid()
    snapshot = BudgetWindowSnapshot.from_wire(row["session_tree_budget_window"])
    window = snapshot.window_id
    if row["window_id"] != window or row["event_id"] != _window_event_id(snapshot.root_session_id, window, transition, row):
        raise _invalid()
    if transition == "renewal":
        skipped = (_window_date(window) - _window_date(row["previous_window_id"])).days - 1
        if (not _count(row["skipped_windows"], 0, date.max.toordinal()) or row["skipped_windows"] != skipped
                or snapshot.used != BudgetCounters(0, 0, 0) or snapshot.updated_at[:10] != window):
            raise _invalid()
    else:
        BudgetSource(row["source_session_id"], row["source_kind"])
        metric, threshold = row["metric"], row.get("threshold_percent", 100)
        if (metric not in _METRICS or type(threshold) is not int
                or (transition == "warning" and threshold not in snapshot.warning_percents)
                or getattr(snapshot.used, metric) * 100 < getattr(snapshot.limits, metric) * threshold):
            raise _invalid()
    return snapshot


_BudgetLedger = _Ledger | _WindowLedger


def _observed_tokens(usage: Mapping[str, Any]) -> int:
    # The provider boundary supplies already-normalized usage. Normalizing again
    # can subtract cached input twice. Input/output are required; cache and
    # reasoning details are optional, and reasoning is already in output.
    if (not isinstance(usage, Mapping) or not {"input_tokens", "output_tokens"} <= usage.keys()
            or any(not _count(usage[key], 0, _MAX_LIMIT)
                   for key in PERSISTED_USAGE_KEYS if key in usage)):
        raise BudgetUsageError("invalid normalized provider usage")
    return sum(usage.get(key, 0) for key in TOKEN_USAGE_KEYS)


class SessionTreeBudget:
    """The single accounting owner for a root; construction does no I/O.

    The caller establishes native execution ownership and supplies its exact
    incarnation (not a PID). Before recovered-native work it supplies proof of
    dead incarnations to retire_stale. Create on a legacy root requires an idle
    tree; the runtime owns that guard. Neither proof is inferred from this file.
    """

    def __init__(self, home: Path, root_session_id: str, owner_incarnation: str, *,
                 clock: UtcWindowClock | None = None) -> None:
        if not _matches(root_session_id, _ID) or not _matches(owner_incarnation, _UUID):
            raise _invalid()
        self._home = home
        self._root = root_session_id
        self._incarnation = owner_incarnation
        self._clock = _SystemUtcClock() if clock is None else clock
        self.on_update: Callable[[BudgetUpdate], None] | None = None
        self.on_window_events: Callable[[tuple[dict[str, Any], ...]], Awaitable[None]] | None = None
        self._updates = asyncio.Lock()

    def _utc_now(self) -> datetime:
        now = self._clock.utc_now()
        if not isinstance(now, datetime) or now.utcoffset() != timedelta(0):
            raise BudgetError("session tree budget clock must return aware UTC")
        return now

    @staticmethod
    def _check_private_mode(info: os.stat_result) -> None:
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise BudgetError("unsafe session tree budget file permissions")

    def _read(self, fd: int, epoch: int) -> _BudgetLedger | None:
        try:
            raw = read_session_file(fd, _SIDECAR, limit=_MAX_BYTES, check=self._check_private_mode)
        except FileNotFoundError:
            return None
        try:
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
            if type(data) is dict and _count(data.get("version"), 2, 3):
                self._require_windows(epoch)
                if data["version"] == 3:
                    self._require_resident(epoch)
                ledger = _WindowLedger.parse(data, self._root)
                if ledger.encode() != raw:
                    raise _invalid()
                return ledger
            return _Ledger.parse(data, self._root)
        except BudgetError:
            raise
        except (ValueError, RecursionError):
            raise _invalid() from None

    @staticmethod
    def _require_windows(epoch: int) -> None:
        if not feature_enabled(epoch, StorageFeature.SESSION_TREE_BUDGET_WINDOWS):
            raise BudgetError("session tree budget windows require an advanced storage epoch")

    @staticmethod
    def _require_resident(epoch: int) -> None:
        if not feature_enabled(epoch, StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1):
            raise BudgetError("resident session tree budget requires an advanced storage epoch")

    @contextmanager
    def _locked(self, *, create: bool = False):
        with (
            open_writer(self._home) as writer,
            session_directory(writer.home / "sessions", self._root, lifetime=True) as (_, fd),
            self._locked_fd(writer.observed_epoch, fd, create=create) as ledger,
        ):
            yield writer.observed_epoch, fd, ledger

    @contextmanager
    def _locked_fd(self, epoch: int, fd: int, *, create: bool):
        if not feature_enabled(epoch, StorageFeature.SESSION_TREE_BUDGET):
            if self._read(fd, epoch) is not None or create:
                raise BudgetError("session tree budget requires an advanced storage epoch")
            yield None
            return
        lock_fd = open_session_file(fd, _LOCK, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            locked = os.fstat(lock_fd)
            current = os.stat(_LOCK, dir_fd=fd, follow_symlinks=False)
            if locked.st_nlink != 1 or not os.path.samestat(locked, current):
                raise BudgetError("session tree budget lock was replaced")
            yield self._read(fd, epoch)
        finally:
            os.close(lock_fd)

    def _transact[T](
        self, operation: Callable[[int, int, _BudgetLedger | None], T], *,
        create: bool = False, allow_capacity_refusal: bool = False,
    ) -> T:
        try:
            with self._locked(create=create) as (epoch, fd, ledger):
                return self._apply(epoch, fd, ledger, operation, allow_capacity_refusal=allow_capacity_refusal)
        except BudgetError:
            raise
        except (OSError, SessionError) as exc:
            raise BudgetError("session tree budget storage unavailable") from exc

    def _apply[T](
        self, epoch: int, fd: int, ledger: _BudgetLedger | None,
        operation: Callable[[int, int, _BudgetLedger | None], T], *,
        allow_capacity_refusal: bool = False,
    ) -> T:
        # The unlock is after publication. A rollover never gets a separate write
        # from the accounting/outbox mutation that first observed it.
        committed_snapshot = ledger.snapshot() if (allow_capacity_refusal and ledger is not None) else None
        if isinstance(ledger, _WindowLedger):
            ledger.advance(self._utc_now())
        try:
            result = operation(epoch, fd, ledger)
        except (BudgetRefusal, BudgetUsageError):
            self._commit(fd, ledger)
            raise
        self._commit(fd, ledger, capacity_refusal_snapshot=committed_snapshot)
        return result

    def _commit(
        self, fd: int, ledger: _BudgetLedger | None, *,
        capacity_refusal_snapshot: BudgetSnapshot | BudgetWindowSnapshot | None = None,
    ) -> None:
        if ledger is not None and ledger.dirty:
            if isinstance(ledger, _WindowLedger):
                ledger.prune()
            self._publish(fd, ledger, capacity_refusal_snapshot=capacity_refusal_snapshot)

    @staticmethod
    def _publish(
        fd: int, ledger: _BudgetLedger, *,
        capacity_refusal_snapshot: BudgetSnapshot | BudgetWindowSnapshot | None = None,
    ) -> None:
        raw, projected = ledger.encode_checked()
        if len(raw) > _MAX_BYTES or projected > _MAX_BYTES:
            if capacity_refusal_snapshot is not None:
                raise BudgetCapacityRefusal(capacity_refusal_snapshot)
            if len(raw) > _MAX_BYTES:
                raise BudgetError("session tree budget ledger exceeds size limit")
            raise BudgetError("session tree budget ledger exceeds reserved capacity")
        atomic_publish_file(fd, _SIDECAR, raw)

    async def _update[T](
        self, operation: Callable[[int, int, _BudgetLedger | None], T],
        projection: Callable[[T], BudgetUpdate], *,
        allow_capacity_refusal: bool = False,
    ) -> T:
        pending = ()
        result: list[T] = []

        def capture(epoch: int, fd: int, ledger: _BudgetLedger | None) -> T:
            nonlocal pending
            try:
                return operation(epoch, fd, ledger)
            finally:
                if isinstance(ledger, _WindowLedger) and self.on_window_events is not None:
                    pending = tuple(ledger.outbox)

        def transact() -> None:
            result.append(self._transact(capture, allow_capacity_refusal=allow_capacity_refusal))

        # Update the resident snapshot in commit order. Do not hold this lock
        # across conversation writes: dedupe arbitrates concurrent drainers.
        try:
            async with self._updates:
                try:
                    await run_must_complete_thread_call(transact)
                finally:
                    if result:
                        update = projection(result[0])
                        if self.on_update is not None:
                            self.on_update(update)
        except (BudgetRefusal, BudgetUsageError):
            if pending and self.on_window_events is not None:
                await self.on_window_events(pending)
            raise
        if pending and self.on_window_events is not None:
            await self.on_window_events(pending)
        return result[0]

    def _initialize(
        self, limits: BudgetLimits | None, *, window_policy: BudgetWindowPolicy | None = None,
        assignment_limit: int | None = None, pinned: tuple[int, int] | None = None,
    ) -> BudgetSnapshot | BudgetWindowSnapshot | None:
        """Internal initialization, optionally inside an already pinned root."""
        if (window_policy is not None or assignment_limit is not None) and limits is None:
            raise _invalid()
        _validate_resident_config(limits, window_policy, assignment_limit)

        def initialize(epoch: int, fd: int, ledger: _BudgetLedger | None):
            if window_policy is not None:
                self._require_windows(epoch)
            if assignment_limit is not None:
                self._require_resident(epoch)
            if ledger is not None:
                if (
                    assignment_limit is not None
                    and isinstance(ledger, _WindowLedger)
                    and ledger.version == 2
                ):
                    compare_budget_config(
                        ledger.snapshot(), limits, window_policy,
                        assignment_limit=assignment_limit, allow_resident_upgrade=True,
                    )
                    if ledger.markers:
                        raise BudgetEnableBusy("session tree is not idle")
                    ledger.version = 3
                    ledger.assignment_limit = assignment_limit
                    ledger.windows[ledger.current].assignment_ids = []
                    ledger.reconciliation = []
                    ledger.dirty = True
                else:
                    compare_budget_config(
                        ledger.snapshot(), limits, window_policy, assignment_limit=assignment_limit,
                    )
            elif limits is not None:
                requested = asdict(limits._counters())
                now = self._utc_now()
                if assignment_limit is not None:
                    ledger = _WindowLedger.initial_resident(self._root, now)
                elif window_policy is not None:
                    ledger = _WindowLedger.initial(self._root, requested, window_policy, now)
                else:
                    ledger = _Ledger(self._root, requested, dict.fromkeys(_METRICS, 0), [], _stamp(now))
                self._publish(fd, ledger)
            return ledger.snapshot() if ledger is not None else None

        if pinned is not None:
            epoch, fd = pinned
            with self._locked_fd(epoch, fd, create=limits is not None) as ledger:
                return self._apply(epoch, fd, ledger, initialize)
        return self._transact(initialize, create=limits is not None)

    async def create(
        self, limits: BudgetLimits, *, window_policy: BudgetWindowPolicy | None = None,
        assignment_limit: int | None = None,
    ) -> BudgetSnapshot | BudgetWindowSnapshot:
        snapshot = await run_must_complete_thread_call(
            lambda: self._initialize(limits, window_policy=window_policy, assignment_limit=assignment_limit)
        )
        assert snapshot is not None
        return snapshot

    async def snapshot(self) -> BudgetSnapshot | BudgetWindowSnapshot | None:
        if self.on_window_events is None:
            return await run_must_complete_thread_call(lambda: self._transact(
                lambda _, __, ledger: None if ledger is None else ledger.snapshot()
            ))
        return await self._update(lambda _, __, ledger: None if ledger is None else ledger.snapshot(), BudgetUpdate)

    async def _pending_window_events(self) -> tuple[dict[str, Any], ...]:
        def pending(_epoch: int, _fd: int, ledger: _BudgetLedger | None):
            return tuple(ledger.outbox) if isinstance(ledger, _WindowLedger) else ()

        return await run_must_complete_thread_call(lambda: self._transact(pending))

    async def _ack_window_event(self, event_id: str) -> None:
        if not _matches(event_id, _EVENT_ID):
            raise _invalid()

        def ack(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> None:
            if isinstance(ledger, _WindowLedger):
                for index, event in enumerate(ledger.outbox):
                    if event["event_id"] == event_id:
                        del ledger.outbox[index]
                        ledger.dirty = True
                        break

        await run_must_complete_thread_call(lambda: self._transact(ack))

    def _charge(self, ledger: _BudgetLedger, metric: BudgetMetric, amount: int,
                source: BudgetSource, *, window: str | None = None) -> BudgetUpdate:
        if isinstance(ledger, _WindowLedger):
            return ledger.charge(metric, amount, source, window)
        ledger.tick(self._utc_now())
        return ledger.charge(metric, amount, source)

    async def admit_turn(self, source: BudgetSource) -> TurnLease:
        def admit(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> TurnLease:
            if ledger is None:
                return TurnLease(self, source, BudgetUpdate(None))
            self._check(ledger, "provider_turns")
            update = self._charge(ledger, "provider_turns", 1, source)
            return TurnLease(self, source, update)

        return await self._update(admit, lambda lease: lease.update, allow_capacity_refusal=True)

    @staticmethod
    def _check(ledger: _BudgetLedger, metric: BudgetMetric) -> None:
        if any(ledger.used[m] >= ledger.limits[m] for m in ("tokens", metric)):
            raise BudgetRefusal("exhausted", ledger.snapshot())

    async def admit_attempt(self, turn: TurnLease) -> AttemptLease:
        if turn._owner is not self:
            raise BudgetError("turn lease belongs to another budget owner")
        result = None

        def admit(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> AttemptLease:
            if (ledger is None) != (turn.update.snapshot is None):
                raise BudgetError("session tree budget changed after turn admission")
            if ledger is None:
                return AttemptLease(self, None, turn.source, BudgetUpdate(None))
            self._check(ledger, "requests")
            slot = _attempt_slot(turn.source.session_id, turn.source.kind)
            if any(_attempt_slot(m["source_session_id"], m["source_kind"]) == slot for m in ledger.markers):
                raise BudgetRefusal("in_flight", ledger.snapshot())
            attempt_id = uuid.uuid4().hex
            marker = {
                "id": attempt_id, "owner_incarnation": self._incarnation,
                "source_session_id": turn.source.session_id, "source_kind": turn.source.kind,
            }
            if isinstance(ledger, _WindowLedger):
                marker.update(window_id=ledger.current, created_at=ledger.tick(ledger.current))
                ledger.markers.append(marker)
                update = ledger.charge("requests", 1, turn.source)
            else:
                marker["created_at"] = ledger.tick(self._utc_now())
                ledger.markers.append(marker)
                update = ledger.charge("requests", 1, turn.source)
            return AttemptLease(self, attempt_id, turn.source, update)

        def committed(lease: AttemptLease) -> BudgetUpdate:
            nonlocal result
            result = lease
            return lease.update

        try:
            return await self._update(admit, committed, allow_capacity_refusal=True)
        except BaseException:
            if result is not None:
                # Publication may fail after admission. The requester did not
                # get a lease, so retire the marker without charging tokens.
                # Preserve the original failure if draining fails again.
                with suppress(Exception):
                    await self.settle_attempt(result, None)
            raise

    async def settle_attempt(self, lease: AttemptLease, usage: Mapping[str, Any] | None) -> BudgetUpdate:
        if lease._owner is not self:
            raise BudgetError("attempt lease belongs to another budget owner")
        if lease._id is None:
            return BudgetUpdate(None)
        # Capture the normalized observation before yielding control to the caller.
        tokens, error = 0, None
        if usage is not None:
            try:
                tokens = _observed_tokens(usage)
            except BudgetUsageError as exc:
                error = exc

        def settle(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> BudgetUpdate:
            if ledger is None:
                raise BudgetError("session tree budget missing during settlement")
            for index, marker in enumerate(ledger.markers):
                if marker["id"] == lease._id and marker["owner_incarnation"] == self._incarnation:
                    del ledger.markers[index]
                    update = self._charge(ledger, "tokens", tokens, lease.source,
                                          window=marker.get("window_id"))
                    if error is not None:
                        raise error
                    return update
            return BudgetUpdate(ledger.snapshot())

        return await self._update(settle, lambda update: update)

    async def recover(self, execution: SessionExecutionLease) -> BudgetSnapshot | BudgetWindowSnapshot | None:
        """Recover under the exclusive root execution lease, before dispatch.

        Only the current root lease epoch can own live work. Children use that
        epoch, not their individual child-store epochs.
        """
        def recover(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> BudgetSnapshot | BudgetWindowSnapshot | None:
            execution.assert_owned(self._incarnation)
            if ledger is None:
                return None
            return self._retire(ledger, self._foreign_incarnations(ledger))

        return await run_must_complete_thread_call(lambda: self._transact(recover))

    def _foreign_incarnations(self, ledger: _BudgetLedger) -> frozenset[str]:
        return frozenset(m["owner_incarnation"] for m in ledger.markers
                         if m["owner_incarnation"] != self._incarnation)

    def _retire(self, ledger: _BudgetLedger, dead: frozenset[str]) -> BudgetSnapshot | BudgetWindowSnapshot:
        live = [m for m in ledger.markers if m["owner_incarnation"] not in dead]
        if len(live) != len(ledger.markers):
            if isinstance(ledger, _WindowLedger):
                for window in {m["window_id"] for m in ledger.markers if m["owner_incarnation"] in dead}:
                    ledger.tick(window)
            else:
                ledger.tick(self._utc_now())
            ledger.markers = live
        return ledger.snapshot()

    async def retire_stale(self, dead_incarnations: frozenset[str]) -> BudgetSnapshot | BudgetWindowSnapshot | None:
        """Remove only markers proven dead by the caller's recovery authority."""
        if self._incarnation in dead_incarnations or not all(
            _matches(owner, _UUID) for owner in dead_incarnations
        ):
            raise BudgetError("invalid stale budget incarnation")

        def retire(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> BudgetSnapshot | BudgetWindowSnapshot | None:
            if ledger is None:
                return None
            return self._retire(ledger, dead_incarnations)

        return await self._update(retire, BudgetUpdate)

    async def admit_assignments(
        self, ids: Sequence[str], *, refusal_envelopes: Mapping[str, RelayEnvelope] | None = None,
    ) -> AssignmentAdmissionBatch:
        return await self._update(
            lambda _, __, ledger: apply_admit_assignments(
                ledger, ids, refusal_envelopes, is_timestamp=_timestamp,
                error_factory=BudgetError, item_cls=AssignmentAdmissionItem, batch_cls=AssignmentAdmissionBatch,
            ),
            lambda batch: BudgetUpdate(batch.window_snapshot),
        )

    async def mark_assignments_started(self, ids: Sequence[str]) -> None:
        await self._update(
            lambda _, __, ledger: apply_mark_started(ledger, ids, is_timestamp=_timestamp, error_factory=BudgetError),
            BudgetUpdate,
        )

    async def stage_terminal_reply(
        self, assignment_id: str, reason: ResidentReplyReason, envelope: RelayEnvelope,
    ) -> ReplyIntent:
        intent, _ = await self._update(
            lambda _, __, ledger: apply_stage_terminal_reply(
                ledger, assignment_id, reason, envelope, is_timestamp=_timestamp, error_factory=BudgetError,
            ),
            lambda pair: BudgetUpdate(pair[1]),
        )
        return intent

    async def mark_relay_accepted(self, assignment_id: str) -> None:
        await self._update(
            lambda _, __, ledger: apply_mark_relay_accepted(
                ledger, assignment_id, is_timestamp=_timestamp, error_factory=BudgetError,
            ),
            BudgetUpdate,
        )

    async def finish_assignment(self, assignment_id: str) -> None:
        await self._update(
            lambda _, __, ledger: apply_finish_assignment(ledger, assignment_id, error_factory=BudgetError),
            BudgetUpdate,
        )

    async def resident_reconciliation(self) -> tuple[ResidentReconciliation, ...]:
        def read(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> tuple[ResidentReconciliation, ...]:
            if not isinstance(ledger, _WindowLedger) or ledger.version != 3:
                raise BudgetError("resident assignment budget is not configured")
            return tuple(ResidentReconciliation.from_stored(row) for row in ledger.reconciliation)

        return await run_must_complete_thread_call(lambda: self._transact(read))
