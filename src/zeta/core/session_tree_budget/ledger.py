"""Stored session-tree ledgers and their validated budget and event snapshots."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Literal, get_args

from ...protocol.usage import TOKEN_USAGE_KEYS
from ...storage_format import ACCEPTED_KEY_SETS
from ..session_files import SessionError
from ._resident import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_TOKEN_LIMIT,
    AssignmentAdmissionStatus,
    ResidentAssignmentSnapshot,
    ResidentReconciliation,
    project_assignment_snapshot,
    project_publication_bytes,
    validate_assignment_ids,
    validate_reconciliation_list,
)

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


def _count(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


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
    limits: BudgetLimits | None, window_policy: BudgetWindowPolicy | None, assignment_limit: int | None,
) -> None:
    if assignment_limit is not None and (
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
class CombinedBudgetSnapshot:
    root_session_id: str
    accounting_state: Literal["dual", "no_daily_counter", "no_total_counter", "unconfigured"]
    total: BudgetSnapshot | None
    utc_day: BudgetWindowSnapshot | None
    in_flight: int
    updated_at: str | None

    def to_wire(self) -> dict[str, Any]:
        return {**asdict(self),
                "total": self.total.to_wire() if self.total else None,
                "utc_day": self.utc_day.to_wire() if self.utc_day else None}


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


def _raw_ledger_bytes(data: object, *, canonical: bool = False) -> bytes:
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
_RECONCILED_KEYS = ACCEPTED_KEY_SETS["zeta.session_tree_budget_v3"]
_SETTLEMENT_KEYS = (
    "attempt_id", "window_id", "observed_tokens", "daily_tokens_after", "lifetime_tokens_after", "settled_at",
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
    signed_config: dict[str, Any] | None = None
    lifetime: _Ledger | None = None
    last_token_settlement: dict[str, Any] | None = None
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
        reconciled = False
        if _count(version, 2, 2):
            data = _object(value, *_V2_KEYS)
        elif _count(version, 3, 3):
            reconciled = value.keys() == _RECONCILED_KEYS
            data = _object(value, *(_RECONCILED_KEYS if reconciled else _V3_KEYS))
        else:
            raise _invalid()
        if data["root_session_id"] != root:
            raise _invalid()
        if version == 2:
            config = _object(data["config"], "limits", "policy")
            assignment_limit = None
        else:
            extra = ("signed",) if reconciled else ()
            config = _object(data["config"], "limits", "policy", "assignment_limit", *extra)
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
        if reconciled:
            ledger._parse_signed(config["signed"], data["total"], data["last_token_settlement"])
            if ledger.last_token_settlement is not None:
                referenced.add(ledger.last_token_settlement["window_id"])
        if buckets.keys() != {current, *counts, *referenced}:
            raise _invalid()
        if version == 3:
            raw, projected = ledger.encode_checked()
            if len(raw) > _MAX_BYTES or projected > _MAX_BYTES:
                raise _invalid()
        return ledger

    @staticmethod
    def _signed_limits(value: object) -> dict:
        config = _object(value, "total_limits", "utc_day_limits", "utc_day_policy")
        total, daily = (_object(config[key], *_METRICS) for key in ("total_limits", "utc_day_limits"))
        BudgetWindowPolicy.from_mapping(config["utc_day_policy"])
        if (not all(_count(n, 1, _MAX_LIMIT) for limits in (total, daily) for n in limits.values())
                or any(total[m] != daily[m] for m in ("requests", "provider_turns"))):
            raise _invalid()
        return config

    def is_pristine(self) -> bool:
        return (not (self.markers or self.outbox or self.reconciliation or self.last_token_settlement)
                and self.windows.keys() == {self.current}
                and not any(self.used.values()) and not self.windows[self.current].assignment_ids
                and (self.lifetime is None or not any(self.lifetime.used.values())))

    def enable_signed(self, config: dict) -> None:
        self.signed_config = self._signed_limits(config)
        self.lifetime = _Ledger(self.root, config["total_limits"], dict.fromkeys(_METRICS, 0),
                                self.markers, self.windows[self.current].updated_at)

    def _parse_signed(self, config: object, total: object, settlement: object) -> None:
        self.signed_config = self._signed_limits(config)
        stored = _object(total, "used", "crossed", "updated_at")
        lifetime = _Ledger.parse({
            "version": 1, "root_session_id": self.root, "limits": self.signed_config["total_limits"],
            **stored, "in_flight_attempts": [
                {k: v for k, v in marker.items() if k != "window_id"} for marker in self.markers
            ],
        }, self.root)
        lifetime.markers = self.markers
        if (any(sum(bucket.used[m] for bucket in self.windows.values()) > lifetime.used[m] for m in _METRICS)
                or any(bucket.updated_at > lifetime.updated_at for bucket in self.windows.values())):
            raise _invalid()
        self.lifetime = lifetime
        if settlement is None:
            if lifetime.used["tokens"]:
                raise _invalid()
            return
        receipt = _object(settlement, *_SETTLEMENT_KEYS)
        window, attempt, stamp = (receipt[k] for k in ("window_id", "attempt_id", "settled_at"))
        _window_date(window)
        bucket = self.windows.get(window)
        if (bucket is None or not _matches(attempt, _UUID) or any(m["id"] == attempt for m in self.markers)
                or not _timestamp(stamp) or not (window <= stamp[:10] and stamp <= bucket.updated_at)
                or not _count(receipt["observed_tokens"], 0, _MAX_ATTEMPT_TOKENS)
                or not _count(receipt["daily_tokens_after"], receipt["observed_tokens"], bucket.used["tokens"])
                or not _count(receipt["lifetime_tokens_after"], receipt["daily_tokens_after"], lifetime.used["tokens"])
                or receipt["daily_tokens_after"] != bucket.used["tokens"]
                or receipt["lifetime_tokens_after"] != lifetime.used["tokens"]):
            raise _invalid()
        self.last_token_settlement = receipt

    def signed_daily(self) -> BudgetWindowSnapshot:
        assert self.signed_config is not None
        view = replace(self, limits=self.signed_config["utc_day_limits"],
                       policy=BudgetWindowPolicy.from_mapping(self.signed_config["utc_day_policy"]))
        bucket = self.windows[self.current]
        return view._snapshot(self.current, bucket.used,
                              sum(m["window_id"] == self.current for m in self.markers), bucket.updated_at)

    def settle_marker(self, index: int, tokens: int, source: BudgetSource) -> BudgetUpdate:
        marker = self.markers.pop(index)
        window = marker["window_id"]
        update = self.charge("tokens", tokens, source, window)
        if self.lifetime is not None:
            bucket = self.windows[window]
            self.last_token_settlement = {
                "attempt_id": marker["id"], "window_id": window, "observed_tokens": tokens,
                "daily_tokens_after": bucket.used["tokens"], "lifetime_tokens_after": self.lifetime.used["tokens"],
                "settled_at": bucket.updated_at,
            }
        return update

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
        if self.lifetime is not None:
            config["signed"] = self.signed_config
            payload["total"] = {"used": self.lifetime.used, "updated_at": self.lifetime.updated_at,
                                "crossed": _crossed(self.lifetime.used, self.lifetime.limits)}
            payload["last_token_settlement"] = self.last_token_settlement
        return payload

    def encode(self) -> bytes:
        return _ledger_bytes(self._payload(), canonical=True)

    def encode_checked(self, *, extra_reconciliation: int = 0) -> tuple[bytes, int]:
        if self.version != 3:
            raw = self.encode()
            return raw, len(raw)
        raw = _raw_ledger_bytes(self._payload(), canonical=True)
        projected = project_publication_bytes(
            self, raw, extra_reconciliation, max_attempt_tokens=_MAX_ATTEMPT_TOKENS, invalid=_invalid,
        )
        if self.lifetime is not None and self.markers:
            # The retained bucket is already in raw (or in rollover headroom).
            # Reserve growth of the fixed receipt, lifetime tokens, and crossings.
            max_tokens = _MAX_LIMIT * _MAX_ATTEMPT_TOKENS
            largest = dict(zip(_SETTLEMENT_KEYS, (
                "f" * 32, "9999-12-30", _MAX_ATTEMPT_TOKENS, max_tokens, max_tokens, "9999-12-30T23:59:59.999999Z",
            ), strict=True))
            projected += len(_raw_ledger_bytes(largest, canonical=True)) - len(
                _raw_ledger_bytes(self.last_token_settlement, canonical=True)
            )
            projected += len(str(max_tokens)) - len(str(self.lifetime.used["tokens"]))
            projected += len('"tokens","tokens",')  # a warning and exhaustion, at most
        return raw, projected

    def can_publish(self, *, extra_reconciliation: int) -> bool:
        try:
            raw, projected = self.encode_checked(extra_reconciliation=extra_reconciliation)
        except BudgetError:
            return False
        return len(raw) <= _MAX_BYTES and projected <= _MAX_BYTES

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
        if self.lifetime is not None:
            self.lifetime.updated_at = max(self.lifetime.updated_at, self._observed_at)
        self.dirty = True
        self._emit("renewal", self.snapshot(), previous_window_id=previous, skipped_windows=skipped)

    def prune(self) -> None:
        keep = {self.current, *(m["window_id"] for m in self.markers),
                *(e["window_id"] for e in self.outbox)}
        if self.last_token_settlement is not None:
            keep.add(self.last_token_settlement["window_id"])
        self.windows = {key: self.windows[key] for key in keep}

    @property
    def used(self) -> dict[str, int]:
        return self.windows[self.current].used

    def tick(self, window: str) -> str:
        self.dirty = True
        bucket = self.windows[window]
        bucket.updated_at = max(bucket.updated_at, self._observed_at)
        if self.lifetime is not None:
            self.lifetime.updated_at = max(self.lifetime.updated_at, bucket.updated_at)
        return bucket.updated_at

    def snapshot(self, window: str | None = None) -> BudgetWindowSnapshot:
        window = window or self.current
        bucket = self.windows[window]
        assignments = project_assignment_snapshot(self) if self.version == 3 and window == self.current else None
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
        daily = self.snapshot() if window != self.current else snapshot
        crossings = self.lifetime.charge(metric, amount, source).crossings if self.lifetime is not None else ()
        return BudgetUpdate(daily, crossings)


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
