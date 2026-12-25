"""Internal, durable admission and observed usage for one native session tree."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

from ...protocol.usage import PERSISTED_USAGE_KEYS, TOKEN_USAGE_KEYS
from ...storage_format import (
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
from ._legacy import (
    _Bucket,
    _crossed,
    _Ledger,
    _window_date,
    _WindowLedger,
)
from ._legacy import (
    _window_event_id as _window_event_id,
)
from ._legacy import (
    parse_config_changed as parse_config_changed,
)
from ._legacy import (
    parse_crossing as parse_crossing,
)
from ._legacy import (
    parse_window_event as parse_window_event,
)
from ._receipts import (
    MAX_SESSION_TREE_BUDGET_OPERATION_BYTES as MAX_SESSION_TREE_BUDGET_OPERATION_BYTES,
)
from ._receipts import (
    MAX_SESSION_TREE_BUDGET_OPERATIONS,
    BudgetOperationIdentity,
    complete_receipt,
    count_and_validate_operations,
    pending_receipt,
    publish_and_verify_receipt,
    read_receipt_if_present,
    run_receipt_barrier,
)
from ._receipts import (
    OPERATIONS_DIR as OPERATIONS_DIR,
)
from ._resident import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_TOKEN_LIMIT,
    AssignmentAdmissionStatus,
    RelayEnvelope,
    ReplyIntent,
    ResidentAssignmentSnapshot,
    ResidentReconciliation,
    ResidentReplyReason,
    apply_admit_assignments,
    apply_finish_assignments,
    apply_mark_replies_accepted,
    apply_mark_started,
    apply_stage_terminal_reply,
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
from ._v4 import (
    _V4Ledger,
    validate_committed_result,
)
from ._v4 import (
    window_event_id_v2 as window_event_id_v2,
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


class ResidentBudgetMissingError(BudgetError):
    """Resident version-3 budget is absent or not resident-configured."""


class BudgetEnableBusy(BudgetError):
    """The existing tree cannot safely begin accounting at zero."""


class BudgetConflict(BudgetError):
    def __init__(
        self,
        limits: BudgetLimits | None,
        policy: BudgetWindowPolicy | None = None,
        *,
        window_conflict: bool = False,
        assignment_limit: int | None = None,
    ) -> None:
        super().__init__(
            "session tree budget is cleared" if limits is None else "session tree budget limits are immutable"
        )
        self.limits = limits
        self.policy = policy
        self.assignment_limit = assignment_limit
        self.window_conflict = window_conflict or policy is not None or assignment_limit is not None


class BudgetNotConfiguredError(BudgetError):
    code = "session_tree_budget_not_configured"


class BudgetOperationConflictError(BudgetError):
    code = "session_tree_budget_set_operation_conflict"


class BudgetOperationLimitError(BudgetError):
    code = "session_tree_budget_set_operation_limit"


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
    limits: BudgetLimits | None, window_policy: BudgetWindowPolicy | None, assignment_limit: int | None,
) -> None:
    if assignment_limit is not None and (
        not _count(assignment_limit, RESIDENT_ASSIGNMENT_LIMIT, RESIDENT_ASSIGNMENT_LIMIT)
        or limits != RESIDENT_LIMITS
        or window_policy != RESIDENT_WINDOW_POLICY
    ):
        raise BudgetError("invalid resident session tree budget configuration")


@dataclass(frozen=True, slots=True)
class BudgetConfig:
    limits: BudgetLimits
    window: BudgetWindowPolicy | None = None


@dataclass(frozen=True, slots=True)
class BudgetRecovery:
    state: Literal["absent", "active", "cleared"]
    owner_required: bool
    projection: BudgetSnapshot | BudgetWindowSnapshot | None
    configuration_revision: int = 0


@dataclass(frozen=True, slots=True)
class BudgetMutationResult:
    session_id: str
    duplicate: bool
    change_id: str
    state: Literal["active", "cleared"]
    configuration_revision: int
    session_tree_budget: BudgetSnapshot | None
    session_tree_budget_window: BudgetWindowSnapshot | None
    committed: bool
    _committed_wire: dict[str, Any] = field(repr=False)

    @classmethod
    def from_committed(
        cls, committed_wire: Mapping[str, Any], *, duplicate: bool, committed: bool,
    ) -> BudgetMutationResult:
        cum = committed_wire["session_tree_budget"]
        win = committed_wire["session_tree_budget_window"]
        return cls(
            session_id=committed_wire["session_id"],
            duplicate=duplicate,
            change_id=committed_wire["change_id"],
            state=committed_wire["state"],
            configuration_revision=committed_wire["configuration_revision"],
            session_tree_budget=None if cum is None else BudgetSnapshot.from_wire(cum),
            session_tree_budget_window=None if win is None else BudgetWindowSnapshot.from_wire(win),
            committed=committed,
            _committed_wire=dict(committed_wire),
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "session_id": self._committed_wire["session_id"],
            "duplicate": self.duplicate,
            "change_id": self._committed_wire["change_id"],
            "state": self._committed_wire["state"],
            "session_tree_budget": self._committed_wire["session_tree_budget"],
            "session_tree_budget_window": self._committed_wire["session_tree_budget_window"],
        }

    def event_data(self) -> dict[str, Any]:
        return {
            "change_id": self._committed_wire["change_id"],
            "state": self._committed_wire["state"],
            "session_tree_budget": self._committed_wire["session_tree_budget"],
            "session_tree_budget_window": self._committed_wire["session_tree_budget_window"],
        }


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
                or not all(_count(v, 0, _MAX_LIMIT if m != "tokens" else _MAX_LIMIT * _MAX_ATTEMPT_TOKENS)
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
        _Bucket(used, stamp).validate(window, stamp[:10], limits, in_flight, allow_over_limit=True)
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
    snapshot: BudgetSnapshot | None = None


@dataclass(frozen=True, slots=True)
class BudgetUpdate:
    snapshot: BudgetSnapshot | BudgetWindowSnapshot | None
    crossings: tuple[BudgetCrossing, ...] = ()
    configuration_revision: int | None = None


@dataclass(frozen=True, slots=True)
class TurnLease:
    _owner: SessionTreeBudget
    source: BudgetSource
    update: BudgetUpdate
    turn_ref_id: str | None = None
    generation_id: int | None = None
    lineage_id: int | None = None

    def __post_init__(self) -> None:
        ids = (self.turn_ref_id, self.generation_id, self.lineage_id)
        if all(item is None for item in ids):
            return
        if not (
            _matches(self.turn_ref_id, _UUID)
            and _count(self.generation_id, 1, _MAX_LIMIT)
            and _count(self.lineage_id, 1, _MAX_LIMIT)
        ):
            raise _invalid()

    async def admit_attempt(self) -> AttemptLease:
        return await self._owner.admit_attempt(self)

    async def retire(self) -> None:
        await self._owner.retire_turn(self)


@dataclass(frozen=True, slots=True)
class AttemptLease:
    _owner: SessionTreeBudget
    _id: str | None
    source: BudgetSource
    update: BudgetUpdate
    generation_id: int | None = None
    lineage_id: int | None = None

    def __post_init__(self) -> None:
        if self._id is None:
            if self.generation_id is not None or self.lineage_id is not None:
                raise _invalid()
            return
        if not _matches(self._id, _UUID):
            raise _invalid()
        if (self.generation_id is None) != (self.lineage_id is None):
            raise _invalid()
        if self.generation_id is not None and not (
            _count(self.generation_id, 1, _MAX_LIMIT) and _count(self.lineage_id, 1, _MAX_LIMIT)
        ):
            raise _invalid()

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


def _raw_ledger_bytes(data: dict, *, canonical: bool = False) -> bytes:
    return (json.dumps(data, separators=(",", ":"), sort_keys=canonical) + "\n").encode()


def _ledger_bytes(data: dict, *, canonical: bool = False) -> bytes:
    encoded = _raw_ledger_bytes(data, canonical=canonical)
    if len(encoded) > _MAX_BYTES:
        raise BudgetError("session tree budget ledger exceeds size limit")
    return encoded


WINDOW_EVENT_ROW = "session_tree_budget_window_event"
WINDOW_EVENT_KEY = "zeta.session_tree_budget_window_event_v1"

_BudgetLedger = _Ledger | _WindowLedger | _V4Ledger


@dataclass(slots=True)
class _LedgerBox:
    ledger: _BudgetLedger | None


def _is_resident(ledger: _BudgetLedger | None) -> bool:
    """A resident version-3 ledger is immutable and excluded from version-4 mutation."""
    return isinstance(ledger, _WindowLedger) and ledger.version == 3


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
        self.on_reconcile: Callable[[BudgetRecovery], None] | None = None
        self.on_window_events: Callable[[tuple[dict[str, Any], ...]], Awaitable[None]] | None = None
        self._updates = asyncio.Lock()

    @property
    def root_session_id(self) -> str:
        return self._root

    def _after_pending_receipt_published(self) -> None:
        """Test seam after publishing a pending operation receipt and before ledger commit."""

    def _after_ledger_published(self) -> None:
        """Test seam after publishing a v4 ledger commit and before receipt finalization."""

    async def _before_set_config_worker(self) -> None:
        """Test seam before launching the off-loop set_config worker."""

    async def _after_set_config_worker(self) -> None:
        """Test seam after the set_config worker finishes and before returning."""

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
            if type(data) is dict and _count(data.get("version"), 4, 4):
                self._require_mutation(epoch)
                ledger = _V4Ledger.parse(data, self._root)
                if ledger.encode() != raw:
                    raise _invalid()
                return ledger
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
    def _require_mutation(epoch: int) -> None:
        if not feature_enabled(epoch, StorageFeature.SESSION_TREE_BUDGET_MUTATION):
            raise BudgetError("session tree budget mutation requires an advanced storage epoch")

    @staticmethod
    def _require_resident(epoch: int) -> None:
        if not feature_enabled(epoch, StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1):
            raise BudgetError("resident session tree budget requires an advanced storage epoch")

    @contextmanager
    def _locked(
        self, *, create: bool = False,
        after_writer: Callable[[], AbstractContextManager[Any]] | None = None,
    ):
        with (
            open_writer(self._home) as writer,
            after_writer() if after_writer is not None else nullcontext(),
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
        self, operation: Callable[[int, int, _LedgerBox], T], *,
        create: bool = False, advance: bool = True, allow_capacity_refusal: bool = False,
        after_writer: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> T:
        try:
            with self._locked(create=create, after_writer=after_writer) as (epoch, fd, ledger):
                return self._apply(
                    epoch, fd, ledger, operation, advance=advance, allow_capacity_refusal=allow_capacity_refusal,
                )
        except BudgetError:
            raise
        except (OSError, SessionError) as exc:
            raise BudgetError("session tree budget storage unavailable") from exc

    def _apply[T](
        self, epoch: int, fd: int, ledger: _BudgetLedger | None,
        operation: Callable[[int, int, _LedgerBox], T], *, advance: bool = True,
        allow_capacity_refusal: bool = False,
    ) -> T:
        # Mandatory receipt recovery barrier before any accounting, cleanup, or mutation.
        if isinstance(ledger, _V4Ledger) and ledger.last_mutation is not None:
            try:
                run_receipt_barrier(fd, ledger.last_mutation, self._root, validate_committed_result)
            except (OSError, SessionError, ValueError, RecursionError) as exc:
                raise BudgetError("session tree budget receipt barrier failed") from exc
        box = _LedgerBox(ledger)
        committed_snapshot = self._snapshot_for(ledger) if allow_capacity_refusal else None
        # The unlock is after publication. A rollover never gets a separate write
        # from the accounting/outbox mutation that first observed it.
        if advance and isinstance(box.ledger, (_WindowLedger, _V4Ledger)):
            box.ledger.advance(self._utc_now())
        try:
            result = operation(epoch, fd, box)
        except (BudgetRefusal, BudgetUsageError):
            self._commit(fd, box.ledger)
            raise
        self._commit(fd, box.ledger, capacity_refusal_snapshot=committed_snapshot)
        return result

    def _commit(
        self, fd: int, ledger: _BudgetLedger | None, *,
        capacity_refusal_snapshot: BudgetSnapshot | BudgetWindowSnapshot | None = None,
    ) -> None:
        if ledger is not None and ledger.dirty:
            if isinstance(ledger, _V4Ledger):
                ledger.collect()
                ledger.prune()
            elif isinstance(ledger, _WindowLedger):
                ledger.prune()
            self._publish(fd, ledger, capacity_refusal_snapshot=capacity_refusal_snapshot)
            ledger.dirty = False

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

    @staticmethod
    def _outbox_for(ledger: _BudgetLedger | None) -> tuple[dict[str, Any], ...]:
        if isinstance(ledger, _V4Ledger):
            return ledger.all_outbox()
        if isinstance(ledger, _WindowLedger):
            return tuple(ledger.outbox)
        return ()

    @staticmethod
    def _snapshot_for(ledger: _BudgetLedger | None) -> BudgetSnapshot | BudgetWindowSnapshot | None:
        if ledger is None:
            return None
        if isinstance(ledger, _V4Ledger):
            return ledger.active_snapshot()
        return ledger.snapshot()

    @staticmethod
    def _recovery_for(ledger: _BudgetLedger | None) -> BudgetRecovery:
        if ledger is None:
            return BudgetRecovery("absent", False, None, 0)
        if isinstance(ledger, _V4Ledger):
            return BudgetRecovery(ledger.state, True, ledger.active_snapshot(), ledger.configuration_revision)
        return BudgetRecovery("active", True, ledger.snapshot(), 0)

    async def _update[T](
        self, operation: Callable[[int, int, _LedgerBox], T],
        projection: Callable[[T], BudgetUpdate], *,
        allow_capacity_refusal: bool = False,
        around_transact: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> T:
        pending: tuple[dict[str, Any], ...] = ()
        result: list[T] = []

        def capture(epoch: int, fd: int, box: _LedgerBox) -> T:
            nonlocal pending
            try:
                return operation(epoch, fd, box)
            finally:
                if self.on_window_events is not None:
                    pending = self._outbox_for(box.ledger)

        def transact() -> None:
            committed = self._transact(
                capture, allow_capacity_refusal=allow_capacity_refusal, after_writer=around_transact,
            )
            result.append(committed)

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

        def initialize(epoch: int, fd: int, box: _LedgerBox):
            ledger = box.ledger
            if window_policy is not None:
                self._require_windows(epoch)
            if assignment_limit is not None:
                self._require_resident(epoch)
            if ledger is not None:
                if isinstance(ledger, _V4Ledger) and ledger.state == "cleared":
                    if limits is not None:
                        raise BudgetConflict(None, None, window_conflict=True)
                    return None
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
                elif limits is not None:
                    # A version-4 generation ledger has no assignments, so a
                    # resident request conflicts here and never upgrades it.
                    snap = self._snapshot_for(ledger)
                    assert snap is not None
                    compare_budget_config(snap, limits, window_policy, assignment_limit=assignment_limit)
            elif limits is not None:
                requested = asdict(limits._counters())
                now = self._utc_now()
                if assignment_limit is not None:
                    box.ledger = _WindowLedger.initial_resident(self._root, now)
                elif window_policy is not None:
                    box.ledger = _WindowLedger.initial(self._root, requested, window_policy, now)
                else:
                    box.ledger = _Ledger(self._root, requested, dict.fromkeys(_METRICS, 0), [], _stamp(now))
                box.ledger.dirty = True
                self._commit(fd, box.ledger)
            return self._snapshot_for(box.ledger)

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
                lambda _, __, box: self._snapshot_for(box.ledger)
            ))
        snap, _rev = await self._update(
            lambda _, __, box: (
                self._snapshot_for(box.ledger),
                box.ledger.configuration_revision if isinstance(box.ledger, _V4Ledger) else None,
            ),
            lambda pair: BudgetUpdate(pair[0], configuration_revision=pair[1]),
        )
        return snap

    async def durable_state(self) -> BudgetRecovery:
        """Read authoritative durable absent/active/cleared state under the root lock."""
        return await run_must_complete_thread_call(
            lambda: self._transact(lambda _, __, box: self._recovery_for(box.ledger))
        )

    async def _pending_window_events(self) -> tuple[dict[str, Any], ...]:
        return await run_must_complete_thread_call(
            lambda: self._transact(lambda _, __, box: self._outbox_for(box.ledger))
        )

    async def _ack_window_event(self, event_id: str) -> None:
        if not _matches(event_id, _EVENT_ID):
            raise _invalid()

        def ack(_epoch: int, _fd: int, box: _LedgerBox) -> None:
            ledger = box.ledger
            if isinstance(ledger, _V4Ledger):
                for gen in ledger.generations:
                    for index, event in enumerate(gen.outbox):
                        if event["event_id"] == event_id:
                            del gen.outbox[index]
                            ledger.dirty = True
                            ledger.collect()
                            return
            elif isinstance(ledger, _WindowLedger):
                for index, event in enumerate(ledger.outbox):
                    if event["event_id"] == event_id:
                        del ledger.outbox[index]
                        ledger.dirty = True
                        break

        await run_must_complete_thread_call(lambda: self._transact(ack))

    def _charge(self, ledger: _Ledger | _WindowLedger, metric: BudgetMetric, amount: int,
                source: BudgetSource, *, window: str | None = None) -> BudgetUpdate:
        if isinstance(ledger, _WindowLedger):
            return ledger.charge(metric, amount, source, window)
        ledger.tick(self._utc_now())
        return ledger.charge(metric, amount, source)

    async def admit_turn(self, source: BudgetSource) -> TurnLease:
        def admit(_epoch: int, _fd: int, box: _LedgerBox) -> TurnLease:
            ledger = box.ledger
            if ledger is None:
                return TurnLease(self, source, BudgetUpdate(None))
            if isinstance(v4 := ledger, _V4Ledger):
                if v4.state == "cleared":
                    return TurnLease(
                        self, source,
                        BudgetUpdate(None, configuration_revision=v4.configuration_revision),
                    )
                gen = v4.active_generation()
                assert gen is not None
                used = v4.used_for(gen)
                if any(used[m] >= gen.limits[m] for m in ("tokens", "provider_turns")):
                    raise BudgetRefusal("exhausted", v4.generation_snapshot(gen))
                now = self._utc_now()
                update = v4.charge(gen, "provider_turns", 1, source, now)
                ref_id = uuid.uuid4().hex
                gen.admitted_turns.append({
                    "id": ref_id,
                    "generation_id": gen.id,
                    "lineage_id": gen.lineage_id,
                    "owner_incarnation": self._incarnation,
                    "source_session_id": source.session_id,
                    "source_kind": source.kind,
                    "created_at": v4.updated_at,
                })
                gen.admitted_turns.sort(key=lambda item: item["id"])
                return TurnLease(
                    self, source, update,
                    turn_ref_id=ref_id, generation_id=gen.id, lineage_id=gen.lineage_id,
                )
            assert isinstance(ledger, (_Ledger, _WindowLedger))
            self._check(ledger, "provider_turns")
            update = self._charge(ledger, "provider_turns", 1, source)
            return TurnLease(self, source, update)

        return await self._update(admit, lambda lease: lease.update, allow_capacity_refusal=True)

    @staticmethod
    def _check(ledger: _Ledger | _WindowLedger, metric: BudgetMetric) -> None:
        if any(ledger.used[m] >= ledger.limits[m] for m in ("tokens", metric)):
            raise BudgetRefusal("exhausted", ledger.snapshot())

    async def admit_attempt(self, turn: TurnLease) -> AttemptLease:
        if turn._owner is not self:
            raise BudgetError("turn lease belongs to another budget owner")
        result = None

        def admit(_epoch: int, _fd: int, box: _LedgerBox) -> AttemptLease:
            ledger = box.ledger
            if isinstance(ledger, _V4Ledger):
                if turn.turn_ref_id is None:
                    # Disabled/cleared lease: all three IDs are guaranteed null by TurnLease.__post_init__.
                    return AttemptLease(
                        self, None, turn.source,
                        BudgetUpdate(None, configuration_revision=ledger.configuration_revision),
                    )
                assert turn.generation_id is not None and turn.lineage_id is not None
                gen = ledger.generation(turn.generation_id)
                if gen is None or gen.lineage_id != turn.lineage_id:
                    raise BudgetError("admitted turn generation missing or mismatched")
                ref = next((item for item in gen.admitted_turns if item["id"] == turn.turn_ref_id), None)
                if (
                    ref is None
                    or ref["generation_id"] != turn.generation_id
                    or ref["lineage_id"] != turn.lineage_id
                    or ref["owner_incarnation"] != self._incarnation
                    or ref["source_session_id"] != turn.source.session_id
                    or ref["source_kind"] != turn.source.kind
                ):
                    raise BudgetError("admitted turn reference missing or mismatched")
                used = ledger.used_for(gen)
                if any(used[m] >= gen.limits[m] for m in ("tokens", "requests")):
                    raise BudgetRefusal("exhausted", ledger.generation_snapshot(gen))
                slot = _attempt_slot(turn.source.session_id, turn.source.kind)
                if any(_attempt_slot(m["source_session_id"], m["source_kind"]) == slot for m in ledger.all_markers()):
                    raise BudgetRefusal("in_flight", ledger.generation_snapshot(gen))
                now = self._utc_now()
                lin = ledger.lineage(gen.lineage_id)
                assert lin is not None
                window_id = None if lin.mode == "cumulative" else lin.current_window_id
                stamp = ledger.tick(lin.id, now, window=window_id)
                attempt_id = uuid.uuid4().hex
                gen.in_flight_attempts.append({
                    "id": attempt_id,
                    "generation_id": gen.id,
                    "owner_incarnation": self._incarnation,
                    "source_session_id": turn.source.session_id,
                    "source_kind": turn.source.kind,
                    "created_at": stamp,
                    "window_id": window_id,
                })
                gen.in_flight_attempts.sort(key=lambda item: item["id"])
                update = ledger.charge(gen, "requests", 1, turn.source, now, window=window_id)
                return AttemptLease(
                    self, attempt_id, turn.source, update,
                    generation_id=gen.id, lineage_id=gen.lineage_id,
                )
            if turn.turn_ref_id is not None:
                raise BudgetError("v4 turn lease cannot target non-v4 ledger")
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

        def settle(_epoch: int, _fd: int, box: _LedgerBox) -> BudgetUpdate:
            ledger = box.ledger
            if ledger is None:
                raise BudgetError("session tree budget missing during settlement")
            if isinstance(ledger, _V4Ledger):
                if lease.generation_id is None or lease.lineage_id is None:
                    raise BudgetError("attempt lease missing generation for v4 ledger")
                gen = ledger.generation(lease.generation_id)
                if gen is None or gen.lineage_id != lease.lineage_id:
                    raise BudgetError("attempt lease generation mismatch")
                for index, marker in enumerate(gen.in_flight_attempts):
                    if marker["id"] == lease._id:
                        if (
                            marker["owner_incarnation"] != self._incarnation
                            or marker["generation_id"] != lease.generation_id
                            or marker["source_session_id"] != lease.source.session_id
                            or marker["source_kind"] != lease.source.kind
                        ):
                            raise BudgetError("attempt lease marker mismatch")
                        del gen.in_flight_attempts[index]
                        update = ledger.charge(
                            gen, "tokens", tokens, lease.source, self._utc_now(),
                            window=marker["window_id"],
                        )
                        ledger.collect()
                        if error is not None:
                            raise error
                        return update
                if any(
                    m["id"] == lease._id
                    for other in ledger.generations
                    for m in other.in_flight_attempts
                ):
                    raise BudgetError("attempt lease marker belongs to another generation")
                return BudgetUpdate(
                    ledger.active_snapshot(), configuration_revision=ledger.configuration_revision,
                )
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

    async def retire_turn(self, turn: TurnLease) -> None:
        if turn._owner is not self:
            raise BudgetError("turn lease belongs to another budget owner")
        if turn.turn_ref_id is None:
            if turn.generation_id is not None or turn.lineage_id is not None:
                raise _invalid()
            return

        def retire(_epoch: int, _fd: int, box: _LedgerBox) -> None:
            ledger = box.ledger
            if not isinstance(ledger, _V4Ledger):
                raise BudgetError("v4 turn lease retirement requires v4 ledger")
            assert turn.generation_id is not None and turn.lineage_id is not None
            gen = ledger.generation(turn.generation_id)
            if gen is None or gen.lineage_id != turn.lineage_id:
                raise BudgetError("turn lease generation mismatch")
            for index, ref in enumerate(gen.admitted_turns):
                if ref["id"] == turn.turn_ref_id:
                    if (
                        ref["generation_id"] != turn.generation_id
                        or ref["lineage_id"] != turn.lineage_id
                        or ref["owner_incarnation"] != self._incarnation
                        or ref["source_session_id"] != turn.source.session_id
                        or ref["source_kind"] != turn.source.kind
                    ):
                        raise BudgetError("turn lease reference mismatch")
                    del gen.admitted_turns[index]
                    ledger.updated_at = max(ledger.updated_at, _stamp(self._utc_now()))
                    ledger.dirty = True
                    ledger.collect()
                    return
            raise BudgetError("turn lease reference not found")

        await run_must_complete_thread_call(lambda: self._transact(retire))

    async def set_config(
        self,
        operation_id: str,
        request: BudgetConfig | None,
    ) -> BudgetMutationResult:
        """Replace or clear this root's budget with durable idempotence and reconciliation."""
        if request is not None and not isinstance(request, BudgetConfig):
            raise _invalid()
        try:
            identity = BudgetOperationIdentity.from_request(self._root, operation_id, request)
        except ValueError:
            raise _invalid() from None

        pending_outbox: tuple[dict[str, Any], ...] = ()

        def mutate(epoch: int, fd: int, box: _LedgerBox) -> BudgetMutationResult:
            nonlocal pending_outbox
            self._require_mutation(epoch)
            if box.ledger is None:
                raise BudgetNotConfiguredError("session tree budget is not configured")
            if _is_resident(box.ledger):
                raise BudgetConflict(BudgetLimits.from_counters(box.ledger.snapshot().limits))
            ledger = (
                box.ledger
                if isinstance(box.ledger, _V4Ledger)
                else _V4Ledger.from_legacy(box.ledger, self._utc_now())
            )
            try:
                existing = read_receipt_if_present(
                    fd, identity.operation_digest, self._root, validate_committed_result,
                )
            except (OSError, SessionError, ValueError, RecursionError) as exc:
                raise BudgetError("invalid session tree budget operation receipt") from exc

            if existing is not None:
                receipt, _raw = existing
                if receipt["request_identity_digest"] != identity.request_identity_digest:
                    raise BudgetOperationConflictError("session tree budget operation request differs")
                if receipt["state"] == "complete":
                    return BudgetMutationResult.from_committed(
                        receipt["committed"], duplicate=True, committed=False,
                    )
                if (
                    ledger.last_mutation is not None
                    and ledger.last_mutation["operation_digest"] == identity.operation_digest
                ):
                    raise BudgetError("pending receipt conflicts with committed ledger marker")
                committed = ledger.apply_config(
                    request, identity.operation_digest, identity.request_identity_digest, self._utc_now(),
                )
                ledger.encode()  # enforce 1 MiB cap before publication
                self._publish(fd, ledger)
                ledger.dirty = False
                box.ledger = ledger
                pending_outbox = self._outbox_for(ledger)
                self._after_ledger_published()
                try:
                    publish_and_verify_receipt(
                        fd,
                        complete_receipt(identity.operation_digest, identity.request_identity_digest, committed),
                        self._root,
                        validate_committed_result,
                        create_dir=False,
                    )
                except (OSError, SessionError, ValueError, RecursionError) as exc:
                    raise BudgetError("failed to finalize session tree budget operation receipt") from exc
                return BudgetMutationResult.from_committed(committed, duplicate=True, committed=True)

            try:
                count = count_and_validate_operations(fd, self._root, validate_committed_result)
            except (OSError, SessionError, ValueError, RecursionError) as exc:
                raise BudgetError("invalid session tree budget operations directory") from exc
            if count >= MAX_SESSION_TREE_BUDGET_OPERATIONS:
                raise BudgetOperationLimitError("session tree budget operation limit reached")

            committed = ledger.apply_config(
                request, identity.operation_digest, identity.request_identity_digest, self._utc_now(),
            )
            ledger.encode()  # enforce 1 MiB cap before writing any receipt
            try:
                publish_and_verify_receipt(
                    fd, pending_receipt(identity), self._root, validate_committed_result, create_dir=True,
                )
            except (OSError, SessionError, ValueError, RecursionError) as exc:
                raise BudgetError("failed to publish session tree budget pending receipt") from exc
            self._after_pending_receipt_published()
            self._publish(fd, ledger)
            ledger.dirty = False
            box.ledger = ledger
            pending_outbox = self._outbox_for(ledger)
            self._after_ledger_published()
            try:
                publish_and_verify_receipt(
                    fd,
                    complete_receipt(identity.operation_digest, identity.request_identity_digest, committed),
                    self._root,
                    validate_committed_result,
                    create_dir=False,
                )
            except (OSError, SessionError, ValueError, RecursionError) as exc:
                raise BudgetError("failed to finalize session tree budget operation receipt") from exc
            return BudgetMutationResult.from_committed(committed, duplicate=False, committed=True)

        worker: asyncio.Task[BudgetMutationResult] | None = None
        outcome: BudgetMutationResult | None = None
        canceled = False

        async def reconcile() -> BudgetRecovery:
            if worker is not None:
                if not worker.done():
                    settled = asyncio.Event()
                    worker.add_done_callback(lambda _: settled.set())
                    while not settled.is_set():
                        with suppress(asyncio.CancelledError):
                            await settled.wait()
                if not worker.cancelled():
                    worker.exception()
            return await run_must_complete_thread_call(
                lambda: self._transact(lambda _, __, box: self._recovery_for(box.ledger), advance=False)
            )

        try:
            async with self._updates:
                await self._before_set_config_worker()
                worker = asyncio.create_task(
                    run_must_complete_thread_call(lambda: self._transact(mutate, advance=False))
                )
                try:
                    outcome = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    canceled = True
                if not canceled:
                    await self._after_set_config_worker()
        except asyncio.CancelledError:
            canceled = True
        finally:
            reconcile_task = asyncio.create_task(reconcile())
            while not reconcile_task.done():
                try:
                    await asyncio.shield(reconcile_task)
                except asyncio.CancelledError:
                    canceled = True
            recovery = reconcile_task.result()
            if self.on_reconcile is not None:
                self.on_reconcile(recovery)

        if canceled:
            raise asyncio.CancelledError
        if pending_outbox and self.on_window_events is not None:
            with suppress(Exception):
                await self.on_window_events(pending_outbox)
        assert outcome is not None
        return outcome

    async def recover(self, execution: SessionExecutionLease) -> BudgetRecovery:
        """Recover under the exclusive root execution lease, before dispatch.

        Only the current root lease epoch can own live work. Children use that
        epoch, not their individual child-store epochs.
        """
        def recover_tx(_epoch: int, _fd: int, box: _LedgerBox) -> BudgetRecovery:
            execution.assert_owned(self._incarnation)
            if box.ledger is None:
                return BudgetRecovery("absent", False, None, 0)
            self._retire(box.ledger, self._foreign_incarnations(box.ledger))
            return self._recovery_for(box.ledger)

        return await run_must_complete_thread_call(lambda: self._transact(recover_tx))

    def _foreign_incarnations(self, ledger: _BudgetLedger) -> frozenset[str]:
        if isinstance(ledger, _V4Ledger):
            owners = {
                item["owner_incarnation"]
                for gen in ledger.generations
                for item in (*gen.in_flight_attempts, *gen.admitted_turns)
            }
            return frozenset(owner for owner in owners if owner != self._incarnation)
        return frozenset(m["owner_incarnation"] for m in ledger.markers
                         if m["owner_incarnation"] != self._incarnation)

    def _retire(self, ledger: _BudgetLedger, dead: frozenset[str]) -> BudgetSnapshot | BudgetWindowSnapshot | None:
        if isinstance(ledger, _V4Ledger):
            now = self._utc_now()
            changed = False
            for gen in ledger.generations:
                live_turns = [t for t in gen.admitted_turns if t["owner_incarnation"] not in dead]
                live_markers = [m for m in gen.in_flight_attempts if m["owner_incarnation"] not in dead]
                removed_markers = [m for m in gen.in_flight_attempts if m["owner_incarnation"] in dead]
                if len(live_turns) != len(gen.admitted_turns) or removed_markers:
                    changed = True
                    lin = ledger.lineage(gen.lineage_id)
                    if lin is not None and lin.mode == "utc_day":
                        for window in {m["window_id"] for m in removed_markers if m["window_id"] is not None}:
                            ledger.tick(lin.id, now, window=window)
                    elif lin is not None and removed_markers:
                        ledger.tick(lin.id, now)
                    gen.admitted_turns = live_turns
                    gen.in_flight_attempts = live_markers
            if changed:
                ledger.updated_at = max(ledger.updated_at, _stamp(now))
                ledger.dirty = True
                ledger.collect()
            return ledger.active_snapshot()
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
        """Remove only markers and turn references proven dead by the caller's recovery authority."""
        if self._incarnation in dead_incarnations or not all(
            _matches(owner, _UUID) for owner in dead_incarnations
        ):
            raise BudgetError("invalid stale budget incarnation")

        def retire(_epoch: int, _fd: int, box: _LedgerBox) -> tuple[BudgetSnapshot | BudgetWindowSnapshot | None, int | None]:
            if box.ledger is None:
                return None, None
            rev = box.ledger.configuration_revision if isinstance(box.ledger, _V4Ledger) else None
            return self._retire(box.ledger, dead_incarnations), rev

        snap, _rev = await self._update(
            retire, lambda pair: BudgetUpdate(pair[0], configuration_revision=pair[1]),
        )
        return snap

    async def admit_assignments(
        self, ids: Sequence[str], *, refusal_envelopes: Mapping[str, RelayEnvelope] | None = None,
    ) -> AssignmentAdmissionBatch:
        return await self._update(
            lambda _, __, box: apply_admit_assignments(
                box.ledger, ids, refusal_envelopes, is_timestamp=_timestamp,
                error_factory=BudgetError, item_cls=AssignmentAdmissionItem, batch_cls=AssignmentAdmissionBatch,
            ),
            lambda batch: BudgetUpdate(batch.window_snapshot),
        )

    async def mark_assignments_started(
        self,
        ids: Sequence[str],
        *,
        authority_guard: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        await self._update(
            lambda _, __, box: apply_mark_started(box.ledger, ids, is_timestamp=_timestamp, error_factory=BudgetError),
            BudgetUpdate,
            around_transact=authority_guard,
        )

    async def stage_terminal_reply(
        self, assignment_id: str, reason: ResidentReplyReason, envelope: RelayEnvelope,
    ) -> ReplyIntent:
        return (await self.stage_terminal_replies(reason, {assignment_id: envelope}))[assignment_id]

    async def stage_terminal_replies(
        self, reason: ResidentReplyReason, envelopes: Mapping[str, RelayEnvelope],
    ) -> dict[str, ReplyIntent]:
        """Stage immutable terminal intents together, before any remote send."""
        def stage(_epoch: int, _fd: int, box: _LedgerBox):
            ledger = box.ledger
            return {
                aid: apply_stage_terminal_reply(
                    ledger, aid, reason, envelope, is_timestamp=_timestamp, error_factory=BudgetError,
                )
                for aid, envelope in envelopes.items()
            }, ledger.snapshot() if ledger is not None else None

        intents, _ = await self._update(stage, lambda result: BudgetUpdate(result[1]))
        return intents

    async def mark_replies_accepted(self, assignment_ids: Sequence[str]) -> None:
        """Publish one atomic acceptance for replies already proven delivered."""
        await self._update(
            lambda _, __, box: apply_mark_replies_accepted(
                box.ledger, assignment_ids, is_timestamp=_timestamp, error_factory=BudgetError,
            ),
            BudgetUpdate,
        )

    async def finish_assignment(self, assignment_id: str) -> None:
        await self.finish_assignments((assignment_id,))

    async def finish_assignments(self, assignment_ids: Sequence[str]) -> None:
        """Retire a batch of assignments whose completion is already durable."""
        await self._update(
            lambda _, __, box: apply_finish_assignments(box.ledger, assignment_ids, error_factory=BudgetError),
            BudgetUpdate,
        )

    async def open_resident(self, execution: SessionExecutionLease) -> BudgetWindowSnapshot:
        """Open and recover an existing exact version-3 resident budget without creating or upgrading."""
        def _open(_epoch: int, _fd: int, box: _LedgerBox) -> BudgetWindowSnapshot:
            ledger = box.ledger
            execution.assert_owned(self._incarnation)
            if (
                ledger is None or not isinstance(ledger, _WindowLedger) or ledger.version != 3
                or ledger.limits != _RESIDENT_LIMIT_DICT or ledger.policy != RESIDENT_WINDOW_POLICY
                or ledger.assignment_limit != RESIDENT_ASSIGNMENT_LIMIT
            ):
                raise ResidentBudgetMissingError("resident assignment budget is not configured")
            snapshot = self._retire(ledger, self._foreign_incarnations(ledger))
            assert isinstance(snapshot, BudgetWindowSnapshot)
            return snapshot

        return await run_must_complete_thread_call(lambda: self._transact(_open))

    async def resident_reconciliation(self) -> tuple[ResidentReconciliation, ...]:
        def read(_epoch: int, _fd: int, box: _LedgerBox) -> tuple[ResidentReconciliation, ...]:
            ledger = box.ledger
            if not isinstance(ledger, _WindowLedger) or ledger.version != 3:
                raise BudgetError("resident assignment budget is not configured")
            return tuple(ResidentReconciliation.from_stored(row) for row in ledger.reconciliation)

        return await run_must_complete_thread_call(lambda: self._transact(read))
