"""Internal, durable admission and observed usage for one native session tree."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import uuid
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

from ...protocol.usage import PERSISTED_USAGE_KEYS, TOKEN_USAGE_KEYS
from ...storage_format import StorageFeature, feature_enabled, open_writer
from ..session_execution import SessionExecutionLease
from ..session_files import (
    SessionError,
    atomic_publish_file,
    open_session_file,
    read_session_file,
    session_directory,
)
from ..thread_call import run_must_complete_thread_call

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

BudgetMetric = Literal["requests", "tokens", "provider_turns"]
BudgetPurpose = Literal["foreground", "background", "notification", "compaction", "memory"]
BudgetState = Literal["active", "warning", "exhausted"]
CrossingKind = Literal["warning", "exhausted"]
_METRICS = get_args(BudgetMetric)
_CROSSINGS = get_args(CrossingKind)


class BudgetError(SessionError):
    """The root ledger could not be safely used."""


class BudgetEnableBusy(BudgetError):
    """The existing tree cannot safely begin accounting at zero."""


class BudgetConflict(BudgetError):
    def __init__(self, limits: BudgetLimits) -> None:
        super().__init__("session tree budget limits are immutable")
        self.limits = limits


class BudgetRefusal(BudgetError):
    def __init__(self, reason: Literal["exhausted", "in_flight"], snapshot: BudgetSnapshot):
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


class ExternalHarnessBudgetRefusal(BudgetError):
    code = "session_tree_budget_external_harness"

    def __init__(self) -> None:
        super().__init__("external harness child refused: session tree usage budget is configured")


class BudgetUsageError(BudgetError):
    """Invalid observed usage; the attempt was retired without adding tokens."""


def _count(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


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
class BudgetCrossing:
    metric: BudgetMetric
    transition: CrossingKind
    source: BudgetSource


@dataclass(frozen=True, slots=True)
class BudgetUpdate:
    snapshot: BudgetSnapshot | None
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
        sessions, ids = set(), set()
        for marker in markers:
            item = _object(marker, "id", "owner_incarnation", "source_session_id",
                           "source_kind", "created_at")
            source = BudgetSource(item["source_session_id"], item["source_kind"])
            if (not _matches(item["id"], _UUID) or not _matches(item["owner_incarnation"], _UUID)
                    or not _timestamp(item["created_at"]) or item["created_at"] > updated_at
                    or source.session_id in sessions or item["id"] in ids):
                raise _invalid()
            sessions.add(source.session_id)
            ids.add(item["id"])
        return cls(root, limits, used, markers, updated_at)

    def encode(self) -> bytes:
        data = {
            "version": 1, "root_session_id": self.root, "limits": self.limits,
            "used": self.used, "in_flight_attempts": self.markers,
            "crossed": _crossed(self.used, self.limits), "updated_at": self.updated_at,
        }
        encoded = (json.dumps(data, separators=(",", ":")) + "\n").encode()
        if len(encoded) > _MAX_BYTES:
            raise BudgetError("session tree budget ledger exceeds size limit")
        return encoded

    def tick(self) -> str:
        self.updated_at = max(self.updated_at, _stamp(datetime.now(UTC)))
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

    def __init__(self, home: Path, root_session_id: str, owner_incarnation: str) -> None:
        if not _matches(root_session_id, _ID) or not _matches(owner_incarnation, _UUID):
            raise _invalid()
        self._home = home
        self._root = root_session_id
        self._incarnation = owner_incarnation
        self.on_update: Callable[[BudgetUpdate], None] | None = None
        self._updates = asyncio.Lock()

    def _read(self, fd: int) -> _Ledger | None:
        try:
            raw = read_session_file(fd, _SIDECAR, limit=_MAX_BYTES)
        except FileNotFoundError:
            return None
        try:
            return _Ledger.parse(json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs), self._root)
        except (ValueError, RecursionError):
            raise _invalid() from None

    @contextmanager
    def _locked(self, *, create: bool = False):
        with (
            open_writer(self._home) as writer,
            session_directory(writer.home / "sessions", self._root, lifetime=True) as (_, fd),
            self._locked_fd(writer.observed_epoch, fd, create=create) as ledger,
        ):
            yield fd, ledger

    @contextmanager
    def _locked_fd(self, epoch: int, fd: int, *, create: bool):
        if not feature_enabled(epoch, StorageFeature.SESSION_TREE_BUDGET):
            if self._read(fd) is not None or create:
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
            yield self._read(fd)
        finally:
            os.close(lock_fd)

    def _transact[T](
        self, operation: Callable[[int, _Ledger | None], T], *, create: bool = False,
    ) -> T:
        try:
            with self._locked(create=create) as (fd, ledger):
                return operation(fd, ledger)
        except BudgetError:
            raise
        except (OSError, SessionError) as exc:
            raise BudgetError("session tree budget storage unavailable") from exc

    @staticmethod
    def _publish(fd: int, ledger: _Ledger) -> None:
        atomic_publish_file(fd, _SIDECAR, ledger.encode())

    async def _update[T](self, operation: Callable[[int, _Ledger | None], T],
                         projection: Callable[[T], BudgetUpdate]) -> T:
        # Publish in commit order, even if the caller is canceled after commit.
        async with self._updates:
            result: list[T] = []

            def transact() -> None:
                result.append(self._transact(operation))

            try:
                await run_must_complete_thread_call(transact)
            finally:
                if result and self.on_update is not None:
                    self.on_update(projection(result[0]))
            return result[0]

    def _initialize(
        self, limits: BudgetLimits | None, *, pinned: tuple[int, int] | None = None,
    ) -> BudgetSnapshot | None:
        def initialize(fd: int, ledger: _Ledger | None) -> BudgetSnapshot | None:
            if limits is None:
                if ledger is not None:
                    raise BudgetConflict(BudgetLimits.from_counters(BudgetCounters(**ledger.limits)))
                return None
            requested = asdict(limits._counters())
            if ledger is not None:
                current = BudgetLimits.from_counters(BudgetCounters(**ledger.limits))
                if requested != ledger.limits:
                    raise BudgetConflict(current)
            else:
                ledger = _Ledger(self._root, requested, dict.fromkeys(_METRICS, 0), [],
                                 _stamp(datetime.now(UTC)))
                self._publish(fd, ledger)
            return ledger.snapshot()

        if pinned is not None:
            epoch, fd = pinned
            with self._locked_fd(epoch, fd, create=limits is not None) as ledger:
                return initialize(fd, ledger)
        return self._transact(initialize, create=limits is not None)

    async def create(self, limits: BudgetLimits) -> BudgetSnapshot:
        snapshot = await run_must_complete_thread_call(lambda: self._initialize(limits))
        assert snapshot is not None
        return snapshot

    async def snapshot(self) -> BudgetSnapshot | None:
        return await run_must_complete_thread_call(lambda: self._transact(
            lambda _, ledger: None if ledger is None else ledger.snapshot()
        ))

    async def admit_turn(self, source: BudgetSource) -> TurnLease:
        def admit(fd: int, ledger: _Ledger | None) -> TurnLease:
            if ledger is None:
                return TurnLease(self, source, BudgetUpdate(None))
            self._check(ledger, "provider_turns")
            ledger.tick()
            update = ledger.charge("provider_turns", 1, source)
            self._publish(fd, ledger)
            return TurnLease(self, source, update)

        return await self._update(admit, lambda lease: lease.update)

    @staticmethod
    def _check(ledger: _Ledger, metric: BudgetMetric) -> None:
        if any(ledger.used[m] >= ledger.limits[m] for m in ("tokens", metric)):
            raise BudgetRefusal("exhausted", ledger.snapshot())

    async def admit_attempt(self, turn: TurnLease) -> AttemptLease:
        if turn._owner is not self:
            raise BudgetError("turn lease belongs to another budget owner")
        result = None

        def admit(fd: int, ledger: _Ledger | None) -> AttemptLease:
            nonlocal result
            if (ledger is None) != (turn.update.snapshot is None):
                raise BudgetError("session tree budget changed after turn admission")
            if ledger is None:
                return AttemptLease(self, None, turn.source, BudgetUpdate(None))
            self._check(ledger, "requests")
            if any(m["source_session_id"] == turn.source.session_id for m in ledger.markers):
                raise BudgetRefusal("in_flight", ledger.snapshot())
            attempt_id = uuid.uuid4().hex
            ledger.markers.append({
                "id": attempt_id, "owner_incarnation": self._incarnation,
                "source_session_id": turn.source.session_id, "source_kind": turn.source.kind,
                "created_at": ledger.tick(),
            })
            update = ledger.charge("requests", 1, turn.source)
            self._publish(fd, ledger)
            result = AttemptLease(self, attempt_id, turn.source, update)
            return result

        try:
            return await self._update(admit, lambda lease: lease.update)
        except asyncio.CancelledError:
            if result is not None:
                # The requester never got the lease; no transport could open.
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

        def settle(fd: int, ledger: _Ledger | None) -> BudgetUpdate:
            if ledger is None:
                raise BudgetError("session tree budget missing during settlement")
            for index, marker in enumerate(ledger.markers):
                if marker["id"] == lease._id and marker["owner_incarnation"] == self._incarnation:
                    del ledger.markers[index]
                    ledger.tick()
                    update = ledger.charge("tokens", tokens, lease.source)
                    self._publish(fd, ledger)
                    if error is not None:
                        raise error
                    return update
            return BudgetUpdate(ledger.snapshot())

        return await self._update(settle, lambda update: update)

    async def recover(self, execution: SessionExecutionLease) -> BudgetSnapshot | None:
        """Recover under the exclusive root execution lease, before dispatch.

        Only the current root lease epoch can own live work. Children use that
        epoch, not their individual child-store epochs.
        """
        def recover(fd: int, ledger: _Ledger | None) -> BudgetSnapshot | None:
            execution.assert_owned(self._incarnation)
            if ledger is None:
                return None
            return self._retire(fd, ledger, self._foreign_incarnations(ledger))

        return await run_must_complete_thread_call(lambda: self._transact(recover))

    def _foreign_incarnations(self, ledger: _Ledger) -> frozenset[str]:
        return frozenset(m["owner_incarnation"] for m in ledger.markers
                         if m["owner_incarnation"] != self._incarnation)

    def _retire(self, fd: int, ledger: _Ledger, dead: frozenset[str]) -> BudgetSnapshot:
        live = [m for m in ledger.markers if m["owner_incarnation"] not in dead]
        if len(live) != len(ledger.markers):
            ledger.markers = live
            ledger.tick()
            self._publish(fd, ledger)
        return ledger.snapshot()

    async def retire_stale(self, dead_incarnations: frozenset[str]) -> BudgetSnapshot | None:
        """Remove only markers proven dead by the caller's recovery authority."""
        if self._incarnation in dead_incarnations or not all(
            _matches(owner, _UUID) for owner in dead_incarnations
        ):
            raise BudgetError("invalid stale budget incarnation")

        def retire(fd: int, ledger: _Ledger | None) -> BudgetSnapshot | None:
            if ledger is None:
                return None
            return self._retire(fd, ledger, dead_incarnations)

        return await run_must_complete_thread_call(lambda: self._transact(retire))
