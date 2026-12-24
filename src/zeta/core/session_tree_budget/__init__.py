"""Internal, durable admission and observed usage for one native session tree."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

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
from . import ledger as ledger_storage
from ._resident import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RelayEnvelope,
    ReplyIntent,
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
from .ledger import (
    _EVENT_ID,
    _ID,
    _MAX_LIMIT,
    _METRICS,
    _RESIDENT_LIMIT_DICT,
    _UUID,
    RESIDENT_WINDOW_POLICY,
    AssignmentAdmissionBatch,
    AssignmentAdmissionItem,
    BudgetError,
    BudgetLimits,
    BudgetMetric,
    BudgetSnapshot,
    BudgetSource,
    BudgetUpdate,
    BudgetWindowPolicy,
    BudgetWindowSnapshot,
    CombinedBudgetSnapshot,
    _attempt_slot,
    _BudgetLedger,
    _count,
    _invalid,
    _Ledger,
    _matches,
    _pairs,
    _stamp,
    _timestamp,
    _validate_resident_config,
    _WindowLedger,
    compare_budget_config,
)

_SIDECAR = "session_tree_budget.json"
_LOCK = ".session-tree-budget.lock"


class UtcWindowClock(Protocol):
    def utc_now(self) -> datetime: ...


class _SystemUtcClock:
    def utc_now(self) -> datetime:
        return datetime.now(UTC)


class BudgetUsageError(BudgetError):
    """Invalid observed usage; the attempt was retired without adding tokens."""


class ExternalHarnessBudgetRefusal(BudgetError):
    code = "session_tree_budget_external_harness"

    def __init__(self) -> None:
        super().__init__("external harness child refused: session tree usage budget is configured")


class BudgetCapacityRefusal(BudgetError):
    """Typed pre-dispatch refusal when version-3 active-row or settlement reservation blocks publication."""

    def __init__(self, snapshot: BudgetSnapshot | BudgetWindowSnapshot) -> None:
        super().__init__("session tree budget capacity reserved")
        self.code = "session_tree_budget_capacity_reserved"
        self.reason = "resident_reservation"
        self.provider_error = False
        self.snapshot = snapshot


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


class BudgetEnableBusy(BudgetError):
    """The existing tree cannot safely begin accounting at zero."""


class ResidentBudgetMissingError(BudgetError):
    """Resident version-3 budget is absent or not resident-configured."""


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
            raw = read_session_file(fd, _SIDECAR, limit=ledger_storage._MAX_BYTES, check=self._check_private_mode)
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
        self, operation: Callable[[int, int, _BudgetLedger | None], T], *,
        create: bool = False, allow_capacity_refusal: bool = False,
        after_writer: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> T:
        try:
            with self._locked(create=create, after_writer=after_writer) as (epoch, fd, ledger):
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
        if len(raw) > ledger_storage._MAX_BYTES or projected > ledger_storage._MAX_BYTES:
            if capacity_refusal_snapshot is not None:
                raise BudgetCapacityRefusal(capacity_refusal_snapshot)
            if len(raw) > ledger_storage._MAX_BYTES:
                raise BudgetError("session tree budget ledger exceeds size limit")
            raise BudgetError("session tree budget ledger exceeds reserved capacity")
        atomic_publish_file(fd, _SIDECAR, raw)

    async def _update[T](
        self, operation: Callable[[int, int, _BudgetLedger | None], T],
        projection: Callable[[T], BudgetUpdate], *,
        allow_capacity_refusal: bool = False,
        around_transact: Callable[[], AbstractContextManager[Any]] | None = None,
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

    @staticmethod
    def _reconciled_config(limits: BudgetLimits, policy: BudgetWindowPolicy, *,
                     total_tokens: int, daily_tokens: int) -> dict:
        requested = asdict(limits._counters())
        return {"total_limits": {**requested, "tokens": min(requested["tokens"], total_tokens)},
                "utc_day_limits": {**requested, "tokens": min(requested["tokens"], daily_tokens)},
                "utc_day_policy": policy.to_wire()}

    @contextmanager
    def _reconciled_reservation(self, epoch: int, fd: int, config: dict | None, *, create: bool, pending: bool):
        """Hold a pinned ledger lock through the authority reservation/finalization."""
        self._require_resident(epoch)
        with self._locked_fd(epoch, fd, create=create) as ledger:
            if ledger is None:
                if not create:
                    yield None
                    return
                ledger = _WindowLedger.initial_resident(self._root, self._utc_now())
            if not isinstance(ledger, _WindowLedger) or ledger.version != 3:
                raise BudgetError("mesh reservation requires a resident v3 budget")
            if ledger.signed_config is None:
                if not create or config is None or not ledger.is_pristine():
                    raise BudgetError("mesh reservation requires a pristine resident budget")
                ledger.enable_signed(config)
                self._publish(fd, ledger)
            elif config is not None and ledger.signed_config != config:
                raise BudgetError("budget does not match the mesh reservation")
            if pending and not ledger.is_pristine():
                raise BudgetError("pending mesh budget already has effects")
            yield ledger.signed_config

    @contextmanager
    def _reconciled_evidence(self, epoch: int, fd: int):
        """Read pending or accepted evidence without creating a lock or ledger."""
        self._require_resident(epoch)
        try:
            lock_fd = open_session_file(fd, _LOCK, os.O_RDWR)
        except FileNotFoundError:
            if self._read(fd, epoch) is not None:
                raise BudgetError("mesh budget is missing its lock") from None
            yield None, False
            return
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            locked = os.fstat(lock_fd)
            if locked.st_nlink != 1 or not os.path.samestat(locked, os.stat(_LOCK, dir_fd=fd, follow_symlinks=False)):
                raise BudgetError("session tree budget lock was replaced")
            ledger = self._read(fd, epoch)
            if ledger is None:
                yield None, False
            elif isinstance(ledger, _WindowLedger) and ledger.signed_config is not None:
                yield ledger.signed_config, not ledger.is_pristine()
            else:
                raise BudgetError("not a reconciled budget")
        finally:
            os.close(lock_fd)

    def _project_combined(self, ledger: _BudgetLedger | None) -> CombinedBudgetSnapshot:
        if isinstance(ledger, _WindowLedger):
            if ledger.lifetime is not None:
                return CombinedBudgetSnapshot(self._root, "dual", ledger.lifetime.snapshot(), ledger.signed_daily(),
                                              len(ledger.markers), ledger.lifetime.updated_at)
            snap = ledger.snapshot()
            return CombinedBudgetSnapshot(self._root, "no_total_counter", None, snap,
                                          len(ledger.markers), snap.updated_at)
        if isinstance(ledger, _Ledger):
            snap = ledger.snapshot()
            return CombinedBudgetSnapshot(self._root, "no_daily_counter", snap, None,
                                          len(ledger.markers), snap.updated_at)

        return CombinedBudgetSnapshot(self._root, "unconfigured", None, None, 0, None)

    @contextmanager
    def _authority_snapshot(self):
        with self._locked() as (_epoch, fd, ledger):
            if isinstance(ledger, _WindowLedger):
                ledger.advance(self._utc_now())
                self._commit(fd, ledger)
            yield self._project_combined(ledger)

    def _combined(self) -> CombinedBudgetSnapshot:
        with self._authority_snapshot() as snapshot:
            return snapshot

    async def combined_snapshot(self) -> CombinedBudgetSnapshot:
        return await run_must_complete_thread_call(self._combined)

    async def create(
        self, limits: BudgetLimits, *, window_policy: BudgetWindowPolicy | None = None,
        assignment_limit: int | None = None,
    ) -> BudgetSnapshot | BudgetWindowSnapshot:
        snapshot = await run_must_complete_thread_call(
            lambda: self._initialize(limits, window_policy=window_policy, assignment_limit=assignment_limit)
        )
        assert snapshot is not None
        return snapshot

    def status_snapshot(self, now: datetime) -> CombinedBudgetSnapshot:
        """Read the current ledger off-loop without a rollover or outbox write."""
        with self._locked() as (_, _, ledger):
            if isinstance(ledger, _WindowLedger):
                ledger.advance(now)
            return self._project_combined(ledger)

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
                source: BudgetSource) -> BudgetUpdate:
        if isinstance(ledger, _WindowLedger):
            return ledger.charge(metric, amount, source)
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
        if isinstance(ledger, _WindowLedger) and ledger.lifetime is not None:
            SessionTreeBudget._check(ledger.lifetime, metric)
            daily = ledger.signed_daily()
            if any(m in daily.exhausted for m in ("tokens", metric)):
                raise BudgetRefusal("exhausted", daily)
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
                    if isinstance(ledger, _WindowLedger):
                        update = ledger.settle_marker(index, tokens, lease.source)
                    else:
                        del ledger.markers[index]
                        update = self._charge(ledger, "tokens", tokens, lease.source)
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
            ledger.markers[:] = live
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

    async def mark_assignments_started(
        self,
        ids: Sequence[str],
        *,
        authority_guard: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        await self._update(
            lambda _, __, ledger: apply_mark_started(ledger, ids, is_timestamp=_timestamp, error_factory=BudgetError),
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
        def stage(_epoch: int, _fd: int, ledger: _BudgetLedger | None):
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
            lambda _, __, ledger: apply_mark_replies_accepted(
                ledger, assignment_ids, is_timestamp=_timestamp, error_factory=BudgetError,
            ),
            BudgetUpdate,
        )

    async def finish_assignment(self, assignment_id: str) -> None:
        await self.finish_assignments((assignment_id,))

    async def finish_assignments(self, assignment_ids: Sequence[str]) -> None:
        """Retire a batch of assignments whose completion is already durable."""
        await self._update(
            lambda _, __, ledger: apply_finish_assignments(ledger, assignment_ids, error_factory=BudgetError),
            BudgetUpdate,
        )

    async def open_resident(self, execution: SessionExecutionLease) -> BudgetWindowSnapshot:
        """Open and recover an existing exact version-3 resident budget without creating or upgrading."""
        def _open(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> BudgetWindowSnapshot:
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
        def read(_epoch: int, _fd: int, ledger: _BudgetLedger | None) -> tuple[ResidentReconciliation, ...]:
            if not isinstance(ledger, _WindowLedger) or ledger.version != 3:
                raise BudgetError("resident assignment budget is not configured")
            return tuple(ResidentReconciliation.from_stored(row) for row in ledger.reconciliation)

        return await run_must_complete_thread_call(lambda: self._transact(read))
