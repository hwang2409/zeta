"""Durable retention-owned session sidecars and the dormant retention planner.

The planner is a library-only, bounded, resumable preview walk. It is reachable
only from tests; no scheduler, startup hook, slash command, setting, or event
calls it. ``test_session_retention`` asserts no production module imports the
planner entry points.
"""

from __future__ import annotations

import copy
import json
import os
import secrets
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Literal, Self

from ..core.checkpoints import ConversationIntegrityError
from ..core.session_files import (
    SessionError,
    SessionFileTooLarge,
    SessionNotFoundError,
    SessionReferenceGate,
    SessionReferenceUnavailable,
    atomic_publish_file,
    child_directory,
    read_reference_generation,
    read_session_file,
    unlink_session_file,
)
from ..core.store.preview import first_user_message_at
from ..locking import RETENTION_HOME_ID, domain_authority
from ..session_display import preview_text
from ..storage_format import (
    StorageFeature,
    StorageFormatError,
    WriterLease,
    feature_enabled,
    open_reader,
)
from .handshake import planner_request_pending
from .pin import is_retention_pinned
from .record_format import (
    validate_retention_arm,
    validate_retention_history,
    validate_retention_state,
)

_STATE_FILENAME = "retention-state.json"
_HISTORY_FILENAME = "retention-history.jsonl"
_MAX_HISTORY = 128
_ARM_FILENAME = "retention-arm.json"
_COORDINATOR_DOMAIN = "coordinator"
_ARM_WARNING = "restart every zeta process on every host that pushes or pulls sessions to this home before arming"
_UPGRADE_HINT = "retention unavailable: upgrade the home before arming"
_METADATA_NAME = "meta.json"
_SESSION_STATE_NAME = "session_state.json"
_PENDING_LINK_NAME = "project_link_pending.json"
_PENDING_CHILD_LINKS_DIRNAME = "pending_child_links"
_ATTENTION_FORK_NAME = "attention_fork.json"
_STORE_LOCK_NAME = ".lock"
_RUNTIME_LEASE_NAME = "runtime.lease"
_AGENTS_DIRNAME = "agents"
_LIFECYCLE_NAME = "agent_lifecycle.json"
_MAX_JSON_BYTES = 1 << 20
_MAX_TREE_DEPTH = 64
_NS_PER_DAY = 86_400 * 1_000_000_000
_MAX_ERRORS = 8
# the closed set of conservative reasons a root is kept: shown as skips, never as errors
SKIP_REASONS = (
    "not old enough",
    "session is open or in use",
    "pinned",
    "live or recoverable child",
    "pending project link",
    "pending child link",
    "pending inbox reference",
    "published top-level dependent",
    "unacknowledged sent message",
    "session is being deleted",
    "references changed during scan",
    "references not fully scanned",
    "unresolved transcript recovery",
    "unresolved memory reconciliation",
    "session or entry disappeared",
    "no transcript",
    "malformed transcript header",
)


def _tally(reason: str, skips: Counter[str], errors: list[str]) -> None:
    """Count one kept root's reason as a skip, or keep it as one of a bounded list of errors."""
    if reason in SKIP_REASONS:
        skips[reason] += 1
    elif len(errors) < _MAX_ERRORS:
        errors.append(reason)


@dataclass(frozen=True)
class RetentionBounds:
    """Hard per-pass work bounds (design §3.9).

    Defaults are the production bounds. Tests pass smaller values through the
    same code path; nothing else configures them.
    """

    metadata_candidates: int = 32
    roots_advanced: int = 8
    entries_per_root: int = 4096
    entries_total: int = 32_768
    reference_records_per_root: int = 4096
    reference_bytes_per_root: int = 8 << 20
    reference_records_total: int = 32_768
    reference_bytes_total: int = 64 << 20
    worker_ns: int = 30 * 1_000_000_000


@dataclass(frozen=True)
class RootOutcome:
    """Why one root is or is not a preview candidate this sweep."""

    root_id: str
    closed: bool
    reason: str | None
    bytes: int = 0
    # the walk's last transcript activity (ns) of a closed root; the age the sweep judged
    activity_ns: int = 0


@dataclass(frozen=True)
class PreviewSnapshot:
    """A completed sweep's preview (design §3.1)."""

    preview_id: str
    days: int
    cutoff: str
    root_ids: tuple[str, ...]
    count: int
    bytes: int
    created_at: str


@dataclass(frozen=True)
class Yielded:
    """Internal planner control outcome; never a client-visible result."""

    reason: Literal["user", "stop"]


_GENERATION_MARKER = object()


@dataclass(frozen=True, init=False)
class RetentionGeneration:
    days: int
    arm: tuple[int, int, int, int, int] | None
    history: tuple[int, int, int, int, int] | None
    state: tuple[int, int, int, int, int] | None

    def __init__(
        self, marker: object, days: int,
        arm: tuple[int, int, int, int, int] | None,
        history: tuple[int, int, int, int, int] | None,
        state: tuple[int, int, int, int, int] | None,
    ) -> None:
        if marker is not _GENERATION_MARKER:
            raise TypeError("retention generations are coordinator-owned")
        object.__setattr__(self, "days", days)
        object.__setattr__(self, "arm", arm)
        object.__setattr__(self, "history", history)
        object.__setattr__(self, "state", state)


@dataclass(frozen=True)
class PassResult:
    """The outcome of one bounded planner pass."""

    enabled: bool
    complete: bool
    expected_generation: RetentionGeneration
    mode: str | None = None
    reasons: tuple[RootOutcome, ...] = ()
    preview: PreviewSnapshot | None = None
    in_progress_root: str | None = None
    changed: bool = False
    # a root of the armed preview got its terminal outcome (deleted or rejected) in this pass
    stepped: bool = False
    # kept roots by reason (closed set SKIP_REASONS) and real failures, for the projection
    skip_counts: Mapping[str, int] = field(default_factory=dict)
    errors: tuple[str, ...] = ()


class RetentionPlannerError(Exception):
    """Raised when the planner cannot proceed safely."""


def retention_result(
    *,
    timestamp: str,
    mode: str,
    days: int,
    root_ids: tuple[str, ...] = (),
    count: int | None = None,
    preview_id: str | None = None,
    cutoff: str | None = None,
    armed_by_zeta_version: str | None = None,
    descendant_count: int = 0,
    bytes: int = 0,
    skip_counts: dict[str, int] | None = None,
    progress_counts: dict[str, int] | None = None,
    errors: tuple[str, ...] = (),
    disable_pending: bool = False,
) -> dict[str, object]:
    """Build the single strict result projection used by all surfaces."""
    result = {
        "timestamp": timestamp, "mode": mode, "days": days,
        "armed_by_zeta_version": armed_by_zeta_version, "preview_id": preview_id,
        "cutoff": cutoff, "root_ids": list(root_ids),
        "count": len(root_ids) if count is None else count,
        "descendant_count": descendant_count, "bytes": bytes,
        "skip_counts": dict(skip_counts or {}),
        "progress_counts": dict(progress_counts or {}),
        "errors": list(errors), "disable_pending": disable_pending,
    }
    validate_retention_history(result)
    return result


def project_retention_result(result: PassResult, *, days: int, timestamp: str) -> dict[str, object]:
    """Project one planner result into the shared client-visible mapping."""
    preview = result.preview
    if not result.enabled:
        return retention_result(timestamp=timestamp, mode="disabled", days=0)
    if result.mode is not None:
        root_ids = tuple(reason.root_id for reason in result.reasons if reason.root_id != "recovery")
        return retention_result(
            timestamp=timestamp, mode=result.mode, days=days,
            root_ids=root_ids, skip_counts=dict(result.skip_counts), errors=result.errors,
        )
    if preview is None:
        return retention_result(
            timestamp=timestamp, mode="preview", days=days,
            # no partial skip tally: it grows each pass, so every pass would be a new row
            errors=result.errors,
            progress_counts={"roots": len(result.reasons)},
        )
    return retention_result(
        timestamp=timestamp, mode="preview", days=days,
        root_ids=preview.root_ids, count=preview.count, bytes=preview.bytes,
        preview_id=preview.preview_id, cutoff=preview.cutoff,
        # a partial re-sweep's tallies are not this preview's; the owner reuses the preview's row
        skip_counts=dict(result.skip_counts) if result.complete else None,
        errors=result.errors if result.complete else (),
    )


def same_retention_result(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Compare two projections by what they say, not when or how far a partial scan got."""
    ignored = {"timestamp", "progress_counts"}
    return {k: v for k, v in left.items() if k not in ignored} == {
        k: v for k, v in right.items() if k not in ignored
    }


_COORDINATOR_TOKEN_MARKER = object()


class CoordinatorToken:
    """Capability for retention durable writes during one coordinator section."""

    __slots__ = ("_active", "_root")

    def __init__(self, marker: object, root: Path) -> None:
        if marker is not _COORDINATOR_TOKEN_MARKER:
            raise TypeError("retention coordinator tokens are authority-owned")
        self._active = True
        self._root = root

    def generation(self, days: int) -> RetentionGeneration:
        """Capture the freshness generation; only a live token can make one."""
        self.require_active()

        def identity(name: str) -> tuple[int, int, int, int, int] | None:
            try:
                info = os.stat(self._root / name, follow_symlinks=False)
            except FileNotFoundError:
                return None
            return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return RetentionGeneration(
            _GENERATION_MARKER, days, identity(_ARM_FILENAME),
            identity(_HISTORY_FILENAME), identity(_STATE_FILENAME),
        )

    def require_active(self) -> None:
        if not self._active:
            raise RuntimeError("retention coordinator token is no longer active")

    def close(self) -> None:
        self._active = False


from .transaction import (
    Candidate,
    CandidateRejected,
    TransactionOutcome,
    TransactionYield,
    _QuarantineTransaction,
)


@contextmanager
def _coordinator_authority(root: Path):
    with domain_authority(root, RETENTION_HOME_ID, _COORDINATOR_DOMAIN, exclusive=True):
        token = CoordinatorToken(_COORDINATOR_TOKEN_MARKER, root)
        try:
            yield token
        finally:
            token.close()


def append_retention_history(
    token: CoordinatorToken, home: str | Path, lease: WriterLease, result: Mapping[str, object],
    *, expected: RetentionGeneration | None = None,
    current: RetentionGeneration | None = None,
    before_append: Callable[[], bool] | None = None,
    publish_if_stale: bool = False,
) -> str:
    """Durably replace history; the token proves coordinator ownership."""
    token.require_active()
    if not feature_enabled(lease.observed_epoch, StorageFeature.SESSION_RETENTION_ACTIVATION):
        return "fresh"
    if expected is not None:
        if current is None:
            raise TypeError("current is required with expected")
        if current != expected and not publish_if_stale:
            return "stale"
    if before_append is not None and not before_append():
        return "not_committed"
    validate_retention_history(result)
    path = Path(home) / _HISTORY_FILENAME
    rows: list[dict[str, object]] = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                value = json.loads(line)
                if type(value) is not dict:
                    raise RetentionPlannerError("malformed retention history")
                validate_retention_history(value)
                rows.append(value)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, StorageFormatError, RetentionPlannerError):
        # A corrupt history row must not strand the activation owner.
        rows = []
    if rows and same_retention_result(rows[-1], result):
        return "fresh"
    rows = (rows + [dict(result)])[-_MAX_HISTORY:]
    def publish() -> None:
        home_fd = os.open(Path(home), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            atomic_publish_file(
                home_fd, _HISTORY_FILENAME,
                ("".join(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n" for row in rows)).encode(),
            )
        finally:
            os.close(home_fd)
    publish()
    return "fresh"


def _keeps_deleting(days: object) -> str:
    return f"arming keeps deleting closed, unpinned sessions older than {days} days until /retention disarm"


def retention_status(
    home: str | Path, lease: WriterLease,
) -> tuple[tuple[dict[str, object], ...], str]:
    """Read history and the arm file; return them with the bare `/retention` reply for both surfaces."""
    if not feature_enabled(lease.observed_epoch, StorageFeature.SESSION_RETENTION_ACTIVATION):
        return (), _UPGRADE_HINT
    history = read_retention_history(home)
    if not history:
        return history, "retention: none"
    latest = history[-1]
    message = "retention: " + ", ".join(
        f"{key}={latest[key]}" for key in ("mode", "days", "count", "preview_id")
    )
    # "unarmed" comes from the arm file: a completed chain ends on a preview row while still armed
    armed = (Path(home) / _ARM_FILENAME).exists()
    if latest["mode"] == "preview" and latest["preview_id"] is not None and not armed:
        # the decision point: the user can arm this complete preview next
        message += "\n" + _ARM_WARNING + "\n" + _keeps_deleting(latest["days"])
    return history, message


@dataclass(frozen=True)
class RetentionAuthorityResult:
    message: str
    projection: dict[str, object]
    applied: bool

    def __str__(self) -> str:
        return self.message


@contextmanager
def _try_authority(root: Path, *, exclusive: bool, deadline: float):
    while True:
        try:
            with domain_authority(
                root, RETENTION_HOME_ID, _COORDINATOR_DOMAIN,
                exclusive=exclusive, nonblocking=True,
            ):
                token = CoordinatorToken(_COORDINATOR_TOKEN_MARKER, root)
                try:
                    yield token
                finally:
                    token.close()
                return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError
            time.sleep(min(0.01, deadline - time.monotonic()))


def _publish_arm(token: CoordinatorToken, home_fd: int, arm: dict) -> None:
    token.require_active()
    validate_retention_arm(arm)
    atomic_publish_file(
        home_fd, _ARM_FILENAME,
        (json.dumps(arm, separators=(",", ":"), sort_keys=True) + "\n").encode(),
    )


def _remove_sidecars(token: CoordinatorToken, home_fd: int) -> None:
    token.require_active()
    unlink_session_file(home_fd, _ARM_FILENAME)
    unlink_session_file(home_fd, _STATE_FILENAME)


def _checked_days(value: int) -> int:
    if type(value) is not int or not 0 <= value <= 3650:
        raise RetentionPlannerError("retention days must be in 0..3650")
    return value


def _refusal(
    lease: WriterLease, days: Callable[[], int], now: Callable[[], str],
) -> RetentionAuthorityResult | None:
    try:
        import asyncio
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise SessionError("retention authority requested on an asyncio event-loop thread")
    if feature_enabled(lease.observed_epoch, StorageFeature.SESSION_RETENTION_ACTIVATION):
        return None
    # display only: no coordinator, no decision, no write
    empty = retention_result(timestamp=now(), mode="none", days=_checked_days(days()))
    return RetentionAuthorityResult(_UPGRADE_HINT, empty, False)


def _busy(days: int, now: Callable[[], str]) -> RetentionAuthorityResult:
    message = "retention busy, try again" if days else "retention busy; disarm not applied, try again"
    projection = retention_result(
        timestamp=now(), mode="disabled" if days == 0 else "none", days=days,
        errors=(message,), disable_pending=days == 0,
    )
    return RetentionAuthorityResult(message, projection, False)


@contextmanager
def _authority_section(root: Path, lease: WriterLease):
    with (
        _try_authority(root, exclusive=True, deadline=time.monotonic() + 35) as token,
        SessionReferenceGate(root, lease).exclusive(timeout=10),
    ):
        yield token


def _disarm_locked(
    token: CoordinatorToken, root: Path, lease: WriterLease, now: Callable[[], str],
) -> RetentionAuthorityResult:
    home_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        has_authority = any(
            (root / name).is_file()
            for name in (_ARM_FILENAME, _STATE_FILENAME)
        )
        if not has_authority:
            return RetentionAuthorityResult(
                "retention already disabled",
                retention_result(timestamp=now(), mode="disabled", days=0),
                True,
            )
        _remove_sidecars(token, home_fd)
    finally:
        os.close(home_fd)
    projection = retention_result(timestamp=now(), mode="disarmed", days=0)
    append_retention_history(token, root, lease, projection)
    return RetentionAuthorityResult("retention disabled", projection, True)


def retention_authority(
    home: str | Path, lease: WriterLease, *, days: Callable[[], int],
    zeta_version: str | None = None,
    now: Callable[[], str] = lambda: datetime.now(UTC).isoformat(),
) -> RetentionAuthorityResult:
    """Arm the current preview; the days setting is read once, under the coordinator."""
    refused = _refusal(lease, days, now)
    if refused is not None:
        return refused
    root = Path(home)
    try:
        with _authority_section(root, lease) as token:
            current = token.generation(_checked_days(days()))
            if current.days == 0:
                return _disarm_locked(token, root, lease, now)
            home_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                state = _load_state(home_fd)
                preview = state.get("preview") if state else None
                if not isinstance(preview, dict) or preview.get("days") != current.days:
                    message = "retention arm requires a completed preview for the current days"
                    projection = retention_result(timestamp=now(), mode="none", days=current.days, errors=(message,))
                    append_retention_history(token, root, lease, projection)
                    return RetentionAuthorityResult(message, projection, False)
                arm = {
                    "schema_version": 1, "gate_version": 1,
                    "armed_by_zeta_version": zeta_version or package_version("zeta"),
                    "armed_at": now(), "preview_id": preview["preview_id"],
                }
                _publish_arm(token, home_fd, arm)
                projection = retention_result(timestamp=now(), mode="armed", days=current.days, root_ids=tuple(preview.get("root_ids", ())), count=preview.get("count"), bytes=preview.get("bytes", 0), preview_id=preview.get("preview_id"), cutoff=preview.get("cutoff"), armed_by_zeta_version=arm["armed_by_zeta_version"])
                append_retention_history(token, root, lease, projection)
                return RetentionAuthorityResult(
                    f"retention armed: deleting {projection['count']} sessions older than "
                    f"{current.days} days starts now in this process; other zeta processes "
                    "on this home start on their next pass\n" + _keeps_deleting(current.days),
                    projection, True,
                )
            finally:
                os.close(home_fd)
    except (TimeoutError, SessionReferenceUnavailable):
        # display only: no coordinator, no decision, no write
        return _busy(_checked_days(days()), now)


def disarm_retention(
    home: str | Path, lease: WriterLease,
    *, now: Callable[[], str] = lambda: datetime.now(UTC).isoformat(),
) -> RetentionAuthorityResult:
    """Disarm whatever the days setting is; never reads the setting."""
    refused = _refusal(lease, lambda: 0, now)
    if refused is not None:
        return refused
    root = Path(home)
    try:
        with _authority_section(root, lease) as token:
            return _disarm_locked(token, root, lease, now)
    except (TimeoutError, SessionReferenceUnavailable):
        return _busy(0, now)

def read_retention_history(home: str | Path) -> tuple[dict[str, object], ...]:
    """Read and validate the bounded history projection."""
    try:
        lines = (Path(home) / _HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ()
    if len(lines) > _MAX_HISTORY:
        raise RetentionPlannerError("retention history exceeds bound")
    output = []
    for line in lines:
        value = json.loads(line)
        if type(value) is not dict:
            raise RetentionPlannerError("malformed retention history")
        validate_retention_history(value)
        output.append(value)
    return tuple(output)


def _read_json(directory_fd: int, name: str, scan=None) -> object | None:
    """Read one bounded regular JSON file, or None when it is absent.

    Any unsafe entry (symlink, nonregular, multi-link, oversized, malformed)
    raises so the caller can treat the root conservatively. ``scan`` charges
    the record and its size to the reference budget before the read.
    """
    def charge(info: os.stat_result) -> None:
        if scan is not None and info.st_size <= _MAX_JSON_BYTES:
            scan.charge(info.st_size)

    try:
        data = read_session_file(directory_fd, name, limit=_MAX_JSON_BYTES, check=charge)
    except FileNotFoundError:
        return None
    except SessionFileTooLarge as exc:
        raise RetentionPlannerError(f"retention read too large: {name}") from exc
    except (OSError, SessionError) as exc:
        raise RetentionPlannerError(f"unsafe retention read: {name}") from exc
    try:
        return json.loads(data)
    except ValueError as exc:
        raise RetentionPlannerError(f"malformed retention read: {name}") from exc


def _load_state(home_fd: int) -> dict | None:
    """Return validated planner state, or None when absent or unusable."""
    try:
        value = _read_json(home_fd, _STATE_FILENAME)
    except RetentionPlannerError:
        return None
    if value is None:
        return None
    if type(value) is not dict:
        return None
    try:
        validate_retention_state(value)
    except StorageFormatError:
        return None
    return value


def _store_state(token: CoordinatorToken, home_fd: int, state: dict) -> None:
    token.require_active()
    validate_retention_state(state)
    atomic_publish_file(
        home_fd,
        _STATE_FILENAME,
        (json.dumps(state, separators=(",", ":"), sort_keys=True) + "\n").encode(),
    )

def _now_ns() -> int:
    return time.time_ns()


class _Deferred(Exception):
    """The shared pass budget ran out; the in-flight root resumes next pass."""


# a root whose final walk outlasts one pass budget is kept: a retry would repeat the same walk
FINAL_WALK_BUDGET_REASON = "final candidate walk exceeded its budget"


class _UserYield(_Deferred):
    """A user open (or stop) is pending; the pass releases at once."""


@dataclass
class _Budget:
    """One pass's shared work budget, checked after each entry and record."""

    bounds: RetentionBounds
    clock: Callable[[], int]
    deadline: int
    entries: int = 0
    records: int = 0
    record_bytes: int = 0
    yield_check: Callable[[], bool | str] | None = None

    def charge_entry(self, size: int = 0) -> None:
        self.entries += 1
        if self.yield_check is not None and self.yield_check():
            raise _UserYield
        if self.entries > self.bounds.entries_total or self.clock() >= self.deadline:
            raise _Deferred

    def walk_exhausted(self, root_entries: int) -> bool:
        return (
            root_entries >= self.bounds.entries_per_root
            or self.entries >= self.bounds.entries_total
            or self.clock() >= self.deadline
        )


@dataclass
class _ClosureBudget:
    """One root's reference-scan counters; every record also charges the pass."""

    budget: _Budget
    records: int = 0
    record_bytes: int = 0

    def iter_entries(self, directory_fd):
        """Yield directory entries through the shared bounded scanner."""
        return _EntryScan(directory_fd, self.charge_entry)

    def charge_entry(self, size: int) -> None:
        self.budget.charge_entry(size)
        self.charge(size)

    def charge(self, size: int) -> None:
        bounds, budget = self.budget.bounds, self.budget
        if budget.clock() >= budget.deadline:
            raise _Deferred
        self.records += 1
        self.record_bytes += size
        if (
            self.records > bounds.reference_records_per_root
            or self.record_bytes > bounds.reference_bytes_per_root
        ):
            raise RetentionPlannerError("references not fully scanned")
        budget.records += 1
        budget.record_bytes += size
        if (
            budget.records > bounds.reference_records_total
            or budget.record_bytes > bounds.reference_bytes_total
            or budget.clock() >= budget.deadline
        ):
            raise _Deferred


@dataclass
class _Walk:
    """Authoritative walk progress; valid only while its lease set is held."""

    frontier: list[tuple[str, ...]] = field(default_factory=lambda: [()])
    listing: tuple[tuple[str, ...], _EntryScan] | None = None
    fingerprints: list[list] = field(default_factory=list)
    max_activity: int = 0
    bytes: int = 0
    entries: int = 0

    @property
    def done(self) -> bool:
        return self.listing is None and not self.frontier


@dataclass
class _InFlight:
    """The single root whose whole lease set this planner holds across passes."""

    root_id: str
    stack: ExitStack
    root_fd: int
    store_dirs: list[tuple[str, ...]]
    device: int
    inode: int
    walk: _Walk = field(default_factory=_Walk)
    rewalked: bool = False
    deferred: bool = False


@dataclass
class _Sweep:
    """One in-memory sweep over every root that existed at its start."""

    days: int
    anchor: int
    preview_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    root_scan: _EntryScan | None = None
    current_root: str | None = None
    decided: int = 0
    discovery_done: bool = False
    discovery_blocked: bool = False
    selected: list[str] = field(default_factory=list)
    bytes: int = 0
    skips: Counter[str] = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)

    @property
    def cutoff_ns(self) -> int:
        return self.anchor - self.days * _NS_PER_DAY


_UNLOADED = object()


class RetentionPlanner:
    """A bounded, resumable, dormant preview planner for one home.

    The sweep cursor, the in-progress accumulator, and the in-flight root's walk
    live in memory. The in-flight root's whole lease set stays held across
    passes, so its walk progress stays authoritative; ``close()`` releases it. A
    new instance models a process restart and starts a new sweep. The persisted
    ``preview`` holds only the latest complete preview.
    """

    def __init__(
        self,
        home: str | Path,
        lease: WriterLease,
        *,
        bounds: RetentionBounds | None = None,
        now_ns=_now_ns,
    ) -> None:
        self.home = Path(home)
        self.lease = lease
        self.bounds = bounds or RetentionBounds()
        self._now_ns = now_ns
        self._lease_epoch = secrets.token_hex(16)
        self._sweep: _Sweep | None = None
        self._flight: _InFlight | None = None
        self._latest: object = _UNLOADED
        self._reload_latest = False
        # (preview_id, roots with a terminal outcome): a rejected root never blocks the rest
        self._attempted: tuple[object, set[str]] = (None, set())
        self._commit_baseline: dict | None = None
        self._prepared_commit: tuple[dict | None, dict] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        """Release all live cursors and leases owned by this planner."""
        self._reload_latest = True
        self._close_flight()
        if self._sweep is not None and self._sweep.root_scan is not None:
            self._sweep.root_scan.close()
        self._sweep = None

    def _close_flight(self) -> None:
        flight, self._flight = self._flight, None
        if flight is not None:
            if flight.walk.listing is not None:
                flight.walk.listing[1].close()
            flight.stack.close()

    def progress_marker(self) -> tuple[object, ...]:
        """Return the in-memory cursor state used to detect forward progress."""
        sweep = self._sweep
        flight = self._flight
        if sweep is None:
            return (len(self._attempted[1]),)
        walk = flight.walk if flight is not None else None
        return (
            len(self._attempted[1]), sweep.days, sweep.current_root, sweep.decided, sweep.discovery_done,
            flight.deferred if flight is not None else False,
            sweep.discovery_blocked, tuple(sweep.selected), sweep.bytes,
            tuple(walk.frontier) if walk is not None else (),
            tuple(walk.fingerprints) if walk is not None else (),
            walk.entries if walk is not None else 0,
            walk.bytes if walk is not None else 0,
        )

    @property
    def enabled(self) -> bool:
        return feature_enabled(self.lease.observed_epoch, StorageFeature.SESSION_RETENTION)

    def run_pass(
        self, *, days: int, commit_state: bool = True,
        yield_check: Callable[[], bool | str] | None = None,
    ) -> PassResult | Yielded:
        """Advance one bounded sweep step and return what it proved."""
        if type(days) is not int or days <= 0 or days > 3650:
            raise RetentionPlannerError("retention days must be in 1..3650")
        if not self.enabled:
            with _coordinator_authority(self.home) as token:
                generation = token.generation(days)
            return PassResult(enabled=False, complete=False, expected_generation=generation)
        if planner_request_pending(self.home):
            self.close()
            return Yielded("user")
        home_fd = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            return self._run_pass(
                home_fd, days, commit_state=commit_state, yield_check=yield_check
            )
        finally:
            os.close(home_fd)
            if planner_request_pending(self.home):
                self.close()

    def _run_pass(
        self, home_fd: int, days: int, *, commit_state: bool = True,
        yield_check: Callable[[], bool | str] | None = None,
    ) -> PassResult | Yielded:
        self._yield_check = yield_check
        self._prepared_commit = None
        self._commit_baseline = _load_state(home_fd)
        if self._latest is _UNLOADED or self._reload_latest:
            # other processes can write state; a removal state's preview only binds the arm's days,
            # so keep ours then, but a removed state (disarm) drops it
            baseline = self._commit_baseline
            stored = baseline["preview"] if baseline is not None and baseline["phase"] != "removing" else None
            if type(stored) is dict and stored.get("days") == days:
                self._latest = stored
            elif self._latest is _UNLOADED or self._commit_baseline is None:
                self._latest = None
            self._reload_latest = False
        if type(self._latest) is dict and self._latest.get("days") != days:
            self._latest = None
            self.close()
        candidates = None
        if type(self._latest) is dict:
            if self._attempted[0] != self._latest["preview_id"]:
                self._attempted = (self._latest["preview_id"], set())
            candidates = {
                **self._latest,
                "root_ids": [r for r in self._latest["root_ids"] if r not in self._attempted[1]],
            }
        transaction = _QuarantineTransaction(
            self.home,
            self.lease,
            entries=self.bounds.entries_total,
            worker_ns=self.bounds.worker_ns,
            clock=self._now_ns,
        )
        deadline_ns = self._now_ns() + self.bounds.worker_ns
        transaction.prepare()
        with _coordinator_authority(self.home) as token:
            self._disarm_if_days_changed(token, home_fd, days)
            outcome = transaction.advance(
                days=days,
                preview=candidates,
                verify=self._verify_candidate,
                token=token,
                deadline_ns=deadline_ns,
                yield_check=yield_check or (lambda: planner_request_pending(self.home)),
            )
            expected_generation = token.generation(days)
        transaction_result = self._transaction_result(outcome, expected_generation)
        if transaction_result is not None:
            return transaction_result
        if outcome.yielded:
            return self._yielded(yield_check)
        budget = _Budget(
            self.bounds, self._now_ns, self._now_ns() + self.bounds.worker_ns,
            yield_check=yield_check or (lambda: planner_request_pending(self.home)),
        )
        sweep = self._sweep
        if sweep is None or sweep.days != days:
            self.close()
            sweep = self._sweep = _Sweep(days, self._now_ns())
        try:
            reasons = self._advance(home_fd, sweep, budget)
        except _UserYield:
            return self._yielded(yield_check)
        complete = (
            sweep.discovery_done
            and not sweep.discovery_blocked
            and sweep.current_root is None
        )
        if complete:
            self._latest = {
                "preview_id": sweep.preview_id, "days": days,
                "cutoff": str(sweep.cutoff_ns), "root_ids": list(sweep.selected),
                "count": len(sweep.selected), "bytes": sweep.bytes,
                "created_at": str(sweep.anchor),
            }
            if sweep.root_scan is not None:
                sweep.root_scan.close()
            self._sweep = None
        prepared = copy.deepcopy(self._state_payload())
        carried = self._commit_baseline["preview"] if self._commit_baseline is not None else None
        if prepared["preview"] is None and type(carried) is dict and carried.get("days") == days:
            # a planner that started mid-removal has no preview of its own; keep the stored
            # same-days preview so the arm still binds its days (it never picks deletions here)
            prepared["preview"] = copy.deepcopy(carried)
        self._prepared_commit = (copy.deepcopy(self._commit_baseline), prepared)
        with _coordinator_authority(self.home) as token:
            if commit_state:
                _store_state(token, home_fd, prepared)
        return PassResult(
            enabled=True, complete=complete, reasons=tuple(reasons),
            preview=_preview_snapshot(self._latest),
            in_progress_root=None if complete else sweep.current_root,
            expected_generation=expected_generation,
            skip_counts=dict(sweep.skips), errors=tuple(sweep.errors),
        )

    def _yielded(self, yield_check: Callable[[], bool | str] | None) -> Yielded:
        """Release every lease at once and commit nothing: the user's open goes first."""
        self.close()
        reason = yield_check() if yield_check is not None else "user"
        return Yielded("stop" if reason == "stop" else "user")

    def commit_state(self, token: CoordinatorToken) -> bool:
        token.require_active()
        prepared = self._prepared_commit
        self._prepared_commit = None
        if prepared is None:
            return False
        baseline, payload = prepared
        home_fd = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if _load_state(home_fd) != baseline:
                self.close()
                return False
            _store_state(token, home_fd, payload)
            return True
        finally:
            os.close(home_fd)

    def _disarm_if_days_changed(self, token: CoordinatorToken, home_fd: int, days: int) -> None:
        """An arm covers only the days of the preview it armed; other days need a fresh arm."""
        try:
            os.stat(_ARM_FILENAME, dir_fd=home_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        # the state keeps the armed days' preview, also through a removal; anything else disarms
        state = _load_state(home_fd)
        preview = state.get("preview") if state is not None else None
        if type(preview) is dict and preview.get("days") == days:
            return
        _disarm_locked(token, self.home, self.lease, lambda: datetime.now(UTC).isoformat())
        self._commit_baseline = None

    def _transaction_result(self, outcome: TransactionOutcome, expected_generation: RetentionGeneration) -> PassResult | None:
        if not outcome.advanced and outcome.blocked is None:
            return None
        stepped = (
            outcome.session_id is not None
            and (outcome.completed or outcome.blocked is not None)
            and outcome.session_id not in self._attempted[1]
        )
        if stepped:
            self._attempted[1].add(outcome.session_id)
        reasons = (
            (RootOutcome(outcome.session_id or "recovery", False, outcome.blocked),)
            if outcome.session_id is not None or outcome.blocked is not None
            else ()
        )
        skips: Counter[str] = Counter()
        errors: list[str] = []
        if outcome.blocked:
            _tally(outcome.blocked, skips, errors)
        return PassResult(
            enabled=True,
            complete=False,
            mode="deleted" if outcome.completed else ("none" if outcome.blocked else None),
            reasons=reasons,
            preview=_preview_snapshot(self._latest),
            expected_generation=expected_generation,
            changed=outcome.changed,
            stepped=stepped,
            skip_counts=dict(skips), errors=tuple(errors),
        )

    @contextmanager
    def _verify_candidate(self, root_id: str, days: int, *, reserved: bool = False):
        """Repeat the full closure proof while the transaction owns authority."""
        budget = _Budget(
            self.bounds, self._now_ns, self._now_ns() + self.bounds.worker_ns,
            yield_check=self._yield_check or (lambda: planner_request_pending(self.home)),
        )
        sweep = _Sweep(days, self._now_ns(), current_root=root_id)
        scan = _ClosureBudget(budget)
        home_fd = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with child_directory(home_fd, "sessions") as sessions_fd:
                # a failure of this one root (open, gone, unreadable) rejects only it;
                # opening the home or sessions/ above is not about the root and stays an error
                try:
                    flight = self._hold(sessions_fd, root_id, scan)
                    if not self._walk(flight, budget):
                        raise CandidateRejected("final candidate walk exceeded its bound")
                    reason = self._closure_reason(home_fd, sessions_fd, flight, sweep, scan, reserved=reserved)
                except (OSError, SessionError, RetentionPlannerError) as exc:
                    reason = _failure_reason(exc)
                except _UserYield as exc:
                    raise TransactionYield from exc
                except _Deferred:
                    # the final walk cannot resume across passes (its flight closes below)
                    reason = FINAL_WALK_BUDGET_REASON
                if reason is not None:
                    raise CandidateRejected(reason)
                generation = read_reference_generation(self.home)
                descendants = tuple(
                    root_id + ":" + ":".join(part for part in comps if part != _AGENTS_DIRNAME)
                    for comps in flight.store_dirs
                    if comps
                )
                yield Candidate(
                    root_id,
                    flight.device,
                    flight.inode,
                    descendants,
                    flight.walk.bytes,
                    generation,
                )
        finally:
            self._close_flight()
            os.close(home_fd)

    def _advance(self, home_fd, sweep: _Sweep, budget: _Budget) -> list[RootOutcome]:
        reasons: list[RootOutcome] = []
        with ExitStack() as stack:
            try:
                sessions_fd = stack.enter_context(child_directory(home_fd, "sessions"))
            except FileNotFoundError:
                sweep.discovery_done = True
                return reasons
            if sweep.root_scan is None:
                sweep.root_scan = _EntryScan(sessions_fd, budget.charge_entry)
            else:
                sweep.root_scan.charge = budget.charge_entry
            while len(reasons) < min(self.bounds.roots_advanced, self.bounds.metadata_candidates):
                try:
                    if sweep.current_root is None:
                        try:
                            sweep.current_root = _next_root(sweep)
                        except RetentionPlannerError:
                            sweep.discovery_blocked = True
                            sweep.root_scan.close()
                            break
                        if sweep.current_root is None:
                            break
                    outcome = self._decide(home_fd, sessions_fd, sweep, budget)
                except _UserYield:
                    raise
                except _Deferred:
                    break
                if outcome is None:
                    break
                reasons.append(outcome)
                sweep.decided += 1
                sweep.current_root = None
                if outcome.closed:
                    sweep.selected.append(outcome.root_id)
                    sweep.bytes += outcome.bytes
                elif outcome.reason:
                    _tally(outcome.reason, sweep.skips, sweep.errors)
        return reasons

    def _decide(self, home_fd, sessions_fd, sweep: _Sweep, budget: _Budget) -> RootOutcome | None:
        """Decide the cursor root, or return None when it resumes next pass."""
        root_id = sweep.current_root
        assert root_id is not None
        scan = _ClosureBudget(budget)
        try:
            flight = self._hold(sessions_fd, root_id, scan)
            if not self._walk(flight, budget):
                return None
            reason = self._closure_reason(home_fd, sessions_fd, flight, sweep, scan)
        except _UserYield:
            raise
        except _Deferred:
            if self._flight is None:
                reason = "references not fully scanned"
            elif not self._flight.deferred:
                self._flight.deferred = True
                return None
            else:
                reason = "references not fully scanned"
        except (OSError, SessionError, RetentionPlannerError) as exc:
            reason = _failure_reason(exc)
        if reason is None:
            walk = self._flight.walk
            outcome = RootOutcome(root_id, True, None, walk.bytes, walk.max_activity)
        else:
            outcome = RootOutcome(root_id, False, reason)
        self._close_flight()
        return outcome

    def _hold(self, sessions_fd, root_id, scan) -> _InFlight:
        """Return the held lease set for ``root_id``, taking it when needed."""
        flight = self._flight
        if flight is not None and flight.root_id == root_id:
            info = os.stat(root_id, dir_fd=sessions_fd, follow_symlinks=False)
            if (info.st_dev, info.st_ino) != (flight.device, flight.inode):
                raise RetentionPlannerError("session changed during walk")
            return flight
        self._close_flight()
        stack = ExitStack()
        try:
            try:
                root_fd = stack.enter_context(child_directory(sessions_fd, root_id))
            except FileNotFoundError as exc:
                raise SessionNotFoundError(f"session {root_id} was not found") from exc
            store_dirs = [(), *_authority_store_dirs(root_fd, scan)]
            for comps in store_dirs:
                dfd = stack.enter_context(_descend(root_fd, comps))
                _flock_nb(dfd)
                if os.fstat(dfd).st_nlink == 0:
                    raise SessionNotFoundError(f"session {root_id} was not found")
                _lease_file(stack, dfd, _STORE_LOCK_NAME)
                _lease_file(stack, dfd, _RUNTIME_LEASE_NAME)
            info = os.fstat(root_fd)
        except BaseException:
            stack.close()
            raise
        self._flight = _InFlight(root_id, stack, root_fd, store_dirs, info.st_dev, info.st_ino)
        return self._flight

    def _walk(self, flight: _InFlight, budget: _Budget) -> bool:
        """Walk one bounded step; True once a walk finished and still matches."""
        walk = flight.walk
        root_entries = 0
        while not walk.done:
            if walk.listing is None:
                walk.listing = _walk_directory(flight, walk, budget)
            comps, entries = walk.listing
            with _descend(flight.root_fd, comps) as dfd:
                while root_entries < self.bounds.entries_per_root:
                    entries.charge = budget.charge_entry
                    try:
                        entry = next(entries)
                    except StopIteration:
                        entries.close()
                        walk.listing = None
                        break
                    _visit(flight, dfd, comps, entry)
                    root_entries += 1
                else:
                    return False
        if _fingerprints_intact(flight):
            return True
        if flight.rewalked:
            raise RetentionPlannerError("session changed during walk")
        flight.walk, flight.rewalked = _Walk(), True
        return False

    def _closure_reason(self, home_fd, sessions_fd, flight, sweep, scan, *, reserved=False) -> str | None:
        return _ClosureAuthority(self, home_fd, sessions_fd, flight, sweep, scan).classify(reserved=reserved)

    def _authority_sent_reason(self, flight, scan) -> str | None:
        for comps in flight.store_dirs:
            with _descend(flight.root_fd, comps) as directory_fd:
                reason = _sent_file_reason(directory_fd, scan)
                if reason is not None:
                    return reason
        return None

    def _pinned(self, sessions_fd, root_fd, root_id, scan) -> bool:
        """Own or inherited pin; an exhausted hop bound pins conservatively."""
        if is_retention_pinned(root_fd, scan=scan):
            return True
        seen = {root_id}
        current = root_id
        for _ in range(self.bounds.metadata_candidates):
            parent = _authority_parent_id(sessions_fd, current, scan)
            if parent is None:
                return False
            if parent in seen:
                return True
            seen.add(parent)
            try:
                with child_directory(sessions_fd, parent) as parent_fd:
                    if is_retention_pinned(parent_fd, scan=scan):
                        return True
            except FileNotFoundError:
                return True
            current = parent
        return True

    def _state_payload(self) -> dict:
        """Project memory state directly onto the registered shape."""
        payload = {
            "root_id": "pending", "device": 0, "inode": 0, "cutoff": "0",
            "walk_started_at": "0", "lease_epoch": self._lease_epoch,
            "frontier": [[]], "completed_directories": [], "max_activity": 0,
            "bytes": 0, "descendant_ids": [], "entry_count": 0,
            "reference_cursor": {}, "start_generation": 0, "references": {},
            "phase": "discover", "preview": self._latest,
        }
        if self._sweep is not None:
            payload.update(
                cutoff=str(self._sweep.cutoff_ns),
                walk_started_at=str(self._sweep.anchor),
            )
        if self._flight is not None:
            walk = self._flight.walk
            payload.update(
                root_id=self._flight.root_id,
                device=self._flight.device,
                inode=self._flight.inode,
                frontier=[list(c) for c in walk.frontier]
                + ([list(walk.listing[0])] if walk.listing is not None else []),
                completed_directories=[list(f) for f in walk.fingerprints],
                max_activity=walk.max_activity,
                bytes=walk.bytes,
                descendant_ids=["/".join(c) for c in self._flight.store_dirs if c],
                entry_count=walk.entries,
                phase="references" if walk.done else "walk",
            )
        return payload


class _ClosureAuthority:
    """One owner for candidate closure decisions and bounded references."""

    def __init__(self, planner, home_fd, sessions_fd, flight, sweep, scan):
        self.planner = planner
        self.home_fd = home_fd
        self.sessions_fd = sessions_fd
        self.flight = flight
        self.sweep = sweep
        self.scan = scan
        self._store_names = None

    def classify(self, *, reserved: bool = False) -> str | None:
        root_id = self.flight.root_id
        generation = _generation_value(self.planner.home, self.scan)
        ids = {root_id}
        for comps in self.flight.store_dirs:
            if comps:
                child_parts = [part for part in comps if part != _AGENTS_DIRNAME]
                ids.add(root_id + ":" + ":".join(child_parts))
        checks = (
            lambda: "session is being deleted" if not reserved and _reservation_present(self.home_fd, root_id, self.scan) else None,
            lambda: _authority_store_reason(self.flight, self.scan),
            lambda: _authority_transcript_recovery_reason(
                self.flight, self._names_by_store()
            ),
            lambda: _authority_memory_reconciliation_reason(
                self.flight, self._names_by_store()
            ),
            lambda: self.planner._authority_sent_reason(self.flight, self.scan),
            lambda: "pinned" if self.planner._pinned(self.sessions_fd, self.flight.root_fd, root_id, self.scan) else None,
            lambda: _authority_inbox_reason(self.home_fd, ids, self.scan),
            lambda: _authority_dependents(self.sessions_fd, root_id, self.scan),
        )
        if (reason := next((item for check in checks if (item := check()) is not None), None)) is not None:
            return reason
        if min(self.flight.walk.max_activity, self.sweep.anchor) >= self.sweep.cutoff_ns:
            return "not old enough"
        if _generation_value(self.planner.home, self.scan) != generation:
            return "references changed during scan"
        return None

    def _names_by_store(self):
        if self._store_names is None:
            stores = []
            for comps in self.flight.store_dirs:
                with (
                    _descend(self.flight.root_fd, comps) as dfd,
                    self.scan.iter_entries(dfd) as entries,
                ):
                    stores.append((comps, [entry.name for entry in entries]))
            self._store_names = stores
        return self._store_names


PlannerError = RetentionPlannerError


@dataclass(frozen=True)
class DryRunCandidate:
    """One root the sweep would select for deletion."""

    session_id: str
    age_days: float
    preview: str


def retention_dry_run(
    home: str | Path, *, days: int, bounds: RetentionBounds | None = None, now_ns=_now_ns,
) -> tuple[DryRunCandidate, ...]:
    """Run the sweep's candidate selection and nothing else.

    It takes no lease, coordinator, or state; it only reads and holds the same
    non-blocking session flocks the sweep holds, so it writes nothing to the home.
    """
    if type(days) is not int or days <= 0 or days > 3650:
        raise RetentionPlannerError("retention days must be in 1..3650")
    root = Path(home)
    with open_reader(root) as epoch:
        if not feature_enabled(epoch, StorageFeature.SESSION_RETENTION):
            raise RetentionPlannerError(_UPGRADE_HINT)
    planner = RetentionPlanner(root, None, bounds=bounds, now_ns=now_ns)  # type: ignore[arg-type]
    sweep = planner._sweep = _Sweep(days, now_ns())
    selected: list[RootOutcome] = []
    home_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        while not (sweep.discovery_done and sweep.current_root is None):
            if sweep.discovery_blocked:
                raise RetentionPlannerError("unsafe session root entry")
            budget = _Budget(planner.bounds, now_ns, now_ns() + planner.bounds.worker_ns)
            selected += [outcome for outcome in planner._advance(home_fd, sweep, budget) if outcome.closed]
        with child_directory(home_fd, "sessions") as sessions_fd:
            return tuple(
                DryRunCandidate(
                    outcome.root_id,
                    (sweep.anchor - min(outcome.activity_ns, sweep.anchor)) / _NS_PER_DAY,
                    _dry_run_preview(sessions_fd, outcome.root_id),
                )
                for outcome in selected
            )
    finally:
        planner.close()
        os.close(home_fd)


def _dry_run_preview(sessions_fd: int, session_id: str) -> str:
    """The session list's preview text, read without the list's session lease."""
    try:
        with child_directory(sessions_fd, session_id) as session_fd:
            return preview_text(first_user_message_at(session_fd))
    except (OSError, SessionError, ConversationIntegrityError):
        return ""

from ._helpers import (
    _authority_dependents,
    _authority_inbox_reason,
    _authority_memory_reconciliation_reason,
    _authority_parent_id,
    _authority_store_dirs,
    _authority_store_reason,
    _authority_transcript_recovery_reason,
    _descend,
    _EntryScan,
    _failure_reason,
    _fingerprints_intact,
    _flock_nb,
    _generation_value,
    _lease_file,
    _next_root,
    _preview_snapshot,
    _reservation_present,
    _sent_file_reason,
    _visit,
    _walk_directory,
)
