"""Sampled soft-cap retained-byte measurement, refusal/reclaim/resume state machine, and timer."""

from __future__ import annotations

import os
import sqlite3
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..health import CapacityState, CapacityWarning
from ..spool import (
    SpoolFile,
    SpoolLedger,
    UnsafeSpoolError,
    _open_flags_nofollow,
    stat_named_spools,
)
from .paths import MAX_BYTES, SQLITE_FILE_SUFFIXES, sqlite_file_paths

CAP_BYTES = MAX_BYTES  # 1 GiB
SAMPLE_INTERVAL_SECONDS = 0.250


def low_water_bytes(cap_bytes: int) -> int:
    return cap_bytes * 7 // 8


def normal_overshoot_bytes(cap_bytes: int) -> int:
    return 2 * cap_bytes + cap_bytes // 16


LOW_WATER_BYTES = low_water_bytes(CAP_BYTES)
NORMAL_OVERSHOOT_BYTES = normal_overshoot_bytes(CAP_BYTES)


def probe_db_layout(path: Path) -> tuple[int, int, int] | None:
    """Read the SQLite header layout before the writer opens or migrates the database."""
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0)
    except sqlite3.Error:
        return None
    try:
        user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
        page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
        return user_version, schema_version, page_size
    except sqlite3.Error:
        return None
    finally:
        conn.close()


@dataclass(frozen=True, slots=True)
class RetainedMeasurement:
    """One complete, inode-deduplicated retained-byte sample."""

    db_bytes: int
    wal_bytes: int
    shm_bytes: int
    journal_bytes: int
    spool_bytes: int
    used_bytes: int

    def as_file_dict(self) -> dict[str, int]:
        return {
            "db_bytes": self.db_bytes,
            "wal_bytes": self.wal_bytes,
            "shm_bytes": self.shm_bytes,
            "journal_bytes": self.journal_bytes,
            "spool_bytes": self.spool_bytes,
            "used_bytes": self.used_bytes,
        }


@dataclass(frozen=True, slots=True)
class AdmittedFinalized:
    """The single finalized capture task past the sole-writer admission cut."""

    file_id: str
    owner_tag: tuple[str, str]
    attempt_id: str


@dataclass(frozen=True, slots=True)
class CapacitySnapshot:
    """Immutable published storage-capacity snapshot shared by receiver health, serve, and TUI."""

    db_bytes: int | None
    wal_bytes: int | None
    shm_bytes: int | None
    journal_bytes: int | None
    spool_bytes: int | None
    used_bytes: int | None
    peak_bytes: int | None
    max_bytes: int
    low_water_bytes: int
    normal_overshoot_bytes: int
    capacity_state: CapacityState
    capacity_warning: CapacityWarning | None
    episode_started_ns: int | None
    warning_since_ns: int | None
    last_measurement_ns: int | None
    last_checkpoint_ns: int | None
    last_reclaim_ns: int | None

    @property
    def current_bytes(self) -> int | None:
        return self.used_bytes

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "db_bytes": self.db_bytes,
            "wal_bytes": self.wal_bytes,
            "shm_bytes": self.shm_bytes,
            "journal_bytes": self.journal_bytes,
            "spool_bytes": self.spool_bytes,
            "used_bytes": self.used_bytes,
            "peak_bytes": self.peak_bytes,
            "max_bytes": self.max_bytes,
            "low_water_bytes": self.low_water_bytes,
            "normal_overshoot_bytes": self.normal_overshoot_bytes,
            "episode_started_ns": self.episode_started_ns,
            "warning_since_ns": self.warning_since_ns,
            "last_measurement_ns": self.last_measurement_ns,
            "last_checkpoint_ns": self.last_checkpoint_ns,
            "last_reclaim_ns": self.last_reclaim_ns,
            "capacity_state": self.capacity_state,
            "capacity_warning": self.capacity_warning,
        }


def _stat_named_spools_without_ledger(directory: Path, *, missing_dir_ok: bool) -> dict[tuple[int, int], int]:
    flags = os.O_RDONLY | os.O_DIRECTORY | _open_flags_nofollow()
    try:
        dir_fd = os.open(directory, flags)
    except FileNotFoundError:
        if missing_dir_ok:
            return {}
        raise
    try:
        info = os.fstat(dir_fd)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise UnsafeSpoolError("telemetry directory failed ownership or type check")
        return stat_named_spools(dir_fd)
    finally:
        os.close(dir_fd)


def measure_retained_files(
    db_path: Path,
    ledger: SpoolLedger | None = None,
    *,
    require_db: bool = False,
    missing_dir_ok: bool = False,
) -> RetainedMeasurement:
    """Measure DB, WAL, SHM, main journal, named spools, and tracked descriptors once by inode."""
    inodes: dict[tuple[int, int], int] = {}
    sqlite_sizes: list[int] = []
    for suffix, file_path in zip(SQLITE_FILE_SUFFIXES, sqlite_file_paths(db_path), strict=True):
        try:
            info = os.lstat(file_path)
        except FileNotFoundError:
            if not suffix and require_db:
                raise
            sqlite_sizes.append(0)
            continue
        if not stat.S_ISREG(info.st_mode):
            raise UnsafeSpoolError(f"{file_path.name} is not a regular file")
        sqlite_sizes.append(info.st_size)
        key = (info.st_dev, info.st_ino)
        inodes[key] = max(inodes.get(key, 0), info.st_size)

    if ledger is not None:
        spool_inodes = ledger.stat_inventory()
    else:
        spool_inodes = _stat_named_spools_without_ledger(db_path.parent, missing_dir_ok=missing_dir_ok)

    spool_bytes = sum(spool_inodes.values())
    for key, size in spool_inodes.items():
        inodes[key] = max(inodes.get(key, 0), size)

    return RetainedMeasurement(
        db_bytes=sqlite_sizes[0],
        wal_bytes=sqlite_sizes[1],
        shm_bytes=sqlite_sizes[2],
        journal_bytes=sqlite_sizes[3],
        spool_bytes=spool_bytes,
        used_bytes=sum(inodes.values()),
    )


class CapacityMonitor:
    """Single owner of sampled retained-byte measurement, refusal/reclaim/resume state, and warnings.

    Lock order: ``CapacityMonitor._lock`` -> short-held ``SpoolLedger._lock``.
    No caller invokes ``CapacityMonitor`` while holding ``SpoolLedger._lock``.
    Complete file/descriptor acquisition and state publication are serialized under ``self._lock``.
    """

    def __init__(
        self,
        db_path: Path,
        *,
        cap_bytes: int | Callable[[], int] = CAP_BYTES,
        clock_ns: Callable[[], int] = time.time_ns,
        ledger: SpoolLedger | None = None,
        require_db: bool = True,
        on_need_reclaim: Callable[[CapacitySnapshot], None] | None = None,
        on_snapshot: Callable[[CapacitySnapshot], None] | None = None,
        measurer: Callable[[Path, SpoolLedger | None], RetainedMeasurement] | None = None,
    ) -> None:
        self._db_path = db_path
        self._cap_bytes = cap_bytes
        self._clock_ns = clock_ns
        self._ledger = ledger
        self._require_db = require_db
        self._on_need_reclaim = on_need_reclaim
        self._on_snapshot = on_snapshot
        self._measurer = measurer
        self._lock = threading.Lock()

        self._db_bytes: int | None = None
        self._wal_bytes: int | None = None
        self._shm_bytes: int | None = None
        self._journal_bytes: int | None = None
        self._spool_bytes: int | None = None
        self._used_bytes: int | None = None
        self._peak_bytes: int | None = None

        self._state: CapacityState = CapacityState.AVAILABLE
        self._in_episode: bool = False
        self._warning: CapacityWarning | None = None
        self._episode_started_ns: int | None = None
        self._warning_since_ns: int | None = None
        self._last_measurement_ns: int | None = None
        self._last_checkpoint_ns: int | None = None
        self._last_reclaim_ns: int | None = None

        self._normal_eligible: bool = True
        self._checkpoint_succeeded: bool = False
        self._owner_purge_pending: bool = False
        self._last_layout: tuple[int, int, int] | None = None
        self._pending_layout_change: bool = False
        self._pending_pinned_reader: bool = False
        self._admitted_in_flight: AdmittedFinalized | None = None

        self._snapshot: CapacitySnapshot = self._build_snapshot_locked()

    def _resolve_cap_locked(self) -> int:
        cap = self._cap_bytes() if callable(self._cap_bytes) else self._cap_bytes
        if type(cap) is not int or cap <= 0:
            raise ValueError(f"invalid capacity limit: {cap!r}")
        return cap

    def _build_snapshot_locked(self) -> CapacitySnapshot:
        cap = self._resolve_cap_locked()
        return CapacitySnapshot(
            db_bytes=self._db_bytes,
            wal_bytes=self._wal_bytes,
            shm_bytes=self._shm_bytes,
            journal_bytes=self._journal_bytes,
            spool_bytes=self._spool_bytes,
            used_bytes=self._used_bytes,
            peak_bytes=self._peak_bytes,
            max_bytes=cap,
            low_water_bytes=low_water_bytes(cap),
            normal_overshoot_bytes=normal_overshoot_bytes(cap),
            capacity_state=self._state,
            capacity_warning=self._warning,
            episode_started_ns=self._episode_started_ns,
            warning_since_ns=self._warning_since_ns,
            last_measurement_ns=self._last_measurement_ns,
            last_checkpoint_ns=self._last_checkpoint_ns,
            last_reclaim_ns=self._last_reclaim_ns,
        )

    def _publish_locked(self) -> CapacitySnapshot:
        snap = self._build_snapshot_locked()
        self._snapshot = snap
        return snap

    def _notify_snapshot(self, snap: CapacitySnapshot) -> None:
        if self._on_snapshot is not None:
            self._on_snapshot(snap)

    def _set_warning_locked(self, warning: CapacityWarning, now_ns: int) -> None:
        if (
            self._warning is None
            or (
                warning == CapacityWarning.MEASUREMENT_FAILED
                and self._warning != CapacityWarning.MEASUREMENT_FAILED
            )
            or (
                self._warning == CapacityWarning.NORMAL_PATH_OVERSHOOT
                and warning != CapacityWarning.NORMAL_PATH_OVERSHOOT
            )
        ):
            self._warning = warning
            self._warning_since_ns = now_ns

    def attach_ledger(self, ledger: SpoolLedger | None) -> None:
        with self._lock:
            self._ledger = ledger

    def set_require_db(self, require_db: bool) -> None:
        with self._lock:
            self._require_db = require_db

    def snapshot(self) -> CapacitySnapshot:
        return self._snapshot

    def admits_raw(self) -> bool:
        return self._snapshot.capacity_state == CapacityState.AVAILABLE

    @property
    def admitted_in_flight(self) -> AdmittedFinalized | None:
        with self._lock:
            return self._admitted_in_flight

    def try_admit_finalized(
        self,
        spool: SpoolFile,
        writer_fd: int,
        ledger: SpoolLedger,
        owner_tag: tuple[str, str],
        attempt_id: str,
    ) -> bool:
        """Sole-writer admission cut: validate the reserved capture descriptor and mark it in-flight."""
        with self._lock:
            if self._admitted_in_flight is not None:
                raise RuntimeError("sole-writer admission cut already has an in-flight finalized task")
            if not ledger.validate_pinned_descriptor(spool, writer_fd):
                return False
            self._admitted_in_flight = AdmittedFinalized(
                file_id=spool.file_id,
                owner_tag=owner_tag,
                attempt_id=attempt_id,
            )
            return True

    def finish_admitted_finalized(self, file_id: str) -> None:
        with self._lock:
            if self._admitted_in_flight is not None and self._admitted_in_flight.file_id == file_id:
                self._admitted_in_flight = None

    def observe_db_layout(self, *, user_version: int, schema_version: int, page_size: int) -> CapacitySnapshot:
        """Track SQLite schema version and page size; changes mark the episode non-normal with a sticky warning."""
        layout = (user_version, schema_version, page_size)
        with self._lock:
            if self._last_layout is None:
                self._last_layout = layout
                snap = self._snapshot
            elif layout != self._last_layout:
                self._last_layout = layout
                now_ns = self._clock_ns()
                if self._in_episode:
                    self._normal_eligible = False
                    self._set_warning_locked(CapacityWarning.SCHEMA_OR_PAGE_SIZE_CHANGE, now_ns)
                else:
                    self._pending_layout_change = True
                snap = self._publish_locked()
            else:
                snap = self._snapshot
        self._notify_snapshot(snap)
        return snap

    def set_owner_purge_pending(self, pending: bool) -> None:
        with self._lock:
            self._owner_purge_pending = pending

    def begin_reclaim(self) -> CapacitySnapshot:
        with self._lock:
            if self._in_episode and self._state in (CapacityState.REFUSING, CapacityState.RECLAIM_STALLED):
                self._state = CapacityState.RECLAIMING
            snap = self._publish_locked()
        self._notify_snapshot(snap)
        return snap

    def mark_reclaim_stalled(self) -> CapacitySnapshot:
        with self._lock:
            if self._in_episode:
                self._state = CapacityState.RECLAIM_STALLED
            snap = self._publish_locked()
        self._notify_snapshot(snap)
        return snap

    def record_checkpoint(
        self,
        *,
        succeeded: bool,
        busy: bool = False,
        bytes_reduced: bool = False,
    ) -> CapacitySnapshot:
        with self._lock:
            now_ns = self._clock_ns()
            if busy:
                self._checkpoint_succeeded = False
                if self._in_episode:
                    self._normal_eligible = False
                    self._set_warning_locked(CapacityWarning.PINNED_READER, now_ns)
                    self._state = CapacityState.RECLAIM_STALLED
                else:
                    self._pending_pinned_reader = True
            elif succeeded:
                self._last_checkpoint_ns = now_ns
                self._pending_pinned_reader = False
                if bytes_reduced:
                    self._last_reclaim_ns = now_ns
                if self._in_episode:
                    self._checkpoint_succeeded = True
            else:
                self._checkpoint_succeeded = False
                if self._in_episode:
                    self._state = CapacityState.RECLAIM_STALLED
            snap = self._publish_locked()
        self._notify_snapshot(snap)
        return snap

    def _acquire_locked(self) -> RetainedMeasurement | None:
        try:
            if self._measurer is not None:
                return self._measurer(self._db_path, self._ledger)
            return measure_retained_files(
                self._db_path,
                self._ledger,
                require_db=self._require_db,
                missing_dir_ok=not self._require_db,
            )
        except (OSError, UnsafeSpoolError):
            return None

    def sample(self, source: str) -> CapacitySnapshot:
        """Acquire a complete retained-byte sample and publish state transitions under one mutex."""
        wake = False
        with self._lock:
            now_ns = self._clock_ns()
            cap = self._resolve_cap_locked()
            low = low_water_bytes(cap)
            overshoot = normal_overshoot_bytes(cap)
            measurement = self._acquire_locked()

            if measurement is None:
                self._db_bytes = None
                self._wal_bytes = None
                self._shm_bytes = None
                self._journal_bytes = None
                self._spool_bytes = None
                self._used_bytes = None
                self._checkpoint_succeeded = False
                if not self._in_episode:
                    self._in_episode = True
                    self._episode_started_ns = now_ns
                    self._peak_bytes = None
                self._normal_eligible = False
                self._set_warning_locked(CapacityWarning.MEASUREMENT_FAILED, now_ns)
                self._state = CapacityState.RECLAIM_STALLED
                snap = self._publish_locked()
                wake = source in ("timer", "commit", "control", "startup")
            else:
                total = measurement.used_bytes
                self._last_measurement_ns = now_ns
                self._db_bytes = measurement.db_bytes
                self._wal_bytes = measurement.wal_bytes
                self._shm_bytes = measurement.shm_bytes
                self._journal_bytes = measurement.journal_bytes
                self._spool_bytes = measurement.spool_bytes
                self._used_bytes = total

                if not self._in_episode:
                    if total > cap:
                        self._in_episode = True
                        self._state = CapacityState.REFUSING
                        self._episode_started_ns = now_ns
                        self._peak_bytes = total
                        self._checkpoint_succeeded = False
                        self._normal_eligible = True
                        if self._pending_layout_change:
                            self._pending_layout_change = False
                            self._normal_eligible = False
                            self._set_warning_locked(CapacityWarning.SCHEMA_OR_PAGE_SIZE_CHANGE, now_ns)
                        if self._pending_pinned_reader:
                            self._pending_pinned_reader = False
                            self._normal_eligible = False
                            self._set_warning_locked(CapacityWarning.PINNED_READER, now_ns)
                        if self._normal_eligible and self._peak_bytes > cap + overshoot:
                            self._set_warning_locked(CapacityWarning.NORMAL_PATH_OVERSHOOT, now_ns)
                        wake = source in ("timer", "commit", "control", "startup")
                    else:
                        self._state = CapacityState.AVAILABLE
                        self._pending_layout_change = False
                        self._pending_pinned_reader = False
                else:
                    self._peak_bytes = total if self._peak_bytes is None else max(self._peak_bytes, total)
                    if self._normal_eligible and self._peak_bytes > cap + overshoot:
                        self._set_warning_locked(CapacityWarning.NORMAL_PATH_OVERSHOOT, now_ns)
                    if source == "commit" and total >= low:
                        self._checkpoint_succeeded = False
                    if (
                        source != "control"
                        and self._checkpoint_succeeded
                        and not self._owner_purge_pending
                        and total < low
                    ):
                        self._in_episode = False
                        self._state = CapacityState.AVAILABLE
                        self._episode_started_ns = None
                        self._peak_bytes = None
                        self._warning = None
                        self._warning_since_ns = None
                        self._normal_eligible = True
                        self._checkpoint_succeeded = False
                        self._pending_layout_change = False
                        self._pending_pinned_reader = False
                    elif source in ("timer", "commit", "control", "startup"):
                        wake = True
                snap = self._publish_locked()

        self._notify_snapshot(snap)
        if wake and self._on_need_reclaim is not None:
            self._on_need_reclaim(snap)
        return snap


class CapacityTimer:
    """Dedicated off-loop timer calling ``monitor.sample('timer')`` at ``interval_seconds``."""

    def __init__(
        self,
        monitor: CapacityMonitor,
        *,
        interval_seconds: float = SAMPLE_INTERVAL_SECONDS,
    ) -> None:
        self._monitor = monitor
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="zeta-telemetry-capacity-timer",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        # Keep the reference so callers can distinguish a timed-out join from a stop.

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._monitor.sample("timer")
