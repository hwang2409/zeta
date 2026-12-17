"""Writer-owned v11 seven-day content volume and global retained-size accounting.

All SQL mutations and cached projection refreshes run exclusively on the receiver writer
thread. Health, serve, and TUI consumers read only the immutable-in-use cached projection.
"""

from __future__ import annotations

import sqlite3
import threading
from typing import TYPE_CHECKING, Any, NamedTuple

from ..health import VOLUME_CONTENT_FIELDS, VOLUME_RETAINED_COMPONENTS, VolumeState

if TYPE_CHECKING:
    from .capacity import CapacitySnapshot
    from .content import InsertAccounting

HOUR_NS = 3_600 * 10**9
DAY_NS = 86_400 * 10**9
WINDOW_DAYS = 7
WINDOW_HOURS = WINDOW_DAYS * 24

_CONTENT_UPSERT = """
INSERT INTO hourly_content_volume (
    hour_ns, kind, latest_ns,
    accepted_observations,
    canonical_bytes_known, canonical_observations_known, canonical_observations_unknown,
    logical_compressed_bytes_known, compressed_observations_known, compressed_observations_unknown,
    new_unique_blob_bytes,
    known_wire_bytes, wire_observations_known, wire_observations_unknown
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(hour_ns, kind) DO UPDATE SET
    latest_ns = MAX(latest_ns, excluded.latest_ns),
    accepted_observations = accepted_observations + excluded.accepted_observations,
    canonical_bytes_known = canonical_bytes_known + excluded.canonical_bytes_known,
    canonical_observations_known = canonical_observations_known + excluded.canonical_observations_known,
    canonical_observations_unknown = canonical_observations_unknown + excluded.canonical_observations_unknown,
    logical_compressed_bytes_known = logical_compressed_bytes_known + excluded.logical_compressed_bytes_known,
    compressed_observations_known = compressed_observations_known + excluded.compressed_observations_known,
    compressed_observations_unknown = compressed_observations_unknown + excluded.compressed_observations_unknown,
    new_unique_blob_bytes = new_unique_blob_bytes + excluded.new_unique_blob_bytes,
    known_wire_bytes = known_wire_bytes + excluded.known_wire_bytes,
    wire_observations_known = wire_observations_known + excluded.wire_observations_known,
    wire_observations_unknown = wire_observations_unknown + excluded.wire_observations_unknown
"""

_RETAINED_SELECT_COLS = ", ".join(
    f"{comp}_{stat}"
    for comp in VOLUME_RETAINED_COMPONENTS
    for stat in ("start", "end", "peak")
)

_RETAINED_UPDATE = "UPDATE hourly_retained_size SET latest_sample_ns = ?, " + ", ".join(
    f"{comp}_{stat} = ?" for comp in VOLUME_RETAINED_COMPONENTS for stat in ("start", "end", "peak")
) + " WHERE hour_ns = ?"

_CONTENT_SUM_COLS = ", ".join(f"COALESCE(SUM({col}), 0)" for col in VOLUME_CONTENT_FIELDS)


class _RetainedSample(NamedTuple):
    latest_ns: int
    stats: tuple[int | None, ...]

    def append(self, sample: _RetainedSample) -> _RetainedSample:
        return _RetainedSample(max(self.latest_ns, sample.latest_ns), _combine_samples([self.stats, sample.stats]))


class _RetainedHour(NamedTuple):
    covered_ns: int
    covered_end_ns: int | None
    sample: _RetainedSample | None


def hour_floor(ns: int) -> int:
    return (ns // HOUR_NS) * HOUR_NS


def day_floor(ns: int) -> int:
    return (ns // DAY_NS) * DAY_NS


def window_bounds(now_ns: int) -> tuple[int, int]:
    end = day_floor(now_ns)
    start = max(0, end - WINDOW_DAYS * DAY_NS)
    return start, end


def nearest_rank_7(values: list[int]) -> tuple[int, int, int]:
    """Return (low, p50, p95) without interpolation for seven daily values."""
    if len(values) != WINDOW_DAYS:
        raise ValueError(f"expected {WINDOW_DAYS} daily values, got {len(values)}")
    ordered = sorted(values)
    # ceil(0.50 * 7) - 1 == 3 (4th value); ceil(0.95 * 7) - 1 == 6 (7th value).
    return ordered[0], ordered[3], ordered[6]


def init_v11_coverage(connection: sqlite3.Connection, now_ns: int) -> None:
    """Initialize the v11 singleton coverage row inside the migration transaction."""
    clamped = max(0, int(now_ns))
    connection.execute(
        "INSERT OR IGNORE INTO volume_coverage "
        "(singleton, segment_started_ns, last_sample_ns, first_fully_covered_hour_ns) "
        "VALUES (1, ?, ?, NULL)",
        (clamped, clamped),
    )


def _zero_content() -> dict[str, int]:
    return dict.fromkeys(VOLUME_CONTENT_FIELDS, 0)


def _aggregate_retained(rows: list[tuple[int | None, ...]]) -> dict[str, dict[str, int | None]]:
    stats = _combine_samples(rows) if rows else (None,) * (len(VOLUME_RETAINED_COMPONENTS) * 3)
    return {
        comp: {
            "start": start,
            "end": end,
            "peak": peak,
            "net_change": end - start if start is not None and end is not None else None,
            "peak_excursion": peak - start if start is not None and peak is not None else None,
        }
        for i, comp in enumerate(VOLUME_RETAINED_COMPONENTS)
        for start, end, peak in [stats[i * 3:i * 3 + 3]]
    }


def _combine_samples(rows: list[tuple[int | None, ...]]) -> tuple[int | None, ...]:
    result: list[int | None] = []
    for i in range(0, len(VOLUME_RETAINED_COMPONENTS) * 3, 3):
        peak = max((row[i + 2] for row in rows if row[i + 2] is not None), default=None)
        result.extend((rows[0][i], rows[-1][i + 1], peak))
    return tuple(result)


def _snapshot_stats(snap: CapacitySnapshot) -> tuple[int | None, ...]:
    return tuple(getattr(snap, comp) for comp in VOLUME_RETAINED_COMPONENTS for _ in range(3))


def _record_snapshot_tx(connection: sqlite3.Connection, sample: _RetainedSample) -> None:
    hour = hour_floor(sample.latest_ns)
    connection.execute("INSERT OR IGNORE INTO hourly_retained_size (hour_ns) VALUES (?)", (hour,))
    existing = connection.execute(
        f"SELECT latest_sample_ns, {_RETAINED_SELECT_COLS} FROM hourly_retained_size "
        "WHERE hour_ns = ? AND latest_sample_ns IS NOT NULL", (hour,),
    ).fetchone()
    if existing is not None:
        sample = _RetainedSample(existing[0], existing[1:]).append(sample)
    connection.execute(_RETAINED_UPDATE, (sample.latest_ns, *sample.stats, hour))


def _advance_coverage_tx(connection: sqlite3.Connection, now_ns: int) -> None:
    clamped = max(0, int(now_ns))
    row = connection.execute(
        "SELECT segment_started_ns, last_sample_ns, first_fully_covered_hour_ns "
        "FROM volume_coverage WHERE singleton = 1",
    ).fetchone()
    if row is None:
        init_v11_coverage(connection, clamped)
        return
    _segment_started_ns, last_sample_ns, first_full = row
    if clamped < last_sample_ns:
        # Backward wall-clock jump: start a fresh segment conservatively without bridging.
        connection.execute(
            "UPDATE volume_coverage SET segment_started_ns = ?, last_sample_ns = ? WHERE singleton = 1",
            (clamped, clamped),
        )
        return
    if clamped > last_sample_ns:
        window_start, _ = window_bounds(clamped)
        first_aligned = (
            last_sample_ns
            if last_sample_ns % HOUR_NS == 0
            else ((last_sample_ns // HOUR_NS) + 1) * HOUR_NS
        )
        if first_full is None and first_aligned + HOUR_NS <= clamped and first_aligned < window_start:
            first_full = first_aligned

        loop_start = hour_floor(max(last_sample_ns, window_start))
        loop_end = hour_floor(clamped)
        hour = loop_start
        while hour <= loop_end:
            seg_start = max(last_sample_ns, hour)
            seg_end = min(clamped, hour + HOUR_NS)
            if seg_end > seg_start:
                existing = connection.execute(
                    "SELECT covered_ns, covered_end_ns FROM hourly_retained_size WHERE hour_ns = ?",
                    (hour,),
                ).fetchone()
                if existing is None:
                    new_covered = seg_end - seg_start
                    new_end = seg_end
                    connection.execute(
                        "INSERT INTO hourly_retained_size (hour_ns, covered_ns, covered_end_ns) "
                        "VALUES (?, ?, ?)",
                        (hour, new_covered, new_end),
                    )
                else:
                    prev_covered, prev_end = existing
                    eff_start = max(seg_start, prev_end) if prev_end is not None else seg_start
                    added = max(0, seg_end - eff_start)
                    new_covered = min(HOUR_NS, prev_covered + added)
                    new_end = seg_end if prev_end is None else max(prev_end, seg_end)
                    connection.execute(
                        "UPDATE hourly_retained_size SET covered_ns = ?, covered_end_ns = ? "
                        "WHERE hour_ns = ?",
                        (new_covered, new_end, hour),
                    )
                if new_covered == HOUR_NS and (first_full is None or hour < first_full):
                    first_full = hour
            hour += HOUR_NS
    connection.execute(
        "UPDATE volume_coverage SET last_sample_ns = ?, first_fully_covered_hour_ns = ? "
        "WHERE singleton = 1",
        (clamped, first_full),
    )


def _prune_tx(connection: sqlite3.Connection, now_ns: int) -> None:
    cutoff, _ = window_bounds(max(0, int(now_ns)))
    if cutoff <= 0:
        return
    connection.execute("DELETE FROM hourly_content_volume WHERE hour_ns < ?", (cutoff,))
    connection.execute("DELETE FROM hourly_retained_size WHERE hour_ns < ?", (cutoff,))


def _load_hours(
    connection: sqlite3.Connection,
    start: int,
    end: int,
    pending_retained: dict[int, _RetainedSample] | None,
) -> tuple[dict[int, tuple[int, dict[str, int]]], dict[int, _RetainedHour]]:
    content_by_hour = {
        hour: (latest_ns, dict(zip(VOLUME_CONTENT_FIELDS, counts, strict=True)))
        for hour, latest_ns, *counts in connection.execute(
            f"SELECT hour_ns, MAX(latest_ns), {_CONTENT_SUM_COLS} FROM hourly_content_volume "
            "WHERE hour_ns >= ? AND hour_ns < ? GROUP BY hour_ns",
            (start, end),
        )
    }
    retained_by_hour = {
        hour: _RetainedHour(covered_ns, covered_end_ns, None if latest_ns is None else _RetainedSample(latest_ns, tuple(stats)))
        for hour, covered_ns, covered_end_ns, latest_ns, *stats in connection.execute(
            f"SELECT hour_ns, covered_ns, covered_end_ns, latest_sample_ns, {_RETAINED_SELECT_COLS} "
            "FROM hourly_retained_size WHERE hour_ns >= ? AND hour_ns < ?",
            (start, end),
        )
    }
    for hour, pending in (pending_retained or {}).items():
        if start <= hour < end:
            covered_ns, covered_end_ns, sample = retained_by_hour.get(hour, _RetainedHour(0, None, None))
            retained_by_hour[hour] = _RetainedHour(
                covered_ns, covered_end_ns, pending if sample is None else sample.append(pending),
            )
    return content_by_hour, retained_by_hour


def _current_partial(
    day_start: int,
    through: int,
    content_by_hour: dict[int, tuple[int, dict[str, int]]],
    retained_by_hour: dict[int, _RetainedHour],
) -> dict[str, Any] | None:
    last_hour = hour_floor(through)
    latest_content, _ = content_by_hour.get(last_hour, (0, {}))
    last_covered_ns, covered_end, sample = retained_by_hour.get(last_hour, _RetainedHour(0, None, None))
    # Whole later hours were excluded by the query. A boundary-hour aggregate
    # cannot be split if an observation or retained sample lies past the
    # inclusive watermark. Keep the rows for when the clock catches up.
    if max(latest_content, sample.latest_ns if sample else 0) > through:
        return None
    if covered_end is not None and covered_end > through:
        elapsed = through - last_hour
        # Clip an empty prefix or one known to have full coverage. A duration
        # and end alone cannot locate gaps in a partially covered prefix.
        if elapsed != 0 and last_covered_ns != HOUR_NS:
            return None
        last_covered_ns = elapsed

    content = _zero_content()
    retained_rows = []
    covered_ns = covered_hours = 0
    for hour in range(day_start, last_hour + HOUR_NS, HOUR_NS):
        if hour_content := content_by_hour.get(hour):
            for col, count in hour_content[1].items():
                content[col] += count
        if hour_retained := retained_by_hour.get(hour):
            duration = last_covered_ns if hour == last_hour else hour_retained.covered_ns
            covered_ns += duration
            covered_hours += duration == HOUR_NS
            if hour_retained.sample is not None:
                retained_rows.append(hour_retained.sample.stats)
    return {
        "day_start_ns": day_start,
        "covered_through_ns": through,
        "covered_ns": covered_ns,
        "covered_hours": covered_hours,
        "content": content,
        "retained": _aggregate_retained(retained_rows),
    }


def _build_projection(
    connection: sqlite3.Connection,
    now_ns: int,
    *,
    pending_retained: dict[int, _RetainedSample] | None = None,
) -> dict[str, Any]:
    window_start, window_end = window_bounds(now_ns)
    cov_row = connection.execute(
        "SELECT segment_started_ns, last_sample_ns, first_fully_covered_hour_ns "
        "FROM volume_coverage WHERE singleton = 1",
    ).fetchone()
    segment_started_ns, last_sample_ns, first_full = cov_row or (now_ns, now_ns, None)
    content_by_hour, retained_by_hour = _load_hours(
        connection, window_start, hour_floor(now_ns) + HOUR_NS, pending_retained,
    )

    # Build daily rows for complete UTC days in [window_start, window_end).
    days: list[dict[str, Any]] = []
    covered_days = 0
    covered_hours_total = 0
    window_content_total = _zero_content()
    window_retained_rows: list[tuple[int | None, ...]] = []

    day_start = window_start
    while day_start < window_end:
        day_covered_hours = 0
        day_content = _zero_content()
        day_retained_rows: list[tuple[int | None, ...]] = []
        for h_offset in range(24):
            hour = day_start + h_offset * HOUR_NS
            hour_content = content_by_hour.get(hour)
            if hour_content is not None:
                for col, count in hour_content[1].items():
                    day_content[col] += count
                    window_content_total[col] += count
            hour_ret = retained_by_hour.get(hour)
            if hour_ret is not None:
                if hour_ret.covered_ns == HOUR_NS:
                    day_covered_hours += 1
                if hour_ret.sample is not None:
                    day_retained_rows.append(hour_ret.sample.stats)
                    window_retained_rows.append(hour_ret.sample.stats)

        covered_hours_total += day_covered_hours
        is_covered = day_covered_hours == 24
        if is_covered:
            covered_days += 1
            days.append({
                "day_start_ns": day_start,
                "covered": True,
                "covered_hours": 24,
                "uncovered_hours": 0,
                "content": day_content,
                "retained": _aggregate_retained(day_retained_rows),
            })
        else:
            days.append({
                "day_start_ns": day_start,
                "covered": False,
                "covered_hours": day_covered_hours,
                "uncovered_hours": 24 - day_covered_hours,
                "content": None,
                "retained": None,
            })
        day_start += DAY_NS

    complete = len(days) == WINDOW_DAYS and covered_days == WINDOW_DAYS
    state = VolumeState.COMPLETE.value if complete else VolumeState.COLLECTING.value

    if complete:
        acc_low, acc_p50, acc_p95 = nearest_rank_7([d["content"]["accepted_observations"] for d in days])
        uniq_low, uniq_p50, uniq_p95 = nearest_rank_7([d["content"]["new_unique_blob_bytes"] for d in days])
        accepted_summary = {
            "available": True,
            "total": window_content_total["accepted_observations"],
            "low": acc_low,
            "p50": acc_p50,
            "p95": acc_p95,
        }
        unique_summary = {
            "available": True,
            "total": window_content_total["new_unique_blob_bytes"],
            "low": uniq_low,
            "p50": uniq_p50,
            "p95": uniq_p95,
        }
    else:
        accepted_summary = {
            "available": False,
            "total": window_content_total["accepted_observations"],
            "low": None,
            "p50": None,
            "p95": None,
        }
        unique_summary = {
            "available": False,
            "total": window_content_total["new_unique_blob_bytes"],
            "low": None,
            "p50": None,
            "p95": None,
        }

    def byte_family(bytes_col: str, known_col: str, unknown_col: str) -> dict[str, Any]:
        known_bytes = window_content_total[bytes_col]
        known_obs = window_content_total[known_col]
        unknown_obs = window_content_total[unknown_col]
        if complete and unknown_obs == 0:
            low, p50, p95 = nearest_rank_7([d["content"][bytes_col] for d in days])
            return {
                "available": True,
                "known_bytes": known_bytes,
                "known_observations": known_obs,
                "unknown_observations": 0,
                "low": low,
                "p50": p50,
                "p95": p95,
            }
        return {
            "available": False,
            "known_bytes": known_bytes,
            "known_observations": known_obs,
            "unknown_observations": unknown_obs,
            "low": None,
            "p50": None,
            "p95": None,
        }

    summary = {
        "accepted_observations": accepted_summary,
        "new_unique_blob_bytes": unique_summary,
        "canonical_bytes": byte_family(
            "canonical_bytes_known", "canonical_observations_known", "canonical_observations_unknown",
        ),
        "logical_compressed_bytes": byte_family(
            "logical_compressed_bytes_known", "compressed_observations_known", "compressed_observations_unknown",
        ),
        "wire_bytes": byte_family(
            "known_wire_bytes", "wire_observations_known", "wire_observations_unknown",
        ),
    }

    window_retained = _aggregate_retained(window_retained_rows)

    return {
        "state": state,
        "window_start_ns": window_start,
        "window_end_ns": window_end,
        "segment_started_ns": segment_started_ns,
        "last_sample_ns": last_sample_ns,
        "first_fully_covered_hour_ns": first_full,
        "covered_days": covered_days,
        "uncovered_days": WINDOW_DAYS - covered_days,
        "covered_hours": covered_hours_total,
        "uncovered_hours": WINDOW_HOURS - covered_hours_total,
        "days": days,
        "summary": summary,
        "retained": window_retained,
        "current_partial": _current_partial(window_end, now_ns, content_by_hour, retained_by_hour),
    }


class VolumeTracker:
    """Sole-writer owner of v11 volume tables and the cached immutable ``volume_7d`` projection."""

    def __init__(self) -> None:
        self._owner_thread_id: int | None = None
        self._projection: dict[str, Any] | None = None
        self._pending_retained: dict[int, _RetainedSample] = {}

    @property
    def owner_thread_id(self) -> int | None:
        return self._owner_thread_id

    @property
    def projection(self) -> dict[str, Any] | None:
        return self._projection

    def bind_writer_thread(self) -> None:
        self._owner_thread_id = threading.get_ident()

    def _require_writer_thread(self) -> None:
        if self._owner_thread_id is None or threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("volume accounting may only be mutated on the receiver writer thread")

    def start_segment(
        self,
        connection: sqlite3.Connection,
        now_ns: int,
        snap: CapacitySnapshot | None = None,
    ) -> None:
        """Start a new live-process coverage segment without bridging across restarts."""
        self._require_writer_thread()
        clamped = max(0, int(now_ns))
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            self._flush_pending_tx(connection)
            init_v11_coverage(connection, clamped)
            connection.execute(
                "UPDATE volume_coverage SET segment_started_ns = ?, last_sample_ns = ? WHERE singleton = 1",
                (clamped, clamped),
            )
            if snap is not None:
                _record_snapshot_tx(connection, _RetainedSample(clamped, _snapshot_stats(snap)))
            projection = _build_projection(connection, clamped)
        self._pending_retained.clear()
        self._projection = projection

    def record_accepted_tx(
        self,
        connection: sqlite3.Connection,
        now_ns: int,
        accounting: InsertAccounting,
    ) -> None:
        """Update hourly content counters inside the caller's active ``BEGIN IMMEDIATE`` transaction."""
        self._require_writer_thread()
        if not accounting.accepted:
            return
        clamped = max(0, int(now_ns))
        c_known = accounting.canonical_bytes is not None
        l_known = accounting.logical_compressed_bytes is not None
        w_known = accounting.wire_bytes is not None
        connection.execute(
            _CONTENT_UPSERT,
            (
                hour_floor(clamped),
                accounting.kind,
                clamped,
                1,
                accounting.canonical_bytes if c_known else 0,
                int(c_known),
                int(not c_known),
                accounting.logical_compressed_bytes if l_known else 0,
                int(l_known),
                int(not l_known),
                accounting.new_unique_blob_bytes,
                accounting.wire_bytes if w_known else 0,
                int(w_known),
                int(not w_known),
            ),
        )

    def record_sample(
        self,
        connection: sqlite3.Connection,
        now_ns: int,
        snap: CapacitySnapshot | None,
        *,
        prune: bool = False,
    ) -> None:
        """Advance live coverage, record one global retained-size snapshot, and refresh cached projection."""
        self._require_writer_thread()
        clamped = max(0, int(now_ns))
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            self._flush_pending_tx(connection)
            _advance_coverage_tx(connection, clamped)
            if snap is not None:
                _record_snapshot_tx(connection, _RetainedSample(clamped, _snapshot_stats(snap)))
            if prune:
                _prune_tx(connection, clamped)
            projection = _build_projection(connection, clamped)
        self._pending_retained.clear()
        self._projection = projection

    def observe_post_checkpoint(
        self,
        connection: sqlite3.Connection,
        now_ns: int,
        snap: CapacitySnapshot,
    ) -> None:
        """Capture a post-checkpoint snapshot in the cached projection without re-creating WAL frames."""
        self._require_writer_thread()
        clamped = max(0, int(now_ns))
        hour = hour_floor(clamped)
        sample = _RetainedSample(clamped, _snapshot_stats(snap))
        previous = self._pending_retained.get(hour)
        self._pending_retained[hour] = sample if previous is None else previous.append(sample)
        self._projection = _build_projection(connection, clamped, pending_retained=self._pending_retained)

    def flush_pending(self, connection: sqlite3.Connection) -> None:
        """Persist any buffered post-checkpoint retained-size samples before writer shutdown."""
        self._require_writer_thread()
        if not self._pending_retained:
            return
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            self._flush_pending_tx(connection)
        self._pending_retained.clear()

    def _flush_pending_tx(self, connection: sqlite3.Connection) -> None:
        for sample in self._pending_retained.values():
            _record_snapshot_tx(connection, sample)
