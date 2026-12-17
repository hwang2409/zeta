"""Writer-owned v11 seven-day content volume and global retained-size accounting.

All SQL mutations and cached projection refreshes run exclusively on the receiver writer
thread. Health, serve, and TUI consumers read only the immutable-in-use cached projection.
"""

from __future__ import annotations

import sqlite3
import threading
from typing import TYPE_CHECKING, Any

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
    hour_ns, kind,
    accepted_observations,
    canonical_bytes_known, canonical_observations_known, canonical_observations_unknown,
    logical_compressed_bytes_known, compressed_observations_known, compressed_observations_unknown,
    new_unique_blob_bytes,
    known_wire_bytes, wire_observations_known, wire_observations_unknown
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(hour_ns, kind) DO UPDATE SET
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

_RETAINED_UPDATE_SET = ", ".join(
    f"{comp}_start = CASE WHEN ? IS NOT NULL THEN COALESCE({comp}_start, ?) ELSE {comp}_start END, "
    f"{comp}_end = CASE WHEN ? IS NOT NULL THEN ? ELSE {comp}_end END, "
    f"{comp}_peak = CASE WHEN ? IS NOT NULL THEN "
    f"CASE WHEN {comp}_peak IS NULL THEN ? ELSE MAX({comp}_peak, ?) END ELSE {comp}_peak END"
    for comp in VOLUME_RETAINED_COMPONENTS
)
_RETAINED_UPDATE = f"UPDATE hourly_retained_size SET {_RETAINED_UPDATE_SET} WHERE hour_ns = ?"

_CONTENT_SUM_COLS = ", ".join(f"COALESCE(SUM({col}), 0)" for col in VOLUME_CONTENT_FIELDS)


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


def _empty_retained() -> dict[str, dict[str, int | None]]:
    return {
        comp: {
            "start": None,
            "end": None,
            "peak": None,
            "net_change": None,
            "peak_excursion": None,
        }
        for comp in VOLUME_RETAINED_COMPONENTS
    }


def _aggregate_retained(rows: list[tuple[int | None, ...]]) -> dict[str, dict[str, int | None]]:
    result = _empty_retained()
    if not rows:
        return result
    for comp_idx, comp in enumerate(VOLUME_RETAINED_COMPONENTS):
        base = comp_idx * 3
        start: int | None = None
        end: int | None = None
        peak: int | None = None
        for row in rows:
            r_start, r_end, r_peak = row[base], row[base + 1], row[base + 2]
            if r_start is not None and start is None:
                start = r_start
            if r_end is not None:
                end = r_end
            if r_peak is not None:
                peak = r_peak if peak is None else max(peak, r_peak)
        result[comp] = {
            "start": start,
            "end": end,
            "peak": peak,
            "net_change": None if (start is None or end is None) else end - start,
            "peak_excursion": None if (start is None or peak is None) else peak - start,
        }
    return result


def _merge_retained(
    items: list[dict[str, dict[str, int | None]]],
) -> dict[str, dict[str, int | None]]:
    result = _empty_retained()
    for comp in VOLUME_RETAINED_COMPONENTS:
        start: int | None = None
        end: int | None = None
        peak: int | None = None
        for item in items:
            entry = item[comp]
            if entry["start"] is not None and start is None:
                start = entry["start"]
            if entry["end"] is not None:
                end = entry["end"]
            if entry["peak"] is not None:
                peak = entry["peak"] if peak is None else max(peak, entry["peak"])
        result[comp] = {
            "start": start,
            "end": end,
            "peak": peak,
            "net_change": None if (start is None or end is None) else end - start,
            "peak_excursion": None if (start is None or peak is None) else peak - start,
        }
    return result


def _record_snapshot_tx(connection: sqlite3.Connection, hour: int, snap: CapacitySnapshot) -> None:
    connection.execute("INSERT OR IGNORE INTO hourly_retained_size (hour_ns) VALUES (?)", (hour,))
    params: list[int | None] = []
    for comp in VOLUME_RETAINED_COMPONENTS:
        value = getattr(snap, comp)
        params.extend((value, value, value, value, value, value, value))
    params.append(hour)
    connection.execute(_RETAINED_UPDATE, params)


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


def _merge_snap_into_stats(
    existing: list[int | None] | tuple[int | None, ...] | None,
    snap: CapacitySnapshot,
) -> list[int | None]:
    out = [None] * (len(VOLUME_RETAINED_COMPONENTS) * 3) if existing is None else list(existing)
    for idx, comp in enumerate(VOLUME_RETAINED_COMPONENTS):
        val = getattr(snap, comp)
        if val is None:
            continue
        base = idx * 3
        if out[base] is None:
            out[base] = val
        out[base + 1] = val
        peak = out[base + 2]
        out[base + 2] = val if peak is None else max(peak, val)
    return out


def _merge_stat_tuples(
    a: tuple[int | None, ...],
    b: list[int | None] | tuple[int | None, ...],
) -> tuple[int | None, ...]:
    out = list(a)
    for idx in range(len(VOLUME_RETAINED_COMPONENTS)):
        base = idx * 3
        if out[base] is None and b[base] is not None:
            out[base] = b[base]
        if b[base + 1] is not None:
            out[base + 1] = b[base + 1]
        if b[base + 2] is not None:
            out[base + 2] = b[base + 2] if out[base + 2] is None else max(out[base + 2], b[base + 2])
    return tuple(out)


def _flush_pending_tx(
    connection: sqlite3.Connection,
    pending: dict[int, list[int | None]],
) -> None:
    for hour, stats in sorted(pending.items()):
        connection.execute("INSERT OR IGNORE INTO hourly_retained_size (hour_ns) VALUES (?)", (hour,))
        existing = connection.execute(
            f"SELECT {_RETAINED_SELECT_COLS} FROM hourly_retained_size WHERE hour_ns = ?",
            (hour,),
        ).fetchone()
        merged = _merge_stat_tuples(existing, stats)
        set_cols = ", ".join(
            f"{comp}_{stat} = ?"
            for comp in VOLUME_RETAINED_COMPONENTS
            for stat in ("start", "end", "peak")
        )
        connection.execute(
            f"UPDATE hourly_retained_size SET {set_cols} WHERE hour_ns = ?",
            (*merged, hour),
        )


def _build_projection(
    connection: sqlite3.Connection,
    now_ns: int,
    *,
    pending_retained: dict[int, list[int | None]] | None = None,
) -> dict[str, Any]:
    clamped = max(0, int(now_ns))
    window_start, window_end = window_bounds(clamped)
    partial_end = window_end + DAY_NS

    cov_row = connection.execute(
        "SELECT segment_started_ns, last_sample_ns, first_fully_covered_hour_ns "
        "FROM volume_coverage WHERE singleton = 1",
    ).fetchone()
    if cov_row is None:
        segment_started_ns = clamped
        last_sample_ns = clamped
        first_full: int | None = None
    else:
        segment_started_ns, last_sample_ns, first_full = cov_row

    # Load all hourly content sums in [window_start, partial_end).
    content_by_hour: dict[int, dict[str, int]] = {}
    for row in connection.execute(
        f"SELECT hour_ns, {_CONTENT_SUM_COLS} FROM hourly_content_volume "
        "WHERE hour_ns >= ? AND hour_ns < ? GROUP BY hour_ns ORDER BY hour_ns",
        (window_start, partial_end),
    ):
        content_by_hour[row[0]] = dict(zip(VOLUME_CONTENT_FIELDS, row[1:], strict=True))

    # Load all hourly retained-size rows in [window_start, partial_end).
    retained_by_hour: dict[int, tuple[int, tuple[int | None, ...]]] = {}
    for row in connection.execute(
        f"SELECT hour_ns, covered_ns, {_RETAINED_SELECT_COLS} FROM hourly_retained_size "
        "WHERE hour_ns >= ? AND hour_ns < ? ORDER BY hour_ns",
        (window_start, partial_end),
    ):
        retained_by_hour[row[0]] = (row[1], row[2:])
    if pending_retained:
        for p_hour, p_stats in pending_retained.items():
            if window_start <= p_hour < partial_end:
                if p_hour in retained_by_hour:
                    cov_ns, db_stats = retained_by_hour[p_hour]
                    retained_by_hour[p_hour] = (cov_ns, _merge_stat_tuples(db_stats, p_stats))
                else:
                    retained_by_hour[p_hour] = (0, tuple(p_stats))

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
                for col in VOLUME_CONTENT_FIELDS:
                    day_content[col] += hour_content[col]
                    window_content_total[col] += hour_content[col]
            hour_ret = retained_by_hour.get(hour)
            if hour_ret is not None:
                cov_ns, stats = hour_ret
                if cov_ns == HOUR_NS:
                    day_covered_hours += 1
                day_retained_rows.append(stats)
                window_retained_rows.append(stats)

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

    if complete:
        window_retained = _merge_retained([d["retained"] for d in days])
    else:
        window_retained = _aggregate_retained(window_retained_rows)

    # Current partial day [window_end, partial_end).
    partial_content = _zero_content()
    partial_retained_rows: list[tuple[int | None, ...]] = []
    partial_covered_ns = 0
    partial_covered_hours = 0
    for h_offset in range(24):
        hour = window_end + h_offset * HOUR_NS
        hour_content = content_by_hour.get(hour)
        if hour_content is not None:
            for col in VOLUME_CONTENT_FIELDS:
                partial_content[col] += hour_content[col]
        hour_ret = retained_by_hour.get(hour)
        if hour_ret is not None:
            cov_ns, stats = hour_ret
            partial_covered_ns += cov_ns
            if cov_ns == HOUR_NS:
                partial_covered_hours += 1
            partial_retained_rows.append(stats)

    current_partial = {
        "day_start_ns": window_end,
        "covered_through_ns": last_sample_ns,
        "covered_ns": min(DAY_NS, partial_covered_ns),
        "covered_hours": partial_covered_hours,
        "content": partial_content,
        "retained": _aggregate_retained(partial_retained_rows),
    }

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
        "current_partial": current_partial,
    }


class VolumeTracker:
    """Sole-writer owner of v11 volume tables and the cached immutable ``volume_7d`` projection."""

    def __init__(self) -> None:
        self._owner_thread_id: int | None = None
        self._projection: dict[str, Any] | None = None
        self._pending_retained: dict[int, list[int | None]] = {}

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
            if self._pending_retained:
                _flush_pending_tx(connection, self._pending_retained)
            init_v11_coverage(connection, clamped)
            connection.execute(
                "UPDATE volume_coverage SET segment_started_ns = ?, last_sample_ns = ? WHERE singleton = 1",
                (clamped, clamped),
            )
            if snap is not None:
                _record_snapshot_tx(connection, hour_floor(clamped), snap)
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
        hour = hour_floor(max(0, int(now_ns)))
        c_known = accounting.canonical_bytes is not None
        l_known = accounting.logical_compressed_bytes is not None
        w_known = accounting.wire_bytes is not None
        connection.execute(
            _CONTENT_UPSERT,
            (
                hour,
                accounting.kind,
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
            if self._pending_retained:
                _flush_pending_tx(connection, self._pending_retained)
            _advance_coverage_tx(connection, clamped)
            if snap is not None:
                _record_snapshot_tx(connection, hour_floor(clamped), snap)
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
        self._pending_retained[hour] = _merge_snap_into_stats(self._pending_retained.get(hour), snap)
        self._projection = _build_projection(connection, clamped, pending_retained=self._pending_retained)

    def flush_pending(self, connection: sqlite3.Connection) -> None:
        """Persist any buffered post-checkpoint retained-size samples before writer shutdown."""
        self._require_writer_thread()
        if not self._pending_retained:
            return
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            _flush_pending_tx(connection, self._pending_retained)
        self._pending_retained.clear()
