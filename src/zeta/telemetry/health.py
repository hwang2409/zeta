"""Closed self-health projection shared by OTLP health, serve, and the TUI."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from collections import Counter
from collections.abc import Mapping
from enum import StrEnum
from functools import lru_cache
from importlib.metadata import distribution
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import Telemetry


class Kind(StrEnum):
    REQUEST = "otlp_request"
    SPAN = "span"
    FACT = "fact"


class Outcome(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DROPPED = "dropped"
    FAILED = "failed"


class Reason(StrEnum):
    OK = "ok"
    INVALID_HOST = "invalid_host"
    INVALID_ORIGIN = "invalid_origin"
    MEDIA_TYPE = "media_type"
    ENCODING = "encoding"
    OVERSIZE = "oversize"
    STOPPING = "stopping"
    INVALID_BATCH = "invalid_batch"
    QUEUE_FULL = "queue_full"
    FOREIGN_HOME = "foreign_home"
    EXPIRED = "expired"
    RECEIVER_UNAVAILABLE = "receiver_unavailable"
    EXPORT_FAILED = "export_failed"
    STORE_FAILED = "store_failed"
    DISCONNECTED = "disconnected"
    FACTS_INTERNAL_COMMIT_FAILED = "facts_internal_commit_failed"
    FACTS_EXPIRED_REPORT = "facts_expired_report"
    FACTS_EXPIRED_RECORD = "facts_expired_record"
    FACTS_IDEMPOTENCE_CONFLICT = "facts_idempotence_conflict"
    CAPACITY_REFUSED = "capacity_refused"
    RATE_LIMITED = "rate_limited"


class CapState(StrEnum):
    WITHIN_CAP = "within_cap"
    PRUNING = "pruning"
    RECLAIM_REQUIRED = "over_cap_reclaim_required"
    OVER_CAP = "over_cap"


class CapacityState(StrEnum):
    AVAILABLE = "available"
    REFUSING = "refusing"
    RECLAIMING = "reclaiming"
    RECLAIM_STALLED = "reclaim_stalled"


class CapacityWarning(StrEnum):
    PINNED_READER = "pinned_reader"
    SCHEMA_OR_PAGE_SIZE_CHANGE = "schema_or_page_size_change"
    NORMAL_PATH_OVERSHOOT = "normal_path_overshoot"
    MEASUREMENT_FAILED = "measurement_failed"


class CaptureMode(StrEnum):
    RECEIVER_PROCESS = "receiver_process"
    RECEIVER_CHILD = "receiver_child"


class CaptureState(StrEnum):
    DISABLED = "disabled"
    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    STOPPING = "stopping"
    FAILED = "failed"


class VolumeState(StrEnum):
    COLLECTING = "collecting"
    COMPLETE = "complete"


class Counts:
    """Sparse process-local totals; the lock protects only in-memory counter operations."""

    def __init__(self) -> None:
        self._counts: Counter[tuple[Kind, Outcome, Reason]] = Counter()
        self._lock = Lock()

    def add(self, kind: Kind, outcome: Outcome, reason: Reason, count: int = 1) -> None:
        if count:
            with self._lock:
                self._counts[kind, outcome, reason] += count

    def view(self) -> list[dict[str, Any]]:
        with self._lock:
            counts = self._counts.copy()
        return [{"kind": k, "outcome": o, "reason": r, "count": n} for (k, o, r), n in sorted(counts.items())]


_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_GENERATION = re.compile(r"[0-9a-f]{32}")
_SHORT_GENERATION = re.compile(r"[0-9a-f]{8}")
_VERSION = re.compile(r"[A-Za-z0-9.+!_-]{1,128}")
_CAPTURE_MODES = frozenset(CaptureMode)
_CAPTURE_STATES = frozenset(CaptureState)
_VOLUME_STATES = frozenset(VolumeState)


@lru_cache(maxsize=1)
def build_identity() -> tuple[str, str | None]:
    """Return the installed zeta version and its build commit SHA, or None when unknown."""
    dist = distribution("zeta")
    sha = None
    try:
        metadata = json.loads(dist.read_text("direct_url.json") or "{}")
        sha = metadata.get("vcs_info", {}).get("commit_id")
        root = Path(__file__).resolve().parents[3]
        if metadata.get("dir_info", {}).get("editable") and (root / ".git").exists():
            sha = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=1,
            ).decode("ascii").strip()
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    return dist.version, sha if isinstance(sha, str) and _SHA.fullmatch(sha) else None


@lru_cache(maxsize=1)
def _generation(pid: int) -> tuple[str, int]:
    return uuid.uuid4().hex, time.monotonic_ns()


class ProcessHealth:
    def __init__(self) -> None:
        self.version, self.sha = build_identity()
        _generation(os.getpid())
        self.counts = Counts()

    def view(self, queue_depth: int, *, queue_byte_high_water: int | None = None, last_ingest_ns: int | None = None) -> dict[str, Any]:
        generation, started = _generation(os.getpid())
        return {
            "build_sha": self.sha, "version": self.version, "process_generation": generation,
            "uptime_ns": time.monotonic_ns() - started, "queue_depth": queue_depth,
            "queue_byte_high_water": queue_byte_high_water, "last_ingest_ns": last_ingest_ns,
            "observations": self.counts.view(),
        }


STORAGE_NUMBERS = (
    "db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes",
    "used_bytes", "peak_bytes", "max_bytes", "low_water_bytes", "normal_overshoot_bytes",
    "logical_bytes", "raw_cutoff_ns", "raw_retained_ns",
    "last_commit_ns", "last_prune_ns", "last_reclaim_ns",
    "episode_started_ns", "warning_since_ns", "last_measurement_ns", "last_checkpoint_ns",
    "orphan_count",
)
VOLUME_RETAINED_COMPONENTS = (
    "db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes", "used_bytes",
)
VOLUME_CONTENT_FIELDS = (
    "accepted_observations",
    "canonical_bytes_known", "canonical_observations_known", "canonical_observations_unknown",
    "logical_compressed_bytes_known", "compressed_observations_known", "compressed_observations_unknown",
    "new_unique_blob_bytes",
    "known_wire_bytes", "wire_observations_known", "wire_observations_unknown",
)
_VOLUME_DAY_NS = 86_400 * 10**9
CAPTURE_NUMBERS = (
    "active_streams",
    "raw_credits", "raw_credits_high_water",
    "canonical_credits", "canonical_credits_high_water",
    "compression_credits", "compression_credits_high_water",
    "client_terminal_control_depth", "client_terminal_control_high_water",
    "receiver_terminal_control_depth", "receiver_terminal_control_high_water",
    "accepted_count", "available_count", "deleted_count",
    "redacted_conflict_count", "capacity_refused_count", "transform_integrity_failed_count",
    "timeout_count", "partial_frame_count", "queue_full_count",
    "crash_count", "shutdown_count",
    "receiver_down_unrecorded_attempts", "client_terminal_overflow",
    "control_history_lost", "control_outcome_unknown", "retired_incarnation_count",
    "safe_spool_bytes", "safe_spool_reservations", "safe_spool_count", "safe_spool_oldest_age_ns",
    "encrypted_staging_bytes", "encrypted_staging_reservations", "encrypted_staging_count", "encrypted_staging_oldest_age_ns",
    "active_transforms_pass1", "active_transforms_merge", "active_transforms_pass2",
    "active_transforms_finalize", "active_transforms_commit",
    "cancellation_count",
    "worker_restart_count", "last_progress_age_ns", "last_terminal_ack_age_ns",
)


def _number(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < (1 << 63) else None


def _signed_number(value: object) -> int | None:
    return value if type(value) is int and -(1 << 63) < value < (1 << 63) else None


def _bounded_int(value: object, minimum: int, maximum: int) -> int | None:
    return value if type(value) is int and minimum <= value <= maximum else None


def _bool(value: object) -> bool | None:
    return value if type(value) is bool else None


def _volume_content_health(raw: object) -> dict[str, int] | None:
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, int] = {}
    for key in VOLUME_CONTENT_FIELDS:
        val = _number(raw.get(key))
        if val is None:
            return None
        out[key] = val
    return out


def _volume_retained_component_health(raw: object) -> dict[str, int | None]:
    if not isinstance(raw, Mapping):
        return {"start": None, "end": None, "peak": None, "net_change": None, "peak_excursion": None}
    return {
        "start": _number(raw.get("start")),
        "end": _number(raw.get("end")),
        "peak": _number(raw.get("peak")),
        "net_change": _signed_number(raw.get("net_change")),
        "peak_excursion": _number(raw.get("peak_excursion")),
    }


def _volume_retained_health(raw: object) -> dict[str, dict[str, int | None]] | None:
    if not isinstance(raw, Mapping):
        return None
    return {comp: _volume_retained_component_health(raw.get(comp)) for comp in VOLUME_RETAINED_COMPONENTS}


def _volume_day_health(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    day_start = _number(raw.get("day_start_ns"))
    covered = _bool(raw.get("covered"))
    covered_hours = _bounded_int(raw.get("covered_hours"), 0, 24)
    uncovered_hours = _bounded_int(raw.get("uncovered_hours"), 0, 24)
    if (
        day_start is None
        or covered is None
        or covered_hours is None
        or uncovered_hours is None
        or covered_hours + uncovered_hours != 24
        or covered != (covered_hours == 24)
    ):
        return None
    if covered:
        content = _volume_content_health(raw.get("content"))
        retained = _volume_retained_health(raw.get("retained"))
        if content is None or retained is None:
            return None
    else:
        content = None
        retained = None
    return {
        "day_start_ns": day_start,
        "covered": covered,
        "covered_hours": covered_hours,
        "uncovered_hours": uncovered_hours,
        "content": content,
        "retained": retained,
    }


def _volume_count_summary_health(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    available = _bool(raw.get("available"))
    total = _number(raw.get("total"))
    if available is None or total is None:
        return None
    if available:
        low, p50, p95 = _number(raw.get("low")), _number(raw.get("p50")), _number(raw.get("p95"))
        if low is None or p50 is None or p95 is None:
            return None
    else:
        low = p50 = p95 = None
    return {"available": available, "total": total, "low": low, "p50": p50, "p95": p95}


def _volume_byte_summary_health(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    available = _bool(raw.get("available"))
    known_bytes = _number(raw.get("known_bytes"))
    known_obs = _number(raw.get("known_observations"))
    unknown_obs = _number(raw.get("unknown_observations"))
    if available is None or known_bytes is None or known_obs is None or unknown_obs is None:
        return None
    if available and unknown_obs > 0:
        return None
    if available:
        low, p50, p95 = _number(raw.get("low")), _number(raw.get("p50")), _number(raw.get("p95"))
        if low is None or p50 is None or p95 is None:
            return None
    else:
        low = p50 = p95 = None
    return {
        "available": available,
        "known_bytes": known_bytes,
        "known_observations": known_obs,
        "unknown_observations": unknown_obs,
        "low": low,
        "p50": p50,
        "p95": p95,
    }


def _volume_current_partial_health(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    day_start = _number(raw.get("day_start_ns"))
    covered_through = _number(raw.get("covered_through_ns"))
    covered_ns = _bounded_int(raw.get("covered_ns"), 0, _VOLUME_DAY_NS)
    covered_hours = _bounded_int(raw.get("covered_hours"), 0, 24)
    content = _volume_content_health(raw.get("content"))
    retained = _volume_retained_health(raw.get("retained"))
    if (
        day_start is None
        or covered_through is None
        or covered_ns is None
        or covered_hours is None
        or content is None
        or retained is None
    ):
        return None
    return {
        "day_start_ns": day_start,
        "covered_through_ns": covered_through,
        "covered_ns": covered_ns,
        "covered_hours": covered_hours,
        "content": content,
        "retained": retained,
    }


def _volume_7d_health(volume: object) -> dict[str, Any] | None:
    if not isinstance(volume, Mapping):
        return None
    state = volume.get("state")
    if not isinstance(state, str) or state not in _VOLUME_STATES:
        return None
    window_start = _number(volume.get("window_start_ns"))
    window_end = _number(volume.get("window_end_ns"))
    segment_started = _number(volume.get("segment_started_ns"))
    last_sample = _number(volume.get("last_sample_ns"))
    first_full = _number(volume.get("first_fully_covered_hour_ns"))
    covered_days = _bounded_int(volume.get("covered_days"), 0, 7)
    uncovered_days = _bounded_int(volume.get("uncovered_days"), 0, 7)
    covered_hours = _bounded_int(volume.get("covered_hours"), 0, 168)
    uncovered_hours = _bounded_int(volume.get("uncovered_hours"), 0, 168)
    if (
        window_start is None
        or window_end is None
        or segment_started is None
        or last_sample is None
        or covered_days is None
        or uncovered_days is None
        or covered_hours is None
        or uncovered_hours is None
        or covered_days + uncovered_days != 7
        or covered_hours + uncovered_hours != 168
        or (state == VolumeState.COMPLETE.value) != (covered_days == 7)
    ):
        return None
    raw_days = volume.get("days")
    if not isinstance(raw_days, (list, tuple)) or len(raw_days) > 7:
        return None
    days: list[dict[str, Any]] = []
    for raw_day in raw_days:
        day = _volume_day_health(raw_day)
        if day is None:
            return None
        days.append(day)
    raw_summary = volume.get("summary")
    if not isinstance(raw_summary, Mapping):
        return None
    acc = _volume_count_summary_health(raw_summary.get("accepted_observations"))
    uniq = _volume_count_summary_health(raw_summary.get("new_unique_blob_bytes"))
    canon = _volume_byte_summary_health(raw_summary.get("canonical_bytes"))
    comp = _volume_byte_summary_health(raw_summary.get("logical_compressed_bytes"))
    wire = _volume_byte_summary_health(raw_summary.get("wire_bytes"))
    if acc is None or uniq is None or canon is None or comp is None or wire is None:
        return None
    retained = _volume_retained_health(volume.get("retained"))
    raw_partial = volume.get("current_partial")
    current_partial = _volume_current_partial_health(raw_partial)
    if retained is None or "current_partial" not in volume or (raw_partial is not None and current_partial is None):
        return None
    return {
        "state": state,
        "window_start_ns": window_start,
        "window_end_ns": window_end,
        "segment_started_ns": segment_started,
        "last_sample_ns": last_sample,
        "first_fully_covered_hour_ns": first_full,
        "covered_days": covered_days,
        "uncovered_days": uncovered_days,
        "covered_hours": covered_hours,
        "uncovered_hours": uncovered_hours,
        "days": days,
        "summary": {
            "accepted_observations": acc,
            "new_unique_blob_bytes": uniq,
            "canonical_bytes": canon,
            "logical_compressed_bytes": comp,
            "wire_bytes": wire,
        },
        "retained": retained,
        "current_partial": current_partial,
    }


def _capture_health(capture: object) -> dict[str, Any] | None:
    if not isinstance(capture, Mapping):
        return None
    mode = capture.get("mode")
    state = capture.get("state")
    generation = capture.get("receiver_generation")
    selected_mode = capture.get("selected_mode")
    evidence = capture.get("qualification_evidence_version")
    return {
        "mode": str(mode) if isinstance(mode, str) and mode in _CAPTURE_MODES else None,
        "state": str(state) if isinstance(state, str) and state in _CAPTURE_STATES else None,
        "receiver_generation": generation if isinstance(generation, str) and _SHORT_GENERATION.fullmatch(generation) else None,
        **{key: _number(capture.get(key)) for key in CAPTURE_NUMBERS},
        "outcomes_not_durable_while_receiver_down": _bool(capture.get("outcomes_not_durable_while_receiver_down")),
        "selected_mode": str(selected_mode) if isinstance(selected_mode, str) and selected_mode in _CAPTURE_MODES else None,
        "qualification_evidence_version": evidence if isinstance(evidence, str) and _VERSION.fullmatch(evidence) else None,
    }


def _storage_health(storage: object) -> dict[str, Any] | None:
    if not isinstance(storage, Mapping):
        return None
    cap = storage.get("cap_state")
    capacity_state = storage.get("capacity_state")
    capacity_warning = storage.get("capacity_warning")
    return {
        **{key: _number(storage.get(key)) for key in STORAGE_NUMBERS},
        "cap_state": cap if isinstance(cap, str) and cap in set(CapState) else None,
        "capacity_state": capacity_state if isinstance(capacity_state, str) and capacity_state in set(CapacityState) else None,
        "capacity_warning": capacity_warning if isinstance(capacity_warning, str) and capacity_warning in set(CapacityWarning) else None,
        "volume_7d": _volume_7d_health(storage.get("volume_7d")),
    }


def _process_health(receiver: object) -> dict[str, Any] | None:
    if not isinstance(receiver, dict):
        return None
    for name, pattern in (("version", _VERSION), ("process_generation", _GENERATION)):
        value = receiver.get(name)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            return None
    observations = _observations(receiver.get("observations"))
    if observations is None:
        return None
    sha = receiver.get("build_sha")
    return {
        "version": receiver["version"], "process_generation": receiver["process_generation"],
        "build_sha": sha if isinstance(sha, str) and _SHA.fullmatch(sha) else None,
        **{key: _number(receiver.get(key)) for key in ("uptime_ns", "queue_depth", "queue_byte_high_water", "last_ingest_ns")},
        "observations": observations,
    }


def _observations(rows: object) -> list[dict[str, Any]] | None:
    if not isinstance(rows, list) or len(rows) > len(Kind) * len(Outcome) * len(Reason):
        return None
    counts = Counts()
    try:
        for row in rows:
            count = _number(row["count"])
            if count is None:
                return None
            counts.add(Kind(row["kind"]), Outcome(row["outcome"]), Reason(row["reason"]), count)
    except (KeyError, TypeError, ValueError):
        return None
    return counts.view()


def receiver_health(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Allowlist the loopback response. Old receivers have no self-health payload."""
    health = payload.get("health")
    receiver = health.get("receiver") if isinstance(health, dict) else None
    return _process_health(receiver), _storage_health(payload.get("storage")), _capture_health(payload.get("capture"))


def health_view(receiver=None, exporter=None, storage=None, capture=None) -> dict[str, Any]:
    return {"receiver": receiver, "exporter": exporter, "storage": storage, "capture": capture}


def freeze_live(live: Mapping[str, Any]) -> Mapping[str, Any]:
    """Copy the bounded JSON-shaped view into immutable slash worker inputs."""
    return MappingProxyType({key: _freeze(value) for key, value in live.items()})


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return freeze_live(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def live_view(telemetry: Telemetry) -> dict[str, Any]:
    """Project immutable-in-use cached snapshots without reading the network or disk."""
    receiver = telemetry.receiver()
    exported = telemetry.status()
    return {
        "receiver": None if receiver is None else receiver.state,
        "last_export": exported.last_export,
        "last_export_ns": exported.last_export_ns,
        "receiver_version": None if receiver is None else receiver.version,
        "health": health_view(
            None if receiver is None else receiver.health, telemetry.exporter_health(),
            None if receiver is None else receiver.storage,
            None if receiver is None else receiver.capture,
        ),
    }
