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
    CAPACITY_REFUSED = "capacity_refused"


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
_VERSION = re.compile(r"[A-Za-z0-9.+!_-]{1,128}")


@lru_cache(maxsize=1)
def _build() -> tuple[str, str | None]:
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
        self.version, self.sha = _build()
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
def _number(value: object) -> int | None:
    return value if type(value) is int and 0 <= value < (1 << 63) else None


def _storage_health(storage: object) -> dict[str, Any] | None:
    if not isinstance(storage, dict):
        return None
    cap = storage.get("cap_state")
    capacity_state = storage.get("capacity_state")
    capacity_warning = storage.get("capacity_warning")
    return {
        **{key: _number(storage.get(key)) for key in STORAGE_NUMBERS},
        "cap_state": cap if isinstance(cap, str) and cap in set(CapState) else None,
        "capacity_state": capacity_state if isinstance(capacity_state, str) and capacity_state in set(CapacityState) else None,
        "capacity_warning": capacity_warning if isinstance(capacity_warning, str) and capacity_warning in set(CapacityWarning) else None,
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


def receiver_health(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Allowlist the loopback response. Old receivers have no self-health payload."""
    health = payload.get("health")
    receiver = health.get("receiver") if isinstance(health, dict) else None
    return _process_health(receiver), _storage_health(payload.get("storage"))


def health_view(receiver=None, exporter=None, storage=None) -> dict[str, Any]:
    return {"receiver": receiver, "exporter": exporter, "storage": storage}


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
        "health": health_view(
            None if receiver is None else receiver.health, telemetry.exporter_health(),
            None if receiver is None else receiver.storage,
        ),
    }
