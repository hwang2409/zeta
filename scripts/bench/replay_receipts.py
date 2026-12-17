"""The telemetry-v1 evidence format and receipt-only gate (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from itertools import pairwise
from pathlib import Path
from typing import Any

from replay_primitives import publish_json_exclusive

VERSION = 2
WORKLOAD = "telemetry-v1"
STUB = {"provider": "ollama", "model": "bench-stub", "script": "telemetry-v1", "rows": 50, "cols": 200}
FRAMES = [1] * 11 + [40]
SAMPLE_COUNTS = {"provider_send": 10, "turn": 11, "key_first_byte": 30, "key_render": 30}
COMPONENTS = ("db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes", "used_bytes")
SCALE = ("transcript_bytes", "resident_rows", "branch_head", "markers", "budget")
PARITY = ("messages", "tokens", "fact_floor", "view", "delta")
SIGNALS = ("queue_depth", "queue_bytes", "raw_bytes", "spool_bytes", "reservations")
LOSS = ("dropped", "failed", "incomplete", "queue_full", "timeout", "transform_integrity", "capacity_refused", "unknown")
LIMITS = ("queue_capacity", "max_body_bytes", "raw_credit_window", "max_chunk_bytes", "spool_cap", "staging_factor")
FIELDS = (
    "version", "workload", "run_id", "sample_id", "pair_id", "session_id", "order", "state",
    "attestation", "argv", "clock", "head", "scale", "settings", "stub", "transport",
    "samples", "watchdog", "parity", "health", "retained", "paths", "processes", "verdict",
    "fixture", "fixture_proof_digest", "failure_step", "failure_code",
)
PREFLIGHT_FIELDS = (
    "version", "workload", "session_id", "head", "attestation", "fixture", "fixture_proof_digest",
    "verdict", "failure_step", "failure_code",
)
FIXTURE_FIELDS = (
    "pressure_pairs", "pressure_messages", "fixed_floor_tokens", "pressured_context_tokens",
    "target_budget_tokens", "pinned_provider_budget", "assembly_budget_tokens",
)
FAILURES = {
    "attestation": ("attestation_refused",),
    "fixture_measure": ("fixture_measure_failed", "fixture_changed"),
    "fixture_select": ("fixture_incompatible",),
    "settings": ("settings_failed", "settings_mismatch"),
    "provider_pin": ("provider_pin_failed",),
    "session_open": ("session_open_failed",),
    "budget_write": ("budget_write_failed",),
    "budget_readback": ("budget_readback_mismatch",),
    "pressure_append": ("pressure_append_failed",),
    "forced_compaction": ("compaction_failed", "budget_exceeded"),
    "marker_check": ("marker_missing",),
    "parity_build": ("parity_build_failed",),
    "receiver_start": ("receiver_failed",),
    "tui_drive": ("tui_failed",),
    "health_readback": ("health_failed",),
    "watchdog_read": ("watchdog_failed",),
    "cleanup": ("cleanup_failed",),
    "final_attestation": ("head_or_import_changed",),
    "evidence_validation": ("evidence_invalid",),
    "publication": ("publication_failed",),
}
MAX_RECEIPT = 256 * 1024


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def hex_id(value: Any, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def record(value: Any, keys: tuple[str, ...]) -> dict:
    require(type(value) is dict and value.keys() == set(keys), "wrong receipt fields")
    return value


def integers(value: Any, keys: tuple[str, ...], *, nonnegative: bool = True) -> dict:
    row = record(value, keys)
    require(all(type(n) is int and (not nonnegative or n >= 0) for n in row.values()), "invalid counters")
    return row


def number(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def absolute(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("/") and "\x00" not in value


def endpoint(state: str) -> dict:
    return {"enabled": state == "on", "source": "builtin" if state == "on" else "off", "editable": True}


def validate_terminal(row: dict) -> None:
    step, code = row["failure_step"], row["failure_code"]
    require(row["verdict"] in ("passed", "failed"), "nonterminal evidence")
    if row["verdict"] == "passed":
        require(step is None and code is None, "unexpected failure pair")
    else:
        require(isinstance(step, str) and step in FAILURES
                and code in (*FAILURES[step], "timeout", "interrupted"), "invalid failure pair")


def fixture_proof_digest(fixture: dict, session_id: str, head: str) -> str:
    f = integers(fixture, FIXTURE_FIELDS)
    require((f["pressure_pairs"], f["pressure_messages"]) == (20, 40), "wrong pressure size")
    floor, full, target, provider, assembly = (f[key] for key in FIXTURE_FIELDS[2:])
    require(floor < target <= assembly < full and target == (floor + full) // 2
            and assembly <= provider <= 2 * target + 2, "invalid fixture interval")
    require(hex_id(session_id, 32) and hex_id(head, 40), "invalid fixture identity")
    return "fixture-v1:" + digest({
        "proof_schema": "telemetry-v1-fixture-proof-v1", "receipt_schema": VERSION,
        "workload": WORKLOAD, "session_id": session_id, "head": head, "fixture": f,
    })


def validate_fixture(row: dict, head: str) -> None:
    require(row["fixture_proof_digest"] == fixture_proof_digest(row["fixture"], row["session_id"], head),
            "wrong fixture proof digest")


def _validate_attestation(value: Any) -> None:
    attestation = record(value, ("version", "run_id", "allowed_digest", "isolated"))
    require(type(attestation["version"]) is int and attestation["version"] == 1 and attestation["isolated"] is True,
            "not an attested replay copy")
    require(hex_id(attestation["run_id"], 32) and hex_id(attestation["allowed_digest"], 64), "invalid attestation identity")


def _validate_clean_head(git: dict, head: str) -> None:
    require(git["requested"] == git["start"] == git["end"] == head, "mixed head")
    require(git["start_clean"] is True and git["end_clean"] is True, "dirty head")


def validate_preflight(row: dict, head: str) -> None:
    record(row, PREFLIGHT_FIELDS)
    require(type(row["version"]) is int and row["version"] == VERSION and row["workload"] == WORKLOAD,
            "wrong preflight schema")
    validate_terminal(row)
    require(row["verdict"] == "passed", "failed preflight")
    _validate_clean_head(record(row["head"], ("requested", "start", "end", "start_clean", "end_clean")), head)
    _validate_attestation(row["attestation"])
    validate_fixture(row, head)


def require_same_fixture(row: dict, preflight: dict) -> None:
    require(all(row[key] == preflight[key] for key in ("session_id", "fixture", "fixture_proof_digest")),
            "preflight fixture mismatch")


def validate_header(row: dict, head: str) -> None:
    record(row, FIELDS)
    require(type(row["version"]) is int and row["version"] == VERSION, "wrong receipt version")
    require(row["workload"] == WORKLOAD, "wrong workload")
    for key in ("run_id", "sample_id", "pair_id"):
        require(hex_id(row[key], 32), f"invalid {key}")
    require(hex_id(row["session_id"], 32), "invalid session id")
    require(type(row["order"]) is int and 1 <= row["order"] <= 10, "invalid order")
    require(row["state"] in ("off", "on"), "invalid state")
    validate_terminal(row)
    git = record(row["head"], ("requested", "start", "end", "start_clean", "end_clean", "worktree", "imports"))
    require(git["requested"] == head, "wrong requested head")


def validate_evidence(row: dict, head: str) -> None:
    git = row["head"]
    _validate_clean_head(git, head)
    validate_fixture(row, head)
    require(absolute(git["worktree"]) and isinstance(git["imports"], list) and git["imports"], "missing import proof")
    prefix = Path(git["worktree"]) / "src/zeta"
    require(all(absolute(p) and ".." not in Path(p).parts and Path(p).is_relative_to(prefix) for p in git["imports"]), "foreign import")
    _validate_attestation(row["attestation"])
    require(isinstance(row["argv"], list) and all(isinstance(v, str) for v in row["argv"]), "invalid argv")
    clock = integers(row["clock"], ("utc_start_ns", "utc_end_ns", "mono_start_ns", "mono_end_ns"))
    require(clock["mono_start_ns"] <= clock["mono_end_ns"] and clock["utc_start_ns"] <= clock["utc_end_ns"], "reversed run clock")
    scales = record(row["scale"], ("start", "end", "pinned_budget"))
    before, after = (integers(scales[key], SCALE) for key in ("start", "end"))
    require(type(scales["pinned_budget"]) is int
            and scales["pinned_budget"] == after["budget"] == row["fixture"]["pinned_provider_budget"]
            and after["markers"] > before["markers"], "wrong eviction fixture")
    settings = record(row["settings"], ("home", "production"))
    expected = endpoint(row["state"])
    for readback in settings.values():
        record(readback, tuple(expected))
        require(readback == expected and type(readback["enabled"]) is bool and readback["editable"] is True, "wrong telemetry readback")
    stub = record(row["stub"], tuple(STUB))
    require(stub == STUB and all(type(stub[k]) is int for k in ("rows", "cols")), "wrong provider, stub or PTY")
    transport = record(row["transport"], ("requests", "terminals", "frames", "unexpected"))
    expected_transport = {"requests": 12, "terminals": 12, "frames": FRAMES, "unexpected": 0}
    require(transport == expected_transport and all(type(v) is int for v in (
        transport["requests"], transport["terminals"], transport["unexpected"],
    )) and all(type(v) is int for v in transport["frames"]), "wrong frame or request counts")
    samples = record(row["samples"], tuple(SAMPLE_COUNTS))
    for key, count in SAMPLE_COUNTS.items():
        values = samples[key]
        require(isinstance(values, list) and len(values) == count and all(
            isinstance(v, list) and len(v) == 2 and all(number(n) for n in v) for v in values
        ), f"invalid {key} samples")
    stalls = record(row["watchdog"], ("count", "max_ms"))
    require(type(stalls["count"]) is int and stalls["count"] == 0
            and number(stalls["max_ms"]) and stalls["max_ms"] == 0, "TUI watchdog stall")
    parity = record(row["parity"], ("inputs", "input_digest", "digest"))
    hashes = record(parity["inputs"], PARITY)
    require(all(hex_id(h, 64) for h in hashes.values()) and digest(hashes) == parity["input_digest"] and hex_id(parity["digest"], 64), "wrong parity digest")
    paths = record(row["paths"], ("raw", "terminal", "summary"))
    require(all(absolute(v) for v in paths.values()) and len(set(paths.values())) == 3, "invalid evidence paths")
    processes = record(row["processes"], ("tui", "receiver", "idle", "clean"))
    require(type(processes["tui"]) is int and processes["tui"] == 0 and processes["idle"] is True and processes["clean"] is True, "nonterminal process")
    receiver = processes["receiver"]
    require((type(receiver) is int and receiver in (0, -15)) if row["state"] == "on"
            else receiver is None, "receiver exit mismatch")
    validate_health(row)


def validate_health(row: dict) -> None:
    health = record(row["health"], ("limits", "start", "end", "peak", "loss"))
    constants = integers(health["limits"], LIMITS)
    require(all(constants.values()), "missing queue constants")
    require(constants["queue_capacity"] == 64 and constants["max_body_bytes"] == 8 * 1024**2
            and constants["raw_credit_window"] == 32 and constants["max_chunk_bytes"] == 65_536
            and constants["staging_factor"] == 2, "queue constants differ from telemetry-v1")
    bounds = dict(zip(SIGNALS, (
        constants["queue_capacity"], constants["queue_capacity"] * constants["max_body_bytes"],
        constants["raw_credit_window"] * constants["max_chunk_bytes"], constants["spool_cap"], constants["spool_cap"],
    ), strict=True))
    require(not any(integers(health["loss"], LOSS).values()), "telemetry loss")
    start, end, peak = (integers(health[key], SIGNALS) for key in ("start", "end", "peak"))
    require(all(max(start[k], end[k]) <= peak[k] <= bounds[k] for k in SIGNALS), "queue bound exceeded")
    require(not any(end.values()), "receiver not idle")
    retained = record(row["retained"], ("start", "end", "peak", "net", "schema_version", "volume_7d", "retained_window_ns"))
    a, b, c = (integers(retained[k], COMPONENTS) for k in ("start", "end", "peak"))
    net = integers(retained["net"], COMPONENTS, nonnegative=False)
    require(all(net[k] == b[k] - a[k] and c[k] >= max(a[k], b[k]) for k in COMPONENTS), "invalid retained measurements")
    if row["state"] == "off":
        require(not any(peak.values()) and not any(c.values()) and retained["schema_version"] is None
                and retained["volume_7d"] is None and retained["retained_window_ns"] is None, "off run has receiver evidence")
    else:
        require(type(retained["schema_version"]) is int and retained["schema_version"] == 11, "receiver schema is not v11")
        _validate_volume(retained["volume_7d"])
        require(retained["retained_window_ns"] is None or type(retained["retained_window_ns"]) is int and retained["retained_window_ns"] >= 0, "invalid retained window")


# Closed v11 wire projection. Keep the receipt-only scorer independent of zeta.
_DAY_NS = 86_400 * 10**9
_VOLUME_DAYS = 7
_VOLUME_COUNTS = ("accepted_observations", "new_unique_blob_bytes")
_BYTE_FAMILIES = {
    "canonical_bytes": ("canonical_bytes_known", "canonical_observations_known", "canonical_observations_unknown"),
    "logical_compressed_bytes": ("logical_compressed_bytes_known", "compressed_observations_known", "compressed_observations_unknown"),
    "wire_bytes": ("known_wire_bytes", "wire_observations_known", "wire_observations_unknown"),
}
_VOLUME_CONTENT = (*_VOLUME_COUNTS, *(key for family in _BYTE_FAMILIES.values() for key in family))
_VOLUME_TIMES = ("window_start_ns", "window_end_ns", "segment_started_ns", "last_sample_ns")
_VOLUME_COVERAGE = ("covered_days", "uncovered_days", "covered_hours", "uncovered_hours")
_VOLUME_KEYS = (
    "state", *_VOLUME_TIMES, "first_fully_covered_hour_ns", *_VOLUME_COVERAGE,
    "days", "summary", "retained", "current_partial",
)


def _validate_volume(volume: Any) -> None:
    require(type(volume) is dict and volume.keys() == set(_VOLUME_KEYS), "wrong v11 volume fields")
    require(volume["state"] == "collecting", "expected fresh v11 volume state")
    coverage = integers({key: volume[key] for key in _VOLUME_COVERAGE}, _VOLUME_COVERAGE)
    require(tuple(coverage.values()) == (0, _VOLUME_DAYS, 0, _VOLUME_DAYS * 24), "invalid fresh v11 volume coverage")
    times = integers({key: volume[key] for key in _VOLUME_TIMES}, _VOLUME_TIMES)
    start, end, segment, sample = times.values()
    require(start % _DAY_NS == 0 and end == start + _VOLUME_DAYS * _DAY_NS
            and end <= sample < end + _DAY_NS and segment <= sample
            and volume["first_fully_covered_hour_ns"] is None,
            "invalid v11 volume window")
    days = volume["days"]
    require(type(days) is list and len(days) == _VOLUME_DAYS, "expected seven v11 volume days")
    for index, value in enumerate(days):
        _volume_day(value, start + index * _DAY_NS)
    _volume_summary(volume["summary"])
    _volume_retained(volume["retained"])
    if (raw_partial := volume["current_partial"]) is not None:
        partial = record(raw_partial, ("day_start_ns", "covered_through_ns", "covered_ns", "covered_hours", "content", "retained"))
        keys = ("day_start_ns", "covered_through_ns", "covered_ns", "covered_hours")
        day, through, duration, hours = integers({k: partial[k] for k in keys}, keys).values()
        require(day == end and through == sample and hours * (_DAY_NS // 24) <= duration <= through - day,
                "invalid v11 volume partial")
        integers(partial["content"], _VOLUME_CONTENT)
        _volume_retained(partial["retained"])


def _volume_day(value: Any, expected_start: int) -> None:
    day = record(value, ("day_start_ns", "covered", "covered_hours", "uncovered_hours", "content", "retained"))
    keys = ("day_start_ns", "covered_hours", "uncovered_hours")
    require(day["covered"] is False and tuple(integers({k: day[k] for k in keys}, keys).values()) == (expected_start, 0, 24)
            and day["content"] is None and day["retained"] is None, "invalid fresh v11 volume day")


def _volume_retained(value: Any) -> None:
    for component in record(value, COMPONENTS).values():
        stats = record(component, ("start", "end", "peak", "net_change", "peak_excursion"))
        require(all(n is None or type(n) is int and (k == "net_change" or n >= 0) for k, n in stats.items()),
                "invalid v11 retained size")
        start, end, peak, net, excursion = (stats[k] for k in ("start", "end", "peak", "net_change", "peak_excursion"))
        require(all(n is None or peak is not None and peak >= n for n in (start, end))
                and net == (end - start if end is not None and start is not None else None)
                and excursion == (peak - start if peak is not None and start is not None else None),
                "invalid v11 retained statistics")


def _volume_summary(value: Any) -> None:
    summary = record(value, (*_VOLUME_COUNTS, *_BYTE_FAMILIES))
    for key, distribution in summary.items():
        counts = ("total",) if key in _VOLUME_COUNTS else ("known_bytes", "known_observations", "unknown_observations")
        ranks = ("low", "p50", "p95")
        row = record(distribution, ("available", *counts, *ranks))
        require(row["available"] is False and all(row[k] is None for k in ranks), "invalid v11 volume distribution")
        integers({k: row[k] for k in counts}, counts)


def _quantiles(samples: list) -> dict:
    ordered = sorted(v[0] for v in samples)
    return {
        "n": len(ordered),
        **{f"p{p}_ms": ordered[(len(ordered) * p + 99) // 100 - 1] for p in (50, 95)},
        "max_ms": ordered[-1],
        "load_range": [min(v[1] for v in samples), max(v[1] for v in samples)],
    }


def _pair(rows: list[dict], index: int) -> dict:
    states = ("off", "on") if index % 2 else ("on", "off")
    require(tuple(r["state"] for r in rows) == states, "nonalternating pair order")
    a, b = rows
    require(a["pair_id"] == b["pair_id"], "mixed pair")
    for key in ("parity", "stub", "transport", "session_id"):
        require(a[key] == b[key], f"pair {key} mismatch")
    require(a["scale"]["start"] == b["scale"]["start"], "pair start-scale mismatch")
    require(a["attestation"]["allowed_digest"] == b["attestation"]["allowed_digest"], "pair allowed sessions mismatch")
    return {"session_id": a["session_id"], "pair_id": a["pair_id"], "index": index, "runs": [
        {"state": r["state"], "sample_id": r["sample_id"], "run_id": r["run_id"], "timings": {
            key: _quantiles(r["samples"][key]) for key in SAMPLE_COUNTS
        }} for r in rows
    ]}


def evaluate(rows: list[dict], preflights: list[dict], head: str) -> dict:
    require(len(rows) == 20, "expected exactly 20 terminal receipts")
    require(len(preflights) == 2, "expected exactly two preflights")
    for preflight in preflights:
        validate_preflight(preflight, head)
    intended = {p["session_id"]: p for p in preflights}
    require(len(intended) == 2, "duplicate preflight session")
    for row in rows:
        validate_header(row, head)
        require(row["verdict"] == "passed", "failed run")
        require(row["session_id"] in intended, "unexpected session")
        validate_evidence(row, head)
        require_same_fixture(row, intended[row["session_id"]])
    for key in ("sample_id", "run_id"):
        require(len({r[key] for r in rows}) == 20, f"duplicate {key}")
    require(len({r["attestation"]["run_id"] for r in [*preflights, *rows]}) == 22, "reused replay home")
    require(len({digest(r["health"]["limits"]) for r in rows}) == 1, "mixed queue constants")
    sessions = sorted({r["session_id"] for r in rows})
    require(len(sessions) == 2, "expected two sessions")
    pairs = []
    for sid in sessions:
        matched = sorted((r for r in rows if r["session_id"] == sid), key=lambda r: r["order"])
        require([r["order"] for r in matched] == list(range(1, 11)), "missing or duplicate order")
        require(all(a["clock"]["mono_end_ns"] <= b["clock"]["mono_start_ns"] for a, b in pairwise(matched)), "misordered run clocks")
        for index in range(1, 6):
            pairs.append(_pair(matched[index * 2 - 2:index * 2], index))
    require(len({p["pair_id"] for p in pairs}) == 10, "duplicate pair id")
    timings = {state: {key: _quantiles([
        v for row in rows if row["state"] == state for v in row["samples"][key]
    ]) for key in SAMPLE_COUNTS} for state in ("off", "on")}
    ok = all(timings["on"]["provider_send"][k] <= 1.01 * timings["off"]["provider_send"][k] for k in ("p50_ms", "p95_ms"))
    return {"pairs": pairs, "timings": timings, "verdict": "passed" if ok else "failed", "failure_step": None if ok else "evidence_validation",
            "failure_code": None if ok else "evidence_invalid"}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON fields")
    return result


def read_artifact(path: Path) -> dict:
    require(path.suffix == ".json", "not a terminal JSON path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        st = os.fstat(handle.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size <= MAX_RECEIPT, "unsafe receipt file")
        data = handle.read(MAX_RECEIPT + 1)
    require(len(data) <= MAX_RECEIPT, "oversize receipt")
    return json.loads(data, object_pairs_hook=_unique_object)


def score(paths: list[Path], preflights: list[Path], output: Path, head: str) -> int:
    require(hex_id(head, 40), "expected a full commit SHA")
    return int(not publish_json_exclusive(output, lambda: _score_payload(paths, preflights, output, head)))


def _score_payload(paths: list[Path], preflights: list[Path], output: Path, head: str) -> dict:
    rows = []
    try:
        require(len(paths) == 20, "expected exactly 20 terminal receipts")
        require(len(preflights) == 2, "expected exactly two preflights")
        for path in paths:
            row = read_artifact(path)
            validate_header(row, head)
            locations = record(row["paths"], ("raw", "terminal", "summary"))
            require(Path(locations["terminal"]) == path.absolute() and Path(locations["summary"]) == output.absolute(), "receipt path mismatch")
            rows.append(row)
        result = evaluate(rows, [read_artifact(path) for path in preflights], head)
    except (OSError, ValueError, TypeError, RecursionError):
        # Do not copy untrusted receipt data or file errors into terminal evidence.
        result = {"verdict": "failed", "failure_step": "evidence_validation", "failure_code": "evidence_invalid", "pairs": [], "timings": {}}
    return {"version": VERSION, "workload": WORKLOAD, "head": head, **result}
