"""Pure GitHub facts shared by the fleet watcher and the main merge gate.

Standard library only: scripts/merge_gate.py loads this file by path from its own checkout.
It must also import under the oldest system python3 the gate can meet (macOS /usr/bin/python3 3.9).
"""

from __future__ import annotations

REQUIRED_CHECKS_PATH = "branches/main/protection/required_status_checks"
MACOS_CHECK = "pytest (macos-latest)"
MACOS_SHARD_PREFIX = "pytest (macos-latest, shard "


def required_contexts(body: dict) -> list[str]:
    contexts = body.get("contexts")
    if not isinstance(contexts, list) or not contexts or not all(isinstance(c, str) for c in contexts):
        raise ValueError("cannot read the required checks of main")
    return contexts


def latest_check_runs(runs: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for run in runs:
        name = run.get("name")
        # Duplicate label events add skipped macOS runs, not macOS results.
        if name == MACOS_CHECK and run.get("conclusion") == "skipped":
            continue
        if name not in latest or run.get("id", 0) > latest[name].get("id", 0):
            latest[name] = run
    return latest


def check_outcome(run: dict | None) -> str:
    if run is None:
        return "missing"
    if run.get("status") != "completed":
        return "pending"
    if run.get("conclusion") == "success":
        return "success"
    return "cancelled" if run.get("conclusion") == "cancelled" else "failure"
