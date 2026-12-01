"""Result persistence and comparison; no desktop or Zeta runtime needed."""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from typing import Any

from .fixture import ARCS, LEGACY, V2

SCHEMA = 1


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            json.dump(payload, pending, indent=2, allow_nan=False)
            pending.write("\n")
            pending.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _number(value: object, *, integer: bool = True) -> bool:
    return (type(value) is int and value >= 0) or (
        not integer and type(value) is float and math.isfinite(value) and value >= 0
    )


def _load(path: Path) -> dict[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("trials"), list):
        raise ValueError(f"{path}: expected schema {SCHEMA} with a trials list")
    grouped = defaultdict(list)
    seen = set()
    for i, row in enumerate(data["trials"], 1):
        if (not isinstance(row, dict)
                or not isinstance(row.get("task"), str) or not re.fullmatch(r"[a-z][a-z0-9-]*", row["task"])
                or not _number(row.get("trial")) or row["trial"] == 0
                or type(row.get("success")) is not bool
                or not _number(row.get("wall_seconds"), integer=False)
                or not _number(row.get("screenshots"))
                or not isinstance(row.get("actions"), dict)
                or not all(_number(value) for value in row["actions"].values())
                or not all(key in row and (row[key] is None or _number(row[key]))
                           for key in ("input_tokens", "output_tokens"))):
            raise ValueError(f"{path}: invalid trial row {i}")
        if row.get("invalid_reason"):
            continue  # a retried trial; its spend stays in the results file, not in pass rates
        key = (row["task"], row["trial"])
        if key in seen:
            raise ValueError(f"{path}: duplicate trial {key}")
        seen.add(key)
        grouped[row["task"]].append(row)
    return dict(grouped)


def _metrics(rows: list[dict], *, totals: bool) -> list[str]:
    if not rows:
        return ["—"] * 5
    measured = [r for r in rows if not r.get("skip_reason")]
    if not measured:
        return ["skipped", "—", "—", "—", "—"]
    skipped = len(rows) - len(measured)
    rows = measured
    n = len(rows)
    wins = sum(r["success"] for r in rows)
    measure = sum if totals else median
    tokens = [r["input_tokens"] + r["output_tokens"] for r in rows
              if r["input_tokens"] is not None and r["output_tokens"] is not None]
    return [f"{wins}/{n} ({wins / n:.0%})" + (f"; {skipped} skipped" if skipped else ""), f"{measure(r['wall_seconds'] for r in rows):.1f}",
            f"{measure(sum(r['actions'].values()) for r in rows):g}",
            f"{measure(r['screenshots'] for r in rows):g}",
            f"{measure(tokens):g}" if len(tokens) == n else "—"]


def _wilson(rows: list[dict]) -> str:
    measured = [r for r in rows if not r.get("skip_reason")]
    n = len(measured)
    if not n:
        return "—"
    p = sum(r["success"] for r in measured) / n
    z = 1.96
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    radius = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return f"{max(0, center - radius):.0%}–{min(1, center + radius):.0%}"


def compare(base: Path, head: Path) -> str:
    before, after = _load(base), _load(head)
    lines = ["| task | success | wall (s) | actions | screenshots | tokens |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]

    def append(label: str, ids, *, totals: bool = False) -> tuple[list[dict], list[dict]]:
        left, right = ([row for task in ids for row in g.get(task, [])] for g in (before, after))
        base_metrics, head_metrics = (_metrics(rows, totals=totals) for rows in (left, right))
        lines.append("| " + " | ".join([label, *(f"{a} → {b}" for a, b in zip(base_metrics, head_metrics, strict=True))]) + " |")
        return left, right

    present = before.keys() | after.keys()
    interval = None
    if present & V2.keys():
        left, right = append("**v2**", V2, totals=True)
        interval = f"v2 success, 95% Wilson interval: {_wilson(left)} → {_wilson(right)}."
        for arc, ids in ARCS.items():
            if present & ids:
                append(f"v2 arc {arc}", ids, totals=True)
    if present & LEGACY.keys():
        append("**legacy**", LEGACY, totals=True)
    for task in sorted(present):
        append(task, (task,))
    if interval:
        lines.extend(("", interval))
    return "\n".join(lines)
