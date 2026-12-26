"""Refresh checked-in CI weights from full-suite protocol timing TSVs (one per run, averaged per nodeid)."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "timings",
        type=Path,
        nargs="+",
        help="TSV per run with one row per nodeid and protocol_s (including setup/teardown)",
    )
    args = parser.parse_args()
    csv.field_size_limit(sys.maxsize)
    runs: dict[str, list[float]] = defaultdict(list)
    for path in args.timings:
        with path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source, delimiter="\t"))
        if len({row["nodeid"] for row in rows}) != len(rows):
            parser.error(f"{path} contains duplicate nodeids")
        for row in rows:
            runs[row["nodeid"]].append(float(row["protocol_s"]))
    timings = {nodeid: mean(seconds) for nodeid, seconds in runs.items()}
    files: dict[str, float] = defaultdict(float)
    for nodeid, seconds in timings.items():
        files[nodeid.split("::")[0]] += seconds
    # A file over a sixteenth of the suite (a quarter of one Ubuntu shard) is split per test, so
    # its cross-version drift spreads over shards instead of landing on one.
    split_s = sum(files.values()) / 16
    data = {
        "default_ms": round(1000 * mean(timings.values())),
        "files_ms": {
            path: round(1000 * seconds) for path, seconds in files.items() if seconds <= split_s
        },
        "split_tests_ms": {
            nodeid: round(1000 * seconds)
            for nodeid, seconds in timings.items()
            if files[nodeid.split("::")[0]] > split_s
        },
    }
    destination = Path(__file__).resolve().parents[1] / "tests/support/pytest_shard_weights.json"
    destination.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
