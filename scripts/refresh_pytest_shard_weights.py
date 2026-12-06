"""Refresh checked-in CI weights from a full-suite protocol timing TSV."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "timings", type=Path, help="TSV with one row per nodeid and protocol_s (including setup/teardown)"
    )
    args = parser.parse_args()
    csv.field_size_limit(sys.maxsize)
    with args.timings.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    timings = {row["nodeid"]: float(row["protocol_s"]) for row in rows}
    if len(timings) != len(rows):
        parser.error("timing TSV contains duplicate nodeids")
    # At 10 s, 63 rows kept the measured shard loads within 2% of the mean.
    data = {
        "default_ms": round(1000 * mean(seconds for seconds in timings.values() if seconds < 10)),
        "tests_ms": {
            nodeid: round(1000 * seconds)
            for nodeid, seconds in timings.items()
            if seconds >= 10
        },
    }
    destination = Path(__file__).resolve().parents[1] / "tests/support/pytest_shard_weights.json"
    destination.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
