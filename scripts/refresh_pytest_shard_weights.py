"""Refresh checked-in CI weights from full-suite protocol timing TSVs of every CI platform."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles


def _read(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    timings = {row["nodeid"]: float(row["protocol_s"]) for row in rows}
    if len(timings) != len(rows):
        raise SystemExit(f"{path}: timing TSV contains duplicate nodeids")
    return timings


def _p75(values: list[float]) -> float:
    return values[0] if len(values) == 1 else quantiles(values, n=4, method="inclusive")[2]


def node_weights(samples: dict[str, list[dict[str, float]]]) -> dict[str, float]:
    """Per node, the p75 over platforms of its share of that platform's suite.

    Runs of one platform are averaged; shares are scaled back to seconds by the mean
    platform total, so a slower platform does not outweigh the others. The p75 (of
    py3.12, py3.14, and macOS: halfway between the median and the max) leans toward the
    platform where a test is slow without letting one platform's outlier set its
    weight; on the ZETA-152 samples it gave the lowest worst-platform shard imbalance
    of max, p75, and mean.
    """
    shares = []
    for runs in samples.values():
        nodes = {nodeid for run in runs for nodeid in run}
        seconds = {nodeid: mean(run[nodeid] for run in runs if nodeid in run) for nodeid in nodes}
        total = sum(seconds.values())
        shares.append({nodeid: value / total for nodeid, value in seconds.items()})
    scale = mean(mean(sum(run.values()) for run in runs) for runs in samples.values())
    return {
        nodeid: scale * _p75([share.get(nodeid, 0.0) for share in shares])
        for nodeid in set().union(*shares)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "timings",
        nargs="+",
        metavar="PLATFORM=TSV",
        help="TSV with one row per nodeid and protocol_s (including setup/teardown);"
        " repeat a PLATFORM label (e.g. py3.12, py3.14, macos) for more runs of it",
    )
    args = parser.parse_args()
    csv.field_size_limit(sys.maxsize)
    samples: dict[str, list[dict[str, float]]] = defaultdict(list)
    for spec in args.timings:
        label, sep, path = spec.partition("=")
        if not sep:
            parser.error(f"expected PLATFORM=TSV, got {spec!r}")
        samples[label].append(_read(Path(path)))
    timings = node_weights(samples)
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
