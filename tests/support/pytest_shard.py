"""Partition the live pytest collection using checked-in runner timings."""

import argparse
import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import pytest

_WEIGHTS = Path(__file__).with_name("pytest_shard_weights.json")
_REPORTS = pytest.StashKey[set[str]]()


def shard_spec(value: str) -> tuple[int, int]:
    index, _, count = value.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError(f"expected INDEX/COUNT with 1 <= INDEX <= COUNT, got {value!r}")
    return int(index), int(count)


def assign_shards(
    nodeids: Iterable[str], weights: dict[str, int], default_weight: int, count: int
) -> dict[str, int]:
    # Stable tie-breaks scatter equal-cost tests instead of grouping them by file.
    loads = dict.fromkeys(range(1, count + 1), 0)
    assignments = {}

    def priority(nodeid: str) -> tuple[int, bytes, str]:
        return (
            -weights.get(nodeid, default_weight), sha256(nodeid.encode()).digest(), nodeid
        )

    for nodeid in sorted(set(nodeids), key=priority):
        shard = min(loads, key=loads.__getitem__)
        assignments[nodeid] = shard
        loads[shard] += weights.get(nodeid, default_weight)
    return assignments


def nodeid_digest(nodeids: Iterable[str]) -> int:
    # Additive multiset hash: disjoint shards' digests sum (mod 2**256) to the collection's.
    return sum(int.from_bytes(sha256(nodeid.encode()).digest()) for nodeid in nodeids) % 2**256


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--ci-shard", type=shard_spec, help="CI shard as INDEX/COUNT, e.g. 1/4")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    spec = config.getoption("--ci-shard")
    if spec is None:
        return
    shard, count = spec
    data = json.loads(_WEIGHTS.read_text(encoding="utf-8"))
    nodeids = [item.nodeid for item in items]
    assignments = assign_shards(nodeids, data["tests_ms"], data["default_ms"], count)
    selected, deselected = [], []
    for item in items:
        (selected if assignments[item.nodeid] == shard else deselected).append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = sorted(selected, key=lambda item: item.nodeid)
    # Exact-once proof from CI logs: every shard shows the same collected count and
    # digest, selected counts add up to it, and selected digests sum to it mod 2**256.
    report = (
        f"ci-shard {shard}/{count}: selected {len(selected)} of {len(nodeids)};"
        f" selected digest {nodeid_digest(item.nodeid for item in selected):064x};"
        f" collected digest {nodeid_digest(nodeids):064x}"
    )
    if hasattr(config, "workeroutput"):
        config.workeroutput["ci_shard"] = report
    else:
        config.stash[_REPORTS] = {report}


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    report = getattr(node, "workeroutput", {}).get("ci_shard")
    if report is not None:
        node.config.stash.setdefault(_REPORTS, set()).add(report)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    # xdist workers each report; more than one distinct line means they disagreed.
    for report in sorted(terminalreporter.config.stash.get(_REPORTS, set())):
        terminalreporter.write_line(report)
