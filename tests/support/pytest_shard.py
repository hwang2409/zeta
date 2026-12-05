"""Partition the live pytest collection using checked-in runner timings."""

import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import pytest

_SHARDS = range(1, 5)
_WEIGHTS = Path(__file__).with_name("pytest_shard_weights.json")


def assign_shards(
    nodeids: Iterable[str], weights: dict[str, int], default_weight: int
) -> dict[str, int]:
    # Stable tie-breaks scatter equal-cost tests instead of grouping them by file.
    loads = dict.fromkeys(_SHARDS, 0)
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


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--ci-shard", type=int, choices=_SHARDS, help="CI shard index (1–4)")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    shard = config.getoption("--ci-shard")
    if shard is None:
        return
    data = json.loads(_WEIGHTS.read_text(encoding="utf-8"))
    assignments = assign_shards(
        (item.nodeid for item in items), data["tests_ms"], data["default_ms"]
    )
    selected, deselected = [], []
    for item in items:
        (selected if assignments[item.nodeid] == shard else deselected).append(item)
    config.hook.pytest_deselected(items=deselected)
    # Keep testpaths order: tests/ sets up isolation before in-package tests run.
    items[:] = selected
