"""Partition pytest by file before collection, using checked-in runner timings.

Whole files go to one shard, so a shard imports and collects only its own files.
Files too heavy for one shard ("split files") are collected by every shard and
divided per test after collection. A file absent from the weights goes to a
shard chosen by its path hash, so new files are never dropped.
"""

import argparse
import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import pytest

_WEIGHTS = Path(__file__).with_name("pytest_shard_weights.json")
_REPORTS = pytest.StashKey[set[str]]()
_FILES = pytest.StashKey[set[str]]()


def shard_spec(value: str) -> tuple[int, int]:
    index, _, count = value.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError(f"expected INDEX/COUNT with 1 <= INDEX <= COUNT, got {value!r}")
    return int(index), int(count)


def _hash(key: str) -> int:
    return int.from_bytes(sha256(key.encode()).digest())


def _pack(weights: dict[str, int], loads: dict[int, int]) -> dict[str, int]:
    # Stable tie-breaks scatter equal-cost keys instead of grouping them by name.
    assignments = {}
    for key in sorted(weights, key=lambda key: (-weights[key], _hash(key), key)):
        shard = min(loads, key=loads.__getitem__)
        assignments[key] = shard
        loads[shard] += weights[key]
    return assignments


class ShardPlan:
    """Shard of every test file and node, as a pure function of the weights and count."""

    def __init__(
        self, files_ms: dict[str, int], split_tests_ms: dict[str, int], default_ms: int, count: int
    ):
        self._count = count
        self._loads = dict.fromkeys(range(1, count + 1), 0)
        self._files = _pack(files_ms, self._loads)
        self._split_tests_ms = split_tests_ms
        self._split_files = {nodeid.split("::")[0] for nodeid in split_tests_ms}
        self._default_ms = default_ms

    def file_shard(self, path: str) -> int | None:
        """Shard owning a whole file, or ``None`` for a split file."""
        if path in self._split_files:
            return None
        if path in self._files:
            return self._files[path]
        return _hash(path) % self._count + 1

    def assign(self, nodes: Iterable[tuple[str, str]]) -> dict[str, int]:
        """Shard of each ``(file, nodeid)`` pair; split-file nodes fill the lightest shards."""
        assignments, split = {}, {}
        for path, nodeid in nodes:
            shard = self.file_shard(path)
            if shard is None:
                split[nodeid] = self._split_tests_ms.get(nodeid, self._default_ms)
            else:
                assignments[nodeid] = shard
        return assignments | _pack(split, dict(self._loads))


def nodeid_digest(nodeids: Iterable[str]) -> int:
    # Additive multiset hash: disjoint shards' digests sum (mod 2**256) to the collection's.
    return sum(_hash(nodeid) for nodeid in nodeids) % 2**256


_PLAN = pytest.StashKey[ShardPlan]()


def _plan(config: pytest.Config) -> ShardPlan:
    if _PLAN not in config.stash:
        data = json.loads(_WEIGHTS.read_text(encoding="utf-8"))
        _, count = config.getoption("--ci-shard")
        config.stash[_PLAN] = ShardPlan(
            data["files_ms"], data["split_tests_ms"], data["default_ms"], count
        )
    return config.stash[_PLAN]


def _relative(path: Path, config: pytest.Config) -> str:
    return (path.relative_to(config.rootpath) if path.is_relative_to(config.rootpath) else path).as_posix()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--ci-shard", type=shard_spec, help="CI shard as INDEX/COUNT, e.g. 1/4")


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    spec = config.getoption("--ci-shard")
    if (
        spec is None
        or collection_path.suffix != ".py"
        or collection_path.name in ("conftest.py", "__init__.py")
    ):
        return None
    path = _relative(collection_path, config)
    config.stash.setdefault(_FILES, set()).add(path)
    return True if _plan(config).file_shard(path) not in (None, spec[0]) else None


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    spec = config.getoption("--ci-shard")
    if spec is None:
        return
    shard, count = spec
    plan = _plan(config)
    assignments = plan.assign((_relative(item.path, config), item.nodeid) for item in items)
    split = [item.nodeid for item in items if plan.file_shard(_relative(item.path, config)) is None]
    selected, deselected = [], []
    for item in items:
        (selected if assignments[item.nodeid] == shard else deselected).append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = sorted(selected, key=lambda item: item.nodeid)
    # Exact-once proof from CI logs: every shard shows the same file set and split set, so
    # each whole file has exactly one owner and split tests divide one shared collection;
    # selected digests then sum (mod 2**256) to the digest of an unsharded collection.
    files = config.stash.get(_FILES, set())
    report = (
        f"ci-shard {shard}/{count}: selected {len(selected)};"
        f" selected digest {nodeid_digest(item.nodeid for item in selected):064x};"
        f" file set {len(files)} digest {nodeid_digest(files):064x};"
        f" split set {len(split)} digest {nodeid_digest(split):064x}"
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
