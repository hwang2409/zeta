"""Partition pytest by file before collection, using checked-in runner timings.

Whole files go to one shard, so a shard imports and collects only its own files.
Files too heavy for one shard ("split files") are collected by every shard and
divided per test after collection. A file absent from the weights goes to a
shard chosen by its path hash, so new files are never dropped.
"""

import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import pytest

_SHARDS = range(1, 5)
_WEIGHTS = Path(__file__).with_name("pytest_shard_weights.json")


def _priority(key: str, weight: int) -> tuple[int, bytes, str]:
    # Stable tie-breaks scatter equal-cost keys instead of grouping them by name.
    return (-weight, sha256(key.encode()).digest(), key)


def _pack(weights: dict[str, int], loads: dict[int, int]) -> dict[str, int]:
    assignments = {}
    for key in sorted(weights, key=lambda key: _priority(key, weights[key])):
        shard = min(loads, key=loads.__getitem__)
        assignments[key] = shard
        loads[shard] += weights[key]
    return assignments


class ShardPlan:
    """Shard of every test file and node, as a pure function of the weights."""

    def __init__(self, files_ms: dict[str, int], split_tests_ms: dict[str, int], default_ms: int):
        self._loads = dict.fromkeys(_SHARDS, 0)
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
        return sha256(path.encode()).digest()[0] % len(_SHARDS) + _SHARDS.start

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


_PLAN = pytest.StashKey[ShardPlan]()


def _plan(config: pytest.Config) -> ShardPlan:
    if _PLAN not in config.stash:
        data = json.loads(_WEIGHTS.read_text(encoding="utf-8"))
        config.stash[_PLAN] = ShardPlan(data["files_ms"], data["split_tests_ms"], data["default_ms"])
    return config.stash[_PLAN]


def _relative(path: Path, config: pytest.Config) -> str:
    return (path.relative_to(config.rootpath) if path.is_relative_to(config.rootpath) else path).as_posix()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--ci-shard", type=int, choices=_SHARDS, help="CI shard index (1–4)")


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    shard = config.getoption("--ci-shard")
    if (
        shard is None
        or collection_path.suffix != ".py"
        or collection_path.name in ("conftest.py", "__init__.py")
    ):
        return None
    owner = _plan(config).file_shard(_relative(collection_path, config))
    return True if owner not in (None, shard) else None


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    shard = config.getoption("--ci-shard")
    if shard is None:
        return
    assignments = _plan(config).assign(
        (_relative(item.path, config), item.nodeid) for item in items
    )
    selected, deselected = [], []
    for item in items:
        (selected if assignments[item.nodeid] == shard else deselected).append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = sorted(selected, key=lambda item: item.nodeid)
