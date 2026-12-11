import json
from collections import Counter

import pytest

from tests.support import pytest_shard

_CASES = 8


def test_shards_partition_the_full_collection_and_import_only_their_files(pytester, monkeypatch):
    known = [f"tests/test_known_{i}.py" for i in range(6)]
    split = "tests/test_split.py"
    unknown = ["tests/test_new.py", "src/test_new.py", "src/pkg/test_deep.py"]
    for path in (*known, split, *unknown):
        (pytester.path / path).parent.mkdir(parents=True, exist_ok=True)
        (pytester.path / path).write_text(
            "import pathlib\n"
            "import pytest\n\n"
            f"with open(pathlib.Path(__file__).parents[{path.count('/')}] / 'imports.log', 'a') as log:\n"
            f"    log.write({path!r} + '\\n')\n\n"
            f"@pytest.mark.parametrize('case', range({_CASES}))\n"
            "def test_case(case):\n"
            "    pass\n"
        )
    data = {
        "default_ms": 1,
        "files_ms": {path: 10 * (i + 1) for i, path in enumerate(known)} | {"gone.py": 5},
        # A partial split list: unlisted and renamed ids still need a shard.
        "split_tests_ms": {f"{split}::test_case[{i}]": 20 for i in range(3)},
    }
    weights = pytester.path / "weights.json"
    weights.write_text(json.dumps(data))
    # test-contract: seam the checked-in weights file is the plugin's only input; pin a small one
    monkeypatch.setattr(pytest_shard, "_WEIGHTS", weights)
    log = pytester.path / "imports.log"

    def collected(*args):
        log.write_text("")
        result = pytester.runpytest_inprocess(
            "--collect-only", "-q", "--import-mode=importlib", *args, "tests", "src",
            plugins=[pytest_shard],
        )
        assert result.ret == 0
        nodeids = [line for line in result.outlines if "::test_case[" in line]
        reports = [line for line in result.outlines if line.startswith("ci-shard ")]
        return nodeids, log.read_text().split(), reports

    full, imported, _ = collected()
    assert len(full) == _CASES * 10
    assert sorted(imported) == sorted((*known, split, *unknown))
    for count in (2, 4, 8):
        plan = pytest_shard.ShardPlan(data["files_ms"], data["split_tests_ms"], 1, count)
        combined, split_counts, reports = Counter(), Counter(), []
        for shard in range(1, count + 1):
            selected, imported, report = collected(f"--ci-shard={shard}/{count}")
            assert sorted(imported) == sorted(
                path for path in (*known, split, *unknown) if plan.file_shard(path) in (shard, None)
            )
            split_counts[shard] = sum(nodeid.startswith(split) for nodeid in selected)
            combined.update(selected)
            reports += report
        assert combined == Counter(full)
        assert sum(split_counts.values()) == _CASES and len(+split_counts) > 1
        # The logged proof: one shared file set and split set, and selected digests that
        # sum to the digest of the unsharded collection.
        fields = [report.split(": ", 1)[1].split("; ") for report in reports]
        assert len(fields) == count
        assert len({tuple(shared) for _, _, *shared in fields}) == 1
        assert sum(int(selected.split()[1]) for selected, *_ in fields) == len(full)
        digests = [int(digest.split()[-1], 16) for _, digest, *_ in fields]
        assert sum(digests) % 2**256 == pytest_shard.nodeid_digest(full)


def test_measured_weights_balance_and_unknown_tests_are_deterministic():
    files_ms = {"a.py": 12, "b.py": 8, "c.py": 4}
    split_tests_ms = {"big.py::slow": 12, "big.py::stale": 999}
    plan = pytest_shard.ShardPlan(files_ms, split_tests_ms, default_ms=1, count=4)
    nodes = [
        *((path, f"{path}::t") for path in files_ms),
        ("big.py", "big.py::slow"),
        *(("big.py", f"big.py::new[{i}]") for i in range(12)),
        *((f"new_{i}.py", f"new_{i}.py::t") for i in range(40)),
    ]
    result = plan.assign(nodes)
    assert result == pytest_shard.ShardPlan(
        files_ms, split_tests_ms, default_ms=1, count=4
    ).assign(reversed(nodes))
    assert set(result) == {nodeid for _, nodeid in nodes}
    for path, nodeid in nodes:
        assert plan.file_shard(path) in (None, result[nodeid])
    assert plan.file_shard("big.py") is None
    assert len({plan.file_shard(f"new_{i}.py") for i in range(40)}) == 4
    loads = Counter()
    for path, nodeid in nodes:
        if path in files_ms:
            loads[result[nodeid]] += files_ms[path]
        elif path == "big.py":
            loads[result[nodeid]] += split_tests_ms.get(nodeid, 1)
    assert loads == {1: 12, 2: 12, 3: 12, 4: 12}


def test_platform_subset_divides_selected_tests_by_their_file_mean_weight():
    # "slow.py" keeps 2 of its 4 tests (40 ms each); whole-file packing would put both on
    # one shard with every kept "fast.py" test.
    files_ms = {"slow.py": 160, "fast.py": 40}
    plan = pytest_shard.ShardPlan(files_ms, {}, default_ms=1, count=2, split_all=True)
    nodes = [("slow.py", "slow.py::t0"), ("slow.py", "slow.py::t1")] + [
        ("fast.py", f"fast.py::t{i}") for i in range(4)
    ]
    result = plan.assign(nodes, {"slow.py": 4, "fast.py": 4})
    assert {plan.file_shard(path) for path in (*files_ms, "new.py")} == {None}
    loads = Counter()
    for path, nodeid in nodes:
        loads[result[nodeid]] += files_ms[path] // 4
    assert loads == {1: 60, 2: 60}


def test_invalid_shard_index_is_a_usage_error(pytester):
    for option in (
        "--ci-shard", "--ci-shard=", "--ci-shard=1", "--ci-shard=0/2", "--ci-shard=3/2", "--ci-shard=two/2"
    ):
        result = pytester.runpytest_inprocess(option, plugins=[pytest_shard])
        assert result.ret == pytest.ExitCode.USAGE_ERROR
        result.stderr.fnmatch_lines(["*error: argument --ci-shard:*"])
