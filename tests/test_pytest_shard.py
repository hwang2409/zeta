from collections import Counter

import pytest

from tests.support import pytest_shard


def test_shards_partition_the_full_pytest_collection(pytester):
    for folder in ("tests", "src"):
        (pytester.path / folder).mkdir()
        (pytester.path / folder / "test_case.py").write_text(
            "import pytest\n\n"
            "@pytest.mark.parametrize('case', range(8))\n"
            "def test_case(case):\n"
            "    pass\n"
        )

    def collected(*args):
        result = pytester.runpytest_inprocess(
            "--collect-only",
            "-q",
            "--import-mode=importlib",
            *args,
            "tests",
            "src",
            plugins=[pytest_shard],
        )
        assert result.ret == 0
        return [line for line in result.outlines if "::test_case[" in line]

    full = collected()
    assert len(full) == 16
    combined = Counter()
    for shard in range(1, 5):
        selected = collected(f"--ci-shard={shard}")
        assert selected == [nodeid for nodeid in full if nodeid in selected]
        assert len(selected) == 4
        combined.update(selected)
    assert combined == Counter(full)


def test_measured_weights_balance_and_unknown_tests_are_deterministic():
    weights = {"slow": 12, "medium": 8, "stale": 999}
    nodeids = ["slow", "medium", *(f"new[{i}]" for i in range(28))]
    result = pytest_shard.assign_shards(nodeids, weights, default_weight=1)
    assert result == pytest_shard.assign_shards(reversed(nodeids), weights, default_weight=1)
    assert result == pytest_shard.assign_shards(
        nodeids, {"slow": 12, "medium": 8}, default_weight=1
    )
    assert set(result) == set(nodeids)
    loads = Counter()
    for nodeid, shard in result.items():
        loads[shard] += weights.get(nodeid, 1)
    assert loads == {1: 12, 2: 12, 3: 12, 4: 12}


def test_invalid_shard_index_is_a_usage_error(pytester):
    for option in ("--ci-shard", "--ci-shard=", "--ci-shard=0", "--ci-shard=5", "--ci-shard=two"):
        result = pytester.runpytest_inprocess(option, plugins=[pytest_shard])
        assert result.ret == pytest.ExitCode.USAGE_ERROR
        result.stderr.fnmatch_lines(["*error: argument --ci-shard:*"])
