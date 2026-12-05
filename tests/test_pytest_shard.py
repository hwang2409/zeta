from collections import Counter

import pytest

from tests.support import pytest_shard


def test_shards_partition_the_full_pytest_collection(pytester):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.parametrize('case', range(8))
        def test_case(case):
            pass
    """
    )

    def collected(*args):
        result = pytester.runpytest_inprocess(
            "--collect-only", "-q", *args, plugins=[pytest_shard]
        )
        assert result.ret == 0
        return Counter(line for line in result.outlines if "::test_case[" in line)

    full = collected()
    assert len(full) == 8
    combined = Counter()
    for shard in range(1, 5):
        selected = collected(f"--ci-shard={shard}")
        assert sum(selected.values()) == 2
        combined.update(selected)
    assert combined == full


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
