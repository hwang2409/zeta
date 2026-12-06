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
    for count in (2, 4):
        combined = Counter()
        for shard in range(1, count + 1):
            selected = collected(f"--ci-shard={shard}/{count}")
            assert len(selected) == 16 // count
            combined.update(selected)
        assert combined == Counter(full)


def test_shard_reports_prove_exact_once_coverage(pytester):
    pytester.makepyfile(
        "import pytest\n\n"
        "@pytest.mark.parametrize('case', range(9))\n"
        "def test_case(case):\n"
        "    pass\n"
    )
    reports = []
    for shard in (1, 2):
        result = pytester.runpytest_inprocess("-q", f"--ci-shard={shard}/2", plugins=[pytest_shard])
        assert result.ret == 0
        reports += [line for line in result.outlines if line.startswith("ci-shard ")]
    full = [f"test_shard_reports_prove_exact_once_coverage.py::test_case[{case}]" for case in range(9)]
    total = pytest_shard.nodeid_digest(full)
    lines = [line.split(": ", 1)[1].split("; ") for line in reports]
    assert [collected for *_, collected in lines] == [f"collected digest {total:064x}"] * 2
    counts = [int(selected.split()[1]) for selected, *_ in lines]
    assert sum(counts) == 9 and all("of 9" in selected for selected, *_ in lines)
    digests = [int(digest.split()[-1], 16) for _, digest, _ in lines]
    assert sum(digests) % 2**256 == total


def test_measured_weights_balance_and_unknown_tests_are_deterministic():
    weights = {"slow": 12, "medium": 8, "stale": 999}
    nodeids = ["slow", "medium", *(f"new[{i}]" for i in range(28))]
    result = pytest_shard.assign_shards(nodeids, weights, default_weight=1, count=4)
    assert result == pytest_shard.assign_shards(reversed(nodeids), weights, default_weight=1, count=4)
    assert result == pytest_shard.assign_shards(
        nodeids, {"slow": 12, "medium": 8}, default_weight=1, count=4
    )
    assert set(result) == set(nodeids)
    loads = Counter()
    for nodeid, shard in result.items():
        loads[shard] += weights.get(nodeid, 1)
    assert loads == {1: 12, 2: 12, 3: 12, 4: 12}


def test_invalid_shard_index_is_a_usage_error(pytester):
    for option in (
        "--ci-shard", "--ci-shard=", "--ci-shard=1", "--ci-shard=0/2", "--ci-shard=3/2", "--ci-shard=two/2"
    ):
        result = pytester.runpytest_inprocess(option, plugins=[pytest_shard])
        assert result.ret == pytest.ExitCode.USAGE_ERROR
        result.stderr.fnmatch_lines(["*error: argument --ci-shard:*"])
