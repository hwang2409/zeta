"""scripts/pr_coverage.py: a main push skips the py3.14 shards only on proven PR coverage."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location("pr_coverage", Path(__file__).parents[1] / "scripts/pr_coverage.py")
pr_coverage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pr_coverage)

M, BASE, HEAD, TESTED, TREE, RUN = "m" * 40, "b" * 40, "h" * 40, "t" * 40, "e" * 40, 47
RUNS = f"actions/workflows/ci.yml/runs?event=pull_request&head_sha={HEAD}&per_page=100"
JOBS = f"actions/runs/{RUN}/jobs?filter=latest&per_page=100"
ARTIFACTS = f"actions/runs/{RUN}/artifacts?per_page=100"


def commit(tree: str, *parents: str, message: str = "Merge pull request #2033 from o/b\n\nx") -> dict:
    return {"tree": {"sha": tree}, "parents": [{"sha": p} for p in parents], "message": message}


def api() -> dict:
    return {
        f"git/commits/{M}": commit(TREE, BASE, HEAD),
        RUNS: {"workflow_runs": [{"id": RUN, "head_sha": HEAD, "event": "pull_request"}]},
        JOBS: {
            "jobs": [{"name": name, "conclusion": "success"} for name in sorted(pr_coverage.SHARDS)]
            + [{"name": "ruff", "conclusion": "success"}]
        },
        ARTIFACTS: {"artifacts": [{"name": f"tested-merge-{TESTED}"}, {"name": "storage-format-x"}]},
        f"git/commits/{TESTED}": commit(TREE, BASE, HEAD, message=f"Merge {HEAD} into {BASE}"),
    }


def decide(responses: dict) -> dict:
    def get(path: str) -> dict:
        if path not in responses:
            raise OSError(f"HTTP 502 for {path}")
        return copy.deepcopy(responses[path])

    return pr_coverage.decide(M, get)


def test_matching_tree_and_parents_of_a_green_pr_run_is_covered() -> None:
    result = decide(api())
    assert result["covered"] is True, result
    assert (result["pr"], result["run_id"], result["tested"]) == (2033, RUN, TESTED)
    text = pr_coverage.summary(result)
    for value in ("2033", str(RUN), TESTED, M, TREE, BASE, HEAD):
        assert value in text, text


def _tree_mismatch(r: dict) -> None:
    r[f"git/commits/{TESTED}"]["tree"]["sha"] = "x" * 40


def _parent_mismatch(r: dict) -> None:
    r[f"git/commits/{TESTED}"]["parents"][0]["sha"] = "x" * 40


def _no_run(r: dict) -> None:
    r[RUNS]["workflow_runs"] = []


def _two_runs(r: dict) -> None:
    r[RUNS]["workflow_runs"].append({"id": RUN + 1, "head_sha": HEAD, "event": "pull_request"})


def _failed_shard(r: dict) -> None:
    r[JOBS]["jobs"][3]["conclusion"] = "failure"


def _missing_shard(r: dict) -> None:
    del r[JOBS]["jobs"][0]


def _no_record(r: dict) -> None:
    r[ARTIFACTS]["artifacts"] = [{"name": "storage-format-x"}]


def _api_error(r: dict) -> None:
    del r[JOBS]


def _not_a_pr_merge(r: dict) -> None:
    r[f"git/commits/{M}"]["message"] = "fix: direct push"


def _one_parent(r: dict) -> None:
    r[f"git/commits/{M}"]["parents"].pop()


@pytest.mark.parametrize(
    "break_it",
    [
        _tree_mismatch,
        _parent_mismatch,
        _no_run,
        _two_runs,
        _failed_shard,
        _missing_shard,
        _no_record,
        _api_error,
        _not_a_pr_merge,
        _one_parent,
    ],
)
def test_anything_unproven_runs_the_shards(break_it) -> None:
    responses = api()
    break_it(responses)
    result = decide(responses)
    assert result["covered"] is False, result
    assert "run" in pr_coverage.summary(result).splitlines()[0]


def test_shards_match_the_ci_py314_shard_job_names() -> None:
    # A rename or shard-count change that misses SHARDS would silently stop every skip.
    job = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/ci.yml").read_text())["jobs"]["ubuntu-py314-shards"]
    matrix = job["strategy"]["matrix"]
    names = {
        job["name"].replace("${{ matrix.python-version }}", version).replace("${{ matrix.shard }}", str(shard))
        for version in matrix["python-version"]
        for shard in matrix["shard"]
    }
    assert names == pr_coverage.SHARDS
