"""Decide whether a push to main may skip the Ubuntu py3.14 pytest shards (ZETA-159).

The skip is allowed only when the main merge commit M has the same tree and the
same parents as the pull-request merge commit that one CI run tested, and every
py3.14 shard of that run's latest attempt passed. Python 3.12 runs only on main
(ci-py312.yml) and never depends on this decision. The PR run records the merge
commit it tested as an artifact named ``tested-merge-<sha>``. Anything that does
not match, cannot be proven, or raises means "run the shards".
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from collections.abc import Callable

SHARDS = frozenset(f"pytest (ubuntu-latest, py3.14, shard {shard}/8)" for shard in range(1, 9))
RECORD = "tested-merge-"
PR_MERGE = re.compile(r"Merge pull request #(\d+) from ")


def decide(sha: str, get: Callable[[str], dict]) -> dict:
    """Return ``{"covered": bool, "reason": str, ...}``; ``get`` reads one GitHub API path."""
    found: dict = {"covered": False, "sha": sha}
    try:
        return _decide(sha, get, found)
    except Exception as exc:  # noqa: BLE001 - fail closed: any API or shape error runs the shards
        return {**found, "covered": False, "reason": f"error: {type(exc).__name__}: {exc}"}


def _decide(sha: str, get: Callable[[str], dict], found: dict) -> dict:
    def run(reason: str) -> dict:
        return {**found, "covered": False, "reason": reason}

    merge = get(f"git/commits/{sha}")
    found["tree"] = merge["tree"]["sha"]
    found["parents"] = [parent["sha"] for parent in merge["parents"]]
    if not (pr := PR_MERGE.match(merge["message"])):
        return run("not a pull-request merge commit")
    found["pr"] = int(pr.group(1))
    if len(found["parents"]) != 2:
        return run("merge commit does not have exactly two parents")
    head = found["parents"][1]

    runs = get(f"actions/workflows/ci.yml/runs?event=pull_request&head_sha={head}&per_page=100")["workflow_runs"]
    runs = [r for r in runs if r["head_sha"] == head and r["event"] == "pull_request"]
    if len(runs) != 1:
        return run(f"expected one CI pull_request run on {head}, found {len(runs)}")
    found["run_id"] = runs[0]["id"]

    jobs = get(f"actions/runs/{found['run_id']}/jobs?filter=latest&per_page=100")["jobs"]
    shard_jobs = [job for job in jobs if job["name"] in SHARDS]
    if {job["name"] for job in shard_jobs} != SHARDS or any(job["conclusion"] != "success" for job in shard_jobs):
        return run("not every py3.14 shard of the PR run passed")

    artifacts = get(f"actions/runs/{found['run_id']}/artifacts?per_page=100")["artifacts"]
    tested = {a["name"].removeprefix(RECORD) for a in artifacts if a["name"].startswith(RECORD)}
    if len(tested) != 1:
        return run(f"expected one {RECORD}<sha> record on the PR run, found {len(tested)}")
    found["tested"] = tested.pop()

    record = get(f"git/commits/{found['tested']}")
    if record["tree"]["sha"] != found["tree"]:
        return run("tree differs from the tested merge commit")
    if [parent["sha"] for parent in record["parents"]] != found["parents"]:
        return run("parents differ from the tested merge commit")
    return {**found, "covered": True, "reason": "same tree and parents as the green PR run"}


def summary(result: dict) -> str:
    verdict = "skipped: covered by the PR run" if result["covered"] else "run"
    lines = [f"### Ubuntu py3.14 pytest shards on main: {verdict}", "", f"- reason: {result['reason']}"]
    labels = (
        ("pr", "PR"),
        ("run_id", "PR CI run id"),
        ("tested", "tested merge sha"),
        ("sha", "main sha"),
        ("tree", "main tree"),
        ("parents", "main parents"),
    )
    lines += [f"- {label}: {result[key]}" for key, label in labels if key in result]
    return "\n".join(lines) + "\n"


def main() -> int:
    repo, token = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]

    def get(path: str) -> dict:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/{path}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    result = decide(os.environ["GITHUB_SHA"], get)
    text = summary(result)
    print(text)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        out.write(text)
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"covered={'true' if result['covered'] else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
