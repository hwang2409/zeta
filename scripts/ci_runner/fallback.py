"""Fallback from the self-hosted macOS runner to GitHub-hosted runners (ZETA-583).

GitHub keeps a job for an offline or busy self-hosted runner queued for up to 24 hours; it has no
fallback of its own. ci-macos-fallback.yml runs this every few minutes. It finds runs of the two
macOS workflows whose job for the self-hosted runner has waited longer than WAIT_SECONDS, cancels
each such run, and reruns its failed jobs while the run is the newest of its workflow for its
branch (an older run is only cancelled: its rerun would replace the newer pending run in the
workflow's per-ref concurrency group). The macOS workflows send attempt 2 and later to
macos-latest, so the rerun runs hosted. Jobs that already passed keep their result. A manual
dispatch (the self-hosted proof run, which waits for the one runner on purpose) never falls back.
It also reruns a run it cancelled but could not rerun (a GitHub error or a timeout between the
two), from the last 24 hours, while that run is still the newest of its workflow for its branch.

It needs GH_TOKEN (actions: write) and GH_REPO. It prints one line per action.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
import urllib.parse

LABEL = "zeta-mini"
WORKFLOWS = ("ci-macos-label.yml", "ci-macos-main.yml")
WAIT_SECONDS = 15 * 60
CANCEL_WAIT_SECONDS = 180
REPAIR_SECONDS = 24 * 60 * 60
POST_TRIES = 3
POST_BACKOFF_SECONDS = 10


def gh_api(path: str, method: str) -> dict:
    out = subprocess.run(
        ["gh", "api", "-X", method, f"repos/{os.environ['GH_REPO']}/{path}"],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out) if out.strip() else {}


def api(path: str, method: str = "GET") -> dict:
    """One gh api call; a POST is tried POST_TRIES times (a 5xx or a network error), with a growing pause."""
    for attempt in range(1, POST_TRIES if method == "POST" else 1):
        try:
            return gh_api(path, method)
        except subprocess.CalledProcessError:
            time.sleep(POST_BACKOFF_SECONDS * attempt)
    return gh_api(path, method)


def age(stamp: str, now: datetime.datetime) -> float:
    return (now - datetime.datetime.fromisoformat(stamp)).total_seconds()


def waiting_jobs(run_id: int, now: datetime.datetime) -> list[dict]:
    """Jobs of the run's latest attempt that ask for the self-hosted runner and have waited too long."""
    jobs = api(f"actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]
    return [job for job in jobs
            if LABEL in job.get("labels", []) and job.get("status") in ("queued", "waiting", "pending")
            and age(job["created_at"], now) > WAIT_SECONDS]


def fell_back(job: dict) -> bool:
    """A job this cancelled while it waited: cancelled with no runner and no step, and it asked for the runner.
    scripts/merge_gate.py `fallback` uses the same test to wait for the rerun."""
    return (job.get("conclusion") == "cancelled" and not job.get("runner_name") and not job.get("steps")
            and LABEL in (job.get("labels") or []))


def listed_runs(workflow: str, query: str) -> list[dict]:
    """Every run of the workflow that matches the query, newest first, over all pages."""
    runs: list[dict] = []
    page = 1
    while True:
        listed = api(f"actions/workflows/{workflow}/runs?{query}&per_page=100&page={page}")["workflow_runs"]
        runs += listed
        if len(listed) < 100:
            return runs
        page += 1


def newest_by_branch(runs: list[dict]) -> dict:
    """The newest run per head branch of runs listed newest first: a newer push or a PR close (a run of its own)
    replaced every other one."""
    newest: dict = {}
    for run in runs:
        newest.setdefault(run.get("head_branch"), run)
    return newest


def is_newest(run: dict) -> bool:
    """Whether run is the newest run of its workflow for its head branch (the check newest_by_branch makes)."""
    branch = urllib.parse.quote(run.get("head_branch") or "")
    listed = api(f"actions/workflows/{run['workflow_id']}/runs?branch={branch}&per_page=1")["workflow_runs"]
    return bool(listed) and listed[0]["id"] == run["id"]


def stranded_runs(now: datetime.datetime) -> list[dict]:
    """Cancelled attempt-1 runs of the last REPAIR_SECONDS with a job this cancelled, each the newest run of its
    workflow for its branch."""
    since = (now - datetime.timedelta(seconds=REPAIR_SECONDS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs = []
    for workflow in WORKFLOWS:
        # every status, newest first: a newer run of the branch is listed before the run it replaced
        listed = listed_runs(workflow, f"created={urllib.parse.quote('>=' + since)}")
        for run in newest_by_branch(listed).values():
            if ((run.get("status"), run.get("conclusion"), run.get("run_attempt")) != ("completed", "cancelled", 1)
                    or run.get("event") == "workflow_dispatch"):
                continue
            jobs = api(f"actions/runs/{run['id']}/jobs?filter=latest&per_page=100")["jobs"]
            if any(fell_back(job) for job in jobs):
                runs.append(run)
    return runs


def rerun(run_id: int) -> None:
    api(f"actions/runs/{run_id}/rerun-failed-jobs", "POST")
    print(f"run {run_id}: reran its failed jobs")


def active_runs() -> list[dict]:
    runs = []
    for workflow in WORKFLOWS:
        for status in ("queued", "in_progress"):
            runs += api(f"actions/workflows/{workflow}/runs?status={status}&per_page=100")["workflow_runs"]
    return runs


def fall_back(run: dict, jobs: list[dict]) -> None:
    run_id = run["id"]
    names = ", ".join(job["name"] for job in jobs)
    print(f"::warning title=macOS fallback::run {run_id} attempt {run['run_attempt']}: {names} waited over "
          f"{WAIT_SECONDS // 60} min for the self-hosted runner; cancel, then rerun on macos-latest")
    api(f"actions/runs/{run_id}/cancel", "POST")
    deadline = time.monotonic() + CANCEL_WAIT_SECONDS
    while api(f"actions/runs/{run_id}")["status"] != "completed":
        if time.monotonic() > deadline:
            api(f"actions/runs/{run_id}/force-cancel", "POST")
            deadline = time.monotonic() + CANCEL_WAIT_SECONDS
        time.sleep(5)
    if is_newest(run):
        rerun(run_id)
    else:
        print(f"run {run_id}: a newer run of its branch exists; cancelled only")


def main() -> int:
    now = datetime.datetime.now(datetime.UTC)
    failed = 0
    # first the runs a past tick cancelled but did not rerun; a run this tick reruns is no longer attempt 1
    try:
        stranded = stranded_runs(now)
    except subprocess.CalledProcessError as error:
        failed, stranded = 1, []
        print(f"::error title=macOS fallback::listing cancelled runs: {error.stderr.strip()}")
    for run in stranded:
        print(f"::warning title=macOS fallback::run {run['id']} was cancelled for the self-hosted runner "
              "and not rerun; rerun it")
        try:
            rerun(run["id"])
        except subprocess.CalledProcessError as error:
            failed += 1
            print(f"::error title=macOS fallback::run {run['id']}: {error.stderr.strip()}")
    for run in active_runs():
        # A rerun never asks for the self-hosted runner; only attempt 1 can wait for it.
        if run.get("run_attempt") != 1 or run.get("event") == "workflow_dispatch":
            continue
        try:
            jobs = waiting_jobs(run["id"], now)
            if jobs:
                fall_back(run, jobs)
        except subprocess.CalledProcessError as error:
            failed += 1
            print(f"::error title=macOS fallback::run {run['id']}: {error.stderr.strip()}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
