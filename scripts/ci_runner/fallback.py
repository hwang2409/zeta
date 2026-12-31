"""Fallback from the self-hosted macOS runner to GitHub-hosted runners (ZETA-583, ZETA-639).

GitHub keeps a job for an offline or busy self-hosted runner queued for up to 24 hours; it has no
fallback of its own. ci-macos-fallback.yml runs this every few minutes. It finds runs of the two
macOS workflows whose job for the self-hosted runner has waited longer than WAIT_SECONDS, cancels
each such run, and reruns its failed jobs unless a newer commit of its branch or a PR close
superseded it (such a run is only cancelled: on main its rerun would replace the newer pending run
in the workflow's per-ref concurrency group). Because the single self-hosted runner runs both shards
sequentially, a queued sibling never cancels a run while another self-hosted shard of the same run
is in_progress, and once a self-hosted sibling completes, remaining wait is measured from
max(job.created_at, sibling.completed_at). If any job of the run already failed or timed out,
fallback cancels the run and reruns only the cancelled queued shard job (`actions/jobs/{id}/rerun`,
never `rerun-failed-jobs`), so the red shard keeps its result and the aggregate reruns red;
`stranded_runs` repairs cancelled red runs the same way. Otherwise it reruns failed jobs. The macOS
workflows send attempt 2 and later to macos-latest, so the rerun runs hosted. Jobs that already
passed keep their result. A manual
dispatch (the self-hosted proof run, which waits for the one runner on purpose) never falls back.
It also reruns a run it cancelled but could not rerun (a GitHub error or a timeout between the
two), from the last 24 hours, unless it was superseded the same way.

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
SHARD_RED = ("failure", "timed_out")
QUEUED_STATUSES = ("queued", "waiting", "pending")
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


def parse_time(stamp: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(stamp)


def has_red_job(jobs: list[dict]) -> bool:
    """Whether any job of the run already completed with a real failure or timeout."""
    return any(job.get("conclusion") in SHARD_RED for job in jobs)


def wait_since(job: dict, latest_sibling_done: datetime.datetime | None) -> datetime.datetime:
    """Effective queue start time for a queued self-hosted shard."""
    created = parse_time(job["created_at"])
    return max(created, latest_sibling_done) if latest_sibling_done else created


def waiting_jobs(run_id: int, now: datetime.datetime) -> list[dict]:
    """Jobs of the run's latest attempt that ask for the self-hosted runner and have waited too long.

    On a single sequential self-hosted runner, a queued sibling waits behind its own running shard:
    never cancel a run while a self-hosted shard of the same run is in_progress. Once a self-hosted
    sibling has completed, measure remaining wait from max(job.created_at, sibling.completed_at).
    """
    jobs = api(f"actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]
    self_hosted = [job for job in jobs if LABEL in (job.get("labels") or [])]
    if any(job.get("status") == "in_progress" for job in self_hosted):
        return []
    latest_sibling_done = max(
        (
            parse_time(job["completed_at"])
            for job in self_hosted
            if job.get("status") == "completed" and job.get("completed_at")
        ),
        default=None,
    )
    return [
        job
        for job in self_hosted
        if job.get("status") in QUEUED_STATUSES
        and (now - wait_since(job, latest_sibling_done)).total_seconds() > WAIT_SECONDS
    ]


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


def superseded(run: dict) -> bool:
    """Whether a newer run of run's workflow and branch tests another commit (a newer push: on main its rerun
    would replace that run while it is pending in the per-ref concurrency group), or run's PR is closed. A newer
    run of the same commit (an unrelated label event, a PR close) does not count."""
    branch = urllib.parse.quote(run.get("head_branch") or "")
    listed = api(f"actions/workflows/{run['workflow_id']}/runs?branch={branch}&per_page=30")["workflow_runs"]
    if any(other["created_at"] > run["created_at"] and other.get("head_sha") != run.get("head_sha")
           for other in listed):
        return True
    for pr in run.get("pull_requests") or []:
        if api(f"pulls/{pr['number']}").get("state") != "open":
            return True
    return False


def stranded_runs(now: datetime.datetime) -> list[tuple[dict, list[dict]]]:
    """Cancelled attempt-1 runs of the last REPAIR_SECONDS with a job this cancelled that no newer commit or PR
    close superseded; the newest such run per branch, paired with its latest-attempt jobs."""
    since = (now - datetime.timedelta(seconds=REPAIR_SECONDS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs: list[tuple[dict, list[dict]]] = []
    for workflow in WORKFLOWS:
        seen: set = set()
        # every status, newest first
        for run in listed_runs(workflow, f"created={urllib.parse.quote('>=' + since)}"):
            if (run.get("head_branch") in seen
                    or (run.get("status"), run.get("conclusion"), run.get("run_attempt")) != ("completed", "cancelled", 1)
                    or run.get("event") == "workflow_dispatch"):
                continue
            jobs = api(f"actions/runs/{run['id']}/jobs?filter=latest&per_page=100")["jobs"]
            if any(fell_back(job) for job in jobs):
                seen.add(run.get("head_branch"))
                if not superseded(run):
                    runs.append((run, jobs))
    return runs


def rerun_job(run_id: int, job: dict) -> None:
    api(f"actions/jobs/{job['id']}/rerun", "POST")
    print(f"run {run_id}: reran job {job['id']} ({job['name']}) to preserve red sibling")


def rerun(run_id: int, jobs: list[dict] | None = None, *, rerun_candidates: list[dict] | None = None) -> None:
    if jobs is not None and has_red_job(jobs):
        candidates = rerun_candidates if rerun_candidates is not None else [job for job in jobs if fell_back(job)]
        if len(candidates) != 1:
            msg = (f"expected 1 job to rerun on red run, found {len(candidates)}; rerunning first only"
                   if candidates else "red run has no cancelled self-hosted job to rerun; skipped")
            print(f"::warning title=macOS fallback::run {run_id}: {msg}")
        if candidates:
            rerun_job(run_id, candidates[0])
        return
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
    if superseded(run):
        print(f"run {run_id}: a newer commit of its branch or a PR close superseded it; cancelled only")
    else:
        run_jobs = api(f"actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]
        rerun(run_id, run_jobs, rerun_candidates=jobs)


def main() -> int:
    now = datetime.datetime.now(datetime.UTC)
    failed = 0
    # first the runs a past tick cancelled but did not rerun; a run this tick reruns is no longer attempt 1
    try:
        stranded = stranded_runs(now)
    except subprocess.CalledProcessError as error:
        failed, stranded = 1, []
        print(f"::error title=macOS fallback::listing cancelled runs: {error.stderr.strip()}")
    for run, jobs in stranded:
        print(f"::warning title=macOS fallback::run {run['id']} was cancelled for the self-hosted runner "
              "and not rerun; rerun it")
        try:
            rerun(run["id"], jobs)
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
