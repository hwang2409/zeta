"""Fallback from the self-hosted macOS runner to GitHub-hosted runners (ZETA-583).

GitHub keeps a job for an offline or busy self-hosted runner queued for up to 24 hours; it has no
fallback of its own. ci-macos-fallback.yml runs this every few minutes. It finds runs of the two
macOS workflows whose job for the self-hosted runner has waited longer than WAIT_SECONDS, cancels
each such run, and reruns its failed jobs. The macOS workflows send attempt 2 and later to
macos-latest, so the rerun runs hosted. Jobs that already passed keep their result.

It needs GH_TOKEN (actions: write) and GH_REPO. It prints one line per action.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time

LABEL = "zeta-mini"
WORKFLOWS = ("ci-macos-label.yml", "ci-macos-main.yml")
WAIT_SECONDS = 15 * 60
CANCEL_WAIT_SECONDS = 180


def api(path: str, method: str = "GET") -> dict:
    out = subprocess.run(
        ["gh", "api", "-X", method, f"repos/{os.environ['GH_REPO']}/{path}"],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out) if out.strip() else {}


def age(stamp: str, now: datetime.datetime) -> float:
    return (now - datetime.datetime.fromisoformat(stamp)).total_seconds()


def waiting_jobs(run_id: int, now: datetime.datetime) -> list[dict]:
    """Jobs of the run's latest attempt that ask for the self-hosted runner and have waited too long."""
    jobs = api(f"actions/runs/{run_id}/jobs?filter=latest&per_page=100")["jobs"]
    return [job for job in jobs
            if LABEL in job.get("labels", []) and job.get("status") in ("queued", "waiting", "pending")
            and age(job["created_at"], now) > WAIT_SECONDS]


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
    api(f"actions/runs/{run_id}/rerun-failed-jobs", "POST")
    print(f"run {run_id}: reran its failed jobs")


def main() -> int:
    now = datetime.datetime.now(datetime.UTC)
    failed = 0
    for run in active_runs():
        # A rerun never asks for the self-hosted runner; only attempt 1 can wait for it.
        if run.get("run_attempt") != 1:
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
