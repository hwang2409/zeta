"""Regression tests for dual-shard self-hosted macOS fallback behavior (ZETA-639)."""

from __future__ import annotations

import datetime
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SELF_HOSTED_LABELS = ["self-hosted", "macOS", "ARM64", "zeta-mini"]
T0 = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.UTC)


def _load_fallback() -> ModuleType:
    path = REPO_ROOT / "scripts" / "ci_runner" / "fallback.py"
    spec = importlib.util.spec_from_file_location("ci_runner_fallback", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _iso(minutes: float = 0, seconds: float = 0) -> str:
    return (T0 + datetime.timedelta(minutes=minutes, seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _job(
    job_id: int,
    name: str,
    status: str,
    *,
    labels: list[str] = SELF_HOSTED_LABELS,
    created_min: float = 0,
    completed_min: float | None = None,
    conclusion: str | None = None,
    runner_name: str | None = None,
    steps: list[dict] | None = None,
) -> dict:
    job: dict = {"id": job_id, "name": name, "status": status, "labels": labels, "created_at": _iso(created_min)}
    if completed_min is not None:
        job["completed_at"] = _iso(completed_min)
    if conclusion is not None:
        job["conclusion"] = conclusion
    if runner_name is not None or steps is not None:
        job["runner_name"] = runner_name
        job["steps"] = steps or []
    return job


def _run(run_id: int, branch: str, sha: str, **overrides: object) -> dict:
    run: dict = {
        "id": run_id,
        "workflow_id": 10,
        "run_attempt": 1,
        "event": "pull_request",
        "head_branch": branch,
        "head_sha": sha,
        "created_at": _iso(),
        "pull_requests": [{"number": run_id}],
    }
    return run | overrides


def test_queued_sibling_does_not_cancel_running_self_hosted_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = _load_fallback()
    jobs = [
        _job(1, "pytest (macos-latest, shard 1/2)", "in_progress"),
        _job(2, "pytest (macos-latest, shard 2/2)", "queued"),
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    assert fallback.waiting_jobs(101, T0 + datetime.timedelta(minutes=20)) == []


def test_post_sibling_wait_starts_at_max_of_created_at_and_sibling_completed_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    jobs = [
        _job(1, "pytest (macos-latest, shard 1/2)", "completed", conclusion="success", completed_min=18),
        _job(2, "pytest (macos-latest, shard 2/2)", "queued"),
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    assert fallback.waiting_jobs(102, T0 + datetime.timedelta(minutes=20)) == []
    assert fallback.waiting_jobs(102, T0 + datetime.timedelta(minutes=33)) == []
    timed_out = fallback.waiting_jobs(102, T0 + datetime.timedelta(minutes=33, seconds=1))
    assert [job["id"] for job in timed_out] == [2]


def test_post_sibling_wait_uses_created_at_when_newer_than_sibling_completed_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    jobs = [
        _job(1, "pytest (macos-latest, shard 1/2)", "completed", conclusion="success", completed_min=5),
        _job(2, "pytest (macos-latest, shard 2/2)", "queued", created_min=10),
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    assert fallback.waiting_jobs(103, T0 + datetime.timedelta(minutes=24)) == []
    timed_out = fallback.waiting_jobs(103, T0 + datetime.timedelta(minutes=26))
    assert [job["id"] for job in timed_out] == [2]


def test_non_self_hosted_completed_job_does_not_reset_self_hosted_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    jobs = [
        _job(10, "macOS cover", "completed", labels=["ubuntu-latest"], conclusion="success", completed_min=14),
        _job(11, "pytest (macos-latest, shard 1/2)", "queued"),
        _job(12, "pytest (macos-latest, shard 2/2)", "queued"),
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    timed_out = fallback.waiting_jobs(104, T0 + datetime.timedelta(minutes=16))
    assert [job["id"] for job in timed_out] == [11, 12]


@pytest.mark.parametrize("conclusion", ["failure", "timed_out"])
def test_red_sibling_falls_back_via_single_job_rerun(monkeypatch: pytest.MonkeyPatch, conclusion: str) -> None:
    fallback = _load_fallback()
    run = _run(105, "feat-red", "aaa105")
    jobs = [
        _job(1, "pytest (macos-latest, shard 1/2)", "completed", conclusion=conclusion, completed_min=5),
        _job(2, "pytest (macos-latest, shard 2/2)", "queued"),
    ]
    posts: list[str] = []

    def fake_api(path: str, method: str = "GET") -> dict:
        if method == "POST":
            posts.append(path)
            return {}
        if "/jobs?filter=latest" in path:
            return {"jobs": jobs}
        if path == "actions/runs/105":
            return {"status": "completed"}
        if "branch=feat-red" in path:
            return {"workflow_runs": [{"created_at": _iso(), "head_sha": "aaa105"}]}
        if path == "pulls/105":
            return {"state": "open"}
        raise AssertionError(f"unexpected api call: {method} {path}")

    monkeypatch.setattr(fallback, "api", fake_api)
    monkeypatch.setattr(fallback.time, "sleep", lambda _s: None)

    assert fallback.waiting_jobs(105, T0 + datetime.timedelta(minutes=20)) == []
    timed_out = fallback.waiting_jobs(105, T0 + datetime.timedelta(minutes=30))
    assert [job["id"] for job in timed_out] == [2]

    fallback.fall_back(run, timed_out)
    assert posts == [
        "actions/runs/105/cancel",
        "actions/jobs/2/rerun",
    ]
    assert "actions/runs/105/rerun-failed-jobs" not in posts


def test_main_preserves_attempts_dispatch_and_superseded_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    now = T0 + datetime.timedelta(minutes=30)

    class _FixedDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
            return now

    runs_by_workflow = {
        "ci-macos-label.yml": [
            _run(201, "feat-running", "aaa111"),
            _run(202, "feat-attempt2", "bbb222", run_attempt=2),
            _run(203, "feat-fallback", "ccc333"),
            _run(204, "feat-superseded", "ddd444"),
            _run(206, "feat-red-sibling", "fff666"),
        ],
        "ci-macos-main.yml": [
            _run(205, "main", "eee555", workflow_id=20, event="workflow_dispatch", pull_requests=[]),
        ],
    }
    jobs_by_run = {
        201: [_job(1, "shard 1/2", "in_progress"), _job(2, "shard 2/2", "queued")],
        202: [_job(3, "shard 1/2", "queued")],
        203: [_job(4, "shard 1/2", "completed", conclusion="success", completed_min=10), _job(5, "shard 2/2", "queued")],
        204: [_job(6, "shard 1/2", "completed", conclusion="success", completed_min=10), _job(7, "shard 2/2", "queued")],
        205: [_job(8, "shard 1/2", "queued")],
        206: [_job(9, "shard 1/2", "completed", conclusion="failure", completed_min=10), _job(10, "shard 2/2", "queued")],
    }
    branch_runs = {
        "feat-fallback": [{"created_at": _iso(), "head_sha": "ccc333"}],
        "feat-superseded": [{"created_at": _iso(5), "head_sha": "ddd999"}, {"created_at": _iso(), "head_sha": "ddd444"}],
        "feat-red-sibling": [{"created_at": _iso(), "head_sha": "fff666"}],
    }
    posts: list[str] = []

    def fake_api(path: str, method: str = "GET") -> dict:
        if method == "POST":
            posts.append(path)
            return {}
        if "created=" in path or "status=queued" in path:
            return {"workflow_runs": []}
        if "status=in_progress" in path:
            return {"workflow_runs": runs_by_workflow[path.split("actions/workflows/")[1].split("/runs")[0]]}
        if "/jobs?filter=latest" in path:
            return {"jobs": jobs_by_run[int(path.split("actions/runs/")[1].split("/jobs")[0])]}
        if path.startswith("actions/runs/"):
            return {"status": "completed"}
        if "branch=" in path:
            return {"workflow_runs": branch_runs[path.split("branch=")[1].split("&")[0]]}
        if path.startswith("pulls/"):
            return {"state": "open"}
        raise AssertionError(f"unexpected api call: {method} {path}")

    monkeypatch.setattr(fallback.datetime, "datetime", _FixedDateTime)
    monkeypatch.setattr(fallback, "api", fake_api)
    monkeypatch.setattr(fallback.time, "sleep", lambda _s: None)

    assert fallback.main() == 0
    assert posts == [
        "actions/runs/203/cancel",
        "actions/runs/203/rerun-failed-jobs",
        "actions/runs/204/cancel",
        "actions/runs/206/cancel",
        "actions/jobs/10/rerun",
    ]


def test_stranded_runs_repairs_when_second_shard_fell_back_after_first_succeeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    run = _run(301, "main", "fff666", status="completed", conclusion="cancelled", event="push", pull_requests=[])
    jobs = [
        _job(1, "pytest (macos-latest, shard 1/2)", "completed", conclusion="success", runner_name="neenmachine-mini", steps=[{"name": "checkout"}]),
        _job(2, "pytest (macos-latest, shard 2/2)", "completed", conclusion="cancelled", runner_name=None, steps=[]),
    ]

    def fake_api(path: str, method: str = "GET") -> dict:
        if "ci-macos-main.yml/runs?created=" in path or "branch=main" in path:
            return {"workflow_runs": [run]}
        if "ci-macos-label.yml/runs?created=" in path:
            return {"workflow_runs": []}
        if path.startswith("actions/runs/301/jobs"):
            return {"jobs": jobs}
        raise AssertionError(f"unexpected api call: {method} {path}")

    monkeypatch.setattr(fallback, "api", fake_api)

    assert [r["id"] for r, _jobs in fallback.stranded_runs(T0 + datetime.timedelta(hours=1))] == [301]


@pytest.mark.parametrize("conclusion", ["failure", "timed_out"])
def test_stranded_runs_repairs_cancelled_run_with_red_shard_via_job_rerun(
    monkeypatch: pytest.MonkeyPatch,
    conclusion: str,
) -> None:
    fallback = _load_fallback()
    now = T0 + datetime.timedelta(hours=1)

    class _FixedDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
            return now

    run = _run(302, "main", "ggg777", status="completed", conclusion="cancelled", event="push", pull_requests=[])
    jobs = [
        _job(1, "pytest (macos-latest, shard 1/2)", "completed", conclusion=conclusion, runner_name="neenmachine-mini", steps=[{"name": "pytest"}]),
        _job(2, "pytest (macos-latest, shard 2/2)", "completed", conclusion="cancelled", runner_name=None, steps=[]),
    ]
    posts: list[str] = []
    job_fetches = 0

    def fake_api(path: str, method: str = "GET") -> dict:
        nonlocal job_fetches
        if method == "POST":
            posts.append(path)
            return {}
        if "ci-macos-main.yml/runs?created=" in path or "branch=main" in path:
            return {"workflow_runs": [run]}
        if "ci-macos-label.yml/runs?created=" in path or "status=queued" in path or "status=in_progress" in path:
            return {"workflow_runs": []}
        if path.startswith("actions/runs/302/jobs"):
            job_fetches += 1
            return {"jobs": jobs}
        raise AssertionError(f"unexpected api call: {method} {path}")

    monkeypatch.setattr(fallback.datetime, "datetime", _FixedDateTime)
    monkeypatch.setattr(fallback, "api", fake_api)

    assert fallback.main() == 0
    assert posts == ["actions/jobs/2/rerun"]
    assert "actions/runs/302/rerun-failed-jobs" not in posts
    assert job_fetches == 1
