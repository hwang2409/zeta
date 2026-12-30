"""Regression tests for dual-shard self-hosted macOS routing and fallback timing (ZETA-639)."""

from __future__ import annotations

import datetime
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SELF_HOSTED_LABELS = ["self-hosted", "macOS", "ARM64", "zeta-mini"]


def _load_fallback() -> ModuleType:
    path = REPO_ROOT / "scripts" / "ci_runner" / "fallback.py"
    spec = importlib.util.spec_from_file_location("ci_runner_fallback", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _iso(base: datetime.datetime, minutes: float = 0, seconds: float = 0) -> str:
    return (base + datetime.timedelta(minutes=minutes, seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_macos_workflows_route_both_shards_to_self_hosted_with_guards() -> None:
    pr = yaml.safe_load((REPO_ROOT / ".github/workflows/ci-macos-label.yml").read_text())
    pr_shards = pr["jobs"]["macos-shards"]
    assert pr_shards["strategy"]["matrix"]["shard"] == [1, 2]
    pr_runs_on = pr_shards["runs-on"]
    assert "matrix.shard == 1" not in pr_runs_on
    assert "github.run_attempt == '1'" in pr_runs_on
    assert "github.event.pull_request.head.repo.full_name == github.repository" in pr_runs_on
    assert "vars.MACOS_RUNNER == 'self-hosted'" in pr_runs_on
    assert "zeta-mini" in pr_runs_on
    assert "macos-latest" in pr_runs_on

    main = yaml.safe_load((REPO_ROOT / ".github/workflows/ci-macos-main.yml").read_text())
    main_shards = main["jobs"]["macos-shards"]
    assert main_shards["strategy"]["matrix"]["shard"] == [1, 2]
    main_runs_on = main_shards["runs-on"]
    assert "matrix.shard == 1" not in main_runs_on
    assert "github.run_attempt == '1'" in main_runs_on
    assert "github.ref == 'refs/heads/main'" in main_runs_on
    assert "github.event_name == 'workflow_dispatch' && inputs.self_hosted" in main_runs_on
    assert "github.event_name == 'push' && vars.MACOS_RUNNER == 'self-hosted'" in main_runs_on
    assert "zeta-mini" in main_runs_on
    assert "macos-latest" in main_runs_on


def test_queued_sibling_does_not_cancel_running_self_hosted_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = _load_fallback()
    t0 = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.UTC)
    jobs = [
        {
            "id": 1,
            "name": "pytest (macos-latest, shard 1/2)",
            "status": "in_progress",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0),
        },
        {
            "id": 2,
            "name": "pytest (macos-latest, shard 2/2)",
            "status": "queued",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0),
        },
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    # Even after 20 minutes (> 15m threshold), shard 2 is waiting behind its own healthy running sibling.
    assert fallback.waiting_jobs(101, t0 + datetime.timedelta(minutes=20)) == []


def test_post_sibling_wait_starts_at_max_of_created_at_and_sibling_completed_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    t0 = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.UTC)
    jobs = [
        {
            "id": 1,
            "name": "pytest (macos-latest, shard 1/2)",
            "status": "completed",
            "conclusion": "success",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0),
            "completed_at": _iso(t0, minutes=18),
        },
        {
            "id": 2,
            "name": "pytest (macos-latest, shard 2/2)",
            "status": "queued",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0),
        },
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    # 2 minutes after shard 1 finished (20m since created_at): must not time out.
    assert fallback.waiting_jobs(102, t0 + datetime.timedelta(minutes=20)) == []
    # Exactly 15 minutes after shard 1 finished: still within threshold (> WAIT_SECONDS).
    assert fallback.waiting_jobs(102, t0 + datetime.timedelta(minutes=33)) == []
    # 15 minutes + 1 second after shard 1 finished: now timed out.
    timed_out = fallback.waiting_jobs(102, t0 + datetime.timedelta(minutes=33, seconds=1))
    assert [job["id"] for job in timed_out] == [2]


def test_post_sibling_wait_uses_created_at_when_newer_than_sibling_completed_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    t0 = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.UTC)
    jobs = [
        {
            "id": 1,
            "name": "pytest (macos-latest, shard 1/2)",
            "status": "completed",
            "conclusion": "success",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0),
            "completed_at": _iso(t0, minutes=5),
        },
        {
            "id": 2,
            "name": "pytest (macos-latest, shard 2/2)",
            "status": "queued",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0, minutes=10),
        },
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    # 19m after sibling.completed_at, but only 14m after job.created_at.
    assert fallback.waiting_jobs(103, t0 + datetime.timedelta(minutes=24)) == []
    # 16m after job.created_at.
    timed_out = fallback.waiting_jobs(103, t0 + datetime.timedelta(minutes=26))
    assert [job["id"] for job in timed_out] == [2]


def test_non_self_hosted_completed_job_does_not_reset_self_hosted_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    t0 = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.UTC)
    jobs = [
        {
            "id": 10,
            "name": "macOS cover",
            "status": "completed",
            "conclusion": "success",
            "labels": ["ubuntu-latest"],
            "created_at": _iso(t0),
            "completed_at": _iso(t0, minutes=14),
        },
        {
            "id": 11,
            "name": "pytest (macos-latest, shard 1/2)",
            "status": "queued",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0),
        },
        {
            "id": 12,
            "name": "pytest (macos-latest, shard 2/2)",
            "status": "queued",
            "labels": SELF_HOSTED_LABELS,
            "created_at": _iso(t0),
        },
    ]
    monkeypatch.setattr(fallback, "api", lambda path, method="GET": {"jobs": jobs})

    timed_out = fallback.waiting_jobs(104, t0 + datetime.timedelta(minutes=16))
    assert [job["id"] for job in timed_out] == [11, 12]


def test_main_preserves_attempts_dispatch_and_superseded_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    t0 = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.UTC)
    now = t0 + datetime.timedelta(minutes=30)

    class _FixedDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
            return now

    runs_by_workflow = {
        "ci-macos-label.yml": [
            # Active run with healthy running shard 1 and queued shard 2: must NOT cancel.
            {
                "id": 201,
                "workflow_id": 10,
                "run_attempt": 1,
                "event": "pull_request",
                "head_branch": "feat-running",
                "head_sha": "aaa111",
                "created_at": _iso(t0),
                "pull_requests": [{"number": 1}],
            },
            # Attempt 2 run: must be skipped.
            {
                "id": 202,
                "workflow_id": 10,
                "run_attempt": 2,
                "event": "pull_request",
                "head_branch": "feat-attempt2",
                "head_sha": "bbb222",
                "created_at": _iso(t0),
                "pull_requests": [{"number": 2}],
            },
            # Shard 1 completed at t0+10m, shard 2 queued 20m after that; NOT superseded -> cancel + rerun.
            {
                "id": 203,
                "workflow_id": 10,
                "run_attempt": 1,
                "event": "pull_request",
                "head_branch": "feat-fallback",
                "head_sha": "ccc333",
                "created_at": _iso(t0),
                "pull_requests": [{"number": 3}],
            },
            # Shard 1 completed at t0+10m, shard 2 queued 20m after that; superseded by newer commit -> cancel only.
            {
                "id": 204,
                "workflow_id": 10,
                "run_attempt": 1,
                "event": "pull_request",
                "head_branch": "feat-superseded",
                "head_sha": "ddd444",
                "created_at": _iso(t0),
                "pull_requests": [{"number": 4}],
            },
        ],
        "ci-macos-main.yml": [
            # Manual proof dispatch: must be skipped even if queued > 15m.
            {
                "id": 205,
                "workflow_id": 20,
                "run_attempt": 1,
                "event": "workflow_dispatch",
                "head_branch": "main",
                "head_sha": "eee555",
                "created_at": _iso(t0),
                "pull_requests": [],
            },
        ],
    }

    jobs_by_run = {
        201: [
            {"id": 1, "name": "shard 1/2", "status": "in_progress", "labels": SELF_HOSTED_LABELS, "created_at": _iso(t0)},
            {"id": 2, "name": "shard 2/2", "status": "queued", "labels": SELF_HOSTED_LABELS, "created_at": _iso(t0)},
        ],
        202: [
            {"id": 3, "name": "shard 1/2", "status": "queued", "labels": SELF_HOSTED_LABELS, "created_at": _iso(t0)},
        ],
        203: [
            {
                "id": 4,
                "name": "shard 1/2",
                "status": "completed",
                "conclusion": "success",
                "labels": SELF_HOSTED_LABELS,
                "created_at": _iso(t0),
                "completed_at": _iso(t0, minutes=10),
            },
            {"id": 5, "name": "shard 2/2", "status": "queued", "labels": SELF_HOSTED_LABELS, "created_at": _iso(t0)},
        ],
        204: [
            {
                "id": 6,
                "name": "shard 1/2",
                "status": "completed",
                "conclusion": "success",
                "labels": SELF_HOSTED_LABELS,
                "created_at": _iso(t0),
                "completed_at": _iso(t0, minutes=10),
            },
            {"id": 7, "name": "shard 2/2", "status": "queued", "labels": SELF_HOSTED_LABELS, "created_at": _iso(t0)},
        ],
        205: [
            {"id": 8, "name": "shard 1/2", "status": "queued", "labels": SELF_HOSTED_LABELS, "created_at": _iso(t0)},
        ],
    }

    posts: list[str] = []

    def fake_api(path: str, method: str = "GET") -> dict:
        if method == "POST":
            posts.append(path)
            return {}
        if "created=" in path:
            return {"workflow_runs": []}
        if "status=in_progress" in path:
            wf = path.split("actions/workflows/")[1].split("/runs")[0]
            return {"workflow_runs": runs_by_workflow[wf]}
        if "status=queued" in path:
            return {"workflow_runs": []}
        if "/jobs?filter=latest" in path:
            run_id = int(path.split("actions/runs/")[1].split("/jobs")[0])
            return {"jobs": jobs_by_run[run_id]}
        if path.startswith("actions/runs/"):
            return {"status": "completed"}
        if "branch=feat-fallback" in path:
            return {"workflow_runs": [{"created_at": _iso(t0), "head_sha": "ccc333"}]}
        if "branch=feat-superseded" in path:
            return {
                "workflow_runs": [
                    {"created_at": _iso(t0, minutes=5), "head_sha": "ddd999"},
                    {"created_at": _iso(t0), "head_sha": "ddd444"},
                ]
            }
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
    ]


def test_stranded_runs_repairs_when_second_shard_fell_back_after_first_succeeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _load_fallback()
    t0 = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.UTC)
    run = {
        "id": 301,
        "workflow_id": 10,
        "status": "completed",
        "conclusion": "cancelled",
        "run_attempt": 1,
        "event": "push",
        "head_branch": "main",
        "head_sha": "fff666",
        "created_at": _iso(t0),
        "pull_requests": [],
    }
    jobs = [
        {
            "id": 1,
            "name": "pytest (macos-latest, shard 1/2)",
            "conclusion": "success",
            "runner_name": "neenmachine-mini",
            "steps": [{"name": "checkout"}],
            "labels": SELF_HOSTED_LABELS,
        },
        {
            "id": 2,
            "name": "pytest (macos-latest, shard 2/2)",
            "conclusion": "cancelled",
            "runner_name": None,
            "steps": [],
            "labels": SELF_HOSTED_LABELS,
        },
    ]

    def fake_api(path: str, method: str = "GET") -> dict:
        if "ci-macos-main.yml/runs?created=" in path:
            return {"workflow_runs": [run]}
        if "ci-macos-label.yml/runs?created=" in path:
            return {"workflow_runs": []}
        if path.startswith("actions/runs/301/jobs"):
            return {"jobs": jobs}
        if "branch=main" in path:
            return {"workflow_runs": [run]}
        raise AssertionError(f"unexpected api call: {method} {path}")

    monkeypatch.setattr(fallback, "api", fake_api)

    assert [r["id"] for r in fallback.stranded_runs(t0 + datetime.timedelta(hours=1))] == [301]
