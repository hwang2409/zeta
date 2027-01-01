"""Behavioral tests for the ``zeta fleet watch-ci`` CI producer using stub APIs."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from zeta.cli import main as cli
from zeta.core.commands.completion import completion_script
from zeta.core.session_metadata import SessionMetadata
from zeta.fleet_board import (
    MAX_CI_CHECKS,
    CiCheck,
    CiCheckState,
    CiPublishResult,
    CiScope,
    publish_ci,
    read_ci,
    reserve_ci,
)
from zeta.fleet_board import watch_ci as watch_mod
from zeta.fleet_board.watch_ci import (
    EXIT_DUPLICATE,
    EXIT_FAILED,
    EXIT_INCOMPLETE,
    EXIT_PASSED,
    EXIT_SUPERSEDED,
    EXIT_TIMEOUT,
    EXIT_USAGE,
    MAX_PAGES,
    DuplicateWatcherError,
    GhApiClient,
    GitHubResponse,
    WatchOutcome,
    parse_gh_http_response,
    watch_ci,
)

pytestmark = pytest.mark.platform  # Pinned session directories, flock, and signal wiring.

NOW = "2026-12-30T12:00:00+00:00"
HEAD_A = "a" * 40
HEAD_B = "b" * 40
REPO = "Owner/Repo"
PR = 42


def _make_home(tmp_path: Path, *, root_id: str = "root", child_id: str = "root:1", handle: str | None = None) -> Path:
    root = tmp_path / "sessions" / root_id
    root.mkdir(parents=True, exist_ok=True)
    meta = SessionMetadata(
        version=1,
        session_id=root_id,
        created_at=NOW,
        updated_at=NOW,
        provider="openai",
        model="test",
        cwd=str(tmp_path),
        retained_tail=10,
        compaction_budget=10_000,
    )
    (root / "meta.json").write_text(json.dumps(meta.to_dict()), encoding="utf-8")
    child_dir = root
    for segment in child_id.split(":")[1:]:
        child_dir = child_dir / "agents" / segment
    child_dir.mkdir(parents=True, exist_ok=True)
    (child_dir / "agent_lifecycle.json").write_text(
        json.dumps({"handle": handle or child_id, "state": "running"}),
        encoding="utf-8",
    )
    return tmp_path


class FakeClock:
    def __init__(self, start_mono: float = 1000.0, start_wall: float = 1_798_632_000.0) -> None:
        self.mono = start_mono
        self.wall = start_wall
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.mono

    def wall_time(self) -> float:
        return self.wall

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.mono += seconds
        self.wall += seconds


class StubGitHubClient:
    def __init__(self, handler: Callable[[str, int], GitHubResponse], *, contexts: tuple[str, ...] | None = ("ruff",)) -> None:
        self._handler = handler
        self._contexts = contexts
        self.endpoints: list[str] = []

    def get(self, endpoint: str, *, timeout: float) -> GitHubResponse:
        assert timeout > 0
        self.endpoints.append(endpoint)
        if endpoint.endswith("/protection/required_status_checks") and self._contexts is not None:
            return _ok({"contexts": list(self._contexts)})
        return self._handler(endpoint, len(self.endpoints))


def _ok(body: object, *, headers: dict[str, str] | None = None) -> GitHubResponse:
    return GitHubResponse(200, headers or {}, body)


def _pr_body(
    sha: str = HEAD_A, state: str = "open", *, macos: bool = False, base: str = "main",
) -> dict[str, object]:
    return {"number": PR, "state": state, "head": {"sha": sha}, "base": {"ref": base},
            "labels": [{"name": "macos"}] if macos else []}


def _check_run(run_id: int, name: str, status: str, conclusion: str | None = None) -> dict[str, object]:
    return {"id": run_id, "name": name, "status": status, "conclusion": conclusion,
            "app": {"slug": "test-checks"}}


def _status_item(status_id: int, context: str, state: str) -> dict[str, object]:
    return {"id": status_id, "context": context, "state": state}


def _query_page(endpoint: str) -> int:
    values = parse_qs(urlsplit(endpoint).query).get("page")
    if not values:
        return 1
    assert len(values) == 1
    return int(values[0])


def test_watch_ci_reserves_before_fetch_maps_checks_and_legacy_statuses_and_paginates(
    tmp_path: Path,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    ledger_path = home / "sessions" / "root" / "agents" / "1" / "fleet-ci-v1.json"
    observed_generations_at_fetch: list[int] = []
    poll_step = {"count": 0}

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint == f"repos/owner/repo/pulls/{PR}":
            # Generation must already be reserved on disk before GitHub fetch executes.
            raw = json.loads(ledger_path.read_text(encoding="utf-8"))
            observed_generations_at_fetch.append(raw["generation"])
            poll_step["count"] += 1
            return _ok(_pr_body(HEAD_A))
        if endpoint == f"repos/owner/repo/commits/{HEAD_A}/check-runs?per_page=100":
            if poll_step["count"] == 1:
                return _ok(
                    {
                        "total_count": 3,
                        "check_runs": [
                            _check_run(10, "lint", "queued"),
                            _check_run(11, "pytest (ubuntu-latest, py3.14)", "in_progress"),
                        ],
                    },
                    headers={
                        "link": '<https://api.github.com/repos/owner/repo/commits/a/check-runs?per_page=100&page=2>; rel="next"'
                    },
                )
            return _ok(
                {
                    "total_count": 4,
                    "check_runs": [
                        _check_run(10, "lint", "completed", "success"),
                        _check_run(12, "pytest (ubuntu-latest, py3.14)", "completed", "success"),
                        # Real macOS check followed by higher-ID skipped duplicate-label run.
                        _check_run(20, "pytest (macos-latest)", "completed", "success"),
                        _check_run(25, "pytest (macos-latest)", "completed", "skipped"),
                    ],
                }
            )
        if endpoint == f"repos/owner/repo/commits/{HEAD_A}/check-runs?per_page=100&page=2":
            return _ok(
                {
                    "total_count": 3,
                    "check_runs": [
                        _check_run(15, "browser", "completed", "neutral"),
                    ],
                }
            )
        if endpoint == f"repos/owner/repo/commits/{HEAD_A}/status?per_page=100":
            if poll_step["count"] == 1:
                # Same name "lint" as check run must stay distinct under status: prefix.
                return _ok(
                    {
                        "sha": HEAD_A,
                        "total_count": 1,
                        "statuses": [_status_item(100, "lint", "pending")],
                    }
                )
            return _ok(
                {
                    "sha": HEAD_A,
                    "total_count": 1,
                    "statuses": [_status_item(101, "lint", "success")],
                }
            )
        raise AssertionError(f"unexpected endpoint: {endpoint}")

    client = StubGitHubClient(handler, contexts=("lint", "pytest (ubuntu-latest, py3.14)"))
    result = watch_ci(
        home,
        scope,
        client=client,
        poll_seconds=60.0,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert observed_generations_at_fetch == [1, 2, 3]
    assert clock.sleeps == [60.0]
    assert result.outcome is WatchOutcome.PASSED
    assert result.exit_code == EXIT_PASSED
    assert result.polls == 2
    assert result.publish_result is CiPublishResult.CURRENT

    snapshot = read_ci(home, scope)
    assert snapshot is not None
    assert snapshot.observed_head == HEAD_A
    assert snapshot.generation == 2
    by_key = {check.key: check for check in snapshot.checks}
    assert by_key["check:lint"] == CiCheck("check:lint", 10, CiCheckState.PASSED)
    assert by_key["status:lint"] == CiCheck("status:lint", 101, CiCheckState.PASSED)
    assert by_key["check:pytest (ubuntu-latest, py3.14)"] == CiCheck(
        "check:pytest (ubuntu-latest, py3.14)", 12, CiCheckState.PASSED
    )
    assert by_key["check:pytest (macos-latest)"] == CiCheck(
        "check:pytest (macos-latest)", 20, CiCheckState.PASSED
    )
    assert by_key["check:browser"] == CiCheck("check:browser", 15, CiCheckState.NEUTRAL)


def test_watch_ci_publishes_early_red_and_exits_failed_when_terminal(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    seen_after_poll_1: list[tuple[CiCheck, ...]] = []
    poll_step = {"count": 0}

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            poll_step["count"] += 1
            if poll_step["count"] == 2:
                snap = read_ci(home, scope)
                assert snap is not None
                seen_after_poll_1.append(snap.checks)
            return _ok(_pr_body(HEAD_A))
        if "/check-runs" in endpoint:
            if poll_step["count"] == 1:
                return _ok(
                    {
                        "total_count": 2,
                        "check_runs": [
                            _check_run(10, "ruff", "completed", "failure"),
                            _check_run(11, "browser", "in_progress"),
                        ],
                    }
                )
            return _ok(
                {
                    "total_count": 2,
                    "check_runs": [
                        _check_run(10, "ruff", "completed", "failure"),
                        _check_run(11, "browser", "completed", "success"),
                    ],
                }
            )
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler, contexts=("ruff", "browser")),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert len(seen_after_poll_1) == 1
    assert {c.key: c.state for c in seen_after_poll_1[0]} == {
        "check:browser": CiCheckState.PENDING,
        "check:ruff": CiCheckState.FAILED,
    }
    assert result.outcome is WatchOutcome.FAILED
    assert result.exit_code == EXIT_FAILED
    assert clock.sleeps == [60.0]


def test_watch_ci_exits_superseded_on_head_change_without_fetching_wrong_head_checks(
    tmp_path: Path,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    poll_step = {"count": 0}

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            poll_step["count"] += 1
            return _ok(_pr_body(HEAD_A if poll_step["count"] == 1 else HEAD_B))
        if "/check-runs" in endpoint:
            assert HEAD_A in endpoint
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "in_progress")]})
        assert HEAD_A in endpoint
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    client = StubGitHubClient(handler)
    result = watch_ci(
        home,
        scope,
        client=client,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert result.outcome is WatchOutcome.SUPERSEDED
    assert result.exit_code == EXIT_SUPERSEDED
    assert result.observed_head == HEAD_B
    assert result.publish_result is CiPublishResult.SUPERSEDED
    assert result.checks == ()
    assert not any(HEAD_B in ep for ep in client.endpoints)
    snap = read_ci(home, scope)
    assert snap is not None and snap.superseded and snap.observed_head == HEAD_B and snap.checks == ()


def test_watch_ci_concurrent_newer_supersession_is_not_overwritten_by_stale_poll(
    tmp_path: Path,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            # While this poll is in flight, a newer reservation observes head B.
            newer = reserve_ci(home, scope)
            assert publish_ci(home, newer, observed_head=HEAD_B) is CiPublishResult.SUPERSEDED
            return _ok(_pr_body(HEAD_A))
        if "/check-runs" in endpoint:
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", "success")]})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert result.outcome is WatchOutcome.SUPERSEDED
    assert result.exit_code == EXIT_SUPERSEDED
    assert result.publish_result is CiPublishResult.STALE
    assert result.observed_head == HEAD_B
    snap = read_ci(home, scope)
    assert snap is not None and snap.superseded and snap.observed_head == HEAD_B


@pytest.mark.parametrize("first_conclusion", ["success", "failure"])
def test_watch_ci_waits_for_late_required_context(tmp_path: Path, first_conclusion: str) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    polls = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal polls
        if endpoint.endswith(f"/pulls/{PR}"):
            polls += 1
            if polls == 2:
                snap = read_ci(home, scope)
                state = CiCheckState.PASSED if first_conclusion == "success" else CiCheckState.FAILED
                assert snap is not None and CiCheck("check:ruff", 10, state) in snap.checks
            return _ok(_pr_body())
        if endpoint.endswith("/protection/required_status_checks"):
            return _ok({"contexts": ["ruff", "browser"]})
        if "/check-runs" in endpoint:
            runs = [_check_run(10, "ruff", "completed", first_conclusion)]
            if polls > 1:
                runs.append(_check_run(11, "browser", "completed", "failure"))
            return _ok({"total_count": len(runs), "check_runs": runs})
        # An identically named legacy success does not cover a required check run in the gate.
        return _ok({"sha": HEAD_A, "total_count": 1, "statuses": [_status_item(101, "browser", "success")]})

    result = watch_ci(home, scope, client=StubGitHubClient(handler, contexts=None), sleep=clock.sleep,
                      monotonic=clock.monotonic, wall_time=clock.wall_time)
    assert result.polls == 2
    assert result.exit_code == EXIT_FAILED


def test_watch_ci_keeps_polling_after_rejected_stale_head_mismatch(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    polls = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal polls
        if endpoint.endswith(f"/pulls/{PR}"):
            polls += 1
            if polls == 1:
                newer = reserve_ci(home, scope)
                assert publish_ci(home, newer, observed_head=HEAD_A, checks=(
                    CiCheck("check:ruff", 10, CiCheckState.PENDING),
                )) is CiPublishResult.CURRENT
                return _ok(_pr_body(HEAD_B, "closed"))
            if polls == 2:
                snap = read_ci(home, scope)
                assert snap is not None and snap.observed_head == HEAD_A and snap.generation == 2
            else:
                snap = read_ci(home, scope)
                assert snap is not None and snap.observed_head == HEAD_A and snap.generation == 3
            return _ok(_pr_body())
        if endpoint.endswith("/protection/required_status_checks"):
            return _ok({"contexts": ["ruff"]})
        if "/check-runs" in endpoint:
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", "success")]})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(home, scope, client=StubGitHubClient(handler, contexts=None), sleep=clock.sleep,
                      monotonic=clock.monotonic, wall_time=clock.wall_time)
    assert result.exit_code == EXIT_PASSED
    assert (result.polls, result.observed_head, result.generation) == (2, HEAD_A, 3)
    assert clock.sleeps == [60.0]


# The workflow and suite are stable across attempts. From zeta Actions run
# 52723421381: the attempt jobs endpoint joined these IDs to commit check runs.
_WORKFLOW = 52723421381
_SUITE = 142589051228
_OLD_JOB = 163217696421
_NEW_JOB = 163281635668
_MACOS = "pytest (macos-latest)"


def _actions_check(
    job_id: int, status: str, conclusion: str | None = None, *, name: str = "ruff",
) -> dict[str, Any]:
    return {**_check_run(job_id, name, status, conclusion),
            "app": {"slug": "github-actions"}, "check_suite": {"id": _SUITE},
            "details_url": f"https://github.com/{REPO}/actions/runs/{_WORKFLOW}/job/{job_id}"}


def _actions_job(check: dict[str, Any], attempt: int) -> dict[str, Any]:
    job_id = check["id"]
    return {**{k: check[k] for k in ("id", "name", "status", "conclusion")},
            "run_id": _WORKFLOW, "run_attempt": attempt, "head_sha": HEAD_A,
            "check_run_url": f"https://api.github.com/repos/{REPO}/check-runs/{job_id}"}


def test_watch_ci_rerun_waits_when_latest_attempt_precedes_commit_check_index(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    old = _actions_check(_OLD_JOB, "completed", "success")
    pending = _actions_check(_NEW_JOB, "in_progress")
    done = _actions_check(_NEW_JOB, "completed", "success")
    polls = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal polls
        if endpoint.endswith(f"/pulls/{PR}"):
            polls += 1
            if polls in (2, 3):
                snapshot = read_ci(home, scope)
                expected = CiCheck("check:ruff", _OLD_JOB, CiCheckState.PASSED) if polls == 2 else CiCheck(
                    "check:ruff", _NEW_JOB, CiCheckState.PENDING,
                )
                assert snapshot is not None and snapshot.checks == (expected,)
            return _ok(_pr_body())
        if f"/actions/runs/{_WORKFLOW}/jobs" in endpoint:
            assert parse_qs(urlsplit(endpoint).query)["filter"] == ["all"]
            return _ok({"total_count": 1, "jobs": [_actions_job(pending if polls == 1 else done, 2)]})
        if "/check-runs" in endpoint:
            runs = [old] if polls == 1 else [pending if polls == 2 else done, old]
            return _ok({"total_count": len(runs), "check_runs": runs})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(home, scope, client=StubGitHubClient(handler), sleep=clock.sleep,
                      monotonic=clock.monotonic, wall_time=clock.wall_time)
    assert result.polls == 3
    assert result.exit_code == EXIT_PASSED
    assert result.checks == (CiCheck("check:ruff", _NEW_JOB, CiCheckState.PASSED),)


@pytest.mark.parametrize("case", ["reused_id", "conflicting_same_attempt", "unavailable_protection", "empty_protection"])
def test_watch_ci_fails_honestly_when_terminal_readiness_cannot_be_proven(tmp_path: Path, case: str) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    old = _actions_check(_OLD_JOB, "completed", "success")
    new = _actions_check(_NEW_JOB, "completed", "success")
    if case == "reused_id":
        publish_ci(home, reserve_ci(home, scope), observed_head=HEAD_A, checks=(
            CiCheck("check:ruff", _OLD_JOB, CiCheckState.PASSED),
        ))

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            return _ok(_pr_body())
        if endpoint.endswith("/protection/required_status_checks"):
            if case == "unavailable_protection":
                return GitHubResponse(404, {}, {"message": "not found"})
            return _ok({"contexts": [] if case == "empty_protection" else ["ruff"]})
        if f"/actions/runs/{_WORKFLOW}/jobs" in endpoint:
            return _ok({"total_count": 2, "jobs": [_actions_job(old, 2), _actions_job(new, 2)]})
        if "/check-runs" in endpoint:
            run = _actions_check(_OLD_JOB, "queued") if case == "reused_id" else new
            return _ok({"total_count": 1, "check_runs": [run]})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(home, scope, client=StubGitHubClient(handler, contexts=None), sleep=clock.sleep,
                      monotonic=clock.monotonic, wall_time=clock.wall_time, deadline_minutes=1)
    assert result.exit_code == EXIT_INCOMPLETE
    assert result.checks == (CiCheck("check:ruff", _OLD_JOB if case == "reused_id" else _NEW_JOB, CiCheckState.PASSED),)
    assert result.generation == 1


@pytest.mark.parametrize("shard_conclusion", [None, "skipped", "success"])
def test_watch_ci_requires_exact_head_evidence_for_macos_label(tmp_path: Path, shard_conclusion: str | None) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    runs = [_check_run(10, "ruff", "completed", "success"), _check_run(30, _MACOS, "completed", "skipped")]
    if shard_conclusion is not None:
        runs.extend([
            {**_check_run(22, _MACOS, "completed", "success"), "check_suite": {"id": 12}},
            {**_check_run(20, "pytest (macos-latest, shard 1/2)", "completed", shard_conclusion),
             "check_suite": {"id": 12}},
            {**_check_run(21, "pytest (macos-latest, shard 2/2)", "completed", shard_conclusion),
             "check_suite": {"id": 12}},
        ])

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            return _ok(_pr_body(macos=True))
        if "/check-runs" in endpoint:
            return _ok({"total_count": len(runs), "check_runs": runs})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(home, scope, client=StubGitHubClient(handler), sleep=clock.sleep,
                      monotonic=clock.monotonic, wall_time=clock.wall_time, deadline_minutes=1)
    assert result.exit_code == (EXIT_PASSED if shard_conclusion == "success" else EXIT_TIMEOUT)
    if shard_conclusion != "success":
        assert result.reason == "labeled macOS coverage is not established on this head"


@pytest.mark.parametrize("jobs_mode", ["latest_only_when_filtered", "mixed_attempts_response"])
def test_watch_ci_partial_rerun_converges_across_attempts_and_blocks_stale_newer_job(
    tmp_path: Path, jobs_mode: str,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    pytest_ctx = "pytest (ubuntu-latest, py3.14)"
    ruff_ok = _actions_check(101, "completed", "success", name="ruff")
    browser_ok = _actions_check(102, "completed", "success", name="browser")
    pytest_old_fail = _actions_check(103, "completed", "failure", name=pytest_ctx)
    pytest_new_pending = _actions_check(203, "in_progress", name=pytest_ctx)
    pytest_new_ok = _actions_check(203, "completed", "success", name=pytest_ctx)
    check_polls = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal check_polls
        if endpoint.endswith(f"/pulls/{PR}"):
            return _ok(_pr_body())
        if "/check-runs" in endpoint:
            check_polls += 1
            runs = [ruff_ok, browser_ok, pytest_old_fail]
            if check_polls >= 3:
                runs.append(pytest_new_ok)
            return _ok({"total_count": len(runs), "check_runs": runs})
        if f"/actions/runs/{_WORKFLOW}/jobs" in endpoint:
            mode = parse_qs(urlsplit(endpoint).query).get("filter", ["latest"])[0]
            new_pytest = pytest_new_pending if check_polls == 1 else pytest_new_ok
            all_jobs = [
                _actions_job(ruff_ok, 1),
                _actions_job(browser_ok, 1),
                _actions_job(pytest_old_fail, 1),
                _actions_job(new_pytest, 2),
            ]
            if jobs_mode == "latest_only_when_filtered" and mode == "latest":
                shown = [_actions_job(new_pytest, 2)]
            else:
                shown = all_jobs
            return _ok({"total_count": len(shown), "jobs": shown})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler, contexts=("ruff", "browser", pytest_ctx)),
        deadline_minutes=5,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert result.outcome is WatchOutcome.PASSED
    assert result.exit_code == EXIT_PASSED
    assert result.polls == 3
    assert clock.sleeps == [60.0, 60.0]
    by_key = {check.key: check for check in result.checks}
    assert by_key["check:ruff"] == CiCheck("check:ruff", 101, CiCheckState.PASSED)
    assert by_key["check:browser"] == CiCheck("check:browser", 102, CiCheckState.PASSED)
    assert by_key[f"check:{pytest_ctx}"] == CiCheck(f"check:{pytest_ctx}", 203, CiCheckState.PASSED)


def test_watch_ci_partial_rerun_blocks_when_newer_attempt_has_pending_job(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    pytest_ctx = "pytest (ubuntu-latest, py3.14)"
    shard_ctx = "pytest (ubuntu-latest, py3.14, shard 1/8)"
    ruff_ok = _actions_check(101, "completed", "success", name="ruff")
    browser_ok = _actions_check(102, "completed", "success", name="browser")
    pytest_old_ok = _actions_check(103, "completed", "success", name=pytest_ctx)
    shard_new_pending = _actions_check(211, "in_progress", name=shard_ctx)
    shard_new_ok = _actions_check(211, "completed", "success", name=shard_ctx)
    pytest_new_ok = _actions_check(203, "completed", "success", name=pytest_ctx)
    check_polls = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal check_polls
        if endpoint.endswith(f"/pulls/{PR}"):
            return _ok(_pr_body())
        if "/check-runs" in endpoint:
            check_polls += 1
            runs = [ruff_ok, browser_ok, pytest_old_ok]
            if check_polls >= 2:
                runs.extend([shard_new_ok, pytest_new_ok])
            return _ok({"total_count": len(runs), "check_runs": runs})
        if f"/actions/runs/{_WORKFLOW}/jobs" in endpoint:
            jobs = [
                _actions_job(ruff_ok, 1),
                _actions_job(browser_ok, 1),
                _actions_job(pytest_old_ok, 1),
                _actions_job(shard_new_pending if check_polls == 1 else shard_new_ok, 2),
            ]
            if check_polls >= 2:
                jobs.append(_actions_job(pytest_new_ok, 2))
            return _ok({"total_count": len(jobs), "jobs": jobs})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler, contexts=("ruff", "browser", pytest_ctx)),
        deadline_minutes=5,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert result.outcome is WatchOutcome.PASSED
    assert result.exit_code == EXIT_PASSED
    assert result.polls == 2
    assert clock.sleeps == [60.0]
    by_key = {check.key: check for check in result.checks}
    assert by_key[f"check:{pytest_ctx}"] == CiCheck(f"check:{pytest_ctx}", 203, CiCheckState.PASSED)


@pytest.mark.parametrize("conclusion", ["success", "failure"])
def test_watch_ci_revalidates_pr_head_move_mid_poll_before_terminal_result(
    tmp_path: Path, conclusion: str,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    pr_reads = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal pr_reads
        if endpoint.endswith(f"/pulls/{PR}"):
            pr_reads += 1
            return _ok(_pr_body(HEAD_A if pr_reads == 1 else HEAD_B))
        if "/check-runs" in endpoint:
            assert HEAD_A in endpoint
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", conclusion)]})
        assert HEAD_A in endpoint
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    client = StubGitHubClient(handler)
    result = watch_ci(
        home,
        scope,
        client=client,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert result.outcome is WatchOutcome.SUPERSEDED
    assert result.exit_code == EXIT_SUPERSEDED
    assert result.observed_head == HEAD_B
    assert result.publish_result is CiPublishResult.SUPERSEDED
    assert result.checks == ()
    assert result.polls == 1
    assert clock.sleeps == []
    assert not any(HEAD_B in ep for ep in client.endpoints)
    snap = read_ci(home, scope)
    assert snap is not None and snap.superseded and snap.observed_head == HEAD_B
    assert snap.generation == 2 and snap.checks == ()


@pytest.mark.parametrize("case", ["success", "failure", "closed"])
def test_watch_ci_publishes_head_move_on_final_poll(tmp_path: Path, case: str) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    ledger_path = home / "sessions" / "root" / "agents" / "1" / "fleet-ci-v1.json"
    observed_generations_at_fetch: list[int] = []
    pr_reads = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal pr_reads
        if endpoint.endswith(f"/pulls/{PR}"):
            pr_reads += 1
            raw = json.loads(ledger_path.read_text(encoding="utf-8"))
            observed_generations_at_fetch.append(raw["generation"])
            if pr_reads == 1:
                return _ok(_pr_body(HEAD_A, state="closed" if case == "closed" else "open"))
            return _ok(_pr_body(HEAD_B))
        if "/check-runs" in endpoint:
            assert HEAD_A in endpoint
            conclusion = "failure" if case == "failure" else "success"
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", conclusion)]})
        assert HEAD_A in endpoint
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    client = StubGitHubClient(handler)
    result = watch_ci(
        home,
        scope,
        client=client,
        poll_seconds=60.0,
        deadline_minutes=0.5,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert result.outcome is WatchOutcome.SUPERSEDED
    assert result.exit_code == EXIT_SUPERSEDED
    assert result.observed_head == HEAD_B
    assert result.publish_result is CiPublishResult.SUPERSEDED
    assert result.checks == ()
    assert result.polls == 1
    assert result.generation == 2
    assert observed_generations_at_fetch == [1, 2]
    assert clock.sleeps == []
    assert not any(HEAD_B in ep for ep in client.endpoints)
    snap = read_ci(home, scope)
    assert snap is not None and snap.superseded and snap.observed_head == HEAD_B
    assert snap.generation == 2 and snap.checks == ()


@pytest.mark.parametrize("concurrent_kind", ["newer_current", "newer_superseded"])
def test_watch_ci_terminal_head_move_respects_newer_concurrent_publication(
    tmp_path: Path, concurrent_kind: str,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    head_c = "c" * 40
    clock = FakeClock()
    pr_reads = 0
    newer_check = CiCheck("check:ruff", 11, CiCheckState.PENDING)

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal pr_reads
        if endpoint.endswith(f"/pulls/{PR}"):
            pr_reads += 1
            if pr_reads == 1:
                return _ok(_pr_body(HEAD_A))
            # While terminal PR revalidation is in flight, a newer reservation publishes first.
            newer = reserve_ci(home, scope)
            assert newer.generation == 3
            if concurrent_kind == "newer_current":
                assert publish_ci(home, newer, observed_head=HEAD_A, checks=(newer_check,)) is CiPublishResult.CURRENT
            else:
                assert publish_ci(home, newer, observed_head=head_c) is CiPublishResult.SUPERSEDED
            return _ok(_pr_body(HEAD_B))
        if "/check-runs" in endpoint:
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", "success")]})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler),
        poll_seconds=60.0,
        deadline_minutes=0.5,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    snap = read_ci(home, scope)
    assert snap is not None and snap.generation == 3
    assert result.publish_result is CiPublishResult.STALE
    assert result.generation == 3
    assert clock.sleeps == []
    if concurrent_kind == "newer_current":
        assert result.outcome is WatchOutcome.TIMEOUT
        assert result.exit_code == EXIT_TIMEOUT
        assert result.observed_head == HEAD_A
        assert result.checks == (newer_check,)
        assert not snap.superseded and snap.observed_head == HEAD_A and snap.checks == (newer_check,)
    else:
        assert result.outcome is WatchOutcome.SUPERSEDED
        assert result.exit_code == EXIT_SUPERSEDED
        assert result.observed_head == head_c
        assert result.checks == ()
        assert snap.superseded and snap.observed_head == head_c and snap.checks == ()


@pytest.mark.parametrize("ruff_conclusion", ["success", "failure"])
def test_watch_ci_revalidates_same_head_macos_label_change_mid_poll(
    tmp_path: Path, ruff_conclusion: str,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    pr_reads = 0
    check_polls = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal pr_reads, check_polls
        if endpoint.endswith(f"/pulls/{PR}"):
            pr_reads += 1
            return _ok(_pr_body(HEAD_A, macos=pr_reads > 1))
        if "/check-runs" in endpoint:
            check_polls += 1
            runs = [_check_run(10, "ruff", "completed", ruff_conclusion)]
            if check_polls == 2:
                runs.append(_check_run(20, _MACOS, "in_progress"))
            elif check_polls >= 3:
                runs.extend([
                    {**_check_run(22, _MACOS, "completed", "success"), "check_suite": {"id": 12}},
                    {**_check_run(20, "pytest (macos-latest, shard 1/2)", "completed", "success"),
                     "check_suite": {"id": 12}},
                    {**_check_run(21, "pytest (macos-latest, shard 2/2)", "completed", "success"),
                     "check_suite": {"id": 12}},
                ])
            return _ok({"total_count": len(runs), "check_runs": runs})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    expected_outcome = WatchOutcome.PASSED if ruff_conclusion == "success" else WatchOutcome.FAILED
    expected_exit = EXIT_PASSED if ruff_conclusion == "success" else EXIT_FAILED
    assert result.outcome is expected_outcome
    assert result.exit_code == expected_exit
    assert result.polls == 3
    assert clock.sleeps == [60.0, 60.0]
    assert CiCheck(f"check:{_MACOS}", 22, CiCheckState.PASSED) in result.checks


@pytest.mark.parametrize("change", ["closed", "base"])
def test_watch_ci_revalidates_pr_state_and_base_change_mid_poll(
    tmp_path: Path, change: str,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    pr_reads = 0

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        nonlocal pr_reads
        if endpoint.endswith(f"/pulls/{PR}"):
            pr_reads += 1
            if pr_reads == 1:
                return _ok(_pr_body(HEAD_A, state="open", base="main"))
            if change == "closed":
                return _ok(_pr_body(HEAD_A, state="closed", base="main"))
            return _ok(_pr_body(HEAD_A, state="open", base="feature/other"))
        if "/check-runs" in endpoint:
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", "success")]})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    if change == "closed":
        assert result.outcome is WatchOutcome.CLOSED
        assert result.exit_code == EXIT_FAILED
    else:
        assert result.outcome is WatchOutcome.INCOMPLETE
        assert result.exit_code == EXIT_INCOMPLETE
    assert result.polls == 2
    assert clock.sleeps == [60.0]


@pytest.mark.parametrize(
    "case",
    [
        "truncated_check_runs_count",
        "truncated_page_cap",
        "partial_status_http_500",
        "status_sha_mismatch",
        "unknown_conclusion",
        "too_many_checks",
    ],
)
def test_watch_ci_fails_honestly_on_truncated_or_partial_snapshots_without_publishing(
    tmp_path: Path, case: str
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    seen_check_run_pages: list[int] = []

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            return _ok(_pr_body(HEAD_A))
        if "/check-runs" in endpoint:
            page_num = _query_page(endpoint)
            seen_check_run_pages.append(page_num)
            if case == "truncated_check_runs_count":
                return _ok({"total_count": 2, "check_runs": [_check_run(1, "ruff", "completed", "success")]})
            if case == "truncated_page_cap":
                return _ok(
                    {"total_count": MAX_PAGES + 5, "check_runs": [_check_run(page_num, f"job-{page_num}", "completed", "success")]},
                    headers={"link": f'<https://api.github.com/next?page={page_num + 1}>; rel="next"'},
                )
            if case == "unknown_conclusion":
                return _ok({"total_count": 1, "check_runs": [_check_run(1, "ruff", "completed", "bogus")]})
            if case == "too_many_checks":
                start = (page_num - 1) * 100
                total = MAX_CI_CHECKS + 1
                end = min(start + 100, total)
                runs = [_check_run(i + 1, f"c-{i}", "completed", "success") for i in range(start, end)]
                headers = {"link": f'<https://api.github.com/next?page={page_num + 1}>; rel="next"'} if end < total else {}
                return _ok({"total_count": total, "check_runs": runs}, headers=headers)
            return _ok({"total_count": 1, "check_runs": [_check_run(1, "ruff", "completed", "success")]})
        if "/status" in endpoint:
            if case == "partial_status_http_500":
                return GitHubResponse(500, {}, {"message": "internal error"})
            if case == "status_sha_mismatch":
                return _ok({"sha": HEAD_B, "total_count": 0, "statuses": []})
            return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})
        raise AssertionError(endpoint)

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert result.outcome is WatchOutcome.INCOMPLETE
    assert result.exit_code == EXIT_INCOMPLETE
    assert result.reason is not None
    if case == "truncated_page_cap":
        assert seen_check_run_pages == list(range(1, MAX_PAGES + 1))
        assert f"{MAX_PAGES}-page limit" in result.reason
    elif case == "too_many_checks":
        expected_pages = (MAX_CI_CHECKS + 1 + 99) // 100
        assert seen_check_run_pages == list(range(1, expected_pages + 1))
        assert f"exceeds limit ({MAX_CI_CHECKS + 1}>{MAX_CI_CHECKS})" in result.reason
    assert read_ci(home, scope) is None


def test_watch_ci_respects_rate_limit_backoff_at_least_5m_and_retry_headers(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock(start_mono=1000.0, start_wall=1_798_632_000.0)
    attempts = {"n": 0}

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            attempts["n"] += 1
            if attempts["n"] == 1:
                # 429 with Retry-After shorter than 5m must still wait >= 300s.
                return GitHubResponse(429, {"retry-after": "30"}, {"message": "too many requests"})
            return _ok(_pr_body(HEAD_A))
        if "/check-runs" in endpoint:
            if attempts["n"] == 2:
                # 403 rate limit during 2nd request must not publish partial snapshot and honors longer reset.
                reset = int(clock.wall + 420)
                return GitHubResponse(
                    403,
                    {"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(reset)},
                    {"message": "API rate limit exceeded"},
                )
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", "success")]})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert result.outcome is WatchOutcome.PASSED
    assert result.exit_code == EXIT_PASSED
    assert clock.sleeps == [300.0, 420.0]
    snap = read_ci(home, scope)
    assert snap is not None and snap.generation == 3


def test_watch_ci_rate_limit_exceeding_deadline_exits_timeout_without_oversleep(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()

    client = StubGitHubClient(lambda _ep, _n: GitHubResponse(429, {}, {"message": "rate limit"}))
    result = watch_ci(
        home,
        scope,
        client=client,
        deadline_minutes=4.0,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert result.outcome is WatchOutcome.TIMEOUT
    assert result.exit_code == EXIT_TIMEOUT
    assert clock.sleeps == []


def test_watch_ci_bounded_repeat_exits_timeout_and_empty_open_pr_is_not_passed(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            return _ok(_pr_body(HEAD_A, state="open"))
        if "/check-runs" in endpoint:
            return _ok({"total_count": 0, "check_runs": []})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler),
        poll_seconds=60.0,
        deadline_minutes=2.5,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert result.outcome is WatchOutcome.TIMEOUT
    assert result.exit_code == EXIT_TIMEOUT
    assert result.polls == 3
    assert clock.sleeps == [60.0, 60.0]


def test_watch_ci_rejects_duplicate_watcher_for_same_child_pr(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope_a = CiScope("root", "root:1", REPO, PR, HEAD_A)
    scope_b = CiScope("root", "root:1", REPO, PR, HEAD_B)
    clock = FakeClock()
    second_requests: list[str] = []

    def inner_handler(endpoint: str, _call: int) -> GitHubResponse:
        second_requests.append(endpoint)
        return _ok(_pr_body(HEAD_B))

    def outer_handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            with pytest.raises(DuplicateWatcherError, match="already active"):
                watch_ci(
                    home,
                    scope_b,
                    client=StubGitHubClient(inner_handler),
                    sleep=clock.sleep,
                    monotonic=clock.monotonic,
                    wall_time=clock.wall_time,
                )
            return _ok(_pr_body(HEAD_A))
        if "/check-runs" in endpoint:
            return _ok({"total_count": 1, "check_runs": [_check_run(10, "ruff", "completed", "success")]})
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    first = watch_ci(
        home,
        scope_a,
        client=StubGitHubClient(outer_handler),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert first.exit_code == EXIT_PASSED
    assert second_requests == []

    # After the first watcher exits, a new watcher for the next head can run cleanly.
    second = watch_ci(
        home,
        scope_b,
        client=StubGitHubClient(
            lambda ep, _n: _ok(_pr_body(HEAD_B))
            if ep.endswith(f"/pulls/{PR}")
            else _ok({"total_count": 1, "check_runs": [_check_run(20, "ruff", "completed", "success")]})
            if "/check-runs" in ep
            else _ok({"sha": HEAD_B, "total_count": 0, "statuses": []})
        ),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert second.exit_code == EXIT_PASSED


def test_watch_ci_sanitizes_long_and_control_char_check_names(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()
    long_a = "x" * 160 + "\x1b[31mA"
    long_b = "x" * 160 + "\x1b[31mB"

    def handler(endpoint: str, _call: int) -> GitHubResponse:
        if endpoint.endswith(f"/pulls/{PR}"):
            return _ok(_pr_body(HEAD_A))
        if "/check-runs" in endpoint:
            return _ok(
                {
                    "total_count": 2,
                    "check_runs": [
                        _check_run(1, long_a, "completed", "success"),
                        _check_run(2, long_b, "completed", "failure"),
                    ],
                }
            )
        return _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})

    result = watch_ci(
        home,
        scope,
        client=StubGitHubClient(handler, contexts=(long_a, long_b)),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )

    assert result.outcome is WatchOutcome.FAILED
    assert len(result.checks) == 2
    assert len({c.key for c in result.checks}) == 2
    assert all(c.key.isprintable() and len(c.key.encode("utf-8")) <= 128 for c in result.checks)


def test_parse_gh_http_response_strips_sensitive_headers_and_handles_100_continue() -> None:
    raw = (
        "HTTP/1.1 100 Continue\r\n\r\n"
        "HTTP/2 200\r\n"
        "Authorization: Bearer ghp_secret_canary_value\r\n"
        "Set-Cookie: session=secret_cookie\r\n"
        'Link: <https://api.github.com/p2>; rel="next"\r\n'
        "X-RateLimit-Remaining: 4999\r\n"
        "\r\n"
        '{"ok":true}'
    )
    resp = parse_gh_http_response(raw)
    assert resp.status == 200
    assert resp.body == {"ok": True}
    assert set(resp.headers) == {"link", "x-ratelimit-remaining"}
    assert "secret" not in repr(resp)


def test_gh_api_client_never_leaks_stderr_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "ghp_super_secret_token_canary_1234567890"

    def fake_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["gh"], returncode=1, stdout="", stderr=f"auth failed: {secret}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    resp = GhApiClient().get("repos/owner/repo/pulls/1", timeout=10.0)
    assert resp.status == 0
    assert resp.error == "github transport error (gh exit 1)"
    assert secret not in repr(resp)


def test_watch_ci_closed_pr_with_no_checks_and_canceled_check_and_non_rate_limit_403(
    tmp_path: Path,
) -> None:
    home = _make_home(tmp_path)
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)
    clock = FakeClock()

    # Rejects out-of-bound intervals directly at the Python API too.
    with pytest.raises(ValueError, match="poll_seconds"):
        watch_ci(home, scope, client=StubGitHubClient(lambda *_: _ok({})), poll_seconds=59.0)
    with pytest.raises(ValueError, match="rate_limit_seconds"):
        watch_ci(home, scope, client=StubGitHubClient(lambda *_: _ok({})), rate_limit_seconds=299.0)
    with pytest.raises(ValueError, match="deadline_minutes"):
        watch_ci(home, scope, client=StubGitHubClient(lambda *_: _ok({})), deadline_minutes=0.0)

    # Non-rate-limit 403 fails honestly without sleeping.
    forbidden = watch_ci(
        home,
        scope,
        client=StubGitHubClient(lambda *_: GitHubResponse(403, {}, {"message": "Resource not accessible"})),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert forbidden.outcome is WatchOutcome.INCOMPLETE
    assert forbidden.exit_code == EXIT_INCOMPLETE
    assert clock.sleeps == []

    # Closed PR with no checks exits CLOSED (not PASSED).
    closed = watch_ci(
        home,
        scope,
        client=StubGitHubClient(
            lambda ep, _n: _ok(_pr_body(HEAD_A, state="closed"))
            if ep.endswith(f"/pulls/{PR}")
            else _ok({"total_count": 0, "check_runs": []})
            if "/check-runs" in ep
            else _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})
        ),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert closed.outcome is WatchOutcome.CLOSED
    assert closed.exit_code == EXIT_FAILED

    # Canceled check exits CANCELED (EXIT_FAILED); legacy "error" maps to FAILED.
    canceled = watch_ci(
        home,
        scope,
        client=StubGitHubClient(
            lambda ep, _n: _ok(_pr_body(HEAD_A))
            if ep.endswith(f"/pulls/{PR}")
            else _ok({"total_count": 1, "check_runs": [_check_run(30, "ruff", "completed", "cancelled")]})
            if "/check-runs" in ep
            else _ok({"sha": HEAD_A, "total_count": 0, "statuses": []})
        ),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert canceled.outcome is WatchOutcome.CANCELED
    assert canceled.exit_code == EXIT_FAILED

    legacy_err = watch_ci(
        home,
        scope,
        client=StubGitHubClient(
            lambda ep, _n: _ok(_pr_body(HEAD_A))
            if ep.endswith(f"/pulls/{PR}")
            else _ok({"total_count": 0, "check_runs": []})
            if "/check-runs" in ep
            else _ok({"sha": HEAD_A, "total_count": 1, "statuses": [_status_item(200, "ci/ext", "error")]})
        ),
        deadline_minutes=1,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        wall_time=clock.wall_time,
    )
    assert legacy_err.outcome is WatchOutcome.TIMEOUT
    assert legacy_err.exit_code == EXIT_TIMEOUT
    assert any(c == CiCheck("status:ci/ext", 200, CiCheckState.FAILED) for c in legacy_err.checks)


def test_cli_fleet_watch_ci_validations_ownership_and_typed_json_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = _make_home(tmp_path, handle="root:999")
    monkeypatch.setenv("ZETA_HOME", str(home))

    # Rejects poll < 60s, rate-limit < 300s, and non-positive PR at parse time.
    for argv in (
        ["fleet", "watch-ci", "--repo", REPO, "--pr", str(PR), "--root", "root", "--child", "root:1", "--head", HEAD_A, "--poll-seconds", "59"],
        ["fleet", "watch-ci", "--repo", REPO, "--pr", str(PR), "--root", "root", "--child", "root:1", "--head", HEAD_A, "--rate-limit-seconds", "299"],
        ["fleet", "watch-ci", "--repo", REPO, "--pr", "0", "--root", "root", "--child", "root:1", "--head", HEAD_A],
    ):
        with pytest.raises(SystemExit) as caught:
            cli.main(argv)
        assert caught.value.code == EXIT_USAGE
        capsys.readouterr()

    # Rejects disallowed root flag cleanly.
    status = cli.main(
        [
            "--provider",
            "openai",
            "fleet",
            "watch-ci",
            "--repo",
            REPO,
            "--pr",
            str(PR),
            "--root",
            "root",
            "--child",
            "root:1",
            "--head",
            HEAD_A,
        ]
    )
    assert status == EXIT_USAGE
    assert "root flag --provider" in capsys.readouterr().err

    # Rejects mismatched child handle before calling GitHub.
    status = cli.main(
        [
            "fleet",
            "watch-ci",
            "--repo",
            REPO,
            "--pr",
            str(PR),
            "--root",
            "root",
            "--child",
            "root:1",
            "--head",
            HEAD_A,
        ]
    )
    assert status == EXIT_USAGE
    assert "does not own" in capsys.readouterr().err

    # Valid run prints typed JSON summary on stdout, never bare status lines.
    _make_home(tmp_path, handle="root:1")
    scope = CiScope("root", "root:1", REPO, PR, HEAD_A)

    def stub_watch(called_home: Path, called_scope: CiScope, **_kwargs: Any) -> watch_mod.WatchResult:
        assert called_home == home
        assert called_scope == scope
        return watch_mod.WatchResult(
            outcome=WatchOutcome.PASSED,
            exit_code=EXIT_PASSED,
            scope=called_scope,
            observed_head=HEAD_A,
            generation=1,
            publish_result=CiPublishResult.CURRENT,
            checks=(CiCheck("check:ruff", 10, CiCheckState.PASSED),),
            polls=1,
        )

    monkeypatch.setattr(watch_mod, "watch_ci", stub_watch)
    status = cli.main(
        [
            "fleet",
            "watch-ci",
            "--repo",
            REPO,
            "--pr",
            str(PR),
            "--root",
            "root",
            "--child",
            "root:1",
            "--head",
            HEAD_A,
        ]
    )
    assert status == EXIT_PASSED
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["schema"] == "zeta.fleet_watch_ci_v1"
    assert payload["outcome"] == "passed"
    assert payload["repo"] == "owner/repo"
    assert payload["pr"] == PR
    assert payload["expected_head"] == HEAD_A
    assert payload["observed_head"] == HEAD_A
    assert payload["checks"] == {"by_state": {"passed": 1}, "total": 1}

    # Duplicate watcher maps to EXIT_DUPLICATE cleanly.
    def stub_dup(*_args: Any, **_kwargs: Any) -> watch_mod.WatchResult:
        raise DuplicateWatcherError("another watch-ci is already active for owner/repo#42")

    monkeypatch.setattr(watch_mod, "watch_ci", stub_dup)
    status = cli.main(
        [
            "fleet",
            "watch-ci",
            "--repo",
            REPO,
            "--pr",
            str(PR),
            "--root",
            "root",
            "--child",
            "root:1",
            "--head",
            HEAD_A,
        ]
    )
    assert status == EXIT_DUPLICATE
    assert "already active" in capsys.readouterr().err

    # Shell completion scripts include the new CLI surface.
    for shell in ("zsh", "bash"):
        script = completion_script(shell)
        for token in ("fleet", "watch-ci", "--repo", "--pr", "--root", "--child", "--head", "--poll-seconds", "--rate-limit-seconds", "--deadline-minutes"):
            assert token in script
