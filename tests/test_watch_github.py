"""Scripted REST data exercises the terminal evidence decision, not live credentials."""
from __future__ import annotations

from copy import deepcopy
from urllib.parse import urlsplit

import pytest

from zeta.watch.github import (
    PullRequestChecks,
    RequiredContextsUnknown,
    RunAttempt,
    collect_pr_checks,
    collect_run_attempt,
)

HEAD = "a" * 40
BASE = "b" * 40
MERGE = "c" * 40
REPO = "hwang2409/zeta"
PREFIX = f"/repos/{REPO}"
RUN = "/actions/runs/7/attempts/2"


class ScriptedREST:
    def __init__(self, data):
        self.data = data
        self.calls = []

    def __call__(self, request):
        self.calls.append(request)
        path = urlsplit(request).path.removeprefix(PREFIX)
        response = self.data[path]
        return deepcopy(response() if callable(response) else response)


def run_record(**changes):
    return {
        "id": 7, "run_attempt": 2, "status": "completed", "conclusion": "failure",
        "head_sha": HEAD, "repository": {"full_name": REPO},
        "updated_at": "2027-01-01T00:00:00Z", **changes,
    }


def job_record(**changes):
    return {
        "id": 725, "run_id": 7, "run_attempt": 2, "head_sha": HEAD,
        "status": "completed", "conclusion": "failure", "name": "pytest", **changes,
    }


@pytest.mark.parametrize("job_attempt", [1, 2])
def test_exact_run_attempt_does_not_reuse_a_job_from_another_attempt(job_attempt):
    read = ScriptedREST({RUN: run_record(), f"{RUN}/jobs": {
        "total_count": 1, "jobs": [job_record(run_attempt=job_attempt)],
    }})
    result = collect_run_attempt(RunAttempt(REPO, 7, 2), read)
    if job_attempt != 2:
        assert result is None
    else:
        assert result is not None
        assert result["attempt"] == 2
        assert result["head_sha"] == HEAD
        assert result["conclusion"] == "failure"
        assert result["jobs"] == [{"job_id": 725, "name": "pytest", "conclusion": "failure"}]
        assert result["first_failing_test"] == "unavailable"
    assert all(call.startswith(f"{PREFIX}{RUN}") for call in read.calls)


def test_incomplete_attempt_does_not_fetch_jobs_or_return_a_result():
    read = ScriptedREST({RUN: run_record(status="in_progress", conclusion=None)})
    assert collect_run_attempt(RunAttempt(REPO, 7, 2), read) is None
    assert read.calls == [f"{PREFIX}{RUN}"]


def pr_record(**changes):
    return {
        "number": 23, "state": "open", "merged": False, "mergeable": True,
        "head": {"sha": HEAD}, "base": {"ref": "main", "repo": {"full_name": REPO}, "sha": BASE},
        "merge_commit_sha": MERGE, **changes,
    }


def check_record(sha, **changes):
    return {
        "id": 41, "head_sha": sha, "name": "test", "app": {"id": 66},
        "check_suite": {"id": 51}, "status": "completed", "conclusion": "success", **changes,
    }


def checks(*checks):
    return {"check_runs": list(checks), "total_count": len(checks)}


def pr_responses():
    return {
        "/pulls/23": pr_record(),
        "/branches/main": {"name": "main", "commit": {"sha": BASE}},
        "/branches/main/protection/required_status_checks": {
            "strict": False, "contexts": ["test"], "checks": [{"context": "test", "app_id": 66}],
        },
        "/rules/branches/main": [{
            "type": "required_status_checks", "ruleset_id": 35, "ruleset_source_type": "Organization",
            "ruleset_source": "hwang2409", "parameters": {
                "strict_required_status_checks_policy": True,
                "required_status_checks": [{"context": "test", "integration_id": 66}],
            },
        }],
        f"/commits/{MERGE}": {"sha": MERGE, "parents": [{"sha": BASE}, {"sha": HEAD}]},
        f"/commits/{MERGE}/check-runs": checks(check_record(MERGE, conclusion="neutral")),
        f"/commits/{MERGE}/statuses": [],
    }


def test_complete_policy_records_the_evaluated_merge_commit_and_actual_conclusion():
    result = collect_pr_checks(PullRequestChecks(REPO, 23, HEAD), ScriptedREST(pr_responses()))
    assert result is not None
    assert result["head_sha"] == HEAD and result["evaluated_sha"] == MERGE
    assert result["state"] == "checks_passed"
    assert [(row["kind"], row["app_id"], row["conclusion"]) for row in result["required"]] == [
        ("check", 66, "neutral"),
    ]


@pytest.mark.parametrize("change", ["wrong_app", "status_collision", "queued", "base_drift", "policy_drift", "attempt_drift"])
def test_pinned_pr_cannot_settle_on_ambiguous_or_drifting_evidence(change):
    data = pr_responses()
    check_path = f"/commits/{MERGE}/check-runs"
    if change == "wrong_app":
        data[check_path] = checks(check_record(MERGE, app={"id": 91}))
    elif change == "status_collision":
        data[f"/commits/{MERGE}/statuses"] = [{
            "context": "test", "id": 82, "state": "success", "creator": {"id": 66},
        }]
    elif change == "queued":
        data[check_path] = checks(check_record(MERGE), check_record(MERGE, id=42, status="queued", conclusion=None))
    elif change == "base_drift":
        pulls = iter((pr_record(), pr_record(base={"ref": "main", "repo": {"full_name": REPO}, "sha": "d" * 40})))
        data["/pulls/23"] = lambda: next(pulls)
    elif change == "policy_drift":
        rule = deepcopy(data["/rules/branches/main"][0])
        rule["ruleset_id"] += 1
        rules = iter((data["/rules/branches/main"], [rule]))
        data["/rules/branches/main"] = lambda: next(rules)
    elif change == "attempt_drift":
        runs = iter((data[check_path], checks(check_record(MERGE, id=42))))
        data[check_path] = lambda: next(runs)
    if change in {"status_collision", "policy_drift"}:
        with pytest.raises(RequiredContextsUnknown):
            collect_pr_checks(PullRequestChecks(REPO, 23, HEAD), ScriptedREST(data))
    else:
        assert collect_pr_checks(PullRequestChecks(REPO, 23, HEAD), ScriptedREST(data)) is None


@pytest.mark.parametrize("invalid", ["unknown_rule", "missing_classic_sources", "unproved_inheritance"])
def test_unproved_policy_never_emits_a_terminal_result(invalid):
    data = pr_responses()
    if invalid == "unknown_rule":
        data["/rules/branches/main"][0]["type"] = "unrecognized_policy"
    elif invalid == "unproved_inheritance":
        del data["/rules/branches/main"][0]["ruleset_source_type"]
    else:
        del data["/branches/main/protection/required_status_checks"]["checks"]
    read = ScriptedREST(data)
    with pytest.raises(RequiredContextsUnknown):
        collect_pr_checks(PullRequestChecks(REPO, 23, HEAD), read)
    assert all("/check-runs" not in path for path in read.calls)


def test_new_pr_head_cannot_substitute_for_the_pinned_head():
    data = pr_responses()
    data["/pulls/23"] = pr_record(head={"sha": "d" * 40})
    read = ScriptedREST(data)
    assert collect_pr_checks(PullRequestChecks(REPO, 23, HEAD), read) is None
    assert read.calls == [f"{PREFIX}/pulls/23"]


@pytest.mark.parametrize("case", [
    "failure_hidden_by_higher_id_success",
    "success_hidden_by_higher_id_failure",
    "in_progress_hidden_by_higher_id_success",
    "different_accepted_conclusions",
    "rerun_in_one_suite_conflicts_with_other_suite",
    "in_progress_earlier_run_same_suite",
    "same_suite_failure_then_success",
    "same_suite_success_then_failure",
])
def test_conflicting_same_app_check_runs_return_non_decisive(case):
    data = pr_responses()
    check_path = f"/commits/{MERGE}/check-runs"
    if case == "failure_hidden_by_higher_id_success":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="failure"),
            check_record(MERGE, id=42, check_suite={"id": 52}, conclusion="success"),
        )
    elif case == "success_hidden_by_higher_id_failure":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="success"),
            check_record(MERGE, id=42, check_suite={"id": 52}, conclusion="failure"),
        )
    elif case == "in_progress_hidden_by_higher_id_success":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, status="in_progress", conclusion=None),
            check_record(MERGE, id=42, check_suite={"id": 52}, conclusion="success"),
        )
    elif case == "different_accepted_conclusions":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="neutral"),
            check_record(MERGE, id=42, check_suite={"id": 52}, conclusion="success"),
        )
    elif case == "rerun_in_one_suite_conflicts_with_other_suite":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="failure"),
            check_record(MERGE, id=42, check_suite={"id": 52}, conclusion="failure"),
            check_record(MERGE, id=43, check_suite={"id": 51}, conclusion="success"),
        )
    elif case == "in_progress_earlier_run_same_suite":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, status="in_progress", conclusion=None),
            check_record(MERGE, id=42, check_suite={"id": 51}, conclusion="success"),
        )
    elif case == "same_suite_failure_then_success":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="failure"),
            check_record(MERGE, id=42, check_suite={"id": 51}, conclusion="success"),
        )
    else:
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="success"),
            check_record(MERGE, id=42, check_suite={"id": 51}, conclusion="failure"),
        )
    assert collect_pr_checks(PullRequestChecks(REPO, 23, HEAD), ScriptedREST(data)) is None


@pytest.mark.parametrize("case", ["agreeing_same_suite", "agreeing_suites", "unrelated_app_conflict_ignored"])
def test_agreeing_duplicate_check_runs_remain_decisive(case):
    data = pr_responses()
    check_path = f"/commits/{MERGE}/check-runs"
    if case == "agreeing_same_suite":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="success"),
            check_record(MERGE, id=42, check_suite={"id": 51}, conclusion="success"),
        )
    elif case == "agreeing_suites":
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="success"),
            check_record(MERGE, id=42, check_suite={"id": 52}, conclusion="success"),
        )
    else:
        data[check_path] = checks(
            check_record(MERGE, id=41, check_suite={"id": 51}, conclusion="success"),
            check_record(MERGE, id=51, app={"id": 99}, check_suite={"id": 61}, conclusion="failure"),
            check_record(MERGE, id=52, app={"id": 99}, check_suite={"id": 62}, conclusion="success"),
        )
    result = collect_pr_checks(PullRequestChecks(REPO, 23, HEAD), ScriptedREST(data))
    assert result is not None
    assert result["state"] == "checks_passed"
    assert [(row["app_id"], row["conclusion"]) for row in result["required"]] == [(66, "success")]
