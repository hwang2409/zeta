"""Decisive GitHub evidence for a watch, independent of its owner and delivery.

The caller supplies a REST reader bound to the watch's verified grant and repo.
No result means there is no decisive observation. Transport errors (including
rate limiting) propagate to the batch owner, not to the delivery queue.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

_SHA = re.compile(r"[0-9a-f]{40}")
_REPO = re.compile(r"[a-z0-9][a-z0-9-]{0,38}/[a-z0-9_.-]{1,100}", re.IGNORECASE | re.ASCII)
_CONCLUSIONS = frozenset({
    "action_required", "cancelled", "failure", "neutral", "skipped", "stale",
    "startup_failure", "success", "timed_out",
})
_ACCEPTED = frozenset({"success", "neutral", "skipped"})
_STATUS_STATES = frozenset({"error", "failure", "pending", "success"})
_PAGE = 100
_MAX_PAGES = 4


class EvidenceUnavailable(ValueError):
    """Missing, inaccessible, inconsistent or oversized evidence is not terminal."""


class RequiredContextsUnknown(EvidenceUnavailable):
    """Status only: the complete pinned-PR required policy cannot be established."""

    status = "required_contexts_unknown"


def _int(value: object) -> int:
    if type(value) is not int or not 0 < value < 2**63:
        raise EvidenceUnavailable("invalid positive identifier")
    return value


def _text(value: object, limit: int = 256) -> str:
    if type(value) is not str or not value or len(value.encode("utf-8")) > limit or not value.isprintable():
        raise EvidenceUnavailable("invalid evidence text")
    return value


def _sha(value: object) -> str:
    if type(value) is not str or _SHA.fullmatch(value) is None:
        raise EvidenceUnavailable("invalid commit SHA")
    return value


def _object(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceUnavailable("invalid evidence object")
    return value


def _list(value: object) -> list[Mapping[str, Any]]:
    if type(value) is not list:
        raise EvidenceUnavailable("invalid evidence list")
    return [_object(row) for row in value]


def _repo(value: object) -> str:
    if type(value) is not str or _REPO.fullmatch(value) is None or value.split("/")[1] in {".", ".."}:
        raise EvidenceUnavailable("invalid repository identity")
    return value.lower()


@dataclass(frozen=True, slots=True)
class RunAttempt:
    repo: str
    run_id: int
    attempt: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "repo", _repo(self.repo))
        _int(self.run_id)
        _int(self.attempt)


@dataclass(frozen=True, slots=True)
class PullRequestChecks:
    repo: str
    pr: int
    head: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "repo", _repo(self.repo))
        _int(self.pr)
        _sha(self.head)


# `None` is a 404, not proof that a policy or resource does not exist. No other
# error status may be passed in place of a response. The reader bounds request
# deadlines and body bytes and must not follow redirects outside the bound repo.
ReadREST = Callable[[str], object]


class _RepoEvidence:
    def __init__(self, repo: str, read: ReadREST) -> None:
        self.repo = repo
        self.prefix = f"/repos/{repo}"
        self.read = read

    def get(self, path: str) -> object:
        return self.read(self.prefix + path)

    def pages(self, path: str, *, key: str | None = None) -> list[Mapping[str, Any]]:
        records: list[Mapping[str, Any]] = []
        total: int | None = None
        joiner = "&" if "?" in path else "?"
        for page in range(1, _MAX_PAGES + 1):
            raw = self.get(f"{path}{joiner}per_page={_PAGE}&page={page}")
            if key is not None:
                envelope = _object(raw)
                count = envelope.get("total_count")
                if type(count) is not int or not 0 <= count <= _PAGE * _MAX_PAGES:
                    raise EvidenceUnavailable("evidence page bound")
                if total is not None and total != count:
                    raise EvidenceUnavailable("evidence pagination drift")
                total = count
                raw = envelope.get(key)
            rows = _list(raw)
            records.extend(rows)
            if len(rows) > _PAGE or total is not None and len(records) > total:
                raise EvidenceUnavailable("evidence pagination mismatch")
            if total is not None and len(records) == total or total is None and len(rows) < _PAGE:
                return records
            if len(rows) < _PAGE:
                raise EvidenceUnavailable("evidence page missing")
        raise EvidenceUnavailable("evidence page bound")

    def attempt_identity(self, spec: RunAttempt) -> Mapping[str, Any]:
        row = _object(self.get(f"/actions/runs/{spec.run_id}/attempts/{spec.attempt}"))
        if _int(row.get("id")) != spec.run_id or _int(row.get("run_attempt")) != spec.attempt:
            raise EvidenceUnavailable("workflow run identity mismatch")
        if _repo(_object(row.get("repository")).get("full_name")) != spec.repo:
            raise EvidenceUnavailable("workflow repository identity mismatch")
        _sha(row.get("head_sha"))
        return row

    def run_attempt(self, spec: RunAttempt) -> dict[str, Any] | None:
        path = f"/actions/runs/{spec.run_id}/attempts/{spec.attempt}"

        def read_run() -> tuple[str, str, str] | None:
            row = self.attempt_identity(spec)
            if row.get("status") != "completed":
                return None
            conclusion = row.get("conclusion")
            if not isinstance(conclusion, str) or conclusion not in _CONCLUSIONS:
                raise EvidenceUnavailable("workflow conclusion unavailable")
            return _sha(row.get("head_sha")), conclusion, _text(row.get("updated_at"), 64)

        run = read_run()
        if run is None:
            return None
        head, conclusion, _ = run
        jobs = []
        seen: set[int] = set()
        for row in self.pages(f"{path}/jobs", key="jobs"):
            job_id = _int(row.get("id"))
            if (job_id in seen or _int(row.get("run_id")) != spec.run_id
                or ("run_attempt" in row and _int(row["run_attempt"]) != spec.attempt)
                or _sha(row.get("head_sha")) != head or row.get("status") != "completed"):
                return None
            job_conclusion = row.get("conclusion")
            if not isinstance(job_conclusion, str) or job_conclusion not in _CONCLUSIONS:
                return None
            seen.add(job_id)
            jobs.append({"job_id": job_id, "name": _text(row.get("name")), "conclusion": job_conclusion})
        if read_run() != run or len(jobs) > 40:
            return None
        return {
            "selector": "gh_run", "repo": spec.repo, "run_id": spec.run_id,
            "attempt": spec.attempt, "head_sha": head, "conclusion": conclusion,
            "jobs": sorted(jobs, key=lambda job: job["job_id"]),
            "first_failing_test": "unavailable" if conclusion == "failure" else "not_applicable",
        }


def collect_run_attempt(spec: RunAttempt, read: ReadREST) -> dict[str, Any] | None:
    """Read only the named attempt; never substitute the workflow's latest run."""
    try:
        return _RepoEvidence(spec.repo, read).run_attempt(spec)
    except EvidenceUnavailable:
        return None


@dataclass(frozen=True, slots=True)
class _Pull:
    state: str
    head: str
    base: str
    base_sha: str
    test_merge: str | None
    merged: bool
    mergeable: bool | None


@dataclass(frozen=True, slots=True, order=True)
class _Requirement:
    name: str
    app_id: int


def _read_pull(repo: _RepoEvidence, number: int) -> _Pull:
    raw = _object(repo.get(f"/pulls/{number}"))
    if _int(raw.get("number")) != number:
        raise EvidenceUnavailable("pull request identity mismatch")
    base = _object(raw.get("base"))
    if _repo(_object(base.get("repo")).get("full_name")) != repo.repo:
        raise EvidenceUnavailable("pull request base repository mismatch")
    state, mergeable, merged = raw.get("state"), raw.get("mergeable"), raw.get("merged")
    if state not in ("open", "closed") or type(merged) is not bool or type(mergeable) not in (bool, type(None)):
        raise EvidenceUnavailable("pull request state unavailable")
    return _Pull(
        state, _sha(_object(raw.get("head")).get("sha")), _text(base.get("ref")),
        _sha(base.get("sha")), None if raw.get("merge_commit_sha") is None else _sha(raw["merge_commit_sha"]),
        merged, mergeable,
    )


def _requires_status(row: Mapping[str, Any], name_key: str, app_key: str) -> _Requirement:
    name, app = _text(row.get(name_key)), row.get(app_key)
    return _Requirement(name, 0 if app is None or type(app) is int and app == -1 else _int(app))


# These known rule types do not add a check, status or workflow requirement.
_NON_CHECK_RULES = frozenset({
    "creation", "update", "deletion", "required_linear_history", "required_signatures",
    "pull_request", "non_fast_forward", "commit_message_pattern", "commit_author_email_pattern",
    "committer_email_pattern", "branch_name_pattern", "tag_name_pattern", "file_path_restriction",
    "max_file_path_length", "file_extension_restriction", "max_file_size",
})


@dataclass(frozen=True, slots=True)
class _Policy:
    required: tuple[_Requirement, ...]
    strict: bool
    snapshot: object


def _policy(repo: _RepoEvidence, pull: _Pull) -> _Policy:
    branch = quote(pull.base, safe="")
    try:
        branch_row = _object(repo.get(f"/branches/{branch}"))
        if branch_row.get("name") != pull.base or _sha(_object(branch_row.get("commit")).get("sha")) != pull.base_sha:
            raise EvidenceUnavailable("base ref moved")
        # Only an authoritative classic 200 can complete this half of policy.
        # A branch summary, empty active rules, or 404 cannot prove absence.
        classic = _object(repo.get(f"/branches/{branch}/protection/required_status_checks"))
        strict = classic.get("strict")
        contexts = classic.get("contexts")
        if type(strict) is not bool or type(contexts) is not list:
            raise EvidenceUnavailable("incomplete classic policy")
        names = {_text(name) for name in contexts}
        checks = _list(classic.get("checks"))
        if any("app_id" not in row for row in checks):
            raise EvidenceUnavailable("missing classic source binding")
        classic_checks = tuple(sorted({_requires_status(row, "context", "app_id") for row in checks}))
        if {row.name for row in classic_checks} != names:
            raise EvidenceUnavailable("inconsistent classic source bindings")
        required = set(classic_checks)
        # GitHub.com documents effective active rules at every applicable
        # level. Keep their provenance in the comparison between samples.
        observed = set()
        effective_strict = strict
        for rule in repo.pages(f"/rules/branches/{branch}"):
            kind = _text(rule.get("type"))
            source = rule.get("ruleset_source_type")
            if source not in ("Repository", "Organization", "Enterprise"):
                raise EvidenceUnavailable("unproved effective ruleset source")
            provenance = _int(rule.get("ruleset_id")), source, _text(rule.get("ruleset_source")), kind
            flag = create_exemption = False
            checks_from_rule = ()
            if kind == "required_status_checks":
                params = _object(rule.get("parameters"))
                if params.keys() - {"strict_required_status_checks_policy", "required_status_checks", "do_not_enforce_on_create"}:
                    raise EvidenceUnavailable("unknown required-check policy parameter")
                flag = params.get("strict_required_status_checks_policy")
                create_exemption = params.get("do_not_enforce_on_create", False)
                if type(flag) is not bool or type(create_exemption) is not bool:
                    raise EvidenceUnavailable("incomplete ruleset policy")
                checks_from_rule = tuple(sorted({
                    _requires_status(row, "context", "integration_id")
                    for row in _list(params.get("required_status_checks"))
                }))
                required.update(checks_from_rule)
                effective_strict = effective_strict or flag
            elif kind not in _NON_CHECK_RULES:
                raise EvidenceUnavailable("unsupported effective branch rule")
            snapshot = (*provenance, flag, create_exemption, checks_from_rule)
            if snapshot in observed:
                raise EvidenceUnavailable("duplicate ruleset page evidence")
            observed.add(snapshot)
        if not required or len(required) > 40:
            raise EvidenceUnavailable("no bounded decisive required-check policy")
        return _Policy(tuple(sorted(required)), effective_strict, (strict, classic_checks, frozenset(observed)))
    except EvidenceUnavailable:
        raise RequiredContextsUnknown("required contexts are unknown") from None


def _check_rows(repo: _RepoEvidence, sha: str, names: set[str]) -> list[dict[str, Any]]:
    runs: dict[tuple[str, int], list[dict[str, Any]]] = {}
    seen_ids: set[int] = set()
    for row in repo.pages(f"/commits/{sha}/check-runs?filter=all", key="check_runs"):
        name = _text(row.get("name"))
        if name not in names:
            continue
        if _sha(row.get("head_sha")) != sha:
            raise EvidenceUnavailable("check commit mismatch")
        check_id = _int(row.get("id"))
        if check_id in seen_ids:
            raise EvidenceUnavailable("duplicate check id")
        seen_ids.add(check_id)
        app = _int(_object(row.get("app")).get("id"))
        suite_id = _int(_object(row.get("check_suite")).get("id"))
        status = _text(row.get("status"), 48)
        conclusion = row.get("conclusion") if status == "completed" else None
        if status == "completed" and (not isinstance(conclusion, str) or conclusion not in _CONCLUSIONS):
            raise EvidenceUnavailable("check conclusion unavailable")
        runs.setdefault((name, app), []).append({
            "kind": "check", "name": name, "app_id": app, "id": check_id,
            "suite_id": suite_id, "conclusion": conclusion, "status": status,
        })
    checks: dict[tuple[str, int], dict[str, Any]] = {}
    for key, entries in runs.items():
        latest = max(entries, key=lambda entry: entry["id"])
        conclusions = {entry["conclusion"] for entry in entries}
        if len(conclusions) != 1 or None in conclusions:
            latest = {**latest, "conclusion": None}
        checks[key] = latest
    statuses: dict[str, dict[str, Any]] = {}
    for row in repo.pages(f"/commits/{sha}/statuses"):
        name = _text(row.get("context"))
        if name not in names:
            continue
        # GitHub orders commit statuses most recent first for a context.
        if name in statuses:
            continue
        state = _text(row.get("state"), 48)
        if state not in _STATUS_STATES:
            raise EvidenceUnavailable("unrecognized commit status")
        statuses[name] = {
            "kind": "status", "name": name, "id": _int(row.get("id")),
            "creator_id": _int(_object(row.get("creator")).get("id")),
            "conclusion": None if state == "pending" else state,
        }
    return [checks[key] for key in sorted(checks)] + [statuses[key] for key in sorted(statuses)]


def _required_rows(requirements: tuple[_Requirement, ...], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for req in requirements:
        matched = [
            row for row in rows
            if row["name"] == req.name and (not req.app_id or row.get("app_id") == req.app_id)
        ]
        if (not req.app_id and sum(row["kind"] == "check" for row in matched) > 1
            or req.app_id and any(row["name"] == req.name and row["kind"] == "status" for row in rows)):
            # Commit status payloads identify the creator, not its App id.
            raise RequiredContextsUnknown("required source cannot be established")
        if not matched:
            raise EvidenceUnavailable("required evidence has not been observed")
        for row in matched:
            result[row["kind"], row["id"]] = row
    return list(result.values())


def _pr_sample(
    repo: _RepoEvidence, pull: _Pull, required: tuple[_Requirement, ...], strict: bool,
) -> tuple[str, list[dict[str, Any]]]:
    names = {r.name for r in required}
    if pull.mergeable is None:
        raise EvidenceUnavailable("GitHub has not evaluated the test merge")
    evaluated = pull.head
    rows: list[dict[str, Any]] = []
    if pull.mergeable:
        if pull.test_merge is None:
            raise EvidenceUnavailable("test merge commit unavailable")
        merge = _object(repo.get(f"/commits/{pull.test_merge}"))
        if (_sha(merge.get("sha")) != pull.test_merge or
            [_sha(row.get("sha")) for row in _list(merge.get("parents"))] != [pull.base_sha, pull.head]):
            raise EvidenceUnavailable("stale test merge")
        rows = _check_rows(repo, pull.test_merge, names)
        if rows:
            evaluated = pull.test_merge
    if evaluated == pull.head:
        if strict:
            compare = _object(repo.get(f"/compare/{pull.base_sha}...{pull.head}"))
            if _sha(_object(compare.get("merge_base_commit")).get("sha")) != pull.base_sha:
                raise EvidenceUnavailable("strict base is not covered")
        rows = _check_rows(repo, pull.head, names)
    decisive = _required_rows(required, rows)
    if len(decisive) > 40 or any(row["conclusion"] is None for row in decisive):
        raise EvidenceUnavailable("required conclusions are not decisive")
    return evaluated, decisive


def collect_pr_checks(spec: PullRequestChecks, read: ReadREST) -> dict[str, Any] | None:
    """Return terminal facts, None for no decision, or raise RequiredContextsUnknown."""
    repo = _RepoEvidence(spec.repo, read)
    try:
        pull = _read_pull(repo, spec.pr)
        result = {
            "selector": "pr_checks", "repo": spec.repo, "pr": spec.pr,
            "head_sha": spec.head, "observed_head_sha": pull.head, "base_ref": pull.base,
            "base_sha": pull.base_sha,
        }
        if pull.state != "open" or pull.head != spec.head:
            return None
        policy = _policy(repo, pull)
        sample = _pr_sample(repo, pull, policy.required, policy.strict)
        if _read_pull(repo, spec.pr) != pull:
            return None
        if _policy(repo, pull) != policy:
            raise RequiredContextsUnknown("required contexts changed during collection")
        if _pr_sample(repo, pull, policy.required, policy.strict) != sample or _read_pull(repo, spec.pr) != pull:
            return None
        sha, rows = sample
        return {
            **result, "evaluated_sha": sha, "required": rows,
            "state": "checks_passed" if all(row["conclusion"] in _ACCEPTED for row in rows) else "checks_failed",
        }
    except RequiredContextsUnknown:
        raise
    except EvidenceUnavailable:
        return None


def verify_selector(
    spec: RunAttempt | PullRequestChecks, read: ReadREST, result: Mapping[str, Any] | None,
) -> None:
    """Prove current access to this selector, not just the repository."""
    repo = _RepoEvidence(spec.repo, read)
    if isinstance(spec, RunAttempt):
        attempt = repo.attempt_identity(spec)
        if result is not None and attempt["head_sha"] != result.get("head_sha"):
            raise EvidenceUnavailable("workflow result head changed")
    elif result is not None:
        if collect_pr_checks(spec, read) != result:
            raise EvidenceUnavailable("pinned pull request result changed")
    else:
        pull = _read_pull(repo, spec.pr)
        if pull.state != "open" or pull.head != spec.head:
            raise EvidenceUnavailable("pinned pull request is unavailable")
        _policy(repo, pull)
        if _read_pull(repo, spec.pr) != pull:
            raise EvidenceUnavailable("pinned pull request changed")
