"""Normal pre-merge CI producer for ``zeta fleet watch-ci``.

Fetches PR head, check runs, and legacy commit statuses via the existing ``gh``
CLI (no new credentials) and publishes bounded, provenance-scoped snapshots
through ``zeta.fleet_board`` (``CiScope``, ``reserve_ci``, ``publish_ci``).
The merge gate remains the sole merge authority.
"""

from __future__ import annotations

import email.utils
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol
from urllib.parse import urlsplit

from .._ci_facts import (
    MACOS_CHECK,
    MACOS_SHARD_PREFIX,
    REQUIRED_CHECKS_PATH,
    check_outcome,
    latest_check_runs,
    required_contexts,
)
from ..core import session_files
from ..core.session import read_session_metadata
from ..core.store._child_runs import child_run_segments
from . import (
    MAX_CI_CHECKS,
    CiCheck,
    CiCheckState,
    CiObservation,
    CiPublishResult,
    CiScope,
    CiSnapshot,
    publish_ci,
    read_ci,
    reserve_ci,
)
from ._ci import CiCheckOrderError

MIN_POLL_SECONDS: Final[float] = 60.0
MIN_RATE_LIMIT_SECONDS: Final[float] = 300.0
DEFAULT_DEADLINE_MINUTES: Final[float] = 60.0
MAX_DEADLINE_MINUTES: Final[float] = 240.0
MAX_PAGES: Final[int] = 10
PER_PAGE: Final[int] = 100
CHECK_RUN_PREFIX: Final[str] = "check:"
LEGACY_STATUS_PREFIX: Final[str] = "status:"

EXIT_PASSED: Final[int] = 0
EXIT_FAILED: Final[int] = 1
EXIT_USAGE: Final[int] = 2
EXIT_SUPERSEDED: Final[int] = 3
EXIT_INCOMPLETE: Final[int] = 4
EXIT_TIMEOUT: Final[int] = 5
EXIT_DUPLICATE: Final[int] = 6

_MAX_ID: Final[int] = 2**63 - 1
_MAX_KEY_BYTES: Final[int] = 128
_LIFECYCLE_LIMIT: Final[int] = 512 * 1024
_HEAD_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", re.ASCII)
_HTTP_STATUS_RE = re.compile(r"HTTP/\S+\s+(\d{3})")
_SAFE_HEADERS = frozenset({"link", "retry-after", "x-ratelimit-remaining", "x-ratelimit-reset"})

_NONTERMINAL_CHECK_STATUSES: Final[dict[str, CiCheckState]] = {
    "queued": CiCheckState.QUEUED,
    "waiting": CiCheckState.QUEUED,
    "requested": CiCheckState.QUEUED,
    "in_progress": CiCheckState.PENDING,
    "pending": CiCheckState.PENDING,
}
_CHECK_CONCLUSIONS: Final[dict[str, CiCheckState]] = {
    "success": CiCheckState.PASSED,
    "failure": CiCheckState.FAILED,
    "timed_out": CiCheckState.FAILED,
    "action_required": CiCheckState.FAILED,
    "startup_failure": CiCheckState.FAILED,
    "stale": CiCheckState.FAILED,
    "cancelled": CiCheckState.CANCELED,
    "neutral": CiCheckState.NEUTRAL,
    "skipped": CiCheckState.SKIPPED,
}
_LEGACY_STATES: Final[dict[str, CiCheckState]] = {
    "pending": CiCheckState.PENDING,
    "success": CiCheckState.PASSED,
    "failure": CiCheckState.FAILED,
    "error": CiCheckState.FAILED,
}


class WatchOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    CANCELED = "canceled"
    CLOSED = "closed"
    SUPERSEDED = "superseded"
    INCOMPLETE = "incomplete"
    TIMEOUT = "timeout"


class DuplicateWatcherError(RuntimeError):
    """Raised when another ``watch-ci`` process already owns this child PR link."""


@dataclass(frozen=True, slots=True)
class GitHubResponse:
    status: int
    headers: Mapping[str, str]
    body: object
    error: str | None = None


class GitHubClient(Protocol):
    """Read-only GitHub REST transport for ``watch_ci``."""

    def get(self, endpoint: str, *, timeout: float) -> GitHubResponse: ...


@dataclass(frozen=True, slots=True)
class WatchResult:
    outcome: WatchOutcome
    exit_code: int
    scope: CiScope
    observed_head: str | None
    generation: int | None
    publish_result: CiPublishResult | None
    checks: tuple[CiCheck, ...] = ()
    polls: int = 0
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        counts: dict[str, int] = {}
        for check in self.checks:
            state = str(check.state)
            counts[state] = counts.get(state, 0) + 1
        data: dict[str, object] = {
            "schema": "zeta.fleet_watch_ci_v1",
            "outcome": str(self.outcome),
            "repo": self.scope.repository,
            "pr": self.scope.pr_number,
            "root": self.scope.root_session_id,
            "child": self.scope.child_instance_id,
            "expected_head": self.scope.expected_head,
            "observed_head": self.observed_head,
            "generation": self.generation,
            "publish_result": str(self.publish_result) if self.publish_result is not None else None,
            "polls": self.polls,
            "checks": {
                "total": len(self.checks),
                "by_state": dict(sorted(counts.items())),
            },
        }
        if self.reason is not None:
            data["reason"] = self.reason
        return data


class _RateLimited(Exception):
    def __init__(self, delay_seconds: float) -> None:
        super().__init__("github rate limited")
        self.delay_seconds = delay_seconds


class _IncompleteSnapshot(Exception):
    """Raised when GitHub returns an incomplete, truncated, malformed, or failed snapshot."""


@dataclass(frozen=True, slots=True)
class _PrMeta:
    observed_head: str
    pr_state: str
    base: object = None
    labels: object = None


@dataclass(frozen=True, slots=True)
class _FetchedSnapshot:
    observed_head: str
    pr_state: str
    checks: tuple[CiCheck, ...] = ()
    raw_runs: tuple[dict, ...] = ()
    base: object = None
    labels: object = None


def _positive_id(value: object) -> bool:
    return type(value) is int and 0 < value <= _MAX_ID


def _non_negative_int(value: object) -> bool:
    return type(value) is int and 0 <= value <= _MAX_ID


def parse_gh_http_response(text: str) -> GitHubResponse:
    """Split ``gh api --include`` output into status, safe headers, and parsed JSON."""
    remaining = text.replace("\r\n", "\n")
    while True:
        head, sep, body = remaining.partition("\n\n")
        if not sep and not head:
            return GitHubResponse(0, {}, None, error="empty github response")
        lines = head.split("\n")
        match = _HTTP_STATUS_RE.match(lines[0])
        if not match:
            return GitHubResponse(0, {}, None, error="unparseable github HTTP status")
        status = int(match.group(1))
        if 100 <= status < 200 and sep and _HTTP_STATUS_RE.match(body):
            remaining = body
            continue
        headers: dict[str, str] = {}
        for line in lines[1:]:
            name, colon, value = line.partition(":")
            if not colon:
                continue
            key = name.strip().lower()
            if key not in _SAFE_HEADERS:
                continue
            cleaned = value.strip()
            headers[key] = f"{headers[key]}, {cleaned}" if key in headers else cleaned
        try:
            parsed = json.loads(body) if body.strip() else None
        except ValueError:
            parsed = None
        return GitHubResponse(status, headers, parsed)


class GhApiClient:
    """Read-only GitHub REST client using the user's existing ``gh`` CLI."""

    def __init__(self, *, gh_bin: str = "gh", request_timeout: float = 60.0) -> None:
        self._gh_bin = gh_bin
        self._request_timeout = request_timeout

    def get(self, endpoint: str, *, timeout: float) -> GitHubResponse:
        effective = max(1.0, min(self._request_timeout, timeout))
        try:
            proc = subprocess.run(
                [self._gh_bin, "api", "--include", "-X", "GET", endpoint],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=effective,
                check=False,
            )
        except FileNotFoundError:
            return GitHubResponse(0, {}, None, error=f"{self._gh_bin} CLI not found")
        except subprocess.TimeoutExpired:
            return GitHubResponse(0, {}, None, error="github request timed out")
        except OSError:
            return GitHubResponse(0, {}, None, error="failed to execute gh CLI")
        response = parse_gh_http_response(proc.stdout)
        if response.status == 0:
            return GitHubResponse(
                0,
                {},
                None,
                error=f"github transport error (gh exit {proc.returncode})",
            )
        return response


def _is_rate_limited(response: GitHubResponse) -> bool:
    if response.status == 429:
        return True
    if response.status != 403:
        return False
    message = response.body.get("message", "") if isinstance(response.body, dict) else ""
    return (
        response.headers.get("x-ratelimit-remaining") == "0"
        or "retry-after" in response.headers
        or "rate limit" in str(message).lower()
    )


def _retry_after_seconds(raw: str, now_wall: float) -> float | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
    except ValueError:
        seconds = None
    if seconds is not None:
        return seconds if math.isfinite(seconds) and seconds > 0 else None
    try:
        parsed = email.utils.parsedate_to_datetime(stripped)
    except (TypeError, ValueError, OverflowError):
        return None
    wait = parsed.timestamp() - now_wall
    return wait if math.isfinite(wait) and wait > 0 else None


def _rate_limit_delay(
    response: GitHubResponse, *, min_delay: float, now_wall: float
) -> float | None:
    if not _is_rate_limited(response):
        return None
    delay = max(MIN_RATE_LIMIT_SECONDS, min_delay)
    retry_after = response.headers.get("retry-after")
    if retry_after is not None:
        parsed_retry = _retry_after_seconds(retry_after, now_wall)
        if parsed_retry is not None:
            delay = max(delay, parsed_retry)
    if response.headers.get("x-ratelimit-remaining") == "0":
        reset_raw = response.headers.get("x-ratelimit-reset")
        if reset_raw is not None:
            try:
                reset_epoch = float(reset_raw.strip())
            except ValueError:
                reset_epoch = None
            if reset_epoch is not None and math.isfinite(reset_epoch):
                reset_wait = reset_epoch - now_wall
                if reset_wait > 0:
                    delay = max(delay, reset_wait)
    return delay


def _has_next_link(headers: Mapping[str, str]) -> bool:
    link = headers.get("link", "")
    if not link:
        return False
    for part in link.split(","):
        _, sep, params = part.partition(">")
        if not sep:
            continue
        for param in params.split(";"):
            key, eq, value = param.strip().partition("=")
            if eq and key.strip().lower() == "rel":
                rels = value.strip().strip('"').lower().split()
                if "next" in rels:
                    return True
    return False


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    cut = encoded[:max_bytes]
    while cut and cut[-1] & 0xC0 == 0x80:
        cut = cut[:-1]
    if cut:
        # Drop any trailing incomplete multi-byte start byte.
        for trim in range(min(4, len(cut))):
            try:
                return cut[: len(cut) - trim].decode("utf-8")
            except UnicodeDecodeError:
                continue
    return ""


def _check_key(prefix: str, raw_name: str) -> str:
    stripped = raw_name.strip()
    if not stripped:
        raise _IncompleteSnapshot("CI check name is empty")
    candidate = f"{prefix}{stripped}"
    if ((prefix != CHECK_RUN_PREFIX or raw_name == stripped) and candidate.isprintable()
            and len(candidate.encode("utf-8")) <= _MAX_KEY_BYTES):
        return candidate
    digest = hashlib.sha256(f"{prefix}\0{raw_name}".encode()).hexdigest()[:12]
    suffix = f"~{digest}"
    cleaned = "".join(ch if ch.isprintable() else "?" for ch in stripped).strip() or "check"
    budget = _MAX_KEY_BYTES - len(prefix.encode("utf-8")) - len(suffix.encode("utf-8"))
    truncated = _truncate_utf8(cleaned, max(1, budget)).rstrip() or "c"
    return f"{prefix}{truncated}{suffix}"


def _prefer_check(existing: CiCheck | None, candidate: CiCheck) -> CiCheck:
    if existing is None or candidate.run_id > existing.run_id:
        return candidate
    if candidate.run_id < existing.run_id:
        return existing
    if existing.state.terminal:
        return existing
    if existing.state is CiCheckState.PENDING and candidate.state is CiCheckState.QUEUED:
        return existing
    return candidate


def _map_check_run_state(run: dict[str, object]) -> CiCheckState:
    status = run.get("status")
    if not isinstance(status, str):
        raise _IncompleteSnapshot("check run missing status")
    if status == "completed":
        conclusion = run.get("conclusion")
        if not isinstance(conclusion, str) or conclusion not in _CHECK_CONCLUSIONS:
            raise _IncompleteSnapshot("completed check run has unexpected conclusion")
        return _CHECK_CONCLUSIONS[conclusion]
    state = _NONTERMINAL_CHECK_STATUSES.get(status)
    if state is None:
        raise _IncompleteSnapshot("check run has unexpected status")
    return state


def _check_fact(run: dict) -> CiCheck:
    return CiCheck(_check_key(CHECK_RUN_PREFIX, run["name"]), run["id"], _map_check_run_state(run))


def _validated_check_runs(raw_runs: list[dict]) -> dict[str, dict]:
    seen: dict[int, dict] = {}
    for run in raw_runs:
        run_id, name = run.get("id"), run.get("name")
        if not _positive_id(run_id) or not isinstance(name, str) or not name.strip():
            raise _IncompleteSnapshot("check run missing id or name")
        _map_check_run_state(run)
        old = seen.get(run_id)
        if old is not None and any(old.get(field) != run.get(field) for field in (
            "name", "status", "conclusion", "details_url", "check_suite", "app",
        )):
            raise _IncompleteSnapshot("conflicting records for the same check-run ID")
        seen[run_id] = run
    return latest_check_runs(raw_runs)


def _map_legacy_statuses(raw_statuses: list[dict[str, object]]) -> dict[str, CiCheck]:
    mapped: dict[str, CiCheck] = {}
    for item in raw_statuses:
        status_id = item.get("id")
        context = item.get("context")
        raw_state = item.get("state")
        if not _positive_id(status_id) or not isinstance(context, str) or not context.strip():
            raise _IncompleteSnapshot("commit status missing id or context")
        if not isinstance(raw_state, str) or raw_state not in _LEGACY_STATES:
            raise _IncompleteSnapshot("commit status has unexpected state")
        key = _check_key(LEGACY_STATUS_PREFIX, context)
        check = CiCheck(key=key, run_id=status_id, state=_LEGACY_STATES[raw_state])
        mapped[key] = _prefer_check(mapped.get(key), check)
    return mapped


def _get_json(
    client: GitHubClient,
    endpoint: str,
    *,
    timeout: float,
    min_rate_limit: float,
    wall_time: Callable[[], float],
) -> GitHubResponse:
    response = client.get(endpoint, timeout=timeout)
    delay = _rate_limit_delay(response, min_delay=min_rate_limit, now_wall=wall_time())
    if delay is not None:
        raise _RateLimited(delay)
    if response.status == 0:
        raise _IncompleteSnapshot(response.error or "github transport error")
    if response.status != 200:
        raise _IncompleteSnapshot(f"github request failed (HTTP {response.status})")
    if not isinstance(response.body, dict):
        raise _IncompleteSnapshot("github response body is not a JSON object")
    return response


def _fetch_paginated_items(
    client: GitHubClient,
    base_endpoint: str,
    *,
    list_key: str,
    query: str = "",
    expected_sha: str | None = None,
    remaining: Callable[[], float],
    min_rate_limit: float,
    wall_time: Callable[[], float],
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    seen_ids: set[int] = set()
    expected_total = 0
    for page in range(1, MAX_PAGES + 1):
        budget = remaining()
        if budget <= 0:
            raise _IncompleteSnapshot("deadline reached during snapshot fetch")
        endpoint = f"{base_endpoint}?per_page={PER_PAGE}"
        if query:
            endpoint += f"&{query}"
        if page != 1:
            endpoint += f"&page={page}"
        response = _get_json(
            client,
            endpoint,
            timeout=budget,
            min_rate_limit=min_rate_limit,
            wall_time=wall_time,
        )
        body = response.body
        assert isinstance(body, dict)
        if expected_sha is not None:
            reported_sha = body.get("sha")
            if reported_sha is not None and reported_sha != expected_sha:
                raise _IncompleteSnapshot("commit status response SHA mismatch")
        total_count = body.get("total_count")
        raw_page = body.get(list_key)
        if not _non_negative_int(total_count) or not isinstance(raw_page, list):
            raise _IncompleteSnapshot(f"unexpected {list_key} response shape")
        if not all(isinstance(entry, dict) for entry in raw_page):
            raise _IncompleteSnapshot(f"unexpected {list_key} entry shape")
        expected_total = max(expected_total, total_count)
        for entry in raw_page:
            entry_id = entry.get("id")
            if not _positive_id(entry_id):
                raise _IncompleteSnapshot(f"{list_key} entry missing valid id")
            seen_ids.add(entry_id)
            items.append(entry)
        has_next = _has_next_link(response.headers)
        if not has_next:
            break
        if page >= MAX_PAGES:
            raise _IncompleteSnapshot(f"{list_key} truncated at {MAX_PAGES}-page limit")
        if not raw_page:
            raise _IncompleteSnapshot(f"empty {list_key} page with next link")
    if len(seen_ids) < expected_total:
        raise _IncompleteSnapshot(
            f"truncated {list_key} snapshot ({len(seen_ids)}/{expected_total})"
        )
    return items


def _pr_label_names(labels: object) -> frozenset[str] | None:
    if not isinstance(labels, list) or not all(
        isinstance(label, dict) and isinstance(label.get("name"), str) for label in labels
    ):
        return None
    return frozenset(label["name"] for label in labels)


def _fetch_pr(
    client: GitHubClient,
    scope: CiScope,
    *,
    remaining: Callable[[], float],
    min_rate_limit: float,
    wall_time: Callable[[], float],
) -> _PrMeta:
    budget = remaining()
    if budget <= 0:
        raise _IncompleteSnapshot("deadline reached before PR fetch")
    pr_response = _get_json(
        client,
        f"repos/{scope.repository}/pulls/{scope.pr_number}",
        timeout=budget,
        min_rate_limit=min_rate_limit,
        wall_time=wall_time,
    )
    pr_body = pr_response.body
    assert isinstance(pr_body, dict)
    head_obj = pr_body.get("head")
    observed_head = head_obj.get("sha") if isinstance(head_obj, dict) else None
    if not isinstance(observed_head, str) or _HEAD_RE.fullmatch(observed_head) is None:
        raise _IncompleteSnapshot("pull request missing valid head SHA")
    pr_state = pr_body.get("state")
    if pr_state not in ("open", "closed"):
        raise _IncompleteSnapshot("pull request missing valid state")
    base = pr_body.get("base")
    return _PrMeta(
        observed_head=observed_head,
        pr_state=pr_state,
        base=base.get("ref") if isinstance(base, dict) else None,
        labels=pr_body.get("labels"),
    )


def _fetch_snapshot(
    client: GitHubClient,
    scope: CiScope,
    *,
    remaining: Callable[[], float],
    min_rate_limit: float,
    wall_time: Callable[[], float],
) -> _FetchedSnapshot:
    pr = _fetch_pr(
        client,
        scope,
        remaining=remaining,
        min_rate_limit=min_rate_limit,
        wall_time=wall_time,
    )
    if pr.observed_head != scope.expected_head:
        return _FetchedSnapshot(observed_head=pr.observed_head, pr_state=pr.pr_state, checks=())

    raw_runs = _fetch_paginated_items(
        client,
        f"repos/{scope.repository}/commits/{scope.expected_head}/check-runs",
        list_key="check_runs",
        remaining=remaining,
        min_rate_limit=min_rate_limit,
        wall_time=wall_time,
    )
    raw_statuses = _fetch_paginated_items(
        client,
        f"repos/{scope.repository}/commits/{scope.expected_head}/status",
        list_key="statuses",
        expected_sha=scope.expected_head,
        remaining=remaining,
        min_rate_limit=min_rate_limit,
        wall_time=wall_time,
    )
    selected = _validated_check_runs(raw_runs)
    checks = {check.key: check for check in map(_check_fact, selected.values())}
    combined = {**checks, **_map_legacy_statuses(raw_statuses)}
    if len(combined) > MAX_CI_CHECKS:
        raise _IncompleteSnapshot(f"CI check count exceeds limit ({len(combined)}>{MAX_CI_CHECKS})")
    ordered = tuple(combined[key] for key in sorted(combined))
    return _FetchedSnapshot(pr.observed_head, pr.pr_state, ordered, tuple(raw_runs), pr.base, pr.labels)


def _child_components(root: str, child: str) -> tuple[str, ...]:
    return tuple(part for segment in child_run_segments(root, child) for part in ("agents", str(segment)))


def _watcher_lock_name(scope: CiScope) -> str:
    digest = hashlib.sha256(f"{scope.repository}\0{scope.pr_number}".encode()).hexdigest()[:16]
    return f"fleet-ci-watch-{digest}.lock"


@contextmanager
def _watcher_lock(home: Path, scope: CiScope) -> Iterator[None]:
    """Hold one exclusive non-blocking flock per (child, repo, pr) while watching."""
    lock_fd = -1
    try:
        with session_files.session_directory(home / "sessions", scope.root_session_id) as (_, root_fd):
            read_session_metadata(home / "sessions", scope.root_session_id, directory_fd=root_fd)
            with session_files.descend_directory(
                root_fd, _child_components(scope.root_session_id, scope.child_instance_id)
            ) as child_fd:
                lifecycle = json.loads(
                    session_files.read_session_file(
                        child_fd, "agent_lifecycle.json", limit=_LIFECYCLE_LIMIT
                    )
                )
                if not isinstance(lifecycle, dict) or lifecycle.get("handle") != scope.child_instance_id:
                    raise ValueError("CI scope does not own the child directory")
                lock_fd = session_files.open_session_file(
                    child_fd,
                    _watcher_lock_name(scope),
                    os.O_CREAT | os.O_RDWR | os.O_CLOEXEC,
                )
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise DuplicateWatcherError(
                        f"another watch-ci is already active for {scope.repository}#{scope.pr_number}"
                    ) from exc
        # Release session_directory / shape_lock immediately; keep only the PR watcher flock.
        yield
    finally:
        if lock_fd != -1:
            os.close(lock_fd)


def _suite_id(run: dict) -> int | None:
    suite = run.get("check_suite")
    value = suite.get("id") if isinstance(suite, dict) else None
    return value if _positive_id(value) else None


def _applicable_runs(fetched: _FetchedSnapshot, contexts: list[str]) -> tuple[list[dict], str | None]:
    runs = latest_check_runs(list(fetched.raw_runs))
    if any(context not in runs for context in contexts):
        return [], "required check runs are missing"
    required = [runs[context] for context in contexts]
    if any(label["name"] == "macos" for label in fetched.labels):
        macos = runs.get(MACOS_CHECK)
        if macos is None:
            return [], "labeled macOS coverage is not established on this head"
        required.append(macos)
        if check_outcome(macos) == "success":
            suite = _suite_id(macos)
            shards = latest_check_runs([
                run for run in fetched.raw_runs
                if run["name"].startswith(MACOS_SHARD_PREFIX) and suite is not None and _suite_id(run) == suite
            ])
            if not shards or any(check_outcome(shard) != "success" for shard in shards.values()):
                # A covered skip can make the aggregate green. Only the gate can
                # check whether another head actually covers this one.
                return [], "labeled macOS coverage is not established on this head"
            required.extend(shards.values())
    return required, None


def _actions_run_id(scope: CiScope, run: dict) -> int | None:
    app = run.get("app")
    slug = app.get("slug") if isinstance(app, dict) else None
    if not isinstance(slug, str) or not slug:
        raise _IncompleteSnapshot("missing app identity for a required check run")
    if slug != "github-actions":
        return None
    url = run.get("details_url")
    try:
        parsed = urlsplit(url) if isinstance(url, str) else None
    except ValueError:
        parsed = None
    match = re.fullmatch(rf"/{re.escape(scope.repository)}/actions/runs/([0-9]{{1,19}})/job/([0-9]{{1,19}})",
                         parsed.path, re.IGNORECASE | re.ASCII) if parsed is not None else None
    if (parsed is None or parsed.scheme != "https" or parsed.netloc != "github.com" or match is None
            or not _positive_id(int(match[1])) or int(match[2]) != run["id"]):
        raise _IncompleteSnapshot("cannot identify the Actions job for a required check run")
    return int(match[1])


def _confirmed_attempts(
    client: GitHubClient, scope: CiScope, required: list[dict], *,
    remaining: Callable[[], float], min_rate_limit: float, wall_time: Callable[[], float],
) -> bool:
    workflows: dict[int, list[dict]] = {}
    for run in required:
        workflow = _actions_run_id(scope, run)
        if workflow is not None:
            workflows.setdefault(workflow, []).append(run)
    if len(workflows) > MAX_PAGES:
        raise _IncompleteSnapshot("too many required Actions workflows")
    for workflow, checks in workflows.items():
        jobs = _fetch_paginated_items(
            client, f"repos/{scope.repository}/actions/runs/{workflow}/jobs", list_key="jobs",
            query="filter=all", remaining=remaining, min_rate_limit=min_rate_limit, wall_time=wall_time,
        )
        by_id: dict[int, dict] = {}
        by_name: dict[str, list[dict]] = {}
        for job in jobs:
            attempt = job.get("run_attempt")
            check_url = job.get("check_run_url")
            name = job.get("name")
            if (not _positive_id(attempt) or job.get("run_id") != workflow
                    or job.get("head_sha") != scope.expected_head or not isinstance(check_url, str)
                    or check_url.lower() != f"https://api.github.com/repos/{scope.repository}/check-runs/{job['id']}"
                    or not isinstance(name, str) or not name.strip()):
                raise _IncompleteSnapshot("cannot establish the latest Actions attempt")
            previous = by_id.get(job["id"])
            if previous is not None:
                if previous != job:
                    raise _IncompleteSnapshot("conflicting records for the same Actions job")
                continue
            by_id[job["id"]] = job
            by_name.setdefault(name, []).append(job)
        all_jobs = tuple(by_id.values())
        for check in checks:
            job = by_id.get(check["id"])
            if job is None or any(job.get(field) != check[field] for field in ("name", "status", "conclusion")):
                return False
            context_jobs = by_name[check["name"]]
            if any(not _map_check_run_state(candidate).terminal for candidate in context_jobs):
                return False
            newest_attempt = max(candidate["run_attempt"] for candidate in context_jobs)
            if job["run_attempt"] != newest_attempt:
                return False
            newest_jobs = [candidate for candidate in context_jobs if candidate["run_attempt"] == newest_attempt]
            if len(newest_jobs) > 1:
                raise _IncompleteSnapshot("conflicting Actions jobs for the same attempt and context")
            if any(candidate["id"] > job["id"] for candidate in context_jobs):
                raise _IncompleteSnapshot("Actions job IDs disagree with run attempts")
            for other in all_jobs:
                if other["run_attempt"] > job["run_attempt"] and not _map_check_run_state(other).terminal:
                    return False
    return True


class _ObservationOwner:
    """Single generation-ordered owner for provider head/check ledger publication."""

    def __init__(self, home: Path, scope: CiScope) -> None:
        self._home = home
        self._scope = scope
        self.snapshot: CiSnapshot | None = None
        self.last_publish: CiPublishResult | None = None

    def reserve(self) -> CiObservation:
        return reserve_ci(self._home, self._scope)

    def publish(
        self,
        observation: CiObservation,
        *,
        observed_head: str,
        checks: tuple[CiCheck, ...] = (),
    ) -> CiSnapshot | None:
        scoped_checks = checks if observed_head == self._scope.expected_head else ()
        self.last_publish = publish_ci(
            self._home,
            observation,
            observed_head=observed_head,
            checks=scoped_checks,
        )
        self.snapshot = read_ci(self._home, self._scope)
        return self.snapshot

    def refresh(self) -> CiSnapshot | None:
        self.snapshot = read_ci(self._home, self._scope)
        return self.snapshot


def _revalidate_pr_change(
    client: GitHubClient,
    scope: CiScope,
    owner: _ObservationOwner,
    fetched: _FetchedSnapshot,
    fetched_labels: frozenset[str] | None,
    *,
    remaining: Callable[[], float],
    min_rate_limit: float,
    wall_time: Callable[[], float],
) -> str | None:
    if remaining() <= 0:
        return "deadline reached before PR revalidation"
    observation = owner.reserve()
    current = _fetch_pr(
        client,
        scope,
        remaining=remaining,
        min_rate_limit=min_rate_limit,
        wall_time=wall_time,
    )
    if current.observed_head != fetched.observed_head:
        owner.publish(observation, observed_head=current.observed_head, checks=())
        if owner.last_publish is CiPublishResult.STALE:
            return "waiting for a fresh accepted CI observation"
        return f"PR head changed to {current.observed_head} during CI evaluation"
    if current.pr_state != fetched.pr_state:
        return f"PR state changed to {current.pr_state} during CI evaluation"
    if fetched_labels is None:
        return None
    if current.base != fetched.base:
        return "PR base changed during CI evaluation"
    current_labels = _pr_label_names(current.labels)
    if current_labels is None:
        raise _IncompleteSnapshot("PR base or label metadata unavailable for main CI preflight")
    if current_labels != fetched_labels:
        return "PR labels changed during CI evaluation"
    return None


def _required_outcome(runs: list[dict]) -> tuple[WatchOutcome, int] | None:
    states = {check_outcome(run) for run in runs}
    if "pending" in states:
        return None
    if "failure" in states:
        return WatchOutcome.FAILED, EXIT_FAILED
    if "cancelled" in states:
        return WatchOutcome.CANCELED, EXIT_FAILED
    return WatchOutcome.PASSED, EXIT_PASSED


def watch_ci(
    home: Path,
    scope: CiScope,
    *,
    client: GitHubClient | None = None,
    poll_seconds: float = MIN_POLL_SECONDS,
    rate_limit_seconds: float = MIN_RATE_LIMIT_SECONDS,
    deadline_minutes: float = DEFAULT_DEADLINE_MINUTES,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    wall_time: Callable[[], float] = time.time,
) -> WatchResult:
    """Poll for the main gate's CI preflight, not merge authorization.

    Missing required runs and unknown labeled macOS coverage keep polling.
    Unavailable metadata fails incomplete without discarding observed checks.
    Always reserves a local observation generation via ``reserve_ci`` before
    fetching from GitHub, never publishes truncated/partial snapshots, and holds
    an exclusive per-(child, repo, pr) lock so no duplicate watcher runs alongside
    an existing one.
    """
    if not math.isfinite(poll_seconds) or poll_seconds < MIN_POLL_SECONDS:
        raise ValueError(f"poll_seconds must be at least {MIN_POLL_SECONDS:g}")
    if not math.isfinite(rate_limit_seconds) or rate_limit_seconds < MIN_RATE_LIMIT_SECONDS:
        raise ValueError(f"rate_limit_seconds must be at least {MIN_RATE_LIMIT_SECONDS:g}")
    if not math.isfinite(deadline_minutes) or not 0 < deadline_minutes <= MAX_DEADLINE_MINUTES:
        raise ValueError(f"deadline_minutes must be above 0 and at most {MAX_DEADLINE_MINUTES:g}")

    transport = client if client is not None else GhApiClient()
    deadline = monotonic() + deadline_minutes * 60.0

    def remaining() -> float:
        return deadline - monotonic()

    polls = 0
    owner = _ObservationOwner(home, scope)

    def result(outcome: WatchOutcome, code: int, reason: str | None = None) -> WatchResult:
        snap = owner.snapshot
        if snap is not None and snap.superseded:
            outcome, code, reason = (WatchOutcome.SUPERSEDED, EXIT_SUPERSEDED,
                                     f"PR head moved to {snap.observed_head}")
        return WatchResult(
            outcome, code, scope, snap.observed_head if snap else None,
            snap.generation if snap else None, owner.last_publish, snap.checks if snap else (),
            polls, reason,
        )

    def confirm_terminal(
        fetched: _FetchedSnapshot,
        fetched_labels: frozenset[str] | None,
        accepted_snapshot: CiSnapshot,
        outcome: WatchOutcome,
        code: int,
        reason: str | None = None,
    ) -> tuple[WatchResult | None, str | None]:
        changed = _revalidate_pr_change(
            transport, scope, owner, fetched, fetched_labels,
            remaining=remaining, min_rate_limit=rate_limit_seconds, wall_time=wall_time,
        )
        if owner.snapshot is not None and owner.snapshot.superseded:
            return result(WatchOutcome.SUPERSEDED, EXIT_SUPERSEDED), None
        if changed is not None:
            return None, changed
        verified = owner.refresh()
        if verified == accepted_snapshot and remaining() > 0:
            return result(outcome, code, reason), None
        if verified is not None and verified.superseded:
            return result(WatchOutcome.SUPERSEDED, EXIT_SUPERSEDED), None
        return None, None

    with _watcher_lock(home, scope):
        while True:
            polls += 1
            observation = owner.reserve()
            delay = poll_seconds
            waiting = "waiting for a fresh accepted CI observation"
            try:
                fetched = _fetch_snapshot(
                    transport, scope, remaining=remaining, min_rate_limit=rate_limit_seconds, wall_time=wall_time,
                )
                snapshot = owner.publish(
                    observation, observed_head=fetched.observed_head, checks=fetched.checks,
                )
                if snapshot is not None and snapshot.superseded:
                    return result(WatchOutcome.SUPERSEDED, EXIT_SUPERSEDED)
                if (owner.last_publish is CiPublishResult.CURRENT and snapshot is not None
                        and snapshot.generation == observation.generation):
                    if fetched.pr_state == "closed":
                        terminal_result, retry_reason = confirm_terminal(
                            fetched, None, snapshot, WatchOutcome.CLOSED, EXIT_FAILED, "PR is closed",
                        )
                        if terminal_result is not None:
                            return terminal_result
                        if retry_reason is not None:
                            waiting = retry_reason
                    else:
                        fetched_labels = _pr_label_names(fetched.labels)
                        if fetched.base != "main" or fetched_labels is None:
                            raise _IncompleteSnapshot("PR base or label metadata unavailable for main CI preflight")
                        if remaining() <= 0:
                            return result(WatchOutcome.TIMEOUT, EXIT_TIMEOUT, "deadline reached before CI readiness evaluation")
                        try:
                            metadata = _get_json(
                                transport, f"repos/{scope.repository}/{REQUIRED_CHECKS_PATH}", timeout=remaining(),
                                min_rate_limit=rate_limit_seconds, wall_time=wall_time,
                            )
                            contexts = required_contexts(metadata.body)
                        except (ValueError, _IncompleteSnapshot) as exc:
                            raise _IncompleteSnapshot("required check metadata unavailable for main") from exc
                        required, missing = _applicable_runs(fetched, contexts)
                        if missing is not None:
                            waiting = missing
                        else:
                            accepted = {check.key: check for check in snapshot.checks}
                            # Retained ledger results are observations, not proof that a
                            # context or attempt is still present in this provider view.
                            terminal = _required_outcome(required)
                            if any(accepted.get(check.key) != check for check in map(_check_fact, required)):
                                waiting = "current required check runs disagree with accepted CI evidence"
                            elif terminal is None:
                                waiting = "required check runs are pending"
                            elif not _confirmed_attempts(
                                transport, scope, required, remaining=remaining,
                                min_rate_limit=rate_limit_seconds, wall_time=wall_time,
                            ):
                                waiting = "required check runs not confirmed by latest Actions jobs"
                            else:
                                terminal_result, retry_reason = confirm_terminal(
                                    fetched, fetched_labels, snapshot, *terminal,
                                )
                                if terminal_result is not None:
                                    return terminal_result
                                if retry_reason is not None:
                                    waiting = retry_reason
            except _RateLimited as limited:
                delay = limited.delay_seconds
                waiting = "github rate-limit backoff exceeds remaining deadline"
            except (_IncompleteSnapshot, CiCheckOrderError) as exc:
                owner.refresh()
                return result(WatchOutcome.INCOMPLETE, EXIT_INCOMPLETE, str(exc))
            if remaining() <= delay:
                owner.refresh()
                return result(WatchOutcome.TIMEOUT, EXIT_TIMEOUT, waiting)
            sleep(delay)


__all__ = [
    "CHECK_RUN_PREFIX",
    "DEFAULT_DEADLINE_MINUTES",
    "EXIT_DUPLICATE",
    "EXIT_FAILED",
    "EXIT_INCOMPLETE",
    "EXIT_PASSED",
    "EXIT_SUPERSEDED",
    "EXIT_TIMEOUT",
    "EXIT_USAGE",
    "LEGACY_STATUS_PREFIX",
    "MAX_DEADLINE_MINUTES",
    "MAX_PAGES",
    "MIN_POLL_SECONDS",
    "MIN_RATE_LIMIT_SECONDS",
    "PER_PAGE",
    "DuplicateWatcherError",
    "GhApiClient",
    "GitHubClient",
    "GitHubResponse",
    "WatchOutcome",
    "WatchResult",
    "parse_gh_http_response",
    "watch_ci",
]
