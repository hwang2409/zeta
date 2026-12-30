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

from ..core import session_files
from ..core.session import read_session_metadata
from ..core.store._child_runs import child_run_segments
from . import (
    MAX_CI_CHECKS,
    CiCheck,
    CiCheckState,
    CiPublishResult,
    CiScope,
    publish_ci,
    read_ci,
    reserve_ci,
)

MIN_POLL_SECONDS: Final[float] = 60.0
MIN_RATE_LIMIT_SECONDS: Final[float] = 300.0
DEFAULT_DEADLINE_MINUTES: Final[float] = 60.0
MAX_DEADLINE_MINUTES: Final[float] = 240.0
MAX_PAGES: Final[int] = 10
PER_PAGE: Final[int] = 100
MACOS_CHECK_NAME: Final[str] = "pytest (macos-latest)"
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
class _FetchedSnapshot:
    observed_head: str
    pr_state: str
    checks: tuple[CiCheck, ...]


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
    if candidate.isprintable() and len(candidate.encode("utf-8")) <= _MAX_KEY_BYTES:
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


def _map_check_runs(raw_runs: list[dict[str, object]]) -> dict[str, CiCheck]:
    mapped: dict[str, CiCheck] = {}
    for run in raw_runs:
        run_id = run.get("id")
        name = run.get("name")
        if not _positive_id(run_id) or not isinstance(name, str) or not name.strip():
            raise _IncompleteSnapshot("check run missing id or name")
        state = _map_check_run_state(run)
        # Match merge_gate.py check selection: duplicate label events add skipped
        # macOS check runs, which never replace or represent a real macOS result.
        if name == MACOS_CHECK_NAME and state is CiCheckState.SKIPPED:
            continue
        key = _check_key(CHECK_RUN_PREFIX, name)
        check = CiCheck(key=key, run_id=run_id, state=state)
        mapped[key] = _prefer_check(mapped.get(key), check)
    return mapped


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
        endpoint = (
            f"{base_endpoint}?per_page={PER_PAGE}"
            if page == 1
            else f"{base_endpoint}?per_page={PER_PAGE}&page={page}"
        )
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


def _fetch_snapshot(
    client: GitHubClient,
    scope: CiScope,
    *,
    remaining: Callable[[], float],
    min_rate_limit: float,
    wall_time: Callable[[], float],
) -> _FetchedSnapshot:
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
    if observed_head != scope.expected_head:
        return _FetchedSnapshot(observed_head=observed_head, pr_state=pr_state, checks=())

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
    combined = {**_map_check_runs(raw_runs), **_map_legacy_statuses(raw_statuses)}
    if len(combined) > MAX_CI_CHECKS:
        raise _IncompleteSnapshot(f"CI check count exceeds limit ({len(combined)}>{MAX_CI_CHECKS})")
    ordered = tuple(combined[key] for key in sorted(combined))
    return _FetchedSnapshot(observed_head=observed_head, pr_state=pr_state, checks=ordered)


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


def _terminal_outcome(checks: tuple[CiCheck, ...], pr_state: str) -> tuple[WatchOutcome, int] | None:
    if checks and all(check.state.terminal for check in checks):
        if any(check.state is CiCheckState.FAILED for check in checks):
            return WatchOutcome.FAILED, EXIT_FAILED
        if any(check.state is CiCheckState.CANCELED for check in checks):
            return WatchOutcome.CANCELED, EXIT_FAILED
        return WatchOutcome.PASSED, EXIT_PASSED
    if not checks and pr_state != "open":
        return WatchOutcome.CLOSED, EXIT_FAILED
    return None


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
    """Poll one PR head until terminal, superseded, incomplete, or bounded deadline.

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
    last_head: str | None = None
    last_generation: int | None = None
    last_publish: CiPublishResult | None = None
    last_checks: tuple[CiCheck, ...] = ()

    with _watcher_lock(home, scope):
        while True:
            polls += 1
            # Reserve host-local generation strictly before any GitHub fetch.
            observation = reserve_ci(home, scope)
            try:
                fetched = _fetch_snapshot(
                    transport,
                    scope,
                    remaining=remaining,
                    min_rate_limit=rate_limit_seconds,
                    wall_time=wall_time,
                )
            except _RateLimited as limited:
                if remaining() <= limited.delay_seconds:
                    return WatchResult(
                        outcome=WatchOutcome.TIMEOUT,
                        exit_code=EXIT_TIMEOUT,
                        scope=scope,
                        observed_head=last_head,
                        generation=last_generation,
                        publish_result=last_publish,
                        checks=last_checks,
                        polls=polls,
                        reason="github rate-limit backoff exceeds remaining deadline",
                    )
                sleep(limited.delay_seconds)
                continue
            except _IncompleteSnapshot as exc:
                return WatchResult(
                    outcome=WatchOutcome.INCOMPLETE,
                    exit_code=EXIT_INCOMPLETE,
                    scope=scope,
                    observed_head=last_head,
                    generation=last_generation,
                    publish_result=last_publish,
                    checks=last_checks,
                    polls=polls,
                    reason=str(exc),
                )

            publish_result = publish_ci(
                home,
                observation,
                observed_head=fetched.observed_head,
                checks=fetched.checks,
            )
            last_head = fetched.observed_head
            last_generation = observation.generation
            last_publish = publish_result
            last_checks = fetched.checks

            if fetched.observed_head != scope.expected_head:
                return WatchResult(
                    outcome=WatchOutcome.SUPERSEDED,
                    exit_code=EXIT_SUPERSEDED,
                    scope=scope,
                    observed_head=fetched.observed_head,
                    generation=observation.generation,
                    publish_result=publish_result,
                    checks=(),
                    polls=polls,
                    reason=f"PR head moved to {fetched.observed_head}",
                )

            snapshot = read_ci(home, scope)
            if snapshot is not None:
                last_head = snapshot.observed_head
                last_generation = snapshot.generation
                last_checks = snapshot.checks
                if snapshot.superseded:
                    return WatchResult(
                        outcome=WatchOutcome.SUPERSEDED,
                        exit_code=EXIT_SUPERSEDED,
                        scope=scope,
                        observed_head=snapshot.observed_head,
                        generation=snapshot.generation,
                        publish_result=publish_result,
                        checks=(),
                        polls=polls,
                        reason=f"PR head moved to {snapshot.observed_head}",
                    )

            terminal = _terminal_outcome(last_checks, fetched.pr_state)
            if terminal is not None:
                outcome, exit_code = terminal
                reason = "PR closed with no checks" if outcome is WatchOutcome.CLOSED else None
                return WatchResult(
                    outcome=outcome,
                    exit_code=exit_code,
                    scope=scope,
                    observed_head=last_head,
                    generation=last_generation,
                    publish_result=publish_result,
                    checks=last_checks,
                    polls=polls,
                    reason=reason,
                )

            if remaining() <= poll_seconds:
                return WatchResult(
                    outcome=WatchOutcome.TIMEOUT,
                    exit_code=EXIT_TIMEOUT,
                    scope=scope,
                    observed_head=last_head,
                    generation=last_generation,
                    publish_result=publish_result,
                    checks=last_checks,
                    polls=polls,
                    reason="watch deadline reached before checks became terminal",
                )
            sleep(poll_seconds)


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
    "MACOS_CHECK_NAME",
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
