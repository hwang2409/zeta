"""Owner-scoped watch actions; transports supply authority, not provider facts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..core.store._child_runs import child_run_segments
from ..storage_format import WriterLease
from .authority import WatchAccessRefused, github_authority
from .github import (
    EvidenceUnavailable,
    PullRequestChecks,
    RunAttempt,
    collect_pr_checks,
    collect_run_attempt,
)
from .ledger import Record
from .polling import RateLimited, Repository
from .references import WatchOwner


def _selector(raw: Mapping[str, Any]) -> tuple[dict[str, Any], Repository | None]:
    kind = raw.get("selector")
    if kind == "child" and set(raw) == {"selector", "handle"}:
        handle = raw["handle"]
        if type(handle) is str and 1 <= len(handle) <= 256:
            return {"selector": kind, "handle": handle}, None
    elif kind == "gh_run" and set(raw) == {"selector", "repo", "run_id", "attempt"}:
        spec = RunAttempt(raw["repo"], raw["run_id"], raw["attempt"])
        return {"selector": kind, "repo": spec.repo, "run_id": spec.run_id, "attempt": spec.attempt}, Repository("github.com", spec.repo)
    elif kind == "pr_checks" and set(raw) == {"selector", "repo", "pr", "head"}:
        spec = PullRequestChecks(raw["repo"], raw["pr"], raw["head"])
        return {"selector": kind, "repo": spec.repo, "pr": spec.pr, "head": spec.head}, Repository("github.com", spec.repo)
    raise ValueError("invalid watch selector")


@dataclass(frozen=True, slots=True)
class WatchAccess:
    principal: str
    host_owner: bool
    can_read_child: Callable[[str], bool]

    def permits(self, row: Record) -> bool:
        try:
            spec, repo = _selector(row.spec)
            if self.principal != row.binding.get("principal"):
                return False
            if repo is None:
                return self.can_read_child(spec["handle"])
            grant = row.binding.get("github")
            if type(grant) is not dict or row.binding.get("audience") != "host_owner":
                return False
            with github_authority(repo, host_owner=self.host_owner, expected=grant):
                return True
        except (RateLimited, ValueError):
            return False


    @classmethod
    def for_owner(cls, session_id: str, run_id: str | None) -> WatchAccess:
        def can_read_child(handle: str) -> bool:
            try:
                parts = child_run_segments(session_id, handle)
                parent = child_run_segments(session_id, run_id)
                return len(parts) > len(parent) and parts[:len(parent)] == parent
            except ValueError:
                return False

        return cls("host", False, can_read_child)


@dataclass(frozen=True, slots=True)
class WatchService:
    lease: WriterLease
    owner: WatchOwner
    access: WatchAccess

    def register(self, operation: str, raw: Mapping[str, Any]) -> tuple[Record, ...]:
        """Register one selector, or expand a bounded child list atomically."""
        if raw.get("selector") == "child" and set(raw) == {"selector", "handles"}:
            handles = raw["handles"]
            if type(handles) is not list or not 1 <= len(handles) <= 32:
                raise ValueError("invalid child watch handles")
            specs = tuple(_selector({"selector": "child", "handle": handle})[0] for handle in handles)
            repo = None
        else:
            spec, repo = _selector(raw)
            specs = (spec,)
        binding: dict[str, Any] = {"principal": self.access.principal}
        if repo is None:
            if any(not self.access.can_read_child(spec["handle"]) for spec in specs):
                raise WatchAccessRefused("watch source is unavailable")
        else:
            with github_authority(repo, host_owner=self.access.host_owner) as (grant, _):
                binding.update(github=grant.binding(), audience="host_owner")
        return self.owner.register(self.lease, operation, specs, binding)

    def list(self) -> tuple[Record, ...]:
        with self.owner.open(self.lease) as ledger:
            rows = ledger.records(lambda row: True)
        return tuple(row for row in rows if self.access.permits(row))

    def cancel(self, watch_id: str) -> Record | None:
        with self.owner.open(self.lease) as ledger:
            candidate = next(iter(ledger.records(lambda row: row.watch_id == watch_id)), None)
            if candidate is None or not self.access.permits(candidate):
                return None
            return ledger.cancel(watch_id, lambda row: row.binding == candidate.binding and row.spec == candidate.spec)


def poll_evidence(lease: WriterLease, owner: WatchOwner, record: Record) -> bool:
    """Settle if terminal; run GitHub candidates only inside a repo election."""
    try:
        spec, repo = _selector(record.spec)
        if repo is None:
            result = owner.child_result(lease, spec["handle"])
        else:
            grant = record.binding.get("github")
            if type(grant) is not dict or record.binding.get("audience") != "host_owner":
                return False
            with github_authority(repo, host_owner=True, expected=grant) as (_, read):
                if spec["selector"] == "gh_run":
                    result = collect_run_attempt(RunAttempt(spec["repo"], spec["run_id"], spec["attempt"]), read)
                else:
                    result = collect_pr_checks(PullRequestChecks(spec["repo"], spec["pr"], spec["head"]), read)
        if result is not None:
            with owner.open(lease) as ledger:
                return ledger.settle(record, result)
    except (EvidenceUnavailable, WatchAccessRefused, FileNotFoundError):
        pass
    return False
