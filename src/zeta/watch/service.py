"""Owner-scoped watch actions; transports supply identity, not provider facts."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from ..core.store._child_runs import child_run_segments
from ..storage_format import ACCEPTED_KEY_SETS, WriterLease
from .authority import GitHubGrant, GitHubProof, WatchAccessRefused
from .effects import WatchEffects, external_selector
from .github import RequiredContextsUnknown, verify_selector
from .ledger import Record
from .polling import RateLimited, Repository
from .references import WatchOwner

T = TypeVar("T")


def _selector(raw: Mapping[str, Any]) -> tuple[dict[str, Any], Repository | None]:
    if raw.get("selector") == "child" and set(raw) == ACCEPTED_KEY_SETS["watch_spec.child"]:
        handle = raw["handle"]
        if type(handle) is str and 1 <= len(handle) <= 256:
            return {"selector": "child", "handle": handle}, None
        raise ValueError("invalid child watch handle")
    spec = external_selector(raw)
    return {**raw, "repo": spec.repo}, Repository("github.com", spec.repo)


@dataclass(frozen=True, slots=True)
class WatchAccess:
    principal: str
    can_read_child: Callable[[str], bool]

    @classmethod
    def for_owner(cls, session_id: str, run_id: str | None) -> WatchAccess:
        def can_read_child(handle: str) -> bool:
            try:
                parts = child_run_segments(session_id, handle)
                parent = child_run_segments(session_id, run_id)
                return len(parts) > len(parent) and parts[:len(parent)] == parent
            except ValueError:
                return False

        return cls("host", can_read_child)


def bound_grant(row: Record) -> dict[str, Any]:
    grant = row.binding.get("github")
    if type(grant) is not dict or row.binding.get("audience") != "host_owner" or row.binding.get("principal") != "host":
        raise WatchAccessRefused("watch source is unavailable")
    return grant


@dataclass(frozen=True, slots=True)
class WatchService:
    lease: WriterLease
    owner: WatchOwner
    access: WatchAccess
    effects: WatchEffects | None = None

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
            return self.owner.register(self.lease, operation, specs, binding)
        if self.effects is None or self.access.principal != "host":
            raise WatchAccessRefused("watch source is unavailable")
        selector = external_selector(specs[0])
        with self.effects.open(self.owner, selector) as (grant, proof):
            verify_selector(selector, proof, None)
        with proof.effect():
            return self.owner.register(self.lease, operation, specs, {
                **binding, "github": grant.binding(), "audience": "host_owner",
            })

    def _child_allowed(self, row: Record) -> bool:
        return self.access.principal == row.binding.get("principal") and self.access.can_read_child(row.spec["handle"])

    @contextmanager
    def _read(self, row: Record) -> Iterator[tuple[GitHubGrant, GitHubProof]]:
        if self.effects is None or self.access.principal != "host":
            raise WatchAccessRefused("watch source is unavailable")
        with self.effects.open(self.owner, external_selector(row.spec), expected=bound_grant(row)) as authority:
            yield authority

    def prepare(self, row: Record) -> AbstractContextManager[None] | None:
        """Revalidate off-loop; return a local-only guard for the next effect."""
        try:
            if row.destination is not None:
                return None
            if row.spec["selector"] == "child":
                return nullcontext() if self._child_allowed(row) else None
            with self._read(row) as (_, proof):
                verify_selector(external_selector(row.spec), proof, row.result)
            return proof.effect()
        except (RateLimited, ValueError):
            return None

    def project(self, render: Callable[[Record, str | None], T]) -> tuple[T, ...]:
        with self.owner.open(self.lease) as ledger:
            rows = ledger.records(lambda row: row.destination is None)
        projected = []
        for row in rows:
            try:
                if row.spec["selector"] == "child":
                    if self._child_allowed(row):
                        projected.append(render(row, None))
                    continue
                status = None
                with self._read(row) as (_, proof):
                    try:
                        verify_selector(external_selector(row.spec), proof, row.result)
                    except RequiredContextsUnknown as exc:
                        status = exc.status
                with self.owner.open(self.lease) as ledger, proof.effect():
                    if ledger.records(lambda item, key=row.watch_id: item.watch_id == key) == (row,):
                        projected.append(render(row if status is None else replace(row, result=None), status))
            except (RateLimited, ValueError):
                continue
        return tuple(projected)

    def cancel(self, watch_id: str) -> Record | None:
        with self.owner.open(self.lease) as ledger:
            candidate = next(iter(ledger.records(lambda row: row.watch_id == watch_id)), None)
        if candidate is None or candidate.destination is not None:
            return None
        if candidate.spec["selector"] == "child":
            allowed = self._child_allowed(candidate)
        else:
            allowed = (self.effects is not None and self.access.principal == "host"
                       and self.effects.resolve(self.owner, external_selector(candidate.spec)) is not None
                       and candidate.binding.get("principal") == "host"
                       and candidate.binding.get("audience") == "host_owner")
        if not allowed:
            return None
        with self.owner.open(self.lease) as ledger:
            row = ledger.cancel(watch_id, lambda row: row == candidate)
        if row is None or row.spec["selector"] == "child":
            return row
        # Cancel never returns protected result bytes, even for an already settled row.
        return replace(row, result=None)
