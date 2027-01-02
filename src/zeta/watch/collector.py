"""Discovery feeds one cross-process election per canonical repository."""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..core.session_files import session_root
from ..storage_format import WriterLease
from .effects import WatchEffects, external_selector
from .github import RunAttempt, collect_pr_checks, collect_run_attempt, verify_selector
from .ledger import Record
from .polling import Repository, poll_repo
from .references import WatchOwner, pending_watches
from .service import _selector, bound_grant

if TYPE_CHECKING:
    from ..durable_roles.watch_handoff import IncomingWatch

_ROOTS_PER_STEP = 16
_MAX_CANDIDATES = 256


@dataclass(slots=True)
class WatchCollector:
    """One bounded scan/evidence step; the host owns its clock and lifetime.

    Run off-loop, serially. `hint` may be absent; it is never correctness
    authority. Feed local terminal hints into the same scan at the caller.
    """

    lease: WriterLease
    hint: Callable[[WatchOwner], None] = lambda _: None
    effects: WatchEffects | None = None
    incoming: IncomingWatch | None = None
    _roots: Generator[str, None, None] | None = None
    _carry: dict[str, tuple[WatchOwner, Record, Repository | None]] = field(default_factory=dict)
    _offset: int = 0

    def close(self) -> None:
        roots, self._roots = self._roots, None
        if roots is not None:
            roots.close()

    def _scan_roots(self) -> Generator[str, None, None]:
        try:
            with session_root(self.lease.home / "sessions") as fd, os.scandir(fd) as entries:
                for entry in entries:
                    yield entry.name
        except FileNotFoundError:
            return

    def _discover(self):
        if self._roots is None:
            self._roots = self._scan_roots()
        roots = list(itertools.islice(self._roots, _ROOTS_PER_STEP))
        if len(roots) < _ROOTS_PER_STEP:
            self.close()
        for session_id in roots:
            try:
                for owner, row in pending_watches(self.lease, session_id):
                    _, repo = _selector(row.spec)
                    if repo is not None and self.effects is None:
                        continue
                    yield row.watch_id, (owner, row, repo)
            except (OSError, ValueError):
                continue

    def step(self, **poll_options: Any) -> None:
        if self.incoming is not None:
            try:
                row = self.incoming.row()
                if row.state == "pending":
                    selector = external_selector(row.spec)
                    repo = Repository("github.com", selector.repo)
                    if poll_repo(self.lease, repo, {row.watch_id: row}, self._collect_incoming, **poll_options):
                        return
            except (OSError, ValueError):
                pass
        # Carry discoveries for a repo through its enforced backoff. When the
        # bounded map is full, leave older work first in line for polling.
        for key, candidate in self._discover():
            if len(self._carry) < _MAX_CANDIDATES:
                self._carry.setdefault(key, candidate)
        repos: dict[Repository, dict[str, tuple[WatchOwner, Record, Repository | None]]] = {}
        local = []
        for key, candidate in self._carry.items():
            repo = candidate[2]
            if repo is None:
                local.append(key)
            else:
                if self.effects is not None:
                    repos.setdefault(repo, {})[key] = candidate

        def collect(candidate: tuple[WatchOwner, Record, Repository | None]) -> None:
            owner, record, _ = candidate
            self._carry.pop(record.watch_id, None)
            try:
                self._collect(owner, record)
            except (OSError, ValueError):
                return

        for key in local[:_ROOTS_PER_STEP]:
            collect(self._carry[key])
        # At most one repo's HTTP requests in a step. Round-robin due repos;
        # a throttled repo does not prevent the next repo from being admitted.
        groups = list(repos.items())
        if groups:
            start = self._offset % len(groups)
            for index in (*range(start, len(groups)), *range(start)):
                repo, candidates = groups[index]
                if poll_repo(self.lease, repo, candidates, collect, **poll_options):
                    self._offset = index + 1
                    break

    def _collect_incoming(self, row: Record) -> None:
        incoming = self.incoming
        assert incoming is not None
        selector = external_selector(row.spec)
        with incoming.handoff.effects.open_reference(incoming.audience(), selector, expected=bound_grant(row)) as (_, evidence):
            result = collect_run_attempt(selector, evidence) if isinstance(selector, RunAttempt) else collect_pr_checks(selector, evidence)
        if result is None:
            return
        proof = incoming.proof(row, result)
        with incoming.open() as ledger:
            settled = ledger.settle(row, result, effect=incoming.collection_effect(proof, evidence))
        if settled:
            self.hint(incoming.audience().owner)

    def _collect(self, owner: WatchOwner, record: Record) -> None:
        if record.spec["selector"] == "child":
            result = owner.child_result(self.lease, record.spec["handle"])
            if result is not None:
                with owner.open(self.lease) as ledger:
                    settled = ledger.settle(record, result)
                if settled:
                    self.hint(owner)
            return
        if self.effects is None:
            return
        selector = external_selector(record.spec)
        grant = bound_grant(record)
        with self.effects.open(owner, selector, expected=grant) as (issuer_grant, evidence):
            if isinstance(selector, RunAttempt):
                result = collect_run_attempt(selector, evidence)
            else:
                result = collect_pr_checks(selector, evidence)
        if result is None:
            return
        evidence.require_current()
        # Recheck provider authority without a ledger lock; the original evidence
        # must still be current when either local effect actually happens.
        with self.effects.open(owner, selector, expected=issuer_grant.binding()) as (_, proof):
            verify_selector(selector, proof, result)
        with owner.open(self.lease) as ledger:
            if not ledger.settle(record, result, effect=proof.effect_with(evidence)):
                return
            settled, = ledger.records(lambda row: row.watch_id == record.watch_id)
        with self.effects.open(owner, selector, expected=grant) as (_, hint_proof):
            verify_selector(selector, hint_proof, settled.result)
        with owner.open(self.lease) as ledger, hint_proof.effect_with(evidence):
            if ledger.records(lambda row: row.watch_id == record.watch_id) == (settled,):
                self.hint(owner)
