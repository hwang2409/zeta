"""Discovery feeds one cross-process election per canonical repository."""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any

from ..core.session_files import session_root
from ..storage_format import WriterLease
from .ledger import Record
from .polling import Repository, poll_repo
from .references import WatchOwner, pending_watches
from .service import _selector, poll_evidence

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
                    yield row.watch_id, (owner, row, repo)
            except (OSError, ValueError):
                continue

    def step(self, **poll_options: Any) -> None:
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
                repos.setdefault(repo, {})[key] = candidate

        def collect(candidate: tuple[WatchOwner, Record, Repository | None]) -> None:
            owner, record, _ = candidate
            self._carry.pop(record.watch_id, None)
            try:
                settled = poll_evidence(self.lease, owner, record)
            except (OSError, ValueError):
                return
            if settled:
                self.hint(owner)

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
