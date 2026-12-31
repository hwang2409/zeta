"""Upgrade drain adapters for hosted roles: recoverability proof, host fence, drain kind.

The upgrade coordinator calls these through duck-typed protocols; this module
imports nothing from it. `ROLE_RECOVERABILITY` reads durable state only: it
takes no session execution lease, starts no work and writes nothing.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..core.agent_state import LoadedAgentLifecycle, read_agent_lifecycle_state
from ..core.session import read_session_metadata
from ..core.session_files import SessionError, child_directory, descend_directory
from ..core.store import ConversationIntegrityError
from ..core.store._child_runs import child_run_segments
from ..project_errors import ProjectRegistryError
from ..runtime.project_registry_state import project_registry
from ..session_incarnation import SessionOwner
from ..storage_format import StorageFormatError, open_writer
from ..watch.references import WatchOwner
from . import _DOMAIN, _read_document
from ._validation import RoleError, check_id
from .records import RoleRecord
from .references import open_roots, resolve_refs
from .watch_handoff import strict_store

if TYPE_CHECKING:
    from ..runtime.loop import AgentLoop
    from ..storage_format import WriterLease
    from .serve_reopen import RoleReopen

# Children a proof walks before it gives up (negative proof, never a partial one).
MAX_TREE_CHILDREN = 1024
_TERMINAL = frozenset({"completed", "canceled", "failed"})
_INVALID = (
    RoleError, SessionError, ProjectRegistryError, ConversationIntegrityError, StorageFormatError,
    OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError,
)


def _committed(lifecycle: object) -> bool:
    """A child whose durable lifecycle a restart resumes without lost work."""
    if not isinstance(lifecycle, LoadedAgentLifecycle):
        return False
    state = lifecycle.value["state"]
    # Suspension already validated resume_mode (active, idle, parked) and any recovery_blocked reason.
    return state in _TERMINAL or state in {"parked", "suspended"}


def _tree_committed(root_fd: int, root: Path) -> bool:
    budget = MAX_TREE_CHILDREN

    def walk(fd: int, path: Path) -> bool:
        nonlocal budget
        with ExitStack() as stack:
            try:
                agents = stack.enter_context(child_directory(fd, "agents"))
            except FileNotFoundError:
                return True
            for name in sorted(os.listdir(agents)):
                if not name.isdigit():
                    continue
                budget -= 1
                child_path = path / "agents" / name
                with child_directory(agents, name) as child:
                    if budget < 0 or not _committed(read_agent_lifecycle_state(child, child_path)):
                        return False
                    if not walk(child, child_path):
                        return False
        return True

    return walk(root_fd, root)


def _lead_committed(fds: dict[str, int], record: RoleRecord, home: Path) -> bool:
    allowed = {record.current_root, record.handoff.source_root}
    for lane in record.lanes:
        slot = lane.lead
        if slot is None or slot.run_id is None:
            continue  # vacant, unbound or held: the reopened host reconciles it idempotently
        source = slot.reservation.source_root
        if source not in allowed or source not in fds:
            return False
        segments = child_run_segments(source, slot.run_id)
        path = home / "sessions" / source
        components = tuple(part for segment in segments for part in ("agents", str(segment)))
        with descend_directory(fds[source], components) as directory:
            lifecycle = read_agent_lifecycle_state(directory, path.joinpath(*components))
        if not _committed(lifecycle) or lifecycle.value.get("handle") != slot.run_id:
            return False
    return True


def _watch_refs_resolve(lease: WriterLease, record: RoleRecord) -> bool:
    for ref in record.handoff.refs:
        if ref.kind not in {"watch_receipt", "watch_transfer"}:
            continue
        assert ref.incarnation is not None  # RoleRef validation requires it for watch refs
        with WatchOwner(SessionOwner(ref.source_root, ref.incarnation)).open(lease) as ledger:
            if len(ledger.records(lambda row, watch_id=ref.item_id: row.watch_id == watch_id)) != 1:
                return False
    return True


def _recoverable(home: Path, session_id: str) -> bool:
    check_id(session_id)
    with open_writer(home) as lease:
        project_id = read_session_metadata(home / "sessions", session_id).project_id
        if project_id is None:
            return False
        registry = project_registry(home / "projects", _storage_lease=lease)
        with registry._project_lock(project_id, _DOMAIN, exclusive=False) as fd:
            roles = _read_document(fd, project_id)
        record = next((role for role in roles.values() if role.current_root == session_id), None)
        if record is None:
            return False
        refs = record.handoff.refs
        anchors = (record.handoff.source_root, record.current_root)
        with ExitStack() as stack:
            # Internal proof, not an access grant: the role already owns every reference it carries.
            fds = stack.enter_context(open_roots(home, project_id, anchors, refs, lambda *_: True))
            resolve_refs(fds, refs, project_id)
            if not _watch_refs_resolve(lease, record):
                return False
            with strict_store(lease, session_id, fds[session_id]) as store:
                if store.delivery_fold.staged_watch_inputs:
                    return False
            return _tree_committed(fds[session_id], home / "sessions" / session_id) and _lead_committed(
                fds, record, home,
            )


class RoleRecoverability:
    """`RecoverableStateCheck` for a parked role root; safe to run in a worker thread."""

    def is_state_recoverable(self, *, home: Path, session_id: str, attempt_id: str) -> bool:
        """True only when a restart of this current role root loses nothing.

        The role document decodes, `session_id` is a role's current root, every
        handoff reference resolves, no watch input is staged, every child in
        the tree is terminal, parked or suspended with a committed lifecycle,
        and every bound lane lead is such a child of an allowed source root.
        Any doubt is a negative proof. `attempt_id` only scopes the caller's proof.
        """
        try:
            return _recoverable(Path(home), session_id)
        except _INVALID:
            return False


ROLE_RECOVERABILITY = RoleRecoverability()


@dataclass(frozen=True, slots=True)
class DrainKind:
    """How one hosted root can finish an upgrade drain."""

    kind: Literal["finished", "parked_recoverable"]
    children_terminal: bool


def drain_kind(loop: AgentLoop) -> DrainKind:
    """Classify a fenced root on its owning loop; reads only in-memory child state.

    Every live child of a role root that is parked on a committed lifecycle
    counts as drained (`parked_recoverable`): `ROLE_RECOVERABILITY` then proves
    the durable state. Any other live child keeps `children_terminal` false.
    """
    owner = loop._background_owner
    live = owner.active_instance_ids
    if not live:
        return DrainKind("finished", True)
    if getattr(loop, "_role_opened", None) is None:
        return DrainKind("finished", False)
    for run_id in live:
        store = owner.store_for_run(run_id)
        lifecycle = store.agent_lifecycle() if store is not None else None
        if lifecycle is None or lifecycle.get("state") != "parked":
            return DrainKind("finished", False)
    return DrainKind("parked_recoverable", True)


def mark_drained(loop: AgentLoop) -> None:
    """The upgrade drain calls this for each root it stops, so the root's next start shows the resume line.

    It marks the root's execution lease `resume_pending`; the mark survives the
    clean close that follows. May block (lease mutex): call off-loop.
    """
    loop.store.execution_lease.mark_resume_pending()


class RoleHost:
    """The upgrade fence for the roles this host owns: pause stops autonomous starts.

    `pause()` is wired to the host fence's `close_admission`, `resume()` to
    `reopen_admission`. Pause stops new watch collection on every hosted role
    root (settlements of admitted work continue), lane supervisors start no
    lead, and serve's re-host tick (`reopen`) opens no root. Resume restarts
    collection, rescans every lane supervisor and wakes the same tick worker.
    """

    def __init__(self, roots: Callable[[], Iterable[AgentLoop]]) -> None:
        self._roots = roots
        self.paused = False
        self.reopen: RoleReopen | None = None

    def _role_loops(self) -> Iterator[AgentLoop]:
        for loop in self._roots():
            if getattr(loop, "_role_opened", None) is not None:
                yield loop

    def pause(self) -> None:
        self.paused = True
        for loop in self._role_loops():
            if loop._runtime_watches is not None:
                loop._runtime_watches.pause_collection()

    def resume(self) -> None:
        self.paused = False
        for loop in self._role_loops():
            if loop._runtime_watches is not None:
                loop._runtime_watches.resume_collection()
            if loop._lane_supervisor is not None:
                loop._lane_supervisor.poke()
        if self.reopen is not None:
            self.reopen.wake()

    def inventory(self) -> tuple[str, ...] | None:
        """The role roots this host owns, for the drain proof; None while a re-host open is in flight."""
        if self.reopen is not None and self.reopen.in_flight:
            return None
        return tuple(sorted(loop.store.session_id for loop in self._role_loops()))


__all__ = [
    "MAX_TREE_CHILDREN", "ROLE_RECOVERABILITY", "DrainKind", "RoleHost", "RoleRecoverability", "drain_kind",
    "mark_drained",
]
