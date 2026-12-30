"""Recent sessions of one project that a resume would bring back with unfinished children.

Reads only compact state: session metadata, the runtime owner hint, each node's
``session_state.json`` child markers, and each child's ``agent_lifecycle.json`` and
cancel marker. It never reads a conversation transcript.

A row counts the children the restart recovery rule keeps (``marker_resumes``), at any
depth, and follows recovery's subtree decision: an immediate child of the root whose
subtree has a node another process owns, or a node whose lifecycle or state cannot be
read, is left as it is by recovery, so none of that subtree counts. A recoverable child
under a settled one is re-homed by recovery, so it still counts. What only transcripts
record (a completion notice, an accepted finish report) is not checked: a counted child
is unfinished by compact state, and recovery may still settle it.

Every scan has one work budget, charged one unit for each root's metadata and each
child file it reads (marker, lifecycle, state), and one byte budget charged at every
read, with a per-file byte limit. It stops at once when ``cancelled`` turns true, before
any read. A scan that runs out returns the rows it finished with ``complete`` false (no
rows when it ran out while listing roots, as it cannot know which are newest); it never
returns a partly counted row.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..project_context.session_project import SessionProjects
from ..project_registry import Project, ProjectRegistryError
from .agent_state import (
    BrokenAgentLifecycle,
    LoadedAgentLifecycle,
    _parse_agent_state,
    read_agent_lifecycle_state,
)
from .checkpoints import load_session_json
from .child_runs import marker_resumes
from .session import SessionManager
from .session_execution import session_owner_status
from .session_files import (
    SessionError,
    SessionFileTooLarge,
    child_directory,
    read_session_file,
    session_directory,
    session_root,
)
from .session_metadata import SessionMetadata

logger = logging.getLogger(__name__)

RESUME_CANDIDATE_LIMIT = 3
# Per scan: units (one per root metadata read and one per child), bytes over every read.
SCAN_WORK_BUDGET = 8192
SCAN_BYTE_BUDGET = 64 * 1024 * 1024
FILE_LIMIT = 4 * 1024 * 1024

Visible = Callable[[SessionMetadata], bool]


class ScanCancelled(Exception):
    """The caller gave up the scan; no result exists."""


class _BudgetSpent(Exception):
    pass


class _Deferred(Exception):
    """Recovery leaves this immediate-child subtree as it is."""


@dataclass(frozen=True, slots=True)
class ResumeCandidate:
    session_id: str
    name: str
    updated_at: str
    unfinished_children: int
    # The most recently started unfinished child's description (an unstarted one first).
    latest_child: str

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id, "name": self.name, "updated_at": self.updated_at,
            "unfinished_children": self.unfinished_children, "latest_child": self.latest_child,
        }


@dataclass(frozen=True, slots=True)
class ResumeScan:
    sessions: tuple[ResumeCandidate, ...]
    # False when a bound stopped the scan before it read every session it needed.
    complete: bool


def project_filter(projects: Sequence[Project] | None, project_id: str | None, cwd: str) -> Visible:
    """The sessions that count as ``project_id`` by the shared session project rule, with
    one registry snapshot; with no project, only those stored at ``cwd`` too. An unknown
    registry or an unresolvable session is not visible (fail closed)."""
    if projects is None:
        return lambda metadata: False
    resolver = SessionProjects(projects)
    here = os.path.realpath(cwd)

    def visible(metadata: SessionMetadata) -> bool:
        try:
            if resolver.project(metadata.project_id, metadata.cwd) != project_id:
                return False
        except ProjectRegistryError:
            return False
        return project_id is not None or os.path.realpath(metadata.cwd) == here

    return visible


def read_projects(manager: SessionManager) -> Sequence[Project] | None:
    registry = manager.project_registry
    try:
        return registry.list_projects_read_only() if registry is not None else None
    except (ProjectRegistryError, OSError, ValueError):
        return None


def resume_candidates(
    manager: SessionManager,
    *,
    visible: Visible,
    exclude: str = "",
    cancelled: Callable[[], bool] = lambda: False,
) -> ResumeScan:
    """The newest three ``visible`` sessions that no process owns and that have
    unfinished children a resume recovers. Raise ``ScanCancelled`` once ``cancelled``."""

    def check() -> None:
        if cancelled():
            raise ScanCancelled

    budget = _Budget(check)
    try:
        roots = _roots(manager.sessions_dir, budget)
    except _BudgetSpent:
        return ResumeScan((), complete=False)
    candidates: list[ResumeCandidate] = []
    for metadata in roots:
        check()
        if len(candidates) == RESUME_CANDIDATE_LIMIT:
            break
        if metadata.session_id == exclude or not visible(metadata):
            continue
        try:
            found = _unfinished_children(manager.sessions_dir, metadata.session_id, budget)
        except _BudgetSpent:
            return ResumeScan(tuple(candidates), complete=False)
        if found:
            candidates.append(ResumeCandidate(
                metadata.session_id, metadata.name, metadata.updated_at, len(found), _latest(found),
            ))
    return ResumeScan(tuple(candidates), complete=True)


class _Budget:
    def __init__(self, check: Callable[[], None]) -> None:
        self.check = check
        self.units = SCAN_WORK_BUDGET
        self.bytes = SCAN_BYTE_BUDGET

    def unit(self) -> None:
        self.check()
        self.units -= 1
        if self.units < 0:
            raise _BudgetSpent

    def read(self, directory_fd: int, name: str) -> bytes:
        """Every scanner read goes through here: one byte budget, one per-file limit."""
        self.check()
        try:
            data = read_session_file(directory_fd, name, limit=min(FILE_LIMIT, max(self.bytes, 0)))
        except SessionFileTooLarge:
            raise _BudgetSpent from None
        self.bytes -= len(data)
        return data


def _roots(sessions_dir: Path, budget: _Budget) -> list[SessionMetadata]:
    """Every readable root's metadata, newest first, read through the budget."""
    roots: list[SessionMetadata] = []
    with ExitStack() as scope:
        try:
            root_fd = scope.enter_context(session_root(sessions_dir))
        except FileNotFoundError:
            return []
        for name in os.listdir(root_fd):
            budget.unit()
            if name.startswith("."):
                continue  # private staging and coordination are not session entries
            try:
                with child_directory(root_fd, name) as directory_fd:
                    value = load_session_json(budget.read(directory_fd, "meta.json"))
                if not isinstance(value, dict):
                    continue
                metadata = SessionMetadata.from_dict(value, path=sessions_dir / name / "meta.json")
            except (OSError, SessionError, TypeError, ValueError):
                continue  # unreadable or not a session: never a row
            if metadata.session_id == name:
                roots.append(metadata)
    return sorted(roots, key=lambda item: item.updated_at, reverse=True)


# (started_at or None for a child not started yet, description)
_Found = list[tuple[str | None, str]]


def _latest(found: _Found) -> str:
    unstarted = [description for started, description in found if started is None]
    if unstarted:
        return unstarted[-1]
    return max((item for item in found), key=lambda item: item[0] or "")[1]


def _unfinished_children(sessions_dir: Path, session_id: str, budget: _Budget) -> _Found:
    path = sessions_dir / session_id
    found: _Found = []
    try:
        with session_directory(sessions_dir, session_id) as (_, root_fd):
            if session_owner_status(root_fd)[0]:
                return []
            for marker in _markers(root_fd, path, budget).values():
                subtree: _Found = []
                try:
                    _child(root_fd, path, marker, subtree, budget)
                except (_Deferred, OSError, TypeError, ValueError):
                    continue  # recovery leaves this subtree as it is; siblings still count
                found.extend(subtree)
    except (ScanCancelled, _BudgetSpent):
        raise
    except (OSError, TypeError, ValueError) as exc:
        if not isinstance(exc, FileNotFoundError):
            logger.warning("Skipping resume candidate %s: %s", session_id, exc)
        return []
    return found


def _child(parent_fd: int, parent_path: Path, marker: dict[str, Any], found: _Found, budget: _Budget) -> None:
    """Add this child and its descendants; raise ``_Deferred`` as recovery's subtree
    lease does (``acquire_recovery_subtree``) when any node of it cannot be decided."""
    budget.unit()
    name = Path(marker["child_session_path"]).name
    if not (name.isascii() and name.isdecimal()):
        return  # recovery opens no store for it and settles the marker
    path = parent_path / "agents" / name
    with ExitStack() as scope:
        try:
            agents_fd = scope.enter_context(child_directory(parent_fd, "agents"))
            child_fd = scope.enter_context(child_directory(agents_fd, name))
        except FileNotFoundError:
            if marker_resumes(marker, None, canceled=False):
                found.append((None, marker["description"]))  # registered, not started yet
            return
        if session_owner_status(child_fd)[0]:
            raise _Deferred
        lifecycle = read_agent_lifecycle_state(child_fd, path / "agent_lifecycle.json", read=budget.read)
        if isinstance(lifecycle, BrokenAgentLifecycle):
            raise _Deferred
        try:
            state = _state(child_fd, path, budget)
            markers = _parse_agent_state(state, path / "session_state.json")["agent_children"]
        except (TypeError, ValueError):
            raise _Deferred from None
        loaded = lifecycle.value if isinstance(lifecycle, LoadedAgentLifecycle) else None
        if marker_resumes(marker, loaded, canceled=state.get("agent_canceled") is not None):
            started = loaded.get("started_at") if loaded is not None else None
            found.append((started if type(started) is str else None, marker["description"]))
        for nested in markers.values():
            _child(child_fd, path, nested, found, budget)


def _markers(node_fd: int, node_path: Path, budget: _Budget) -> dict[str, dict[str, Any]]:
    return _parse_agent_state(_state(node_fd, node_path, budget), node_path / "session_state.json")["agent_children"]


def _state(node_fd: int, node_path: Path, budget: _Budget) -> dict[str, Any]:
    try:
        value = load_session_json(budget.read(node_fd, "session_state.json"))
    except FileNotFoundError:
        return {}
    if type(value) is not dict:
        raise ValueError(f"{node_path / 'session_state.json'} is not a JSON object")
    return value
