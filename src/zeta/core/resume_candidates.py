"""Recent sessions of one project that a resume would bring back with unfinished children.

Reads only compact state: session metadata, the runtime owner hint, each node's
``session_state.json`` child markers, and each child's ``agent_lifecycle.json`` and
cancel marker. It never reads a conversation transcript. A row counts the children the
restart recovery rule keeps (``marker_resumes``), at any depth: a recoverable child under
a settled one is re-homed by recovery, so it still resumes.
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
    LoadedAgentLifecycle,
    MissingAgentLifecycle,
    _parse_agent_state,
    read_agent_lifecycle_state,
)
from .checkpoints import load_session_json
from .child_runs import marker_resumes
from .session import SessionManager
from .session_execution import session_owner_status
from .session_files import child_directory, read_session_file, session_directory

logger = logging.getLogger(__name__)

RESUME_CANDIDATE_LIMIT = 3
# Bounds one tree walk; deeper or wider trees are not read further.
_MAX_TREE_NODES = 2048


@dataclass(frozen=True, slots=True)
class ResumeCandidate:
    session_id: str
    name: str
    updated_at: str
    resumable_children: int
    # The newest resumable child's own description: names what the session runs.
    latest_child: str

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id, "name": self.name, "updated_at": self.updated_at,
            "resumable_children": self.resumable_children, "latest_child": self.latest_child,
        }


def resume_candidates(
    manager: SessionManager,
    *,
    project_id: str | None,
    cwd: str,
    exclude: str = "",
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[ResumeCandidate, ...]:
    """The newest three sessions of ``project_id`` (by the shared session project rule),
    or with no project the sessions stored at ``cwd``, that no process owns and that have
    children a resume recovers. ``cancelled`` stops the walk between sessions."""

    projects = _projects(manager)
    resolver = SessionProjects(projects) if projects is not None else None
    registered = {project.project_id for project in projects or ()}
    here = os.path.realpath(cwd) if cwd else None
    candidates: list[ResumeCandidate] = []
    for metadata in manager.list_sessions_read_only():
        if cancelled() or len(candidates) == RESUME_CANDIDATE_LIMIT:
            break
        if metadata.session_id == exclude:
            continue
        known = metadata.project_id in registered
        if project_id is None:
            if here is None or os.path.realpath(metadata.cwd) != here:
                continue
        elif known and metadata.project_id != project_id:
            continue
        found = _resumable_children(manager.sessions_dir, metadata.session_id)
        if found is None:
            continue
        if project_id is not None and not known and not _in_project(resolver, metadata, project_id):
            continue
        candidates.append(ResumeCandidate(metadata.session_id, metadata.name, metadata.updated_at, *found))
    return tuple(candidates)


def _projects(manager: SessionManager) -> Sequence[Project] | None:
    registry = manager.project_registry
    try:
        return registry.list_projects_read_only() if registry is not None else None
    except (ProjectRegistryError, OSError, ValueError):
        return None  # unknown: stored project ids decide, as serve's list filter does


def _in_project(resolver: SessionProjects | None, metadata: Any, project_id: str) -> bool:
    if resolver is None:
        return metadata.project_id == project_id
    try:
        return resolver.project(metadata.project_id, metadata.cwd) == project_id
    except ProjectRegistryError:
        return metadata.project_id == project_id


def _resumable_children(sessions_dir: Path, session_id: str) -> tuple[int, str] | None:
    """Count and newest description of the children a resume recovers; None when there
    are none, another process owns the session, or its state cannot be read."""
    path = sessions_dir / session_id
    try:
        with session_directory(sessions_dir, session_id) as (_, directory_fd):
            if session_owner_status(directory_fd)[0]:
                return None
            found: list[str] = []
            _walk(directory_fd, path, _state(directory_fd, path), found, [0])
    except (OSError, TypeError, ValueError) as exc:
        if not isinstance(exc, FileNotFoundError):
            logger.warning("Skipping resume candidate %s: %s", session_id, exc)
        return None
    return (len(found), found[-1]) if found else None


def _walk(node_fd: int, node_path: Path, state: dict[str, Any], found: list[str], visited: list[int]) -> None:
    markers = _parse_agent_state(state, node_path / "session_state.json")["agent_children"]
    for marker in markers.values():
        visited[0] += 1
        name = Path(marker["child_session_path"]).name
        if visited[0] > _MAX_TREE_NODES or not (name.isascii() and name.isdecimal()):
            continue
        child_path = node_path / "agents" / name
        with ExitStack() as scope:
            try:
                agents_fd = scope.enter_context(child_directory(node_fd, "agents"))
                child_fd = scope.enter_context(child_directory(agents_fd, name))
            except FileNotFoundError:
                if marker_resumes(marker, None, canceled=False):
                    found.append(marker["description"])  # registered, not started: recovery starts it
                continue
            lifecycle = read_agent_lifecycle_state(child_fd, child_path / "agent_lifecycle.json")
            child_state = _state(child_fd, child_path)
            loaded = lifecycle.value if isinstance(lifecycle, LoadedAgentLifecycle) else None
            if (loaded is not None or isinstance(lifecycle, MissingAgentLifecycle)) and marker_resumes(
                marker, loaded, canceled=child_state.get("agent_canceled") is not None,
            ):
                found.append(marker["description"])
            # A settled child's recoverable descendants move up on recovery and resume.
            _walk(child_fd, child_path, child_state, found, visited)


def _state(node_fd: int, node_path: Path) -> dict[str, Any]:
    try:
        value = load_session_json(read_session_file(node_fd, "session_state.json"))
    except FileNotFoundError:
        return {}
    if type(value) is not dict:
        raise ValueError(f"{node_path / 'session_state.json'} is not a JSON object")
    return value
