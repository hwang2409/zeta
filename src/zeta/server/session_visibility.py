"""The one rule for which stored top-level sessions a serve connection may read or resume.

Every connection's scope is the project of serve's launch cwd, captured once at startup
(None for a confirmed project-less launch); the client cannot choose or widen it. One
move only: a project-less scope becomes the project that is later registered around the
launch cwd (None -> P, at most once); a P scope never moves. A
stored session counts as its ``project_id`` when that project is in the registry; else
(no project, or a deleted one) it counts as the project its stored cwd resolves into,
through the same resolver the launch scope uses. It is visible when that equals the scope
(None equals None). One exemption, for that one session id only: resume may continue a
session resident in this serve right now (attached, or parked in its reconnect grace).
The attached session's own history, content, and child runs go through the resident
methods, which this rule does not cover.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.project_context import (
    ProjectDiscovery,
    discover_project,
    resolve_project_context_from_projects,
)
from ..core.session import login_home
from ..project_registry import Project, ProjectRegistry, ProjectRegistryError
from .protocol import ErrorDescriptor, ProtocolError, resource_error

if TYPE_CHECKING:
    from ..core.session_metadata import SessionMetadata
    from .runtime import ServerRuntime


class ReadScope:
    """The launch scope. Every pair shares one object, so a move is seen by all of them."""

    def __init__(self, project_id: str | None, launch: ProjectDiscovery | None = None) -> None:
        self._project_id = project_id  # None is the project-less scope
        self._launch = launch  # set only while the scope may still move None -> P
        self._lock = threading.Lock()

    @classmethod
    def at_launch(cls, projects: Sequence[Project], cwd: str | Path) -> ReadScope:
        discovery = _discover(cwd)
        project_id = _resolve(projects, discovery)
        return cls(project_id, discovery if project_id is None else None)

    @property
    def project_id(self) -> str | None:
        return self._project_id

    def resolve(self, projects: Sequence[Project]) -> str | None:
        """The scope against the current registry: the one None -> P move happens here."""
        launch = self._launch
        if launch is not None and (found := _resolve(projects, launch)) is not None:
            with self._lock:
                if self._launch is not None:
                    self._project_id, self._launch = found, None
        return self._project_id


def read_scope(runtime: ServerRuntime) -> ReadScope:
    """Raise ``state_unavailable`` when the launch scope was not resolved."""
    try:
        return runtime.launch_scope
    except ProjectRegistryError:
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None


def _discover(cwd: str | Path) -> ProjectDiscovery:
    discovery = discover_project(cwd, user_home=login_home())
    # git fails in a removed directory too; that path is still matched by containment
    if discovery.git_unavailable and (not discovery.eligible or discovery.cwd.exists()):
        raise ProjectRegistryError("cannot resolve the directory's project")
    return discovery


def _resolve(projects: Sequence[Project], discovery: ProjectDiscovery) -> str | None:
    project = resolve_project_context_from_projects(discovery, tuple(projects))
    return project.project_id if project is not None else None


def cwd_project(projects: Sequence[Project], cwd: str | Path) -> str | None:
    """The project the session project resolver puts ``cwd`` in. The resolver uses the
    real path (symlinks followed, ``..`` removed); a cwd that no longer exists is matched
    by that path. Raise ``ProjectRegistryError`` when git cannot answer for it."""
    return _resolve(projects, _discover(cwd))


def _session_project(projects: Sequence[Project], project_id: str | None, cwd: str) -> str | None:
    if project_id is not None and any(project.project_id == project_id for project in projects):
        return project_id
    return cwd_project(projects, cwd)  # project-less, or its project was deleted


def require_visible(
    scope: ReadScope, registry: ProjectRegistry | None, metadata: SessionMetadata, *, resident: bool = False,
) -> None:
    """``resident``: the exemption above, for this session only. The error names the
    scope, never the session's project, so it does not disclose it."""
    if resident:
        return
    try:
        if registry is None:
            raise ProjectRegistryError("no project registry")
        projects = registry.list_projects_read_only()
        scope_id = scope.resolve(projects)
        project_id = _session_project(projects, metadata.project_id, metadata.cwd)
    except (ProjectRegistryError, OSError, ValueError):
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    if project_id != scope_id:
        descriptor = ErrorDescriptor.SESSION_OUT_OF_SCOPE
        raise ProtocolError(descriptor, descriptor.meaning, {
            "reason": descriptor.data_code, "session_id": metadata.session_id,
            "scope_project_id": scope_id,
        })
