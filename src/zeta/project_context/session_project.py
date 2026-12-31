"""The project a stored session counts as: one rule for serve's lists and scope checks
and for the TUI's first-screen resume rows.

A session counts as its stored ``project_id`` when that project is in the registry; else
(no project, or a deleted one) as the project its stored cwd resolves into.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..core.project_context import (
    ProjectDiscovery,
    discover_project,
    resolve_project_context_from_projects,
)
from ..core.session import login_home
from ..project_registry import Project, ProjectRegistryError


def discover(cwd: str | Path) -> ProjectDiscovery:
    discovery = discover_project(cwd, user_home=login_home())
    # git fails in a removed directory too; that path is still matched by containment
    if discovery.git_unavailable and (not discovery.eligible or discovery.cwd.exists()):
        raise ProjectRegistryError("cannot resolve the directory's project")
    return discovery


def resolve(projects: Sequence[Project], discovery: ProjectDiscovery) -> str | None:
    project = resolve_project_context_from_projects(discovery, tuple(projects))
    return project.project_id if project is not None else None


def cwd_project(projects: Sequence[Project], cwd: str | Path) -> str | None:
    """The project the session project resolver puts ``cwd`` in. The resolver uses the
    real path (symlinks followed, ``..`` removed); a cwd that no longer exists is matched
    by that path. Raise ``ProjectRegistryError`` when git cannot answer for it."""
    return resolve(projects, discover(cwd))


def known_project(projects: Sequence[Project], project_id: str | None) -> bool:
    return project_id is not None and any(project.project_id == project_id for project in projects)


def session_project(projects: Sequence[Project], project_id: str | None, cwd: str) -> str | None:
    if known_project(projects, project_id):
        return project_id
    return cwd_project(projects, cwd)  # project-less, or its project was deleted


class SessionProjects:
    """The rule above for many sessions: one registry snapshot, and each distinct stored
    cwd resolved at most once (a failure is remembered too)."""

    def __init__(self, projects: Sequence[Project]) -> None:
        self.projects = projects
        self._cwds: dict[str, str | None] = {}
        self._unresolved: set[str] = set()

    def project(self, project_id: str | None, cwd: str) -> str | None:
        """Raise ``ProjectRegistryError`` when the cwd's project cannot be resolved."""
        if known_project(self.projects, project_id):
            return project_id
        if cwd not in self._cwds and cwd not in self._unresolved:
            try:
                self._cwds[cwd] = cwd_project(self.projects, cwd)
            except (ProjectRegistryError, OSError, ValueError):
                self._unresolved.add(cwd)
        if cwd in self._unresolved:
            raise ProjectRegistryError("cannot resolve the directory's project")
        return self._cwds[cwd]
