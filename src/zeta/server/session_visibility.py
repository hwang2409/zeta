"""The one rule for which stored top-level sessions a serve connection may read or resume.

Every connection's scope is the project of serve's launch cwd, captured once at startup
(None for a confirmed project-less launch); the client cannot choose or widen it. One
move only: a project-less scope becomes P (None -> P, at most once) when P is registered
with its root exactly at the launch cwd, both compared by real path; a project at an
ancestor or a child folder does not move it, and a P scope never moves. A
stored session counts as its ``project_id`` when that project is in the registry; else
(no project, or a deleted one) it counts as the project its stored cwd resolves into,
through the same resolver the launch scope uses. It is visible when that equals the scope
(None equals None). One exemption, for that one session id only: resume may continue a
session resident in this serve right now (attached, or parked in its reconnect grace).
The attached session's own history, content, and child runs go through the resident
methods, which this rule does not cover.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..core.checkpoints import ConversationIntegrityError, load_session_json
from ..core.project_context import (
    ProjectDiscovery,
    resolve_project_context_from_projects,
)
from ..core.session import SessionError, SessionNotFoundError
from ..core.session_files import child_directory, read_session_file, session_root
from ..core.session_metadata import META_VERSION
from ..project_context.session_project import (
    SessionProjects,
    discover,
    known_project,
    resolve,
    session_project,
)
from ..project_registry import Project, ProjectRegistry, ProjectRegistryError
from .protocol import ErrorDescriptor, ProtocolError, resource_error

if TYPE_CHECKING:
    from ..core.session import SessionManager
    from ..core.session_metadata import SessionMetadata
    from ..runtime.role_resume import RoleOpenedSession
    from .runtime import ServerRuntime
    from .server import ZetaServer


READ_SCOPE_MODES = ("launch", "home")


def validate_read_scope_mode(mode: str) -> Literal["launch", "home"]:
    if mode == "launch":
        return "launch"
    if mode == "home":
        return "home"
    raise ValueError("read_scope must be 'launch' or 'home'")


class ReadScope:
    """The server's read scope. Every pair shares one object, so a move is seen by all of them."""

    def __init__(
        self,
        project_id: str | None,
        launch: ProjectDiscovery | None = None,
        *,
        launch_cwd: str | None = None,
        mode: Literal["launch", "home"] = "launch",
    ) -> None:
        self.mode: Literal["launch", "home"] = validate_read_scope_mode(mode)
        self._project_id = project_id  # None is the project-less scope
        self._launch = launch  # set only while a launch scope may still move None -> P
        self._lock = threading.Lock()
        self.launch_cwd = launch_cwd  # serve's launch directory, when it was captured

    @classmethod
    def at_launch(cls, projects: Sequence[Project], cwd: str | Path) -> ReadScope:
        discovery = discover(cwd)
        project_id = resolve(projects, discovery)
        return cls(project_id, discovery if project_id is None else None, launch_cwd=str(cwd))

    @classmethod
    def home(cls, *, launch_cwd: str | Path | None = None) -> ReadScope:
        return cls(None, None, launch_cwd=None if launch_cwd is None else str(launch_cwd), mode="home")

    @property
    def is_home(self) -> bool:
        return self.mode == "home"

    @property
    def project_id(self) -> str | None:
        return self._project_id

    def resolve(self, projects: Sequence[Project]) -> str | None:
        """The scope against the current registry: the one None -> P move happens here."""
        launch = self._launch
        found = None if launch is None else resolve_project_context_from_projects(launch, tuple(projects))
        root = None if found is None else found.canonical_integration_root
        if root is not None and os.path.realpath(root) == os.path.realpath(launch.cwd):
            with self._lock:
                if self._launch is not None:
                    self._project_id, self._launch = found.project_id, None
        return self._project_id


def read_scope(runtime: ServerRuntime) -> ReadScope:
    """Raise ``state_unavailable`` when the launch scope was not resolved."""
    try:
        return runtime.launch_scope
    except ProjectRegistryError:
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None


def list_scope(server: ZetaServer) -> ReadScope | None:
    """The scope for a list's ``in_scope`` flags, or None (every flag unknown) when it was
    not resolved: a list does not fail on it."""
    try:
        return server.read_scope()
    except ProtocolError:
        return None


class ListedSessions:
    """The rule above for the rows of one session list request. It reads the registry
    once and resolves each distinct stored cwd at most once. A list never fails or hides
    a row because of it: what cannot be resolved is unknown (``None``). The flag does not
    apply the resident exemption, which only ``resume`` grants."""

    def __init__(self, projects: Sequence[Project] | None, scope: ReadScope | None) -> None:
        self._projects = projects
        self._scope_id: str | None = None
        self._home = scope is not None and scope.is_home
        self._scope_known = self._home
        self._resolver = SessionProjects(projects) if projects is not None else None
        if scope is not None and not self._home and projects is not None:
            try:
                self._scope_id = scope.resolve(projects)
            except (ProjectRegistryError, OSError, ValueError):
                pass  # Unknown scope does not prevent project filtering.
            else:
                self._scope_known = True

    @classmethod
    def read(cls, registry: ProjectRegistry | None, scope: ReadScope | None) -> ListedSessions:
        """Read without the identity lock; an unavailable registry makes resolution unknown."""
        try:
            projects = registry.list_projects_read_only() if registry is not None else None
        except (ProjectRegistryError, OSError, ValueError):
            projects = None
        return cls(projects, scope)

    @property
    def projects(self) -> Sequence[Project]:
        """The registry snapshot; empty when it could not be read."""
        return self._projects or ()

    def project(self, metadata: SessionMetadata) -> str | None:
        """The project the session counts as. Raise ``ProjectRegistryError`` when unknown."""
        if self._resolver is None:
            raise ProjectRegistryError("cannot read the project registry")
        return self._resolver.project(metadata.project_id, metadata.cwd)

    def require_project(self, project_id: str) -> None:
        if self._projects is None:
            raise ProtocolError(
                ErrorDescriptor.STATE_READ_UNAVAILABLE, "state unavailable", {"retryable": True},
            )
        if not known_project(self._projects, project_id):
            raise ProtocolError(
                ErrorDescriptor.PROJECT_NOT_FOUND, f"project not found: {project_id}", {"project_id": project_id},
            )

    def filter_project(self, metadata: SessionMetadata) -> str | None:
        """The project used for filtering and counts, falling back to the stored id."""
        try:
            return self.project(metadata)
        except ProjectRegistryError:
            return metadata.project_id

    def scope_project(self) -> str | None:
        """The scope's project (None: project-less). Raise ``ProjectRegistryError`` when unknown."""
        if not self._scope_known:
            raise ProjectRegistryError("cannot resolve the read scope")
        return self._scope_id

    def in_scope(self, metadata: SessionMetadata) -> bool | None:
        """Whether the rule lets this connection read the session; None when unknown."""
        if self._home:
            return True
        if not self._scope_known:
            return None
        try:
            return self.project(metadata) == self._scope_id
        except ProjectRegistryError:
            return None


def visible_sessions(
    scope: ReadScope | None, manager: SessionManager, session_ids: Iterable[str],
) -> frozenset[str]:
    """Blocking: the given stored top-level sessions the rule lets this connection read.
    An unresolved scope or registry, or an unreadable session, is not visible."""
    if scope is None:
        return frozenset()
    listed = ListedSessions.read(manager.project_registry, scope)
    visible = set()
    for session_id in set(session_ids):
        try:
            metadata = manager.read_metadata(session_id)
        except (SessionError, OSError, ValueError):
            continue
        if listed.in_scope(metadata):
            visible.add(session_id)
    return frozenset(visible)


def require_visible(
    scope: ReadScope, registry: ProjectRegistry | None, metadata: SessionMetadata, *, resident: bool = False,
) -> None:
    """``resident``: the exemption above, for this session only. The error names the
    scope, never the session's project, so it does not disclose it."""
    if not resident:
        _require_visible(scope, registry, metadata.session_id, metadata.project_id, metadata.cwd)


def _require_visible(
    scope: ReadScope, registry: ProjectRegistry | None, session_id: str, project_id: str | None, cwd: str | None,
) -> None:
    """``cwd`` None (delete of an unvalidated meta.json only): a known ``project_id`` is
    checked; otherwise the session's project cannot be known and it passes."""
    if scope.is_home:
        return
    try:
        if registry is None:
            raise ProjectRegistryError("no project registry")
        projects = registry.list_projects_read_only()
        scope_id = scope.resolve(projects)
        if cwd is None and not known_project(projects, project_id):
            return
        project_id = session_project(projects, project_id, cwd)
    except (ProjectRegistryError, OSError, ValueError):
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    if project_id != scope_id:
        descriptor = ErrorDescriptor.SESSION_OUT_OF_SCOPE
        raise ProtocolError(descriptor, descriptor.meaning, {
            "reason": descriptor.data_code, "session_id": session_id,
            "scope_project_id": scope_id,
        })


def _unvalidated_fields(sessions_dir: Path, session_id: str) -> tuple[str | None, str | None] | None:
    """The stored ``(project_id, cwd)`` of a meta.json that failed validation (cwd None
    when it has no non-empty string cwd), or None when its bytes are corrupt (not JSON,
    not an object, or neither a string project_id nor a cwd). Raise ``state_unavailable``
    when the file cannot be read or is a newer format."""
    try:
        with session_root(sessions_dir) as root_fd, child_directory(root_fd, session_id) as directory_fd:
            data = read_session_file(directory_fd, "meta.json")
    except (OSError, SessionError):  # missing meta.json included: it may still be being created
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    try:
        value = load_session_json(data)
    except ConversationIntegrityError:
        return None
    if not isinstance(value, Mapping):
        return None
    version = value.get("version")
    if type(version) is int and version > META_VERSION:
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE)
    cwd, project_id = value.get("cwd"), value.get("project_id")
    cwd = cwd if isinstance(cwd, str) and cwd else None
    # a non-string project_id names no project, so the stored cwd places the session, as for None
    project_id = project_id if isinstance(project_id, str) else None
    if cwd is None and project_id is None:
        return None
    return project_id, cwd


async def require_stored_visible(
    runtime: ServerRuntime, session_id: str, *, resident: bool = False, corrupt_ok: bool = False,
) -> None:
    """The check for one stored session by full id, off the event loop: resume and the
    writes by id (rename, delete, repair) call it before they change anything.
    ``corrupt_ok``: delete can still clean up a corrupt session. Only a meta.json whose
    bytes are corrupt passes (its project cannot be known); one that fails validation but
    still holds a cwd or a registered project_id is checked by them, and a missing meta.json,
    an unreadable directory, or a newer metadata version is refused."""
    await _require_stored(read_scope(runtime), runtime.manager, session_id, resident=resident, corrupt_ok=corrupt_ok)


async def read_watch_references(
    runtime: ServerRuntime, opened: RoleOpenedSession, *, local: bool,
) -> tuple[dict[str, str], ...]:
    """Exact attached role only. Never grant ordinary read access to an original."""
    if not local or runtime.opened is not opened or runtime.session_id != opened.record.current_root:
        return ()
    if opened.watches is None or not opened.record.handoff.refs:
        return ()
    try:
        await require_stored_visible(runtime, opened.record.current_root)
    except ProtocolError:
        return ()
    rows = await opened.watch_receipts()
    return rows if runtime.opened is opened else ()


async def require_session_visible(server: ZetaServer, session_id: str) -> None:
    """The same check for a sessionless read by id (telemetry evidence): serve's launch scope and
    manager. The resident exemption is decided here, per request: a session attached to, or parked
    in, this serve is visible."""
    resident = server.controllers.resident(session_id) is not None
    await _require_stored(server.read_scope(), server.manager, session_id, resident=resident, corrupt_ok=False)


async def _require_stored(
    scope: ReadScope, manager: SessionManager, session_id: str, *, resident: bool, corrupt_ok: bool,
) -> None:
    try:
        metadata = await asyncio.to_thread(manager.read_metadata, session_id)
    except SessionNotFoundError as exc:
        raise ProtocolError(ErrorDescriptor.SESSION_NOT_FOUND, str(exc), {"session_id": session_id}) from exc
    except SessionError:
        if not corrupt_ok:
            raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
        fields = await asyncio.to_thread(_unvalidated_fields, manager.sessions_dir, session_id)
        if fields is not None:
            await asyncio.to_thread(_require_visible, scope, manager.project_registry, session_id, *fields)
        return
    except OSError:
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    await asyncio.to_thread(require_visible, scope, manager.project_registry, metadata, resident=resident)
