"""The one rule for which stored top-level sessions a serve connection may read or resume.

Every connection's scope is the project of serve's launch cwd, captured once at startup
(None for a confirmed project-less launch); the client cannot choose or widen it. A
session is visible only when its project_id equals the scope (None equals None). One
exemption, for that one session id only: resume may continue a session resident in this
serve right now (attached, or parked in its reconnect grace), and a connection may read
the session it is attached to, so a session created in another project keeps its chat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..project_registry import ProjectRegistryError
from .protocol import ErrorDescriptor, ProtocolError, resource_error

if TYPE_CHECKING:
    from .runtime import ServerRuntime


@dataclass(frozen=True)
class ReadScope:
    project_id: str | None  # None is the project-less scope


def read_scope(runtime: ServerRuntime) -> ReadScope:
    """Raise ``state_unavailable`` when the launch scope was not resolved."""
    try:
        return ReadScope(runtime.launch_project_id)
    except ProjectRegistryError:
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None


def visible(scope: ReadScope, project_id: str | None) -> bool:
    return project_id == scope.project_id


def require_visible(
    scope: ReadScope, session_id: str, project_id: str | None, *, resident: bool = False,
) -> None:
    """``resident``: the exemption above, for this ``session_id`` only. The error names
    the scope, never the target's project, so it does not disclose it."""
    if not resident and not visible(scope, project_id):
        descriptor = ErrorDescriptor.SESSION_OUT_OF_SCOPE
        raise ProtocolError(descriptor, descriptor.meaning, {
            "reason": descriptor.data_code, "session_id": session_id, "scope_project_id": scope.project_id,
        })
