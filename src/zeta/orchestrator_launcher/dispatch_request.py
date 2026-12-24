"""The closed mesh control body and its complete-byte screening rule."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..authority import wire
from ..core.session_operation import operation_id_bytes
from ..memory.safety import contains_secret
from ..worktrees.request import canonical_wire_worktree
from .request import Control, Spawn, bounded_text, decode_request

MAX_REQUEST_BYTES = 65_536
ACTIONS = frozenset({"spawn", "stop", "restart", "child.spawn", "child.cancel"})
LAUNCHER_TITLE = "zeta orchestrator request v1"


def capability_for(action: str) -> str:
    wire.enum(action, ACTIONS)
    return "child.spawn" if action == "child.spawn" else "work.request"


def body_digest(body: bytes) -> str:
    return wire.sha(b"zeta.orchestrator.carrier-body.v1\0" + body)[7:]


@dataclass(frozen=True, slots=True)
class ChildRequest:
    action: str
    parent_session_id: str
    wire_params: dict = field(repr=False)


@dataclass(frozen=True, slots=True)
class DispatchRequest:
    canonical: bytes = field(repr=False)
    request: Spawn | Control | ChildRequest = field(repr=False)

    @property
    def action(self) -> str:
        return self.request.action

    @property
    def capability(self) -> str:
        return capability_for(self.action)

    def require_binding(self, *, capability: str, project: str, session: str) -> None:
        wire.require(capability == self.capability, "capability_mismatch")
        wire.pattern(session, r"[0-9a-f]{32}")
        request = self.request
        matched = (request.parent_session_id == session if isinstance(request, ChildRequest)
                   else request.project_id == project)
        wire.require(matched, "target_mismatch")


def _child(row: dict) -> ChildRequest:
    action = row["action"]
    if action == "child.spawn":
        wire.exact(row, "version action agent_type model operation_id parent_session_id task worktree")
    else:
        wire.exact(row, "version action parent_session_id reason run_id")
    parent = wire.pattern(row["parent_session_id"], r"[0-9a-f]{32}")
    if action == "child.spawn":
        wire.exact(row["worktree"], "name base branch")
        operation_id_bytes(row["operation_id"])
        params = {"session_id": parent, "operation_id": row["operation_id"], "background": True,
                  "task": _nonblank(row["task"], MAX_REQUEST_BYTES),
                  "agent_type": _nonblank(row["agent_type"], 256),
                  "model": None if row["model"] is None else _nonblank(row["model"], 256),
                  "worktree": canonical_wire_worktree(row["worktree"])}
    else:
        wire.require(row["reason"] == "user_cancelled")
        params = {"session_id": parent, "run_id": _nonblank(row["run_id"], 256), "reason": "user_cancelled"}
    return ChildRequest(action, parent, params)


def _nonblank(value: object, maximum: int) -> str:
    text = bounded_text(value, maximum)
    wire.require(bool(text.strip()))
    return text


def decode_control(body: bytes) -> DispatchRequest:
    try:
        wire.require(type(body) is bytes and 0 < len(body) <= MAX_REQUEST_BYTES)
        row = wire.decode(body)
        wire.require(wire.canonical(row) == body)
        wire.require(type(row.get("version")) is int and row["version"] == 1)
        action = wire.enum(row.get("action"), ACTIONS)
        request = _child(row) if action.startswith("child.") else decode_request(body)
    except (ValueError, RecursionError):
        raise wire.AuthorityRefusal("invalid_schema") from None
    wire.require(not contains_secret(body.decode("utf-8")), "secret_detected")
    return DispatchRequest(body, request)
