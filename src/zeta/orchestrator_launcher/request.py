"""Canonical body of the existing authority-bound relay carrier."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal, cast
from unicodedata import category

from ..authority import wire
from ..core.session_operation import operation_id_bytes
from ..project_inbox import BODY_SPILL_BYTES
from ..project_schema import validate_project_id
from ..worktrees.request import canonical_wire_worktree

ControlAction = Literal["stop", "restart"]
Action = Literal["spawn", "stop", "restart"]
Reason = Literal["operator_requested", "policy_requested"]


@dataclass(frozen=True, slots=True)
class ProjectRoot:
    kind: Literal["project_root"] = field(default="project_root", init=False)


@dataclass(frozen=True, slots=True)
class RegisteredSubdir:
    path: str
    kind: Literal["registered_subdir"] = field(default="registered_subdir", init=False)


@dataclass(frozen=True, slots=True)
class Worktree:
    name: str
    base: str
    branch: str
    kind: Literal["worktree"] = field(default="worktree", init=False)


@dataclass(frozen=True, slots=True)
class InitialWork:
    title: str = field(repr=False)
    body: str = field(repr=False)
    kind: Literal["change_request"] = field(default="change_request", init=False)


@dataclass(frozen=True, slots=True)
class RequestIdentity:
    operation_digest: str
    request_digest: str


@dataclass(frozen=True, slots=True)
class Spawn:
    identity: RequestIdentity
    operation_id: str
    project_id: str
    launcher_id: str
    profile_id: str
    model: str | None
    workspace: ProjectRoot | RegisteredSubdir | Worktree
    initial_work: InitialWork | None
    notify_on_complete: bool
    action: Literal["spawn"] = field(default="spawn", init=False)


@dataclass(frozen=True, slots=True)
class Control:
    identity: RequestIdentity
    action: ControlAction
    project_id: str
    spawn_operation_digest: str
    expected_revision: int
    reason: Reason


class InvalidRequest(ValueError):
    """Safe to report without echoing request values."""


def launcher_id(value: object) -> str:
    return wire.pattern(value, r"[A-Za-z][A-Za-z0-9._-]{0,63}")


def bounded_text(value: object, maximum: int, *, empty: bool = False) -> str:
    wire.require(type(value) is str and int(not empty) <= len(value.encode("utf-8")) <= maximum and "\0" not in value)
    return value


def subdir(value: object) -> str:
    path = bounded_text(value, 1024)
    parts = path.split("/")
    wire.require(len(parts) <= 16 and all(p not in ("", ".", "..") for p in parts))
    wire.require("\\" not in path and not any(category(c) == "Cc" for c in path))
    return path


def _workspace(row: object) -> ProjectRoot | RegisteredSubdir | Worktree:
    wire.require(type(row) is dict)
    match row.get("kind"):
        case "project_root":
            wire.exact(row, "kind")
            return ProjectRoot()
        case "registered_subdir":
            return RegisteredSubdir(subdir(wire.exact(row, "kind path")["path"]))
        case "worktree":
            wire.exact(row, "kind name base branch")
            return Worktree(**canonical_wire_worktree({k: v for k, v in row.items() if k != "kind"}))
        case _:
            raise InvalidRequest()


def _initial_work(value: object) -> InitialWork | None:
    if value is None:
        return None
    row = wire.exact(value, "kind title body")
    wire.require(row["kind"] == "change_request")
    # The entire carrier obeys the relay inbox's byte cap; each decoded text field
    # is therefore bounded by that same cap. The title also has a character cap.
    title = bounded_text(row["title"], BODY_SPILL_BYTES)
    wire.require(len(title) <= 200)
    body = bounded_text(row["body"], BODY_SPILL_BYTES, empty=True)
    return InitialWork(title, body)


def _digest(domain: str, data: bytes) -> str:
    return hashlib.sha256(b"zeta.orchestrator." + domain.encode("ascii") + b".v1\0" + data).hexdigest()


def _spawn_digest(operation_id: object) -> str:
    return _digest("spawn.operation-id", operation_id_bytes(operation_id))


def decode_request(body: bytes) -> Spawn | Control:
    """Bound the bytes before decoding; accept exactly one encoding of any request."""
    try:
        wire.require(type(body) is bytes and 0 < len(body) <= BODY_SPILL_BYTES)
        row = wire.decode(body)
        wire.require(wire.canonical(row) == body)
        wire.require(type(row.get("version")) is int and row["version"] == 1)
        project = validate_project_id(row.get("project_id"))
        action = wire.enum(row.get("action"), ("spawn", "stop", "restart"))
        encoded = wire.canonical({k: v for k, v in row.items() if k != "operation_id"})
        if action == "spawn":
            wire.exact(row, "version action operation_id project_id launcher_id profile_id model workspace "
                            "initial_work notify_on_complete")
            wire.require(type(row["notify_on_complete"]) is bool)
            return Spawn(
                RequestIdentity(_spawn_digest(row["operation_id"]), _digest("spawn.request", encoded)),
                row["operation_id"], project, launcher_id(row["launcher_id"]), launcher_id(row["profile_id"]),
                None if row["model"] is None else bounded_text(row["model"], 256),
                _workspace(row["workspace"]), _initial_work(row["initial_work"]), row["notify_on_complete"],
            )
        wire.exact(row, "version action operation_id project_id spawn_operation_id expected_revision reason")
        op = _digest("control.operation-id", action.encode("ascii") + b"\0" + operation_id_bytes(row["operation_id"]))
        return Control(
            RequestIdentity(op, _digest("control.request", encoded)), cast(ControlAction, action), project,
            _spawn_digest(row["spawn_operation_id"]), wire.integer(row["expected_revision"], 1),
            cast(Reason, wire.enum(row["reason"], ("operator_requested", "policy_requested"))),
        )
    except (ValueError, RecursionError):
        raise InvalidRequest("invalid orchestrator request") from None
