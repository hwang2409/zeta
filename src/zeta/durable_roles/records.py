"""The closed, role-local checkpoint format. No copied source payloads."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Literal

from ..core.store._child_runs import parse_child_run_id
from ..project_schema import validate_project_id

MAX_RECORD_BYTES = 256 * 1024
MAX_ROLES = 64
MAX_REFS = 128
MAX_GENERATION = (1 << 63) - 1
_VERSION = 1
_HEX = re.compile(r"[0-9a-f]{32}")


class RoleError(ValueError):
    """Invalid or unavailable role authority."""


class RoleConflict(RoleError):
    """The requested transition does not match the durable pointer."""


def check_id(value: str) -> None:
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise RoleError("invalid role, switch, root or attention identity")


@dataclass(frozen=True, order=True, slots=True)
class RoleRef:
    kind: Literal["attention", "child"]
    source_root: str
    item_id: str

    def __post_init__(self) -> None:
        check_id(self.source_root)
        if self.kind == "attention":
            check_id(self.item_id)
        elif self.kind == "child":
            parse_child_run_id(self.source_root, self.item_id)
        else:
            raise RoleError("unknown role reference kind")


def canonical_refs(refs: tuple[RoleRef, ...]) -> tuple[RoleRef, ...]:
    if type(refs) is not tuple or len(refs) > MAX_REFS:
        raise RoleError("invalid role reference count")
    if any(type(ref) is not RoleRef for ref in refs) or len(set(refs)) != len(refs):
        raise RoleError("invalid or duplicate role reference")
    return tuple(sorted(refs))


@dataclass(frozen=True, slots=True)
class Handoff:
    switch_id: str
    source_root: str
    previous_root: str | None
    refs: tuple[RoleRef, ...]

    def __post_init__(self) -> None:
        check_id(self.switch_id)
        check_id(self.source_root)
        if self.previous_root is not None and self.previous_root != self.source_root:
            raise RoleError("handoff source must match the previous root")
        if self.refs != canonical_refs(self.refs):
            raise RoleError("role references are not in canonical order")


@dataclass(frozen=True, slots=True)
class RoleRecord:
    role_id: str
    current_root: str
    generation: int
    handoff: Handoff

    def __post_init__(self) -> None:
        check_id(self.role_id)
        check_id(self.current_root)
        if type(self.generation) is not int or not 1 <= self.generation <= MAX_GENERATION:
            raise RoleError("invalid role generation")
        if type(self.handoff) is not Handoff:
            raise RoleError("invalid role handoff")
        if self.generation == 1:
            if (
                self.handoff.previous_root is not None
                or self.handoff.source_root != self.current_root
                or any(ref.source_root != self.current_root for ref in self.handoff.refs)
            ):
                raise RoleError("invalid adoption handoff")
        elif self.handoff.previous_root in {None, self.current_root}:
            raise RoleError("invalid replacement handoff")


def encode(project_id: str, roles: dict[str, RoleRecord]) -> bytes:
    validate_project_id(project_id)
    if len(roles) > MAX_ROLES:
        raise RoleError("role limit reached")
    if any(key != role.role_id for key, role in roles.items()):
        raise RoleError("stored role identity mismatch")
    if len({role.current_root for role in roles.values()}) != len(roles):
        raise RoleConflict("current root already belongs to a role")
    raw = (json.dumps({
        "version": _VERSION,
        "project_id": project_id,
        "roles": {key: asdict(role) for key, role in roles.items()},
    }, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    if len(raw) > MAX_RECORD_BYTES:
        raise RoleError("role document limit reached")
    return raw


def decode(project_id: str, raw: bytes) -> dict[str, RoleRecord]:
    try:
        doc = json.loads(raw.decode("ascii"))
        if type(doc) is not dict or type(doc.get("roles")) is not dict:
            raise RoleError("invalid role document")
        if type(doc.get("version")) is not int or doc["version"] != _VERSION:
            raise RoleError("unsupported role document version")
        if doc.get("project_id") != project_id or len(doc["roles"]) > MAX_ROLES:
            raise RoleError("invalid role document identity or count")
        roles = {}
        for key, record in doc["roles"].items():
            handoff = record["handoff"]
            refs = handoff["refs"]
            if type(refs) is not list or len(refs) > MAX_REFS:
                raise RoleError("invalid role references")
            roles[key] = RoleRecord(**{
                **record, "handoff": Handoff(**{
                    **handoff, "refs": tuple(RoleRef(**ref) for ref in refs),
                }),
            })
        # Exact encoding also rejects duplicate/unknown keys and noncanonical scalars.
        if encode(project_id, roles) != raw:
            raise RoleError("noncanonical role document")
        return roles
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise RoleError("invalid durable role document") from exc
