"""The closed, role-local checkpoint format. No copied source payloads."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Literal

from ..core.child_spawn_operation import (
    RepositoryIdentity,
    WorktreeReservation,
)
from ..core.store._child_runs import parse_child_run_id
from ..project_schema import validate_project_id
from ._validation import (
    MAX_GENERATION,
    RoleConflict,
    RoleError,
    check_id,
    check_revision,
    role_name_id,
)
from .lanes import (
    MAX_TICKETS,
    FinishReport,
    HoldReason,
    LaneState,
    LaneWorktree,
    LeadSlot,
    Reservation,
)

MAX_RECORD_BYTES = 256 * 1024
MAX_ROLES = 64
MAX_REFS = 128
MAX_LANES = 32  # Per role; the document byte limit also applies.
_VERSION = 3  # 2 added revision and lanes; 3 adds the role name


@dataclass(frozen=True, order=True, slots=True)
class RoleRef:
    kind: Literal["attention", "child", "watch_receipt", "watch_transfer"]
    source_root: str
    item_id: str
    incarnation: str | None = None
    row_seq: int | None = None

    def __post_init__(self) -> None:
        check_id(self.source_root)
        if self.kind in {"watch_receipt", "watch_transfer"}:
            check_id(self.item_id)
            check_id(self.incarnation)
            if self.kind == "watch_receipt":
                if type(self.row_seq) is not int or not 1 <= self.row_seq <= MAX_GENERATION:
                    raise RoleError("invalid watch row coordinate")
            elif self.row_seq is not None:
                raise RoleError("pending watch has no row coordinate")
            return
        if self.incarnation is not None or self.row_seq is not None:
            raise RoleError("invalid role reference coordinate")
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
    if len({(ref.kind, ref.source_root, ref.item_id) for ref in refs}) != len(refs):
        raise RoleError("conflicting role reference coordinate")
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


def check_operation_id(operation_id: str, role_id: str, revision: int) -> None:
    prefix = f"{role_id}:{revision}:"
    if (
        type(operation_id) is not str or len(operation_id) != len(prefix) + 32
        or not operation_id.startswith(prefix)
        or re.fullmatch(r"[0-9a-f]{32}", operation_id[len(prefix):]) is None
    ):
        raise RoleConflict("lane operation ID must match its role and expected revision")


@dataclass(frozen=True, slots=True)
class LaneMutationReceipt:
    operation_id: str
    intent_hash: str

    def __post_init__(self) -> None:
        if (
            type(self.intent_hash) is not str or len(self.intent_hash) != 64
            or re.fullmatch(r"[0-9a-f]{64}", self.intent_hash) is None
        ):
            raise RoleError("invalid lane mutation intent hash")


@dataclass(frozen=True, slots=True)
class RoleRecord:
    role_id: str
    current_root: str
    generation: int
    handoff: Handoff
    revision: int
    lanes: tuple[LaneState, ...] = ()
    lane_receipt: LaneMutationReceipt | None = None
    # Set when the role was created by name; the id always derives from it.
    name: str | None = None

    @property
    def label(self) -> str:
        return self.name or self.role_id[:8]

    def __post_init__(self) -> None:
        check_id(self.role_id)
        if self.name is not None and role_name_id(self.name) != self.role_id:
            raise RoleError("role name does not match its id")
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

        check_revision(self.revision)
        if self.revision < self.generation:
            raise RoleError("role revision precedes root generation")
        if type(self.lanes) is not tuple or len(self.lanes) > MAX_LANES:
            raise RoleError("invalid role lane count")
        if any(type(lane) is not LaneState or lane.owner_role != self.role_id for lane in self.lanes):
            raise RoleError("invalid role lane owner")
        ids = tuple(lane.lane_id for lane in self.lanes)
        if ids != tuple(sorted(set(ids))):
            raise RoleError("noncanonical role lanes")
        if self.lane_receipt is not None:
            if type(self.lane_receipt) is not LaneMutationReceipt or self.revision == self.generation:
                raise RoleError("invalid lane mutation receipt")
            check_operation_id(self.lane_receipt.operation_id, self.role_id, self.revision - 1)


def _encode(project_id: str, roles: dict[str, RoleRecord], *, version: int) -> bytes:
    validate_project_id(project_id)
    if len(roles) > MAX_ROLES:
        raise RoleError("role limit reached")
    if any(key != role.role_id for key, role in roles.items()):
        raise RoleError("stored role identity mismatch")
    if len({role.current_root for role in roles.values()}) != len(roles):
        raise RoleConflict("current root already belongs to a role")
    lanes = [lane for role in roles.values() for lane in role.lanes]
    if len({lane.lane_id for lane in lanes}) != len(lanes):
        raise RoleConflict("lane already belongs to a role")
    if len({lane.worktree.target.path for lane in lanes}) != len(lanes):
        raise RoleConflict("worktree already belongs to a lane")
    records = {key: asdict(role) for key, role in roles.items()}
    for record in records.values():
        for ref in record["handoff"]["refs"]:
            if ref["incarnation"] is None:
                del ref["incarnation"]
            if ref["row_seq"] is None:
                del ref["row_seq"]
        if version < 3:
            if record["name"] is not None:
                raise RoleError("role name needs role document version 3")
            del record["name"]
        if version == 1:
            for field in ("revision", "lanes", "lane_receipt"):
                del record[field]
    raw = (json.dumps({
        "version": version,
        "project_id": project_id,
        "roles": records,
    }, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    if len(raw) > MAX_RECORD_BYTES:
        raise RoleError("role document limit reached")
    return raw


def encode(project_id: str, roles: dict[str, RoleRecord]) -> bytes:
    return _encode(project_id, roles, version=_VERSION)


def _decode_lane(value: dict) -> LaneState:
    worktree = value["worktree"]
    lead = value["lead"]
    queue = value["queue"]
    if type(queue) is not list or len(queue) > MAX_TICKETS:
        raise RoleError("invalid lane queue")
    return LaneState(**{
        **value,
        "queue": tuple(queue),
        "worktree": LaneWorktree(**{
            **worktree,
            "repository": RepositoryIdentity.from_mapping(worktree["repository"]),
            "target": WorktreeReservation.from_mapping(worktree["target"]),
        }),
        "lead": None if lead is None else LeadSlot(**{
            **lead,
            "reservation": Reservation(**lead["reservation"]),
            "hold_reason": None if lead["hold_reason"] is None else HoldReason(lead["hold_reason"]),
            "terminal_report": None if lead["terminal_report"] is None else FinishReport(lead["terminal_report"]),
        }),
    })


def decode(project_id: str, raw: bytes) -> dict[str, RoleRecord]:
    if len(raw) > MAX_RECORD_BYTES:
        raise RoleError("role document limit reached")
    try:
        doc = json.loads(raw.decode("ascii"))
        if type(doc) is not dict or type(doc.get("roles")) is not dict:
            raise RoleError("invalid role document")
        version = doc.get("version")
        if type(version) is not int or version not in (1, 2, _VERSION):
            raise RoleError("unsupported role document version")
        if doc.get("project_id") != project_id or len(doc["roles"]) > MAX_ROLES:
            raise RoleError("invalid role document identity or count")
        roles = {}
        for key, record in doc["roles"].items():
            handoff = record["handoff"]
            refs = handoff["refs"]
            if type(refs) is not list or len(refs) > MAX_REFS:
                raise RoleError("invalid role references")
            fields = {**record, "handoff": Handoff(**{
                **handoff, "refs": tuple(RoleRef(**ref) for ref in refs),
            })}
            if version == 1:
                fields["revision"] = record["generation"]
            else:
                lanes = record["lanes"]
                if type(lanes) is not list or len(lanes) > MAX_LANES:
                    raise RoleError("invalid role lanes")
                receipt = record["lane_receipt"]
                fields["lanes"] = tuple(_decode_lane(lane) for lane in lanes)
                fields["lane_receipt"] = None if receipt is None else LaneMutationReceipt(**receipt)
            if version < 3:
                fields["name"] = None
            roles[key] = RoleRecord(**fields)
        # Exact encoding also rejects duplicate/unknown keys and noncanonical scalars.
        if _encode(project_id, roles, version=version) != raw:
            raise RoleError("noncanonical role document")
        return roles
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise RoleError("invalid durable role document") from exc
