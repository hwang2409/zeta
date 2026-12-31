"""Closed mutation intents for the role claim; none can launch a child."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass

from ._validation import RoleError, check_id, check_revision
from .lanes import (
    FinishReceipt,
    HoldReason,
    LaneState,
    Reservation,
    SpawnBinding,
    check_queue,
)
from .records import RoleRef


@dataclass(frozen=True, slots=True)
class CreateLane:
    lane: LaneState

    def __post_init__(self) -> None:
        if type(self.lane) is not LaneState or self.lane.last_attempt or self.lane.lead is not None:
            raise RoleError("new lane must be vacant and unattempted")


@dataclass(frozen=True, slots=True)
class EditQueue:
    queue: tuple[str, ...]

    def __post_init__(self) -> None:
        check_queue(self.queue)


@dataclass(frozen=True, slots=True)
class TransferLane:
    owner_role: str
    expected_revision: int

    def __post_init__(self) -> None:
        check_id(self.owner_role)
        check_revision(self.expected_revision)


@dataclass(frozen=True, slots=True)
class ReserveLead:
    pass


@dataclass(frozen=True, slots=True)
class SetLeadHold:
    reservation: Reservation
    reason: HoldReason | None

    def __post_init__(self) -> None:
        if type(self.reservation) is not Reservation or (
            self.reason is not None and type(self.reason) is not HoldReason
        ):
            raise RoleError("invalid lane hold intent")


@dataclass(frozen=True, slots=True)
class ConfirmLead:
    binding: SpawnBinding

    def __post_init__(self) -> None:
        if type(self.binding) is not SpawnBinding:
            raise RoleError("invalid lane spawn intent")


@dataclass(frozen=True, slots=True)
class FinishLead:
    receipt: FinishReceipt

    def __post_init__(self) -> None:
        if type(self.receipt) is not FinishReceipt:
            raise RoleError("invalid lane finish intent")


@dataclass(frozen=True, slots=True)
class RetryLead:
    """A new attempt of the held head; on conflict it revalidates against this reservation."""

    reservation: Reservation

    def __post_init__(self) -> None:
        if type(self.reservation) is not Reservation:
            raise RoleError("invalid lane retry intent")


@dataclass(frozen=True, slots=True)
class SkipTicket:
    """Drop the head `ticket`; `reservation` is its slot (None when vacant)."""

    ticket: str
    reservation: Reservation | None

    def __post_init__(self) -> None:
        check_queue((self.ticket,))
        if self.reservation is not None and (
            type(self.reservation) is not Reservation or self.reservation.ticket != self.ticket
        ):
            raise RoleError("invalid lane skip intent")


LaneCommand = (
    CreateLane | EditQueue | TransferLane | ReserveLead | SetLeadHold | ConfirmLead | FinishLead | RetryLead
    | SkipTicket
)
# Bound by the trusted adapter to the project and principal. Authorize the
# exact command at each role/root and original child reference requested.
LanePermit = Callable[[str, str, LaneCommand, str, RoleRef | None], bool]


def intent_hash(lane_id: str, command: LaneCommand) -> str:
    if type(command) not in (
        CreateLane, EditQueue, TransferLane, ReserveLead, SetLeadHold, ConfirmLead, FinishLead, RetryLead,
        SkipTicket,
    ):
        raise RoleError("unknown lane command")
    raw = json.dumps((lane_id, type(command).__name__, asdict(command)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def source_access(command: LaneCommand) -> tuple[str, RoleRef | None] | None:
    if isinstance(command, (SetLeadHold, RetryLead)):
        return command.reservation.source_root, None
    if isinstance(command, SkipTicket) and command.reservation is not None:
        return command.reservation.source_root, None
    if isinstance(command, (ConfirmLead, FinishLead)):
        binding = command.binding if isinstance(command, ConfirmLead) else command.receipt.binding
        root = binding.reservation.source_root
        return root, RoleRef("child", root, binding.run_id)
    return None


def transition(lane: LaneState, command: LaneCommand, current_root: str) -> LaneState:
    match command:
        case EditQueue(queue):
            return lane.edit_queue(queue)
        case TransferLane(owner_role, _):
            return lane.change_owner(owner_role)
        case ReserveLead():
            return lane.reserve(current_root)
        case SetLeadHold(reservation, None):
            return lane.release_hold(reservation)
        case SetLeadHold(reservation, reason):
            return lane.hold(reservation, reason)
        case ConfirmLead(binding):
            return lane.confirm(binding)
        case FinishLead(receipt):
            return lane.complete(receipt, current_root=current_root)
        case RetryLead(reservation):
            return lane.retry(reservation, current_root)
        case SkipTicket(ticket, reservation):
            return lane.skip(ticket, reservation, current_root)
        case _:
            raise RoleError("invalid lane transition")
