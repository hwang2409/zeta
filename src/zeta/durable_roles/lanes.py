"""Pure managed-lane transitions for the role CAS; no alternate store or launcher.

The role adapter must authorize commands, resolve references, and commit against
its expected revision. Only the committed slot may drive the existing idempotent
spawn, after verifying the worktree receipt and pinned policy on each start.
Confirm and complete consume facts verified in the original source's records,
not caller claims. Neither a reservation nor a digest grants permission to run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import StrEnum
from string import punctuation
from typing import Literal

from ..core.child_spawn_operation import RepositoryIdentity, WorktreeReservation
from ..core.store._child_runs import parse_child_run_id
from ..project_schema import validate_project_id
from ._validation import MAX_GENERATION, RoleConflict, RoleError, check_id

MAX_TICKETS = 128
DIGEST_TICKETS = 24
MAX_DIGEST_BYTES = 4096
_TICKET = re.compile(r"[A-Z][A-Z0-9]*-[1-9][0-9]*")
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_RECEIPT = re.compile(r"[0-9a-f]{64}")
_MARKDOWN_ESCAPE = str.maketrans({char: f"&#{ord(char)};" for char in punctuation})


def _token(value: str, pattern: re.Pattern[str], limit: int, label: str) -> None:
    if type(value) is not str or len(value) > limit or pattern.fullmatch(value) is None:
        raise RoleError(f"invalid {label}")


def _counter(value: int, minimum: int, label: str) -> None:
    if type(value) is not int or not minimum <= value <= MAX_GENERATION:
        raise RoleError(f"invalid {label}")


def check_queue(queue: tuple[str, ...]) -> None:
    if type(queue) is not tuple or len(queue) > MAX_TICKETS:
        raise RoleError("invalid lane queue size or type")
    for ticket in queue:
        _token(ticket, _TICKET, 64, "ticket ID")
    if len(set(queue)) != len(queue):
        raise RoleError("duplicate lane tickets")


@dataclass(frozen=True, slots=True)
class LaneWorktree:
    """Existing worktree identity and fingerprint of its verified owned receipt.

    The receipt locator is derived from repository.common_dir and target.name.
    The fingerprint pins the receipt, not the moving git HEAD. Neither the
    receipt payload nor any authority to create/delete a worktree lives here.
    """

    repository: RepositoryIdentity
    target: WorktreeReservation
    receipt_fingerprint: str

    def __post_init__(self) -> None:
        if (
            type(self.repository) is not RepositoryIdentity
            or type(self.target) is not WorktreeReservation
        ):
            raise RoleError("invalid lane worktree identity")
        if (
            self.repository.root.startswith("//")
            or self.target.path != f"{self.repository.root}/.worktrees/{self.target.name}"
        ):
            raise RoleError("lane worktree target does not match its repository")
        _token(self.receipt_fingerprint, _RECEIPT, 64, "worktree receipt fingerprint")


class HoldReason(StrEnum):
    MANUAL = "manual"
    INTERRUPTED = "interrupted"
    AMBIGUOUS = "ambiguous"
    WORKTREE_UNAVAILABLE = "worktree-unavailable"
    POLICY_UNAVAILABLE = "policy-unavailable"


class FinishReport(StrEnum):
    DONE = "done"
    BLOCKED = "blocked"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Reservation:
    lane_id: str
    ticket: str
    attempt: int
    source_root: str

    def __post_init__(self) -> None:
        check_id(self.lane_id)
        _token(self.ticket, _TICKET, 64, "ticket ID")
        _counter(self.attempt, 1, "lead attempt")
        check_id(self.source_root)

    @property
    def operation_id(self) -> str:
        # Lane IDs are never reused; attempts never wrap or reset. Derivation
        # prevents an op ID from being accidentally reused for another ticket.
        return f"lane:{self.lane_id}:{self.attempt}"


@dataclass(frozen=True, slots=True)
class SpawnBinding:
    """Handle returned by the original source's idempotent spawn operation."""

    reservation: Reservation
    operation_id: str
    run_id: str

    def __post_init__(self) -> None:
        if type(self.reservation) is not Reservation:
            raise RoleError("invalid spawn reservation")
        if type(self.operation_id) is not str or self.operation_id != self.reservation.operation_id:
            raise RoleError("spawn operation does not match lane reservation")
        _check_lead_run(self.reservation, self.run_id)


def _check_lead_run(reservation: Reservation, run_id: str) -> None:
    try:
        _, parent = parse_child_run_id(reservation.source_root, run_id)
    except ValueError as exc:
        raise RoleError("invalid lane lead run ID") from exc
    if parent is not None:
        raise RoleError("lane lead must be a direct child of its source")


@dataclass(frozen=True, slots=True)
class FinishReceipt:
    """Verified original child facts; a generic terminal state is not a report."""

    binding: SpawnBinding
    stopped: bool
    report: FinishReport | None

    def __post_init__(self) -> None:
        if type(self.binding) is not SpawnBinding or type(self.stopped) is not bool:
            raise RoleError("invalid lane finish evidence")
        if self.report is not None and type(self.report) is not FinishReport:
            raise RoleError("invalid explicit finish report")


@dataclass(frozen=True, slots=True)
class LeadSlot:
    reservation: Reservation
    run_id: str | None = None
    hold_reason: HoldReason | None = None
    terminal_report: FinishReport | None = None

    def __post_init__(self) -> None:
        if type(self.reservation) is not Reservation:
            raise RoleError("invalid lead reservation")
        if self.run_id is not None:
            _check_lead_run(self.reservation, self.run_id)
        if self.hold_reason is not None and type(self.hold_reason) is not HoldReason:
            raise RoleError("invalid lead hold reason")
        if self.terminal_report is not None and (
            self.run_id is None
            or self.hold_reason is not None
            or type(self.terminal_report) is not FinishReport
            or self.terminal_report is FinishReport.DONE
        ):
            raise RoleError("invalid retained terminal report")


@dataclass(frozen=True, slots=True)
class LaneState:
    lane_id: str
    name: str
    queue: tuple[str, ...]
    owner_role: str
    worktree: LaneWorktree
    profile_revision: str
    model_policy_ref: str
    account_policy_ref: str
    last_attempt: int = 0
    lead: LeadSlot | None = None

    def __post_init__(self) -> None:
        check_id(self.lane_id)
        check_id(self.owner_role)
        if (
            type(self.name) is not str or not self.name.isprintable()
            or not self.name.strip() or len(self.name.encode("utf-8")) > 128
        ):
            raise RoleError("invalid lane name")
        if type(self.worktree) is not LaneWorktree:
            raise RoleError("invalid lane worktree")
        _token(self.profile_revision, _REF, 128, "profile revision")
        _token(self.model_policy_ref, _REF, 128, "model policy reference")
        _token(self.account_policy_ref, _REF, 128, "account policy reference")
        check_queue(self.queue)
        _counter(self.last_attempt, 0, "last lead attempt")
        if self.lead is not None:
            if type(self.lead) is not LeadSlot:
                raise RoleError("invalid lead slot")
            key = self.lead.reservation
            if (
                key.lane_id != self.lane_id or key.attempt != self.last_attempt
                or not self.queue or key.ticket != self.queue[0]
            ):
                raise RoleError("lead slot does not match lane, attempt and queue head")

    def edit_queue(self, queue: tuple[str, ...]) -> LaneState:
        """Replace the queue; occupied head and its slot cannot be edited away."""
        if type(queue) is not tuple:
            raise RoleError("invalid lane queue type")
        if self.lead is not None and queue[:1] != (self.lead.reservation.ticket,):
            raise RoleConflict("cannot replace an occupied lane head")
        return replace(self, queue=queue)

    def change_owner(self, owner_role: str) -> LaneState:
        """Transfer a vacant lane, not the execution authority of a lead."""
        check_id(owner_role)
        if owner_role == self.owner_role:
            return self
        if self.lead is not None:
            raise RoleConflict("cannot transfer an occupied lane")
        return replace(self, owner_role=owner_role)

    def reserve(self, current_root: str) -> LaneState:
        """Reserve a vacant head. Replays never rebase an existing reservation."""
        if not self.queue or self.lead is not None:
            return self
        return self._reserve_head(self.queue, current_root)

    def _reserve_head(self, queue: tuple[str, ...], current_root: str) -> LaneState:
        if not queue:
            return replace(self, queue=(), lead=None)
        attempt = self.last_attempt + 1
        lead = LeadSlot(Reservation(self.lane_id, queue[0], attempt, current_root))
        return replace(self, queue=queue, last_attempt=attempt, lead=lead)

    @property
    def pending_spawn(self) -> Reservation | None:
        """Unbound, unheld reservation to reconcile; not a launch instruction."""
        slot = self.lead
        if slot is None or slot.run_id is not None or slot.hold_reason is not None:
            return None
        return slot.reservation

    def confirm(self, binding: SpawnBinding) -> LaneState:
        """Bind the one verified handle, including a late result while held."""
        if type(binding) is not SpawnBinding:
            raise RoleError("invalid lane spawn binding")
        slot = self.lead
        if slot is None or slot.reservation != binding.reservation:
            return self
        if slot.run_id == binding.run_id:
            return self
        if slot.run_id is not None:
            raise RoleConflict("conflicting handle for committed lane spawn")
        # The proof settles an ambiguous hold: the bound run is now the one lead. Other holds stay.
        hold = None if slot.hold_reason is HoldReason.AMBIGUOUS else slot.hold_reason
        return replace(self, lead=replace(slot, run_id=binding.run_id, hold_reason=hold))

    def hold(self, reservation: Reservation, reason: HoldReason) -> LaneState:
        slot = self.lead
        if slot is None or slot.reservation != reservation or slot.terminal_report is not None:
            return self
        if type(reason) is not HoldReason:
            raise RoleError("invalid lead hold reason")
        if slot.hold_reason is reason:
            return self
        return replace(self, lead=replace(slot, hold_reason=reason))

    def release_hold(self, reservation: Reservation) -> LaneState:
        """Lift a retryable hold without changing the source, operation or run."""
        slot = self.lead
        if slot is None or slot.reservation != reservation or slot.hold_reason is None:
            return self
        return replace(self, lead=replace(slot, hold_reason=None))

    def retry(self, reservation: Reservation, current_root: str) -> LaneState:
        """A new attempt of the same head after a held or reported lead.

        The adapter proves a bound lead stopped before it permits this; the new
        attempt has a new operation ID, so the old run is never re-bound.
        """
        slot = self.lead
        if slot is None or slot.reservation != reservation or (
            slot.hold_reason is None and slot.terminal_report is None
        ):
            return self
        return self._reserve_head(self.queue, current_root)

    def skip(self, ticket: str, reservation: Reservation | None, current_root: str) -> LaneState:
        """Drop the head ticket; an occupied head must be held or reported, and the next one is reserved."""
        if not self.queue or self.queue[0] != ticket:
            return self
        slot = self.lead
        if slot is None:
            return replace(self, queue=self.queue[1:]) if reservation is None else self
        if slot.reservation != reservation or (slot.hold_reason is None and slot.terminal_report is None):
            return self
        return self._reserve_head(self.queue[1:], current_root)

    def complete(self, receipt: FinishReceipt, *, current_root: str) -> LaneState:
        """Fold stopped facts and reserve the next ticket in the same CAS result."""
        if type(receipt) is not FinishReceipt:
            raise RoleError("invalid lane finish receipt")
        slot = self.lead
        if (
            slot is None or slot.reservation != receipt.binding.reservation
            or slot.run_id != receipt.binding.run_id or slot.terminal_report is not None
            or not receipt.stopped
        ):
            return self
        if receipt.report is None:
            if slot.hold_reason is not None:
                return self
            return self.hold(slot.reservation, HoldReason.AMBIGUOUS)
        if receipt.report is not FinishReport.DONE:
            return replace(self, lead=replace(slot, hold_reason=None, terminal_report=receipt.report))
        return self._reserve_head(self.queue[1:], current_root)


@dataclass(frozen=True, slots=True)
class LaneDigest:
    """Small allowlisted display facts, not a serializable lane command."""

    project_id: str
    role_revision: int
    lane_id: str
    name: str
    owner_role: str
    owner_name: str | None
    queue_preview: tuple[str, ...]
    omitted_tickets: int
    current_ticket: str | None
    head: str | None
    status: Literal["idle", "ready", "reserved", "confirmed", "held"]
    blocker: str | None
    lead_run: str | None

    def markdown(self) -> str:
        """Render the projection only; no filesystem access or read-back path."""
        queue = ", ".join(self.queue_preview) or "—"
        if self.omitted_tickets:
            queue += f" (+{self.omitted_tickets} omitted)"
        return "\n".join((
            "<!-- generated by zeta; read-only -->",
            "# Lane digest",
            "",
            f"- name: {self.name.translate(_MARKDOWN_ESCAPE)}",
            f"- project: `{self.project_id}`",
            f"- lane: `{self.lane_id}`",
            f"- role revision: `{self.role_revision}`",
            f"- owner: `{self.owner_name or self.owner_role[:8]}`",
            f"- owner role: `{self.owner_role}`",
            f"- queue: {queue}",
            f"- current ticket: {self.current_ticket or '—'}",
            f"- head: {self.head or '—'}",
            f"- status: {self.status}",
            f"- blocker: {self.blocker or '—'}",
            f"- lead: {self.lead_run or '—'}",
            "",
        ))


def project_digest(
    lane: LaneState, *, project_id: str, role_revision: int, head: str | None, owner_name: str | None = None,
) -> LaneDigest:
    """Project one committed snapshot with an optional verified worktree HEAD.

    The preview and field limits keep its markdown under MAX_DIGEST_BYTES even
    with maximum name escaping. No paths, policy refs or receipt contents leak.
    """
    validate_project_id(project_id)
    _counter(role_revision, 1, "role revision")
    if head is not None:
        _token(head, _SHA, 64, "worktree HEAD")
    slot = lane.lead
    run_id = slot.run_id if slot is not None else None
    blocker = None
    status: Literal["idle", "ready", "reserved", "confirmed", "held"]
    if slot is None:
        status = "ready" if lane.queue else "idle"
    elif slot.terminal_report is not None:
        status, blocker = "held", f"finish-{slot.terminal_report.value}"
    elif slot.hold_reason is not None:
        status, blocker = "held", slot.hold_reason.value
    else:
        status = "confirmed" if run_id is not None else "reserved"
    return LaneDigest(
        project_id=project_id,
        role_revision=role_revision,
        lane_id=lane.lane_id,
        name=lane.name,
        owner_role=lane.owner_role,
        owner_name=owner_name,
        queue_preview=lane.queue[:DIGEST_TICKETS],
        omitted_tickets=max(0, len(lane.queue) - DIGEST_TICKETS),
        current_ticket=lane.queue[0] if lane.queue else None,
        head=head,
        status=status,
        blocker=blocker,
        lead_run=run_id,
    )
