"""Lane commands from people and agents, and the lane rows every surface shows.

One adapter for the `lane` tool, TUI `/lane` and serve `lane_mutate`: it finds
the lane's owning role, verifies the facts a command needs at their owners (the
worktree receipt, a bound lead's stopped lifecycle) and commits through the
claim-free `mutate_lane` CAS. A targeted command that loses its CAS revalidates
against the ticket and reservation it carries, not the new head, and retries
once with a new operation ID; `EditQueue` (a full replacement) never retries.
Sync; call off-loop.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.agent_state import LoadedAgentLifecycle, read_agent_lifecycle_state
from ..core.child_runs import child_run_path
from ..core.child_spawn_operation import RepositoryIdentity, WorktreeReservation
from ..core.session_files import SessionError, descend_directory, session_root
from ..core.store._child_runs import child_run_segments
from . import RoleConflict, RoleError, RoleRecord, mutate_lane, read_roles
from .digest_publish import LaneDigestUnavailable, refresh_lane_digest
from .lane_commands import (
    ConfirmLead,
    CreateLane,
    EditQueue,
    LaneCommand,
    RetryLead,
    SetLeadHold,
    SkipTicket,
)
from .lanes import (
    HoldReason,
    LaneState,
    LaneWorktree,
    LeadSlot,
    Reservation,
    project_digest,
)

if TYPE_CHECKING:
    from ..project_registry import ProjectRegistry

LANE_ACTIONS = ("create", "queue", "hold", "release", "retry", "skip")
DEFAULT_PROFILE = "lead"
_TERMINAL = frozenset({"completed", "failed", "canceled"})


class LaneCommandError(RoleError):
    """The command cannot apply to the lane as it is now; nothing changed."""


def lane_permit(_role: str, _lane: str, _command: LaneCommand, _root: str, _ref: object) -> bool:
    """The local host principal owns the home; `mutate_lane` still checks project and revision."""
    return True


def digest_permit(_project: str, _lane: str, _role: str | None, _root: str | None) -> bool:
    return True


def operation_id(record: RoleRecord) -> str:
    return f"{record.role_id}:{record.revision}:{uuid.uuid4().hex}"


def lane_row(record: RoleRecord, lane: LaneState, project_id: str) -> dict[str, object]:
    """The allowlisted facts of one lane: the digest's fields plus its role and attempt."""
    digest = project_digest(lane, project_id=project_id, role_revision=record.revision, head=None)
    return {
        "lane_id": lane.lane_id, "name": lane.name, "role_id": record.role_id, "revision": record.revision,
        "queue": list(digest.queue_preview), "omitted_tickets": digest.omitted_tickets,
        "current_ticket": digest.current_ticket, "status": digest.status, "blocker": digest.blocker,
        "lead_run": digest.lead_run, "attempt": lane.last_attempt,
    }


def lane_rows(registry: ProjectRegistry, project_id: str) -> list[dict[str, object]]:
    roles = read_roles(registry, project_id)
    return [
        lane_row(record, lane, project_id)
        for record in sorted(roles.values(), key=lambda item: item.role_id)
        for lane in record.lanes
    ]


def lane_line(row: Mapping[str, object]) -> str:
    """One line per lane for the tool, `/lane` and notices."""
    queue = ", ".join(row["queue"]) or "empty queue"  # type: ignore[arg-type]
    omitted = row["omitted_tickets"]
    if omitted:
        queue += f" (+{omitted})"
    status = row["status"] if row["blocker"] is None else f"{row['status']}: {row['blocker']}"
    lead = f" · lead {row['lead_run']}" if row["lead_run"] else ""
    return f"lane {row['name']} ({str(row['lane_id'])[:8]}) · {status} · {queue}{lead}"


def worktree_for(path: str) -> LaneWorktree:
    """The verified identity of an existing `<repository>/.worktrees/<name>` with its receipt."""
    from ..worktrees import Refused, resolve_repository_root

    target = Path(path)
    if not target.is_absolute() or target.parent.name != ".worktrees":
        raise LaneCommandError("worktree must be an absolute <repository>/.worktrees/<name> path")
    try:
        repo = resolve_repository_root(str(target.parent.parent))
        identity = repo.identity()
        has, receipt = repo.read_receipt_strict(target.name)
    except (Refused, OSError) as exc:
        raise LaneCommandError(f"worktree unavailable: {exc}") from None
    if not has or receipt is None or receipt.get("path") != str(target):
        raise LaneCommandError("worktree has no matching receipt; create it with scripts/worktree.py prepare")
    try:
        return LaneWorktree(
            RepositoryIdentity(str(identity.root), str(identity.common_dir), identity.device, identity.inode),
            WorktreeReservation(target.name, str(target), receipt["branch"], receipt["base"], receipt["base"]),
            _fingerprint(receipt),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LaneCommandError(f"worktree receipt unusable: {exc}") from None


def _fingerprint(receipt: Mapping[str, object]) -> str:
    return hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def worktree_available(worktree: LaneWorktree) -> bool:
    """The lane's worktree still exists with the receipt it was created with."""
    from ..worktrees import Refused, Repo

    repository = worktree.repository
    try:
        repo = Repo.from_verified(
            Path(repository.root), Path(repository.common_dir), device=repository.device, inode=repository.inode,
        )
        has, receipt = repo.read_receipt_strict(worktree.target.name)
    except (Refused, OSError):
        return False
    return has and receipt is not None and _fingerprint(receipt) == worktree.receipt_fingerprint \
        and Path(worktree.target.path).is_dir()


def lead_stopped(sessions_dir: Path, run_id: str) -> bool:
    """The run's durable lifecycle is terminal. Reads it with the lifecycle reader; takes no lease."""
    root = run_id.partition(":")[0]
    try:
        segments = child_run_segments(root, run_id)
        components = tuple(part for segment in segments for part in ("agents", str(segment)))
        path = sessions_dir / root / Path(*components)
        with session_root(sessions_dir / root) as root_fd, descend_directory(root_fd, components) as directory:
            lifecycle = read_agent_lifecycle_state(directory, path / "agent_lifecycle.json")
    except (OSError, SessionError, ValueError):
        return False
    return (
        isinstance(lifecycle, LoadedAgentLifecycle) and lifecycle.value.get("handle") == run_id
        and lifecycle.value.get("state") in _TERMINAL
    )


class LeadSpawnUnsettled(LaneCommandError):
    """An unbound reservation's spawn is running, or its record proves neither a lead nor none."""


def spawned_run(sessions_dir: Path, epoch: int, reservation: Reservation) -> str | None:
    """The run an unbound reservation's spawn started, or None when its record proves no lead started.

    Reads the reservation's `IdempotentSpawnSession` record under its source root
    with the operation's own nonblocking lock, so a spawn still running is seen
    as running. Raises `LeadSpawnUnsettled` for that and for evidence it cannot read.
    """
    from ..core.child_spawn_operation import (
        ChildSpawnOperation,
        ChildSpawnOperationError,
        ChildSpawnOperationGenerationError,
        ChildSpawnOperationIdentity,
        ParentGeneration,
    )

    unsettled = LeadSpawnUnsettled(f"the lead spawn for {reservation.ticket} has not settled; wait or cancel it")
    digest = ChildSpawnOperationIdentity.from_wire(reservation.operation_id, {}).operation_digest
    try:
        generation = ParentGeneration.from_directory(
            sessions_dir, reservation.source_root, observed_storage_epoch=epoch,
        )
    except ChildSpawnOperationGenerationError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return None  # the source root is gone: no parent, no run
        raise unsettled from None
    try:
        operation = ChildSpawnOperation.acquire(generation, digest)
    except ChildSpawnOperationError:  # busy: the spawn is running now
        raise unsettled from None
    try:
        record = operation.read_record()
    except ChildSpawnOperationError:
        raise unsettled from None
    finally:
        operation.close()
    if record is None or record.state == "admitted":
        return None
    if record.state == "unavailable":
        raise unsettled
    if record.state == "complete" or record.run_id is None:
        return record.run_id
    # reserved, worktree_ready or failed: the run exists once its lifecycle does; a replay creates it otherwise.
    lifecycle = child_run_path(sessions_dir / reservation.source_root, record.run_id) / "agent_lifecycle.json"
    return record.run_id if lifecycle.exists() else None


def _find(roles: dict[str, RoleRecord], lane_id: str) -> tuple[RoleRecord, LaneState]:
    for record in roles.values():
        for lane in record.lanes:
            if lane.lane_id == lane_id:
                return record, lane
    raise LaneCommandError(f"lane {lane_id} does not exist")


def _new_lane(role_id: str, args: Mapping[str, object]) -> LaneState:
    name, worktree, tickets = args.get("name"), args.get("worktree"), args.get("tickets", [])
    profile, model = args.get("profile", DEFAULT_PROFILE), args.get("model")
    if type(name) is not str or type(worktree) is not str or type(tickets) is not list:
        raise LaneCommandError("create needs name, worktree and a tickets list")
    if type(profile) is not str or (model is not None and type(model) is not str):
        raise LaneCommandError("profile and model must be strings")
    return LaneState(
        uuid.uuid4().hex, name, tuple(tickets), role_id, worktree_for(worktree), profile,
        "profile" if model is None else f"model:{model}", "default",
    )


def _queue(lane: LaneState, args: Mapping[str, object]) -> LaneCommand:
    tickets = args.get("tickets")
    if type(tickets) is not list:
        raise LaneCommandError("queue needs a tickets list")
    return EditQueue(tuple(tickets))


def _skip(lane: LaneState, args: Mapping[str, object]) -> LaneCommand:
    ticket = args.get("ticket", lane.queue[0] if lane.queue else None)
    if type(ticket) is not str:
        raise LaneCommandError("the lane queue is empty")
    return SkipTicket(ticket, lane.lead.reservation if lane.lead is not None else None)


def _release(slot: LeadSlot) -> LaneCommand:
    if slot.hold_reason is HoldReason.AMBIGUOUS:
        # Release would only re-arm the same unproven reservation: never a second lead on a guess.
        raise LaneCommandError("an ambiguous lead cannot be released; retry or skip it once its run has stopped")
    return SetLeadHold(slot.reservation, None)


# Commands on a lane's lead slot; queue and skip also apply to a vacant lane.
_SLOT_COMMANDS: dict[str, Callable[[LeadSlot], LaneCommand]] = {
    "hold": lambda slot: SetLeadHold(slot.reservation, HoldReason.MANUAL),
    "release": _release,
    "retry": lambda slot: RetryLead(slot.reservation),
}
_LANE_COMMANDS: dict[str, Callable[[LaneState, Mapping[str, object]], LaneCommand]] = {"queue": _queue, "skip": _skip}


def _command(action: str, lane: LaneState, args: Mapping[str, object]) -> LaneCommand:
    if action in _LANE_COMMANDS:
        return _LANE_COMMANDS[action](lane, args)
    if lane.lead is None:
        raise LaneCommandError(f"lane {lane.name} has no lead to {action}")
    return _SLOT_COMMANDS[action](lane.lead)


def _require_stopped(sessions_dir: Path, epoch: int, lane: LaneState, command: LaneCommand) -> None:
    """Retry and skip replace a lead: it must have stopped, so there is never a second lead.

    An unbound reservation may still have started one (a hold between spawn and
    ConfirmLead, or a crash): its spawn record decides, and an unsettled spawn refuses.
    """
    slot = lane.lead
    if not isinstance(command, (RetryLead, SkipTicket)) or slot is None:
        return
    if slot.hold_reason is None and slot.terminal_report is None:
        raise LaneCommandError(f"lead {slot.run_id or slot.reservation.ticket} is running; hold it first")
    run_id = slot.run_id if slot.run_id is not None else spawned_run(sessions_dir, epoch, slot.reservation)
    if run_id is not None and slot.terminal_report is None and not lead_stopped(sessions_dir, run_id):
        raise LaneCommandError(f"lead {run_id} has not stopped; cancel it first")


def _still_valid(lane: LaneState | None, command: LaneCommand) -> bool:
    """Revalidate a targeted command against what it carries, not the new head."""
    if lane is None:
        return False
    current = lane.lead.reservation if lane.lead is not None else None
    if isinstance(command, SkipTicket):
        return lane.queue[:1] == (command.ticket,) and current == command.reservation
    if isinstance(command, (RetryLead, SetLeadHold)):
        return current == command.reservation
    if isinstance(command, ConfirmLead):
        return current == command.binding.reservation
    return False


def _revalidated(
    registry: ProjectRegistry, sessions_dir: Path, project_id: str, role_id: str, lane_id: str, command: LaneCommand,
) -> RoleRecord:
    """The fresh role a lost targeted command retries against, or the conflict again.

    The same reservation can have been released, spawned and held again since the
    command was checked: retry and skip check again that its lead has stopped.
    """
    fresh = read_roles(registry, project_id).get(role_id)
    lane = None if fresh is None else next((item for item in fresh.lanes if item.lane_id == lane_id), None)
    if fresh is None or isinstance(command, (EditQueue, CreateLane)) or not _still_valid(lane, command):
        raise RoleConflict("role CAS conflict")
    assert lane is not None
    _require_stopped(sessions_dir, registry._storage_lease.observed_epoch, lane, command)
    return fresh


def commit_lane(
    registry: ProjectRegistry, project_id: str, record: RoleRecord, lane_id: str, command: LaneCommand,
    *, sessions_dir: Path, retries: int,
) -> RoleRecord:
    """Commit `command` at `record`'s revision; on a lost CAS revalidate and retry. Returns the role after."""
    for attempt in range(retries + 1):
        try:
            mutate_lane(
                registry, project_id, record.role_id, lane_id=lane_id, expected_revision=record.revision,
                operation_id=operation_id(record), command=command, permit=lane_permit,
            )
            break
        except RoleConflict as conflict:
            if attempt == retries:
                raise
            try:
                record = _revalidated(registry, sessions_dir, project_id, record.role_id, lane_id, command)
            except RoleConflict:
                raise conflict from None
    after = read_roles(registry, project_id).get(record.role_id)
    if after is None:
        raise RoleConflict("role changed")
    try:
        refresh_lane_digest(registry, project_id, lane_id, permit=digest_permit)
    except (LaneDigestUnavailable, RoleConflict):
        pass  # the commit stands; the next refresh repairs the projection
    return after


def _create_command(roles: dict[str, RoleRecord], role_id: str | None, args: Mapping[str, object]) -> tuple[RoleRecord, LaneCommand, str]:
    record = roles.get(role_id) if role_id is not None else None
    if record is None:
        raise LaneCommandError("create needs the role that owns the lane")
    lane = _new_lane(record.role_id, args)
    return record, CreateLane(lane), lane.lane_id


def run_lane_command(
    registry: ProjectRegistry, sessions_dir: Path, project_id: str, *, action: str,
    lane_id: str | None = None, role_id: str | None = None, args: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Apply one user or agent lane action; returns the lane's row after the commit."""
    args = args or {}
    if action not in LANE_ACTIONS:
        raise LaneCommandError(f"unknown lane action {action!r}; use one of {', '.join(LANE_ACTIONS)}")
    roles = read_roles(registry, project_id)
    try:
        if action == "create":
            record, command, lane_id = _create_command(roles, role_id, args)
        elif lane_id is None:
            raise LaneCommandError(f"{action} needs a lane_id")
        else:
            record, lane = _find(roles, lane_id)
            command = _command(action, lane, args)
            _require_stopped(sessions_dir, registry._storage_lease.observed_epoch, lane, command)
    except (TypeError, ValueError) as exc:
        raise LaneCommandError(str(exc)) from None
    after = commit_lane(registry, project_id, record, lane_id, command, sessions_dir=sessions_dir, retries=1)
    committed = next((item for item in after.lanes if item.lane_id == lane_id), None)
    if committed is None:
        raise RoleConflict("lane changed")
    return lane_row(after, committed, project_id)


__all__ = [
    "LANE_ACTIONS", "LaneCommandError", "LeadSpawnUnsettled", "commit_lane", "lane_line", "lane_permit",
    "lane_row", "lane_rows", "lead_stopped", "run_lane_command", "spawned_run", "worktree_available",
    "worktree_for",
]
