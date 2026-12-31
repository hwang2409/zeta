"""Keep exactly one lead alive per lane of the role this root hosts.

One supervisor runs on the role root loop from `_activate_role`, so the host
that holds the role claim is the only one that starts leads. It rescans the
role document on activation, on a lead's committed completion, on
`RoleHost.resume()`, after its own commits and when `RoleDocScan` sees an
outside change (every `ROLE_DOC_SCAN_INTERVAL`). Every document read and commit
runs off the loop. Per lane:

    vacant + queued   -> ReserveLead
    reserved, unbound -> verify worktree + profile -> idempotent spawn -> ConfirmLead
    bound, running    -> nothing (child recovery re-attaches it after a restart)
    bound, completed  -> FinishLead (done reserves the next ticket in the same CAS)
    reserved by an earlier root, unbound -> hold ambiguous (it may have started a lead)
    held / reported   -> nothing until a person retries or skips

A paused host (upgrade fence) reserves and starts nothing; it still folds
finished leads. The spawn operation ID is derived from the reservation, so a
crash between spawn and ConfirmLead re-binds the same run, never a second lead.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from ..protocol.types import StreamEvent, StreamEventType, harness_notice
from . import RoleConflict, RoleError, RoleRecord, read_roles
from .host import ROLE_DOC_SCAN_INTERVAL, RoleDocScan
from .lane_commands import (
    ConfirmLead,
    FinishLead,
    LaneCommand,
    ReserveLead,
    SetLeadHold,
)
from .lane_control import commit_lane, worktree_available
from .lanes import (
    FinishReceipt,
    FinishReport,
    HoldReason,
    LaneState,
    Reservation,
    SpawnBinding,
)

if TYPE_CHECKING:
    from ..runtime.loop import AgentLoop

logger = logging.getLogger(__name__)
LANE_NOTICE_EVENT = "lane_changed"
# Conflicting commits one rescan absorbs before it waits for the next trigger.
_MAX_CONFLICTS = 3


def lead_task(lane: LaneState, reservation: Reservation) -> str:
    """The lead's contract, built from the lane record only: a replay builds the same request."""
    target = lane.worktree.target
    return (
        f"lane {lane.name} · {reservation.ticket} (attempt {reservation.attempt})\n\n"
        f"You are the lead for lane \"{lane.name}\" ({lane.lane_id}). Carry ticket {reservation.ticket} "
        f"to completion.\nWorktree: {target.path} on branch {target.branch}. Make every change there.\n"
        "When the ticket is complete, call finish with status done; the harness then starts the lane's "
        "next ticket. If you cannot complete it, call finish with status blocked or failed and say why; "
        "the lane holds until it is retried or the ticket is skipped."
    )


class LaneSupervisor:
    def __init__(self, loop: AgentLoop, project_id: str, role_id: str) -> None:
        self._loop = loop
        self._project_id = project_id
        self._role_id = role_id
        self._root = loop.store.session_id
        self._wake = asyncio.Event()
        self._bound: frozenset[str] = frozenset()
        self._task: asyncio.Task[None] | None = None
        self.interval = ROLE_DOC_SCAN_INTERVAL
        # The role has a live or queued lead: a serve host keeps this root resident. True until a rescan says no.
        self.live = True
        # Test seam: set once a rescan finishes with nothing left to commit.
        self.settled = asyncio.Event()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    def poke(self) -> None:
        self.settled.clear()
        self._wake.set()

    def delivery_edge(self) -> None:
        """A durable delivery edge: rescan only when a bound lead's completion row has landed."""
        completions = self._loop.store.delivery_fold.completions_by_child
        if any(run_id in completions for run_id in self._bound):
            self.poke()

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _paused(self) -> bool:
        host = getattr(self._loop, "role_host", None)
        return host is not None and host.paused

    async def _run(self) -> None:
        registry = self._loop.project_registry
        scan = RoleDocScan(registry, self._project_id)
        await asyncio.to_thread(scan.changed)
        while True:
            self._wake.clear()
            try:
                await self._rescan()
            except (RoleError, OSError):
                logger.warning("lane supervisor rescan failed for role %s", self._role_id, exc_info=True)
            self.settled.set()
            while True:
                try:
                    await asyncio.wait_for(self._wake.wait(), self.interval)
                    break
                except TimeoutError:
                    if await asyncio.to_thread(scan.changed):
                        break

    async def _rescan(self) -> None:
        conflicts = 0
        registry = self._loop.project_registry
        while conflicts < _MAX_CONFLICTS:
            record = (await asyncio.to_thread(read_roles, registry, self._project_id)).get(self._role_id)
            if record is None or record.current_root != self._root:
                self.live = False
                return  # the role moved on; its new host supervises it
            self.live = any(lane.lead is not None or lane.queue for lane in record.lanes)
            self._bound = frozenset(
                lane.lead.run_id for lane in record.lanes if lane.lead is not None and lane.lead.run_id is not None
            )
            for lane in record.lanes:
                outcome = await self._step(record, lane)
                if outcome is not None:
                    conflicts += not outcome
                    break
            else:
                return

    async def _step(self, record: RoleRecord, lane: LaneState) -> bool | None:
        """None: nothing to do. True: committed. False: lost a CAS (reread)."""
        slot = lane.lead
        if slot is None:
            if not lane.queue or self._paused():
                return None
            return await self._commit(record, lane, ReserveLead())
        if slot.hold_reason is not None or slot.terminal_report is not None:
            return None
        reservation = slot.reservation
        if slot.run_id is None:
            if self._paused():
                return None
            if reservation.source_root != record.current_root:
                # An earlier root reserved it and may have started a lead before the switch: a person decides.
                return await self._hold(record, lane, reservation, HoldReason.AMBIGUOUS)
            return await self._start(record, lane, reservation)
        entry = self._loop.store.delivery_fold.completions_by_child.get(slot.run_id)
        if entry is None:
            return None
        status = entry.data.get("report_status")
        report = FinishReport(status) if status in FinishReport._value2member_map_ else None
        receipt = FinishReceipt(SpawnBinding(reservation, reservation.operation_id, slot.run_id), True, report)
        if report is FinishReport.DONE:
            following = lane.queue[1] if len(lane.queue) > 1 else None
            text = f"{reservation.ticket} done; " + (f"next {following}" if following else "queue empty")
        elif report is None:
            text = f"lead for {reservation.ticket} stopped without a finish report; lane held"
        else:
            text = f"{reservation.ticket} finished {report.value}; lane held (retry or skip it with /lane)"
        return await self._commit(record, lane, FinishLead(receipt), text)

    async def _start(self, record: RoleRecord, lane: LaneState, reservation: Reservation) -> bool:
        from ..agent.child_run_owner import ChildControlError
        from ..agent.runner import spawn_child

        loop = self._loop
        if not await asyncio.to_thread(worktree_available, lane.worktree):
            return await self._hold(record, lane, reservation, HoldReason.WORKTREE_UNAVAILABLE)
        model = lane.model_policy_ref.removeprefix("model:") if lane.model_policy_ref != "profile" else None
        admission = loop.child_model_policy().admit({"preset": lane.profile_revision, **({"model": model} if model else {})})
        if admission.error is not None:
            return await self._hold(record, lane, reservation, HoldReason.POLICY_UNAVAILABLE)
        try:
            outcome = await spawn_child(
                loop, agent_type=lane.profile_revision, task=lead_task(lane, reservation),
                cwd=lane.worktree.target.path, model=model, operation_id=reservation.operation_id,
                return_outcome=True,
            )
        except ChildControlError as exc:
            if exc.code == "operation_busy":
                return False
            logger.warning("lane %s lead did not start: %s", lane.lane_id, exc.code)
            return await self._hold(record, lane, reservation, HoldReason.INTERRUPTED)
        assert not isinstance(outcome, str)
        binding = SpawnBinding(reservation, reservation.operation_id, outcome.run_id)
        return await self._commit(
            record, lane, ConfirmLead(binding), f"started lead {outcome.run_id} for {reservation.ticket}",
        )

    async def _hold(self, record: RoleRecord, lane: LaneState, reservation: Reservation, reason: HoldReason) -> bool:
        return await self._commit(record, lane, SetLeadHold(reservation, reason), f"held: {reason.value}")

    async def _commit(self, record: RoleRecord, lane: LaneState, command: LaneCommand, text: str | None = None) -> bool:
        try:
            await asyncio.to_thread(
                commit_lane, self._loop.project_registry, self._project_id, record, lane.lane_id, command, retries=0,
            )
        except RoleConflict:
            return False
        if text is not None:
            await publish_lane_notice(self._loop, f"lane {lane.name}: {text}")
        return True


async def publish_lane_notice(loop: AgentLoop, text: str) -> None:
    """A transcript notice on the role root; inside a turn it waits for the next turn's start."""
    if loop._turn_active:
        loop._lane_notices = (*loop._lane_notices, text)
        return
    await _append_notice(loop, text)


async def flush_lane_notices(loop: AgentLoop) -> None:
    pending, loop._lane_notices = loop._lane_notices, ()
    for text in pending:
        await _append_notice(loop, text)


async def _append_notice(loop: AgentLoop, text: str) -> None:
    message = harness_notice("lane", text, event=LANE_NOTICE_EVENT)
    entry = await loop._append_turn_message(message)
    loop._publish_background_event(StreamEvent(
        StreamEventType.AGENT_NOTIFICATION,
        data={"kind": "harness_notice", "notification_id": entry.id, "text": message.content[0].text},
        row_seq=entry.seq,
    ))


def start_lane_supervisor(loop: AgentLoop) -> None:
    """Start the role root's supervisor once activation is complete."""
    opened = loop._role_opened
    project_id = opened.metadata.project_id
    if project_id is None or loop.project_registry is None or loop._lane_supervisor is not None:
        return
    supervisor = LaneSupervisor(loop, project_id, opened.record.role_id)
    loop._lane_supervisor = supervisor
    supervisor.start()


async def close_lane_supervisor(loop: AgentLoop) -> None:
    supervisor, loop._lane_supervisor = loop._lane_supervisor, None
    if supervisor is not None:
        await supervisor.close()


__all__ = [
    "LANE_NOTICE_EVENT", "LaneSupervisor", "close_lane_supervisor", "flush_lane_notices", "lead_task",
    "publish_lane_notice", "start_lane_supervisor",
]
