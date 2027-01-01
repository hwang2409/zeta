"""Keep exactly one lead alive per lane of the role this root hosts.

One supervisor runs on the role root loop from `_activate_role`, so the host
that holds the role claim is the only one that starts leads. It rescans the
role document on activation, on a lead's committed completion, on
`RoleHost.resume()`, after its own commits and when `RoleDocScan` sees an
outside change (every `ROLE_DOC_SCAN_INTERVAL`). Every document read and commit
runs off the loop. Per lane:

    vacant + queued   -> ReserveLead
    reserved, unbound -> the spawn record proves a run -> ConfirmLead (held or not)
                         else verify worktree + profile -> idempotent spawn -> ConfirmLead
    bound, running    -> nothing (child recovery re-attaches it after a restart)
    bound, completed  -> FinishLead (done reserves the next ticket in the same CAS)
    reserved by an earlier root, unbound -> hold ambiguous; a record that proves no lead -> RetryLead
    held / reported   -> nothing until a person retries or skips

A lead's completion is read from the store that owns its root: this root's, or
the earlier root's that a role switch carried (`SourceRecovery`); with neither,
its durable lifecycle. Leads with no delivery edge here are rescanned every
interval. A paused host (upgrade fence) reserves and starts nothing; it still
folds finished leads. The spawn operation ID is derived from the reservation,
so a crash between spawn and ConfirmLead re-binds the same run, never a second lead.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from ..core.child_spawn_operation import ChildSpawnLockOrderError
from ..core.session_files import SessionError
from ..protocol.types import StreamEvent, StreamEventType, harness_notice
from . import RoleConflict, RoleError, RoleRecord, read_roles
from .host import ROLE_DOC_SCAN_INTERVAL, RoleDocScan
from .lane_commands import (
    ConfirmLead,
    FinishLead,
    LaneCommand,
    ReserveLead,
    RetryLead,
    SetLeadHold,
)
from .lane_control import (
    LeadSpawnUnsettled,
    commit_lane,
    lead_stopped,
    spawned_run,
    worktree_available,
)
from .lanes import (
    FinishReceipt,
    FinishReport,
    HoldReason,
    LaneState,
    LeadSlot,
    Reservation,
    SpawnBinding,
)

if TYPE_CHECKING:
    from ..core.store import ConversationStore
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
        # A lead with no delivery edge on this loop (unbound, or on an earlier root): the scan interval rescans.
        self._watching = False
        self._sessions = loop.store.session_dir.parent
        self._epoch = loop.project_registry._storage_lease.observed_epoch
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
        for run_id in self._bound:
            store = self._completion_store(run_id)
            if store is not None and run_id in store.delivery_fold.completions_by_child:
                self.poke()
                return

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _paused(self) -> bool:
        host = getattr(self._loop, "role_host", None)
        return host is not None and host.paused

    def _completion_store(self, run_id: str) -> ConversationStore | None:
        """The store a lead's completion lands on: this root's, or the earlier root's a role switch carried."""
        root = run_id.partition(":")[0]
        if root == self._root:
            return self._loop.store
        for source in self._loop._child_recovery_sources:
            if source.source.root_id == root:
                return source.store
        return None

    async def _run(self) -> None:
        registry = self._loop.project_registry
        scan = RoleDocScan(registry, self._project_id)
        await asyncio.to_thread(scan.changed)
        lock_order_noticed = False
        while True:
            self._wake.clear()
            try:
                await self._rescan()
                lock_order_noticed = False
            except (RoleError, SessionError, OSError):
                logger.warning("lane supervisor rescan failed for role %s", self._role_id, exc_info=True)
            except ChildSpawnLockOrderError:
                # A harness bug, not a lane state: loud in the log and once per run of failures on the root.
                logger.exception("lane supervisor lock-order error for role %s", self._role_id)
                if not lock_order_noticed:
                    lock_order_noticed = True
                    try:
                        await publish_lane_notice(
                            self._loop, "lane supervisor hit a child-spawn lock-order error; lanes are not advancing",
                        )
                    except SessionError:
                        # The notice is best effort; losing it must not end the supervisor.
                        logger.exception("lane supervisor lock-order notice failed for role %s", self._role_id)
            self.settled.set()
            while True:
                try:
                    await asyncio.wait_for(self._wake.wait(), self.interval)
                    break
                except TimeoutError:
                    # A lead on an earlier root's store, or an unbound one, has no delivery edge here.
                    if self._watching or await asyncio.to_thread(scan.changed):
                        break

    def _set_live(self, live: bool) -> None:
        changed, self.live = live != self.live, live
        sink = self._loop.work_changed_sink
        if changed and sink is not None:
            sink()  # a serve host parks or closes this root by `live`

    async def _rescan(self) -> None:
        conflicts = 0
        registry = self._loop.project_registry
        while conflicts < _MAX_CONFLICTS:
            record = (await asyncio.to_thread(read_roles, registry, self._project_id)).get(self._role_id)
            if record is None or record.current_root != self._root:
                self._watching = False
                self._set_live(False)
                return  # the role moved on; its new host supervises it
            self._set_live(any(lane.lead is not None or lane.queue for lane in record.lanes))
            slots = [lane.lead for lane in record.lanes if lane.lead is not None and lane.lead.terminal_report is None]
            self._bound = frozenset(slot.run_id for slot in slots if slot.run_id is not None)
            self._watching = any(slot.run_id is None or not slot.run_id.startswith(f"{self._root}:") for slot in slots)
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
        if slot.terminal_report is not None:
            return None  # reported: a person retries or skips
        if slot.run_id is None:
            return await self._unbound(record, lane, slot)
        if slot.hold_reason is not None:
            return None  # held: a person releases, retries or skips
        return await self._fold(record, lane, slot.reservation, slot.run_id)

    async def _unbound(self, record: RoleRecord, lane: LaneState, slot: LeadSlot) -> bool | None:
        """Re-bind a lead the reservation's spawn record proves, before anything can start or replace one."""
        reservation = slot.reservation
        try:
            run_id = await asyncio.to_thread(spawned_run, self._sessions, self._epoch, reservation)
            settled = True
        except LeadSpawnUnsettled:
            run_id, settled = None, False
        if run_id is not None:
            binding = SpawnBinding(reservation, reservation.operation_id, run_id)
            return await self._commit(record, lane, ConfirmLead(binding), f"bound lead {run_id} for {reservation.ticket}")
        if reservation.source_root != record.current_root:
            # An earlier root reserved it. Unproven: a person decides. Proven unstarted: a new attempt here.
            if slot.hold_reason is None:
                return await self._hold(record, lane, reservation, HoldReason.AMBIGUOUS)
            if settled and slot.hold_reason is HoldReason.AMBIGUOUS and not self._paused():
                return await self._commit(
                    record, lane, RetryLead(reservation), f"the earlier root started no lead for {reservation.ticket}; retried",
                )
            return None
        if slot.hold_reason is not None or not settled or self._paused():
            return None
        return await self._start(record, lane, reservation)

    async def _fold(self, record: RoleRecord, lane: LaneState, reservation: Reservation, run_id: str) -> bool | None:
        store = self._completion_store(run_id)
        if store is None:
            # No store here carries the run: its durable lifecycle decides, and a stop without a row is ambiguous.
            if not await asyncio.to_thread(lead_stopped, self._sessions, run_id):
                return None
            report = None
        else:
            entry = store.delivery_fold.completions_by_child.get(run_id)
            if entry is None:
                return None
            status = entry.data.get("report_status")
            report = FinishReport(status) if status in FinishReport._value2member_map_ else None
        receipt = FinishReceipt(SpawnBinding(reservation, reservation.operation_id, run_id), True, report)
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
        policy = lane.model_policy_ref
        model = policy.removeprefix("model:") if policy.startswith("model:") else None
        request = {"preset": lane.profile_revision, **({"model": model} if model else {})}
        if (policy != "profile" and not model) or loop.child_model_policy().admit(request).error is not None:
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
                commit_lane, self._loop.project_registry, self._project_id, record, lane.lane_id, command,
                sessions_dir=self._sessions,
                # A started lead's handle must land even when a hold committed while it started.
                retries=1 if isinstance(command, ConfirmLead) else 0,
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
