"""Bridge the exact-root acceptance spool to the resident transcript writer."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...core.store._step_delivery import NotificationInput
from ...fleet.provenance import (
    FLEET_NOTIFICATION_KIND,
    fleet_notification_data,
    fleet_notification_fingerprint,
)
from ...fleet.spool import (
    FleetPendingSend,
    FleetSpoolError,
    acknowledge_fleet_send,
    pending_fleet_sends,
)
from ...session_incarnation import SessionOwner, current_owner
from ...storage_format import StorageFeature, feature_enabled

if TYPE_CHECKING:
    from ...agent.pending_delivery import StepDeliveryFlow

_LOGGER = logging.getLogger(__name__)
_FLEET_POLL_SECONDS = 1.0


def _notification(item: FleetPendingSend) -> dict[str, Any]:
    receipt = item.receipt
    return fleet_notification_data(receipt.event_id, receipt.operation_id, item.message)


class _FleetReceiver:
    def __init__(self, home: Path, owner: SessionOwner, flow: StepDeliveryFlow) -> None:
        self.home = home
        self.owner = owner
        self.flow = flow
        self.after = 0
        self.failed = False

    async def poll(self) -> None:
        try:
            page = await asyncio.to_thread(pending_fleet_sends, self.home, self.owner, after=self.after)
            self.after = page.next_after or 0
            for item in page.items:
                await self._deliver(item)
        except FleetSpoolError:
            if not self.failed:
                _LOGGER.warning("fleet delivery spool unavailable for %s", self.owner.source_session_id)
                self.failed = True
        else:
            self.failed = False

    async def _deliver(self, item: FleetPendingSend) -> None:
        event_id = item.receipt.event_id
        fold = self.flow.store.delivery_fold
        receipt = fold.fleet_notifications.get(event_id)
        if receipt is None:
            await self.flow.produce(NotificationInput(FLEET_NOTIFICATION_KIND, _notification(item), dedupe_key=event_id))
            return
        if receipt.row_id in fold.active_notifications:
            # Insertion isn't delivery. The flow still owns the pending/staged ID.
            return

        def prove(pending: FleetPendingSend, row_id: str) -> bool:
            # Only the installed durable fold supplies this receipt. The row was
            # appended, then removed from active state by a committed ack. Never
            # take a transcript lock underneath the publication lock.
            return row_id == receipt.row_id and fleet_notification_fingerprint(_notification(pending)) == receipt.fingerprint

        await asyncio.to_thread(
            acknowledge_fleet_send, self.home, self.owner,
            event_id=event_id, delivery_id=receipt.row_id, prove_delivery=prove,
        )

    async def run(self) -> None:
        while True:
            await asyncio.sleep(_FLEET_POLL_SECONDS)
            await self.poll()


class FleetDeliveryMixin:
    _fleet_receiver_task: asyncio.Task[None] | None = None

    async def _activate_fleet_receiver(self, flow: StepDeliveryFlow) -> None:
        if self._closed or not feature_enabled(self.store._storage_lease.observed_epoch, StorageFeature.FLEET_DELIVERY):
            return
        resolved = self._fleet_home_and_lease()
        if resolved is None:
            return
        home, _ = resolved
        owner = await asyncio.to_thread(current_owner, home, self.store.session_id)
        if owner is None or self._closed:
            return
        receiver = _FleetReceiver(home, owner, flow)
        await receiver.poll()
        if not self._closed:
            self._fleet_receiver_task = asyncio.create_task(receiver.run(), name="fleet-receiver")

    async def _close_fleet_receiver(self) -> None:
        task = self._fleet_receiver_task
        self._fleet_receiver_task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
