"""Bridge the exact-root acceptance spool to the resident transcript writer."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...core.checkpoints.mutation import ConversationGenerationConflict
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
    fleet_spool_file,
    pending_fleet_sends,
)
from ...session_incarnation import SessionOwner, current_owner
from ...storage_format import StorageFeature, feature_enabled
from .fleet_presence import FleetPresenceMixin

if TYPE_CHECKING:
    from ...agent.pending_delivery import StepDeliveryFlow

_LOGGER = logging.getLogger(__name__)
_FLEET_POLL_SECONDS = 1.0
_FLEET_FULL_POLL_SECONDS = 60.0  # backstop for a change the stat cannot see
# A write this close to now may share its mtime with a write still to come
# (coarse filesystem clocks), so it proves nothing. Scan instead.
_FLEET_RACY_NS = 2_000_000_000
_UNKNOWN = object()  # never equal to a recorded spool signature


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
        self._spool = fleet_spool_file(home, owner.source_session_id)
        self._seen: object = _UNKNOWN
        self._full_at = 0.0

    def _signature(self) -> object:
        try:
            info = os.stat(self._spool, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except OSError:
            return _UNKNOWN
        if time.time_ns() - info.st_mtime_ns < _FLEET_RACY_NS:
            return _UNKNOWN
        return (info.st_ino, info.st_size, info.st_mtime_ns)

    async def poll(self) -> None:
        # Every committed send rewrites the spool file (journal_mode DELETE, no
        # WAL), so an unchanged file since a scan that succeeded with no items
        # has nothing new. Stat before the scan: a send that commits during the
        # scan changes the file after this signature. Only a clean empty scan
        # records one, so items, a page cursor, or a failure scan again at once.
        seen = self._signature()
        now = asyncio.get_running_loop().time()
        if seen is not _UNKNOWN and seen == self._seen and now - self._full_at < _FLEET_FULL_POLL_SECONDS:
            return
        self._seen = _UNKNOWN
        self._full_at = now
        try:
            page = await asyncio.to_thread(pending_fleet_sends, self.home, self.owner, after=self.after)
            for item in page.items:
                await self._deliver(item)
            self.after = page.next_after or 0
            if not page.items:
                self._seen = seen
        except (FleetSpoolError, OSError, ConversationGenerationConflict):
            if not self.failed:
                _LOGGER.warning("fleet delivery temporarily unavailable for %s", self.owner.source_session_id, exc_info=True)
                self.failed = True
        else:
            self.failed = False

    async def _deliver(self, item: FleetPendingSend) -> None:
        event_id = item.receipt.event_id
        fold = self.flow.store.delivery_fold
        receipt = fold.fleet_notifications.get(event_id)
        if receipt is None:
            result = await self.flow.produce(
                NotificationInput(FLEET_NOTIFICATION_KIND, _notification(item), dedupe_key=event_id)
            )
            # A failed write can leave a complete row. A writer reload may
            # recover it as an unchanged admission, without publishing a wake.
            if not result.changed:
                installed = self.flow.store.delivery_fold
                recovered = installed.fleet_notifications.get(event_id)
                if recovered is not None and recovered.row_id in installed.active_notifications:
                    self.flow.wake("notification")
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


class FleetDeliveryMixin(FleetPresenceMixin):
    _fleet_receiver_task: asyncio.Task[None] | None = None
    _fleet_receiver_failed = False

    async def _activate_fleet_receiver(self, flow: StepDeliveryFlow) -> None:
        if self._closed or not feature_enabled(self.store._storage_lease.observed_epoch, StorageFeature.FLEET_DELIVERY):
            return
        resolved = self._fleet_home_and_lease()
        if resolved is None:
            return
        home, _ = resolved
        owner = await asyncio.to_thread(current_owner, home, self.store.session_id)
        if owner is None:
            self._fleet_receiver_failed = True
            return
        if self._closed:
            return
        receiver = _FleetReceiver(home, owner, flow)
        try:
            await receiver.poll()
        except Exception:
            self._fleet_receiver_failed = True
            _LOGGER.exception("fleet receiver could not start for %s", owner.source_session_id)
            return
        if not self._closed:
            self._fleet_receiver_task = asyncio.create_task(self._run_fleet_receiver(receiver), name="fleet-receiver")

    async def _run_fleet_receiver(self, receiver: _FleetReceiver) -> None:
        try:
            await receiver.run()
        except Exception:
            _LOGGER.exception("fleet receiver stopped for %s", receiver.owner.source_session_id)
        finally:
            self._fleet_receiver_failed = True
            await self._deactivate_fleet_presence()

    async def _close_fleet(self) -> None:
        await self._deactivate_fleet_presence()
        await self._close_fleet_receiver()

    async def _close_fleet_receiver(self) -> None:
        task = self._fleet_receiver_task
        self._fleet_receiver_task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
