"""Reconcile the owner's ledger to the existing fenced input queue.

The reader does not depend on collector liveness or on any wake hint. No
result is presented from this module before the input transaction commits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from ..agent.pending_delivery import NotificationInput, StepDeliveryFlow
from ..storage_format import WriterLease
from .ledger import Record
from .references import WatchOwner

RECONCILE_SECONDS = 15
_BATCH = 16


@dataclass(slots=True)
class WatchDispatch:
    owner: WatchOwner
    lease: WriterLease
    flow: StepDeliveryFlow
    authorize: Callable[[Record], bool]
    cursor: str = ""

    def _read(self) -> tuple[tuple[Record, ...], int]:
        with self.owner.open(self.lease) as ledger:
            rows = ledger.records(lambda row: row.state == "pending" or row.result is not None)
        return rows, sum(row.state == "pending" and self.authorize(row) for row in rows)

    async def reconcile(self) -> int:
        """Run at activation and periodically, returning the count of pending authorized watches.

        Authorization must revalidate the bound principal and grant, including
        permission to keep the conversation in that audience. Execute it
        off-loop, with bounded I/O. Advance the cursor past a revoked record
        so inaccessible results cannot starve the rest of the ledger.
        """
        rows, pending = await asyncio.to_thread(self._read)
        accepted = self.flow.store.delivery_fold.watch_results
        unsettled = sorted(
            (row for row in rows if row.result is not None and row.watch_id not in accepted),
            key=lambda row: (row.watch_id <= self.cursor, row.watch_id),
        )
        for row in unsettled[:_BATCH]:
            if await asyncio.to_thread(self.authorize, row):
                owner = self.owner.root
                await self.flow.produce(NotificationInput("watch_result", {
                    "owner": {
                        "session_id": owner.source_session_id,
                        "incarnation_id": owner.source_incarnation_id,
                        "run_id": self.owner.run,
                    },
                    "scope": row.binding,
                    "result": row.result,
                    "result_id": row.watch_id,
                }, dedupe_key=row.watch_id))
            self.cursor = row.watch_id
        return pending
