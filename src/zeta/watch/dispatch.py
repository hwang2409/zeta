"""Reconcile the owner's ledger to the existing fenced input queue.

The reader does not depend on collector liveness or on any wake hint. No
result is presented from this module before the input transaction commits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..core.store._step_delivery import AdmittedWatchInput, NotificationInput
from ..protocol.types import Message
from ..storage_format import StorageFeature, WriterLease, feature_enabled
from .input import WatchInputTooLarge, result_message
from .ledger import AdmissionStatus, Record
from .references import WatchOwner

if TYPE_CHECKING:
    from ..agent.pending_delivery import StepDeliveryFlow

RECONCILE_SECONDS = 15
_BATCH = 16


@dataclass(frozen=True, slots=True)
class WatchClaim:
    row: Record
    message: Message | None
    route: tuple[str, str] | None = None  # set only for a recovered commit


@dataclass(slots=True)
class WatchDispatch:
    owner: WatchOwner
    lease: WriterLease
    flow: StepDeliveryFlow
    authorize: Callable[[Record], bool]
    cursor: str = ""
    ready: str | None = None
    attempted: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.flow.watch_dispatch = self

    def _current(self, row: Record) -> bool:
        with self.owner.open(self.lease) as ledger:
            return row in ledger.records(lambda item: item.watch_id == row.watch_id) and self.authorize(row)

    async def settle(self, claim: WatchClaim, status: AdmissionStatus) -> None:
        def update() -> None:
            with self.owner.open(self.lease) as ledger:
                ledger.set_admission(claim.row, status)

        await asyncio.to_thread(update)

    async def retry(self, watch_id: str) -> Record:
        def reopen() -> Record:
            with self.owner.open(self.lease) as ledger:
                row = next(iter(ledger.records(lambda item: item.watch_id == watch_id)), None)
                if row is not None and row.admission is not None and self.authorize(row):
                    updated = ledger.set_admission(row, None)
                    if updated is not None:
                        return updated
            raise ValueError("watch is not awaiting recovery")

        row = await asyncio.to_thread(reopen)
        self.attempted.discard(watch_id)
        await self.reconcile()
        return row

    def _external(self, rows: tuple[Record, ...]) -> list[Record]:
        if not feature_enabled(self.lease.observed_epoch, StorageFeature.WATCH_INPUT):
            return []
        fold = self.flow.store.delivery_fold
        return sorted((
            row for row in rows if row.result is not None and row.spec["selector"] != "child"
            and row.admission is None and row.watch_id not in self.attempted
            and (row.watch_id not in fold.watch_results or row.watch_id in fold.active_notifications)
        ), key=lambda row: (row.watch_id <= self.cursor, row.watch_id))

    async def claim(self) -> WatchClaim | None:
        rows, _ = await asyncio.to_thread(self._read)
        self.ready = None
        for row in self._external(rows)[:_BATCH]:
            if not await asyncio.to_thread(self.authorize, row):
                continue
            self.attempted.add(row.watch_id)
            self.cursor = row.watch_id
            store = self.flow.store
            if row.watch_id in store.delivery_fold.watch_results:
                batches = store.delivery_fold.staged_notification_batches.newest_first
                batch = next((item for item in batches if item.notification_ids == (row.watch_id,)), None)
                if batch is None:
                    # Older generic rows are not admitted singletons. Never rerender them.
                    await self.settle(WatchClaim(row, None), "watch_delivery_blocked")
                    continue
                ref = next(ref for ref in store.branch_refs() if ref.id == batch.source[0])
                route = store.entry(ref).data.get("watch_route")
                if route is None:
                    await self.settle(WatchClaim(row, None), "watch_delivery_blocked")
                    continue
                return WatchClaim(row, batch.message, (route[0], route[1]))
            assert row.result is not None
            try:
                return WatchClaim(row, result_message(row.watch_id, row.result))
            except WatchInputTooLarge:
                return WatchClaim(row, None)
        return None

    async def authorize_claim(self, claim: WatchClaim) -> bool:
        return await asyncio.to_thread(self._current, claim.row)

    async def commit(self, claim: WatchClaim, route: tuple[str, str], generation: int) -> None:
        assert claim.message is not None
        await self.flow.store.commit_delivery_input(AdmittedWatchInput(
            self._notice(claim.row), claim.message, route, generation, lambda: self._current(claim.row),
        ))

    def _notice(self, row: Record) -> dict:
        root = self.owner.root
        return {
            "kind": "watch_result", "origin": "notification",
            "owner": {"session_id": root.source_session_id,
                      "incarnation_id": root.source_incarnation_id, "run_id": self.owner.run},
            "scope": row.binding, "result": row.result, "result_id": row.watch_id,
        }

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
        if self.ready is None:
            for row in self._external(rows)[:_BATCH]:
                if await asyncio.to_thread(self.authorize, row) and row.watch_id not in self.attempted:
                    if self.ready is None:
                        self.ready = row.watch_id
                        self.flow.wake_watch_admission()
                    break
                self.cursor = row.watch_id
        accepted = self.flow.store.delivery_fold.watch_results
        unsettled = sorted(
            (row for row in rows if row.result is not None and row.spec["selector"] == "child" and row.watch_id not in accepted),
            key=lambda row: (row.watch_id <= self.cursor, row.watch_id),
        )
        for row in unsettled[:_BATCH]:
            if await asyncio.to_thread(self.authorize, row):
                notice = self._notice(row)
                notice.pop("kind")
                await self.flow.produce(NotificationInput("watch_result", notice, dedupe_key=row.watch_id))
            self.cursor = row.watch_id
        return pending
