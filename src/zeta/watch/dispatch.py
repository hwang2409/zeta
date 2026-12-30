"""Reconcile the owner's ledger to the existing fenced input queue.

The reader does not depend on collector liveness or on any wake hint. No
result is presented from this module before the input transaction commits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..core.store._step_delivery import AdmittedWatchInput, NotificationInput
from ..core.thread_call import run_must_complete_thread_call
from ..protocol.types import Message
from ..storage_format import StorageFeature, WriterLease, feature_enabled
from .input import WatchInputTooLarge, result_message
from .ledger import WATCH_RETRY_HINTS, AdmissionStatus, Record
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
    _in_flight: dict[str, WatchClaim] = field(default_factory=dict)
    _refresh_input: bool = False
    _confirm_admission: bool = False

    def __post_init__(self) -> None:
        self.flow.watch_dispatch = self

    def _current(self, row: Record) -> bool:
        with self.owner.open(self.lease) as ledger:
            return row in ledger.records(lambda item: item.watch_id == row.watch_id) and self.authorize(row)

    async def settle(self, claim: WatchClaim, status: AdmissionStatus) -> bool:
        def update() -> bool:
            with self.owner.open(self.lease) as ledger:
                return self.authorize(claim.row) and ledger.set_admission(claim.row, status) is not None

        try:
            return await run_must_complete_thread_call(update)
        except OSError:
            self._confirm_admission = True
            raise

    async def retry(self, watch_id: str) -> Record:
        def reopen() -> Record:
            with self.owner.open(self.lease) as ledger:
                row = next(iter(ledger.records(lambda item: item.watch_id == watch_id)), None)
                if row is not None and row.admission in WATCH_RETRY_HINTS and self.authorize(row):
                    updated = ledger.set_admission(row, None)
                    if updated is not None:
                        return updated
            raise ValueError("watch is not awaiting recovery")

        await self._refresh_if_needed()
        try:
            row = await run_must_complete_thread_call(reopen)
        except OSError:
            self._confirm_admission = True
            raise
        await self.reconcile()
        return row

    def _external(self, rows: tuple[Record, ...]) -> list[Record]:
        if not feature_enabled(self.lease.observed_epoch, StorageFeature.WATCH_INPUT):
            return []
        fold = self.flow.store.delivery_fold
        return sorted((
            row for row in rows if row.result is not None and row.spec["selector"] != "child"
            and row.admission is None and row.watch_id not in self._in_flight
            and (row.watch_id not in fold.watch_results or row.watch_id in fold.active_notifications)
        ), key=lambda row: (row.watch_id <= self.cursor, row.watch_id))

    def _confirm_ledger(self) -> None:
        with self.owner.open(self.lease) as ledger:
            ledger.confirm_publication()

    async def _refresh_if_needed(self) -> None:
        if self._confirm_admission:
            await run_must_complete_thread_call(self._confirm_ledger)
            self._confirm_admission = False
        if self._refresh_input:
            await self.flow.store._refresh_off_loop(confirm_watch_input=True)
            self._refresh_input = False

    def _release(self, claim: WatchClaim) -> None:
        key = claim.row.watch_id
        if self._in_flight.get(key) is claim:
            del self._in_flight[key]

    async def claim(self, scope: ExitStack) -> WatchClaim | None:
        await self._refresh_if_needed()
        rows, _ = await asyncio.to_thread(self._read)
        self.ready = None
        for row in self._external(rows)[:_BATCH]:
            if not await asyncio.to_thread(self._current, row):
                continue
            store = self.flow.store
            if row not in self._external((row,)):
                continue
            self.cursor = row.watch_id
            fold = store.delivery_fold
            if row.watch_id in fold.watch_results:
                staged = fold.staged_watch_inputs.get(row.watch_id)
                claim = WatchClaim(row, staged.message if staged else None, staged.route if staged else None)
            else:
                assert row.result is not None
                try:
                    claim = WatchClaim(row, result_message(row.watch_id, row.result))
                except WatchInputTooLarge:
                    claim = WatchClaim(row, None)
            # The watchdog may discard the result, even after its worker finishes.
            # Register cleanup with the request before publishing the reservation.
            scope.callback(self._release, claim)
            self._in_flight[row.watch_id] = claim
            if self.ready == row.watch_id:
                self.ready = None
            return claim
        return None

    async def authorize_claim(self, claim: WatchClaim) -> bool:
        return await asyncio.to_thread(self._current, claim.row)

    async def commit(self, claim: WatchClaim, route: tuple[str, str], generation: int) -> None:
        assert claim.message is not None
        self._refresh_input = True
        await self.flow.store.commit_delivery_input(AdmittedWatchInput(
            self._notice(claim.row), claim.message, route, generation, lambda: self._current(claim.row),
        ))
        self._refresh_input = False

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
        if not self._in_flight:
            await self._refresh_if_needed()
        rows, pending = await asyncio.to_thread(self._read)
        if self.ready is None:
            for row in self._external(rows)[:_BATCH]:
                if await asyncio.to_thread(self._current, row) and self._external((row,)):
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
