"""Reconcile the owner's ledger to the existing fenced input queue.

The reader does not depend on collector liveness or on any wake hint. No
result is presented from this module before the input transaction commits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from ..core.store._step_delivery import AdmittedWatchInput, NotificationInput
from ..core.thread_call import run_must_complete_thread_call
from ..protocol.types import Message
from ..storage_format import StorageFeature, WriterLease, feature_enabled
from .authority import WatchAccessRefused
from .input import WatchInputTooLarge, result_message
from .ledger import WATCH_RETRY_HINTS, AdmissionStatus, Record
from .references import WatchOwner

if TYPE_CHECKING:
    from ..agent.pending_delivery import StepDeliveryFlow
    from ..durable_roles.watch_handoff import IncomingWatch
    from .ledger import Ledger

RECONCILE_SECONDS = 15
_BATCH = 16


OwnerPhase = Literal["idle", "probing", "signalled", "claiming", "in_flight"]


@dataclass(frozen=True, slots=True)
class WatchClaim:
    row: Record
    message: Message | None
    route: tuple[str, str] | None = None  # set only for a recovered commit


@dataclass(frozen=True, slots=True)
class _AdmissionOwner:
    """Single owner for external watch signal -> claiming -> in-flight -> idle."""

    phase: OwnerPhase = "idle"
    token: object | None = None
    watch_id: str | None = None
    claim: WatchClaim | None = None


@dataclass(slots=True)
class WatchDispatch:
    owner: WatchOwner
    lease: WriterLease
    flow: StepDeliveryFlow
    prepare: Callable[[Record], AbstractContextManager[None] | None]
    on_change: Callable[[], Awaitable[None]] | None = None
    incoming: IncomingWatch | None = None
    cursor: str = ""
    _admission: _AdmissionOwner = field(default_factory=_AdmissionOwner)
    _refresh_input: bool = False
    _confirm_admission: bool = False

    def __post_init__(self) -> None:
        self.flow.watch_dispatch = self

    @property
    def ready(self) -> str | None:
        return self._admission.watch_id if self._admission.phase == "signalled" else None

    async def _notify_change(self) -> None:
        if self.on_change is not None:
            await self.on_change()

    def _ledger(self, row: Record) -> AbstractContextManager[Ledger]:
        if row.destination is None:
            return self.owner.open(self.lease)
        if self.incoming is None:
            raise WatchAccessRefused("watch destination unavailable")
        return self.incoming.open()

    def _prepare(self, row: Record) -> AbstractContextManager[None] | None:
        if row.destination is None:
            return self.prepare(row)
        return None if self.incoming is None else self.incoming.prepare(row)

    def _candidate(self, row: Record) -> AbstractContextManager[None] | None:
        guard = self._prepare(row)
        if guard is not None:
            with self._ledger(row) as ledger:
                if ledger.records(lambda item: item.watch_id == row.watch_id) == (row,):
                    return guard
        return None

    @contextmanager
    def _effect(self, row: Record, guard: AbstractContextManager[None]) -> Iterator[None]:
        with self._ledger(row) as ledger, guard:
            if ledger.records(lambda item: item.watch_id == row.watch_id) != (row,):
                raise WatchAccessRefused("watch candidate changed")
            yield

    async def settle(self, claim: WatchClaim, status: AdmissionStatus) -> bool:
        def update() -> bool:
            guard = self._prepare(claim.row)
            if guard is None:
                return False
            try:
                with self._ledger(claim.row) as ledger, guard:
                    return ledger.set_admission(claim.row, status) is not None
            except WatchAccessRefused:
                return False

        try:
            updated = await run_must_complete_thread_call(update)
        except OSError:
            self._confirm_admission = True
            raise
        if updated:
            await self._notify_change()
        return updated

    async def retry(self, watch_id: str) -> Record:
        def reopen() -> Record:
            with self.owner.open(self.lease) as ledger:
                row = next(iter(ledger.records(lambda item: item.watch_id == watch_id)), None)
            if row is None and self.incoming is not None and self.incoming.ref.item_id == watch_id:
                row = self.incoming.row()
            if row is not None and row.admission in WATCH_RETRY_HINTS:
                guard = self._prepare(row)
                if guard is not None:
                    with self._ledger(row) as ledger, guard:
                        updated = ledger.set_admission(row, None)
                        if updated is not None:
                            return updated
            raise ValueError("watch is not awaiting recovery")

        if self._confirm_admission:
            await run_must_complete_thread_call(self._confirm_ledger)
            self._confirm_admission = False
        try:
            row = await run_must_complete_thread_call(reopen)
        except OSError:
            self._confirm_admission = True
            raise
        await self.reconcile()
        await self._notify_change()
        return row

    def _external(self, rows: tuple[Record, ...]) -> list[Record]:
        if not feature_enabled(self.lease.observed_epoch, StorageFeature.WATCH_INPUT):
            return []
        fold = self.flow.store.delivery_fold
        in_flight_id = self._admission.watch_id if self._admission.phase == "in_flight" else None
        return sorted((
            row for row in rows if row.result is not None and row.spec["selector"] != "child"
            and row.admission is None and row.watch_id != in_flight_id
            and (row.watch_id not in fold.watch_results or row.watch_id in fold.active_notifications)
        ), key=lambda row: (row.watch_id <= self.cursor, row.watch_id))

    def _confirm_ledger(self) -> None:
        with self.owner.open(self.lease) as ledger:
            ledger.confirm_publication()
        if self.incoming is not None:
            with self.incoming.open() as ledger:
                ledger.confirm_publication()

    async def _refresh_if_needed(self) -> None:
        if self._confirm_admission:
            await run_must_complete_thread_call(self._confirm_ledger)
            self._confirm_admission = False
        if self._refresh_input:
            await self.flow.store._refresh_off_loop(confirm_watch_input=True)
            self._refresh_input = False

    def _release(self, token: object, claim: WatchClaim) -> None:
        if self._admission.token is token and self._admission.claim is claim:
            self._admission = _AdmissionOwner()

    async def claim(self, scope: ExitStack) -> WatchClaim | None:
        if self._admission.phase in {"claiming", "in_flight"}:
            return None
        prior_id = self._admission.watch_id if self._admission.phase == "signalled" else None
        token = object()
        self._admission = _AdmissionOwner("claiming", token, prior_id)
        try:
            await self._refresh_if_needed()
            rows, _ = await asyncio.to_thread(self._read)
            candidates = self._external(rows)
            if prior_id is not None:
                candidates.sort(key=lambda row: row.watch_id != prior_id)
            for row in candidates[:_BATCH]:
                guard = await asyncio.to_thread(self._candidate, row)
                if guard is None:
                    self.cursor = row.watch_id
                    continue
                if self._admission.token is not token:
                    return None
                store = self.flow.store
                if row not in self._external((row,)):
                    continue
                try:
                    with guard:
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
                        scope.callback(self._release, token, claim)
                        self._admission = _AdmissionOwner("in_flight", token, row.watch_id, claim)
                        return claim
                except WatchAccessRefused:
                    self.cursor = row.watch_id
            return None
        finally:
            if self._admission.token is token and self._admission.phase == "claiming":
                self._admission = _AdmissionOwner()

    async def authorize_claim(self, claim: WatchClaim) -> AbstractContextManager[None]:
        guard = await asyncio.to_thread(self._candidate, claim.row)
        if guard is None:
            raise WatchAccessRefused("watch grant or candidate changed")
        return guard

    async def commit(self, claim: WatchClaim, route: tuple[str, str], generation: int) -> None:
        assert claim.message is not None
        guard = await self.authorize_claim(claim)
        self._refresh_input = True
        await self.flow.store.commit_delivery_input(AdmittedWatchInput(
            self._notice(claim.row), claim.message, route, generation, lambda: self._effect(claim.row, guard),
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
            rows = ledger.records(lambda row: row.destination is None and (row.state == "pending" or row.result is not None))
        if self.incoming is not None:
            try:
                rows += (self.incoming.row(),)
            except (OSError, ValueError):
                pass
        return rows, sum(row.state == "pending" for row in rows)

    async def reconcile(self) -> int:
        """Run at activation and periodically, returning the exact owner's durable pending count.

        Effects and admission still revalidate the bound principal and grant,
        including permission to keep the conversation in that audience. Execute
        revalidation off-loop, with bounded I/O. Advance the cursor past a
        revoked record so inaccessible results cannot starve the rest of the
        ledger.
        """
        if self._admission.phase == "idle":
            await self._refresh_if_needed()
        rows, pending = await asyncio.to_thread(self._read)
        if self._admission.phase == "idle":
            token = object()
            self._admission = _AdmissionOwner("probing", token)
            try:
                for row in self._external(rows)[:_BATCH]:
                    guard = await asyncio.to_thread(self._candidate, row)
                    if guard is not None:
                        try:
                            with guard:
                                if self._admission.token is not token:
                                    break
                                if self._external((row,)):
                                    self._admission = _AdmissionOwner("signalled", token, row.watch_id)
                                    self.flow.wake_watch_admission()
                                    break
                        except WatchAccessRefused:
                            pass
                    if self._admission.token is not token:
                        break
                    self.cursor = row.watch_id
            finally:
                if self._admission.token is token and self._admission.phase == "probing":
                    self._admission = _AdmissionOwner()
        accepted = self.flow.store.delivery_fold.watch_results
        unsettled = sorted(
            (row for row in rows if row.result is not None and row.spec["selector"] == "child" and row.watch_id not in accepted),
            key=lambda row: (row.watch_id <= self.cursor, row.watch_id),
        )
        for row in unsettled[:_BATCH]:
            if await asyncio.to_thread(self.prepare, row) is not None:
                notice = self._notice(row)
                notice.pop("kind")
                await self.flow.produce(NotificationInput("watch_result", notice, dedupe_key=row.watch_id))
            self.cursor = row.watch_id
        if self._admission.phase in {"idle", "signalled"}:
            await self._notify_change()
        return pending
