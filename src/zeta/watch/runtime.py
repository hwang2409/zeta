"""Bind collection and logical acceptance to an active session runtime."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from ..core.store._child_runs import child_run_segments
from ..session_incarnation import current_owner
from ..storage_format import WriterLease
from .authority import WatchAccessRefused
from .collector import WatchCollector
from .dispatch import RECONCILE_SECONDS, WatchDispatch
from .ledger import Record, new_operation_id
from .references import WatchOwner
from .service import WatchAccess, WatchService

if TYPE_CHECKING:
    from ..agent.pending_delivery import StepDeliveryFlow

_LOG = logging.getLogger(__name__)


class RuntimeWatches:
    """One destination reconciler; the root runtime also runs discovery.

    The repo election still arbitrates discovery from other host runtimes.
    Closing the runtime joins both loops before the store loses its lease.
    """

    def __init__(
        self, flow: StepDeliveryFlow, session_id: str, run_id: str | None,
        refresh: Callable[[], None],
        on_projection: Callable[[], None] | None = None,
    ) -> None:
        self.flow = flow
        self.session_id = session_id
        self.run_id = run_id
        self._refresh = refresh
        self._on_projection = on_projection
        self.service: WatchService | None = None
        self.pending_count = 0
        self.projection: tuple[dict[str, Any], ...] = ()
        self._stop = asyncio.Event()
        self._tasks: tuple[asyncio.Task[None], ...] = ()

    async def start(self) -> None:
        lease = self.flow.store._storage_lease
        root = await asyncio.to_thread(current_owner, lease.home, self.session_id)
        if root is None or self._stop.is_set():
            return
        owner = WatchOwner(root, self.run_id)
        access = WatchAccess("host", False, self._can_read_child)
        self.service = WatchService(lease, owner, access)
        dispatch = WatchDispatch(owner, lease, self.flow, access.permits, on_change=self._refresh_projection)
        await self._reconcile(dispatch)
        if self._stop.is_set():
            return
        self._tasks = (asyncio.create_task(self._deliver(dispatch)),)
        if self.run_id is None:
            self._tasks += (asyncio.create_task(self._collect(WatchCollector(lease))),)

    def _set_projection(self, rows: tuple[dict[str, Any], ...]) -> None:
        if rows != self.projection:
            self.projection = rows
            if self._on_projection is not None:
                self._on_projection()

    async def project_watches(self) -> tuple[dict[str, Any], ...]:
        """Durable per-watch status projection shared by serve API and TUI."""
        service = self.service
        if service is None or self._stop.is_set():
            self._set_projection(())
            return ()
        try:
            rows = await asyncio.to_thread(service.list)
        except (OSError, ValueError):
            self._set_projection(())
            raise
        accepted = self.flow.store.delivery_fold.watch_results
        projected = tuple(_public_row(row, accepted=row.watch_id in accepted) for row in rows)
        self._set_projection(projected)
        return projected

    async def _refresh_projection(self) -> None:
        try:
            await self.project_watches()
        except (OSError, ValueError):
            _LOG.warning("watch status projection could not be refreshed", exc_info=True)

    async def action(self, arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Execute an owner-scoped action without exposing credential bindings."""
        service = self.service
        if service is None or self._stop.is_set():
            raise WatchAccessRefused("watch owner is unavailable")
        action = arguments.get("action")
        if action == "register" and set(arguments) <= {"action", "spec", "operation_id"}:
            spec = arguments.get("spec")
            operation = arguments.get("operation_id", new_operation_id())
            if not isinstance(spec, dict) or type(operation) is not str:
                raise ValueError("invalid watch registration")
            rows = await asyncio.to_thread(service.register, operation, spec)
            # Count synchronously with admission: there may be no other event
            # between registration and this child's last streamed token.
            current = await asyncio.to_thread(service.list)
            self._set_pending(sum(row.state == "pending" for row in current))
            accepted = self.flow.store.delivery_fold.watch_results
            self._set_projection(tuple(_public_row(row, accepted=row.watch_id in accepted) for row in current))
            # Registration only acknowledges; it never presents old results.
            return [_public_row(row, include_result=False) for row in rows]
        if action == "list" and set(arguments) == {"action"}:
            return list(await self.project_watches())
        if action == "retry" and set(arguments) == {"action", "watch_id"}:
            dispatch = self.flow.watch_dispatch
            if dispatch is not None and type(arguments["watch_id"]) is str:
                row = await dispatch.retry(arguments["watch_id"])
                return [_public_row(row, include_result=False)]
        if action == "cancel" and set(arguments) == {"action", "watch_id"}:
            watch_id = arguments["watch_id"]
            if type(watch_id) is str:
                row = await asyncio.to_thread(service.cancel, watch_id)
                if row is not None:
                    current = await asyncio.to_thread(service.list)
                    self._set_pending(sum(item.state == "pending" for item in current))
                    accepted = self.flow.store.delivery_fold.watch_results
                    self._set_projection(tuple(_public_row(item, accepted=item.watch_id in accepted) for item in current))
                    return [_public_row(row, include_result=False)]
                raise WatchAccessRefused("watch is unavailable")
        raise ValueError("invalid watch action")

    def _can_read_child(self, handle: str) -> bool:
        return _can_read_child_run(self.session_id, self.run_id, handle)

    async def _reconcile(self, dispatch: WatchDispatch) -> None:
        try:
            count = await dispatch.reconcile()
        except (OSError, ValueError):
            _LOG.warning("watch destination could not be reconciled", exc_info=True)
            return
        self._set_pending(count)

    def _set_pending(self, count: int) -> None:
        if count != self.pending_count:
            self.pending_count = count
            if self.run_id is not None:
                self._refresh()

    async def _tick(self, seconds: float) -> bool:
        try:
            async with asyncio.timeout(seconds):
                await self._stop.wait()
        except TimeoutError:
            return True
        return False

    async def _deliver(self, dispatch: WatchDispatch) -> None:
        while await self._tick(RECONCILE_SECONDS):
            await self._reconcile(dispatch)

    async def _collect(self, collector: WatchCollector) -> None:
        try:
            while not self._stop.is_set():
                try:
                    await asyncio.to_thread(collector.step)
                except (OSError, ValueError):
                    _LOG.warning("watch discovery could not be reconciled", exc_info=True)
                await self._tick(5)
        finally:
            await asyncio.to_thread(collector.close)

    async def close(self) -> None:
        self._stop.set()
        await asyncio.gather(*self._tasks)


def _can_read_child_run(session_id: str, run_id: str | None, handle: str) -> bool:
    try:
        parts = child_run_segments(session_id, handle)
        parent = child_run_segments(session_id, run_id)
        return len(parts) > len(parent) and parts[:len(parent)] == parent
    except ValueError:
        return False


def project_inactive_watches(
    lease: WriterLease, session_id: str, run_id: str | None,
) -> tuple[dict[str, Any], ...]:
    """Project durable watch status off-loop for an inactive/suspended owner."""
    try:
        root = current_owner(lease.home, session_id)
        if root is None:
            return ()
        owner = WatchOwner(root, run_id)
        access = WatchAccess("host", False, lambda handle: _can_read_child_run(session_id, run_id, handle))
        rows = WatchService(lease, owner, access).list()
    except (OSError, ValueError):
        return ()
    return tuple(
        _public_row(row, include_result=False)
        for row in rows
        if row.admission is not None or row.state != "settled"
    )


def _public_row(row: Record, *, include_result: bool = True, accepted: bool = False) -> dict[str, Any]:
    value = {"watch_id": row.watch_id, "state": row.state, "spec": row.spec}
    if row.spec["selector"] != "child" and row.state == "settled":
        value["state"] = row.admission or ("accepted" if accepted else "awaiting_admission")
        if accepted:
            value["result_id"] = row.watch_id
    elif include_result and row.result is not None:
        value.update(result_id=row.result_id, result=row.result)
    return value
