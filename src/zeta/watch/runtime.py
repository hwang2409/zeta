"""Bind collection and logical acceptance to an active session runtime."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from ..session_incarnation import current_owner
from .authority import WatchAccessRefused
from .collector import WatchCollector
from .dispatch import RECONCILE_SECONDS, WatchDispatch
from .effects import WatchEffects
from .ledger import new_operation_id
from .reader import watch_status
from .references import WatchOwner
from .service import WatchAccess, WatchService

if TYPE_CHECKING:
    from ..agent.pending_delivery import StepDeliveryFlow
    from ..durable_roles.watch_handoff import IncomingWatch

_LOG = logging.getLogger(__name__)


class RuntimeWatches:
    """One destination reconciler; the root runtime also runs discovery.

    The repo election still arbitrates discovery from other host runtimes.
    Closing the runtime joins both loops before the store loses its lease.
    """

    def __init__(
        self, flow: StepDeliveryFlow, session_id: str, run_id: str | None,
        refresh: Callable[[], None],
        on_change: Callable[[], None], *, effects: WatchEffects | None = None,
        incoming: IncomingWatch | None = None,
    ) -> None:
        self.flow = flow
        self.session_id = session_id
        self.run_id = run_id
        self._refresh = refresh
        self._on_change = on_change
        self._effects = effects
        self._incoming = incoming
        self.service: WatchService | None = None
        self.pending_count = 0
        self._collecting = True
        self._stop = asyncio.Event()
        self._settled = asyncio.Event()
        self._tasks: tuple[asyncio.Task[None], ...] = ()

    async def start(self) -> None:
        lease = self.flow.store._storage_lease
        root = await asyncio.to_thread(current_owner, lease.home, self.session_id)
        if root is None or self._stop.is_set():
            return
        owner = WatchOwner(root, self.run_id)
        access = WatchAccess.for_owner(self.session_id, self.run_id)
        self.service = WatchService(lease, owner, access, self._effects)
        dispatch = WatchDispatch(owner, lease, self.flow, self.service.prepare,
                                 on_change=self._notify_change, incoming=self._incoming)
        await self._reconcile(dispatch)
        if self._stop.is_set():
            return
        self._tasks = (asyncio.create_task(self._deliver(dispatch)),)
        if self.run_id is None:
            loop = asyncio.get_running_loop()

            def hint(target: WatchOwner) -> None:
                if target == owner:
                    loop.call_soon_threadsafe(self._settled.set)

            collector = WatchCollector(lease, hint, self._effects, incoming=self._incoming)
            self._tasks += (asyncio.create_task(self._collect(collector)),)

    async def _notify_change(self) -> None:
        self._on_change()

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
            self._set_pending(await asyncio.to_thread(service.owner.pending_count, service.lease))
            self._on_change()
            # Registration only acknowledges; it never presents old results.
            return [watch_status(row) for row in rows]
        if action == "retry" and set(arguments) == {"action", "watch_id"}:
            dispatch = self.flow.watch_dispatch
            if dispatch is not None and type(arguments["watch_id"]) is str:
                row = await dispatch.retry(arguments["watch_id"])
                return [watch_status(row)]
        if action == "cancel" and set(arguments) == {"action", "watch_id"}:
            watch_id = arguments["watch_id"]
            if type(watch_id) is str:
                row = await asyncio.to_thread(service.cancel, watch_id)
                if row is not None:
                    self._set_pending(await asyncio.to_thread(service.owner.pending_count, service.lease))
                    self._on_change()
                    return [watch_status(row)]
                raise WatchAccessRefused("watch is unavailable")
        raise ValueError("invalid watch action")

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
        while not self._stop.is_set():
            try:
                async with asyncio.timeout(RECONCILE_SECONDS):
                    await self._settled.wait()
            except TimeoutError:
                pass
            self._settled.clear()
            if not self._stop.is_set():
                await self._reconcile(dispatch)

    def pause_collection(self) -> None:
        """Start no new discovery step; a step in flight and delivery continue."""
        self._collecting = False

    def resume_collection(self) -> None:
        self._collecting = True

    async def _collect(self, collector: WatchCollector) -> None:
        try:
            while not self._stop.is_set():
                if self._collecting:
                    try:
                        await asyncio.to_thread(collector.step)
                    except (OSError, ValueError):
                        _LOG.warning("watch discovery could not be reconciled", exc_info=True)
                await self._tick(5)
        finally:
            await asyncio.to_thread(collector.close)

    async def close(self) -> None:
        self._stop.set()
        self._settled.set()
        await asyncio.gather(*self._tasks)
