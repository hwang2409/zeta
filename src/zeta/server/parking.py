"""session_park: the busy sessions a client left, and the idle ones being closed."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .connections import last_turn_outcome
from .protocol import EventDescriptor

if TYPE_CHECKING:
    from .connections import ConnectionRegistry
    from .control import ServeControl
    from .session_controllers import SessionController, SessionControllers

def keeps_resident(control: ServeControl) -> bool:
    """Parking only: work, a notification waiting for a held account that this
    pair can run at release, or a role root whose lanes it keeps running."""
    loop = control.runtime.loop
    return control.holds_work() or keeps_lanes(control) or (
        loop is not None and loop.notification_gated and control.wake_can_start()
    )


def keeps_lanes(control: ServeControl) -> bool:
    """A role root that keeps its lanes' leads running; serve hosts it with or without a client."""
    loop = control.runtime.loop
    return loop is not None and loop._lane_supervisor is not None and loop._lane_supervisor.live


class ParkedPairs:
    """The parking policy: park or close a pair the client left, report its
    row, and close it once it holds no work. ``SessionControllers`` owns the
    records and their close. Loop thread only."""

    def __init__(
        self,
        connections: Callable[[], ConnectionRegistry | None],
        controllers: SessionControllers,
    ) -> None:
        self._connections = connections
        self._controllers = controllers

    def pairs(self) -> tuple[ServeControl, ...]:
        return self._controllers.parked_controls()

    def get(self, session_id: str) -> SessionController | None:
        return self._controllers.parked_record(session_id)

    def rows(self, connection: object) -> list[dict[str, object]]:
        """``status.parked_sessions``."""
        return [record.control.parked_row() for record in self._controllers.parked_records(connection)]

    def leave(self, outgoing: SessionController, connection: object) -> None:
        """The client left ``outgoing``: park it while it keeps resident, else close it."""
        if keeps_resident(outgoing.control):
            self._controllers.park(outgoing, connection)
            self.changed(outgoing.control)
        else:
            self._controllers.retire(outgoing)

    def changed(self, control: ServeControl) -> None:
        """Report this parked pair's state and close it once idle; a no-op for a
        pair that is not parked."""
        if control in self._controllers.parked_controls():
            asyncio.get_running_loop().call_soon(self._check, control)

    def changed_from_any_thread(self, control: ServeControl) -> None:
        """``changed`` for a sink that may run off the loop thread."""
        connections = self._connections()
        if connections is None:
            return
        try:
            connections.loop.call_soon_threadsafe(self.changed, control)
        except RuntimeError:
            if not connections.loop.is_closed():
                raise

    def _check(self, control: ServeControl) -> None:
        # a resume may have attached the pair since this check was scheduled
        if control not in self._controllers.parked_controls():
            return
        self._publish(control, control.parked_row())
        if not keeps_resident(control) and self._controllers.parked_can_retire(control):
            self.close(control)

    def _publish(
        self, control: ServeControl, row: dict[str, object], *, after: asyncio.Task[None] | None = None
    ) -> None:
        """Send ``parked_session_changed`` when the row differs from the last one
        sent. The parked control's own frames stay dropped."""
        record = self._controllers.record_for(control)
        assert control.runtime.opened is not None
        session_id = control.runtime.session_id
        data = {
            **row,
            "last_turn_outcome": last_turn_outcome(control.runtime.opened.store),
        }
        connections = self._connections()
        if record.parked_last_sent == data or connections is None:
            return
        record.parked_last_sent = data
        if (parked_by := record.parked_by) is None:
            return

        def publish() -> None:
            connections.publish_connection(
                parked_by, EventDescriptor.PARKED_SESSION_CHANGED, session_id, data=data
            )

        if after is None:
            publish()
        else:
            after.add_done_callback(lambda _: publish())

    def close(
        self, control: ServeControl, settlement_timeout: float | None = None
    ) -> asyncio.Task[None] | None:
        """Close a parked pair now; its turn ends ``disconnect``."""
        if control not in self._controllers.parked_controls():
            return None
        session_id = control.runtime.session_id
        task = self._controllers.retire(self._controllers.record_for(control), settlement_timeout)
        # The close releases the resident slot even when cleanup fails.
        self._publish(
            control,
            {"session_id": session_id, "state": "closed", "pending_approvals": 0},
            after=task,
        )
        return task

    async def make_room_for(
        self,
        client: Any,
        target: SessionController | None = None,
        *,
        target_id: str | None = None,
    ) -> None:
        """Before a swap that parks ``client``'s current session would exceed
        the parked limit, verify outgoing park preconditions and auto-close
        its least recently used idle parked session."""
        if "session_park" not in client.features:
            return
        controllers = self._controllers
        multi = controllers.controller_mode == "multi"
        current = controllers.session_of(client) if multi else controllers.attached()
        if current is None or current is target or current.runtime.opened is None:
            return
        resolved_target_id = (
            target_id
            if target_id is not None
            else (
                target.runtime.session_id
                if target is not None and target.runtime.opened is not None
                else None
            )
        )
        if current.runtime.session_id == resolved_target_id:
            return
        if multi:
            controllers.require_lifecycle_idle(current)
            if current.control.unhealthy():
                return
        if not keeps_resident(current.control):
            return
        await self.make_room(client, target=target)

    async def make_room(
        self, connection: object, *, target: SessionController | None = None
    ) -> None:
        """Before ``connection`` would exceed its parked limit, auto-close its
        least recently used idle parked session (never one with running work)."""
        while True:
            idle = self._controllers.next_evictable_parked(
                connection,
                target=target,
                is_idle=lambda record: not record.control.holds_work() and not keeps_lanes(record.control),
            )
            if idle is None:
                return
            task = self.close(idle.control)
            if task is None:
                return
            with contextlib.suppress(Exception):  # _report_close logs it; finally already freed the slot
                await asyncio.shield(task)

    async def claim(
        self, keep: bool, *, reconnect: bool, require_host_binding: bool
    ) -> None:
        """Reclaim each parked pair for a returning controller; close the ones it
        cannot see (no ``session_park``) or cannot claim, except a role root with live lanes."""
        pairs = tuple(record.control for record in self._controllers.parked_records(None))
        claimed = (
            await asyncio.gather(
                *(
                    control.controller_claimed(
                        reconnect=reconnect, require_host_binding=require_host_binding
                    )
                    for control in pairs
                )
            )
            if keep
            else [False] * len(pairs)
        )
        for control, kept in zip(pairs, claimed, strict=True):
            if not kept and not keeps_lanes(control):
                self.close(control)
