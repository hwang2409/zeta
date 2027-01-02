"""Immediate close of a session owned (attached or parked) by this connection."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "session_close_v1"


def session_work(control: Any) -> dict[str, object]:
    """Snapshot active work that closing ``control`` now would stop."""
    loop = control.runtime.loop
    turn = bool(
        control.state_change_busy()
        or any(
            task is not None and not task.done()
            for task in (control._turn_task, control._turn_handoff_task)
        )
        or (loop is not None and loop.notification_turn_state != "idle")
    )
    approvals = max(
        len(control.pending_approvals_now(reconnect=True)),
        int(control.has_pending_approvals()),
    )
    children = (
        0 if loop is None else len(loop._background_owner.active_instance_ids)
    )
    tasks = 0 if loop is None else loop.tool_registry.background_tasks.running_count
    return {
        "turn": turn,
        "approvals": approvals,
        "children": children,
        "tasks": tasks,
    }


async def close_owned_session(
    client: Any, session_id: str, *, stop_work: bool
) -> dict[str, object]:
    """Close an attached or parked session owned by ``client`` immediately, no grace."""
    from ..attention_forms import detach_attention_forms
    from ..parking import keeps_lanes
    from ..protocol import ErrorDescriptor, ProtocolError

    controllers = client.server.controllers
    owned = controllers.owned_session(client, session_id)
    if owned is None:
        raise ProtocolError(
            ErrorDescriptor.SESSION_NOT_OWNED,
            ErrorDescriptor.SESSION_NOT_OWNED.meaning,
            {"session_id": session_id},
        )
    record, is_attached = owned
    if not record.owns_runtime:
        raise ProtocolError(
            ErrorDescriptor.SESSION_NOT_OWNED,
            ErrorDescriptor.SESSION_NOT_OWNED.meaning,
            {"session_id": session_id},
        )
    controllers.require_lifecycle_idle(record)
    work = session_work(record.control)
    has_work = record.control.holds_work() or keeps_lanes(record.control)
    if has_work and not stop_work:
        raise ProtocolError(
            ErrorDescriptor.SESSION_BUSY,
            ErrorDescriptor.SESSION_BUSY.meaning,
            {"work": work},
        )
    stopped = {"children": work["children"], "tasks": work["tasks"]}
    if stop_work and (work["turn"] or work["approvals"]):
        with record.control.hold_wake_start():
            await record.control.abort("session")
    # Reuse the normal parked or swap close path; await settlement so an immediate
    # delete_session sees the lease released and the record no longer resident.
    close_task = client.server.parking.close(record.control)
    if close_task is None:
        close_task = controllers.retire_owned(record)
    if is_attached:
        detach_attention_forms(client)
    with contextlib.suppress(Exception):  # _report_close logs it; finally already freed the slot
        await asyncio.shield(close_task)
    return {"session_id": session_id, "stopped": stopped}


async def session_close(
    client: Any, request_id: Any, params: dict[str, Any], controller: Any
) -> dict[str, object]:
    from ..protocol import invalid_resource_params

    del request_id, controller
    require_params(params, "session_id", optional=("stop_work",))
    session_id = params["session_id"]
    if type(session_id) is not str or not session_id:
        raise invalid_resource_params()
    stop_work = params.get("stop_work", False)
    if type(stop_work) is not bool:
        raise invalid_resource_params()
    return await close_owned_session(client, session_id, stop_work=stop_work)


METHODS = (
    ResourceMethod("session_close", Access.CONTROLLER_WRITE, session_close, since="1.2"),
)
