"""Durable roles over serve: open a role, list roles and lanes, change a lane, release a hosted role root."""

from __future__ import annotations

import asyncio
import os
import re

from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "durable_roles_v1"
_HEX = re.compile(r"[0-9a-f]{32}")
# The requester's wait for a released close; the close itself is never cancelled.
RELEASE_WAIT = 30.0


def _role_id(params, name: str = "role_id") -> str:
    from ..protocol import invalid_resource_params

    value = params.get(name)
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise invalid_resource_params()
    return value


def role_protocol_error(exc: Exception):
    """The typed serve error for a role refusal from `open_root`."""
    from ...durable_roles import RoleConflict
    from ...durable_roles.host import RoleHeld, RoleRootSuperseded
    from ..protocol import ErrorDescriptor, ProtocolError

    if isinstance(exc, RoleHeld):
        data: dict[str, object] = {"role_id": exc.role_id, "holder": exc.holder}
        if exc.retry_after_ms is not None:
            data["retry_after_ms"] = exc.retry_after_ms
        return ProtocolError(ErrorDescriptor.ROLE_BUSY, str(exc), data)
    if isinstance(exc, RoleRootSuperseded):
        return ProtocolError(ErrorDescriptor.ROLE_ROOT_SUPERSEDED, str(exc), {
            "role_id": exc.role_id, "current_root": exc.current_root,
        })
    if isinstance(exc, RoleConflict):
        return ProtocolError(ErrorDescriptor.ROLE_CONFLICT, str(exc))
    return ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc))


def _launch_project(client) -> str | None:
    server = client.server
    scope = server.read_scope()
    registry = server.manager.project_registry
    return scope.resolve(registry.list_projects_read_only()) if registry is not None else scope.project_id


async def role_open(client, request_id, params, controller):
    """Open a role's current root (or, with `new`, a fresh root that takes it over) on this connection."""
    from ...durable_roles import RoleError
    from ...durable_roles.host import role_target
    from ..protocol import ErrorDescriptor, ProtocolError, invalid_resource_params
    from . import lifecycle

    role = params.get("role_id")
    if type(role) is not str:
        raise invalid_resource_params()
    new = params.get("new", False)
    if type(new) is not bool or not params.keys() <= {"role_id", "new", "switch_id"}:
        raise invalid_resource_params()
    switch_id = _role_id(params, "switch_id") if "switch_id" in params else None
    if switch_id is not None and not new:
        raise invalid_resource_params()
    manager = client.server.manager

    def resolve():
        project_id = _launch_project(client)
        if project_id is None:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "serve has no launch project")
        runtime = controller.runtime
        return role_target(
            manager, project_id, role, new=new, cwd=str(runtime.cwd), switch_id=switch_id,
            launch=(runtime._server_provider, runtime._server_model),
        )

    try:
        target = await client.connections.run_blocking(resolve)
    except RoleError as exc:
        raise role_protocol_error(exc) from None
    result = await lifecycle.resume_role(client, target, controller)
    # In multi mode `controller` is the sessionless record; the role root has its own.
    record = client.server.controllers.resident(target.root_id)
    opened = None if record is None else record.runtime.opened
    took_over = getattr(opened, "took_over", None)
    role_record = getattr(opened, "record", None)
    return {
        **result, "role_id": target.role_id, "name": None if role_record is None else role_record.name,
        "took_over": None if took_over is None else {"surface": took_over.surface, "pid": took_over.pid},
    }


def _hosted_roots(server) -> frozenset[str]:
    # snapshot on the loop: the read runs on a worker thread
    return server.controllers.resident_session_ids()


async def state_roles(client, request_id, params, controller):
    """The launch project's roles: current root, generation, a bounded brief and who hosts it."""
    from ...durable_roles import RoleError, brief, read_roles
    from ...durable_roles.host import host_permit, role_holder

    del request_id, controller
    require_params(params)
    server = client.server
    hosted = _hosted_roots(server)

    def read() -> dict[str, object]:
        project_id = _launch_project(client)
        registry = server.manager.project_registry
        if project_id is None or registry is None:
            return {"roles": []}
        rows = []
        for record in sorted(read_roles(registry, project_id).values(), key=lambda item: item.role_id):
            try:
                text = brief(registry, project_id, record.role_id, host_permit).text
            except (RoleError, OSError):
                text = None
            root = record.current_root
            rows.append({
                "role_id": record.role_id, "name": record.name, "current_root": root, "generation": record.generation,
                "brief": text,
                "hosted_by": "this serve" if root in hosted else role_holder(server.manager.sessions_dir, root),
            })
        return {"roles": rows}

    try:
        return await client.connections.run_blocking(read)
    except RoleError as exc:
        raise role_protocol_error(exc) from None


async def role_release(client, request_id, params, controller):
    """Retire this serve's host of a role root so a foreground opener can take the role over.

    Unix only. The close always runs to completion (approval publishers and
    settlement included); the reply waits at most `RELEASE_WAIT` without
    cancelling it, then says `role_busy` with `retry_after_ms`.
    """
    from ...runtime.role_resume import RoleOpenedSession
    from ..protocol import ErrorDescriptor, ProtocolError, invalid_resource_params

    del request_id, controller
    role_id = _role_id(params)
    root_id = _role_id(params, "root_id")
    if params.keys() != {"role_id", "root_id"}:
        raise invalid_resource_params()
    if client._peer.transport != "unix":
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "role_release needs the Unix socket")
    controllers = client.server.controllers
    record = controllers.resident(root_id)
    opened = record.runtime.opened if record is not None else None
    if record is None or not isinstance(opened, RoleOpenedSession) or opened.record.role_id != role_id:
        # Not hosted here, or a close is in flight: answer once no close of this root still holds its lease.
        await controllers.wait_closed(root_id)
        return {"released": True}
    busy = {"role_id": role_id, "holder": "serve client"}
    if record.control._controller_attached or controllers._resident_owner(record) is not None:
        raise ProtocolError(ErrorDescriptor.ROLE_BUSY, "role is attached to a serve client", busy)
    try:
        controllers.require_lifecycle_idle(record)
    except ProtocolError:
        raise ProtocolError(ErrorDescriptor.ROLE_BUSY, "role is attached to a serve client", busy) from None
    # Settlement keeps the ordinary close's bounded cancel; publishers stay unbounded. A released
    # legacy default is no longer the default, so the next legacy client gets a fresh record.
    close = controllers.retire_for_reopen(record)
    client.server.role_hosting.released(root_id, close)
    # Never wait_for: a timed-out or disconnected requester must not cancel the close.
    done, _ = await asyncio.wait({close}, timeout=RELEASE_WAIT)
    if not done:
        raise ProtocolError(ErrorDescriptor.ROLE_BUSY, "role close is still running", {
            "role_id": role_id, "holder": f"serve pid {os.getpid()}", "retry_after_ms": int(RELEASE_WAIT * 1000),
        })
    return {"released": True}


_LANE_ARGS = {"name": str, "worktree": str, "tickets": list, "ticket": str, "profile": str, "model": str}


def _lane_params(params) -> dict[str, object]:
    from ...durable_roles.lane_control import LANE_ACTIONS
    from ..protocol import invalid_resource_params

    action = params.get("action")
    if action not in LANE_ACTIONS or not params.keys() <= {"action", "lane_id", "role_id", *_LANE_ARGS}:
        raise invalid_resource_params()
    for name, kind in _LANE_ARGS.items():
        if name in params and type(params[name]) is not kind:
            raise invalid_resource_params()
    if "tickets" in params and any(type(ticket) is not str for ticket in params["tickets"]):
        raise invalid_resource_params()
    return {name: params[name] for name in _LANE_ARGS if name in params}


def _poke_supervisor(server, role_id: str) -> None:
    for record in server.controllers.records():
        loop = record.runtime.loop
        opened = getattr(loop, "_role_opened", None)
        if opened is not None and opened.record.role_id == role_id and loop._lane_supervisor is not None:
            loop._lane_supervisor.poke()


async def state_lanes(client, request_id, params, controller):
    """The launch project's managed lanes: queue, status, blocker and lead, from the role document."""
    from ...durable_roles import RoleError
    from ...durable_roles.lane_control import lane_rows

    del request_id, controller
    require_params(params)
    server = client.server

    def read() -> dict[str, object]:
        project_id = _launch_project(client)
        registry = server.manager.project_registry
        if project_id is None or registry is None:
            return {"lanes": []}
        return {"lanes": lane_rows(registry, project_id)}

    try:
        return await client.connections.run_blocking(read)
    except RoleError as exc:
        raise role_protocol_error(exc) from None


async def lane_mutate(client, request_id, params, controller):
    """Apply one lane action through the same adapter as the `lane` tool and TUI `/lane`."""
    from ...durable_roles import LaneConflict, RoleError
    from ...durable_roles.lane_control import LaneCommandError, run_lane_command
    from ..protocol import ErrorDescriptor, ProtocolError

    del request_id, controller
    args = _lane_params(params)
    lane_id = _role_id(params, "lane_id") if "lane_id" in params else None
    role_id = _role_id(params) if "role_id" in params else None
    server = client.server

    def mutate() -> dict[str, object]:
        project_id = _launch_project(client)
        registry = server.manager.project_registry
        if project_id is None or registry is None:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "serve has no launch project")
        return run_lane_command(
            registry, server.manager.sessions_dir, project_id, action=params["action"], lane_id=lane_id,
            role_id=role_id, args=args,
        )

    try:
        row = await client.connections.run_blocking(mutate)
    except LaneConflict as exc:
        raise ProtocolError(ErrorDescriptor.ROLE_CONFLICT, str(exc), {
            "revision": exc.revision, "queue": None if exc.queue is None else list(exc.queue),
        }) from None
    except LaneCommandError as exc:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc)) from None
    except RoleError as exc:
        raise role_protocol_error(exc) from None
    _poke_supervisor(server, str(row["role_id"]))
    return {"lane": row}


METHODS = (
    ResourceMethod("role_open", Access.CONTROLLER_WRITE, role_open, since="1.2"),
    ResourceMethod("state_roles", Access.READ, state_roles, since="1.2"),
    ResourceMethod("role_release", Access.CONTROLLER_WRITE, role_release, since="1.2"),
    ResourceMethod("state_lanes", Access.READ, state_lanes, since="1.2"),
    ResourceMethod("lane_mutate", Access.CONTROLLER_WRITE, lane_mutate, since="1.2"),
)
