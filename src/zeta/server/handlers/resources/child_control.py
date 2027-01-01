"""Controller commands for the currently attached agent tree."""

from __future__ import annotations

import os
from typing import Any

from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "child_run_control_v1"
IDEMPOTENT_FEATURE = "idempotent_child_run_spawn_v1"
WORKTREE_REPOSITORY_FEATURE = "child_run_spawn_worktree_repository_v1"


def _string(params: dict[str, Any], key: str, max_bytes: int) -> str:
    from ...protocol import invalid_resource_params

    value = params[key]
    if type(value) is not str or not value.strip() or "\0" in value:
        raise invalid_resource_params()
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise invalid_resource_params() from None
    if size > max_bytes:
        raise invalid_resource_params()
    return value


def _owner_error(exc, client=None):
    from ...model_selection import unavailable_error
    from ...protocol import (
        ErrorDescriptor,
        closed_error,
        invalid_resource_params,
        resource_error,
    )

    if exc.code == "invalid_params":
        return invalid_resource_params(detail=exc.detail)
    if exc.code == "session_tree_budget_external_harness":
        return closed_error(ErrorDescriptor.SESSION_TREE_BUDGET_EXTERNAL_HARNESS)
    if exc.refusal is not None:
        return unavailable_error(
            exc.refusal, typed=client is not None and "model_availability_v1" in client.features,
            legacy=resource_error(ErrorDescriptor.STATE_UNAVAILABLE),
        )
    # an owner code without its own wire error reads as unavailable state, never a server fault
    return resource_error({
        "child_run_not_found": ErrorDescriptor.CHILD_RUN_NOT_FOUND,
        "child_run_spawn_operation_conflict": ErrorDescriptor.CHILD_RUN_SPAWN_OPERATION_CONFLICT,
        "child_run_spawn_operation_capacity": ErrorDescriptor.CHILD_RUN_SPAWN_OPERATION_CAPACITY,
        "operation_busy": ErrorDescriptor.OPERATION_BUSY,
    }.get(exc.code, ErrorDescriptor.STATE_UNAVAILABLE))


def _active(runtime, params):
    from ...protocol import ErrorDescriptor, resource_error

    session_id = _string(params, "session_id", 256)
    if runtime.opened is None:
        raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
    if runtime.session_id != session_id:
        raise resource_error(ErrorDescriptor.SESSION_MISMATCH)
    if runtime.loop is None:
        raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
    return runtime.loop


async def child_run_spawn(client, request_id, params, controller):
    from ....agent.child_run_owner import ChildControlError
    from ....agent.runner import spawn_child
    from ....core.child_spawn_operation import (
        ChildSpawnOperationIdentity,
        canonical_wire_worktree,
    )
    from ...protocol import ErrorDescriptor, invalid_resource_params, resource_error

    idempotent_negotiated = IDEMPOTENT_FEATURE in client.features
    optional = (
        ("cwd", "worktree", "background", "model", "operation_id")
        if idempotent_negotiated
        else ("cwd", "background", "model")
    )
    require_params(params, "session_id", "agent_type", "task", optional=optional)
    loop = _active(controller.runtime, params)
    agent_type = _string(params, "agent_type", 256)
    task = _string(params, "task", 64 * 1024)
    if "cwd" in params and "worktree" in params:
        raise invalid_resource_params()
    cwd = _string(params, "cwd", 4096) if "cwd" in params else None
    if cwd is not None and not os.path.isabs(cwd):
        raise invalid_resource_params()
    model = _string(params, "model", 256) if "model" in params else None
    if params.get("background", True) is not True:
        raise invalid_resource_params()
    worktree: dict[str, str] | None = None
    if "worktree" in params:
        try:
            worktree = canonical_wire_worktree(params["worktree"])
        except ValueError:
            raise invalid_resource_params() from None
        if "repository" in worktree and WORKTREE_REPOSITORY_FEATURE not in client.features:
            raise invalid_resource_params()
    operation_id: str | None = None
    if "operation_id" in params:
        raw_op_id = params["operation_id"]
        try:
            ChildSpawnOperationIdentity.from_wire(raw_op_id, params)
        except ValueError:
            raise invalid_resource_params() from None
        operation_id = raw_op_id

    control = controller.control
    control._reject_if_unhealthy()
    if control.client_turn_detached():
        raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
    if control.state_change_busy():
        raise resource_error(ErrorDescriptor.OPERATION_BUSY)
    if not idempotent_negotiated:
        try:
            run_id = await spawn_child(
                loop, agent_type=agent_type, task=task, cwd=cwd, model=model
            )
        except ChildControlError as exc:
            raise _owner_error(exc, client) from None
        return {"data": {"accepted": True, "run_id": run_id}}
    try:
        outcome = await spawn_child(
            loop,
            agent_type=agent_type,
            task=task,
            cwd=cwd,
            model=model,
            worktree=worktree,
            operation_id=operation_id,
            wire_params=params,
            return_outcome=True,
        )
    except ChildControlError as exc:
        raise _owner_error(exc, client) from None
    data: dict[str, object] = {"accepted": True, "run_id": outcome.run_id}
    if outcome.duplicate is not None:
        data["duplicate"] = outcome.duplicate
    if outcome.worktree is not None:
        data["worktree"] = dict(outcome.worktree)
    return {"data": data}


async def child_run_cancel(client, request_id, params, controller):
    from ....agent.child_run_owner import ChildControlError, cancel_child_run
    from ...protocol import invalid_resource_params

    require_params(params, "session_id", "run_id", optional=("reason",))
    loop = _active(controller.runtime, params)
    run_id = _string(params, "run_id", 256)
    if params.get("reason", "user_cancelled") != "user_cancelled":
        raise invalid_resource_params()
    try:
        state = await cancel_child_run(loop, run_id, "user_cancelled")
    except ChildControlError as exc:
        raise _owner_error(exc) from None
    return {"data": {"accepted": True, "run_id": run_id, "state": state}}


METHODS = (
    ResourceMethod("child_run_spawn", Access.CONTROLLER_WRITE, child_run_spawn),
    ResourceMethod("child_run_cancel", Access.CONTROLLER_WRITE, child_run_cancel),
)
