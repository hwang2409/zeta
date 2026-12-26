"""Serve adapter for durable root session-tree budget replacement and clear."""

from __future__ import annotations

import re
from typing import Any

from ....core.session_tree_budget import (
    BudgetConfig,
    BudgetConflict,
    BudgetError,
    BudgetLimits,
    BudgetNotConfiguredError,
    BudgetOperationConflictError,
    BudgetOperationLimitError,
    BudgetWindowPolicy,
    resident_config_allowed,
)
from ....core.session_tree_budget._receipts import validate_operation_id
from ... import resident_budget_wire
from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "session_tree_budget_set_v1"
SET_METHOD = "session_tree_budget_set"
_WINDOW_FEATURE = "session_tree_budget_windows_v1"
_HEX32 = re.compile(r"[0-9a-f]{32}")


def _parse_budget_request(client: Any, raw_budget: object) -> BudgetConfig | None:
    from ...protocol import invalid_resource_params

    if raw_budget is None:
        return None
    require_params(raw_budget, "limits", "window")
    assert isinstance(raw_budget, dict)
    raw_window = raw_budget["window"]
    if raw_window is not None and _WINDOW_FEATURE not in client.features:
        raise invalid_resource_params()
    assignment_limit = None
    if type(raw_window) is dict and "assignment_limit" in raw_window:
        # A resident body, any value, needs the ceiling feature.
        if resident_budget_wire.FEATURE not in client.features:
            raise invalid_resource_params()
        canonical = resident_budget_wire.canonical_set_budget(raw_budget)
        raw_budget, raw_window = canonical, canonical["window"]
        assignment_limit = raw_window["assignment_limit"]
        raw_window = {key: value for key, value in raw_window.items() if key != "assignment_limit"}
    try:
        limits = BudgetLimits.from_mapping(raw_budget["limits"])
        window = None if raw_window is None else BudgetWindowPolicy.from_mapping(raw_window)
    except BudgetError:
        raise invalid_resource_params() from None
    if not resident_config_allowed(limits, window, assignment_limit):
        raise invalid_resource_params()
    return BudgetConfig(limits, window, assignment_limit)


async def _execute_set_budget(
    controller: Any,
    session_id: str,
    operation_id: str,
    request: BudgetConfig | None,
    features: frozenset[str],
) -> dict[str, Any]:
    from ...protocol import ErrorDescriptor, closed_error, resource_error

    runtime = controller.runtime
    opened = runtime.opened
    loop = runtime.loop
    if opened is None or loop is None:
        raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
    if (
        runtime.session_id != session_id
        or opened.store.session_id != session_id
        or getattr(opened.metadata, "parent_session_id", None) is not None
        or getattr(loop, "_budget_startup", None) is None
    ):
        raise resource_error(ErrorDescriptor.SESSION_MISMATCH)
    existing_owner = loop.context_assembler.request_admission.tree_budget
    if existing_owner is not None and existing_owner.root_session_id != session_id:
        raise resource_error(ErrorDescriptor.SESSION_MISMATCH)
    try:
        result = await loop.set_session_tree_budget(operation_id, request)
    except BudgetNotConfiguredError:
        raise closed_error(ErrorDescriptor.SESSION_TREE_BUDGET_NOT_CONFIGURED) from None
    except BudgetOperationConflictError:
        raise closed_error(ErrorDescriptor.SESSION_TREE_BUDGET_SET_OPERATION_CONFLICT) from None
    except BudgetOperationLimitError:
        raise closed_error(ErrorDescriptor.SESSION_TREE_BUDGET_SET_OPERATION_LIMIT) from None
    except BudgetConflict as exc:
        raise closed_error(
            ErrorDescriptor.SESSION_TREE_BUDGET_WINDOW_CONFLICT if exc.window_conflict
            else ErrorDescriptor.SESSION_TREE_BUDGET_CONFLICT
        ) from None
    except BudgetError:
        raise closed_error(ErrorDescriptor.SESSION_TREE_BUDGET_STORAGE_ERROR) from None
    return resident_budget_wire.committed(result.to_wire(), features)


async def session_tree_budget_set(client: Any, request_id: Any, params: Any, controller: Any) -> dict[str, Any]:
    from ...protocol import ErrorDescriptor, invalid_resource_params, resource_error

    require_params(params, "session_id", "operation_id", "budget")
    session_id = params["session_id"]
    if type(session_id) is not str or _HEX32.fullmatch(session_id) is None:
        raise invalid_resource_params()
    operation_id = params["operation_id"]
    try:
        validate_operation_id(operation_id)
    except ValueError:
        raise invalid_resource_params() from None
    request = _parse_budget_request(client, params["budget"])

    control = controller.control
    control._reject_if_unhealthy()
    if control.client_turn_detached():
        raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
    return await _execute_set_budget(controller, session_id, operation_id, request, frozenset(client.features))


METHODS = (ResourceMethod(SET_METHOD, Access.SESSION_MUTATION, session_tree_budget_set, since="1.2"),)
