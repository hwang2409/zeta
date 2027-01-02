"""Serve resource families, each with a local feature flag and method list."""

from types import SimpleNamespace

from ... import attention_forms
from ...resource_protocol import Access, ResourceMethod
from .. import (
    devices,
    folder_complete,
    roles,
    session_close,
    session_takeover,
    upgrade,
    watch,
)
from . import (
    account_list,
    agent_catalog,
    child_control,
    fleet,
    home_instruction,
    home_settings,
    interaction,
    library,
    library_writes,
    login_callback,
    mcp_auth_complete,
    mcp_management,
    notification_context,
    openai_accounts,
    process_status,
    project_init,
    project_writes,
    resident_health,
    resume_candidates,
    session_compact,
    session_read,
    session_tree_budget,
    telemetry_evidence,
)
from .fleet import send as fleet_send


async def _usage_query(client, request_id, params, controller):
    # imported here: the adapter imports serve's protocol table, which collects these families
    from ..usage import usage_query

    return await usage_query(client, request_id, params, controller)


# usage_read_v1: the controller-only usage_query resource; its adapter is handlers/usage.py,
# which cannot be a family module because it imports the protocol table at load time.
usage = SimpleNamespace(
    FEATURE="usage_read_v1", METHODS=(ResourceMethod("usage_query", Access.CONTROLLER_READ, _usage_query),),
)

async def _state_session_groups(client, request_id, params, controller):
    # imported here: handlers/state.py imports serve's protocol table, which collects these families
    from ..state import state_session_groups

    return await state_session_groups(client, request_id, params, controller)


# state_session_groups_v1: the sessions home's per-project summary page; its adapter is handlers/state.py.
session_groups = SimpleNamespace(
    FEATURE="state_session_groups_v1",
    METHODS=(ResourceMethod("state_session_groups", Access.READ, _state_session_groups),),
)

# upgrade_v1 lives in handlers/upgrade.py, beside resources/, to keep this directory in its file limit.
FAMILIES = (
    attention_forms,
    home_settings,
    agent_catalog,
    child_control,
    mcp_management,
    mcp_auth_complete,
    account_list,
    openai_accounts,
    library,
    library_writes,
    home_instruction,
    session_read,
    session_tree_budget,
    project_writes,
    project_init,
    interaction,
    process_status,
    login_callback,
    notification_context,
    telemetry_evidence,
    resident_health,
    session_compact,
    watch,
    resume_candidates,
    fleet,
    fleet_send,
    usage,
    roles,
    account_list.pool,
    account_list.default,
    devices,
    folder_complete,
    upgrade,
    session_close,
    session_groups,
    session_takeover,
)
