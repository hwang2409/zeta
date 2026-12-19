"""Serve resource families, each with a local feature flag and method list."""

from . import (
    account_list,
    agent_catalog,
    child_control,
    home_settings,
    interaction,
    library,
    library_writes,
    login_callback,
    mcp_auth_complete,
    mcp_management,
    notification_context,
    process_status,
    project_init,
    project_writes,
    session_read,
    telemetry_evidence,
)

FAMILIES = (
    home_settings,
    agent_catalog,
    child_control,
    mcp_management,
    mcp_auth_complete,
    account_list,
    library,
    library_writes,
    session_read,
    project_writes,
    project_init,
    interaction,
    process_status,
    login_callback,
    notification_context,
    telemetry_evidence,
)
