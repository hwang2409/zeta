"""Serve resource families, each with a local feature flag and method list."""

from . import (
    account_list,
    agent_catalog,
    child_control,
    home_settings,
    library,
    library_writes,
    mcp_management,
    openai_accounts,
    project_init,
    project_writes,
    session_read,
)

FAMILIES = (
    home_settings,
    agent_catalog,
    child_control,
    mcp_management,
    account_list,
    openai_accounts,
    library,
    library_writes,
    session_read,
    project_writes,
    project_init,
)
