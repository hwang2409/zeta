"""Tool-registry operations used by live catalog refresh and MCP tool ownership."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .registry import ToolDefinition


class _LiveConfigRegistryMixin:
    _tools: dict[str, ToolDefinition]
    _mcp_owned: dict[str, tuple[object, int]]
    _session_store: Any
    approval_policy: Any

    def definition_reference(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def is_mcp_tool(self, name: str) -> bool:
        """Return whether ``name`` is a mounted MCP tool."""
        return name in self._mcp_owned

    def is_mcp_owned(self, name: str, owner: object, generation: int) -> bool:
        """Return whether an MCP definition has this exact owner and generation."""
        return self._mcp_owned.get(name) == (owner, generation)

    def mcp_owned_names(self, owner: object) -> set[str]:
        """Return every registered name currently owned by ``owner``."""
        return {
            name
            for name, (current_owner, _generation) in self._mcp_owned.items()
            if current_owner is owner
        }

    def unregister_mcp_owner(self, owner: object) -> None:
        """Remove only definitions currently owned by ``owner``."""
        for name, (current_owner, _generation) in tuple(self._mcp_owned.items()):
            if current_owner is owner:
                self._tools.pop(name, None)
                self._mcp_owned.pop(name, None)
                self._mcp_hidden.discard(name)

    def hide_mcp_owner(self, owner: object) -> None:
        for name, (current_owner, _generation) in self._mcp_owned.items():
            if current_owner is owner:
                self._mcp_hidden.add(name)

    def mcp_form_binding(self, name: str, definition: ToolDefinition) -> Callable[[], bool]:
        store = self._session_store
        branch = store.active_branch_head_id() if store is not None else None

        def form_binding_live() -> bool:
            return (not self._closed and self._session_store is store
                    and (store is None or not store.closed and (branch is None or any(
                        ref.id == branch for ref in reversed(store.branch_refs())
                    )))
                    and self.definition_reference(name) is definition
                    and name not in self._mcp_hidden and self.tool_is_allowed(name))
        return form_binding_live

    def approval_definition_identity(self, name: str) -> tuple[str, str | None]:
        if name not in self._tools:
            return ("missing", None)
        ownership = self._mcp_owned.get(name)
        if ownership is None:
            return ("host", None)
        owner = ownership[0]
        return ("mcp", getattr(getattr(owner, "config", None), "name", None))

    def approval_execution_error(
        self,
        tool_call: Any,
        *,
        prepared: bool,
        owner: asyncio.Task[object] | None = None,
    ) -> tuple[str, str] | None:
        if self._session_store is None:
            return None
        # shortcut: approved identity is resident-only; restart recovery matches by tool name.
        claim = self._session_store.claim_pending_approval_execution(
            tool_call.id,
            self.approval_definition_identity(tool_call.name),
            prepared=prepared,
            owner=owner,
        )
        if claim == "changed":
            return (
                f"tool changed after approval: {tool_call.name}; request a new approval",
                "error",
            )
        if claim == "duplicate":
            return f"tool execution already claimed: {tool_call.id}", "duplicate_tool_execution"
        return None

    def commit_prepared_definition(
        self, base: ToolDefinition | None, replacement: ToolDefinition
    ) -> None:
        if self._tools.get(replacement.name) is not base:
            raise RuntimeError(f"stale prepared tool definition: {replacement.name}")
        self._tools[replacement.name] = replacement
