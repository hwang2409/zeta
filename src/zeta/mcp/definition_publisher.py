"""MCP definition publication shared by server actors.

A server actor mounts one MCP catalog and then keeps a set of live tool
registries in sync with it: the primary registry plus every session clone that
adopted the actor's definitions. This unit owns that publication contract --
registering tools, remembering the active MCP-name set each live registry holds,
and re-publishing new-generation definitions after a reconnect so scoped
activations survive instead of collapsing into the primary registry.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from ..core.abort import AbortSignal
from ..protocol.types import StructuredToolResult
from ..runtime.execution import NESTED_TOOL_PARENT, ToolExecutionContext
from ..telemetry.effects import (
    ExternalToolCancelled,
    ExternalToolEffectSpec,
    ExternalToolFailed,
    ExternalToolRefused,
    ExternalToolSuccess,
)
from ..telemetry.final_body import begin_current_effect, current_effect_link
from ..tools.registry import ToolRegistry
from ..tools.wire_schema import wire_parameters
from .client import MCPTool, make_error_result, notice
from .config import MCPServerConfig, tool_prefix
from .forms import FormOperation

logger = logging.getLogger(__name__)


class MCPDefinitionPublisher:
    def set_primary_registry_only(self, enabled: bool) -> None:
        """Keep this actor callable only through its primary registry."""
        self._primary_registry_only = enabled
        if enabled:
            for registry in tuple(self._owned_registries):
                if registry is not self._registry:
                    registry.unregister_mcp_owner(self)
        else:
            self._republish_definitions()

    def register_registry(self, registry: ToolRegistry) -> None:
        self._owned_registries.add(registry)
        # Seed the remembered set from whatever this registry already holds for
        # us (a session clone copies live definitions before it is registered).
        self._active_names.setdefault(registry, set()).update(
            registry.mcp_owned_names(self)
        )

    def unregister_registry(self, registry: ToolRegistry) -> None:
        """Detach a registry so a reconnect never republishes into it again.

        Closing a registry is a lifecycle boundary: the actor drops it from the
        live set and forgets its remembered active names so a later reconnect
        cannot resurrect stale, actor-owned definitions in the closed session.
        """
        self._owned_registries.discard(registry)
        self._active_names.pop(registry, None)

    def register_tool_for(self, registry: ToolRegistry, tool: MCPTool) -> bool:
        self.register_registry(registry)
        return self._register_tool(tool, self._generation, registry=registry)

    def _register_tool(
        self, tool: MCPTool, generation: int, *, registry: ToolRegistry | None = None
    ) -> bool:
        target = registry or self._registry
        if (
            target is None
            or self._client is None
            or not self.config.allows_tool(tool.name)
            or (self._primary_registry_only and target is not self._registry)
        ):
            return False
        if getattr(target, "_closed", False):
            return False
        name = f"{tool_prefix(self.name)}{tool.name}"
        if name in target.registered_names:
            return False

        async def handler(
            arguments: dict[str, object], abort_signal: AbortSignal,
            *, execution_context: ToolExecutionContext | None = None,
        ) -> StructuredToolResult:
            linked = current_effect_link() is not None
            if self._primary_registry_only and target is not self._registry:
                if linked:
                    begin_current_effect(ExternalToolEffectSpec(
                        "external_tool", "mcp_call", self.name, tool.name, generation, "refused",
                    )).finish(ExternalToolRefused("refused", "unavailable"))
                return make_error_result(f"MCP server '{self.name}' is not available")
            effect = begin_current_effect(ExternalToolEffectSpec(
                "external_tool", "mcp_call", self.name, tool.name, generation, "submitted",
            )) if linked else None
            operation = None
            if (execution_context is not None and execution_context.mcp_forms is not None
                    and execution_context.form_binding_live is not None):
                parent = NESTED_TOOL_PARENT.get()
                wall = parent.wall_left() if parent is not None and parent.wall_left is not None else None
                operation = FormOperation(
                    execution_context.mcp_forms, self.name, name, execution_context.tool_call.id,
                    execution_context.form_binding_live, abort_signal,
                    code_parent_id=parent.call_id if parent is not None else None,
                    code_deadline=asyncio.get_running_loop().time() + max(0, wall) if wall is not None else None,
                )
            try:
                result = await self.call_tool(
                    tool.name, arguments, abort_signal, generation=generation, form_operation=operation
                )
            except asyncio.CancelledError:
                if effect is not None:
                    effect.finish(ExternalToolCancelled("cancelled"))
                raise
            except Exception:
                if effect is not None:
                    effect.finish(ExternalToolFailed("failed", "exception"))
                raise
            if effect is not None:
                effect.finish(
                    ExternalToolFailed("failed", "error_result") if result.get("isError") is True
                    else ExternalToolSuccess("success")
                )
            return result

        try:
            registered = target.register_mcp(
                name,
                handler,
                owner=self,
                generation=generation,
                description=tool.description,
                parameters=tool.input_schema,
                approval_subject=self.config.approval_subjects.get(tool.name),
                validate_arguments=False,
                annotations=tool.annotations,
            )
        except (TypeError, ValueError) as exc:
            logger.warning("skipping MCP tool %s: invalid input schema: %s", name, exc)
            return False
        if registered:
            self._active_names.setdefault(target, set()).add(name)
        return registered

    def _unregister_tools(self, *, keep_primary: bool = False) -> None:
        # Remove the live definitions but keep the remembered active-name set so
        # the next generation can be republished into the same registries.
        for registry in tuple(self._owned_registries):
            if keep_primary and registry is self._registry:
                hide = getattr(registry, "hide_mcp_owner", None)
                if hide is not None:
                    hide(self)
                continue
            registry.unregister_mcp_owner(self)

    def _republish_definitions(self) -> None:
        """Re-register new-generation definitions into every still-live registry.

        The primary registry mirrors an eager catalog in full. Every other
        registry -- and the primary when the catalog is deferred -- regains
        exactly the names it held before the reconnect (its remembered active
        set), intersected with the new generation and minus its own exclusions.
        This keeps each child session's scoped activation alive across reconnects
        instead of dropping it into the primary registry alone.
        """
        from .server_actor import MCP_EAGER_TOOL_LIMIT

        prefix = tool_prefix(self.name)
        eager = len(self._tools) <= MCP_EAGER_TOOL_LIMIT
        for registry in tuple(self._owned_registries):
            if getattr(registry, "_closed", False):
                continue
            if self.name in registry._mcp_excluded_servers:
                continue
            active = self._active_names.get(registry, set())
            primary = registry is self._registry
            for tool in self._tools:
                full = f"{prefix}{tool.name}"
                if full in registry._mcp_excluded_names:
                    continue
                if (
                    full in active
                    or (primary and eager)
                    or (
                        primary
                        and registry.tool_allow is not None
                        and registry.tool_is_allowed(full)
                    )
                ):
                    self._register_tool(tool, self._generation, registry=registry)

    def _filter_tools(
        self,
        tools: list[MCPTool],
        notice_sink: Callable[[str], None] | None,
        *,
        config: MCPServerConfig | None = None,
    ) -> list[MCPTool]:
        server_config = config or self.config
        names = {tool.name for tool in tools}
        unknown = server_config.unknown_tool_patterns(names)
        if unknown:
            detail = "; ".join(
                f"unknown {field}: {', '.join(patterns)}"
                for field, patterns in unknown
            )
            warning = f"mcp · {self.name} {detail}"
            logger.warning(warning)
            notice(notice_sink, warning)
        allowed: list[MCPTool] = []
        for tool in tools:
            if not server_config.allows_tool(tool.name):
                continue
            try:
                wire_parameters(tool.input_schema)
            except ValueError as exc:
                # One unsendable schema would fail every provider request, so drop only this tool.
                warning = f"mcp · {self.name} dropped tool {tool.name}: {exc}"
                logger.warning(warning)
                notice(notice_sink, warning)
                continue
            allowed.append(tool)
        return allowed
