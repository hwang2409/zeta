"""Private base and causal public policy projection for the tool registry."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, cast

from ..config.tool_policy import ResolvedToolCapability, ToolPolicy, filter_tool_schema
from ..core.delivery_tool_policy import DeliveryPolicyBinding
from ..protocol.types import ToolCall, ToolSchema

if TYPE_CHECKING:
    from .registry import ToolDefinition, ToolRegistry


_turn_policy: ContextVar[tuple[_RegistryPolicyMixin, DeliveryPolicyBinding | None] | None] = ContextVar(
    "turn_delivery_tool_policy", default=None,
)



class _RegistryPolicyMixin:
    _tools: dict[str, ToolDefinition]
    _delivery_policy: DeliveryPolicyBinding | None
    _profile_tool_allow: frozenset[str] | None
    _mcp_hidden: set[str]
    tool_policy: ToolPolicy

    @property
    def delivery_policy(self) -> DeliveryPolicyBinding | None:
        scoped = _turn_policy.get()
        return scoped[1] if scoped is not None and scoped[0] is self else self._delivery_policy

    @contextmanager
    def delivery_turn(self, binding: DeliveryPolicyBinding | None) -> Iterator[None]:
        token = _turn_policy.set((self, binding))
        try:
            yield
        finally:
            _turn_policy.reset(token)

    def _delivery_execution(self: ToolRegistry, call: ToolCall, definition: ToolDefinition, capability: ResolvedToolCapability):
        binding = self.delivery_policy
        if binding is None:
            return "allow", None
        revision = binding.current

        def check() -> bool:
            if self.delivery_policy is not binding or (
                capability.requires_approval and binding.current is not revision
            ) or not self.tool_is_allowed(call.name):
                return False
            current = self._current_execution(call)
            return not isinstance(current, dict) and current[0] is definition

        return revision.overlay.approval_mode if capability.requires_approval else "allow", check

    def _allows_call(self, capability: ResolvedToolCapability) -> bool:
        binding = self.delivery_policy
        return self.tool_policy.allows_call(capability) and (
            binding is None or binding.current.overlay.contains(capability.tool, capability.action)
        )

    def _filter_delivery_schema(self, schema: ToolSchema) -> ToolSchema | None:
        binding = self.delivery_policy
        return schema if binding is None else filter_tool_schema(schema, binding.current.overlay.contains)

    def tool_is_allowed_by_policy(self, name: str) -> bool:
        definition = self._tools.get(name)
        actions = (
            tuple(definition.actions) if definition and definition.actions else None
        )
        if not self.tool_policy.allows_tool(name, actions):
            return False
        binding = self.delivery_policy
        return binding is None or any(
            self.tool_policy.allows_tool(name, None if action is None else (action,))
            and binding.current.overlay.contains(name, action)
            for action in ((None,) if actions is None else actions)
        )

    def tool_is_allowed(self, name: str) -> bool:
        if (
            self._profile_tool_allow is not None
            and name not in self._profile_tool_allow
        ):
            return False
        return self.tool_is_allowed_by_policy(name)

    @property
    def schemas(self) -> list[ToolSchema]:
        schemas: list[ToolSchema] = []
        for name, definition in self._tools.items():
            if name in self._mcp_hidden or definition.code_only or not self.tool_is_allowed(name):
                continue
            schema = definition.schema()
            if definition.actions is not None:
                filtered = self.tool_policy.filter_schema(schema)
                if filtered is None:
                    continue
                schema = filtered
            if (filtered := self._filter_delivery_schema(schema)) is not None:
                schemas.append(filtered)
        if self.is_code_mode_call():
            from ..runtime.loop.nested_tools import describe_code

            schemas = describe_code(cast("ToolRegistry", self), schemas)
        return schemas

    @property
    def tool_schemas(self) -> list[ToolSchema]:
        return self.schemas

    def allowed_schemas(
        self, schemas: Sequence[ToolSchema]
    ) -> list[ToolSchema]:
        """Filter an external schema snapshot through this registry's policy."""
        allowed: list[ToolSchema] = []
        for schema in schemas:
            name = schema.get("name")
            if not isinstance(name, str) or not self.tool_is_allowed(name):
                continue
            definition = self._tools.get(name)
            if definition is not None and definition.actions is not None:
                filtered = self.tool_policy.filter_schema(schema)
            else:
                filtered = copy.deepcopy(schema)
            if filtered is not None and (filtered := self._filter_delivery_schema(filtered)) is not None:
                allowed.append(filtered)
        return allowed
