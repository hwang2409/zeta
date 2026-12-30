"""Private base and causal public policy projection for the tool registry."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, cast

from ..config.tool_policy import ResolvedToolCapability, ToolPolicy, filter_tool_schema
from ..core.delivery_tool_policy import DeliveryPolicyBinding
from ..protocol.types import ToolSchema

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

    def _project_schema(
        self, name: str, definition: ToolDefinition
    ) -> ToolSchema | None:
        if name in self._mcp_hidden or not self.tool_is_allowed(name):
            return None
        schema = definition.schema()
        if definition.actions is not None:
            filtered = self.tool_policy.filter_schema(schema)
            if filtered is None:
                return None
            schema = filtered
        return self._filter_delivery_schema(schema)

    def catalog_schemas(
        self, *, include_code_only: bool = False
    ) -> list[tuple[ToolDefinition, ToolSchema]]:
        """Project policy-allowed definitions and schemas for top-level or catalog use."""
        projected: list[tuple[ToolDefinition, ToolSchema]] = []
        for name, definition in self._tools.items():
            if definition.code_only:
                continue
            if (filtered := self._project_schema(name, definition)) is not None:
                projected.append((definition, filtered))
        if self.is_code_mode_call():
            from ..runtime.loop.nested_tools import describe_code

            described = describe_code(
                cast("ToolRegistry", self), [schema for _defn, schema in projected]
            )
            projected = [
                (definition, schema)
                for (definition, _old), schema in zip(projected, described, strict=True)
            ]
        if include_code_only and any(
            self.is_code_mode_call(schema["name"]) for _defn, schema in projected
        ):
            for name, definition in self._tools.items():
                if not definition.code_only:
                    continue
                if (filtered := self._project_schema(name, definition)) is not None:
                    projected.append((definition, filtered))
        return projected

    @property
    def schemas(self) -> list[ToolSchema]:
        return [
            schema for _defn, schema in self.catalog_schemas(include_code_only=False)
        ]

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
