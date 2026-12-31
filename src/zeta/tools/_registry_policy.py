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

_catalog_request: ContextVar[tuple[_RegistryPolicyMixin, Sequence[ToolSchema]] | None] = ContextVar(
    "catalog_request_schemas", default=None,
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

    @contextmanager
    def catalog_request(self, schemas: Sequence[ToolSchema]) -> Iterator[None]:
        """Bind discovery to the schemas advertised for this completion."""
        token = _catalog_request.set((self, schemas))
        try:
            yield
        finally:
            _catalog_request.reset(token)

    def catalog_schemas(self) -> Iterator[tuple[ToolDefinition, ToolSchema]]:
        """Yield current requester-visible schemas, including reachable code-only tools."""
        from ..runtime.loop.nested_tools import authority_snapshot

        request = _catalog_request.get()
        schemas = (
            self.allowed_schemas(request[1])
            if request is not None and request[0] is self
            else self.schemas
        )
        for schema in schemas:
            name = schema["name"]
            definition = self._tools.get(name)
            if definition is not None and not definition.code_only and name not in self._mcp_hidden:
                yield definition, schema
        if any(self.is_code_mode_call(schema["name"]) for schema in schemas):
            authority = authority_snapshot(cast("ToolRegistry", self), schemas)
            for name in sorted(authority):
                definition = authority[name]
                if definition.code_only and (schema := self._project_schema(name, definition)) is not None:
                    yield definition, schema

    @property
    def schemas(self) -> list[ToolSchema]:
        schemas = [
            schema for name, definition in self._tools.items()
            if not definition.code_only and (schema := self._project_schema(name, definition)) is not None
        ]
        from .bash import describe_bash

        schemas = describe_bash(cast("ToolRegistry", self), schemas)
        if self.is_code_mode_call():
            from ..runtime.loop.nested_tools import authority_snapshot, describe_code

            registry = cast("ToolRegistry", self)
            schemas = describe_code(registry, schemas, authority_snapshot(registry, schemas))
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
            if not isinstance(name, str) or name in self._mcp_hidden or not self.tool_is_allowed(name):
                continue
            definition = self._tools.get(name)
            if definition is not None and definition.actions is not None:
                filtered = self.tool_policy.filter_schema(schema)
            else:
                filtered = copy.deepcopy(schema)
            if filtered is not None and (filtered := self._filter_delivery_schema(filtered)) is not None:
                allowed.append(filtered)
        from .bash import describe_bash

        return describe_bash(cast("ToolRegistry", self), allowed)
