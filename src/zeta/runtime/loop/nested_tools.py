"""The session loop's per-code-call admission and settlement."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from ...agent.tool_results import validated_tool_result
from ...core.abort import AbortSignal
from ...core.context_parts.code_audit import nested_call_index
from ...core.tool_dispatch import ToolDispatchCoordinator, execute_owned_tool
from ...protocol.types import (
    StreamEvent,
    StreamEventType,
    ToolCall,
    ToolResult,
    ToolSchema,
)
from ...tools.registry import ToolOrigin
from ...tools.wait import DEFAULT_TIMEOUT_SECONDS
from ..execution import NESTED_TOOL_PARENT, NestedToolParent

if TYPE_CHECKING:
    from ...tools.registry import ToolDefinition, ToolRegistry
    from .agent import AgentLoop


CODE_MODE_ALLOWED_NAMES: Final = frozenset({
    "read", "write", "edit", "search", "bash", "fetch", "websearch", "project",
    "recall_history", "run_background", "task_output", "task_input", "task_kill",
    "agent_send", "agent_status", "agent_output", "agent_cancel", "list_attention",
    "resolve_attention", "todo", "skill", "inbox", "wait", "agent",
})
# request_attention stays top-level only: it has no approval and no dedupe, so a
# script loop could file one user attention item per nested call.
# Tools whose other actions stay top-level only; the script gets a catchable refusal.
CODE_MODE_ALLOWED_ACTIONS: Final = MappingProxyType({"inbox": ("list", "sent")})
# Children one script may start; the 200-call cap alone would allow 200 paid children.
CODE_MODE_MAX_SPAWNS: Final = 10
STALLED_CHILDREN_EXAMPLE: Final = (
    " Example, children with no progress for 30 minutes: `let o = 0, r = []; do { const s = "
    "(await tools.agent_status({offset: o})).structuredContent; "
    "r.push(...s.children.filter(c => c.seconds_since_progress > 1800).map(c => c.handle)); "
    "o = s.next_offset; } while (o); output(r);`"
)


WAIT_SIGNATURE: Final = (
    " `wait({task_ids?, handles?, after?, timeout?})` (max 300 s) returns "
    "`{events: [{kind, task_id|handle, seq}], cursor, timed_out, interrupted?}`; "
    "`interrupted` or kind `not_running` also ends it. Pass `cursor` as `after` to wait again."
)
SPAWN_SIGNATURE: Final = (
    f" `agent` needs `background: true` (max {CODE_MODE_MAX_SPAWNS} calls per script); "
    "the handle is `structuredContent.child_instance_id`."
)


def authority_snapshot(
    registry: ToolRegistry, schemas: Sequence[ToolSchema], *, headless: bool = False,
    ceiling: Mapping[str, ToolDefinition] | None = None,
) -> Mapping[str, ToolDefinition]:
    # Code-only built-ins are never in top-level schemas. No MCP definition
    # gets this exception; an entry in discovery is not executable authority.
    names = {schema["name"] for schema in schemas}
    names.update(
        name for name in CODE_MODE_ALLOWED_NAMES
        if (definition := registry.definition_reference(name)) is not None and definition.code_only
    )
    return MappingProxyType({
        name: definition
        for name in names
        if (definition := registry.definition_reference(name)) is not None
        and (ceiling is None or ceiling.get(name) is definition)
        and registry.code_definition_is_live(name, definition)
        and (
            definition.origin is ToolOrigin.MCP
            or (definition.origin is ToolOrigin.PACKAGED_BUILTIN and name in CODE_MODE_ALLOWED_NAMES
                and not (name == "agent" and headless))
        )
    })


def describe_code(
    registry: ToolRegistry, schemas: Sequence[ToolSchema], authority: Mapping[str, ToolDefinition],
) -> list[ToolSchema]:
    """Describe the exact catalog that will be supplied to the guest."""
    code = next((schema for schema in schemas if registry.is_code_mode_call(schema["name"])), None)
    if code is None:
        return list(schemas)
    exposed = authority.keys()
    builtins = ", ".join(
        f"{name} ({'/'.join(actions)} only)" if (actions := CODE_MODE_ALLOWED_ACTIONS.get(name)) else name
        for name in sorted(exposed) if authority[name].origin is ToolOrigin.PACKAGED_BUILTIN
    )
    mcp = ", ".join(
        f"`await tools[{json.dumps(name)}](args)`"
        for name in sorted(exposed) if authority[name].origin is ToolOrigin.MCP
    )
    calls = "; ".join(filter(None, (f"`await tools.<name>(args)` with {builtins}" if builtins else "", mcp)))
    description = (
        "Combine or filter several tool results in JavaScript so only the selection reaches the model. "
        "Use it when a step needs several tool calls, or a loop over their results, and only a summary matters. "
        + (f"Use {calls}; call `output(value)`." if calls else "No nested tools are available; call `output(value)`.")
        + (STALLED_CHILDREN_EXAMPLE if "agent_status" in exposed else "")
        + (WAIT_SIGNATURE if "wait" in exposed else "")
        + (SPAWN_SIGNATURE if "agent" in exposed else "")
    )
    return [{**schema, "description": description} if schema is code else schema for schema in schemas]


def _clamp_wait(call: ToolCall, wall_left: float) -> ToolCall:
    # A wait counts against the script's wall; it ends 5 s early so the script can still output.
    timeout = call.arguments.get("timeout", DEFAULT_TIMEOUT_SECONDS)
    if not isinstance(timeout, int | float) or isinstance(timeout, bool):
        return call  # schema validation rejects it
    return replace(call, arguments={**call.arguments, "timeout": max(0.0, min(timeout, wall_left - 5))})


class LoopNestedToolExecutor:
    def __init__(self, loop: AgentLoop, outer: ToolCall, abort: AbortSignal,
                 publish: Callable[[StreamEvent], None], environment: Mapping[str, str] | None,
                 *, coordinator: ToolDispatchCoordinator,
                 authority: Mapping[str, ToolDefinition]) -> None:
        self.loop = loop
        self.outer = outer
        self.abort = abort
        self.publish = publish
        self.environment = environment
        registry = loop.tool_registry
        schemas = loop._active_tool_schemas()
        self.authority = authority_snapshot(registry, schemas, headless=loop.one_shot, ceiling=authority)
        self.exposed_names = frozenset(self.authority)
        self._seen: set[str] = set()
        self._spawns = 0
        self._coordinator = coordinator

    async def __call__(self, call: ToolCall, parent: NestedToolParent) -> ToolResult:
        if parent.call_id != self.outer.id or nested_call_index(call.id, self.outer.id) != parent.call_index:
            return ToolResult(call.id, "invalid nested call identity", True)
        if call.id in self._seen:
            return ToolResult(call.id, "duplicate_tool_call", True)
        self._seen.add(call.id)
        expected = self.authority.get(call.name)
        async with self._coordinator.slot(parallel_safe=bool(expected and expected.parallel_safe)):
            if self.abort.is_set():
                return ToolResult(call.id, "tool execution canceled", True, is_canceled=True)
            definition = self.loop.tool_registry.definition_reference(call.name)
            refusal = f"tool {call.name!r} is not exposed to code mode"
            if (call.name in CODE_MODE_ALLOWED_NAMES and definition is not None
                    and definition.origin is not ToolOrigin.PACKAGED_BUILTIN and expected is None):
                return ToolResult(call.id, f"{refusal}: active definition is not a packaged built-in", True)
            if expected is None or not self._in_scope(call):
                return ToolResult(call.id, refusal, True)
            actions = CODE_MODE_ALLOWED_ACTIONS.get(call.name)
            if actions is not None and call.arguments.get("action") not in actions:
                return ToolResult(call.id, f"{refusal} for this action; allowed actions: {', '.join(actions)}", True)
            if call.name == "agent" and (spawn_refusal := self._admit_spawn(call)) is not None:
                return ToolResult(call.id, spawn_refusal, True)
            if call.name == "wait" and parent.wall_left is not None:
                call = _clamp_wait(call, parent.wall_left())
            return await self._run(call, parent)

    def _in_scope(self, call: ToolCall) -> bool:
        # Reapply the live schema and action scope; never admit a definition
        # that was absent at the provider step or at guest startup.
        loop = self.loop
        expected = self.authority.get(call.name)
        if expected is None or not loop.tool_registry.code_definition_is_live(call.name, expected):
            return False
        if loop._provided_tool_schemas and not expected.code_only and not any(
            schema["name"] == call.name for schema in loop.tool_schemas
        ):
            return False
        return loop.plan_mode_allows(call)

    def _admit_spawn(self, call: ToolCall) -> str | None:
        # A script cannot hold the turn on a child, and a headless run would turn background into foreground.
        if call.arguments.get("background") is not True:
            return "inside code, agent requires background: true"
        if getattr(self.loop, "one_shot", False):
            return "inside code, agent is unavailable in a headless run: it cannot start background children"
        self._spawns += 1
        if self._spawns > CODE_MODE_MAX_SPAWNS:
            return f"inside code, a script may make at most {CODE_MODE_MAX_SPAWNS} agent calls"
        return None

    async def _run(self, call: ToolCall, parent: NestedToolParent) -> ToolResult:
        loop = self.loop
        registry = loop.tool_registry
        data = {"code_parent_id": parent.call_id, "code_call_index": parent.call_index}
        publication_error = None

        def publish(event: StreamEvent) -> None:
            nonlocal publication_error
            try:
                self.publish(replace(event, data={**(event.data or {}), **data}))
            except Exception as exc:  # noqa: BLE001 - settle first, report the first publication error
                if publication_error is None:
                    publication_error = exc

        def lifecycle(kind: str, payload: dict[str, object] | None = None) -> None:
            event_type = {
                "approval_start": StreamEventType.TOOL_APPROVAL_START,
                "approval_end": StreamEventType.TOOL_APPROVAL_END,
                "execution_start": StreamEventType.TOOL_EXECUTION_START,
            }.get(kind)
            if event_type is StreamEventType.TOOL_APPROVAL_START and parent.approval_wait is not None:
                parent.approval_wait(True)
            if event_type is StreamEventType.TOOL_APPROVAL_END and parent.approval_wait is not None:
                parent.approval_wait(False)
            if event_type is not None:
                publish(StreamEvent(event_type, tool_call=call, data=payload or {}))

        async def settle(result: ToolResult) -> ToolResult:
            if result.is_canceled:
                await registry.abort_approval(call)
            if loop.store.approval_state_now(call.id) is not None:
                return loop._finalize_tool_results([call], [result])[0]
            result = registry.stamp_timing(call.id, result)
            registry.take_approval_origin(call.id)
            registry.drop_timing(call.id)
            loop._run_tool_post_effects(call, result)
            return result

        canceled = False
        owner = NESTED_TOOL_PARENT.set(parent)
        try:
            result = await execute_owned_tool(
                loop, call, validated_tool_result, abort_signal=self.abort, _scope_signal=self.abort,
                _host_environment=self.environment, _expected_definition=self.authority[call.name],
                _code_scope=lambda: self._in_scope(call),
                _stream_sink=publish, _lifecycle_sink=lifecycle, _lifecycle_payload_sink=lifecycle,
                _retain_approval_origin=True, _pending_execution_owner=asyncio.current_task(), _code_frame=True,
            )
        except asyncio.CancelledError:
            canceled = True
            result = ToolResult(call.id, "tool execution canceled", True, is_canceled=True)
        finally:
            NESTED_TOOL_PARENT.reset(owner)
        settlement = asyncio.create_task(settle(result))
        while not settlement.done():
            try:
                await asyncio.shield(settlement)
            except asyncio.CancelledError:
                canceled = True
        result = settlement.result()
        publish(StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result))
        if canceled:
            raise asyncio.CancelledError
        if publication_error is not None:
            return ToolResult(call.id, f"tool lifecycle publication failed: {publication_error}", True)
        return result
