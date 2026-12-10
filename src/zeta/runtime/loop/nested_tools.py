"""The session loop's per-code-call admission and settlement."""

from __future__ import annotations

import asyncio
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
from ..execution import NestedToolParent

if TYPE_CHECKING:
    from ...tools.registry import ToolDefinition, ToolRegistry
    from .agent import AgentLoop


CODE_MODE_ALLOWED_NAMES: Final = frozenset({
    "read", "write", "edit", "bash", "fetch", "websearch", "project",
    "recall_history", "run_background", "task_output", "task_input", "task_kill",
    "agent_send", "agent_status", "agent_output", "agent_cancel", "list_attention",
    "resolve_attention", "todo", "skill", "inbox", "wait",
})
# request_attention stays top-level only: it has no approval and no dedupe, so a
# script loop could file one user attention item per nested call.
# Tools whose other actions stay top-level only; the script gets a catchable refusal.
CODE_MODE_ALLOWED_ACTIONS: Final = MappingProxyType({"inbox": ("list", "sent")})
STALLED_CHILDREN_EXAMPLE: Final = (
    " Example, children with no progress for 30 minutes: `let o = 0, r = []; do { const s = "
    "(await tools.agent_status({offset: o})).structuredContent; "
    "r.push(...s.children.filter(c => c.seconds_since_progress > 1800).map(c => c.handle)); "
    "o = s.next_offset; } while (o); output(r);`"
)


WAIT_SIGNATURE: Final = (
    " `wait({task_ids?, handles?, after?, timeout?})` (at most 300 s) returns "
    "`{events: [{kind, task_id|handle, seq}], cursor, timed_out}` for those tasks or direct children; "
    "pass `cursor` as `after` to wait again."
)


def authority_snapshot(registry: ToolRegistry, schemas: Sequence[ToolSchema]) -> Mapping[str, ToolDefinition]:
    # Code-only tools are never in the top-level schemas; their authority is the registry's own policy.
    names = [schema["name"] for schema in schemas] + sorted(
        name for name in registry.registered_names
        if (definition := registry.definition_reference(name)) is not None and definition.code_only
    )
    return MappingProxyType({
        name: definition
        for name in names
        if (definition := registry.definition_reference(name)) is not None
        and definition.origin is ToolOrigin.PACKAGED_BUILTIN
    })


def describe_code(registry: ToolRegistry, schemas: Sequence[ToolSchema]) -> None:
    code = next((schema for schema in schemas if registry.is_code_mode_call(schema["name"])), None)
    if code is None:
        return
    exposed = CODE_MODE_ALLOWED_NAMES.intersection(authority_snapshot(registry, schemas))
    names = ", ".join(
        f"{name} ({'/'.join(actions)} only)" if (actions := CODE_MODE_ALLOWED_ACTIONS.get(name)) else name
        for name in sorted(exposed)
    ) or "none"
    code["description"] = (
        "Combine or filter several tool results in JavaScript so only the selection reaches the model. "
        "Use it when a step needs several tool calls, or a loop over their results, and only a summary matters. "
        f"Use `await tools.<name>(args)` with {names}; call `output(value)` once."
        + (STALLED_CHILDREN_EXAMPLE if "agent_status" in exposed else "")
        + (WAIT_SIGNATURE if "wait" in exposed else "")
    )


def _clamp_wait(call: ToolCall, wall_left: float) -> ToolCall:
    # A wait counts against the script's wall; it ends 5 s early so the script can still output.
    timeout = call.arguments.get("timeout", DEFAULT_TIMEOUT_SECONDS)
    if not isinstance(timeout, int | float) or isinstance(timeout, bool):
        return call  # schema validation rejects it
    return replace(call, arguments={**call.arguments, "timeout": max(0.0, min(timeout, wall_left - 5))})


class LoopNestedToolExecutor:
    def __init__(self, loop: AgentLoop, outer: ToolCall, abort: AbortSignal,
                 publish: Callable[[StreamEvent], None], environment: Mapping[str, str] | None,
                 *, coordinator: ToolDispatchCoordinator) -> None:
        self.loop = loop
        self.outer = outer
        self.abort = abort
        self.publish = publish
        self.environment = environment
        registry = loop.tool_registry
        self.authority = authority_snapshot(registry, loop._active_tool_schemas())
        self.exposed_names = CODE_MODE_ALLOWED_NAMES.intersection(self.authority)
        self._seen: set[str] = set()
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
                    and definition.origin is not ToolOrigin.PACKAGED_BUILTIN):
                return ToolResult(call.id, f"{refusal}: active definition is not a packaged built-in", True)
            if (call.name not in CODE_MODE_ALLOWED_NAMES or definition is None
                    or self.authority.get(call.name) is not definition):
                return ToolResult(call.id, refusal, True)
            actions = CODE_MODE_ALLOWED_ACTIONS.get(call.name)
            if actions is not None and call.arguments.get("action") not in actions:
                return ToolResult(call.id, f"{refusal} for this action; allowed actions: {', '.join(actions)}", True)
            if call.name == "wait" and parent.wall_left is not None:
                call = _clamp_wait(call, parent.wall_left())
            return await self._run(call, parent)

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
            registry.take_approval_origin(call.id)
            loop._run_tool_post_effects(call, result)
            return result

        canceled = False
        try:
            result = await execute_owned_tool(
                loop, call, validated_tool_result, abort_signal=self.abort, _scope_signal=self.abort,
                _host_environment=self.environment, _expected_definition=self.authority[call.name],
                _stream_sink=publish, _lifecycle_sink=lifecycle, _lifecycle_payload_sink=lifecycle,
                _retain_approval_origin=True, _pending_execution_owner=asyncio.current_task(), _code_frame=True,
            )
        except asyncio.CancelledError:
            canceled = True
            result = ToolResult(call.id, "tool execution canceled", True, is_canceled=True)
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
