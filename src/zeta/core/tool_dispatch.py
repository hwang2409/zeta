"""Dispatch tool calls while preserving streamed lifecycle events."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, TypeVar

import orjson

from ..protocol.types import (
    StreamEvent,
    StreamEventType,
    StructuredToolResult,
    ToolCall,
    ToolResult,
)
from ..telemetry import SpanHandle, Telemetry
from .abort import AbortSignal
from .agent_progress import read_agent_lifecycle

TaskResult = TypeVar("TaskResult")

_LIFECYCLE_EVENT_TYPES: dict[str, StreamEventType] = {
    "approval_start": StreamEventType.TOOL_APPROVAL_START,
    "approval_end": StreamEventType.TOOL_APPROVAL_END,
    "execution_start": StreamEventType.TOOL_EXECUTION_START,
    "execution_end": StreamEventType.TOOL_EXECUTION_END,
}


def _can_parallel_call(registry: _ToolRegistry, name: str) -> bool:
    is_parallel_safe = getattr(registry, "is_parallel_safe", None)
    if is_parallel_safe is not None:
        return bool(is_parallel_safe(name)) and not registry.is_code_mode_call(name)
    definition = registry.definitions_by_name.get(name)
    return (
        definition is not None
        and definition.parallel_safe
        and not registry.is_code_mode_call(name)
    )


class ToolDispatchCoordinator:
    """Hold a slot through execution; exclusive calls fence both sides of the queue."""

    def __init__(self, max_parallel: int) -> None:
        self._max_parallel = max_parallel
        self._waiting: deque[object] = deque()
        self._active = 0
        self._exclusive = False
        self._changed = asyncio.Event()

    def _wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    @asynccontextmanager
    async def slot(self, *, parallel_safe: bool) -> AsyncIterator[None]:
        ticket = object()
        self._waiting.append(ticket)
        try:
            while (self._waiting[0] is not ticket or self._exclusive
                   or self._active >= self._max_parallel
                   or (not parallel_safe and self._active)):
                await self._changed.wait()
        except BaseException:
            self._waiting.remove(ticket)
            self._wake()
            raise
        self._waiting.popleft()
        self._active += 1
        self._exclusive = not parallel_safe
        self._wake()
        try:
            yield
        finally:
            self._active -= 1
            self._exclusive = False
            self._wake()


class _ToolDefinition(Protocol):
    parallel_safe: bool


class _ToolRegistry(Protocol):
    definitions_by_name: Mapping[str, _ToolDefinition]

    def execute(
        self,
        tool_call: ToolCall,
        *,
        abort_signal: AbortSignal | None = None,
        _scope_signal: AbortSignal | None = None,
        _stream_sink: Callable[[StreamEvent], None],
        _lifecycle_sink: Callable[..., None],
        _lifecycle_payload_sink: Callable[..., None] | None = None,
        _retain_approval_origin: bool = False,
        _host_environment: Mapping[str, str] | None = None,
        _pending_execution_owner: asyncio.Task[object] | None = None,
        _span: SpanHandle | None = None,
    ) -> Coroutine[Any, Any, StructuredToolResult]: ...

    def is_mcp_tool(self, name: str) -> bool: ...

    def is_code_mode_call(self, name: str) -> bool: ...


class _AgentLoop(Protocol):
    tool_registry: _ToolRegistry | None
    telemetry: Telemetry
    agent_profile: str
    conversation_id: str

    def plan_mode_allows(self, tool_call: ToolCall) -> bool: ...

    def _create_task(
        self,
        coroutine: Coroutine[Any, Any, TaskResult],
    ) -> asyncio.Task[TaskResult]: ...

    def _finalize_tool_results(
        self,
        calls: Sequence[ToolCall],
        slots: Sequence[ToolResult | None],
    ) -> list[ToolResult]: ...


async def _prepare_tool_result(call: ToolCall, result: ToolResult) -> ToolResult:
    if call.name.casefold() != "agent" or result.lifecycle_projection is not None:
        return result
    structured = result.structured_content or {}
    child_path = structured.get("child_session_path")
    if type(child_path) is not str or not child_path:
        return replace(result, lifecycle_projection={})
    try:
        lifecycle = await asyncio.to_thread(
            read_agent_lifecycle,
            Path(child_path) / "agent_lifecycle.json",
        )
    except (OSError, ValueError):
        lifecycle = {}
    return replace(
        result,
        lifecycle_projection=lifecycle if type(lifecycle) is dict else {},
    )


async def _traced_execute(
    loop: _AgentLoop, tool_call: ToolCall, **options: Any
) -> StructuredToolResult:
    """Run one call under its ``execute_tool`` span.

    Callers start this inside the call's own task, so parallel calls are
    sibling spans. The ``with`` is the span's one owner: it ends the span once
    on return, error, or cancellation.
    """

    registry = loop.tool_registry
    name = tool_call.name
    tool_type = (
        "agent" if name.casefold() == "agent"
        else "mcp" if registry.is_mcp_tool(name)
        else "function"
    )
    with loop.telemetry.tool_span(
        name,
        tool_type=tool_type,
        call_id=tool_call.id,
        agent_name=loop.agent_profile,
        conversation_id=loop.conversation_id,
    ) as span:
        result = await registry.execute(tool_call, _span=span, **options)
        if result.get("isError"):
            span.fail(None, code="tool_error")
        if loop.telemetry.enabled():
            span.set_sizes(
                argument_bytes=_json_bytes(tool_call.arguments),
                result_bytes=_json_bytes(result.get("content")),
            )
        return result


async def execute_owned_tool(
    loop: _AgentLoop, call: ToolCall, validate_result: Callable[[object, str], ToolResult],
    **options: Any,
) -> ToolResult:
    try:
        value = await _traced_execute(loop, call, **options)
    except Exception as exc:
        value = ToolResult(call.id, str(exc), is_error=True)
    return await _prepare_tool_result(call, validate_result(value, call.id))


def _json_bytes(value: object) -> int:
    try:
        return len(orjson.dumps(value, default=str))
    except TypeError:
        return len(json.dumps(value, ensure_ascii=False, default=str).encode())


async def dispatch_tool_calls(
    loop: _AgentLoop,
    calls: Sequence[ToolCall],
    validate_result: Callable[[object, str], ToolResult],
    *,
    abort_signal: AbortSignal | None = None,
    host_environment: Mapping[str, str] | None = None,
) -> AsyncIterator[StreamEvent]:
    """Execute one tool batch and yield its lifecycle and result events."""

    completed_tool_indexes: set[int] = set()
    execution_owner = asyncio.current_task()
    # Advisory output is capped below; lifecycle events must never be dropped.
    stream_updates: asyncio.Queue[StreamEvent] = asyncio.Queue()
    pending_updates = 0

    def consume_update(event: StreamEvent) -> StreamEvent:
        nonlocal pending_updates
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            pending_updates -= 1
        return event

    def enqueue_tool_update(event: StreamEvent) -> None:
        nonlocal pending_updates
        if pending_updates >= 128:
            retained: list[StreamEvent] = []
            while not stream_updates.empty():
                retained.append(stream_updates.get_nowait())
            first_update = next(
                (
                    index
                    for index, item in enumerate(retained)
                    if item.type is StreamEventType.TOOL_EXECUTION_UPDATE
                ),
                None,
            )
            if first_update is not None:
                del retained[first_update]
                pending_updates -= 1
            for queued in retained:
                stream_updates.put_nowait(queued)
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            pending_updates += 1
        stream_updates.put_nowait(event)

    def enqueue_tool_lifecycle(
        kind: str,
        tool_call: ToolCall,
        data: Mapping[str, object] | None = None,
        tool_result: ToolResult | None = None,
    ) -> None:
        event_type = _LIFECYCLE_EVENT_TYPES.get(kind)
        if event_type is not None:
            stream_updates.put_nowait(
                StreamEvent(
                    event_type,
                    tool_call=tool_call,
                    tool_result=tool_result,
                    data={} if data is None else dict(data),
                )
            )

    def execution_options(call: ToolCall) -> dict[str, Any]:
        return {
            "abort_signal": abort_signal,
            "_scope_signal": abort_signal,
            "_host_environment": host_environment,
            "_pending_execution_owner": execution_owner,
            "_stream_sink": enqueue_tool_update,
            "_lifecycle_sink": lambda kind, event_call=call, data=None, tool_result=None: enqueue_tool_lifecycle(
                kind, event_call, data, tool_result
            ),
            "_lifecycle_payload_sink": lambda kind, data: enqueue_tool_lifecycle(kind, call, data),
            "_retain_approval_origin": True,
        }

    coordinator = ToolDispatchCoordinator(max_parallel=max(1, len(calls)))

    update_task: asyncio.Task[StreamEvent] | None = None
    active_task: asyncio.Task[ToolResult] | None = None
    parallel_tasks: dict[asyncio.Task[StructuredToolResult], tuple[int, ToolCall]] = {}
    parallel_results: list[ToolResult | None] = [None] * len(calls)
    try:
        call_index = 0
        while call_index < len(calls):
            tool_call = calls[call_index]
            if not loop.plan_mode_allows(tool_call):
                result = ToolResult(
                    tool_call.id,
                    f"tool execution denied in plan mode: {tool_call.name} is not allowed",
                    is_error=True,
                )
                result = loop._finalize_tool_results([tool_call], [result])[0]
                completed_tool_indexes.add(call_index)
                yield StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=tool_call,
                    tool_result=result,
                )
                call_index += 1
                continue
            parallel_calls: list[ToolCall] = []
            registry = loop.tool_registry
            if registry is not None and _can_parallel_call(registry, tool_call.name):
                parallel_calls.append(calls[call_index])
                while call_index + len(parallel_calls) < len(calls):
                    next_call = calls[call_index + len(parallel_calls)]
                    if (
                        not loop.plan_mode_allows(next_call)
                        or not _can_parallel_call(registry, next_call.name)
                    ):
                        break
                    parallel_calls.append(next_call)
            if len(parallel_calls) > 1:
                async def run_parallel(tool_call: ToolCall) -> StructuredToolResult:
                    async with coordinator.slot(parallel_safe=True):
                        return await _traced_execute(
                            loop, tool_call, **execution_options(tool_call),
                        )

                parallel_tasks = {
                    loop._create_task(
                        run_parallel(tool_call),
                    ): (call_index + offset, tool_call)
                    for offset, tool_call in enumerate(parallel_calls)
                }
                while parallel_tasks:
                    update_task = loop._create_task(stream_updates.get())
                    done, _ = await asyncio.wait(
                        (*parallel_tasks, update_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if update_task in done:
                        yield consume_update(update_task.result())
                    else:
                        update_task.cancel()
                        await asyncio.gather(
                            update_task,
                            return_exceptions=True,
                        )
                    finished: list[tuple[ToolCall, ToolResult]] = []
                    for task in sorted(
                        done & parallel_tasks.keys(), key=lambda t: parallel_tasks[t][0]
                    ):
                        index, tool_call = parallel_tasks.pop(task)
                        try:
                            task_result = task.result()
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            task_result = ToolResult(
                                tool_call.id,
                                str(exc),
                                is_error=True,
                            )
                        result = await _prepare_tool_result(
                            tool_call,
                            validate_result(task_result, tool_call.id),
                        )
                        # durable as each call ends, so a crash keeps every
                        # finished result; context assembly restores call order
                        result = loop._finalize_tool_results([tool_call], [result])[0]
                        completed_tool_indexes.add(index)
                        finished.append((tool_call, result))
                    if finished:
                        while not stream_updates.empty():
                            yield consume_update(stream_updates.get_nowait())
                        for tool_call, result in finished:
                            yield StreamEvent(
                                StreamEventType.TOOL_EXECUTION_END,
                                tool_call=tool_call,
                                tool_result=result,
                            )
                while not stream_updates.empty():
                    yield consume_update(stream_updates.get_nowait())
                call_index += len(parallel_calls)
                continue

            tool_call = calls[call_index]
            async def run_single(tool_call: ToolCall) -> ToolResult:
                async with coordinator.slot(parallel_safe=False):
                    registry = loop.tool_registry
                    nested_factory = getattr(loop, "_nested_executor_for", None)
                    nested = (
                        # The outer slot stays held until its own inner scope has drained.
                        nested_factory(tool_call, abort_signal, enqueue_tool_update, host_environment,
                                       ToolDispatchCoordinator(max_parallel=8))
                        if (
                            nested_factory is not None and registry is not None
                            and registry.is_code_mode_call(tool_call.name)
                        )
                        else None
                    )
                    return await execute_owned_tool(
                        loop, tool_call, validate_result, **execution_options(tool_call),
                        **({"_nested_tool_executor": nested} if nested is not None else {}),
                    )

            active_task = loop._create_task(run_single(tool_call))
            try:
                while True:
                    update_task = loop._create_task(stream_updates.get())
                    done, _ = await asyncio.wait(
                        (active_task, update_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if update_task in done:
                        yield consume_update(update_task.result())
                    else:
                        update_task.cancel()
                        await asyncio.gather(
                            update_task,
                            return_exceptions=True,
                        )
                    if active_task in done:
                        while not stream_updates.empty():
                            yield consume_update(stream_updates.get_nowait())
                        break
                result = active_task.result()
                active_task = None
            except Exception as exc:
                result = ToolResult(tool_call.id, str(exc), is_error=True)
            result = loop._finalize_tool_results([tool_call], [result])[0]
            completed_tool_indexes.add(call_index)
            yield StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=tool_call,
                tool_result=result,
            )
            call_index += 1
    except (asyncio.CancelledError, GeneratorExit):
        pending_tasks: list[asyncio.Task[StructuredToolResult]] = []
        if update_task is not None and not update_task.done():
            update_task.cancel()
        await asyncio.sleep(0)
        if active_task is not None and not active_task.done():
            active_task.cancel()
            pending_tasks.append(active_task)
        for task, (index, tool_call) in list(parallel_tasks.items()):
            parallel_tasks.pop(task)
            if task.done():
                if task.cancelled():
                    continue
                try:
                    result = validate_result(task.result(), tool_call.id)
                except BaseException:
                    continue
                parallel_results[index] = result
            else:
                task.cancel()
                pending_tasks.append(task)
        await asyncio.gather(*pending_tasks, *([update_task] if update_task else []), return_exceptions=True)
        pending_indexes = [
            index for index in range(len(calls)) if index not in completed_tool_indexes
        ]
        loop._finalize_tool_results(
            [calls[index] for index in pending_indexes],
            [parallel_results[index] for index in pending_indexes],
        )
        raise
