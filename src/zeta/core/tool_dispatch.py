"""Dispatch tool calls while preserving streamed lifecycle events."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from ..protocol.types import (
    StreamEvent,
    StreamEventType,
    StructuredToolResult,
    ToolCall,
    ToolResult,
)
from ..telemetry import SpanHandle, Telemetry
from ..telemetry.capture_client import SeriesJoin
from ..telemetry.facts import (
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    PhaseFact,
    Result,
)
from ..telemetry.final_body import tool_observation_scope
from ..telemetry.recorder import Activity
from .abort import AbortSignal
from .agent_progress import read_agent_lifecycle

if TYPE_CHECKING:
    from ..telemetry.recorder import ObservationRecorder

TaskResult = TypeVar("TaskResult")
HALT_TEXT = "Not executed: an earlier computer action in this turn failed."
logger = logging.getLogger(__name__)


async def release_computer_input(registry: Any) -> None:
    """Release held computer input without replacing a batch or turn outcome."""

    executor = (
        getattr(registry, "computer_executor", None)
        if registry is not None
        else None
    )
    if executor is None:
        return
    try:
        await executor.release_all()
    except Exception:  # release_all never replaces a batch or turn outcome
        logger.warning("computer executor release_all failed", exc_info=True)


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
    def definition_reference(self, name: str) -> _ToolDefinition | None: ...

    def tool_is_allowed(self, name: str) -> bool: ...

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


def _runs_in_parallel(registry: _ToolRegistry, name: str) -> bool:
    # read-only reference: copying the schema per call costs ~0.4 ms (ZETA-479)
    definition = registry.definition_reference(name)
    return (
        definition is not None and definition.parallel_safe
        and registry.tool_is_allowed(name)
        and not registry.is_code_mode_call(name)
    )


def _halt_group(registry: _ToolRegistry | None, name: str) -> str | None:
    if registry is None:
        return None
    definition = registry.definition_reference(name)
    return None if definition is None else getattr(definition, "halt_group", None)


class _AgentLoop(Protocol):
    tool_registry: _ToolRegistry | None
    telemetry: Telemetry
    capture_recorder: ObservationRecorder | None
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


class ToolBatchOutcome:
    """Record exactly one result per call of a tool batch, however the batch stops.

    Every route (normal end, turn close, turn cancel, resumed-tool abort) ends
    here: a call that finished keeps its real result, a call that raised keeps
    its error, and every other call gets one cancel result.
    """

    def __init__(
        self,
        loop: _AgentLoop,
        calls: Sequence[ToolCall],
        validate_result: Callable[[object, str], ToolResult],
    ) -> None:
        self.loop = loop
        self.calls = tuple(calls)
        self.validate_result = validate_result
        self.results: list[ToolResult | None] = [None] * len(self.calls)
        self._tasks: dict[int, asyncio.Task[Any]] = {}
        self._recorded: set[int] = set()

    def start(self, index: int, work: Coroutine[Any, Any, TaskResult]) -> asyncio.Task[TaskResult]:
        task = self.loop._create_task(work)
        self._tasks[index] = task
        return task

    def record(self, index: int, result: ToolResult) -> ToolResult:
        self._recorded.add(index)
        recorded = self.loop._finalize_tool_results([self.calls[index]], [result])[0]
        self.results[index] = recorded
        return recorded

    async def stop(self) -> None:
        unfinished = [
            task for index, task in self._tasks.items()
            if index not in self._recorded and not task.done()
        ]
        for task in unfinished:
            task.cancel()
        try:
            await asyncio.gather(*unfinished, return_exceptions=True)
        finally:
            # a second cancel can end the wait early; the outcome is still recorded
            self.settle()

    def settle(self) -> None:
        pending = [index for index in range(len(self.calls)) if index not in self._recorded]
        self._recorded.update(pending)
        recorded = self.loop._finalize_tool_results(
            [self.calls[index] for index in pending],
            [self._settled_result(index) for index in pending],
        )
        for index, result in zip(pending, recorded, strict=True):
            self.results[index] = result

    def settle_if_stopped(self, task: asyncio.Task[Any]) -> None:
        """Done callback for a task that runs this batch: a cancel before the
        task's first step runs none of its code, so settle here."""
        if task.cancelled() or task.exception() is not None:
            self.settle()

    def _settled_result(self, index: int) -> ToolResult | None:
        task = self._tasks.get(index)
        if task is None or not task.done() or task.cancelled():
            return None
        call_id = self.calls[index].id
        error = task.exception()
        if error is None:
            return self.validate_result(task.result(), call_id)
        return ToolResult(call_id, str(error), is_error=True) if isinstance(error, Exception) else None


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
        recorder = loop.capture_recorder
        operation = recorder.begin_operation(Operation(Kind.TOOL)) if recorder is not None else None
        if operation is not None:
            operation.link(LinkFact('tool', tool_call.id))
        started = operation.offset_ns() if operation is not None else 0
        with Activity(recorder, SeriesJoin("native_tool"), {
            "call_id": tool_call.id, "name": name, "conversation_id": loop.conversation_id,
        }) as activity, tool_observation_scope(recorder, activity.id, tool_call.id):
            if operation is not None and activity.id is not None:
                operation.link(LinkFact('activity', activity.id))
            activity.observe("arguments", tool_call.arguments)
            try:
                result = await registry.execute(tool_call, _span=span, **options)
                outcome = (Result.CANCELLED if result.get('isCanceled') else
                           Result.FAILED if result.get('isError') else Result.SUCCESS)
            except BaseException as exc:
                outcome = Result.CANCELLED if isinstance(exc, asyncio.CancelledError) else Result.FAILED
                raise
            finally:
                if operation is not None:
                    operation.phase(PhaseFact('execute', started, operation.offset_ns()))
                    operation.finish(OperationOutcome(Kind.TOOL, outcome))
            activity.tool_result(result)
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
    return len(json.dumps(value, ensure_ascii=False, default=str).encode())


async def dispatch_tool_calls(
    batch: ToolBatchOutcome,
    *,
    abort_signal: AbortSignal | None = None,
    host_environment: Mapping[str, str] | None = None,
) -> AsyncIterator[StreamEvent]:
    """Execute one tool batch and yield its lifecycle and result events.

    The caller stops ``batch`` when it stops consuming; that records every
    call this generator did not finish.
    """

    loop, calls, validate_result = batch.loop, batch.calls, batch.validate_result
    execution_owner = asyncio.current_task()
    # Advisory output is capped below; lifecycle events must never be dropped.
    stream_updates: asyncio.Queue[StreamEvent] = asyncio.Queue()

    def enqueue_tool_update(event: StreamEvent) -> None:
        retained: list[StreamEvent] = []
        while not stream_updates.empty():
            retained.append(stream_updates.get_nowait())
        update_count = sum(
            item.type is StreamEventType.TOOL_EXECUTION_UPDATE for item in retained
        )
        if update_count >= 128:
            first_update = next(
                index
                for index, item in enumerate(retained)
                if item.type is StreamEventType.TOOL_EXECUTION_UPDATE
            )
            del retained[first_update]
        for queued in retained:
            stream_updates.put_nowait(queued)
        stream_updates.put_nowait(event)

    def enqueue_tool_lifecycle(
        kind: str,
        tool_call: ToolCall,
        data: Mapping[str, object] | None = None,
        tool_result: ToolResult | None = None,
    ) -> None:
        event_type = {
            "approval_start": StreamEventType.TOOL_APPROVAL_START,
            "approval_end": StreamEventType.TOOL_APPROVAL_END,
            "execution_start": StreamEventType.TOOL_EXECUTION_START,
            "execution_end": StreamEventType.TOOL_EXECUTION_END,
        }.get(kind)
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
    halted: set[str] = set()

    def record(index: int, call: ToolCall, result: ToolResult) -> ToolResult:
        recorded = batch.record(index, result)
        group = _halt_group(loop.tool_registry, call.name)
        if recorded.is_error and group is not None:
            halted.add(group)
        return recorded

    cancelled = False
    update_task: asyncio.Task[StreamEvent] | None = None
    try:
        call_index = 0
        while call_index < len(calls):
            tool_call = calls[call_index]
            if _halt_group(loop.tool_registry, tool_call.name) in halted:
                result = record(
                    call_index,
                    tool_call,
                    ToolResult(tool_call.id, HALT_TEXT, is_error=True),
                )
                yield StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=tool_call,
                    tool_result=result,
                )
                call_index += 1
                continue
            if not loop.plan_mode_allows(tool_call):
                result = record(
                    call_index,
                    tool_call,
                    ToolResult(
                        tool_call.id,
                        f"tool execution denied in plan mode: {tool_call.name} is not allowed",
                        is_error=True,
                    ),
                )
                yield StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=tool_call,
                    tool_result=result,
                )
                call_index += 1
                continue
            parallel_calls: list[ToolCall] = []
            registry = loop.tool_registry
            if registry is not None and _runs_in_parallel(registry, tool_call.name):
                parallel_calls.append(calls[call_index])
                while call_index + len(parallel_calls) < len(calls):
                    next_call = calls[call_index + len(parallel_calls)]
                    if _halt_group(registry, next_call.name) in halted or not loop.plan_mode_allows(next_call):
                        break
                    if not _runs_in_parallel(registry, next_call.name):
                        break
                    parallel_calls.append(next_call)
            if len(parallel_calls) > 1:
                async def run_parallel(tool_call: ToolCall) -> StructuredToolResult:
                    async with coordinator.slot(parallel_safe=True):
                        return await _traced_execute(
                            loop, tool_call, **execution_options(tool_call),
                        )

                parallel_tasks: dict[asyncio.Task[StructuredToolResult], tuple[int, ToolCall]] = {
                    batch.start(call_index + offset, run_parallel(tool_call)): (
                        call_index + offset, tool_call,
                    )
                    for offset, tool_call in enumerate(parallel_calls)
                }
                while parallel_tasks:
                    update_task = loop._create_task(stream_updates.get())
                    done, _ = await asyncio.wait(
                        (*parallel_tasks, update_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if update_task in done:
                        yield update_task.result()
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
                        result = record(index, tool_call, result)
                        finished.append((tool_call, result))
                    if finished:
                        while not stream_updates.empty():
                            yield stream_updates.get_nowait()
                        for tool_call, result in finished:
                            yield StreamEvent(
                                StreamEventType.TOOL_EXECUTION_END,
                                tool_call=tool_call,
                                tool_result=result,
                            )
                while not stream_updates.empty():
                    yield stream_updates.get_nowait()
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

            active_task = batch.start(call_index, run_single(tool_call))
            try:
                while True:
                    update_task = loop._create_task(stream_updates.get())
                    done, _ = await asyncio.wait(
                        (active_task, update_task),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if update_task in done:
                        yield update_task.result()
                    else:
                        update_task.cancel()
                        await asyncio.gather(
                            update_task,
                            return_exceptions=True,
                        )
                    if active_task in done:
                        while not stream_updates.empty():
                            yield stream_updates.get_nowait()
                        break
                result = active_task.result()
            except Exception as exc:
                result = ToolResult(tool_call.id, str(exc), is_error=True)
            result = record(call_index, tool_call, result)
            yield StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=tool_call,
                tool_result=result,
            )
            call_index += 1
    except (asyncio.CancelledError, GeneratorExit):
        cancelled = True
        raise
    finally:
        if update_task is not None:
            update_task.cancel()
        if cancelled or (abort_signal is not None and abort_signal.aborted):
            await release_computer_input(loop.tool_registry)
