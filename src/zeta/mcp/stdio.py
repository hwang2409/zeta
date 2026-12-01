"""Line-delimited JSON-RPC MCP transport."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

from ..core.abort import AbortSignal
from ..core.process_env import subprocess_env
from ..protocol.types import StructuredToolResult
from ..tools._shared.background_spawn import _kill_and_reap
from ..tools._spill import SpillStore
from .client import (
    MCPCanceled,
    MCPClient,
    MCPError,
    MCPPrompt,
    MCPProtocolError,
    MCPRequestError,
    MCPResource,
    MCPTool,
    MCPTransportError,
    canceled_result,
    initialize_params,
    make_error_result,
    parse_rpc_response,
    prompt_text_from_result,
    prompts_from_result,
    require_capability,
    resource_content_from_result,
    resources_from_result,
    tools_from_result,
    traced_params,
    translate_call_result,
)
from .config import MCPServerConfig, mcp_log_path
from .envelope import (
    MCPCallEnvelope,
    MCPCallLimits,
    MCPTransientQuotaError,
    MCPWireLimitError,
    _format_wire_limit,
)
from .pagination import drain_pages
from .stderr_log import RotatingStderrLog

logger = logging.getLogger(__name__)

MAX_LIST_ITEMS = 10_000
MAX_LIST_PAGES = 1_000


@dataclass(frozen=True, slots=True)
class _MalformedMessage:
    error: MCPProtocolError


@dataclass(slots=True)
class _Frame:
    total_bytes: int = 0
    bytes_by_pending_id: dict[int, int] = field(default_factory=dict)
    value: object | None = None

    def record(self, size: int, pending_ids: Iterable[int]) -> None:
        self.total_bytes += size
        for request_id in pending_ids:
            self.bytes_by_pending_id[request_id] = (
                self.bytes_by_pending_id.get(request_id, 0) + size
            )


@dataclass(slots=True)
class _PendingCall:
    future: asyncio.Future[dict[str, object]]
    owner: asyncio.Task[object] | None
    tool_name: str | None
    wire_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _FrameInvalidation:
    limit_ids: set[int] | None = None
    quota_ids: set[int] | None = None


async def _append_frame_part(
    envelope: MCPCallEnvelope,
    frame: _Frame,
    part: bytes,
    pending_ids: Iterable[int],
) -> _Frame | _FrameInvalidation:
    frame.record(len(part), pending_ids)
    try:
        await envelope.append(part)
    except MCPWireLimitError:
        return _FrameInvalidation(limit_ids=set(frame.bytes_by_pending_id))
    except MCPTransientQuotaError:
        return _FrameInvalidation(quota_ids=set(frame.bytes_by_pending_id))
    return frame


_Outcome = Literal[
    "limit", "quota", "deadline", "restart", "canceled", "transport", "closed"
]


@dataclass(slots=True)
class _Invalidation:
    generation: int
    process: asyncio.subprocess.Process | None
    reader_task: asyncio.Task[None] | None
    stderr_task: asyncio.Task[None] | None
    accumulator: MCPCallEnvelope | None
    pending: dict[int, _PendingCall]
    outcomes: dict[int, _Outcome]
    report_failure: bool
    reason: MCPTransportError
    initiator: asyncio.Task[object] | None
    final_frame: bool = False
    transport_stopped: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None

    def has_live_calls(self) -> bool:
        return any(not call.future.done() for call in self.pending.values())

    def abandon_unneeded_tail(self) -> None:
        reader = self.reader_task
        if (
            self.final_frame
            and reader is not None
            and not reader.done()
            and not reader.cancelling()
            and not self.has_live_calls()
        ):
            reader.cancel()


class _StdioCallLimit(MCPTransportError):
    pass


class _StdioSpillQuota(MCPTransportError):
    pass


class _StdioRestart(MCPTransportError):
    pass


class StdioMCPClient(MCPClient):
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        spill_store: SpillStore | None = None,
        limits: MCPCallLimits | None = None,
        capture_stderr: bool = True,
    ) -> None:
        self.config = config
        self._capture_stderr = capture_stderr
        self.protocol_version: str | None = None
        self.capabilities: dict[str, object] | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, _PendingCall] = {}
        self._reader_error: BaseException | None = None
        self._closed = False
        self._failure_sink: Callable[[str], None] | None = None
        self._notification_sink: Callable[[str], None] | None = None
        self._spill_store = spill_store or SpillStore()
        self._owns_spill_store = spill_store is None
        self._limits = limits or MCPCallLimits()
        if spill_store is None or limits is not None:
            self._spill_store.configure_transient_limit(self._limits.max_wire_bytes)
        self._generation = 0
        self._active_accumulator: MCPCallEnvelope | None = None
        self._invalidation: _Invalidation | None = None

    def set_failure_sink(self, sink: Callable[[str], None] | None) -> None:
        self._failure_sink = sink

    def set_notification_sink(self, sink: Callable[[str], None] | None) -> None:
        self._notification_sink = sink

    def _report_failure(self, error: BaseException) -> None:
        if self._failure_sink is not None:
            self._failure_sink(_error_text(error))

    async def _open_stderr_log(self) -> RotatingStderrLog:
        log_path = mcp_log_path(self.config.name)
        try:
            return await RotatingStderrLog.prepare(log_path)
        except OSError as exc:
            raise MCPTransportError(f"Could not open MCP stderr log {log_path}: {exc}") from exc

    async def connect(self) -> None:
        if self._process is not None:
            return
        if self._closed:
            raise MCPTransportError("MCP stdio server is closed")
        invalidation = self._invalidation
        if invalidation is not None and invalidation.task is not None:
            await asyncio.shield(invalidation.task)
            if self._closed:
                raise MCPTransportError("MCP stdio server is closed")
            if self._invalidation is invalidation:
                self._invalidation = None
        self._reader_error = None
        stderr_log = await self._open_stderr_log() if self._capture_stderr else None
        try:
            process = await asyncio.create_subprocess_exec(
                self.config.command,
                *self.config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE if stderr_log is not None else asyncio.subprocess.DEVNULL,
                env=await asyncio.to_thread(subprocess_env, self.config.env),
                start_new_session=True,
            )
        except BaseException:
            if stderr_log is not None:
                await stderr_log.close()
            raise
        self._process = process
        generation = self._generation
        if stderr_log is not None:
            if process.stderr is None:
                await stderr_log.close()
                await _kill_and_reap(process, [])
                raise MCPTransportError("MCP stdio server stderr pipe was not created")
            self._stderr_task = asyncio.create_task(
                self._drain_stderr(process.stderr, stderr_log, generation)
            )
        self._reader_task = asyncio.create_task(self._read_stdout(generation))
        try:
            result = await self._request("initialize", initialize_params())
            protocol_version = result.get("protocolVersion")
            if type(protocol_version) is not str or not protocol_version:
                raise MCPProtocolError(
                    "MCP initialize response omitted protocolVersion"
                )
            self.protocol_version = protocol_version
            capabilities = result.get("capabilities")
            self.capabilities = (
                dict(capabilities) if type(capabilities) is dict else None
            )
            await self._notify("notifications/initialized", {})
        except BaseException:
            await self.close()
            raise

    async def _list_pages(
        self,
        method: str,
        parser,
        label: str,
        *,
        abort_signal: AbortSignal | None = None,
    ) -> list:
        request = self._request
        if abort_signal is not None:
            request = partial(self._request, abort_signal=abort_signal)
        return await drain_pages(
            request,
            method,
            parser,
            label,
            max_pages=MAX_LIST_PAGES,
            max_items=MAX_LIST_ITEMS,
        )

    async def list_tools(self) -> list[MCPTool]:
        return await self._list_pages("tools/list", tools_from_result, "tools/list")

    async def list_prompts(self) -> list[MCPPrompt]:
        require_capability(self.capabilities, "prompts", self.config.name)
        return await self._list_pages(
            "prompts/list", prompts_from_result, "prompts/list"
        )

    async def list_resources(
        self, abort_signal: AbortSignal | None = None
    ) -> list[MCPResource]:
        require_capability(self.capabilities, "resources", self.config.name)
        return await self._list_pages(
            "resources/list",
            resources_from_result,
            "resources/list",
            abort_signal=abort_signal,
        )

    async def read_resource(self, uri: str, abort_signal: AbortSignal | None = None):
        require_capability(self.capabilities, "resources", self.config.name)
        result = await self._request("resources/read", {"uri": uri}, abort_signal)
        return resource_content_from_result(result)

    async def get_prompt(self, name: str, arguments: Mapping[str, str]) -> str:
        require_capability(self.capabilities, "prompts", self.config.name)
        result = await self._request(
            "prompts/get", {"name": name, "arguments": dict(arguments)}
        )
        return prompt_text_from_result(result)

    async def call_tool(
        self, name: str, arguments: Mapping[str, object], abort_signal: AbortSignal
    ) -> StructuredToolResult:
        try:
            result = await self._request(
                "tools/call", {"name": name, "arguments": dict(arguments)}, abort_signal
            )
        except MCPCanceled:
            return canceled_result()
        except _StdioCallLimit:
            return self._limit_result(name)
        except _StdioSpillQuota:
            return make_error_result(
                f"MCP tool {self.config.name}__{name} could not buffer the response "
                "because the session spill budget is full"
            )
        except _StdioRestart:
            return self._restart_result()
        except MCPRequestError as exc:
            return make_error_result(str(exc))
        except MCPError as exc:
            self._report_failure(exc)
            return make_error_result(str(exc))
        except Exception as exc:  # noqa: BLE001 - remote failures become tool results
            self._report_failure(exc)
            return make_error_result(str(exc))
        return translate_call_result(result)

    def _limit_result(self, tool_name: str) -> StructuredToolResult:
        return make_error_result(
            f"MCP tool {self.config.name}__{tool_name} exceeded the "
            f"{_format_wire_limit(self._limits.max_wire_bytes)} response limit"
        )

    def _restart_result(self) -> StructuredToolResult:
        return make_error_result(
            f"MCP stdio server {self.config.name} restarted after a call limit; "
            "retry the tool"
        )

    def deadline_exceeded(self, owner: asyncio.Task[object]) -> None:
        """Start or join invalidation before the timed-out call can resume."""

        invalidation = self._start_invalidation(
            MCPTransportError("MCP stdio server terminated after a call deadline"),
            default_outcome="restart",
        )
        deadline_ids = {
            request_id
            for request_id, pending in invalidation.pending.items()
            if pending.owner is owner
        }
        self._record_outcomes(invalidation, set(), set(), set(), deadline_ids)

    async def close(self) -> None:
        first_close = not self._closed
        self._closed = True
        invalidation = self._start_invalidation(
            MCPTransportError("MCP stdio server closed"),
            report_failure=False,
            default_outcome="closed",
        )
        task = invalidation.task
        assert task is not None
        if first_close and task.done() and self._owns_spill_store:
            # Retirement finished before it could observe explicit close.
            await asyncio.to_thread(self._spill_store.close)
        # A live caller may still receive the tail after close joins transport stop.
        if invalidation.final_frame and invalidation.has_live_calls():
            await invalidation.transport_stopped.wait()
            if invalidation.has_live_calls():
                return
        await asyncio.shield(task)

    async def _request(
        self,
        method: str,
        params: Mapping[str, object],
        abort_signal: AbortSignal | None = None,
    ) -> dict[str, object]:
        process = self._process
        if process is None or process.stdin is None:
            raise self._reader_error or MCPTransportError(
                "MCP stdio server is not connected"
            )
        if self._closed:
            raise MCPTransportError("MCP stdio server is closed")
        self._next_id += 1
        request_id = self._next_id
        response = asyncio.get_running_loop().create_future()
        owner = asyncio.current_task()
        tool_name = params.get("name") if method == "tools/call" else None
        pending = _PendingCall(
            response,
            owner,
            tool_name if type(tool_name) is str else None,
        )
        self._pending[request_id] = pending
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": traced_params(method, params, request_id, self.protocol_version),
        }
        try:
            await self._write_request(process, request, response, request_id)
            if abort_signal is None:
                raw_response = await response
            else:
                raw_response = await self._wait_for_response(
                    response, abort_signal, request_id
                )
            return parse_rpc_response(raw_response, request_id)
        except asyncio.CancelledError:
            if abort_signal is not None and abort_signal.is_set():
                current = asyncio.current_task()
                if current is not None:
                    current.uncancel()
                invalidation = self._start_invalidation(
                    MCPTransportError("MCP stdio server terminated after cancellation"),
                    cancel_ids={request_id},
                    default_outcome="restart",
                )
                if not invalidation.final_frame and invalidation.task is not None:
                    await asyncio.shield(invalidation.task)
            if response.done() and not response.cancelled():
                response.exception()
            raise
        finally:
            self._pending.pop(request_id, None)
            invalidation = self._invalidation
            if (
                invalidation is not None
                and invalidation.final_frame
                and request_id in invalidation.pending
            ):
                # asyncio.wait does not cancel a detached response when its caller leaves.
                response.cancel()
                invalidation.abandon_unneeded_tail()

    async def _wait_for_response(
        self,
        response: asyncio.Future[dict[str, object]],
        abort_signal: AbortSignal,
        request_id: int,
    ) -> dict[str, object]:
        abort_task = asyncio.create_task(abort_signal.wait())
        try:
            done, _ = await asyncio.wait(
                (response, abort_task), return_when=asyncio.FIRST_COMPLETED
            )
            if abort_task in done and response not in done:
                invalidation = self._start_invalidation(
                    MCPTransportError("MCP stdio server terminated after cancellation"),
                    cancel_ids={request_id},
                    default_outcome="restart",
                )
                if not invalidation.final_frame and invalidation.task is not None:
                    await asyncio.shield(invalidation.task)
            return await response
        finally:
            if not abort_task.done():
                abort_task.cancel()
            await asyncio.gather(abort_task, return_exceptions=True)

    async def _write_request(
        self,
        process: asyncio.subprocess.Process,
        request: Mapping[str, object],
        response: asyncio.Future[dict[str, object]],
        request_id: int,
    ) -> None:
        try:
            async with self._write_lock:
                if process.stdin is None:
                    raise MCPTransportError("MCP stdio server closed its input")
                process.stdin.write(
                    (json.dumps(request, separators=(",", ":")) + "\n").encode()
                )
                await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            reader_error = self._reader_error
            invalidation = self._start_invalidation(
                MCPTransportError("MCP stdio server closed its input")
            )
            if invalidation.final_frame:
                return  # The buffered frame may be this request's reply.
            if invalidation.task is not None:
                await asyncio.shield(invalidation.task)
            if response.done():
                response.exception()
            raise reader_error or MCPTransportError(
                "MCP stdio server closed its input"
            ) from exc
        except asyncio.CancelledError:
            invalidation = self._start_invalidation(
                MCPTransportError("MCP stdio server terminated after cancellation"),
                cancel_ids={request_id},
                default_outcome="restart",
            )
            if not invalidation.final_frame and invalidation.task is not None:
                await asyncio.shield(invalidation.task)
            raise

    async def _notify(self, method: str, params: Mapping[str, object]) -> None:
        process = self._process
        if process is None or process.stdin is None or self._closed:
            return
        message = {"jsonrpc": "2.0", "method": method, "params": dict(params)}
        try:
            async with self._write_lock:
                process.stdin.write(
                    (json.dumps(message, separators=(",", ":")) + "\n").encode()
                )
                await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _start_invalidation(
        self,
        reason: MCPTransportError,
        *,
        limit_ids: set[int] | None = None,
        quota_ids: set[int] | None = None,
        cancel_ids: set[int] | None = None,
        report_failure: bool = True,
        default_outcome: _Outcome = "transport",
        final_frame: bool = False,
    ) -> _Invalidation:
        limit_ids = limit_ids or set()
        quota_ids = quota_ids or set()
        cancel_ids = cancel_ids or set()
        current = self._invalidation
        if current is not None:
            self._record_outcomes(current, limit_ids, quota_ids, cancel_ids)
            return current

        process = self._process
        reader_task = self._reader_task
        stderr_task = self._stderr_task
        accumulator = self._active_accumulator
        pending = self._pending
        self._process = None
        self._reader_task = None
        self._stderr_task = None
        self._active_accumulator = None
        self._pending = {}
        self._generation += 1
        outcomes = {request_id: default_outcome for request_id in pending}
        invalidation = _Invalidation(
            self._generation - 1,
            process,
            reader_task,
            stderr_task,
            accumulator,
            pending,
            outcomes,
            report_failure,
            reason,
            asyncio.current_task(),
            final_frame=final_frame,
        )
        self._invalidation = invalidation
        self._record_outcomes(invalidation, limit_ids, quota_ids, cancel_ids)
        invalidation.task = asyncio.create_task(self._finish_invalidation(invalidation))
        return invalidation

    def _outcome_values(
        self, outcome: _Outcome, tool_name: str | None
    ) -> tuple[StructuredToolResult | None, BaseException | None]:
        if outcome == "limit":
            result = self._limit_result(tool_name) if tool_name is not None else None
            return result, _StdioCallLimit()
        if outcome == "quota":
            result = (
                make_error_result(
                    f"MCP tool {self.config.name}__{tool_name} could not buffer "
                    "the response because the session spill budget is full"
                )
                if tool_name is not None
                else None
            )
            return result, _StdioSpillQuota()
        if outcome == "deadline":
            return None, None
        if outcome == "canceled":
            return canceled_result() if tool_name is not None else None, MCPCanceled()
        if outcome == "restart":
            result = self._restart_result() if tool_name is not None else None
            return result, _StdioRestart()
        return None, None

    def _record_outcomes(
        self,
        invalidation: _Invalidation,
        limit_ids: set[int],
        quota_ids: set[int],
        cancel_ids: set[int],
        deadline_ids: set[int] | None = None,
    ) -> None:
        for request_id in limit_ids:
            if request_id in invalidation.pending:
                invalidation.outcomes[request_id] = "limit"
        for request_id in quota_ids:
            if request_id in invalidation.pending:
                invalidation.outcomes[request_id] = "quota"
        for request_id in cancel_ids:
            if request_id in invalidation.pending:
                invalidation.outcomes[request_id] = "canceled"
        for request_id in deadline_ids or ():
            if request_id in invalidation.pending:
                invalidation.outcomes[request_id] = "deadline"
        # A held final parse cannot delay a caller's cancellation or deadline.
        if invalidation.final_frame and (cancel_ids or deadline_ids):
            for request_id in cancel_ids | (deadline_ids or set()):
                self._resolve_invalidation(invalidation, request_id)
            invalidation.abandon_unneeded_tail()

    async def _finish_invalidation(self, invalidation: _Invalidation) -> None:
        reader_tasks = [
            task
            for task in (invalidation.reader_task,)
            if task is not None and task is not invalidation.initiator
        ]
        stderr_task = invalidation.stderr_task
        if stderr_task is invalidation.initiator:
            stderr_task = None
        try:
            if invalidation.process is not None:
                await _kill_and_reap(invalidation.process, reader_tasks)
            elif reader_tasks:
                for task in reader_tasks:
                    task.cancel()
                await asyncio.gather(*reader_tasks, return_exceptions=True)
            if stderr_task is not None:
                await stderr_task
        finally:
            invalidation.transport_stopped.set()
            try:
                if invalidation.final_frame and invalidation.reader_task is not None:
                    await asyncio.gather(invalidation.reader_task, return_exceptions=True)
                if invalidation.accumulator is not None:
                    await invalidation.accumulator.close()
                self._settle_invalidation(invalidation)
            finally:
                if self._closed and self._owns_spill_store:
                    await asyncio.to_thread(self._spill_store.close)

    def _resolve_invalidation(self, invalidation: _Invalidation, request_id: int) -> None:
        pending = invalidation.pending.get(request_id)
        if pending is None or pending.future.done():
            return
        outcome = invalidation.outcomes[request_id]
        if outcome == "deadline":
            pending.future.cancel()
        else:
            _, error = self._outcome_values(outcome, pending.tool_name)
            pending.future.set_exception(error or invalidation.reason)

    def _settle_invalidation(self, invalidation: _Invalidation) -> None:
        for request_id in invalidation.pending:
            self._resolve_invalidation(invalidation, request_id)
        if self._reader_error is None:
            self._reader_error = invalidation.reason
        if invalidation.report_failure:
            self._report_failure(invalidation.reason)

    async def _read_messages(
        self, stream: asyncio.StreamReader, generation: int | None = None
    ) -> AsyncIterator[_Frame]:
        """Yield bounded frames with pending-at-arrival byte ownership."""

        generation = self._generation if generation is None else generation
        envelope = MCPCallEnvelope(self._limits, self._spill_store)
        frame = _Frame()
        self._active_accumulator = envelope
        try:
            while chunk := await stream.read(65_536):
                pending_at_arrival = tuple(self._pending)
                remaining = chunk
                while remaining:
                    separator = remaining.find(b"\n")
                    if separator < 0:
                        part = remaining
                        remaining = b""
                    else:
                        part = remaining[: separator + 1]
                        remaining = remaining[separator + 1 :]
                    append_result = await _append_frame_part(
                        envelope, frame, part, pending_at_arrival
                    )
                    if isinstance(append_result, _FrameInvalidation):
                        invalidation = self._start_invalidation(
                            MCPTransportError("MCP stdio response exceeded its bounds"),
                            limit_ids=append_result.limit_ids,
                            quota_ids=append_result.quota_ids,
                            default_outcome="restart",
                        )
                        if invalidation.task is not None:
                            await asyncio.shield(invalidation.task)
                        return
                    frame = append_result
                    if separator < 0:
                        break
                    frame.value = await self._finish_frame(envelope)
                    if not await self._finish_read_frame(frame):
                        return
                    yield frame
                    if generation != self._generation:
                        return
                    envelope = MCPCallEnvelope(self._limits, self._spill_store)
                    frame = _Frame()
                    self._active_accumulator = envelope
            if frame.total_bytes and generation == self._generation:
                process = self._process
                if process is not None and any(
                    not call.future.done() for call in self._pending.values()
                ):
                    await self._deliver_final_frame(process, frame, envelope)
                else:
                    # With no reply to preserve, keep normal EOF diagnostics.
                    frame.value = await self._finish_frame(envelope)
                    if await self._finish_read_frame(frame):
                        yield frame
        finally:
            if self._active_accumulator is envelope:
                self._active_accumulator = None
            await envelope.close()

    async def _finish_frame(self, envelope: MCPCallEnvelope) -> object:
        try:
            return await envelope.finish_json()
        except json.JSONDecodeError as exc:
            return _MalformedMessage(MCPProtocolError(f"invalid MCP JSON: {exc.msg}"))

    async def _deliver_final_frame(
        self, process: asyncio.subprocess.Process, frame: _Frame, envelope: MCPCallEnvelope
    ) -> None:
        invalidation = self._start_invalidation(
            MCPTransportError(f"MCP stdio server exited with code {process.returncode}"),
            final_frame=True,
        )
        # EOF has detached this generation. Only its reader can still publish to it.
        try:
            frame.value = await self._finish_frame(envelope)
            overflow = self._charge_frame(frame, invalidation.pending)
            if overflow:
                for request_id, outcome in invalidation.outcomes.items():
                    if outcome == "transport":
                        invalidation.outcomes[request_id] = "restart"
                self._record_outcomes(invalidation, overflow, set(), set())
            else:
                self._publish_frame(frame, invalidation.pending)
        except Exception as exc:  # noqa: BLE001 - finish retiring the generation on read failure
            invalidation.reason = MCPTransportError(f"MCP stdio reader failed: {exc}")

    async def _finish_read_frame(self, frame: _Frame) -> bool:
        overflow = self._charge_frame(frame, self._pending)
        if not overflow:
            return True
        invalidation = self._start_invalidation(
            MCPTransportError("MCP stdio call exceeded its response limit"),
            limit_ids=overflow,
            default_outcome="restart",
        )
        if invalidation.task is not None:
            await asyncio.shield(invalidation.task)
        return False

    async def _drain_stderr(
        self,
        stream: asyncio.StreamReader,
        log: RotatingStderrLog,
        generation: int,
    ) -> None:
        try:
            await log.drain(stream)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - log failure is transport failure
            if generation == self._generation:
                invalidation = self._start_invalidation(
                    MCPTransportError(f"MCP stderr log {log.path} failed: {exc}")
                )
                if invalidation.task is not None:
                    await asyncio.shield(invalidation.task)

    async def _read_stdout(self, generation: int | None = None) -> None:
        generation = self._generation if generation is None else generation
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            async for frame in self._read_messages(process.stdout, generation):
                if generation != self._generation:
                    return
                self._publish_frame(frame, self._pending)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reader failure is transport failure
            if generation == self._generation:
                invalidation = self._start_invalidation(
                    MCPTransportError(f"MCP stdio reader failed: {exc}")
                )
                if invalidation.task is not None:
                    await asyncio.shield(invalidation.task)
        finally:
            if generation == self._generation and self._process is process:
                invalidation = self._start_invalidation(
                    MCPTransportError(
                        f"MCP stdio server exited with code {process.returncode}"
                    )
                )
                if invalidation.task is not None:
                    await asyncio.shield(invalidation.task)

    def _publish_frame(self, frame: _Frame, pending: dict[int, _PendingCall]) -> None:
        value = frame.value
        if isinstance(value, _MalformedMessage):
            self._fail_pending(value.error, pending)
            return
        if type(value) is not dict:
            self._fail_pending(
                MCPProtocolError("MCP message must be an object"), pending
            )
            return
        response_id = value.get("id")
        if type(response_id) is int and response_id in pending:
            future = pending[response_id].future
            if not future.done():
                future.set_result(value)
        elif type(value.get("method")) is str:
            method = value["method"]
            logger.debug("MCP %s notification: %s", self.config.name, method)
            if self._notification_sink is not None:
                self._notification_sink(method)

    def _charge_frame(
        self, frame: _Frame, pending_calls: dict[int, _PendingCall]
    ) -> set[int]:
        value = frame.value
        owner = value.get("id") if type(value) is dict else None
        if type(owner) is int and owner in pending_calls:
            pending = pending_calls[owner]
            pending.wire_bytes += frame.bytes_by_pending_id.get(owner, 0)
            return (
                {owner} if pending.wire_bytes > self._limits.max_wire_bytes else set()
            )
        overflow: set[int] = set()
        for request_id, byte_count in frame.bytes_by_pending_id.items():
            pending = pending_calls.get(request_id)
            if pending is None:
                continue
            pending.wire_bytes += byte_count
            if pending.wire_bytes > self._limits.max_wire_bytes:
                overflow.add(request_id)
        return overflow

    def _fail_pending(self, error: BaseException, calls: dict[int, _PendingCall]) -> None:
        if self._reader_error is None:
            self._reader_error = error
        for pending in calls.values():
            if not pending.future.done():
                pending.future.set_exception(error)


__all__ = ["StdioMCPClient"]


def _error_text(error: BaseException) -> str:
    try:
        return str(error).strip() or type(error).__name__
    except Exception:  # noqa: BLE001 - error reporting must not mask the failure
        return type(error).__name__
