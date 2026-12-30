"""Line-delimited JSON-RPC MCP transport."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

from ..core.abort import AbortSignal
from ..core.process_env import subprocess_env
from ..protocol.types import StructuredToolResult
from ..runtime.cleanup import CloseOnce, DeferredCancellation
from ..tools._spill import SpillStore
from .blocking_io import mcp_blocking_io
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
from .forms import FORM_OPERATION, FormConnection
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
    wire_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _FrameInvalidation:
    limit_ids: set[int] | None = None
    quota_ids: set[int] | None = None


async def _append_frame_part(
    envelope: MCPCallEnvelope, frame: _Frame, part: bytes
) -> _Frame | _FrameInvalidation:
    try:
        await envelope.append(part)
    except MCPWireLimitError:
        return _FrameInvalidation(limit_ids=set(frame.bytes_by_pending_id))
    except MCPTransientQuotaError:
        return _FrameInvalidation(quota_ids=set(frame.bytes_by_pending_id))
    return frame


_Outcome = Literal[
    "limit", "quota", "deadline", "restart", "canceled", "transport"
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
    closing: bool
    reason: MCPTransportError
    # None means normal retirement; a set grants the old stdout reader its EOF tail.
    final_ids: set[int] | None
    # Malformed frames' spill disposals, handed off so the reader keeps reading.
    disposals: set[asyncio.Task[None]]
    task: asyncio.Task[None] | None = None


class _StdioCallLimit(MCPTransportError):
    pass


class _StdioSpillQuota(MCPTransportError):
    pass


class _StdioRestart(MCPTransportError):
    pass


_OUTCOME_ERRORS = {
    "limit": _StdioCallLimit, "quota": _StdioSpillQuota,
    "canceled": MCPCanceled, "restart": _StdioRestart,
}


def _signal_group(process: asyncio.subprocess.Process, signal_number: int) -> None:
    try:
        os.killpg(process.pid, signal_number)
    except ProcessLookupError:
        pass
    except OSError:
        if process.returncode is None:
            process.kill()


async def _kill_and_reap(process: asyncio.subprocess.Process) -> None:
    cancellation = DeferredCancellation()
    grace_cancel = None
    # A descendant that calls setsid creates a new session and can escape this group.
    _signal_group(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(asyncio.shield(process.wait()), timeout=0.1)
    except TimeoutError:
        pass
    except asyncio.CancelledError as exc:
        grace_cancel = exc
    _signal_group(process, signal.SIGKILL)
    # A descendant outside the process group can keep the parent's pipes open.
    if process.stdin is not None and not process.stdin.is_closing():
        process.stdin.transport.abort()
    # The retiring reader owns stdout, including any eligible final reply.
    pipe = process._transport.get_pipe_transport(2)
    if pipe is not None and not pipe.is_closing():
        pipe.close()
    if process.returncode is None:
        await cancellation.finish(process.wait())
    if grace_cancel is not None:
        raise grace_cancel
    if cancellation.cancelled:
        raise asyncio.CancelledError


def _cancel_reader(task: asyncio.Task[None] | None) -> None:
    if task is not None and not task.done() and not task.cancelling():
        task.cancel()


def _close_stdout(process: asyncio.subprocess.Process | None) -> None:
    """Stop reading; the reader still drains bytes already buffered, then sees EOF."""
    pipe = process._transport.get_pipe_transport(1) if process is not None else None
    if pipe is not None and not pipe.is_closing():
        pipe.close()


def _observe_failure(future: asyncio.Future[object]) -> None:
    if not future.cancelled():
        future.exception()


def _report_close_failure(error: BaseException) -> None:
    logger.error("MCP stdio client close failed", exc_info=(type(error), error, error.__traceback__))


def _log_disposal_failure(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning("MCP stdio spill disposal failed", exc_info=error)


class _ExitProtocol(asyncio.subprocess.SubprocessStreamProtocol):
    """Stream protocol that reports direct child exit as soon as the watcher sees it.

    Process.wait() on Python 3.12 and a paused stdout pipe both wait for pipe
    EOF, which a held reader never reads.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(limit=2**16, loop=loop)  # asyncio's default stream limit
        self.exited: asyncio.Future[None] = loop.create_future()

    def process_exited(self) -> None:
        super().process_exited()
        if not self.exited.done():
            self.exited.set_result(None)


async def _create_process(
    program: str, *args: str, **kwargs: object
) -> tuple[asyncio.subprocess.Process, asyncio.Future[None]]:
    loop = asyncio.get_running_loop()
    protocol = _ExitProtocol(loop)
    transport, _ = await loop.subprocess_exec(lambda: protocol, program, *args, **kwargs)
    return asyncio.subprocess.Process(transport, protocol, loop), protocol.exited


class StdioMCPClient(MCPClient):
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        spill_store: SpillStore | None = None,
        limits: MCPCallLimits | None = None,
        capture_stderr: bool = True,
        form_enabled: bool = False,
    ) -> None:
        self.config = config
        self._capture_stderr = capture_stderr and not form_enabled
        self._form_enabled = form_enabled
        self._forms = FormConnection(False, self._retire_form_generation)
        self.protocol_version: str | None = None
        self.capabilities: dict[str, object] | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, _PendingCall] = {}
        self._reader_error: BaseException | None = None
        self._close_task: CloseOnce | None = None
        self._spawn_lock = asyncio.Lock()
        self._failure_sink: Callable[[str], None] | None = None
        self._notification_sink: Callable[[str], None] | None = None
        self._spill_store = spill_store or SpillStore()
        self._owns_spill_store = spill_store is None
        self._limits = limits or MCPCallLimits()
        if spill_store is None or limits is not None:
            self._spill_store.configure_transient_limit(self._limits.max_wire_bytes)
        self._generation = 0
        self._active_accumulator: MCPCallEnvelope | None = None
        self._disposals: set[asyncio.Task[None]] = set()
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
        # Close takes the spawn lock, so executor work runs before it is held.
        env = await asyncio.to_thread(subprocess_env, self.config.env)
        stderr_log = await self._open_stderr_log() if self._capture_stderr else None
        try:
            async with self._spawn_lock:
                if self._close_task is not None:
                    raise MCPTransportError("MCP stdio server is closed")
                if self._process is not None:
                    return
                if self._invalidation is not None:
                    await asyncio.shield(self._invalidation.task)
                    if self._close_task is not None:
                        raise MCPTransportError("MCP stdio server is closed")
                    self._invalidation = None
                log, stderr_log = stderr_log, None
                await self._spawn(env, log)
        finally:
            if stderr_log is not None:
                await stderr_log.close()
        try:
            result = await self._request("initialize", initialize_params(elicitation=self._form_enabled))
            protocol_version = result.get("protocolVersion")
            if type(protocol_version) is not str or not protocol_version:
                raise MCPProtocolError(
                    "MCP initialize response omitted protocolVersion"
                )
            self.protocol_version = protocol_version
            self._forms.enabled = self._form_enabled and protocol_version == "2025-06-18"
            capabilities = result.get("capabilities")
            self.capabilities = (
                dict(capabilities) if type(capabilities) is dict else None
            )
            await self._notify("notifications/initialized", {})
        except BaseException:
            await self.close()
            raise

    async def _spawn(
        self, env: dict[str, str], stderr_log: RotatingStderrLog | None
    ) -> None:
        """Spawn with no executor work: close waits for this under the spawn lock."""
        self._reader_error = None
        self._forms = FormConnection(False, self._retire_form_generation)
        try:
            process, exited = await _create_process(
                self.config.command,
                *self.config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE if stderr_log is not None else asyncio.subprocess.DEVNULL,
                env=env,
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
                await asyncio.shield(self._retire_generation(
                    MCPTransportError("MCP stdio server stderr pipe was not created")
                ))
                raise MCPTransportError("MCP stdio server stderr pipe was not created")
            self._stderr_task = asyncio.create_task(
                self._drain_stderr(process.stderr, stderr_log, generation)
            )
        self._reader_task = asyncio.create_task(self._read_stdout(generation, exited))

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
        operation = FORM_OPERATION.get()
        if operation is not None and operation.delivery_unknown:
            return make_error_result("MCP form answer delivery is unknown; it was not retried")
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
        """Record the caller's deadline before its cancellation can remove it."""
        pending = self._invalidation.pending if self._invalidation else self._pending
        outcomes: dict[int, _Outcome] = {
            key: "deadline" for key, call in pending.items() if call.owner is owner
        }
        if outcomes:
            self._retire_generation(
                MCPTransportError("MCP stdio server terminated after a call deadline"),
                outcomes=outcomes,
                default="restart",
            )

    async def close(self) -> None:
        if self._close_task is None:
            self._close_task = CloseOnce(self._dispose_client(), _report_close_failure)
        await self._close_task.wait(finish_before_cancel=False)

    async def _dispose_client(self) -> None:
        # A close racing spawn cannot miss the process that spawn hands over.
        async with self._spawn_lock:
            retirement = self._retire_generation(
                MCPTransportError("MCP stdio server closed"), closing=True
            )
        try:
            await retirement
        finally:
            if self._owns_spill_store:
                await mcp_blocking_io(self._spill_store.close)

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
        if self._close_task is not None:
            raise MCPTransportError("MCP stdio server is closed")
        self._next_id += 1
        request_id = self._next_id
        response = asyncio.get_running_loop().create_future()
        owner = asyncio.current_task()
        pending = self._pending
        pending[request_id] = _PendingCall(response, owner)
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": traced_params(method, params, request_id, self.protocol_version),
        }
        forms = self._forms
        operation = FORM_OPERATION.get() if method == "tools/call" else None
        delivered_result = False
        try:
            await self._write_request(
                process, request, before_write=lambda: forms.sent(request_id, operation)
            )
            if abort_signal is None:
                raw_response = await asyncio.shield(response)
            else:
                raw_response = await self._wait_for_response(
                    response, abort_signal, request_id
                )
            delivered_result = True
            return parse_rpc_response(raw_response, request_id,
                                      private=operation is not None and operation.contaminated)
        except asyncio.CancelledError:
            self._cancel_call(request_id)
            raise
        finally:
            forms.ended(request_id, delivered_result=delivered_result)
            pending.pop(request_id, None)
            if response.done():
                _observe_failure(response)
            else:
                response.cancel()
            retired = self._invalidation
            if retired is not None and retired.pending is pending:
                retired.outcomes.pop(request_id, None)
                self._leave_final_reply(retired, {request_id})

    def _cancel_call(self, request_id: int) -> None:
        retired = self._invalidation
        pending = retired.pending if retired is not None else self._pending
        if request_id in pending:
            self._retire_generation(
                MCPTransportError("MCP stdio server terminated after cancellation"),
                outcomes={request_id: "canceled"},
                default="restart",
            )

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
                self._cancel_call(request_id)
                # An unrelated caller can still be waiting for the detached tail.
                if self._invalidation is not None and self._invalidation.final_ids:
                    raise MCPCanceled()
            return await asyncio.shield(response)
        finally:
            if not abort_task.done():
                abort_task.cancel()
            await asyncio.gather(abort_task, return_exceptions=True)

    async def _write_request(
        self,
        process: asyncio.subprocess.Process,
        request: Mapping[str, object],
        *, before_write: Callable[[], None] | None = None,
    ) -> None:
        try:
            async with self._write_lock:
                if process is not self._process or process.stdin is None:
                    return
                if before_write is not None:
                    before_write()
                process.stdin.write(
                    (json.dumps(request, separators=(",", ":")) + "\n").encode()
                )
                await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            if process is self._process:
                self._retire_generation(MCPTransportError("MCP stdio server closed its input"))

    async def _notify(self, method: str, params: Mapping[str, object]) -> None:
        process = self._process
        if process is None or process.stdin is None or self._close_task is not None:
            return
        message = {"jsonrpc": "2.0", "method": method, "params": dict(params)}
        await self._write_request(process, message)

    def _retire_form_generation(self) -> None:
        self._retire_generation(MCPTransportError("MCP form request lane exceeded its limits or lost delivery"))

    def _retire_generation(
        self,
        reason: MCPTransportError,
        *,
        outcomes: Mapping[int, _Outcome] | None = None,
        default: _Outcome = "transport",
        closing: bool = False,
        final_ids: Iterable[int] | None = None,
    ) -> asyncio.Task[None]:
        retired = self._invalidation
        if retired is None:
            self._forms.close()
            retired = _Invalidation(
                self._generation, self._process, self._reader_task, self._stderr_task,
                self._active_accumulator, self._pending,
                dict.fromkeys(self._pending, default), closing, reason,
                {
                    key for key in final_ids
                    if key in self._pending and not self._pending[key].future.done()
                } if final_ids is not None else None,
                self._disposals,
            )
            self._invalidation = retired
            self._process = self._reader_task = self._stderr_task = None
            self._active_accumulator = None
            self._pending = {}
            self._disposals = set()
            self._generation += 1
            retired.task = asyncio.create_task(self._finish_retirement(retired))
            retired.task.add_done_callback(_observe_failure)
        for key, outcome in (outcomes or {}).items():
            if key in retired.outcomes and retired.outcomes[key] != "deadline":
                retired.outcomes[key] = outcome
        # Close keeps an eligible final reply; a tail nobody waits for is only diagnostics.
        if closing:
            _close_stdout(retired.process)
            if retired.final_ids is not None and not retired.final_ids:
                _cancel_reader(retired.reader_task)
        if outcomes:
            self._leave_final_reply(retired, outcomes.keys())
        assert retired.task is not None
        return retired.task

    @staticmethod
    def _leave_final_reply(retired: _Invalidation, ids: Iterable[int]) -> None:
        if retired.final_ids:
            retired.final_ids.difference_update(ids)
            if not retired.final_ids:
                _cancel_reader(retired.reader_task)

    def _settle_retirement(self, retired: _Invalidation) -> None:
        self._settle_calls(retired)
        if self._reader_error is None:
            self._reader_error = retired.reason
        if not retired.closing:
            self._report_failure(retired.reason)

    @staticmethod
    def _settle_calls(retired: _Invalidation, keep: Iterable[int] = ()) -> None:
        for key, call in retired.pending.items():
            if call.future.done() or key in keep:
                continue
            outcome = retired.outcomes[key]
            if outcome == "deadline":
                call.future.cancel()
            else:
                error_type = _OUTCOME_ERRORS.get(outcome)
                call.future.set_exception(error_type() if error_type else retired.reason)

    async def _finish_retirement(self, retired: _Invalidation) -> None:
        reader = retired.reader_task
        if retired.final_ids is None:
            _cancel_reader(reader)
        try:
            if not retired.final_ids:
                _close_stdout(retired.process)
            # An eligible reader drains to EOF what the dead child already wrote.
            if retired.process is not None:
                await _kill_and_reap(retired.process)
            if retired.final_ids is not None and reader is not None:
                # The old reader still owns the eligible final reply; nobody else waits for it.
                self._settle_calls(retired, keep=set(retired.final_ids))
                await asyncio.gather(reader, return_exceptions=True)
        finally:
            # Settle before joining spill work: a held job must not hold callers.
            self._settle_retirement(retired)
            _close_stdout(retired.process)
            tasks = [task for task in (reader, retired.stderr_task) if task is not None]
            await asyncio.gather(*tasks, *retired.disposals, return_exceptions=True)
            if retired.accumulator is not None:
                await retired.accumulator.close()

    async def _read_messages(
        self, stream: asyncio.StreamReader, generation: int, exited: asyncio.Future[None]
    ) -> AsyncIterator[_Frame]:
        """Yield bounded frames with pending-at-arrival byte ownership."""

        envelope = MCPCallEnvelope(self._limits, self._spill_store, join_spill=True)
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
                    frame.record(len(part), pending_at_arrival)
                    append_result = await self._spill_work(
                        frame, _append_frame_part(envelope, frame, part),
                        generation, exited,
                    )
                    if isinstance(append_result, _FrameInvalidation):
                        self._retire_generation(
                            MCPTransportError("MCP stdio response exceeded its bounds"),
                            outcomes=dict.fromkeys(append_result.limit_ids or (), "limit")
                            | dict.fromkeys(append_result.quota_ids or (), "quota"),
                            default="restart",
                        )
                        return
                    frame = append_result
                    if separator < 0:
                        break
                    frame.value = await self._spill_work(
                        frame, self._finish_frame(envelope, self._parse_pool(frame)),
                        generation, exited,
                    )
                    if not self._finish_read_frame(frame, self._pending):
                        return
                    yield frame
                    if generation != self._generation:
                        return
                    if type(frame.value) is dict:
                        await self._spill_work(
                            frame, envelope.close(), generation, exited, published=True
                        )
                    else:
                        self._hand_off_disposal(envelope)
                    envelope = MCPCallEnvelope(self._limits, self._spill_store, join_spill=True)
                    frame = _Frame()
                    self._active_accumulator = envelope
            if frame.total_bytes and generation == self._generation:
                assert self._process is not None
                self._retire_generation(self._eof_reason(self._process), final_ids=self._pending)
                retired = self._invalidation
                assert retired is not None
                # Close joins this parse, so it cannot wait on the default executor.
                frame.value = await self._finish_frame(envelope, mcp_blocking_io)
                if self._finish_read_frame(frame, retired.pending):
                    yield frame
        finally:
            if self._active_accumulator is envelope:
                self._active_accumulator = None
            await envelope.close()

    def _parse_pool(
        self, frame: _Frame
    ) -> Callable[[Callable[[], object]], Awaitable[object]]:
        # Close can join a spilled parse (exit-eligible reply), so it avoids the default executor.
        return mcp_blocking_io if self._spilled(frame) else asyncio.to_thread

    def _spilled(self, frame: _Frame) -> bool:
        return frame.total_bytes > self._limits.spill_after_bytes

    async def _spill_work[T](
        self,
        frame: _Frame,
        work: Awaitable[T],
        generation: int,
        exited: asyncio.Future[None],
        *,
        published: bool = False,
    ) -> T:
        """Await one spill job; a child exit while it is held retires the generation now.

        The pipe EOF stays unread behind a held job (above the stream high-water mark
        reads pause), so the direct child exit is the signal. Until the frame is
        published, callers it is charged to stay eligible for it, as for an EOF tail:
        the reader may finish it from bytes already buffered. Everyone else settles
        at once.
        """
        if not self._spilled(frame):
            return await work
        active = True

        def child_exited(_exited: object) -> None:
            if not active or generation != self._generation or self._process is None:
                return
            eligible = [
                key for key in frame.bytes_by_pending_id
                if key in self._pending and not self._pending[key].future.done()
            ] if not published else []
            self._retire_generation(
                self._eof_reason(self._process), final_ids=eligible or None
            )

        if exited.done():
            child_exited(exited)
        else:
            exited.add_done_callback(child_exited)
        try:
            return await work
        finally:
            active = False
            exited.remove_done_callback(child_exited)

    def _hand_off_disposal(self, envelope: MCPCallEnvelope) -> None:
        """A rejected frame's disposal runs beside the reader; retirement joins it."""
        task = asyncio.create_task(envelope.close())
        self._disposals.add(task)
        task.add_done_callback(self._disposals.discard)
        task.add_done_callback(_log_disposal_failure)

    async def _finish_frame(
        self,
        envelope: MCPCallEnvelope,
        run_blocking: Callable[[Callable[[], object]], Awaitable[object]] = asyncio.to_thread,
    ) -> object:
        try:
            return await envelope.finish_json(run_blocking)
        except (ValueError, RecursionError):
            return _MalformedMessage(MCPProtocolError("invalid MCP JSON"))

    def _finish_read_frame(self, frame: _Frame, pending: dict[int, _PendingCall]) -> bool:
        overflow = self._charge_frame(frame, pending)
        if not overflow:
            return True
        self._retire_generation(
            MCPTransportError("MCP stdio call exceeded its response limit"),
            outcomes=dict.fromkeys(overflow, "limit"),
            default="restart",
        )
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
                self._retire_generation(
                    MCPTransportError(f"MCP stderr log {log.path} failed: {exc}")
                )

    async def _read_stdout(self, generation: int, exited: asyncio.Future[None]) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            async with aclosing(self._read_messages(process.stdout, generation, exited)) as frames:
                async for frame in frames:
                    if generation == self._generation:
                        if not self._forms.dispatch(
                            frame.value, partial(self._write_request, process),
                            parent=self._forms.stdio_owner(), wire_bytes=frame.total_bytes,
                        ):
                            self._publish_frame(frame, self._pending)
                    else:
                        retired = self._invalidation
                        if retired is not None and retired.generation == generation:
                            self._publish_final_frame(frame, retired)
                        return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reader failure is transport failure
            if generation == self._generation:
                self._retire_generation(MCPTransportError(f"MCP stdio reader failed: {exc}"))
        finally:
            if generation == self._generation:
                self._retire_generation(self._eof_reason(process))

    @staticmethod
    def _eof_reason(process: asyncio.subprocess.Process) -> MCPTransportError:
        return MCPTransportError(f"MCP stdio server exited with code {process.returncode}")

    def _publish_final_frame(self, frame: _Frame, retired: _Invalidation) -> None:
        eligible = retired.final_ids
        if eligible is None:
            return
        self._publish_frame(frame, retired.pending, eligible=eligible)
        eligible.clear()
        # The final frame is out; its disposal must not hold the callers it did not answer.
        self._settle_calls(retired)

    def _publish_frame(
        self,
        frame: _Frame,
        pending: dict[int, _PendingCall],
        *,
        eligible: set[int] | None = None,
    ) -> None:
        value = frame.value
        if isinstance(value, _MalformedMessage):
            self._fail_pending(value.error, pending, eligible)
        elif type(value) is not dict:
            self._fail_pending(MCPProtocolError("MCP message must be an object"), pending, eligible)
        else:
            key = value.get("id")
            if "method" not in value and type(key) is int and key in pending and (eligible is None or key in eligible):
                future = pending[key].future
                if not future.done():
                    self._forms.ended(key, delivered_result=True)
                    future.set_result(value)
            elif eligible is None and "id" not in value and type(value.get("method")) is str:
                method = value["method"]
                if self._notification_sink is not None:
                    self._notification_sink(method)

    def _charge_frame(self, frame: _Frame, pending_calls: dict[int, _PendingCall]) -> set[int]:
        value = frame.value
        owner = value.get("id") if type(value) is dict else None
        if type(frame.value) is dict and "method" not in frame.value and type(owner) is int and owner in pending_calls:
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

    def _fail_pending(
        self, error: BaseException, pending: dict[int, _PendingCall], eligible: set[int] | None
    ) -> None:
        if self._reader_error is None:
            self._reader_error = error
        for key in pending if eligible is None else eligible:
            future = pending[key].future
            if not future.done():
                future.set_exception(error)


__all__ = ["StdioMCPClient"]


def _error_text(error: BaseException) -> str:
    try:
        return str(error).strip() or type(error).__name__
    except Exception:  # noqa: BLE001 - error reporting must not mask the failure
        return type(error).__name__
