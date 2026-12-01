"""Line-delimited JSON-RPC MCP transport."""

from __future__ import annotations

import asyncio
import json
import logging
import signal
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

from ..core.abort import AbortSignal
from ..core.process_env import subprocess_env
from ..protocol.types import StructuredToolResult
from ..tools._shared.background_spawn import _signal_group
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
    abort_signal: AbortSignal | None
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
    "limit", "quota", "deadline", "restart", "canceled", "transport"
]


_STOP_BUDGET = 2.5
_START_BUDGET = 10.0


async def _join(work: asyncio.Future, deadline: float) -> bool:
    if not work.done():
        done, _ = await asyncio.wait(
            (work,), timeout=max(0, deadline - asyncio.get_running_loop().time())
        )
        if not done:
            return False
    work.result()
    return True


def _observe(work: asyncio.Future) -> None:
    if not work.cancelled():
        work.exception()


class _StdioProtocol(asyncio.subprocess.SubprocessStreamProtocol):
    def __init__(self, loop: asyncio.AbstractEventLoop, stdout_lost: Callable[[BaseException | None], None]) -> None:
        super().__init__(limit=1 << 16, loop=loop)
        self.exited = loop.create_future()
        self._stdout_lost = stdout_lost

    def pipe_connection_lost(self, fd: int, exc: BaseException | None) -> None:
        super().pipe_connection_lost(fd, exc)
        if fd == 1:
            self._stdout_lost(exc)

    def process_exited(self) -> None:
        self.exited.set_result(None)
        super().process_exited()


class _StdioProcess(asyncio.subprocess.Process):
    def __init__(self, transport, protocol: _StdioProtocol, loop) -> None:
        super().__init__(transport, protocol, loop)
        self.transport = transport
        self.exited = protocol.exited


@dataclass(slots=True, eq=False)
class _Generation:
    ready: asyncio.Future[None]
    transport_stopped: asyncio.Future[bool]
    stopping: asyncio.Future[None]
    start_deadline: float
    setup: asyncio.Task[None] | None = None
    settlement: asyncio.Task[None] | None = None
    stop_deadline: float = 0
    final_frame: asyncio.Future[None] | None = None
    waiters: int = 0
    accepted: bool = False
    process: _StdioProcess | None = None
    log: RotatingStderrLog | None = None
    reader: asyncio.Task[None] | None = None
    stderr: asyncio.Task[None] | None = None
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    protocol_version: str | None = None
    capabilities: dict[str, object] | None = None
    pending: dict[int, _PendingCall] = field(default_factory=dict)
    outcomes: dict[int, _Outcome] = field(default_factory=dict)
    reason: MCPTransportError | None = None
    timed_out: bool = False
    report_failure: bool = False


class _Stopped(MCPTransportError):
    """A transport failure already reported by its generation."""


class _StoppedProtocol(MCPProtocolError):
    """A final malformed frame; the generation reports its stop separately."""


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
        self._next_id = 0
        self._closed = False
        self._failure_sink: Callable[[str], None] | None = None
        self._notification_sink: Callable[[str], None] | None = None
        self._spill_store = spill_store or SpillStore()
        self._owns_spill_store = spill_store is None
        self._limits = limits or MCPCallLimits()
        if self._owns_spill_store:
            self._spill_store.configure_transient_limit(self._limits.max_wire_bytes)
        self._current: _Generation | None = None
        self._late: _Generation | None = None
        self._terminal: asyncio.Task[None] | None = None
        self._close_deadline = 0.0

    @property
    def protocol_version(self) -> str | None:
        g = self._current
        return g.protocol_version if g is not None and not g.stopping.done() else None

    @property
    def capabilities(self) -> dict[str, object] | None:
        g = self._current
        return g.capabilities if g is not None and not g.stopping.done() else None

    def set_failure_sink(self, sink: Callable[[str], None] | None) -> None:
        self._failure_sink = sink

    def set_notification_sink(self, sink: Callable[[str], None] | None) -> None:
        self._notification_sink = sink

    def _report_failure(self, error: BaseException) -> None:
        if self._failure_sink is not None:
            try:
                self._failure_sink(_error_text(error))
            except Exception:  # noqa: BLE001 - sinks cannot interrupt settlement
                self._cleanup_failed("failure sink")

    async def _open_stderr_log(self) -> RotatingStderrLog:
        log_path = mcp_log_path(self.config.name)
        try:
            return await RotatingStderrLog.prepare(log_path)
        except OSError as exc:
            raise MCPTransportError(f"Could not open MCP stderr log {log_path}: {exc}") from exc

    async def connect(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if self._closed:
                raise MCPTransportError("MCP stdio server is closed")
            g = self._current
            if g is None:
                g = _Generation(
                    loop.create_future(), loop.create_future(), loop.create_future(),
                    loop.time() + _START_BUDGET,
                )
                g.ready.add_done_callback(_observe)
                self._current = g
                g.setup = asyncio.create_task(self._start(g))
                break
            if not g.stopping.done():
                break
            if not await _join(g.transport_stopped, g.stop_deadline):
                self._warn_late(g)
            if self._current is not g:
                continue
            if self._closed:
                raise MCPTransportError("MCP stdio server is closed")
            if not g.transport_stopped.done() or not g.transport_stopped.result():
                raise MCPTransportError("MCP stdio transport is still stopping; retry")
            if self._late is not None:
                await self._join_stop(self._late)
                if self._current is not g or self._closed:
                    continue
                if self._late is not None:
                    raise MCPTransportError("MCP stdio cleanup is still running; retry")
            if g.settlement is not None and not g.settlement.done():
                self._late = g
            self._current = None
        g.waiters += 1
        try:
            if not await _join(g.ready, g.start_deadline):
                error = MCPTransportError("MCP stdio startup timed out")
                self._stop(g, error)
                raise error
            self._check_live(g)
            g.accepted = True
        finally:
            g.waiters -= 1
            if not g.waiters and not g.accepted and not g.stopping.done():
                self._stop(g, MCPTransportError("MCP stdio startup canceled"), report=False)

    async def _start(self, g: _Generation) -> None:
        handshake = False
        try:
            if self._capture_stderr:
                g.log = await self._open_stderr_log()
                self._check_live(g)
            loop = asyncio.get_running_loop()
            transport, protocol = await loop.subprocess_exec(
                lambda: _StdioProtocol(loop, partial(self._stdout_lost, g)),
                self.config.command, *self.config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE if g.log is not None else asyncio.subprocess.DEVNULL,
                env=subprocess_env(self.config.env), start_new_session=True,
            )
            process = g.process = _StdioProcess(transport, protocol, loop)
            self._check_live(g)
            for name in ("stdin", "stdout", "stderr"):
                if (name != "stderr" or g.log is not None) and getattr(process, name) is None:
                    raise MCPTransportError(f"MCP stdio server {name} pipe was not created")
            if g.log is not None:
                g.stderr = asyncio.create_task(self._drain_stderr(g))
            g.reader = asyncio.create_task(self._read_stdout(g))
            handshake = True
            result = await self._request("initialize", initialize_params(), starting=g)
            self._check_live(g)
            version = result.get("protocolVersion")
            if type(version) is not str or not version:
                raise MCPProtocolError("MCP initialize response omitted protocolVersion")
            await self._send(g, {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
            self._check_live(g)
            caps = result.get("capabilities")
            g.protocol_version, g.capabilities = version, dict(caps) if type(caps) is dict else None
            g.ready.set_result(None)
        except Exception as exc:  # noqa: BLE001 - publish setup errors before disposal
            if not g.ready.done():
                g.ready.set_exception(exc)
            if handshake and (not g.stopping.done() or g.report_failure):
                self._closed = True
            self._stop(g, MCPTransportError("MCP stdio startup failed"), report=False)
            if self._closed:
                self._start_terminal()

    def _check_live(self, g: _Generation) -> None:
        if self._current is not g or g.stopping.done() or self._closed:
            raise g.reason or MCPTransportError("MCP stdio server is closed")

    def _stdout_lost(self, g: _Generation, exc: BaseException | None) -> None:
        if g.stopping.done():
            return
        g.final_frame = asyncio.get_running_loop().create_future()
        detail = f": {_error_text(exc)}" if exc is not None else ""
        self._stop(g, MCPTransportError(f"MCP stdio server exited or closed stdout{detail}"))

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
        except (MCPRequestError, _Stopped, _StoppedProtocol) as exc:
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
        g = self._current
        if g is None:
            return
        ids = {i for i, p in g.pending.items() if p.owner is owner and not p.future.done()}
        if ids:
            self._stop(g, MCPTransportError("MCP stdio server terminated after a call deadline"),
                       default="restart", affected=ids, outcome="deadline")

    async def close(self) -> None:
        self._closed = True
        if self._current is not None:
            self._stop(self._current, MCPTransportError("MCP stdio server closed"), report=False)
        self._start_terminal()
        if not await _join(self._terminal, self._close_deadline):
            for g in (self._current, self._late):
                if g is not None and g.settlement is not None and not g.settlement.done():
                    self._warn_late(g)

    def _start_terminal(self) -> None:
        if self._terminal is not None:
            return
        self._close_deadline = (
            self._current.stop_deadline if self._current is not None else
            asyncio.get_running_loop().time() + _STOP_BUDGET
        )
        owners = tuple(g for g in (self._current, self._late) if g is not None)
        self._terminal = asyncio.create_task(self._finish_terminal(owners))
        self._terminal.add_done_callback(_observe)

    async def _finish_terminal(self, owners: tuple[_Generation, ...]) -> None:
        for g in owners:
            if g.settlement is not None:
                await g.settlement
        if self._owns_spill_store:
            try:
                await asyncio.to_thread(self._spill_store.close)
            except Exception:  # noqa: BLE001 - disposal cannot mask the public result
                self._cleanup_failed("spill store close")

    async def _request(
        self, method: str, params: Mapping[str, object],
        abort_signal: AbortSignal | None = None, *, starting: _Generation | None = None,
    ) -> dict[str, object]:
        g = starting or self._current
        if g is None or (starting is None and g.protocol_version is None):
            raise MCPTransportError("MCP stdio server is not connected")
        self._check_live(g)
        self._next_id += 1
        request_id = self._next_id
        response = asyncio.get_running_loop().create_future()
        response.add_done_callback(_observe)
        g.pending[request_id] = _PendingCall(response, asyncio.current_task(), abort_signal)
        abort = None
        try:
            request = {
                "jsonrpc": "2.0", "id": request_id, "method": method,
                "params": traced_params(method, params, request_id, g.protocol_version),
            }
            if abort_signal is not None:
                abort = asyncio.create_task(abort_signal.wait())
            try:
                if abort_signal is None or not abort_signal.is_set():
                    await self._send(g, request, abort, abort_signal)
                if not response.done() and not g.stopping.done():
                    if abort is None:
                        await asyncio.wait((response, g.stopping), return_when=asyncio.FIRST_COMPLETED)
                    elif not abort_signal.is_set():
                        await asyncio.wait((response, g.stopping, abort), return_when=asyncio.FIRST_COMPLETED)
            except Exception as exc:  # noqa: BLE001 - writes are transport operations
                self._stop(g, MCPTransportError(f"MCP stdio server closed its input: {_error_text(exc)}"))
            if not response.done() and abort_signal is not None and abort_signal.is_set():
                self._abort(g, request_id)
            if g.stopping.done() and starting is None and (
                not response.done() or response.cancelled() or response.exception() is not None
            ):
                await self._join_stop(g)
            return parse_rpc_response(await response, request_id)
        except asyncio.CancelledError:
            if abort_signal is not None and abort_signal.is_set() and not response.done():
                self._abort(g, request_id)
            raise
        finally:
            if abort is not None:
                abort.cancel()
                abort.add_done_callback(_observe)
            if not response.done():
                response.cancel()
            g.pending.pop(request_id, None)

    def _abort(self, g: _Generation, request_id: int) -> None:
        self._stop(g, MCPTransportError("MCP stdio server terminated after cancellation"),
                   default="restart", affected={request_id}, outcome="canceled")

    async def _send(
        self, g: _Generation, request: Mapping[str, object],
        abort: asyncio.Task[None] | None = None, signal: AbortSignal | None = None,
    ) -> None:
        async def write() -> None:
            async with g.write_lock:
                self._check_live(g)
                if signal is not None and signal.is_set():
                    return
                assert g.process is not None and g.process.stdin is not None
                g.process.stdin.write((json.dumps(request, separators=(",", ":")) + "\n").encode())
                await g.process.stdin.drain()

        send = asyncio.create_task(write())
        blockers = (send, g.stopping) if abort is None else (send, g.stopping, abort)
        try:
            done, _ = await asyncio.wait(blockers, return_when=asyncio.FIRST_COMPLETED)
            if send in done and not g.stopping.done() and (abort is None or abort not in done):
                send.result()
        except asyncio.CancelledError:
            if not send.done():
                self._stop(g, MCPTransportError("MCP stdio server terminated after cancellation"),
                           default="restart")
            raise
        finally:
            send.cancel()
            send.add_done_callback(_observe)

    def _stop(
        self, g: _Generation, reason: MCPTransportError, *, report: bool = True,
        default: _Outcome = "transport", affected: set[int] | None = None,
        outcome: _Outcome = "transport",
    ) -> None:
        if not g.stopping.done():
            g.reason = _Stopped(str(reason))
            g.report_failure = report
            loop = asyncio.get_running_loop()
            g.stop_deadline = loop.time() + _STOP_BUDGET
            g.outcomes = dict.fromkeys(g.pending, default)
            g.stopping.set_result(None)
            g.settlement = asyncio.create_task(self._dispose(g))
            deadline = loop.call_at(g.stop_deadline, self._warn_late, g)
            g.settlement.add_done_callback(lambda done: (deadline.cancel(), _observe(done)))
        for i in affected or ():
            if i in g.pending and not g.pending[i].future.done():
                g.outcomes[i] = outcome

    async def _join_stop(self, g: _Generation) -> None:
        if not await _join(g.settlement, g.stop_deadline):
            self._warn_late(g)

    def _warn_late(self, g: _Generation) -> None:
        if not g.timed_out and g.settlement is not None and not g.settlement.done():
            g.timed_out = True
            stages = [name for name in ("setup", "reader", "stderr", "transport_stopped", "settlement")
                      if (work := getattr(g, name)) is not None and not work.done()]
            logger.warning("MCP %s generation %x pid %s cleanup pending: %s",
                           self.config.name, id(g), g.process.pid if g.process else None, stages)

    def _cleanup_failed(self, stage: str) -> None:
        logger.warning("MCP %s cleanup failed: %s", self.config.name, stage)

    async def _dispose(self, g: _Generation) -> None:
        # Collect same-turn aborts/deadlines before publishing the old outcomes.
        await asyncio.sleep(0)
        if not g.ready.done() and (g.reader is None or not g.report_failure):
            g.ready.set_exception(g.reason)
        # Stop the process now; only a final reply can use the remaining budget.
        transport = asyncio.create_task(self._stop_process(g)) if g.final_frame is not None else None
        if g.final_frame is not None:
            await _join(g.final_frame, g.stop_deadline)
        errors = {"limit": _StdioCallLimit, "quota": _StdioSpillQuota,
                  "canceled": MCPCanceled, "restart": _StdioRestart}
        for i, pending in g.pending.items():
            if pending.future.done():
                continue
            outcome = g.outcomes[i]
            if outcome == "restart" and pending.abort_signal is not None and pending.abort_signal.is_set():
                outcome = "canceled"
            if outcome == "deadline":
                pending.future.cancel()
            else:
                pending.future.set_exception(errors[outcome]() if outcome in errors else g.reason)
        if g.report_failure:
            self._report_failure(g.reason)
        await g.setup
        if transport is not None:
            await transport
        elif g.process is not None:
            await self._stop_process(g)
        else:
            g.transport_stopped.set_result(True)
        for stage, work in (("reader", g.reader), ("stderr", g.stderr)):
            if work is not None:
                try:
                    await work
                except Exception:  # noqa: BLE001 - try the other owned cleanup steps
                    self._cleanup_failed(stage)
        if g.stderr is None and g.log is not None:
            try:
                await g.log.close()
            except Exception:  # noqa: BLE001 - final disposal failure
                self._cleanup_failed("unused stderr log")
        if self._late is g:
            self._late = None
        if self._current is g and g.transport_stopped.result():
            self._current = None

    async def _stop_process(self, g: _Generation) -> None:
        process = g.process
        assert process is not None
        now = asyncio.get_running_loop().time

        def attempt(stage, action, *args) -> None:
            try:
                action(*args)
            except Exception:  # noqa: BLE001 - try each independent step
                self._cleanup_failed(stage)

        if process.stdin is not None:
            attempt("stdin abort", process.stdin.transport.abort)
        attempt("TERM", _signal_group, process, signal.SIGTERM)
        await _join(process.exited, min(g.stop_deadline, now() + 0.1))
        attempt("KILL", _signal_group, process, signal.SIGKILL)
        await _join(process.exited, min(g.stop_deadline, now() + 1.0))
        if g.stderr is not None:
            await _join(g.stderr, min(g.stop_deadline, now() + 1.0))
        attempt("transport close", process.transport.close)
        for fd in range(3):
            pipe = process.transport.get_pipe_transport(fd)
            if pipe is not None and not pipe.is_closing():
                attempt(f"pipe {fd} close", pipe.close)
        closed = all(
            (pipe := process.transport.get_pipe_transport(fd)) is None or pipe.is_closing()
            for fd in range(3)
        )
        # The watcher still owns reaping if its notification missed the public deadline.
        await process.exited
        g.transport_stopped.set_result(closed)

    async def _read_messages(
        self, stream: asyncio.StreamReader, g: _Generation
    ) -> AsyncIterator[_Frame | _FrameInvalidation | MCPProtocolError | MCPTransportError]:
        """Yield bounded frames with pending-at-arrival byte ownership."""
        envelope = MCPCallEnvelope(self._limits, self._spill_store)
        frame = _Frame()
        try:
            while not g.stopping.done() or g.final_frame is not None:
                chunk = await stream.read(65_536)
                if g.stopping.done() and g.final_frame is None:
                    return
                eof = not chunk
                pending_at_arrival = tuple(g.pending)
                remaining = chunk
                while remaining or (eof and frame.total_bytes):
                    separator = remaining.find(b"\n")
                    if separator < 0:
                        part = remaining
                        remaining = b""
                    else:
                        part = remaining[: separator + 1]
                        remaining = remaining[separator + 1 :]
                    if part:
                        append_result = await _append_frame_part(
                            envelope, frame, part, pending_at_arrival
                        )
                        if isinstance(append_result, _FrameInvalidation):
                            yield append_result
                            return
                        frame = append_result
                    if g.stopping.done() and g.final_frame is None:
                        return
                    if separator < 0 and not eof:
                        break
                    frame.value = await self._finish_frame(envelope)
                    if isinstance(frame.value, _MalformedMessage):
                        yield frame.value.error
                        return
                    if eof and asyncio.get_running_loop().time() >= g.stop_deadline:
                        return
                    if overflow := self._charge_frame(g, frame):
                        yield _FrameInvalidation(limit_ids=overflow)
                        return
                    if type(frame.value) is not dict:
                        yield MCPProtocolError("MCP message must be an object")
                        return
                    if not eof:
                        await envelope.close()
                        if g.stopping.done() and g.final_frame is None:
                            return
                    if not eof or type(frame.value.get("id")) is int:
                        yield frame
                    if eof:
                        return
                    envelope = MCPCallEnvelope(self._limits, self._spill_store)
                    frame = _Frame()
                if eof:
                    return
        except Exception as exc:  # noqa: BLE001 - publish before physical disposal
            yield MCPTransportError(f"MCP stdio reader failed: {_error_text(exc)}")
        finally:
            if g.final_frame is not None and not g.final_frame.done():
                g.final_frame.set_result(None)
            try:
                await envelope.close()
            except Exception:  # noqa: BLE001 - physical cleanup stays with this worker
                self._cleanup_failed("response spill")

    async def _finish_frame(self, envelope: MCPCallEnvelope) -> object:
        try:
            return await envelope._parse_json()
        except json.JSONDecodeError as exc:
            return _MalformedMessage(MCPProtocolError(f"invalid MCP JSON: {exc.msg}"))

    async def _drain_stderr(self, g: _Generation) -> None:
        try:
            await g.log.drain(g.process.stderr)
        except Exception:  # noqa: BLE001 - log failure is transport failure
            if not g.stopping.done():
                self._stop(g, MCPTransportError("MCP stderr log failed"))
            else:
                self._cleanup_failed("stderr log")

    async def _read_stdout(self, g: _Generation) -> None:
        async with aclosing(self._read_messages(g.process.stdout, g)) as frames:
            async for frame in frames:
                if self._publish_terminal(g, frame):
                    return
                value = frame.value
                response_id = value.get("id")
                if type(response_id) is int and response_id in g.pending:
                    future = g.pending[response_id].future
                    if not future.done():
                        future.set_result(value)
                elif not g.stopping.done() and type(value.get("method")) is str:
                    method = value["method"]
                    logger.debug("MCP %s notification: %s", self.config.name, method)
                    if self._notification_sink is not None:
                        try:
                            self._notification_sink(method)
                        except Exception:  # noqa: BLE001 - retain cleanup ownership
                            self._stop(g, MCPTransportError("MCP stdio notification sink failed"))
                            return

    def _publish_terminal(
        self, g: _Generation, result: _Frame | _FrameInvalidation | MCPProtocolError | MCPTransportError
    ) -> bool:
        if isinstance(result, _Frame):
            return False
        if isinstance(result, _FrameInvalidation):
            affected = result.limit_ids or result.quota_ids
            self._stop(g, MCPTransportError("MCP stdio response exceeded its bounds"),
                       default="restart", affected=affected,
                       outcome="quota" if result.quota_ids is not None else "limit")
            return True
        if isinstance(result, MCPProtocolError):
            self._fail_pending(g, _StoppedProtocol(str(result)) if g.stopping.done() else result)
        self._stop(g, MCPTransportError(str(result)))
        return True

    def _charge_frame(self, g: _Generation, frame: _Frame) -> set[int]:
        value = frame.value
        owner = value.get("id") if type(value) is dict else None
        if type(owner) is int and owner in g.pending:
            pending = g.pending[owner]
            pending.wire_bytes += frame.bytes_by_pending_id.get(owner, 0)
            return (
                {owner} if pending.wire_bytes > self._limits.max_wire_bytes else set()
            )
        overflow: set[int] = set()
        for request_id, byte_count in frame.bytes_by_pending_id.items():
            pending = g.pending.get(request_id)
            if pending is None:
                continue
            pending.wire_bytes += byte_count
            if pending.wire_bytes > self._limits.max_wire_bytes:
                overflow.add(request_id)
        return overflow

    def _fail_pending(self, g: _Generation, error: BaseException) -> None:
        for pending in g.pending.values():
            if not pending.future.done():
                pending.future.set_exception(error)


__all__ = ["StdioMCPClient"]


def _error_text(error: BaseException) -> str:
    try:
        return str(error).strip() or type(error).__name__
    except Exception:  # noqa: BLE001 - error reporting must not mask the failure
        return type(error).__name__
