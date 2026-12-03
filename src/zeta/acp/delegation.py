"""One task, one ACP session, one process group; no model-facing tool wiring."""

from __future__ import annotations

import asyncio
import os
import unicodedata
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import acp
from acp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    Implementation,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)

from ..core.approval import ACP_PERMISSION_TOOL, ApprovalDecision
from ..core.process_env import acp_subprocess_env
from ..protocol.types import ToolCall
from ..tools._shared.background_spawn import _DeferredCancellation, _terminate_process
from ..tools._shared.process import BACKGROUND_TERM_GRACE_SECONDS
from . import client
from ._permission import approval_facts
from .client import ACPError, BoundedACPTransport
from .config import ACPAgentConfig

_Publish = Callable[[str, Literal["stdout", "stderr"]], None]
_Approval = Callable[[ToolCall, asyncio.Event], Awaitable[ApprovalDecision | None]]
_TRUNCATED = "\n[ACP progress truncated]\n"


@dataclass(frozen=True, slots=True)
class ACPResult:
    text: str
    stop_reason: str
    progress_truncated: bool
    result_truncated: bool
    unknown_session_update: int
    unknown_notification: int
    ignored_updates: int
    stderr_bytes: int


@dataclass(frozen=True, slots=True)
class ACPDelegation:
    config: ACPAgentConfig

    async def run(
        self,
        *,
        task: str,
        session_cwd: str | Path,
        max_output_chars: int = 10_000,
        publish: _Publish | None = None,
        request_approval: _Approval | None = None,
        agent_name: str = "",
        outer_call_id: str = "",
    ) -> ACPResult:
        """Run one text turn. Cancellation propagates only after reaping the Agent.

        The caller supplies the trusted absolute cwd and its result character budget.
        Publish is synchronous. Bind the durable approval owner to request_approval;
        agent_name and outer_call_id identify this invocation in its approvals.
        """
        cwd = os.fspath(session_cwd)
        if not os.path.isabs(cwd) or not 1 <= len(task) <= 100_000 or max_output_chars < 1:
            raise ACPError("acp_config", "invalid delegation input")
        if request_approval is not None and (not agent_name or not outer_call_id):
            raise ACPError("acp_config", "approval identity required")
        run = _Run(publish, request_approval, agent_name, outer_call_id, max_output_chars)
        return await run.run(self.config, cwd, task)


class _ProcessStreams(asyncio.subprocess.SubprocessStreamProtocol):
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(client.FRAME_BYTES + 1, loop)
        self.exited = asyncio.Event()
        self.stdin_disconnected = False

    def pipe_connection_lost(self, fd: int, exc: Exception | None) -> None:
        super().pipe_connection_lost(fd, exc)
        if fd == 0:
            self.stdin_disconnected = True

    def process_exited(self) -> None:
        super().process_exited()
        # Detect exit even when a descendant holds the protocol pipes open.
        self.exited.set()


class _Run:
    def __init__(
        self, publish: _Publish | None, approval: _Approval | None,
        agent_name: str, outer_call_id: str, result_limit: int,
    ) -> None:
        self.publish = publish
        self.approval = approval
        self.agent_name = agent_name
        self.outer_call_id = outer_call_id
        self.permission_ids: set[str] = set()
        self.result_left = result_limit
        self.progress_left = client.PROGRESS_BYTES - len(_TRUNCATED)
        self.progress_truncated = False
        self.result_truncated = False
        self.text: list[str] = []
        self.ignored_updates = 0
        self.stderr_bytes = 0
        self.spawn_task: asyncio.Task | None = None
        self.stderr_task: asyncio.Task | None = None
        self.exit_task: asyncio.Task | None = None
        self.close_task: asyncio.Task | None = None
        self.permissions: dict[asyncio.Task[ApprovalDecision | None], asyncio.Event] = {}
        self.transport: BoundedACPTransport | None = None
        self.connection = None
        self.can_close_session = False

    async def run(self, config: ACPAgentConfig, cwd: str, text: str) -> ACPResult:
        stop_reason = None
        try:
            async with asyncio.timeout(client.STARTUP_SECONDS):
                self.spawn_task = asyncio.create_task(self._spawn(config, cwd), name="acp.spawn")
                _, _, streams = await asyncio.shield(self.spawn_task)
                assert streams.stdout is not None and streams.stdin is not None and streams.stderr is not None
                self.transport = BoundedACPTransport(streams.stdout, streams.stdin)
                self.stderr_task = asyncio.create_task(self._drain_stderr(streams.stderr), name="acp.stderr")
                self.exit_task = asyncio.create_task(self._watch_exit(streams), name="acp.exit")
                self.connection = acp.connect_to_agent(cast(acp.Client, self), self.transport)
                await self._exchange(self._start(cwd))
            async with asyncio.timeout(client.PROMPT_SECONDS):
                self.transport.prompting = True
                response = await self._exchange(self.connection.prompt(
                    session_id=self.transport.session_id, prompt=[TextContentBlock(type="text", text=text)],
                ))
                stop_reason = response.stop_reason
        except TimeoutError:
            raise ACPError("acp_timeout") from None
        except acp.RequestError as exc:
            kind = {-32000: "acp_auth_required", -32800: "acp_canceled"}.get(exc.code, "acp_protocol")
            raise ACPError(kind) from None
        except ACPError:
            raise
        except Exception:  # noqa: BLE001 - never propagate SDK/Agent diagnostics
            if self.transport is not None and self.transport.failure:
                raise self.transport.failure from None
            raise ACPError("acp_protocol" if self.transport else "acp_start") from None
        finally:
            cancellation = _DeferredCancellation()
            await cancellation.finish(self._close_once(cancel_turn=stop_reason is None))
            if cancellation.cancelled:
                raise asyncio.CancelledError
        transport = self.transport
        if transport.failure:
            raise transport.failure
        return ACPResult(
            "".join(self.text), stop_reason, self.progress_truncated, self.result_truncated,
            transport.unknown_session_update, transport.unknown_notification, self.ignored_updates,
            self.stderr_bytes,
        )

    async def _spawn(self, config: ACPAgentConfig, cwd: str):
        env = await asyncio.to_thread(acp_subprocess_env)
        loop = asyncio.get_running_loop()
        streams = _ProcessStreams(loop)
        pipe = asyncio.subprocess.PIPE
        transport, _ = await loop.subprocess_exec(
            lambda: streams, config.command, *config.args, cwd=cwd, env=env,
            stdin=pipe, stdout=pipe, stderr=pipe, start_new_session=True,
        )
        return asyncio.subprocess.Process(transport, streams, loop), transport, streams

    async def _watch_exit(self, streams: _ProcessStreams) -> None:
        await streams.exited.wait()
        self.transport.disconnected()

    async def _drain_stderr(self, reader: asyncio.StreamReader) -> None:
        with suppress(OSError):
            while size := len(await reader.read(client.STDERR_CHUNK)):
                self.stderr_bytes += size

    async def _exchange[T](self, operation: Awaitable[T]) -> T:
        work = asyncio.ensure_future(operation)
        failure = asyncio.create_task(self.transport.failed.wait(), name="acp.wire-failure")
        try:
            await asyncio.wait((work, failure), return_when=asyncio.FIRST_COMPLETED)
        finally:
            work.cancel()
            failure.cancel()
            await asyncio.gather(work, failure, return_exceptions=True)
        if self.transport.failure:
            raise self.transport.failure
        return work.result()

    async def _start(self, cwd: str) -> None:
        hello = await self.connection.initialize(
            protocol_version=1, client_capabilities=ClientCapabilities(fs=None, auth=None), client_info=Implementation(name="zeta", version="1"),
        )
        if hello.protocol_version != 1:
            raise ACPError("acp_protocol", "unsupported protocol version")
        capabilities = hello.agent_capabilities and hello.agent_capabilities.session_capabilities
        self.can_close_session = capabilities is not None and capabilities.close is not None
        session = await self.connection.new_session(cwd=cwd, mcp_servers=[])
        if not session.session_id:
            raise ACPError("acp_protocol", "invalid session id")
        self.transport.session_id = session.session_id

    async def session_update(self, session_id: str, update: object, **_: object) -> None:
        if self.transport.closing or self.transport.failure:
            return
        if isinstance(update, (AgentMessageChunk, AgentThoughtChunk)) and isinstance(update.content, TextContentBlock):
            text = _safe_text(update.content.text)
            if isinstance(update, AgentMessageChunk):
                if len(text) > self.result_left:
                    self.result_truncated = True
                if self.result_left and text:
                    self.text.append(text[:self.result_left])
                    self.result_left -= len(self.text[-1])
                self._progress(text, "stdout")
            else:
                self._progress(f'[thought] {text}\n', "stderr")
        elif isinstance(update, (ToolCallStart, ToolCallProgress)):
            fields = [update.title, update.kind, update.status]
            fields.extend(str(location.path) for location in (update.locations or []))
            self._progress("[tool] " + _safe_text(" ".join(filter(None, fields))) + "\n", "stderr")
        elif isinstance(update, AgentPlanUpdate):
            for entry in update.entries:
                self._progress(f'[plan: {entry.status}] {_safe_text(entry.content)}\n', "stderr")
        else:
            self.ignored_updates += 1  # Bounded by accepted raw wire bytes.

    def _progress(self, text: str, stream: Literal["stdout", "stderr"]) -> None:
        if self.publish is None or self.progress_truncated or not text:
            return
        data = text.encode()
        try:
            if len(data) <= self.progress_left:
                self.progress_left -= len(data)
                self.publish(text, stream)
            else:
                prefix = data[:self.progress_left].decode(errors="ignore")
                if prefix:
                    self.publish(prefix, stream)
                self.progress_truncated = True
                self.publish(_TRUNCATED, "stderr")
        except Exception:  # noqa: BLE001 - bound errors from a caller-supplied sink
            self.transport.fail("acp_protocol", "progress callback failed")

    async def request_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption], **_: object,
    ) -> RequestPermissionResponse:
        denied = RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        try:
            self._validate_permission(session_id, tool_call, options)
            facts = approval_facts(self.agent_name, tool_call)
            if self.approval is None:
                return denied
            index = len(self.permission_ids)
            call = ToolCall(f"{self.outer_call_id}:acp-permission:{index}", ACP_PERMISSION_TOOL, facts)
            answer = await self._approve(call)
        except ACPError as exc:
            self.transport.fail(exc.kind, exc.reason)
            return denied
        except Exception:  # noqa: BLE001 - never expose approval diagnostics to the Agent
            self.transport.fail("acp_protocol", "permission approval failed")
            return denied
        kind = {ApprovalDecision.ALLOW: "allow_once", ApprovalDecision.DENY: "reject_once"}.get(answer)
        selected = next((option.option_id for option in options if option.kind == kind), None)
        if selected is not None:
            return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=selected))
        return denied

    def _validate_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption],
    ) -> None:
        ids = {option.option_id for option in options}
        call_id = tool_call.tool_call_id
        if (self.transport.closing or self.transport.failure or not self.transport.prompting
                or self.transport.prompt_settled.is_set() or session_id != self.transport.session_id
                or not call_id.strip() or call_id in self.permission_ids
                or not ids or len(ids) != len(options) or any(not value.strip() for value in ids)):
            raise ACPError("acp_protocol", "invalid permission request")
        # Option IDs are echoed verbatim, never used as display or authorization facts.
        try:
            for option_id in ids:
                option_id.encode()
        except UnicodeError:
            raise ACPError("acp_protocol", "invalid permission option") from None
        self.permission_ids.add(call_id)

    async def _approve(self, call: ToolCall) -> ApprovalDecision | None:
        assert self.approval is not None
        abort = asyncio.Event()
        decision = asyncio.create_task(self.approval(call, abort), name="acp.permission")
        self.permissions[decision] = abort
        try:
            try:
                answer = await asyncio.shield(decision)
            except asyncio.CancelledError:
                abort.set()
                answer = await _DeferredCancellation().finish(decision)
            stopping = abort.is_set() or self.transport.closing or self.transport.failure
            return None if stopping and answer is not ApprovalDecision.DENY else answer
        finally:
            self.permissions.pop(decision)

    async def create_terminal(self, **_: object) -> None:
        # SDK treats omitted terminal callbacks as optional successful no-ops.
        raise acp.RequestError(-32601, "Method not found")

    terminal_output = release_terminal = wait_for_terminal_exit = kill_terminal = create_terminal

    def _close_once(self, *, cancel_turn: bool) -> asyncio.Task:
        if self.close_task is None:
            self.close_task = asyncio.create_task(self._close(cancel_turn), name="acp.close")
        return self.close_task

    async def _close(self, cancel_turn: bool) -> None:
        if self.transport is not None:
            self.transport.closing = True
        if self.spawn_task is None:
            return
        try:
            process, pipes, streams = await self.spawn_task
        except Exception:  # noqa: BLE001 - failed spawn has no process to reap
            return
        transport = self.transport
        connection, self.connection = self.connection, None
        try:
            for abort in self.permissions.values():
                abort.set()
            # Durable settlement must outlive the SDK handlers and transport.
            await asyncio.gather(*self.permissions, return_exceptions=True)
            if connection is not None and process.returncode is None:
                await self._close_protocol(connection, transport, cancel_turn)
        finally:
            try:
                if connection is not None:
                    await connection.close()
                elif streams.stdin is not None:
                    streams.stdin.close()
            finally:
                try:
                    await _terminate_process(process, BACKGROUND_TERM_GRACE_SECONDS)
                except Exception:  # noqa: BLE001 - bound the reaper's internal diagnostics
                    raise ACPError("acp_protocol", "process cleanup failed") from None
                finally:
                    if streams.stdin is not None and not streams.stdin_disconnected:
                        streams.stdin.transport.abort()
                    pipes.close()
                    if streams.stdin is not None:
                        with suppress(OSError):
                            await streams.stdin.wait_closed()
                    tasks = [task for task in (self.stderr_task, self.exit_task) if task is not None]
                    await asyncio.gather(*tasks)


    async def _close_protocol(
        self, connection: acp.ClientSideConnection, transport: BoundedACPTransport, cancel_turn: bool,
    ) -> None:
        session_id = transport.session_id
        try:
            async with asyncio.timeout(client.CLOSE_SECONDS):
                with suppress(TimeoutError):
                    async with asyncio.timeout(client.CLOSE_SECONDS / 2):
                        await transport.incoming_idle.wait()
                if transport.failure or session_id is None:
                    return
                if cancel_turn:
                    with suppress(TimeoutError):
                        async with asyncio.timeout(client.CLOSE_SECONDS / 2):
                            await connection.cancel(session_id=session_id)
                            await transport.prompt_settled.wait()
                if self.can_close_session and not transport.failure:
                    await connection.close_session(session_id=session_id)
        except Exception:  # noqa: BLE001 - never expose Agent close diagnostics
            if not cancel_turn and not transport.failure:
                transport.fail("acp_protocol", "session close failed")


def _safe_text(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or not unicodedata.category(c).startswith("C"))
