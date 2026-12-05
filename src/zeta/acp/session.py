"""A live ACP session backed by one registered external process."""

from __future__ import annotations

import asyncio
import subprocess
import unicodedata
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import cast

import acp
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    ClientCapabilities,
    ClientSessionCapabilities,
    DeniedOutcome,
    Implementation,
    InitializeResponse,
    LoadSessionResponse,
    PermissionOption,
    RequestPermissionResponse,
    ResumeSessionResponse,
    SessionConfigOptionBoolean,
    SessionConfigOptionsCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)
from pydantic import ValidationError

from ..agent.background_lifecycle import _complete_despite_cancellation
from ..agent.explicit_finish import _wait_for_idle_wake
from ..core.abort import AbortSignal
from ..core.approval import ApprovalDecision
from ..core.process_env import external_subprocess_env
from ..runtime.offload import await_joined_offload
from ..tools._shared.background_spawn import _DeferredCancellation
from ..tools._shared.tool_process_record import (
    ExternalLaunch,
    ExternalProcessRecord,
    ExternalTreeUnproven,
    stop_external_process,
)
from . import client
from .client import ACPError, BoundedACPTransport
from .config import ACPAgentConfig

OUTPUT_BYTES = 10_000

type _RequestApproval = Callable[[dict[str, object], AbortSignal], Awaitable[ApprovalDecision | None]]


class ACPSession:
    def __init__(self, directory: Path, request_approval: _RequestApproval | None = None) -> None:
        self.directory = directory
        self._request_approval = request_approval
        self._permission_work: dict[asyncio.Task, AbortSignal] = {}
        self.question: str | None = None
        self._mixed_output = False
        self.record: ExternalProcessRecord | None = None
        self.process: subprocess.Popen | None = None
        self.pipes: list[asyncio.BaseTransport] = []
        self.connection: acp.ClientSideConnection | None = None
        self.text: list[str] = []
        self.remaining = OUTPUT_BYTES
        self.tools: set[str] = set()
        self.tasks: list[asyncio.Task] = []

    async def start(
        self, config: ACPAgentConfig, cwd: str, run_id: str, harness: str,
        commit: Callable[[ExternalProcessRecord], Awaitable[None]], *, session_id: str | None = None,
        selected_model: str | None = None,
    ) -> None:
        try:
            async with asyncio.timeout(client.STARTUP_SECONDS):
                await self._spawn(config, cwd, run_id, harness, commit)
                assert self.process is not None
                stdout = await self._reader(self.process.stdout)
                stderr = await self._reader(self.process.stderr, limit=client.STDERR_CHUNK)
                loop = asyncio.get_running_loop()
                pipe, protocol = await loop.connect_write_pipe(asyncio.streams.FlowControlMixin, self.process.stdin)
                self.pipes.append(pipe)
                self.transport = BoundedACPTransport(
                    stdout, asyncio.StreamWriter(pipe, protocol, None, loop), select_model=selected_model is not None,
                )
                self.tasks = [asyncio.create_task(self._drain_stderr(stderr)),
                              asyncio.create_task(self._watch_exit(self.process))]
                self.connection = acp.connect_to_agent(cast(acp.Client, self), self.transport)
                await self._exchange(self._start(cwd, session_id, selected_model))
        except TimeoutError:
            raise ACPError("acp_timeout") from None
        except (acp.RequestError, ValidationError):
            raise ACPError("acp_protocol", "session setup failed") from None

    async def _spawn(
        self, config: ACPAgentConfig, cwd: str, run_id: str, harness: str,
        commit: Callable[[ExternalProcessRecord], Awaitable[None]],
    ) -> None:
        env = external_subprocess_env()
        pipe = subprocess.PIPE
        launch = ExternalLaunch(self.directory, run_id, harness)
        cancellation = _DeferredCancellation()
        # Join acquisition without losing the resource when the caller cancels.
        await cancellation.finish(await_joined_offload(launch.__enter__))
        try:
            if cancellation.cancelled:
                raise asyncio.CancelledError
            # asyncio subprocess transports may kill their Popen on close/GC.
            # Only the process record owner may signal this process.
            self.process = await cancellation.finish(await_joined_offload(
                subprocess.Popen, launch.command((config.command, *config.args)), cwd=cwd,
                env=env, stdin=pipe, stdout=pipe, stderr=pipe, pass_fds=launch.pass_fds,
            ))
            if cancellation.cancelled:
                raise asyncio.CancelledError
            record = await await_joined_offload(launch.verify, self.process.pid, client.STARTUP_SECONDS / 2)
            await commit(record)
            self.record = record
            await await_joined_offload(launch.allow_exec)
        finally:
            await await_joined_offload(launch.__exit__, None, None, None)

    async def prompt(self, text: str) -> tuple[str, int]:
        assert self.connection is not None
        if not 1 <= len(text) <= 100_000:
            raise ACPError("acp_limit", "invalid prompt size")
        self.question = None
        self._mixed_output = False
        self.remaining = OUTPUT_BYTES
        self.transport.prompt_settled.clear()
        self.transport.prompting = True
        try:
            async with asyncio.timeout(client.PROMPT_SECONDS):
                response = await self._exchange(self.connection.prompt(
                    session_id=self.transport.session_id, prompt=[TextContentBlock(type="text", text=text)],
                ))
                if response.stop_reason in {"cancelled", "refusal"}:
                    raise ACPError("acp_canceled" if response.stop_reason == "cancelled" else "acp_protocol")
            result = "".join(self.text)
            if response.stop_reason == "end_turn" and not self._mixed_output:
                self.question = _final_question(result)
            return result, len(self.tools)
        except TimeoutError:
            raise ACPError("acp_timeout") from None
        except acp.RequestError as exc:
            kind = {-32000: "acp_auth_required", -32800: "acp_canceled"}.get(exc.code, "acp_protocol")
            raise ACPError(kind) from None
        finally:
            self.transport.prompting = False
            self.text.clear()
            self.tools.clear()
            if self._permission_work:
                cleanup = asyncio.create_task(self._settle_permissions())
                if await _complete_despite_cancellation(cleanup):
                    raise asyncio.CancelledError

    async def wait_for_idle_wake(self, wake: Callable[[], Awaitable[None]], timeout: float | None) -> bool:
        return await self._exchange(_wait_for_idle_wake(wake, timeout))

    async def _reader(self, file, *, limit: int = client.FRAME_BYTES) -> asyncio.StreamReader:
        reader = asyncio.StreamReader(limit=limit)
        pipe, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), file,
        )
        self.pipes.append(pipe)
        return reader

    async def _watch_exit(self, process: subprocess.Popen) -> None:
        while await await_joined_offload(process.poll) is None:
            await asyncio.sleep(0.1)
        self.transport.disconnected()

    async def _drain_stderr(self, reader: asyncio.StreamReader) -> None:
        remaining = client.STDERR_BYTES
        with suppress(OSError):
            while chunk := await reader.read(min(client.STDERR_CHUNK, remaining + 1)):
                if len(chunk) > remaining:
                    self.transport.fail("acp_limit", "aggregate stderr")
                    return
                remaining -= len(chunk)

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

    async def _start(self, cwd: str, session_id: str | None, selected_model: str | None) -> None:
        assert self.connection is not None
        hello = await self.connection.initialize(
            protocol_version=1, client_capabilities=ClientCapabilities(
                fs=None, auth=None,
                session=ClientSessionCapabilities(config_options=SessionConfigOptionsCapabilities())
                if selected_model is not None else None,
            ),
            client_info=Implementation(name="zeta", version="1"),
        )
        if hello.protocol_version != 1:
            raise ACPError("acp_protocol", "unsupported protocol version")
        if session_id is None:
            response = await self.connection.new_session(cwd=cwd, mcp_servers=[])
        else:
            response = await self._restore(hello, cwd, session_id)
        if selected_model is not None:
            self._inspect_model(response.config_options, selected_model)
            selected = await self.connection.set_config_option(
                config_id="model", session_id=self.transport.session_id, value=selected_model,
            )
            if self._inspect_model(selected.config_options, selected_model) != selected_model:
                raise ACPError("acp_protocol", "model selection not confirmed")

    def _inspect_model(
        self, options: list[SessionConfigOptionSelect | SessionConfigOptionBoolean] | None, slug: str,
    ) -> str:
        shape = tuple(
            tuple(len(value.options) if isinstance(value, SessionConfigSelectGroup) else -1 for value in option.options)
            if isinstance(option, SessionConfigOptionSelect) else ()
            for option in options or ()
        )
        models = [option for option in options or () if option.id == "model"]
        if shape != self.transport.config_shape or len(models) != 1 or not isinstance(models[0], SessionConfigOptionSelect):
            raise ACPError("acp_protocol", "invalid model configuration")
        model = models[0]
        values = [
            choice.value
            for option in model.options
            for choice in (option.options if isinstance(option, SessionConfigSelectGroup) else (option,))
        ]
        if values.count(slug) != 1 or model.current_value not in values:
            raise ACPError("acp_protocol", "model unavailable in session configuration")
        return model.current_value

    async def _restore(self, hello: InitializeResponse, cwd: str, session_id: str) -> LoadSessionResponse | ResumeSessionResponse:
        assert self.connection is not None
        capabilities = hello.agent_capabilities
        sessions = capabilities.session_capabilities if capabilities else None
        self.transport.session_id = session_id
        if sessions is not None and sessions.resume is not None:
            method, restore = "session/resume", self.connection.resume_session
        elif capabilities is not None and capabilities.load_session:
            method, restore = "session/load", self.connection.load_session
        else:
            raise ACPError("external_session_nonrecoverable", "agent does not support context restoration")
        self.transport.restoring = method
        try:
            async with asyncio.timeout(client.REPLAY_SECONDS):
                return await restore(session_id=session_id, cwd=cwd, mcp_servers=[])
        except TimeoutError:
            raise ACPError("acp_timeout", "session restoration") from None

    async def session_update(self, session_id: str, update: object, **_: object) -> None:
        if not self._live_prompt(session_id):
            return
        if isinstance(update, AgentMessageChunk):
            if not isinstance(update.content, TextContentBlock):
                self._mixed_output = True
                return
            raw = update.content.text
            text = _safe_text(raw)
            size = len(text.encode())
            if size > self.remaining:
                self.transport.fail("acp_limit", "normalized output")
                return
            self._mixed_output |= text != raw
            if text:
                self.text.append(text)
                self.remaining -= size
        elif isinstance(update, ToolCallStart):
            self.tools.add(update.tool_call_id)
            self._mixed_output |= bool(self.text)
        elif isinstance(update, ToolCallProgress):
            self._mixed_output |= bool(self.text)

    def _live_prompt(self, session_id: str) -> bool:
        return (
            self.transport.prompting and self.transport.session_id == session_id
            and not self.transport.prompt_settled.is_set() and not self.transport.failure
        )

    async def request_permission(
        self, *, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption], **_: object,
    ) -> RequestPermissionResponse:
        cancelled = RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        if self._request_approval is None or not self._live_prompt(session_id):
            return cancelled
        self._mixed_output |= bool(self.text)
        signal = AbortSignal()
        operation = {
            "title": _safe_text(tool_call.title or "").replace("\n", " ").replace("\t", " ") or "external operation",
            "tool_call": tool_call.model_dump(mode="json", by_alias=True, exclude_none=True),
            "options": [option.model_dump(mode="json", by_alias=True, exclude_none=True) for option in options],
        }
        work = asyncio.create_task(self._request_approval(operation, signal))
        self._permission_work[work] = signal
        try:
            decision = await asyncio.shield(work)
        except asyncio.CancelledError:
            signal.abort()
            await _complete_despite_cancellation(work)
            return cancelled
        finally:
            del self._permission_work[work]
        if signal.is_set() or not self._live_prompt(session_id):
            return cancelled
        kind = {ApprovalDecision.ALLOW: "allow_once", ApprovalDecision.DENY: "reject_once"}.get(decision)
        candidates = [option.option_id for option in options if option.kind == kind]
        if len(candidates) != 1 or not candidates[0] or sum(o.option_id == candidates[0] for o in options) != 1:
            return cancelled
        return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=candidates[0]))

    async def _settle_permissions(self) -> None:
        pending = tuple(self._permission_work.items())
        for _, signal in pending:
            signal.abort()
        await asyncio.gather(*(task for task, _ in pending), return_exceptions=True)

    async def create_terminal(self, **_: object) -> None:
        # SDK treats omitted terminal callbacks as optional successful no-ops.
        raise acp.RequestError(-32601, "Method not found")

    terminal_output = release_terminal = wait_for_terminal_exit = kill_terminal = create_terminal

    def _stop_process(self, process: subprocess.Popen, record: ExternalProcessRecord) -> None:
        if process.poll() is not None:
            stop_external_process(self.directory, record, exited=True)
            return
        try:
            stop_external_process(self.directory, record)
        except ExternalTreeUnproven:
            # Pipe EOF can precede waitpid seeing the exit. Retry only after
            # reaping the child, and only through the no-signal exit proof.
            try:
                process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
            else:
                stop_external_process(self.directory, record, exited=True)
                return
            raise

    async def close(self) -> None:
        process = self.process
        if process is None:
            return
        await self._settle_permissions()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        stopped = False
        try:
            if self.record is not None:
                await await_joined_offload(self._stop_process, process, self.record)
            stopped = True
        finally:
            try:
                if self.connection is not None:
                    await self.connection.close()
            finally:
                for pipe in self.pipes:
                    pipe.close()
                if stopped:
                    with suppress(subprocess.TimeoutExpired):
                        await await_joined_offload(process.wait, 1)
                # Pipe transports own attached files, but setup may have failed before attaching all three.
                attached = {pipe.get_extra_info("pipe") for pipe in self.pipes}
                for file in (process.stdin, process.stdout, process.stderr):
                    if file is not None and file not in attached:
                        file.close()


def _safe_text(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or not unicodedata.category(c).startswith("C"))


def _final_question(text: str) -> str | None:
    line = text.removesuffix("\n")
    prefix = "QUESTION: "
    if not line.startswith(prefix) or len(line.splitlines()) != 1 or "\n" in line or "\t" in line:
        return None
    question = line[len(prefix):]
    if not 1 <= len(question) <= 4_000 or question != question.strip() or "QUESTION:" in question:
        return None
    return question
