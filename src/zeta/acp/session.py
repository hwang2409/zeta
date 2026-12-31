"""A live ACP session backed by one registered external process."""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import cast

import acp
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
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
from ..core.process.shell import ToolProcess, create_tool_subprocess_exec
from ..core.process_env import external_subprocess_env
from ..input_redaction import redact_oauth_callbacks
from ..memory.safety import redact_secrets
from ..runtime.cleanup import DeferredCancellation
from ..runtime.offload import await_joined_offload
from ..telemetry.attempt_output import observe_record
from ..telemetry.capture_client import SeriesJoin
from ..telemetry.recorder import Activity, ObservationRecorder
from ..tools._shared.tool_process_record import (
    ExternalLaunch,
    ExternalProcessRecord,
    ExternalTreeUnproven,
    clear_external_record,
)
from ..tools.agent.approval import offered_option_id
from . import client
from .client import ACPError, BoundedACPTransport
from .config import ACPAgentConfig
from .output import PromptOutput, PromptReply

# After stdin EOF, how long an agent may take to exit on its own before SIGTERM.
EXIT_GRACE_SECONDS = 1.0
_STOP_GRACE_SECONDS = 0.1  # SIGTERM to SIGKILL

# agy 1.5.23's ACP config-option shape, confirmed by a no-prompt discovery on 2026-12-06.
# thought_level is model-dependent, so it is read only after the model is set.
_MODEL_OPTION = "model"
_THINKING_OPTION = "thought_level"
NEON_CHOICES = {
    "gemini-4-neon-low": ("gemini-4-neon", "low"),
    "gemini-4-neon-medium": ("gemini-4-neon", "medium"),
    "gemini-4-neon-high": ("gemini-4-neon", "high"),
    "gemini-4-neon-xhigh": ("gemini-4-neon", "xhigh"),
}
_OFFERED = 12
_ERROR_CHARS = 300
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}")

type _Options = list[SessionConfigOptionSelect | SessionConfigOptionBoolean] | None

type _RequestApproval = Callable[[dict[str, object], AbortSignal], Awaitable[ApprovalDecision | None]]


class ACPSession:
    def __init__(
        self, directory: Path, request_approval: _RequestApproval | None = None, *,
        recorder: ObservationRecorder | None = None,
    ) -> None:
        self.directory = directory
        self._recorder = recorder
        self._process_activity = Activity.disabled()
        self._identity: dict[str, object] = {}
        self._request_approval = request_approval
        self._permission_work: dict[asyncio.Task, AbortSignal] = {}
        self.question: str | None = None
        self._mixed_output = False
        self.record: ExternalProcessRecord | None = None
        self.process: ToolProcess | None = None
        self._close_task: asyncio.Task[None] | None = None
        self.connection: acp.ClientSideConnection | None = None
        self._output = PromptOutput()
        self._idle: asyncio.Timeout | None = None
        self.tools: set[str] = set()
        self._on_tool: Callable[[str], None] | None = None
        self._on_text: Callable[[str], None] | None = None
        self.tasks: list[asyncio.Task] = []

    async def start(
        self, config: ACPAgentConfig, cwd: str, run_id: str, harness: str,
        commit: Callable[[ExternalProcessRecord], Awaitable[None]], *, session_id: str | None = None,
        selected_model: str | None = None,
    ) -> None:
        self._identity = {"child_run_id": run_id, "harness": harness}
        self._process_activity = Activity(self._recorder, SeriesJoin("acp_process", child_run_id=run_id), self._identity)
        try:
            async with asyncio.timeout(client.STARTUP_SECONDS):
                await self._spawn(config, cwd, run_id, harness, commit)
                process = self.process
                assert process is not None and process.stdout and process.stdin and process.stderr
                self.transport = BoundedACPTransport(
                    process.stdout, process.stdin, select_model=selected_model is not None,
                )
                self.tasks = [asyncio.create_task(self._drain_stderr(process.stderr)),
                              asyncio.create_task(self._watch_exit(process))]
                self.connection = acp.connect_to_agent(cast(acp.Client, self), self.transport)
                await self._exchange(self._start(cwd, session_id, selected_model))
        except TimeoutError:
            self._finish_process("timeout", self.process)
            raise ACPError("acp_timeout") from None
        except BaseException as exc:
            self._finish_process(self._process_activity.failure_outcome(exc), self.process)
            if isinstance(exc, (acp.RequestError, ValidationError)):
                raise ACPError("acp_protocol", "session setup failed") from None
            raise

    async def _spawn(
        self, config: ACPAgentConfig, cwd: str, run_id: str, harness: str,
        commit: Callable[[ExternalProcessRecord], Awaitable[None]],
    ) -> None:
        launch = ExternalLaunch(self.directory, run_id, harness)

        async def prepare(pid: int) -> None:
            record = await await_joined_offload(launch.record_process, pid)
            await commit(record)
            self.record = record

        cancellation = DeferredCancellation()
        await cancellation.finish(asyncio.to_thread(launch.__enter__))
        try:
            if cancellation.cancelled:
                raise asyncio.CancelledError
            self.process = await create_tool_subprocess_exec(
                (config.command, *config.args), cwd=cwd, env=external_subprocess_env(),
                pass_fds=(launch.fd,), prepare=prepare, limit=client.FRAME_BYTES,
            )
        finally:
            await cancellation.finish(asyncio.to_thread(launch.__exit__, None, None, None))
            if self.process is None:
                # Startup joined the launcher without releasing it to exec.
                await cancellation.finish(asyncio.to_thread(clear_external_record, self.directory))
            if cancellation.cancelled:
                raise asyncio.CancelledError

    async def prompt(
        self, text: str, on_tool: Callable[[str], None], on_text: Callable[[str], None], *, sequence: int = 1,
    ) -> PromptReply:
        """Run one prompt; ``on_tool`` gets each vendor operation's title once and ``on_text`` each kept text chunk, live."""
        assert self.connection is not None
        with Activity(self._recorder, SeriesJoin("acp_prompt", child_run_id=self._identity["child_run_id"]), {
            **self._identity, "process_activity": self._process_activity.id, "prompt_sequence": sequence,
        }) as activity:
            try:
                return await self._prompt(text, on_tool, on_text, activity)
            except ACPError as exc:
                exc.partial_report = self._output.partial_report()
                activity.observe("error_kind", exc.kind)
                if exc.reason == "agent exited":
                    activity.outcome = "process_exit"
                raise
            finally:
                self._output = PromptOutput()
                if self.transport.activity is activity.output:
                    self.transport.activity = None

    async def _prompt(self, text: str, on_tool: Callable[[str], None], on_text: Callable[[str], None],
                      activity: Activity) -> PromptReply:
        if not 1 <= len(text) <= 100_000:
            raise ACPError("acp_limit", "invalid prompt size")
        self.question = None
        self._mixed_output = False
        self.transport.prompt_settled.clear()
        self.transport.prompting = True
        self._on_tool = on_tool
        self._on_text = on_text
        self.transport.activity = activity.output
        try:
            activity.digest("session_id_hash", self.transport.session_id or "")
            async with (
                asyncio.timeout(client.PROMPT_SECONDS) as outer,
                asyncio.timeout(client.PROMPT_IDLE_SECONDS) as idle,
            ):
                self._idle = idle
                assert self.connection is not None
                try:
                    response = await self._exchange(self.connection.prompt(
                        session_id=self.transport.session_id, prompt=[TextContentBlock(type="text", text=text)],
                    ))
                except ValidationError:
                    raise ACPError("acp_protocol", "invalid prompt response") from None
                activity.observe("stop_reason", response.stop_reason)
                if response.stop_reason in {"cancelled", "refusal"}:
                    activity.outcome = "cancelled" if response.stop_reason == "cancelled" else "refused"
                    raise ACPError("acp_canceled" if response.stop_reason == "cancelled" else "acp_protocol")
                if response.stop_reason != "end_turn":
                    raise ACPError("acp_limit", f"agent stopped: {response.stop_reason}")
            result = self._output.reply()
            if not self._mixed_output and not result.truncated:
                self.question = _final_question(result.text)
            return result
        except TimeoutError:
            activity.outcome = "timeout"
            raise ACPError("acp_timeout", "prompt deadline" if outer.expired() else "prompt inactivity") from None
        except acp.RequestError as exc:
            if exc.code in {-32000, -32800}:
                activity.outcome = "refused" if exc.code == -32000 else "cancelled"
                raise ACPError("acp_auth_required" if exc.code == -32000 else "acp_canceled") from None
            # Any other error is the agent's own turn failure (quota, model); keep why, bounded.
            raise ACPError("acp_agent_error", _error_text(exc)) from None
        finally:
            self.transport.prompting = False
            self._idle = None
            activity.digest("final_text_hash", self._output.display_text())
            self.tools.clear()
            self._on_tool = None
            self._on_text = None
            if self._permission_work:
                cleanup = asyncio.create_task(self._settle_permissions())
                if await _complete_despite_cancellation(cleanup):
                    raise asyncio.CancelledError

    async def wait_for_idle_wake(self, wake: Callable[[], Awaitable[None]], timeout: float | None) -> bool:
        return await self._exchange(_wait_for_idle_wake(wake, timeout))

    async def _watch_exit(self, process: ToolProcess) -> None:
        await process.wait_leader_exit()
        observe_record(self.transport.activity, "process_exit", process.returncode)
        self._finish_process("process_exit", process)
        self.transport.disconnected()

    def _finish_process(self, terminal: str, process: ToolProcess | None) -> None:
        self._process_activity.finish_process(terminal, process.returncode if process is not None else None)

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
        self._process_activity.observe("initialize", {
            "protocol_version": hello.protocol_version,
            "agent_version": hello.agent_info.version if hello.agent_info is not None else None,
        })
        if hello.protocol_version != 1:
            raise ACPError("acp_protocol", "unsupported protocol version")
        if session_id is None:
            response = await self.connection.new_session(cwd=cwd, mcp_servers=[])
        else:
            response = await self._restore(hello, cwd, session_id)
        if selected_model is not None:
            await self._select_choice(response.config_options, selected_model)

    async def _select_choice(self, options: _Options, slug: str) -> None:
        """Set and verify the model, then its thinking level, before any prompt."""
        assert self.connection is not None
        model, level = NEON_CHOICES[slug]
        values, _ = self._choice(options, _MODEL_OPTION)
        if values.count(model) != 1:
            raise ACPError("acp_protocol", (
                f"model unavailable in session configuration: need {slug} as {_MODEL_OPTION}={model}; "
                f"offered {_MODEL_OPTION}: {_offered(values)}"
            ))
        options = (await self.connection.set_config_option(
            config_id=_MODEL_OPTION, session_id=self.transport.session_id, value=model,
        )).config_options
        self._confirm(options, _MODEL_OPTION, model, "model selection not confirmed")
        # The thinking values can depend on the model, so read them only after the model is set.
        values, _ = self._choice(options, _THINKING_OPTION)
        if values.count(level) != 1:
            raise ACPError("acp_protocol", (
                f"thinking level unavailable: need {_THINKING_OPTION}={level}; "
                f"offered {_THINKING_OPTION}: {_offered(values)}"
            ))
        options = (await self.connection.set_config_option(
            config_id=_THINKING_OPTION, session_id=self.transport.session_id, value=level,
        )).config_options
        self._confirm(options, _MODEL_OPTION, model, "model selection not confirmed")
        self._confirm(options, _THINKING_OPTION, level, "thinking level not confirmed")

    def _confirm(self, options: _Options, option_id: str, value: str, reason: str) -> None:
        if (current := self._choice(options, option_id)[1]) != value:
            raise ACPError("acp_protocol", f"{reason}: {option_id} is {_offered([current])}")

    def _choice(self, options: _Options, option_id: str) -> tuple[list[str], str]:
        """Return the offered values and current value of one select option."""
        shape = tuple(
            tuple(len(value.options) if isinstance(value, SessionConfigSelectGroup) else -1 for value in option.options)
            if isinstance(option, SessionConfigOptionSelect) else ()
            for option in options or ()
        )
        if shape != self.transport.config_shape:
            raise ACPError("acp_protocol", "invalid session configuration")
        matches = [option for option in options or () if option.id == option_id]
        if not matches:
            name = "model" if option_id == _MODEL_OPTION else "thinking"
            raise ACPError("acp_protocol", (
                f"{name} option missing; offered option ids: {_offered([option.id for option in options or ()])}"
            ))
        option = matches[0]
        if len(matches) != 1 or not isinstance(option, SessionConfigOptionSelect):
            raise ACPError("acp_protocol", f"invalid {option_id} configuration")
        values = [
            choice.value
            for entry in option.options
            for choice in (entry.options if isinstance(entry, SessionConfigSelectGroup) else (entry,))
        ]
        if option.current_value not in values:
            raise ACPError("acp_protocol", f"invalid {option_id} configuration")
        return values, option.current_value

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
                if (activity := self.transport.activity) is not None:
                    activity.observe("agent_message_chunk", None, incomplete="unsupported_content_block")
                self._mixed_output = True
                return
            raw = update.content.text
            text = _safe_text(raw)
            if (activity := self.transport.activity) is not None:
                activity.scalar_delta(("agent_message_chunk",), raw)
            self._mixed_output |= text != raw
            if text:
                if text.strip():
                    self._made_progress()
                delta = self._output.append(text)
                if delta and self._on_text is not None:
                    self._on_text(delta)
        elif isinstance(update, ToolCallStart):
            if update.tool_call_id not in self.tools:
                self._made_progress()
            self._tool_seen(update.tool_call_id, update.title)
            self._mixed_output |= self._output.has_text
        elif isinstance(update, ToolCallProgress):
            if update.model_fields_set - {"session_update", "tool_call_id"}:
                self._made_progress()
            self._mixed_output |= self._output.has_text
        elif isinstance(update, AgentThoughtChunk):
            if isinstance(update.content, TextContentBlock) and _safe_text(update.content.text).strip():
                self._made_progress()

    def _made_progress(self) -> None:
        if self._idle is not None and not self._idle.expired():
            self._idle.reschedule(asyncio.get_running_loop().time() + client.PROMPT_IDLE_SECONDS)

    def _tool_seen(self, tool_call_id: str, title: str | None) -> None:
        if tool_call_id not in self.tools and self._on_tool is not None:
            self.tools.add(tool_call_id)
            self._on_tool(_title(title))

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
        self._mixed_output |= self._output.has_text
        signal = AbortSignal()
        operation = {
            "title": _title(tool_call.title),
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
        option_id = offered_option_id(operation["options"], kind)
        if decision is ApprovalDecision.DENY:
            # A denied operation the vendor never announced is still shown once, marked denied.
            self._tool_seen(tool_call.tool_call_id, f"{_title(tool_call.title)} (denied)")
        if option_id is None:
            return cancelled
        if decision is ApprovalDecision.ALLOW:
            # An allowed operation the vendor never announced is still shown once in progress.
            self._tool_seen(tool_call.tool_call_id, tool_call.title)
        return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=option_id))

    async def _settle_permissions(self) -> None:
        pending = tuple(self._permission_work.items())
        for _, signal in pending:
            signal.abort()
        await asyncio.gather(*(task for task, _ in pending), return_exceptions=True)

    async def create_terminal(self, **_: object) -> None:
        # SDK treats omitted terminal callbacks as optional successful no-ops.
        raise acp.RequestError(-32601, "Method not found")

    terminal_output = release_terminal = wait_for_terminal_exit = kill_terminal = create_terminal

    async def close(self) -> None:
        task = self._close_task
        if task is None:
            process = self.process
            if process is None:
                return
            self.process = None
            task = self._close_task = asyncio.create_task(self._close_process(process))
        if await _complete_despite_cancellation(task):
            raise asyncio.CancelledError

    async def _close_process(self, process: ToolProcess) -> None:
        try:
            await self._settle_permissions()
            for task in self.tasks:
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
        finally:
            try:
                try:
                    # Flush zeta's last frames and send stdin EOF, then let the agent exit on its own.
                    if self.connection is not None:
                        await self.connection.close()
                    elif process.stdin is not None:
                        process.stdin.close()
                    async with asyncio.timeout(EXIT_GRACE_SECONDS):
                        await process.wait_leader_exit()
                except TimeoutError:
                    pass
                finally:
                    if not await process.stop(_STOP_GRACE_SECONDS):
                        raise ExternalTreeUnproven
            finally:
                process.close_pipes()
                self._finish_process("closing", process)
            await await_joined_offload(clear_external_record, self.directory)


def _title(title: str | None) -> str:
    return _safe_text(title or "").replace("\n", " ").replace("\t", " ") or "external operation"


def _safe_text(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or not unicodedata.category(c).startswith("C"))


def _error_text(error: acp.RequestError) -> str:
    """An agent error's code and message (plus string data) as one bounded printable line."""
    message = error.args[0] if error.args else ""
    data = error.data if isinstance(error.data, str) else ""
    text = " ".join(redact_secrets(redact_oauth_callbacks(_safe_text(f"code {error.code}: {message} {data}"))).split()).removesuffix(":")
    return text if len(text) <= _ERROR_CHARS else text[:_ERROR_CHARS - 3] + "..."


def _final_question(text: str) -> str | None:
    line = text.removesuffix("\n")
    prefix = "QUESTION: "
    if not line.startswith(prefix) or len(line.splitlines()) != 1 or "\n" in line or "\t" in line:
        return None
    question = line[len(prefix):]
    if not 1 <= len(question) <= 4_000 or question != question.strip() or "QUESTION:" in question:
        return None
    return question


def _offered(values: list[str]) -> str:
    """The only path for peer text into an ACPError: bounded, whitelisted protocol tokens."""
    shown = [value if _TOKEN.fullmatch(value) else "<invalid>" for value in values[:_OFFERED]]
    more = f", +{len(values) - _OFFERED} more" if len(values) > _OFFERED else ""
    return (", ".join(shown) or "none") + more
