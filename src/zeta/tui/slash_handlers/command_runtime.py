"""Runtime lifecycle for custom command execution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ...core.abort import AbortSignal
from ...protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult

if TYPE_CHECKING:
    from ...core.commands.custom_commands import CustomCommand
    from ...submission.model import Submission

# Default timeout for ad-hoc ``!cmd`` passthrough commands from the composer.
PASSTHROUGH_TIMEOUT = 30.0


class CommandRuntimeMixin:
    """Run inline spans and custom exec commands for the TUI."""

    async def _run_macro_submission(
        self,
        command: CustomCommand,
        args: str,
        submission: Submission,
        abort_signal: AbortSignal,
    ) -> str:
        """Run a macro child owned by the submission pipeline."""

        from ...tools._shared.shell import forget_macro_display, register_macro_display

        call = ToolCall(
            f"macro-{uuid4().hex}",
            "bash",
            {"command": command.render_exec(args), "timeout": command.timeout},
        )
        register_macro_display(
            call.id, command=command.render(args), argv=tuple(args.split())
        )
        try:
            receipt = await self._run_shell_macro(
                command,
                call,
                abort_signal,
                submission.id,
            )
        finally:
            forget_macro_display(call.id)
        return receipt or ""

    async def slash_exec_macro(self, command: CustomCommand, args: str) -> str:
        """Run one custom shell macro through the normal bash safety path."""

        if self.active:
            return "macro unavailable while a turn is running"
        call = ToolCall(
            f"macro-{uuid4().hex}",
            "bash",
            {
                "command": command.render_exec(args),
                "timeout": command.timeout,
            },
        )
        from ...tools._shared.shell import register_macro_display

        register_macro_display(
            call.id,
            command=command.render(args),
            argv=tuple(args.split()),
        )
        abort_signal = self.loop.tool_registry.abort_signal.registry.new_generation()
        receipt = await self._run_shell_macro(command, call, abort_signal, None)
        if receipt is not None:
            self._record_macro_receipt(receipt)
        return ""

    async def _run_shell_macro(
        self,
        command: CustomCommand,
        call: ToolCall,
        abort_signal: AbortSignal,
        submission_id: int | None,
    ) -> str | None:
        log_path = self.loop.store.session_dir / f"macro-{call.id[6:]}.log"

        def lifecycle_sink(kind: str) -> None:
            event_type = {
                "approval_start": StreamEventType.TOOL_APPROVAL_START,
                "approval_end": StreamEventType.TOOL_APPROVAL_END,
                "execution_start": StreamEventType.TOOL_EXECUTION_START,
            }.get(kind)
            if event_type is None:
                return
            self._handle_tool_event(
                StreamEvent(
                    event_type,
                    tool_call=call,
                    data={
                        "macro": command.name,
                        "submission_id": submission_id,
                    },
                )
            )
            if kind == "approval_start":
                asyncio.get_running_loop().call_soon(self._present_pending_approvals)
            self._invalidate_prompt()

        def stream_sink(event: StreamEvent) -> None:
            event.data["macro"] = command.name
            event.data["submission_id"] = submission_id
            self._handle_tool_event(event)
            self._invalidate_prompt()

        from ...tools._shared.shell import forget_macro_display, run_shell_macro

        try:
            result = await run_shell_macro(
                self.loop.tool_registry,
                call,
                log_path,
                stream_sink=stream_sink,
                lifecycle_sink=lifecycle_sink,
                abort_signal=abort_signal,
                background=command.background,
            )
        except asyncio.CancelledError:
            result = ToolResult(
                call.id, "tool execution canceled", True, is_canceled=True
            )
        finally:
            if self._approval_policy is not None:
                self._approval_policy.forget_ephemeral(call.id)
            forget_macro_display(call.id)
        self._handle_tool_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=result,
                data={
                    "macro": command.name,
                    "submission_id": submission_id,
                },
            )
        )
        structured = result.structured_content or {}
        if result.is_canceled:
            status = "canceled"
        elif result.content.startswith("tool execution denied"):
            status = "denied"
        elif structured.get("status") == "running":
            status = "running"
        elif structured.get("timed_out") is True:
            status = "timeout"
        else:
            exit_code = structured.get("exit_code")
            status = f"exit {exit_code}" if exit_code is not None else "failed"
        if status == "running":
            task_id = structured.get("task_id")
            if isinstance(task_id, str):
                self._watch_background_macro(command, call, task_id, log_path)
            receipt = None
        else:
            receipt = f"ran /{command.name}, {status}"
        self._loop_state = "idle"
        self._streaming = False
        return receipt

    async def _run_shell_passthrough(self, command: str) -> None:
        """Run one ad-hoc ``!cmd`` passthrough via the exec-macro machinery.

        The empty command routes to the last passthrough so ``!!`` repeats
        the previous run (per pi's ``!!`` semantics documented in the vault
        note ``tools/harness-pi-coding-agent.md``). No model turn happens
        either way — the receipt lands in the transcript and is stitched
        into the next real user turn like any exec macro.
        """

        # A running model turn or preprocessing pipeline blocks the shell
        # passthrough: the composer's own dispatch task is not "active" for
        # this purpose, only in-flight submissions are.
        if self._submissions.active:
            self._print_system("passthrough unavailable while a turn is running")
            return
        target = command.strip()
        if not target:
            target = getattr(self, "_last_passthrough", "")
            if not target:
                self._print_system(
                    "passthrough repeat unavailable: no previous ! command"
                )
                return
        else:
            self._last_passthrough = target
        call = ToolCall(
            f"passthrough-{uuid4().hex}",
            "bash",
            {"command": target, "timeout": PASSTHROUGH_TIMEOUT},
        )
        from ...tools._shared.shell import (
            forget_macro_display,
            register_macro_display,
            run_shell_macro,
        )

        register_macro_display(call.id, command=target, argv=())
        abort_signal = self.loop.tool_registry.abort_signal.registry.new_generation()
        previous_abort_signal = getattr(self, "_standalone_abort_signal", None)
        self._standalone_abort_signal = abort_signal
        log_path = self.loop.store.session_dir / f"passthrough-{call.id[12:]}.log"

        def lifecycle_sink(kind: str) -> None:
            event_type = {
                "approval_start": StreamEventType.TOOL_APPROVAL_START,
                "approval_end": StreamEventType.TOOL_APPROVAL_END,
                "execution_start": StreamEventType.TOOL_EXECUTION_START,
            }.get(kind)
            if event_type is None:
                return
            self._handle_tool_event(
                StreamEvent(
                    event_type,
                    tool_call=call,
                    data={"passthrough": True},
                )
            )
            if kind == "approval_start":
                asyncio.get_running_loop().call_soon(self._present_pending_approvals)
            self._invalidate_prompt()

        def stream_sink(event: StreamEvent) -> None:
            event.data["passthrough"] = True
            self._handle_tool_event(event)
            self._invalidate_prompt()

        try:
            result = await run_shell_macro(
                self.loop.tool_registry,
                call,
                log_path,
                stream_sink=stream_sink,
                lifecycle_sink=lifecycle_sink,
                abort_signal=abort_signal,
            )
        except asyncio.CancelledError:
            result = ToolResult(
                call.id, "tool execution canceled", True, is_canceled=True
            )
        finally:
            if self._approval_policy is not None:
                self._approval_policy.forget_ephemeral(call.id)
            forget_macro_display(call.id)
            if self._standalone_abort_signal is abort_signal:
                self._standalone_abort_signal = previous_abort_signal
        self._handle_tool_event(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=result,
                data={"passthrough": True},
            )
        )
        structured = result.structured_content or {}
        if result.is_canceled:
            status = "canceled"
        elif result.content.startswith("tool execution denied"):
            status = "denied"
        elif structured.get("timed_out") is True:
            status = "timeout"
        else:
            exit_code = structured.get("exit_code")
            status = f"exit {exit_code}" if exit_code is not None else "failed"
        self._record_macro_receipt(f"ran !{target}, {status}")
        self._loop_state = "idle"
        self._streaming = False
        self._invalidate_prompt()

    def _watch_background_macro(
        self,
        command: CustomCommand,
        call: ToolCall,
        task_id: str,
        log_path: Path,
    ) -> None:
        instance_id = f"macro:{call.id}"
        cancellation: asyncio.Task[None] | None = None

        async def cancel() -> None:
            await self.loop.tool_registry.background_tasks.kill(
                task_id,
                cause="background macro canceled by the user",
                tui_presented=True,
            )

        def request_cancel() -> asyncio.Task[None]:
            nonlocal cancellation
            if cancellation is None:
                cancellation = asyncio.create_task(cancel())
            return cancellation

        async def watch() -> None:
            try:
                status_data = await self.loop.tool_registry.background_tasks.wait(task_id)
                metadata = self.loop.tool_registry.background_tasks.terminal_metadata(
                    task_id
                )
                phase = metadata[1] if metadata is not None else "natural_exit"
                exit_code = status_data.get("exit_code")
                note = status_data.get("note")
                if phase in {"task_kill", "session_shutdown"}:
                    status = "canceled"
                    text = f"background macro /{command.name} canceled"
                elif exit_code == 0:
                    status = "completed"
                    text = f"background macro /{command.name} completed"
                else:
                    status = "error"
                    text = f"background macro /{command.name} failed with exit {exit_code}"
                if isinstance(note, str) and note:
                    text += f": {note}"
                from ...agent.pending_delivery import NotificationInput

                await self.loop.step_delivery.produce(
                    NotificationInput(
                        "macro_completion",
                        {
                            "child_instance_id": instance_id,
                            "child_session_path": str(log_path),
                            "description": f"/{command.name}",
                            "status": status,
                            "text": f"{text}; log {log_path}",
                            "background_owner": "background_macro",
                            "background_phase": phase,
                            **({"note": note} if isinstance(note, str) else {}),
                        },
                    )
                )
            finally:
                try:
                    if cancellation is not None:
                        await cancellation
                finally:
                    self.loop._background_owner.unregister(instance_id)

        watcher = asyncio.create_task(watch())
        self.loop._background_owner.register(
            instance_id,
            request_cancel,
            watcher,
            description=f"/{command.name}",
        )
