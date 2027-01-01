"""Prompt-toolkit composer setup and input parsing."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from contextlib import aclosing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from prompt_toolkit.application import get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding.vi_state import InputMode
from rich.text import Text

from ..core.abort import AbortSignal
from ..core.slash import compaction_row_text
from ..input_redaction import redact_oauth_callbacks
from ..media.image_policy import image_policy_for_provider
from ..models.catalog import provider_for_model
from ..protocol.types import (
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    MESSAGE_ORIGIN_METADATA,
    ErrorInfo,
    ImageContent,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    is_passive_harness_message,
    with_message_origin,
)
from ..submission.notification_retry import NotificationFailure, NotificationOutcome
from . import theme
from ._attachments import (
    ATTACHMENT_TOKEN_RE,
    _attachment_path,
    build_user_message,
    prepare_attachments,
)
from .checkpoints import StoredRowEcho
from .completion import (
    ComposerCompleter,
    DollarSkillCompleter,
    PathCompleter,
    SlashCompleter,
)
from .key_bindings import (
    FullScreenPromptSession,
    VimCursorShapeConfig,
    build_key_bindings,
)
from .paste_runtime import StagedImage
from .render import (
    NotificationDisposition,
    is_retryable_error,
    render_event,
    system_row,
)
from .user import rendered_user_text, user_message

SPINNER_INTERVAL = 0.2
# Running tool output paints at the child-event rate: a fast writer emits one
# update per pipe chunk, and a paint per chunk costs most of the TUI thread.
TOOL_OUTPUT_PAINT_INTERVAL = 0.1
AGENT_TRANSCRIPT_REFRESH_INTERVAL = 1.0
_LOGGER = logging.getLogger(__name__)

__all__ = [
    "ComposerCompleter",
    "DollarSkillCompleter",
    "FullScreenPromptSession",
    "PathCompleter",
    "SlashCompleter",
    "VimCursorShapeConfig",
    "build_key_bindings",
]


class TurnConsumerMixin:
    """Consume loop events and preserve failed-turn recovery state."""

    _stream_invalidation_handle: asyncio.TimerHandle | None = None
    _stream_invalidation_pending = False
    _background_invalidation_handle: asyncio.TimerHandle | None = None
    _tool_invalidation_handle: asyncio.TimerHandle | None = None
    _tool_invalidation_pending = False
    _compaction_markers_seen = 0

    def _schedule_stream_invalidation_release(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._stream_invalidation_handle = None
            return
        self._stream_invalidation_handle = loop.call_later(
            1 / 60, self._release_stream_invalidation
        )

    def _release_stream_invalidation(self) -> None:
        self._stream_invalidation_handle = None
        if self._stream_invalidation_pending:
            self._stream_invalidation_pending = False
            self._invalidate_prompt()
            self._schedule_stream_invalidation_release()

    def _invalidate_stream_prompt(self) -> None:
        """Request at most one active-stream paint per 60 Hz frame."""

        if self._stream_invalidation_handle is None:
            self._invalidate_prompt()
            self._schedule_stream_invalidation_release()
        else:
            self._stream_invalidation_pending = True

    def _finish_stream_invalidation(self) -> None:
        """Paint final stream state immediately rather than waiting for a frame."""

        if self._stream_invalidation_handle is not None:
            self._stream_invalidation_handle.cancel()
            self._stream_invalidation_handle = None
        self._stream_invalidation_pending = False
        self._invalidate_prompt()

    def _invalidate_tool_output_prompt(self) -> None:
        """Paint running tool output now, then at most once per tool frame."""

        if self._tool_invalidation_handle is not None:
            self._tool_invalidation_pending = True
            return
        self._invalidate_prompt()
        self._schedule_tool_invalidation_release()

    def _schedule_tool_invalidation_release(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._tool_invalidation_handle = loop.call_later(
            TOOL_OUTPUT_PAINT_INTERVAL, self._release_tool_invalidation
        )

    def _release_tool_invalidation(self) -> None:
        self._tool_invalidation_handle = None
        if self._tool_invalidation_pending:
            self._tool_invalidation_pending = False
            self._invalidate_prompt()
            self._schedule_tool_invalidation_release()

    def _cancel_tool_invalidation(self) -> None:
        """Drop a pending tool-output frame; the caller paints the newer state."""

        if self._tool_invalidation_handle is not None:
            self._tool_invalidation_handle.cancel()
            self._tool_invalidation_handle = None
        self._tool_invalidation_pending = False

    def _invalidate_background_prompt(self) -> None:
        """Coalesce visible background changes to ten paints per second."""

        if self._fork_controller is not None and not self._fork_controller.is_visible(
            self
        ):
            return
        if self._background_invalidation_handle is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._background_invalidation_handle = loop.call_later(
            0.1, self._flush_background_invalidation
        )

    def _flush_background_invalidation(self) -> None:
        self._background_invalidation_handle = None
        if not getattr(self, "_closed", False):
            self._presenter.refresh_active_agents()
            self._agent_navigation.transcript_control.render_live_text()
            self._invalidate_prompt()

    def _finish_background_invalidation(self) -> None:
        """Paint an approval or completed child event without waiting."""

        self._cancel_background_invalidation()
        self._flush_background_invalidation()

    def _cancel_background_invalidation(self) -> None:
        handle = self._background_invalidation_handle
        if handle is not None:
            handle.cancel()
            self._background_invalidation_handle = None

    async def _pulse_spinner(self) -> None:
        last_agent_refresh = 0.0
        while True:
            try:
                await asyncio.wait_for(
                    self._spinner_reset.wait(), timeout=SPINNER_INTERVAL
                )
            except TimeoutError:
                if self._spinner_active:
                    self._spinner_frame += 1
                    now = asyncio.get_running_loop().time()
                    if (
                        self._presenter.has_active_agent
                        and now - last_agent_refresh
                        >= AGENT_TRANSCRIPT_REFRESH_INTERVAL
                    ):
                        try:
                            await self._presenter.refresh_active_agent_transcripts()
                        except Exception:
                            if not getattr(self, "_agent_refresh_error_logged", False):
                                _LOGGER.exception("active agent transcript refresh failed")
                                self._agent_refresh_error_logged = True
                        last_agent_refresh = now
                    self._invalidate_prompt()
            else:
                self._spinner_reset.clear()

    async def _consume_turn(
        self,
        user_text: str,
        *,
        user_message: Message | None = None,
        persist_user_message: bool = True,
        abort_signal: Any | None = None,
        notification: bool = False,
        suppress_errors: bool = False,
    ) -> NotificationOutcome:
        if not notification:
            user_text, user_message = self._consume_macro_receipts(
                user_text, user_message
            )
        self._abort_requested = False
        self._turn_had_visible_output = False
        self._loop_state = "streaming"
        self._repaint_accounts_picker()
        self._streaming = True
        self._spinner_active = True
        turn_abort_signal = (
            abort_signal
            or self.loop.tool_registry.abort_signal.registry.new_generation()
        )
        self._standalone_abort_signal = turn_abort_signal
        spinner_task = asyncio.create_task(self._pulse_spinner())
        origin = (
            MessageOrigin(
                user_message.metadata.get(
                    MESSAGE_ORIGIN_METADATA, MessageOrigin.UNKNOWN.value
                )
            )
            if user_message is not None
            else MessageOrigin.USER
        )
        retry_message = user_message or with_message_origin(
            Message(
                role=MessageRole.USER,
                content=[TextContent(user_text)],
            ),
            origin,
        )
        turn_failed = False
        notification_failure: NotificationFailure | None = None
        try:
            events = (
                self.loop.run_notification_turn(abort_signal=turn_abort_signal)
                if notification
                else self.loop.run_turn(
                    user_text,
                    origin=origin,
                    user_message=user_message,
                    persist_user_message=persist_user_message,
                    abort_signal=turn_abort_signal,
                )
            )
            async with aclosing(
                self.foreground_event_publisher.events(events)
            ) as event_stream:
                async for event in event_stream:
                    if notification and event.type is StreamEventType.ERROR:
                        notification_failure = NotificationFailure(
                            event.error or ErrorInfo("backend_error", "notification turn failed"),
                            event.data,
                        )
                    elif (
                        notification
                        and event.type is StreamEventType.MESSAGE_END
                        and event.data.get("stop_reason") == "refusal"
                    ):
                        notification_failure = NotificationFailure(
                            ErrorInfo("refusal", "provider refused the notification turn")
                        )
                    self._update_usage(event)
                    self._usage_tracker.record(event.type, self.model)
                    self._prepare_stream_event(event)
                    stop_after_tool = self._handle_tool_event(event)
                    if self.verbose:
                        self._print(
                            Text(
                                json.dumps(event.to_dict(), sort_keys=True), style=theme.DIM
                            )
                        )
                    if event.type is StreamEventType.MESSAGE_START:
                        self._settle_pending_answer(end=True)
                    if event.type is StreamEventType.MESSAGE_UPDATE:
                        # Streamed output belongs to the next assistant row stored.
                        self._pending_answer.begin(self.loop.store.active_branch_length())
                        self._consume_text(event)
                        self._invalidate_stream_prompt()
                        continue
                    if event.type is StreamEventType.AGENT_START:
                        self._compaction_markers_seen = self.loop.store.compaction_marker_count()
                    elif event.type is StreamEventType.TURN_START:
                        self._todo_widget.turn_boundary()
                        self._spinner_frame = 0
                        self._spinner_reset.set()
                        self._streaming = True
                    elif event.type is StreamEventType.COMPACTION_START:
                        self._loop_state = "compacting"
                    elif event.type is StreamEventType.COMPACTION_END:
                        self._loop_state = "streaming"
                        self._echo_new_compaction_marker()
                    elif event.type is StreamEventType.MESSAGE_END:
                        answer_rows = self._presenter.answer_rows
                        # Read after the finish: it ends a thought still streaming.
                        self._finish_message(event)
                        self._pending_answer.ended(answer_rows, self._presenter.thought_rows)
                        self._streaming = False
                        self._finish_stream_invalidation()
                    elif event.type is StreamEventType.AGENT_END:
                        self._reset_stream_state()
                        self._loop_state = "idle"
                        if not turn_failed:
                            self._failed_turn = None
                        if not self._turn_had_visible_output and not notification:
                            self._print_notice(Text("no response", style=theme.CHROME))
                            self._turn_had_visible_output = True
                    if event.type is StreamEventType.AGENT_NOTIFICATION:
                        await self._present_agent_notification(event, blank_before=True)
                    elif event.type not in {
                        StreamEventType.TOOL_APPROVAL_START,
                        StreamEventType.TOOL_APPROVAL_END,
                        StreamEventType.TOOL_EXECUTION_UPDATE,
                        StreamEventType.TOOL_EXECUTION_END,
                        StreamEventType.TOOL_EXECUTION_START,
                    }:
                        rendered = render_event(event)
                        if rendered is not None:
                            self._turn_had_visible_output |= (
                                event.type is StreamEventType.MESSAGE_END
                                and bool(event.data.get("truncated"))
                            )
                            if event.type in {
                                StreamEventType.AGENT_END,
                                StreamEventType.ERROR,
                            }:
                                turn_failed |= await self._print_special_event(
                                    event,
                                    rendered,
                                    suppress_errors=suppress_errors or notification,
                                    user_text=user_text,
                                    retry_message=retry_message,
                                )
                            else:
                                self._print_event_row(event, rendered, blank_before=None)
                    if event.type is StreamEventType.ACCOUNT_FAILOVER and "agent_instance_id" not in event.data:
                        # this session's own failover: the header follows the model it now runs on
                        self._follow_root_failover(event.data)
                    if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
                        self._invalidate_tool_output_prompt()
                        continue
                    self._cancel_tool_invalidation()
                    self._invalidate_prompt()
                    if event.type is StreamEventType.TOOL_EXECUTION_END and stop_after_tool:
                        break
        except asyncio.CancelledError:
            self._flush_stream_kind(preserve_inline=True)
            self._presenter.reset_assistant_unit()
            self._reset_stream_state()
            self._loop_state = "interrupted"
            self._print_unit(Text("[aborted]", style=theme.WARNING))
            raise
        except Exception as exc:
            if notification:
                notification_failure = NotificationFailure(exc)
            self._flush_stream_kind(preserve_inline=True)
            self._presenter.reset_assistant_unit()
            self._reset_stream_state()
            self._loop_state = "idle"
            self._print_ui_error(exc, suppress=suppress_errors)
        finally:
            self._settle_pending_answer(end=True)
            self._usage_tracker.record_compaction(self.model)
            self._presenter.clear_active_tool_calls()
            self._discard_tool_region()
            self._presenter.reset_assistant_message()
            self._abort_requested = False
            self._streaming = False
            self._spinner_active = False
            self._repaint_accounts_picker()
            if self._standalone_abort_signal is turn_abort_signal:
                self._standalone_abort_signal = None
            spinner_task.cancel()
            await asyncio.gather(spinner_task, return_exceptions=True)
            self._cancel_tool_invalidation()
            self._finish_stream_invalidation()
        return notification_failure

    def _follow_root_failover(self, data: Mapping[str, Any]) -> None:
        model = data.get("to_model")
        if isinstance(model, str) and model != self.model:
            self.model = model
            self.provider = provider_for_model(model)

    async def _present_agent_notification(
        self, event: StreamEvent, *, blank_before: bool
    ) -> bool:
        """Show a notification card once; return whether it printed a visible row.

        A durable card writes its presentation marker first and prints as an echo
        of that row, where history shows it again. A failed write prints a notice.
        """
        notification_id = self._stored_notification_id(event)
        if notification_id is None:
            return self._present_unstored_notification(event, blank_before=blank_before)
        if self.loop.store.is_agent_notification_presented_to_tui(notification_id):
            return False
        projected = self._presenter.project_agent_notification(event)
        if projected is None:
            return False
        visible = projected is not NotificationDisposition.SUPPRESSED
        marker = self._settle_tui_notifications([notification_id])
        cancelled = False
        # Off the loop; a cancel waits for the write, so the card is never lost.
        while not marker.done():
            try:
                # wait, unlike await, never raises the write's own error here.
                await asyncio.wait((marker,))
            except asyncio.CancelledError:
                cancelled = True
        stored = not marker.cancelled() and marker.exception() is None
        if stored and (
            not marker.result()
            or any(self._root_pager.holds(row) for row in (notification_id, *marker.result()))
        ):
            # Another presentation printed the card first, or a repaint during the
            # write showed it at its own row or at its marker row.
            visible = False
        if visible:
            self._print_event_row(event, projected, blank_before=blank_before, stored=stored)
        marker.result()
        if cancelled:
            raise asyncio.CancelledError
        return visible

    def _stored_notification_id(self, event: StreamEvent) -> str | None:
        notification_id = event.data.get("notification_id")
        if isinstance(notification_id, str) and (
            notification_id in self.loop.store.delivery_fold.notification_ids
        ):
            return notification_id
        return None

    def _present_unstored_notification(self, event: StreamEvent, *, blank_before: bool) -> bool:
        """Print a card the store does not hold, as a notice; return whether it showed.

        A harness notice names its own stored row: when history already shows that
        row (a startup rebuild ran before the deferred notice), it does not print again.
        """
        row = event.data.get("notification_id")
        if isinstance(row, str) and self._root_pager.holds(row):
            return False
        projected = self._presenter.project_agent_notification(event)
        if projected is None or projected is NotificationDisposition.SUPPRESSED:
            return False
        self._print_event_row(event, projected, blank_before=blank_before)
        return True

    async def _print_special_event(
        self,
        event: StreamEvent,
        rendered: Any,
        *,
        suppress_errors: bool,
        user_text: str,
        retry_message: Message,
    ) -> bool:
        if not (suppress_errors and event.type is StreamEventType.ERROR):
            self._print_event_row(
                event,
                rendered,
                blank_before=False,
                stored=self._failed_turn_stored(event.error),
            )
            if event.type is StreamEventType.ERROR:
                self._turn_had_visible_output = True
        if event.type is not StreamEventType.ERROR or not is_retryable_error(
            event.error
        ):
            return False
        self._failed_turn = (user_text, retry_message)
        self._turn_had_visible_output = True
        return True

    def _failed_turn_stored(self, error: ErrorInfo | None) -> bool:
        """The loop stores a failed-turn row before it yields most, not all, turn errors."""
        if error is None:
            return False
        store = self.loop.store
        for ref in reversed(store.branch_refs()):
            if ref.type != "message":
                continue
            message = Message.from_dict(store.entry(ref).data["message"])
            # Skip only the cancelled tool results and harness rows the loop appends after the failed row.
            if message.role is MessageRole.TOOL_RESULT or (
                message.role is MessageRole.SYSTEM and is_passive_harness_message(message)
            ):
                continue
            metadata = message.metadata
            return bool(metadata.get(FAILED_TURN_MARKER)) and metadata.get(FAILED_TURN_ERROR) == error.to_dict()
        return False

    def _print_ui_error(self, exc: Exception, *, suppress: bool) -> None:
        if suppress:
            return
        try:
            message = str(exc).strip() or type(exc).__name__
        except Exception:
            message = "unexpected ui error"
        event = StreamEvent(StreamEventType.ERROR, error=ErrorInfo("ui_error", message))
        self._print_event_row(event, render_event(event), blank_before=False)


@dataclass(frozen=True, slots=True)
class UndoCandidate:
    """Keep submitted text and attachment references available for undo."""

    text: str
    attachment_paths: tuple[Path, ...] = ()
    attachment_tokens: tuple[tuple[str, Path], ...] = ()
    next_image_token: int = 1
    submission_id: int | None = None

    @classmethod
    def from_message(
        cls,
        text: str,
        message: Message,
        attachment_tokens: Mapping[str, Path],
        next_image_token: int,
        *,
        submission_id: int | None = None,
    ) -> UndoCandidate:
        paths = tuple(
            dict.fromkeys(
                _attachment_path(Path(block.path))
                for block in message.content
                if isinstance(block, (TextContent, ImageContent))
                and block.path is not None
            )
        )
        path_set = set(paths)
        tokens = tuple(
            (token, _attachment_path(path))
            for token, path in attachment_tokens.items()
            if _attachment_path(path) in path_set
        )
        return cls(text, paths, tokens, next_image_token, submission_id)


class ComposerAttachmentMixin:
    """Attachment behavior shared by the TUI composition root."""

    def abort_active(self, submission_id: int | None = None) -> None:
        if submission_id is None and self._picker_loading is not None:
            # A picker's rows load outside the pipeline; ctrl+c stops the load
            # as it stopped the slash command that loaded them.
            self._stop_picker_load()
        if submission_id is None and not self._submissions.active:
            task = self._active_task
            if task is None or task.done():
                return
            signal = getattr(self, "_standalone_abort_signal", None)
            if signal is not None:
                signal.abort()
            self.loop.abort(foreground_only=True)
            for request in self.pending_approvals:
                if self._approval_policy is not None:
                    self._approval_policy.abort(request.key)
                self.loop.finalize_canceled(request.tool_call)
            if self._loop_state == "tool-running":
                self._abort_requested = True
            else:
                task.cancel()
            self._loop_state = "interrupted"
            self._invalidate_prompt()
            return
        self._submissions.abort(submission_id)

    def _restore_draft_state(self, draft: Any) -> None:
        self._pending_attachment_tokens = {
            token: Path(path) for token, path in draft.attachment_tokens
        }
        self._pending_attachments[:] = list(
            dict.fromkeys(self._pending_attachment_tokens.values())
        )
        self._next_image_token = draft.next_image_token

    def _capture_pending_attachment_state(
        self,
    ) -> tuple[tuple[Path, ...], tuple[tuple[str, Path], ...], int]:
        state = (
            tuple(self._pending_attachments),
            tuple(self._pending_attachment_tokens.items()),
            self._next_image_token,
        )
        self._pending_attachments.clear()
        self._pending_attachment_tokens.clear()
        self._next_image_token = 1
        return state

    def _restore_pending_attachment_state(
        self,
        paths: tuple[Path, ...],
        tokens: tuple[tuple[str, Path], ...],
        next_image_token: int,
    ) -> None:
        self._pending_attachments[:] = paths
        self._pending_attachment_tokens = dict(tokens)
        self._next_image_token = next_image_token

    def _release_attachment_paths(self, paths: tuple[Path, ...]) -> None:
        for path in paths:
            self._delete_staged_attachment(path)

    def _attach_draft_state(self, buffer: Buffer, draft: Any) -> None:
        self._restore_draft_state(draft)
        self._draft.attach(
            buffer,
            state_provider=lambda: (
                self._pending_attachment_tokens,
                self._next_image_token,
            ),
        )

    @staticmethod
    def _display_attachment_path(path: Path) -> str:
        value = str(path)
        if len(value) <= 80:
            return value
        return f".../{path.name}"[-80:]

    def _finish_image_paste(self, staged: StagedImage) -> str:
        token = f"[Image #{self._next_image_token}]"
        self._next_image_token += 1
        self._pending_attachments.append(staged.path)
        self._pending_attachment_tokens[token] = staged.path
        return token

    async def slash_paste(self, args: str) -> str:
        if args.strip():
            return "paste unavailable: /paste does not take arguments"
        session = self._active_session
        buffer = session.app.current_buffer if session is not None else None
        return await self._paste_runtime.paste(buffer)

    def _paste_from_keybinding(self, event: Any | None = None) -> None:
        if self._reject_during_startup_replay("paste"):
            return
        buffer = event.current_buffer if event is not None else None
        self._paste_runtime.start(buffer)

    def _delete_staged_attachment(self, path: Path) -> None:
        self._paste_runtime.delete(path)

    def _pending_paths_for(
        self,
        value: str,
        *,
        pending_attachments: list[Path] | None = None,
        pending_attachment_tokens: dict[str, Path] | None = None,
    ) -> tuple[list[Path], tuple[Path, ...], dict[str, Path]]:
        attachments = (
            self._pending_attachments
            if pending_attachments is None
            else pending_attachments
        )
        tokens = (
            self._pending_attachment_tokens
            if pending_attachment_tokens is None
            else pending_attachment_tokens
        )
        mapped_paths = set(tokens.values())
        cancelled_paths: set[Path] = set()
        for token, path in tuple(tokens.items()):
            if token not in value:
                del tokens[token]
                cancelled_paths.add(path)
        remaining_mapped_paths = set(tokens.values())
        discarded_paths = tuple(cancelled_paths - remaining_mapped_paths)
        attachments[:] = [
            path
            for path in attachments
            if path not in mapped_paths or path in remaining_mapped_paths
        ]

        token_paths = sorted(
            ((value.index(token), path) for token, path in tokens.items()),
            key=lambda item: item[0],
        )
        selected_paths = [path for _, path in token_paths]
        selected_paths.extend(
            path for path in attachments if path not in remaining_mapped_paths
        )
        return selected_paths, discarded_paths, dict(tokens)

    async def _prepare_user_message(
        self,
        value: str,
        *,
        pending_attachments: list[Path] | None = None,
        pending_attachment_tokens: dict[str, Path] | None = None,
        attachment_value: str | None = None,
    ) -> Message | None:
        source = value if attachment_value is None else attachment_value
        pending_paths, discarded_paths, pending_tokens = self._pending_paths_for(
            source,
            pending_attachments=pending_attachments,
            pending_attachment_tokens=pending_attachment_tokens,
        )
        if (
            not pending_paths
            and not discarded_paths
            and ATTACHMENT_TOKEN_RE.search(source) is None
        ):
            return build_user_message(
                value, self.loop.store.cwd, attachment_value=source
            )
        store = self.loop.store
        prepared_paths = self._paste_runtime.prepared_for(pending_paths)
        for path in discarded_paths:
            self._paste_runtime.forget(path)

        def prepare() -> Any:
            for path in discarded_paths:
                self._paste_runtime._delete_staged(
                    path, store.session_dir, store.directory_fd
                )
            return prepare_attachments(
                value,
                store.cwd,
                tuple(pending_paths),
                attachment_value=source,
                session_store=store,
                image_policy=image_policy_for_provider(self.provider),
                prepared_paths=prepared_paths,
                pending_tokens=pending_tokens,
            )

        prepared = await asyncio.to_thread(prepare)
        attachments = (
            self._pending_attachments
            if pending_attachments is None
            else pending_attachments
        )
        attachments[:] = prepared.publication
        for notice in prepared.notices:
            self._print_system(notice)
        return prepared.message

    def _clear_pending_attachments(self) -> None:
        mapped_paths = set(self._pending_attachment_tokens.values())
        for path in self._pending_attachments:
            if path not in mapped_paths:
                self._delete_staged_attachment(path)
        self._pending_attachments.clear()
        self._pending_attachment_tokens.clear()
        self._next_image_token = 1


    def _restore_composer(self, value: str) -> None:
        session = self._active_session or self._session
        if session is None:
            return
        session.app.current_buffer.set_document(Document(value, len(value)))

    def _restore_pending_submission(self, submission: Any) -> None:
        session = self._active_session or self._session
        buffer = session.app.current_buffer if session is not None else None
        self._draft.clear_submitted(submission.draft_revision)
        if buffer is not None and buffer.text:
            self._release_attachment_paths(submission.attachment_paths)
            self._print_system(
                f"undo kept the current draft; sent text: {submission.text}"
            )
            self._draft.schedule(buffer.text)
            return
        self._restore_composer(submission.text)
        self._restore_pending_attachment_state(
            submission.attachment_paths,
            submission.attachment_tokens,
            submission.next_image_token,
        )
        self._draft.schedule(
            submission.text,
            attachment_tokens=dict(submission.attachment_tokens),
            next_image_token=submission.next_image_token,
        )

    def undo_sent_turn(self) -> None:
        """Abort the current turn and restore its submitted text once."""

        if self._reject_during_startup_replay("undo"):
            return
        navigation = self._agent_navigation
        if navigation.child_view_active:
            # Undo acts on the root's turn; a child view must not abort it unseen.
            # The hint goes to the viewed child transcript (a root notice is hidden there); a page reload clears it.
            navigation.viewed_transcript.append(
                system_row("undo applies to the main session; return to it first")
            )
            return
        if not self._submissions.has_pending:
            candidate = self._undo_candidate
            if (
                candidate is None
                or self._active_task is None
                or self._active_task.done()
                or self._loop_state not in {"streaming", "compacting", "tool-running"}
            ):
                self._print_notice(
                    Text("undo unavailable: turn already completed", style=theme.DIM)
                )
                return
            self._undo_candidate = None
            self.abort_active(candidate.submission_id)
            session = self._active_session or self._session
            buffer = session.app.current_buffer if session is not None else None
            if buffer is not None and buffer.text:
                self._print_system(
                    f"undo kept the current draft; sent text: {candidate.text}"
                )
                self._draft.schedule(buffer.text)
                return
            self._restore_composer(candidate.text)
            self._pending_attachments[:] = list(candidate.attachment_paths)
            self._pending_attachment_tokens.clear()
            self._pending_attachment_tokens.update(candidate.attachment_tokens)
            self._next_image_token = candidate.next_image_token
            self._draft.schedule(candidate.text)
            return
        self._submissions.undo()

    def _print_user(self, user: str | Message) -> None:
        self._presenter.reset_assistant_unit()
        if isinstance(user, str):
            self._presenter.print_user(user_message(Text(user, style=theme.BODY)))
            return
        rendered = rendered_user_text(user)
        for block in user.content:
            if isinstance(block, TextContent) and block.path is not None:
                label = self._display_attachment_path(Path(block.path))
                rendered.append(
                    f"\n  file · {label} · {block.size or 0} bytes",
                    style="dim",
                )
        self._printing_prompt = user
        try:
            self._presenter.print_user(user_message(rendered))
        finally:
            self._printing_prompt = None

    def _consume_macro_receipts(
        self, user_text: str, user_message: Message | None
    ) -> tuple[str, Message | None]:
        if not self._macro_receipts:
            return user_text, user_message
        receipts = "\n".join(self._macro_receipts)
        self._macro_receipts.clear()
        user_text = f"{receipts}\n\n{user_text}"
        if user_message is None:
            return user_text, None
        content = [
            replace(block, text=user_text)
            if isinstance(block, TextContent) and block.path is None
            else block
            for block in user_message.content
        ]
        return user_text, replace(user_message, content=content)

    def _start_turn(
        self,
        user_text: str,
        *,
        user_message: Message | None = None,
        persist_user_message: bool = True,
        submission_id: int | None = None,
        abort_signal: Any | None = None,
        notification: bool = False,
        suppress_errors: bool = False,
    ) -> asyncio.Task[NotificationOutcome]:
        self._loop_state = "streaming"
        self._active_turn_submission_id = submission_id
        task = asyncio.create_task(
            self._consume_turn(
                user_text,
                user_message=user_message,
                persist_user_message=persist_user_message,
                abort_signal=abort_signal,
                notification=notification,
                suppress_errors=suppress_errors,
            )
        )
        self._active_task = task
        return task


class SubmissionMixin:
    """Translate composer callbacks into pipeline messages."""

    async def slash_mcp(self, args: str) -> str:
        if not args.strip() and self._full_screen_active():
            self._consume_overlay_submission()
            self.open_mcp_manager()
            return ""
        return await self.loop.slash_mcp(args)

    async def slash_mcp_prompt(self, name: str, arguments: dict[str, str]) -> str:
        return await self.loop.slash_mcp_prompt(name, arguments)

    async def slash_steer(self, args: str) -> str:
        if args.strip():
            return "/steer takes no text; it steers with the oldest queued message"
        navigation = self._agent_navigation
        if navigation.child_view_active:
            # A root notice is hidden in a child view; show it in the viewed transcript.
            navigation.viewed_transcript.append(
                system_row("/steer applies to the main session; press esc to return")
            )
            return ""
        result = await self._submissions.promote()
        if result == "no_turn":
            return "nothing to steer: no turn is running"
        if result == "nothing_queued":
            return "nothing queued; type a message and press shift+enter"
        return ""

    def _record_prompt(self, value: str, draft_revision: int | None = None) -> None:
        self._agent_navigation.transcript_control.prompt_history.append(
            self._viewed_session_path(), redact_oauth_callbacks(value)
        )
        if draft_revision is None:
            self._draft.clear()
        else:
            self._draft.clear_submitted(draft_revision)

    def _submit_input(
        self, value: str, *, internal: bool = False, steer: bool = False
    ) -> None:
        if self._remote_view is not None:
            command = value.strip().split(maxsplit=1)[0] if value.strip() else ""
            if command not in {"/detach", "/remote"}:
                self._print_on_screen("remote view is read only; use /detach first")
                return
        # Any submission retires an open model picker: its card would otherwise
        # linger with keys that no longer do anything.
        self._dismiss_model_picker()
        text, passthrough = parse_submission(redact_oauth_callbacks(value))
        if passthrough is not None:
            self._draft.mark_submitted()
            task = asyncio.create_task(self._run_shell_passthrough(passthrough))
            self._active_task = task
            task.add_done_callback(self._clear_active_task)
            return
        if text is None:
            if steer:
                # Shift+Enter on an empty composer steers with the oldest queued message.
                self._submissions.promote()
            return
        draft_revision = self._draft.mark_submitted()
        paths, tokens, next_image_token = self._capture_pending_attachment_state()
        self._submissions.submit(
            text,
            draft_revision=draft_revision,
            attachment_paths=paths,
            attachment_tokens=dict(tokens),
            next_image_token=next_image_token,
            steer=steer,
            internal=internal,
        )

    def _clear_active_task(self, task: asyncio.Task[Any]) -> None:
        if self._active_task is task:
            self._active_task = None

    async def _handle_prompt_value(self, value: str, *, steer: bool = False) -> None:
        if self._input_loop_active:
            self._submit_input(value, steer=steer)
            await asyncio.sleep(0)
            return
        text, passthrough = parse_submission(redact_oauth_callbacks(value))
        if passthrough is not None:
            self._draft.mark_submitted()
            await self._run_shell_passthrough(passthrough)
            return
        if text is None:
            return
        draft_revision = self._draft.mark_submitted()
        paths, tokens, next_image_token = self._capture_pending_attachment_state()
        await self._submissions.submit_text(
            text,
            draft_revision=draft_revision,
            attachment_paths=paths,
            attachment_tokens=dict(tokens),
            next_image_token=next_image_token,
            steer=steer,
        )




    def _set_pipeline_task(self, task: asyncio.Task[Any]) -> None:
        self._active_task = task

    def _record_macro_receipt(self, receipt: str) -> None:
        self._macro_receipts.append(receipt)

    def _echo_new_compaction_marker(self) -> None:
        # COMPACTION_END repeats on every step after one compaction; print each marker once.
        count = self.loop.store.compaction_marker_count()
        if count == self._compaction_markers_seen:
            return
        self._compaction_markers_seen = count
        marker = self.loop.store.latest_compaction_marker()
        if marker is not None and (row := compaction_row_text(marker)) is not None:
            # An echo of the stored row, so a reload shows that row in its place.
            self._print_unit(system_row(row))

    def _handle_slash_output(self, output: str) -> None:
        if self._fork_rebuilt:
            self._fork_rebuilt = False
        elif output.startswith("[Image #"):
            self._insert_paste_token(output)
        elif isinstance(output, StoredRowEcho):
            # The command stored this row: print an echo, so a reload shows it once.
            self._print_unit(system_row(output))
        elif output:
            self._print_system(output)

    @property
    def _preprocessing_tasks(self) -> dict[int, asyncio.Task[Any]]:
        return self._submissions.preprocessing_tasks

    @property
    def _preprocessing_task(self) -> asyncio.Task[Any] | None:
        return self._submissions.preprocessing_task

    @_preprocessing_task.setter
    def _preprocessing_task(self, value: asyncio.Task[Any] | None) -> None:
        del value

    @property
    def _inline_abort_signals(self) -> dict[int, AbortSignal]:
        return self._submissions.inline_abort_signals

    @property
    def _approval_owners(self) -> dict[str | tuple[str, str], int]:
        return self._submissions.approval_owners

    @property
    def _approval_queue(self) -> tuple[tuple[Any, UndoCandidate], ...]:
        return self._submissions.approval_queue

    @property
    def _queued(self) -> tuple[tuple[Any, UndoCandidate], ...]:
        return self._submissions.queued

    def _set_undo_candidate(self, candidate: UndoCandidate) -> None:
        self._undo_candidate = candidate

    def _restore_undo_candidate(self, candidate: UndoCandidate) -> None:
        session = self._active_session or self._session
        buffer = session.app.current_buffer if session is not None else None
        if buffer is not None and buffer.text:
            self._release_attachment_paths(candidate.attachment_paths)
            self._print_system(
                f"undo kept the current draft; sent text: {candidate.text}"
            )
            self._draft.schedule(buffer.text)
            return
        self._restore_composer(candidate.text)
        self._pending_attachments[:] = list(candidate.attachment_paths)
        self._pending_attachment_tokens.clear()
        self._pending_attachment_tokens.update(candidate.attachment_tokens)
        self._next_image_token = candidate.next_image_token
        self._draft.schedule(candidate.text)


def vim_state_label(vim_mode: bool) -> str | None:
    """Return the native prompt-toolkit vi state for the footer."""

    if not vim_mode:
        return None
    try:
        app = get_app()
    except RuntimeError:
        return "INSERT"
    if getattr(app, "editing_mode", EditingMode.VI) is not EditingMode.VI:
        return None
    buffer = getattr(app, "current_buffer", None)
    if buffer is not None and buffer.selection_state is not None:
        return "VISUAL"
    mode = getattr(getattr(app, "vi_state", None), "input_mode", None)
    return "NORMAL" if mode is InputMode.NAVIGATION else "INSERT"


def status_formatted_text(status: Text) -> FormattedText:
    """Convert Rich status spans into prompt-toolkit fragments."""

    fragments: list[tuple[str, str]] = []
    boundaries = {0, len(status.plain)}
    for span in status.spans:
        boundaries.update((span.start, span.end))
    ordered_boundaries = sorted(boundaries)
    for start, end in zip(ordered_boundaries, ordered_boundaries[1:]):
        styles = ["class:status-bar"]
        if status.style:
            styles.append(str(status.style))
        styles.extend(
            str(span.style)
            for span in status.spans
            if span.start <= start and end <= span.end
        )
        fragments.append((" ".join(styles), status.plain[start:end]))
    return FormattedText(fragments)


def parse_input(value: str) -> str | None:
    """Return a usable user turn, or None for blank input."""

    stripped = value.strip()
    return stripped or None


def parse_submission(value: str) -> tuple[str | None, str | None]:
    """Classify one composer submission.

    Returns ``(text, passthrough)``:

    * ``text`` — the composer text to submit through the pipeline, or ``None``
      when the input is blank or is a passthrough command (which never
      reaches the model). Whitespace is preserved so undo restores exactly
      what the user typed; the submission pipeline strips through
      :func:`parse_input` before sending to the model.
    * ``passthrough`` — a shell command to run as a one-off receipt (no model
      turn), or ``None`` when this is a normal submission.
    """

    stripped = value.strip()
    if not stripped:
        return None, None
    if stripped.startswith("!"):
        rest = stripped[1:]
        if rest.startswith("!"):
            return None, rest[1:].strip()
        return None, rest.strip()
    return value, None
