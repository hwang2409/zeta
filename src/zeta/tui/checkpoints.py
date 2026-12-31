"""Checkpoint commands and transcript rebuilding for the terminal UI."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import RenderableType
from rich.text import Text

from ..agent.turn_limit import project_notification_data
from ..core.checkpoints import BranchInfo, ConversationIntegrityError, load_session_json
from ..core.checkpoints.workspace import (
    SIZE_NOTICE_THRESHOLD_BYTES,
    SNAPSHOT_MODE_GIT,
    WorkspaceRestoreRefused,
    WorkspaceSnapshot,
    WorkspaceSnapshotError,
    WorkspaceSnapshotStore,
    git_repo_root,
)
from ..core.context_parts.code_audit import code_projection, nested_call_data
from ..core.slash import compaction_row_text
from ..core.store._row_history import (
    NOTIFICATION_MARKERS,
    WATCH_RECEIPT,
    settling_marker_ids,
)
from ..protocol.types import (
    ASSISTANT_RESPONSE_ABORTED,
    ASSISTANT_RESPONSE_STATE,
    CODEX_OUTPUT_ITEMS_METADATA,
    FAILED_TURN_ERROR,
    FAILED_TURN_MARKER,
    ErrorInfo,
    Message,
    MessageRole,
    RedactedThinkingContent,
    StreamEvent,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    assistant_text,
    is_passive_harness_message,
    is_visible_harness_notice,
)
from ..runtime.loop.live_config import refresh_result
from . import theme
from .cards.base import strip_terminal_controls
from .render import (
    BACKGROUND_EVENTS_RENDERED_IMMEDIATELY,
    NotificationDisposition,
    approval_row_text,
    is_retryable_error,
    render_error_card,
    render_event,
    render_markdown,
    render_notification_context,
    render_thought,
)

if TYPE_CHECKING:
    from .transcript.paged_history import TUIHistoryPage

FORCE_FLAGS = frozenset({"--force", "-f", "!"})
_MAX_DEFERRED_TOOL_UPDATES = 64
_TOOL_EXECUTION_EVENTS = frozenset({
    StreamEventType.TOOL_EXECUTION_START,
    StreamEventType.TOOL_EXECUTION_UPDATE,
    StreamEventType.TOOL_EXECUTION_END,
})
_DEFERRED_NOTICE_EVENTS = BACKGROUND_EVENTS_RENDERED_IMMEDIATELY | {
    StreamEventType.AGENT_NOTIFICATION,
    StreamEventType.TOOL_APPROVAL_START,
    StreamEventType.TOOL_APPROVAL_END,
}
_LOGGER = logging.getLogger(__name__)


def _age(created_at: str) -> str:
    try:
        seconds = max(
            0,
            int(
                (datetime.now(UTC) - datetime.fromisoformat(created_at)).total_seconds()
            ),
        )
    except ValueError:
        return "age unknown"
    if seconds < 60:
        return f"{seconds}s ago"
    if seconds < 3_600:
        return f"{seconds // 60}m ago"
    if seconds < 86_400:
        return f"{seconds // 3_600}h ago"
    return f"{seconds // 86_400}d ago"


def _visible_harness_notice_text(message: Message) -> str | None:
    if not is_visible_harness_notice(message):
        return None
    return "\n".join(
        block.text for block in message.content if isinstance(block, TextContent)
    )


def _parse_force(args: str) -> tuple[str, bool]:
    """Return ``(remainder, forced)`` after peeling any force flag."""

    tokens = args.split()
    forced = False
    remaining: list[str] = []
    for token in tokens:
        if token in FORCE_FLAGS:
            forced = True
            continue
        remaining.append(token)
    return " ".join(remaining), forced


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes}B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f}KB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f}MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.2f}GB"


def session_replay_provider(path: Path) -> str | None:
    """Resolve a session's thought provider from its meta.json; call once per replay."""

    try:
        metadata = load_session_json(path / "meta.json")
    except ConversationIntegrityError:
        return None
    if not isinstance(metadata, dict):
        return None
    provider = metadata.get("provider")
    if provider not in {"claude", "codex"}:
        return None
    audit = metadata.get("override_audit")
    if isinstance(audit, list):
        for item in audit:
            if not isinstance(item, dict):
                continue
            change = item.get("provider")
            if (
                isinstance(change, dict)
                and change.get("from") in {"claude", "codex"}
                and change.get("to") in {"claude", "codex"}
                and change["from"] != change["to"]
            ):
                return None
    return provider


def replay_provider(message: Message, *, provider: str | None = None) -> str | None:
    """Resolve the provider that owns one persisted thought block."""

    if CODEX_OUTPUT_ITEMS_METADATA in message.metadata:
        return "codex"
    return provider if provider in {"claude", "codex"} else None


class StoredRowEcho(str):
    """A slash result that repeats the row its command just stored.

    It prints as an echo, not a notice: a reload shows the stored row instead.
    """


class CheckpointTranscriptMixin:
    """Add checkpoint commands and active-branch transcript rebuilding."""

    _closed: bool = False
    _startup_replay_active: bool = False
    _startup_rejections: list[str]
    _startup_runtime_events: list[tuple[str, Any]]
    _startup_submissions: list[tuple[str, bool, bool]]
    _startup_wake_pending: bool
    _workspace_snapshot_store: WorkspaceSnapshotStore | None = None
    _workspace_snapshot_cap: int | None = None
    # The progress label of a running workspace step that a cancel cannot stop.
    _uncancellable_step: str | None = None
    _uncancellable_step_noted: bool = False
    # The footer state that a running workspace step's progress label hides.
    _state_after_step: str = "idle"

    def _snapshots(self) -> WorkspaceSnapshotStore:
        if self._closed:
            raise WorkspaceSnapshotError("app is closed")
        if self._workspace_snapshot_store is None:
            self._workspace_snapshot_store = WorkspaceSnapshotStore(
                self.loop.store.session_dir,
                self.loop.store.session_id,
                cap=self._workspace_snapshot_cap,
                storage_lease=self.loop.store._storage_lease,
            )
        return self._workspace_snapshot_store

    def _checkpoint_snapshot(self, checkpoint_entry_id: str) -> WorkspaceSnapshot | None:
        """The workspace snapshot a checkpoint row names, so a rebuilt row keeps its detail."""

        try:
            return self._snapshots().by_checkpoint(checkpoint_entry_id)
        except (WorkspaceSnapshotError, OSError):
            return None

    def _branch_busy_refusal(self, verb: str) -> str | None:
        """Return why ``verb`` cannot change the branch or workspace now.

        Only a running turn or an open tool call blocks; an unanswered user
        prompt at the tip (after ``/fork <n>`` or a failed turn) does not.
        """

        if self.active:
            return f"{verb} unavailable while a turn is running"
        if self.loop.store.has_outstanding_tool_calls():
            return f"{verb} unavailable while a tool call is pending"
        return None

    async def slash_checkpoint(self, args: str) -> str:
        if refusal := self._branch_busy_refusal("checkpoint"):
            return refusal
        if args.strip() == "--reset":
            return await self._await_committed_branch_operation(
                self._reset_snapshot_state()
            )
        try:
            entry = self.loop.store.append_checkpoint(args.strip() or None)
        except ValueError as exc:
            return f"checkpoint failed: {exc}"
        return await self._await_committed_branch_operation(
            self._snapshot_checkpoint(entry), progress="saving snapshot"
        )

    async def _reset_snapshot_state(self) -> str:
        try:
            await asyncio.to_thread(self._snapshots().reset_corruption)
        except (WorkspaceSnapshotError, OSError) as exc:
            return f"snapshot state reset failed: {exc}"
        return "workspace snapshot state reset; valid snapshots retained"

    async def _snapshot_checkpoint(self, entry) -> str:
        # The checkpoint row is written on the loop; only the Git capture runs in a thread.
        label = entry.data["label"]
        try:
            snapshots = self._snapshots()
            snapshot = await asyncio.to_thread(
                snapshots.take,
                self.loop.store.bash_cwd,
                label=label,
                checkpoint_entry_id=entry.id,
            )
        except (WorkspaceSnapshotError, OSError) as exc:
            return StoredRowEcho(
                f"checkpoint '{label}' at seq {entry.seq} "
                f"(workspace snapshot skipped: {exc})"
            )
        return StoredRowEcho(_format_checkpoint_result(entry.seq, label, snapshot))

    async def slash_compact(self) -> str:
        """Force one compaction through the context assembler."""

        if self.active:
            return "compact unavailable while a turn is running"
        before = self.loop.store.compaction_marker_count()
        try:
            await self.loop.context_assembler.assemble_context(
                backend=self.loop.backend,
                force=True,
                bypass_eviction_hysteresis=True,
            )
        except Exception as exc:  # noqa: BLE001 - context assembler surface is broad
            return f"compact failed: {exc}"
        finally:
            self._usage_tracker.record_compaction(self.model)
        after = self.loop.store.compaction_marker_count()
        row = (
            compaction_row_text(self.loop.store.latest_compaction_marker())
            if after != before
            else None
        )
        if row is None:
            return "compact: nothing to compact"
        return StoredRowEcho(row)

    async def slash_refresh(self, args: str) -> str:
        """Apply skill and agent-profile edits to this session's prompt and tools."""

        del args
        if self.active:
            return "refresh unavailable while a turn is running"
        return refresh_result(await self.loop.refresh_live_config())

    def slash_fork(self, args: str) -> str | Awaitable[str]:
        if refusal := self._branch_busy_refusal("fork"):
            return refusal
        if self.loop.background_children_running:
            return "fork unavailable while background agents are running"
        selector, forced = _parse_force(args)
        selector = selector.strip()
        if not selector:
            return self._render_fork_picker()
        if selector.isdigit():
            return self._fork_from_message_index(int(selector), forced)
        # A missing or off-branch checkpoint is refused before the step shows progress.
        try:
            checkpoint = self.loop.store.resolve_checkpoint(selector)
        except ValueError as exc:
            return f"fork failed: {exc}"
        return self._complete_checkpoint_fork(
            selector, checkpoint, self._snapshots(), forced
        )

    def _render_fork_picker(self) -> str:
        forkpoints = self.loop.store.list_user_message_forkpoints()
        checkpoints = self.loop.store.list_checkpoints()
        if not forkpoints and not checkpoints:
            return "no user messages to fork from; run a turn first"
        snapshots = self._snapshots()
        lines: list[str] = []
        if forkpoints:
            lines.append("prior user messages on the active branch:")
            for index, entry, preview in forkpoints:
                snap_note = _snapshot_note(snapshots.by_checkpoint(entry.id))
                lines.append(
                    f"{index} · seq {entry.seq} · {snap_note} · {preview or '(empty)'}"
                )
        if checkpoints:
            lines.append("explicit checkpoint labels:")
            for entry, preview in checkpoints:
                snap_note = _snapshot_note(snapshots.by_checkpoint(entry.id))
                next_message = preview or "(no message after checkpoint)"
                lines.append(
                    f"{entry.data['label']} · seq {entry.seq} · "
                    f"{_age(entry.data['created_at'])} · {snap_note} · "
                    f"{next_message}"
                )
        lines.append(
            "use /fork <n> for a message index or /fork <label> for a checkpoint"
        )
        return "\n".join(lines)

    def _fork_from_message_index(
        self, index: int, forced: bool
    ) -> str | Awaitable[str]:
        forkpoints = self.loop.store.list_user_message_forkpoints()
        if index < 1 or index > len(forkpoints):
            return (
                f"fork failed: user message index out of range (1..{len(forkpoints)})"
            )
        _, source, _ = forkpoints[index - 1]
        snapshots = self._snapshots()
        target_snapshot = snapshots.by_checkpoint(source.id)
        return self._complete_message_fork(
            index, source, snapshots, target_snapshot, forced
        )

    async def _complete_message_fork(
        self, index, source, snapshots, target_snapshot, forced
    ) -> str:
        async def commit_and_rebuild() -> str:
            if target_snapshot is not None:
                dirty_warning = await asyncio.to_thread(
                    _dirty_guard, snapshots, self.loop.store.bash_cwd, forced
                )
                if dirty_warning is not None:
                    return dirty_warning
            refusal = await asyncio.to_thread(
                _restore_refusal, snapshots, target_snapshot, forced
            )
            if refusal is not None:
                return refusal
            try:
                entry = await self.loop.store.append_message_fork_async(source.id)
            except (ValueError, ConversationIntegrityError) as exc:
                return f"fork failed: {exc}"
            _, restore_note = await asyncio.to_thread(
                _restore_workspace,
                snapshots,
                target_snapshot,
                self.loop.store.bash_cwd,
                forced=forced,
            )
            await self._show_new_branch()
            header = (
                f"forked to user message {index} at seq {source.seq} "
                f"(label '{entry.data['label']}')"
            )
            if restore_note:
                return f"{header} ({restore_note})"
            return f"{header} · conversation-only, no workspace snapshot at this message"

        return await self._await_committed_branch_operation(
            commit_and_rebuild(), progress="restoring workspace"
        )

    async def _complete_checkpoint_fork(
        self, selector, checkpoint, snapshots, forced
    ) -> str:
        async def commit_and_rebuild() -> str:
            # With no snapshots this fork only changes the conversation.
            if snapshots.snapshots:
                dirty_warning = await asyncio.to_thread(
                    _dirty_guard, snapshots, self.loop.store.bash_cwd, forced
                )
                if dirty_warning is not None:
                    return dirty_warning
            target_snapshot = snapshots.by_checkpoint(checkpoint.id)
            refusal = await asyncio.to_thread(
                _restore_refusal, snapshots, target_snapshot, forced
            )
            if refusal is not None:
                return refusal
            try:
                entry = await self.loop.store.append_fork_async(selector)
            except ValueError as exc:
                return f"fork failed: {exc}"
            _, restore_note = await asyncio.to_thread(
                _restore_workspace,
                snapshots,
                target_snapshot,
                self.loop.store.bash_cwd,
                forced=forced,
            )
            await self._show_new_branch()
            message = (
                f"forked to checkpoint '{entry.data['label']}' at seq "
                f"{entry.data['from_seq']}"
            )
            if restore_note:
                return f"{message} ({restore_note})"
            return message

        return await self._await_committed_branch_operation(
            commit_and_rebuild(), progress="restoring workspace"
        )

    def slash_tree(self, args: str) -> str | Awaitable[str]:
        if self.active:
            return "tree unavailable while a turn is running"
        tokens = args.split()
        branches = self.loop.store.list_branches()
        if not tokens:
            return _render_branch_tree(branches)
        if len(tokens) != 1 or not tokens[0].isdigit():
            return "tree: usage /tree [n]"
        if refusal := self._branch_busy_refusal("tree"):
            return refusal
        if self.loop.background_children_running:
            return "tree unavailable while background agents are running"
        index = int(tokens[0])
        if index < 1 or index > len(branches):
            return f"tree: branch index out of range (1..{len(branches)})"
        target = branches[index - 1]
        if target.is_current:
            return f"tree: already on branch {index}"
        return self._switch_to_branch(index, target)

    async def _switch_to_branch(self, index, target) -> str:
        async def commit_and_rebuild() -> str:
            try:
                await self.loop.store.switch_to_branch_async(target.head.id)
            except (ValueError, ConversationIntegrityError) as exc:
                return f"tree: switch failed: {exc}"
            await self._show_new_branch()
            return f"switched to branch {index} (head seq {target.head.seq})"

        return await self._await_committed_branch_operation(commit_and_rebuild())

    async def _show_new_branch(self) -> None:
        # The abandoned branch's context size and usage do not describe this one.
        self.loop.context_assembler.reset_display_to_active_branch()
        self._usage.clear()
        await self._rebuild_transcript_async()
        self._fork_rebuilt = True

    async def _await_committed_branch_operation(
        self, operation: Awaitable[str], *, progress: str | None = None
    ) -> str:
        """Run ``operation`` to its end, even when the submission is cancelled.

        Its result is returned after a cancel too: the step ran, so the submission
        pipeline reports it instead of putting the command back in the composer.
        ``progress`` shows in the status bar while the step runs.
        """

        task = asyncio.create_task(operation)
        if progress is not None:
            self._state_after_step = self._loop_state
            self._loop_state = progress
            self._uncancellable_step = progress
            self._invalidate_prompt()
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    if (current := asyncio.current_task()) is not None:
                        current.uncancel()
                    self.note_uncancellable_step()
        finally:
            self._uncancellable_step = None
            self._uncancellable_step_noted = False
            if progress is not None and self._loop_state == progress:
                self._loop_state = self._state_after_step
                self._invalidate_prompt()
        return task.result()

    def note_uncancellable_step(self) -> None:
        """Say once per step that ctrl+c or Escape does not stop it; the step still finishes."""

        if self._uncancellable_step is None or self._uncancellable_step_noted:
            return
        self._uncancellable_step_noted = True
        self._print_system(
            f"{self._uncancellable_step} cannot be cancelled; it finishes on its own"
        )

    async def slash_undo(self, args: str) -> str:
        return await self._navigate_snapshot(args, verb="undo", past="undone")

    async def slash_redo(self, args: str) -> str:
        return await self._navigate_snapshot(args, verb="redo", past="redone")

    async def _navigate_snapshot(self, args: str, *, verb: str, past: str) -> str:
        remainder, forced = _parse_force(args)
        if remainder.strip():
            return f"{verb} unchanged: /{verb} accepts only --force"
        if refusal := self._branch_busy_refusal(verb):
            return refusal
        if self.loop.background_children_running:
            return f"{verb} unavailable while background agents are running"
        snapshots = self._snapshots()
        return await self._await_committed_branch_operation(
            asyncio.to_thread(
                _navigate_workspace,
                snapshots,
                self.loop.store.bash_cwd,
                verb=verb,
                past=past,
                forced=forced,
            ),
            progress="restoring workspace",
        )

    def retry_available(self) -> bool:
        """Return whether the last failed turn can be retried."""
        return self._failed_turn is not None and not self.active

    def retry_failed_turn(self) -> None:
        """Retry the last failed user message without appending it again."""

        if self._reject_during_startup_replay("retry") or not self.retry_available():
            return
        failed_turn = self._failed_turn
        self._failed_turn = None
        if failed_turn is not None:
            user_text, user_message = failed_turn
            self._active_task = asyncio.create_task(
                self._submissions.retry(user_text, user_message)
            )

    def request_exit(self) -> None:
        self._exit_requested = True
        self.abort_active()
        session = self._active_session
        if session is not None:
            future = session.app.future
            before_exit = getattr(self, "_before_prompt_exit", None)
            if (
                future is not None
                and not future.done()
                and before_exit is not None
            ):
                self._before_prompt_exit = None

                async def stop_before_exit() -> None:
                    try:
                        await before_exit()
                    finally:
                        if not future.done():
                            session.app.exit(exception=EOFError())

                asyncio.create_task(stop_before_exit())
            elif future is not None and not future.done():
                session.app.exit(exception=EOFError())

    def _begin_startup_replay(self) -> None:
        """Gate presenter mutations while the durable transcript is rebuilt."""

        self._startup_replay_active = True
        self._startup_rejections = []
        self._startup_runtime_events = []
        self._startup_wake_pending = False
        self._loop_state = "loading"

    def _reject_during_startup_replay(self, action: str) -> bool:
        if not self._startup_replay_active:
            return False
        self._startup_rejections.append(
            f"{action} unavailable while transcript is loading"
        )
        return True

    def _defer_startup_runtime_event(self, event: StreamEvent) -> bool:
        if not self._startup_replay_active:
            return False
        # Queue only what the live handler shows; child tool streams stay in the child.
        if event.type in _TOOL_EXECUTION_EVENTS:
            if event.data.get("agent_instance_id") is not None:
                return True
        elif event.type not in _DEFERRED_NOTICE_EVENTS:
            return True
        if event.type is StreamEventType.TOOL_EXECUTION_UPDATE:
            call_id = event.tool_call.id if event.tool_call is not None else None
            updates = [
                index
                for index, (kind, queued) in enumerate(self._startup_runtime_events)
                if kind == "event"
                and queued.type is StreamEventType.TOOL_EXECUTION_UPDATE
            ]
            matching = [
                index
                for index in updates
                if call_id is not None
                and self._startup_runtime_events[index][1].tool_call is not None
                and self._startup_runtime_events[index][1].tool_call.id == call_id
            ]
            if matching:
                del self._startup_runtime_events[matching[-1]]
            elif len(updates) >= _MAX_DEFERRED_TOOL_UPDATES:
                # Updates are replaceable; boundaries and notices are never evicted.
                del self._startup_runtime_events[updates[0]]
        self._startup_runtime_events.append(("event", event))
        return True

    def _defer_startup_notice(self, notice: Any, *, hook: bool = False) -> bool:
        if not self._startup_replay_active:
            return False
        self._startup_runtime_events.append(("hook" if hook else "notice", notice))
        return True

    def _finish_startup_replay(self, *, completed: bool) -> None:
        events = self._startup_runtime_events
        rejections = self._startup_rejections
        wake_pending = self._startup_wake_pending
        self._startup_replay_active = False
        self._startup_runtime_events = []
        self._startup_rejections = []
        self._startup_wake_pending = False
        self._loop_state = "idle"
        if not completed:
            return
        for kind, payload in events:
            if kind == "event":
                self._handle_background_event_now(payload)
            elif kind == "hook":
                self._print_hook_notice(payload)
            else:
                self._handle_background_notice(payload)
        if wake_pending:
            self._schedule_background_wake()
        for message in rejections:
            self._print_system(message)

    def _restore_startup_submissions(self) -> None:
        if not self._startup_submissions:
            return
        session = self._active_session
        if session is None:
            return
        values = [value for value, _internal, _steer in self._startup_submissions]
        if session.default_buffer.text:
            values.append(session.default_buffer.text)
        session.default_buffer.text = "\n".join(values)
        self._startup_submissions = []

    async def _prepare_prompt(self, *, resume_ui: bool) -> bool:
        try:
            replay_completed = (
                True if resume_ui else await self._rebuild_transcript_async()
            )
            if replay_completed is False or self._exit_requested:
                if not resume_ui:
                    self._finish_startup_replay(completed=False)
                self._restore_startup_submissions()
                return False
            self.loop.tool_registry.mcp_forms.set_tui(self._form_rows_changed)
            await self.loop.ensure_mcp_servers()
            if not self._startup_presented:
                self._present_startup_output()
                self._startup_presented = True
            self._present_pending_approvals()
            self.start_decisions_poll()
        except BaseException:
            if not resume_ui:
                self._finish_startup_replay(completed=False)
            self._restore_startup_submissions()
            raise
        if not resume_ui:
            self._finish_startup_replay(completed=True)
        self._invalidate_prompt()
        submissions, self._startup_submissions = self._startup_submissions, []
        for value, internal, steer in submissions:
            self._submit_input(value, internal=internal, steer=steer)
        return True

    def _settle_tui_notifications(self, notification_ids: list[str]) -> asyncio.Task[list[str]] | None:
        if not notification_ids:
            return None
        task = asyncio.create_task(
            self.loop.store.mark_agent_notifications_presented_to_tui_async(notification_ids)
        )
        self._history_marker_tasks.add(task)
        task.add_done_callback(self._history_marker_tasks.discard)
        return task

    def _rebuild_transcript(self) -> None:
        """Reset root paging after a branch or repair change."""

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._load_transcript_page(reset=True, root=True))
        else:
            loop.create_task(self._load_transcript_page(reset=True, root=True))

    async def _rebuild_transcript_async(self, *, batch_size: int = 1) -> bool:
        """Load only the newest bounded history page after first paint."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        await asyncio.sleep(0)
        if self._exit_requested:
            return False
        # A finder search typed during startup may have revealed the place the
        # user moved to: the first page must not replace it. Lines printed
        # during startup are live rows, not a place.
        if not (self._startup_replay_active and self._history_pages_resident()):
            await self._load_transcript_page(reset=True, root=True)
        return not self._exit_requested

    def _history_pages_resident(self) -> bool:
        """True once a page of stored history is resident; live rows do not count."""

        return any(
            not descriptor.key.startswith("live:")
            for descriptor in self._root_pager.descriptors
        )

    async def _load_transcript_page(
        self,
        *,
        reset: bool = False,
        root: bool = False,
        direction: str = "older",
        then: Callable[[], None] | None = None,
        keep_view: bool = False,
    ) -> None:
        """Read one page off-loop, then repaint the bounded resident window.

        `keep_view` is for a scroll press that meets the resident tail: the newer
        page goes under the rows shown now instead of moving the view to its tail.
        """

        control = self._agent_navigation.transcript_control
        pager = self._root_pager if root else control.history_pager
        path = self._viewed_session_path()
        transcript = self._transcript if root else self._viewed_transcript()
        if reset:
            endpoint = self.loop.store.active_branch_head_id() if pager is self._root_pager else None
            # Rows printed while startup replay runs (a panel command's answer)
            # are not history: the first page goes under them, not over them.
            pager.reset(endpoint_id=endpoint, keep_live=pager is self._root_pager and self._startup_replay_active)
            if root and not self._agent_navigation.child_view_active:
                control.prompt_history.bind(path, self._history_source, endpoint)
        if root:
            page = await self._read_root_rebuild()
            if page is None:
                return
        else:
            anchor = None if reset else transcript.durable_scroll_anchor
            page = await pager.load_past(direction, anchor and anchor[0])
        # An empty root rebuild still paints, so the old rows go away.
        if self._exit_requested or not (page.units or root):
            return
        same_view = path == self._viewed_session_path() and pager is control.history_pager
        if not root and not same_view:
            return
        if keep_view:
            # Here, not at the press: a frame during the read follows the tail again.
            transcript.stop_following_tail()
        self._paint_loaded_history(transcript, active=same_view)
        if root and same_view:
            # A row stored while this read was in flight counts as unread: read it now.
            self._request_history_edge("newer")
        if then is not None:
            then()
        if self._history_marker_tasks:
            await asyncio.gather(*tuple(self._history_marker_tasks))
        self._invalidate_prompt()

    async def _read_root_rebuild(self) -> TUIHistoryPage | None:
        """Read the first page of an explicit root rebuild; None when it lost the root.

        A view swap cancels the outgoing pager's reads, but a rebuild is not a view
        read, so it reads again. Only a newer rebuild or close takes the root over.
        """

        pager = self._root_pager
        # Set from the reset until the caller paints: the pager is empty then.
        self._root_rebuild = rebuild = object()
        try:
            while True:
                generation, source = pager.generation, pager.source
                try:
                    page = await pager.load()
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    page = None
                if (
                    self._exit_requested
                    or source is None
                    or source is not pager.source
                    or rebuild is not self._root_rebuild
                ):
                    return None
                if page is not None and generation == pager.generation:
                    return page
        finally:
            if self._root_rebuild is rebuild:
                self._root_rebuild = None

    def _paint_loaded_history(self, transcript, *, active: bool) -> None:
        # The place shown now, not at the read's start: a move during the read wins.
        restore_anchor = transcript.durable_scroll_anchor
        if active:
            self._render_active_resident_history()
        else:
            self._render_root_resident_history()
        if restore_anchor is not None:
            transcript.restore_durable_scroll_anchor(restore_anchor)

    def _render_resident_history(self) -> None:
        # An answer printed before its row was stored shows once: printed or stored.
        self._pending_answer.settle(self.loop.store)
        settled_notifications: list[str] = []
        self._presenter.clear()
        self._failed_turn = None
        units = tuple(unit for page in self._root_pager.pages for unit in page.units)
        entries = tuple(unit.value for unit in units if hasattr(unit.value, "type"))
        rendered = self._render_history_entries(entries, settled_notifications)
        self._rendering_history = True
        try:
            # Printed rows paint in page order: a notice right after its stored row.
            for unit in units:
                if hasattr(unit.value, "type"):
                    next(rendered)
                    continue
                # A printed row keeps its identity, so the view can be restored to
                # it after the next repaint, and a provisional echo becomes its
                # stored row once the store holds it.
                self._transcript.end_history_entry()
                self._transcript.begin_history_entry(unit.entry_id, unit.unit_ordinal)
                (adopted,) = self._transcript.adopt_units((unit.value,))
                # An answer still streaming writes on into its repainted row.
                self._presenter.adopt_repainted_unit(adopted)
                self._transcript.end_history_entry()
            for _ in rendered:
                pass
        finally:
            self._rendering_history = False
        self._settle_tui_notifications(settled_notifications)

    def _render_history_entries(
        self,
        branch: tuple[Any, ...],
        settled_notifications: list[str],
    ) -> Iterator[None]:
        """Render one already bounded, detached history page."""

        source = getattr(self, "_history_source", None)
        renderer = HistoryEntryRenderer(
            branch,
            presenter=self._presenter,
            print_unit=self._print_unit,
            print_user=self._print_user,
            print_system=self._print_system,
            provider=source.replay_provider if source is not None else None,
            offer_retry=True,
            checkpoint_snapshot=self._checkpoint_snapshot,
        )
        transcript = getattr(self, "_transcript", None)
        for entry in branch:
            if transcript is not None:
                transcript.begin_history_entry(entry.id)
            try:
                if (settled := renderer.render(entry)) is not None:
                    settled_notifications.append(settled)
                self._failed_turn = renderer.failed_turn
                yield
            finally:
                if transcript is not None:
                    transcript.end_history_entry()


class HistoryEntryRenderer:
    """Render stored history entries for the root replay and the child view."""

    def __init__(
        self,
        branch: tuple[Any, ...],
        *,
        presenter: Any,
        print_unit: Callable[..., Any],
        print_user: Callable[[Message], None],
        print_system: Callable[[str], None],
        provider: str | None,
        offer_retry: bool,
        replay_tool_results: bool = False,
        replay_tool_start: Callable[[str], bool] = lambda _call_id: False,
        checkpoint_snapshot: Callable[[str], WorkspaceSnapshot | None] = lambda _: None,
    ) -> None:
        self._presenter = presenter
        self._checkpoint_snapshot = checkpoint_snapshot
        self._print_unit = print_unit
        self._print_user = print_user
        self._print_system = print_system
        self._provider = provider
        self._offer_retry = offer_retry
        self._replay_tool_results = replay_tool_results
        self._replay_tool_start = replay_tool_start
        self._tool_calls: dict[str, ToolCall] = {}
        self._last_user: Message | None = None
        self._rendered_messages: set[str] = set()
        # A settled card shows at its settling marker, as serve shows it.
        self._settling = settling_marker_ids(
            (entry.type, entry.data["notification_id"], entry.id)
            for entry in branch
            if entry.type in NOTIFICATION_MARKERS
        )
        # The prompt a retry resends, when the last stored turn failed retryably.
        self.failed_turn: tuple[str, Message] | None = None

    def render(self, entry: Any) -> str | None:
        """Render one entry; return a notification id it showed for the first time."""

        if entry.type == "checkpoint":
            label = entry.data["label"]
            snapshot = self._checkpoint_snapshot(entry.id)
            self._print_system(
                f"checkpoint '{label}' at seq {entry.seq}"
                if snapshot is None
                else _format_checkpoint_result(entry.seq, label, snapshot)
            )
        elif entry.type == "fork":
            self._print_system(_fork_banner(entry))
        elif entry.type == "compaction":
            if (row := compaction_row_text(entry)) is not None:
                self._print_system(row)
        elif entry.type == "turn_end":
            text = {
                "user_stop": "turn stopped by the user",
                "error": "turn ended with an error",
                "disconnect": "turn ended when the controller disconnected",
            }.get(entry.data["reason"])
            if text is not None:
                self._print_system(text)
        elif entry.type != "message":
            return self._render_event_entry(entry)
        else:
            self._render_message(entry)
        return None

    def _render_event_entry(self, entry: Any) -> str | None:
        if entry.type == "session_tree_budget_window_event":
            event = StreamEvent(StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED, data=entry.data)
            self._print_unit(render_event(event), blank_before=True)
            return None
        if entry.type == "notification_context_associated":
            event = StreamEvent(StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED, data=entry.data)
            self._print_unit(render_event(event), blank_before=True)
            return None
        # A wake_start warning row keeps its cause for serve and the model; the TUI hides it.
        if entry.type == "warning" and entry.data.get("kind") == "transcript_recovery":
            self._print_system(
                "transcript recovered; preserved corrupt bytes in quarantine "
                f"{entry.data['quarantine_id']}"
            )
        elif entry.type == WATCH_RECEIPT:
            self._render_notification(entry.id, entry.data)
        elif entry.type == "notification" and entry.id not in self._settling:
            if self._render_notification(entry.id, entry.data):
                return entry.id
        elif (
            entry.type in NOTIFICATION_MARKERS
            and "notification" in entry.data
            and self._settling.get(entry.data["notification_id"]) == entry.id
        ):
            self._render_notification(entry.data["notification_id"], entry.data["notification"])
        elif entry.type == "approval_resolution" and "tool_name" in entry.data:
            text = approval_row_text(
                entry.data["decision"], entry.data["tool_name"], entry.data.get("tool_arguments")
            )
            if text is not None:
                self._print_system(text)
        return None

    def _render_notification(self, notification_id: str, stored: Any) -> bool:
        """Print one stored notification card; False when it renders nothing at all."""
        data = {"notification_id": notification_id, **project_notification_data(stored)}
        projected = self._presenter.project_agent_notification(
            StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=data)
        )
        if projected is None:
            return False
        if projected is not NotificationDisposition.SUPPRESSED:
            self._print_unit(projected, blank_before=True)
        return True

    def _render_message(self, entry: Any) -> None:
        message = entry.message
        if message is None:
            raise RuntimeError("TUI message projection is missing its message")
        from ..core.store.notification_context import CLAIMED_EVENT, claimed_event

        if (claim := claimed_event(message)) is not None:
            key = f"{entry.id}:{CLAIMED_EVENT}"
            if key not in self._rendered_messages:
                self._rendered_messages.add(key)
                self._print_unit(render_notification_context(claim, action="claimed"), blank_before=True)
            return
        if is_passive_harness_message(message):
            notice_text = _visible_harness_notice_text(message)
            if notice_text is not None:
                self._print_system(notice_text)
            return
        if message.role is MessageRole.USER:
            self.failed_turn = None
            self._last_user = message
        # A dependency row repeats a message for a later row on its page: a failed
        # turn's prompt for retry, a result's tool call. It shows only where the
        # message is not shown already, so a live tool card is not started twice.
        # A root dependency row holds one call of its owner, so a repeat still
        # records its calls for the results that follow.
        if entry.id in self._rendered_messages:
            self._tool_calls.update(
                (block.tool_call.id, block.tool_call)
                for block in message.content
                if isinstance(block, ToolUseContent)
            )
            return
        self._rendered_messages.add(entry.id)
        render_replayed_message(
            message,
            presenter=self._presenter,
            print_user=self._print_user,
            print_unit=self._print_unit,
            tool_calls=self._tool_calls,
            include_thoughts=True,
            replay_tool_results=self._replay_tool_results,
            replay_tool_start=self._replay_tool_start,
            provider=self._provider,
            entry_id=entry.id,
        )
        if message.role is not MessageRole.ASSISTANT:
            return
        if not message.metadata.get(FAILED_TURN_MARKER):
            self.failed_turn = None
            return
        error_value = message.metadata.get(FAILED_TURN_ERROR)
        error = (
            ErrorInfo.from_dict(error_value)
            if isinstance(error_value, dict)
            else ErrorInfo("backend_error", "provider failure")
        )
        if is_retryable_error(error) and self._last_user is not None:
            self.failed_turn = (assistant_text(self._last_user), self._last_user)
        else:
            self.failed_turn = None
        self._print_unit(
            render_error_card(
                StreamEvent(StreamEventType.ERROR, error=error), retry_hint=self._offer_retry
            )
        )


def render_replayed_message(
    message: Message,
    *,
    presenter: Any,
    print_user: Callable[[Message], None] | None = None,
    print_unit: Callable[[RenderableType | None], None],
    tool_calls: dict[str, ToolCall],
    include_thoughts: bool = False,
    replay_tool_results: bool = False,
    replay_tool_start: Callable[[str], bool] = lambda _call_id: False,
    provider: str | None = None,
    entry_id: str | None,
) -> None:
    """Render one persisted message through the live transcript pipeline.

    ``entry_id`` keys the fold state of the message's thoughts; it has no default so
    a caller that replays thoughts cannot drop it and collide fold keys.
    """

    message = _sanitize_replayed_message(message)
    provider = replay_provider(message, provider=provider)

    if message.role is MessageRole.USER:
        if print_user is not None:
            print_user(message)
        return
    if message.role is MessageRole.ASSISTANT:
        if include_thoughts:
            for index, block in enumerate(message.content):
                key = ("thought", entry_id, index)
                if isinstance(block, ThinkingContent):
                    if block.text:
                        print_unit(render_thought(block.text, provider=provider, key=key))
                elif isinstance(block, RedactedThinkingContent):
                    print_unit(render_thought("redacted", provider=provider, key=key))
        text = assistant_text(message)
        if text:
            print_unit(render_markdown(text))
        if message.metadata.get(ASSISTANT_RESPONSE_STATE) == ASSISTANT_RESPONSE_ABORTED:
            print_unit(Text("[aborted]", style=theme.WARNING))
        for block in message.content:
            if isinstance(block, ToolUseContent):
                tool_calls[block.tool_call.id] = block.tool_call
                if replay_tool_start(block.tool_call.id):
                    replay_start = getattr(presenter, "replay_tool_start", None)
                    if callable(replay_start):
                        replay_start(
                            StreamEvent(
                                StreamEventType.TOOL_EXECUTION_START,
                                tool_call=block.tool_call,
                            )
                        )
        return
    if message.role is MessageRole.TOOL_RESULT and message.tool_result is not None:
        event = StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=tool_calls.get(message.tool_result.tool_call_id),
            tool_result=message.tool_result,
        )
        result = message.tool_result
        projection = code_projection(result.structured_content)
        replay = getattr(presenter, "replay_tool_result", None)
        is_code = event.tool_call is not None and event.tool_call.name == "code"
        if is_code and projection:
            summaries = projection.get("calls")
            for summary in summaries if isinstance(summaries, list) else ():
                if not isinstance(summary, dict):
                    continue
                call_id, name, content = (summary.get(key) for key in ("id", "name", "summary"))
                if not all(isinstance(value, str) for value in (call_id, name, content)):
                    continue
                data = nested_call_data(call_id, event.tool_call.id)
                if not data or call_id in tool_calls:
                    continue
                structured: dict[str, object] = {}
                error_info = summary.get("error")
                exit_code = summary.get("exit_code")
                if type(exit_code) is not int and isinstance(error_info, dict):
                    exit_code = error_info.get("exit_code")
                if type(exit_code) is int:
                    structured["exit_code"] = exit_code
                if isinstance(error_info, dict) and error_info.get("timed_out") is True:
                    structured["timed_out"] = True
                inner = StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=ToolCall(call_id, name, {}),
                    tool_result=ToolResult(
                        call_id,
                        content,
                        is_error=summary.get("state") == "error",
                        is_canceled=summary.get("state") == "canceled",
                        structured_content=structured or None,
                    ),
                    data=data,
                )
                if callable(replay):
                    replay(inner)
                else:
                    print_unit(presenter.render_event(inner))
        if event.tool_call is not None:
            parent, _, _ = result.tool_call_id.rpartition(":code:")
            if parent in tool_calls and tool_calls[parent].name == "code":
                event = replace(event, data=nested_call_data(result.tool_call_id, parent))
        if callable(replay) and replay_tool_results:
            replay(event)
        else:
            print_unit(presenter.render_event(event))


def _sanitize_replayed_message(message: Message) -> Message:
    """Remove terminal controls before rendering persisted message text."""

    content = [
        replace(block, text=strip_terminal_controls(block.text))
        if isinstance(block, (TextContent, ThinkingContent))
        else block
        for block in message.content
    ]
    # Completed tool cards scan a bounded prefix and sanitize each displayed
    # line.  Keep the persisted result intact here so replay does not walk a
    # multi-megabyte payload that will never be shown.
    return replace(message, content=content)


def _fork_banner(entry: object) -> str:
    """Format the transcript banner for a fork entry by source type."""

    data = entry.data  # type: ignore[attr-defined]
    label = data.get("label", "")
    from_seq = data.get("from_seq", "?")
    source_type = data.get("source_type", "checkpoint")
    if source_type == "message":
        return (
            f"forked to user message '{label}' at seq {from_seq} · "
            "the next turn answers this prompt"
        )
    if source_type == "branch":
        return f"switched to branch '{label}' at seq {from_seq}"
    return f"forked to checkpoint '{label}' at seq {from_seq}"


def _format_checkpoint_result(seq: int, label: str, snapshot: WorkspaceSnapshot) -> str:
    if snapshot.mode != SNAPSHOT_MODE_GIT:
        return (
            f"checkpoint '{label}' at seq {seq} "
            "(workspace snapshot skipped: not a git repository)"
        )
    size = _format_size(snapshot.size_bytes)
    base = (
        f"checkpoint '{label}' at seq {seq} "
        f"(workspace snapshot: {snapshot.file_count} files, {size})"
    )
    if snapshot.size_bytes >= SIZE_NOTICE_THRESHOLD_BYTES:
        return (
            f"{base} — WARNING: workspace snapshot is large ({size}); "
            "consider adding heavy paths to .gitignore"
        )
    return base


TREE_SOFT_CAP = 20


def _render_branch_tree(branches: list[BranchInfo]) -> str:
    if not branches:
        return "no branches"
    lines = ["branches on this session:"]
    # Soft cap: long branch lists pushed the "* current" marker and the
    # /tree usage footer off the visible transcript. Keep the first and last
    # halves so the current branch marker stays visible.
    head_count = TREE_SOFT_CAP // 2
    hidden_start: int | None = None
    hidden_end: int | None = None
    if len(branches) > TREE_SOFT_CAP:
        hidden_start = head_count
        hidden_end = len(branches) - head_count
    for pos, branch in enumerate(branches):
        if (
            hidden_start is not None
            and hidden_end is not None
            and hidden_start <= pos < hidden_end
        ):
            if pos == hidden_start:
                lines.append(f"  ... {hidden_end - hidden_start} more branches ...")
            continue
        index = pos + 1
        marker = "*" if branch.is_current else " "
        divergence = (
            f" · from seq {branch.divergence.seq}"
            if branch.divergence is not None
            else ""
        )
        messages = "message" if branch.message_count == 1 else "messages"
        checkpoints = (
            f" · checkpoints: {', '.join(branch.checkpoints)}"
            if branch.checkpoints
            else ""
        )
        lines.append(
            f"{marker} {index}. head seq {branch.head.seq}{divergence} · "
            f"{branch.message_count} user {messages}{checkpoints} · {branch.preview}"
        )
    lines.append("use /tree <n> to switch branches")
    return "\n".join(lines)


def _snapshot_note(snapshot: WorkspaceSnapshot | None) -> str:
    if snapshot is None or snapshot.mode != SNAPSHOT_MODE_GIT:
        return "no workspace snapshot"
    return f"workspace: {snapshot.file_count} files"


def _restore_refusal(
    snapshots: WorkspaceSnapshotStore,
    target: WorkspaceSnapshot | None,
    forced: bool,
) -> str | None:
    """Return why a fork must not start, checked before anything is written.

    Only a refusal stops the fork. Any other snapshot error lets the fork go
    on conversation-only; the restore after it reports the failure.
    """

    if target is None:
        return None
    try:
        snapshots.check_restore(target)
    except WorkspaceRestoreRefused as exc:
        return f"fork refused: {exc}, then run the command again{' with --force' if forced else ''}"
    except WorkspaceSnapshotError:
        return None
    return None


def _dirty_guard(
    snapshots: WorkspaceSnapshotStore, cwd: str, forced: bool
) -> str | None:
    if forced:
        return None
    if snapshots.is_corrupt:
        return snapshots.corruption_message
    if git_repo_root(cwd) is None:
        return None
    paths = snapshots.dirty_paths(cwd)
    if paths is None:
        return None
    return (
        f"workspace has uncommitted edits since the last snapshot{_name_paths(paths)}; "
        "re-run with --force to overwrite"
    )


def _name_paths(paths: tuple[str, ...]) -> str:
    if not paths:
        return ""
    named = ", ".join(strip_terminal_controls(path) for path in paths[:3])
    if len(paths) > 3:
        named += f" and {len(paths) - 3} more"
    return f" ({named})"


def _navigate_workspace(
    snapshots: WorkspaceSnapshotStore,
    cwd: str,
    *,
    verb: str,
    past: str,
    forced: bool,
) -> str:
    """Run one /undo or /redo; every step can call Git, so it runs off the loop."""

    if snapshots.is_corrupt and not forced:
        return snapshots.corruption_message
    target = snapshots.undo_target() if verb == "undo" else snapshots.redo_target()
    if target is None:
        if snapshots.is_corrupt:
            return snapshots.corruption_message
        direction = "earlier" if verb == "undo" else "later"
        return f"{verb} unavailable: no {direction} workspace snapshot"
    dirty_warning = _dirty_guard(snapshots, cwd, forced)
    if dirty_warning is not None:
        return dirty_warning
    restored, restore_note = _restore_workspace(snapshots, target, cwd, forced=forced)
    if not restored:
        return f"{verb} failed: {restore_note}"
    label = target.label or target.id[:8]
    message = f"{past} to workspace snapshot '{label}'"
    if restore_note:
        return f"{message} ({restore_note})"
    return message


def _restore_workspace(
    snapshots: WorkspaceSnapshotStore,
    target: WorkspaceSnapshot | None,
    cwd: str,
    *,
    forced: bool = False,
) -> tuple[bool, str]:
    if target is None:
        return False, ""
    resolution = snapshots.resolve_restore_target(target)
    if resolution.status == "unavailable-by-design":
        return False, "no restorable workspace snapshot"
    if resolution.status == "damaged":
        return False, f"workspace restore failed: {resolution.reason}"
    try:
        restored = snapshots.restore(target.id, force=forced)
    except WorkspaceRestoreRefused as exc:
        # The dirty guard passed: a forced run needs --force again, a clean one does not.
        return False, f"{exc}, then run the command again{' with --force' if forced else ''}"
    except WorkspaceSnapshotError as exc:
        return False, f"workspace restore failed: {exc}"
    return True, (
        f"workspace restored: {restored.file_count} files, "
        f"{_format_size(restored.size_bytes)}"
    )
