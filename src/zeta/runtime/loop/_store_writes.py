"""Ordered store writes for asynchronous agent turns."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Callable, Coroutine, Sequence
from typing import TYPE_CHECKING

from ...core.session_links import ChildLineagePublisher
from ...core.store import ConversationEntry
from ...core.store._approval_display import ApprovalAuditRequest
from ...protocol.types import ContentBlock, Message
from ...transcript_search.index import (
    TranscriptIndexError,
    is_indexable_top_level_project_session,
)
from ...transcript_search.refresh import (
    refresh_transcript_index,
    transcript_index_refresh_failure,
)

if TYPE_CHECKING:
    from ...core.session import SessionMetadata
    from .agent import AgentLoop


# Close waits at most this long for a queued transcript refresh before it
# cancels the refresh and continues shutdown, so a stalled refresh never hangs
# close.
TRANSCRIPT_REFRESH_SHUTDOWN_TIMEOUT_SECONDS = 5.0


async def _observe_refresh(refresh: Coroutine[object, object, None]) -> None:
    try:
        await refresh
    except TranscriptIndexError:
        # The refresh already logged one warning and kept the failure for status.
        return


class StoreWriteMixin:
    """Offload root writes without reordering parallel child startup."""

    def _persist_partial_for_control(
        self: AgentLoop,
        partial_blocks: list[ContentBlock],
        assistant_message: Message | None,
    ) -> int | None:
        try:
            return self._persist_partial_with_cancelled_tools(
                partial_blocks, assistant_message
            )
        except Exception as exc:  # noqa: BLE001 - warn when persistence fails
            try:
                warnings.warn(
                    f"failed to persist partial state: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            except BaseException:  # noqa: BLE001, S110 - warning failure is ignored
                pass
            return None

    def _indexable_project_session(self: AgentLoop) -> bool:
        return (
            self.project_registry is not None
            and is_indexable_top_level_project_session(
                agent_depth=self.agent_depth,
                project_id=self.root_project_id,
                parent_session_id=self.parent_session_id,
                session_dir=self.store.session_dir,
            )
        )

    def _configure_transcript_index(self: AgentLoop) -> None:
        if self._indexable_project_session():
            self.store.enable_persisted_append_tracking()
        else:
            self.store.disable_persisted_append_tracking()

    def _set_runtime_project(self: AgentLoop, metadata: SessionMetadata) -> None:
        """Apply changed session-project metadata to the active runtime."""
        self.session_metadata = metadata
        self.root_project_id = metadata.project_id
        self.parent_session_id = metadata.parent_session_id
        if (
            self._child_lineage_publisher is None
            and metadata.project_id is not None
            and self.project_registry is not None
        ):
            self._child_lineage_publisher = ChildLineagePublisher(
                self.project_registry,
                self.root_session_dir,
                self.store._storage_lease,
            )
        self._configure_transcript_index()
        tool_registry = getattr(self, "tool_registry", None)
        if tool_registry is not None:
            tool_registry.project_id = metadata.project_id
        if metadata.project_id is not None:
            self._schedule_transcript_index()

    def transcript_index_failure(
        self: AgentLoop, session_id: str | None = None
    ) -> str | None:
        registry = self.project_registry
        project_id = self.root_project_id
        if registry is None or project_id is None:
            return None
        return transcript_index_refresh_failure(
            registry.root,
            project_id,
            session_id or self.store.session_id,
        )

    def _schedule_transcript_index(self: AgentLoop) -> None:
        """Refresh completed turns after their transcript rows are durable."""
        if not self._indexable_project_session():
            return
        registry = self.project_registry
        if registry is None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        receipts = self.store.take_persisted_appends()
        task = self._create_task(
            _observe_refresh(
                refresh_transcript_index(
                    registry,
                    self.root_project_id,
                    self.store.session_id,
                    self.store.session_dir,
                    receipts or None,
                )
            )
        )
        self._transcript_refresh_tasks.add(task)
        task.add_done_callback(self._transcript_refresh_tasks.discard)

    async def _drain_transcript_refreshes(self: AgentLoop) -> None:
        """Finish queued transcript refreshes before close cancels tracked tasks.

        A one-shot session ends right after its last turn; cancelling the queued
        refresh would keep that turn out of transcript search until the next turn
        or a manual rebuild. A refresh failure is already warned inside the
        refresh, so draining it never fails close; a bound keeps close from
        hanging if the refresh stalls.
        """
        tasks = tuple(self._transcript_refresh_tasks)
        if not tasks:
            return
        _, pending = await asyncio.wait(
            tasks, timeout=TRANSCRIPT_REFRESH_SHUTDOWN_TIMEOUT_SECONDS
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _append_turn_message(
        self: AgentLoop,
        message: Message,
        *,
        on_persisted: Callable[[], None] | None = None,
    ) -> ConversationEntry:
        if self.agent_depth > 0:
            # Parallel child loops are created in tool-call order. Their first
            # append must not introduce thread-pool completion order before
            # provider startup, which is observable by dispatch/result order.
            entry = self.store.append_message(message)
            if on_persisted is not None:
                on_persisted()
            return entry
        return await self.store.append_message_async(message, on_persisted=on_persisted)

    async def _append_turn_message_with_approvals(
        self: AgentLoop,
        message: Message,
        approval_requests: Sequence[ApprovalAuditRequest],
    ) -> ConversationEntry:
        # Provider completion and parallel tool dispatch observe this append as
        # one atomic transition; yielding to a worker here can reorder child
        # startup and queued TUI submissions around that boundary.
        return self.store.append_message_with_approval_requests(
            message, approval_requests
        )
