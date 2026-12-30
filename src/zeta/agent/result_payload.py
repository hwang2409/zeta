"""Bounded result payloads produced by child-agent loops."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..core.agent_state import _lifecycle_elapsed
from ..core.child_lifecycle import resolve_recorded_child_model
from ..protocol.terminal_error import TerminalError
from ..protocol.types import ToolResult
from ..tools.agent import MAX_AGENT_RESULT_BYTES, agent_result
from .receipt import TerminalState, agent_stats, terminal_state
from .tool_results import validated_tool_result

if TYPE_CHECKING:
    from ..core.store import ConversationStore


def _foreground_terminal_stats(
    child_store: ConversationStore, state: str, turns_used: int,
) -> dict[str, object]:
    lifecycle = child_store.agent_lifecycle() or {}
    stats = agent_stats(lifecycle, status=state, turns_used=turns_used)
    stats["turns_used"] = turns_used
    stats["elapsed"] = _lifecycle_elapsed(lifecycle)
    return stats


class ChildResultPayloadMixin:
    """Build canonical progress and terminal payloads for child tools."""

    def _canceled_agent_result(
        self,
        tool_call_id: str,
        *,
        child_session_path: str | None = None,
        turns_used: int | None = None,
        agent_type: str | None = None,
        child_instance_id: str | None = None,
        stats: dict[str, object] | None = None,
    ) -> ToolResult:
        return validated_tool_result(
            self._child_result_payload(
                tool_call_id,
                "tool execution canceled",
                state="canceled",
                child_session_path=child_session_path,
                turns_used=turns_used,
                agent_type=agent_type,
                child_instance_id=child_instance_id,
                stats=stats,
            ),
            tool_call_id,
        )

    def _child_result_payload(
        self,
        tool_call_id: str,
        content: str,
        *,
        state: TerminalState | None = None,
        error: bool | None = None,
        child_session_path: str | None = None,
        turns_used: int | None = None,
        agent_type: str | None = None,
        child_instance_id: str | None = None,
        status: str | None = None,
        description: str | None = None,
        depth: int | None = None,
        stats: dict[str, object] | None = None,
        include_stats: bool = True,
        canceled: bool = False,
        notice: str | None = None,
        notice_items: Sequence[str] | None = None,
        max_bytes: int | None = None,
        terminal_error: TerminalError | None = None,
    ) -> dict[str, object]:
        child_store = self._agent_child_stores.get(tool_call_id)
        path = (
            child_session_path
            if child_session_path is not None
            else str(child_store.session_dir)
            if child_store is not None
            else ""
        )
        turns = (
            turns_used
            if turns_used is not None
            else self._agent_child_turns.get(tool_call_id, 0)
        )
        if child_instance_id is None and child_store is not None:
            child_instance_id = child_store.agent_handle()
        result_status = (
            "running"
            if status == "running"
            else state
            or terminal_state(
                error=error is True,
                canceled=canceled,
                status=status,
            )
        )
        lifecycle = child_store.agent_lifecycle() if child_store is not None else None
        resolved_stats = agent_stats(
            stats
            if stats is not None
            else lifecycle or {},
            status=result_status,
            turns_used=turns,
        )
        result = agent_result(
            content,
            tool_call_id=tool_call_id,
            error=result_status == "failed",
            turns_used=turns,
            child_session_path=path,
            agent_type=agent_type if isinstance(agent_type, str) else None,
            status=status if status == "running" else None,
            child_instance_id=child_instance_id,
            description=description,
            depth=depth,
            stats=resolved_stats,
            include_stats=include_stats,
            canceled=result_status == "canceled",
            notice=notice,
            notice_items=notice_items,
            terminal_error=terminal_error,
            max_bytes=(
                max_bytes
                if max_bytes is not None
                else getattr(
                    getattr(self, "tool_registry", None),
                    "max_output_chars",
                    MAX_AGENT_RESULT_BYTES,
                )
            ),
        )
        if lifecycle is not None:
            result["structuredContent"]["model"] = resolve_recorded_child_model(lifecycle).model
        # The child's live write-sandbox state, on its start and terminal results (TUI card, serve tool_end).
        owner = getattr(self, "_background_owner", None)
        child_loop = owner.loop_for_run(child_instance_id) if owner is not None and child_instance_id else None
        if (scope := getattr(getattr(child_loop, "tool_registry", None), "write_scope", None)) is not None:
            result["structuredContent"]["sandbox"] = scope.wire()
        return result
