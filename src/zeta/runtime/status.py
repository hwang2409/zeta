"""Shared live-runtime projection for ``/status``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..context_accounting import message_token_count
from ..core.delivery_tool_policy import PolicySummary
from ..core.slash import (
    SlashStatus,
    SlashStatusSnapshot,
    UsageTracker,
    context_window,
)
from ..core.todo import todo_count_tuple
from .loop import AgentLoop


def viewed_delivery_policy(loop: AgentLoop | None, child_run_id: str | None = None) -> PolicySummary | None:
    """Project only the selected loop's live authority, without inspecting storage or inventory."""
    if loop is None:
        return None
    child = child_run_id is not None
    if child:
        owner = getattr(loop, "_background_owner", None)
        loop = owner.loop_for_run(child_run_id) if owner is not None else None
        if loop is None:
            return None
    binding = getattr(loop, "_viewed_delivery_binding", None)
    if binding is None and child:
        binding = loop.tool_registry.delivery_policy
    if binding is None:
        return None
    return binding.current.summary()


def capture_slash_status(
    loop: AgentLoop,
    *,
    session_id: str,
    provider: str,
    model: str,
    context_files: tuple[str, ...],
    vim_mode: bool,
    pending_approvals: tuple[str, ...],
    usage_tracker: UsageTracker,
    project_context_health: str | None,
    transcript_session_id: str | None = None,
    otel_status: str = "off",
    otel_receiver: str | None = None,
    otel_live: Mapping[str, Any] | None = None,
    telemetry_home: Path | None = None,
    codex_proxy_configured: bool | None = None,
) -> SlashStatusSnapshot:
    """Capture loop-owned status state without transcript-sized processing."""

    context_assembler = loop.context_assembler
    child_usage = context_assembler.descendant_usage
    items = loop.store.todo_items()
    hooks = loop.hooks
    transcript_store = loop.store
    transcript_refs = transcript_store.branch_refs()
    policy = loop.tool_registry.approval_policy
    relay = loop.relay_status() if transcript_session_id in (None, session_id) else None
    metadata = loop.session_metadata
    failover = loop.root_failover
    return SlashStatusSnapshot(
        telemetry_home=telemetry_home,
        base=SlashStatus(
            session_id=session_id,
            provider=provider,
            model=model,
            profile=metadata.profile if metadata is not None else None,
            model_class=(
                failover.model_class
                if failover is not None
                else (metadata.model_class if metadata is not None else None)
            ),
            retained_tail=context_assembler.retained_tail,
            tokens_used_this_session=context_assembler.tokens_used_this_session,
            tokens_in_current_context=context_assembler.display_context_tokens,
            compaction_marker_count=0,
            pending_approvals=pending_approvals,
            enforce_approvals=loop.tool_registry.enforce_approvals,
            # no policy: every call runs without asking.
            approval_mode="allow" if policy is None else policy.default.value,
            checkpoint_count=0,
            cache_read_input_tokens=context_assembler.cache_read_input_tokens_this_session,
            cache_creation_input_tokens=(
                context_assembler.cache_creation_input_tokens_this_session
            ),
            uncached_input_tokens=context_assembler.uncached_input_tokens_this_session,
            output_tokens_this_session=context_assembler.output_tokens_this_session,
            child_cache_read_input_tokens=child_usage["cache_read_input_tokens"],
            child_cache_creation_input_tokens=child_usage[
                "cache_creation_input_tokens"
            ],
            child_uncached_input_tokens=child_usage["input_tokens"],
            child_output_tokens_this_session=child_usage["output_tokens"],
            context_files=context_files,
            vim_mode=vim_mode,
            plan_mode=loop.plan_mode,
            hooks=(() if hooks is None else hooks.status_entries),
            todo_counts=todo_count_tuple(items) if items else None,
            usage_history=usage_tracker.history,
            usage_cost_by_model=usage_tracker.cost_by_model,
            compaction_history=(),
            model_window=context_window(provider, model),
            mcp_summary=loop.mcp_summary,
            explicit_finish=loop.explicit_finish,
            connection_setup_counts=tuple(
                MappingProxyType(dict(item)) for item in loop.connection_setup_counts()
            ),
            max_agent_depth=loop.max_agent_depth,
            automatic_memory=(
                loop.memory_reconciler.automatic_memory_status
                if loop.memory_reconciler is not None
                else loop.automatic_memory_off
            ),
            idle_compaction=loop.idle_compaction.status,
            transcript_index_failure=loop.transcript_index_failure(
                transcript_session_id or session_id
            ),
            unavailable_accounts=(
                context.unavailable_accounts
                if (context := getattr(loop, "account_context", None)) is not None
                else ()
            ),
            project_context_health=project_context_health,
            relay_assignment_senders=(
                loop.relay_assignment_senders if transcript_session_id in (None, session_id) else ()
            ),
            relay_status=(
                " ".join(value for key in ("state", "address", "last_error") if (value := relay[key]))
                if relay is not None else None
            ),
            otel_status=otel_status,
            otel_receiver=otel_receiver,
            otel_live=otel_live,
            codex_proxy_configured=codex_proxy_configured,
            session_tree_budget=getattr(loop, "session_tree_budget_snapshot", None),
            parent_status=transcript_session_id is not None and transcript_session_id != session_id,
        ),
        transcript_entries=transcript_store.transcript_rows(transcript_refs),
        token_counter=context_assembler.token_counter,
        status_projection=(
            transcript_store.slash_status_projection()
            if context_assembler.token_counter is message_token_count
            else None
        ),
    )
