"""Shared lifecycle helpers for background agent children."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.agent_progress import live_agent_lifecycle, publish_child_ended
from ..core.checkpoints.mutation import AppendConversationRows, ConversationRow
from ..core.child_notice import CHILD_CATEGORY, completion_category
from ..core.child_runs import marker_resumes
from ..core.context_parts.code_audit import nested_call_data
from ..core.delivery_tool_policy import DELIVERY_POLICY_BOUNDS, PolicyRevision
from ..core.store import ConversationEntry, ConversationStore
from ..protocol.terminal_error import read_terminal_error
from ..protocol.types import (
    ASSISTANT_RESPONSE_STATE,
    ASSISTANT_RESPONSE_SYNTHETIC,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from ..worktrees.child import release_finished_worktree
from . import conversation_channel
from ._child_spawn import child_terminal
from .background_owner import BackgroundAgentOwner
from .child_run_owner import ChildRunTransitionOwner
from .conversation_channel import recover_orphaned_questions
from .finish_gate import FinishGateState
from .receipt import (
    MAX_AGENT_RESULT_BYTES,
    TerminalState,
    agent_stats,
    build_agent_receipt,
    build_explicit_finish_receipt,
    child_cleanup_details,
    killed_task_notice,
    lifecycle_tool_result,
    receipt_tool_result,
)
from .recovery_lease import AgentLoopForRecovery, acquire_recovery_subtree
from .resume_descriptor import child_policy_bounds
from .turn_limit import (
    background_turn_limit_state,
    project_payload,
    write_background_turn_limit,
)

if TYPE_CHECKING:
    from ..runtime.loop import AgentLoop
    from .source_recovery import SourceRecovery


async def _publish_background_start(
    loop: AgentLoop, call: ToolCall, result: ToolResult, child_id: str,
    child_path: str, depth: int, *, spawned: bool, code_frame: bool,
) -> None:
    if code_frame:
        return  # the script gets the receipt; the transcript has no tool_use for a call inside `code`
    # The `running` row times dispatch to this receipt; finalize then reuses the stored row.
    result = loop.tool_registry.stamp_timing(call.id, result)
    receipt = Message(MessageRole.TOOL_RESULT, [TextContent(result.content)], tool_result=result)
    if not spawned:
        # Parallel agent calls rely on synchronous publication in dispatch order.
        loop.store.append_message(receipt)
        return
    # Keep the discoverable receipt paired without leaving a pending tool.
    anchor = Message(
        MessageRole.ASSISTANT, [ToolUseContent(call)],
        metadata={ASSISTANT_RESPONSE_STATE: ASSISTANT_RESPONSE_SYNTHETIC},
    )
    try:
        await loop.store._commit_address_async(AppendConversationRows((
            ConversationRow("message", {"message": anchor.to_dict()}),
            ConversationRow("message", {"message": receipt.to_dict()}),
        )))
    except (Exception, asyncio.CancelledError):
        loop._background_owner.cancel(child_id, "setup_failed")
        raise
    loop._publish_background_event(StreamEvent(
        StreamEventType.TOOL_EXECUTION_START, tool_call=call,
        data={"child_session_path": child_path, "depth": depth},
    ))


async def _complete_despite_cancellation(task: asyncio.Task[Any]) -> bool:
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
            current = asyncio.current_task()
            if current is not None:
                current.uncancel()
    task.result()
    return cancelled

@dataclass(frozen=True)
class _BackgroundTerminal:
    status: str
    text: str
    stats: dict[str, object]
    payload: dict[str, object]
    report: dict[str, object] | None
    killed_task_ids: object = None
    killed_task_count: object = None
    killed_task_ids_truncated: object = False

def _background_terminal(
    *,
    lifecycle: dict[str, object] | None,
    report: dict[str, object] | None,
    turns_used: int,
    child_instance_id: str,
    fallback_text: str,
    structured_content: dict[str, object] | None = None,
    max_bytes: int = MAX_AGENT_RESULT_BYTES,
) -> _BackgroundTerminal:
    """Build one canonical terminal result for live and recovered children."""

    lifecycle_state = lifecycle.get("state") if lifecycle else None
    status = (
        "error"
        if report is not None and report["status"] == "failed"
        else "completed"
        if report is not None
        else {
            "completed": "completed",
            "failed": "error",
            "canceled": "canceled",
        }.get(lifecycle_state, "canceled")
    )
    text = (
        lifecycle.get("final_result") if lifecycle is not None else None
    )
    if type(text) is not str or not text:
        text = fallback_text
    stats = agent_stats(lifecycle, status=status, turns_used=turns_used)
    state: TerminalState = (
        "completed"
        if status == "completed"
        else "canceled"
        if status == "canceled"
        else "failed"
    )
    payload = (
        build_explicit_finish_receipt(
            report,
            stats,
            structured_content=structured_content,
            child_instance_id=child_instance_id,
            max_bytes=max_bytes,
        )
        if report is not None
        else build_agent_receipt(state, text, stats)
    )
    if (
        report is None
        and lifecycle is not None
        and lifecycle.get("final_result_is_receipt") is True
    ):
        payload["content"][0]["text"] = text
    bounded_report = None
    if report is not None:
        structured = payload["structuredContent"]
        bounded_report = {"status": structured["report_status"], "summary": structured["summary"]}
        for key in ("head_sha", "verdict"):
            if key in structured:
                bounded_report[key] = structured[key]
    return _BackgroundTerminal(
        status=status,
        text=payload["content"][0]["text"],
        stats=stats,
        payload=payload,
        report=bounded_report,
        killed_task_ids=lifecycle.get("killed_task_ids") if lifecycle else None,
        killed_task_count=lifecycle.get("killed_task_count") if lifecycle else None,
        killed_task_ids_truncated=(
            lifecycle.get("killed_task_ids_truncated", False) if lifecycle else False
        ),
    )

def _settle_recovered_child_from_receipt(
    owner: ChildRunTransitionOwner, result: ToolResult
) -> None:
    status = (
        "canceled" if result.is_canceled else "error" if result.is_error else "completed"
    )
    owner.repair_terminal(status, result.content)


def _recoverable_marker(
    marker: dict[str, Any], child_store: ConversationStore | None, parent: ConversationStore,
) -> bool:
    if not parent.child_recovery_enabled:
        return False
    if child_store is None:
        return marker_resumes(marker, None, canceled=False)
    if marker.get("child_instance_id") in parent.agent_completion_notifications_by_child():
        return False
    if not marker_resumes(marker, child_store.agent_lifecycle(), canceled=bool(child_store.agent_canceled())):
        return False
    owner = ChildRunTransitionOwner(child_store, ToolCall.from_dict(marker["tool_call"]).id)
    return owner.recovered_report() is None


def _canceled_child_result(marker: dict[str, Any], child_instance_id: str) -> ToolResult:
    structured_content: dict[str, object] = {
        "turns_used": marker.get("turns_used", 0),
        "child_session_path": marker["child_session_path"],
        "child_instance_id": child_instance_id,
    }
    if type(marker.get("agent_type")) is str:
        structured_content["agent_type"] = marker["agent_type"]
    result = build_agent_receipt(
        "canceled",
        "tool execution canceled",
        agent_stats(
            None,
            status="canceled",
            turns_used=marker.get("turns_used", 0)
            if type(marker.get("turns_used", 0)) is int
            else 0,
        ),
        structured_content=structured_content,
    )
    return receipt_tool_result(ToolCall.from_dict(marker["tool_call"]).id, result)


def _decide_recovered_child(
    loop: AgentLoopForRecovery,
    parent: ConversationStore,
    marker_key: str,
    marker: dict[str, Any],
    stores: dict[Path, ConversationStore],
    home_epoch: int,
    surviving: set[str],
    policy_bounds: set[PolicyRevision],
) -> None:
    """Decide one child of ``parent`` after a restart, post-order.

    Every node of the leased tree is decided by this one rule. Its own children
    are decided first. A recoverable child keeps its marker and resumes later
    under its parent. Any other child is settled (approvals closed, delegated
    end written on the root history, lifecycle finalized, completion recorded),
    and its surviving descendants first move up to ``parent``, as live
    ``adopt_agent_children`` does when a child ends; so a recoverable node
    under a settled one is re-homed to the nearest surviving ancestor.
    """

    from ..runtime.approval_recovery import repair_delegated_child
    from .adoption import adopt_agent_children

    child_path = Path(marker["child_session_path"])
    child_store = stores.get(child_path)
    child_instance_id = marker.get(
        "child_instance_id", f"{parent.session_id}:{child_path.name}"
    )
    if child_store is not None:
        for nested_key, nested in child_store.agent_children().items():
            _decide_recovered_child(
                loop, child_store, nested_key, nested, stores, home_epoch, surviving, policy_bounds
            )
    if _recoverable_marker(marker, child_store, parent):
        surviving.add(child_instance_id)
        saved = marker.get("resume", {})
        if "harness" not in saved:
            policy_bounds.update(child_policy_bounds(saved))
        return
    if child_store is not None:
        adopt_agent_children(child_store, parent)
        # Serve writes every delegated approval_history row (at any depth) to
        # the root session store, so the delegated end is repaired there.
        repair_delegated_child(loop.store, child_store, child_instance_id, home_epoch)
    _settle_recovered_child(loop, parent, marker, child_store, child_instance_id)
    parent.finish_agent_child(marker_key)


def _settle_recovered_child(
    loop: AgentLoopForRecovery,
    parent: ConversationStore,
    marker: dict[str, Any],
    child_store: ConversationStore | None,
    child_instance_id: str,
) -> None:
    notification_store = loop._background_owner.notification_store
    tool_call = ToolCall.from_dict(marker["tool_call"])
    child_path = Path(marker["child_session_path"])
    run_owner = (
        ChildRunTransitionOwner(child_store, tool_call.id)
        if child_store is not None else None
    )
    if marker.get("background"):
        terminal = child_store.agent_lifecycle() if child_store else None
        accepted_report = (
            run_owner.recovered_report() if run_owner is not None else None
        )
        reason = (
            "finished"
            if accepted_report is not None
            or terminal
            and terminal.get("state") == "completed"
            else "canceled"
        )
        show = loop._background_owner.show_recovered_receipt
        for store in (parent,) if notification_store is parent else (parent, notification_store):
            for withdrawn in store.close_child_questions(
                child_instance_id, reason=reason, root=store is notification_store,
            ):
                if conversation_channel.owes_client_frame(withdrawn):
                    show(withdrawn)
        def finalize(receipt: Mapping[str, object]) -> dict[str, object] | None:
            if run_owner is None:
                return None
            run_owner.repair_terminal(
                str(receipt["status"]), str(receipt["text"]), lost=receipt.get(CHILD_CATEGORY) == "lost",
            )
            return run_owner.lifecycle()

        notification = conversation_channel.recover_completion_mirrors(
            notification_store, parent, child_instance_id, finalize=finalize, show=show,
        )
        if notification is not None:
            return
        lifecycle = child_store.agent_lifecycle() if child_store is not None else None
        terminal = _background_terminal(
            lifecycle=lifecycle,
            report=accepted_report,
            turns_used=marker.get("turns_used", 0),
            child_instance_id=child_instance_id,
            fallback_text="background child canceled when the parent session exited",
        )
        data = ConversationStore._agent_notification_data(
            child_instance_id,
            child_session_path=marker["child_session_path"],
            description=marker["description"],
            status=terminal.status,
            text=terminal.text,
            stats=terminal.stats,
            killed_task_ids=terminal.killed_task_ids,
            killed_task_count=terminal.killed_task_count,
            killed_task_ids_truncated=terminal.killed_task_ids_truncated,
            report=terminal.report,
            terminal_error=(
                read_terminal_error((lifecycle or {}).get("terminal_error"))
                if terminal.status == "error" else None
            ),
        )
        canceled = child_store is not None and child_store.pending_prompt_queue.terminal_transition() == "cancel"
        # A lifecycle this recovery finalized for a lost child keeps that outcome,
        # so an interruption before the receipt cannot make it an ordinary cancel.
        known_terminal = (
            (lifecycle or {}).get("state") in {"completed", "failed", "canceled"}
            and (lifecycle or {}).get("lost") is not True
        )
        data[CHILD_CATEGORY] = (
            "lost" if accepted_report is None and not known_terminal and not canceled
            else completion_category(data)
        )
        if run_owner is not None:
            run_owner.run_id = child_instance_id
            data = run_owner.lifecycle_notice(data)
        if (bounds := child_policy_bounds(marker.get("resume", {}))) and parent.deferred_delivery_policy_enabled:
            data[DELIVERY_POLICY_BOUNDS] = [bound.to_stored() for bound in bounds]
        conversation_channel.recover_completion_mirrors(
            notification_store, parent, child_instance_id, data, finalize=finalize, show=show,
        )
        return
    existing_result = parent.tool_result(tool_call.id)
    if existing_result is not None:
        if run_owner is not None:
            _settle_recovered_child_from_receipt(run_owner, existing_result)
        return
    recovered = (
        lifecycle_tool_result(tool_call, child_store, child_path)
        if child_store is not None
        else None
    )
    result = recovered or _canceled_child_result(marker, child_instance_id)
    if run_owner is not None:
        _settle_recovered_child_from_receipt(run_owner, result)
    receipt = parent.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent(result.content if recovered else "tool execution canceled")],
            tool_result=result,
        )
    )
    _publish_recovered_end(child_store, receipt)

def _publish_recovered_end(
    child_store: ConversationStore | None, receipt: ConversationEntry
) -> None:
    if child_store is not None and (handle := child_store.agent_handle()) is not None:
        publish_child_ended(handle, receipt.seq, child_store.agent_lifecycle())


def recover_agent_children(loop: AgentLoopForRecovery, home_epoch: int) -> set[PolicyRevision]:
    """Resolve child markers left by a process exit; return retained causal bounds."""

    return _recover_agent_children(loop, home_epoch)

def _recover_agent_children(
    loop: AgentLoopForRecovery,
    home_epoch: int,
    *,
    should_stop: Callable[[], bool] | None = None,
    source: SourceRecovery | None = None,
) -> set[PolicyRevision]:
    policy_bounds: set[PolicyRevision] = set()
    child_markers = loop.store.agent_children()
    surviving: set[str] = set()
    for marker_key, marker in child_markers.items():
        if should_stop is not None and should_stop():
            return policy_bounds
        if source is not None and not source.admit(loop.store, marker_key, marker):
            continue
        child_path = Path(marker["child_session_path"])
        recovery_stores: dict[Path, ConversationStore] = {}
        with ExitStack() as recovery_leases:
            if not acquire_recovery_subtree(
                loop.store, child_path, recovery_leases, recovery_stores, source=source
            ):
                # A busy or unreadable subtree is left as it is.
                surviving.add(marker.get(
                    "child_instance_id", f"{loop.store.session_id}:{child_path.name}"
                ))
                continue
            _decide_recovered_child(
                loop, loop.store, marker_key, marker, recovery_stores, home_epoch, surviving, policy_bounds
            )
    if source is None:
        recover_orphaned_questions(loop, excluded_child_subtrees=surviving)
    return policy_bounds

BuildResult = Callable[..., dict[str, object]]

async def finish_background_child(
    *,
    child_task: asyncio.Task[dict[str, object]],
    child_store: ConversationStore,
    parent_store: ConversationStore,
    tool_call: ToolCall,
    child_instance_id: str,
    child_path: str,
    description: str,
    child_turns: Callable[[], int],
    build_result: BuildResult,
    validate_result: Callable[[object, str], ToolResult],
    publish_event: Callable[[StreamEvent], None],
    cleanup: Callable[[], Awaitable[None] | None],
    close_child: Callable[[str], Awaitable[tuple[str, ...]]],
    error_message: Callable[[BaseException], str],
    background_owner: BackgroundAgentOwner,
    marker_key: str | None = None,
    agent_instance_id: str | None = None,
    max_receipt_bytes: int | None = None,
    run_owner: ChildRunTransitionOwner,
    child_loop: Any | None = None,
    finish_gate_state: FinishGateState | None = None,
) -> None:
    """Persist a background child result and publish its terminal card event."""
    status = "completed"
    notification_text = ""
    result: object = None
    explicit_finish_content: dict[str, object] | None = None
    close_cause, _ = child_cleanup_details("background", False)
    try:
        execution_error: BaseException | None = None
        try:
            result = await child_task
        except asyncio.CancelledError as exc:
            execution_error = exc
        except Exception as exc:  # noqa: BLE001 - child failures become receipts
            execution_error = exc
        canceled, explicit_finish_report = await run_owner.background_outcome()
        if explicit_finish_report is None and not canceled and isinstance(result, dict):
            # A one-shot external child's closing zeta-report block has no durable finish row.
            reported = result.get("explicitFinishReport")
            explicit_finish_report = dict(reported) if isinstance(reported, dict) else None
        from ..tools._shared.tool_process_record import ExternalTreeUnproven

        cleanup_unproven = isinstance(execution_error, ExternalTreeUnproven)
        if run_owner.suspending and not cleanup_unproven:
            from ..tools._shared.tool_process_record import OrphanedToolProcessError
            from .resume_child import repair_interrupted_child

            await close_child("child suspended")
            try:
                await repair_interrupted_child(run_owner.history_store, child_store, child_instance_id)
            except OrphanedToolProcessError as exc:
                await run_owner.persist_suspension("normal_exit")
                await run_owner.block_recovery(str(exc))
                return
            await run_owner.persist_suspension("normal_exit")
            return
        if isinstance(result, dict):
            structured = result.get("structuredContent")
            if isinstance(structured, dict):
                explicit_finish_content = structured
            content = result.get("content")
            if (
                isinstance(content, list)
                and content
                and isinstance(content[0], dict)
                and isinstance(content[0].get("text"), str)
            ):
                notification_text = content[0]["text"]
            else:
                notification_text = "background child returned no text"
        if cleanup_unproven:
            status = "error"
            notification_text = str(execution_error)
        elif explicit_finish_report is not None:
            status = "error" if explicit_finish_report["status"] == "failed" else "completed"
        elif canceled or isinstance(execution_error, asyncio.CancelledError):
            status = "canceled"
            notification_text = "background child canceled"
        elif execution_error is not None:
            status = "error"
            notification_text = f"agent error: {error_message(execution_error)}"
        elif isinstance(result, dict) and result.get("isError") is True:
            status = "error"
        turn_limited, turns_used, turn_limit_handoff = background_turn_limit_state(
            result=result,
            exhausted_control=run_owner.exhausted_turn_limit(getattr(child_loop, "child_turn_control", None)),
            child_turns=child_turns,
            child_loop=child_loop,
            child_instance_id=child_instance_id,
            child_session_path=child_path,
            final_text=notification_text,
            background_owner=background_owner,
        )
        bound_killed: tuple[str, ...] = ()
        if (
            child_loop is not None
            and status != "canceled"
            and explicit_finish_report is None
            and not (
                finish_gate_state is not None
                and finish_gate_state.terminal_admitted
            )
        ):
            from .finish_gate import await_owned_work
            bound_killed = await await_owned_work(child_loop, finish_gate_state)
        close_cause, close_event = child_cleanup_details(
            "background", status == "canceled"
        )
        killed_tasks = [*bound_killed, *(await close_child(close_cause) or ())]
        # Completion metadata is persisted in more than one store. Keep the
        # legacy field bounded even when a child owned an unbounded task list.
        killed_task_metadata = [task_id[:64] for task_id in killed_tasks[:64]]
        killed_task_count = len(killed_tasks)
        killed_task_ids_truncated = len(killed_tasks) > len(
            killed_task_metadata
        ) or any(len(task_id) > 64 for task_id in killed_tasks)
        kill_notice = (
            killed_task_notice(close_event, killed_tasks, child_path)
            if killed_tasks
            else None
        )
        # The child's tools are closed; an unproven external tree may still write in its worktree.
        worktree_line = None if cleanup_unproven else await release_finished_worktree(
            background_owner, child_store, child_instance_id, canceled=status == "canceled",
        )
        if worktree_line is not None:
            if explicit_finish_report is not None:
                explicit_finish_report = {
                    **explicit_finish_report, "summary": f"{explicit_finish_report['summary']}\n{worktree_line}",
                }
            else:
                kill_notice = f"\n{worktree_line}{kill_notice or ''}"
        terminal_error = (
            read_terminal_error(explicit_finish_content.get("terminal_error"))
            if status == "error" and explicit_finish_report is None and explicit_finish_content is not None
            else None
        )
        lifecycle_state = {
            "completed": "completed",
            "canceled": "canceled",
            "error": "failed",
        }[status]
        effective_parent_store, effective_parent_id = background_owner.parent_edge(child_instance_id, parent_store, agent_instance_id)
        lifecycle = child_store.agent_lifecycle() or {}
        live_lifecycle = live_agent_lifecycle(child_store.agent_lifecycle_path) or {}
        terminal_stats = agent_stats(
            {**lifecycle, **live_lifecycle, "turns_used": turns_used}, status=status
        )
        result_text = notification_text or "background child completed"
        notification_report = None
        if explicit_finish_report is not None:
            explicit_terminal = _background_terminal(
                lifecycle={
                    **(child_store.agent_lifecycle() or {}),
                    **(live_agent_lifecycle(child_store.agent_lifecycle_path) or {}),
                },
                report=explicit_finish_report,
                turns_used=turns_used,
                child_instance_id=child_instance_id,
                fallback_text=result_text,
                structured_content=explicit_finish_content,
                max_bytes=max_receipt_bytes or MAX_AGENT_RESULT_BYTES,
            )
            status = explicit_terminal.status
            terminal_stats = explicit_terminal.stats
            terminal_payload = explicit_terminal.payload
            notification_report = explicit_terminal.report
        else:
            build_parameters = inspect.signature(build_result).parameters
            build_kwargs: dict[str, object] = {}
            if "stats" in build_parameters:
                build_kwargs["stats"] = terminal_stats
            if "notice" in build_parameters:
                build_kwargs["notice"] = kill_notice
            if terminal_error is not None and "terminal_error" in build_parameters:
                build_kwargs["terminal_error"] = terminal_error
            if "notice_items" in build_parameters:
                build_kwargs["notice_items"] = killed_tasks or None
            if build_kwargs:
                terminal_payload = build_result(
                    result_text,
                    status != "completed",
                    status,
                    **build_kwargs,
                )
            elif "stats" in build_parameters:
                terminal_payload = build_result(
                    result_text,
                    status != "completed",
                    status,
                    terminal_stats,
                )
            else:
                terminal_payload = build_result(
                    result_text,
                    status != "completed",
                    status,
                )
        payload_content = terminal_payload.get("content")
        if (
            isinstance(payload_content, list)
            and payload_content
            and isinstance(payload_content[0], dict)
            and isinstance(payload_content[0].get("text"), str)
        ):
            notification_text = payload_content[0]["text"]
        else:
            notification_text = result_text
        if turn_limited:
            terminal_payload = project_payload(terminal_payload, child_path)

        async def commit_adopt_publish(current_step: str) -> ConversationEntry:
            persisted_text = notification_text
            if turn_limit_handoff is not None:
                persisted_text = await write_background_turn_limit(
                    child_store,
                    turn_limit_handoff,
                    notification_text,
                    child_path,
                )
            transferred = await child_store.finalize_background_agent(
                parent_store=effective_parent_store,
                terminal_state=lifecycle_state,
                current_step=current_step,
                final_result=persisted_text,
                terminal_error=terminal_error,
                turns_used=turns_used,
                killed_task_ids=killed_task_metadata or None,
                killed_task_count=killed_task_count or None,
                killed_task_ids_truncated=killed_task_ids_truncated,
                canceled_tool_call_id=(
                    tool_call.id if lifecycle_state == "canceled" else None
                ),
                cancel_reason=run_owner.cancel_reason,
            )
            child_terminal(getattr(child_loop, 'capture_recorder', None), child_instance_id, lifecycle_state, turns_used)
            for transferred_id in transferred:
                background_owner.adopt(transferred_id, effective_parent_store, effective_parent_id)
            await background_owner.conversation_channel.close_questions(
                child_instance_id,
                reason="canceled" if status == "canceled" else "finished",
            )
            if status != "canceled":
                await background_owner.conversation_channel.drain_terminal(
                    child_store
                )
            return await background_owner.conversation_channel.publish_completion(
                child_instance_id=child_instance_id,
                marker_key=marker_key or tool_call.id,
                child_session_path=child_path,
                description=description,
                status=status,
                text=persisted_text,
                stats=terminal_stats,
                killed_task_ids=killed_task_metadata or None,
                killed_task_count=killed_task_count or None,
                killed_task_ids_truncated=killed_task_ids_truncated,
                report=notification_report,
                announce=publish_terminal,
            )

        def publish_terminal(notification: ConversationEntry) -> None:
            # Before the receipt's own client frame, so clients see the tool end first.
            event_data: dict[str, object] = {
                "notification_id": notification.id, **nested_call_data(tool_call.id, tool_call.id.rpartition(":code:")[0]),
            }
            if agent_instance_id is not None:
                event_data["agent_instance_id"] = agent_instance_id
            publish_event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=tool_call,
                    tool_result=replace(
                        validate_result(terminal_payload, tool_call.id),
                        # the live lifecycle is already unpublished; cards read the durable one
                        lifecycle_projection=child_store.agent_lifecycle() or {},
                    ),
                    data=event_data,
                    row_seq=notification.seq,
                )
            )

        transition = asyncio.create_task(run_owner.publish_background(lifecycle_state, commit_adopt_publish))
        deferred_cancel = False
        while not transition.done():
            try:
                await asyncio.shield(transition)
            except asyncio.CancelledError:
                deferred_cancel = True
                current = asyncio.current_task()
                if current is not None:
                    current.uncancel()
        transition.result()
        if deferred_cancel:
            raise asyncio.CancelledError
    finally:
        try:
            await close_child(close_cause)
            # Let the parent finalize the running/terminal tool result before
            # releasing the child store descriptor.
            await asyncio.sleep(0)
        finally:
            cleanup_result = cleanup()
            if inspect.isawaitable(cleanup_result):
                await cleanup_result
            # Do not let the watcher finish before its child store lease closes.
            await background_owner.wait_for_store_closes()
