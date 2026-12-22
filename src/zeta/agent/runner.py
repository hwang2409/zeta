"""Run child-agent turns and preserve their bounded result shape."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ..acp._child import _ExternalChild
from ..core.abort import AbortSignal as ToolAbortSignal
from ..core.checkpoints import _now
from ..core.child_spawn_operation import ChildSpawnLockKind, track_child_spawn_lock
from ..core.context_parts.code_audit import nested_call_data
from ..core.session_files import SessionFileIntegrityError
from ..core.store import MAX_AGENT_NOTIFICATION_TEXT, ConversationStore
from ..core.store._async_writes import (
    _AllocateAgentIndexCommand,
    _ChildActivityCommand,
    _FinishAgentChildCommand,
    _RegisterAgentChildCommand,
)
from ..media.image_policy import image_policy_for_provider
from ..models.catalog import provider_for_model
from ..path_identity import same_physical_path
from ..project_registry import ProjectRegistryError
from ..protocol.terminal_error import (
    TerminalError,
    read_terminal_error,
)
from ..protocol.types import (
    CompletionBackend,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    assistant_text,
    harness_notice,
    is_owned_completion_backend,
)
from ..providers.rate_limit_hold import (
    ForegroundChildHeld,
    caller_outwaited,
    foreground_hold_text,
    rate_limit_hold_text,
)
from ..runtime.offload import await_joined_offload
from ..runtime.prompt import RuntimePrompt
from ..telemetry.final_body import current_effect_link, tool_observation_scope
from ..tools import ToolRegistry, ToolStreamPublisher
from ..tools.agent import ChildApprovalPolicy, agent_stats
from ..tools.ask_parent import register_ask_parent
from ..tools.finish import bind_finish_checks
from ..tools.finish import register as register_finish
from ..tools.registry import ToolExecutionContext
from ..worktrees import child as child_worktree
from . import _child_spawn, budget, run_consumer
from . import child_context as _child_context
from ._child_spawn.idempotent import (
    IdempotentSpawnSession,
    SpawnChildOutcome,
    public_reply_worktree,
    run_shielded,
)
from .background_lifecycle import (
    _complete_despite_cancellation,
    _publish_background_start,
    finish_background_child,
)
from .child_context import (
    _child_base_system_prompt,
    _child_model_and_budget,
    _compose_child_project_context,
    _prepare_child_project_context,
    external_spawn_refusal,
    refuse_held_child_backend,
    resolve_child_backend,
    snapshot_child_accounts,
)
from .child_run_owner import ChildControlError, ChildRunTransitionOwner
from .child_stream import ChildStream
from .conversation_channel import NO_HOLD_WAKE, HoldWake, StallWake, has_follow_up_loop
from .explicit_finish import eligible as explicit_finish_eligible
from .explicit_finish import register_handoff
from .finish_gate import FinishGateControl, FinishGateState, run_finish_gate
from .pending_delivery import delivery_preview
from .presets import (
    GENERAL_PRESET,
    RUN_PRESET,
    AgentPreset,
    resolve_child_profile_tools,
    valid_max_turns,
)
from .provider_failover import ChildFailover
from .receipt import (
    MAX_AGENT_RESULT_BYTES,
    TerminalState,
    child_cleanup_details,
    child_failure_result,
)
from .result_payload import _foreground_terminal_stats
from .resume_descriptor import child_resume_descriptor
from .tool_results import validated_tool_result
from .turn_limit import (
    ChildTurnControl,
    build_turn_limit_result,
    finalize_exhausted_child,
    forward_nested_agent_start,
    make_child_progress_callbacks,
    make_record_child_lifecycle,
    turn_control_for,
)

_compose_child_system_prompt = _child_context._compose_child_system_prompt

logger = logging.getLogger(__name__)
_EMPTY_METADATA: Mapping[str, object] = MappingProxyType({})
if TYPE_CHECKING:
    from ..acp._child import _ExternalTurn
    from ..runtime.loop import AgentLoop
    from ..telemetry.effects import ChildRefusalClass

async def consume_child(
    child_loop: AgentLoop,
    prompt: str,
    *,
    origin: MessageOrigin,
    child_path: str,
    publish: Callable[[str], None],
    child_turns: Callable[[], int],
    update_turns: Callable[[int], Awaitable[None] | None],
    update_step: Callable[[str], None],
    record_tool_call: Callable[[], None],
    finish_lifecycle: Callable[[str, str], dict[str, object]],
    publish_lifecycle: Callable[..., None],
    child_result: Callable[..., dict[str, object]],
    error_message: Callable[[BaseException], str],
    record_report: Callable[[str], None] | None = None,
    notification_turn: bool = False,
    harness_notice_message: Message | None = None,
    finish_gate_state: FinishGateState | None = None,
    delivering_prompt_id: str | None = None,
    explicit_finish_metadata: Mapping[str, object] = _EMPTY_METADATA,
    child_store: ConversationStore | None = None,
    background: bool = False,
    finish_turn_limit: Callable[[str], dict[str, object]] | None = None,
    hold_wake: HoldWake = NO_HOLD_WAKE,
    _external_turn: _ExternalTurn | None = None,
) -> dict[str, object]:
    """Consume one child loop, including nested lifecycle events."""
    final_message: Message | None = None
    last_message: Message | None = None
    failure_message: str | None = None
    failure_error: ErrorInfo | None = None
    explicit_report: dict[str, object] | None = None

    def terminal_result(
        *, state: TerminalState, text: str, **result_options: object
    ) -> dict[str, object]:
        stats = finish_lifecycle(state, text)
        return child_result(
            text,
            state=state,
            stats=stats,
            **result_options,
        )

    def clean_no_output(text: str) -> dict[str, object]:
        if child_loop.explicit_finish:
            return terminal_result(state="idle", text="", status="running")
        return terminal_result(state="failed", text=text)

    def emit_lifecycle(kind: str, event: StreamEvent, *, tool_result: ToolResult | None = None) -> None:
        publish_lifecycle(
            kind,
            event.tool_call,
            tool_result=tool_result,
            depth=child_loop.agent_depth + int(
                event.tool_call is not None and event.tool_call.name.casefold() == "agent"
            ),
            owner=event.data.get("agent_instance_id"),
            approval_origin=event.data.get("approval_origin"),
            started_at=event.data.get("started_at"),
        )

    def tool_step(name: str, summary: str) -> None:
        record_tool_call()
        status = f"turn {child_turns() + 1}: tool: {name} {summary}"
        update_step(status)
        publish(status)

    async def consume_events(
        events: AsyncIterator[StreamEvent],
        gate_control: FinishGateControl | None = None,
    ) -> None:
        nonlocal failure_error, failure_message, final_message, last_message, explicit_report
        final_message = None
        async for event in events:
            stream.observe(event)
            forward_nested_agent_start(child_loop, event)
            if await hold_wake.observe(event):
                if _child_spawn.child_held(child_loop, outwaited=not background and caller_outwaited(event.data)):
                    raise ForegroundChildHeld(foreground_hold_text(event.data))
                account_text = hold_wake.held_account_text()
                hold_text = rate_limit_hold_text(event.data, pinned=account_text is not None)
                status = f"turn {child_turns() + 1}: {hold_text}"
                if account_text is not None:
                    status += f"; {account_text}"
                update_step(status)
                publish(status)
            elif event.type is StreamEventType.TURN_START and _external_turn is not None:
                status = f"turn {child_turns() + 1}: thinking"
                await child_loop.store._commit_storage_command(
                    _ChildActivityCommand(current_step=status)
                )
                publish(status, step=True)
            elif event.type is StreamEventType.TOOL_APPROVAL_START:
                name = event.tool_call.name if event.tool_call is not None else "tool"
                status = f"turn {child_turns() + 1}: approval pending: {name}"
                update_step(status)
                publish(status)
                emit_lifecycle("approval_start", event)
            elif event.type is StreamEventType.TOOL_APPROVAL_END:
                emit_lifecycle("approval_end", event)
            elif event.type is StreamEventType.TOOL_EXECUTION_START:
                name = event.tool_call.name if event.tool_call is not None else "tool"
                arguments = event.tool_call.arguments if event.tool_call is not None else {}
                tool_step(name, json.dumps(arguments, sort_keys=True, separators=(",", ":")))
                emit_lifecycle("execution_start", event)
            elif event.type is StreamEventType.TOOL_EXECUTION_END:
                if (
                    event.tool_call is not None
                    and event.tool_call.name == "finish"
                    and event.tool_result is not None
                    and not event.tool_result.is_error
                    and isinstance(event.tool_result.structured_content, dict)
                ):
                    explicit_report = dict(event.tool_result.structured_content)
                if child_store is not None:
                    child_store.update_agent_lifecycle(progress=True)
                emit_lifecycle("execution_end", event, tool_result=event.tool_result)
            elif event.type is StreamEventType.TURN_END:
                last_message = event.message
                turns = child_turns() + 1
                if (write := update_turns(turns)) is not None:
                    await write
                if event.data.get("tool_calls") == 0 and event.message is not None:
                    final_message = event.message
                if gate_control is not None and gate_control.turn_ended():
                    return
            elif event.type is StreamEventType.ERROR and event.error is not None:
                failure_error = event.error
                failure_message = event.error.message

    def owned_children() -> tuple[tuple[str, str], ...]:
        instance_id = child_loop.agent_instance_id
        if instance_id is None:
            return ()
        return child_loop._background_owner.owned_running(instance_id)

    def owned_tasks() -> tuple[tuple[str, str], ...]:
        return tuple(
            (task.task_id, task.headline)
            for task in child_loop.tool_registry.background_tasks.snapshot()
            if task.running
        )

    stream = ChildStream(child_path, child_loop.agent_instance_id)
    try:
        if _external_turn is not None:
            events = _external_turn(child_loop, prompt, origin, tool_step, stream.observe)
        elif notification_turn:
            events = child_loop.run_notification_turn()
        elif harness_notice_message is not None:
            events = child_loop.run_harness_notice_turn(harness_notice_message)
        else:
            events = child_loop.run_turn(
                "" if delivering_prompt_id is not None else prompt,
                origin=origin,
                persist_user_message=delivering_prompt_id is None,
            )
        try:
            await consume_events(events)
        finally:
            await events.aclose()
        if _external_turn is not None and explicit_report is None:
            # An external child reports with a closing zeta-report block, not a finish call.
            explicit_report = child_loop._explicit_finish_report
        control = getattr(child_loop, "child_turn_control", None)
        owner = getattr(child_loop, "_child_run_owner", None)
        if (
            control is not None and control.exhausted and owner is not None and owner.durable_questions
            and (await owner.hold_at_limit() or owner.settlement_due())
        ):
            return terminal_result(state="idle", text="waiting for parent answer", status="running")
        limited_result = await finalize_exhausted_child(
            control=owner.exhausted_turn_limit(control) if owner is not None else control,
            text=assistant_text(last_message) if last_message is not None else "",
            child_session_path=child_path,
            child_instance_id=child_loop.agent_instance_id or "unknown",
            child_store=child_store,
            background=background,
            owned_children=owned_children,
            owned_tasks=owned_tasks,
            terminal_result=terminal_result,
            finish_turn_limit=finish_turn_limit,
            record_report=record_report,
        )
        if limited_result is not None:
            return limited_result
        if owner is not None and owner.finish_waits_for_answer:
            return terminal_result(state="idle", text="waiting for parent answer", status="running")
        if explicit_report is not None:
            report_status = explicit_report["status"]
            summary = explicit_report["summary"]
            state: TerminalState = (
                "failed" if report_status == "failed" else "completed"
            )
            text = f"{report_status}: {summary}"
            finish_lifecycle(state, text)
            structured_content = {
                "turns_used": child_turns(),
                "child_session_path": child_path,
                **explicit_finish_metadata,
            }
            return {
                "content": [{"type": "text", "text": text}],
                "isError": state == "failed",
                "structuredContent": structured_content,
                "explicitFinishReport": explicit_report,
            }
        children, tasks = owned_children(), owned_tasks()
        if (
            not child_loop.explicit_finish
            and final_message is not None
            and (children or tasks)
        ):
            fallback_message = final_message
            gate_result = await run_finish_gate(
                child_loop,
                children,
                tasks,
                consume_events,
                lambda: failure_message is not None,
                finish_gate_state,
                delivering_prompt_id,
            )
            if finish_gate_state is not None:
                finish_gate_state.terminal_admitted = True
            if gate_result.handoff is not None:
                reason, outputs = gate_result.handoff
                final_message = Message(
                    MessageRole.ASSISTANT,
                    [
                        TextContent(
                            "Handed off running background work.\n"
                            f"Reason: {reason}\nOutputs: {outputs}"
                        )
                    ],
                )
            elif final_message is None:
                final_message = fallback_message
    except asyncio.CancelledError:
        raise
    except ForegroundChildHeld as held:
        return terminal_result(state="failed", text=str(held))
    except Exception as exc:  # noqa: BLE001 - child failures become receipts
        failure_message = error_message(exc)
    finally:
        stream.close()
    if failure_message is not None:
        return child_failure_result(
            terminal_result, clean_no_output, failure_message, failure_error,
            pending_edge=background and bool(child_loop.step_delivery and child_loop.step_delivery.has_pending_edge),
        )
    if final_message is None:
        return clean_no_output("agent error: child ended without a final response")
    from ..runtime.loop.empty_turn import OUTPUT_LIMIT_ERROR_MESSAGE, has_visible_output
    final_text = assistant_text(final_message)
    if not has_visible_output(final_message):  # empty or only eviction receipts
        if final_message.metadata.get("stop_reason") == "max_tokens":
            return terminal_result(state="completed", text=OUTPUT_LIMIT_ERROR_MESSAGE)
        return clean_no_output(
            "agent error: child returned an empty final assistant message"
        )
    if record_report is not None:
        record_report(final_text)
    if child_loop.explicit_finish:
        return terminal_result(state="idle", text=final_text, status="running")
    return terminal_result(state="completed", text=final_text)


class ChildRecoveryPolicyError(ValueError):
    """A policy conflict with a safe, user-facing recovery reason."""


async def _build_child_loop(
    loop: AgentLoop,
    *,
    child_backend: CompletionBackend | None,
    child_store: ConversationStore,
    child_instance_id: str,
    child_depth: int,
    preset: AgentPreset,
    model: object,
    cwd_override: Path | None,
    follow_up_loop: bool,
    description: str,
    child_account_context: Any,
    run_owner: ChildRunTransitionOwner,
    child_turn_control: ChildTurnControl | None = None,
    recovered_explicit_finish: bool | None = None,
) -> tuple[AgentLoop, ChildApprovalPolicy | None]:
    """Build the child under current policy for both spawn and recovery."""
    child_registry: ToolRegistry | None = None
    child_policy: ChildApprovalPolicy | None = None
    child_loop: AgentLoop | None = None

    async def close_construction(*, background_task_cause: str) -> None:
        if child_loop is not None:
            await child_loop.close(background_task_cause=background_task_cause)
        elif is_owned_completion_backend(child_backend):
            await loop.close_backend(child_backend, stage="child_construction")
        if child_registry is not None:
            await child_registry.close(background_task_cause=background_task_cause)

    try:
        recovering = recovered_explicit_finish is not None
        explicit_finish = (
            explicit_finish_eligible(
                global_enabled=loop.explicit_finish,
                preset=preset,
                background=follow_up_loop,
            )
            if recovered_explicit_finish is None
            else recovered_explicit_finish
        )
        runtime_tool_names = {"ask_parent"} if follow_up_loop and preset.harness is None else set()
        if explicit_finish and preset.harness is None:
            runtime_tool_names.update(("finish", "agent_handoff"))
        policy_allowed_runtime_names = frozenset(
            name
            for name in runtime_tool_names
            if loop.tool_registry.tool_is_allowed_by_policy(name)
        )
        try:
            excluded_names, profile_tool_allow = resolve_child_profile_tools(
                preset=preset,
                policy_allowed_names=loop.tool_registry.policy_allowed_registered_names,
                runtime_tool_names=policy_allowed_runtime_names,
            )
        except ValueError as exc:
            if recovering:
                raise ChildRecoveryPolicyError(
                    "current tool policy cannot satisfy the saved profile's required tools"
                ) from exc
            raise
        if preset.harness is not None:
            excluded_names = loop.tool_registry.registered_names
            profile_tool_allow = frozenset()
        child_provider = getattr(child_backend, "provider", None)
        child_image_policy = (
            image_policy_for_provider(child_provider)
            if isinstance(child_provider, str)
            else loop.tool_registry.image_policy
        )
        child_registry = loop.tool_registry.clone_for_session(
            child_store,
            exclude_names=excluded_names,
            exclude_mcp_servers=set(loop._mcp_bindings),
            profile_tool_allow=profile_tool_allow,
            cwd=cwd_override,
            image_policy=child_image_policy,
        )
        if child_account_context is not None:
            child_registry.account_context = child_account_context
        loop._background_owner.store_leases.callback(
            child_registry.background_tasks.release_directory
        )
        if follow_up_loop and preset.harness is None:
            register_ask_parent(
                child_registry,
                channel=loop._background_owner.conversation_channel,
                child_instance_id=child_instance_id,
            )
        parent_policy = loop.tool_registry.approval_policy
        if parent_policy is not None:
            child_policy = ChildApprovalPolicy(
                parent_policy,
                child_store,
                description,
                child_instance_id,
                parent_cwd=loop.tool_registry.cwd,
                child_cwd=child_registry.cwd,
            )
            child_registry.set_approval_policy(child_policy)
        from ..runtime.loop import AgentLoop

        child_model, child_budget = _child_model_and_budget(
            loop, child_backend, child_provider, model
        )

        def record_child_usage(usage: Mapping[str, Any]) -> None:
            model = getattr(child_loop.backend, "model", None) if child_loop is not None else None  # after a switch, the new model
            loop.context_assembler.record_descendant_usage(
                {**usage, "_zeta_model": usage.get("_zeta_model", model or child_model)}
            )

        child_context = await await_joined_offload(
            _child_base_system_prompt, loop, cwd_override, child_registry
        )
        child_scope = getattr(loop, "_live_config_scope", None)
        child_context = _compose_child_project_context(
            child_context,
            preset,
            explicit_finish=explicit_finish,
        )
        child_loop = AgentLoop(
            child_backend,
            child_store,
            registry=child_registry,
            skill_catalog=child_registry.skill_catalog,
            max_turns=None,
            token_budget=child_budget,
            retained_tail=loop.context_assembler.retained_tail,
            runtime_prompt=RuntimePrompt(
                child_context.system_prompt, child_context.prompt_components
            ),
            agent_catalog=child_registry.agent_catalog,
            skip_mcp_mount=True,
            agent_depth=child_depth,
            max_agent_depth=budget.depth_limit(
                loop.max_agent_depth, preset.max_child_depth
            ),
            agent_instance_id=child_instance_id,
            root_project_id=loop.root_project_id,
            root_session_dir=loop.root_session_dir,
            session_tree_budget=await loop.prepare_session_tree_budget(),
            project_registry=loop.project_registry,
            child_lineage_publisher=loop._child_lineage_publisher,
            background_owner=loop._background_owner,
            usage_sink=record_child_usage,
            child_turn_control=child_turn_control,
            live_config_home=child_scope.home if child_scope is not None else None,
            live_config_project_dir=(
                child_scope.project_dir if child_scope is not None else None
            ),
            freeze_live_config=child_scope is None or preset.harness is not None,
            configured_model=loop.configured_model,
            telemetry=loop.telemetry,
            capture_recorder=loop.capture_recorder,
        )

        if not recovering:
            child_loop.agent_profile = preset.name
            if preset.harness is None:
                await child_loop.refresh_live_config(publish=False)

        inherited_prompt = cwd_override is None or same_physical_path(
            cwd_override, loop.store.cwd
        )
        child_loop._configure_project_context_recovery(
            registry=loop.project_registry,
            project_id=loop.root_project_id,
            health=child_context.health,
            prepare=partial(
                _prepare_child_project_context,
                loop, cwd_override, child_registry, preset, explicit_finish,
            ),
            replace_component=("project_memory" if inherited_prompt else None),
        )
        child_loop._child_run_owner = run_owner
        child_loop.explicit_finish = explicit_finish
        child_loop.stall_notice_minutes = loop.stall_notice_minutes
        child_loop.one_shot = getattr(loop, "one_shot", False)
        child_loop.account_context = child_registry.account_context
        if child_loop.explicit_finish and preset.harness is not None:
            # An external child reports with a closing zeta-report block; it has no zeta tools.
            bind_finish_checks(child_loop)
        elif child_loop.explicit_finish:
            register_finish(child_registry, child_loop=child_loop)
            register_handoff(child_loop)
            # Only finish is required to complete the saved contract.
            if recovering and "finish" not in child_registry.registered_names:
                raise ChildRecoveryPolicyError(
                    "current policy blocks required explicit-finish tools: finish"
                )
        loop._background_owner.conversation_channel.register_loop(child_instance_id)
        await child_loop._ensure_step_delivery()
        if not recovering:
            # Fresh stores have no descendants to recover. Native children do
            # not run the frontend activation hook that marks the root ready.
            loop._background_owner.notification_recovery_ready(child_store)
        if loop.plan_mode:
            child_loop.set_plan_mode(True)
        child_loop.set_background_event_sink(loop._publish_background_event)
        return child_loop, child_policy
    except asyncio.CancelledError:
        cleanup = asyncio.create_task(
            close_construction(background_task_cause="child spawn setup canceled")
        )
        await _complete_despite_cancellation(cleanup)
        raise
    except BaseException:
        await close_construction(background_task_cause="child spawn setup failed")
        raise


async def run_agent_tool(
    loop: AgentLoop,
    tool_call: ToolCall,
    arguments: dict[str, Any],
    abort_signal: ToolAbortSignal,
    publisher: ToolStreamPublisher | None,
    validate_result: Callable[[object, str], ToolResult],
    error_message: Callable[[BaseException], str],
    execution_context: ToolExecutionContext | None = None,
) -> dict[str, object]:
    return await loop._background_owner.start_child_setup(lambda: _child_spawn.observe_child_setup(
        lambda observation: _run_child(
            loop, tool_call, arguments, abort_signal, publisher, validate_result,
            error_message, execution_context, observation=observation,
        ),
    ))


async def spawn_child(
    loop: AgentLoop,
    *,
    agent_type: str,
    task: str,
    cwd: str | None,
    model: str | None = None,
    worktree: dict[str, Any] | None = None,
    operation_id: str | None = None,
    wire_params: Mapping[str, object] | None = None,
    return_outcome: bool = False,
) -> str | SpawnChildOutcome:
    arguments: dict[str, Any] = {
        "preset": agent_type,
        "prompt": task,
        "description": delivery_preview(task),
        "background": True,
        **({"cwd": cwd} if cwd is not None else {}),
        **({"worktree": dict(worktree)} if worktree is not None else {}),
        **({"model": model} if model is not None else {}),
    }

    async def _run_spawn() -> SpawnChildOutcome:
        if operation_id is None:
            result = await _run_child(
                loop, None, arguments, ToolAbortSignal(), None, validated_tool_result, str,
                return_outcome=True,
            )
            assert isinstance(result, SpawnChildOutcome)
            return result

        params: Mapping[str, object] = (
            wire_params
            if wire_params is not None
            else {
                "session_id": loop.store.session_id,
                "agent_type": agent_type,
                "task": task,
                **({"cwd": cwd} if cwd is not None else {}),
                **({"worktree": dict(worktree)} if worktree is not None else {}),
                **({"model": model} if model is not None else {}),
            }
        )
        session = await IdempotentSpawnSession.begin(
            loop, operation_id=operation_id, wire_params=params
        )
        if isinstance(session, SpawnChildOutcome):
            return session
        try:
            result = await _run_child(
                loop, None, arguments, ToolAbortSignal(), None, validated_tool_result, str,
                idempotent_op=session, return_outcome=True,
            )
            assert isinstance(result, SpawnChildOutcome)
            return result
        finally:
            await run_shielded(session.close())

    # A disconnected controller must not interrupt the durable start sequence.
    with tool_observation_scope(None, None, ""):
        launch = loop._background_owner.start_child_setup(_run_spawn)
    if await _complete_despite_cancellation(launch):
        raise asyncio.CancelledError
    outcome = launch.result()
    return outcome if return_outcome else outcome.run_id


@child_worktree.owns_child_directory
async def _run_child(
    loop: AgentLoop,
    tool_call: ToolCall | None,
    arguments: dict[str, Any],
    abort_signal: ToolAbortSignal,
    publisher: ToolStreamPublisher | None,
    validate_result: Callable[[object, str], ToolResult],
    error_message: Callable[[BaseException], str],
    execution_context: ToolExecutionContext | None = None,
    *,
    directory: child_worktree.ChildDirectory,
    observation: _child_spawn.ChildSpawnObservation | None = None,
    idempotent_op: IdempotentSpawnSession | None = None,
    return_outcome: bool = False,
) -> dict[str, object] | str | SpawnChildOutcome:
    external = tool_call is None
    if external or current_effect_link() is None:
        observation = None
    if tool_call is None:
        # Existing markers and cards use a call id; no tool execution is admitted.
        tool_call = ToolCall(f"spawn-{uuid4().hex}", "agent", arguments)

    def failure(
        text: str, *, code: str = "invalid_params", public_detail: bool = False,
        refusal: ChildRefusalClass | None = None,
    ) -> dict[str, object]:
        if external:
            raise ChildControlError(code, detail=text if public_detail else None)
        if observation is not None and refusal is not None:
            observation.refuse(refusal)
        return loop._child_result_payload(tool_call.id, text, state="failed")

    try:
        prompt = arguments.get("prompt")
        description = arguments.get("description")
        if type(prompt) is not str or not prompt.strip():
            return failure(
                "agent error: prompt must be a nonempty string", refusal="invalid_prompt",
            )
        if type(description) is not str or not description.strip():
            return failure(
                "agent error: description must be a nonempty string", refusal="invalid_description",
            )
        admission = loop.child_model_policy().admit(arguments)
        if admission.error is not None:
            return failure(f"agent error: {admission.error}", public_detail=True, refusal="model_policy")
        preset = admission.preset
        effective_model = admission.effective_model
        assert preset is not None and effective_model is not None
        if preset.harness and (refusal := await external_spawn_refusal(loop, controller=external)) is not None:
            return refusal
        if (
            loop.plan_mode
            and preset.source == "packaged"
            and preset.name == GENERAL_PRESET.name
        ):
            return failure(
                "agent error: general agents are unavailable in plan mode; "
                "use agent_type 'explore' or 'plan'", refusal="plan_mode",
            )
        requested_max_turns = arguments.get("max_turns", preset.max_turns)
        if requested_max_turns is not None and not valid_max_turns(requested_max_turns):
            return failure(
                "agent error: max_turns must be a positive integer", refusal="invalid_max_turns",
            )
        if (refusal := await directory.prepare(arguments, loop, preset, external=external)) is not None:
            return failure(refusal[0], public_detail=refusal[1], refusal="directory_prepare")
        # The long kinds default to background -- a run on someone else's model, or
        # one sized for a big task. Waiting on either blocks the orchestrator for
        # the whole thing. An explicit background argument still wins.
        background = arguments.get(
            "background",
            preset.harness is not None or admission.requested_model is not None or preset.model is not None
            or (preset.source == "packaged" and preset.name == RUN_PRESET.name),
        )
        if type(background) is not bool:
            return failure("agent error: background must be a boolean", refusal="invalid_background")
        if getattr(loop, "one_shot", False):
            if external:
                raise ChildControlError("operation_busy")
            # Headless exits after this turn, so a background child would be canceled.
            background = False
        child_depth, nesting_error = budget.child_depth(
            loop.agent_depth, loop.max_agent_depth, background
        )
        if nesting_error is not None:
            return failure(nesting_error, code="operation_busy", refusal="nesting_limit")
        child_backend = external_child = child_account_pins = None
        account_context = getattr(loop, "account_context", None)
        if preset.harness is not None:
            try:
                external_child = await _ExternalChild.select(loop, preset.harness, background=background, selected_model=effective_model)
            except ChildControlError as exc:
                assert exc.detail is not None
                return failure(exc.detail, code=exc.code, public_detail=True, refusal="external_harness_selection")
        else:
            same_model = effective_model == getattr(loop.backend, "model", None)
            if same_model and admission.requested_model is not None:
                # Backend resolution only skips catalog lookup when using the parent's model.
                try:
                    provider_for_model(effective_model)
                except ValueError as exc:
                    return failure(f"agent error: {exc}", code="state_unavailable")
            reuses_backend = same_model and not is_owned_completion_backend(loop.backend)
            backend_error = None
            if account_context is not None:
                # Pin before the build, so the backend runs on the account the pins name.
                # A shared backend keeps its account; pin_provider keeps the parent's.
                child_account_pins, backend_error = await await_joined_offload(
                    snapshot_child_accounts, loop, effective_model,
                    spread=not reuses_backend and arguments.get("pin_provider") is not True,
                )
            if backend_error is None:
                if reuses_backend and account_context is None:
                    child_backend, backend_error = resolve_child_backend(loop, effective_model)
                else:
                    child_backend, backend_error = await asyncio.to_thread(
                        resolve_child_backend, loop, effective_model, pinned_context=child_account_pins
                    )
            if external and isinstance(backend_error, ChildControlError):
                raise backend_error
            if backend_error is not None:  # an in-loop failure ignores code; it only shows the text
                return failure(str(getattr(backend_error, "detail", None) or backend_error), code="state_unavailable", refusal="backend_resolution")
            if (hold_error := await refuse_held_child_backend(loop, child_backend, child_account_pins)) is not None:
                return failure(hold_error, code="state_unavailable", public_detail=True, refusal="held_backend")
            try:
                await loop._ensure_mcp_servers()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - setup failures become receipts
                return failure(
                    f"agent error: {error_message(exc)}", code="state_unavailable", refusal="mcp_setup",
                )
    except ChildControlError as exc:
        if idempotent_op is not None and idempotent_op.is_reserved and exc.code != "operation_busy":
            await run_shielded(idempotent_op.mark_failed("setup_failed", directory))
            raise ChildControlError("state_unavailable") from None
        raise
    accepts_follow_ups = has_follow_up_loop(accepts_follow_ups=preset.accepts_follow_ups, background=background)
    # External children always run in the run consumer for durable controls; the public field is the capability.
    follow_up_loop = accepts_follow_ups or external_child is not None
    stored_agent_type = (
        None
        if preset.source == "packaged" and preset.name == GENERAL_PRESET.name
        else preset.name
    )
    if observation is not None:
        observation.submit(preset, background, effective_model, child_depth)
    parent_identity = loop.agent_instance_id or loop.store.session_id
    if idempotent_op is not None:
        try:
            child_number, child_instance_id = await idempotent_op.reserve_and_prepare(
                loop, directory, parent_identity=parent_identity
            )
        except asyncio.CancelledError:
            await run_shielded(idempotent_op.reconcile_cancel(directory))
            raise
    else:
        child_number = await loop.store._commit_storage_command(_AllocateAgentIndexCommand())
        child_instance_id = f"{parent_identity}:{child_number}"
        if observation is not None:
            observation.allocated(child_instance_id)
        if (worktree_error := await directory.create(loop.tool_registry, child_instance_id)) is not None:
            return failure(f"agent error: worktree: {worktree_error}")
    if observation is not None and idempotent_op is not None:
        observation.allocated(child_instance_id)
    child_cwd = directory.cwd_override or str(loop.store.cwd)
    agents_root = loop.store.session_dir / "agents"
    opened: list[ConversationStore] = []

    def open_child_store() -> ConversationStore:
        with track_child_spawn_lock(ChildSpawnLockKind.CHILD_STORE):
            store = ConversationStore(
                agents_root,
                session_id=str(child_number),
                cwd=child_cwd,
                _storage_lease=loop.store._storage_lease,
                _owner_surface="child",
            )
            opened.append(store)
            return store

    try:
        child_store = await loop.store._to_thread_store(open_child_store)
    except asyncio.CancelledError:
        # _to_thread_store finishes the worker before it raises, so close its store.
        for store in opened:
            await store._to_thread_store(store.close)
        if idempotent_op is not None and not idempotent_op.completed:
            await run_shielded(idempotent_op.mark_failed("request_canceled", directory))
        raise
    except Exception:
        for store in opened:
            await store._to_thread_store(store.close)
        if idempotent_op is not None and not idempotent_op.completed:
            await run_shielded(idempotent_op.mark_failed("setup_failed", directory))
            raise ChildControlError("state_unavailable") from None
        raise
    def prepare_child_store() -> None:
        child_store.activate_runtime_lease()
        child_store.accepts_follow_ups = accepts_follow_ups
        child_store.mark_agent_parent(tool_call.id, agent_type=stored_agent_type)

    try:
        await child_store._to_thread_store(prepare_child_store)
    except asyncio.CancelledError:
        await child_store._to_thread_store(child_store.close)
        if idempotent_op is not None and not idempotent_op.completed:
            await run_shielded(idempotent_op.mark_failed("request_canceled", directory))
        raise
    except BaseException:
        await child_store._to_thread_store(child_store.close)
        if idempotent_op is not None and not idempotent_op.completed:
            await run_shielded(idempotent_op.mark_failed("setup_failed", directory))
            raise ChildControlError("state_unavailable") from None
        raise
    loop._background_owner.store_leases.enter_context(child_store)
    loop._background_owner.track_store(child_store)
    child_path = str(child_store.session_dir)
    explicit_finish = explicit_finish_eligible(
        global_enabled=loop.explicit_finish, preset=preset, background=background,
    )

    def record_lifecycle(selected_accounts: dict[str, object]) -> None:
        make_record_child_lifecycle(
            account_context=account_context,
            selected_accounts=selected_accounts,
            child_store=child_store,
            child_instance_id=child_instance_id,
            child_depth=child_depth,
            preset=preset,
            description=description,
            child_cwd=child_cwd,
            model=effective_model,
            provider_switch={"state": "pinned"} if arguments.get("pin_provider") is True else None,
            worktree=directory.record,
        )()

    async def release_setup_store() -> None:
        loop._agent_child_stores.pop(tool_call.id, None)
        loop._agent_child_turns.pop(tool_call.id, None)
        loop._agent_child_types.pop(tool_call.id, None)
        loop._background_owner.unregister(child_instance_id)
        loop._background_owner.finish_store(child_store)
        await loop._background_owner.wait_for_store_closes()

    async def prepare_setup_cancel() -> None:
        if child_store.agent_lifecycle() is None:
            await await_joined_offload(record_lifecycle, {})
            await await_joined_offload(child_store.announce_agent_lifecycle_start)
        if not store_bound:
            child_store.bind_owner_thread()

    async def end_setup(failure: str | None = None) -> None:
        try:
            if run_owner.suspending:
                await run_owner.persist_suspension("normal_exit")
                return
            if failure is None:
                await run_owner.cancel()
            elif not store_bound:  # a bound store recorded its failure already
                await prepare_setup_cancel()
                await run_owner.complete_foreground("failed", failure, 0)
            await loop.store._commit_storage_command(_FinishAgentChildCommand(marker_key=child_instance_id))
        finally:
            await release_setup_store()

    setup_task = asyncio.current_task()
    assert setup_task is not None
    store_bound = False
    selected_accounts = child_account_pins.snapshot() if child_account_pins is not None else {}
    resume = child_resume_descriptor(
        loop, external_child, child_backend, preset, admission.requested_model, effective_model,
        arguments.get("max_turns"), requested_max_turns, child_depth, child_cwd, description,
        background=background, follow_up=follow_up_loop, explicit_finish=explicit_finish, selected_accounts=selected_accounts,
    )

    delivery_policy = loop.tool_registry.delivery_policy

    async def register_run() -> ChildRunTransitionOwner:
        await loop.store._commit_storage_command(_RegisterAgentChildCommand(
            tool_call=tool_call, child_session_path=child_path, description=description,
            agent_type=stored_agent_type, background=background,
            child_instance_id=child_instance_id, accepts_follow_ups=accepts_follow_ups,
            explicit_finish=explicit_finish, turns_used=0, resume=resume,
        ))
        return loop._background_owner.begin_run(
            child_instance_id, child_store, tool_call.id, setup_task, prepare_setup_cancel,
            parent_store=loop.store, parent_instance_id=loop.agent_instance_id,
            description=description if background else None, explicit_finish=explicit_finish,
            background=background, delivery_policy=delivery_policy,
        )

    # Join a submitted marker commit and register its owner even if interrupted.
    try:
        registration = loop._background_owner.register_child_setup(register_run)
        setup_interrupted = await _complete_despite_cancellation(registration)
    except asyncio.CancelledError:
        await release_setup_store()
        if idempotent_op is not None and not idempotent_op.completed:
            await run_shielded(idempotent_op.mark_failed("request_canceled", directory))
        raise
    except BaseException:
        await release_setup_store()
        if idempotent_op is not None and not idempotent_op.completed:
            await run_shielded(idempotent_op.mark_failed("setup_failed", directory))
            raise ChildControlError("state_unavailable") from None
        raise
    run_owner = registration.result()
    directory.keep_if_suspended(run_owner)
    child_policy: ChildApprovalPolicy | None = None
    child_start_row_durable = False
    try:
        if setup_interrupted or run_owner.quiescing:
            if run_owner.recoverable and run_owner.quiescing:
                await run_owner.suspend()
            raise asyncio.CancelledError
        if loop._child_lineage_publisher is not None:
            link = {
                "project_id": loop.root_project_id,
                "session_id": child_instance_id,
                "role": "worker",
                "parent_session_id": parent_identity,
                "transcript_path": child_path,
            }
            try:
                await await_joined_offload(loop._child_lineage_publisher.publish, link)
            except (ProjectRegistryError, OSError, ValueError) as exc:
                logger.warning("could not record child project lineage: %s", exc)
        child_turn_control = turn_control_for(requested_max_turns, child_path)

        async def start_run() -> None:
            nonlocal child_start_row_durable
            # The child's identity is durable before its start row, so no history read can project
            # the row without it; durable operation completion precedes live start publication.
            await child_store._to_thread_store(lambda: record_lifecycle(selected_accounts))
            entry = await loop.store.append_child_run_started_async(
                child_instance_id,
                parent_identity if loop.agent_instance_id is not None else None,
                stored_agent_type,
                description,
                _now(),
            )
            child_start_row_durable = True
            if idempotent_op is not None:
                await idempotent_op.complete_and_close()

            await _child_spawn.publish_child_start(child_store, child_instance_id, entry, observation)

        await run_owner.start(start_run)
        child_store.bind_owner_thread()
        store_bound = True
        loop._agent_child_stores[tool_call.id] = child_store
        loop._agent_child_turns[tool_call.id] = 0
        loop._agent_child_types[tool_call.id] = preset.name
        if publisher is not None:
            publisher.set_metadata(
                {"child_session_path": child_path, "depth": child_depth}
            )
        child_loop, child_policy = await _build_child_loop(
            loop,
            child_backend=child_backend,
            child_store=child_store,
            child_instance_id=child_instance_id,
            child_depth=child_depth,
            preset=preset,
            model=effective_model,
            cwd_override=directory.cwd_override,
            follow_up_loop=follow_up_loop,
            description=description,
            child_account_context=child_account_pins,
            child_turn_control=child_turn_control,
            run_owner=run_owner,
        )
        loop._background_owner.attach_loop(child_loop)
        child_loop.agent_background = background
    except asyncio.CancelledError:
        await _complete_despite_cancellation(asyncio.create_task(end_setup()))
        if idempotent_op is not None and not idempotent_op.completed:
            if run_owner.suspending or child_start_row_durable:
                await run_shielded(idempotent_op.close())
            else:
                await run_shielded(idempotent_op.mark_failed("request_canceled", directory))
        raise
    except Exception as exc:
        if not store_bound:
            try:
                interrupted = await _complete_despite_cancellation(asyncio.create_task(end_setup(f"agent error: {error_message(exc)}")))
            except Exception:
                interrupted = False
                logger.exception("could not record failed child setup %s", child_instance_id)
            if idempotent_op is not None and not idempotent_op.completed:
                if run_owner.suspending or child_start_row_durable:
                    await run_shielded(idempotent_op.close())
                else:
                    await run_shielded(idempotent_op.mark_failed("setup_failed", directory))
                    if not interrupted:
                        raise ChildControlError("state_unavailable") from None
            if interrupted:
                raise asyncio.CancelledError
            raise
        failure_text = f"agent error: {error_message(exc)}"
        terminal_stats = _foreground_terminal_stats(child_store, "failed", 0)
        failure_payload = loop._child_result_payload(
            tool_call.id,
            failure_text,
            state="failed",
            child_session_path=child_path,
            agent_type=preset.name,
            child_instance_id=child_instance_id,
            depth=child_depth,
            stats=terminal_stats,
        )
        try:
            await _complete_despite_cancellation(asyncio.create_task(
                run_owner.complete_foreground(
                    "failed", failure_payload["content"][0]["text"], 0, canonical=True,
                )
            ))
        finally:
            loop._background_owner.unregister(child_instance_id)
        if external:
            if await _complete_despite_cancellation(asyncio.create_task(end_setup(failure_text))):
                raise asyncio.CancelledError
            raise ChildControlError("state_unavailable") from None
        return failure_payload
    directory.installed()
    if observation is not None:
        observation.installed(background=background)
    installed_result = await _run_installed_child(
        loop, child_loop, child_store, run_owner, tool_call,
        prompt=prompt, description=description, preset=preset, child_depth=child_depth,
        child_instance_id=child_instance_id, background=background, follow_up_loop=follow_up_loop,
        child_policy=child_policy, child_account_pins=child_account_pins, external=external,
        external_child=external_child,
        abort_signal=abort_signal, publisher=publisher, validate_result=validate_result,
        error_message=error_message, execution_context=execution_context,
    )
    if return_outcome:
        assert isinstance(installed_result, str)
        reply_wt = (
            idempotent_op.reply_worktree
            if idempotent_op is not None
            else public_reply_worktree(directory.record)
        )
        return SpawnChildOutcome(
            run_id=installed_result,
            duplicate=False if idempotent_op is not None else None,
            worktree=reply_wt,
        )
    return installed_result


async def _run_installed_child(
    loop: AgentLoop,
    child_loop: AgentLoop,
    child_store: ConversationStore,
    run_owner: ChildRunTransitionOwner,
    tool_call: ToolCall,
    *,
    prompt: str,
    description: str,
    preset: AgentPreset,
    child_depth: int,
    child_instance_id: str,
    background: bool,
    follow_up_loop: bool,
    child_policy: ChildApprovalPolicy | None,
    child_account_pins: Any,
    external: bool,
    abort_signal: ToolAbortSignal,
    publisher: ToolStreamPublisher | None,
    validate_result: Callable[[object, str], ToolResult],
    error_message: Callable[[BaseException], str],
    execution_context: ToolExecutionContext | None,
    activation: asyncio.Event | None = None,
    resumed_idle: bool = False,
    external_child: _ExternalChild | None = None,
) -> dict[str, object] | str:
    child_path = str(child_store.session_dir)
    setup_task = asyncio.current_task()
    assert setup_task is not None
    lifecycle_sink = (
        execution_context.lifecycle_sink if execution_context is not None else None
    )

    def publish(status: str, *, step: bool = False) -> None:
        if background:
            event_data: dict[str, object] = {
                "stream": "stdout", **nested_call_data(tool_call.id, tool_call.id.rpartition(":code:")[0]),
            }
            if step:
                event_data["step"] = status
            if loop.agent_instance_id is not None:
                event_data["agent_instance_id"] = loop.agent_instance_id
            loop._publish_background_event(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_UPDATE,
                    tool_call=tool_call,
                    delta=f"{description}: {status}\n",
                    data=event_data,
                )
            )
        elif publisher is not None:
            publisher.publish(f"{description}: {status}\n", "stdout")

    def child_turns() -> int:
        return loop._agent_child_turns.get(tool_call.id, 0)

    def update_step(step: str) -> None:
        child_store.update_agent_lifecycle(current_step=step)

    def set_pre_dispatch_step(step: str) -> None:
        status = f"turn {child_turns() + 1}: {step}"
        update_step(status)
        publish(status, step=True)

    def report_pre_dispatch_stall(step: str, error: str) -> None:
        set_pre_dispatch_step(step)
        _child_spawn.child_stalled(getattr(loop, "capture_recorder", None), child_instance_id)

        async def notify_parent() -> None:
            try:
                await loop._background_owner.conversation_channel.publish_idle(
                    child_instance_id=child_instance_id,
                    child_session_path=child_path,
                    description=description,
                    text=error,
                )
            except LookupError:
                # The progress update is still visible if the parent closed.
                pass
            except Exception:
                logger.exception("could not notify parent of stalled child %s", child_instance_id)

        loop._create_task(notify_parent())

    if external_child is None and run_owner.provider_recovery_enabled:
        run_owner.bind_provider_recovery(child_loop.backend)
    child_loop._set_pre_dispatch_step = set_pre_dispatch_step
    child_loop._report_pre_dispatch_stall = report_pre_dispatch_stall

    terminal_state: str | None = None
    terminal_text = ""
    canonical_text: str | None = None

    def finish_lifecycle(state: str, text: str) -> dict[str, object]:
        nonlocal terminal_state, terminal_text
        turns_used = child_turns()
        if background:
            child_store.update_agent_lifecycle(turns_used=turns_used)
            return agent_stats(child_store.agent_lifecycle(), turns_used=turns_used)
        terminal_state, terminal_text = state, text
        return _foreground_terminal_stats(child_store, state, turns_used)
    def child_result(
        text: str,
        *,
        state: TerminalState | None = None,
        error: bool | None = None,
        status: str | None = None,
        stats: dict[str, object] | None = None,
        include_stats: bool = not background,
        notice: str | None = None,
        notice_items: Sequence[str] | None = None,
        max_bytes: int | None = None,
        persist_receipt: bool = True,
        terminal_error: TerminalError | None = None,
    ) -> dict[str, object]:
        nonlocal canonical_text
        payload = loop._child_result_payload(
            tool_call.id,
            text,
            state=state,
            error=error,
            child_session_path=child_path,
            agent_type=preset.name,
            status=status,
            child_instance_id=child_instance_id,
            description=description if background else None,
            depth=child_depth,
            stats=stats,
            include_stats=include_stats,
            notice=notice,
            notice_items=notice_items,
            max_bytes=max_bytes,
            terminal_error=terminal_error,
        )
        if not background and state is not None and persist_receipt:
            content = payload.get("content")
            if (
                isinstance(content, list)
                and content
                and isinstance(content[0], dict)
                and isinstance(content[0].get("text"), str)
            ):
                canonical_text = content[0]["text"]
        return payload

    def finish_turn_limit(text: str) -> dict[str, object]:
        nonlocal canonical_text
        stats = finish_lifecycle("completed", text)
        payload = child_result(text, state="completed", stats=stats, persist_receipt=False)
        canonical_text = build_turn_limit_result(payload["content"][0]["text"], child_path)
        return payload

    def publish_lifecycle(
        kind: str,
        call: ToolCall | None,
        *,
        tool_result: ToolResult | None = None,
        depth: int | None = None,
        owner: object = None,
        approval_origin: object = None,
        started_at: object = None,
    ) -> None:
        if call is None:
            return
        event_type = {
            "approval_start": StreamEventType.TOOL_APPROVAL_START,
            "approval_end": StreamEventType.TOOL_APPROVAL_END,
            "execution_start": StreamEventType.TOOL_EXECUTION_START,
            "execution_end": StreamEventType.TOOL_EXECUTION_END,
        }.get(kind)
        if event_type is None:
            return
        data = {"depth": child_depth if depth is None else depth}
        data["agent_instance_id"] = owner if type(owner) is str else child_instance_id
        if approval_origin in {"automatic", "user"}:
            data["approval_origin"] = approval_origin
        if type(started_at) is str:
            data["started_at"] = started_at
        if background:
            loop._publish_background_event(
                StreamEvent(
                    event_type,
                    tool_call=call,
                    tool_result=tool_result,
                    data=data,
                )
            )
        elif lifecycle_sink is not None:
            lifecycle_sink(kind, call, data, tool_result)

    update_turns, record_tool_call, save_progress_while_running = make_child_progress_callbacks(
        loop=loop,
        child_store=child_store,
        child_marker_key=child_instance_id,
        child_tool_call_id=tool_call.id,
        recoverable=run_owner.recoverable,
    )

    loop._background_owner.causal_episodes.associate_new_member(
        child_instance_id, loop.agent_instance_id
    )
    finish_gate_state = FinishGateState()
    receipt_components: dict[str, str] = {}
    run_kwargs: dict[str, Any] = (
        {
            "child_store": child_store,
            "tool_call_id": tool_call.id,
            "max_receipt_bytes": getattr(
                loop.tool_registry, "max_output_chars", MAX_AGENT_RESULT_BYTES
            ),
            "receipt_components": receipt_components,
            "finish_gate_state": finish_gate_state,
            "finish_turn_limit": finish_turn_limit,
            "explicit_finish_metadata": {
                "child_instance_id": child_instance_id,
                "description": description,
                **({"agent_type": preset.name} if preset.name != "general" else {}),
                **({"depth": child_depth} if child_depth != 1 else {}),
            },
        }
        if follow_up_loop
        else {
            "origin": MessageOrigin.AGENT_PROMPT,
            "record_report": lambda report: receipt_components.setdefault(
                "report", report
            ),
            "finish_gate_state": finish_gate_state,
            "child_store": child_store,
            "finish_turn_limit": finish_turn_limit,
        }
    )
    if resumed_idle:
        run_kwargs.update(resumed_idle=True, tool_call_id=tool_call.id)
        run_kwargs.pop("origin", None)
    if activation is not None and not resumed_idle:
        run_kwargs["harness_notice_message"] = harness_notice(
            "child recovery", prompt, event="child_recovery", visible=False,
        )
    spawn_ready = activation if activation is not None else asyncio.Event() if external else None

    async def commit_foreground_terminal(result: dict[str, object]) -> None:
        if background or terminal_state is None:
            return
        text = canonical_text
        if text is None and follow_up_loop:
            content = result.get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                candidate = content[0].get("text")
                if isinstance(candidate, str):
                    text = candidate
        structured = result.get("structuredContent")
        await run_owner.complete_foreground(
            terminal_state, text or terminal_text, child_turns(), canonical=text is not None,
            terminal_error=read_terminal_error(structured.get("terminal_error")) if isinstance(structured, dict) else None,
        )
        _child_spawn.child_terminal(getattr(loop, "capture_recorder", None), child_instance_id, terminal_state, child_turns())

    turn_scope = (
        external_child.open_turns(loop.store, child_store, run_owner, child_policy, publish_lifecycle)
        if external_child is not None else nullcontext((None, {}))
    )
    initial_prompt = f"{preset.body}\n\n{prompt}" if external_child is not None and preset.body else prompt

    async def run_child() -> dict[str, object]:
        restoring = external_child is not None and resumed_idle
        if spawn_ready is not None and not restoring:
            await spawn_ready.wait()
        hold_wake = HoldWake(
            loop._background_owner.conversation_channel if background else None,
            child_instance_id, child_path, description, child_account_pins, child_store,
            None if child_account_pins is None
            else ChildFailover(loop, child_loop, preset.name, child_instance_id, child_store),
        )
        await hold_wake.start()
        # Joined before this task returns, so no save lands after the suspend or finish write.
        progress_saver = loop._create_task(save_progress_while_running()) if run_owner.recoverable else None
        stall_wake = loop._create_task(StallWake(
            loop._background_owner.conversation_channel, child_instance_id, child_store.session_dir, description, loop.stall_notice_minutes * 60,
            observe_stall=partial(_child_spawn.child_stalled, loop.capture_recorder, child_instance_id),
        ).run()) if background and loop.stall_notice_minutes > 0 else None
        try:
            async with turn_scope as (external_turn, idle_wait):
                if restoring and activation is not None:
                    await activation.wait()
                consume = (
                    partial(run_consumer.consume_run, consume_child)
                    if follow_up_loop or resumed_idle
                    else consume_child
                )
                result = await consume(
                    child_loop,
                    initial_prompt,
                    _external_turn=external_turn,
                    **run_kwargs, **idle_wait,
                    child_path=child_path,
                    publish=publish,
                    hold_wake=hold_wake,
                    child_turns=child_turns,
                    update_turns=update_turns,
                    record_tool_call=record_tool_call,
                    update_step=update_step,
                    finish_lifecycle=finish_lifecycle,
                    publish_lifecycle=publish_lifecycle,
                    child_result=child_result,
                    error_message=error_message,
                )
        finally:
            for watcher in filter(None, (progress_saver, stall_wake)):
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
        await commit_foreground_terminal(result)
        return result

    child_task = loop._create_task(run_child())

    def abort_runtime() -> None:
        child_loop.admit_abort()
        child_loop.tool_registry.abort()

    async def cleanup_canceled_child() -> None:
        loop._background_owner.cancel_subtree(child_instance_id, include_self=False)
        if not child_task.done():
            child_task.cancel()
        await loop._background_owner.wait_for_descendant_watchers(child_instance_id)
        await asyncio.gather(child_task, return_exceptions=True)
        await child_store.drop_client_steering_async("abort")

    run_owner.attach_runtime(child_task, abort_runtime, cleanup_canceled_child, child_loop.admit_abort)
    if not external:
        loop._background_owner.finish_child_setup(setup_task)

    if background:
        # Lifecycle final_result and the notification reuse the bounded
        # background receipt text, so respect both output limits.
        background_receipt_bytes = min(
            getattr(loop.tool_registry, "max_output_chars", MAX_AGENT_RESULT_BYTES),
            MAX_AGENT_NOTIFICATION_TEXT,
        )

        async def cleanup_background_child() -> None:
            await loop._background_owner.wait_for_descendant_watchers(
                child_instance_id
            )
            loop._agent_child_stores.pop(tool_call.id, None)
            loop._agent_child_turns.pop(tool_call.id, None)
            loop._agent_child_types.pop(tool_call.id, None)
            loop._background_child_cancellers.pop(tool_call.id, None)
            loop._background_child_watchers.pop(tool_call.id, None)
            loop._background_owner.unregister(child_instance_id)
            loop._background_owner.finish_store(child_store)
            if child_policy is not None:
                await child_policy.cleanup()

        async def close_background_child(cause: str) -> tuple[str, ...]:
            return await child_loop.close(
                background_task_cause=cause, cancel_background=False
            )

        async def finish_background() -> None:
            lifecycle = asyncio.create_task(
                finish_background_child(
                    child_task=child_task,
                    child_store=child_store,
                    parent_store=loop.store,
                    tool_call=tool_call,
                    child_instance_id=child_instance_id,
                    child_path=child_path,
                    description=description,
                    child_turns=child_turns,
                    build_result=lambda text, error, status, stats, notice=None, notice_items=None, terminal_error=None: (
                        child_result(
                            text,
                            error=error,
                            status=status,
                            stats=stats,
                            include_stats=True,
                            notice=notice,
                            notice_items=notice_items,
                            max_bytes=background_receipt_bytes,
                            terminal_error=terminal_error,
                        )
                    ),
                    validate_result=validate_result,
                    publish_event=loop._publish_background_event,
                    cleanup=cleanup_background_child,
                    close_child=close_background_child,
                    error_message=error_message,
                    marker_key=child_instance_id,
                    agent_instance_id=loop.agent_instance_id,
                    background_owner=loop._background_owner,
                    max_receipt_bytes=background_receipt_bytes,
                    run_owner=run_owner,
                    child_loop=child_loop,
                    finish_gate_state=finish_gate_state,
                )
            )
            try:
                if await _complete_despite_cancellation(lifecycle):
                    raise asyncio.CancelledError
            except SessionFileIntegrityError as error:
                loop._background_owner.report_storage_failure(error)

        watcher = loop._create_task(finish_background())
        loop._background_child_watchers[tool_call.id] = watcher
        loop._background_child_cancellers[tool_call.id] = run_owner.request_cancel
        loop._background_owner.attach_run_watcher(child_instance_id, watcher)
        # The tree owner now keeps this task pair alive after this loop closes.
        loop._tracked_tasks.discard(child_task)
        loop._tracked_tasks.discard(watcher)
        if activation is not None:
            return child_instance_id
        running_result = child_result(
            (
                f"background agent started: handle={child_instance_id} "
                f"({description}). Completion is announced automatically: "
                "while you run, after your current tool call and before your "
                "next model call; while you are idle, at your next turn. Use "
                "agent_status or agent_output only for on-demand inspection."
            ),
            error=False,
            status="running",
        )
        running_tool_result = validate_result(running_result, tool_call.id)
        await _publish_background_start(
            loop, tool_call, running_tool_result, child_instance_id, child_path, child_depth,
            spawned=external, code_frame=execution_context is not None and execution_context.code_frame,
        )
        if external:
            assert spawn_ready is not None
            spawn_ready.set()
            return child_instance_id
        return running_result

    loop._background_owner.attach_run_watcher(child_instance_id, child_task)
    abort_task = loop._create_task(abort_signal.wait())
    try:
        done, _ = await asyncio.wait(
            (child_task, abort_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        # A completed child wins an abort race so descendants can be adopted by receipt processing.
        if child_task in done:
            return child_task.result()
        if abort_task in done:
            raise asyncio.CancelledError()
    except asyncio.CancelledError:
        await _complete_despite_cancellation(asyncio.create_task(run_owner.cancel_and_join()))
        raise
    finally:
        loop._background_owner.unregister(child_instance_id)
        try:
            if child_policy is not None:
                await child_policy.cleanup()
        finally:
            if not abort_task.done():
                abort_task.cancel()
            try:
                await asyncio.gather(abort_task, return_exceptions=True)
            finally:
                close_task = asyncio.create_task(
                    child_loop.close(
                        cancel_background=False,
                        background_task_cause=child_cleanup_details(
                            "foreground", child_task.cancelled()
                        )[0],
                    )
                )
                if await _complete_despite_cancellation(close_task):
                    raise asyncio.CancelledError()
                # Foreground: the receipt is already committed, so agent_status carries the worktree result.
                if not run_owner.suspending and await _complete_despite_cancellation(
                    asyncio.create_task(
                        child_worktree.release_finished_worktree(loop._background_owner, child_store, child_instance_id)
                    )
                ):
                    raise asyncio.CancelledError()
