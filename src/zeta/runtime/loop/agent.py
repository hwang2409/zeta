"""The provider-neutral agent loop."""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Mapping,
    Sequence,
)
from contextlib import ExitStack, aclosing
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeVar

from ...accounts import AccountCredentials
from ...accounts.static import StaticCredentials
from ...agent.background_owner import BackgroundAgentOwner
from ...agent.budget import (
    DEFAULT_MAX_AGENT_DEPTH,
    DEFAULT_STALL_NOTICE_MINUTES,
    HARD_MAX_AGENT_DEPTH,
    agent_tool_available,
)
from ...agent.durable import durable_message
from ...agent.notifications import AgentNotificationMixin, _NotificationHold
from ...agent.pending_delivery import (
    SHUTDOWN_DELIVERY_TIMEOUT_SECONDS,
    NotificationInput,
    PreparedRequest,
    ProducerResult,
    StepDeliveryFlow,
    delivery_disposition,
)
from ...agent.plan_mode import (
    PLAN_MODE_POLICY,
    plan_mode_tool_schemas,
)
from ...agent.recovery_lease import close_child_recovery_sources
from ...agent.result_payload import ChildResultPayloadMixin
from ...agent.runner import run_agent_tool
from ...agent.tool_results import validated_tool_result as _validated_tool_result
from ...agent.turn_limit import ChildTurnControl
from ...core.abort import AbortSignal as ToolAbortSignal
from ...core.approval import ApprovalPolicy
from ...core.context import ContextAssembler
from ...core.context_parts.code_audit import branch_nested_approval_anchors
from ...core.delivery_tool_policy import DeliveryPolicyBinding
from ...core.hooks import HookManager
from ...core.session_links import ChildLineagePublisher
from ...core.session_tree_budget import (
    BudgetCapacityRefusal,
    BudgetRefusal,
    BudgetSnapshot,
    BudgetWindowSnapshot,
    SessionTreeBudget,
)
from ...core.store import ConversationStore
from ...core.store._approval_display import ApprovalAuditRequest
from ...core.tool_dispatch import (
    ToolBatchOutcome,
    dispatch_tool_calls,
    execute_owned_tool,
)
from ...mcp import MCPManagementService, MCPMount
from ...memory.auto import AutoMemoryReconciler
from ...prompts import load_identity
from ...protocol.types import (
    ASSISTANT_RESPONSE_COMPLETED,
    ASSISTANT_RESPONSE_STATE,
    CompletionBackend,
    ContentBlock,
    ContextWindowBackend,
    ErrorInfo,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
    user_message_for_turn,
)
from ...providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    CompletionRun,
    ProviderAccountSwitched,
    ResetPolicy,
    commit_assistant,
)
from ...providers.must_complete_close import DeadlineClock, MonotonicDeadlineClock
from ...runtime.tool_setup import select_tool_registry
from ...skills import SkillCatalog
from ...skills.agent_catalog import AgentCatalog
from ...telemetry import Telemetry
from ...telemetry.recorder import ObservationRecorder
from ...tools import ToolHandler, ToolRegistry, ToolStreamPublisher
from ...tools._shared.process import TaskExitInput
from ...tools.agent import AgentModelPolicy, agent_model_policy
from ...tools.registry import (
    ToolExecutionContext,
    ToolOrigin,
    _validate_unique_tool_call_ids,
)
from ...tools.watch import register as register_watch
from ..backend_state import effective_backend_budget
from ..offload import JoinedLifetime
from ..prompt import CHILD_PROFILE_BODY, RuntimePrompt
from ._completion import (
    ObservedCompletion,
    _error_info,
    account_generation,
    account_safe_message,
    can_retry_context,
    held_attempt_failure,
    provider_prompt_tokens,
    rate_limit_failure,
    subscription_limit_failure,
    task_is_cancelling,
)
from ._context_services import ContextServicesMixin
from ._store_writes import StoreWriteMixin
from .backend_owners import BackendOwnerMixin
from .empty_turn import (
    NO_PROGRESS_LOOP_CODE,
    OUTPUT_LIMIT_ERROR_MESSAGE,
    DispatchProgress,
    EmptyTurnRecoveryState,
    build_thinking_limit_recovery_message,
    build_tool_limit_recovery_message,
    complete_empty_turn,
    output_limit_error,
    read_turn_metadata,
    toolless_transition,
)
from .idle_compaction import IdleCompaction
from .live_config import LiveConfigMixin
from .mcp_session import MCPSession
from .nested_tools import LoopNestedToolExecutor, describe_code
from .plan_mode_runtime import PlanModeRuntimeMixin
from .pre_dispatch import (
    DeliveryPreparation,
    PreDispatchTimeout,
    PreDispatchWatchdog,
    prepare_delivery,
)
from .project_context_recovery import ProjectContextRecoveryMixin
from .project_inbox import ProjectInboxNotificationMixin
from .relay import RelayMixin
from .resource_notice import ResourceNotice
from .session_startup import SessionStartupMixin
from .tool_schema import canonical_tool_schemas
from .turn_persistence import TurnPersistenceMixin
from .watch_input import WatchDispatchRefused, commit_for_dispatch
from .watch_input import finalize as finalize_watch
from .watch_input import refuse as refuse_watch

TaskResult = TypeVar("TaskResult")


class AgentLoop(
    BackendOwnerMixin,
    ContextServicesMixin,
    TurnPersistenceMixin,
    ChildResultPayloadMixin,
    PlanModeRuntimeMixin,
    LiveConfigMixin,
    StoreWriteMixin,
    AgentNotificationMixin,
    ProjectInboxNotificationMixin,
    RelayMixin,
    ProjectContextRecoveryMixin,
    MCPSession,
    SessionStartupMixin,
):
    def __init__(
        self,
        backend: CompletionBackend,
        store: ConversationStore,
        *,
        tools: Mapping[str, ToolHandler] | ToolRegistry | None = None,
        skill_catalog: SkillCatalog,
        agent_catalog: AgentCatalog | None = None,
        registry: ToolRegistry | None = None,
        approval_policy: ApprovalPolicy | None = None,
        tool_schemas: Sequence[ToolSchema] | None = None,
        max_turns: int | None = 150,
        context_assembler: ContextAssembler | None = None,
        system_prompt: str | Message | None = None,
        runtime_prompt: RuntimePrompt | None = None,
        token_budget: int = 200_000,
        retained_tail: int = 8,
        on_completion_success: Callable[[], Awaitable[None] | None] | None = None,
        on_plan_mode_change: Callable[[bool], Awaitable[None] | None] | None = None,
        hooks: HookManager | None = None,
        skip_mcp_mount: bool = False,
        agent_depth: int = 0,
        max_agent_depth: int = DEFAULT_MAX_AGENT_DEPTH,
        agent_instance_id: str | None = None,
        root_project_id: str | None = None,
        parent_session_id: str | None = None,
        root_session_dir: Any = None,
        session_tree_budget: SessionTreeBudget | None = None,
        budget_home: Path | None = None,
        project_registry: Any = None,
        child_lineage_publisher: ChildLineagePublisher | None = None,
        background_owner: BackgroundAgentOwner | None = None,
        usage_sink: Callable[[Mapping[str, Any]], None] | None = None,
        live_config_home: Path | None = None,
        live_config_project_dir: Path | None = None,
        configured_model: str | None = None,
        child_turn_control: ChildTurnControl | None = None,
        telemetry: Telemetry | None = None,
        capture_recorder: ObservationRecorder | None = None,
        pre_dispatch_clock: DeadlineClock | None = None,
    ) -> None:
        if type(max_agent_depth) is not int or not (
            0 <= max_agent_depth <= HARD_MAX_AGENT_DEPTH
        ):
            raise ValueError(
                f"maximum agent depth must be between 0 and {HARD_MAX_AGENT_DEPTH}"
            )
        if type(agent_depth) is not int or not 0 <= agent_depth <= HARD_MAX_AGENT_DEPTH:
            raise ValueError(
                f"agent depth must be between 0 and {HARD_MAX_AGENT_DEPTH}"
            )
        self.backend = backend
        self.configured_model = configured_model
        self._pre_dispatch_clock = pre_dispatch_clock or MonotonicDeadlineClock()
        self._set_pre_dispatch_step: Callable[[str], None] = lambda _step: None
        self._report_pre_dispatch_stall: Callable[[str, str], None] = lambda _step, _error: None
        # span identity: the child runner sets the profile name and background flag
        self.agent_profile = "zeta"
        self.agent_background = False
        self._init_backend_owners(backend)
        self.store = store
        self.store.recover_client_deliveries()
        self.agent_depth = agent_depth
        self.max_agent_depth = max_agent_depth
        self.agent_instance_id = agent_instance_id
        self.child_turn_control = child_turn_control
        self.root_project_id = root_project_id
        self.parent_session_id = parent_session_id
        # Nested loops publish lineage through the root session directory.
        self.root_session_dir = (
            root_session_dir if root_session_dir is not None else store.session_dir)
        self.project_registry = project_registry
        self._configure_project_context_recovery(
            registry=None, project_id=None, health=None, prepare=None)
        self._child_lineage_publisher = child_lineage_publisher
        if (
            self._child_lineage_publisher is None
            and root_project_id is not None
            and project_registry is not None
        ):
            self._child_lineage_publisher = ChildLineagePublisher(
                project_registry, self.root_session_dir, self.store._storage_lease
            )
        self._configure_transcript_index()
        self._background_owner = background_owner or BackgroundAgentOwner(store)
        self._tracked_tasks: set[asyncio.Task[Any]] = set()
        self._transcript_refresh_tasks: set[asyncio.Task[Any]] = set()
        self._agent_child_stores: dict[str, ConversationStore] = {}
        self._agent_child_turns: dict[str, int] = {}
        self._agent_child_types: dict[str, str] = {}
        self._background_child_cancellers: dict[str, Callable[[], None]] = {}
        self._background_child_watchers: dict[str, asyncio.Task[Any]] = {}
        self._background_event_sink: Callable[[StreamEvent], None] | None = None
        self._mcp_notice_sink: Callable[[str], None] | None = None
        self._mcp_prompt_refresh: Callable[[MCPMount], None] | None = None
        self._activated = False
        self._children_recovered = False
        self._child_recovery_sources = ()
        self._role_opened = None
        self._role_activation = None
        self._role_close = None
        self._recovery_source: Any = None
        self._source_recovery_lock = asyncio.Lock()
        self._closed = False
        self._turn_active = False
        self.idle_compaction = IdleCompaction(self)
        self._inbox_delivery_in_flight: set[str] | None = None
        self._abort_admitted = False
        self._notification_hold = _NotificationHold()
        self.explicit_finish = False
        self.stall_notice_minutes = DEFAULT_STALL_NOTICE_MINUTES
        self._explicit_finish_report: dict[str, object] | None = None
        self._delivering_prompt_id: str | None = None
        # Preserve provider metadata if the partial assistant stream fails.
        self._turn_stop_reason: str | None = None
        self._turn_output_tokens: int | None = None
        self.memory_reconciler: AutoMemoryReconciler | None = None
        self.automatic_memory_off = "off"
        self._turn_provider_retry_records: list[dict[str, object]] = []
        self.tool_registry = select_tool_registry(
            store,
            tools=tools,
            registry=registry,
            skill_catalog=skill_catalog,
            agent_catalog=agent_catalog,
            tool_schemas=tool_schemas,
            project_id=root_project_id,
            project_registry=project_registry,
        )
        self._mcp_mount: MCPMount | None = None
        self._mcp_mount_attempted = skip_mcp_mount
        self._mcp_mount_task: asyncio.Task[None] | None = None
        self._mcp_rebind: asyncio.Future[None] | None = None
        self._mcp_home_hint: str | None = None
        self._mcp_bindings: dict[str, dict[str, str]] = {}
        self._mcp_binding_configs: dict[str, object] = {}
        self._mcp_project_dir_value: Path | None = Path(self.store.cwd)
        self._mcp_management = MCPManagementService(
            project_dir=self._mcp_project_dir_value
        )
        self._mcp_config_error: str | None = None
        self._mcp_schema_names: set[str] = set()
        self._provided_tool_schemas = tool_schemas is not None
        self.tool_registry._agent_owner = self._background_owner
        self.tool_registry.bind_session_store(store)
        # Route model-owned task exits into this loop's depth-aware wake so a
        # child exit lands in the child store without waking the shared root.
        self._pending_task_recovery = (
            self.tool_registry.background_tasks.set_notification_sink(
                self._produce_task_exit
            )
        )
        self.agent_catalog = self.tool_registry.agent_catalog
        if system_prompt is not None and runtime_prompt is not None:
            raise ValueError("pass only one system prompt")
        if runtime_prompt is not None:
            system_prompt = runtime_prompt.system_prompt
        if (
            approval_policy is not None
            and self.tool_registry.approval_policy is not None
            and self.tool_registry.approval_policy is not approval_policy
        ):
            raise ValueError("pass only one approval policy")
        if approval_policy is not None:
            self.tool_registry.set_approval_policy(approval_policy)
        if self.tool_registry.approval_policy is not None:
            self.tool_registry.bind_approval_store(store)
        self.tool_schemas = tuple(
            tool_schemas if tool_schemas is not None else self.tool_registry.schemas
        )
        self.max_turns = max_turns
        self._dispatch_progress = DispatchProgress()
        if system_prompt is None:
            system_prompt = load_identity(catalog=self.tool_registry.skill_catalog)
        self.context_assembler = context_assembler or ContextAssembler(
            store,
            token_budget=token_budget,
            retained_tail=retained_tail,
            system_prompt=system_prompt,
            backend=backend,
            on_completion_success=on_completion_success,
            usage_sink=usage_sink,
        )
        self._configure_context_services(telemetry, capture_recorder)
        self._viewed_delivery_binding: DeliveryPolicyBinding | None = None
        self.session_tree_budget_snapshot: BudgetSnapshot | BudgetWindowSnapshot | None = None
        self._budget_config_revision: int = -1
        self._budget_home = budget_home
        self._budget_startup = asyncio.Lock() if budget_home is not None else None
        self.context_assembler.request_admission.source_session_id = self.conversation_id
        self.context_assembler.request_admission.tree_budget = session_tree_budget
        self._initialize_step_delivery(store)
        if store.child_park_enabled:
            register_watch(self.tool_registry, action=self.watch_action)
        self._configure_live_config(
            skill_catalog=self.tool_registry.skill_catalog,
            agent_catalog=self.tool_registry.agent_catalog,
            home=live_config_home,
            project_dir=live_config_project_dir,
            runtime_prompt=runtime_prompt,
        )
        self.on_completion_success = on_completion_success
        self._on_plan_mode_change = on_plan_mode_change
        self.hooks = hooks
        if self.hooks is not None:
            self.hooks.bind_session(store.session_id)
            if self.tool_registry.pre_execute_hook is None:
                self.tool_registry.set_pre_execute_hook(self.hooks.pre_tool)
        self._resource_notice = ResourceNotice()
        self._plan_mode = False
        self._plan_mode_policy = PLAN_MODE_POLICY
        self._plan_mode_prior_prompt: str | Message | None = None
        if "agent" in self.tool_registry.registered_names:
            self.tool_registry.set_agent_runner(self._run_agent_tool)
    @property
    def conversation_id(self) -> str:
        """The trace conversation id: a child's instance id, else the session id."""
        return self.agent_instance_id or self.store.session_id

    @property
    def background_work_descriptions(self) -> tuple[str, ...]:
        process_work = tuple(
            record.command
            for record in self.tool_registry.background_tasks.records
            if record.running
        )
        return self._background_owner.active_descriptions + process_work
    def child_model_policy(self) -> AgentModelPolicy:
        return agent_model_policy(
            self.tool_registry.agent_catalog, configured_model=self.configured_model,
            inherited_model=getattr(self.backend, "model", None),
        )

    def _active_tool_schemas(self) -> list[ToolSchema]:
        schemas = (
            self.tool_registry.schemas
            if not self._provided_tool_schemas
            else self.tool_registry.allowed_schemas(self.tool_schemas)
        )
        if self._plan_mode:
            schemas = plan_mode_tool_schemas(
                self.backend, schemas, policy=self._plan_mode_policy
            )
        if not agent_tool_available(self.agent_depth, self.max_agent_depth):
            schemas = [schema for schema in schemas if schema.get("name") != "agent"]
        # The registered schema is context-free; the active backend can change mid-session.
        definition = self.tool_registry.definition_reference("agent")
        if definition is not None and definition.origin is ToolOrigin.PACKAGED_BUILTIN:
            for schema in schemas:
                if schema["name"] != "agent":
                    continue
                schema["description"] = self.child_model_policy().provider_description
                break
        # The code description names only what this loop lets a script call.
        return canonical_tool_schemas(describe_code(self.tool_registry, schemas, headless=getattr(self, "one_shot", False)))
    async def _append_resource_notice(self) -> None:
        if (notice := await self._resource_notice.due(self)) is not None:
            await self._append_turn_message(notice)
    def _account_safe_context(self, messages: list[Message]) -> list[Message]:
        account_context = getattr(self, "account_context", None)
        provider = account_context.active_provider if account_context is not None else None
        if provider is None:
            return messages
        sequence = account_context.switch_sequence
        return [account_safe_message(message, provider, sequence) for message in messages]
    def set_token_budget(self, token_budget: int) -> None:
        """Align compaction and provider-side context budgets."""
        if self.openai_metadata is not None:
            token_budget = min(token_budget, self.openai_metadata.window)
        else:
            token_budget = effective_backend_budget(self.backend, token_budget)
        self.context_assembler.update_token_budget(token_budget)
        if self.step_delivery is not None:
            self.step_delivery.capacity_changed()
        if isinstance(self.backend, ContextWindowBackend):
            self.backend.set_token_budget(token_budget)
    def admit_abort(self) -> None:
        self._abort_admitted = True
    def abort(
        self,
        *,
        foreground_only: bool = False,
        steering_drop_reason: Literal["abort", "disconnect"] | None = "abort",
    ) -> None:
        self.admit_abort()
        self.tool_registry.abort()
        if not foreground_only:
            self._background_owner.cancel_all()
            if steering_drop_reason is not None:
                self.store.drop_client_steering(steering_drop_reason)
    def steer(self, message: Message) -> None:
        """Queue a user message for injection at the next tool boundary.
        The running ``_run_turn`` drains this queue before the next provider
        call, so the message never lands between a tool_call and its
        tool_result. Callers must pass a durable USER-role message.
        """
        self.store.queue_client_steering(message)
        if self.step_delivery is not None:
            self.step_delivery.input_arrived()
    @property
    def has_pending_steering(self) -> bool:
        return self.store.has_pending_client_steering
    def clear_pending_steering(
        self,
        reason: Literal["clear", "turn_end"] = "clear",
    ) -> int:
        return self.store.drop_client_steering(reason)

    def set_background_event_sink(
        self, sink: Callable[[StreamEvent], None] | None
    ) -> None:
        """Set the sink for progress from children that outlive their turn."""
        self._background_event_sink = sink
        if self.agent_depth == 0:
            self._background_owner.event_sink = sink

    @property
    def background_children_running(self) -> bool:
        return self._background_owner.running or bool(self._background_child_cancellers)

    @property
    def has_running_work(self) -> bool:
        """A background child or task runs; closing the session would end it."""
        return (
            self.background_children_running
            or self.tool_registry.background_tasks.running_count > 0
        )

    def _publish_background_event(self, event: StreamEvent) -> None:
        if self._background_event_sink is not None:
            self._background_event_sink(event)

    def _create_task[TaskResult](
        self,
        coroutine: Coroutine[Any, Any, TaskResult],
    ) -> asyncio.Task[TaskResult]:
        task = asyncio.create_task(coroutine)
        self._tracked_tasks.add(task)
        task.add_done_callback(self._tracked_tasks.discard)
        return task

    async def _run_agent_tool(
        self,
        tool_call: ToolCall,
        arguments: dict[str, Any],
        abort_signal: ToolAbortSignal,
        publisher: ToolStreamPublisher | None,
        execution_context: ToolExecutionContext | None = None,
    ) -> dict[str, object]:
        return await run_agent_tool(
            self,
            tool_call,
            arguments,
            abort_signal,
            publisher,
            validate_result=_validated_tool_result,
            error_message=lambda exc: _error_info(exc).message,
            execution_context=execution_context,
        )

    def _nested_executor_for(self, call, abort, publish, environment, coordinator):
        return LoopNestedToolExecutor(
            self, call, abort or self.tool_registry.abort_signal, publish, environment,
            coordinator=coordinator,
        )

    def prepare_resume_pending_tool(self, tool_call: ToolCall) -> ToolBatchOutcome | None:
        """Reserve the abort generation before resuming an approved tool.

        The returned batch records the call's outcome; the caller settles it
        if the resume task is cancelled before it runs.
        """
        if self._existing_tool_result(tool_call.id) is not None:
            return None
        if ":code:" in tool_call.id and tool_call.id in self._nested_approval_ids():
            return None
        if not self.store.prepare_pending_approval_execution(tool_call.id):
            return None
        self.tool_registry.start_batch()
        return ToolBatchOutcome(self, (tool_call,), _validated_tool_result)

    async def _close_delivery_resources(
        self, *, background_task_cause: str
    ) -> tuple[str, ...]:
        killed: tuple[str, ...] = ()
        try:
            self.tool_registry.background_tasks.begin_shutdown(background_task_cause)
            killed = await self.tool_registry.close()
            late_tasks = tuple(self._tracked_tasks)
            if late_tasks:
                done, pending = await asyncio.wait(
                    late_tasks, timeout=SHUTDOWN_DELIVERY_TIMEOUT_SECONDS
                )
                if pending:
                    for task in pending:
                        task.cancel()
                    if (error := self._background_owner.first_storage_failure) is not None:
                        raise error
                    raise RuntimeError("shutdown delivery admission timed out")
                for task in done:
                    task.result()
        finally:
            if self.agent_depth == 0:
                await self._background_owner.wait_for_store_closes()
                if self.step_delivery is not None:
                    await self._background_owner.conversation_channel.unregister_delivery_flow(
                        None
                    )
                    self.step_delivery = None
                await self.store._to_thread_store(
                    self._background_owner.store_leases.close
                )
        return killed
    async def close(
        self,
        *,
        cancel_background: bool = True,
        background_task_cause: str = "session shutdown",
    ) -> tuple[str, ...]:
        """Close owned resources and return task ids killed during close."""
        self._closed = True
        killed: tuple[str, ...] = ()
        lifetime = JoinedLifetime()
        if self._runtime_watches is not None:
            await lifetime.step("runtime watches close", self._runtime_watches.close())
        await lifetime.step("idle compaction close", self.idle_compaction.close())
        if self._role_opened is not None:
            # Role teardown must still quiesce root producers if an earlier component failed.
            await lifetime.step("role project recovery close", self._close_project_context_recovery())
            if self.memory_reconciler is not None:
                await lifetime.step("role memory close", self.memory_reconciler.close())
            self._background_owner.set_wake_callback(None)
            self._notification_hold.close()
            await lifetime.step("role relay close", self._close_relay())
            await lifetime.step("role transcript refresh close", self._drain_transcript_refreshes())
            self.tool_registry.background_tasks.begin_shutdown(background_task_cause)
            await lifetime.step(
                "role root child close", self._background_owner.close_children(join_registrations=True),
            )
        elif lifetime.error is None:
            try:
                await self._close_project_context_recovery()
                if self.memory_reconciler is not None:
                    await self.memory_reconciler.close()
                if self.agent_depth == 0:
                    self._background_owner.set_wake_callback(None)
                self._notification_hold.close()
                await self._close_relay()
                await self._drain_transcript_refreshes()
                if cancel_background and self.agent_depth == 0:
                    self.tool_registry.background_tasks.begin_shutdown(
                        background_task_cause
                    )
                    await self._background_owner.close_children()
                elif cancel_background:
                    for cancel in tuple(self._background_child_cancellers.values()):
                        cancel()
                    watchers = tuple(self._background_child_watchers.values())
                    await asyncio.gather(*watchers, return_exceptions=True)
            except BaseException as exc:  # noqa: BLE001 - preserve first failure across cleanup
                lifetime.record("session shutdown", exc)
        # A failed child close must not strand sources, hooks, or MCP servers in a long-lived serve process.
        if self._child_recovery_sources:
            await close_child_recovery_sources(self, lifetime)
        await lifetime.step("runtime tasks close", self._close_runtime_tasks(cancel_background))
        await lifetime.step("backend owner close", self.close_backend_owners(stage="runtime_close"))
        result = await lifetime.step(
            "delivery resource close",
            self._close_delivery_resources(background_task_cause=background_task_cause),
        )
        if result is not None:
            killed = result
        lifetime.finish()
        return killed

    async def _close_runtime_tasks(self, cancel_background: bool) -> None:
        tracked_tasks = tuple(
            task
            for task in self._tracked_tasks
            if cancel_background
            or task not in self._background_child_watchers.values()
        )
        for task in tracked_tasks:
            task.cancel()
        await asyncio.gather(*tracked_tasks, return_exceptions=True)
        if self.hooks is not None:
            self.hooks.stop()
            await self.hooks.close()
        if self._mcp_mount_task is not None and not self._mcp_mount_task.done():
            self._mcp_mount_task.cancel()
            await asyncio.gather(self._mcp_mount_task, return_exceptions=True)
        await self.close_mcp_management()
        if self._mcp_mount is not None:
            await self._mcp_mount.close()
            self._mcp_mount = None

    def session_start(self) -> None:
        if self.hooks is not None:
            self.hooks.session_start()
    async def _produce_task_exit(self, item: TaskExitInput) -> ProducerResult:
        step_delivery = await self._ensure_step_delivery()
        return await step_delivery.produce(
            NotificationInput(
                "task_exit",
                item.notification_data(),
                dedupe_key=item.task_id,
                tui_presented=item.tui_presented,
            )
        )

    def _nested_approval_ids(self) -> dict[str, str]:
        return branch_nested_approval_anchors(self.store)

    async def _recover_nested_approvals(self) -> None:
        for call_id in self._nested_approval_ids():
            if self._existing_tool_result(call_id) is not None:
                continue
            state = self.store.approval_state_now(call_id)
            if state is None:
                continue
            if state[1] is None:
                await self.store.resolve_approval_async(call_id, "abort", reason="turn_canceled")
            self._finalize_tool_results([state[0]], [ToolResult(
                call_id, "code invocation interrupted; inner call cannot resume", True, is_canceled=True,
            )])

    async def resume_pending_tool(
        self,
        batch: ToolBatchOutcome,
        *,
        event_sink: Callable[[StreamEvent], None] | None = None,
        host_environment: Mapping[str, str] | None = None,
    ) -> ToolResult | None:
        """Finish a durable approval request before starting another turn."""
        tool_call = batch.calls[0]

        def emit_end(result: ToolResult | None) -> None:
            if event_sink is not None and result is not None:
                event_sink(
                    StreamEvent(
                        StreamEventType.TOOL_EXECUTION_END,
                        tool_call=tool_call,
                        tool_result=result,
                    )
                )

        try:
            await self._ensure_mcp_servers()
            state = await self.store.approval_state(tool_call.id)
            if state is None or state[1] is None:
                return None
            # Only now, with MCP mounted, is the identity real after a restart.
            self.store.bind_pending_approval_definition(
                tool_call.id, self.tool_registry.approval_definition_identity(tool_call.name)
            )
            existing = self._existing_tool_result(tool_call.id)
            if existing is not None:
                return existing
            if self.store.approval_requires_live_delivery(tool_call.id):
                return batch.record(0, ToolResult(
                    tool_call.id, "tool execution denied: original delivery approval is no longer live", is_error=True,
                ))
            if not self.plan_mode_allows(tool_call):
                return batch.record(0, ToolResult(
                    tool_call.id,
                    f"tool execution denied in plan mode: {tool_call.name} is not allowed",
                    is_error=True,
                ))
            abort_signal = self.tool_registry.abort_signal
            def lifecycle(kind: str, data: dict[str, object] | None = None) -> None:
                if event_sink is None:
                    return
                event_type = {
                    "approval_start": StreamEventType.TOOL_APPROVAL_START,
                    "approval_end": StreamEventType.TOOL_APPROVAL_END,
                    "execution_start": StreamEventType.TOOL_EXECUTION_START,
                }.get(kind)
                if event_type is not None:
                    event_sink(
                        StreamEvent(
                            event_type,
                            tool_call=tool_call,
                            data={} if data is None else data,
                        )
                    )
            result = await batch.start(0, execute_owned_tool(
                self, tool_call, _validated_tool_result,
                abort_signal=abort_signal,
                _scope_signal=abort_signal,
                _host_environment=host_environment,
                _stream_sink=event_sink,
                _lifecycle_sink=lifecycle,
                _lifecycle_payload_sink=lifecycle,
                _retain_approval_origin=True,
                _pending_execution_claimed=True,
            ))
        except asyncio.CancelledError:
            try:
                await batch.stop()
            finally:
                emit_end(batch.results[0])
            raise
        except Exception as exc:  # noqa: BLE001 - report execution failures
            result = ToolResult(tool_call.id, str(exc), is_error=True)
        result = batch.record(0, result)
        emit_end(result)
        return result
    def finalize_canceled(self, tool_call: ToolCall) -> ToolResult | None:
        """Persist one canceled result for a durable approval request.

        Only a request that is still an unresolved durable approval on the
        active branch is finalized: a non-durable (ephemeral) request has no
        store row and must not get a canceled tool result written for it.
        """
        if self.store.approval_state_now(tool_call.id) is None:
            return None
        existing = self._existing_tool_result(tool_call.id)
        if existing is not None:
            return existing
        return self._finalize_tool_results([tool_call], [None])[0]
    def _existing_tool_result(self, tool_call_id: str) -> ToolResult | None:
        return self.store.tool_result(tool_call_id)
    @staticmethod
    def _can_recover_provider(owner, budget: CompletionRetryBudget | None) -> bool:
        return (
            owner is not None and owner.provider_recovery_enabled and budget is not None
            and budget.exhausted and budget.first_failure_retryable and not budget.committed
        )

    @staticmethod
    async def _suspend_for_provider(owner, budget: CompletionRetryBudget, *, reset: bool) -> AsyncIterator[StreamEvent]:
        if reset:
            yield StreamEvent(StreamEventType.ASSISTANT_RESET)
        await owner.provider_suspend(budget.first_failure_code, budget.failure_elapsed)

    async def _run_turn_impl(
        self,
        user_text: str,
        *,
        origin: MessageOrigin,
        inbox_delivery: set[str],
        delivery_scope: ExitStack,
        watch_scope: ExitStack,
        user_message: Message | None = None,
        persist_user_message: bool = True,
        abort_signal: ToolAbortSignal | None = None,
        system_message: Message | None = None,
        notification_turn: bool = False,
        host_environment: Mapping[str, str] | None = None,
        host_instruction: str = "",
        allow_assistant_reset: bool = True,
        task_deadline: float | None = None,
        before_dispatch: Callable[[PreparedRequest, StepDeliveryFlow], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        await self.prepare_session_tree_budget()
        self._reset_turn_annotations()
        step_delivery = await self._ensure_step_delivery()
        foreground = self.tool_registry.delivery_policy
        self._viewed_delivery_binding = foreground
        cause = step_delivery.wake_turn_cause() if notification_turn else None
        self._advance_project_context_recovery()
        profiled_child = CHILD_PROFILE_BODY in self._skill_prompt_base().prompt_components
        if self.agent_instance_id is None:
            await self._announce_pending_live_config()
        if system_message is not None and system_message.role is not MessageRole.SYSTEM:
            raise ValueError("system_message must have the system role")
        await self._await_project_inbox_turn_start()
        policy = self.tool_registry.approval_policy
        if isinstance(policy, ApprovalPolicy):
            for call in await policy.abort_open_requests():
                yield StreamEvent(
                    StreamEventType.TOOL_APPROVAL_END,
                    tool_call=call,
                    data={"decision": "abort", "reason": "turn_canceled"},
                )
        if self.hooks is not None and system_message is None and not notification_turn:
            self.hooks.user_prompt_submit(user_text)
        if system_message is not None and not notification_turn:
            await self._append_turn_message(system_message)
        elif system_message is None and not notification_turn and persist_user_message:
            user_message = user_message_for_turn(
                user_text,
                origin=origin,
                message=user_message,
                reuse_persisted=False,
            )
        elif user_message is not None and not self.store.active_branch_contains_message(
            user_message
        ):
            raise ValueError("cannot reuse a user message that is not persisted")
        if system_message is None and persist_user_message:
            await self._append_turn_message(user_message)
        await self._flush_live_config_notices()
        inbox_status_message = self._project_inbox_status_message()
        if inbox_status_message is not None:
            scanner = self._inbox_scanner
            statuses = tuple(
                (item["message_id"], item["status"])
                for item in inbox_status_message.metadata["sent_statuses"]
            )
            await self._append_turn_message(
                inbox_status_message,
                on_persisted=(
                    lambda: (
                        (
                            scanner.mark_reported(iter(statuses)),
                            self._ack_project_inbox_statuses(statuses),
                        )
                        if scanner is not None
                        else None
                    )
                ),
            )
        yield StreamEvent(StreamEventType.AGENT_START)
        turn_number = 0
        wake_start = None
        redispatch: Literal["context", "account", "provider"] | None = None
        overflow_context_tokens: int | None = None
        recovery_state = EmptyTurnRecoveryState()
        nudge_turn_pending = False
        recovering_output_limit = False
        consuming_notifications = False
        iteration_consuming_notifications = False
        provider_retry_budget: CompletionRetryBudget | None = None
        provider_budget_prompt_id: str | None = None
        # a root wake before its first output ends on a holdable limit; the notification gate releases it
        root_wake = notification_turn and self.agent_instance_id is None
        wake_acknowledged = False
        owner = getattr(self, "_child_run_owner", None)
        delivery_published = False
        delivery_announced = False
        prepared_delivery = None
        while (
            self.max_turns is None
            or turn_number < self.max_turns
            or step_delivery.has_pending_edge
            or redispatch is not None
            or nudge_turn_pending
            or recovering_output_limit
        ):
            watch_scope.close()
            new_request = redispatch is None
            retrying_context = redispatch == "context"
            if redispatch != "provider":
                prepared_delivery = None
            if new_request:
                if self._abort_admitted:
                    return
                if self.child_turn_control is not None:
                    warning = self.child_turn_control.begin_completion()
                    if not self.child_turn_control.reserved:
                        break
                    if warning is not None:
                        await self._append_turn_message(warning)
                provider_retry_budget = None
                delivery_published = False
                delivery_announced = False
                self._reset_turn_annotations()
                iteration_consuming_notifications = consuming_notifications
                consuming_notifications = False
                turn_number += 1
                nudge_turn_pending = False
                await self._append_resource_notice()
                self.tool_registry.start_batch()
            watchdog = PreDispatchWatchdog(self._pre_dispatch_clock, self._report_pre_dispatch_stall)
            self._set_pre_dispatch_step("preparing context")
            if new_request:
                if turn_number == 1 and cause:
                    wake_start = await self.store.append_wake_start_async(cause)
                yield StreamEvent(
                    StreamEventType.TURN_START,
                    data={
                        "turn": turn_number,
                        "cause": cause or None,
                        **({"turn_id": wake_start.id} if wake_start is not None else {}),
                    },
                    row_seq=wake_start.seq if turn_number == 1 and wake_start is not None else None,
                )
            turn_abort_signal = abort_signal or self.tool_registry.abort_signal
            partial_blocks: list[ContentBlock] = []
            assistant_message: Message | None = None
            completion: CompletionRun | None = None
            completion_succeeded = False
            provider_error: ErrorInfo | None = None
            provider_error_source: BaseException | ErrorInfo | None = None
            provider_error_data: dict[str, Any] = {}
            attempt_credentials = None
            rate_limit_account = None
            provider_retry_usage: dict[str, Any] | None = None
            incomplete_tool_name: str | None = None
            provider_started = False
            observed = ObservedCompletion()
            # the one owner of this call's inference span: leaving the block ends it once
            with self._observe_inference() as inference:
                try:
                    if redispatch != "provider":
                        account_context = getattr(self, "account_context", None)
                        if (
                            account_context is not None
                            and account_context.account_state_unknown
                        ):
                            self._set_pre_dispatch_step("recovering account state")
                            yield StreamEvent(StreamEventType.ACCOUNT_STATE_UNKNOWN)
                            await watchdog.wait(
                                "account recovery", "recovering account state",
                                partial(account_context.ensure_account_state, self),
                            )
                            self._set_pre_dispatch_step("preparing context")
                        async with aclosing(prepare_delivery(
                            self, step_delivery, watchdog, delivery_scope, foreground,
                            DeliveryPreparation(
                                "after_tools" if new_request else "retry", turn_number,
                                host_instruction,
                                turn_number == 1 and not notification_turn and system_message is None
                                and origin in {MessageOrigin.USER, MessageOrigin.SKILL_EXPANSION, MessageOrigin.SLASH_EXPANSION},
                                retrying_context, overflow_context_tokens,
                            ), watch_scope,
                        )) as preparation:
                            async for result in preparation:
                                if isinstance(result, StreamEvent):
                                    yield result
                                else:
                                    prepared_delivery = result
                        self._delivering_prompt_id = prepared_delivery.prompt_id
                        disposition = delivery_disposition(
                            step_delivery,
                            prepared_delivery,
                            notification_turn=notification_turn,
                            notice_sink=self._mcp_notice_sink,
                        )
                        if disposition == "dispatch":
                            disposition = self._dispatch_progress.admit(
                                self.store, prepared_delivery, step_delivery, not new_request,
                                waits_for_input=self.agent_instance_id is None or self.explicit_finish,
                            )
                        if disposition == "deferred":
                            yield StreamEvent(StreamEventType.AGENT_END)
                            return
                        if isinstance(disposition, ErrorInfo):
                            self._persist_partial_with_cancelled_tools(
                                [], None, failure=disposition
                            )
                            if disposition.code == NO_PROGRESS_LOOP_CODE and self.agent_instance_id is not None:
                                await self._background_owner.conversation_channel.publish_not_delivered(self, disposition.message)
                            yield StreamEvent(StreamEventType.ERROR, error=disposition)
                            yield StreamEvent(StreamEventType.AGENT_END)
                            return
                    assert prepared_delivery is not None
                    if (
                        provider_retry_budget is None
                        or prepared_delivery.prompt_id != provider_budget_prompt_id
                    ):
                        provider_retry_budget = CompletionRetryBudget(hold_subscription_limit=not root_wake)
                        provider_budget_prompt_id = prepared_delivery.prompt_id
                        self._turn_provider_retry_records = provider_retry_budget.records
                    await watchdog.close()
                    if self._abort_admitted:
                        return
                    if before_dispatch is not None:
                        if not await before_dispatch(prepared_delivery, step_delivery):
                            step_delivery.release_active(stopped=True)
                            yield StreamEvent(StreamEventType.AGENT_END)
                            return
                        if self._abort_admitted:
                            return
                    if prepared_delivery.watch is not None:
                        final_watch = await finalize_watch(self, step_delivery, prepared_delivery)
                        if isinstance(final_watch, ErrorInfo):
                            raise WatchDispatchRefused(final_watch)
                        prepared_delivery = final_watch
                    admitted_request = prepared_delivery.admitted_request
                    assert admitted_request is not None
                    # one span per logical call: provider retries inside the run are events on it
                    inference.start(self.telemetry.inference_span(
                        getattr(self.backend, "model", ""),
                        provider=getattr(self.backend, "provider", ""),
                        stream=True,
                        conversation_id=self.conversation_id,
                    ))
                    if prepared_delivery.watch is None and self.tool_registry.delivery_policy is not None:
                        # Admission already reserved the earlier, no-narrower
                        # schema. A steer may have committed during that await.
                        from .nested_tools import describe_code

                        admitted_request = replace(admitted_request, tool_schemas=tuple(describe_code(
                            self.tool_registry,
                            self.tool_registry.allowed_schemas(admitted_request.tool_schemas),
                            headless=getattr(self, "one_shot", False),
                        )))
                    attempt_credentials = getattr(self.backend, "token_store", None)
                    limit_account = getattr(getattr(self, "account_context", None), "rate_limit_account", None)
                    rate_limit_account = None if limit_account is None else limit_account(attempt_credentials)
                    provider_retry_budget.hold_rate_limit = not (
                        root_wake and not wake_acknowledged and rate_limit_account is not None
                    )
                    completion = await self.context_assembler.dispatch_admitted_request(
                        self.backend,
                        admitted_request,
                        purpose=("notification" if notification_turn else
                                 "background" if self.agent_background else "foreground"),
                        commit_input=(None if prepared_delivery.watch is None else
                                      partial(commit_for_dispatch, self, step_delivery, prepared_delivery)),
                        control=CompletionControl(
                            abort=turn_abort_signal,
                            reset=(
                                ResetPolicy.ALLOW_ASSISTANT_RESET
                                if allow_assistant_reset
                                else ResetPolicy.NO_RESET
                            ),
                            budget=provider_retry_budget,
                            task_deadline=task_deadline,
                            account_generation=account_generation(self),
                            account_limit=getattr(getattr(self, "account_context", None), "subscription_limit_event", None),
                        ),
                    )
                    self._set_pre_dispatch_step("thinking")
                    has_active_delivery = prepared_delivery.has_active_delivery and not delivery_published
                    provider_stream = observed.events(
                        completion,
                        step_delivery.publish_active_steering,
                    )
                    async for event in provider_stream:
                        if event.type in {
                            StreamEventType.MESSAGE_START,
                            StreamEventType.MESSAGE_UPDATE,
                            StreamEventType.MESSAGE_END,
                        }:
                            provider_started = True
                            # Acknowledging delivery retires membership, not its authority.
                            # Later requests still consume the reply and its tool results.
                            foreground = self.tool_registry.delivery_policy
                            # the provider accepted the staged inputs: show their cards before its answer
                            if has_active_delivery and not delivery_announced:
                                delivery_announced = True
                                for publication in self._delivery_publication_events(
                                    step_delivery.active_publications
                                ):
                                    yield publication
                        if owner is not None and event.type in {StreamEventType.MESSAGE_UPDATE, StreamEventType.MESSAGE_END}:
                            await owner.provider_replay_progress()
                        self.context_assembler.observe_event(event)
                        inference.observe(event)
                        if event.type is StreamEventType.ERROR:
                            provider_error = (
                                replace(event.error, provider_error=True)
                                if isinstance(event.error, ErrorInfo)
                                else ErrorInfo(
                                    "backend_error",
                                    "provider emitted an invalid error event",
                                )
                            )
                            provider_error_source = event.error or provider_error
                            provider_error_data = dict(event.data)
                            break
                        if (
                            event.type is StreamEventType.ASSISTANT_RESET
                            and not completion_succeeded
                        ):
                            partial_blocks = []
                            assistant_message = None
                        if event.type is StreamEventType.MESSAGE_UPDATE:
                            if event.content is not None:
                                partial_blocks.append(event.content)
                            if event.delta is not None:
                                partial_blocks.append(TextContent(event.delta))
                        if (
                            event.message is not None
                            and event.type is StreamEventType.MESSAGE_END
                        ):
                            assistant_message = event.message
                        if event.type is StreamEventType.MESSAGE_END:
                            usage = event.data.get("usage")
                            if isinstance(usage, Mapping):
                                provider_retry_usage = dict(usage)
                            reason, tokens = read_turn_metadata(event.data)
                            if reason is not None:
                                self._turn_stop_reason = reason
                            tool_name = event.data.get("incomplete_tool_name")
                            if type(tool_name) is str and tool_name:
                                incomplete_tool_name = tool_name
                            if tokens is not None:
                                self._turn_output_tokens = tokens
                        if event.type is StreamEventType.MESSAGE_END and (
                            not event.data.get("truncated")
                            or self._turn_stop_reason == "max_tokens"
                        ):
                            completion_succeeded = True
                        yield event
                    if provider_error is None and not completion_succeeded:
                        provider_error = ErrorInfo(
                            "stream_error",
                            "provider stream ended before completion",
                            retryable=True,
                        )
                except (asyncio.CancelledError, GeneratorExit):
                    if completion is not None:
                        await completion.aclose()
                    self._persist_partial_for_control(partial_blocks, assistant_message, held_attempt_failure(
                        provider_retry_budget, rate_limit_account))
                    raise
                except WatchDispatchRefused as exc:
                    step_delivery.release_active(stopped=True)
                    yield StreamEvent(StreamEventType.ERROR, error=exc.error)
                    yield StreamEvent(StreamEventType.AGENT_END)
                    return
                except ProviderAccountSwitched as exc:  # redispatch through the new account's backend
                    inference.error = exc
                    # before the close: a stop while it closes must not lose the old account's record
                    if (held := held_attempt_failure(
                        provider_retry_budget, rate_limit_account, ended="account switched during the hold"
                    )) is not None:
                        self._persist_partial_for_control([], None, held)
                    await completion.aclose()  # type: ignore[union-attr]
                    if prepared_delivery is not None and prepared_delivery.watch is not None:
                        error = await refuse_watch(step_delivery, prepared_delivery)
                        step_delivery.release_active(stopped=True)
                        yield StreamEvent(StreamEventType.ERROR, error=error)
                        yield StreamEvent(StreamEventType.AGENT_END)
                        return
                    if redispatch == "provider":  # a provider-recovery pass reuses context the switch makes unsafe
                        redispatch = "account"
                    if profiled_child:
                        redispatch = redispatch or "account"
                    else:
                        self._dispatch_progress.reset()
                    continue
                except Exception as exc:
                    if completion is not None:
                        await completion.aclose()
                    if task_is_cancelling():
                        self._persist_partial_for_control(partial_blocks, assistant_message, held_attempt_failure(
                            provider_retry_budget, rate_limit_account))
                        raise asyncio.CancelledError() from exc
                    provider_error = observed.error_info(exc)
                    provider_error_source = exc
                    completion = None
                finally:
                    await watchdog.close()
                cleanup_error: BaseException | None = None
                if completion is not None:
                    try:
                        await completion.aclose()
                    except BaseException as exc:  # noqa: BLE001 - preserve close errors
                        cleanup_error = exc
                if task_is_cancelling():
                    self._persist_partial_for_control(partial_blocks, assistant_message, held_attempt_failure(
                        provider_retry_budget, rate_limit_account))
                    raise asyncio.CancelledError()
                if cleanup_error is not None and provider_error is None:
                    provider_error = _error_info(cleanup_error, provider_error=True)
                    provider_error_source = cleanup_error
                inference.error = None if provider_error is None else provider_error_source or provider_error
                if provider_error is not None and prepared_delivery is not None and prepared_delivery.watch is not None:
                    error = await refuse_watch(step_delivery, prepared_delivery)
                    step_delivery.release_active(stopped=True)
                    yield StreamEvent(StreamEventType.ERROR, error=error)
                    yield StreamEvent(StreamEventType.AGENT_END)
                    return
            if provider_error is not None and can_retry_context(
                provider_error, retrying_context, partial_blocks, assistant_message
            ):
                context = self.context_assembler.last_context
                overflow_context_tokens = (
                    None if context is None else context.token_count
                )
                self.context_assembler.record_context_overflow(
                    provider_prompt_tokens(provider_error_source)
                )
                redispatch = "context"
                yield StreamEvent(
                    StreamEventType.RETRY,
                    data={"text": "context limit reached; compacting and retrying"},
                )
                continue
            if provider_error is not None:
                source = provider_error_source or provider_error
                if isinstance(source, (BudgetRefusal, BudgetCapacityRefusal)):
                    self._dispatch_progress.reset()
                    self._persist_partial_with_cancelled_tools(
                        partial_blocks, assistant_message, failure=provider_error,
                    )
                    field = ("session_tree_budget_window" if isinstance(source.snapshot, BudgetWindowSnapshot)
                             else "session_tree_budget")
                    yield StreamEvent(StreamEventType.ERROR, error=provider_error,
                                      data={field: source.snapshot.to_wire()})
                    if self.agent_instance_id is None:
                        await step_delivery.admit_terminal("foreground_end")
                    yield StreamEvent(StreamEventType.AGENT_END)
                    return
                if provider_error.code != "harness_error" and not isinstance(source, PreDispatchTimeout):
                    provider_error, limit_event = await subscription_limit_failure(
                        getattr(self, "account_context", None), provider_error, source
                    )
                    if limit_event is not None:
                        yield limit_event
                retry_usage = getattr(source, "retry_usage", None)
                if provider_retry_usage is None and isinstance(retry_usage, Mapping):
                    provider_retry_usage = dict(retry_usage)
                if provider_started and has_active_delivery:
                    await self._acknowledge_step_delivery(step_delivery, inbox_delivery)
                    wake_acknowledged = True
                if provider_error.code != "harness_error" and self._can_recover_provider(owner, provider_retry_budget):
                    delivery_published |= provider_started and has_active_delivery
                    async for recovery_event in self._suspend_for_provider(
                        owner, provider_retry_budget, reset=bool(partial_blocks or assistant_message is not None),
                    ):
                        yield recovery_event
                    partial_blocks = []
                    assistant_message = None
                    provider_retry_budget = None
                    redispatch = "provider"
                    continue
                if (
                    provider_error.code != "harness_error"
                    and provider_retry_budget is not None
                    and provider_retry_budget.exhausted
                ):
                    original = provider_retry_budget.original_error
                    if isinstance(original, ErrorInfo):
                        provider_error = original
                    elif isinstance(original, BaseException):
                        provider_error = _error_info(
                            original,
                            provider_error=getattr(original, "provider_error", True),
                        )
                if provider_retry_budget is not None and provider_retry_budget.refused_retry_after is not None:
                    provider_error = rate_limit_failure(
                        self.account_context, rate_limit_account, source, provider_retry_budget.refused_retry_after
                    )
                self._dispatch_progress.reset()
                self._persist_partial_with_cancelled_tools(
                    partial_blocks, assistant_message, failure=provider_error
                )
                auth_account = None
                if provider_error.provider_auth_failure and isinstance(attempt_credentials, AccountCredentials):
                    try:
                        auth_account = await asyncio.to_thread(
                            attempt_credentials.store.public_identity, attempt_credentials.account
                        )
                    except Exception:  # noqa: BLE001, S110 - the label is optional; the original auth error still applies
                        pass
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=provider_error,
                    data=provider_error_data,
                    auth_account=auth_account,
                )
                if self.agent_instance_id is None:
                    await step_delivery.admit_terminal("foreground_end")
                yield StreamEvent(StreamEventType.AGENT_END)
                return
            redispatch = None
            if provider_started and has_active_delivery:
                await self._acknowledge_step_delivery(step_delivery, inbox_delivery)
                wake_acknowledged = True
            if completion_succeeded and isinstance(attempt_credentials, (AccountCredentials, StaticCredentials)):
                self._account_succeeded(attempt_credentials.account)
            if completion_succeeded and self.on_completion_success is not None:
                completion_result = self.on_completion_success()
                if inspect.isawaitable(completion_result):
                    # test-contract: seam caller owns the completion callback
                    await completion_result
            if assistant_message is None and partial_blocks:
                assistant_message = Message(MessageRole.ASSISTANT, partial_blocks)
            if assistant_message is None:
                assistant_message = Message(MessageRole.ASSISTANT)
            if incomplete_tool_name is not None:
                assistant_message = Message(
                    assistant_message.role,
                    [
                        block
                        for block in assistant_message.content
                        if not isinstance(block, ToolUseContent)
                    ],
                    tool_result=assistant_message.tool_result,
                    metadata=assistant_message.metadata,
                )
            assistant_message = self._annotate_current_turn(assistant_message)
            metadata = {
                **assistant_message.metadata,
                **self.context_assembler.completion_metadata(),
            }
            metadata[ASSISTANT_RESPONSE_STATE] = ASSISTANT_RESPONSE_COMPLETED
            assistant_message = Message(
                assistant_message.role,
                assistant_message.content,
                tool_result=assistant_message.tool_result,
                metadata=metadata,
            )
            calls = [
                block.tool_call
                for block in assistant_message.content
                if isinstance(block, ToolUseContent)
            ]
            _validate_unique_tool_call_ids(calls)
            assistant_message, calls, preparation_errors = await self.tool_registry.prepare_tool_calls(assistant_message)
            approval_requests: list[ApprovalAuditRequest] = []
            try:
                for tool_call in calls:
                    if tool_call.id in preparation_errors or not self.plan_mode_allows(tool_call):
                        continue
                    request = await self.tool_registry.prepare_approval(tool_call)
                    if request is not None:
                        approval_requests.append(request.audit_record())
                assistant_entry = await self._append_turn_message_with_approvals(
                    durable_message(assistant_message),
                    approval_requests,
                )
            except BaseException:
                for tool_call in calls:
                    self.tool_registry.discard_prepared_approval(tool_call.id)
                raise
            commit_assistant(completion, assistant_entry, self.agent_instance_id)
            if not calls and task_is_cancelling():
                # The append deferred this cancel until the row was durable.
                raise asyncio.CancelledError
            provider_retry_budget = None
            provider_budget_prompt_id = None
            self._turn_provider_retry_records = []
            error = output_limit_error(
                assistant_message, stop_reason=self._turn_stop_reason
            )
            if incomplete_tool_name is not None or (error is not None and not calls):
                # An output-limit stop with no usable reply gets one recovery
                # nudge; a second stop in a row ends the run with the error.
                if recovering_output_limit:
                    error = error or ErrorInfo("max_tokens", OUTPUT_LIMIT_ERROR_MESSAGE)
                    yield StreamEvent(StreamEventType.ERROR, error=error)
                    if self.agent_instance_id is None:
                        await step_delivery.admit_terminal("foreground_end")
                    yield StreamEvent(StreamEventType.AGENT_END)
                    return
                if incomplete_tool_name is not None:
                    recovery_message = build_tool_limit_recovery_message(
                        incomplete_tool_name
                    )
                    recovery_text = (
                        "output token limit reached while writing a "
                        f"<{incomplete_tool_name[:128]}> call; asking the model "
                        "to split the work into smaller calls"
                    )
                else:
                    recovery_message = build_thinking_limit_recovery_message()
                    recovery_text = (
                        "output token limit reached while thinking; asking the "
                        "model to think less and reply"
                    )
                await step_delivery.admit_terminal("nudge")
                await self._append_turn_message(recovery_message)
                yield StreamEvent(
                    StreamEventType.RETRY,
                    data={
                        "kind": "output_limit_recovery",
                        "reason": "max_tokens",
                        "text": recovery_text,
                    },
                )
                exhausted = (
                    self.child_turn_control.finish_completion()
                    if self.child_turn_control is not None
                    else False
                )
                yield StreamEvent(
                    StreamEventType.TURN_END,
                    message=assistant_message,
                    data={"turn": turn_number, "tool_calls": 0},
                )
                if exhausted:
                    yield StreamEvent(StreamEventType.AGENT_END)
                    return
                recovering_output_limit = True
                continue
            recovering_output_limit = False
            if not calls:
                transition = await toolless_transition(
                    self,
                    step_delivery,
                    assistant_message,
                    iteration_consuming_notifications=(
                        iteration_consuming_notifications
                    ),
                    notification_turn=notification_turn,
                    recovery_state=recovery_state,
                )
                recovery_state = transition.recovery_state
                nudge_turn_pending = transition.nudge_turn_pending
                events, done = await complete_empty_turn(
                    transition,
                    assistant_message,
                    turn_number,
                    foreground=self.agent_instance_id is None,
                    admit_terminal=step_delivery.admit_terminal,
                    schedule_index=self._schedule_transcript_index,
                )
                hard_limit_reached = False
                for event in events:
                    if (
                        event.type is StreamEventType.TURN_END
                        and self.child_turn_control is not None
                    ):
                        hard_limit_reached = (
                            self.child_turn_control.finish_completion()
                        )
                    yield event
                if hard_limit_reached:
                    yield StreamEvent(StreamEventType.AGENT_END)
                    return
                consuming_notifications = transition.consuming_notifications
                if done:
                    return
                continue
            batch = ToolBatchOutcome(self, calls, _validated_tool_result)
            dispatch = dispatch_tool_calls(
                batch,
                abort_signal=turn_abort_signal,
                host_environment=host_environment,
            )
            try:
                if task_is_cancelling():
                    # Deferred by the append: abort the durable approvals below.
                    raise asyncio.CancelledError
                async for event in dispatch:
                    recovery_state.record_event(event)
                    yield event
            except (asyncio.CancelledError, GeneratorExit):
                # The assistant message is already durable, so the batch records every
                # call whether cancellation precedes or follows dispatch.
                try:
                    for call in calls:
                        await self.tool_registry.abort_approval(call)
                    await dispatch.aclose()
                finally:
                    await batch.stop()
                raise
            finally:
                await dispatch.aclose()
                await self._background_owner.wait_for_store_closes()
            owner = getattr(self, "_child_run_owner", None)
            if self._explicit_finish_report is not None or (owner is not None and owner.finish_waits_for_answer):
                if self.child_turn_control is not None:
                    self.child_turn_control.finish_completion()
                yield StreamEvent(
                    StreamEventType.TURN_END,
                    message=assistant_message,
                    data={"turn": turn_number, "tool_calls": len(calls)},
                )
                self._schedule_transcript_index()
                yield StreamEvent(StreamEventType.AGENT_END)
                return
            await self._check_project_inbox()
            if self.child_turn_control is not None:
                self.child_turn_control.finish_completion()
            yield StreamEvent(
                StreamEventType.TURN_END,
                message=assistant_message,
                data={"turn": turn_number, "tool_calls": len(calls)},
            )
            if self.agent_depth > 0 and turn_abort_signal.aborted:
                return
        if self.child_turn_control is not None and self.child_turn_control.exhausted:
            yield StreamEvent(StreamEventType.AGENT_END)
            return
        yield StreamEvent(
            StreamEventType.ERROR,
            error=ErrorInfo("max_turns", f"maximum turns reached: {self.max_turns}"),
        )
        if self.agent_instance_id is None:
            await step_delivery.admit_terminal("foreground_end")
        yield StreamEvent(StreamEventType.AGENT_END)
