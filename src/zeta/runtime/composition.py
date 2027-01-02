"""Frontend-neutral runtime composition for one zeta session."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..accounts import SessionAccountContext
from ..accounts._credential_identity import credential_fingerprint
from ..accounts.home import AccountHome, AccountHomes
from ..accounts.model_admission import SuccessorSource, configured_model
from ..accounts.model_listings import sync_current_logins
from ..accounts.registry import AccountError, AccountId
from ..agent.provider_failover.root import RootFailover
from ..agent.recovery_lease import bootstrap_agent_children
from ..agent.source_recovery import SourceRecovery
from ..config.settings import DEFAULT_MEMORY_MODEL, ResolvedConfig
from ..config.tool_policy import ToolPolicy
from ..core.approval import ApprovalDecision, ApprovalPolicy
from ..core.hooks import load_hooks
from ..core.project_context import (
    ProjectContext,
    ProjectDiscovery,
    load_project_context,
    resolve_project_context_from_projects,
)
from ..core.session import OpenedSession, SessionManager, account_home
from ..durable_roles.records import RoleError
from ..mcp.envelope import MCPCallLimits
from ..media.image_policy import image_policy_for_provider
from ..memory.auto import AutoMemoryConfig, AutoMemoryReconciler
from ..memory.auto_storage import AutoMemoryStorage
from ..memory.provider import complete_reconciliation
from ..memory.reconciler import ReconciliationResponse
from ..models.catalog import default_model, provider_for_model
from ..protocol.types import CompletionBackend, StreamEvent
from ..providers.completion import CompletionRetryBudget
from ..skills import SkillCatalog
from ..skills.agent_catalog import AgentCatalog
from ..storage_format import open_writer, writer_epoch
from ..telemetry import Telemetry
from ..telemetry.fact_versions import artifact, instruction_versions, versions
from ..telemetry.facts import Dimension, Kind, VersionFact
from ..telemetry.recorder import ObservationRecorder
from ..tools._shared import tool_process_record
from ..tools._shared.user_discovery import ExternalToolDiscovery, apply_external_tools
from ..tools.code._guest import missing_runtime_notice
from ..tools.registry import ToolRegistry
from ..tools.relay import register_relay
from .backend_state import prepare_session_budget
from .loop import AgentLoop
from .project_registry_state import ProjectRegistryState
from .prompt import RuntimePrompt
from .role_resume import RoleOpenedSession

BackendBuilder = Callable[..., tuple[CompletionBackend, str]]
BackgroundEventSink = Callable[[StreamEvent], None]


def _runtime_prompt(context: ProjectContext) -> RuntimePrompt:
    components = {
        key: dict(component) for key, component in context.prompt_components.items()
    }
    if (
        "project_memory" not in components
        and context.memory_offset is not None
        and context.memory_length is not None
        and context.memory_digest is not None
    ):
        components["project_memory"] = {
            "offset": context.memory_offset,
            "length": context.memory_length,
            "digest": context.memory_digest,
        }
    return RuntimePrompt(context.system_prompt, components)


def _memory_off_reason(*, attention_fork: bool, memory_auto: bool, has_project: bool) -> str | None:
    """Return the /status automatic_memory text when no reconciler runs, or None when one does."""
    if attention_fork:
        return "unavailable: attention forks do not reconcile memory"
    if not memory_auto:
        return "off"
    if not has_project:
        return "unavailable: session has no project"
    return None


@dataclass(slots=True)
class RuntimeComposition:
    """The shared state that both native frontends need."""

    opened: OpenedSession
    loop: AgentLoop
    policy: ApprovalPolicy
    model: str
    project_dir: Path
    repo_root: Path
    external_tools: ExternalToolDiscovery
    budget_pinned: bool
    account_homes: AccountHomes
    memory_reconciler: AutoMemoryReconciler | None = None
    project_registry_busy: bool = False
    home_instruction_revision: str | None = None
    project_discovery: ProjectDiscovery | None = None
    inbox_enabled: bool = True


def _configured_source(
    opened: OpenedSession | None, backend: CompletionBackend | None, config: ResolvedConfig,
    provider: str, model: str | None,
) -> SuccessorSource | None:
    """Where a new session's model comes from when it is a configured default; None when named or resumed."""
    if opened is not None or backend is not None or provider not in ("claude", "codex") or config.model_explicit:
        return None
    if model is None:
        return "default"
    return "settings" if model == config.configured_model else None


def compose_runtime(
    *,
    home: Path,
    cwd: Path,
    manager: SessionManager,
    config: ResolvedConfig,
    provider: str,
    model: str | None,
    project_context: ProjectContext,
    backend_builder: BackendBuilder,
    account_homes: AccountHomes | None = None,
    opened: OpenedSession | None = None,
    on_completion_success: Callable[[], Awaitable[None] | None] | None = None,
    on_plan_mode_change: Callable[[bool], Awaitable[None] | None] | None = None,
    max_turns: int | None = None,
    background_event_sink: BackgroundEventSink | None = None,
    skill_catalog: SkillCatalog,
    agent_catalog: AgentCatalog,
    auto_project: bool = True,
    project_id: str | None = None,
    project_discovery: ProjectDiscovery | None = None,
    memory_notice: Callable[[str], None] | None = None,
    require_selected_account: bool = True,
    telemetry: Telemetry | None = None,
    durable_relay: bool = False,
    backend: CompletionBackend | None = None,
    account_context: SessionAccountContext | None = None,
    defer_account_context: bool = False,
    child_recovery_sources: tuple[SourceRecovery, ...] = (),
    prepared_account: AccountId | None = None,
    profile: str | None = None,
    session_model_class: str | None = None,
) -> RuntimeComposition:
    """Build one session, policy, loop, and tool registry for any frontend."""

    if isinstance(opened, RoleOpenedSession) and child_recovery_sources:
        raise RoleError("role resume owns its original child recovery sources")
    if child_recovery_sources:
        seen = set() if opened is None else {opened.store.session_id}
        for ctx in child_recovery_sources:
            source = ctx.source
            if (
                opened is None or source.project_id != opened.metadata.project_id
                or source.home.absolute() != home.absolute() or source.root_id in seen
            ):
                raise RoleError("invalid original child recovery source")
            seen.add(source.root_id)
    if opened is not None:
        # Before anything is built for the session: a refusal stops TUI, -p, and serve resume alike.
        tool_process_record.check_interrupted_tool_processes(opened.store)
        tool_process_record.sweep(opened.store.session_dir)
    with ExitStack() as cleanup:
        resuming = opened is not None
        invocation_policy = ToolPolicy.create(
            config.tool_allow,
            config.tool_deny,
            allow_layers=config.tool_allow_layers,
        )
        session_model = model if opened is None else model or opened.metadata.model
        selected_model = session_model or default_model(provider) or "unknown"
        homes = account_homes if account_homes is not None else AccountHomes()
        model_notice = None
        if (source := _configured_source(opened, backend, config, provider, model)) is not None:
            # a new session on a configured default: load the stored listings, then run on its
            # successor when no account of the provider can serve it
            try:
                sync_current_logins(homes.open(account_home(home)).store)
            except (AccountError, OSError):
                pass  # no stored listing loads; only listings already in this process decide
            chosen, model_notice = configured_model(selected_model, source)
            if chosen != selected_model:
                selected_model = session_model = chosen
        effective_budget, budget_pinned, openai_metadata = prepare_session_budget(
            home, config.openai_endpoints, provider, selected_model,
            stored_budget=opened.metadata.compaction_budget if opened else 0,
            stored_pin=opened.metadata.budget_pinned if opened else False,
            override=config.token_budget,
        )
        backend_kwargs: dict[str, object] = {
            "home": home,
            "stall_seconds": config.stream_stall_seconds,
            "stall_retries": config.stream_stall_retries,
            "token_budget": effective_budget,
        }
        if opened is None:
            opened = manager.create(
                provider=provider,
                model=selected_model,
                cwd=cwd,
                compaction_budget=effective_budget,
                system_prompt=project_context.system_prompt,
                context_files=[str(path) for path in project_context.files],
                skill_catalog=skill_catalog,
                agent_catalog=agent_catalog,
                budget_pinned=budget_pinned,
                project_memory_offset=project_context.memory_offset,
                project_memory_length=project_context.memory_length,
                project_memory_digest=project_context.memory_digest,
                prompt_recipe=project_context.prompt_recipe,
                prompt_components=project_context.prompt_components,
                auto_project=(
                    config.auto_project and auto_project and project_discovery is None
                ),
                project_id=(
                    project_discovery.project.project_id
                    if project_discovery is not None
                    and project_discovery.project is not None
                    else project_id
                ),
                tool_allow=config.tool_allow,
                tool_deny=config.tool_deny,
                tool_allow_layers=config.tool_allow_layers,
                profile=profile,
                model_class=session_model_class,
            )
            cleanup.enter_context(opened.store)
        metadata = opened.metadata
        capture_home = telemetry.capture_home() if telemetry is not None else None
        capture_recorder = (
            ObservationRecorder.capture(capture_home, metadata.session_id)
            if capture_home is not None
            else None
        )
        if backend is not None:
            if account_context is None and not defer_account_context:
                account_context = SessionAccountContext.load(
                    home, manager, metadata, account_runtime=homes.open(account_home(home))
                )
        else:
            if account_context is None:
                account_context = SessionAccountContext.load(
                    home, manager, metadata, account_runtime=homes.open(account_home(home))
                )
            if prepared_account is not None:
                account_context.pin_prepared(provider, selected_model, prepared_account)
            if require_selected_account:
                account_context.require_active_available(provider, selected_model, recorder=capture_recorder)
            backend_kwargs.update(account_context.backend_kwargs(
                provider, selected_model, recorder=capture_recorder if not require_selected_account else None,
            ))
            backend, selected_model = backend_builder(
                provider, session_model, **backend_kwargs
            )
        model_window = getattr(backend, "model_context_window", None)
        if provider == "ollama" and type(model_window) is int and model_window > 0:
            requested_budget = effective_budget if budget_pinned else model_window
            effective_budget = min(requested_budget, model_window)
            backend.set_token_budget(effective_budget)
        if (
            effective_budget != metadata.compaction_budget
            or budget_pinned != metadata.budget_pinned
        ):
            manager.record_budget(
                metadata,
                budget=effective_budget,
                pinned=budget_pinned,
                touch=False,
            )
        if resuming:
            persisted_policy = ToolPolicy.create(
                metadata.tool_allow,
                metadata.tool_deny,
                allow_layers=metadata.tool_allow_layers,
            )
            effective_policy = persisted_policy.narrowed_by(invocation_policy)
            manager.persist_tool_policy(
                metadata,
                tool_allow=effective_policy.allow,
                tool_deny=effective_policy.deny,
                tool_allow_layers=effective_policy.allow_layers,
            )
        completion_callback = on_completion_success or (
            lambda: asyncio.to_thread(
                manager.refresh_recency,
                metadata.session_id,
                opened.store.execution_lease,
            )
        )
        default = ApprovalDecision.ASK
        if not config.enforce_approvals:
            default = metadata.approval_mode or (
                ApprovalDecision.ALLOW if config.yolo else ApprovalDecision.ASK
            )
        policy = ApprovalPolicy(
            store=opened.store,
            sessions_dir=manager.sessions_dir,
            default=default,
            persistent_grants_allowed=not config.enforce_approvals,
            always_allow=config.approval_allow,
            always_deny=config.approval_deny,
            always_ask=config.approval_ask,
        )
        tool_policy = ToolPolicy.create(
            metadata.tool_allow,
            metadata.tool_deny,
            allow_layers=metadata.tool_allow_layers,
        )
        from ..attention_forks import ATTENTION_FORK_POLICY, read_attention_fork

        attention_fork = read_attention_fork(
            opened.store.session_dir, directory_fd=opened.store.directory_fd
        )
        if attention_fork is not None:
            tool_policy = tool_policy.narrowed_by(ATTENTION_FORK_POLICY)
        hooks_restricted = tool_policy.restricted
        project_registry = manager.project_registry
        memory_off = _memory_off_reason(
            attention_fork=attention_fork is not None,
            memory_auto=config.memory_auto,
            has_project=metadata.project_id is not None and project_registry is not None,
        )
        memory_enabled = memory_off is None
        memory_account = None
        if memory_enabled and account_context is not None:
            memory_provider = provider_for_model(config.memory_model)
            memory_account = account_context.backend_kwargs(memory_provider, config.memory_model).get("account")
        loop_kwargs: dict[str, Any] = {
            "configured_model": config.configured_model,
            "hooks": (
                load_hooks(
                    home,
                    project_root=(
                        project_discovery.repo_root
                        if project_discovery is not None and project_discovery.eligible
                        else None
                    ),
                )
                if config.allow_hooks or not hooks_restricted
                else None
            ),
            "token_budget": effective_budget,
            "retained_tail": metadata.retained_tail,
            "on_completion_success": completion_callback,
            "on_plan_mode_change": on_plan_mode_change,
            "live_config_home": home,
            "live_config_project_dir": (
                project_discovery.primary_root
                if project_discovery is not None
                and project_discovery.primary_root is not None
                else cwd
            ),
        }
        runtime_prompt = None if project_context.prompt_recipe is None else _runtime_prompt(project_context)
        if runtime_prompt is None:
            loop_kwargs["system_prompt"] = project_context.system_prompt
        else:
            loop_kwargs["runtime_prompt"] = runtime_prompt
        if max_turns is not None and max_turns > 0:
            loop_kwargs["max_turns"] = max_turns
        registry = ToolRegistry(
            opened.store.cwd,
            approval_policy=policy,
            enforce_approvals=config.enforce_approvals,
            skill_catalog=skill_catalog,
            agent_catalog=agent_catalog,
            project_id=metadata.project_id,
            project_registry=project_registry,
            inbox_enabled=config.inbox_enabled and project_registry is not None,
            code_mode_enabled=config.code_mode_enabled and missing_runtime_notice() is None,
            command_niceness=config.command_niceness,
            tool_allow=tool_policy.allow,
            tool_deny=tool_policy.deny,
            tool_allow_layers=tool_policy.allow_layers,
            image_policy=image_policy_for_provider(provider),
            account_context=account_context,
            mcp_limits=MCPCallLimits(
                config.mcp_call_deadline_seconds,
                config.mcp_max_wire_bytes,
                config.mcp_spill_after_bytes,
            ),
            required_tool_names=tuple(
                dict.fromkeys(
                    (
                        *tool_policy.required_exact_names,
                        *invocation_policy.exact_allow_names,
                    )
                )
            ),
        )
        registry.project_registry_state = manager.project_registry_state
        registry.model_classes = config.model_classes
        if project_registry is None:
            registry.unregister("project")
            registry.unregister("inbox")
        if attention_fork is not None:
            from ..tools.resolve_attention import register_fork

            registry.unregister("request_attention")
            register_fork(registry)
        cleanup.callback(registry.background_tasks.release_directory)
        policy.capture_recorder = capture_recorder
        loop = AgentLoop(
            backend,
            opened.store,
            registry=registry,
            skill_catalog=skill_catalog,
            root_project_id=metadata.project_id,
            parent_session_id=metadata.parent_session_id,
            budget_home=manager.home,
            project_registry=project_registry,
            max_agent_depth=config.agents_max_depth,
            telemetry=telemetry,
            capture_recorder=capture_recorder,
            **loop_kwargs,
        )
        if project_registry is not None and metadata.project_id and not metadata.parent_session_id:
            register_relay(registry, lambda: loop.relay_bridge)
        if metadata.project_id and not metadata.parent_session_id:
            loop.configure_relay(manager, metadata, durable=durable_relay)
        loop.openai_metadata = openai_metadata
        loop.show_model_notice(model_notice)
        loop.explicit_finish = config.agents_explicit_finish
        loop.stall_notice_minutes = config.agents_stall_notice_minutes
        if not metadata.parent_session_id:
            loop.idle_compaction.tokens = config.idle_compaction_tokens

        def prepare_project_context(projection: Any) -> ProjectContext:
            cwd_project = (
                resolve_project_context_from_projects(
                    project_discovery, projection.projects
                )
                if project_discovery is not None
                else None
            )
            return load_project_context(
                cwd=cwd,
                repo_root=cwd,
                project_discovery=project_discovery,
                zeta_home=home,
                catalog=loop.tool_registry.skill_catalog,
                session_project=projection.session_project,
                cwd_project=cwd_project,
                inbox_enabled=config.inbox_enabled,
                registry=manager.project_registry_state,
                project_projection=projection,
            )

        conservative_recovery = (
            resuming
            and project_context.prompt_recipe != "default"
            and "project_memory" in project_context.prompt_components
        )
        loop._configure_project_context_recovery(
            registry=project_registry,
            project_id=metadata.project_id,
            health=project_context.health,
            prepare=(
                prepare_project_context
                if project_context.prompt_recipe == "default" or conservative_recovery
                else None
            ),
            replace_component=("project_memory" if conservative_recovery else None),
        )
        if project_registry is not None and (
            project_context.health is None
            or project_context.health.code != "project_registry_unavailable"
        ):
            manager.project_registry_unavailable = None
            registry.project_registry_state = manager.project_registry_state = (
                ProjectRegistryState(project_registry)
            )
        loop.manager = manager
        loop._background_owner.watch_effects = manager.watch_effects
        loop.session_metadata = metadata
        loop.account_context = account_context
        loop._role_opened = opened if isinstance(opened, RoleOpenedSession) else None
        if loop._role_opened is not None:
            from ..tools.lane import register as register_lane

            register_lane(loop.tool_registry, loop)
        loop._child_recovery_sources = tuple(sorted(child_recovery_sources, key=lambda ctx: ctx.source.root_id))
        if account_context is not None:
            effective_model_class = (
                metadata.model_class if metadata.model_class is not None else config.model_class
            )
            loop.root_failover = RootFailover(
                loop,
                build_backend=functools.partial(
                    backend_builder, home=home, account_runtime=account_context.account_runtime,
                    require_credentials=True, stall_seconds=config.stream_stall_seconds,
                    stall_retries=config.stream_stall_retries,
                ),
                approval_default=lambda: policy.default.value,
                model_class=effective_model_class,
                model_classes=config.model_classes,
            )
        if resuming:
            bootstrap_agent_children(loop, manager.observed_storage_epoch)
            opened.store._prepare_durable_writer_snapshot()
        memory_reconciler = None
        if memory_off is not None:
            loop.automatic_memory_off = memory_off
        if memory_enabled:
            memory_storage = AutoMemoryStorage(open_writer(home))
            memory_backend: CompletionBackend | None = None
            memory_backend_lock = asyncio.Lock()

            async def invoke_memory(
                prompt: str, budget: CompletionRetryBudget | None = None
            ) -> ReconciliationResponse:
                if budget is None:
                    budget = CompletionRetryBudget()
                nonlocal memory_backend
                if memory_backend is None:
                    async with memory_backend_lock:
                        if memory_backend is None:
                            memory_provider = provider_for_model(config.memory_model)
                            memory_model, notice = configured_model(
                                config.memory_model,
                                "default" if config.memory_model == DEFAULT_MEMORY_MODEL else "settings",
                            )
                            loop.show_model_notice(notice)
                            # Credential bootstrap during construction can write locally.
                            memory_backend, _ = await memory_storage.run(
                                backend_builder,
                                memory_provider,
                                memory_model,
                                home=home,
                                account=memory_account,
                                account_runtime=account_context.account_runtime,
                                require_credentials=True,
                                stall_seconds=config.stream_stall_seconds,
                                stall_retries=config.stream_stall_retries,
                                token_budget=effective_budget,
                            )
                            loop.register_backend_owner(memory_backend)
                await loop.prepare_session_tree_budget()
                return await complete_reconciliation(
                    memory_backend,
                    prompt,
                    budget,
                    admission=loop.context_assembler.request_admission,
                    project_id=metadata.project_id,
                    capture_home=capture_home,
                )

            assert project_registry is not None
            memory_reconciler = AutoMemoryReconciler(
                registry=project_registry,
                project_id=metadata.project_id,
                session_id=metadata.session_id,
                session_dir=opened.store.session_dir,
                invoke=invoke_memory,
                config=AutoMemoryConfig(
                    model=config.memory_model,
                    provider=memory_provider,
                    token_threshold=config.memory_token_threshold,
                    idle_seconds=config.memory_idle_minutes * 60,
                ),
                notice=memory_notice,
                storage=memory_storage,
                credential_generation=(
                    functools.partial(
                        credential_fingerprint,
                        AccountHome(account_context.store).static_credentials(memory_account)
                        if memory_provider == "openai"
                        else AccountHome(account_context.store).credentials(memory_provider, memory_account),
                    )
                    if memory_account is not None and account_context is not None
                    else lambda: None
                ),
            )
            loop.memory_reconciler = memory_reconciler
            loop.context_assembler.on_before_eviction = (
                memory_reconciler.before_eviction
            )
            if resuming:
                memory_reconciler.catch_up()
        activity_callbacks = [
            callback
            for callback in (
                memory_reconciler.activity if memory_reconciler is not None else None,
            )
            if callback is not None
        ]
        if activity_callbacks:

            def persisted_activity(seq: int) -> None:
                for callback in activity_callbacks:
                    callback(seq)

            opened.store.on_persisted_activity = persisted_activity
        if metadata.plan_mode:
            loop.set_plan_mode(True)
        repo_root = (
            project_discovery.primary_root or project_discovery.cwd
            if project_discovery is not None
            else Path(metadata.cwd).resolve()
        )
        loop.set_mcp_scope(home=home, project_dir=repo_root)
        external_tools = apply_external_tools(
            loop.tool_registry,
            home=home,
            project_dir=repo_root / ".zeta",
            allow_external_tools=config.allow_external_tools,
        )
        loop.tool_schemas = tuple(loop.tool_registry.schemas)
        if background_event_sink is not None:
            loop.set_background_event_sink(background_event_sink)
        composition = RuntimeComposition(
            account_homes=homes,
            opened=opened,
            loop=loop,
            policy=policy,
            model=selected_model,
            project_dir=repo_root,
            repo_root=(
                project_discovery.repo_root
                if project_discovery is not None
                else Path(metadata.cwd).resolve()
            ),
            external_tools=external_tools,
            budget_pinned=budget_pinned,
            memory_reconciler=memory_reconciler,
            project_registry_busy=(
                project_discovery.registry_busy
                if project_discovery is not None
                else False
            ),
            home_instruction_revision=(
                project_context.home_instruction_revision
                if project_context.prompt_recipe == "default"
                else None
            ),
            project_discovery=project_discovery,
            inbox_enabled=config.inbox_enabled,
        )
        cleanup.pop_all()
        if capture_recorder is not None:
            account = backend_kwargs.get('account')
            values = [
                VersionFact(Dimension.SESSION_EPOCH, writer_epoch()),
                VersionFact(Dimension.PROVIDER, provider),
                artifact(Dimension.ACCOUNT, str(account)) if account is not None else
                VersionFact(Dimension.ACCOUNT, reason='not_observable'),
                VersionFact(Dimension.MODEL, selected_model) if selected_model else
                VersionFact(Dimension.MODEL, reason='unavailable'),
                artifact(Dimension.BEHAVIOR, {
                    'token_budget': effective_budget, 'stall_seconds': config.stream_stall_seconds,
                    'stall_retries': config.stream_stall_retries, 'approvals': config.enforce_approvals,
                    'max_child_depth': config.agents_max_depth, 'external_tools': config.allow_external_tools,
                }),
                artifact(Dimension.TOOL_SCHEMA, loop.tool_schemas),
                artifact(Dimension.TOOL_REGISTRY, tuple(schema.get('name') for schema in loop.tool_schemas)),
                artifact(Dimension.SKILL_CATALOG, skill_catalog.to_snapshot()),
                *instruction_versions(project_context.system_prompt, runtime_prompt.prompt_components if runtime_prompt else {}),
            ]
            # Composition owns the selected profile, not a fresh catalog lookup.
            profile = next((entry for entry in agent_catalog.to_snapshot()
                            if entry.get('name') == loop.agent_profile), None)
            values.append(artifact(Dimension.PROFILE, profile) if profile is not None else
                          VersionFact(Dimension.PROFILE, reason='profile_unavailable'))
            versions(capture_recorder, Kind.RESTART if resuming else Kind.SESSION, values)
        return composition


__all__ = ["RuntimeComposition", "compose_runtime"]
