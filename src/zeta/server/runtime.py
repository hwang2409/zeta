"""Server-owned session lifecycle around the shared runtime composer."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import partial
from pathlib import Path
from typing import Any, Literal

from ..accounts import AccountId, SessionAccountContext, account_provider, api_key_mode
from ..accounts.home import AccountHome, AccountHomes
from ..config import home_instruction
from ..config.settings import (
    ResolvedConfig,
    SettingsError,
    load_settings,
    resolve_approval_default,
)
from ..config.settings import resolve as resolve_settings
from ..core.approval import ApprovalPolicy
from ..core.project_context import (
    ProjectDiscovery,
    associate_project_discovery,
    compose_project_context,
    discover_project,
    load_project_context,
    project_context_projection_for_discovery,
    resolve_project_context_from_projects,
)
from ..core.session import (
    OpenedSession,
    SessionManager,
    SessionMetadata,
    account_home,
    login_home,
    persist_metadata_change,
)
from ..core.session_operation import (
    InitialSessionSettings,
    SessionGenerationChangedError,
)
from ..core.session_operation.transaction import (
    OpenedOperationSession,
    PreparedInitialSession,
)
from ..core.session_tree_budget import (
    BudgetEnableBusy,
    BudgetLimits,
    BudgetWindowPolicy,
    BudgetWindowSnapshot,
    SessionTreeBudget,
    compare_budget_config,
)
from ..core.slash import (
    UsageTracker,
    effective_budget_for_model,
)
from ..core.store.prompt_composition import PromptComposition, PromptReplaceResult
from ..core.thread_call import run_must_complete_thread_call
from ..durable_roles.host import RoleTarget, open_root
from ..first_run import LaunchInput, NeedsSetup, Ready, SetupRequired, check
from ..models.catalog import REMOVED_PROVIDER_ERROR, default_model
from ..project_context.projection import compose_with_stable_projection
from ..project_registry import ProjectRegistryError
from ..protocol.types import (
    CompletionBackend,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from ..providers.completion import owned_completion
from ..providers.stream_attempt import report_attempt_usage
from ..runtime import RuntimeComposition, compose_runtime
from ..runtime.backend_state import prepare_session_budget
from ..runtime.cleanup import close_session
from ..runtime.loop import AgentLoop
from ..runtime.loop.live_config import HomeInstructionRefreshOutcome
from ..runtime.offload import JoinedLifetime
from ..runtime.project_registry_state import load_project_registry
from ..runtime.prompt_resume import resume_prompt
from ..runtime.role_resume import RoleOpenedSession, close_opened
from ..runtime.root_profile import apply_profile_prompt
from ..skills import discover_session_skills
from ..skills.agent_catalog import discover_session_agents
from ..storage_format import StorageFormatError
from ..telemetry import Telemetry
from ..tools._shared.background_task_types import BackgroundTaskNotice
from ..tools._shared.run_work import background_task_row
from ..upgrade.reopen import claims_root, verify_opened_root
from ..watch.host_authority import DeploymentGate, host_watch_effects, host_watch_notice
from .protocol import EventDescriptor
from .session_visibility import ReadScope, validate_read_scope_mode

BackendFactory = Callable[[str, str | None, Path], tuple[CompletionBackend, str]]
SessionEventSink = Callable[[str, StreamEvent], None]
SessionWakeSink = Callable[[str], None]
MemoryNoticeSink = Callable[[str, str], None]
RunWorkEventSink = Callable[[str, EventDescriptor, dict[str, object]], None]
ApprovalControlBinder = Callable[[ApprovalPolicy], None]
TEST_SCRIPTED_PROVIDER_ENV = "ZETA_TEST_SCRIPTED_PROVIDER"
_SETUP_SHUTDOWN_WAIT_SECONDS = 1.0
logger = logging.getLogger(__name__)


class _TestScriptedBackend(CompletionBackend):
    """Minimal serve adapter enabled only by the external test-harness hook."""

    def __init__(self, model: str) -> None:
        self.model = model

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[dict[str, Any]],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        prompt = next(
            (
                "".join(
                    block.text
                    for block in message.content
                    if isinstance(block, TextContent)
                )
                for message in reversed(messages)
                if message.role is MessageRole.USER
            ),
            "",
        )
        text = f"you said: {prompt}"
        yield StreamEvent(StreamEventType.MESSAGE_START)
        await asyncio.sleep(0.1)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=text)
        usage = {"input_tokens": len(prompt), "output_tokens": len(text)}
        report_attempt_usage(usage, terminal=True)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(text)]),
            data={"usage": usage},
        )


def default_backend(
    provider: str,
    model: str | None,
    home: Path,
    *,
    stall_seconds: float | None = None,
    stall_retries: int | None = None,
    require_credentials: bool = False,
    ollama_base_url: str | None = None,
    token_budget: int | None = None,
    account: AccountId | None = None,
    account_runtime: AccountHome | None = None,
) -> tuple[CompletionBackend, str]:
    if provider == "fake":
        raise ValueError(REMOVED_PROVIDER_ERROR)
    from ..providers.factory import build_backend

    kwargs: dict[str, object] = {
        "home": home,
        "stall_seconds": stall_seconds,
        "stall_retries": stall_retries,
        "require_credentials": require_credentials,
        "token_budget": token_budget,
    }
    if account is not None:
        kwargs["account"] = account
    if account_runtime is not None:
        kwargs["account_runtime"] = account_runtime
    if ollama_base_url is not None:
        kwargs["ollama_base_url"] = ollama_base_url
    return build_backend(provider, model, **kwargs)


@dataclass(slots=True)
class SessionState:
    """Own the active session identity, metadata, usage, and status."""

    opened: OpenedSession
    loop: AgentLoop
    policy: ApprovalPolicy
    project_dir: Path
    repo_root: Path
    project_registry_busy: bool = False
    home_instruction_revision: str | None = None
    project_discovery: ProjectDiscovery | None = None
    inbox_enabled: bool = True
    usage: dict[str, Any] = field(default_factory=dict)
    usage_tracker: UsageTracker = field(init=False)
    status: str = "idle"

    def __post_init__(self) -> None:
        self.usage_tracker = UsageTracker(
            self.loop.context_assembler, provider=self.provider
        )

    @classmethod
    def from_composition(cls, composition: RuntimeComposition) -> SessionState:
        return cls(
            opened=composition.opened,
            loop=composition.loop,
            policy=composition.policy,
            project_dir=composition.project_dir,
            repo_root=composition.repo_root,
            project_registry_busy=composition.project_registry_busy,
            home_instruction_revision=composition.home_instruction_revision,
            project_discovery=composition.project_discovery,
            inbox_enabled=composition.inbox_enabled,
        )

    @property
    def metadata(self) -> SessionMetadata:
        return self.opened.metadata

    @property
    def session_id(self) -> str:
        return self.metadata.session_id

    @property
    def provider(self) -> str:
        return self.metadata.provider

    @property
    def model(self) -> str:
        return self.metadata.model

    def turn_started(self) -> None:
        self.status = "running"

    def tool_started(self) -> None:
        self.status = "tool"

    def tool_finished(self) -> None:
        self.status = "running"

    def turn_finished(self) -> None:
        self.status = "idle"


class _LaunchScopeState(Enum):
    NOT_CAPTURED = auto()
    UNAVAILABLE = auto()


class ServerRuntime:
    """Own the current session and its provider-neutral agent loop."""

    # one shared object: sibling() copies the reference
    _launch_scope: ReadScope | _LaunchScopeState = _LaunchScopeState.NOT_CAPTURED
    _read_scope_mode: Literal["launch", "home"] = "launch"
    opening_session_id: str | None = None

    def __init__(
        self,
        home: str | Path,
        *,
        cwd: str | Path | None = None,
        provider: str | None = None,
        model: str | None = None,
        tools: str | None = None,
        disallowed_tools: str | None = None,
        require_tools: bool = False,
        allow_hooks: bool | None = None,
        auto_memory: bool | None = None,
        cli_yolo: bool | None = None,
        max_turns: int | None = None,
        backend_factory: BackendFactory | None = None,
        unix_listener_only: bool = False,
        read_scope: Literal["launch", "home"] = "launch",
    ) -> None:
        self._read_scope_mode = validate_read_scope_mode(read_scope)
        self.home = Path(home).expanduser()
        self.account_homes = AccountHomes()
        self.cwd = Path(cwd or Path.cwd()).expanduser().resolve()
        if provider == "fake":
            raise SettingsError(REMOVED_PROVIDER_ERROR)
        self._server_provider = provider
        self._server_model = model
        self._server_tools = tools
        self._server_disallowed_tools = disallowed_tools
        self._require_tools = require_tools
        self._allow_hooks = allow_hooks
        self._auto_memory = auto_memory
        self.cli_yolo = cli_yolo
        self._max_turns = max_turns
        # Keep the hello guarantee true for sessions created after an on-disk edit.
        settings = load_settings(home=self.home).settings
        self.enforce_approvals = settings.enforce_approvals
        if self.enforce_approvals and cli_yolo is not None:
            raise SettingsError("--yolo and --no-yolo cannot override enforce_approvals")
        self._test_scripted_provider = os.environ.get(TEST_SCRIPTED_PROVIDER_ENV) == "1"
        self.backend_factory = backend_factory
        self.manager = SessionManager(self.home, owner_surface="serve")
        watch_gate = DeploymentGate.serve(self.home, unix_only=unix_listener_only)
        self.manager.watch_effects = host_watch_effects(settings, watch_gate)
        self.watch_notice = host_watch_notice(settings, watch_gate)
        self._project_registry_probed = False
        self._state: SessionState | None = None
        self.attachment_generation = 0
        self._init_sinks()

    def _init_sinks(self) -> None:
        # Shared with borrowed(): every sink and reaper field starts unset in both.
        self._background_event_sink: SessionEventSink | None = None
        self._background_wake_sink: SessionWakeSink | None = None
        self._before_activate: Callable[[], None] | None = None
        self._approval_control_binder: ApprovalControlBinder | None = None
        self._memory_notice_sink: MemoryNoticeSink | None = None
        self._run_work_event_sink: RunWorkEventSink | None = None
        self._work_changed_sink: Callable[[], None] | None = None
        self._session_changed_sink: Callable[[], None] | None = None
        self._setup_reapers: set[asyncio.Task[None]] = set()
        # process telemetry is owned elsewhere (ZetaServer or the borrowed loop);
        # the runtime only reads it through this getter
        self._telemetry_source: Callable[[], Telemetry] = Telemetry.disabled

    def backend_for_model(
        self,
        provider: str,
        model: str,
        *,
        token_budget: int | None = None,
        account: AccountId | None = None,
    ) -> CompletionBackend:
        config = self._config(provider, model)
        if token_budget is None:
            stored_budget = self.metadata.compaction_budget if self._state else 0
            stored_pin = self.metadata.budget_pinned if self._state else False
            token_budget, _, _ = prepare_session_budget(
                self.home, config.openai_endpoints, provider, model,
                stored_budget=stored_budget, stored_pin=stored_pin, override=config.token_budget,
            )
        elif provider != "openai":
            token_budget = effective_budget_for_model(provider, model, token_budget)
        backend, _ = self._build_backend(
            provider,
            model,
            self.home,
            stall_seconds=config.stream_stall_seconds,
            stall_retries=config.stream_stall_retries,
            require_credentials=True,
            token_budget=token_budget,
            account=account,
            account_runtime=self._state.loop.account_context.account_runtime if self._state else None,
        )
        return backend

    @classmethod
    def borrowed(
        cls,
        *,
        home: Path,
        opened: OpenedSession,
        loop: AgentLoop,
        policy: ApprovalPolicy,
        project_dir: Path,
        repo_root: Path,
        cli_yolo: bool | None = None,
    ) -> ServerRuntime:
        runtime = cls.__new__(cls)
        runtime.home = Path(home).expanduser()
        runtime.account_homes = AccountHomes()
        runtime.cwd = Path.cwd().resolve()
        runtime._server_provider = opened.metadata.provider
        runtime._server_model = opened.metadata.model
        runtime._server_tools = None
        runtime._server_disallowed_tools = None
        runtime._require_tools = False
        runtime._allow_hooks = None
        runtime._auto_memory = None
        runtime.cli_yolo = cli_yolo
        runtime.enforce_approvals = loop.tool_registry.enforce_approvals
        runtime._max_turns = None
        runtime._test_scripted_provider = False
        runtime.backend_factory = None
        runtime.manager = SessionManager(runtime.home, owner_surface="serve")
        runtime.watch_notice = None
        runtime._project_registry_probed = True
        runtime._init_sinks()
        runtime._telemetry_source = lambda: loop.telemetry
        runtime.attachment_generation = 0
        runtime._state = SessionState(
            opened=opened,
            loop=loop,
            policy=policy,
            project_dir=project_dir,
            repo_root=repo_root,
        )
        return runtime

    def sibling(self) -> ServerRuntime:
        """An empty runtime with this one's settings and manager; no I/O, so the
        event loop may call it (the provider is already resolved)."""
        runtime = type(self).__new__(type(self))
        for name in (
            "home", "cwd", "account_homes", "_server_provider", "_server_model", "_server_tools",
            "_server_disallowed_tools", "_require_tools", "_allow_hooks",
            "_auto_memory", "cli_yolo", "_max_turns", "_test_scripted_provider",
            "enforce_approvals",
            "backend_factory", "manager", "watch_notice", "retention_event_sink", "retention_wake", "_launch_scope",
            "_read_scope_mode", "role_host",
        ):
            if hasattr(self, name):
                setattr(runtime, name, getattr(self, name))
        runtime._project_registry_probed = True
        runtime._state = None
        runtime.attachment_generation = 0
        runtime._init_sinks()
        return runtime

    @property
    def opened(self) -> OpenedSession | None:
        return self._state.opened if self._state is not None else None

    @property
    def loop(self) -> AgentLoop | None:
        return self._state.loop if self._state is not None else None

    @property
    def policy(self) -> ApprovalPolicy | None:
        return self._state.policy if self._state is not None else None

    @property
    def provider(self) -> str | None:
        return (
            self._state.provider if self._state is not None else self._server_provider
        )

    @property
    def model(self) -> str | None:
        return self._state.model if self._state is not None else self._server_model

    @property
    def usage(self) -> dict[str, Any]:
        return self._state.usage if self._state is not None else {}

    @property
    def state(self) -> SessionState | None:
        return self._state

    @property
    def metadata(self) -> SessionMetadata:
        if self._state is None:
            raise RuntimeError("server has no active session")
        return self._state.metadata

    @property
    def session_id(self) -> str:
        return self.metadata.session_id

    @property
    def project_registry_busy(self) -> bool:
        return self._state is not None and self._state.project_registry_busy

    @property
    def project_dir(self) -> Path:
        if self._state is None:
            raise RuntimeError("server has no active session")
        return self._state.project_dir

    @property
    def repo_root(self) -> Path:
        if self._state is None:
            raise RuntimeError("server has no active session")
        return self._state.repo_root

    async def initialize_project_registry(self) -> None:
        """Probe registry availability once outside the event loop."""

        if self._project_registry_probed:
            return
        state = await asyncio.to_thread(load_project_registry, self.home / "projects")
        self.manager.project_registry_state = state
        self.manager.project_registry = state.registry
        self.manager.project_registry_unavailable = state.unavailable
        self._project_registry_probed = True

    def set_approval_control_binder(self, binder: ApprovalControlBinder) -> None:
        self._approval_control_binder = binder

    def set_background_event_sink(self, sink: SessionEventSink | None) -> None:
        """Attach the current frontend to child-agent progress events."""

        self._background_event_sink = sink
        if self._state is not None:
            self._bind_background_event_sink(self._state)

    def set_memory_notice_sink(self, sink: MemoryNoticeSink | None) -> None:
        """Attach the frontend callback for automatic memory updates."""
        self._memory_notice_sink = sink
        if self._state is not None:
            self._bind_background_event_sink(self._state)

    def set_run_work_event_sink(self, sink: RunWorkEventSink | None) -> None:
        self._run_work_event_sink = sink
        if self._state is not None:
            self._bind_background_event_sink(self._state)

    @property
    def telemetry(self) -> Telemetry:
        return self._telemetry_source()

    def set_telemetry_source(self, source: Callable[[], Telemetry]) -> None:
        """Borrow the owner's process telemetry; read live, so a later configure shows."""
        self._telemetry_source = source

    def set_work_changed_sink(self, sink: Callable[[], None] | None) -> None:
        """Attach the callback for work that ended without an event (a task exit
        delivery that settled); it may run on any thread."""
        self._work_changed_sink = sink
        if self._state is not None:
            self._bind_background_event_sink(self._state)

    def set_background_wake_sink(self, sink: SessionWakeSink | None) -> None:
        """Attach the frontend callback for idle child-agent wakeups."""

        self._background_wake_sink = sink
        if self._state is not None:
            self._bind_background_event_sink(self._state)

    @property
    def requires_account(self) -> bool:
        return self.backend_factory is None and not self._test_scripted_provider

    def prepare_session(
        self,
        cwd: Path | None,
        provider: str | None,
        model: str | None,
        *,
        profile: str | None = None,
        model_class: str | None = None,
    ) -> Ready | NeedsSetup:
        """Off the event loop: resolve the launch, then select and admit the new session's account.

        Only a model the client named is admitted here: it raises
        ModelUnavailableError before any session exists when that account's fresh
        model list omits it, and construction pins the admitted account. A start
        with no model (``{}`` or only a provider) runs the configured default:
        composition may swap it for its successor, and its first turn is checked
        before it starts.
        """
        ready = check(LaunchInput(
            home=self.home, account_home=account_home(self.home), cwd=cwd if cwd is not None else self.cwd,
            user_home=login_home(), cli_provider=provider, cli_model=model,
            default_provider=self._server_provider, default_model=self._server_model,
            cli_profile=profile, cli_model_class=model_class,
            cli_yolo=self.cli_yolo,
            cli_tools=self._server_tools, cli_disallowed_tools=self._server_disallowed_tools,
            cli_allow_hooks=self._allow_hooks, cli_auto_memory=self._auto_memory,
            enforce_approvals=self.enforce_approvals, require_account=self.requires_account,
        ))
        if isinstance(ready, NeedsSetup) or self.backend_factory is not None:
            return ready  # an injected backend selects no account
        if model is None:
            return ready
        provider = ready.config.provider
        account = SessionAccountContext.preflight_new(
            self.home, self.account_homes.open(account_home(self.home)).store, provider,
            ready.config.model or default_model(provider) or "unknown",
        )
        return replace(ready, account=account)

    async def create_session(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        cwd: Path | None = None,
        profile: str | None = None,
        model_class: str | None = None,
        budget_limits: BudgetLimits | None = None,
        window_policy: BudgetWindowPolicy | None = None,
        assignment_limit: int | None = None,
        launch: Ready | None = None,
        home_yolo: bool | None | Literal["reload"] = "reload",
    ) -> SessionMetadata:
        """Create a session in ``cwd``, or in the server launch directory.

        A per-session ``cwd`` gets the same treatment as ``zeta serve --cwd``:
        its repository supplies the restriction-only project settings layer,
        context files, skills, agents, and project association.
        """

        if launch is None:
            result = await asyncio.to_thread(
                self.prepare_session, cwd, provider, model, profile=profile, model_class=model_class,
            )
            if isinstance(result, NeedsSetup):
                raise SetupRequired(result)
            launch = result
        composition = await self._run_setup(
            launch.discovery.cwd, launch=launch, home_yolo=home_yolo,
        )
        await self._replace(
            composition,
            budget_limits=budget_limits,
            window_policy=window_policy,
            assignment_limit=assignment_limit,
        )
        return self.metadata

    async def capture_launch_scope(self) -> None:
        """Freeze the idle history scope before accepting connections."""
        if self._launch_scope is _LaunchScopeState.NOT_CAPTURED:
            self._launch_scope = await asyncio.to_thread(self._resolve_launch_scope)

    def _resolve_launch_scope(self) -> ReadScope | _LaunchScopeState:
        """The project identity only: project memory health does not change it."""
        mode = self._read_scope_mode
        fallback: ReadScope | _LaunchScopeState = (
            ReadScope.home(launch_cwd=str(self.cwd)) if mode == "home" else _LaunchScopeState.UNAVAILABLE
        )
        registry = self.manager.project_registry
        if registry is None:
            return fallback
        try:
            try:
                registry.root.lstat()
            except FileNotFoundError:
                projects = ()  # no projects/ at all: no project exists, the launch is project-less
            else:
                projects = registry.list_projects_read_only()
            scope = ReadScope.at_launch(projects, self.cwd)
            if mode == "home":
                scope.mode = "home"
            return scope
        except (ProjectRegistryError, OSError, ValueError, StorageFormatError):
            return fallback

    @property
    def launch_scope(self) -> ReadScope:
        scope = self._launch_scope
        if isinstance(scope, _LaunchScopeState):
            raise ProjectRegistryError("cannot establish the serve launch project")
        return scope

    def _new_session_project(
        self, launch: Ready, home_yolo: bool | None | Literal["reload"],
    ):
        discovery = launch.discovery
        repo_root = discovery.primary_root or discovery.cwd
        config = launch.config
        if home_yolo != "reload":
            config = replace(config, yolo=resolve_approval_default(
                home_yolo, self.cli_yolo, config.enforce_approvals,
            ) == "allow")
        registry = self.manager.project_registry
        if registry is not None and config.auto_project:
            try:
                discovery = associate_project_discovery(
                    discovery, registry, create=False
                )
            except (ProjectRegistryError, OSError, ValueError):
                pass
        projection = (
            project_context_projection_for_discovery(discovery, registry)
            if registry is not None and not discovery.registry_busy
            else None
        )
        session_project = projection.session_project if projection is not None else None
        cwd_project = (
            resolve_project_context_from_projects(discovery, projection.projects)
            if projection is not None
            else None
        )
        return discovery, repo_root, config, projection, session_project or cwd_project, cwd_project

    def _prepare_new_session(
        self, launch: Ready, home_yolo: bool | None | Literal["reload"],
    ) -> tuple[object, object, object, object, object, object]:
        discovery, repo_root, config, projection, session_project, cwd_project = (
            self._new_session_project(launch, home_yolo)
        )
        session_cwd = discovery.cwd
        skill_catalog = discover_session_skills(home=self.home, project_dir=repo_root)
        agent_catalog = discover_session_agents(home=self.home, project_dir=repo_root)
        registry = self.manager.project_registry
        context, projection = compose_with_stable_projection(
            registry,
            session_project.project_id if session_project is not None else None,
            projection,
            lambda current_projection: load_project_context(
                cwd=session_cwd,
                project_discovery=discovery,
                zeta_home=self.home,
                catalog=skill_catalog,
                session_project=session_project,
                cwd_project=cwd_project,
                inbox_enabled=config.inbox_enabled,
                registry=self.manager.project_registry_state,
                project_projection=current_projection,
            ),
        )
        if launch.profile_preset is not None:
            context = apply_profile_prompt(context, launch.profile_preset)
        return (
            config,
            skill_catalog,
            agent_catalog,
            context,
            session_project,
            discovery,
        )

    def _prepare_resumed_session(
        self, opened: OpenedSession, session_cwd: Path, prepared_config: ResolvedConfig | None = None,
    ) -> tuple[object, object, object]:
        discovery = discover_project(session_cwd, user_home=login_home())
        repo_root = discovery.primary_root or discovery.cwd
        config = prepared_config or self._config(
            opened.metadata.provider,
            opened.metadata.model,
            project_root=repo_root,
        )
        registry = self.manager.project_registry
        if (
            registry is not None
            and config.auto_project
            and opened.metadata.project_id is None
        ):
            try:
                discovery = associate_project_discovery(
                    discovery, registry, create=False
                )
            except (ProjectRegistryError, OSError, ValueError):
                pass
        projection = (
            registry.project_context_projection(opened.metadata.project_id)
            if registry is not None and not discovery.registry_busy
            else None
        )
        session_project = projection.session_project if projection is not None else None
        cwd_project = (
            resolve_project_context_from_projects(discovery, projection.projects)
            if projection is not None
            else None
        )
        resumed_prompt = resume_prompt(
            opened.metadata,
            manager=self.manager,
            store=opened.store,
            home=self.home,
            repo_root=repo_root,
            project_discovery=discovery,
            inbox_enabled=config.inbox_enabled,
            session_project=session_project,
            cwd_project=cwd_project,
            project_features_enabled=registry is not None,
            registry=self.manager.project_registry_state,
            project_projection=projection,
            capture_home=self.telemetry.capture_home() if self.telemetry is not None else None,
        )
        return config, resumed_prompt, discovery

    async def _session_cwd(self, metadata: SessionMetadata) -> Path:
        session_cwd = Path(metadata.cwd)
        if not await asyncio.to_thread(session_cwd.is_dir):
            raise ValueError(
                f"session working directory no longer exists: {metadata.cwd}"
            )
        return session_cwd

    def prepare_operation_settings(
        self, *, cwd: Path, provider: str | None, model: str | None,
        approval_mode: str | None, budget_limits: BudgetLimits | None,
        home_yolo: bool | None, window_policy: BudgetWindowPolicy | None = None,
        assignment_limit: int | None = None,
        profile: str | None = None, model_class: str | None = None,
    ) -> tuple[PreparedInitialSession, ResolvedConfig]:
        """Resolve the first creator's defaults; never called for a classified retry."""
        launch = self.prepare_session(cwd, provider, model, profile=profile, model_class=model_class)
        if isinstance(launch, NeedsSetup):
            raise SetupRequired(launch)
        prompt_kwargs: dict[str, Any] = {}
        if launch.profile_preset is not None:
            config, skill_catalog, agent_catalog, context, project, discovery = self._prepare_new_session(
                launch, home_yolo,
            )
            prompt_kwargs = {
                "profile": launch.profile_preset.name,
                "system_prompt": context.system_prompt,
                "context_files": tuple(str(path) for path in context.files),
                "skill_catalog": skill_catalog,
                "agent_catalog": agent_catalog,
                "project_memory_offset": context.memory_offset,
                "project_memory_length": context.memory_length,
                "project_memory_digest": context.memory_digest,
                "prompt_recipe": context.prompt_recipe,
                "prompt_components": context.prompt_components,
            }
        else:
            discovery, _, config, _, project, _ = self._new_session_project(launch, home_yolo)
        model = config.model or default_model(config.provider) or "unknown"
        mode = approval_mode or ("allow" if config.yolo and not config.enforce_approvals else "ask")
        budget, pinned, _ = prepare_session_budget(
            self.home, config.openai_endpoints, config.provider, model, override=config.token_budget,
        )
        project = discovery.project or project
        return PreparedInitialSession(
            InitialSessionSettings(
                config.provider, model, str(cwd), mode, budget_limits, window_policy, assignment_limit,
            ),
            project_id=project.project_id if project is not None else None,
            tool_allow=config.tool_allow, tool_deny=config.tool_deny, tool_allow_layers=config.tool_allow_layers,
            compaction_budget=budget, budget_pinned=pinned,
            model_class=launch.session_model_class,
            **prompt_kwargs,
        ), config

    async def resume_operation(
        self, operation: OpenedOperationSession, *, force: bool = False,
        prepared_config: ResolvedConfig | None = None,
    ) -> None:
        """Use the proved store, not a fresh lookup of the deterministic path."""
        if self.opened is not None and self.session_id == operation.generation.session_id:
            if not operation.matches(self.opened):
                raise SessionGenerationChangedError("session operation generation changed; retry")
            if not force:
                return
        opened = operation.take_opened()
        composition = await self._await_setup(
            self._compose_opened(opened, Path(opened.metadata.cwd), prepared_config=prepared_config),
            owned_opened=opened,
        )
        await self._replace(composition)

    async def refresh_home_instruction(self, control: Any) -> HomeInstructionRefreshOutcome:
        """Refresh the active resident session's default prompt from ``$ZETA_HOME/AGENTS.md``."""
        from .protocol import ErrorDescriptor, resource_error

        async with control.idle_state_change(
            busy_error=lambda: resource_error(ErrorDescriptor.HOME_INSTRUCTION_REFRESH_BUSY),
        ):
            state = self._state
            if state is None:
                raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
            loop = state.loop
            metadata = state.opened.metadata
            store = state.opened.store
            repo_root = state.project_dir

            def persist() -> PromptReplaceResult:
                cached_instruction: home_instruction.HomeInstruction | None = None

                def compose(current: SessionMetadata) -> PromptComposition | None:
                    nonlocal cached_instruction
                    if current.prompt_recipe != "default":
                        return None
                    if cached_instruction is None:
                        cached_instruction = home_instruction.read_or_seed_for_composition(
                            self.home
                        )
                    session_cwd = Path(current.cwd)
                    discovery = (
                        state.project_discovery
                        if state.project_discovery is not None
                        else discover_project(session_cwd, user_home=login_home())
                    )
                    skills = discover_session_skills(home=self.home, project_dir=repo_root)
                    agents = discover_session_agents(home=self.home, project_dir=repo_root)
                    registry = self.manager.project_registry
                    projection = (
                        registry.project_context_projection(current.project_id)
                        if registry is not None and not discovery.registry_busy
                        else None
                    )

                    def _compose_once(current_projection):
                        session_project = (
                            current_projection.session_project
                            if current_projection is not None
                            else None
                        )
                        cwd_project = (
                            resolve_project_context_from_projects(
                                discovery, current_projection.projects
                            )
                            if current_projection is not None
                            else None
                        )
                        return compose_project_context(
                            cwd=session_cwd,
                            project_discovery=discovery,
                            zeta_home=self.home,
                            home_identity_text=cached_instruction.text,
                            home_instruction_revision=cached_instruction.revision,
                            catalog=skills,
                            session_project=session_project,
                            cwd_project=cwd_project,
                            inbox_enabled=state.inbox_enabled,
                            registry=self.manager.project_registry_state,
                            project_projection=current_projection,
                        )

                    context, _ = compose_with_stable_projection(
                        registry, current.project_id, projection, _compose_once
                    )
                    if context.prompt_recipe != "default":
                        return None
                    return PromptComposition(
                        system_prompt=context.system_prompt,
                        context_files=tuple(str(path) for path in context.files),
                        skill_catalog=skills,
                        agent_catalog=agents,
                        prompt_recipe=context.prompt_recipe,
                        prompt_components=context.prompt_components,
                        project_memory_offset=context.memory_offset,
                        project_memory_length=context.memory_length,
                        project_memory_digest=context.memory_digest,
                        notices=context.notices,
                        home_instruction_revision=cached_instruction.revision,
                    )

                return self.manager.replace_prompt_composition(metadata, store, compose)

            def record_revision(revision: str) -> None:
                state.home_instruction_revision = revision

            return await loop.refresh_home_instruction(
                persist, on_committed=record_revision
            )

    async def resume_session(
        self, session_id: str, *, force: bool = False, budget_limits: BudgetLimits | None = None,
        window_policy: BudgetWindowPolicy | None = None, assignment_limit: int | None = None,
        role_target: RoleTarget | None = None,
    ) -> SessionMetadata:
        """`role_target` (serve `role_open`) is a foreground role open: it may take the role over."""
        # Serve's role re-host tick leaves a root alone while any pair of this serve opens it.
        self.opening_session_id = session_id
        try:
            return await self._resume_session(
                session_id, force=force, budget_limits=budget_limits, window_policy=window_policy,
                assignment_limit=assignment_limit, role_target=role_target,
            )
        finally:
            self.opening_session_id = None

    async def _resume_session(
        self, session_id: str, *, force: bool, budget_limits: BudgetLimits | None,
        window_policy: BudgetWindowPolicy | None, assignment_limit: int | None, role_target: RoleTarget | None,
    ) -> SessionMetadata:
        if self._state is not None and self._state.session_id == session_id:
            if not force:
                await self._session_cwd(self.metadata)
                return self.metadata
            await self.close()
        metadata = await asyncio.to_thread(self.manager.read_metadata, session_id)
        if metadata.provider == "fake":
            raise ValueError(REMOVED_PROVIDER_ERROR)
        session_cwd = await self._session_cwd(metadata)

        composition = await self._run_setup(
            session_cwd,
            session_id=session_id,
            budget_limits=budget_limits,
            window_policy=window_policy,
            assignment_limit=assignment_limit,
            role_target=role_target,
        )
        await self._replace(
            composition,
            budget_limits=budget_limits,
            window_policy=window_policy,
            assignment_limit=assignment_limit,
        )
        return self.metadata

    @staticmethod
    async def _close_state(state: SessionState) -> None:
        await close_session(state.loop)

    async def _run_setup(
        self,
        session_cwd: Path,
        *,
        session_id: str | None = None,
        budget_limits: BudgetLimits | None = None,
        window_policy: BudgetWindowPolicy | None = None,
        assignment_limit: int | None = None,
        launch: Ready | None = None,
        home_yolo: bool | None | Literal["reload"] = "reload",
        role_target: RoleTarget | None = None,
    ) -> RuntimeComposition:
        if session_id is not None:
            # Any root may be a role root, so the open is joined: a cancel cannot leave a claim behind.
            lifetime = JoinedLifetime()
            opened = await lifetime.join("session open", asyncio.to_thread(
                open_root, self.manager, session_id, foreground=role_target is not None,
                effects=self.manager.watch_effects, homes=self.account_homes, target=role_target,
            ))
            if lifetime.error is not None and opened is not None:
                await lifetime.join("canceled session open close", asyncio.to_thread(close_opened, opened))
            lifetime.finish()
            assert opened is not None
            setup = self._compose_root(opened, session_id, session_cwd, budget_limits, window_policy, assignment_limit)
            if not isinstance(opened, RoleOpenedSession):
                return await self._await_setup(setup, owned_opened=opened)
            # A canceled role setup cannot leave a writer or claim in a reaper.
            composition = await lifetime.join("role setup", setup)
            if lifetime.error is not None and composition is not None:
                await lifetime.join("canceled role setup close", close_session(composition.loop))
            lifetime.finish()
            assert composition is not None
            return composition
        assert launch is not None
        return await self._await_setup(self._compose_new(launch, home_yolo))

    async def _compose_new(self, launch: Ready, home_yolo) -> RuntimeComposition:
        config, skill_catalog, agent_catalog, context, project, discovery = await asyncio.to_thread(
            self._prepare_new_session, launch, home_yolo,
        )
        return await asyncio.to_thread(
            self._compose,
            cwd=launch.discovery.cwd,
            max_turns=self._max_turns,
            config=config,
            provider=config.provider,
            model=config.model,
            project_context=context,
            skill_catalog=skill_catalog,
            agent_catalog=agent_catalog,
            project_id=project.project_id if project is not None else None,
            project_discovery=discovery,
            prepared_account=launch.account,
            profile=launch.profile_preset.name if launch.profile_preset is not None else None,
            session_model_class=launch.session_model_class,
        )

    async def _compose_root(
        self, opened: OpenedSession, session_id: str, session_cwd: Path, budget_limits: BudgetLimits | None,
        window_policy: BudgetWindowPolicy | None, assignment_limit: int | None,
    ) -> RuntimeComposition:
        try:
            if claims_root(session_id):
                # under the opened root's execution lease, before composition
                await asyncio.to_thread(verify_opened_root, home=self.home, session_id=session_id)
            if budget_limits is not None:
                # Check before composition repairs interrupted children or schedules recovery.
                store = opened.store
                candidate = SessionTreeBudget(self.home, session_id, store.execution_lease.epoch)
                current = await candidate.snapshot()
                upgrading = (
                    current is not None
                    and assignment_limit is not None
                    and isinstance(current, BudgetWindowSnapshot)
                    and current.assignments is None
                )
                if current is None:
                    if await asyncio.to_thread(self._budget_recovery_busy, store):
                        raise BudgetEnableBusy("session tree is not idle")
                else:
                    compare_budget_config(
                        current, budget_limits, window_policy,
                        assignment_limit=assignment_limit, allow_resident_upgrade=upgrading,
                    )
                    if upgrading and await asyncio.to_thread(self._budget_recovery_busy, store):
                        raise BudgetEnableBusy("session tree is not idle")
        except BaseException:
            await asyncio.to_thread(close_opened, opened)
            raise
        return await self._compose_opened(opened, session_cwd)

    async def _compose_opened(
        self, opened: OpenedSession, session_cwd: Path, *, prepared_config: ResolvedConfig | None = None,
    ) -> RuntimeComposition:
        try:
            prepare = self._prepare_resumed_session
            if prepared_config is not None:
                prepare = partial(prepare, prepared_config=prepared_config)
            config, resumed_prompt, discovery = await asyncio.to_thread(prepare, opened, session_cwd)
            return await asyncio.to_thread(
                self._compose,
                cwd=session_cwd,
                max_turns=self._max_turns,
                config=config,
                provider=opened.metadata.provider,
                model=opened.metadata.model,
                project_context=resumed_prompt.context,
                skill_catalog=resumed_prompt.skill_catalog,
                agent_catalog=resumed_prompt.agent_catalog,
                opened=opened,
                project_id=opened.metadata.project_id,
                project_discovery=discovery,
            )
        except BaseException:
            await asyncio.to_thread(close_opened, opened)
            raise

    async def _await_setup(
        self, call: Coroutine[Any, Any, RuntimeComposition], *, owned_opened: OpenedSession | None = None,
    ) -> RuntimeComposition:
        try:
            setup_task = asyncio.create_task(call)
        except BaseException:
            call.close()
            if owned_opened is not None:
                await run_must_complete_thread_call(owned_opened.store.close)
            raise
        try:
            return await asyncio.shield(setup_task)
        except asyncio.CancelledError:
            # The reaper owns the setup from here; it closes the store once
            # setup ends, so this cancel returns without waiting on it.
            reaper = asyncio.create_task(self._reap_setup(setup_task))
            self._setup_reapers.add(reaper)
            reaper.add_done_callback(self._setup_reapers.discard)
            raise

    @staticmethod
    def _budget_recovery_busy(store) -> bool:
        return bool(store.agent_children() or store.pending_approval_page_now(limit=1).items)

    async def _reap_setup(self, setup_task: asyncio.Task[RuntimeComposition]) -> None:
        try:
            composition = await setup_task
        except BaseException as exc:  # noqa: BLE001
            logger.warning("abandoned session setup failed: %s", exc)
        else:
            try:
                await self._close_state(SessionState.from_composition(composition))
            except BaseException:
                logger.exception("abandoned session setup cleanup failed")
            else:
                logger.info("canceled session setup was cleaned up")

    def set_session_changed_sink(self, sink: Callable[[], None] | None) -> None:
        self._session_changed_sink = sink

    def _set_state(self, state: SessionState | None) -> None:
        self._state = state
        if self._session_changed_sink is not None:
            self._session_changed_sink()

    async def close(self) -> None:
        state = self._state
        if state is not None:
            await self._close_active_state(state)
        await self._wait_for_setup_reapers()

    async def _close_active_state(self, state: SessionState) -> None:
        background_tasks = state.loop.tool_registry.background_tasks
        failure_generation = background_tasks.close_failure_generation()
        close_task = asyncio.create_task(self._close_state(state))
        cancelled = False
        try:
            try:
                await asyncio.shield(close_task)
            except asyncio.CancelledError:
                cancelled = True
                await close_task
        except BaseException:
            self._release_state_without_close_failure(
                state, background_tasks, failure_generation
            )
            raise
        if cancelled:
            self._release_state_without_close_failure(
                state, background_tasks, failure_generation
            )
            raise asyncio.CancelledError
        if self._state is state:
            self._set_state(None)

    def _release_state_without_close_failure(
        self, state: SessionState, background_tasks: Any, failure_generation: int
    ) -> None:
        if (
            background_tasks.close_failure_generation() == failure_generation
            and self._state is state
        ):
            self._set_state(None)

    async def _wait_for_setup_reapers(self) -> None:
        if not self._setup_reapers:
            return
        pending = asyncio.gather(*self._setup_reapers)
        try:
            await asyncio.wait_for(
                asyncio.shield(pending), _SETUP_SHUTDOWN_WAIT_SECONDS
            )
        except TimeoutError:
            logger.error(
                "%d abandoned session setup task(s) still running at shutdown",
                len(self._setup_reapers),
            )

    @contextmanager
    def before_activate(self, bind: Callable[[], None]) -> Iterator[None]:
        previous, self._before_activate = self._before_activate, bind
        try:
            yield
        finally:
            self._before_activate = previous

    async def _replace(
        self, composition: RuntimeComposition, *, budget_limits: BudgetLimits | None = None,
        window_policy: BudgetWindowPolicy | None = None, assignment_limit: int | None = None,
    ) -> None:
        state = SessionState.from_composition(composition)
        try:
            if budget_limits is not None:
                await state.loop.configure_session_tree_budget(
                    budget_limits, window_policy=window_policy, assignment_limit=assignment_limit,
                )
            else:
                await state.loop.prepare_session_tree_budget()
            await self.close()
            self._set_state(state)
            self.attachment_generation += 1
            if self._approval_control_binder is not None:
                self._approval_control_binder(state.policy)
            self._bind_background_event_sink(state)
            state.loop.role_host = getattr(self, "role_host", None)
            if self._before_activate is not None:
                self._before_activate()
            await state.loop.activate()
            if self._require_tools:
                await state.loop.ensure_mcp_servers()
                state.loop.require_allowed_tools()
        except BaseException as exc:
            if self._state is state:
                self._set_state(None)
            if isinstance(state.opened, RoleOpenedSession):
                lifetime = JoinedLifetime()
                lifetime.record("role activation", exc)
                await lifetime.join("failed role activation close", self._close_state(state))
                lifetime.finish()
            await self._close_state(state)
            raise

    def _bind_background_event_sink(self, state: SessionState) -> None:
        run_work_sink = self._run_work_event_sink
        registry = state.loop.tool_registry.background_tasks
        if run_work_sink is None:
            registry.set_notice_sink(None)
            registry.set_committed_transition_sink(None)
            state.opened.store.set_todo_change_sink(None)
        else:
            session_id = state.session_id
            def task_changed(notice: object) -> None:
                if not isinstance(notice, BackgroundTaskNotice):
                    return
                task = next((item for item in registry.snapshot() if item.task_id == notice.task_id), None)
                if task is not None:
                    run_work_sink(
                        session_id,
                        EventDescriptor.BACKGROUND_TASK_UPDATED,
                        {"task": background_task_row(task, phase=notice.phase)},
                    )
            registry.set_notice_sink(task_changed)

            def committed_task_changed(notice: BackgroundTaskNotice) -> None:
                task = next((item for item in registry.snapshot() if item.task_id == notice.task_id), None)
                if task is not None:
                    run_work_sink(
                        session_id,
                        EventDescriptor.BACKGROUND_TASK_UPDATED,
                        {"task": background_task_row(task, phase=notice.phase)},
                    )

            registry.set_committed_transition_sink(committed_task_changed)
            state.opened.store.set_todo_change_sink(
                lambda todo: run_work_sink(session_id, EventDescriptor.TODO_UPDATED, {"todo": [dict(item) for item in todo]})
            )
        registry.set_exit_delivery_settled_sink(self._work_changed_sink)
        state.loop.work_changed_sink = self._work_changed_sink
        sink = self._background_event_sink
        wake_sink = self._background_wake_sink
        if sink is None:
            state.loop.set_background_event_sink(None)
        else:
            session_id = state.session_id
            state.loop.set_background_event_sink(lambda event: sink(session_id, event))
        memory_sink = self._memory_notice_sink
        state.loop.set_mcp_notice_sink(
            None
            if memory_sink is None
            else lambda message: memory_sink(state.session_id, message)
        )
        reconciler = state.loop.memory_reconciler
        if reconciler is not None:
            reconciler.notice = (
                None
                if memory_sink is None
                else lambda message: memory_sink(state.session_id, message)
            )
        if wake_sink is None:
            state.loop.set_background_wake_callback(None)
        else:
            session_id = state.session_id
            state.loop.set_background_wake_callback(lambda: wake_sink(session_id))

    def _compose(
        self, *, cwd: Path, project_id: str | None, **kwargs: object
    ) -> RuntimeComposition:
        metadata = (
            kwargs["opened"].metadata
            if isinstance(kwargs.get("opened"), OpenedSession)
            else None
        )

        def persist_plan_mode(enabled: bool) -> asyncio.Task[None] | None:
            if metadata is None:
                return None
            try:
                event_loop = asyncio.get_running_loop()
            except RuntimeError:
                self.manager.record_plan_mode(metadata, enabled=enabled)
                return None
            return event_loop.create_task(
                persist_metadata_change(
                    self.manager,
                    metadata,
                    lambda candidate: self.manager.record_plan_mode(
                        candidate, enabled=enabled
                    ),
                )
            )

        composition = compose_runtime(
            home=self.home,
            cwd=cwd,
            manager=self.manager,
            backend_builder=self._build_backend,
            account_homes=self.account_homes,
            auto_project=False,
            durable_relay=True,
            project_id=project_id,
            on_plan_mode_change=persist_plan_mode,
            telemetry=self.telemetry,
            require_selected_account=self.requires_account,
            **kwargs,
        )
        metadata = composition.opened.metadata
        return composition

    def _build_backend(
        self,
        provider: str,
        model: str | None,
        home: Path,
        *,
        stall_seconds: float | None = None,
        stall_retries: int | None = None,
        require_credentials: bool = False,
        ollama_base_url: str | None = None,
        token_budget: int | None = None,
        account: AccountId | None = None,
        account_runtime: AccountHome | None = None,
        use_backend_factory: bool = True,
    ) -> tuple[CompletionBackend, str]:
        if use_backend_factory and self.backend_factory is not None:
            return self.backend_factory(provider, model, home)
        if self._test_scripted_provider:
            selected = model or default_model(provider)
            if selected is None:
                raise ValueError(f"no default model for provider {provider!r}")
            return _TestScriptedBackend(selected), selected
        kwargs: dict[str, object] = {
            "stall_seconds": stall_seconds,
            "stall_retries": stall_retries,
            "require_credentials": require_credentials,
            "token_budget": token_budget,
        }
        if account is not None:
            kwargs["account"] = account
        if ollama_base_url is not None:
            kwargs["ollama_base_url"] = ollama_base_url
        if account_provider(provider) is not None and not api_key_mode(provider):
            kwargs["account_runtime"] = (
                account_runtime if account_runtime is not None
                else self.account_homes.open(account_home(home))
            )
        return default_backend(provider, model, home, **kwargs)

    def _config(
        self,
        provider: str | None,
        model: str | None,
        *,
        project_root: Path | None = None,
    ):
        project_dir = (project_root if project_root is not None else self.cwd) / ".zeta"
        settings = load_settings(home=self.home, project_dir=project_dir)
        return resolve_settings(
            replace(settings.settings, enforce_approvals=self.enforce_approvals),
            cli_provider=provider if provider is not None else self._server_provider,
            cli_model=model if model is not None else self._server_model,
            cli_yolo=self.cli_yolo,
            cli_token_budget=None,
            cli_tools=self._server_tools,
            cli_disallowed_tools=self._server_disallowed_tools,
            cli_allow_hooks=self._allow_hooks,
            cli_auto_memory=self._auto_memory,
        )


__all__ = ["BackendFactory", "ServerRuntime", "SessionState", "default_backend"]
