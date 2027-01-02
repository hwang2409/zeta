"""Composition-root helpers for the TUI, extracted from ``tui/app.py`` to keep
that module under the per-file line cap (see tests/test_module_limits.py)."""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from shutil import get_terminal_size
from typing import TYPE_CHECKING, Any

from rich.text import Text

from .._unix_permissions import private_temp_parent
from ..accounts import AccountId, AccountStore
from ..accounts.home import AccountHome, AccountHomes
from ..config.settings import SettingsError, load_settings
from ..core import session as session_paths
from ..core.project_context import (
    PromptArgumentError,
    associate_project_discovery,
    discover_project,
    load_project_context,
    project_context_projection_for_discovery,
    resolve_project_context,
    resolve_project_context_from_projects,
    resolve_prompt_argument,
)
from ..core.resume_candidates import project_filter, read_projects, resume_candidates
from ..core.session import (
    OpenedSession,
    SessionError,
    SessionManager,
    SessionMetadata,
    SessionPreview,
    account_home,
    env_home,
    format_relative_age,
    persist_metadata_change,
)
from ..durable_roles import RoleError
from ..durable_roles.host import open_root, role_target, unhosted_role_notices
from ..first_run import LaunchInput, NeedsSetup, Ready, Resume, SetupRequired, check
from ..models.catalog import REMOVED_PROVIDER_ERROR
from ..project_context.projection import compose_with_stable_projection
from ..protocol.types import CompletionBackend, StreamEvent, StreamEventType
from ..providers.factory import build_backend as build_network_backend
from ..runtime import compose_runtime
from ..runtime.backend_state import PreparedBackendState, prepare_session_budget
from ..runtime.project_registry_state import load_project_registry
from ..runtime.prompt_resume import resume_prompt
from ..runtime.role_resume import close_opened
from ..runtime.root_profile import RootProfileError, apply_profile_prompt
from ..runtime.update_notice import subscribe_tui_update_notice
from ..skills import (
    discover_session_skills,
)
from ..skills.agent_catalog import discover_session_agents
from ..storage_format import storage_upgrade
from ..telemetry import Telemetry, TelemetryError
from ..tools._shared.process import (
    BackgroundTaskNotice,
    BackgroundTaskShutdownNotice,
)
from ..tools.code._guest import missing_runtime_notice
from ..upgrade.hooks import tui_root_opening
from ..upgrade.reopen import verify_opened_root
from ..watch.host_authority import DeploymentGate, host_watch_effects, host_watch_notice
from . import early_keys
from . import theme as _theme
from .key_bindings import KeybindingError, resolve_keybindings
from .layout import content_width, resume_picker_line
from .render import render_event
from .runtime.resume_choices import ResumeChoices

if TYPE_CHECKING:
    from .app import TUIApp

RECENT_SESSION_LIMIT = 20


class _SessionRecency:
    """Coalesce best-effort recency writes onto one daemon worker."""

    def __init__(
        self,
        manager: SessionManager,
        metadata: SessionMetadata,
    ) -> None:
        self._manager = manager
        self._session_id = metadata.session_id
        self._execution_lease = metadata._execution_lease
        self._dirty = False
        self._task: asyncio.Task[None] | None = None

    def refresh(self) -> None:
        self._dirty = True
        self._start()

    async def flush(self) -> None:
        running = (
            self._task if self._task is not None and not self._task.done() else None
        )
        try:
            async with asyncio.timeout(0.5):
                self._start()
                if self._task is not None:
                    await asyncio.shield(self._task)
                if running is not None and self._dirty:
                    self._start()
                    if self._task is not None:
                        await asyncio.shield(self._task)
        except TimeoutError:
            if self._task is not None:
                self._task.cancel()

    def _start(self) -> None:
        if self._task is None or self._task.done():
            if self._task is not None:
                self._task.result()
            if self._dirty:
                self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while self._dirty:
            self._dirty = False
            if not await self._attempt():
                self._dirty = True
                return

    async def _attempt(self) -> bool:
        loop = asyncio.get_running_loop()
        completed: asyncio.Future[bool] = loop.create_future()

        def finish(result: bool | BaseException) -> None:
            if completed.done():
                return
            if isinstance(result, BaseException):
                completed.set_exception(result)
            else:
                completed.set_result(result)

        def run() -> None:
            try:
                result: bool | BaseException = self._manager.refresh_recency(
                    self._session_id, self._execution_lease
                )
            except BaseException as exc:  # noqa: BLE001 - return worker failure
                result = exc
            try:
                loop.call_soon_threadsafe(finish, result)
            except RuntimeError:
                pass

        threading.Thread(target=run, name="zeta-recency", daemon=True).start()
        return await completed


def background_notice(
    app: Any,
    notice: BackgroundTaskNotice | BackgroundTaskShutdownNotice | str,
) -> None:
    """Print only lifecycle notices that have no canonical TUI receipt."""

    message: str | None
    if isinstance(notice, BackgroundTaskNotice):
        # Starts have a tool card and natural exits have a durable notification.
        # Kills keep the cause in the tool card but also need the lifecycle notice.
        message = notice.message if notice.phase == "task_kill" else None
    elif isinstance(notice, BackgroundTaskShutdownNotice) and notice.tasks:
        # Shutdown task exits and macro cancellations have durable receipts.
        message = None
    else:
        message = notice.message if not isinstance(notice, str) else notice
    if message is not None:
        try:
            app._print_notice(Text(message, style=_theme.DIM), blank_before=None)
            app._invalidate_background_prompt()
        except (ValueError, BrokenPipeError, OSError):
            pass


def surface_shutdown_notifications(app: Any, pending_before: set[str]) -> None:
    """Best-effort print newly canceled macro receipts without consuming them."""

    for entry in app.loop.store.agent_notifications():
        if (
            entry.id in pending_before
            or app.loop.store.is_agent_notification_presented_to_tui(entry.id)
            or entry.data.get("background_owner") != "background_macro"
            or entry.data.get("status") != "canceled"
            or entry.data.get("background_phase") != "session_shutdown"
        ):
            continue
        data = dict(entry.data)
        try:
            app._print_unit(
                render_event(
                    StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=data)
                ),
                blank_before=True,
            )
        except (ValueError, BrokenPipeError, OSError):
            continue
        app.loop.store.mark_agent_notification_presented_to_tui(entry.id)


def build_backend(
    provider: str,
    model: str | None,
    *,
    home: str | Path | None = None,
    stall_seconds: float | None = None,
    stall_retries: int | None = None,
    require_credentials: bool = False,
    ollama_base_url: str | None = None,
    token_budget: int | None = None,
    account: AccountId | None = None,
    account_runtime: AccountHome | None = None,
) -> tuple[CompletionBackend, str]:
    """Build the selected network provider."""

    return build_network_backend(
        provider,
        model,
        home=home,
        stall_seconds=stall_seconds,
        stall_retries=stall_retries,
        require_credentials=require_credentials,
        ollama_base_url=ollama_base_url,
        token_budget=token_budget,
        account=account,
        account_runtime=account_runtime,
    )


def format_picker_row(index: int, preview: SessionPreview) -> str:
    """Render one picker row with age, id, optional name, and preview."""

    age = format_relative_age(preview.updated_at).rjust(8)
    label = f" [{preview.name}]" if preview.name else ""
    usage = ""
    if preview.in_use:
        usage = (
            f" [in use, pid {preview.owner_pid}]" if preview.owner_pid else " [in use]"
        )
    text = preview.preview or "(no user message)"
    return f"{index}. {age}  {preview.session_id[:8]}{label}{usage}  {text}"


def create_app(
    args: argparse.Namespace, *, account_homes: AccountHomes | None = None,
    guide: Callable[[LaunchInput, NeedsSetup], Ready] | None = None,
    before_writers: Callable[[Path], None] | None = None,
) -> TUIApp:
    home = env_home()
    launch = LaunchInput(
        home=home, account_home=account_home(home), cwd=Path.cwd(), user_home=session_paths.login_home(),
        cli_provider=getattr(args, "provider", None), cli_model=getattr(args, "model", None),
        cli_profile=getattr(args, "profile", None), cli_model_class=getattr(args, "model_class", None),
        cli_yolo=getattr(args, "yolo", None), cli_token_budget=getattr(args, "token_budget", None),
        cli_tools=getattr(args, "tools", None), cli_disallowed_tools=getattr(args, "disallowed_tools", None),
        cli_allow_hooks=getattr(args, "allow_hooks", None), cli_auto_memory=getattr(args, "auto_memory", None),
        force_provider=getattr(args, "force_provider", False),
    )
    resuming = getattr(args, "continue_session", False) or getattr(args, "resume", None) is not None
    ready = None if resuming else _ready(launch, guide)
    if before_writers is not None:
        before_writers(home)
    account_warnings = AccountStore(launch.account_home).migrate()
    ephemeral = bool(getattr(args, "no_session", False))
    ephemeral_root: Path | None = None
    if ephemeral:
        import tempfile

        ephemeral_root = Path(tempfile.mkdtemp(prefix="zeta-ephemeral-", dir=private_temp_parent()))
    try:
        with ExitStack() as cleanup:
            app = _create_app_with_root(
                args, launch, ready, guide, ephemeral_root, cleanup, account_warnings, account_homes,
            )
            cleanup.pop_all()
            return app
    except BaseException:
        if ephemeral_root is not None:
            import shutil

            shutil.rmtree(ephemeral_root, ignore_errors=True)
        raise


def _open_root(
    manager: SessionManager, root_id: str, foreground: bool, homes: AccountHomes | None,
) -> OpenedSession:
    try:
        return open_root(manager, root_id, foreground=foreground, effects=manager.watch_effects, homes=homes)
    except RoleError as exc:
        raise SessionError(str(exc)) from None


def _open_role_root(
    manager: SessionManager, args: argparse.Namespace, cwd: Path, foreground: bool, homes: AccountHomes | None,
) -> OpenedSession:
    """`zeta --role <name or id> [--new]`: the role's project comes from this directory."""
    registry = manager.project_registry
    if registry is None:
        raise SessionError("--role needs the project registry")
    try:
        project = resolve_project_context(discover_project(str(cwd), user_home=manager.user_home), registry)
        if project is None:
            raise SessionError("--role needs a registered project in this directory")
        target = role_target(
            manager, project.project_id, args.role, new=bool(getattr(args, "new", False)), cwd=str(cwd),
            launch=(getattr(args, "provider", None), getattr(args, "model", None)),
        )
        return open_root(
            manager, target.root_id, foreground=foreground, effects=manager.watch_effects, homes=homes, target=target,
        )
    except RoleError as exc:
        raise SessionError(str(exc)) from None


def _role_notices(manager: SessionManager, opened: OpenedSession | None, project_id: str | None) -> tuple[str, ...]:
    took_over = getattr(opened, "took_over", None)
    record = getattr(opened, "record", None)
    own = (took_over.notice(record.label),) if took_over is not None and record is not None else ()
    root = opened.metadata.session_id if opened is not None else None
    return own + unhosted_role_notices(manager, project_id, root)


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _ready(launch: LaunchInput, guide: Callable[[LaunchInput, NeedsSetup], Ready] | None) -> Ready:
    try:
        result = check(launch)
        if isinstance(result, Ready):
            return result
        if guide is not None:
            return guide(launch, result)
        raise SetupRequired(result)
    except (SettingsError, RootProfileError) as exc:
        raise SessionError(str(exc)) from exc


def _create_app_with_root(
    args: argparse.Namespace,
    launch: LaunchInput,
    ready: Ready | None,
    guide: Callable[[LaunchInput, NeedsSetup], Ready] | None,
    ephemeral_root: Path | None,
    cleanup: ExitStack,
    account_warnings: Sequence[str] = (),
    account_homes: AccountHomes | None = None,
) -> TUIApp:
    # Resolve TUIApp and build_backend lazily to avoid a circular import with
    # ``zeta.tui.app`` (and preserve ``zeta.tui.app.build_backend`` patches).
    from . import app as _app

    home = launch.home
    ephemeral = ephemeral_root is not None
    runtime_home = ephemeral_root if ephemeral else home
    assert runtime_home is not None
    registry_state = load_project_registry(runtime_home / "projects")
    manager = SessionManager(
        runtime_home,
        user_home=launch.user_home,
        project_registry_state=registry_state,
        owner_surface="headless"
        if getattr(args, "prompt", None) is not None
        else "tui",
    )
    opened = None
    try:
        system_prompt_override = resolve_prompt_argument(
            getattr(args, "system_prompt", None)
        )
        system_prompt_append = resolve_prompt_argument(
            getattr(args, "append_system_prompt", None)
        )
    except PromptArgumentError as exc:
        raise SessionError(str(exc)) from exc
    invocation_cwd = launch.cwd
    continue_session = getattr(args, "continue_session", False)
    resume_id = getattr(args, "resume", None)
    resuming = continue_session or resume_id is not None
    explicit_resume = resume_id is not None
    role_id = getattr(args, "role", None)
    headless = getattr(args, "prompt", None) is not None
    # Only an interactive TUI takes a role over; `zeta -p` reports the holder.
    foreground = not headless
    if resuming or role_id is not None:
        # Watch authority is home-level; a role root's open needs it before the claim.
        watch_gate = DeploymentGate.tui(runtime_home, interactive=not headless and _interactive())
        try:
            home_settings = load_settings(home=runtime_home).settings
        except SettingsError as exc:
            raise SessionError(str(exc)) from exc
        manager.watch_effects = host_watch_effects(home_settings, watch_gate)
    if role_id is not None:
        if ephemeral:
            raise SessionError("--role cannot run with --no-session")
        opened = _open_role_root(manager, args, invocation_cwd, foreground, account_homes)
        cleanup.callback(close_opened, opened)
        resume_id = opened.metadata.session_id
        resuming = explicit_resume = True
    if role_id is None and resuming:
        if resume_id == "":
            if guide is None:
                raise SessionError("--resume requires a session ID without a terminal")
            previews = manager.list_session_previews(limit=RECENT_SESSION_LIMIT)
            if not previews:
                raise SessionError("no prior zeta session found")
            width = content_width(get_terminal_size(fallback=(80, 24)).columns)
            print(resume_picker_line("recent zeta sessions:", width))
            for index, preview in enumerate(previews, start=1):
                print(resume_picker_line(format_picker_row(index, preview), width))
            try:
                with early_keys.cooked():
                    choice = input(
                        resume_picker_line("select a session:", width - 1) + " "
                    ).strip()
                selected = int(choice)
                if not 1 <= selected <= len(previews):
                    raise ValueError("selection out of range")
                resume_id = previews[selected - 1].session_id
            except (EOFError, ValueError) as exc:
                raise SessionError("invalid resume session selection") from exc
        if resume_id is not None:
            resume_id = manager.resolve_id(resume_id, min_prefix_length=4)
            with tui_root_opening(runtime_home, resume_id):
                opened = _open_root(manager, resume_id, foreground, account_homes)
                cleanup.callback(close_opened, opened)
                # under the opened root's execution lease, before composition
                verify_opened_root(home=runtime_home, session_id=resume_id)
        else:
            resume_id = manager.find_most_recent(cwd=invocation_cwd).session_id
            opened = _open_root(manager, resume_id, foreground, account_homes)
            cleanup.callback(close_opened, opened)
    if resuming:
        metadata = opened.metadata
        if metadata.provider == "fake":
            raise SessionError(REMOVED_PROVIDER_ERROR)
        ready = _ready(replace(launch, resume=Resume(
            cwd=Path(metadata.cwd), provider=metadata.provider, model=metadata.model,
            explicit=explicit_resume, selected_accounts=metadata.selected_accounts,
        )), guide)
    assert ready is not None
    discovery, loaded_settings, config = ready.discovery, ready.loaded_settings, ready.config
    watch_gate = DeploymentGate.tui(runtime_home, interactive=not headless and _interactive())
    manager.watch_effects = host_watch_effects(loaded_settings.settings, watch_gate)
    watch_notice = host_watch_notice(loaded_settings.settings, watch_gate)
    effective_cwd = discovery.cwd
    repo_root = discovery.primary_root or discovery.cwd
    project_dir = (invocation_cwd if explicit_resume else repo_root) / ".zeta"
    cli_yolo = launch.cli_yolo
    try:
        telemetry = Telemetry.configure(config, home)
    except TelemetryError as exc:
        raise SessionError(str(exc)) from None
    # the app owns it after a successful start; until then this startup cleanup does
    cleanup.callback(telemetry.shutdown)
    registry = manager.project_registry
    projection = None
    if registry is not None:
        if resuming:
            projection = registry.project_context_projection(metadata.project_id)
        else:
            projection = project_context_projection_for_discovery(discovery, registry)
            if (
                projection.session_project is None
                and (projection.health is None or not registry.root.exists())
                and config.auto_project
                and not ephemeral
                and manager.project_registry_unavailable is None
            ):
                discovery = associate_project_discovery(discovery, registry)
                if discovery.project is not None:
                    projection = registry.project_context_projection(
                        discovery.project.project_id
                    )
    cwd_project = (
        resolve_project_context_from_projects(discovery, projection.projects)
        if projection is not None
        else None
    )
    session_project = projection.session_project if projection is not None else None
    if not resuming and session_project is not None:
        discovery = replace(discovery, project=session_project)
    if not resuming and session_project is None and cwd_project is not None:
        session_project = cwd_project
        discovery = replace(discovery, project=cwd_project)
    provider, model = config.provider, config.model
    if resuming:
        # Explicit --system-prompt / --append-system-prompt on resume WINS
        # over the snapshot: rebuild the context from the flags, overwrite
        # the snapshot, and warn that the prompt cache will rebuild. The
        # ~/.zeta/SYSTEM.md file path stays snapshot-first — only the
        # CLI-flag path (values non-None here) triggers overwrite.
        override_on_resume = (
            system_prompt_override is not None or system_prompt_append is not None
        )
        resumed_prompt = resume_prompt(
            metadata,
            manager=manager,
            store=opened.store,
            home=home,
            repo_root=repo_root,
            project_discovery=discovery,
            inbox_enabled=config.inbox_enabled,
            session_project=session_project,
            cwd_project=cwd_project,
            system_override=system_prompt_override,
            system_append=system_prompt_append,
            context_loader=load_project_context,
            project_features_enabled=registry is not None,
            registry=manager.project_registry_state,
            project_projection=projection,
            capture_home=telemetry.capture_home() if telemetry is not None else None,
        )
        project_context = resumed_prompt.context
        skill_catalog = resumed_prompt.skill_catalog
        agent_catalog = resumed_prompt.agent_catalog
        if override_on_resume:
            manager.touch(metadata)
    else:
        skill_catalog = discover_session_skills(home=home, project_dir=repo_root)
        agent_catalog = discover_session_agents(home=home, project_dir=repo_root)
        project_context, projection = compose_with_stable_projection(
            registry,
            session_project.project_id if session_project is not None else None,
            projection,
            lambda current_projection: load_project_context(
                cwd=effective_cwd,
                project_discovery=discovery,
                zeta_home=home,
                system_override=system_prompt_override,
                system_append=system_prompt_append,
                catalog=skill_catalog,
                session_project=session_project,
                cwd_project=cwd_project,
                inbox_enabled=config.inbox_enabled,
                registry=manager.project_registry_state,
                project_projection=current_projection,
            ),
        )
        if ready.profile_preset is not None:
            project_context = apply_profile_prompt(project_context, ready.profile_preset)
    recency: _SessionRecency | None = None
    pending_override = None
    # the stored model at startup: a model the session moved to since then stands over the override
    startup_model: str | None = None
    if resuming and ready.provider_model_override:
        startup_model = metadata.model
        pending_override = (
            provider if provider != metadata.provider else None,
            model if model != metadata.model else None,
        )

    async def completion_success() -> None:
        nonlocal pending_override
        if pending_override is not None:
            selected_provider = pending_override[0] or metadata.provider
            selected_model = pending_override[1] or metadata.model
            # a root failover that switched model since startup stands over the override; the stored model
            # is the proof, so a cancel inside the switch commit (metadata moved, error raised) counts too
            if loop.account_context.metadata.model == startup_model:

                def prepare(current: SessionMetadata) -> SessionMetadata:
                    return manager._apply_session_settings(
                        current,
                        model=selected_model,
                        approval_mode=current.approval_mode
                        or approval_policy.default.value,
                        budget=loop.context_assembler.token_budget,
                        provider=selected_provider,
                        model_fallback=current.model_fallback,
                    )

                authoritative = await loop.account_context.switch_model(
                    loop, prepare=prepare, build_backend=lambda _current: None
                )
                if (
                    authoritative.provider != selected_provider
                    or authoritative.model != selected_model
                ):
                    raise OSError("session override was not persisted")
            pending_override = None
        if recency is not None:
            recency.refresh()

    async def model_changed(model_name: str) -> SessionMetadata:
        nonlocal pending_override
        context = loop.account_context
        openai_metadata = None
        previous_model = metadata.model
        previous_metadata = loop.openai_metadata
        # /model stays on the session's provider, which a root failover to another provider moves
        session_provider = context.metadata.provider

        def prepare(current: SessionMetadata) -> SessionMetadata:
            nonlocal openai_metadata
            budget, _, openai_metadata = prepare_session_budget(
                home, config.openai_endpoints, session_provider, model_name,
                stored_budget=current.compaction_budget, stored_pin=current.budget_pinned,
            )
            return manager._apply_session_settings(
                current,
                model=model_name,
                approval_mode=current.approval_mode or approval_policy.default.value,
                budget=budget,
                provider=session_provider,
                model_fallback=current.model_fallback,
            )

        def prepare_backend(current: SessionMetadata) -> CompletionBackend | PreparedBackendState:
            backend, _ = _app.build_backend(
                current.provider,
                current.model,
                home=home,
                stall_seconds=config.stream_stall_seconds,
                stall_retries=config.stream_stall_retries,
                token_budget=current.compaction_budget,
                account=context.selected_account(current),
                account_runtime=context.account_runtime,
            )
            snapshot = (
                openai_metadata if current.model == model_name else previous_metadata
                if current.model == previous_model else None
            )
            if snapshot is not None:
                return PreparedBackendState(backend, current.compaction_budget, snapshot)
            return backend

        authoritative = await context.switch_model(
            loop, prepare=prepare, build_backend=prepare_backend
        )
        if authoritative.provider != session_provider or authoritative.model != model_name:
            raise OSError("session model was not persisted")
        pending_override = None
        return authoritative

    async def persist_budget(budget: int) -> None:
        await persist_metadata_change(
            manager,
            metadata,
            lambda candidate: manager.record_budget(
                candidate, budget=budget, pinned=False
            ),
        )

    async def persist_vim_mode(enabled: bool) -> None:
        await persist_metadata_change(
            manager,
            metadata,
            lambda candidate: manager.record_vim_mode(candidate, enabled=enabled),
        )

    async def persist_name(label: str) -> None:
        await persist_metadata_change(
            manager,
            metadata,
            lambda candidate: manager.record_name(candidate, name=label),
        )

    def plan_mode_changed(enabled: bool) -> asyncio.Task[None] | None:
        try:
            event_loop = asyncio.get_running_loop()
        except RuntimeError:
            manager.record_plan_mode(metadata, enabled=enabled)
            return None
        return event_loop.create_task(
            persist_metadata_change(
                manager,
                metadata,
                lambda candidate: manager.record_plan_mode(candidate, enabled=enabled),
            )
        )

    max_turns_override = getattr(args, "max_turns", None)
    composition = compose_runtime(
        home=home,
        cwd=effective_cwd,
        manager=manager,
        config=config,
        provider=provider,
        model=model,
        project_context=project_context,
        backend_builder=_app.build_backend,
        account_homes=account_homes,
        opened=opened,
        on_completion_success=completion_success,
        on_plan_mode_change=plan_mode_changed,
        max_turns=max_turns_override,
        skill_catalog=skill_catalog,
        agent_catalog=agent_catalog,
        auto_project=not ephemeral,
        project_discovery=discovery,
        telemetry=telemetry,
        profile=(
            ready.profile_preset.name
            if not resuming and ready.profile_preset is not None
            else None
        ),
        session_model_class=None if resuming else ready.session_model_class,
    )
    if opened is None:
        cleanup.enter_context(composition.opened.store)
    opened = composition.opened
    metadata = opened.metadata
    recency = _SessionRecency(manager, metadata)
    loop = composition.loop
    cleanup.callback(loop.tool_registry.background_tasks.release_directory)
    approval_policy = composition.policy
    selected_model = composition.model
    external_tools = composition.external_tools
    budget_pinned = composition.budget_pinned
    theme_notices = _apply_startup_theme(config.theme, home)
    _validate_keybindings(config.keybindings)
    project_registry_notice = (
        (
            (
                "project memory and inbox are off for this session: the project registry "
                "was busy; restart to retry"
            ),
        )
        if composition.project_registry_busy
        else ()
    )
    startup_notices = (
        tuple(loaded_settings.notices)
        + project_context.notices
        + project_registry_notice
        + external_tools.notices
        + theme_notices
        + tuple(filter(None, (missing_runtime_notice(), watch_notice)))
        + _role_notices(manager, opened, metadata.project_id if resuming else (
            session_project.project_id if session_project is not None else None
        ))
    )
    startup_warnings = (
        tuple(loaded_settings.warnings) + external_tools.warnings + account_warnings
    )
    upgrade = storage_upgrade(manager.observed_storage_epoch)
    if upgrade is not None:
        startup_warnings = (upgrade.notice(), *startup_warnings)
    if manager.project_registry_unavailable is not None:
        startup_warnings = (
            manager.project_registry_unavailable.warning,
            *startup_warnings,
        )
    if ephemeral:
        startup_warnings = (
            "ephemeral session: nothing will be persisted",
            *startup_warnings,
        )
    startup_alerts: tuple[str, ...] = ()
    if resuming and override_on_resume:
        startup_alerts = (
            "system prompt overridden for this session; prompt cache will rebuild",
        )
    from ..remote.host import ObserverHost
    from ..runtime.foreground_events import ForegroundEventPublisher
    foreground_event_publisher = ForegroundEventPublisher()
    observer_host = None
    if not ephemeral:
        observer_host = ObserverHost(
            home=home,
            session_id=metadata.session_id,
            opened=opened,
            loop=loop,
            policy=approval_policy,
            project_dir=project_dir,
            repo_root=repo_root,
            cli_yolo=cli_yolo,
            publisher=foreground_event_publisher,
            name=metadata.name,
            cwd=str(metadata.cwd),
            provider=metadata.provider,
            model=metadata.model,
            telemetry=telemetry,
        )
    app = _app.TUIApp(
        loop,
        provider=provider,
        model=selected_model,
        zeta_home=home,
        cli_yolo=cli_yolo,
        enforce_approvals=config.enforce_approvals,
        verbose=args.verbose,
        approval_policy=approval_policy,
        context_files=[str(path) for path in project_context.files],
        on_model_change=model_changed,
        vim_mode=metadata.vim_mode,
        on_budget_change=(None if budget_pinned else persist_budget),
        on_vim_mode_change=persist_vim_mode,
        startup_notices=startup_notices,
        startup_warnings=startup_warnings,
        startup_alerts=startup_alerts,
        external_tools=external_tools,
        workspace_snapshot_cap=config.workspace_snapshot_cap,
        ephemeral_root=ephemeral_root,
        session_name=metadata.name,
        on_name_change=persist_name,
        key_remap=config.keybindings,
        project_dir=repo_root,
        project_eligible=discovery.eligible and discovery.primary_root is not None,
        on_session_close=recency.flush,
        foreground_event_publisher=foreground_event_publisher,
        observer_host=observer_host,
        telemetry=telemetry,
        otel_endpoint=config.otel_endpoint,
        codex_proxy_configured=config.codex_proxy_configured,
        voice_engine=config.voice_engine,
        voice_model=config.voice_model,
    )
    if account_homes is None:
        app._account_homes = composition.account_homes
    if composition.memory_reconciler is not None:
        composition.memory_reconciler.notice = app._print_system
    subscribe_tui_update_notice(app)
    if not resuming and not ephemeral and getattr(args, "prompt", None) is None:
        app.resume_choices = ResumeChoices(lambda cancelled: resume_candidates(
            manager, exclude=metadata.session_id, cancelled=cancelled,
            visible=project_filter(read_projects(manager), metadata.project_id, metadata.cwd),
        ))
    return app


def _apply_startup_theme(name: str | None, home: Path) -> tuple[str, ...]:
    """Apply the theme selected via settings; return dim notices for failures."""

    if name is None:
        _theme.set_active_palette(_theme.DARK)
        return ()
    palette, notice = _theme.resolve_palette(name, home=home)
    if palette is None:
        fallback = _theme.DARK
        _theme.set_active_palette(fallback)
        if notice is not None:
            return (notice,)
        return (f"theme · unknown theme {name!r}; using {fallback.name!r}",)
    _theme.set_active_palette(palette)
    return () if notice is None else (notice,)


def _validate_keybindings(remap: object) -> None:
    """Loud-fail keybindings validation happens before the TUI opens.

    ``settings.py`` only checks the table+string shape; unknown ACTIONs and
    unparseable KEYs are rejected here so a bad file cannot silently disable
    a shortcut.
    """

    try:
        resolve_keybindings(remap)  # type: ignore[arg-type]
    except KeybindingError as exc:
        raise SessionError(str(exc)) from exc


__all__ = [
    "RECENT_SESSION_LIMIT",
    "background_notice",
    "build_backend",
    "create_app",
    "format_picker_row",
]
