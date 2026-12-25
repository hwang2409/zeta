"""Foreground resident relay session lifecycle, validation, and ordered shutdown."""

from __future__ import annotations

import asyncio
import os
import re
import signal
from collections.abc import Callable
from contextlib import AsyncExitStack, nullcontext, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from ..accounts.home import AccountHomes
from ..attention_forks import read_attention_fork
from ..authority import AuthorityPolicy, AuthorityRefusal
from ..config.settings import ResolvedConfig, SettingsError, load_settings
from ..config.settings import resolve as resolve_settings
from ..config.tool_policy import ToolPolicy
from ..core.checkpoints import ConversationIntegrityError
from ..core.project_context import (
    ProjectDiscovery,
    discover_project,
    resolve_project_context_from_projects,
)
from ..core.session import (
    OpenedSession,
    SessionError,
    SessionManager,
    SessionNotFoundError,
    login_home,
)
from ..core.session_execution import SessionOwnedError
from ..core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_TOKEN_LIMIT,
    BudgetError,
    BudgetRecovery,
    BudgetUpdate,
    BudgetWindowSnapshot,
    ResidentBudgetMissingError,
    SessionTreeBudget,
    UtcWindowClock,
)
from ..core.store import TranscriptLoadError
from ..orchestrator_launcher.bootstrap import ReservedHandoff
from ..orchestrator_launcher.process_control import stop_endpoint, stop_path
from ..orchestrator_launcher.reservation import SpawnReservation
from ..orchestrator_launcher.state import TransitionRefused
from ..project_errors import ProjectNotFoundError, ProjectRegistryError
from ..project_registry import Project
from ..project_schema import PROJECT_ID_PATTERN
from ..providers.factory import build_backend as build_network_backend
from ..relay.address import canonical_relay_assignment_senders, valid_address
from ..relay.message import address_project
from ..runtime.cleanup import DeferredCancellation
from ..runtime.composition import BackendBuilder, RuntimeComposition, compose_runtime
from ..runtime.loop import AgentLoop
from ..runtime.offload import join_offload
from ..runtime.prompt_resume import resume_prompt
from ..storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    storage_upgrade,
)
from ._execution import ResidentExecutionOwner, _InboxIntegrityError
from .backend import ResidentBackendOwner, validate_resident_provider_model
from .health import (
    RESIDENT_HEALTH_HEARTBEAT_SECONDS,
    RESIDENT_HEALTH_REASONS,
    ResidentHealth,
    ResidentHealthError,
    ResidentHealthPublisher,
    ResidentHealthReason,
    ResidentInboxState,
    ResidentInboxTurnState,
    ResidentProcessState,
    write_resident_health,
)

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_SESSION_INVALID = 65
EXIT_PROJECT_OR_RELAY_INVALID = 66
EXIT_POLICY_INVALID = 67
EXIT_SESSION_OWNED = 68
EXIT_STORAGE_EPOCH = 69
EXIT_STORAGE_OR_RUNTIME_ERROR = 70
EXIT_SIGINT = 130

# Validation runs off the event loop, so a loaded machine gets more time than the interactive 2 s budget.
RESIDENT_GIT_DISCOVERY_TIMEOUT = 30.0
# Below the stop requester's two-second reply deadline, leaving time to commit the stop.
_STOP_IDLE_WAIT_SECONDS = 1.0

_SESSION_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
_ACTIVE_TURN_ABORT_WAIT_SECONDS = 5.0


def _utc_iso(now: datetime | None = None) -> str:
    value = datetime.now(UTC) if now is None else now
    return value.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _default_window_bounds(now: datetime | None = None) -> tuple[str, str, str]:
    day = (datetime.now(UTC) if now is None else now).date()
    window_id = day.isoformat()
    starts_at = f"{window_id}T00:00:00Z"
    ends_at = f"{(day + timedelta(days=1)).isoformat()}T00:00:00Z"
    return window_id, starts_at, ends_at


def _map_relay_health(
    status: dict[str, str | None] | None, *, fallback_address: str | None, closed: bool
) -> dict[str, str | None]:
    if closed:
        return {"state": "closed", "address": fallback_address, "reason": None}
    if status is None:
        return {"state": "off", "address": fallback_address, "reason": "relay_offline"}
    raw_state = status.get("state") or "off"
    state = raw_state if raw_state in {"off", "joining", "live", "reconnecting", "degraded", "closed"} else "degraded"
    address = status.get("address") or fallback_address
    last_error = (status.get("last_error") or "").lower()
    reason: ResidentHealthReason | None = None
    if state == "live":
        reason = None
    elif state == "degraded":
        if "authorization failed" in last_error or "revoked" in last_error:
            reason = "relay_credentials_invalid"
        elif "enrollment" in last_error or "credential" in last_error:
            reason = "relay_credentials_unavailable"
        elif "inbox" in last_error or "import" in last_error:
            reason = "project_inbox_error"
        else:
            reason = "relay_offline"
    elif state in {"reconnecting", "off"}:
        reason = "relay_offline"
    return {"state": state, "address": address, "reason": reason}


@dataclass(frozen=True, slots=True)
class ResidentExit:
    """Result of one completed resident session run."""

    exit_code: int
    cause: str
    reason: ResidentHealthReason | None = None


def _failed_startup_health(
    *,
    session_id: str,
    project_id: str,
    started_at: str,
    exit_code: int,
    reason: ResidentHealthReason,
    relay_address: str | None = None,
) -> ResidentHealth:
    now = max(started_at, _utc_iso())
    window_id, starts_at, ends_at = _default_window_bounds()
    return ResidentHealth(
        session_id=session_id,
        project_id=project_id,
        process={
            "state": "failed",
            "pid": os.getpid(),
            "started_at": started_at,
            "updated_at": now,
            "exit_code": exit_code,
        },
        relay={"state": "closed", "address": relay_address, "reason": None},
        inbox={"state": "closed", "reason": reason, "turn": "idle"},
        provider={"state": "unknown", "reason": None},
        memory={"automatic": False},
        assignments={
            "window_id": window_id,
            "starts_at": starts_at,
            "ends_at": ends_at,
            "limit": RESIDENT_ASSIGNMENT_LIMIT,
            "used": 0,
            "remaining": RESIDENT_ASSIGNMENT_LIMIT,
            "reconciling": 0,
        },
        tokens={
            "window_id": window_id,
            "starts_at": starts_at,
            "ends_at": ends_at,
            "limit": RESIDENT_TOKEN_LIMIT,
            "used": 0,
            "remaining": RESIDENT_TOKEN_LIMIT,
            "in_flight": 0,
            "state": "active",
        },
        last_turn={
            "started_at": None,
            "ended_at": None,
            "outcome": None,
            "error_code": None,
        },
    )


class ResidentStartupError(RuntimeError):
    """Typed startup failure carrying exact CLI exit code and closed health reason."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int,
        reason: ResidentHealthReason | None = None,
        health: ResidentHealth | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.reason = reason
        self.health = health


@dataclass(slots=True)
class _ValidatedResidentTarget:
    home: Path
    project_id: str
    manager: SessionManager
    opened: OpenedSession
    discovery: ProjectDiscovery
    cwd_project: Project | None
    session_cwd: Path
    repo_root: Path
    relay_address: str
    provider: str
    model: str
    config: ResolvedConfig


@dataclass(slots=True)
class _ComposedResidentRuntime:
    manager: SessionManager
    composition: RuntimeComposition
    backend_owner: ResidentBackendOwner
    account_homes: AccountHomes
    relay_address: str


def _release_manager_leases(manager: SessionManager) -> None:
    with suppress(Exception):
        manager._storage_lease.close()
    if manager.project_registry is not None:
        with suppress(Exception):
            manager.project_registry._storage_lease.close()


def _validate_resident_target(
    home: Path,
    session_id: str,
    project_id: str,
    handoff: ReservedHandoff | None = None,
) -> _ValidatedResidentTarget:
    """Acquire leases and validate exact session/project/relay/policy structure off-loop."""
    if not home.is_dir() or not (home / "sessions").is_dir():
        raise ResidentStartupError(
            f"session {session_id} was not found",
            exit_code=EXIT_SESSION_INVALID,
        )
    try:
        manager = SessionManager(home, owner_surface="headless")
    except StorageFormatError as exc:
        raise ResidentStartupError(str(exc), exit_code=EXIT_STORAGE_EPOCH) from exc
    except OSError as exc:
        raise ResidentStartupError(
            f"home {home} is unavailable: {exc}",
            exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
            reason="runtime_error",
        ) from exc

    opened: OpenedSession | None = None
    try:
        if not feature_enabled(
            manager.observed_storage_epoch, StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1
        ):
            upgrade = storage_upgrade(manager.observed_storage_epoch)
            detail = (
                upgrade.notice()
                if upgrade is not None
                else "home writer epoch does not support resident session tree budget"
            )
            raise ResidentStartupError(detail, exit_code=EXIT_STORAGE_EPOCH)

        try:
            adoption = (nullcontext() if handoff is None else
                        handoff.receive(home, session_id, project_id, "headless"))
            with adoption as lease:
                opened = manager.open(session_id)
                if lease is not None:
                    opened.store.execution_lease.assert_owned(lease.epoch)
        except SessionOwnedError as exc:
            raise ResidentStartupError(str(exc), exit_code=EXIT_SESSION_OWNED) from exc
        except SessionNotFoundError as exc:
            raise ResidentStartupError(str(exc), exit_code=EXIT_SESSION_INVALID) from exc
        except (SessionError, TranscriptLoadError, ConversationIntegrityError, OSError) as exc:
            raise ResidentStartupError(str(exc), exit_code=EXIT_SESSION_INVALID) from exc

        metadata = opened.metadata
        if metadata.parent_session_id is not None or metadata.project_role == "worker":
            raise ResidentStartupError(
                f"session {session_id} is a child session; resident mode requires a top-level project session",
                exit_code=EXIT_SESSION_INVALID,
            )
        try:
            fork = read_attention_fork(
                opened.store.session_dir, directory_fd=opened.store.directory_fd
            )
        except (TypeError, ValueError, OSError, SessionError) as exc:
            raise ResidentStartupError(
                f"session {session_id} has invalid attention fork metadata",
                exit_code=EXIT_SESSION_INVALID,
            ) from exc
        if fork is not None:
            raise ResidentStartupError(
                f"session {session_id} is an attention fork; resident mode requires a top-level project session",
                exit_code=EXIT_SESSION_INVALID,
            )

        if metadata.project_id is None or metadata.project_id != project_id:
            raise ResidentStartupError(
                f"session {session_id} does not belong to project {project_id}",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            )
        registry = manager.project_registry
        if registry is None:
            raise ResidentStartupError(
                "project registry is unavailable",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            )
        try:
            project = registry.show_project(project_id=project_id)
            all_projects = tuple(registry.list_projects())
        except (ProjectNotFoundError, ProjectRegistryError, OSError) as exc:
            raise ResidentStartupError(
                f"project {project_id} is not registered or unavailable",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            ) from exc

        session_cwd = Path(metadata.cwd)
        if not session_cwd.is_dir():
            raise ResidentStartupError(
                f"session working directory does not exist: {metadata.cwd}",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            )
        if Path(opened.store.cwd).resolve() != session_cwd.resolve():
            raise ResidentStartupError(
                f"session {session_id} cwd does not match its store",
                exit_code=EXIT_SESSION_INVALID,
            )
        discovery = discover_project(
            session_cwd, user_home=login_home(), timeout=RESIDENT_GIT_DISCOVERY_TIMEOUT
        )
        if discovery.timed_out:
            raise ResidentStartupError(
                f"git project discovery timed out after {RESIDENT_GIT_DISCOVERY_TIMEOUT:g} s "
                f"for session working directory: {metadata.cwd}",
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
            )
        if discovery.git_unavailable:
            raise ResidentStartupError(
                f"cannot verify repository geometry for session working directory: {metadata.cwd}",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            )
        cwd_project = resolve_project_context_from_projects(discovery, all_projects)
        if project.canonical_integration_root is not None:
            if cwd_project is None or cwd_project.project_id != project_id:
                raise ResidentStartupError(
                    f"session working directory {metadata.cwd} does not match project {project_id}",
                    exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
                )
        elif cwd_project is not None and cwd_project.project_id != project_id:
            raise ResidentStartupError(
                f"session working directory {metadata.cwd} belongs to another project",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            )

        relay_address = metadata.relay_address
        if (
            not relay_address
            or not valid_address(relay_address)
            or address_project(relay_address) != project_id
        ):
            raise ResidentStartupError(
                f"session {session_id} has no valid saved relay address for project {project_id}",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            )

        try:
            senders = canonical_relay_assignment_senders(
                metadata.relay_assignment_senders, require_sorted=True
            )
        except ValueError as exc:
            raise ResidentStartupError(
                f"invalid relay assignment sender policy: {exc}",
                exit_code=EXIT_POLICY_INVALID,
            ) from exc
        if not senders and (not feature_enabled(manager.observed_storage_epoch, StorageFeature.RELAY_INBOX_EFFECT)
                            or AuthorityPolicy(home).inspect().receiving != "ready"):
            raise ResidentStartupError(
                f"session {session_id} has no authorized relay assignment senders configured",
                exit_code=EXIT_POLICY_INVALID,
            )

        if senders and handoff is not None:
            raise ResidentStartupError(
                "launcher resident has standing relay assignment senders",
                exit_code=EXIT_POLICY_INVALID,
            )

        try:
            provider, model = validate_resident_provider_model(metadata.provider, metadata.model)
        except ValueError as exc:
            raise ResidentStartupError(
                f"unsupported session provider/model: {exc}",
                exit_code=EXIT_POLICY_INVALID,
            ) from exc

        repo_root = discovery.primary_root or discovery.cwd
        try:
            loaded = load_settings(home=home, project_dir=repo_root / ".zeta")
            config = resolve_settings(
                loaded.settings,
                cli_provider=provider,
                cli_model=model,
                cli_yolo=None,
                cli_token_budget=None,
                cli_auto_memory=False,
            )
        except SettingsError as exc:
            raise ResidentStartupError(
                f"invalid settings policy: {exc}",
                exit_code=EXIT_POLICY_INVALID,
            ) from exc
        config = replace(config, memory_auto=False)
        if not config.inbox_enabled:
            raise ResidentStartupError(
                "project inbox must be enabled for resident mode",
                exit_code=EXIT_POLICY_INVALID,
            )
        try:
            ToolPolicy.create(
                config.tool_allow, config.tool_deny, allow_layers=config.tool_allow_layers
            )
            ToolPolicy.create(
                metadata.tool_allow, metadata.tool_deny, allow_layers=metadata.tool_allow_layers
            )
        except ValueError as exc:
            raise ResidentStartupError(
                f"invalid tool policy: {exc}",
                exit_code=EXIT_POLICY_INVALID,
            ) from exc

        return _ValidatedResidentTarget(
            home=home,
            project_id=project_id,
            manager=manager,
            opened=opened,
            discovery=discovery,
            cwd_project=cwd_project,
            session_cwd=session_cwd,
            repo_root=repo_root,
            relay_address=relay_address,
            provider=provider,
            model=model,
            config=config,
        )
    except BaseException:
        if opened is not None:
            with suppress(Exception):
                opened.store.close()
        _release_manager_leases(manager)
        raise


def _compose_resident_runtime(
    target: _ValidatedResidentTarget,
    *,
    backend_builder: BackendBuilder,
    relay_transport: object | None,
) -> _ComposedResidentRuntime:
    """Compose the resident runtime off-loop after version-3 budget verification succeeds."""
    manager = target.manager
    opened = target.opened
    metadata = opened.metadata
    registry = manager.project_registry
    assert registry is not None

    try:
        projection = registry.project_context_projection(target.project_id)
        resumed = resume_prompt(
            metadata,
            manager=manager,
            store=opened.store,
            home=target.home,
            repo_root=target.repo_root,
            inbox_enabled=True,
            session_project=projection.session_project,
            cwd_project=target.cwd_project,
            project_features_enabled=True,
            registry=manager.project_registry_state,
            project_projection=projection,
        )
    except (ProjectRegistryError, SessionError, OSError, ValueError) as exc:
        raise ResidentStartupError(
            f"cannot load session project context: {exc}",
            exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
            reason="runtime_error",
        ) from exc

    account_homes = AccountHomes()
    backend_owner = ResidentBackendOwner(
        home=target.home,
        manager=manager,
        metadata=metadata,
        provider=target.provider,
        model=target.model,
        stall_seconds=target.config.stream_stall_seconds,
        stall_retries=target.config.stream_stall_retries,
        token_budget=metadata.compaction_budget,
        account_homes=account_homes,
        backend_builder=backend_builder,
    )
    try:
        composition = compose_runtime(
            home=target.home,
            cwd=target.session_cwd,
            manager=manager,
            config=target.config,
            provider=target.provider,
            model=target.model,
            project_context=resumed.context,
            backend_builder=backend_builder,
            account_homes=account_homes,
            opened=opened,
            skill_catalog=resumed.skill_catalog,
            agent_catalog=resumed.agent_catalog,
            auto_project=False,
            project_id=target.project_id,
            project_discovery=target.discovery,
            require_selected_account=False,
            durable_relay=True,
            backend=backend_owner,
            defer_account_context=True,
        )
    except (SessionError, ValueError) as exc:
        raise ResidentStartupError(
            f"cannot compose resident runtime: {exc}",
            exit_code=EXIT_POLICY_INVALID,
        ) from exc
    except OSError as exc:
        raise ResidentStartupError(
            f"storage failure during resident composition: {exc}",
            exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
            reason="runtime_error",
        ) from exc

    # Enforce noninteractive auto-deny policy and detach user/wake sinks.
    composition.policy.asks_deny = True
    loop = composition.loop
    loop.set_background_wake_callback(None)
    loop.set_background_event_sink(None)
    loop.tool_registry.background_tasks.set_notice_sink(None)
    loop.set_mcp_notice_sink(None)
    loop.set_mcp_prompt_refresh(None)
    if loop.hooks is not None:
        loop.hooks.notice_sink = None
    loop._resident_inbox_detached = True
    loop._relay_transport = relay_transport
    if composition.memory_reconciler is not None or loop.memory_reconciler is not None:
        raise ResidentStartupError(
            "automatic memory must remain disabled in resident mode",
            exit_code=EXIT_POLICY_INVALID,
        )
    return _ComposedResidentRuntime(
        manager=manager,
        composition=composition,
        backend_owner=backend_owner,
        account_homes=account_homes,
        relay_address=target.relay_address,
    )


class ResidentSession:
    """Deep foreground lifecycle owner for one top-level resident relay session."""

    def __init__(
        self,
        *,
        home: Path,
        session_id: str,
        project_id: str,
        composed: _ComposedResidentRuntime,
        budget: SessionTreeBudget,
        budget_snapshot: BudgetWindowSnapshot,
        started_at: str,
        on_health_change: Callable[[ResidentHealth], None] | None = None,
        heartbeat_interval: float = RESIDENT_HEALTH_HEARTBEAT_SECONDS,
    ) -> None:
        self._launch_endpoints = AsyncExitStack()
        self._home = home
        self._session_id = session_id
        self._project_id = project_id
        self._manager = composed.manager
        self._composition = composed.composition
        self._loop = composed.composition.loop
        self._backend_owner = composed.backend_owner
        self._account_homes = composed.account_homes
        self._relay_address = composed.relay_address
        self._budget = budget
        self._budget_snapshot = budget_snapshot
        self._started_at = started_at
        self._on_health_change = on_health_change
        self._heartbeat_interval = heartbeat_interval
        self._health_publisher = ResidentHealthPublisher(home)

        self._starting = True
        self._process_state: ResidentProcessState = "starting"
        self._exit_code: int | None = None
        self._inbox_reason: ResidentHealthReason | None = None
        self._inbox_turn_state: ResidentInboxTurnState = "idle"
        self._last_turn: dict[str, Any] = {
            "started_at": None,
            "ended_at": None,
            "outcome": None,
            "error_code": None,
        }

        self._shutdown_event = asyncio.Event()
        self._shutdown_signal: int | None = None
        self._shutdown_cause: str | None = None
        self._fatal_exit: ResidentExit | None = None
        self._shutdown_latched = False
        self._admission_closed = False
        self._closed = False
        self._relay_send_degraded = False
        self._close_task: asyncio.Task[None] | None = None
        self._notification_task: asyncio.Task[Any] | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._execution = ResidentExecutionOwner(self)

        self._backend_owner._on_state_change = self._refresh_health
        self._bind_budget_callbacks()

    def _bind_budget_callbacks(self) -> None:
        # A resident root is a version-3 ledger: always active, never mutated by set (revision 0).
        self._loop._bind_budget(self._budget, BudgetRecovery("active", True, self._budget_snapshot))
        self._loop._budget_home = None
        original_update = self._budget.on_update

        def on_budget_update(update: BudgetUpdate) -> None:
            if original_update is not None:
                original_update(update)
            if isinstance(update.snapshot, BudgetWindowSnapshot):
                self._budget_snapshot = update.snapshot
                self._refresh_health()

        self._budget.on_update = on_budget_update

    @classmethod
    async def open(
        cls,
        home: Path,
        session_id: str,
        project_id: str,
        *,
        backend_builder: BackendBuilder | None = None,
        relay_transport: object | None = None,
        clock: UtcWindowClock | None = None,
        on_health_change: Callable[[ResidentHealth], None] | None = None,
        heartbeat_interval: float = RESIDENT_HEALTH_HEARTBEAT_SECONDS,
        _launcher_handoff: ReservedHandoff | None = None,
    ) -> ResidentSession:
        started_at = _utc_iso()
        resolved_home = Path(home).expanduser().absolute()
        if type(session_id) is not str or _SESSION_ID_RE.fullmatch(session_id) is None:
            raise ResidentStartupError(
                f"invalid resident session id: {session_id!r}",
                exit_code=EXIT_SESSION_INVALID,
            )
        if type(project_id) is not str or PROJECT_ID_PATTERN.fullmatch(project_id) is None:
            raise ResidentStartupError(
                f"invalid resident project id: {project_id!r}",
                exit_code=EXIT_PROJECT_OR_RELAY_INVALID,
            )

        # Stage A: acquire leases and validate exact session/project/relay/policy off-loop.
        target, cancelled = await join_offload(
            _validate_resident_target,
            resolved_home,
            session_id,
            project_id,
            _launcher_handoff,
        )
        if cancelled is not None:
            await cls._release_validated_target(target)
            raise cancelled

        # Stage B: open (never create or upgrade) exact version-3 resident budget before composition.
        budget = SessionTreeBudget(
            resolved_home,
            session_id,
            target.opened.store.execution_lease.epoch,
            clock=clock,
        )
        try:
            budget_snapshot = await budget.open_resident(target.opened.store.execution_lease)
        except ResidentBudgetMissingError as exc:
            await cls._release_validated_target(target)
            failed = _failed_startup_health(
                session_id=session_id,
                project_id=project_id,
                started_at=started_at,
                exit_code=EXIT_POLICY_INVALID,
                reason="assignment_budget_missing",
                relay_address=target.relay_address,
            )
            with suppress(ResidentHealthError, OSError):
                await asyncio.to_thread(write_resident_health, resolved_home, failed)
            if on_health_change is not None:
                on_health_change(failed)
            raise ResidentStartupError(
                str(exc),
                exit_code=EXIT_POLICY_INVALID,
                reason="assignment_budget_missing",
                health=failed,
            ) from exc
        except BudgetError as exc:
            await cls._release_validated_target(target)
            failed = _failed_startup_health(
                session_id=session_id,
                project_id=project_id,
                started_at=started_at,
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="assignment_budget_unreadable",
                relay_address=target.relay_address,
            )
            with suppress(ResidentHealthError, OSError):
                await asyncio.to_thread(write_resident_health, resolved_home, failed)
            if on_health_change is not None:
                on_health_change(failed)
            raise ResidentStartupError(
                str(exc),
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="assignment_budget_unreadable",
                health=failed,
            ) from exc
        except BaseException:
            await cls._release_validated_target(target)
            raise

        # Stage C: lazy, credential-independent runtime composition off-loop.
        try:
            composed, cancelled = await join_offload(
                _compose_resident_runtime,
                target,
                backend_builder=backend_builder or build_network_backend,
                relay_transport=relay_transport,
            )
        except BaseException:
            await cls._release_validated_target(target)
            raise

        # Stage D: publish starting health, activate relay/inbox, reconcile durable records,
        # then permit new trusted-assignment admission.
        resident = cls(
            home=resolved_home,
            session_id=session_id,
            project_id=project_id,
            composed=composed,
            budget=budget,
            budget_snapshot=budget_snapshot,
            started_at=started_at,
            on_health_change=on_health_change,
            heartbeat_interval=heartbeat_interval,
        )
        resident._loop._relay_state_callback = resident._on_relay_state_change
        resident._loop._resident_inbox_wake = resident._execution.wake
        try:
            if cancelled is not None:
                raise cancelled
            await resident._publish_health_now()
            with resident._health_publisher.defer():
                await resident._loop.activate()
                resident._loop.set_background_wake_callback(None)
                await resident._execution.reconcile_startup()
                resident._starting = False
                resident._process_state = resident._compute_live_process_state()
                await resident._publish_health_now()
                if _launcher_handoff is not None:
                    await resident._serve_launcher_stop(_launcher_handoff)
                    await DeferredCancellation().finish(asyncio.to_thread(
                        _launcher_handoff.mark_resident_ready, resolved_home, session_id, project_id,
                        target.opened.store.execution_lease,
                    ))
                    reservation = SpawnReservation(resolved_home, _launcher_handoff.device, _launcher_handoff.operation_digest)
                    await DeferredCancellation().finish(asyncio.to_thread(
                        reservation.finish_resident_start, AuthorityPolicy(resolved_home, sessions=resident._manager),
                        inbox=resident._execution._inbox(), generation=_launcher_handoff.generation,
                        lease=target.opened.store.execution_lease,
                    ))
        except BudgetError as exc:
            await resident.close(
                "budget_unreadable",
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="assignment_budget_unreadable",
            )
            raise ResidentStartupError(
                str(exc),
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="assignment_budget_unreadable",
                health=resident.health(),
            ) from exc
        except _InboxIntegrityError as exc:
            await resident.close(
                "inbox_integrity_error",
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="project_inbox_error",
            )
            raise ResidentStartupError(
                str(exc),
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="project_inbox_error",
                health=resident.health(),
            ) from exc
        except asyncio.CancelledError:
            await DeferredCancellation().finish(resident.close("interrupted", exit_code=EXIT_SIGINT))
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                await resident.close("interrupted", exit_code=EXIT_SIGINT)
                raise
            await resident.close(
                "startup_error",
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="runtime_error",
            )
            raise ResidentStartupError(
                f"resident activation failed: {exc}",
                exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
                reason="runtime_error",
                health=resident.health(),
            ) from exc
        resident._execution.start()
        resident._start_heartbeat()
        return resident

    @staticmethod
    async def _release_validated_target(target: _ValidatedResidentTarget) -> None:
        def close():
            with suppress(Exception):
                target.opened.store.close()
            _release_manager_leases(target.manager)

        _, cancelled = await join_offload(close)
        if cancelled is not None:
            raise cancelled

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def project_id(self) -> str:
        return self._project_id

    @property
    def loop(self) -> AgentLoop:
        return self._loop

    @property
    def composition(self) -> RuntimeComposition:
        return self._composition

    @property
    def backend_owner(self) -> ResidentBackendOwner:
        return self._backend_owner

    @property
    def budget(self) -> SessionTreeBudget:
        return self._budget

    @property
    def shutdown_latched(self) -> bool:
        return self._shutdown_latched

    @property
    def admission_closed(self) -> bool:
        return self._admission_closed

    @property
    def closed(self) -> bool:
        return self._closed

    def _compute_live_process_state(self) -> ResidentProcessState:
        if self._process_state in {"stopping", "stopped", "failed", "stale"}:
            return self._process_state
        relay = _map_relay_health(
            self._loop.relay_status(),
            fallback_address=self._relay_address,
            closed=False,
        )
        if self._relay_send_degraded and relay["state"] == "live":
            relay = {"state": "degraded", "address": relay["address"], "reason": "relay_offline"}
        inbox_degraded = (
            getattr(self._loop, "_project_inbox_health_state", "healthy") != "healthy"
            or self._inbox_reason is not None
        )
        provider_degraded = self._backend_owner.provider_state == "degraded"
        if relay["state"] == "live" and not inbox_degraded and not provider_degraded:
            return "ready"
        return "degraded"

    def _refresh_health(self) -> None:
        if self._closed:
            return  # Never queue live updates behind the terminal write.
        if not self._starting and self._process_state not in {"stopping", "stopped", "failed", "stale"}:
            self._process_state = self._compute_live_process_state()
        self._publish_health()

    def _publish_health(self) -> None:
        snap = self.health()
        self._health_publisher.schedule(snap)
        if self._on_health_change is not None:
            self._on_health_change(snap)

    async def _publish_health_now(self) -> None:
        snap = self.health()
        await self._health_publisher.publish_now(snap)
        if self._on_health_change is not None:
            self._on_health_change(snap)

    def _start_heartbeat(self) -> None:
        if self._heartbeat_interval <= 0 or self._heartbeat_task is not None:
            return
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        try:
            while not self._shutdown_latched and not self._closed:
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(),
                        timeout=self._heartbeat_interval,
                    )
                    return
                except TimeoutError:
                    if self._shutdown_latched or self._closed:
                        return
                    self._refresh_health()
                    # Long reconciliation still gets one truthful update per heartbeat.
                    await self.flush_health()
        except asyncio.CancelledError:
            return

    async def _stop_heartbeat(self) -> None:
        task = self._heartbeat_task
        self._heartbeat_task = None
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task

    async def flush_health(self) -> None:
        """Await completion of any pending off-loop health publication."""
        await self._health_publisher.flush()

    def health(self) -> ResidentHealth:
        snapshot = self._budget_snapshot
        assignments = snapshot.assignments
        assert assignments is not None
        closed = self._process_state in {"stopped", "failed"}
        relay = _map_relay_health(
            self._loop.relay_status() if not closed else None,
            fallback_address=self._relay_address,
            closed=closed,
        )
        if not closed and self._relay_send_degraded and relay["state"] == "live":
            relay = {"state": "degraded", "address": relay["address"], "reason": "relay_offline"}
        if closed:
            inbox_state: ResidentInboxState = "closed"
            inbox_reason = self._inbox_reason
            turn_state: ResidentInboxTurnState = "idle"
        elif getattr(self._loop, "_project_inbox_health_state", "healthy") != "healthy":
            inbox_state = "degraded"
            inbox_reason = self._inbox_reason or "project_inbox_error"
            turn_state = self._inbox_turn_state
        else:
            inbox_state = "healthy"
            inbox_reason = self._inbox_reason
            turn_state = self._inbox_turn_state

        process_state = (
            "starting"
            if self._starting and self._process_state == "starting"
            else self._compute_live_process_state()
            if self._process_state in {"ready", "degraded"}
            else self._process_state
        )
        token_limit = snapshot.limits.tokens
        token_used = snapshot.used.tokens
        token_state: Literal["active", "warning", "exhausted"] = (
            "exhausted"
            if token_used >= token_limit
            else "warning"
            if token_used * 100 >= token_limit * 80
            else "active"
        )
        return ResidentHealth(
            session_id=self._session_id,
            project_id=self._project_id,
            process={
                "state": process_state,
                "pid": os.getpid(),
                "started_at": self._started_at,
                "updated_at": max(self._started_at, _utc_iso()),
                "exit_code": self._exit_code,
            },
            relay=relay,
            inbox={
                "state": inbox_state,
                "reason": inbox_reason,
                "turn": turn_state,
            },
            provider=self._backend_owner.provider_health(),
            memory={"automatic": False},
            assignments=assignments.to_wire(),
            tokens={
                "window_id": snapshot.window_id,
                "starts_at": snapshot.starts_at,
                "ends_at": snapshot.ends_at,
                "limit": token_limit,
                "used": token_used,
                "remaining": max(0, token_limit - token_used),
                "in_flight": snapshot.in_flight,
                "state": token_state,
            },
            last_turn=dict(self._last_turn),
        )

    def request_shutdown(
        self,
        cause: str = "shutdown",
        *,
        exit_code: int = EXIT_OK,
        reason: ResidentHealthReason | None = None,
    ) -> None:
        """Signal the foreground run loop to enter ordered shutdown without blocking."""
        if self._fatal_exit is None and exit_code != EXIT_OK:
            self._fatal_exit = ResidentExit(exit_code=exit_code, cause=cause, reason=reason)
        if self._shutdown_cause is None:
            self._shutdown_cause = cause
        self._shutdown_event.set()

    def _set_relay_send_degraded(self, degraded: bool) -> None:
        if self._relay_send_degraded != degraded:
            self._relay_send_degraded = degraded
        self._refresh_health()

    def _on_relay_state_change(self) -> None:
        status = self._loop.relay_status()
        if status is not None and status.get("state") == "live":
            self._relay_send_degraded = False
            self._execution.wake()
        self._refresh_health()

    def _set_inbox_turn_state(self, state: ResidentInboxTurnState) -> None:
        if self._process_state in {"stopping", "stopped", "failed", "stale"} and state != "stopping":
            return
        self._inbox_turn_state = state
        self._refresh_health()

    def _begin_turn_tracking(self) -> None:
        self._inbox_turn_state = "running"
        self._last_turn = {
            "started_at": _utc_iso(),
            "ended_at": None,
            "outcome": None,
            "error_code": None,
        }
        self._refresh_health()

    def _finish_turn_tracking(self, *, outcome: str, error_code: str | None) -> None:
        started_at = self._last_turn.get("started_at") or _utc_iso()
        self._last_turn = {
            "started_at": started_at,
            "ended_at": max(started_at, _utc_iso()),
            "outcome": outcome,
            "error_code": error_code,
        }
        self._refresh_health()

    def wake_inbox(self) -> None:
        """Request an immediate resident inbox scan and reconciliation pass."""
        self._execution.wake()

    async def wait_until_idle(self) -> None:
        """Wait until the current resident scan/reconciliation/turn pass reaches idle."""
        await self._execution.idle_event.wait()

    def _fail_runtime_budget(self) -> ResidentExit:
        self._admission_closed = True
        self._inbox_reason = "assignment_budget_unreadable"
        fatal = ResidentExit(
            exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
            cause="budget_unreadable",
            reason="assignment_budget_unreadable",
        )
        self._fatal_exit = fatal
        self._shutdown_cause = "budget_unreadable"
        self._shutdown_event.set()
        self._refresh_health()
        return fatal

    def _fail_runtime_inbox_integrity(self) -> ResidentExit:
        self._admission_closed = True
        self._inbox_reason = "project_inbox_error"
        fatal = ResidentExit(
            exit_code=EXIT_STORAGE_OR_RUNTIME_ERROR,
            cause="inbox_integrity_error",
            reason="project_inbox_error",
        )
        self._fatal_exit = fatal
        self._shutdown_cause = "inbox_integrity_error"
        self._shutdown_event.set()
        self._refresh_health()
        return fatal

    async def verify_budget_integrity(self) -> BudgetWindowSnapshot:
        """Verify live version-3 budget storage; fail closed with exit 70 if lost or corrupted."""
        try:
            snapshot = await self._budget.snapshot()
        except BudgetError:
            self._fail_runtime_budget()
            raise
        if (
            snapshot is None
            or not isinstance(snapshot, BudgetWindowSnapshot)
            or snapshot.assignments is None
        ):
            self._fail_runtime_budget()
            raise BudgetError("resident assignment budget storage disappeared")
        self._budget_snapshot = snapshot
        return snapshot

    async def _serve_launcher_stop(self, handoff: ReservedHandoff) -> None:
        lease = self._composition.opened.store.execution_lease
        reservation = SpawnReservation(self._home, handoff.device, handoff.operation_digest)
        path = await asyncio.to_thread(stop_path, self._home, handoff.operation_digest, lease.epoch, create=True)

        def busy():
            return bool(self._admission_closed or self._shutdown_event.is_set() or self._loop.has_running_work
                        or self._notification_task is not None or self._loop._inbox_delivery_in_flight
                        or self._loop.store.pending_approval_page_now(limit=1).items)

        async def accept(receipt_id):
            # A routine poll pass is not work: wait for its boundary instead of refusing.
            idle = self._execution.idle_event
            if busy():
                return False
            with suppress(TimeoutError):
                async with asyncio.timeout(_STOP_IDLE_WAIT_SECONDS):
                    while not idle.is_set():
                        await idle.wait()
            # Check and close admission in one step, so no pass starts between them.
            if busy() or not idle.is_set():
                return False
            self._admission_closed = True
            cancellation = DeferredCancellation()
            try:
                await cancellation.finish(asyncio.to_thread(
                    reservation.accept_resident_stop, receipt_id, epoch=lease.epoch,
                    generation=handoff.generation, now=datetime.now(UTC),
                ))
            except (AuthorityRefusal, TransitionRefused, OSError, SessionError, StorageFormatError):
                if cancellation.cancelled:
                    raise asyncio.CancelledError
                if not self._shutdown_latched:
                    self._admission_closed = False
                return False
            self.request_shutdown("launcher_stop")
            if cancellation.cancelled:
                raise asyncio.CancelledError
            return True

        await self._launch_endpoints.enter_async_context(stop_endpoint(
            path, lease=lease, generation=handoff.generation, accept=accept,
        ))

    def _install_signal_handlers(
        self, event_loop: asyncio.AbstractEventLoop
    ) -> tuple[int, ...]:
        installed: list[int] = []

        def _on_signal(signum: int) -> None:
            # Signal handlers only set the shutdown event; no blocking work here.
            if self._shutdown_signal is None:
                self._shutdown_signal = signum
            self._shutdown_event.set()

        for signum in (signal.SIGTERM, signal.SIGINT):
            try:
                event_loop.add_signal_handler(signum, _on_signal, signum)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
            installed.append(signum)
        return tuple(installed)

    async def run(self) -> ResidentExit:
        """Run in the foreground until signal, explicit shutdown, or fatal storage failure."""
        event_loop = asyncio.get_running_loop()
        installed = self._install_signal_handlers(event_loop)
        try:
            await self._shutdown_event.wait()
        finally:
            for signum in installed:
                with suppress(NotImplementedError, RuntimeError, ValueError):
                    event_loop.remove_signal_handler(signum)

        if self._fatal_exit is not None:
            outcome = self._fatal_exit
        elif self._shutdown_signal == signal.SIGINT:
            outcome = ResidentExit(exit_code=EXIT_SIGINT, cause="sigint", reason=None)
        elif self._shutdown_signal == signal.SIGTERM:
            outcome = ResidentExit(exit_code=EXIT_OK, cause="sigterm", reason=None)
        else:
            outcome = ResidentExit(
                exit_code=EXIT_OK,
                cause=self._shutdown_cause or "shutdown",
                reason=None,
            )
        await self.close(
            outcome.cause,
            exit_code=outcome.exit_code,
            reason=outcome.reason,
        )
        return outcome

    def _detach_inbox_scheduling(self) -> None:
        self._loop.set_background_wake_callback(None)
        self._loop._resident_inbox_detached = True
        self._loop._resident_inbox_wake = None
        self._loop._relay_state_callback = None

    async def close(
        self,
        cause: str = "shutdown",
        *,
        exit_code: int | None = None,
        reason: ResidentHealthReason | None = None,
    ) -> None:
        """Latch deferral, abort active turn, run ordered loop close under lease, then release lease."""
        if self._close_task is None:
            resolved_exit = (
                exit_code
                if exit_code is not None
                else (self._fatal_exit.exit_code if self._fatal_exit is not None else EXIT_OK)
            )
            resolved_reason = (
                reason
                if reason is not None
                else (self._fatal_exit.reason if self._fatal_exit is not None else None)
            )
            self._close_task = asyncio.create_task(
                self._close_once(cause, exit_code=resolved_exit, reason=resolved_reason)
            )
        await asyncio.shield(self._close_task)

    async def _close_once(
        self,
        cause: str,
        *,
        exit_code: int,
        reason: ResidentHealthReason | None,
    ) -> None:
        del cause
        # 1. Latch terminal-reconciliation deferral BEFORE aborting any turn.
        self._starting = False
        self._shutdown_latched = True
        self._admission_closed = True
        self._shutdown_event.set()
        await self._stop_heartbeat()
        if reason is not None:
            self._inbox_reason = reason
        self._process_state = "stopping"
        self._inbox_turn_state = "stopping"
        self._publish_health()

        await self._launch_endpoints.aclose()

        # 2. Detach resident inbox scheduling and abort any running turn via existing seam.
        self._detach_inbox_scheduling()
        self._loop.abort()
        active_turn = self._notification_task
        if active_turn is not None and not active_turn.done():
            active_turn.cancel()
            with suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(
                    asyncio.gather(active_turn, return_exceptions=True),
                    timeout=_ACTIVE_TURN_ABORT_WAIT_SECONDS,
                )
        self._notification_task = None
        with suppress(TimeoutError, asyncio.CancelledError, Exception):
            await asyncio.wait_for(
                self._execution.stop(),
                timeout=_ACTIVE_TURN_ABORT_WAIT_SECONDS,
            )

        # 3. Run existing AgentLoop.close order while retaining the execution lease.
        try:
            try:
                await self._loop.close(
                    cancel_background=True,
                    background_task_cause="resident shutdown",
                )
            finally:
                with suppress(Exception):
                    self._loop.tool_registry.background_tasks.begin_shutdown(
                        "resident shutdown"
                    )
                    await self._loop.tool_registry.background_tasks.close()
                with suppress(Exception):
                    await self._account_homes.close()
        finally:
            # 4. Release session execution lease and home writer leases AFTER owned cleanup.
            with suppress(Exception):
                await asyncio.to_thread(self._composition.opened.store.close)
            await asyncio.to_thread(_release_manager_leases, self._manager)
            self._closed = True
            self._exit_code = exit_code
            self._process_state = (
                "failed"
                if exit_code in {EXIT_POLICY_INVALID, EXIT_STORAGE_OR_RUNTIME_ERROR}
                else "stopped"
            )
            self._inbox_turn_state = "idle"
            # 5. Publish terminal health after owned cleanup and lease release.
            try:
                await self._publish_health_now()
            except (ResidentHealthError, OSError):
                if self._on_health_change is not None:
                    self._on_health_change(self.health())


__all__ = [
    "EXIT_OK",
    "EXIT_POLICY_INVALID",
    "EXIT_PROJECT_OR_RELAY_INVALID",
    "EXIT_SESSION_INVALID",
    "EXIT_SESSION_OWNED",
    "EXIT_SIGINT",
    "EXIT_STORAGE_EPOCH",
    "EXIT_STORAGE_OR_RUNTIME_ERROR",
    "EXIT_USAGE",
    "RESIDENT_HEALTH_REASONS",
    "ResidentExit",
    "ResidentHealth",
    "ResidentHealthReason",
    "ResidentSession",
    "ResidentStartupError",
]
