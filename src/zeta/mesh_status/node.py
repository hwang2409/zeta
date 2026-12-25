"""Make a joined device a working node: preflight, node session, canary, supervisor.

The home-level preflight runs before the node session exists; the resident's own
read-only target validation runs after it (session-level: relay address, senders,
provider and model, settings, inbox, tool policy), before the canary's first relay call.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path

from ..authority import wire as w
from ..authority.join import JoinResult
from ..config.settings import SettingsError
from ..core.session import (
    SessionManager,
    account_home,
    login_home,
    read_session_metadata,
)
from ..core.session_files import SessionError
from ..core.session_operation import InitialSessionSettings, OperationIdentity
from ..core.session_operation.transaction import PreparedInitialSession
from ..core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
)
from ..core.slash import resolve_session_budget
from ..first_run import LaunchInput, NeedsSetup, check
from ..models.catalog import default_model
from ..project_errors import ProjectRegistryError
from ..resident import (
    EXIT_PROJECT_OR_RELAY_INVALID,
    EXIT_SESSION_OWNED,
    ResidentHealthError,
    ResidentSession,
    ResidentStartupError,
    read_resident_health,
)
from .receiver import EVENT_CHANGED, subscribe
from .supervisor import Supervisor, SupervisorError, Unit

CANARY_SECONDS = 60.0
HEALTH_SECONDS = 60.0
_HEALTH_POLL_SECONDS = 0.5
SETUP_REASONS = ("project_registration", "provider_login", "tcc", "launcher_config", "supervisor_permission")
# The operation identity carries the resident budget, so a retry with other limits conflicts.
_NODE_PARAMS = {
    "session_tree_budget": asdict(RESIDENT_LIMITS),
    "session_tree_budget_window": {**RESIDENT_WINDOW_POLICY.to_wire(), "assignment_limit": RESIDENT_ASSIGNMENT_LIMIT},
}
CANARY_HINT = (
    "likely causes: the active policy has no status.publish grant for this device, "
    "the device certificate is not installed or valid here, or mesh/device.json is missing or invalid"
)


class NodeSetupRequired(Exception):
    """One closed setup reason and one exact next action; nothing was changed."""

    def __init__(self, reason: str, action: str) -> None:
        w.enum(reason, SETUP_REASONS)
        super().__init__(reason)
        self.reason, self.action = reason, action


class NodeRefused(Exception):
    """The node session cannot be used as is; join changes nothing it did not create."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(code)
        self.code, self.detail = code, detail


def _refused(code: str, node: _Node, unit: Unit, supervisor: Supervisor) -> NodeRefused:
    detail = {
        "node_session_conflict": (f"session {node.session_id} does not have relay address {node.relay_address} "
                                  f"and senders [{', '.join(node.senders)}]; join never edits them"),
        "relay_address_conflict": f"another session on this home holds {node.relay_address}",
        "node_session_busy": (f"another process has session {node.session_id} open; stop it (a supervised node: "
                              f"{supervisor.stop_command(unit)}, unit {unit.path}), then rerun zeta mesh join"),
    }[code]
    return NodeRefused(code, detail)


@dataclass(frozen=True, slots=True)
class _Node:
    session_id: str
    project_id: str
    relay_address: str
    senders: tuple[str, ...]
    operation_id: str


def _node(join: JoinResult) -> _Node:
    # The device id, not the key id: a renewed key keeps the same node session and unit.
    operation_id = w.sha(b"zeta.mesh.node-session-op.v1\0" + join.device_id.encode() + join.project_id.encode())[7:39]
    return _Node(
        session_id=OperationIdentity.from_wire(operation_id, _NODE_PARAMS).session_id,
        project_id=join.project_id,
        relay_address=f"{join.device_id}/{join.project_id}/node",
        senders=(join.authority_address,),
        operation_id=operation_id,
    )


def _close_manager(manager: SessionManager) -> None:
    with suppress(Exception):
        manager._storage_lease.close()
    if manager.project_registry is not None:
        with suppress(Exception):
            manager.project_registry._storage_lease.close()


def _setup_action(setup: NeedsSetup) -> str:
    commands = [step.command for steps in setup.recoveries for step in steps[:1]]
    return commands[0] if commands else setup.action or "set provider and model in settings.toml"


def _preflight_home(home: Path, node: _Node, supervisor: Supervisor, executable: Path) -> PreparedInitialSession:
    """Read-only checks that need no node session; return the session's initial settings."""
    manager = SessionManager(home, owner_surface="headless")
    try:
        registry = manager.project_registry
        try:
            project = None if registry is None else registry.show_project(project_id=node.project_id)
        except (ProjectRegistryError, OSError):
            project = None
        root = None if project is None or project.canonical_integration_root is None else Path(
            project.canonical_integration_root)
    finally:
        _close_manager(manager)
    if root is None or not root.is_dir():
        raise NodeSetupRequired("project_registration", (
            f"register project {node.project_id} on this device with a canonical integration root "
            "(zeta project create <name> --scope local --canonical-integration-root <dir>); "
            "the invite --project must name that project id"))
    blocked = next((path for path in (root, home) if supervisor.background_blocked(path)), None)
    if blocked is not None:
        raise NodeSetupRequired("tcc", (
            f"move {blocked} out of ~/Desktop, ~/Documents, ~/Downloads and /Volumes "
            f"(or grant {executable} Full Disk Access in System Settings), then rerun zeta mesh join"))
    try:
        ready = check(LaunchInput(home=home, account_home=account_home(home), cwd=root, user_home=login_home()))
    except SettingsError as exc:
        raise NodeSetupRequired("launcher_config", f"{exc}; fix settings.toml, then rerun zeta mesh join") from None
    except ValueError as exc:  # an unknown provider name
        raise NodeSetupRequired("provider_login", f"{exc}; set provider and model in settings.toml") from None
    if isinstance(ready, NeedsSetup):
        if ready.reason in ("home_unsafe", "settings_malformed", "settings_unsafe"):
            raise NodeSetupRequired("launcher_config", _setup_action(ready))
        raise NodeSetupRequired("provider_login", _setup_action(ready))
    if not (executable.is_absolute() and executable.is_file() and os.access(executable, os.X_OK)):
        raise NodeSetupRequired("launcher_config", f"install the zeta command at {executable}")
    if not supervisor.available():
        raise NodeSetupRequired("supervisor_permission", supervisor.permission_action())
    config = ready.config
    model = config.model or default_model(config.provider) or "unknown"
    budget, pinned = resolve_session_budget(0, False, config.provider, model, config.token_budget)
    return PreparedInitialSession(
        InitialSessionSettings(
            config.provider, model, str(root), "allow" if config.yolo and not config.enforce_approvals else "ask",
            RESIDENT_LIMITS, RESIDENT_WINDOW_POLICY, RESIDENT_ASSIGNMENT_LIMIT,
        ),
        project_id=node.project_id, tool_allow=config.tool_allow, tool_deny=config.tool_deny,
        tool_allow_layers=config.tool_allow_layers, compaction_budget=budget, budget_pinned=pinned,
    )


def _require_node(metadata, node: _Node) -> None:
    w.require((metadata.project_id, metadata.parent_session_id, metadata.relay_address,
               tuple(metadata.relay_assignment_senders)) == (
        node.project_id, None, node.relay_address, node.senders), "node_session_conflict")


def _bind(manager: SessionManager, opened, node: _Node) -> None:
    """Give a new node session its address and senders; never change an existing one's."""
    metadata = opened.metadata
    w.require(metadata.project_id == node.project_id and metadata.parent_session_id is None, "node_session_conflict")
    if metadata.relay_address is None:
        try:
            manager.set_relay_address(metadata, node.relay_address)
        except SessionError as exc:
            if str(exc) == "relay_address_conflict":
                raise w.AuthorityRefusal("relay_address_conflict") from None
            raise
    if metadata.relay_address == node.relay_address and not metadata.relay_assignment_senders:
        manager.set_relay_assignment_senders(metadata, node.senders)
    _require_node(metadata, node)


async def _node_session(home: Path, node: _Node, prepared: PreparedInitialSession) -> None:
    manager = await asyncio.to_thread(SessionManager, home, owner_surface="headless")
    try:
        operation = await manager.create_or_recover_operation(node.operation_id, _NODE_PARAMS, prepare=lambda: prepared)
        try:
            await asyncio.to_thread(_bind, manager, operation.opened, node)
        finally:
            await asyncio.to_thread(operation.close)
    finally:
        await asyncio.to_thread(_close_manager, manager)


def _session_setup(exc: ResidentStartupError) -> Exception:
    if exc.exit_code == EXIT_SESSION_OWNED:
        return w.AuthorityRefusal("node_session_busy")
    reason = "project_registration" if exc.exit_code == EXIT_PROJECT_OR_RELAY_INVALID else "launcher_config"
    return NodeSetupRequired(reason, f"{exc}; fix it, then rerun zeta mesh join")


async def _first_status(owner) -> str | None:
    """A new node session has no local status, and the heartbeat only refreshes one: publish it.

    A rerun's stored status that was not delivered is sent again now, not at the next heartbeat.
    Returns the refusal code when the status cannot be signed (the owner swallows heartbeat refusals).
    """
    if owner is None:
        return "setup_required"
    try:
        local = await owner.request("get", {})
        if local["status"] is None:
            await owner.request("publish", {"lanes": [], "blockers": [], "recent_merges": [], "expected_revision": 0})
        elif local["delivery"] != "sent":
            owner.changed()
    except w.AuthorityRefusal as exc:
        return exc.code
    except OSError as exc:
        return f"local status unreadable: {exc.strerror or type(exc).__name__}"
    return None


async def _canary(home: Path, node: _Node, *, seconds: float,
                  relay_transport: object | None) -> tuple[str, str | None]:
    """Run the node resident in-process until its first `sent` status, or `seconds` pass.

    The first publish is `pending` and an early send can fail before the relay joins,
    so only `sent` stops early; a timeout reports the last delivery result.
    """
    event_loop = asyncio.get_running_loop()
    sent = asyncio.Event()
    last: list[str] = []
    refusal = None

    def record(delivery: str) -> None:
        last.append(delivery)
        if delivery == "sent":
            sent.set()

    def sink(event: str, body: dict) -> None:
        if event == EVENT_CHANGED and body["session_id"] == node.session_id:
            event_loop.call_soon_threadsafe(record, body["delivery"])

    unsubscribe = subscribe(home, sink)
    try:
        try:
            resident = await ResidentSession.open(home, node.session_id, node.project_id,
                                                  relay_transport=relay_transport)
        except ResidentStartupError as exc:
            raise _session_setup(exc) from None
        try:
            with suppress(TimeoutError):
                async with asyncio.timeout(seconds):
                    refusal = await _first_status(resident.loop.mesh_status_owner)
                    if refusal is None:
                        await sent.wait()
        finally:
            await resident.close("canary")
    finally:
        unsubscribe()
    if sent.is_set():
        return "sent", None
    return next((result for result in reversed(last) if result in ("failed", "not_joined")), "failed"), refusal


def _live(home: Path, session_id: str) -> str | None:
    try:
        return read_resident_health(home, session_id).process["state"]
    except (ResidentHealthError, OSError):
        return None


async def _wait_live(home: Path, session_id: str, seconds: float) -> str | None:
    state = await asyncio.to_thread(_live, home, session_id)
    with suppress(TimeoutError):
        async with asyncio.timeout(seconds):
            while state not in ("ready", "degraded"):
                await asyncio.sleep(_HEALTH_POLL_SECONDS)
                state = await asyncio.to_thread(_live, home, session_id)
    return state


async def run_node(
    home: Path, join: JoinResult, *, emit: Callable[[str], None], supervisor: Supervisor | None = None,
    executable: Path | None = None, relay_transport: object | None = None,
    canary_seconds: float = CANARY_SECONDS, health_seconds: float = HEALTH_SECONDS,
) -> int:
    """Run the node steps after trust is installed. Raises NodeSetupRequired or NodeRefused."""
    home = home.absolute()
    supervisor = Supervisor() if supervisor is None else supervisor
    executable = Path(sys.executable).parent / "zeta" if executable is None else executable
    node = _node(join)
    prepared = await asyncio.to_thread(_preflight_home, home, node, supervisor, executable)
    try:
        unit = supervisor.unit(home, node.session_id, node.project_id, executable)
    except ValueError:
        raise NodeSetupRequired("launcher_config", f"use a zeta home and command path without control characters: {home}") from None
    try:
        return await _run(home, join, node, prepared, unit, supervisor, emit, relay_transport,
                          canary_seconds, health_seconds)
    except w.AuthorityRefusal as exc:
        if exc.code not in ("node_session_conflict", "relay_address_conflict", "node_session_busy"):
            raise
        raise _refused(exc.code, node, unit, supervisor) from None


async def _run(home, join, node, prepared, unit, supervisor, emit, relay_transport, canary_seconds, health_seconds):
    supervised = await asyncio.to_thread(lambda: supervisor.installed(unit) and supervisor.loaded(unit))
    if supervised:
        # The supervised resident owns the session: check it read-only, as a renew reuses it.
        metadata = await asyncio.to_thread(read_session_metadata, home / "sessions", node.session_id)
        _require_node(metadata, node)
        if not join.already_joined:
            # A new certificate: restart so the resident signs with the installed key.
            try:
                await asyncio.to_thread(supervisor.start, unit, replaced=True)
            except SupervisorError:
                raise NodeSetupRequired("supervisor_permission", supervisor.permission_action()) from None
            emit(f"supervisor restarted for the new certificate: {unit.path}")
    else:
        await _node_session(home, node, prepared)
        emit(f"node session {node.session_id} at {node.relay_address}")
        result, refusal = await _canary(home, node, seconds=canary_seconds, relay_transport=relay_transport)
        if refusal is not None:
            emit(f"canary failed: the node could not sign a status ({refusal}); {CANARY_HINT}")
            return 1
        if result != "sent":
            emit(f"canary {result}: no status reached the relay in {canary_seconds:g} s; {CANARY_HINT}")
            return 1
        emit(f"canary sent to {join.status_recipient} (relay accepted it; the recipient may still "
             f"need {join.authority_address} and {node.relay_address} in its relay_assignment_senders)")
        try:
            replaced = await asyncio.to_thread(supervisor.install, unit)
            await asyncio.to_thread(supervisor.start, unit, replaced=replaced)
        except SupervisorError:
            raise NodeSetupRequired("supervisor_permission", supervisor.permission_action()) from None
        emit(f"supervisor {'installed' if replaced else 'unchanged'}: {unit.path}")
    state = await _wait_live(home, node.session_id, health_seconds)
    if state in ("ready", "degraded"):
        emit(f"node live: session {node.session_id} ({state})")
        return 0
    emit(f"node not live after {health_seconds:g} s (health {state or 'absent'}); "
         f"check zeta resident health --session {node.session_id}")
    return 1
