"""Recover an authenticated launcher request through its local durable owners."""

from pathlib import Path

from ..authority import AuthorityPolicy, wire
from ..config.home_settings import load_launch_settings
from ..core.session_operation import InitialSessionSettings
from ..core.session_operation.transaction import PreparedInitialSession
from ..core.slash import resolve_session_budget
from ..runtime.offload import await_joined_offload
from ..storage_format import StorageFeature, feature_enabled
from . import storage
from .headless import start_resident
from .policy import Headless, PolicyRefusal, load_node_config
from .provision import provision_resident
from .request import RegisteredSubdir, Spawn, Worktree
from .reservation import SpawnReservation
from .state import ReceiptJoin, Refusal, State, TransitionRefused

_FAILURES = {State.FAILED, State.UNAVAILABLE, State.CRASHED, State.RETIRING}


def _config(home, device, *, expected_home_fd=None):
    with storage._existing_home(home, write=False, expected_home_fd=expected_home_fd) as transaction:
        return load_node_config(transaction.fd, device_id=device)


def _scope(config, request):
    selection = config.select(request)
    if not isinstance(selection.adapter, Headless) or isinstance(request.workspace, Worktree):
        raise PolicyRefusal("launcher_unavailable")
    return selection


def require_supported(inbox, target, request, *, expected_home_fd):
    wire.require(feature_enabled(inbox.observed_epoch, StorageFeature.ORCHESTRATOR_LAUNCHER), "feature_disabled")
    home = inbox.registry.root.parent
    try:
        config = _config(home, target.device_id, expected_home_fd=expected_home_fd)
        if isinstance(request, Spawn):
            _scope(config, request)
        else:
            owner = SpawnReservation(home, target.device_id, request.spawn_operation_digest)
            row = owner.snapshot(expected_home_fd=expected_home_fd)
            wire.require((row["project_id"], row["node_session_id"], row["adapter"]) == (
                target.project_id, target.session_id, "headless",
            ), "target_mismatch")
    except (OSError, PolicyRefusal) as exc:
        raise wire.AuthorityRefusal("launcher_unavailable") from exc


def _prepare(manager, request, selection):
    project = manager.project_registry.show_project(request.project_id)
    root = project.canonical_integration_root
    wire.require(root is not None, "launcher_unavailable")
    root = Path(root)
    wire.require(root.resolve(strict=True) == root and root.is_dir(), "launcher_unavailable")
    cwd = root / request.workspace.path if isinstance(request.workspace, RegisteredSubdir) else root
    wire.require(cwd.resolve(strict=True) == cwd and cwd.is_dir(), "launcher_unavailable")
    settings = load_launch_settings(manager.home, cwd).settings
    provider, model = selection.profile.provider, selection.model
    budget, pinned = resolve_session_budget(0, False, provider, model, settings.token_budget)
    return PreparedInitialSession(
        InitialSessionSettings(provider, model, str(cwd), "allow" if settings.yolo and not settings.enforce_approvals else "ask"),
        project_id=request.project_id, tool_allow=settings.tool_allow, tool_deny=settings.tool_deny,
        tool_allow_layers=settings.tool_allow_layers, compaction_budget=budget, budget_pinned=pinned,
    )


async def dispatch(manager, entry, request):
    target = entry["target"]
    home, device = manager.home, target["device_id"]
    authority = AuthorityPolicy(home, sessions=manager)
    deadline = wire.timestamp(entry["dispatch"]["expires_at"])
    rid = entry["join"]["receipt_id"]
    config = await await_joined_offload(_config, home, device)
    wire.require(authority._now() < deadline, "expired")
    if isinstance(request, Spawn):
        select = _scope(config, request)
        owner = await await_joined_offload(SpawnReservation.reserve, home, config, request,
                                          ReceiptJoin(**entry["join"]), slug=device, node_session=target["session_id"])
        row = await await_joined_offload(owner.snapshot)
        if row["lifecycle"]["state"] == State.RESERVED:
            prepared = await await_joined_offload(_prepare, manager, request, select)
            await provision_resident(owner, config, request, authority, manager, prepared)
    else:
        owner = SpawnReservation(home, device, request.spawn_operation_digest)
        row = await await_joined_offload(owner.snapshot)
        wire.require((row["project_id"], row["node_session_id"], row["adapter"]) == (
            target["project_id"], target["session_id"], "headless",
        ), "target_mismatch")
        progress = await await_joined_offload(owner.control_progress, request, rid)
        if request.action == "stop":
            if progress is None:
                wire.require(row["lifecycle"]["state"] != State.STOPPING, "operation_busy")
            if progress is not None and progress.state == State.STOPPED:
                return State.STOPPED, True
            life = await await_joined_offload(owner.stop_resident, rid)
            exact = await await_joined_offload(owner.control_progress, request, rid)
            return life.state, exact is not None and exact.state == State.STOPPED

        if progress is None:
            await await_joined_offload(owner.reserve_restart, authority, rid, config)

    def reconcile():
        life = owner.observe_exit()
        row = owner.snapshot()
        if life.state in {State.SESSION_READY, State.STARTING} and row["process"] is None:
            start_resident(owner, config)
            return State.STARTING, False
        terminal = life.state in _FAILURES or life.state == State.READY
        if isinstance(request, Spawn) and request.initial_work is not None and life.state == State.READY:
            # The resident owns witness/deletion. It may already have changed the custody row.
            return entry["state"], False
        return life.state, terminal

    try:
        return await await_joined_offload(reconcile)
    except TransitionRefused as exc:
        if exc.reason is not Refusal.OPERATION_BUSY:
            raise
        return exc.reason, False
