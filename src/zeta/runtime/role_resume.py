"""Internal, authorized role resume shared by TUI and serve."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from ..accounts.home import AccountHomes
from ..accounts.session import SessionAccountContext
from ..agent.background_owner import BackgroundAgentOwner
from ..agent.source_recovery import SourceRecovery
from ..config.settings import SettingsError, load_settings
from ..core.approval import ApprovalPolicy
from ..core.session import OpenedSession, account_home
from ..core.session_links import ChildLineagePublisher
from ..core.session_tree_budget import SessionTreeBudget
from ..core.store import ConversationStore
from ..core.thread_call import run_must_complete_thread_call
from ..durable_roles import RoleConflict, RoleError, claim_role
from ..durable_roles.references import Permit
from ..durable_roles.watch_handoff import RoleWatches
from ..skills import discover_session_skills
from ..skills.agent_catalog import discover_session_agents
from ..tools.registry import ToolRegistry
from .prompt import RuntimePrompt

if TYPE_CHECKING:
    from ..core.session import SessionManager, SessionMetadata
    from ..core.session_execution import SessionExecutionLease
    from ..durable_roles import RoleRecord, RoleRef
    from ..durable_roles.host import TookOver
    from ..project_registry import ProjectRegistry
    from ..watch.effects import WatchEffects


@dataclass(frozen=True, slots=True)
class RoleSwitch:
    expected: RoleRecord | None
    switch_id: str
    refs: tuple[RoleRef, ...]
    # The name a switch stores when the role has none yet (`resolve_role`).
    name: str | None = None


@dataclass(frozen=True, slots=True)
class RoleResume:
    """A host-authorized request for one exact root, not a public resume mode.

    The host binds `permit` to the current principal. A switch request names an
    already staged root; a normal resume must match the committed pointer.
    """

    project_id: str
    role_id: str
    root_id: str
    permit: Permit = field(repr=False)
    switch: RoleSwitch | None = None
    watch_effects: WatchEffects | None = field(default=None, repr=False, compare=False)

    def open(self, manager: SessionManager, homes: AccountHomes | None) -> RoleOpenedSession:
        if self.permit(self.root_id, None) is not True:
            raise RoleError("role reference unavailable")
        registry = manager.project_registry
        if registry is None:
            raise RoleError("role project registry unavailable")
        with ExitStack() as lifetime:
            claim = lifetime.enter_context(claim_role(
                registry, self.project_id, self.role_id, name=self.switch.name if self.switch is not None else None,
            ))
            if self.switch is None:
                record = claim.read()
                if record is None or record.current_root != self.root_id:
                    raise RoleConflict("role successor changed")
                leases = claim.bind(
                    lifetime, record, self.permit, surface=manager._owner_surface, watch_effects=self.watch_effects,
                )
            else:
                switch = self.switch
                record, leases = claim.bind_successor(
                    lifetime, (switch.expected, switch.switch_id, switch.refs), self.root_id, self.permit,
                    surface=manager._owner_surface, watch_effects=self.watch_effects,
                )
            refs = frozenset(ref for ref in record.handoff.refs if ref.kind == "child")
            sources = []
            live = True

            def source_permit(root: str, ref: RoleRef | None) -> bool:
                if not live or ref is not None and ref not in record.handoff.refs:
                    return False
                leases[record.current_root].assert_owned()
                return self.permit(record.current_root, None) is True and self.permit(root, ref) is True

            def revoke() -> None:
                nonlocal live
                live = False

            owned_homes = AccountHomes() if homes is None else None
            homes = homes if homes is not None else owned_homes
            assert homes is not None
            for root in sorted({ref.source_root for ref in refs} - {record.current_root}):
                sources.append(_open_source(lifetime, manager, registry, root, leases[root], homes, source_permit))
            opened = manager.open(self.root_id, _execution_lease=leases[self.root_id])
            lifetime.callback(opened.store.close)
            watches = None if self.watch_effects is None else RoleWatches(
                self.project_id, record, source_permit, self.watch_effects, opened.store._storage_lease,
            )
            lifetime.callback(revoke)
            return RoleOpenedSession(opened.metadata, opened.store, record, tuple(sources), watches,
                                     owned_homes, lifetime.pop_all())


@dataclass(frozen=True, slots=True)
class RoleOpenedSession(OpenedSession):
    record: RoleRecord
    # Each takes the host's live `enforce_approvals`, so a source never drifts from its running root.
    sources: tuple[Callable[[bool], SourceRecovery], ...]
    watches: RoleWatches | None = field(repr=False, compare=False)
    owned_homes: AccountHomes | None = field(repr=False, compare=False)
    _lifetime: ExitStack = field(repr=False, compare=False)
    # Set by `open_root` when this open took the role over from another host.
    took_over: TookOver | None = field(default=None, compare=False)

    async def watch_receipts(self) -> tuple[dict[str, str], ...]:
        return () if self.watches is None else await run_must_complete_thread_call(self.watches.receipts)

    def close(self) -> None:
        # Called only for uncomposed setup or after the scheduler joined all writers.
        self._lifetime.close()


def close_opened(opened: OpenedSession) -> None:
    if isinstance(opened, RoleOpenedSession):
        opened.close()
    else:
        opened.store.close()


def _open_source(
    lifetime: ExitStack, manager: SessionManager, project: ProjectRegistry, root: str,
    execution: SessionExecutionLease, homes: AccountHomes, permit: Permit,
) -> Callable[[bool], SourceRecovery]:
    metadata = manager.read_metadata(root)
    store = lifetime.enter_context(ConversationStore(
        manager.sessions_dir, session_id=root, _must_exist=True, _execution_lease=execution,
        _storage_lease=manager._storage_lease,
    ))
    if store.cwd != metadata.cwd or metadata.project_id is None:
        raise RoleError("role source metadata changed")
    return partial(_prepare_source, manager, project, metadata, store, homes, permit)


def _prepare_source(
    manager: SessionManager, project: ProjectRegistry, metadata: SessionMetadata,
    store: ConversationStore, homes: AccountHomes, permit: Permit, enforce_approvals: bool,
) -> SourceRecovery:
    from ..durable_roles.source_execution import SourceExecution

    home = manager.home
    root = metadata.session_id
    project_id = metadata.project_id
    assert project_id is not None
    accounts = SessionAccountContext.load(home, manager, metadata, account_runtime=homes.open(account_home(home)))
    project_dir = Path(store.cwd) / ".zeta"
    try:
        settings = load_settings(home=home, project_dir=project_dir).settings
    except SettingsError as exc:
        raise RoleError(f"role source settings invalid: {exc}") from exc
    # The home's approval rules apply as they do in a resident, under the host's enforcement, not a
    # settings re-read. This checkpoint has no source approval routing, so an ask denies; do not
    # inherit the successor's grants.
    policy = ApprovalPolicy(
        store=store, sessions_dir=manager.sessions_dir, persistent_grants_allowed=False,
        always_allow=settings.approval_allow, always_deny=settings.approval_deny, always_ask=settings.approval_ask,
    )
    policy.asks_deny = True
    source = SourceExecution(
        home=home, project_id=project_id, root_id=root, store=store,
        owner=BackgroundAgentOwner(store), account_context=accounts,
        tree_budget=SessionTreeBudget(home, root, store.execution_lease.epoch),
        lineage_publisher=ChildLineagePublisher(project, store.session_dir, store._storage_lease), permit=permit,
    )
    registry = ToolRegistry(
        store.cwd, session_store=store, project_id=metadata.project_id, project_registry=project,
        approval_policy=policy, account_context=accounts, enforce_approvals=enforce_approvals,
        tool_allow=metadata.tool_allow, tool_deny=metadata.tool_deny, tool_allow_layers=metadata.tool_allow_layers,
        skill_catalog=discover_session_skills(home=home, project_dir=project_dir),
        agent_catalog=discover_session_agents(home=home, project_dir=project_dir),
        inbox_enabled=False,
    )
    return SourceRecovery(
        source, registry, permit, token_budget=metadata.compaction_budget,
        retained_tail=8, max_agent_depth=2, stall_notice_minutes=0,
        child_prompt=RuntimePrompt("You are a recovered child agent.", {}),
    )
