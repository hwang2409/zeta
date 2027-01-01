"""Child-only execution authority borrowed from original role sources.

The successor owns scheduling, not the source root's ingress. Its adapter
must hold the live role-generation fence and the source stores open through
use, and join source writers before withdrawing a context. This module does
not acquire ownership, compose a root runtime, or grant access to a source.
Resolve on each admission/projection, off-loop; do not cache authorized routes.
"""

from __future__ import annotations

import os
from dataclasses import InitVar, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from ..core.child_spawn_operation import ChildSpawnOperationIdentity, ParentGeneration
from ..core.session_execution import StaleSessionOwnerError
from .records import RoleError, RoleRef, check_id
from .references import authorize_roots, open_roots, resolve_refs

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from ..accounts.session import SessionAccountContext
    from ..agent.background_owner import BackgroundAgentOwner
    from ..agent.conversation_channel import ConversationChannel
    from ..core.delivery_tool_policy._deferred import DeferredPolicies
    from ..core.session_execution import SessionExecutionLease
    from ..core.session_links import ChildLineagePublisher
    from ..core.session_tree_budget import SessionTreeBudget
    from ..core.store import ConversationStore
    from .references import Permit

_UNAVAILABLE = "role source route unavailable"


def _directory_identity(fd: int) -> tuple[int, int]:
    info = os.fstat(fd)
    return info.st_dev, info.st_ino


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class SourceExecution:
    """Bind one leased original tree; never substitute successor dependencies.

    The scheduler supplies already reconstructed account and budget authority
    (None only if absent), and a permit for admitting this exact source root.
    These are borrowed runtime objects, not a serialized handoff or a grant.
    """

    home: Path
    project_id: str
    root_id: str
    store: ConversationStore
    owner: BackgroundAgentOwner
    account_context: SessionAccountContext | None
    tree_budget: SessionTreeBudget | None
    lineage_publisher: ChildLineagePublisher | None
    permit: InitVar[Permit]
    parent_generation: ParentGeneration = field(init=False)
    execution: SessionExecutionLease = field(init=False)
    policies: DeferredPolicies = field(init=False)
    channel: ConversationChannel = field(init=False)

    def __post_init__(self, permit: Permit) -> None:
        check_id(self.root_id)
        with open_roots(self.home, self.project_id, (self.root_id,), (), permit) as fds:
            try:
                generation = ParentGeneration.from_store(self.store)
                execution = self.store.execution_lease
                execution.assert_owned()
                if (
                    self.store.session_dir.absolute() != self.root_dir
                    or self.store._storage_lease.home.absolute() != self.home.absolute()
                    or generation.session_id != self.root_id
                    or generation.directory_identity != _directory_identity(fds[self.root_id])
                    # A store may retain a supplied lease; check which inode it fences.
                    or execution._owned.identity != generation.directory_identity
                ):
                    raise RoleError(_UNAVAILABLE)
            except (OSError, ValueError):
                raise RoleError(_UNAVAILABLE) from None
            self._verify_lineage(execution)
            object.__setattr__(self, "parent_generation", generation)
            object.__setattr__(self, "execution", execution)
            object.__setattr__(self, "policies", self.owner.deferred_policies)
            object.__setattr__(self, "channel", self.owner.conversation_channel)

    @property
    def root_dir(self) -> Path:
        return self.home.absolute() / "sessions" / self.root_id

    def _verify_lineage(self, execution: SessionExecutionLease) -> None:
        channel = self.owner.conversation_channel
        if (
            self.owner.notification_store is not self.store
            or self.owner.deferred_policies.root is not self.store
            or channel._root_store is not self.store
            or channel._owner is not self.owner
        ):
            raise RoleError(_UNAVAILABLE)
        accounts = self.account_context
        if accounts is not None and (
            accounts.home.absolute() != self.home.absolute()
            or accounts.metadata.session_id != self.root_id
            or accounts.metadata.project_id != self.project_id
        ):
            raise RoleError(_UNAVAILABLE)
        budget = self.tree_budget
        if budget is not None and (
            budget.root_session_id != self.root_id
            or budget._home.absolute() != self.home.absolute()
            or budget._incarnation != execution.epoch
        ):
            raise RoleError(_UNAVAILABLE)
        lineage = self.lineage_publisher
        if lineage is not None and (
            lineage._root_session_dir.absolute() != self.root_dir
            or lineage._storage_lease.home.absolute() != self.home.absolute()
        ):
            raise RoleError(_UNAVAILABLE)

    def assert_owned(self) -> None:
        """Recheck the original store capability, not the role-generation fence."""
        try:
            self.execution.assert_owned()
            if self.store.execution_lease is self.execution and (
                ParentGeneration.from_store(self.store) == self.parent_generation
            ):
                return
        except (OSError, ValueError):
            pass
        raise RoleError(_UNAVAILABLE)

    def retain_delivery_lease(self) -> SessionExecutionLease:
        """Pin the original execution lock through an admitted delivery, off-loop."""
        try:
            self.assert_owned()
            # Retain checks the exact capability again under the registry lock.
            # A close between the generation check and this pin refuses admission.
            return self.execution.retain()
        except StaleSessionOwnerError as exc:
            raise RoleError(_UNAVAILABLE) from exc


class ChildAction(StrEnum):
    SEND = "send"
    STEER = "steer"
    CANCEL = "cancel"
    QUESTION = "question"
    APPROVAL = "approval"
    HISTORY = "history"
    REPLAY = "replay"
    EVENT = "event"


@dataclass(frozen=True, slots=True)
class ChildRoute:
    source: SourceExecution
    run_id: str
    action: ChildAction


def _owned_source(sources: Mapping[str, SourceExecution], root_id: str) -> SourceExecution:
    source = sources.get(root_id)
    if source is None or source.root_id != root_id:
        raise RoleError(_UNAVAILABLE)
    source.assert_owned()
    return source


def route_child(
    sources: Mapping[str, SourceExecution], run_id: str, action: ChildAction, *,
    permit: Callable[[ChildAction, str, RoleRef | None], bool],
) -> ChildRoute:
    """Require current root and exact run authority for the selected action.

    The adapter binds permit to canonical visibility/control checks, role-owned
    coverage and any narrower causal item/scope (e.g. the question being answered).
    Presence in sources is not authorization. The chosen runtime owner still
    decides operation eligibility (e.g. whether a run currently accepts send).
    """
    try:
        if type(action) is not ChildAction or type(run_id) is not str:
            raise RoleError(_UNAVAILABLE)
        ref = RoleRef("child", run_id.partition(":")[0], run_id)
        authorize_roots((), (ref,), lambda root, item: permit(action, root, item))
        source = _owned_source(sources, ref.source_root)
        resolve_refs({ref.source_root: source.store.directory_fd}, (ref,), source.project_id)
        source.assert_owned()
    except ValueError:
        raise RoleError(_UNAVAILABLE) from None
    return ChildRoute(source, ref.item_id, action)


@dataclass(frozen=True, slots=True)
class ReservedSpawn:
    """Routing identity of an unmaterialized durable reservation, not a request."""

    source_root: str
    operation_id: str

    def __post_init__(self) -> None:
        check_id(self.source_root)
        # Validate the existing operation ID contract; the launch adapter passes
        # the original wire params to IdempotentSpawnSession, not this empty map.
        ChildSpawnOperationIdentity.from_wire(self.operation_id, {})


@dataclass(frozen=True, slots=True)
class ReservedSpawnRoute:
    source: SourceExecution
    reservation: ReservedSpawn


def route_reserved_spawn(
    sources: Mapping[str, SourceExecution], reservation: ReservedSpawn, *,
    permit: Callable[[ReservedSpawn], bool],
) -> ReservedSpawnRoute:
    """Route only the exact authorized durable reservation; no current-root fallback.

    The lane adapter verifies current source/policy scope and that the exact
    reservation is still owned under the fence before calling existing spawn.
    """
    if type(reservation) is not ReservedSpawn or permit(reservation) is not True:
        raise RoleError(_UNAVAILABLE)
    return ReservedSpawnRoute(_owned_source(sources, reservation.source_root), reservation)
