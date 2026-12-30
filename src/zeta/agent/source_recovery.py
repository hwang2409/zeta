"""A child-only parent for the common recovery scheduler, not a root runtime."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from ..core.session_tree_budget import ExternalHarnessBudgetRefusal, SessionTreeBudget
from ..core.store._child_runs import child_run_segments
from ..durable_roles.records import RoleError, RoleRef
from ..runtime.offload import await_joined_offload
from ..runtime.prompt import RuntimePrompt
from .result_payload import ChildResultPayloadMixin

if TYPE_CHECKING:
    from ..core.session_execution import OwnerSurface
    from ..core.store import ConversationStore
    from ..durable_roles.references import Permit
    from ..durable_roles.source_execution import SourceExecution
    from ..runtime.loop import AgentLoop
    from ..tools.registry import ToolRegistry


class SourceRecovery(ChildResultPayloadMixin):
    """Admit an original tree with a current generation-and-scope permit.

    The claim adapter acquires a private child-source lease and supplies the
    original source policy/registry. It keeps the store and role fence alive
    until the successor has closed and joined this tree. Permission covers
    exact runs (including any descendants admitted); it is not inherited from
    presence in a role document. No root delivery flow or event bridge is installed.
    """

    agent_instance_id = backend = configured_model = capture_recorder = telemetry = None
    explicit_finish = plan_mode = False
    _mcp_bindings: tuple[()] = ()

    def __init__(
        self, source: SourceExecution, registry: ToolRegistry, permit: Permit, *,
        token_budget: int, retained_tail: int, max_agent_depth: int,
        stall_notice_minutes: float, child_prompt: RuntimePrompt,
    ) -> None:
        if (
            registry.session_store is not source.store
            or registry.account_context is not source.account_context
            or registry.project_id != source.project_id
        ):
            raise RoleError("original child policy required")
        self.source = source
        self.tool_registry = registry
        self._permit = permit
        self.store = source.store
        self._background_owner = source.owner
        self.account_context = source.account_context
        self.root_project_id = source.project_id
        self.root_session_dir = source.root_dir
        self.active_home = str(source.home)
        self.project_registry = registry.project_registry
        self._child_lineage_publisher = source.lineage_publisher
        self.context_assembler = SimpleNamespace(
            token_budget=token_budget, retained_tail=retained_tail,
            record_descendant_usage=lambda _: None,
        )
        self._child_prompt = child_prompt
        self.max_agent_depth = max_agent_depth
        self.stall_notice_minutes = stall_notice_minutes
        self._agent_child_stores: dict[str, ConversationStore] = {}
        self._agent_child_turns: dict[str, int] = {}
        self._agent_child_types: dict[str, str] = {}
        self._background_child_watchers: dict[str, asyncio.Task[Any]] = {}
        self._background_child_cancellers: dict[str, Any] = {}
        self._tracked_tasks: set[asyncio.Task[Any]] = set()
        self._children_recovered = False
        self._scheduler: AgentLoop | None = None
        self._budget_recovered = False

    def assert_authorized(self) -> None:
        if self._permit(self.source.root_id, None) is not True:
            raise RoleError("role source recovery unavailable")
        self.source.assert_owned()

    def admit(self, store: ConversationStore, key: str, marker: dict[str, Any]) -> bool:
        self.assert_authorized()
        try:
            root_id = self.source.root_id
            ref = RoleRef("child", root_id, marker["child_instance_id"])
            if key != ref.item_id or self._permit(root_id, ref) is not True:
                return False
            expected = self.root_session_dir
            for number in child_run_segments(root_id, ref.item_id):
                expected = expected / "agents" / str(number)
            # Adoption can move the marker up without moving the directory.
            return (
                expected == Path(marker["child_session_path"])
                and store.session_dir != expected
                and expected.is_relative_to(store.session_dir)
            )
        except (KeyError, TypeError, ValueError):
            return False

    async def claim(self, scheduler: AgentLoop, surface: OwnerSurface) -> None:
        if self._scheduler is not None and self._scheduler is not scheduler:
            raise RoleError("child source already scheduled")

        def claim() -> None:
            self.assert_authorized()
            self.source.execution.claim_child_source_runtime()

        # Register cleanup inside the joined task even if activation is canceled.
        async def install() -> None:
            if self._scheduler is None:
                await await_joined_offload(claim)
                self._scheduler = scheduler
                self._background_owner.child_owner_surface = surface
                self.store.bind_owner_thread()
            if self._budget_recovered:
                return
            budget = self.source.tree_budget
            if budget is None:
                probe = SessionTreeBudget(self.source.home, self.source.root_id, self.source.execution.epoch)
                if (await probe.durable_state()).owner_required:
                    raise RoleError("original child budget authority required")
            else:
                await budget.recover(self.source.execution)
            self._budget_recovered = True

        from .background_lifecycle import _complete_despite_cancellation

        task = asyncio.create_task(install())
        if await _complete_despite_cancellation(task):
            raise asyncio.CancelledError

    async def close(self, scheduler: AgentLoop) -> None:
        if self._scheduler is not scheduler:
            return
        # Never close the borrowed root store or release the external role fence.
        try:
            await self._background_owner.close_children()
        finally:
            try:
                await self._background_owner.wait_for_store_closes()
            finally:
                await await_joined_offload(self._background_owner.store_leases.close)
                tasks = tuple(self._tracked_tasks)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    def _skill_prompt_base(self) -> RuntimePrompt:
        return self._child_prompt

    def _create_task(self, coroutine):
        task = asyncio.create_task(coroutine)
        self._tracked_tasks.add(task)
        task.add_done_callback(self._tracked_tasks.discard)
        return task

    def _publish_background_event(self, event):
        self._background_owner.publish_event(event)

    async def close_backend(self, backend, *, stage):
        await self._scheduler.close_backend(backend, stage=stage)

    async def prepare_session_tree_budget(self):
        return self.source.tree_budget

    async def check_external_child_budget(self) -> None:
        budget = self.source.tree_budget
        if budget is not None and (await budget.durable_state()).state == "active":
            raise ExternalHarnessBudgetRefusal()


def recovery_source_of(loop: object) -> SourceRecovery | None:
    if isinstance(loop, SourceRecovery):
        return loop
    source = getattr(loop, "_recovery_source", None)
    return source if isinstance(source, SourceRecovery) else None
