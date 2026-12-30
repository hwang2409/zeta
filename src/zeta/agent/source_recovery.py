"""A child-only parent for the common recovery scheduler, not a root runtime."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from ..core.session_tree_budget import ExternalHarnessBudgetRefusal, SessionTreeBudget
from ..core.store._child_runs import child_run_segments
from ..durable_roles.records import RoleError, RoleRef
from ..runtime.offload import JoinedLifetime
from ..runtime.prompt import RuntimePrompt
from .pending_delivery import StepDeliveryFlow
from .result_payload import ChildResultPayloadMixin

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from ..core.session_execution import OwnerSurface, SessionExecutionLease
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
    presence in a role document. Claiming installs one root StepDeliveryFlow on
    the original store for child receipts and notices, with no wake sink, root
    runtime, or event bridge; closing or releasing the source lease unregisters it.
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
        self._step_delivery: StepDeliveryFlow | None = None
        self._lease_close_callback: Callable[[], None] | None = None
        self._closed = False
        self._source_deliveries: set[asyncio.Future[None]] = set()

    def is_claimed_by(self, scheduler: AgentLoop) -> bool:
        return self._scheduler is scheduler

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

    @asynccontextmanager
    async def _delivery_fence(self) -> AsyncIterator[None]:
        settled = asyncio.get_running_loop().create_future()
        self._source_deliveries.add(settled)
        lifetime = JoinedLifetime()
        lease: SessionExecutionLease | None = None

        async def retain() -> None:
            nonlocal lease
            def admit() -> SessionExecutionLease:
                self.assert_authorized()
                return self.source.retain_delivery_lease()

            lease = await asyncio.to_thread(admit)

        try:
            await lifetime.join("source delivery admission", retain())
            if lifetime.error is None:
                try:
                    yield
                except BaseException as exc:  # noqa: BLE001 - preserve produce outcome through release
                    lifetime.record("source delivery", exc)
            if lease is not None:
                await lifetime.join("source delivery lease release", asyncio.to_thread(lease.close))
            lifetime.finish()
        finally:
            self._source_deliveries.discard(settled)
            settled.set_result(None)

    async def _install_delivery_flow(self, lifetime: JoinedLifetime) -> None:
        if self._step_delivery is not None:
            return
        channel = self._background_owner.conversation_channel
        if channel.has_delivery_flow(None):
            raise RoleError("child source already has a root delivery flow")
        flow = StepDeliveryFlow(
            self.store,
            causal_episodes=self._background_owner.causal_episodes,
            deferred_policies=self._background_owner.deferred_policies,
        )
        loop = asyncio.get_running_loop()
        revoked = False

        def evict() -> None:
            nonlocal revoked
            revoked = True
            channel._evict_delivery_flow(None, flow)

        def on_lease_close() -> None:
            # The lease callback can run on a thread closing the borrowed store.
            try:
                loop.call_soon_threadsafe(evict)
            except RuntimeError:
                pass  # no delivery loop remains

        def watch_lease() -> bool:
            self.assert_authorized()
            return self.source.execution.add_close_callback(on_lease_close)

        watched = False
        try:
            await flow.initialize()
            watched = await asyncio.to_thread(watch_lease)
            if not watched or revoked:
                raise RoleError("role source recovery unavailable")
            channel.register_delivery_flow(None, flow, loop=loop, fence=self._delivery_fence)
            self._step_delivery = flow
            self._lease_close_callback = on_lease_close
        except BaseException as exc:  # noqa: BLE001 - release the partial installation
            lifetime.record("source delivery flow installation", exc)
            if watched:
                await lifetime.step("source close callback removal", asyncio.to_thread(
                    self.source.execution.remove_close_callback, on_lease_close,
                ))
            await lifetime.step("source durable writer release", asyncio.to_thread(self.store.release_durable_writer))

    async def _unregister_delivery_flow(self, lifetime: JoinedLifetime) -> None:
        flow = self._step_delivery
        callback = self._lease_close_callback
        self._step_delivery = None
        self._lease_close_callback = None
        if flow is not None:
            channel = self._background_owner.conversation_channel
            await lifetime.step("source delivery flow withdrawal", channel.unregister_delivery_flow(None, flow=flow))
        if self._source_deliveries:
            await lifetime.step("source deliveries join", asyncio.gather(*self._source_deliveries))
        if callback is not None:
            await lifetime.step("source close callback removal", asyncio.to_thread(
                self.source.execution.remove_close_callback, callback,
            ))

    async def claim(self, scheduler: AgentLoop, surface: OwnerSurface) -> None:
        if self._closed:
            raise RoleError("role source recovery unavailable")
        if self._scheduler is not None and self._scheduler is not scheduler:
            raise RoleError("child source already scheduled")

        def claim_runtime() -> None:
            self.assert_authorized()
            self.source.execution.claim_child_source_runtime()

        lifetime = JoinedLifetime()
        previous_flow = self._step_delivery

        # Register cleanup inside the joined task even if activation is canceled.
        async def install() -> None:
            if self._scheduler is None:
                if self._background_owner.conversation_channel.has_delivery_flow(None):
                    raise RoleError("child source already has a root delivery flow")
                await asyncio.to_thread(claim_runtime)
                self._scheduler = scheduler
                self._background_owner.child_owner_surface = surface
                self.store.bind_owner_thread()
            if not self._budget_recovered:
                budget = self.source.tree_budget
                if budget is None:
                    probe = SessionTreeBudget(self.source.home, self.source.root_id, self.source.execution.epoch)
                    if (await probe.durable_state()).owner_required:
                        raise RoleError("original child budget authority required")
                else:
                    await budget.recover(self.source.execution)
                self._budget_recovered = True
            await self._install_delivery_flow(lifetime)

        await lifetime.join("source claim", install())
        if lifetime.error is not None and self._step_delivery is not previous_flow:
            async def rollback() -> None:
                await lifetime.step("source delivery flow unregister", self._unregister_delivery_flow(lifetime))
                await lifetime.step("source durable writer release", asyncio.to_thread(self.store.release_durable_writer))

            await lifetime.join("source claim rollback", rollback())
        lifetime.finish()

    async def close(self, scheduler: AgentLoop, *, lifetime: JoinedLifetime | None = None) -> None:
        if self._scheduler is not scheduler:
            return

        outcome = JoinedLifetime() if lifetime is None else lifetime

        # Never close the borrowed root store or release the external role fence.
        async def shutdown() -> None:
            self._closed = True
            owner = self._background_owner
            close_children = (
                owner.close_children(join_registrations=True)
                if scheduler._role_opened is not None else owner.close_children()
            )
            await outcome.step("source child close", close_children)
            await outcome.step("source store close wait", self._background_owner.wait_for_store_closes())
            await outcome.step("source delivery flow unregister", self._unregister_delivery_flow(outcome))
            tasks = tuple(self._tracked_tasks)
            for task in tasks:
                task.cancel()
            await outcome.step("source tracked task cleanup", asyncio.gather(*tasks, return_exceptions=True))
            await outcome.step("source store lease close", asyncio.to_thread(self._background_owner.store_leases.close))
            await outcome.step("source durable writer release", asyncio.to_thread(self.store.release_durable_writer))

        if lifetime is None:
            await outcome.join("source close", shutdown())
            outcome.finish()
        else:
            await shutdown()  # the successor already joins this lifetime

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
