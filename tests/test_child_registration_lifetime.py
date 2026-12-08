"""One owner releases every child registration: each route through the public interface."""

from __future__ import annotations

import asyncio

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from zeta.agent import resume_child, runner
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog


class GatedBackend(FakeBackend):
    """Scripted backend whose every call waits for one test-owned gate."""

    def __init__(self, turns, gate: asyncio.Event, entered: asyncio.Event):
        super().__init__(turns)
        self.gate, self.entered = gate, entered

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.entered.set()
        await await_or_fail(self.gate.wait(), what="gated child model call")
        async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event


@pytest.fixture
def registry(monkeypatch):
    """Record every child registration and built child loop through the real owners."""
    seen = {"stores": {}, "loops": []}
    begin_run = BackgroundAgentOwner.begin_run
    build = runner._build_child_loop

    def record_run(self, instance_id, store, *args, **kwargs):
        seen["stores"][instance_id] = store
        return begin_run(self, instance_id, store, *args, **kwargs)

    async def record_loop(*args, **kwargs):
        result = await build(*args, **kwargs)
        seen["loops"].append(result[0])
        return result

    # test-contract: seam observe registrations without changing them.
    monkeypatch.setattr(BackgroundAgentOwner, "begin_run", record_run)
    monkeypatch.setattr(runner, "_build_child_loop", record_loop)
    monkeypatch.setattr(resume_child, "_build_child_loop", record_loop)
    return seen


async def assert_released(owner: BackgroundAgentOwner, seen, live=frozenset()):
    """I1-I4: nothing of a released child stays in the tree, the channel, or open."""
    channel = owner.conversation_channel
    assert set(channel._delivery_targets) <= {None} | live
    assert set(channel._wakes) <= live
    assert owner.active_instance_ids == live
    assert set(owner.project_context_loops) <= {owner._child_stores[i].session_id for i in live}
    await await_or_fail(owner.wait_for_store_closes(), what="close released child stores")
    for run_id, store in seen["stores"].items():
        if run_id not in live:
            assert store.directory_fd == -1, f"released child store {run_id} stays open"
    live_stores = {seen["stores"][i] for i in live}
    for child in seen["loops"]:
        if child.store not in live_stores:
            assert child._closed, f"released child loop {child.agent_instance_id} stays open"


async def _turn(loop, prompt):
    return [event async for event in loop.run_turn(prompt, origin=MessageOrigin.USER)]


@pytest.mark.asyncio
async def test_sequential_foreground_children_release_their_delivery_flow(tmp_path, registry):
    turns = []
    for index in range(3):
        turns += [
            ScriptedTurn(tool_calls=[ToolCall(f"agent-{index}", "agent", {"prompt": "p", "description": f"d{index}"})]),
            ScriptedTurn([TextContent(f"child {index} done")]),
            ScriptedTurn([TextContent(f"parent {index} done")]),
        ]
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = AgentLoop(FakeBackend(turns), store, skill_catalog=SkillCatalog.empty())
        try:
            for index in range(3):
                await await_or_fail(_turn(loop, f"go {index}"), what=f"foreground child {index}")
            assert set(loop._background_owner.conversation_channel._delivery_targets) == {None}
            await assert_released(loop._background_owner, registry)
        finally:
            await await_or_fail(loop.close(), what="close root")


@pytest.mark.asyncio
async def test_foreground_construction_failure_releases_the_built_flow(tmp_path, monkeypatch, registry):
    failed = []
    original = AgentLoop.refresh_live_config

    async def refresh(self, *args, **kwargs):
        if self.agent_depth == 0:
            return await original(self, *args, **kwargs)
        failed.append(self)
        raise RuntimeError("live config unavailable")

    # test-contract: seam fail construction after the child AgentLoop exists.
    monkeypatch.setattr(AgentLoop, "refresh_live_config", refresh)
    turns = [
        ScriptedTurn(tool_calls=[ToolCall("agent-1", "agent", {"prompt": "p", "description": "d"})]),
        ScriptedTurn([TextContent("parent done")]),
    ]
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = AgentLoop(FakeBackend(turns), store, skill_catalog=SkillCatalog.empty())
        try:
            await await_or_fail(_turn(loop, "go"), what="foreground child fails")
            assert [child.agent_depth for child in failed] == [1]
            assert failed[0]._closed
            await assert_released(loop._background_owner, registry)
        finally:
            await await_or_fail(loop.close(), what="close root")


@pytest.mark.asyncio
async def test_background_child_success_releases_everything(tmp_path, monkeypatch, registry):
    child_backend = FakeBackend([ScriptedTurn([TextContent("child done")])])
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *_a, **_kw: (child_backend, None))
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        owner = loop._background_owner
        try:
            await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn")
            await await_or_fail(owner.wait(), what="child completes")
            await assert_released(owner, registry)
        finally:
            await await_or_fail(loop.close(), what="close root")


@pytest.mark.asyncio
async def test_adopted_grandchild_releases_the_dead_parent_store(tmp_path, monkeypatch, registry):
    gate, entered = asyncio.Event(), asyncio.Event()
    b_backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("spawn-c", "agent", {"prompt": "c work", "description": "C", "background": True})]),
        ScriptedTurn([TextContent("B done")]),
    ])
    c_backend = GatedBackend([ScriptedTurn([TextContent("C done")])], gate, entered)
    backends = {0: b_backend, 1: c_backend}
    monkeypatch.setattr(runner, "resolve_child_backend", lambda loop, *_a, **_kw: (backends[loop.agent_depth], None))
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        owner = loop._background_owner
        try:
            b_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="b work", cwd=None), what="spawn B")
            await await_or_fail(entered.wait(), what="C runs")
            c_id = next(run_id for run_id in registry["stores"] if run_id != b_id)
            b_watcher = owner._watchers[b_id]
            await await_or_fail(asyncio.gather(b_watcher, return_exceptions=True), what="B ends")
            assert owner.controls_child(store, c_id)
            await await_or_fail(owner.wait_for_store_closes(), what="close B store")
            assert registry["stores"][b_id].directory_fd == -1, "the dead parent store stays open"
            await assert_released(owner, registry, live=frozenset({c_id}))
            gate.set()
            await await_or_fail(owner.wait(), what="C completes")
            await assert_released(owner, registry)
        finally:
            gate.set()
            await await_or_fail(loop.close(), what="close root")


def _codex(backend):
    backend.provider, backend.model = "codex", "gpt-5.6-sol"
    return backend


def _root(store):
    return AgentLoop(_codex(FakeBackend([])), store, skill_catalog=SkillCatalog.empty())


async def _suspended_child(tmp_path, monkeypatch) -> tuple[str, str]:
    """Spawn one background child, park it, and suspend it with its parent."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def park(*args, **kwargs):
        entered.set()
        await await_or_fail(release.wait(), what="original child runs until shutdown")

    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store, monkeypatch.context() as first:
        first.setattr(runner, "consume_run", park)
        first.setattr(runner, "consume_child", park)
        loop = _root(store)
        try:
            run_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn")
            await await_or_fail(entered.wait(), what="child runs")
        finally:
            try:
                await await_or_fail(loop.close(), what="suspend child with its parent")
            finally:
                release.set()
        return store.session_id, run_id


def _resumed_backend(monkeypatch, *turns):
    backend = _codex(FakeBackend(list(turns) or [ScriptedTurn([TextContent("resumed done")])]))
    monkeypatch.setattr(resume_child, "resolve_child_backend", lambda *_a, **_kw: (backend, None))
    return backend


@pytest.mark.asyncio
async def test_resumed_child_success_releases_everything(tmp_path, monkeypatch, registry):
    from zeta.agent.recovery_lease import activate_agent_children

    session_id, run_id = await _suspended_child(tmp_path, monkeypatch)
    backend = _resumed_backend(monkeypatch)
    with ConversationStore(tmp_path / "sessions", session_id=session_id, cwd=tmp_path) as store:
        loop = _root(store)
        owner = loop._background_owner
        try:
            await await_or_fail(activate_agent_children(loop), what="resume child")
            # A second pass for the same marker is a no-op while the child runs.
            await await_or_fail(resume_child.resume_agent_children(loop), what="repeat resume")
            await await_or_fail(owner.wait(), what="resumed child completes")
            assert len(backend.calls) == 1
            await assert_released(owner, registry)
            owner.unregister(run_id)  # a repeated release finds nothing
            await assert_released(owner, registry)
        finally:
            await await_or_fail(loop.close(), what="close root")


NOT_INSTALLED = ("persist_suspension", "repair_activation_notice", "reconcile_after_restart", "hold_at_limit")
INSTALLED = ("reconcile_questions", "activate_recovered")


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "point"), [
    *((action, point) for action in ("cancel", "fail") for point in (*NOT_INSTALLED, *INSTALLED)),
    ("retry", "hold_at_limit"),
])
async def test_resume_interrupted_at_each_await_leaks_nothing(tmp_path, monkeypatch, registry, action, point):
    from zeta.agent.child_run_owner import ChildRunTransitionOwner
    from zeta.agent.recovery_lease import activate_agent_children
    from zeta.agent.turn_limit import ChildTurnControl

    session_id, run_id = await _suspended_child(tmp_path, monkeypatch)
    backend = _resumed_backend(monkeypatch)
    entered = asyncio.Event()

    async def interrupt():
        entered.set()
        if action != "cancel":
            raise OSError("storage failed at " + point)
        await await_or_fail(asyncio.Event().wait(), what="the test cancels resume here")

    def before(original):
        async def wrapped(*args, **kwargs):
            await interrupt()
            return await original(*args, **kwargs)
        return wrapped

    # test-contract: seam interrupt resume at one real await of its owner.
    if point == "reconcile_after_restart":
        monkeypatch.setattr(resume_child, point, before(resume_child.reconcile_after_restart))
    else:
        monkeypatch.setattr(ChildRunTransitionOwner, point, before(getattr(ChildRunTransitionOwner, point)))
    if point == "hold_at_limit":
        def exhausted_control(limit, path):
            control = ChildTurnControl(1, path)
            control.restore_used = lambda used: ChildTurnControl.restore_used(control, 1)
            return control

        monkeypatch.setattr(resume_child, "turn_control_for", exhausted_control)

    with ConversationStore(tmp_path / "sessions", session_id=session_id, cwd=tmp_path) as store:
        loop = _root(store)
        owner = loop._background_owner
        closed = False
        try:
            resuming = asyncio.create_task(activate_agent_children(loop))
            await await_or_fail(entered.wait(), what=f"resume reaches {point}")
            if action == "cancel":
                resuming.cancel()
            with pytest.raises(asyncio.CancelledError if action == "cancel" else OSError):
                await await_or_fail(resuming, what="interrupted resume ends")
            if action == "retry":
                # The same run id registers again in this process.
                monkeypatch.undo()
                _resumed_backend(monkeypatch)
                await await_or_fail(resume_child.resume_agent_children(loop), what="resume again")
                assert owner.owns_running(run_id), "the second resume of a released id is refused"
            elif point in NOT_INSTALLED:
                await assert_released(owner, registry)
            else:
                await await_or_fail(loop.close(), what="close root")
                closed = True
                await assert_released(owner, registry)
            assert not backend.calls or point in INSTALLED
        finally:
            if not closed:
                await await_or_fail(loop.close(), what="close root")
