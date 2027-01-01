"""One owner releases every child registration: each route through the public interface."""

from __future__ import annotations

import asyncio

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from zeta.agent import resume_child, run_consumer, runner
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.provider_failover import ChildFailover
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
    # test-contract: seam observe each built child loop without changing it.
    monkeypatch.setattr(runner, "_build_child_loop", record_loop)
    # test-contract: seam observe each resumed child loop without changing it.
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


def _codex(backend):
    backend.provider, backend.model = "codex", "gpt-5.6-sol"
    return backend


def _root(store):
    return AgentLoop(_codex(FakeBackend([])), store, skill_catalog=SkillCatalog.empty())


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
    original = AgentLoop._ensure_step_delivery

    async def ensure(self, *args, **kwargs):
        if self.agent_depth == 0:
            return await original(self, *args, **kwargs)
        failed.append(self)
        raise RuntimeError("step delivery unavailable")

    # test-contract: seam fail construction after the child AgentLoop exists.
    monkeypatch.setattr(AgentLoop, "_ensure_step_delivery", ensure)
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
@pytest.mark.parametrize("step", ["finalize_background_agent", "close_questions", "drain_terminal", "publish_completion"])
async def test_background_finalize_failure_still_releases_everything(tmp_path, monkeypatch, registry, step):
    from zeta.agent.conversation_channel import ConversationChannel

    async def fail(*args, **kwargs):
        raise OSError(f"{step} failed")

    owner_type = ConversationStore if step == "finalize_background_agent" else ConversationChannel
    # test-contract: seam fail one publish step of the background finalizer.
    monkeypatch.setattr(owner_type, step, fail)
    child_backend = _codex(FakeBackend([ScriptedTurn([TextContent("child done")])]))
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *_a, **_kw: (child_backend, None))
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = _root(store)
        owner = loop._background_owner
        try:
            run_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn")
            watcher = owner._watchers[run_id]
            await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="child finalizer ends")
            await assert_released(owner, registry)
        finally:
            await await_or_fail(loop.close(), what="close root")


@pytest.mark.asyncio
async def test_sibling_release_during_close_questions_keeps_both_notices(tmp_path, monkeypatch, registry):
    """X's close_questions produces into the root card of X's open question; B ends in that window."""
    from zeta.agent.conversation_channel import ConversationChannel

    gates = [asyncio.Event(), asyncio.Event()]
    backends = [
        _codex(GatedBackend([ScriptedTurn([TextContent(f"{name} done")])], gate, asyncio.Event()))
        for name, gate in zip("XB", gates, strict=True)
    ]
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *_a, **_kw: (backends.pop(0), None))
    held, hold = asyncio.Event(), asyncio.Event()
    produce = ConversationChannel._produce_to_target
    ids = {}

    async def hold_first_close(self, target, item, /):
        if item.kind == "child_question_close" and item.data["child_instance_id"] == ids["X"] and not held.is_set():
            held.set()
            await await_or_fail(hold.wait(), what="test releases X's close_questions")
        return await produce(self, target, item)

    handed = asyncio.Event()
    take_deliveries = ConversationChannel.released_deliveries

    def note_handoff(self, store, /):
        deliveries = take_deliveries(self, store)
        if deliveries:
            handed.set()
        return deliveries

    # test-contract: seam hold X's first close_questions produce (into the root target).
    monkeypatch.setattr(ConversationChannel, "_produce_to_target", hold_first_close)
    # test-contract: seam observe B's store close taking over X's held delivery.
    monkeypatch.setattr(ConversationChannel, "released_deliveries", note_handoff)
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = _root(store)
        owner = loop._background_owner
        try:
            for name in "XB":
                ids[name] = await await_or_fail(
                    runner.spawn_child(loop, agent_type="general", task=name, cwd=None), what=f"spawn {name}",
                )
            await await_or_fail(owner.conversation_channel.publish_question(
                child_instance_id=ids["X"], question_id="q-x", question="continue?", options=None,
            ), what="X asks root")
            b_watcher = owner._watchers[ids["B"]]
            gates[0].set()
            await await_or_fail(held.wait(), what="X closes its questions")
            gates[1].set()
            # B ends and closes its store, or its store close waits for X's delivery; both must keep X's notice.
            handoff = asyncio.ensure_future(asyncio.wait_for(handed.wait(), hang_guard(10)))
            try:
                await await_or_fail(
                    asyncio.wait({b_watcher, handoff}, return_when=asyncio.FIRST_COMPLETED),
                    what="B ends or hands X's delivery to its store close",
                )
            finally:
                handoff.cancel()
            assert b_watcher.done() or handed.is_set(), "B neither ended nor handed X's delivery to its store close"
            hold.set()
            await await_or_fail(owner.wait(), what="both children complete")
            notices = store.agent_completion_notifications_by_child()
            assert {name: notices[run_id].data["status"] for name, run_id in ids.items() if run_id in notices} == {
                "X": "completed", "B": "completed",
            }, "a sibling's store close dropped X's completion notice"
            await assert_released(owner, registry)
        finally:
            hold.set()
            for gate in gates:
                gate.set()
            await await_or_fail(loop.close(), what="close root")


def _account_session(tmp_path):
    """A root session with a real pinned codex account, so each child gets a failover owner."""
    from tests.support.credentials import named_account_credentials
    from tests.test_accounts_exhaustion import _codex_token
    from zeta.accounts import SessionAccountContext
    from zeta.accounts.store import AccountId, AccountStore
    from zeta.core.session import SessionManager
    from zeta.oauth import OAuthTokens
    from zeta.storage_format import advance

    home = tmp_path / "home"
    advance(home, expected_epoch=0)
    account = AccountId("codex", "first")
    named_account_credentials(home, "codex", "first").save(OAuthTokens(_codex_token("first"), "refresh", 4_000_000_000))
    AccountStore(home).set_default(account)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="gpt-5.6-sol", cwd=tmp_path)
    return opened, manager, SessionAccountContext.load(home, manager, opened.metadata)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["release", "provider_recovery", "failover", "failover_restart"])
async def test_adopted_grandchild_follows_its_live_parent(tmp_path, monkeypatch, registry, scenario):
    """Root -> background B -> background C; B ends while C runs, so the root adopts C."""
    from zeta.agent.recovery_lease import activate_agent_children

    gate, entered = asyncio.Event(), asyncio.Event()
    b_backend = _codex(FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("spawn-c", "agent", {"prompt": "c work", "description": "C", "background": True})]),
        ScriptedTurn([TextContent("B done")]),
        # The finish gate holds B while C runs; B hands C to its parent.
        ScriptedTurn(tool_calls=[ToolCall("handoff", "agent_handoff", {"reason": "C runs on", "outputs": "C reports"})]),
        ScriptedTurn([TextContent("B handed off")]),
    ]))
    c_backend = _codex(GatedBackend([ScriptedTurn([TextContent("C done")])], gate, entered))
    backends = {0: b_backend, 1: c_backend}
    monkeypatch.setattr(runner, "resolve_child_backend", lambda loop, *_a, **_kw: (backends[loop.agent_depth], None))
    failovers = {}

    def record_failover(*args, **kwargs):
        failover = ChildFailover(*args, **kwargs)
        failovers[failover._run_id] = failover
        return failover

    # test-contract: seam keep the failover owner the runner builds for each child.
    monkeypatch.setattr(runner, "ChildFailover", record_failover)
    opened, manager, accounts = await asyncio.to_thread(_account_session, tmp_path)
    store = opened.store
    loop = _root(store)
    loop.manager, loop.session_metadata = manager, opened.metadata
    loop.account_context = loop.tool_registry.account_context = accounts
    root, session_id = store.session_dir.parent, store.session_id
    with store:
        owner = loop._background_owner
        closed = False
        try:
            b_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="b work", cwd=None), what="spawn B")
            # B does not wait for C's model call, so B can end and unregister its watcher first.
            b_watcher = owner._watchers[b_id]
            await await_or_fail(entered.wait(), what="C runs")
            c_id = next(run_id for run_id in registry["stores"] if run_id != b_id)
            b_store = registry["stores"][b_id]
            await await_or_fail(asyncio.gather(b_watcher, return_exceptions=True), what="B ends")
            assert owner.controls_child(store, c_id)
            assert store.agent_completion_notifications_by_child()[b_id].data["status"] == "completed"
            if scenario == "release":
                await await_or_fail(owner.wait_for_store_closes(), what="close B store")
                assert b_store.directory_fd == -1, "the dead parent store stays open"
                await assert_released(owner, registry, live=frozenset({c_id}))
            elif scenario == "provider_recovery":
                run = owner.run_transition(c_id)
                # test-contract: seam drive the provider-recovery owner the completion run calls.
                suspending = asyncio.create_task(run.provider_suspend("server_error", 0.0))
                try:
                    async with asyncio.timeout(hang_guard(10)):  # C suspends
                        while run._provider_phase != "provider_suspended":
                            await asyncio.sleep(0)
                    await await_or_fail(
                        run.provider_probe_result(run._provider_episode, "probe_success", run._retry_schedule),
                        what="C recovers",
                    )
                    await await_or_fail(suspending, what="C resumes its turn")
                finally:
                    suspending.cancel()
                kinds = [row.data["kind"] for row in store.agent_notifications(pending_only=False)
                         if row.data.get("child_instance_id") == c_id]
                assert "child_suspended" in kinds and "child_recovered" in kinds, kinds
                if b_store.directory_fd != -1:
                    assert not [row for row in b_store.agent_notifications(pending_only=False)
                                if row.data.get("child_instance_id") == c_id], "notice landed in the dead parent"
            else:
                target = FakeBackend([ScriptedTurn([TextContent("C done")])])
                target.provider, target.model = "anthropic", "claude-opus-5-5"
                # test-contract: seam point the marker (S3) as the failover owner does after a hold.
                refused = await await_or_fail(
                    failovers[c_id]._point_marker(target, target.model, {}, c_backend.model), what="point marker",
                )
                assert refused is None
                saved = store.agent_children()[c_id]["resume"]
                assert (saved["provider"], saved["model"]) == ("anthropic", "claude-opus-5-5"), saved
            if scenario == "failover_restart":
                await await_or_fail(loop.close(), what="suspend C with the root")
                closed = True
            else:
                gate.set()
                await await_or_fail(owner.wait(), what="C completes")
                await assert_released(owner, registry)
        finally:
            gate.set()
            if not closed:
                await await_or_fail(loop.close(), what="close root")
    if scenario != "failover_restart":
        return
    models = []

    def resumed(_loop, model, **_kw):
        models.append(model)
        backend = FakeBackend([ScriptedTurn([TextContent("C done")])])
        backend.provider, backend.model = "anthropic", model
        return backend, None

    monkeypatch.setattr(resume_child, "resolve_child_backend", resumed)
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _root(store)
        try:
            await await_or_fail(activate_agent_children(loop), what="resume C")
            assert models == ["claude-opus-5-5"]
            await await_or_fail(loop._background_owner.wait(), what="resumed C completes")
        finally:
            await await_or_fail(loop.close(), what="close restarted root")

async def _suspended_child(tmp_path, monkeypatch) -> tuple[str, str]:
    """Spawn one background child, park it, and suspend it with its parent."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def park(*args, **kwargs):
        entered.set()
        await await_or_fail(release.wait(), what="original child runs until shutdown")

    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store, monkeypatch.context() as first:
        first.setattr(run_consumer, "consume_run", park)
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
            await await_or_fail(resume_child.resume_agent_children(loop, {}), what="repeat resume")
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

    # The retry row undoes only these seams, not the registry fixture's.
    seams = pytest.MonkeyPatch()
    # test-contract: seam interrupt resume at one real await of its owner.
    if point == "reconcile_after_restart":
        seams.setattr(resume_child, point, before(resume_child.reconcile_after_restart))
    else:
        seams.setattr(ChildRunTransitionOwner, point, before(getattr(ChildRunTransitionOwner, point)))
    if point == "hold_at_limit":
        def exhausted_control(limit, path):
            control = ChildTurnControl(1, path)
            control.restore_used = lambda used: ChildTurnControl.restore_used(control, 1)
            return control

        seams.setattr(resume_child, "turn_control_for", exhausted_control)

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
                seams.undo()
                _resumed_backend(monkeypatch)
                await await_or_fail(resume_child.resume_agent_children(loop, {}), what="resume again")
                assert owner.owns_running(run_id), "the second resume of a released id is refused"
            elif point in NOT_INSTALLED:
                await assert_released(owner, registry)
            else:
                await await_or_fail(loop.close(), what="close root")
                closed = True
                await assert_released(owner, registry)
            assert not backend.calls or point in INSTALLED
        finally:
            seams.undo()
            if not closed:
                await await_or_fail(loop.close(), what="close root")
