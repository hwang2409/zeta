from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.notification_fixtures import bind_notice_owner
from tests.support.owned import await_or_fail
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.pending_delivery import FollowUpQueued, StepDeliveryFlow, send_to_run
from zeta.core.store import ConversationStore
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills.catalog import SkillCatalog
from zeta.tools.ask_parent import register_ask_parent
from zeta.tools.registry import ToolRegistry
from zeta.tui.render import render_event


def _setup(tmp_path: Path):
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(parent.session_dir / "agents", session_id="1", cwd=tmp_path)
    handle = "parent:1"
    parent.register_agent_child(
        ToolCall("agent-1", "agent", {"prompt": "work", "description": "worker"}),
        child_session_path=str(child.session_dir),
        description="worker",
        agent_type="worker",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    owner = BackgroundAgentOwner(parent)
    watcher = asyncio.create_task(asyncio.sleep(60))
    owner.register(
        handle,
        watcher.cancel,
        watcher,
        parent_store=parent,
        active_store=child,
    )
    bind_notice_owner(owner, child, handle)
    channel = getattr(owner, "conversation_channel", None)
    if channel is not None:
        channel.register_loop(handle)
        channel.register_delivery_flow(
            None,
            StepDeliveryFlow(
                parent, wake_sink=lambda _source: channel.wake(None)
            ),
        )
        channel.register_delivery_flow(
            handle,
            StepDeliveryFlow(
                child, wake_sink=lambda _source: channel.wake(handle)
            ),
        )
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        session_store=child,
        skill_catalog=SkillCatalog.empty(),
    )
    if channel is None:
        register_ask_parent(
            registry,
            parent_store=parent,
            child_store=child,
            child_instance_id=handle,
            notify_parent=lambda: None,
        )
    else:
        register_ask_parent(
            registry,
            channel=channel,
            child_instance_id=handle,
        )
    return parent, child, registry, handle, owner


@pytest.mark.asyncio
async def test_ask_parent_returns_after_durable_question_without_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent, child, registry, handle, owner = _setup(tmp_path)
    publication_started = asyncio.Event()
    allow_publication = asyncio.Event()
    persisted = asyncio.Event()
    channel = owner.conversation_channel
    original_publish = channel.publish_question

    async def observe_publish(**kwargs):
        publication_started.set()
        await await_or_fail(
            allow_publication.wait(),
            what="allow durable ask_parent question",
        )
        result = await original_publish(**kwargs)
        persisted.set()
        return result

    monkeypatch.setattr(channel, "publish_question", observe_publish)
    execution = asyncio.create_task(
        registry.execute(
            ToolCall(
                "ask-1",
                "ask_parent",
                {"question": "Which approach?", "options": ["A", "B"]},
            )
        )
    )
    try:
        await await_or_fail(
            publication_started.wait(),
            what="ask_parent publication start",
        )
        assert not execution.done(), "ask_parent acknowledged before persistence"
        allow_publication.set()
        await await_or_fail(persisted.wait(), what="durable ask_parent question")
        result = await await_or_fail(execution, what="ask_parent tool result")

        questions = parent.agent_notifications()
        assert result["isError"] is False
        assert "continue your work" in result["content"][0]["text"]
        assert len(questions) == 1
        assert questions[0].data["kind"] == "child_question"
        assert questions[0].data["child_instance_id"] == handle
        assert questions[0].data["status"] == "pending"
        child_prompts = await await_or_fail(
            asyncio.to_thread(child.pending_prompts),
            what="read unanswered child prompts",
        )
        assert child_prompts == []
    finally:
        allow_publication.set()
        if not execution.done():
            execution.cancel()
        await await_or_fail(
            asyncio.gather(execution, return_exceptions=True),
            what="ask_parent test cleanup",
        )
        owner.cancel_all()
        await registry.close()
        child.close()
        parent.close()


@pytest.mark.asyncio
async def test_ordinary_agent_send_is_not_consumed_as_question_answer(
    tmp_path: Path,
) -> None:
    parent, child, registry, handle, owner = _setup(tmp_path)
    ask = await await_or_fail(
        registry.execute(
            ToolCall("ask-1", "ask_parent", {"question": "Can I proceed?"})
        ),
        what="ask_parent tool result",
    )
    assert ask["isError"] is False

    send_error = await await_or_fail(
        send_to_run(
            parent,
            handle,
            "Proceed",
            owner=owner,
            channel=owner.conversation_channel,
        ),
        what="ordinary child follow-up",
    )
    assert isinstance(send_error, FollowUpQueued)
    prompts = await await_or_fail(
        asyncio.to_thread(child.pending_prompts),
        what="read child prompts",
    )
    assert [entry.data["text"] for entry in prompts] == ["Proceed"]
    assert len(parent.agent_notifications()) == 1
    owner.cancel_all()


@pytest.mark.asyncio
async def test_ask_parent_schema_and_handler_reject_oversized_question(
    tmp_path: Path,
) -> None:
    _parent, _child, registry, _handle, owner = _setup(tmp_path)
    schema = next(item for item in registry.schemas if item["name"] == "ask_parent")
    properties = schema["parameters"]["properties"]
    assert properties["question"]["maxLength"] == 4_000
    assert properties["kind"]["enum"] == ["question", "note", "decision", "blocker"]

    result = await registry.execute(
        ToolCall("ask-1", "ask_parent", {"question": "x" * 4_001})
    )
    assert result["isError"] is True
    assert "too long" in result["content"][0]["text"]
    owner.cancel_all()


@pytest.mark.parametrize("kind", ["note", "decision", "blocker"])
@pytest.mark.asyncio
async def test_no_reply_note_delivery_and_retry(tmp_path: Path, kind: str) -> None:
    parent, child, registry, handle, owner = _setup(tmp_path)
    channel = owner.conversation_channel
    await channel.unregister_delivery_flow(None)
    flow = StepDeliveryFlow(parent)
    channel.register_delivery_flow(None, flow)
    live = []
    owner.event_sink = live.append
    arguments = {"question": "Full update for the parent\nsecond line", "kind": kind}
    try:
        bad = await registry.execute(ToolCall("bad", "ask_parent", {**arguments, "options": ["A"]}))
        assert bad["isError"] and "options apply only to questions" in bad["content"][0]["text"]
        assert not parent.agent_notifications(pending_only=False)
        result = await registry.execute(ToolCall("update", "ask_parent", arguments))
        assert not result["isError"] and result["structuredContent"] is None
        assert not channel.has_pending_question(handle)
        [row] = parent.agent_notifications(pending_only=False)
        assert row.data["kind"] == "child_idle"
        assert row.data["text"].endswith(arguments["question"])
        assert parent.agent_latest_updates()[handle] == row.data["text"]
        priority = kind != "note"
        assert ("display_only" not in row.data) == priority
        assert flow.has_pending_edge == priority
        assert flow.pending_ids() == ((row.id,) if priority else ())
        assert (await flow.admit_terminal("idle_wake")).pending == priority
        first = await flow.prepare_request("idle_start", [])
        retry = await flow.prepare_request("retry", [])
        assert first.messages == retry.messages
        assert first.notification_ids == retry.notification_ids == ((row.id,) if priority else ())
        if priority:
            assert not live
            assert any(
                item["text"] == row.data["text"]
                for message in retry.messages for item in message.metadata.get("notifications", ())
            )
            assert len((await flow.acknowledge_active()).notifications) == 1
        else:
            assert not first.messages
            [event] = live
            assert event.data == {"notification_id": row.id, **row.data}
            assert event.row_seq == row.seq
        assert not flow.pending_ids()
    finally:
        owner.cancel_all()
        await registry.close()
        child.close()
        parent.close()


@pytest.mark.asyncio
async def test_child_finish_and_cancel_withdraw_pending_questions(
    tmp_path: Path,
) -> None:
    parent, child, _registry, handle, owner = _setup_without_loop(tmp_path)
    try:
        channel = owner.conversation_channel
        for reason in ("finished", "canceled"):
            await channel.publish_question(
                child_instance_id=handle,
                question_id=reason,
                question=f"Question before {reason}?",
                options=None,
            )
            assert channel.has_pending_question(handle)
            assert (handle, reason) in parent.delivery_fold.question_cards
            assert await channel.close_questions(handle, reason=reason) == 1
            assert not channel.has_pending_question(handle)
            assert (handle, reason) not in parent.delivery_fold.question_cards

        assert not parent.agent_notifications(), "a root withdrawal is board-only, never pending"
        pending = [
            entry for entry in parent.agent_notifications(pending_only=False)
            if entry.data["kind"] == "child_question_withdrawn"
        ]
        assert [entry.data["child_disposition"] for entry in pending] == ["board_only", "board_only"]
        for entry in pending:
            assert render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=entry.data)) is None
        assert [entry.data["text"] for entry in pending] == [
            "question withdrawn: child finished",
            "question withdrawn: child canceled",
        ]
    finally:
        owner.cancel_all()
        parent.close()
        child.close()


@pytest.mark.asyncio
async def test_resume_closes_question_for_child_that_no_longer_runs_once(
    tmp_path: Path,
) -> None:
    parent, child, _registry, handle, owner = _setup_without_loop(tmp_path)
    child.mark_agent_parent("agent-1", agent_type="worker")
    await owner.conversation_channel.publish_question(
        child_instance_id=handle,
        question_id="resume-question",
        question="Still there?",
        options=None,
    )
    parent_path = parent.session_dir
    parent.close()
    child.close()

    resumed = ConversationStore(
        parent_path.parent, session_id=parent_path.name, cwd=tmp_path
    )
    loop = AgentLoop(
        FakeBackend([]), resumed, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    await loop.activate()
    assert [entry.data["kind"] for entry in resumed.agent_notifications()] == ["agent_completion"]
    withdrawn, = [
        entry for entry in resumed.agent_notifications(pending_only=False)
        if entry.data["kind"] == "child_question_withdrawn"
    ]
    assert withdrawn.data["child_disposition"] == "board_only"

    resumed.close()
    reopened = ConversationStore(
        parent_path.parent, session_id=parent_path.name, cwd=tmp_path
    )
    second = AgentLoop(
        FakeBackend([]), reopened, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    await second.activate()
    assert len(reopened.agent_notifications(pending_only=False)) == 3, "a second resume closes nothing again"
    assert loop is not second


@pytest.mark.asyncio
async def test_resume_with_no_child_marker_withdraws_orphaned_question(
    tmp_path: Path,
) -> None:
    parent, child, _registry, handle, owner = _setup_without_loop(tmp_path)
    await owner.conversation_channel.publish_question(
        child_instance_id=handle,
        question_id="orphan",
        question="Anyone there?",
        options=None,
    )
    parent.finish_agent_child(handle)
    parent_path = parent.session_dir
    parent.close()
    child.close()

    resumed = ConversationStore(
        parent_path.parent, session_id=parent_path.name, cwd=tmp_path
    )
    loop = AgentLoop(FakeBackend([]), resumed, skill_catalog=SkillCatalog.empty())
    await loop.activate()
    assert not resumed.agent_notifications(), "a root withdrawal is board-only, never pending"
    pending = [
        entry for entry in resumed.agent_notifications(pending_only=False)
        if entry.data["kind"] == "child_question_withdrawn"
    ]
    assert len(pending) == 1 and pending[0].data["child_disposition"] == "board_only"
    assert pending[0].data["text"] == "question withdrawn: child canceled"


@pytest.mark.asyncio
async def test_grandchild_question_wakes_direct_parent_then_routes_to_live_ancestor(
    tmp_path: Path,
) -> None:
    root = ConversationStore(tmp_path / "root")
    parent = ConversationStore(root.session_dir / "agents", session_id="1", cwd=tmp_path)
    grandchild = ConversationStore(
        parent.session_dir / "agents", session_id="1", cwd=tmp_path
    )
    owner = BackgroundAgentOwner(root)
    parent_task = asyncio.create_task(asyncio.sleep(60))
    child_task = asyncio.create_task(asyncio.sleep(60))
    owner.register(
        "root:1",
        parent_task.cancel,
        parent_task,
        parent_store=root,
        active_store=parent,
    )
    owner.register(
        "root:1:1",
        child_task.cancel,
        child_task,
        parent_store=parent,
        active_store=grandchild,
        parent_instance_id="root:1",
    )
    channel = owner.conversation_channel
    channel.register_loop("root:1")
    channel.register_delivery_flow(
        None,
        StepDeliveryFlow(root, wake_sink=lambda _source: channel.wake(None)),
    )
    channel.register_delivery_flow(
        "root:1",
        StepDeliveryFlow(
            parent, wake_sink=lambda _source: channel.wake("root:1")
        ),
    )

    bind_notice_owner(owner, grandchild, "root:1:1")
    await channel.publish_question(
        child_instance_id="root:1:1",
        question_id="direct",
        question="Direct?",
        options=None,
    )
    await asyncio.wait_for(channel.wait("root:1"), timeout=0.1)
    assert [entry.data["question_id"] for entry in parent.agent_notifications()] == [
        "direct"
    ]
    assert root.agent_notifications() == []

    owner.unregister("root:1")
    await channel.publish_question(
        child_instance_id="root:1:1",
        question_id="adopted",
        question="Ancestor?",
        options=None,
    )
    routed = root.agent_notifications()
    assert [entry.data["question_id"] for entry in routed] == ["adopted"]
    assert routed[0].data["agent_description"] == "background task"
    assert routed[0].data["orphaned_from"] == "root:1"
    assert "routing_note" not in routed[0].data
    child_task.cancel()


def _setup_without_loop(tmp_path: Path):
    parent = ConversationStore(tmp_path / "parent")
    child = ConversationStore(parent.session_dir / "agents", session_id="1", cwd=tmp_path)
    handle = "parent:1"
    parent.register_agent_child(
        ToolCall("agent-1", "agent", {"prompt": "work", "description": "worker"}),
        child_session_path=str(child.session_dir),
        description="worker",
        agent_type="worker",
        background=True,
        child_instance_id=handle,
        accepts_follow_ups=True,
    )
    owner = BackgroundAgentOwner(parent)
    owner.register(
        handle,
        lambda: None,
        None,  # type: ignore[arg-type] - watcher state is not used by this store test
        parent_store=parent,
        description="worker",
        active_store=child,
    )
    bind_notice_owner(owner, child, handle)
    channel = owner.conversation_channel
    channel.register_delivery_flow(
        None,
        StepDeliveryFlow(parent, wake_sink=lambda _source: channel.wake(None)),
    )
    channel.register_delivery_flow(
        handle,
        StepDeliveryFlow(child, wake_sink=lambda _source: channel.wake(handle)),
    )
    return parent, child, None, handle, owner
