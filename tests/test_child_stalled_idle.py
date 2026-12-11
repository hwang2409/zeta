"""A stalled idle child tells its parent it will not wake; a stalled grandchild does not mask its lead."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from io import StringIO

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from zeta.agent import runner
from zeta.agent.conversation_channel import ConversationChannel
from zeta.core.store import ConversationStore
from zeta.protocol.types import StreamEvent, StreamEventType, TextContent, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import notification_payload, notification_wire_event
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.skills import SkillCatalog
from zeta.tui.render import render_event

STALLED = (
    "is idle and owns no running child, task, question, or pending delivery. "
    "it will not wake by itself."
)


def _text(reply: str) -> ScriptedTurn:
    return ScriptedTurn(content=[TextContent(reply)])


def _root(store, monkeypatch, root_turns, child_backends):
    """A root loop whose children are explicit-finish and use one backend per depth."""
    root = AgentLoop(FakeBackend(root_turns), store, skill_catalog=SkillCatalog.empty())
    root.explicit_finish = True
    catalog = root.tool_registry.agent_catalog
    monkeypatch.setattr(root.tool_registry, "agent_catalog", replace(catalog, agents=tuple(
        replace(preset, explicit_finish=True) for preset in catalog.agents
    )))
    monkeypatch.setattr(
        runner, "resolve_child_backend",
        lambda loop, *_a, **_kw: (child_backends[loop.agent_depth], None),
    )
    return root


def _idle_waits(monkeypatch):
    """Record each child that reaches its idle wait, and wake the test on each."""
    waited: list[str] = []
    reached = asyncio.Event()
    wait = ConversationChannel.wait

    async def waiting(channel, run_id):
        waited.append(run_id)
        reached.set()
        await wait(channel, run_id)

    # test-contract: observe the resident child reaching the idle wait edge.
    monkeypatch.setattr(ConversationChannel, "wait", waiting)
    return waited, reached


async def _until(reached: asyncio.Event, condition, what: str) -> None:
    while not condition():
        reached.clear()
        await await_or_fail(reached.wait(), what=what)


def _idle_notices(store, child_id):
    return [
        entry for entry in store.agent_notifications(pending_only=False)
        if entry.data.get("kind") == "child_idle"
        and entry.data.get("child_instance_id") == child_id
        and entry.data.get("display_only") is not True
    ]


@pytest.mark.asyncio
async def test_stalled_idle_child_tells_parent_model_it_will_not_wake(tmp_path, monkeypatch):
    note = ToolCall("note", "ask_parent", {"question": "milestone: PR opened", "kind": "note"})
    child_backend = FakeBackend([
        ScriptedTurn(tool_calls=[note]),
        _text("ci is pending; i own the gate"),
        _text("ci is still pending"),
    ])
    waited, reached = _idle_waits(monkeypatch)
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = _root(store, monkeypatch, [_text("ack")], {0: child_backend})
        try:
            run_id = await await_or_fail(
                runner.spawn_child(loop, agent_type="run", task="work", cwd=None),
                what="start child",
            )
            await _until(reached, lambda: run_id in waited, "child goes idle")
            async for _ in loop.run_notification_turn():
                pass
            (messages, _schemas), = loop.backend.calls
            notifications = [
                item
                for message in messages
                if message.metadata.get("zeta_event") == "agent_notifications"
                for item in message.metadata["notifications"]
            ]
            assert "milestone: PR opened" not in str([message.to_dict() for message in messages])
            note_entry, = [entry for entry in store.agent_notifications(pending_only=False)
                           if "milestone: PR opened" in entry.data["text"]]
            assert note_entry.data["display_only"] is True
            idle_item, = [item for item in notifications if "ci is" in item["text"]]
            assert STALLED in idle_item["text"], "the parent model must see that the child will not wake"

            stalled_entry, = [
                entry for entry in _idle_notices(store, run_id) if "ci is" in entry.data["text"]
            ]
            output = StringIO()
            Console(file=output, width=160, color_system=None).print(render_event(
                StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=stalled_entry.data)
            ))
            card = output.getvalue()
            assert "stalled" in card and "will not wake by itself" in card
            assert STALLED not in card, "the card shows the label, not the raw prefix"
            assert notification_wire_event("child_idle", "1.2").value == "child_idle"
            assert STALLED in notification_payload(stalled_entry.data)["text"]
            history, = [row["notification"] for row in _history_entry_rows(stalled_entry, {})]
            assert STALLED in history["text"]
        finally:
            await await_or_fail(loop.close(), what="close parent")


@pytest.mark.asyncio
async def test_stalled_worker_does_not_mask_its_stalled_lead(tmp_path, monkeypatch):
    spawn = ToolCall(
        "spawn", "agent",
        {"prompt": "worker task", "description": "worker", "background": True, "agent_type": "run"},
    )
    lead_backend = FakeBackend([
        ScriptedTurn(tool_calls=[spawn]),
        _text("worker started"),
        _text("worker started; waiting"),
        _text("worker is stalled; waiting"),
        _text("still waiting"),
    ])
    worker_backend = FakeBackend([_text("ci is pending"), _text("ci is still pending")])
    waited, reached = _idle_waits(monkeypatch)
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = _root(store, monkeypatch, [], {0: lead_backend, 1: worker_backend})
        try:
            lead_id = await await_or_fail(
                runner.spawn_child(loop, agent_type="run", task="lead task", cwd=None),
                what="start lead",
            )

            def lead_handled_worker_stall() -> bool:
                seen = [
                    item
                    for messages, _schemas in lead_backend.calls
                    for message in messages
                    if message.metadata.get("zeta_event") == "agent_notifications"
                    for item in message.metadata["notifications"]
                    if item.get("kind") == "child_idle"
                ]
                return bool(seen) and waited[-1:] == [lead_id]

            await _until(reached, lead_handled_worker_stall, "lead handles the worker stall and idles")
            stalls = [entry for entry in _idle_notices(store, lead_id) if STALLED in entry.data["text"]]
            assert len(stalls) == 1, "the root must get one stalled notice for the lead"
            assert all(
                STALLED not in entry.data.get("text", "")
                for entry in store.agent_notifications(pending_only=False)
                if entry.data.get("child_instance_id") != lead_id
            ), "the worker's stall goes to the lead, not the root"
        finally:
            await await_or_fail(loop.close(), what="close root")
