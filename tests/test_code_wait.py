"""The code-only `wait` tool: events, cursor, timeout, cancel, input, and exactly-once delivery."""

from __future__ import annotations

import asyncio
import functools
import io
import json

import pytest
from rich.console import Console

from tests.support.notification_fixtures import bind_notice_owner
from tests.support.owned import await_or_fail, hang_guard
from tests.test_code_mode import run_script
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.approval import ApprovalPolicy
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    StreamEventType,
    TextContent,
    ToolCall,
    user_message_for_turn,
)
from zeta.server.event_contract import tool_end
from zeta.tools import code as code_tool
from zeta.tools.code._guest import run_guest
from zeta.tui.checkpoints import render_replayed_message
from zeta.tui.transcript.transcript import TranscriptWidget
from zeta.tui.transcript.transcript_presenter import TranscriptPresenter

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


@pytest.fixture
def waiting(monkeypatch):
    """An event set once a `wait` call has registered its waiter and suspended."""
    registered = asyncio.Event()
    original = StepDeliveryFlow.wait_for_notification

    async def observed(self, match, timeout):
        registered.set()  # the waiter registers before the test task next runs
        return await original(self, match, timeout)

    monkeypatch.setattr(StepDeliveryFlow, "wait_for_notification", observed)
    return registered


def _running_child(registry, tmp_path, handle):
    """Register a direct background child that stays running until the test ends."""
    parent, owner = registry.session_store, registry._agent_owner
    child = ConversationStore(parent.session_dir / "agents", session_id=handle.rsplit(":", 1)[1], cwd=tmp_path)
    parent.register_agent_child(
        ToolCall(f"agent-{handle}", "agent", {"prompt": "work", "description": "worker"}),
        child_session_path=str(child.session_dir), description="worker", agent_type="worker",
        background=True, child_instance_id=handle,
    )
    watcher = asyncio.create_task(asyncio.wait_for(asyncio.Event().wait(), hang_guard(60)))
    owner.register(handle, watcher.cancel, watcher, parent_store=parent, active_store=child)
    bind_notice_owner(owner, child, handle)
    return child, watcher


def _complete(registry, handle, text, status="completed"):
    return registry._agent_owner.conversation_channel.publish_completion(
        child_instance_id=handle, marker_key=handle, child_session_path=f"/agents/{handle}", description="worker",
        status=status, text=text, stats=None, killed_task_ids=None, killed_task_count=None,
        killed_task_ids_truncated=False,
    )


def _model_text(messages):
    return "\n".join(block.text for message in messages for block in message.content if isinstance(block, TextContent))


async def test_wait_sees_child_completions_and_the_model_gets_only_urgent_ones_once(tmp_path, monkeypatch, waiting):
    # The wall is 10 s, so the last wait's 300 s timeout is clamped to end before the wall trap.
    monkeypatch.setattr(code_tool, "run_guest", functools.partial(run_guest, wall=10.0))
    early, late = "test:1", "test:2"
    children, triggers, handlers = [], [], []

    async def configure(registry):
        children.extend(_running_child(registry, tmp_path, handle) for handle in (early, late))

        async def complete_early(event):
            # Lands after the model's request but before the first wait: that wait must return it at once.
            if event.type is StreamEventType.TOOL_EXECUTION_START and event.tool_call.id == "outer":
                await _complete(registry, early, "early report body")

        handlers.append(complete_early)

        async def complete_late():
            await await_or_fail(waiting.wait(), what="second wait registers")
            await _complete(registry, late, "late report body", status="error")

        triggers.append(asyncio.create_task(complete_late()))

    script = """
        const first = (await tools.wait({handles: [EARLY, LATE], timeout: 30})).structuredContent;
        const second = (await tools.wait({handles: [EARLY, LATE], after: first.cursor, timeout: 30})).structuredContent;
        const third = (await tools.wait({handles: [LATE], after: second.cursor, timeout: 300})).structuredContent;
        output({first, second, third});
    """.replace("EARLY", json.dumps(early)).replace("LATE", json.dumps(late))
    try:
        result, events, calls = await run_script(
            tmp_path, script, configure=configure, on_event=lambda event: handlers[0](event))
        await await_or_fail(triggers[0], what="late completion published")
    finally:
        for child, watcher in children:
            watcher.cancel()
            child.close()
    assert not result.is_error, result.content
    seen = json.loads(result.content)
    first, second, third = seen["first"], seen["second"], seen["third"]
    assert [(e["kind"], e["handle"], e["status"]) for e in first["events"]] == [("child_completion", early, "completed")]
    assert first["timed_out"] is False and first["cursor"] == first["events"][0]["seq"]
    assert [(e["kind"], e["handle"], e["status"]) for e in second["events"]] == [("child_completion", late, "error")]
    assert second["cursor"] == second["events"][0]["seq"] > first["cursor"]
    # Nothing new after the cursor: the clamped wait times out and keeps the cursor.
    assert third == {"events": [], "cursor": second["cursor"], "timed_out": True}
    assert "report body" not in result.content  # the script gets metadata only
    # A root success is board-only: wait returns it, the model never gets its body.
    # A failure is urgent: the model gets its body exactly once, after the code call.
    assert len(calls) == 2
    after_code = _model_text(calls[1][0])
    assert after_code.count("early report body") == 0 and after_code.count("late report body") == 1, after_code
    assert "report body" not in _model_text(calls[0][0])
    nested = [event for event in events if event.type is StreamEventType.TOOL_EXECUTION_START
              and event.data.get("code_parent_id") == "outer"]
    assert nested[2].tool_call.arguments["timeout"] < 5  # clamped to the wall left minus 5 s


async def test_wait_returns_a_task_exit_and_renders_in_the_code_cell(tmp_path, waiting):
    policy = ApprovalPolicy()
    triggers = []

    def configure(registry):
        async def release():
            await await_or_fail(waiting.wait(), what="wait registers")
            (tmp_path / "go").write_text("")

        triggers.append(asyncio.create_task(release()))

    def approve(event):
        if event.type is StreamEventType.TOOL_APPROVAL_START:
            assert policy.resolve(event.tool_call.id, "allow")

    script = """
        const task = (await tools.run_background({command: "while [ ! -e go ]; do sleep 0.05; done; echo task-tail-text"}))
          .structuredContent.task_id;
        const seen = (await tools.wait({task_ids: [task], timeout: 60})).structuredContent;
        output({task, seen});
    """
    result, events, calls = await run_script(tmp_path, script, policy=policy, on_event=approve, configure=configure)
    await await_or_fail(triggers[0], what="task released")
    assert not result.is_error, result.content
    value = json.loads(result.content)
    task, seen = value["task"], value["seen"]
    assert [(e["kind"], e["task_id"], e["exit_code"]) for e in seen["events"]] == [("task_exit", task, 0)]
    assert seen["timed_out"] is False and seen["cursor"] == seen["events"][0]["seq"]
    assert _model_text(calls[1][0]).count(f"{task}") >= 1

    # serve: each nested tool_end names its code cell.
    ends = [tool_end(event, fidelity=True) for event in events if event.type is StreamEventType.TOOL_EXECUTION_END]
    assert [(row["tool_call"]["name"], row["data"].get("code_parent_id")) for row in ends] == [
        ("run_background", "outer"), ("wait", "outer"), ("code", None)]
    assert ends[1]["tool_result"]["structured_content"]["events"][0]["task_id"] == task

    # TUI: the live cell and the resumed cell both show the nested wait.
    console = Console(file=io.StringIO(), width=120, no_color=True, force_terminal=False)
    live = TranscriptPresenter(TranscriptWidget(), console, lambda: False, console.print)
    for event in events:
        live.handle_tool_event(event, aborted=False)
    live.commit_tool_region()
    live_text = console.file.getvalue()
    assert "code · 2 calls" in live_text and f"⏺ wait task_ids=[{task}]" in live_text, live_text
    reopened = ConversationStore(tmp_path / "session", session_id="test")
    try:
        console = Console(file=io.StringIO(), width=120, no_color=True, force_terminal=False)
        replay = TranscriptPresenter(TranscriptWidget(), console, lambda: False, console.print)
        tools = {}
        for entry in map(reopened.entry, reopened.branch_refs()):
            if entry.type == "message":
                render_replayed_message(Message.from_dict(entry.data["message"]), presenter=replay,
                                        print_unit=console.print, tool_calls=tools,
                                        replay_tool_results=True, entry_id=None)
        replay_text = console.file.getvalue()
    finally:
        reopened.close()
    assert "code · 2 calls" in replay_text and "⏺ wait\n" in replay_text, replay_text


@pytest.mark.parametrize("stop", ["cancel", "steer"])
async def test_cancel_or_user_input_ends_a_long_wait_at_once(tmp_path, waiting, stop):
    handle = "test:1"
    children, triggers = [], []

    async def configure(registry):
        children.append(_running_child(registry, tmp_path, handle))
        loop = registry.delivery_flow.__self__  # the owning AgentLoop

        async def interrupt():
            await await_or_fail(waiting.wait(), what="wait registers")
            if stop == "cancel":
                loop.abort()
            else:
                loop.steer(user_message_for_turn("new direction", origin=MessageOrigin.USER))

        triggers.append(asyncio.create_task(interrupt()))

    script = f"""
        const seen = (await tools.wait({{handles: [{json.dumps(handle)}], timeout: 300}})).structuredContent;
        output(seen);
    """
    try:
        # The wait asks for 300 s; the run_script hang guard fails the test long before that.
        result, _, _ = await run_script(tmp_path, script, configure=configure)
        await await_or_fail(triggers[0], what="interrupt sent")
    finally:
        for child, watcher in children:
            watcher.cancel()
            child.close()
    if stop == "cancel":
        assert result.is_canceled, result.content
    else:
        assert not result.is_error, result.content
        assert json.loads(result.content) == {"events": [], "cursor": 0, "timed_out": False, "interrupted": "input"}
