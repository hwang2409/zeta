"""Background `agent` inside `code`: handle, refusals, cap, failed scripts, delivery, and rendering."""

from __future__ import annotations

import asyncio
import io
import json

import pytest
from rich.console import Console

from tests.support.fake_backend import OfflineBackend
from tests.support.owned import await_or_fail
from tests.test_code_mode import run_script
from tests.test_code_wait import (  # noqa: F401 - waiting is a fixture
    _model_text,
    waiting,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.providers.completion import owned_completion
from zeta.server.event_contract import tool_end, tool_output
from zeta.tui.checkpoints import render_replayed_message
from zeta.tui.transcript.transcript import TranscriptWidget
from zeta.tui.transcript.transcript_presenter import TranscriptPresenter

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


class _Child(OfflineBackend):
    """A child that reports once the test releases it."""

    def __init__(self, release: asyncio.Event) -> None:
        self.release = release
        self.started = asyncio.Event()

    @owned_completion
    async def complete(self, messages, tool_schemas):
        del messages, tool_schemas
        self.started.set()
        await await_or_fail(self.release.wait(), what="child release")
        reply = Message(MessageRole.ASSISTANT, [TextContent("child report body")])
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_END, message=reply)


@pytest.fixture
def children(monkeypatch):
    """Every spawned child gets its own gated backend; `release` lets them all report."""
    release = asyncio.Event()
    started: list[_Child] = []

    def resolve(loop, model, **_):
        started.append(_Child(release))
        return started[-1], None

    monkeypatch.setattr("zeta.agent.runner.resolve_child_backend", resolve)
    return release, started


def _spawn(prompt: str, background: str = "true") -> str:
    return f"tools.agent({{prompt: {json.dumps(prompt)}, description: 'part', background: {background}}})"


def _render_live(events) -> str:
    console = Console(file=io.StringIO(), width=120, no_color=True, force_terminal=False)
    live = TranscriptPresenter(TranscriptWidget(), console, lambda: False, console.print)
    for event in events:
        live.handle_tool_event(event, aborted=False)
    live.commit_tool_region()
    return console.file.getvalue()


def _render_resumed(tmp_path) -> str:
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
        return console.file.getvalue()
    finally:
        reopened.close()


async def test_spawned_child_reaches_wait_and_renders_in_the_code_cell(
        tmp_path, children, waiting):  # noqa: F811
    release, started = children
    events, triggers = [], []

    def setup(loop):
        loop.set_background_event_sink(events.append)

        async def finish_child():
            await await_or_fail(waiting.wait(), what="wait registers")
            release.set()

        triggers.append(asyncio.create_task(finish_child()))

    script = f"""
        const handle = (await {_spawn("part one")}).structuredContent.child_instance_id;
        const seen = (await tools.wait({{handles: [handle], timeout: 60}})).structuredContent;
        output({{handle, seen}});
    """
    result, _, calls = await run_script(tmp_path, script, loop_setup=setup, on_event=events.append)
    await await_or_fail(triggers[0], what="child released")
    assert not result.is_error, result.content
    value = json.loads(result.content)
    handle = value["handle"]
    assert len(started) == 1 and started[0].started.is_set()
    assert [(e["kind"], e["handle"], e["status"]) for e in value["seen"]["events"]] == [
        ("child_completion", handle, "completed")]
    assert "child report body" not in result.content
    # A root success is board-only: wait returns it, and the body reaches neither the code result
    # nor the model. test_code_wait covers an urgent completion's one delivery after the code call.
    assert len(calls) == 2
    assert all("child report body" not in _model_text(call[0]) for call in calls)
    # The receipt went to the script only: the transcript has no result for the nested call id.
    store = ConversationStore(tmp_path / "session", session_id="test")
    try:
        assert store.tool_result("outer:code:1") is None
    finally:
        store.close()

    # serve: the spawn and the child's later terminal tool_end both name the code cell.
    ends = [tool_end(event, fidelity=True) for event in events if event.type is StreamEventType.TOOL_EXECUTION_END]
    assert [(row["tool_call"]["id"], row["data"].get("code_parent_id")) for row in ends
            if row["tool_call"]["name"] == "agent"] == [("outer:code:1", "outer"), ("outer:code:1", "outer")]
    # The child's background progress events also name the code cell, or a client sees an unknown top-level id.
    progress = [tool_output(event) for event in events if event.type is StreamEventType.TOOL_EXECUTION_UPDATE
                and event.tool_call is not None and event.tool_call.id == "outer:code:1"]
    assert progress, "the background child published no progress"
    assert {(row["data"].get("code_parent_id"), row["data"].get("code_call_index")) for row in progress} == {
        ("outer", 1)}, progress
    # TUI: the live cell and the resumed cell both show the nested spawn.
    live_text = _render_live(events)
    assert "code · 2 calls" in live_text and "part :1 · completed · 1 turn" in live_text, live_text
    resumed = _render_resumed(tmp_path)
    assert "code · 2 calls" in resumed and "agent: completed" in resumed, resumed


async def test_foreground_headless_and_eleventh_spawn_are_catchable_refusals(tmp_path, children):
    release, started = children
    script = f"""
        const refused = [];
        for (const call of [() => {_spawn("fg", "false")}, () => tools.agent({{prompt: "x", description: "d"}})]) {{
          try {{ await call(); }} catch (e) {{ refused.push(e.content); }}
        }}
        const handles = [];
        for (let i = 0; i < 10; i++) handles.push((await {_spawn("part")}).structuredContent.child_instance_id);
        try {{ await {_spawn("eleventh")}; }} catch (e) {{ refused.push(e.content); }}
        output({{refused, handles}});
    """
    result, _, _ = await run_script(tmp_path, script)
    release.set()
    assert not result.is_error, result.content
    value = json.loads(result.content)
    assert value["refused"] == ["inside code, agent requires background: true"] * 2 + [
        "inside code, a script may make at most 10 agent calls"]
    assert len(set(value["handles"])) == 10 and len(started) == 10

    # Headless refuses every nested spawn, so neither the description nor the script offers `agent`.
    headless, _, calls = await run_script(
        tmp_path / "headless", f"try {{ await {_spawn('h')}; }} catch (e) {{ output(String(e.message)); }}",
        loop_setup=lambda loop: setattr(loop, "one_shot", True))
    assert "not a function" in json.loads(headless.content), headless.content
    code, = (schema for schema in calls[0][1] if schema["name"] == "code")
    assert "agent_status" in code["description"] and "tools.<name>(args)` with agent," not in code["description"]
    assert "`agent` needs" not in code["description"], code["description"]
    assert len(started) == 10


async def test_a_failed_script_leaves_its_child_running_and_names_its_handle(tmp_path, children):
    release, started = children
    running = []

    def setup(loop):
        def observe(event):
            if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call.id == "outer":
                running.extend(loop._background_owner.active_instance_ids)
        events_sink.append(observe)

    events_sink = []
    script = f"""
        await {_spawn("survivor")};
        throw new Error("script failed after the spawn");
    """
    try:
        result, _, _ = await run_script(tmp_path, script, loop_setup=setup, on_event=lambda e: events_sink[0](e))
    finally:
        release.set()
    assert result.is_error
    assert len(running) == 1 and len(started) == 1
    assert result.content.endswith(f"\nStarted background agents: {running[0]}."), result.content


@pytest.mark.parametrize("block", ["deny", "plan"])
async def test_deny_and_plan_mode_keep_agent_out_of_code(tmp_path, children, block):
    release, started = children
    script = f"try {{ await {_spawn('blocked')}; output('started'); }} catch (e) {{ output(String(e.content ?? e.message)); }}"
    loops = []

    def turn_on_plan_mode(event):
        # Plan mode refuses `code` itself, so it turns on while the script runs, as a user toggle can;
        # the nested call then meets the same plan-mode rule as a top-level agent call.
        if event.type is StreamEventType.TOOL_EXECUTION_START and event.tool_call.id == "outer":
            loops[0].set_plan_mode(True)

    result, _, _ = await run_script(
        tmp_path, script, tool_deny=("agent",) if block == "deny" else (), loop_setup=loops.append,
        on_event=turn_on_plan_mode if block == "plan" else None)
    release.set()
    refusal = json.loads(result.content)
    assert refusal.startswith("not a function" if block == "deny"
                              else "agent error: general agents are unavailable in plan mode"), refusal
    assert started == []
