"""The child write-sandbox state on every surface (ZETA-620 S1-l, S1-p).

The bash card and the agent card render through ``render_event``; serve sees the same
events through ``tool_end`` and the frame codec. The state itself is whatever this host
gives (``on`` with Seatbelt on macOS and with landlock ABI >= 2 on Linux).
"""

from __future__ import annotations

import asyncio
import json
import threading
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.agent_lifecycle import wait_background_owner
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.test_agent import BackgroundBackend
from zeta.agent import child_context, run_consumer, runner
from zeta.agent.recovery_lease import activate_agent_children
from zeta.agent.tool_results import validated_tool_result
from zeta.core.process.os_sandbox import describe_sandbox
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.event_contract import tool_end
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.skills import SkillCatalog
from zeta.tools.registry import ToolRegistry
from zeta.tui.cards.tool import TOOL_CARD_REGISTRY
from zeta.tui.render import render_event


def _rendered(event: StreamEvent) -> str:
    output = StringIO()
    Console(file=output, width=200, color_system=None).print(render_event(event))
    return output.getvalue()


def _served(event: StreamEvent) -> dict:
    frame = FrameCodec().notification(EventDescriptor.TOOL_END, "session", **tool_end(event, fidelity=True))
    return json.loads(frame)["params"]["tool_result"]["structured_content"]


@pytest.mark.parametrize(
    ("sandbox", "line"),
    [
        ({"state": "unavailable", "reason": "landlock abi 1"}, "sandbox unavailable: landlock abi 1"),
        ({"state": "unavailable", "reason": "cwd too wide"}, "sandbox unavailable: cwd too wide"),
        (
            {"state": "on", "reason": "linux: running worktree /m/.worktrees/s1 inside /m/.worktrees not protected"},
            "sandbox on: linux: running worktree /m/.worktrees/s1 inside /m/.worktrees not protected",
        ),
        ({"state": "inherited", "reason": "zeta scope not applied"}, "sandbox inherited: zeta scope not applied"),
        ({"state": "off", "reason": None}, "sandbox off"),
        (
            {"state": "on", "reason": "cwd not writable: inside protected /c"},
            "sandbox on: cwd not writable: inside protected /c",
        ),
        ({"state": "on", "reason": None}, None),
    ],
)
def test_bash_card_and_tool_end_show_the_sandbox_state(sandbox: dict, line: str | None) -> None:
    """S1-l: the TUI bash card line per state; serve tool_end carries the same record."""
    call = ToolCall("b1", "bash", {"command": "true"})
    result = {
        "content": [{"type": "text", "text": "stdout:\n\nstderr:\n", "truncated": False, "full_size": 17}],
        "isError": False,
        "structuredContent": {"exit_code": 0, "stdout": "", "stderr": "", "sandbox": sandbox},
    }
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=validated_tool_result(result, call.id)
    )
    output = StringIO()
    Console(file=output, width=200, color_system=None).print(TOOL_CARD_REGISTRY["bash"](event, False))
    for text in (_rendered(event), output.getvalue()):  # the folded line and the open card
        if line is None:
            assert "sandbox" not in text
        else:
            assert line in text
    assert _served(event)["sandbox"] == sandbox


@pytest.mark.asyncio
async def test_background_spawn_and_status_show_the_child_sandbox_state(tmp_path: Path) -> None:
    """S1-l: the spawn result and agent_status carry the child's state; both surfaces render it."""
    backend = BackgroundBackend(
        [ToolCall("bg", "agent", {"prompt": "inspect the task", "description": "research", "background": True})]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        events = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]
        [end] = [
            event for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call.name == "agent"
        ]
        structured = end.tool_result.structured_content
        handle = structured["child_instance_id"]
        child = loop._background_owner.loop_for_run(handle)
        scope = child.tool_registry.write_scope
        expected = scope.status_wire()
        label = describe_sandbox(expected["state"], expected["reason"])
        assert expected["denials"] == 0
        assert structured["sandbox"] == expected
        assert f"\nsandbox: {label}" in end.tool_result.content
        assert f"child sandbox: {label}"[:60] in _rendered(end)  # a long reason wraps in the card
        assert _served(end)["sandbox"] == expected

        await await_or_fail(backend.child_started.wait(), what="child running")
        # S4-f: the live counter; a real denial adds to it in SandboxRun.finish (test_child_sandbox_denials).
        scope._denials[0] = 2  # test-contract: seam the per-child counter without a kernel denial
        status_call = ToolCall("st", "agent_status", {})
        status = await loop.tool_registry.execute(status_call)
        [row] = status["structuredContent"]["children"]
        assert row["sandbox"] == {**expected, "denials": 2}
        counted = describe_sandbox(expected["state"], expected["reason"], 2)
        assert counted.endswith(", 2 denials")
        assert f"; sandbox: {counted}" in status["content"][0]["text"]
        status_end = StreamEvent(
            StreamEventType.TOOL_EXECUTION_END, tool_call=status_call,
            tool_result=validated_tool_result(status, status_call.id),
        )
        assert f"sandbox: {counted}" in _rendered(status_end)
        assert _served(status_end)["children"][0]["sandbox"] == row["sandbox"]
    finally:
        backend.release_child.set()
        await wait_background_owner(loop)
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_foreground_receipt_and_child_bash_carry_the_sandbox_state(tmp_path: Path) -> None:
    """S1-l: a foreground child's receipt renders the state; its bash result has the record."""
    call = ToolCall("fg", "agent", {"prompt": "work", "description": "fg child"})
    child_bash = ToolCall("cb", "bash", {"command": "true"})
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[call]),
        ScriptedTurn(tool_calls=[child_bash]),
        ScriptedTurn([TextContent("child done")]),
        ScriptedTurn([TextContent("parent done")]),
    ])
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        events = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]
        [end] = [
            event for event in events
            if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_call.name == "agent"
        ]
        sandbox = end.tool_result.structured_content["sandbox"]
        assert f"child sandbox: {describe_sandbox(sandbox['state'], sandbox['reason'])}"[:60] in _rendered(end)
        assert _served(end)["sandbox"] == sandbox
        child_store = ConversationStore(store.session_dir / "agents", session_id="1")
        try:
            [bash] = [m.tool_result for m in branch_messages(child_store) if m.tool_result]
            record = bash.structured_content["sandbox"]
            assert (record["state"], record["reason"]) == (sandbox["state"], sandbox["reason"])
            # the child ran `true`: no denials, and the parent's counter says the same
            assert record.get("denials", []) == [] and sandbox["denials"] == 0
        finally:
            child_store.close()
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_scope_builds_off_the_event_loop_on_spawn_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1-p (M-b): one off-loop scope build per spawn and per resume."""
    loop_thread = threading.get_ident()
    builds: list[int] = []
    build = child_context.child_write_scope

    def recorder(*args, **kwargs):
        builds.append(threading.get_ident())
        return build(*args, **kwargs)

    running = asyncio.Event()
    release = asyncio.Event()

    async def consume(child, prompt, **kwargs):
        running.set()
        await await_or_fail(release.wait(), what="child held open for restart")

    def make_loop(store: ConversationStore) -> AgentLoop:
        backend = FakeBackend([])
        backend.model = "gpt-5.6-sol"
        backend.provider = "codex"
        skills = SkillCatalog.empty()
        return AgentLoop(backend, store, registry=ToolRegistry(cwd=tmp_path, skill_catalog=skills), skill_catalog=skills)

    monkeypatch.setattr(child_context, "child_write_scope", recorder)
    # test-contract: seam an offline backend; hold the child at dispatch so a restart resumes it.
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda loop, model, **kw: (loop.backend, None))
    monkeypatch.setattr(runner, "consume_child", consume)
    monkeypatch.setattr(run_consumer, "consume_run", lambda _consume, child, prompt, **kw: consume(child, prompt, **kw))
    root = tmp_path / "sessions"
    try:
        with ConversationStore(root, cwd=tmp_path) as store:
            session_id = store.session_id
            loop = make_loop(store)
            try:
                await await_or_fail(
                    runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn child"
                )
                await await_or_fail(running.wait(), what="spawned child ran")
            finally:
                await await_or_fail(loop.close(), what="suspend child")
        assert len(builds) == 1
        running.clear()
        with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
            loop = make_loop(store)
            try:
                await await_or_fail(activate_agent_children(loop), what="resume child")
                await await_or_fail(running.wait(), what="resumed child ran")
            finally:
                release.set()
                await await_or_fail(loop.close(), what="close resumed runtime")
    finally:
        release.set()
    assert len(builds) == 2
    assert loop_thread not in builds


@pytest.mark.asyncio
async def test_failed_child_construction_releases_tmux_dir_after_scope_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1 review r1 minor #9: failing between scope build and clone_for_session releases zt-<uid>/<h10>."""
    from zeta.agent.child_run_owner import ChildControlError
    from zeta.tools._shared.write_scope import ChildWriteScope

    tmux_dir = tmp_path / "zt-test" / "0123456789"
    tmux_dir.mkdir(parents=True)
    scope = ChildWriteScope("on", None, tmux_dir=str(tmux_dir))

    # test-contract: seam fail between scope build and clone_for_session
    monkeypatch.setattr(child_context, "_build_write_scope", lambda cwd, key: scope)
    backend = FakeBackend([])
    backend.model = "gpt-5.6-sol"
    backend.provider = "codex"
    skills = SkillCatalog.empty()
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        registry = ToolRegistry(cwd=tmp_path, skill_catalog=skills)
        loop = AgentLoop(backend, store, registry=registry, skill_catalog=skills)
        try:
            def boom(*args, **kwargs):
                raise RuntimeError("clone failed")

            monkeypatch.setattr(registry, "clone_for_session", boom)
            with pytest.raises(ChildControlError):
                await await_or_fail(
                    runner.spawn_child(loop, agent_type="general", task="work", cwd=None),
                    what="spawn failure cleanup",
                )
            assert not tmux_dir.exists()
        finally:
            await await_or_fail(loop.close(), what="close root loop")
