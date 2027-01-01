import asyncio
import gc
import json
import os
import random
import subprocess
import sys
import threading
import weakref
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

import zeta.tools.agent as agent_tools
from tests.support.agent_lifecycle import wait_background_owner
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.processes import wait_readable
from zeta.agent.child_run_owner import ChildRunTransitionOwner
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.agent.presets import AGENT_PRESETS
from zeta.agent.receipt import encode_json
from zeta.agent.tool_results import validated_tool_result
from zeta.core.abort import AbortGenerationRegistry
from zeta.core.agent_progress import (
    publish_live_agent_lifecycle,
    remove_live_agent_lifecycle,
)
from zeta.core.agent_state import (
    BrokenAgentLifecycle,
    LoadedAgentLifecycle,
    MissingAgentLifecycle,
    read_agent_lifecycle_state,
)
from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.store import ConversationStore
from zeta.core.tool_dispatch import ToolBatchOutcome, dispatch_tool_calls
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools.registry import ToolRegistry
from zeta.tui.cards.agent import AgentCard

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


def test_runtime_owner_fixture_retains_store_until_teardown(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    reference = weakref.ref(store)

    del store
    gc.collect()

    retained = reference()
    assert retained is not None
    retained.close()


async def _status(
    loop: AgentLoop,
    handle: str | None = None,
    **arguments: object,
) -> dict[str, object]:
    if handle is not None:
        arguments["handle"] = handle
    return await loop.tool_registry.execute(
        ToolCall("status-call", "agent_status", arguments)
    )


@pytest.mark.asyncio
async def test_agent_status_round_trip_and_live_snapshot(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    foreground_call = ToolCall(
        "foreground-agent",
        "agent",
        {"prompt": "inspect", "description": "foreground"},
    )
    background_call = ToolCall(
        "background-agent",
        "agent",
        {
            "prompt": "inspect",
            "description": "background",
            "background": True,
        },
    )
    backend = PerActorFakeBackend(
        [
            ScriptedTurn(tool_calls=[foreground_call]),
            ScriptedTurn(tool_calls=[background_call]),
        ],
        {
            "inspect": [
                ScriptedTurn([TextContent("foreground done")]),
                ScriptedTurn([TextContent("background done")]),
            ]
        },
        parent_prompt={"start foreground", "start background"},
        gated_child_call=2,
        gated_child_prompts={"inspect"},
        parent_waits_for_children=False,
    )
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())

    await _collect(loop.run_turn("start foreground", origin=MessageOrigin.USER))
    foreground_result = next(
        message.tool_result
        for message in branch_messages(store)
        if message.tool_result
        and message.tool_result.tool_call_id == foreground_call.id
    )
    assert foreground_result.structured_content is not None
    foreground_handle = foreground_result.structured_content["child_instance_id"]
    assert type(foreground_handle) is str

    foreground_status = await _status(loop, foreground_handle)
    foreground_child = foreground_status["structuredContent"]["children"][0]
    assert foreground_child["handle"] == foreground_handle
    assert foreground_child["state"] == "completed"
    assert "terminal_error" not in foreground_child
    assert foreground_child["final_result"] == foreground_result.content
    assert foreground_child["final_result"].startswith("foreground done")
    assert foreground_child["turns_used"] == 1
    assert foreground_child["depth"] == 1
    assert foreground_child["agent_type"] == "general"
    assert foreground_child["finished_at"] is not None
    assert foreground_child["elapsed"] >= 0

    await _collect(loop.run_turn("start background", origin=MessageOrigin.USER))
    background_result = next(
        message.tool_result
        for message in branch_messages(store)
        if message.tool_result
        and message.tool_result.structured_content is not None
        and message.tool_result.structured_content.get("status") == "running"
    )
    assert background_result.structured_content is not None
    background_handle = background_result.structured_content["child_instance_id"]
    assert type(background_handle) is str

    child_path = background_result.structured_content["child_session_path"]
    assert type(child_path) is str
    durable_lifecycle = json.loads(
        (Path(child_path) / "agent_lifecycle.json").read_text(encoding="utf-8")
    )
    assert durable_lifecycle["current_step"] == "starting"
    assert "provider_switch" not in durable_lifecycle

    try:
        await await_or_fail(
            backend.child_started["inspect"].wait(), what="background child model call"
        )
        live_status = await _status(loop, background_handle)
        live_child = live_status["structuredContent"]["children"][0]
        assert live_child["state"] == "running"
        assert live_child["finished_at"] is None
        assert live_child["current_step"] == "turn 1: thinking"

        live_list_status = await _status(loop)
        live_list_child = live_list_status["structuredContent"]["children"][0]
        assert live_list_child["handle"] == background_handle
        assert live_list_child["state"] == "running"
        assert live_list_child["finished_at"] is None
        assert live_list_status["structuredContent"]["finished_omitted"] == 1
        assert (
            "1 finished children omitted (query by handle for results)"
            in live_list_status["content"][0]["text"]
        )
    finally:
        backend.release_children.set()
    await await_or_fail(loop._background_owner.wait(), what="loop._background_owner.wait()")
    all_status = await _status(loop)
    children = all_status["structuredContent"]["children"]
    assert children == []
    assert all_status["structuredContent"]["finished_omitted"] == 2
    assert (
        "2 finished children omitted (query by handle for results)"
        in all_status["content"][0]["text"]
    )
    assert all("final_result" not in child for child in children)
    background_status = await _status(loop, background_handle)
    assert background_status["structuredContent"]["children"][0][
        "final_result"
    ].startswith("background done")

    unknown = await _status(loop, "missing-child")
    assert unknown["isError"] is True
    assert "unknown child handle" in unknown["content"][0]["text"]
    await loop.close()


@pytest.mark.asyncio
async def test_agent_status_reports_child_while_finish_is_being_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finish_accepted = asyncio.Event()
    release_finish = asyncio.Event()
    original_accept_finish = ChildRunTransitionOwner.accept_finish

    async def accept_finish_and_hold(
        owner: ChildRunTransitionOwner, report: dict[str, object], *,
        return_unread_follow_ups: bool = False,
    ) -> str | None:
        reason = await original_accept_finish(
            owner, report, return_unread_follow_ups=return_unread_follow_ups,
        )
        if reason is None:
            finish_accepted.set()
            await asyncio.wait_for(release_finish.wait(), timeout=10)
        return reason

    monkeypatch.setattr(
        ChildRunTransitionOwner, "accept_finish", accept_finish_and_hold
    )
    monkeypatch.setitem(
        AGENT_PRESETS,
        "run",
        replace(AGENT_PRESETS["run"], explicit_finish=True),
    )
    run_call = ToolCall(
        "run-1",
        "agent",
        {
            "prompt": "finish the task",
            "description": "finishing child",
            "agent_type": "run",
            "background": True,
        },
    )
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[run_call])],
        {
            "finish the task": [
                ScriptedTurn(
                    tool_calls=[
                        ToolCall(
                            "finish-1",
                            "finish",
                            {"status": "done", "summary": "finished"},
                        )
                    ]
                )
            ]
        },
        parent_prompt="start",
        gated_child_prompts=set(),
        parent_waits_for_children=False,
    )
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loop.explicit_finish = True

    try:
        await _collect(loop.run_turn("start", origin=MessageOrigin.USER))
        await asyncio.wait_for(finish_accepted.wait(), timeout=10)
        running_result = next(
            message.tool_result
            for message in branch_messages(store)
            if message.tool_result is not None
            and message.tool_result.tool_call_id == run_call.id
        )
        assert running_result.structured_content is not None
        handle = running_result.structured_content["child_instance_id"]
        assert isinstance(handle, str)

        status = await _status(loop, handle)
        child = status["structuredContent"]["children"][0]

        assert status["isError"] is False
        assert child["state"] == "finishing"
        assert child["finished_at"] is None
        assert child["started_at"] != "unknown"
        assert child["depth"] == 1
        assert child["agent_type"] == "run"
        assert child["current_step"] == "finishing"
        assert "reason" not in child

        release_finish.set()
        await wait_background_owner(loop)
        terminal_status = await _status(loop, handle)
        terminal_child = terminal_status["structuredContent"]["children"][0]
        assert terminal_child["state"] == "completed"
        assert terminal_child["finished_at"] is not None
    finally:
        release_finish.set()
        try:
            await wait_background_owner(loop)
        finally:
            await asyncio.wait_for(loop.close(), timeout=10)


@pytest.mark.asyncio
async def test_parent_ownership_survives_lifecycle_start_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = ToolCall(
        "agent-1",
        "agent",
        {"prompt": "inspect", "description": "child"},
    )
    store = ConversationStore(tmp_path)

    def crash_recording_lifecycle(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("lifecycle start crashed")

    monkeypatch.setattr(
        ConversationStore,
        "record_agent_lifecycle_start",
        crash_recording_lifecycle,
    )
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    with pytest.raises(RuntimeError, match="lifecycle start crashed"):
        await loop._run_agent_tool(
            call,
            call.arguments,
            AbortGenerationRegistry().new_generation(),
            None,
        )

    assert store.agent_children()
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    assert child.agent_lifecycle() is None
    child.close()

    monkeypatch.undo()
    resumed = ConversationStore(tmp_path, session_id=store.session_id)
    resumed_loop = AgentLoop(
        FakeBackend([]), resumed, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    await resumed_loop.activate()
    assert not resumed.agent_children()
    canceled_child = ConversationStore(store.session_dir / "agents", session_id="1")
    assert canceled_child.agent_canceled() is not None
    canceled_child.close()
    await resumed_loop.close()
    resumed.close()
    await loop.close()
    store.close()


async def _collect(events):
    return [event async for event in events]


def _start_child_owner(child: ConversationStore) -> subprocess.Popen[str]:
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from zeta.core.store import ConversationStore

store = ConversationStore(Path(sys.argv[1]), session_id=sys.argv[2])
print("ready", flush=True)
sys.stdin.readline()
store.close()
""",
            str(child.root_dir),
            child.session_id,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        wait_readable(process.stdout, what="child owner readiness")
        assert process.stdout.readline() == "ready\n"
        return process
    except BaseException:
        _kill_and_drain_child_owner(process)
        raise


def _kill_and_drain_child_owner(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.kill()
    try:
        process.communicate(timeout=10)
    finally:
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()


def _persist_finished_receipt(
    store: ConversationStore,
    child: ConversationStore,
    call_id: str,
    handle: str,
) -> None:
    call = ToolCall(
        call_id,
        "agent",
        {"prompt": "inspect", "description": call_id},
    )
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent("done")],
            tool_result=ToolResult(
                call_id,
                "done",
                structured_content={
                    "child_session_path": str(child.session_dir),
                    "child_instance_id": handle,
                },
            ),
        )
    )


def _new_finished_child(
    store: ConversationStore,
    index: int,
    *,
    result: str = "done",
    step: str = "finished",
) -> tuple[ConversationStore, str]:
    child = ConversationStore(store.session_dir / "agents", session_id=str(index))
    handle = f"{store.session_id}:{index}"
    child.start_agent_lifecycle(
        model="offline", handle=handle,
        started_at="2026-09-04T10:00:00+00:00",
        depth=1,
        agent_type="general",
        description=f"child {index}",
    )
    child.update_agent_lifecycle(current_step=step)
    child.finish_agent_lifecycle(
        "completed",
        final_result=result,
        turns_used=1,
        finished_at="2026-09-04T10:00:01+00:00",
    )
    return child, handle


def _new_live_child(
    store: ConversationStore,
    index: int,
    *,
    step: str = "running",
) -> tuple[ConversationStore, str]:
    child = ConversationStore(store.session_dir / "agents", session_id=str(index))
    handle = f"{store.session_id}:{index}"
    child.start_agent_lifecycle(
        model="offline", handle=handle,
        started_at=f"2026-09-04T10:00:{index:02d}+00:00",
        depth=1,
        agent_type="general",
        description=f"child {index}",
    )
    child.update_agent_lifecycle(current_step=step)
    lifecycle = child.agent_lifecycle()
    assert lifecycle is not None
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")
    remove_live_agent_lifecycle(child.agent_lifecycle_path)
    return child, handle


@pytest.mark.asyncio
async def test_latest_child_update_survives_ack_and_resume(tmp_path: Path) -> None:
    from tests.support.notification_fixtures import notification_payloads

    with ConversationStore(tmp_path) as store:
        with _new_live_child(store, 1)[0] as child:
            handle = f"{store.session_id}:1"
            _persist_finished_receipt(store, child, "agent", handle)
            loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
            try:
                assert "latest_update" not in (await _status(loop, handle))["structuredContent"]["children"][0]
                data = {**notification_payloads()["child_idle"], "child_instance_id": handle,
                        "child_session_path": str(child.session_dir)}
                old = store._append_row("notification", {
                    **data, "text": f"child {handle} notes (no reply needed; it keeps working): legacy note",
                })
                snapshot = store.agent_latest_updates()
                newest = store._append_row("notification", {**data, "text": "latest update", "display_only": True})
                assert snapshot[handle] == old.data["text"]
                with pytest.raises(TypeError):
                    snapshot[handle] = "mutation"
                flow = StepDeliveryFlow(store)
                # An old ordinary note stays model-visible, even beside a new display-only row.
                assert (await flow.prepare_request("idle_start", [])).notification_ids == (old.id,)
                await flow.acknowledge_active()
                assert not flow.pending_ids()
                result = await _status(loop, handle)
                assert result["structuredContent"]["children"][0]["latest_update"] == newest.data["text"]
                assert result["content"][0]["text"].endswith(f"Ordinary child updates:\n{handle} · worker: latest update")
                assert newest.id in store.delivery_fold.active_notifications
            finally:
                await loop.close()
        session_id = store.session_id

    with ConversationStore(tmp_path, session_id=session_id) as reopened:
        backend = FakeBackend([ScriptedTurn([TextContent("ack")])])
        loop = AgentLoop(backend, reopened, skill_catalog=SkillCatalog.empty())
        try:
            flow = await loop._ensure_step_delivery()
            assert not flow.has_pending_edge
            assert not loop.schedule_notification_turn()
            assert not (await flow.admit_terminal("idle_wake")).pending
            rows = (await _status(loop, handle))["structuredContent"]["children"]
            assert rows[0]["latest_update"] == newest.data["text"]
            await _collect(loop.run_turn("user turn", origin=MessageOrigin.USER))
            (request,) = backend.request_bytes
            assert b"Ordinary child updates" in request and b"latest update" in request
            result = await _status(loop, handle)
            assert result["structuredContent"]["children"][0]["latest_update"] == newest.data["text"]
            assert "Ordinary child updates" not in result["content"][0]["text"]
        finally:
            await loop.close()


def test_agent_lifecycle_read_distinguishes_loaded_broken_and_missing(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    child, _ = _new_live_child(store, 1)

    try:
        loaded = read_agent_lifecycle_state(
            child.directory_fd, child.agent_lifecycle_path
        )
        assert isinstance(loaded, LoadedAgentLifecycle)

        child.agent_lifecycle_path.write_bytes(b"{")
        broken = read_agent_lifecycle_state(
            child.directory_fd, child.agent_lifecycle_path
        )
        assert broken == BrokenAgentLifecycle(
            child.agent_lifecycle_path, "invalid lifecycle json"
        )
        with pytest.raises(ConversationIntegrityError):
            child.finish_agent_lifecycle(
                "failed", final_result="must not replace broken evidence"
            )
        assert child.agent_lifecycle_path.read_bytes() == b"{"

        child.agent_lifecycle_path.unlink()
        missing = read_agent_lifecycle_state(
            child.directory_fd, child.agent_lifecycle_path
        )
        assert missing == MissingAgentLifecycle(child.agent_lifecycle_path)
    finally:
        child.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_status_projects_running_lifecycle_after_owner_is_killed(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    child.close()
    owner = _start_child_owner(child)
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )

    try:
        live = await _status(loop, handle)
        assert live["structuredContent"]["children"][0]["state"] == "running"

        owner.kill()
        assert owner.wait(timeout=10) < 0

        lost = await _status(loop, handle)
        item = lost["structuredContent"]["children"][0]
        assert item["state"] == "failed"
        assert item["reason"] == "lost: owner process exited"

        repeated = await _status(loop, handle)
        assert repeated["structuredContent"]["children"][0] == item
        preserved = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
        assert preserved["state"] == "running"
        assert preserved["monotonic_pid"] == os.getpid()
        assert "final_result" not in preserved
    finally:
        _kill_and_drain_child_owner(owner)
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_status_keeps_an_unowned_suspended_child_visible(tmp_path: Path) -> None:
    with ConversationStore(tmp_path) as store:
        child, handle = _new_live_child(store, 1)
        with child:
            _persist_finished_receipt(store, child, "agent-1", handle)
            child.transition_agent_suspension(reason="normal_exit")
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        try:
            result = await _status(loop, handle)
            [item] = result["structuredContent"]["children"]
            assert item["state"] == "suspended", "suspension does not require a live owner"
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_broken_durable_lifecycle_is_terminal_despite_live_projection(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    live = child.agent_lifecycle()
    assert live is not None
    live.update(tool_calls=3, current_step="valid live work")
    publish_live_agent_lifecycle(child.agent_lifecycle_path, live)
    child.agent_lifecycle_path.write_text("{", encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop, handle)
    item = status["structuredContent"]["children"][0]
    assert item["state"] == "failed"
    assert item["reason"].startswith("unreadable:")
    assert child.agent_lifecycle_path.read_text(encoding="utf-8") == "{"

    call = ToolCall(
        "agent-1", "agent", {"prompt": "inspect", "description": "child 1"}
    )
    rendered = AgentCard.render_receipt(
        StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(
                call.id,
                "still running",
                structured_content={
                    "child_session_path": str(child.session_dir),
                    "status": "running",
                    "turns_used": 0,
                },
            ),
        )
    )
    assert rendered is not None
    assert "3 tool calls" in rendered.plain
    await loop.close()


@pytest.mark.asyncio
async def test_agent_status_does_not_read_lifecycle_files_on_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    for index in range(1, 9):
        child, handle = _new_live_child(store, index)
        _persist_finished_receipt(store, child, f"agent-{index}", handle)

    loop_thread = threading.get_ident()
    read_threads: list[int] = []
    original = agent_tools._read_child_lifecycle

    def tracked_read(*args: object, **kwargs: object) -> tuple[object, str | None]:
        read_threads.append(threading.get_ident())
        return original(*args, **kwargs)

    # test-contract: seam tracks the off-loop lifecycle read
    monkeypatch.setattr(agent_tools, "_read_child_lifecycle", tracked_read)
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)

    assert len(status["structuredContent"]["children"]) == 8
    assert len(read_threads) == 8
    assert all(thread != loop_thread for thread in read_threads)
    await loop.close()


@pytest.mark.asyncio
async def test_terminal_durable_record_wins_over_stale_live_progress_in_status_and_card(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_finished_child(store, 1, result="terminal result")
    _persist_finished_receipt(store, child, "agent-1", handle)
    terminal = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    stale = {
        **terminal,
        "state": "running",
        "finished_at": None,
        "elapsed": 99.0,
        "turns_used": 99,
        "tool_calls": 99,
        "current_step": "stale live work",
    }
    publish_live_agent_lifecycle(child.agent_lifecycle_path, stale)

    status_loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(status_loop, handle)
    assert status["structuredContent"]["children"][0]["state"] == "completed"

    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register(
        "agent",
        lambda arguments: agent_tools.agent_result(
            "terminal result",
            error=False,
            turns_used=1,
            child_session_path=str(child.session_dir),
            status="completed",
            stats={},
        ),
    )
    render_loop = AgentLoop(
        FakeBackend([]), store, registry=registry, skill_catalog=SkillCatalog.empty()
    )
    events = [
        event
        async for event in dispatch_tool_calls(
            ToolBatchOutcome(
                render_loop, [ToolCall("agent-1", "agent", {})], validated_tool_result
            )
        )
    ]
    event = next(
        item for item in events if item.type is StreamEventType.TOOL_EXECUTION_END
    )
    rendered = AgentCard.render_receipt(event)
    assert rendered is not None
    assert "0 tool calls" in rendered.plain
    assert "99 tool calls" not in rendered.plain
    rendered_again = AgentCard.render_receipt(event)
    assert rendered_again is not None
    assert rendered_again.plain == rendered.plain
    await status_loop.close()
    await render_loop.close()


_SWITCHED = {
    "state": "switched", "reason": "subscription_limit", "from_model": "gpt-5.6-sol",
    "from_account": "codex:work1", "to_model": "claude-opus-5-5", "to_account": None, "detail": None,
}


def _seed_provider_switch(child: ConversationStore, record: object) -> dict[str, object]:
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["provider_switch"] = record
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")
    return lifecycle


@pytest.mark.parametrize(
    ("record", "loads"),
    [
        ({"state": "pinned"}, True),
        (_SWITCHED, True),
        ({"state": "a-later-state", "reason": "a-later-reason"}, True),
        ({"state": "not_switched", "detail": "x" * 160}, True),
        ({"state": "not_switched", "detail": "x" * 161}, False),
        ({"state": "switched", "to_model": "m" * 257}, False),
        ({"state": "switched", "to_model": 7}, False),
        ({"reason": "pinned"}, False),
        ({"state": ""}, False),
        ("pinned", False),
    ],
)
def test_lifecycle_provider_switch_validates_types_and_bounds(
    tmp_path: Path, record: object, loads: bool
) -> None:
    store = ConversationStore(tmp_path)
    child, _ = _new_live_child(store, 1)
    try:
        _seed_provider_switch(child, record)
        read = read_agent_lifecycle_state(child.directory_fd, child.agent_lifecycle_path)
        if loads:
            assert isinstance(read, LoadedAgentLifecycle), read
            assert read.value["provider_switch"] == record
        else:
            assert read == BrokenAgentLifecycle(child.agent_lifecycle_path, "invalid provider switch")
    finally:
        child.close()
        store.close()


@pytest.mark.asyncio
async def test_agent_status_row_shows_current_model_and_provider_switch(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    switched, switched_handle = _new_live_child(store, 1)
    plain, plain_handle = _new_live_child(store, 2)
    _persist_finished_receipt(store, switched, "agent-1", switched_handle)
    _persist_finished_receipt(store, plain, "agent-2", plain_handle)
    _seed_provider_switch(switched, _SWITCHED)
    loop = AgentLoop(FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        status = await _status(loop)
        rows = {row["handle"]: row for row in status["structuredContent"]["children"]}
        assert rows[switched_handle]["model"] == "offline"
        assert rows[switched_handle]["provider_switch"] == _SWITCHED
        assert rows[plain_handle]["model"] == "offline"
        assert "provider_switch" not in rows[plain_handle]
        lines = status["content"][0]["text"].splitlines()
        [switched_line] = [line for line in lines if line.startswith(f"child {switched_handle}:")]
        assert switched_line.endswith("; model: offline; provider_switch: switched from gpt-5.6-sol")
        [plain_line] = [line for line in lines if line.startswith(f"child {plain_handle}:")]
        assert plain_line.endswith("; model: offline")
    finally:
        await loop.close()
        switched.close()
        plain.close()
        store.close()


def test_child_card_shows_switched_from_model_for_live_and_receipt(tmp_path: Path) -> None:
    from io import StringIO

    from rich.console import Console

    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    path = str(child.session_dir)
    call = ToolCall("agent-1", "agent", {"prompt": "inspect", "description": "child 1", "background": True})
    card = AgentCard(call)
    try:
        # seeded: slice 3 writes this record when the switch lands
        publish_live_agent_lifecycle(child.agent_lifecycle_path, _seed_provider_switch(child, _SWITCHED))
        card.set_child_session_path(path)
        live = StringIO()
        Console(file=live, force_terminal=False, width=200).print(card.current())
        assert "offline · switched from gpt-5.6-sol (subscription limit) · running" in live.getvalue()
        event = StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=call,
            tool_result=ToolResult(call.id, "started", structured_content={
                "turns_used": 0, "child_session_path": path, "child_instance_id": handle,
            }),
        )
        receipt = AgentCard.render_receipt(event)
        assert receipt is not None
        assert "0 tool calls · switched from gpt-5.6-sol (subscription limit)" in receipt.plain
        # the card shows the last switch: a later account move replaces the model switch
        moved = {**_SWITCHED, "state": "moved", "reason": "usage_limit", "to_account": "codex:work2"}
        publish_live_agent_lifecycle(child.agent_lifecycle_path, _seed_provider_switch(child, moved))
        last = AgentCard.render_receipt(event)
        assert last is not None and "moved codex:work1 -> codex:work2 (usage limit)" in last.plain, last.plain
        publish_live_agent_lifecycle(child.agent_lifecycle_path, _seed_provider_switch(child, {"state": "pinned"}))
        unswitched = AgentCard.render_receipt(event)
        assert unswitched is not None
        assert "switched from" not in unswitched.plain
    finally:
        card.release_transcript_source()
        remove_live_agent_lifecycle(child.agent_lifecycle_path)
        child.close()
        store.close()


def test_terminal_lifecycle_write_is_immutable_after_resume(tmp_path: Path) -> None:
    child = ConversationStore(tmp_path, session_id="child")
    child.start_agent_lifecycle(
        model="offline", handle="parent:1",
        started_at="2026-09-04T10:00:00+00:00",
        depth=1,
        agent_type="general",
        description="child",
    )
    child.finish_agent_lifecycle(
        "completed",
        final_result="first result",
        turns_used=1,
        finished_at="2026-09-04T10:00:01+00:00",
    )
    first = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))

    reopened = ConversationStore(tmp_path, session_id="child")
    reopened.finish_agent_lifecycle(
        "failed",
        final_result="replacement result",
        turns_used=9,
        finished_at="2026-09-04T14:35:15+00:00",
    )

    assert json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8")) == first


@pytest.mark.asyncio
async def test_elapsed_uses_monotonic_time_when_wall_clock_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_finished_child(store, 1)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle.update(
        {
            "state": "running",
            "finished_at": None,
            "started_at": "2030-01-01T00:00:00+00:00",
            "started_monotonic": 100.0,
            "monotonic_pid": os.getpid(),
        }
    )
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")
    _persist_finished_receipt(store, child, "agent-1", handle)
    monkeypatch.setattr("zeta.core.child_runs.time.monotonic", lambda: 105.0)

    status_loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(status_loop, handle)
    assert status["structuredContent"]["children"][0]["elapsed"] == 5.0


@pytest.mark.asyncio
async def test_list_all_uses_active_branch_and_bounds_payload(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    checkpoint = store.append_checkpoint("before children")
    child, handle = _new_finished_child(
        store,
        1,
        result="r" * 20_000,
        step="s" * 2_000,
    )
    _persist_finished_receipt(store, child, "agent-1", handle)
    store.append_fork(checkpoint.data["label"])
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )

    all_status = await _status(loop)
    assert all_status["structuredContent"]["children"] == []
    assert "finished_omitted" not in all_status["structuredContent"]
    assert "finished children omitted" not in all_status["content"][0]["text"]


@pytest.mark.asyncio
async def test_list_status_counts_only_live_children_for_pagination(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    finished_child, finished_handle = _new_finished_child(store, 1)
    _persist_finished_receipt(store, finished_child, "agent-1", finished_handle)
    first_live_child, first_live_handle = _new_live_child(store, 2)
    _persist_finished_receipt(store, first_live_child, "agent-2", first_live_handle)
    second_live_child, second_live_handle = _new_live_child(store, 3)
    _persist_finished_receipt(store, second_live_child, "agent-3", second_live_handle)
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )

    first_page = await _status(loop, limit=1)
    assert [
        child["handle"] for child in first_page["structuredContent"]["children"]
    ] == [first_live_handle]
    assert first_page["structuredContent"]["total"] == 2
    assert first_page["structuredContent"]["next_offset"] == 1
    assert first_page["structuredContent"]["finished_omitted"] == 1

    second_page = await _status(loop, offset=1, limit=1)
    assert [
        child["handle"] for child in second_page["structuredContent"]["children"]
    ] == [second_live_handle]
    assert second_page["structuredContent"]["total"] == 2
    assert second_page["structuredContent"]["truncated"] is False
    assert second_page["structuredContent"]["finished_omitted"] == 1


@pytest.mark.asyncio
async def test_list_status_all_finished_reports_omission_summary(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    for index in range(1, 4):
        child, handle = _new_finished_child(store, index)
        _persist_finished_receipt(store, child, f"agent-{index}", handle)

    status = await _status(
        AgentLoop(
            FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
        )
    )
    assert status["structuredContent"]["children"] == []
    assert status["structuredContent"]["finished_omitted"] == 3
    assert status["content"][0]["text"].startswith(
        "agent status: 0 children\n"
        "3 finished children omitted (query by handle for results)\n"
        "recent finished children (newest first):"
    )


def _settled_child(
    store: ConversationStore, index: int, state: str, finished_at: str
) -> tuple[ConversationStore, str]:
    child = ConversationStore(store.session_dir / "agents", session_id=str(index))
    handle = f"{store.session_id}:{index}"
    child.start_agent_lifecycle(
        model="offline", handle=handle,
        started_at="2026-09-04T10:00:00+00:00",
        depth=1,
        agent_type="general",
        description=f"child {index}",
    )
    child.finish_agent_lifecycle(
        state, final_result="done", turns_used=1, finished_at=finished_at
    )
    return child, handle


@pytest.mark.asyncio
async def test_list_status_names_recent_terminal_children_newest_first(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    children: list[ConversationStore] = []
    try:
        live, live_handle = _new_live_child(store, 1)
        damaged, damaged_handle = _new_live_child(store, 2)
        children += [live, damaged]
        damaged.agent_lifecycle_path.unlink()
        _persist_finished_receipt(store, live, "agent-1", live_handle)
        _persist_finished_receipt(store, damaged, "agent-2", damaged_handle)
        # Twelve settled children; settlement order is the reverse of start order.
        settled: dict[str, str] = {}
        for index in range(3, 15):
            state = ("completed", "failed", "canceled")[index % 3]
            child, handle = _settled_child(
                store, index, state, f"2026-09-04T11:00:{60 - index:02d}+00:00"
            )
            children.append(child)
            settled[handle] = state
            _persist_finished_receipt(store, child, f"agent-{index}", handle)
        # A mirrored completion: the same child receipt reaches the parent twice.
        _persist_finished_receipt(store, children[2], "agent-mirror", f"{store.session_id}:3")

        def expect(status: dict[str, object]) -> None:
            structured = status["structuredContent"]
            assert [child["handle"] for child in structured["children"]] == [
                live_handle, damaged_handle,
            ]
            assert structured["total"] == 2
            assert structured["finished_omitted"] == 12
            newest = [f"{store.session_id}:{index}" for index in range(3, 13)]
            assert structured["recent_terminal"] == [
                {
                    "handle": handle,
                    "state": settled[handle],
                    "finished_at": f"2026-09-04T11:00:{60 - int(handle.rsplit(':', 1)[1]):02d}+00:00",
                    "description": f"child {handle.rsplit(':', 1)[1]}",
                }
                for handle in newest
            ]
            text = status["content"][0]["text"]
            assert "recent finished children (newest first):" in text
            assert f"finished {store.session_id}:3: state: completed" in text
            assert f"{store.session_id}:14" not in text

        loop = AgentLoop(
            FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
        )
        try:
            expect(await _status(loop))
        finally:
            await loop.close()
            store.close()

        reopened = ConversationStore(tmp_path, session_id=store.session_id)
        reopened_loop = AgentLoop(
            FakeBackend([]), reopened, max_turns=1, skill_catalog=SkillCatalog.empty()
        )
        try:
            expect(await _status(reopened_loop))
            explicit = await _status(reopened_loop, f"{store.session_id}:3")
            assert "recent_terminal" not in explicit["structuredContent"]
        finally:
            await reopened_loop.close()
            reopened.close()
    finally:
        for child in children:
            child.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("missing", "missing lifecycle record"),
        ("invalid-json", "invalid lifecycle json"),
        ("non-dict", "lifecycle data is not an object"),
        ("terminal-without-finished-at", "terminal state has no finished_at"),
        ("finished-at-while-working", "non-terminal state has finished_at"),
    ],
)
async def test_list_status_keeps_damaged_children_visible(
    tmp_path: Path, damage: str, reason: str
) -> None:
    store = ConversationStore(tmp_path)
    damaged_child, damaged_handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, damaged_child, "agent-1", damaged_handle)
    healthy_child, healthy_handle = _new_live_child(store, 2)
    _persist_finished_receipt(store, healthy_child, "agent-2", healthy_handle)

    lifecycle_path = damaged_child.agent_lifecycle_path
    if damage == "missing":
        lifecycle_path.unlink()
    elif damage == "invalid-json":
        lifecycle_path.write_text("{", encoding="utf-8")
    elif damage == "non-dict":
        lifecycle_path.write_text("[]", encoding="utf-8")
    else:
        lifecycle = json.loads(lifecycle_path.read_text(encoding="utf-8"))
        if damage == "terminal-without-finished-at":
            lifecycle["state"] = "completed"
            lifecycle["finished_at"] = None
        else:
            lifecycle["state"] = "running"
            lifecycle["finished_at"] = "2026-09-04T10:00:01+00:00"
        lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    structured = status["structuredContent"]
    children = {child["handle"]: child for child in structured["children"]}
    assert structured["total"] == 2
    assert structured["truncated"] is False
    assert children[damaged_handle]["state"] == "failed"
    assert children[damaged_handle]["finished_at"] is not None
    assert reason in children[damaged_handle]["reason"]
    assert children[healthy_handle]["state"] == "running"
    assert f"child {damaged_handle}: state: failed" in status["content"][0]["text"]
    if damage in {"missing", "invalid-json"}:
        explicit = await _status(loop, damaged_handle)
        assert explicit["isError"] is False
        assert explicit["structuredContent"]["children"][0]["state"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "state"),
    [
        ("started_at", "", "running"),
        ("started_at", "not-a-time", "running"),
        ("started_at", None, "running"),
        ("finished_at", "", "completed"),
        ("finished_at", "not-a-time", "completed"),
        ("finished_at", 42, "completed"),
    ],
)
async def test_list_status_keeps_invalid_timestamps_visible(
    tmp_path: Path, field: str, value: object, state: str
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["state"] = state
    lifecycle[field] = value
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    structured = status["structuredContent"]
    item = structured["children"][0]
    assert item["state"] == "failed"
    assert "invalid child timestamps" in item["reason"]
    assert "finished_omitted" not in structured
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("turns_used", "tool_calls", "depth")
        for value in (None, {}, [])
    ],
)
async def test_list_status_keeps_invalid_numeric_metadata_visible(
    tmp_path: Path, field: str, value: object
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle[field] = value
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]
    assert item["state"] == "failed"
    assert f"invalid child metadata {field}" in item["reason"]
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("turns_used", -1),
        ("tool_calls", -1),
        ("depth", 0),
    ],
)
async def test_list_status_rejects_invalid_numeric_minimums(
    tmp_path: Path, field: str, value: int
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle[field] = value
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "failed"
    assert item["reason"] == f"unreadable: invalid child metadata {field}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("turns_used", "1"),
        ("tool_calls", 1.0),
        ("depth", "1"),
    ],
)
async def test_list_status_rejects_non_integer_numeric_metadata(
    tmp_path: Path, field: str, value: object
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle[field] = value
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "failed"
    assert item["reason"] == f"unreadable: invalid child metadata {field}"


@pytest.mark.asyncio
@pytest.mark.parametrize("state", [None, "unknown", "paused"])
async def test_list_status_rejects_invalid_states(
    tmp_path: Path, state: object
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["state"] = state
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "failed"
    assert "invalid child" in item["reason"]


@pytest.mark.asyncio
async def test_list_status_rejects_missing_state(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    del lifecycle["state"]
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "failed"
    assert item["reason"] == "unreadable: invalid child metadata state"


@pytest.mark.asyncio
async def test_projection_exception_with_unprintable_reason_is_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnprintableError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("cannot stringify")

        def __repr__(self) -> str:
            raise RuntimeError("cannot represent")

    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)

    def fail_projection(*args: object, **kwargs: object) -> dict[str, object]:
        raise UnprintableError()

    monkeypatch.setattr(agent_tools, "_project_agent_status", fail_projection)
    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )

    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["handle"] == handle
    assert item["state"] == "failed"
    assert item["reason"] == "unreadable: child status unavailable"
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_list_status_tolerates_legacy_budget_metadata(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle.update({"tree_budget": "x" * 20_000, "max_turns": 25})
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]
    assert item["state"] == "running"
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    [
        "agent_type",
        "description",
        "current_step",
    ],
)
async def test_list_status_bounds_displayed_string_metadata(
    tmp_path: Path, field: str
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle[field] = "x" * 20_000
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]
    assert item["state"] == "running"
    assert item[field]
    assert "[truncated]" in item[field]
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_list_all_stays_bounded_for_many_live_children(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    for index in range(1, 51):
        child, handle = _new_live_child(store, index, step="s" * 2_000)
        _persist_finished_receipt(store, child, f"agent-{index}", handle)

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    structured = status["structuredContent"]
    assert structured["truncated"] is True
    assert structured["next_offset"] == len(structured["children"])
    assert structured["total"] == 50
    assert len(structured["children"]) < structured["total"]
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_requested_status_bounds_result_and_step(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_finished_child(
        store,
        1,
        result="r" * 20_000,
        step="s" * 2_000,
    )
    _persist_finished_receipt(store, child, "agent-1", handle)
    status = await _status(
        AgentLoop(
            FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
        ),
        handle,
    )
    item = status["structuredContent"]["children"][0]
    assert "[truncated]" in item["final_result"]
    assert "[truncated]" in item["current_step"]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["started_at", "finished_at"])
async def test_list_status_keeps_oversized_timestamps_visible(
    tmp_path: Path, field: str
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_finished_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle[field] = "2026-09-04T10:00:00." + ("0" * 20_000) + "+00:00"
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop, handle)
    item = status["structuredContent"]["children"][0]
    assert status["isError"] is False
    assert item["state"] in {"completed", "failed"}
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed", [None, {}, [], -1, float("inf"), float("nan")])
async def test_list_status_keeps_invalid_elapsed_visible(
    tmp_path: Path, elapsed: object
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_finished_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["elapsed"] = elapsed
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop, handle)
    item = status["structuredContent"]["children"][0]
    assert status["isError"] is False
    assert item["state"] in {"completed", "failed"}
    assert "finished_omitted" not in status["structuredContent"]
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
@pytest.mark.parametrize("final_result", [None, {}, []])
async def test_list_status_keeps_non_string_final_result_visible(
    tmp_path: Path, final_result: object
) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_finished_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["final_result"] = final_result
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]
    assert item["state"] == "failed"
    assert "invalid child final_result" in item["reason"]
    assert "finished_omitted" not in status["structuredContent"]
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_list_status_closes_the_displayed_field_set(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    damaged_child, _ = _new_finished_child(store, 1)
    garbage = "x" * 20_000
    _persist_finished_receipt(store, damaged_child, "agent-1", garbage)
    lifecycle = json.loads(
        damaged_child.agent_lifecycle_path.read_text(encoding="utf-8")
    )
    lifecycle.update(
        {
            "handle": garbage,
            "state": garbage,
            "started_at": garbage,
            "finished_at": garbage,
            "elapsed": garbage,
            "turns_used": garbage,
            "tool_calls": garbage,
            "current_step": garbage,
            "depth": garbage,
            "agent_type": garbage,
            "description": garbage,
            "final_result": garbage,
            "started_monotonic": garbage,
            "monotonic_pid": garbage,
        }
    )
    damaged_child.agent_lifecycle_path.write_text(
        json.dumps(lifecycle), encoding="utf-8"
    )
    healthy_child, healthy_handle = _new_finished_child(store, 2)
    _persist_finished_receipt(store, healthy_child, "agent-2", healthy_handle)

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    structured = status["structuredContent"]
    unknown = [child for child in structured["children"] if child["state"] == "failed"]
    assert len(unknown) == 1
    assert unknown[0]["handle"]
    assert structured["finished_omitted"] == 1
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("handle", "wrong-handle"),
        ("state", []),
        ("started_at", None),
        ("finished_at", {}),
        ("elapsed", {}),
        ("turns_used", {}),
        ("tool_calls", []),
        ("current_step", {}),
        ("depth", []),
        ("agent_type", None),
        ("description", []),
        ("final_result", None),
    ],
)
async def test_projection_damage_keeps_the_child_visible(
    tmp_path: Path, field: str, value: object
) -> None:
    store = ConversationStore(tmp_path)
    finished = field in {"elapsed", "final_result"}
    child, handle = (
        _new_finished_child(store, 1) if finished else _new_live_child(store, 1)
    )
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle[field] = value
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop, handle if finished else None)

    assert status["isError"] is False
    assert len(status["structuredContent"]["children"]) == 1
    assert status["structuredContent"]["children"][0]["state"] == "failed"
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_projection_damage_keeps_generated_reason_visible(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    child.agent_lifecycle_path.write_text("{", encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "failed"
    assert item["reason"].startswith("unreadable:")
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_large_turn_count_degrades_one_row(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["turns_used"] = int("9" * 4_200)
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "failed"
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_huge_monotonic_value_degrades_one_row(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_live_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle.update(
        {
            "started_monotonic": int("9" * 4_200),
            "monotonic_pid": os.getpid(),
        }
    )
    child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "failed"
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


@pytest.mark.asyncio
async def test_unicode_final_result_is_bounded_by_encoded_bytes(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    child, handle = _new_finished_child(store, 1)
    _persist_finished_receipt(store, child, "agent-1", handle)
    lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
    lifecycle["final_result"] = "漢字🙂" * 5_000
    child.agent_lifecycle_path.write_text(
        json.dumps(lifecycle, ensure_ascii=False), encoding="utf-8"
    )

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    status = await _status(loop, handle)
    item = status["structuredContent"]["children"][0]

    assert status["isError"] is False
    assert item["state"] == "completed"
    assert item["final_result"]
    assert "[truncated]" in item["final_result"]
    assert len(encode_json(status)) <= loop.tool_registry.max_output_chars


def _seeded_status_bucket(lifecycle: dict[str, object], handle: str) -> str:
    if lifecycle.get("handle") != handle:
        return "unknown"
    state = lifecycle.get("state", "unknown")
    if type(state) is not str or state not in {
        "running",
        "completed",
        "failed",
        "canceled",
    }:
        return "unknown"
    finished_at = lifecycle.get("finished_at")
    if state == "running" and finished_at is not None:
        return "unknown"
    if state != "running" and finished_at is None:
        return "unknown"
    try:
        datetime.fromisoformat(lifecycle.get("started_at", "unknown"))
        if finished_at is not None:
            datetime.fromisoformat(finished_at)
            if "elapsed" in lifecycle:
                float(lifecycle["elapsed"])
    except (TypeError, ValueError, OverflowError):
        return "unknown"
    for field, minimum in (
        ("turns_used", 0),
        ("tool_calls", 0),
        ("depth", 1),
    ):
        value = lifecycle.get(field, 0)
        if type(value) is not int or value < minimum:
            return "unknown"
    for field, default in (
        ("current_step", "unknown"),
        ("agent_type", "general"),
        ("description", ""),
    ):
        if type(lifecycle.get(field, default)) is not str:
            return "unknown"
    if finished_at is not None and type(lifecycle.get("final_result", "")) is not str:
        return "unknown"
    return "finished" if state != "running" else "live"


@pytest.mark.asyncio
async def test_seeded_garbage_keeps_all_children_accounted_for(tmp_path: Path) -> None:
    randomizer = random.Random(147)
    store = ConversationStore(tmp_path)
    fields = (
        "handle",
        "state",
        "started_at",
        "finished_at",
        "elapsed",
        "turns_used",
        "tool_calls",
        "current_step",
        "depth",
        "agent_type",
        "description",
        "final_result",
    )
    expected: dict[str, set[str]] = {
        "live": set(),
        "finished": set(),
        "unknown": set(),
    }
    deterministic_child, deterministic_handle = _new_live_child(store, 0)
    _persist_finished_receipt(
        store, deterministic_child, "agent-deterministic", deterministic_handle
    )
    deterministic_lifecycle = json.loads(
        deterministic_child.agent_lifecycle_path.read_text(encoding="utf-8")
    )
    deterministic_lifecycle["state"] = "bogus"
    deterministic_child.agent_lifecycle_path.write_text(
        json.dumps(deterministic_lifecycle), encoding="utf-8"
    )
    expected["unknown"].add(deterministic_handle)

    for index in range(1, 201):
        child, handle = (
            _new_finished_child(store, index)
            if index % 2 == 0
            else _new_live_child(store, index)
        )
        _persist_finished_receipt(store, child, f"agent-{index}", handle)
        lifecycle = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))
        for field in fields:
            if randomizer.random() < 0.55:
                size = randomizer.randrange(0, 50_001)
                lifecycle[field] = randomizer.choice(
                    [
                        None,
                        {},
                        [],
                        randomizer.randrange(-10, 11),
                        "x" * size,
                        ("漢字🙂\x00" * ((size // 4) + 1))[:size],
                    ]
                )
        child.agent_lifecycle_path.write_text(
            json.dumps(lifecycle, ensure_ascii=False), encoding="utf-8"
        )
        expected[_seeded_status_bucket(lifecycle, handle)].add(handle)

    loop = AgentLoop(
        FakeBackend([]), store, max_turns=1, skill_catalog=SkillCatalog.empty()
    )
    seen: list[str] = []
    emitted_states: dict[str, str] = {}
    offset = 0
    first_finished_omitted: int | None = None
    while True:
        status = await _status(loop, offset=offset)
        assert status["isError"] is False
        assert len(encode_json(status)) <= loop.tool_registry.max_output_chars
        structured = status["structuredContent"]
        page = structured["children"]
        seen.extend(child["handle"] for child in page)
        emitted_states.update({child["handle"]: child["state"] for child in page})
        first_finished_omitted = structured.get(
            "finished_omitted", first_finished_omitted or 0
        )
        if not structured["truncated"]:
            break
        offset = structured["next_offset"]

    assert len(seen) == len(set(seen))
    all_handles = set().union(*expected.values())
    assert set(emitted_states) == expected["live"] | expected["unknown"]
    assert set(emitted_states).isdisjoint(expected["finished"])
    assert {
        handle for handle, state in emitted_states.items() if state == "running"
    } == expected["live"]
    assert {
        handle for handle, state in emitted_states.items() if state == "failed"
    } == expected["unknown"]
    assert emitted_states[deterministic_handle] == "failed"
    assert set(emitted_states.values()) <= {
        "running",
        "completed",
        "failed",
        "canceled",
        "unknown",
    }
    assert expected["live"] | expected["finished"] | expected["unknown"] == all_handles
    assert not (
        expected["live"] & expected["finished"]
        or expected["live"] & expected["unknown"]
        or expected["finished"] & expected["unknown"]
    )
    assert first_finished_omitted == len(expected["finished"])
    assert len(seen) + (first_finished_omitted or 0) == len(all_handles)


@pytest.mark.asyncio
async def test_last_progress_moves_on_progress_round_trips_and_old_records_report_unknown(
    tmp_path: Path,
) -> None:
    with ConversationStore(tmp_path) as store:
        child, handle = _new_live_child(store, 1)
        old_child, old_handle = _new_live_child(store, 2)
        with child, old_child:
            _persist_finished_receipt(store, child, "agent-1", handle)
            _persist_finished_receipt(store, old_child, "agent-2", old_handle)
            started = "2026-09-04T10:00:01+00:00"
            assert child.agent_lifecycle()["last_progress_at"] == started
            child.update_agent_lifecycle(current_step="turn 1: rate-limited until 10:05")
            assert child.agent_lifecycle()["last_progress_at"] == started, "step text alone is not progress"
            child.persist_child_activity(state=None, turns=1)
            turn_end = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))["last_progress_at"]
            assert datetime.fromisoformat(turn_end) > datetime.fromisoformat(started)
            remove_live_agent_lifecycle(child.agent_lifecycle_path)
            with ConversationStore(store.session_dir / "agents", session_id="1") as reopened:
                assert reopened.agent_lifecycle()["last_progress_at"] == turn_end
            child.transition_agent_suspension(reason="normal_exit")
            stamp = json.loads(child.agent_lifecycle_path.read_text(encoding="utf-8"))["last_progress_at"]

            old_child.transition_agent_suspension(reason="normal_exit")
            record = json.loads(old_child.agent_lifecycle_path.read_text(encoding="utf-8"))
            del record["last_progress_at"]
            old_child.agent_lifecycle_path.write_text(json.dumps(record), encoding="utf-8")
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        try:
            result = await _status(loop)
            items = {item["handle"]: item for item in result["structuredContent"]["children"]}
            text = result["content"][0]["text"]
            assert items[handle]["last_progress_at"] == stamp
            assert isinstance(items[handle]["seconds_since_progress"], float)
            assert items[handle]["seconds_since_progress"] >= 0
            assert items[old_handle]["last_progress_at"] is None
            assert items[old_handle]["seconds_since_progress"] is None, "an old record is unknown, not zero"
            assert f"child {old_handle}: state: suspended" in text
            assert "last_progress: unknown; " in text
            assert f"last_progress: {items[handle]['seconds_since_progress']:.1f}s ago; " in text
        finally:
            await loop.close()


class _FollowUpRig:
    """A parent loop and one live background child that takes follow-ups."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.prompt_ids: list[str] = []
        self.parent = ConversationStore(tmp_path, session_id="root")
        child, self.handle = _new_live_child(self.parent, 1)
        child.close()
        _persist_finished_receipt(self.parent, child, "agent-1", self.handle)
        call = ToolCall("agent-1", "agent", {"prompt": "inspect", "description": "agent-1"})
        self.parent.register_agent_child(
            call,
            child_session_path=str(child.session_dir),
            description="agent-1",
            agent_type="worker",
            background=True,
            accepts_follow_ups=True,
            child_instance_id=self.handle,
        )
        self._start()

    def _start(self) -> None:
        self.child = ConversationStore(self.parent.session_dir / "agents", session_id="1")
        self.loop = AgentLoop(FakeBackend([]), self.parent, skill_catalog=SkillCatalog.empty())
        owner = self.loop._background_owner
        channel = owner.conversation_channel
        channel.register_loop(self.handle)
        self.flow = StepDeliveryFlow(
            self.child, wake_sink=lambda _source: channel.wake(self.handle)
        )
        channel.register_delivery_flow(self.handle, self.flow)
        # test-contract: seam placeholder task models a live child watcher
        self.watcher = asyncio.create_task(asyncio.Event().wait())
        owner.register(
            self.handle, self.watcher.cancel, self.watcher,
            parent_store=self.parent, active_store=self.child,
        )

    async def step(self, action: str) -> None:
        if action == "send":
            result = await self.loop.tool_registry.execute(
                ToolCall(
                    f"send-{len(self.prompt_ids)}",
                    "agent_send",
                    {"child_instance_id": self.handle, "message": "same follow-up"},
                )
            )
            assert result["isError"] is False, result
            prompt_id = result["structuredContent"]["prompt_id"]
            assert f"queued follow-up {prompt_id} for {self.handle}" in result["content"][0]["text"]
            self.prompt_ids.append(prompt_id)
        elif action == "admit":
            await self.flow.prepare_request("idle_start", [])
        elif action == "settle":
            await self.flow.acknowledge_active()
        elif action == "cancel":
            assert await self.child.cancel_explicit_child("unspecified") is True
            self.child.finish_agent_lifecycle("canceled", final_result="canceled")
        elif action == "finish":
            self.child.finish_agent_lifecycle("completed", final_result="done")
        else:
            assert action == "restart"
            await self.close()
            self.parent = ConversationStore(self.tmp_path, session_id="root", _must_exist=True)
            self._start()

    async def close(self) -> None:
        self.watcher.cancel()
        await await_or_fail(
            asyncio.gather(self.watcher, return_exceptions=True), what="watcher drain"
        )
        await self.loop.close()
        self.child.close()
        self.parent.close()


@pytest.mark.parametrize(
    ("actions", "expected"),
    [
        pytest.param(["send"], ["queued"], id="enqueue"),
        pytest.param(["send", "admit"], ["admitted"], id="admit"),
        pytest.param(["send", "admit", "settle"], ["settled"], id="settle"),
        pytest.param(["send", "cancel"], ["terminal_unread"], id="cancel"),
        pytest.param(
            ["send", "admit", "settle", "send", "restart"],
            ["settled", "queued"],
            id="restart",
        ),
        pytest.param(
            ["send", "send", "admit", "settle"], ["settled", "queued"], id="duplicate"
        ),
        pytest.param(["send", "finish"], ["terminal_unread"], id="terminal-unread"),
    ],
)
@pytest.mark.asyncio
async def test_agent_status_reports_follow_up_transport_state(
    tmp_path: Path, actions: list[str], expected: list[str]
) -> None:
    rig = _FollowUpRig(tmp_path)
    try:
        for action in actions:
            await rig.step(action)
        assert len(set(rig.prompt_ids)) == len(rig.prompt_ids) == len(expected)
        recent = [
            {"prompt_id": prompt_id, "state": state}
            for prompt_id, state in zip(rig.prompt_ids, expected, strict=True)
        ]
        counts: dict[str, int] = {}
        for state in expected:
            counts[state] = counts.get(state, 0) + 1

        status = await _status(rig.loop, rig.handle)
        child = status["structuredContent"]["children"][0]
        assert child["follow_ups"] == {"counts": counts, "recent": recent}
        assert f"; follow_ups: {', '.join(f'{n} {s}' for s, n in counts.items())}" in (
            status["content"][0]["text"]
        )
        listed = (await _status(rig.loop))["structuredContent"]["children"]
        if child["state"] == "running":
            assert listed[0]["follow_ups"] == child["follow_ups"]
        else:
            assert listed == []
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_status_digest_is_bounded_to_the_viewed_page(tmp_path: Path) -> None:
    from tests.support.notification_fixtures import notification_payloads

    with ConversationStore(tmp_path) as store:
        backend = FakeBackend([])
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
        notes = {}
        try:
            for index in (4, 3, 2, 1):
                child, handle = _new_live_child(store, index)
                with child:
                    _persist_finished_receipt(store, child, "agent", handle)
                    exact = f"progress {index}\u2028" + "x" * 220
                    notes[handle] = store._append_row("notification", {
                        **notification_payloads()["child_idle"], "display_only": True,
                        "child_instance_id": handle, "child_session_path": str(child.session_dir),
                        "text": exact,
                    })
            result = await _status(loop)
            children = result["structuredContent"]["children"]
            assert "update_digest" not in result["structuredContent"]
            assert {row["handle"]: row["latest_update"] for row in children} == {
                handle: row.data["text"] for handle, row in notes.items()
            }

            def digest(result):
                return result["content"][0]["text"].split("\nOrdinary child updates:\n", 1)[1].splitlines()

            lines = digest(result)
            assert len(lines) == 3 and all(len(line) == 200 for line in lines)
            assert [line.split(" · ", 1)[0] for line in lines] == list(notes)[:3]
            page = await _status(loop, offset=2, limit=2)
            assert {line.split(" · ", 1)[0] for line in digest(page)} == {
                row["handle"] for row in page["structuredContent"]["children"]
            }
            handle = f"{store.session_id}:1"
            (line,) = digest(await _status(loop, handle))
            assert line.startswith(f"{handle} · ")
            assert set(store.delivery_fold.active_ordinary_updates) == {row.id for row in notes.values()}
            assert not backend.request_bytes
        finally:
            await loop.close()
