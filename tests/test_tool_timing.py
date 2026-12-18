"""Durable tool-call timing (tool_timing storage feature) through the real agent loop."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tests.support.agent_lifecycle import wait_background_owner
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.test_agent import BackgroundBackend, _background_agent_call
from tests.test_code_mode import run_script
from zeta.compaction import CompactionPolicy
from zeta.context_eviction import recall_history
from zeta.core.approval import ApprovalPolicy
from zeta.core.store import ConversationIntegrityError, ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
)
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.providers.codex_payload import build_responses_payload
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature, advance
from zeta.tools import ToolRegistry

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


def _assert_timed(result: ToolResult | None) -> None:
    assert result is not None
    assert result.started_at is not None and result.ended_at is not None, result
    started = datetime.fromisoformat(result.started_at)
    ended = datetime.fromisoformat(result.ended_at)
    assert started.utcoffset() == ended.utcoffset() == timedelta(0)
    assert ended >= started


def _provider_requests(messages, tools) -> bytes:
    anthropic = build_messages_payload(messages, tools, model="claude", max_tokens=16384)
    codex = build_responses_payload(messages, tools, model="gpt")
    return json.dumps([anthropic, codex], default=str).encode()


async def _run(home: Path, calls: list[ToolCall], *, register, policy=None, on_event=None):
    """One turn with ``calls``; return stored results, live events, the backend, and the loop's registry."""
    store = ConversationStore(home / "sessions", session_id="root")
    registry = ToolRegistry(home, register_builtin=False, skill_catalog=SkillCatalog.empty(), approval_policy=policy)
    register(registry)
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=calls), ScriptedTurn([TextContent("done")])],
        request_serializer=_provider_requests,
    )
    loop = AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())
    events: list[StreamEvent] = []

    async def collect() -> None:
        async for event in loop.run_turn("start", origin=MessageOrigin.USER):
            events.append(event)
            if on_event is not None:
                on_event(event)

    try:
        await await_or_fail(collect(), what="timed turn")
        results = {m.tool_result.tool_call_id: m.tool_result for m in branch_messages(store) if m.tool_result}
        recalled = recall_history(store, seq_start=1, seq_end=100)
        return results, events, backend, registry, recalled, list(branch_messages(store))
    finally:
        await await_or_fail(loop.close(), what="close timed loop")
        store.close()


def _echo(registry: ToolRegistry, *, requires_approval: bool = False) -> None:
    async def echo(arguments, abort_signal):
        del arguments, abort_signal
        await asyncio.sleep(0.01)
        return "echoed"

    registry.register("echo", echo, requires_approval=requires_approval)


@pytest.mark.asyncio
async def test_a_dispatched_call_stores_and_publishes_one_timing_that_never_reaches_a_model(tmp_path: Path) -> None:
    results, events, backend, registry, recalled, messages = await _run(
        tmp_path, [ToolCall("echo-1", "echo", {})], register=_echo,
    )
    stored = results["echo-1"]
    _assert_timed(stored)
    [start] = [e for e in events if e.type is StreamEventType.TOOL_EXECUTION_START]
    [end] = [e for e in events if e.type is StreamEventType.TOOL_EXECUTION_END]
    assert start.data["started_at"] == stored.started_at
    assert (end.tool_result.started_at, end.tool_result.ended_at) == (stored.started_at, stored.ended_at)
    assert registry._tool_starts == {}
    # the replayed result reaches the next provider request, its compaction source, and recall without timing
    assert b"echoed" in backend.request_bytes[1] and b"started_at" not in backend.request_bytes[1]
    summarizer = FakeBackend([ScriptedTurn([TextContent("summary")])])
    await CompactionPolicy(summarizer).summarize_chunked(messages)
    assert b"echoed" in summarizer.request_bytes[0] and b"started_at" not in summarizer.request_bytes[0]
    [recalled_result] = [line for line in recalled.splitlines() if '"tool_call_id":"echo-1"' in line]
    assert "echoed" in recalled_result and "started_at" not in recalled_result and "ended_at" not in recalled


@pytest.mark.asyncio
async def test_a_call_canceled_while_running_is_timed_to_its_cancel(tmp_path: Path) -> None:
    started = asyncio.Event()
    store = ConversationStore(tmp_path / "sessions", session_id="root")
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())

    async def block(arguments, abort_signal):
        del arguments, abort_signal
        started.set()
        await asyncio.wait_for(asyncio.Event().wait(), 10)

    registry.register("block", block, requires_approval=False)
    loop = AgentLoop(
        FakeBackend([ScriptedTurn(tool_calls=[ToolCall("block-1", "block", {})]), ScriptedTurn([TextContent("x")])]),
        store, registry=registry, skill_catalog=SkillCatalog.empty(),
    )

    async def collect() -> None:
        async for _event in loop.run_turn("start", origin=MessageOrigin.USER):
            pass

    turn = asyncio.create_task(collect())
    try:
        await await_or_fail(started.wait(), what="tool start")
        loop.abort()
        await await_or_fail(turn, what="canceled turn")
        result = store.tool_result("block-1")
        assert result is not None and result.is_canceled
        _assert_timed(result)
        assert registry._tool_starts == {}
    finally:
        turn.cancel()
        await await_or_fail(asyncio.wait({turn}), what="turn cleanup")
        await await_or_fail(loop.close(), what="close canceled loop")
        store.close()


@pytest.mark.asyncio
async def test_a_call_denied_before_start_has_no_timing(tmp_path: Path) -> None:
    policy = ApprovalPolicy()

    def deny(event: StreamEvent) -> None:
        if event.type is StreamEventType.TOOL_APPROVAL_START:
            assert policy.resolve(event.tool_call.id, "deny")

    results, events, _, registry, _, _ = await _run(
        tmp_path, [ToolCall("echo-1", "echo", {})],
        register=lambda r: _echo(r, requires_approval=True), policy=policy, on_event=deny,
    )
    denied = results["echo-1"]
    assert denied.is_error and denied.started_at is None and denied.ended_at is None
    assert not [e for e in events if e.type is StreamEventType.TOOL_EXECUTION_START]
    assert registry._tool_starts == {}


@pytest.mark.asyncio
async def test_a_home_below_the_feature_epoch_writes_no_timing_and_refuses_a_timed_row(tmp_path: Path) -> None:
    advance(tmp_path, expected_epoch=0, target_epoch=FEATURE_EPOCHS[StorageFeature.TOOL_TIMING] - 1)
    results, events, _, _, _, _ = await _run(tmp_path, [ToolCall("echo-1", "echo", {})], register=_echo)
    assert results["echo-1"].started_at is None
    [start] = [e for e in events if e.type is StreamEventType.TOOL_EXECUTION_START]
    assert "started_at" not in start.data
    store = ConversationStore(tmp_path / "sessions", session_id="other")
    try:
        stamp = "2026-12-18T10:00:00.000000+00:00"
        timed = ToolResult("hand-1", "x", started_at=stamp, ended_at=stamp)
        with pytest.raises(ConversationIntegrityError):
            store.append_message(Message(MessageRole.TOOL_RESULT, [TextContent("x")], tool_result=timed))
    finally:
        store.close()


@pytest.mark.asyncio
async def test_a_nested_code_call_is_timed_on_its_own_events(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("nested")
    registries: list[ToolRegistry] = []
    outer, events, _ = await run_script(
        tmp_path, "output((await tools.read({path: 'note.txt'})).content);",
        loop_setup=lambda loop: registries.append(loop.tool_registry),
    )
    _assert_timed(outer)
    nested = [e for e in events if e.tool_call is not None and e.tool_call.name == "read"]
    [start] = [e for e in nested if e.type is StreamEventType.TOOL_EXECUTION_START]
    [end] = [e for e in nested if e.type is StreamEventType.TOOL_EXECUTION_END]
    assert start.data["started_at"] == end.tool_result.started_at
    _assert_timed(end.tool_result)
    assert registries[0]._tool_starts == {}


@pytest.mark.asyncio
async def test_a_background_agent_running_row_and_live_end_carry_one_timing(tmp_path: Path) -> None:
    backend = BackgroundBackend([_background_agent_call()])
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        events = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]
        stored = store.tool_result("background-1")
        assert stored is not None and stored.structured_content["status"] == "running"
        _assert_timed(stored)
        [end] = [
            e for e in events
            if e.type is StreamEventType.TOOL_EXECUTION_END and e.tool_call is not None and e.tool_call.id == "background-1"
        ]
        assert (end.tool_result.started_at, end.tool_result.ended_at) == (stored.started_at, stored.ended_at)
        assert loop.tool_registry._tool_starts == {}
        backend.release_child.set()
        await wait_background_owner(loop)
    finally:
        backend.release_child.set()
        await await_or_fail(loop.close(), what="close background loop")
        store.close()
