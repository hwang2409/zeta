"""The provider-completion append boundary: ordering and cancellation (ZETA-271).

The assistant row with its approval requests, and an ask's request row, are
written off the event loop. A cancellation that arrives while such a write is
underway must still end the task, with no open approval and no unpaired tool
call.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.core.abort import AbortSignal
from zeta.core.approval import ApprovalPolicy
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

WRITE_HOLD_SECONDS = 0.5
SESSION = "boundary"


async def _collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


class _HeldWrite:
    """Hold the first durable write whose bytes contain ``marker``.

    The write may run on the loop thread (a sync append) or on a worker
    thread (an off-loop append). ``started`` fires on the loop either way;
    the hold ends at ``release`` or after ``WRITE_HOLD_SECONDS``, so a sync
    append cannot deadlock the loop that would release it.
    """

    def __init__(self, marker: bytes) -> None:
        self.marker = marker
        self.started = asyncio.Event()
        self.release = threading.Event()
        self._loop = asyncio.get_running_loop()
        self._seen = False

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = ConversationStore._write_bytes

        def write_bytes(store: ConversationStore, data: bytes) -> None:
            if not self._seen and self.marker in data:
                self._seen = True
                self._loop.call_soon_threadsafe(self.started.set)
                self.release.wait(WRITE_HOLD_SECONDS)
            original(store, data)

        # test-contract: durability hold the row write wherever it runs
        monkeypatch.setattr(ConversationStore, "_write_bytes", write_bytes)


def _assert_tool_calls_paired(store: ConversationStore) -> None:
    """Each tool call on the active branch has exactly one later receipt."""
    open_calls: set[str] = set()
    receipts: dict[str, int] = {}
    for message in branch_messages(store):
        for block in message.content:
            if isinstance(block, ToolUseContent):
                open_calls.add(block.tool_call.id)
        if message.tool_result is not None:
            call_id = message.tool_result.tool_call_id
            assert call_id in open_calls, f"receipt before its call: {call_id}"
            receipts[call_id] = receipts.get(call_id, 0) + 1
    assert receipts == dict.fromkeys(open_calls, 1)


def _assert_no_open_approval(path: Path, *, paired: bool = True) -> None:
    reopened = ConversationStore(path, session_id=SESSION)
    try:
        assert reopened.pending_approval_page_now().items == ()
        if paired:
            _assert_tool_calls_paired(reopened)
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_cancel_while_the_append_is_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The write is underway when the cancellation arrives: the row is durable,
    # and the cancel must still end the turn at once with nothing left open.
    store = ConversationStore(tmp_path, session_id=SESSION)
    store.bind_owner_thread()
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("call-held", "echo", {})]),
        ScriptedTurn(content=[TextContent("must not be requested")]),
    ])
    loop = AgentLoop(
        backend,
        store,
        tools={"echo": lambda _: "echoed"},
        approval_policy=ApprovalPolicy(store=store),
        max_turns=3,
        skill_catalog=SkillCatalog.empty(),
    )
    held = _HeldWrite(b"call-held")
    held.install(monkeypatch)
    task = asyncio.create_task(
        _collect(loop.run_turn("start", origin=MessageOrigin.USER))
    )
    try:
        await asyncio.wait_for(held.started.wait(), 10)
        task.cancel()
        held.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
    finally:
        held.release.set()
        await loop.close()
    assert len(backend.calls) == 1
    store.close()
    _assert_no_open_approval(tmp_path)


@pytest.mark.asyncio
async def test_cancel_while_an_ask_request_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The approval request row is underway when the asking task is
    # canceled. A request that was published (on_pending ran) belongs to the
    # caller's abort path; one that was never published must not stay open.
    store = ConversationStore(tmp_path, session_id=SESSION, cwd=tmp_path)
    store.bind_owner_thread()
    policy = ApprovalPolicy(store=store)
    call = ToolCall("call-ask", "bash", {"command": "pwd", "cwd": str(tmp_path)})
    capability = ResolvedCapability(
        "bash", None, True, "command", "pwd", ApprovalBinding.CWD, None,
        call.arguments,
    )
    published: list[str] = []
    held = _HeldWrite(b"call-ask")
    held.install(monkeypatch)
    task = asyncio.create_task(
        policy.authorize(
            call,
            AbortSignal(),
            capability=capability,
            on_pending=lambda: published.append(call.id),
        )
    )
    try:
        await asyncio.wait_for(held.started.wait(), 10)
        task.cancel()
        held.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        decision = await store.approval_resolution(call.id)
        if published:
            # The caller (tool dispatch) aborts what it saw published.
            assert decision is None
            assert policy.abort(call.id)
        else:
            assert decision is not None and decision["decision"] == "abort"
    finally:
        held.release.set()
    store.close()
    # The receipt for the synthetic call is the dispatcher's, not tested here.
    _assert_no_open_approval(tmp_path, paired=False)
