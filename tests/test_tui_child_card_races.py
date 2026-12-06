from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from rich.console import Console

from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, TextContent, ToolCall
from zeta.tui.cards import agent_sync
from zeta.tui.cards.agent import AgentCard


@pytest.fixture
def child_card(tmp_path: Path) -> Iterator[tuple[AgentCard, ConversationStore]]:
    child = ConversationStore(tmp_path / "agents", session_id="1")
    card = AgentCard(ToolCall("call", "agent", {"prompt": "inspect"}))
    try:
        child.append_message(Message(MessageRole.ASSISTANT, [TextContent("previous")]))
        card.set_child_session_path(str(child.session_dir))
        yield card, child
    finally:
        card.release_transcript_source()
        child.close()


def _rendered(card: AgentCard) -> str:
    console = Console(width=100, color_system=None)
    with console.capture() as capture:
        console.print(card.refresh())
    return capture.get()


@pytest.mark.asyncio
@pytest.mark.parametrize("settles", [True, False], ids=["retry-succeeds", "retry-exhausted"])
async def test_observer_movement_does_not_replace_child_tail_with_unavailable(
    child_card: tuple[AgentCard, ConversationStore],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    settles: bool,
) -> None:
    card, child = child_card
    assert "assistant: previous" in _rendered(card)
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("new tail")]))
    # test-contract: seam force the existing observer fallback without a large fixture
    monkeypatch.setattr(agent_sync, "_MAX_REVERSE_SCAN_BYTES", 1)
    loop = asyncio.get_running_loop()
    original = ConversationStore._check_observer_source
    log = child.session_dir / "conversation.jsonl"
    replacement = child.session_dir / "replacement.jsonl"
    contents = log.read_bytes()
    moves = 0

    async def replace_log() -> None:
        replacement.write_bytes(contents)
        os.replace(replacement, log)

    def check(store, stat, retry_source_change):
        nonlocal moves
        if not settles or moves < 2:
            moves += 1
            asyncio.run_coroutine_threadsafe(replace_log(), loop).result(timeout=10)
        return original(store, stat, retry_source_change)

    # test-contract: seam move the real log after the observer reads it, before validation
    monkeypatch.setattr(ConversationStore, "_check_observer_source", check)
    await asyncio.wait_for(agent_sync.refresh_agent_cards([card]), 10)
    rendered = _rendered(card)
    assert "assistant: previous" in rendered, "observer movement must preserve the prior tail"
    assert "child transcript unavailable" not in rendered
    assert ("assistant: new tail" in rendered) is settles
    # Each observer open already checks a moved file twice before it raises.
    assert moves == (2 if settles else 4)
    if not settles:
        assert await asyncio.wait_for(agent_sync.refresh_agent_cards([card]), 10) == [False]
        rendered = _rendered(card)
        assert "assistant: previous" in rendered
        assert "child transcript unavailable" not in rendered
        assert moves == 8
    warnings = [record for record in caplog.records if record.name == agent_sync.__name__]
    assert len(warnings) == (0 if settles else 1)
    assert all(record.exc_info is None for record in warnings)


@pytest.mark.asyncio
async def test_close_after_selection_does_not_replace_child_tail_with_unavailable(
    child_card: tuple[AgentCard, ConversationStore],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    card, _ = child_card
    assert "assistant: previous" in _rendered(card)
    source = card.transcript_source
    assert source is not None
    loop = asyncio.get_running_loop()
    selected = asyncio.Event()
    resume = threading.Event()
    original = agent_sync.refresh_agent_transcripts

    def after_selection(sources):
        loop.call_soon_threadsafe(selected.set)
        assert resume.wait(10), "close did not release worker"
        return original(sources)

    monkeypatch.setattr(agent_sync, "refresh_agent_transcripts", after_selection)
    task = asyncio.create_task(agent_sync.refresh_agent_cards([card]))
    try:
        await asyncio.wait_for(selected.wait(), 10)
        # Keep the same binding to prove closed work cannot publish, even before detach.
        await asyncio.wait_for(asyncio.to_thread(source.close), 10)
    finally:
        resume.set()
        changes = await asyncio.wait_for(task, 10)

    rendered = _rendered(card)
    assert "assistant: previous" in rendered, "close must preserve the prior tail"
    assert "child transcript unavailable" not in rendered
    assert changes == [False]
    warnings = [record for record in caplog.records if record.name == agent_sync.__name__]
    assert len(warnings) == 1
    assert warnings[0].exc_info is None
