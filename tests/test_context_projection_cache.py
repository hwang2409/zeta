"""Projected eviction-view messages are reused across requests without changing bytes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.support.branch_reads import branch_entries, marker_view
from zeta.core.context import ContextAssembler
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)

BUDGET = 1000
TAIL = 8
ROUNDS = 6


def _request(value: str) -> Message:
    return with_message_origin(Message(MessageRole.USER, [TextContent(value)]), MessageOrigin.USER)


def _append_round(store: ConversationStore, index: int) -> None:
    store.append_message(_request(f"request {index}"))
    call_id = f"read-{index}"
    store.append_message(Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall(call_id, "read", {"path": f"file-{index}.md"}))],
    ))
    store.append_message(Message(
        MessageRole.TOOL_RESULT,
        tool_result=ToolResult(call_id, f"output {index}\n" * 800),
    ))


def _wire(messages: list[Message]) -> str:
    return json.dumps([message.to_dict() for message in messages])


async def _cold_wire(store: ConversationStore) -> str:
    return _wire(await ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL).assemble())


def _markers(store: ConversationStore) -> list[dict]:
    return [entry.data for entry in branch_entries(store) if entry.type == "compaction"]


async def _evicted_store(store: ConversationStore, assembler: ContextAssembler) -> None:
    """Commit several eviction markers through the production assembly path."""
    for index in range(ROUNDS):
        _append_round(store, index)
        await assembler.assemble_context()
    _assert_evicted(store)


def _assert_evicted(store: ConversationStore) -> None:
    markers = [entry for entry in branch_entries(store) if entry.type == "compaction"]
    assert sum(marker.data.get("kind") == "evict" for marker in markers) >= 3
    assert any(marker.data.get("pinned_message") for marker in markers)
    assert any(
        item["message"].get("metadata", {}).get("context_evicted")
        for marker in markers
        for item in marker_view(store, marker)
    )


@pytest.mark.asyncio
async def test_cached_assembly_matches_cold_assembly_byte_for_byte(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    try:
        assembler = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        for index in range(ROUNDS):
            _append_round(store, index)
            warm = _wire((await assembler.assemble_context()).messages)
            assert warm == await _cold_wire(store)
        _assert_evicted(store)
        markers = _markers(store)

        first = _wire(await assembler.assemble())
        second = _wire(await assembler.assemble())

        assert first == second == await _cold_wire(store)
        assert _markers(store) == markers
    finally:
        store.close()


@pytest.mark.asyncio
async def test_repeat_prepare_decodes_only_new_tail_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    try:
        assembler = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        await _evicted_store(store, assembler)
        await assembler.assemble()
        decode = Message.from_dict.__func__
        decoded: list[object] = []

        def counting(cls: type[Message], value: object) -> Message:
            decoded.append(value)
            return decode(cls, value)

        # test-contract: seam count stored-message decodes during one prepare
        monkeypatch.setattr(Message, "from_dict", classmethod(counting))
        await assembler.prepare_context()
        unchanged = len(decoded)
        monkeypatch.undo()
        store.append_message(_request("one new row"))
        monkeypatch.setattr(Message, "from_dict", classmethod(counting))
        await assembler.prepare_context()
        appended = len(decoded) - unchanged
        monkeypatch.undo()

        assert (unchanged, appended) == (0, 1)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_mutating_a_returned_message_does_not_change_the_next_assembly(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    try:
        assembler = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        await _evicted_store(store, assembler)
        messages = await assembler.assemble()
        expected = _wire(messages)

        for message in messages:
            message.metadata["poison"] = True
            message.content.append(TextContent("poison"))

        assert _wire(await assembler.assemble()) == expected
    finally:
        store.close()
