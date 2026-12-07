"""History from another provider never carries its opaque reasoning blobs to the active one."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    RedactedThinkingContent,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.providers.codex_payload import build_responses_payload
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

CODEX_BLOB = "gAAAAcodex-encrypted-content"
ANTHROPIC_SIGNATURE = "anthropic-thinking-signature"
REASONING = {
    "codex": [ThinkingContent("private reasoning", CODEX_BLOB)],
    "anthropic": [
        ThinkingContent("private reasoning", ANTHROPIC_SIGNATURE),
        RedactedThinkingContent("anthropic-redacted-blob"),
    ],
}


def _sent_history(
    tmp_path: Path, metadata: dict[str, Any], *, issuer: str, active: str, sequence: int,
) -> list[Message]:
    """Run one turn over a stored tool loop and return what the backend received."""
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    try:
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [
                    *REASONING[issuer],
                    TextContent("checking"),
                    ToolUseContent(ToolCall("call_x", "read", {"path": "a"})),
                ],
                metadata=metadata,
            )
        )
        store.append_message(
            Message(MessageRole.TOOL_RESULT, tool_result=ToolResult("call_x", "file a"))
        )
        backend = FakeBackend([ScriptedTurn(content=[TextContent("next")])])
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
        loop.account_context = SimpleNamespace(
            active_provider=active, switch_sequence=sequence, account_state_unknown=False,
        )

        async def run() -> None:
            try:
                async for _ in loop.run_turn("continue", origin=MessageOrigin.USER):
                    pass
            finally:
                await loop.close()

        asyncio.run(run())
        return backend.calls[0][0]
    finally:
        store.close()


def _anthropic(messages: list[Message]) -> dict[str, Any]:
    return build_messages_payload(messages, [], model="claude-sonnet-4-6", max_tokens=16_384)


def _codex(messages: list[Message]) -> dict[str, Any]:
    return build_responses_payload(messages, [], model="gpt-5.4")


def _assert_no_reasoning_sent(sent: list[Message]) -> None:
    assistant = next(message for message in sent if message.role is MessageRole.ASSISTANT)
    assert [type(block).__name__ for block in assistant.content] == [
        "TextContent",
        "ToolUseContent",
    ]


def _assert_anthropic_has_no_foreign_blobs(sent: list[Message]) -> None:
    _assert_no_reasoning_sent(sent)
    payload = _anthropic(sent)
    blocks = [block for message in payload["messages"] for block in message["content"]]
    types = [block["type"] for block in blocks]
    assert "thinking" not in types and "redacted_thinking" not in types, types
    assert CODEX_BLOB not in json.dumps(payload)
    assert {"type": "text", "text": "checking"} in blocks
    tool_use = next(block for block in blocks if block["type"] == "tool_use")
    tool_result = next(block for block in blocks if block["type"] == "tool_result")
    assert tool_use["id"] == tool_result["tool_use_id"] == "call_x"


def test_codex_history_reaches_anthropic_without_reasoning(tmp_path: Path) -> None:
    sent = _sent_history(
        tmp_path,
        {"account_provider": "codex", "account_switch_sequence": 0, "model": "gpt-5.4"},
        issuer="codex",
        active="anthropic",
        sequence=0,
    )
    _assert_anthropic_has_no_foreign_blobs(sent)


def test_anthropic_history_reaches_codex_without_reasoning(tmp_path: Path) -> None:
    sent = _sent_history(
        tmp_path,
        {
            "account_provider": "anthropic",
            "account_switch_sequence": 0,
            "model": "claude-sonnet-4-6",
        },
        issuer="anthropic",
        active="codex",
        sequence=0,
    )
    _assert_no_reasoning_sent(sent)
    payload = _codex(sent)
    items = payload["input"]
    assert not [item for item in items if item.get("type") == "reasoning"], items
    assert ANTHROPIC_SIGNATURE not in json.dumps(payload)
    calls = [item for item in items if item.get("type") == "function_call"]
    outputs = [item for item in items if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in calls] == ["call_x"]
    assert [item["call_id"] for item in outputs] == ["call_x"]
    assert "checking" in json.dumps(items)


@pytest.mark.parametrize(
    ("metadata", "dropped"),
    [
        ({"model": "gpt-5.4"}, True),
        ({}, False),
    ],
    ids=["untagged-foreign-model", "untagged-no-model"],
)
def test_untagged_history_uses_model_to_find_its_provider(
    tmp_path: Path, metadata: dict[str, Any], dropped: bool
) -> None:
    sent = _sent_history(tmp_path, metadata, issuer="codex", active="anthropic", sequence=0)
    if dropped:
        _assert_anthropic_has_no_foreign_blobs(sent)
    else:
        assistant = next(message for message in sent if message.role is MessageRole.ASSISTANT)
        assert assistant.content[0] == ThinkingContent("private reasoning", CODEX_BLOB)


def test_same_provider_same_sequence_keeps_reasoning(tmp_path: Path) -> None:
    sent = _sent_history(
        tmp_path,
        {"account_provider": "codex", "account_switch_sequence": 0, "model": "gpt-5.4"},
        issuer="codex",
        active="codex",
        sequence=0,
    )
    reasoning = [item for item in _codex(sent)["input"] if item.get("type") == "reasoning"]
    assert [item.get("encrypted_content") for item in reasoning] == [CODEX_BLOB]


def test_same_provider_other_sequence_keeps_text_without_signatures(tmp_path: Path) -> None:
    sent = _sent_history(
        tmp_path,
        {
            "account_provider": "anthropic",
            "account_switch_sequence": 0,
            "model": "claude-sonnet-4-6",
        },
        issuer="anthropic",
        active="anthropic",
        sequence=1,
    )
    assistant = next(message for message in sent if message.role is MessageRole.ASSISTANT)
    assert assistant.content[0] == ThinkingContent("private reasoning")
    payload = json.dumps(_anthropic(sent))
    assert ANTHROPIC_SIGNATURE not in payload and "redacted_thinking" not in payload
    assert "checking" in payload
