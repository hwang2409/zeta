"""Tests for bounded binary search and cached byte-size in agent_output paging."""

from __future__ import annotations

import random
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

from zeta.agent.receipt import encode_json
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
from zeta.tools import agent as agent_tools
from zeta.tools.registry import text_block


def _oracle_agent_output_page(
    output: str,
    *,
    handle: str,
    offset: int,
    limit: int | None,
    max_bytes: int,
) -> dict[str, object] | None:
    """Reference copy of the pre-cap _agent_output_page algorithm on main."""
    total = len(output)
    requested_end = total if limit is None else min(total, offset + limit)

    def build(candidate: str, candidate_end: int) -> dict[str, object]:
        block = text_block(candidate, full_size=len(output.encode("utf-8")))
        block["full_size_chars"] = total
        block["truncated"] = candidate_end < total
        if candidate_end < total:
            block["next_offset"] = candidate_end
        return {
            "content": [block],
            "isError": False,
            "structuredContent": {
                "handle": handle,
                "offset": offset,
                "truncated": candidate_end < total,
                "total": total,
                **({"next_offset": candidate_end} if candidate_end < total else {}),
            },
        }

    low = offset
    high = requested_end
    while low < high:
        middle = (low + high + 1) // 2
        result = build(output[offset:middle], middle)
        if len(encode_json(result)) <= max_bytes:
            low = middle
        else:
            high = middle - 1
    result = build(output[offset:low], low)
    return result if len(encode_json(result)) <= max_bytes else None


_ALPHABETS = (
    "abcdefghijklmnopqrstuvwxyz0123456789 :_-/",
    "éüñøβж中文字€😀🚀𐐷",
    '"\\\n\r\t\b\f\x00\x01\x1fa',
    'assistant: step é 中 😀 "\\\n\t\x00\x1f{"k":"v"}\n',
)


def _random_output(rng: random.Random, length: int) -> str:
    alphabet = rng.choice(_ALPHABETS)
    return "".join(rng.choices(alphabet, k=length))


def test_agent_output_page_matches_oracle_across_seeded_cases() -> None:
    rng = random.Random(20261231)
    outputs = [
        "",
        "a",
        '"\\\n\x00',
        "😀" * 50,
        *(_random_output(rng, rng.choice((1, 17, 128, 600, 2_500, 6_000))) for _ in range(46)),
    ]

    cases = 0
    for output in outputs:
        total = len(output)
        for _ in range(50):
            handle = f"parent:{rng.randint(1, 999)}"
            offset_mode = rng.randrange(5)
            if offset_mode == 0:
                offset = 0
            elif offset_mode == 1:
                offset = total
            elif offset_mode == 2:
                offset = total + rng.randint(1, 25)
            else:
                offset = rng.randint(0, total)

            limit_mode = rng.randrange(4)
            if limit_mode == 0:
                limit = None
            elif limit_mode == 1:
                limit = 1
            elif limit_mode == 2:
                limit = rng.randint(1, max(1, total + 10))
            else:
                limit = rng.randint(1, 500)

            max_bytes = rng.choice((0, 50, 180, 256, 512, 1_024, 4_096, 10_000))

            expected = _oracle_agent_output_page(
                output,
                handle=handle,
                offset=offset,
                limit=limit,
                max_bytes=max_bytes,
            )
            actual = agent_tools._agent_output_page(
                output,
                handle=handle,
                offset=offset,
                limit=limit,
                max_bytes=max_bytes,
            )
            assert actual == expected
            if actual is not None:
                assert encode_json(actual) == encode_json(expected)
            cases += 1

    assert cases >= 2_000


def test_agent_output_page_caps_encoded_chars_to_max_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = ('assistant: lorem é 中 "quote" \\slash\\\n' * 15_000)[:500_000]
    max_bytes = 2_000
    original_encode = agent_tools.encode_json
    encoded_text_lengths: list[int] = []

    def counting_encode(payload: object) -> bytes:
        if isinstance(payload, dict):
            content = payload.get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                text = content[0].get("text")
                if isinstance(text, str):
                    encoded_text_lengths.append(len(text))
        return original_encode(payload)

    # test-contract: complexity measure encoded slice lengths in page binary search
    monkeypatch.setattr(agent_tools, "encode_json", counting_encode)

    for offset, limit in ((0, None), (100_000, None), (0, 250_000)):
        encoded_text_lengths.clear()
        page = agent_tools._agent_output_page(
            output,
            handle="parent:1",
            offset=offset,
            limit=limit,
            max_bytes=max_bytes,
        )
        assert page is not None
        assert encoded_text_lengths
        assert max(encoded_text_lengths) <= max_bytes
        assert sum(encoded_text_lengths) <= max_bytes * (max_bytes.bit_length() + 2)


@pytest.mark.asyncio
async def test_agent_output_caches_full_byte_size_across_pages(
    tmp_path: Path,
) -> None:
    parent = ConversationStore(tmp_path, session_id="parent")
    child = ConversationStore(
        parent.session_dir / "agents",
        session_id="1",
        _storage_lease=parent._storage_lease,
    )
    try:
        payload = "é中😀" * 1_500
        child.append_message(Message(MessageRole.ASSISTANT, [TextContent(payload)]))
        call = ToolCall("call-1", "agent", {})
        parent.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("start")]), MessageOrigin.USER
            )
        )
        parent.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        parent.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("running")],
                tool_result=ToolResult(
                    call.id,
                    "running",
                    structured_content={
                        "child_instance_id": "parent:1",
                        "child_session_path": str(child.session_dir),
                    },
                ),
            )
        )
        registry = SimpleNamespace(
            max_output_chars=2_000,
            session_store=parent,
            _agent_output_cache=OrderedDict(),
            _agent_output_cache_chars=0,
        )

        expected_full_text = f"assistant: {payload}\n"
        expected_full_bytes = len(expected_full_text.encode("utf-8"))
        offset = 0
        collected: list[str] = []
        while True:
            page = await agent_tools._agent_output(
                registry, {"handle": "parent:1", "offset": offset}, object()
            )
            assert page["isError"] is False
            block = page["content"][0]
            assert block["full_size"] == expected_full_bytes
            assert block["full_size_chars"] == len(expected_full_text)
            collected.append(block["text"])
            structured = page["structuredContent"]
            if not structured["truncated"]:
                break
            offset = structured["next_offset"]

        assert "".join(collected) == expected_full_text
        assert len(registry._agent_output_cache) == 1
        cached_entry = next(iter(registry._agent_output_cache.values()))
        assert cached_entry[2] == expected_full_bytes
    finally:
        child.close()
        parent.close()
