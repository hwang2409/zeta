"""Behavior tests for request-time computer screenshot retention (ZETA-552)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from zeta.context_accounting import message_token_count
from zeta.context_eviction import EVICTION_KIND
from zeta.core.context import ContextAssembler
from zeta.core.context_parts.screenshot_retention import (
    SCREENSHOT_STUB_PREFIX,
    ScreenshotMemo,
    project_screenshots,
    screenshot_stub_text,
)
from zeta.core.context_parts.types import _ContextItem
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    RedactedThinkingContent,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolContentBlock,
    ToolImageBlock,
    ToolResult,
    ToolTextBlock,
    ToolUseContent,
    flatten_tool_content,
    with_message_origin,
)
from zeta.providers.anthropic import (
    PRESERVED_THINKING_MODELS,
    AnthropicApiKeyCredential,
    AnthropicBackend,
)
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.providers.codex_payload import build_responses_payload


class _NoCompletion:
    calls = 0

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("retention tests must not call a completion backend")


def _png_base64(seed: int, size: tuple[int, int] = (4, 4)) -> str:
    img = Image.new("RGB", size, color=(seed % 256, (seed * 37) % 256, (seed * 73) % 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _image_block(seed: int, size: tuple[int, int] = (4, 4)) -> ToolImageBlock:
    return {
        "type": "image",
        "data": _png_base64(seed, size=size),
        "mimeType": "image/png",
    }


def _text_block(text: str) -> ToolTextBlock:
    return {
        "type": "text",
        "text": text,
        "truncated": False,
        "full_size": len(text.encode("utf-8")),
    }


def _anthropic_backend(tmp_path: Path, model: str) -> AnthropicBackend:
    return AnthropicBackend(
        model=model,
        token_store=AnthropicApiKeyCredential("test-key"),
        diagnostics_path=tmp_path / f"diag-{model}.jsonl",
    )


def _append_user(store: ConversationStore, text: str) -> None:
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent(text)]),
            MessageOrigin.USER,
        )
    )


def _append_computer_round(
    store: ConversationStore,
    round_index: int,
    *,
    thinking: bool = False,
    redacted_thinking: bool = False,
    assistant_text: str | None = None,
    result_text: str | None = None,
    with_image: bool = True,
    image_size: tuple[int, int] = (4, 4),
    action: str = "screenshot",
) -> tuple[int, str | None]:
    call_id = f"comp-{round_index}"
    assistant_blocks: list[Any] = []
    if thinking:
        assistant_blocks.append(
            ThinkingContent(f"thought-{round_index}", signature=f"sig-{round_index}")
        )
    if redacted_thinking:
        assistant_blocks.append(RedactedThinkingContent(f"redacted-{round_index}"))
    if assistant_text is not None:
        assistant_blocks.append(TextContent(assistant_text))
    assistant_blocks.append(
        ToolUseContent(ToolCall(call_id, "computer", {"action": action}))
    )
    assistant_entry = store.append_message(
        Message(MessageRole.ASSISTANT, assistant_blocks)
    )

    result_blocks: list[ToolContentBlock] = []
    if result_text is not None:
        result_blocks.append(_text_block(result_text))
    image_data: str | None = None
    if with_image:
        image = _image_block(round_index, size=image_size)
        image_data = image["data"]
        result_blocks.append(image)

    flat = flatten_tool_content(result_blocks)
    result = ToolResult(call_id, flat, content_blocks=result_blocks)
    store.append_message(
        Message(MessageRole.TOOL_RESULT, [TextContent(flat)], tool_result=result)
    )
    return assistant_entry.seq, image_data


def _anthropic_payload(messages: Sequence[Message], model: str = "claude-sonnet-4-6") -> dict[str, Any]:
    return build_messages_payload(
        messages,
        [],
        model=model,
        max_tokens=16_384,
        thinking_budget=8_192,
    )


def _anthropic_image_datas(payload: dict[str, Any]) -> list[str]:
    images: list[str] = []
    for msg in payload["messages"]:
        content = msg["content"]
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "image":
                images.append(block["source"]["data"])
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                for nested in block["content"]:
                    if nested.get("type") == "image":
                        images.append(nested["source"]["data"])
    return images


def _anthropic_tool_results_by_id(payload: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for msg in payload["messages"]:
        content = msg["content"]
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "tool_result":
                results[block["tool_use_id"]] = block["content"]
    return results


def _codex_input_images(payload: dict[str, Any]) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    for item in payload["input"]:
        content = item.get("content")
        if isinstance(content, list):
            for block in content:
                if block.get("type") == "input_image":
                    images.append(block)
    return images


def _message_image_count(message: Message) -> int:
    result = message.tool_result
    if result is None or result.content_blocks is None:
        return 0
    return sum(1 for block in result.content_blocks if block["type"] == "image")


def _thinking_wire_prefix_hashes(payload: dict[str, Any]) -> dict[str, str]:
    """Map each sent thinking signature/redacted token to the sha256 of its wire prefix."""
    hashes: dict[str, str] = {}
    wire_messages = payload["messages"]
    for index, msg in enumerate(wire_messages):
        if msg["role"] != "assistant":
            continue
        content = msg["content"]
        if not isinstance(content, list):
            continue
        thinking_keys: list[str] = []
        for block in content:
            if block.get("type") == "thinking":
                thinking_keys.append(f"sig:{block['signature']}")
            elif block.get("type") == "redacted_thinking":
                thinking_keys.append(f"redacted:{block['data']}")
        if not thinking_keys:
            continue
        # Strip cache_control before hashing because cache breakpoints move on the
        # trailing turns without altering message content.
        prefix = _strip_cache_control(wire_messages[:index])
        digest = hashlib.sha256(
            json.dumps(prefix, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for key in thinking_keys:
            hashes[key] = digest
    return hashes


def _strip_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_cache_control(v)
            for k, v in value.items()
            if k != "cache_control"
        }
    if isinstance(value, list):
        return [_strip_cache_control(item) for item in value]
    return value


def _check_prefix_guard(
    payloads: Sequence[dict[str, Any]],
    *,
    generation_prefixes: dict[str, str] | None = None,
) -> list[str]:
    """Return violations where a thinking block's wire prefix changed across assemblies."""
    seen: dict[str, str] = dict(generation_prefixes or {})
    violations: list[str] = []
    for step, payload in enumerate(payloads):
        for key, digest in _thinking_wire_prefix_hashes(payload).items():
            previous = seen.get(key)
            if previous is None:
                seen[key] = digest
            elif previous != digest:
                violations.append(
                    f"step {step}: thinking block {key} prefix changed ({previous[:12]} -> {digest[:12]})"
                )
    return violations


def _wire_messages_digest(wire_messages: Sequence[dict[str, Any]]) -> str:
    prefix = _strip_cache_control(list(wire_messages))
    return hashlib.sha256(
        json.dumps(prefix, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# Test 1
@pytest.mark.asyncio
async def test_six_rounds_keeps_only_newest_screenshot_in_anthropic_and_codex_payloads(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "take screenshots")
        round_images: list[str] = []
        for i in range(1, 7):
            _, img = _append_computer_round(store, i, result_text=f"step {i}")
            assert img is not None
            round_images.append(img)

        assembler = ContextAssembler(store, token_budget=200_000)
        context = await assembler.assemble_context()

        anthropic = _anthropic_payload(context.messages)
        assert _anthropic_image_datas(anthropic) == [round_images[-1]]
        tool_results = _anthropic_tool_results_by_id(anthropic)
        for i in range(1, 6):
            content = tool_results[f"comp-{i}"]
            assert isinstance(content, str)
            assert f"step {i}" in content
            assert SCREENSHOT_STUB_PREFIX in content
        assert isinstance(tool_results["comp-6"], list)

        # Stored rows keep all 6 full images untouched.
        stored_images = 0
        for ref in store.branch_refs():
            entry = store.entry(ref)
            if entry.type != "message":
                continue
            msg = Message.from_dict(entry.data["message"])
            stored_images += _message_image_count(msg)
        assert stored_images == 6

        # Codex payload has exactly 1 input_image (round 6) and stubs older results.
        codex = build_responses_payload(context.messages, [], model="gpt-5.4")
        codex_images = _codex_input_images(codex)
        assert len(codex_images) == 1
        assert round_images[-1] in codex_images[0]["image_url"]
        codex_outputs = {
            item["call_id"]: item["output"]
            for item in codex["input"]
            if item.get("type") == "function_call_output"
        }
        for i in range(1, 6):
            assert SCREENSHOT_STUB_PREFIX in codex_outputs[f"comp-{i}"]
            assert f"step {i}" in codex_outputs[f"comp-{i}"]
    finally:
        store.close()


# Test 2
@pytest.mark.asyncio
async def test_mcp_tool_image_results_are_unchanged(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "inspect images")
        mcp_images: list[str] = []
        for idx in (1, 2):
            call_id = f"mcp-{idx}"
            store.append_message(
                Message(
                    MessageRole.ASSISTANT,
                    [ToolUseContent(ToolCall(call_id, "mcp__browser__capture", {}))],
                )
            )
            block = _image_block(100 + idx)
            mcp_images.append(block["data"])
            result = ToolResult(
                call_id,
                flatten_tool_content([block]),
                content_blocks=[block],
            )
            store.append_message(
                Message(MessageRole.TOOL_RESULT, [TextContent(result.content)], tool_result=result)
            )

        _, comp1 = _append_computer_round(store, 1)
        _, comp2 = _append_computer_round(store, 2)
        assert comp1 is not None and comp2 is not None

        assembler = ContextAssembler(store, token_budget=200_000)
        context = await assembler.assemble_context()
        payload = _anthropic_payload(context.messages)

        assert _anthropic_image_datas(payload) == [*mcp_images, comp2]
        tool_results = _anthropic_tool_results_by_id(payload)
        assert isinstance(tool_results["comp-1"], str)
        assert SCREENSHOT_STUB_PREFIX in tool_results["comp-1"]
    finally:
        store.close()


# Test 3
@pytest.mark.asyncio
async def test_forced_eviction_covering_live_screenshot_stubs_view_image_on_next_round(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "long computer task")
        round_images: list[str] = []
        for i in range(1, 7):
            _, img = _append_computer_round(
                store,
                i,
                assistant_text=f"working on step {i} " * 40,
                result_text=f"output {i} " * 40,
            )
            assert img is not None
            round_images.append(img)

        no_completion = _NoCompletion()
        # Tight budget so forced fresh eviction evicts earlier text/receipts while
        # keeping the round-6 live screenshot inside the eviction view.
        assembler = ContextAssembler(store, token_budget=6_000)
        evicted = await assembler.assemble_context(
            backend=no_completion,
            force=True,
            bypass_eviction_hysteresis=True,
        )
        assert no_completion.calls == 0
        marker = store.latest_compaction_marker()
        assert marker is not None and marker.data.get("kind") == EVICTION_KIND
        view_messages = [Message.from_dict(entry["message"]) for entry in marker.data["view"]]
        view_image_counts = [_message_image_count(m) for m in view_messages]
        assert sum(view_image_counts) == 1
        # Eviction assembly itself keeps the round-6 live screenshot.
        evicted_payload = _anthropic_payload(evicted.messages)
        assert _anthropic_image_datas(evicted_payload) == [round_images[5]]

        # Append round 7: round 6's image inside the view must now be stubbed.
        _, img7 = _append_computer_round(store, 7, result_text="output 7")
        assert img7 is not None
        context7 = await assembler.assemble_context()
        items7 = assembler._visible_items(
            [store.entry(ref) for ref in store.context_refs()],
            active_source_seqs=store.context_source_seqs(),
        )
        view_imgs_7 = sum(
            _message_image_count(item.message)
            for item in items7
            if item.entry is not None and item.entry.type == "compaction"
        )
        raw_imgs_7 = sum(
            _message_image_count(item.message)
            for item in items7
            if item.entry is not None and item.entry.type == "message"
        )
        assert view_imgs_7 == 0
        assert raw_imgs_7 == 1

        payload7 = _anthropic_payload(context7.messages)
        assert _anthropic_image_datas(payload7) == [img7]
        results7 = _anthropic_tool_results_by_id(payload7)
        round6_stub_at_7 = results7["comp-6"]
        assert isinstance(round6_stub_at_7, str)
        assert SCREENSHOT_STUB_PREFIX in round6_stub_at_7

        # Append round 8: no stubbed image comes back, and stub bytes are stable.
        _, img8 = _append_computer_round(store, 8, result_text="output 8")
        assert img8 is not None
        context8 = await assembler.assemble_context()
        items8 = assembler._visible_items(
            [store.entry(ref) for ref in store.context_refs()],
            active_source_seqs=store.context_source_seqs(),
        )
        assert (
            sum(
                _message_image_count(item.message)
                for item in items8
                if item.entry is not None and item.entry.type == "compaction"
            )
            == 0
        )
        assert (
            sum(
                _message_image_count(item.message)
                for item in items8
                if item.entry is not None and item.entry.type == "message"
            )
            == 1
        )
        payload8 = _anthropic_payload(context8.messages)
        assert _anthropic_image_datas(payload8) == [img8]
        results8 = _anthropic_tool_results_by_id(payload8)
        assert results8["comp-6"] == round6_stub_at_7
        assert isinstance(results8["comp-7"], str)
        assert SCREENSHOT_STUB_PREFIX in results8["comp-7"]

        # Reuse eviction inside hysteresis also keeps 0 view images and 1 raw image.
        reused = await assembler.assemble_context(
            backend=no_completion, force=True, bypass_eviction_hysteresis=False
        )
        assert no_completion.calls == 0
        assert _anthropic_image_datas(_anthropic_payload(reused.messages)) == [img8]
    finally:
        store.close()


# Test 4
@pytest.mark.asyncio
async def test_budget_fits_stubs_without_compaction_and_reuses_token_counts(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "fifty screenshots")
        for i in range(1, 51):
            _append_computer_round(store, i)

        # 50 unstubbed screenshots would exceed 50 * 1024 = 51,200 tokens;
        # stubs + 1 live screenshot fit easily inside 25,000.
        raw_total = sum(
            message_token_count(Message.from_dict(store.entry(ref).data["message"]))
            for ref in store.branch_refs()
            if store.entry(ref).type == "message"
        )
        budget = 25_000
        assert raw_total > budget

        counter_calls: list[Message] = []

        def spy_counter(message: Message) -> int:
            counter_calls.append(message)
            return message_token_count(message)

        assembler = ContextAssembler(
            store, token_budget=budget, token_counter=spy_counter
        )
        context1 = await assembler.assemble_context()
        assert context1.compacted is False
        assert store.compaction_marker_count() == 0
        assert context1.token_count == sum(
            message_token_count(m) for m in context1.messages
        )
        assert context1.token_count < budget

        # Append one tiny user message so _prepare_assembly re-runs _visible_items
        # and _count; none of the 101 unchanged earlier items should be recounted.
        counter_calls.clear()
        _append_user(store, "continue")
        context2 = await assembler.assemble_context()
        assert context2.compacted is False
        assert store.compaction_marker_count() == 0
        assert context2.token_count == sum(
            message_token_count(m) for m in context2.messages
        )
        assert len(counter_calls) == 1
        assert counter_calls[0].role is MessageRole.USER

        # Minor 1: memo checks source identity, not just id(source).
        memo = ScreenshotMemo()
        call_item = _ContextItem(
            None,
            Message(
                MessageRole.ASSISTANT,
                [
                    ToolUseContent(ToolCall("c1", "computer", {"action": "screenshot"})),
                    ToolUseContent(ToolCall("c2", "computer", {"action": "screenshot"})),
                ],
            ),
        )
        img_a = _image_block(1, size=(4, 4))
        img_b = _image_block(2, size=(16, 16))
        src_a = object()
        res1 = _ContextItem(
            None,
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("a")],
                tool_result=ToolResult("c1", "a", content_blocks=[img_a]),
            ),
            count_source=src_a,
        )
        res2 = _ContextItem(
            None,
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("b")],
                tool_result=ToolResult("c2", "b", content_blocks=[img_b]),
            ),
        )
        first = project_screenshots([call_item, res1, res2], memo=memo)
        assert first[1].message.tool_result is not None
        assert first[1].message.tool_result.content == screenshot_stub_text(img_a)
        # Re-run with the exact same source: memo hit returns the same object & sentinel.
        second = project_screenshots([call_item, res1, res2], memo=memo)
        assert second[1].message is first[1].message
        assert second[1].count_source is first[1].count_source
        # Simulate an id collision by storing a different source object under the same key.
        src_other = object()
        key = next(iter(memo.entries))
        old_entry = memo.entries[key]
        memo.entries[key] = type(old_entry)(
            source=src_other, message=old_entry.message, sentinel=old_entry.sentinel
        )
        third = project_screenshots([call_item, res1, res2], memo=memo)
        assert third[1].message is not first[1].message
        assert third[1].count_source is not first[1].count_source
    finally:
        store.close()


# Test 5
@pytest.mark.asyncio
async def test_non_preserved_sonnet_4_6_keeps_all_thinking_including_final_turn(
    tmp_path: Path,
) -> None:
    assert PRESERVED_THINKING_MODELS == frozenset({"claude-opus-5-5"})
    backend = _anthropic_backend(tmp_path, "claude-sonnet-4-6")
    assert backend.preserved_thinking is False

    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "click around")
        for i in range(1, 7):
            _append_computer_round(store, i, thinking=True)
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("final thought", signature="sig-final"),
                    TextContent("all done"),
                ],
            )
        )

        assembler = ContextAssembler(store, token_budget=200_000, backend=backend)
        context = await assembler.assemble_context()
        payload = _anthropic_payload(context.messages, model=backend.model)

        assert len(_anthropic_image_datas(payload)) == 1
        sent_sigs = [
            block["signature"]
            for msg in payload["messages"]
            if msg["role"] == "assistant" and isinstance(msg["content"], list)
            for block in msg["content"]
            if block.get("type") == "thinking"
        ]
        assert sent_sigs == [*(f"sig-{i}" for i in range(1, 7)), "sig-final"]
    finally:
        store.close()


# Test 6
@pytest.mark.asyncio
async def test_preserved_opus_5_5_30_rounds_and_edge_cases(tmp_path: Path) -> None:
    backend = _anthropic_backend(tmp_path, "claude-opus-5-5")
    assert backend.preserved_thinking is True

    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "start")
        # Non-computer turn before any computer work: thinking must stay.
        store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("pre-thought", signature="sig-pre"),
                    TextContent("planning"),
                ],
            )
        )
        # Minor 4: an image-free computer action before the first screenshot must
        # not trigger p or drop thinking on the following turn.
        _append_computer_round(
            store,
            0,
            thinking=True,
            with_image=False,
            result_text="clicked (10, 20)",
            action="left_click",
        )
        # 30 screenshot rounds; round 15 carries both ThinkingContent and RedactedThinkingContent.
        for i in range(1, 31):
            _append_computer_round(
                store,
                i,
                thinking=True,
                redacted_thinking=(i == 15),
            )
            if i == 10:
                # Minor 4: thinking-only assistant turn after p is dropped on the wire
                # without injecting a "[reasoning omitted]" placeholder.
                store.append_message(
                    Message(
                        MessageRole.ASSISTANT,
                        [ThinkingContent("only-thought", signature="sig-only")],
                    )
                )

        assembler = ContextAssembler(store, token_budget=400_000, backend=backend)
        context = await assembler.assemble_context()

        # Locate p: the tool_result for comp-1 (oldest stubbed screenshot).
        p_index = next(
            idx
            for idx, m in enumerate(context.messages)
            if m.tool_result is not None and m.tool_result.tool_call_id == "comp-1"
        )
        for idx, msg in enumerate(context.messages):
            if msg.role is not MessageRole.ASSISTANT:
                continue
            has_thinking = any(
                isinstance(b, (ThinkingContent, RedactedThinkingContent))
                for b in msg.content
            )
            if idx < p_index:
                assert has_thinking, f"assistant at {idx} before p should keep thinking"
            else:
                assert not has_thinking, f"assistant at {idx} after p must strip thinking"
            # Never inject a placeholder string into assistant output.
            for block in msg.content:
                if isinstance(block, TextContent):
                    assert "reasoning omitted" not in block.text

        payload = _anthropic_payload(context.messages, model=backend.model)
        assert len(_anthropic_image_datas(payload)) == 1
        sent_sigs = [
            block["signature"]
            for msg in payload["messages"]
            if msg["role"] == "assistant" and isinstance(msg["content"], list)
            for block in msg["content"]
            if block.get("type") == "thinking"
        ]
        # Pre-turn, image-free comp-0 call, and comp-1 call (all before p) keep thinking.
        assert sent_sigs == ["sig-pre", "sig-0", "sig-1"]
        # Empty thinking-only assistant turn must be omitted on the wire.
        for msg in payload["messages"]:
            if msg["role"] == "assistant":
                assert msg["content"]
    finally:
        store.close()


# Test 7
@pytest.mark.asyncio
async def test_preserved_eviction_two_cycles_monotonic_dropped_thinking(
    tmp_path: Path,
) -> None:
    backend = _anthropic_backend(tmp_path, "claude-opus-5-5")
    no_completion = _NoCompletion()
    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "multi-eviction computer run")
        pre = store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent("initial thought", signature="sig-init"),
                    TextContent("starting " * 20),
                ],
            )
        )
        assembler = ContextAssembler(store, token_budget=7_000, backend=backend)

        dropped_seqs: set[int] = set()
        seen_image_datas: list[str] = []
        stubbed_image_datas: set[str] = set()
        window_payloads: list[dict[str, Any]] = []

        def check_assembly(
            messages: Sequence[Message],
            items: Sequence[_ContextItem],
            *,
            after_eviction: bool = False,
        ) -> None:
            nonlocal window_payloads
            if after_eviction:
                window_payloads = []
            payload = _anthropic_payload(messages, model=backend.model)
            # Check no stubbed image ever comes back.
            live_images = _anthropic_image_datas(payload)
            assert len(live_images) <= 1
            for img in live_images:
                assert img not in stubbed_image_datas
            for prior in seen_image_datas:
                if prior not in live_images:
                    stubbed_image_datas.add(prior)

            # Minor 2: once thinking is dropped from an item (by projection or
            # eviction), it must never be sent again for that source_seq.
            for item in items:
                if item.entry is None or item.message.role is not MessageRole.ASSISTANT:
                    continue
                seq = item.source_seq
                has_thinking = any(
                    isinstance(b, (ThinkingContent, RedactedThinkingContent))
                    for b in item.message.content
                )
                if has_thinking:
                    assert seq not in dropped_seqs, f"thinking resurrected for seq={seq}"
                else:
                    # Only assistant turns that originally had thinking exist here
                    # (pre + every computer round assistant message).
                    dropped_seqs.add(seq)

            window_payloads.append(payload)
            assert _check_prefix_guard(window_payloads) == []

        def current_items() -> list[_ContextItem]:
            return assembler._visible_items(
                [store.entry(ref) for ref in store.context_refs()],
                active_source_seqs=store.context_source_seqs(),
            )

        # Rounds 1..6 before first eviction.
        for i in range(1, 7):
            _, img = _append_computer_round(
                store,
                i,
                thinking=True,
                assistant_text=f"step {i} " * 180,
                result_text=f"res {i} " * 180,
            )
            assert img is not None
            seen_image_datas.append(img)
            ctx = await assembler.assemble_context()
            check_assembly(ctx.messages, current_items())

        # First forced eviction.
        ev1 = await assembler.assemble_context(
            backend=no_completion, force=True, bypass_eviction_hysteresis=True
        )
        assert no_completion.calls == 0
        assert store.compaction_marker_count() == 1
        check_assembly(ev1.messages, current_items(), after_eviction=True)

        # 3 more rounds after eviction 1.
        for i in range(7, 10):
            _, img = _append_computer_round(
                store,
                i,
                thinking=True,
                assistant_text=f"step {i} " * 180,
                result_text=f"res {i} " * 180,
            )
            assert img is not None
            seen_image_datas.append(img)
            ctx = await assembler.assemble_context()
            check_assembly(ctx.messages, current_items())

        # Second forced eviction.
        ev2 = await assembler.assemble_context(
            backend=no_completion, force=True, bypass_eviction_hysteresis=True
        )
        assert no_completion.calls == 0
        assert store.compaction_marker_count() == 2
        check_assembly(ev2.messages, current_items(), after_eviction=True)

        # 2 more rounds after eviction 2.
        for i in range(10, 12):
            _, img = _append_computer_round(
                store,
                i,
                thinking=True,
                assistant_text=f"step {i} " * 180,
                result_text=f"res {i} " * 180,
            )
            assert img is not None
            seen_image_datas.append(img)
            ctx = await assembler.assemble_context()
            check_assembly(ctx.messages, current_items())

        assert pre.seq >= 1
        assert len(dropped_seqs) >= 9
    finally:
        store.close()


# Test 8
@pytest.mark.asyncio
async def test_model_switch_sonnet_to_opus_and_admission_forwarding(
    tmp_path: Path,
) -> None:
    sonnet = _anthropic_backend(tmp_path, "claude-sonnet-4-6")
    opus = _anthropic_backend(tmp_path, "claude-opus-5-5")

    store = ConversationStore(tmp_path)
    try:
        _append_user(store, "switch models mid-run")
        assembler = ContextAssembler(store, token_budget=200_000, backend=sonnet)
        assert assembler.request_admission.preserved_thinking is False

        for i in range(1, 6):
            _append_computer_round(store, i, thinking=True)
        ctx5 = await assembler.assemble_context()
        payload5 = _anthropic_payload(ctx5.messages, model=sonnet.model)
        sigs5 = [
            block["signature"]
            for msg in payload5["messages"]
            if msg["role"] == "assistant" and isinstance(msg["content"], list)
            for block in msg["content"]
            if block.get("type") == "thinking"
        ]
        assert sigs5 == [f"sig-{i}" for i in range(1, 6)]

        # Switch to preserved Opus 5.5 via update_backend.
        assembler.update_backend(opus)
        assert assembler.request_admission.preserved_thinking is True

        _append_computer_round(store, 6, thinking=True)
        ctx6 = await assembler.assemble_context()
        payload6 = _anthropic_payload(ctx6.messages, model=opus.model)
        sigs6 = [
            block["signature"]
            for msg in payload6["messages"]
            if msg["role"] == "assistant" and isinstance(msg["content"], list)
            for block in msg["content"]
            if block.get("type") == "thinking"
        ]
        # Only round 1 (before p=comp-1 result) keeps thinking; rounds 2..6 are dropped.
        assert sigs6 == ["sig-1"]
        assert len(_anthropic_image_datas(payload6)) == 1
    finally:
        store.close()


# Test 9
@pytest.mark.asyncio
async def test_prefix_guard_invariant_and_negative_control(tmp_path: Path) -> None:
    async def run_sequence(
        model: str, subdir: str
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        run_dir = tmp_path / subdir
        run_dir.mkdir()
        store = ConversationStore(run_dir)
        try:
            _append_user(store, "prefix guard sequence")
            backend = _anthropic_backend(run_dir, model)
            assembler = ContextAssembler(store, token_budget=200_000, backend=backend)
            payloads: list[dict[str, Any]] = []
            generation_prefixes: dict[str, str] = {}
            for i in range(1, 7):
                # Record the exact wire request on which round i's thinking block
                # would be generated before appending round i's assistant turn.
                before_ctx = await assembler.assemble_context()
                before_payload = _anthropic_payload(before_ctx.messages, model=model)
                generation_prefixes[f"sig:sig-{i}"] = _wire_messages_digest(
                    before_payload["messages"]
                )
                _append_computer_round(store, i, thinking=True)
                after_ctx = await assembler.assemble_context()
                payloads.append(_anthropic_payload(after_ctx.messages, model=model))
            return payloads, generation_prefixes
        finally:
            store.close()

    # Preserved Opus 5.5: every sent thinking block matches its generation prefix
    # and stays unchanged across all consecutive assemblies.
    preserved_payloads, preserved_gen = await run_sequence("claude-opus-5-5", "preserved")
    assert _check_prefix_guard(preserved_payloads, generation_prefixes=preserved_gen) == []

    # Negative control: non-preserved backend keeps thinking across stubbing, so
    # the prefix guard detects modified prefixes on rounds >= 2.
    unpreserved_payloads, unpreserved_gen = await run_sequence(
        "claude-sonnet-4-6", "unpreserved"
    )
    violations = _check_prefix_guard(
        unpreserved_payloads, generation_prefixes=unpreserved_gen
    )
    assert violations, "negative control must detect modified prefixes when preserved_thinking=False"
