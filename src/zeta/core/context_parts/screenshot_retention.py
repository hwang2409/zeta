"""Request-time screenshot retention and preserved-thinking projection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from ...protocol.types import (
    Message,
    MessageRole,
    RedactedThinkingContent,
    TextContent,
    ThinkingBindingBackend,
    ThinkingContent,
    ToolContentBlock,
    ToolImageBlock,
    ToolTextBlock,
    ToolUseContent,
    flatten_tool_content,
)
from .types import _ContextItem

COMPUTER_TOOL_NAME = "computer"
KEEP_LATEST = 1
SCREENSHOT_STUB_PREFIX = "[screenshot omitted: older than the latest screenshot; "

_Decision = tuple[tuple[int, ...], bool]


@dataclass(frozen=True, slots=True)
class _MemoEntry:
    source: object
    message: Message
    sentinel: object


class ScreenshotMemo:
    """Bounded per-assembler memo of projected messages, swapped atomically."""

    __slots__ = ("entries",)

    def __init__(self) -> None:
        self.entries: dict[tuple[int, _Decision], _MemoEntry] = {}

    def clear(self) -> None:
        self.entries = {}


def is_preserved_thinking_backend(backend: object) -> bool:
    """Return whether a backend binds thinking blocks to the message prefix."""
    return isinstance(backend, ThinkingBindingBackend) and bool(
        backend.preserved_thinking
    )


def screenshot_stub_text(image: ToolImageBlock) -> str:
    """Build deterministic stub text for an older screenshot without decoding."""
    byte_size = len(image["data"]) * 3 // 4
    kb = max(1, (byte_size + 512) // 1024) if byte_size else 0
    return f"{SCREENSHOT_STUB_PREFIX}{image['mimeType']}, ~{kb} KB]"


def _has_thinking(message: Message) -> bool:
    return any(
        isinstance(block, (ThinkingContent, RedactedThinkingContent))
        for block in message.content
    )


def _stub_computer_images(message: Message) -> Message:
    result = message.tool_result
    if result is None or result.content_blocks is None:
        return message
    new_blocks: list[ToolContentBlock] = []
    for block in result.content_blocks:
        if block["type"] == "image":
            stub = screenshot_stub_text(block)
            stub_block: ToolTextBlock = {
                "type": "text",
                "text": stub,
                "truncated": False,
                "full_size": len(stub.encode("utf-8")),
            }
            new_blocks.append(stub_block)
        else:
            new_blocks.append(block)
    new_content = flatten_tool_content(new_blocks)
    new_result = replace(result, content=new_content, content_blocks=new_blocks)
    new_message_content = [TextContent(new_content)] if message.content else []
    return replace(message, content=new_message_content, tool_result=new_result)


def _strip_thinking(message: Message) -> Message:
    content = [
        block
        for block in message.content
        if not isinstance(block, (ThinkingContent, RedactedThinkingContent))
    ]
    return replace(message, content=content)


def _plan(
    items: Sequence[_ContextItem],
    *,
    preserved_thinking: bool,
) -> tuple[dict[int, tuple[int, ...]], int | None] | None:
    """Identify computer screenshot results to stub and the thinking cutoff index."""
    computer_ids = {
        block.tool_call.id
        for item in items
        for block in item.message.content
        if isinstance(block, ToolUseContent)
        and block.tool_call.name == COMPUTER_TOOL_NAME
    }
    if not computer_ids:
        return None

    with_images: list[tuple[int, tuple[int, ...]]] = []
    for index, item in enumerate(items):
        result = item.message.tool_result
        if (
            item.message.role is not MessageRole.TOOL_RESULT
            or result is None
            or result.tool_call_id not in computer_ids
            or result.content_blocks is None
        ):
            continue
        image_indexes = tuple(
            i for i, block in enumerate(result.content_blocks) if block["type"] == "image"
        )
        if image_indexes:
            with_images.append((index, image_indexes))

    to_stub = with_images[:-KEEP_LATEST] if KEEP_LATEST > 0 else with_images
    stub_map = dict(to_stub)
    oldest_invalidating = min(stub_map) if preserved_thinking and stub_map else None
    return stub_map, oldest_invalidating


def _project_item(
    item: _ContextItem,
    decision: _Decision,
    prior_memo: dict[tuple[int, _Decision], _MemoEntry],
    next_memo: dict[tuple[int, _Decision], _MemoEntry],
    *,
    use_memo: bool,
) -> _ContextItem:
    stub_indexes, strip_thinking = decision
    if not stub_indexes and not strip_thinking:
        return item

    source = item.count_source
    if use_memo and source is not None:
        key = (id(source), decision)
        cached = prior_memo.get(key)
        if cached is not None and cached.source is source:
            next_memo[key] = cached
            return replace(item, message=cached.message, count_source=cached.sentinel)

    new_message = item.message
    if stub_indexes:
        new_message = _stub_computer_images(new_message)
    if strip_thinking:
        new_message = _strip_thinking(new_message)

    if use_memo and source is not None:
        sentinel = object()
        next_memo[(id(source), decision)] = _MemoEntry(
            source=source, message=new_message, sentinel=sentinel
        )
        return replace(item, message=new_message, count_source=sentinel)
    return replace(item, message=new_message, count_source=None)


def project_screenshots(
    items: Sequence[_ContextItem],
    *,
    preserved_thinking: bool = False,
    memo: ScreenshotMemo | None = None,
) -> list[_ContextItem]:
    """Keep only the newest computer screenshot as an image; stub older ones.

    On preserved-thinking backends, strip thinking blocks from every assistant
    item after the oldest stubbed computer screenshot result so no thinking
    block is sent with a modified prefix.
    """
    plan = _plan(items, preserved_thinking=preserved_thinking)
    if plan is None:
        if memo is not None:
            memo.clear()
        return list(items)

    stub_map, oldest_invalidating = plan
    prior_memo = memo.entries if memo is not None else {}
    next_memo: dict[tuple[int, _Decision], _MemoEntry] = {}
    use_memo = memo is not None

    projected = [
        _project_item(
            item,
            (
                stub_map.get(index, ()),
                preserved_thinking
                and oldest_invalidating is not None
                and index > oldest_invalidating
                and item.message.role is MessageRole.ASSISTANT
                and _has_thinking(item.message),
            ),
            prior_memo,
            next_memo,
            use_memo=use_memo,
        )
        for index, item in enumerate(items)
    ]

    if memo is not None:
        memo.entries = next_memo
    return projected
