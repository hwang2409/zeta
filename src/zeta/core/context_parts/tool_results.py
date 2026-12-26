"""Context-budget truncation for durable tool-result messages."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from ...protocol.tool_batches import interrupted_tool_result, repair_tool_batches
from ...protocol.types import Message, ToolResult, flatten_tool_content
from ..checkpoints import ConversationEntry
from .code_audit import code_projection, nested_approval_anchors
from .types import _ContextItem


def truncate_tool_results(
    messages: Sequence[Message],
    target: int,
    result_seqs: Mapping[int, int],
    token_counter: Callable[[Message], int],
) -> list[Message] | None:
    """Fit tool results by truncating the outputs with the most tokens first."""

    result = list(messages)
    message_tokens = [token_counter(message) for message in result]
    running_total = sum(message_tokens)
    if running_total <= target:
        return result
    candidates: list[tuple[int, int, int, str]] = []
    for index, message in enumerate(messages):
        tool_result = message.tool_result
        seq = result_seqs.get(id(message))
        if tool_result is None or seq is None:
            continue
        content = (
            flatten_tool_content(tool_result.content_blocks, detailed_images=True)
            if tool_result.content_blocks is not None
            else tool_result.content
        )
        candidates.append((-message_tokens[index], seq, index, content))
    for _, seq, index, content in sorted(candidates):
        if running_total <= target:
            break
        original = result[index].tool_result
        if original is None:
            continue
        low = 0
        high = len(content)
        best: tuple[Message, int] | None = None
        while low <= high:
            shown = (low + high) // 2
            replacement = _truncated_tool_message(result[index], content, shown, seq)
            replacement_tokens = token_counter(replacement)
            proposed_total = running_total - message_tokens[index] + replacement_tokens
            if proposed_total <= target:
                best = (replacement, replacement_tokens)
                low = shown + 1
            else:
                high = shown - 1
        if best is None:
            replacement = _truncated_tool_message(result[index], content, 0, seq)
            best = (replacement, token_counter(replacement))
            if best[1] >= message_tokens[index]:
                continue
        result[index], replacement_tokens = best
        running_total += replacement_tokens - message_tokens[index]
        message_tokens[index] = replacement_tokens
    return result if running_total <= target else None


def _truncated_tool_message(
    message: Message,
    content: str,
    shown: int,
    seq: int,
) -> Message:
    head_size = (shown + 1) // 2
    tail_size = shown - head_size
    excerpt = content[:head_size]
    if tail_size:
        excerpt += "\n…\n" + content[len(content) - tail_size :]
    marker = (
        f"[output truncated for context: showed {shown} of {len(content)} chars; "
        f"full output: recall_history seq_start={seq}, seq_end={seq}]"
    )
    excerpt = f"{excerpt}\n{marker}" if excerpt else marker
    original = message.tool_result
    if original is None:
        return message
    return Message(
        message.role,
        [],
        tool_result=ToolResult(
            original.tool_call_id,
            excerpt,
            is_error=original.is_error,
            is_canceled=original.is_canceled,
        ),
        metadata=dict(message.metadata),
    )


def with_interrupted_results(
    items: list[_ContextItem], entries: Sequence[ConversationEntry]
) -> list[_ContextItem]:
    """Repair batches a dead process left open, with this branch's approval facts.

    A call whose durable approval request never got ``allow`` did not run; any
    other call with no result may have run.
    """
    allowed = {
        entry.data.get("request_id")
        for entry in entries
        if entry.type == "approval_resolution" and entry.data.get("decision") == "allow"
    }
    requested = {
        request["request_id"]
        for entry in entries
        if entry.type == "message"
        for request in entry.data.get("approval_requests", ())
    }
    nested = nested_approval_anchors(entries)
    if nested:
        anchors = set(nested.values())
        items = [item for item in items if (
            (item.entry is None or item.entry.id not in anchors)
            and (item.message.tool_result is None or item.message.tool_result.tool_call_id not in nested)
        )]
    for i, item in enumerate(items):
        result = item.message.tool_result
        if result is not None and code_projection(result.structured_content):
            items[i] = replace(item, message=replace(
                item.message, tool_result=replace(result, structured_content=None),
            ), count_source=None)
    return repair_tool_batches(
        items,
        lambda item: item.message,
        lambda call_id: _ContextItem(
            None,
            interrupted_tool_result(
                call_id, not_run=call_id in requested and call_id not in allowed
            ),
        ),
    )
