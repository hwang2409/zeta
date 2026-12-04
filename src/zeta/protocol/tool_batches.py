from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from .types import (
    ASSISTANT_RESPONSE_STATE,
    ASSISTANT_RESPONSE_SYNTHETIC,
    FAILED_TURN_MARKER,
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolResult,
    ToolUseContent,
)

logger = logging.getLogger(__name__)

NOT_RUN_TEXT = "not run: the turn was interrupted"
MAYBE_RUN_TEXT = (
    "interrupted: may or may not have taken effect; check before retrying"
)

_ASSISTANT = MessageRole.ASSISTANT
_TOOL_RESULT = MessageRole.TOOL_RESULT
_HARNESS_NUDGE_VALUE = MessageOrigin.HARNESS_NUDGE.value


def _identity_message(message: Message) -> Message:
    return message


def _maybe_run_stand_in(call_id: str) -> Message:
    return interrupted_tool_result(call_id, not_run=False)


def interrupted_tool_result(call_id: str, *, not_run: bool) -> Message:
    """Stand in for the result a dead process never wrote."""

    text = NOT_RUN_TEXT if not_run else MAYBE_RUN_TEXT
    return Message(
        _TOOL_RESULT,
        [TextContent(text)],
        tool_result=ToolResult(call_id, text, is_error=True),
    )


def repair_tool_batches[T](
    items: Sequence[T],
    message_of: Callable[[T], Message],
    stand_in: Callable[[str], T],
) -> list[T]:
    """Pair every tool call of an interrupted batch with exactly one result.

    A batch is interrupted when a later item follows before all its results
    exist (the process died mid-batch). Its real results stay, in call order,
    and ``stand_in`` supplies each missing one, so the model sees what already
    ran. A trailing incomplete batch is still in flight and stays as is. A
    failed provider reply's calls never ran, so that batch is left out.

    A call that asks for approval only at execute time stores a synthetic
    assistant anchor holding that call between the batch and its result; the
    anchor repeats a call of the open batch, so it is skipped, not sent.
    A harness notice written between a batch's results moves after them.
    """

    result: list[T] = []
    result_append = result.append
    result_extend = result.extend
    is_identity = message_of is _identity_message
    n = len(items)
    index = 0
    while index < n:
        item = items[index]
        message: Message = item if is_identity else message_of(item)  # type: ignore[assignment]
        index += 1
        if message.role is not _ASSISTANT:
            result_append(item)
            continue
        call_ids = _call_ids(message)
        if not call_ids:
            result_append(item)
            continue
        batch_results: list[T] = []
        by_id: dict[str, T] = {}
        notices: list[T] = []
        # notices not yet followed by a result or anchor of this batch
        pending: list[T] = []
        while index < n:
            next_item = items[index]
            candidate: Message = next_item if is_identity else message_of(next_item)  # type: ignore[assignment]
            role = candidate.role
            if role is _TOOL_RESULT:
                batch_results.append(next_item)
                tool_result = candidate.tool_result
                if tool_result is not None and tool_result.tool_call_id not in by_id:
                    by_id[tool_result.tool_call_id] = next_item
            elif (
                candidate.metadata
                and candidate.metadata.get(MESSAGE_ORIGIN_METADATA)
                == _HARNESS_NUDGE_VALUE
            ):
                # written mid-batch (shell cwd recovery); it follows the results
                pending.append(next_item)
                index += 1
                continue
            elif not _is_anchor(candidate, call_ids):
                break
            if pending:
                notices.extend(pending)
                pending.clear()
            index += 1
        # trailing notices are not part of the batch; they stay after it
        if pending:
            index -= len(pending)
        num_calls = len(call_ids)
        if num_calls == 1:
            unique = True
            complete = len(batch_results) == 1 and call_ids[0] in by_id
        else:
            call_id_set = set(call_ids)
            unique = len(call_id_set) == num_calls
            complete = (
                unique
                and len(batch_results) == num_calls
                and len(by_id) == num_calls
                and by_id.keys() == call_id_set
            )
        if complete:
            # parallel results are stored as each call ends; the model sees call order
            result_append(item)
            for call_id in call_ids:
                result_append(by_id[call_id])
        elif index == n:
            result_append(item)
            result_extend(batch_results)
        elif unique and not message.metadata.get(FAILED_TURN_MARKER):
            result_append(item)
            for call_id in call_ids:
                result_append(by_id.get(call_id) or stand_in(call_id))
        if notices:
            result_extend(notices)
    return result


def _call_ids(message: Message) -> list[str]:
    return [
        block.tool_call.id
        for block in message.content
        if type(block) is ToolUseContent
    ]


def _is_anchor(message: Message, call_ids: list[str]) -> bool:
    if (
        message.role is not _ASSISTANT
        or not message.metadata
        or message.metadata.get(ASSISTANT_RESPONSE_STATE) != ASSISTANT_RESPONSE_SYNTHETIC
        or not message.content
    ):
        return False
    return all(
        type(block) is ToolUseContent and block.tool_call.id in call_ids
        for block in message.content
    )


def complete_tool_batches(messages: Sequence[Message]) -> list[Message]:
    """Shape tool batches for a provider payload.

    Context assembly repairs interrupted batches first, with approval facts.
    Here none exist, so a missing result may or may not have taken effect.
    """

    kept: list[Message] | None = None
    previous: Message | None = None
    for index, message in enumerate(messages):
        if (
            message.role is _TOOL_RESULT
            and previous is not None
            and _is_eviction_receipt(previous)
            and not _call_ids(previous)
        ):
            if kept is None:
                kept = list(messages[:index])
            previous = message
            continue
        if kept is not None:
            kept.append(message)
        previous = message
    if kept is not None:
        logger.warning(
            "dropped %d orphan tool result(s) from provider payload",
            len(messages) - len(kept),
        )
        source: Sequence[Message] = kept
    else:
        source = messages
    return repair_tool_batches(source, _identity_message, _maybe_run_stand_in)


def _is_eviction_receipt(message: Message) -> bool:
    metadata = message.metadata
    if not metadata:
        return False
    fields = metadata.get("eviction_receipt_fields")
    return (
        type(fields) is dict
        and type(fields.get("collapsed_into_seq")) is int
        and type(fields.get("older_read")) is bool
    ) or (
        type(metadata.get("collapsed_into_seq")) is int
        and type(metadata.get("older_read")) is bool
    )
