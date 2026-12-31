"""Ask the user for a decision without blocking other work."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Literal, TypedDict

from ...attention_records import (
    MAX_ASK_CHARS,
    MAX_WHY_CHARS,
    AttentionStore,
    call_attention_id,
)
from ...protocol.types import StructuredToolResult
from ...runtime.execution import ToolExecutionContext
from .._results import _success_result, text_block
from ..registry import ToolRegistry


class RequestAttentionArguments(TypedDict, total=False):
    ask: str
    why: str
    options: list[str]
    default: str
    title: str  # old name of ask, still sent by resumed history and older instructions
    recommendation: str  # free-text advice from the old contract; never a default
    kind: Literal["decision", "answer", "decided", "deferred"]


async def _request_attention(
    registry: ToolRegistry,
    arguments: RequestAttentionArguments,
    *,
    execution_context: ToolExecutionContext | None = None,
) -> StructuredToolResult:
    if "ask" in arguments and "title" in arguments:
        raise ValueError("give either ask or title, not both")
    ask = arguments.get("ask", arguments.get("title"))
    if ask is None:
        raise ValueError("ask is required")
    # identity and anchor are read on the loop; only the durable write leaves it
    store = registry.session_store
    refs = store.branch_refs()
    anchor = refs[-1] if refs else None
    request = partial(
        AttentionStore(store.session_dir, writer_epoch=store.observed_storage_epoch).request,
        session_id=store.session_id,
        project_id=registry.project_id,
        entry_id=anchor.id if anchor else None,
        entry_seq=anchor.seq if anchor else None,
        title=ask,
        why=arguments["why"],
        options=arguments.get("options", ()),
        default=arguments.get("default"),
        recommendation=arguments.get("recommendation"),
        kind=arguments.get("kind", "decision"),
        legacy="title" in arguments or "recommendation" in arguments,
        attention_id=(
            None if execution_context is None
            else call_attention_id(store.session_id, execution_context.tool_call.id)
        ),
    )
    # success follows the durable commit; the call id names the item, so a replay of a
    # cancelled or failed call returns that item (even if answered) and files nothing new
    write = asyncio.create_task(asyncio.to_thread(request))
    write.add_done_callback(lambda task: task.cancelled() or task.exception())
    record = await asyncio.shield(write)
    return _success_result(
        text_block(f"Attention requested: {record.title} ({record.id})"),
        structured_content={"attention_id": record.id, "kind": record.kind},
    )


def register(registry: ToolRegistry) -> None:
    registry.register_session_tool(
        "request_attention",
        _request_attention,
        binding="shared",
        description=(
            "Use once per topic to put important user attention in the inbox, then continue work. "
            "Set kind to decision only when the user must choose; include options and a default when useful. "
            "Set kind to answer for a direct answer to an earlier user question, decided for an important decision you made for the user, or deferred for an important issue you left for the user. "
            f"ask is one line of at most {MAX_ASK_CHARS} characters that the user can act on alone: the question, the answer, the decision, or the action needed. "
            f"why is at most {MAX_WHY_CHARS} characters of self-contained context, assuming the user has read nothing since their last message. "
            "Do not use this for routine progress, and do not repeat an open item. "
            "The user answers with /decisions reply or a user inbox message whose in_reply_to is the item id; that closes it."
        ),
        parameters={
            "type": "object",
            "properties": {
                "ask": {
                    "type": "string",
                    "description": f"One line, at most {MAX_ASK_CHARS} characters; shown first.",
                },
                "why": {
                    "type": "string",
                    "description": f"Self-contained context and result, at most {MAX_WHY_CHARS} characters.",
                },
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Decision choices; invalid for answer, decided, or deferred.",
                },
                "default": {
                    "type": "string",
                    "description": (
                        "The option you take if the user does not answer; exactly one of options. "
                        "Invalid for answer, decided, or deferred."
                    ),
                },
                "kind": {
                    "type": "string",
                    "enum": ["decision", "answer", "decided", "deferred"],
                    "description": "Item purpose. Omit for a decision that needs the user's answer.",
                },
                "title": {"type": "string", "description": "Deprecated; use ask."},
                "recommendation": {"type": "string", "description": "Deprecated free-text advice; prefer default."},
            },
            "required": ["why"],
            "additionalProperties": False,
        },
        requires_approval=False,
    )
