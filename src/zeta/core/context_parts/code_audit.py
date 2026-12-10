"""Identify nested approval audit pairs without changing the stored schema."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from ...protocol.types import ASSISTANT_RESPONSE_SYNTHETIC
from ..store import ConversationEntry, ConversationStore
from ..store._rows import MessageFacts

# Nested tool calls one code invocation may make; bounds its audit rows and call ids.
MAX_NESTED_CALLS = 200


def nested_call_index(call_id: str, parent: str) -> int | None:
    """The index of `<parent>:code:<n>`, or None unless n is a canonical 1..MAX_NESTED_CALLS."""
    index = call_id.removeprefix(parent + ":code:")
    if index != call_id and re.fullmatch(r"[1-9][0-9]{0,2}", index) and int(index) <= MAX_NESTED_CALLS:
        return int(index)
    return None


def nested_approval_anchors(entries: Sequence[ConversationEntry]) -> dict[str, str]:
    outers: set[str] = set()
    anchors: dict[str, str] = {}
    for entry in entries:
        if entry.type != "message":
            continue
        message = entry.data.get("message", {})
        if message.get("role") != "assistant":
            continue
        blocks = message.get("content", ())
        synthetic = message.get("metadata", {}).get("response_state") == ASSISTANT_RESPONSE_SYNTHETIC
        calls = [block["tool_call"] for block in blocks if block.get("type") == "tool_use"]
        if not synthetic:
            outers.update(call["id"] for call in calls if call.get("name") == "code")
        elif len(blocks) == 1 and len(calls) == 1:
            call_id = calls[0]["id"]
            parent = call_id.rpartition(":code:")[0]
            if (parent in outers and nested_call_index(call_id, parent) is not None
                    and any(row.get("request_id") == call_id for row in entry.data.get("approval_requests", ()))):
                anchors[call_id] = entry.id
    return anchors


def branch_nested_approval_anchors(store: ConversationStore) -> dict[str, str]:
    """The anchors on the store's branch; decodes the branch only when a `:code:` request exists."""
    refs = store.branch_refs()
    if not any(
        isinstance(ref.facts, MessageFacts) and any(":code:" in request for request in ref.facts.approval_request_ids)
        for ref in refs
    ):
        return {}
    return nested_approval_anchors(tuple(store.entry(ref) for ref in refs))


def nested_call_data(call_id: str, parent: str) -> dict[str, object]:
    index = nested_call_index(call_id, parent)
    return {} if index is None else {"code_parent_id": parent, "code_call_index": index}


def code_projection(structured: Mapping[str, object] | None) -> Mapping[str, object]:
    code = (structured or {}).get("code_mode")
    return code if isinstance(code, dict) and code.get("version") == 1 else {}
