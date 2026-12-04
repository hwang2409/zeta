"""Identify nested approval audit pairs without changing the stored schema."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...protocol.types import ASSISTANT_RESPONSE_SYNTHETIC
from ..store import ConversationEntry


def _is_positive_ascii_int(value: str) -> bool:
    return bool(value) and value[0] != "0" and value.isascii() and value.isdigit()


def nested_approval_anchors(entries: Sequence[ConversationEntry]) -> dict[str, str]:
    outers: set[str] = set()
    anchors: dict[str, str] = {}
    for entry in entries:
        if entry.type != "message":
            continue
        message = entry.data.get("message")
        if not message or message.get("role") != "assistant":
            continue
        blocks = message.get("content", ())
        metadata = message.get("metadata")
        synthetic = (
            metadata is not None
            and metadata.get("response_state") == ASSISTANT_RESPONSE_SYNTHETIC
        )
        if not synthetic:
            for block in blocks:
                if block.get("type") == "tool_use":
                    call = block["tool_call"]
                    if call.get("name") == "code":
                        outers.add(call["id"])
        elif len(blocks) == 1 and blocks[0].get("type") == "tool_use":
            call_id = blocks[0]["tool_call"]["id"]
            parent, marker, index = call_id.rpartition(":code:")
            if (
                marker
                and parent in outers
                and _is_positive_ascii_int(index)
                and any(
                    row.get("request_id") == call_id
                    for row in entry.data.get("approval_requests", ())
                )
            ):
                anchors[call_id] = entry.id
    return anchors


def nested_call_data(call_id: str, parent: str) -> dict[str, object]:
    prefix = parent + ":code:"
    if call_id.startswith(prefix):
        index = call_id[len(prefix) :]
        if _is_positive_ascii_int(index):
            value = int(index)
            if value <= 50:
                return {"code_parent_id": parent, "code_call_index": value}
    return {}


def code_projection(structured: Mapping[str, object] | None) -> Mapping[str, object]:
    code = (structured or {}).get("code_mode")
    return code if isinstance(code, dict) and code.get("version") == 1 else {}
