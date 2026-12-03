"""Project ACP's typed request into complete, plain approval facts."""

from __future__ import annotations

import json
import unicodedata

from acp.schema import (
    ContentToolCallContent,
    FileEditToolCallContent,
    TextContentBlock,
    ToolCallUpdate,
)

from .client import ACPError


def _display(value: str) -> str:
    # Escape invisibles rather than joining the characters on either side of them.
    text = "".join(
        f"\\u{{{ord(c):x}}}" if (
            unicodedata.category(c).startswith("C") or c in "<>\\\u034f\u115f\u1160\u17b4\u17b5\u3164\uffa0"
            or 0xFE00 <= ord(c) <= 0xFE0F or 0xE0100 <= ord(c) <= 0xE01EF
        ) else c for c in value
    )
    if len(text.encode()) > 4096:
        raise ACPError("acp_limit", "approval string")
    return text


def _typed_content(item: object) -> dict[str, object] | None:
    if isinstance(item, FileEditToolCallContent):
        return {
            "type": "diff", "path": _display(item.path),
            "old_text": None if item.old_text is None else _display(item.old_text),
            "new_text": _display(item.new_text),
        }
    if isinstance(item, ContentToolCallContent) and isinstance(item.content, TextContentBlock):
        return {"type": "text", "text": _display(item.content.text)}
    return None


def approval_facts(agent_name: str, call: ToolCallUpdate) -> dict[str, object]:
    if len(call.locations or ()) + len(call.content or ()) > 32:
        raise ACPError("acp_limit", "approval locations and content")
    locations = [{"path": _display(item.path), "line": item.line} for item in call.locations or ()]
    content = [fact for item in call.content or () if (fact := _typed_content(item)) is not None]
    facts: dict[str, object] = {
        "agent": _display(agent_name), "tool_call_id": _display(call.tool_call_id),
        "title": None if call.title is None else _display(call.title), "kind": call.kind,
        "locations": locations, "content": content,
    }
    # ACP v1 typed content has paths, but no structured command field.
    if not any(item["path"] for item in locations) and not any(item.get("path") for item in content):
        facts["warning"] = "operation details not supplied by agent"
    if len(json.dumps(facts, ensure_ascii=False).encode()) > 16 * 1024:
        raise ACPError("acp_limit", "approval facts")
    return facts
