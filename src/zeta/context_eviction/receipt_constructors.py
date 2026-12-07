"""Deterministic field-based constructors for generated eviction receipts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping

from ..protocol.types import (
    CODEX_OUTPUT_ITEMS_METADATA,
    ContentBlock,
    Message,
    MessageRole,
    RedactedThinkingContent,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from ..storage_format import reject_unknown_keys

DIGEST_LIMIT = 440
WORKFLOW_MESSAGE_LIMIT = 4
RECEIPT_KIND_METADATA = "eviction_receipt"
RECEIPT_FIELDS_METADATA = "eviction_receipt_fields"

# The one grammar of free-text receipts: constructors format these, and
# receipt_tokens parses them, so the two cannot drift apart.
ASSISTANT_RECEIPT = "[{kind} evicted · seq {seq}]"
REASONING_KIND = "assistant reasoning"
COLLAPSED_RECEIPT = "[{label} collapsed into seq {seq}]"
RANGE_RECEIPT_PREFIX = "[evicted range] seq {start}-{end}: "
RANGE_RECEIPT_SUFFIX = (
    "; recall_history seq_start={start}, seq_end={end} for exact content"
)
RANGE_RECEIPT_LIMIT = 440


def reasoning_marker(seq: int) -> str:
    """Text appended to a message whose reasoning was evicted."""
    return ASSISTANT_RECEIPT.format(kind=REASONING_KIND, seq=seq)


def _token_pattern(template: str, **groups: str) -> re.Pattern[str]:
    pattern = re.escape(template)
    for name, group in groups.items():
        pattern = pattern.replace(re.escape(f"{{{name}}}"), f"(?P<{name}>{group})")
    return re.compile(pattern)


_FIXED_TOKENS = (
    (
        ASSISTANT_RECEIPT,
        _token_pattern(
            ASSISTANT_RECEIPT, kind="assistant text|assistant reasoning", seq=r"\d+"
        ),
    ),
    (
        COLLAPSED_RECEIPT,
        _token_pattern(
            COLLAPSED_RECEIPT,
            label="older duplicate read|duplicate result",
            seq=r"\d+",
        ),
    ),
)
_RANGE_PREFIX = _token_pattern(RANGE_RECEIPT_PREFIX, start=r"\d+", end=r"\d+")


def _receipt_token(text: str, start: int) -> str | None:
    for template, pattern in _FIXED_TOKENS:
        match = pattern.match(text, start)
        if match is not None:
            fields = {
                key: int(value) if key == "seq" else value
                for key, value in match.groupdict().items()
            }
            token = match.group(0)
            return token if template.format(**fields) == token else None
    match = _RANGE_PREFIX.match(text, start)
    if match is None:
        return None
    first, last = int(match["start"]), int(match["end"])
    if RANGE_RECEIPT_PREFIX.format(start=first, end=last) != match.group(0):
        return None
    suffix = RANGE_RECEIPT_SUFFIX.format(start=first, end=last)
    end = text.find(suffix, match.end())
    if end < 0:
        return None
    token = text[start : end + len(suffix)]
    return token if len(token) <= RANGE_RECEIPT_LIMIT and "\n" not in token else None


def receipt_tokens(text: str) -> tuple[str, ...] | None:
    """Return the receipt tokens that make up all of ``text``, else ``None``."""
    tokens: list[str] = []
    rest = text.strip()
    index = 0
    while index < len(rest):
        token = _receipt_token(rest, index)
        if token is None:
            return None
        tokens.append(token)
        index += len(token)
        while index < len(rest) and rest[index].isspace():
            index += 1
    return tuple(tokens) or None


def is_receipt_echo(message: Message) -> bool:
    """True for a model reply that only repeats eviction receipt text."""
    if (
        message.role is not MessageRole.ASSISTANT
        or message.tool_result is not None
        or message.metadata.get("context_evicted")
    ):
        return False
    texts: list[str] = []
    for block in message.content:
        if isinstance(block, TextContent):
            texts.append(block.text)
        elif not isinstance(block, (ThinkingContent, RedactedThinkingContent)):
            return False
    return receipt_tokens("".join(texts)) is not None


def receipt_metadata(metadata: Mapping[str, object]) -> dict[str, object]:
    """Metadata a receipt may keep: Codex output items would resend the evicted output."""
    return {key: value for key, value in metadata.items() if key != CODEX_OUTPUT_ITEMS_METADATA}


def _valid_persisted_reasoning_receipt_metadata(value: Mapping[str, object]) -> bool:
    try:
        reject_unknown_keys(value, "eviction_reasoning_receipt_metadata")
    except ValueError:
        return False
    return set(value) == {"context_evicted", "source_seq"}


def _persisted_reasoning_receipt(
    message: Message,
    seq: int,
    token_counter: Callable[[Message], int],
) -> Message | None:
    """Build a smaller receipt for a trusted persisted reasoning hybrid."""
    if (
        message.role is not MessageRole.ASSISTANT
        or message.tool_result is not None
        or not _valid_persisted_reasoning_receipt_metadata(message.metadata)
        or message.metadata.get("context_evicted") is not True
        or type(message.metadata.get("source_seq")) is not int
        or message.metadata.get("source_seq") != seq
        or not message.content
    ):
        return None
    last = message.content[-1]
    if not isinstance(last, TextContent) or last.text != reasoning_marker(seq):
        return None
    body = message.content[:-1]
    tool_content = [block for block in body if isinstance(block, ToolUseContent)]
    if tool_content and all(
        isinstance(block, (TextContent, ToolUseContent)) for block in body
    ):
        replacement = _tool_call_receipt(
            Message(message.role, tool_content, metadata=message.metadata), seq
        )
    elif body and all(isinstance(block, TextContent) for block in body):
        replacement = _assistant_receipt(seq, "assistant text")
    else:
        return None
    return replacement if token_counter(replacement) < token_counter(message) else None


def _tool_call_receipt(
    message: Message,
    seq: int,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Message:
    """Replace complete tool arguments while preserving provider call pairing."""

    found = False
    content: list[ContentBlock] = []
    for block in message.content:
        if not isinstance(block, ToolUseContent):
            content.append(block)
            continue
        found = True
        call = block.tool_call
        content.append(
            ToolUseContent(
                ToolCall(
                    call.id,
                    call.name,
                    {"eviction_receipt": {"source_seq": seq}},
                )
            )
        )
    if not found:
        return message
    return Message(
        message.role,
        content,
        tool_result=message.tool_result,
        metadata={
            **receipt_metadata(metadata if metadata is not None else message.metadata),
            "context_evicted": True,
            RECEIPT_KIND_METADATA: "tool_call",
            "source_seq": seq,
        },
    )


def _is_plain_assistant_text(message: Message) -> bool:
    """An assistant row with no tool use that no eviction pass has replaced yet."""
    return (
        message.role is MessageRole.ASSISTANT
        and not message.metadata.get("context_evicted")
        and not any(isinstance(block, ToolUseContent) for block in message.content)
    )


def _assistant_receipt(
    seq: int,
    kind: str,
    *,
    role: MessageRole = MessageRole.ASSISTANT,
    metadata: Mapping[str, object] | None = None,
) -> Message:
    return Message(
        role,
        [TextContent(ASSISTANT_RECEIPT.format(kind=kind, seq=seq))],
        metadata={
            **(metadata or {}),
            "context_evicted": True,
            RECEIPT_KIND_METADATA: "assistant",
            RECEIPT_FIELDS_METADATA: {"kind": kind},
            "source_seq": seq,
        },
    )


def _collapsed_assistant_receipt(
    seq: int, collapsed_into_seq: int, *, older_read: bool
) -> Message:
    label = "older duplicate read" if older_read else "duplicate result"
    return Message(
        MessageRole.ASSISTANT,
        [TextContent(COLLAPSED_RECEIPT.format(label=label, seq=collapsed_into_seq))],
        metadata={
            "context_evicted": True,
            RECEIPT_KIND_METADATA: "assistant",
            RECEIPT_FIELDS_METADATA: {
                "collapsed_into_seq": collapsed_into_seq,
                "older_read": older_read,
            },
            "source_seq": seq,
            "collapsed_into_seq": collapsed_into_seq,
        },
    )


def _semantic_result_receipt(
    *,
    role: MessageRole,
    tool_name: str,
    tool_call_id: str,
    seq: int,
    digest: str,
    content_digest: str,
    is_error: bool = False,
    is_canceled: bool = False,
    metadata: Mapping[str, object] | None = None,
) -> Message:
    prefix = f"[semantic {tool_name} digest · seq {seq}] "
    hint = (
        f". recall_history seq_start={seq}, seq_end={seq} for exact output; "
        "re-read only if the source may have changed."
    )
    body_limit = DIGEST_LIMIT - len(prefix) - len(hint)
    body = (
        digest
        if len(digest) <= body_limit
        else digest[: body_limit - 3].rstrip() + "..."
    )
    return Message(
        role,
        tool_result=ToolResult(
            tool_call_id,
            f"{prefix}{body}{hint}",
            is_error=is_error,
            is_canceled=is_canceled,
        ),
        metadata={
            **(metadata or {}),
            "context_evicted": True,
            RECEIPT_KIND_METADATA: "tool_result",
            RECEIPT_FIELDS_METADATA: {"tool_name": tool_name, "digest": body},
            "source_seq": seq,
            "eviction_content_digest": content_digest,
        },
    )


def _generic_result_receipt(message: Message, call: ToolCall, seq: int) -> Message:
    result = message.tool_result
    if result is None:
        return message
    status = (
        "canceled" if result.is_canceled else "error" if result.is_error else "success"
    )
    tail = _one_line(result.content[-240:], limit=240)
    content_digest = hashlib.sha256(result.content.encode()).hexdigest()
    digest = f"status={status}; sha256={content_digest[:16]}"
    if tail:
        digest += f"; tail={tail}"
    return _semantic_result_receipt(
        role=message.role,
        tool_name=call.name,
        tool_call_id=result.tool_call_id,
        seq=seq,
        digest=digest,
        content_digest=content_digest,
        is_error=result.is_error,
        is_canceled=result.is_canceled,
        metadata=message.metadata,
    )


def _structured_result_receipt(
    *,
    role: MessageRole,
    receipt_kind: str,
    tool_name: str,
    tool_call_id: str,
    seq: int,
    payload: Mapping[str, object],
    content_digest: str,
    is_error: bool = False,
    is_canceled: bool = False,
    metadata: Mapping[str, object] | None = None,
) -> Message:
    canonical = _canonical_receipt_payload(
        receipt_kind, tool_name, tool_call_id, payload
    )
    receipt = _structured_receipt(
        f"{receipt_kind} result receipt", canonical, seq, "result"
    )
    return Message(
        role,
        tool_result=ToolResult(
            tool_call_id, receipt, is_error=is_error, is_canceled=is_canceled
        ),
        metadata={
            **(metadata or {}),
            "context_evicted": True,
            RECEIPT_KIND_METADATA: "tool_result",
            RECEIPT_FIELDS_METADATA: {
                "receipt_kind": receipt_kind,
                "tool_name": tool_name,
                "payload": canonical,
            },
            "source_seq": seq,
            "eviction_content_digest": content_digest,
        },
    )


def _canonical_receipt_payload(
    receipt_kind: str,
    tool_name: str,
    tool_call_id: str,
    payload: Mapping[str, object],
) -> dict[str, object]:
    if receipt_kind == "orchestration":
        canonical: dict[str, object] = {
            "tool": tool_name,
            "call": tool_call_id,
            "status": _one_line(payload.get("status")),
        }
        for key in ("child_instance_id", "task_id", "handle", "description"):
            if value := _one_line(payload.get(key)):
                canonical[key] = value
        if type(original_chars := payload.get("original_chars")) is int:
            canonical["original_chars"] = original_chars
        if sha256 := _one_line(payload.get("sha256"), limit=16):
            canonical["sha256"] = sha256
        return canonical
    if tool_name == "inbox":
        return _canonical_inbox_payload(payload)
    if tool_name == "project":
        canonical = {"action": _one_line(payload.get("action")) or "inspect"}
        for key in ("project_id", "project_name"):
            if value := _one_line(payload.get(key)):
                canonical[key] = value
        sections = payload.get("sections")
        canonical["sections"] = (
            sorted(_one_line(item) for item in sections)
            if isinstance(sections, list)
            else []
        )
        files = payload.get("files")
        if isinstance(files, list):
            canonical["files"] = sorted(_one_line(item) for item in files)[:16]
        return canonical
    if tool_name == "recall_history":
        canonical = {
            "action": _one_line(payload.get("action")),
            "result_chars": payload.get("result_chars"),
        }
        for key in ("seq_start", "seq_end", "offset", "max_chars"):
            if type(value := payload.get(key)) is int:
                canonical[key] = value
        if query := _one_line(payload.get("query")):
            canonical["query"] = query
        return canonical
    canonical = {
        "command": _one_line(payload.get("command"), limit=120),
        "status": _one_line(payload.get("status")),
    }
    if task_id := _one_line(payload.get("task_id")):
        canonical["task_id"] = task_id
    return canonical


def _canonical_inbox_payload(payload: Mapping[str, object]) -> dict[str, object]:
    action = _one_line(payload.get("action")) or "unknown"
    canonical: dict[str, object] = {"action": action}
    if action == "send":
        for key in ("target_project", "id"):
            if value := _one_line(payload.get(key)):
                canonical[key] = value
        return canonical
    if action == "projects":
        projects = payload.get("projects")
        canonical["projects"] = (
            [
                {
                    key: value
                    for key in ("id", "name", "scope")
                    if (value := _one_line(item.get(key)))
                }
                for item in projects[:WORKFLOW_MESSAGE_LIMIT]
                if isinstance(item, Mapping)
            ]
            if isinstance(projects, list)
            else []
        )
        if type(omitted := payload.get("omitted_projects")) is int:
            canonical["omitted_projects"] = omitted
        return canonical
    messages = payload.get("messages")
    canonical["messages"] = (
        [
            {
                "id": _one_line(item.get("id")),
                "kind": _one_line(item.get("kind")),
                "title": _one_line(item.get("title"), limit=80),
                "status": _one_line(item.get("status")),
                "claimed": item.get("claimed") is True,
                "done": item.get("done") is True,
                **{
                    key: value
                    for key in ("from_project", "from_session")
                    if (value := _one_line(item.get(key)))
                },
                **(
                    {"outcome": _one_line(item.get("outcome"), limit=120)}
                    if "outcome" in item
                    else {}
                ),
            }
            for item in messages[:WORKFLOW_MESSAGE_LIMIT]
            if isinstance(item, Mapping)
        ]
        if isinstance(messages, list)
        else []
    )
    if type(omitted := payload.get("omitted_messages")) is int:
        canonical["omitted_messages"] = omitted
    return canonical


def _notification_receipt_from_fields(
    *,
    role: MessageRole,
    seq: int,
    payload: Mapping[str, object],
    content_digest: str,
) -> Message:
    canonical = _canonical_notification_payload(payload)
    receipt = _structured_receipt(
        "notification receipt", canonical, seq, "notification"
    )
    return Message(
        role,
        [TextContent(receipt)],
        metadata={
            "context_evicted": True,
            RECEIPT_KIND_METADATA: "notification",
            RECEIPT_FIELDS_METADATA: {"payload": canonical},
            "source_seq": seq,
            "eviction_content_digest": content_digest,
        },
    )


def _canonical_notification_payload(
    payload: Mapping[str, object],
) -> dict[str, object]:
    notifications = payload.get("notifications")
    canonical_notifications = []
    if isinstance(notifications, list):
        for item in notifications:
            if not isinstance(item, Mapping):
                continue
            summary: dict[str, object] = {"kind": _one_line(item.get("kind"))}
            for key in (
                "child_instance_id",
                "task_id",
                "status",
                "description",
                "report_status",
                "head_sha",
                "verdict",
            ):
                if value := _one_line(item.get(key)):
                    summary[key] = value
            for key in ("summary", "summary_sha256"):
                if value := _one_line(item.get(key)):
                    summary[key] = value
            if type(exit_code := item.get("exit_code")) is int:
                summary["exit_code"] = exit_code
            canonical_notifications.append(summary)
    return {
        "notifications": canonical_notifications,
        "original_chars": payload.get("original_chars"),
        "sha256": _one_line(payload.get("sha256"), limit=16),
    }


def _structured_receipt(
    prefix: str, payload: Mapping[str, object], seq: int, exact_kind: str
) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return (
        f"[{prefix}] {encoded}; recall_history "
        f"seq_start={seq}, seq_end={seq} for exact {exact_kind}"
    )


def _one_line(value: object, *, limit: int = 160) -> str:
    if value is None:
        return ""
    compact = " ".join(str(value).split())
    return compact if len(compact) <= limit else compact[: limit - 3].rstrip() + "..."
