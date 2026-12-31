"""Build bounded terminal receipts for child agents."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from markdown_it import MarkdownIt

from ..core.agent_progress import publish_child_ended
from ..core.checkpoints import ConversationEntry
from ..protocol.terminal_error import (
    MODEL_NOT_FOUND,
    catalog_error_detail,
    catalog_error_from_message,
    provider_terminal_error,
)
from ..protocol.types import (
    ErrorInfo,
    Message,
    MessageRole,
    StructuredToolResult,
    TextContent,
    ToolCall,
    ToolResult,
    flatten_tool_content,
)
from ..watch.ledger import WATCH_RETRY_HINTS

if TYPE_CHECKING:
    from ..core.store import ConversationStore

ReceiptState = Literal["running", "completed", "failed", "canceled"]
TerminalState = Literal["completed", "failed", "canceled"]


def lifecycle_tool_result(
    tool_call: ToolCall, child_store: ConversationStore, child_path: Path
) -> ToolResult | None:
    lifecycle = child_store.agent_lifecycle()
    if lifecycle is None or lifecycle.get("finished_at") is None:
        return None
    state = lifecycle.get("state")
    final_result = lifecycle.get("final_result")
    if type(state) is not str or type(final_result) is not str or not final_result:
        return None
    structured: dict[str, object] = {
        "turns_used": lifecycle.get("turns_used", 0),
        "child_session_path": str(child_path),
        "status": state,
    }
    for key in ("agent_type", "handle", "depth"):
        if key in lifecycle:
            structured["child_instance_id" if key == "handle" else key] = lifecycle[key]
    state_value: TerminalState = (
        "completed"
        if state == "completed"
        else "canceled"
        if state == "canceled"
        else "failed"
    )
    if lifecycle.get("final_result_is_receipt") is True:
        return ToolResult(
            tool_call.id,
            final_result,
            is_error=state_value == "failed",
            structured_content=structured,
            is_canceled=state_value == "canceled",
        )
    result = build_agent_receipt(
        state_value,
        final_result,
        agent_stats(
            lifecycle,
            status=state_value,
            turns_used=structured["turns_used"]
            if type(structured["turns_used"]) is int
            else 0,
        ),
        structured_content=structured,
    )
    return receipt_tool_result(tool_call.id, result)


def child_cleanup_details(
    scope: Literal["foreground", "background"], canceled: bool
) -> tuple[str, str]:
    """Return the durable kill cause and receipt label for child cleanup."""

    action = "cancellation" if canceled else "completion"
    return f"{scope} child {action} cleanup", f"child {action}"


def killed_task_notice(close_event: str, task_ids: Sequence[str], child_path: str) -> str:
    """Return the receipt line for background tasks stopped with a child."""

    return (
        f"\nbackground tasks killed on {close_event}: {', '.join(task_ids)}"
        f" (background commands; output archive: {child_path}/background-output.archive)"
    )


# Matches killed_task_notice, the notice stored by older sessions, and the
# bounded _notice_summary form at the end of a receipt answer.
_KILLED_NOTICE_RE = re.compile(
    r"\n(?:background tasks killed on [^:;\n]+: (?P<ids>[^\n]+?)"
    r" \(background commands; output archive: [^\n]*\)"
    r"|background tasks killed on [^;\n]+; cause: [^:\n]+: (?P<legacy>[^\n]+)"
    r"|killed (?P<count>\d+) tasks(?:: [^\n]*)?)$"
)


def split_killed_task_notice(answer: str) -> tuple[str, str]:
    """Split a receipt answer into its text and a short summary of killed tasks."""

    match = _KILLED_NOTICE_RE.search(answer)
    if match is None:
        return answer, ""
    if match["count"]:
        count = int(match["count"])
    elif match["ids"]:
        count = match["ids"].count(", ") + 1
    else:
        count = match["legacy"].count("(background command; archive: ")
    noun = "command" if count == 1 else "commands"
    return answer[: match.start()], f"stopped {count} background {noun}"


MAX_AGENT_RESULT_BYTES = 10_000
# A terminal agent receipt has a fixed persisted-message envelope even when its
# text and metadata are empty. Receipt call sites clamp configured tool-output
# limits to this floor; direct callers are clamped here as a final safeguard.
MIN_AGENT_RECEIPT_BYTES = 1_000
# A UTC timestamp as long as every stored tool timing value.
_TIMING_PLACEHOLDER = "2000-01-01T00:00:00.000000+00:00"
_TRUNCATION_NOTE = "\n[truncated]"
# A run that delivers a follow-up after the child's final response joins the
# report (produced before the follow-up) and the reply (after it) with this
# separator. build_agent_receipt is the single place that trims the combined
# text to the byte budget: it preserves the reply whole and trims the report's
# head so the newest content survives even when the head-first byte bound would
# otherwise drop it.
RUN_REPORT_SEPARATOR = "\n\n--- follow-up ---\n\n"
_REPORT_TRUNCATION_NOTE = "[earlier report truncated]\n"
_PERSISTED_ENTRY_ID = "0" * 32
_PERSISTED_ENTRY_SEQ = 10**100
_SUFFIX_RE = re.compile(
    # Receipts written before the singular nouns say "1 turns" and "1 tool calls".
    r" · (?P<turns>\d+) turns? · (?P<elapsed>\d+\.\d+)s"
    r" · (?P<tool_calls>\d+) tool calls?"
    r" · error=(?P<error>true|false) · canceled=(?P<canceled>true|false)$"
)


def child_failure_result(
    terminal_result: Callable[..., dict[str, object]],
    clean_no_output: Callable[[str], dict[str, object]],
    failure_message: str,
    error: ErrorInfo | None,
    *,
    pending_edge: bool,
    catalog_terminal_error_enabled: bool,
) -> dict[str, object]:
    """Assemble a receipt for recoverable, empty, or terminal child failures."""
    text = f"agent error: {failure_message}"
    if error is not None:
        if error.code in {"account_lock_timeout", "no_progress_loop", "watch_delivery_interrupted", "watch_access_refused"} or (
            error.code in WATCH_RETRY_HINTS
        ) or (
            error.code == "pre_dispatch_timeout" and pending_edge
        ):
            result = terminal_result(state="idle", text=text, error=False, status="running")
            structured = result.get("structuredContent")
            if isinstance(structured, dict):
                structured["recoverable_error"] = {"code": error.code, "message": error.message}
            return result
        if error.code == "empty_turn":
            return clean_no_output(text)
        catalog_error = catalog_error_from_message(error.message) if error.code == MODEL_NOT_FOUND else None
        if catalog_error is not None:
            # a provider refusal, or the local admission check whose second line names
            # the account and its models: the text keeps that line, the fact stays item 3's
            return terminal_result(
                state="failed", text=f"agent error: {error.message}",
                terminal_error=catalog_error if catalog_terminal_error_enabled else None,
            )
        if error.provider_error and not error.local_connection_failure:
            terminal_error = provider_terminal_error(error.code, retryable=error.retryable)
            return terminal_result(
                state="failed", text=f"agent error: {terminal_error['message']}",
                terminal_error=terminal_error,
            )
    return terminal_result(state="failed", text=text)


def encode_json(value: object) -> bytes:
    """Encode JSON exactly as receipt rows and receipt payloads are encoded."""

    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def json_size(value: object) -> int:
    return len(encode_json(value))


def valid_killed_task_fields(data: Mapping[str, Any]) -> bool:
    ids = data.get("killed_task_ids")
    count = data.get("killed_task_count")
    return (
        (ids is None or (type(ids) is list and len(ids) <= 64 and all(
            type(item) is str and bool(item) and len(item) <= 64 for item in ids
        )))
        and (count is None or (type(count) is int and count >= 0 and
            (ids is None or count >= len(ids))))
        and (data.get("killed_task_ids_truncated") is None or
            type(data.get("killed_task_ids_truncated")) is bool)
    )


def format_agent_stats(stats: object, *, state: TerminalState | None = None) -> str:
    if type(stats) is not dict:
        return ""
    turns = stats.get("turns_used")
    elapsed = stats.get("elapsed")
    tool_calls = stats.get("tool_calls")
    stats_state = stats.get("state")
    error = stats.get("error")
    canceled = stats.get("canceled")
    if (
        type(turns) is not int
        or turns < 0
        or type(elapsed) not in {int, float}
        or elapsed < 0
        or type(tool_calls) is not int
        or tool_calls < 0
    ):
        return ""
    if state is not None:
        error = state == "failed"
        canceled = state == "canceled"
    elif type(stats_state) is str:
        if stats_state not in {
            "running",
            "completed",
            "failed",
            "canceled",
            "error",
        }:
            return ""
        error = stats_state in {"failed", "error"}
        canceled = stats_state == "canceled"
    elif type(error) is not bool or type(canceled) is not bool:
        return ""
    turns_noun = "turn" if turns == 1 else "turns"
    calls_noun = "tool call" if tool_calls == 1 else "tool calls"
    return (
        f" · {turns} {turns_noun} · {elapsed:.1f}s · {tool_calls} {calls_noun}"
        f" · error={str(error).lower()} · canceled={str(canceled).lower()}"
    )


def agent_stats(
    lifecycle: dict[str, object] | None,
    *,
    status: str | None = None,
    turns_used: int = 0,
) -> dict[str, object]:
    lifecycle = lifecycle or {}
    elapsed = lifecycle.get("elapsed", 0.0)
    if type(elapsed) not in {int, float} or elapsed < 0:
        elapsed = 0.0
    turns = lifecycle.get("turns_used", turns_used)
    if type(turns) is not int or turns < 0:
        turns = turns_used
    tool_calls = lifecycle.get("tool_calls", 0)
    if type(tool_calls) is not int or tool_calls < 0:
        tool_calls = 0
    state = status or lifecycle.get("state")
    if state == "error":
        state = "failed"
    return {
        "turns_used": turns,
        "elapsed": elapsed,
        "tool_calls": tool_calls,
        "error": state in {"failed", "error"},
        "canceled": state == "canceled",
    }


def terminal_state(
    *, error: bool = False, canceled: bool = False, status: str | None = None
) -> TerminalState:
    if status == "canceled" or canceled:
        return "canceled"
    if status in {"failed", "error"} or error:
        return "failed"
    if status == "completed" or status is None:
        return "completed"
    raise ValueError(f"unsupported terminal agent state: {status}")


def _text_block(text: str) -> dict[str, object]:
    return {
        "type": "text",
        "text": text,
        "truncated": False,
        "full_size": len(text.encode("utf-8")),
    }


def _candidate(
    state: ReceiptState,
    answer: str,
    suffix: str,
    structured_content: dict[str, Any] | None,
) -> StructuredToolResult:
    text = answer + suffix
    result: StructuredToolResult = {
        "content": [_text_block(text)],
        "isError": state == "failed",
        "structuredContent": structured_content,
    }
    if state == "canceled":
        result["isCanceled"] = True
    return result


def _serialized_sizes(
    result: StructuredToolResult,
    tool_call_id: str,
    envelope: Callable[[StructuredToolResult], StructuredToolResult] | None = None,
) -> tuple[int, int]:
    measured = envelope(result) if envelope is not None else result
    payload_size = json_size(measured)
    text = measured["content"][0]["text"]
    tool_result = ToolResult(
        tool_call_id,
        text,
        measured["isError"],
        content_blocks=measured["content"],
        structured_content=measured["structuredContent"],
        is_canceled=measured.get("isCanceled", False),
        # Reserve room for the tool timing the stored row may carry.
        started_at=_TIMING_PLACEHOLDER,
        ended_at=_TIMING_PLACEHOLDER,
    )
    message = Message(
        MessageRole.TOOL_RESULT,
        [TextContent(text)],
        tool_result=tool_result,
    )
    message_data = message.to_dict()
    persisted_entry = ConversationEntry(
        seq=_PERSISTED_ENTRY_SEQ,
        id=_PERSISTED_ENTRY_ID,
        parent_id=_PERSISTED_ENTRY_ID,
        lane="main",
        type="message",
        data={"message": message_data},
    )
    persisted_row_size = json_size(persisted_entry.to_dict()) + 1
    return payload_size, persisted_row_size


def _fits(
    result: StructuredToolResult,
    tool_call_id: str,
    envelope: Callable[[StructuredToolResult], StructuredToolResult] | None,
    max_bytes: int,
) -> bool:
    return max(_serialized_sizes(result, tool_call_id, envelope)) <= max_bytes


def _with_answer_limit(
    state: ReceiptState,
    answer: str,
    suffix: str,
    structured_content: dict[str, Any] | None,
    tool_call_id: str,
    max_bytes: int,
    envelope: Callable[[StructuredToolResult], StructuredToolResult] | None = None,
) -> StructuredToolResult:
    def candidate(length: int) -> StructuredToolResult:
        shown = answer[:length]
        if shown != answer:
            shown += _TRUNCATION_NOTE
        return _candidate(state, shown, suffix, structured_content)

    full = candidate(len(answer))
    if _fits(full, tool_call_id, envelope, max_bytes):
        return full
    low = 0
    high = len(answer)
    while low < high:
        middle = (low + high + 1) // 2
        if _fits(candidate(middle), tool_call_id, envelope, max_bytes):
            low = middle
        else:
            high = middle - 1
    bounded = candidate(low)
    if _fits(bounded, tool_call_id, envelope, max_bytes):
        return bounded
    minimal = _candidate(state, "", suffix, structured_content)
    if _fits(minimal, tool_call_id, envelope, max_bytes):
        return minimal
    reduced = _candidate(state, "", suffix, None)
    if _fits(reduced, tool_call_id, envelope, max_bytes):
        return reduced
    return _candidate(state, "", "", None)


def _notice_summary(items: Sequence[str], kept: int) -> str:
    total = len(items)
    if kept == 0:
        return f"\nkilled {total} tasks"
    shown = ", ".join(items[:kept])
    remainder = total - kept
    more = f", … (+{remainder} more)" if remainder else ""
    return f"\nkilled {total} tasks: {shown}{more}"


def _compact_structured_content(
    state: TerminalState,
    suffix: str,
    structured_content: dict[str, Any] | None,
    tool_call_id: str,
    max_bytes: int,
    envelope: Callable[[StructuredToolResult], StructuredToolResult] | None,
) -> dict[str, Any] | None:
    """Fit metadata without ever making receipt construction fail."""

    if structured_content is None:
        return None

    def fits(value: dict[str, Any] | None) -> bool:
        return _fits(
            _candidate(state, "", suffix, value),
            tool_call_id,
            envelope,
            max_bytes,
        )

    candidate = dict(structured_content)
    if fits(candidate):
        return candidate
    task_ids = candidate.get("killed_task_ids")
    if isinstance(task_ids, list):
        original_count = candidate.get("killed_task_count")
        if type(original_count) is not int or original_count < len(task_ids):
            original_count = len(task_ids)
        original_truncated = candidate.get("killed_task_ids_truncated") is True
        candidate["killed_task_count"] = original_count
        candidate["killed_task_ids_truncated"] = original_truncated
        low, high = 0, len(task_ids)
        while low < high:
            middle = (low + high + 1) // 2
            trial = dict(candidate)
            trial["killed_task_ids"] = task_ids[:middle]
            trial["killed_task_ids_truncated"] = (
                original_truncated or middle < len(task_ids)
            )
            if fits(trial):
                low = middle
            else:
                high = middle - 1
        candidate["killed_task_ids"] = task_ids[:low]
        candidate["killed_task_ids_truncated"] = (
            original_truncated or low < len(task_ids)
        )
        if fits(candidate):
            return candidate
        candidate.pop("killed_task_ids", None)
        if fits(candidate):
            return candidate

    # Preserve the fields used to locate and interpret a child before optional
    # descriptive fields. Values that are themselves oversized are skipped.
    compact: dict[str, Any] = {}
    for key in (
        "terminal_error",
        "child_instance_id",
        "report_status",
        "summary",
        "head_sha",
        "verdict",
        "status",
        "turns_used",
        "agent_type",
        "depth",
        "killed_task_count",
        "killed_task_ids_truncated",
    ):
        if key not in candidate:
            continue
        trial = {**compact, key: candidate[key]}
        if fits(trial):
            compact = trial
    return compact if compact and fits(compact) else None


def _build_component_receipt(
    state: TerminalState,
    *,
    report: str | None,
    reply: str | None,
    notice: str | None,
    notice_items: Sequence[str] | None,
    suffix: str,
    structured_content: dict[str, Any] | None,
    tool_call_id: str,
    max_bytes: int,
    envelope: Callable[[StructuredToolResult], StructuredToolResult] | None,
) -> StructuredToolResult:
    """Bound stats (always) > notice (full/summary) > reply (whole/tail) > report tail."""

    def candidate(
        shown_report: str = "", shown_reply: str = "", shown_notice: str = ""
    ) -> StructuredToolResult:
        text = shown_report
        if shown_reply:
            text += (RUN_REPORT_SEPARATOR if shown_report else "") + shown_reply
        return _candidate(
            state,
            text + shown_notice,
            suffix,
            structured_content,
        )

    def fits(parts: tuple[str, str, str]) -> bool:
        return _fits(candidate(*parts), tool_call_id, envelope, max_bytes)

    def tail(value: str, count: int) -> str:
        return value[len(value) - count :]

    def largest(high: int, parts: Callable[[int], tuple[str, str, str]]) -> int:
        low = 0
        while low < high:
            middle = (low + high + 1) // 2
            if fits(parts(middle)):
                low = middle
            else:
                high = middle - 1
        return low

    empty = ("", "", "")
    if not fits(empty):
        # max_bytes is clamped by build_agent_receipt, but retain a total
        # fallback if a caller supplies an unusually large external envelope.
        structured_content = None
        suffix = ""

    shown_notice = notice or ""
    if shown_notice and not fits(("", "", shown_notice)):
        if notice_items is None:
            shown_notice = "\n[notice truncated]"
        else:
            items = tuple(notice_items)
            kept = largest(
                len(items), lambda count: ("", "", _notice_summary(items, count))
            )
            shown_notice = _notice_summary(items, kept)
        if not fits(("", "", shown_notice)):
            shown_notice = ""

    shown_reply = reply or ""
    if shown_reply and not fits(("", shown_reply, shown_notice)):
        marker = "[earlier reply truncated]\n"
        if fits(("", marker, shown_notice)):
            kept = largest(
                len(shown_reply),
                lambda count: ("", marker + tail(shown_reply, count), shown_notice),
            )
            shown_reply = marker + tail(shown_reply, kept)
        else:
            shown_reply = ""

    shown_report = report or ""
    full = (shown_report, shown_reply, shown_notice)
    if fits(full):
        return candidate(*full)
    marker = _REPORT_TRUNCATION_NOTE
    if not fits((marker, shown_reply, shown_notice)):
        return candidate("", shown_reply, shown_notice)
    kept = largest(
        len(shown_report),
        lambda count: (marker + tail(shown_report, count), shown_reply, shown_notice),
    )
    return candidate(marker + tail(shown_report, kept), shown_reply, shown_notice)


def _governance_envelope(
    tool_name: str,
) -> Callable[[StructuredToolResult], StructuredToolResult]:
    from ..tools.registry import _apply_error_governance

    return lambda result: _apply_error_governance(result, tool_name)


def build_agent_receipt(
    state: TerminalState,
    answer: str,
    stats: Mapping[str, object] | None,
    *,
    structured_content: dict[str, Any] | None = None,
    tool_call_id: str = "",
    max_bytes: int = MAX_AGENT_RESULT_BYTES,
    report: str | None = None,
    reply: str | None = None,
    notice: str | None = None,
    notice_items: Sequence[str] | None = None,
) -> StructuredToolResult:
    """Build the final terminal receipt from explicit prioritized components."""

    if state not in {"completed", "failed", "canceled"}:
        raise ValueError(f"unsupported terminal agent state: {state}")
    if type(answer) is not str:
        raise TypeError("agent receipt answer must be a string")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("agent receipt byte limit must be positive")
    # Registry limits are allowed to be small, but terminal receipts have a
    # fixed envelope. Use the same effective floor for direct and registry
    # callers instead of raising during child finalization.
    max_bytes = max(max_bytes, MIN_AGENT_RECEIPT_BYTES)
    if notice_items is not None and not all(
        type(item) is str and item for item in notice_items
    ):
        raise ValueError("agent receipt notice items must be nonempty strings")
    answer = _without_agent_receipt_suffix(answer)
    if report is None:
        report = answer
    else:
        report = _without_agent_receipt_suffix(report)
    if reply is not None:
        reply = _without_agent_receipt_suffix(reply)
    suffix = format_agent_stats(dict(stats) if stats is not None else {}, state=state)
    envelope = _governance_envelope("agent") if state == "failed" else None
    structured_content = _compact_structured_content(
        state,
        suffix,
        dict(structured_content) if structured_content is not None else None,
        tool_call_id,
        max_bytes,
        envelope,
    )
    return _build_component_receipt(
        state,
        report=report,
        reply=reply,
        notice=notice,
        notice_items=notice_items,
        suffix=suffix,
        structured_content=structured_content,
        tool_call_id=tool_call_id,
        max_bytes=max_bytes,
        envelope=envelope,
    )


def agent_output_pointer(handle: str) -> str:
    return f"agent_output handle={handle}"


def finish_report_truncation_note(handle: str) -> str:
    return (
        f"{_TRUNCATION_NOTE.strip()} Ask this agent for the full report: "
        f"{agent_output_pointer(handle)}"
    )


def _markdown_cut(summary: str, end: int) -> int:
    # Block maps have source offsets in lines; inline tokens have no source
    # columns. Keep only whole inline blocks that might contain a link or code.
    offsets = [0, *(match.end() for match in re.finditer(r"\r\n?|\n", summary)), len(summary)]
    for token in MarkdownIt("commonmark").enable("table").parse(summary):
        if token.map is None:
            continue
        first, last = token.map
        if not offsets[first] < end < offsets[last]:
            continue
        if token.type == "fence" or (
            token.type in {"inline", "table_open"}
            and any(c in summary[offsets[first]:offsets[last]] for c in "[`<")
        ):
            end = offsets[first]
    return len(summary[:end].rstrip())


def build_explicit_finish_receipt(
    report: Mapping[str, object],
    stats: Mapping[str, object] | None,
    *,
    child_instance_id: str,
    structured_content: Mapping[str, object] | None = None,
    max_bytes: int = MAX_AGENT_RESULT_BYTES,
) -> StructuredToolResult:
    """Build one background receipt whose text and structured content share one summary."""

    report_status = report.get("status")
    summary = report.get("summary")
    if report_status not in {"done", "blocked", "failed"} or type(summary) is not str:
        raise ValueError("invalid explicit finish report")
    state: TerminalState = "failed" if report_status == "failed" else "completed"
    suffix = format_agent_stats(dict(stats) if stats is not None else {}, state=state)
    max_bytes = max(max_bytes, MIN_AGENT_RECEIPT_BYTES)
    fields: dict[str, object] = {"report_status": report_status}
    for key in ("head_sha", "verdict"):
        if key in report:
            fields[key] = report[key]
    base = {**(structured_content or {}), **fields}

    def candidate(shown: str) -> StructuredToolResult:
        return _candidate(
            state, f"{report_status}: {shown}", suffix, {**base, "summary": shown}
        )

    # The background terminal payload is published, not written as a tool
    # message. Its durable notification stores text and summary, not the extra
    # text copies from Message.content and ToolResult.content_blocks.
    full = candidate(summary)
    if json_size(full) <= max_bytes:
        return full
    note = finish_report_truncation_note(child_instance_id)
    if json_size(candidate(note)) > max_bytes:
        base = fields
    ends = [0, *(match.end() for match in re.finditer(r"\S+", summary) if match.end() < len(summary))]

    def preview(end: int) -> str:
        return f"{summary[:end]}\n\n{note}" if end else note

    low, high = 0, len(ends) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if json_size(candidate(preview(ends[middle]))) <= max_bytes:
            low = middle
        else:
            high = middle - 1
    return candidate(preview(_markdown_cut(summary, ends[low])))


def build_agent_progress(
    answer: str,
    stats: Mapping[str, object] | None,
    *,
    structured_content: dict[str, Any] | None = None,
    tool_call_id: str = "",
    max_bytes: int = MAX_AGENT_RESULT_BYTES,
    include_stats: bool = True,
) -> StructuredToolResult:
    """Build a bounded non-terminal result for a running child."""

    if type(answer) is not str:
        raise TypeError("agent progress answer must be a string")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("agent progress byte limit must be positive")
    answer = _without_agent_receipt_suffix(answer)
    suffix = (
        format_agent_stats(dict(stats) if stats is not None else {})
        if include_stats
        else ""
    )
    return _with_answer_limit(
        "running",
        answer,
        suffix,
        dict(structured_content) if structured_content is not None else None,
        tool_call_id,
        max_bytes,
    )


def has_agent_receipt_suffix(value: str) -> bool:
    """Return whether a string ends with the canonical receipt suffix."""

    return _SUFFIX_RE.search(value) is not None


def catalog_failure_receipt_message(value: object) -> str | None:
    """The catalog failure a receipt reports: its account detail line when it has one."""
    if not isinstance(value, str) or not value.startswith("agent error: "):
        return None
    message = _without_agent_receipt_suffix(value).removeprefix("agent error: ")
    error = catalog_error_from_message(message)
    if error is None:
        return None
    return catalog_error_detail(message) or error["message"]


def _without_agent_receipt_suffix(value: str) -> str:
    return _SUFFIX_RE.sub("", value)


def receipt_message_size(result: StructuredToolResult, tool_call_id: str = "") -> int:
    """Measure the exact message JSON used when a receipt is persisted."""

    return _serialized_sizes(result, tool_call_id)[1]


def receipt_tool_result(tool_call_id: str, result: StructuredToolResult) -> ToolResult:
    return ToolResult(
        tool_call_id,
        flatten_tool_content(result["content"]),
        result["isError"],
        content_blocks=result["content"],
        structured_content=result["structuredContent"],
        is_canceled=result.get("isCanceled", False),
    )


class _ReceiptLoop(Protocol):
    store: Any
    hooks: Any
    _agent_child_stores: Any
    _agent_child_turns: Any
    _agent_child_types: Any
    _background_owner: Any
    agent_instance_id: str | None

    def _existing_tool_result(self, tool_call_id: str) -> ToolResult | None: ...

    def _child_result_payload(
        self, tool_call_id: str, content: str, **kwargs: Any
    ) -> dict[str, Any]: ...

    def _canceled_agent_result(
        self, tool_call_id: str, **kwargs: Any
    ) -> ToolResult: ...


def _append_tool_result(
    owner: _ReceiptLoop, call: ToolCall, result: ToolResult
) -> Any:
    registry = getattr(owner, "tool_registry", None)
    approval_origin = (
        registry.peek_approval_origin(call.id) if registry is not None else None
    )
    receipt = owner.store.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent(result.content)],
            tool_result=result,
            metadata=(
                {"zeta.approval_origin": approval_origin}
                if approval_origin is not None
                else {}
            ),
        )
    )
    if registry is not None:
        registry.take_approval_origin(call.id)
    return receipt


def finalize_agent_results(
    owner: _ReceiptLoop,
    calls: Sequence[ToolCall],
    slots: Sequence[ToolResult | None],
) -> list[ToolResult]:
    results: list[ToolResult] = []
    new_results: list[tuple[ToolCall, ToolResult]] = []
    registry = getattr(owner, "tool_registry", None)
    for call, slot in zip(calls, slots, strict=True):
        result = owner._existing_tool_result(call.id)
        stored_result = result
        child_store = owner._agent_child_stores.get(call.id)
        candidate = result if result is not None else slot
        reuse_canonical_result = False
        if child_store is not None and candidate is not None:
            lifecycle = child_store.agent_lifecycle() or {}
            projection = candidate.lifecycle_projection or {}
            persisted_result = lifecycle.get("final_result")
            # Reuse only the exact persisted receipt; newer candidates still win.
            reuse_canonical_result = (
                projection.get("state") != "turn_limit"
                and lifecycle.get("final_result_is_receipt") is True
                and type(persisted_result) is str
                and candidate.content == persisted_result
            )
        if (
            call.name.casefold() == "agent"
            and candidate is not None
            and not reuse_canonical_result
            and not (
                candidate.structured_content is not None
                and candidate.structured_content.get("status") == "running"
            )
        ):
            metadata = candidate.structured_content or {}
            payload = owner._child_result_payload(
                call.id,
                candidate.content,
                state=terminal_state(
                    error=candidate.is_error,
                    canceled=candidate.is_canceled,
                ),
                child_session_path=(
                    str(child_store.session_dir) if child_store is not None else None
                ),
                child_instance_id=(
                    metadata.get("child_instance_id")
                    if type(metadata.get("child_instance_id")) is str
                    else child_store.agent_handle()
                    if child_store is not None
                    else None
                ),
                agent_type=(
                    metadata.get("agent_type")
                    if type(metadata.get("agent_type")) is str
                    else owner._agent_child_types.get(call.id)
                ),
                description=(
                    metadata.get("description")
                    if type(metadata.get("description")) is str
                    else None
                ),
                depth=(
                    metadata.get("depth")
                    if type(metadata.get("depth")) is int
                    else None
                ),
                stats=agent_stats(
                    candidate.lifecycle_projection or {},
                    status=terminal_state(
                        error=candidate.is_error,
                        canceled=candidate.is_canceled,
                    ),
                    turns_used=(
                        metadata.get("turns_used")
                        if type(metadata.get("turns_used")) is int
                        else owner._agent_child_turns.get(call.id, 0)
                    ),
                ),
            )
            if metadata.get("status") == "turn_limit":
                from .turn_limit import project_payload

                projected_path = metadata.get("child_session_path")
                if type(projected_path) is str:
                    payload = project_payload(payload, projected_path)
            result = replace(
                receipt_tool_result(call.id, payload),
                lifecycle_projection=candidate.lifecycle_projection or {},
            )
            candidate = result
        if child_store is not None and (candidate is None or candidate.is_canceled):
            result = owner._canceled_agent_result(
                call.id,
                child_session_path=str(child_store.session_dir),
                agent_type=owner._agent_child_types.get(call.id),
                stats=agent_stats(
                    (candidate.lifecycle_projection or {})
                    if candidate is not None
                    else {},
                    status="canceled",
                    turns_used=owner._agent_child_turns.get(call.id, 0),
                ),
            )
        if result is None:
            result = slot
            if result is None and call.name.casefold() == "agent":
                result = owner._canceled_agent_result(call.id, stats={})
            if result is None:
                result = ToolResult(
                    call.id,
                    "tool execution canceled",
                    is_error=True,
                    is_canceled=True,
                )
        if registry is not None:
            # Stamp the new result, then drop the start: every call ends here or in nested settle.
            if stored_result is None:
                result = registry.stamp_timing(call.id, result)
            registry.drop_timing(call.id)
        if stored_result is None:
            new_results.append((call, result))
        results.append(result)
    for call, result in new_results:
        foreground_child = (
            owner._agent_child_stores.get(call.id)
            if call.name == "agent"
            and not (
                result.structured_content is not None
                and result.structured_content.get("status") == "running"
            )
            else None
        )
        receipt = _append_tool_result(owner, call, result)
        if foreground_child is not None:
            handle = foreground_child.agent_handle()
            if handle is not None:
                publish_child_ended(
                    handle, receipt.seq, foreground_child.agent_lifecycle()
                )
        if owner.hooks is not None:
            owner.hooks.post_tool(call.name, result.content)
        if call.name == "agent":
            is_background = (
                result.structured_content is not None
                and result.structured_content.get("status") == "running"
            )
            if is_background:
                continue
            child_store = owner._agent_child_stores.pop(call.id, None)
            if child_store is not None and not result.is_canceled:
                from .adoption import adopt_agent_children

                adopt_agent_children(
                    child_store,
                    owner.store,
                    background_owner=owner._background_owner,
                    parent_instance_id=owner.agent_instance_id,
                )
                child_store.finish_agent_parent()
            if child_store is not None:
                prefix = owner.agent_instance_id or owner.store.session_id
                owner.store.finish_agent_child(f"{prefix}:{child_store.session_id}")
                owner._background_owner.mark_store_finished(child_store)
            owner._agent_child_turns.pop(call.id, None)
            owner._agent_child_types.pop(call.id, None)
    owner._background_owner.release_unused_stores()
    return results
