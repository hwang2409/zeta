"""Pure Rich renderers for provider-neutral zeta events."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.cells import cell_len
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from ..core.delivery_tool_policy import parse_policy_summary
from ..core.session_tree_budget import (
    BudgetError,
    BudgetWindowSnapshot,
    format_count,
    parse_config_changed,
    parse_crossing,
    parse_window_event,
)
from ..memory.safety import redact_secrets
from ..models.catalog import model_display_name
from ..protocol.types import (
    ErrorInfo,
    StreamEvent,
    StreamEventType,
    ToolCall,
)
from . import theme
from .cards.agent import AgentCard
from .cards.agent_message import (
    AgentIdentityIndex,
    _notification_stats,
    _unavailable_notification,
    agent_header,
    render_agent_message,
    render_agent_notification_message,
    render_agent_tool_message,
    short_answer_id,
)
from .cards.agent_message import (
    _completion_state as _notification_state,
)
from .cards.approval_card import render_approval_card as _render_approval_card
from .cards.base import (
    MAX_TOOL_LINES,
    Fold,
    command,
    memory_exclusion_label,
    visible_response_label,
)
from .cards.base import (
    arguments as _arguments,
)
from .cards.base import (
    call_detail as _call_detail,
)
from .cards.base import (
    render_tool_output as _render_tool_output,
)
from .cards.base import (
    safe_text as _safe_text,
)
from .cards.base import (
    strip_terminal_controls as _strip_terminal_controls,
)
from .cards.base import (
    tool_card as _tool_card,
)
from .cards.base import (
    tool_content as _tool_content,
)
from .cards.base import (
    tool_panel as _tool_panel,
)
from .cards.base import (
    truncate as _truncate,
)
from .cards.markdown import (  # noqa: F401
    _MARKDOWN,
    MarkdownDocument,
    render_code,
    render_line,
    render_markdown,
)
from .cards.shared import (
    BoundedToolOutput as _BoundedToolOutput,
)
from .cards.shared import (
    infer_language as _infer_language,
)
from .cards.shared import (
    scan_tool_output as _scan_tool_output,
)
from .cards.shared import tool_duration
from .cards.tool import (
    TOOL_CARD_REGISTRY,
    code_label,
    is_image_read,
    mcp_discover_label,
    read_content,
    read_header,
    sandbox_status_line,
    todo_label,
)
from .hyperlinks import linkify

if TYPE_CHECKING:
    from .transcript.transcript import _ToolUnit

MAX_ERROR_REASON = 400
MAX_AGENT_NOTIFICATION_NAME = 64
MAX_AGENT_NOTIFICATION_REASON = 80
MAX_AGENT_NOTIFICATION_LINE = 78
MAX_APPROVAL_ROW_DETAIL = 60
_NOTIFICATION_SGR_RE = re.compile(r"\x1b\[[0-?]*[ -/]*m")
SPINNER_FRAMES = ("·", "•", "●", "•")
# the root status while an idle compaction runs between turns
IDLE_COMPACTING = "compacting (idle)"
RECEIPT_TOOLS = frozenset(
    {"read", "glob", "grep", "search", "find", "list", "websearch"}
)
SUMMARY_TOOLS = frozenset({"glob", "grep", "search", "find", "websearch"})


def infer_language(path: str) -> str:
    return _infer_language(path)


render_agent_expanded = AgentCard.render_expanded
render_agent_progress = AgentCard.render_progress
render_agent_receipt = AgentCard.render_receipt
render_approval_card = _render_approval_card


def _websearch_summary(call: ToolCall, structured: object) -> str | None:
    """Summarize a websearch result from its structured payload, not its text."""

    if call.name.lower() != "websearch" or not isinstance(structured, dict):
        return None
    backend = structured.get("backend")
    if not isinstance(backend, str) or not backend:
        return None
    items = structured.get("sources", structured.get("results"))
    count = len(items) if isinstance(items, list) else 0
    query = call.arguments.get("query", "")
    return f'"{query}" · {backend} · {count} results'


def _generated_image_label(structured: object) -> str | None:
    """One line for a generate_image result: its size, format, input if edited, and saved path."""

    if not isinstance(structured, dict):
        return None
    fields = [structured.get(key) for key in ("size", "format", "path")]
    if not all(isinstance(value, str) and value for value in fields):
        return None
    size, image_format, path = (_strip_terminal_controls(str(value)) for value in fields)
    source = structured.get("source")
    if isinstance(source, str) and source:
        return f"edited {size} {image_format} {_strip_terminal_controls(source)} -> {path}"
    return f"generated {size} {image_format} -> {path}"


def _inbox_summary(call: ToolCall, structured: object) -> str | None:
    """One line for a paged inbox list/sent result from its structured payload."""

    if not isinstance(structured, dict):
        return None
    action = call.arguments.get("action")
    if action not in {"list", "sent"}:
        return None
    messages = structured.get("messages")
    total = structured.get("total")
    offset = structured.get("offset")
    next_offset = structured.get("next_offset")
    if not isinstance(messages, list) or type(total) is not int or type(offset) is not int:
        return None
    parts = [f"inbox {action}"]
    status = structured.get("status")
    if action == "list" and isinstance(status, str) and status:
        parts.append(_strip_terminal_controls(status))
    cursor = f"offset {offset}"
    if type(next_offset) is int:
        cursor += f", next {next_offset}"
    parts.append(f"{len(messages)}/{total} ({cursor})")
    invalid = structured.get("invalid")
    if isinstance(invalid, list) and invalid:
        parts.append(f"{len(invalid)} invalid")
    return " · ".join(parts)


def _receipt_arguments(
    call: ToolCall,
    content: str,
    *,
    structured: object = None,
    scan: _BoundedToolOutput | None = None,
) -> str:
    arguments = call.arguments
    name = call.name.lower()
    if name == "read":
        if isinstance(files := arguments.get("files"), list):
            return f"{len(files)} files"
        label = str(arguments.get("path", arguments.get("file", "")))
        limit = arguments.get("limit")
        return f"{label} [limit={limit}]" if limit is not None else label
    if name == "search" and isinstance(structured, dict) and type(structured.get("match_count")) is int:
        pattern = str(arguments.get("pattern", ""))
        paths = arguments.get("paths")
        location = f"{len(paths)} roots" if isinstance(paths, list) else "."
        stopped = structured.get("stopped")
        suffix = f" · {stopped}" if isinstance(stopped, str) else ""
        return f'"{pattern}" in {location} · {structured["match_count"]} matches{suffix}'
    if name in SUMMARY_TOOLS:
        pattern = arguments.get(
            "pattern", arguments.get("query", arguments.get("path", ""))
        )
        if not content:
            return f'"{pattern}"'
        summary = _websearch_summary(call, structured)
        if summary is not None:
            return summary
        matches = re.search(r"(\d+)\s+matches?", content, re.IGNORECASE)
        count = (
            matches.group(1)
            if matches
            else str(
                sum(
                    bool(line.strip())
                    for line in (scan or _scan_tool_output(content)).lines
                )
            )
        )
        location = arguments.get("path", arguments.get("cwd", "."))
        return f'"{pattern}" in {location} · {count} matches'
    return _arguments(arguments)


def render_error_card(event: StreamEvent, *, retry_hint: bool = True) -> Panel:
    """Render a bounded error with a retry affordance when supported."""

    error = event.error
    code = error.code if error is not None and error.code else "backend_error"
    reason = _strip_terminal_controls(error.message if error is not None else "unknown error").strip()
    label = "reason"
    if event.auth_account is not None:
        # 401 bodies can echo part of a key; the provider text tells an expired token from a revoked key.
        # redact the visible text: the strip keeps SGR codes, which can split a key past redaction.
        reason = redact_secrets(Text.from_ansi(reason).plain)
        label = "provider"
    if event.auth_account is None:
        reason = reason or "unknown error"
    try:
        is_json_payload = json.loads(reason) is not None
    except (json.JSONDecodeError, TypeError):
        is_json_payload = False
    reason = _truncate(reason, MAX_ERROR_REASON)
    retryable = is_retryable_error(error)
    if code == "account_lock_timeout":
        title = "account busy"
    elif code == "no_progress_loop":
        title = "model loop stopped"
    elif code == "project_registry_busy":
        title = "project registry busy"
    elif code == "secret_detected":
        title = "write refused"
    elif code == "session_tree_budget_exhausted":
        title = "budget exhausted"
    elif code == "auth_error" or (error is not None and error.provider_auth_failure):
        title = "login required"
    else:
        title = "provider failure" if retryable else "error"
    content: list[RenderableType] = [Text(f"{title} · {code}", style=theme.ERROR)]
    if event.auth_account is not None:
        content.append(Text(f"account: {event.auth_account['label']}", style=theme.BODY))
        content.append(Text("reason: Account sign-in required.", style=theme.BODY))
    if is_json_payload:
        content.extend(
            (
                Text("payload · json", style=theme.DIM),
                Syntax(
                    reason,
                    "json",
                    theme=theme.CODE_THEME,
                    word_wrap=True,
                    background_color="default",
                ),
            )
        )
    elif reason:
        content.append(_safe_text(f"{label}: {reason}", style=theme.BODY, wrap=True))
    if retryable and retry_hint:
        content.append(Text("retry: ctrl+y", style=theme.AFFORDANCE))
    return Panel(
        Group(*content),
        border_style=theme.CARD_BORDER,
        style=theme.CARD_BG,
        padding=(0, 1),
        expand=True,
    )


def is_retryable_error(error: ErrorInfo | None) -> bool:
    """Return whether an error can succeed when the provider is retried."""

    return error is not None and error.code in {
        "account_lock_timeout",
        "project_registry_busy",
        "auth_error",
        "backend_error",
        "http_error",
        "stream_error",
        "timeout",
        "transport_error",
    }



def _tool_receipt(
    event: StreamEvent,
    scan: _BoundedToolOutput | None = None,
) -> Text:
    call = event.tool_call
    assert call is not None
    result = event.tool_result
    assert result is not None
    macro = event.data.get("macro")
    if isinstance(macro, str) and macro:
        structured = result.structured_content or {}
        if result.is_canceled:
            status = "canceled"
        elif result.content.startswith("tool execution denied"):
            status = "denied"
        elif structured.get("timed_out") is True:
            status = "timeout"
        elif structured.get("status") == "running":
            status = "running"
        else:
            exit_code = structured.get("exit_code")
            status = f"exit {exit_code}" if exit_code is not None else "failed"
        log_path = structured.get("log_path")
        suffix = f"/{macro} · {status}"
        if isinstance(log_path, str) and log_path:
            suffix += f" · log {log_path}"
        return Text(
            f"⏺ {suffix}",
            style=theme.ERROR if result.is_error else theme.RECEIPT,
            overflow="ellipsis",
            no_wrap=True,
        )
    prefix = "⏺ "
    if result.is_error:
        prefix += "failed · "
    suffix = _strip_terminal_controls(
        _receipt_arguments(
            call, _tool_content(event), structured=result.structured_content, scan=scan
        )
    )
    return Text(
        f"{prefix}{call.name}{f' {suffix}' if suffix else ''}",
        style=theme.RECEIPT,
        overflow="ellipsis",
        no_wrap=True,
    )


def render_tool_progress(
    call: ToolCall,
    content: str,
    *,
    elapsed_seconds: float = 0.0,
    turns_used: int | None = None,
) -> RenderableType:
    """Render streamed tool output for the transcript."""

    agent_render = AgentCard.render_progress(
        call,
        content,
        elapsed_seconds=elapsed_seconds,
        turns_used=turns_used,
    )
    if agent_render is not None:
        return agent_render
    if not content:
        return _tool_panel(call, Text("running…", style=theme.DIM))
    # The transcript keeps a bounded tail, so the newest lines are the ones to show.
    lines = content.splitlines()
    body = _render_tool_output(_scan_tool_output("\n".join(lines[-MAX_TOOL_LINES:])))
    if len(lines) > MAX_TOOL_LINES:
        body = Text.assemble(("… earlier lines\n", theme.AFFORDANCE), body)
    return _tool_panel(call, body)


def format_thought(duration: float | None = None) -> Text:
    parts = ["✱ thought"]
    if duration is not None:
        parts.append(f"{duration:.1f}s")
    return Text(" · ".join(parts), style=theme.THOUGHT)


def _strip_thought_emphasis(value: str) -> str:
    """Remove paired emphasis markers while preserving backticked spans."""

    if "**" not in value and "__" not in value:
        return value
    marker_positions: dict[str, list[tuple[int, int]]] = {"**": [], "__": []}
    index = 0
    while index < len(value):
        if value[index] == "`":
            end = index
            while end < len(value) and value[end] == "`":
                end += 1
            delimiter = value[index:end]
            closing = value.find(delimiter, end)
            if closing != -1:
                index = closing + len(delimiter)
                continue
        for marker, positions in marker_positions.items():
            if value.startswith(marker, index):
                positions.append((index, index + len(marker)))
                index += len(marker)
                break
        else:
            index += 1

    removal_indices = {
        index
        for positions in marker_positions.values()
        for start, end in positions[: len(positions) - len(positions) % 2]
        for index in range(start, end)
    }
    return "".join(
        character
        for index, character in enumerate(value)
        if index not in removal_indices
    )


def render_thought(
    value: str,
    duration: float | None = None,
    *,
    provider: str | None = None,
    key: Hashable,
) -> Fold | Text:
    """Render a complete thinking block: one header line that opens to its trace."""

    if value == "redacted":
        return _redacted_thought(duration)
    header = format_thought(duration)
    trace = render_thought_live(value, provider=provider)
    return Fold(key, header, Text.assemble(header, "\n", trace), default_open=False)


def _redacted_thought(duration: float | None = None) -> Text:
    return Text(
        f"✱ thought · redacted{f' · {duration:.1f}s' if duration is not None else ''}",
        style=theme.THOUGHT,
    )


def render_thought_live(value: str, *, provider: str | None = None) -> Text:
    """Render the in-progress thinking trace without its completion header."""

    if value == "redacted":
        return _redacted_thought()
    trace_value = _strip_terminal_controls(value)
    if provider == "codex":
        trace_value = _strip_thought_emphasis(trace_value)
    return linkify(Text(trace_value, style=theme.THOUGHT))


def _incomplete_control_start(value: str) -> int | None:
    """Find a trailing terminal control that needs more streamed input."""

    if "\x1b" not in value:
        return None
    index = 0
    while index < len(value):
        if value[index] != "\x1b":
            index += 1
            continue
        start = index
        index += 1
        if index == len(value):
            return start
        kind = value[index]
        index += 1
        if kind == "[":
            while index < len(value) and not "\x40" <= value[index] <= "\x7e":
                index += 1
            if index == len(value):
                return start
            index += 1
        elif kind in "]P^_":
            while index < len(value):
                if value[index] == "\x07":
                    index += 1
                    break
                if value.startswith("\x1b\\", index):
                    index += 2
                    break
                index += 1
            else:
                return start
    return None


def _incomplete_emphasis_start(value: str) -> int | None:
    """Find markup whose eventual pair would change Codex thought rendering."""

    if "*" not in value and "_" not in value and "`" not in value:
        return None
    positions: dict[str, list[int]] = {"**": [], "__": []}
    candidates: list[int] = []
    index = 0
    while index < len(value):
        if value[index] == "`":
            end = index
            while end < len(value) and value[end] == "`":
                end += 1
            closing = value.find(value[index:end], end)
            if closing == -1:
                candidates.append(index)
                break
            index = closing + end - index
            continue
        for marker, starts in positions.items():
            if value.startswith(marker, index):
                starts.append(index)
                index += len(marker)
                break
        else:
            index += 1
    candidates.extend(starts[-1] for starts in positions.values() if len(starts) % 2)
    for character in ("*", "_"):
        trailing = len(value) - len(value.rstrip(character))
        if trailing % 2:
            candidates.append(len(value) - 1)
    return min(candidates) if candidates else None


def render_thought_live_delta(
    value: str, pending: str, *, provider: str | None = None
) -> tuple[Text, str]:
    """Render only the stable prefix of a thinking delta and retain a bounded tail."""

    raw = pending + value
    starts = [start for start in (_incomplete_control_start(raw),) if start is not None]
    if provider == "codex":
        emphasis = _incomplete_emphasis_start(raw)
        if emphasis is not None:
            starts.append(emphasis)
    cut = min(starts, default=len(raw))
    stable, pending = raw[:cut], raw[cut:]
    if len(pending) > 256:
        stable, pending = raw, ""
    return render_thought_live(stable, provider=provider), pending


def _compact_notification_text(value: str, limit: int) -> str:
    """Return one bounded, terminal-safe notification fragment."""

    single_line = " ".join(
        _NOTIFICATION_SGR_RE.sub("", _strip_terminal_controls(value)).split()
    )
    if limit <= 0:
        return ""
    if cell_len(single_line) <= limit:
        return single_line
    if limit <= 3:
        return "." * limit
    bounded = Text(single_line)
    bounded.truncate(limit - 3, overflow="crop")
    return bounded.plain + "..."


def _account_failover_row(data: Mapping[str, Any], identity_index: AgentIdentityIndex | None) -> Text:
    """One compact line: ``worker switched anthropic:work -> codex:work2 (usage limit) · gpt-6.2-sol``.

    A root session's own switch names no child: ``session switched ...``.
    """
    handle, target = data.get("agent_instance_id"), data.get("to_account")
    if (handle is not None and not isinstance(handle, str)) or not isinstance(target, str):
        return Text("account switch unavailable", style=theme.ERROR)
    label = "session" if handle is None else (identity_index or AgentIdentityIndex()).resolve(handle).label
    source = data.get("from_account") if isinstance(data.get("from_account"), str) else "its account"
    cause = str(data.get("cause", "")).replace("_", " ")
    model = data.get("to_model") if data.get("to_model") != data.get("from_model") else None
    line = f"{label} switched {source} -> {target} ({cause})" + (f" · {model}" if model else "")
    return Text(_strip_terminal_controls(line), style=theme.NOTICE, overflow="ellipsis", no_wrap=True)


# Every stream event is owned by scrollback, another TUI component, or is hidden
# by design. Keep this exhaustive when adding a StreamEventType member.
BACKGROUND_EVENTS_RENDERED_IMMEDIATELY = frozenset({
    StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED,
    StreamEventType.SESSION_TREE_BUDGET_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED,
    StreamEventType.ERROR,
    StreamEventType.CONFIG_CHANGED,
    StreamEventType.CHILD_MESSAGE_DELIVERED,
    StreamEventType.MODEL_SUCCESSOR,
    StreamEventType.ACCOUNT_FAILOVER,
})
STREAM_EVENTS_RENDERED = frozenset({
    StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED,
    StreamEventType.DELIVERY_TOOL_POLICY_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED,
    StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED,
    StreamEventType.SESSION_SETTINGS_CHANGED,
    StreamEventType.MESSAGE_END,
    StreamEventType.RETRY,
    StreamEventType.AGENT_NOTIFICATION,
    StreamEventType.CONFIG_CHANGED,
    StreamEventType.CHILD_MESSAGE_DELIVERED,
    StreamEventType.ACCOUNT_LIMIT,
    StreamEventType.ACCOUNT_STATE_UNKNOWN,
    StreamEventType.MODEL_SUCCESSOR,
    StreamEventType.ACCOUNT_FAILOVER,
    StreamEventType.TOOL_EXECUTION_START,
    StreamEventType.TOOL_EXECUTION_UPDATE,
    StreamEventType.TOOL_EXECUTION_END,
    StreamEventType.ERROR,
})
STREAM_EVENTS_HANDLED_ELSEWHERE = frozenset({
    StreamEventType.AGENT_START,
    StreamEventType.TURN_START,
    StreamEventType.COMPACTION_START,
    StreamEventType.COMPACTION_END,
    StreamEventType.MESSAGE_START,
    StreamEventType.MESSAGE_UPDATE,
    StreamEventType.TOOL_APPROVAL_START,
    StreamEventType.TOOL_APPROVAL_END,
    StreamEventType.ASSISTANT_RESET,
    StreamEventType.TURN_END,
    StreamEventType.AGENT_END,
    # the terminal bell and OSC 9 desktop notice, never a scrollback row
    StreamEventType.OPERATOR_NOTIFICATION,
})
STREAM_EVENTS_HIDDEN = frozenset()


class EventRow(Enum):
    """Whether a reload repaints a live event row from the store."""

    ECHO = "echo"  # history renders a stored twin of the row
    NOTICE = "notice"  # the store holds no twin; the pager keeps the live row


def _message_end_row(event: StreamEvent, stored: bool) -> EventRow:
    # History renders the stored reply, never the truncation note.
    return EventRow.NOTICE if event.data.get("truncated") else EventRow.ECHO


def _turn_end_row(event: StreamEvent, stored: bool) -> EventRow:
    # Only a refusal or content-filter note renders; no stored row repeats it.
    return EventRow.NOTICE if event.data.get("completion") in ("refusal", "content_filter") else EventRow.ECHO


def _error_row(event: StreamEvent, stored: bool) -> EventRow:
    # Only some turn errors store a failed-turn row (not max_turns, output-limit
    # or empty-turn stops); background and ui errors store none.
    return EventRow.ECHO if stored else EventRow.NOTICE


def _retry_row(event: StreamEvent, stored: bool) -> EventRow:
    # Output-limit recovery stores a visible `[zeta] output-limit recovery` row.
    return EventRow.ECHO if event.data.get("kind") == "output_limit_recovery" else EventRow.NOTICE


def _notification_row(event: StreamEvent, stored: bool) -> EventRow:
    # A relay notice is a stored visible harness row. ``stored``: the card's
    # presentation marker is the row just written, and history shows the card there.
    return EventRow.ECHO if stored or event.data.get("kind") == "harness_notice" else EventRow.NOTICE


# The one owner of echo versus notice for every event row render_event or the
# notification projection prints. Keep it exhaustive over the rendered sets.
EVENT_ROWS: dict[StreamEventType, EventRow | Callable[[StreamEvent, bool], EventRow]] = {
    StreamEventType.MESSAGE_END: _message_end_row,
    StreamEventType.TURN_END: _turn_end_row,
    StreamEventType.ERROR: _error_row,
    StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED: EventRow.ECHO,
    StreamEventType.DELIVERY_TOOL_POLICY_CHANGED: EventRow.NOTICE,
    StreamEventType.SESSION_TREE_BUDGET_CHANGED: EventRow.NOTICE,
    StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED: EventRow.NOTICE,
    StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED: EventRow.NOTICE,
    StreamEventType.RETRY: _retry_row,
    StreamEventType.AGENT_NOTIFICATION: _notification_row,
    # the deferred `[zeta] skill refresh` harness row
    StreamEventType.CONFIG_CHANGED: EventRow.ECHO,
    # Not read: the tool presenter prints tool rows, echoes of stored tool messages.
    StreamEventType.TOOL_EXECUTION_START: EventRow.ECHO,
    StreamEventType.TOOL_EXECUTION_UPDATE: EventRow.ECHO,
    StreamEventType.TOOL_EXECUTION_END: EventRow.ECHO,
    StreamEventType.ACCOUNT_LIMIT: EventRow.NOTICE,
    StreamEventType.ACCOUNT_STATE_UNKNOWN: EventRow.NOTICE,
    StreamEventType.MODEL_SUCCESSOR: EventRow.NOTICE,
    StreamEventType.ACCOUNT_FAILOVER: EventRow.NOTICE,
    StreamEventType.SESSION_SETTINGS_CHANGED: EventRow.NOTICE,
    StreamEventType.CHILD_MESSAGE_DELIVERED: EventRow.NOTICE,
}


def event_row(event: StreamEvent, *, stored: bool = False) -> EventRow:
    """``stored``: the caller found the event's twin in the store (a turn ERROR's failed-turn row)."""
    row = EVENT_ROWS[event.type]
    return row if isinstance(row, EventRow) else row(event, stored)


class NotificationDisposition(Enum):
    SUPPRESSED = auto()


def project_agent_notification(
    event: StreamEvent,
    identity_index: AgentIdentityIndex | None = None,
    *,
    cards_for: Callable[[str], Sequence[_ToolUnit]] | None = None,
) -> RenderableType | NotificationDisposition | None:
    """Project a card, a cardless settlement, or an already handled/unrenderable notice."""
    projected = _project_notification(event, identity_index, cards_for=cards_for)
    return linkify(projected) if isinstance(projected, Text) else projected


def _project_notification(
    event: StreamEvent,
    identity_index: AgentIdentityIndex | None,
    *,
    cards_for: Callable[[str], Sequence[_ToolUnit]] | None,
) -> RenderableType | NotificationDisposition | None:
    if event.data.get("tui_presented") is True:
        return None
    kind = event.data.get("kind", "agent_completion")
    if kind == "harness_notice":
        text = event.data.get("text")
        return Text(text, style=theme.NOTICE) if isinstance(text, str) else None
    if kind == "hook_notice":
        # a live hook diagnostic; never stored and never model context
        text = event.data.get("text")
        return Text(f"[zeta] {text}", style=theme.WARNING) if isinstance(text, str) else None
    if kind == "project_registry_busy":
        # the same startup notice a local session prints
        text = event.data.get("text")
        return Text(text, style=theme.DIM) if isinstance(text, str) else None
    if kind == "fleet_message":
        from ..fleet.provenance import FleetExternalMessage, InvalidFleetSend

        try:
            message = FleetExternalMessage.from_wire(event.data.get("fleet"))
        except InvalidFleetSend:
            return Text("fleet message unavailable", style=theme.ERROR)
        source = f"fleet · {message.ingress.value} · external, information only"
        if message.on_behalf_of is not None:
            source += f" · claimed on behalf of {message.on_behalf_of.label}"
        card = Text(source, style=theme.NOTICE)
        body = _NOTIFICATION_SGR_RE.sub("", _strip_terminal_controls(message.text))
        # Indent every line so the external body cannot look like a new card.
        for line in body.split("\n"):
            card.append(f"\n  {line}", style=theme.DIM)
        return card
    if kind == "project_inbox":
        text = event.data.get("text")
        if not isinstance(text, str):
            return Text("project inbox notification unavailable", style=theme.ERROR)
        return Text(text, style=theme.NOTICE, overflow="ellipsis", no_wrap=True)
    if kind == "project_inbox_health":
        state = event.data.get("state")
        reason = event.data.get("reason")
        if state not in {"healthy", "degraded"}:
            return Text("project inbox health unavailable", style=theme.ERROR)
        suffix = f": {reason[:200]}" if isinstance(reason, str) else ""
        style = theme.RECEIPT if state == "healthy" else theme.WARNING
        return Text(f"project inbox {state}{suffix}", style=style, overflow="ellipsis", no_wrap=True)
    if kind == "task_exited":
        task_id = event.data.get("task_id", "?")
        note = event.data.get("note")
        if event.data.get("background_phase") == "session_shutdown":
            suffix = f" · {note}" if type(note) is str and note else ""
            return Text(
                f"background tasks killed on session exit: {task_id}{suffix}",
                style=theme.DIM,
            )
        code = event.data.get("exit_code")
        headline = event.data.get("headline", "")
        if type(task_id) is not str or type(headline) is not str:
            return Text("background task notification unavailable", style=theme.ERROR)
        timed_out = event.data.get("background_phase") == "task_timeout"
        style = theme.RECEIPT if code == 0 and not timed_out else theme.ERROR
        status = "timed out" if timed_out else "exited"
        outcome = f"{status} ({code})" if code is not None or not timed_out else status
        message = f"⏺ task {task_id} {outcome} · {headline}"
        if type(note) is str and note:
            message += f" · {note}"
        return Text(message, style=style, overflow="ellipsis", no_wrap=True)
    if kind != "agent_completion" or event.data.get("background_owner") != "background_macro":
        if kind in ("child_suspended", "child_recovered", "child_question_withdrawn"):
            return NotificationDisposition.SUPPRESSED
        if event.data.get("display_only") is True and kind in (
            "agent_completion", "child_question", "child_hold", "child_stall"
        ):
            return NotificationDisposition.SUPPRESSED
        return (
            render_agent_notification_message(event, identity_index, cards_for=cards_for)
            or _unavailable_notification()
        )

    description = event.data.get("description")
    if type(description) is not str or not description:
        return _unavailable_notification()
    try:
        state, state_conflict = _notification_state(event.data)
    except (TypeError, ValueError):
        return _unavailable_notification()

    stats_parts = _notification_stats(event.data)
    status_parts = [state, *stats_parts]
    fixed_suffix = " · ".join(status_parts)
    name_limit = min(
        MAX_AGENT_NOTIFICATION_NAME,
        MAX_AGENT_NOTIFICATION_LINE
        - cell_len("⏺ ")
        - cell_len(" · ")
        - cell_len(fixed_suffix),
    )
    parts = [
        f"⏺ {_compact_notification_text(description, name_limit)}",
        *status_parts,
    ]
    if state in {"failed", "canceled"}:
        text = (
            "conflicting completion state" if state_conflict else event.data.get("text")
        )
        if type(text) is str and text:
            reason_limit = min(
                MAX_AGENT_NOTIFICATION_REASON,
                MAX_AGENT_NOTIFICATION_LINE
                - cell_len(" · ".join(parts))
                - cell_len(" · reason: "),
            )
            if reason_limit > 0:
                reason = _compact_notification_text(text, reason_limit)
                parts.append(f"reason: {reason}")
    return Text(
        " · ".join(parts),
        style=theme.ERROR if state == "failed" else theme.RECEIPT,
        overflow="ellipsis",
        no_wrap=True,
    )


def approval_row_text(
    decision: str, tool_name: str, tool_arguments: object = None
) -> str | None:
    """The settled approval row, live and from its stored resolution; None for an abort.

    The row names the call's command or arguments, so two answers to calls of
    one tool are told apart.
    """
    verb = {"allow": "approved", "deny": "denied"}.get(decision)
    if verb is None:
        return None
    detail = (
        _call_detail(tool_arguments, MAX_APPROVAL_ROW_DETAIL)
        if isinstance(tool_arguments, dict)
        else ""
    )
    return f"approval · {verb} {tool_name}" + (f" · {detail}" if detail else "")


def system_row(output: str) -> Text:
    return linkify(
        Text(
            f"system · {output}",
            style=theme.ERROR if output.startswith("mcp error:") else theme.CHROME,
        )
    )


def render_agent_notification(
    event: StreamEvent,
    identity_index: AgentIdentityIndex | None = None,
) -> RenderableType | None:
    projected = project_agent_notification(event, identity_index)
    return None if projected is NotificationDisposition.SUPPRESSED else projected


# A session's final report is the result, not the work: it stays open.
UNFOLDED_TOOLS = frozenset({"finish", "agent_handoff"})


def tool_stays_open(event: StreamEvent) -> bool:
    """Whether a finished tool card stays open and cannot fold: an error, denial,
    cancel, non-zero exit, timeout, or a background start that is still running."""

    result = event.tool_result
    assert result is not None
    structured = result.structured_content if isinstance(result.structured_content, dict) else {}
    exit_code = structured.get("exit_code")
    return (
        result.is_error
        or (type(exit_code) is int and exit_code != 0)
        or structured.get("timed_out") is True
        or structured.get("status") == "running"
        or structured.get("running") is True
    )


def tool_summary(event: StreamEvent, scan: _BoundedToolOutput | None = None) -> Text:
    """The one line a folded tool card shows."""

    call = event.tool_call
    result = event.tool_result
    assert result is not None
    name = call.name.strip().lower() if call is not None else ""
    if call is None:
        line = "tool"
    elif name == "read":
        line = read_header(call, read_content(event)[0], result, is_image_read(result)).plain
    elif name in {"bash", "exec"}:
        lines = (command(call.arguments) or "").strip("\n").split("\n", 1)
        line = f"{call.name} {_strip_terminal_controls(lines[0])}".rstrip() + (" …" if len(lines) > 1 else "")
        structured = result.structured_content
        if isinstance(structured, dict) and type(structured.get("exit_code")) is int:
            line += f" · exit {structured['exit_code']}"
        if isinstance(structured, dict) and (sandbox := sandbox_status_line(structured.get("sandbox"))):
            line += f" · {_strip_terminal_controls(sandbox)}"  # a child's unusual sandbox stays visible folded
    elif name == "code":
        line = f"code · {code_label(event)}"
    elif name == "todo" and (label := todo_label(result.structured_content)) is not None:
        line = f"todo · {label}"
    elif name == "skill" and isinstance(skill := call.arguments.get("name"), str):
        line = f"skill {_strip_terminal_controls(skill)}"
    elif name == "mcp_discover" and (label := mcp_discover_label(call, result.structured_content)) is not None:
        line = f"mcp_discover · {label}"
    elif (
        name == "generate_image"
        and (label := _generated_image_label(result.structured_content))
    ) or (
        name == "inbox"
        and (label := _inbox_summary(call, result.structured_content))
    ):
        line = label
    else:
        return _tool_receipt(event, scan)
    return Text(f"⏺ {line}", style=theme.RECEIPT, overflow="ellipsis", no_wrap=True)


def fold_tool_result(
    event: StreamEvent, card: RenderableType, scan: _BoundedToolOutput | None = None
) -> RenderableType:
    """Fold a finished successful tool card to one line; failures stay open. A timed result shows its duration."""

    assert event.tool_result is not None
    name = event.tool_call.name.strip().lower() if event.tool_call is not None else ""
    duration = tool_duration(event.tool_result)
    if duration is not None and isinstance(card, Panel):
        card.subtitle, card.subtitle_align = Text(duration, style=theme.DIM), "right"
    if isinstance(card, Fold) or name in UNFOLDED_TOOLS or name in {"write", "edit"} or tool_stays_open(event):
        return card
    summary = tool_summary(event, scan)
    exclusion = memory_exclusion_label(event.tool_result)
    if exclusion is not None:
        summary.append(f" · {exclusion}", style=theme.DIM)
    visible = visible_response_label(event.tool_result)
    if visible is not None:
        summary.append(f" · {visible}", style=theme.DIM)
    if duration is not None:
        # Same line, same wrapping as the summary, so the outcome text is never cut for the duration.
        summary.append(f" {duration}", style=theme.DIM)
    # The result id is the key: replay has no call when its row was paged out.
    return Fold(("tool", event.tool_result.tool_call_id), summary, card, default_open=False)


def render_notification_context(data: dict, *, action: str) -> Text:
    first, *rest = data["items"]
    work = first["work"]
    kind = "child" if work["kind"] == "child_run" else "task"
    suffix = f" · {len(rest)} more" if rest else ""
    return Text(
        f"notification context {action} · {kind} {work['id'][:48]} · {first['correlation_key'][:48]}{suffix}",
        style=theme.DIM,
    )


def render_event(
    event: StreamEvent,
    identity_index: AgentIdentityIndex | None = None,
) -> RenderableType | None:
    """Render one event that belongs in scrollback.

    Text deltas return None. The app owns their newline buffer and status bar.
    """

    if event.type is StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED:
        return render_notification_context(event.data, action="associated")
    if event.type is StreamEventType.DELIVERY_TOOL_POLICY_CHANGED:
        label = delivery_policy_label(event.data)
        return Text(label, style=theme.WARNING) if label else None
    if event.type is StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED:
        try:
            snapshot = parse_window_event(event.data)
        except BudgetError:
            return None
        label = f"root budget {snapshot.window_id}"
        transition = event.data["transition"]
        if transition == "renewal":
            return Text(f"{label} renewed")
        metric = event.data["metric"]
        used, limit = getattr(snapshot.used, metric), getattr(snapshot.limits, metric)
        if transition == "warning":
            threshold = event.data["threshold_percent"]
            return Text(f"{label} warning: {metric} reached {threshold}% ({used:,}/{limit:,})", style=theme.WARNING)
        return Text(f"{label} exhausted: {metric} ({used:,}/{limit:,})", style=theme.ERROR)
    if event.type is StreamEventType.SESSION_TREE_BUDGET_CONFIG_CHANGED:
        try:
            state, snapshot = parse_config_changed(event.data)
        except BudgetError:
            return None
        if state == "cleared":
            return Text("root budget cleared")
        assert snapshot is not None
        prefix = "root budget today replaced" if isinstance(snapshot, BudgetWindowSnapshot) else "root budget replaced"
        assignments = snapshot.assignments if isinstance(snapshot, BudgetWindowSnapshot) else None
        return Text(
            f"{prefix}: requests {format_count(snapshot.used.requests, snapshot.limits.requests)}, "
            f"tokens {format_count(snapshot.used.tokens, snapshot.limits.tokens)}, "
            f"provider turns {format_count(snapshot.used.provider_turns, snapshot.limits.provider_turns)}"
            + ("" if assignments is None else f", assignments {format_count(assignments.used, assignments.limit)}")
        )
    if event.type is StreamEventType.SESSION_TREE_BUDGET_CHANGED:
        try:
            crossing, snapshot = parse_crossing(event.data)
        except BudgetError:
            return None
        if crossing.transition == "warning":
            return Text(f"root budget warning: {crossing.metric} reached {snapshot.warning_percent}%", style=theme.WARNING)
        return Text(f"root budget exhausted: {crossing.metric} ({crossing.source.session_id})", style=theme.ERROR)
    if event.type is StreamEventType.MESSAGE_END and event.data.get("truncated"):
        dropped = event.data.get("dropped_tool_calls")
        if type(dropped) is int and dropped:
            noun = "tool call" if dropped == 1 else "tool calls"
            return Text(
                f"response truncated (stream ended early; dropped {dropped} incomplete {noun})",
                style=theme.DIM,
            )
        return Text("response truncated (stream ended early)", style=theme.DIM)
    if event.type is StreamEventType.RETRY:
        text = event.data.get("text")
        return Text(text if type(text) is str else "retrying", style=theme.DIM)
    if event.type is StreamEventType.TURN_END:
        completion = event.data.get("completion")
        if completion == "refusal":
            return Text("model refused to answer", style=theme.WARNING)
        if completion == "content_filter":
            return Text("model response blocked by content filter", style=theme.WARNING)
        # "empty" is not shown: user turns get the "no response" fallback and
        # a silent notification turn is a valid "nothing to report".
        return None
    if event.type is StreamEventType.AGENT_NOTIFICATION:
        return render_agent_notification(event, identity_index)
    if event.type is StreamEventType.SESSION_SETTINGS_CHANGED:
        mode = event.data.get("approval_mode")
        if mode in ("ask", "allow", "deny"):
            return Text(f"session settings changed · approval mode: {mode}", style=theme.NOTICE)
        return None
    if event.type is StreamEventType.CONFIG_CHANGED:
        message = event.data.get("message")
        if not isinstance(message, str) or not message:
            return Text("live config changed", style=theme.NOTICE)
        return Text(
            message,
            style=theme.NOTICE,
            overflow="ellipsis",
            no_wrap=True,
        )
    if event.type is StreamEventType.CHILD_MESSAGE_DELIVERED:
        preview = event.data.get("preview", "")
        handle = event.data.get("agent_instance_id")
        if not isinstance(preview, str) or not isinstance(handle, str):
            return Text("delivered child message unavailable", style=theme.ERROR)
        identity = (identity_index or AgentIdentityIndex()).resolve(handle)
        answer_to = short_answer_id(preview)
        if answer_to is None:
            return Text(f"delivered to {identity.label}: {preview}", style=theme.DIM)
        return render_agent_message(
            agent_header("send", "→", identity, state="delivered", answer_to=answer_to),
            body=preview,
        )
    if event.type is StreamEventType.ACCOUNT_LIMIT:
        account = event.data.get("account", "account")
        if event.data.get("reset_known") is False:
            detail = event.data.get("detail")
            reset = "no reset time from the provider" + (f" · {detail}" if detail else "")
        else:
            reset = f"resets {event.data.get('reset_local', event.data.get('resets_at', 'unknown'))}"
        return Text(f"account limit · {account} · {reset}", style=theme.WARNING)
    if event.type is StreamEventType.ACCOUNT_STATE_UNKNOWN:
        return Text(
            "account state unknown · rechecking before provider call · use /accounts if it fails",
            style=theme.WARNING,
        )
    if event.type is StreamEventType.MODEL_SUCCESSOR:
        data = event.data
        return Text(
            f"model {data.get('configured_model')} is not served by any {data.get('provider')} account; "
            f"using {data.get('successor_model')} ({data.get('account')})",
            style=theme.DIM,
            overflow="ellipsis",
            no_wrap=True,
        )
    if event.type is StreamEventType.ACCOUNT_FAILOVER:
        return _account_failover_row(event.data, identity_index)
    if event.type is StreamEventType.TOOL_EXECUTION_START and event.tool_call:
        message_render = render_agent_tool_message(event, True, identity_index)
        if message_render is not None:
            return message_render
        agent_render = AgentCard.render_start(event)
        if agent_render is not None:
            return agent_render
        macro = event.data.get("macro")
        if isinstance(macro, str) and macro:
            return Text(
                f"⏺ /{macro} · running",
                style=theme.RECEIPT,
            )
        card_renderer = TOOL_CARD_REGISTRY.get(event.tool_call.name.strip().lower())
        if card_renderer is not None:
            return card_renderer(event, True)
        if event.tool_call.name.lower() in RECEIPT_TOOLS:
            suffix = _strip_terminal_controls(_receipt_arguments(event.tool_call, ""))
            return Text(
                f"⏺ {event.tool_call.name}{f' {suffix}' if suffix else ''} · running",
                style=theme.RECEIPT,
            )
        return _tool_card(event, running=True)
    if event.type is StreamEventType.TOOL_EXECUTION_UPDATE and event.delta is not None:
        stream = event.data.get("stream")
        if isinstance(event.data.get("step"), str):
            return _safe_text(f"  ↳ {event.delta}", style=theme.NOTICE)
        label = f"[{stream}] " if stream in {"stdout", "stderr"} else ""
        return _safe_text(f"  ↳ {label}{event.delta}", style=theme.DIM)
    if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_result:
        message_render = render_agent_tool_message(event, False, identity_index)
        if message_render is not None:
            return message_render
        agent_render = AgentCard.render_receipt(event)
        if agent_render is not None:
            return agent_render
        if event.data.get("macro"):
            return _tool_receipt(event)
        if event.tool_call is not None:
            card_renderer = TOOL_CARD_REGISTRY.get(event.tool_call.name.strip().lower())
            if card_renderer is not None:
                return fold_tool_result(event, card_renderer(event, False))
        scan = _scan_tool_output(_tool_content(event))
        return fold_tool_result(event, _tool_card(event, scan=scan), scan)
    if event.type is StreamEventType.ERROR:
        return render_error_card(event)
    if event.type in {
        StreamEventType.AGENT_END,
        StreamEventType.COMPACTION_START,
        StreamEventType.COMPACTION_END,
    }:
        return None
    return None


def display_state(state: str) -> str:
    """Name a root loop state as the status bar and agent list show it; other states (startup "loading") read as streaming."""

    return (
        state
        if state
        in {
            "streaming", "tool-running", "approval", "idle", "interrupted", "compacting",
            IDLE_COMPACTING, "restoring workspace", "saving snapshot",
        }
        else "streaming"
    )


def delivery_policy_label(value: object, *, prefix: str = "policy") -> str:
    summary = parse_policy_summary(value)
    if summary is None:
        return ""
    return f"{prefix}: tools {summary['tools']}, approval {summary['approval_mode']}"


def format_status(
    provider: str,
    model: str,
    loop_state: str,
    usage: dict[str, Any] | None = None,
    partial: str = "",
    *,
    session_id: str | None = None,
    token_count: int | None = None,
    retained_tail: int | None = None,
    streaming: bool = False,
    width: int | None = None,
    spinner_frame: int = 0,
    spinner_active: bool | None = None,
    model_window: int | None = None,
    context_warning: str | None = None,
    vim_state: str | None = None,
    plan_state: str | None = None,
    background_count: int = 0,
    decisions_count: int = 0,
    decisions_elsewhere: int = 0,
    decisions_fyi: int = 0,
    decisions_error: str | None = None,
    decisions_staged: int = 0,
    main_active: bool = False,
    undo_available: bool = False,
    transcript_search: str | None = None,
    transcript_match: tuple[int, int] | None = None,
    transcript_position: str | None = None,
    approval_mode: str | None = None,
    cwd: str | Path | None = None,
    parent_state: str | None = None,
    budget_label: str = "",
    worktree_label: str = "",
    delivery_tool_policy: object = None,
) -> Text:
    """Format the compact status bar shown below the composer.

    ``parent_state`` marks a child view: ``loop_state`` is the child's own
    lifecycle state, context is omitted (the child has no cheap estimate), and
    a busy parent shows as ``parent: <state>``.
    """

    show_spinner = streaming if spinner_active is None else spinner_active
    usage = usage or {}
    del partial, retained_tail
    context_tokens = token_count
    if context_tokens is None:
        context_tokens = usage.get("input_tokens")
    context_tokens = context_tokens or 0
    window = model_window or 200_000
    percent = round((context_tokens / window) * 100) if window else 0
    if context_tokens >= 1000:
        value = f"{context_tokens / 1000:.1f}".removesuffix(".0") + "K"
    else:
        value = str(context_tokens)
    context_text = f"{value} ({percent}%)" if context_tokens else ""
    attention = []
    if decisions_staged > 0:
        attention.append(f"{decisions_count - decisions_staged} open, {decisions_staged} staged")
    elif decisions_count > 0:
        attention.append(f"{decisions_count} decision{'s' * (decisions_count != 1)}")
    if decisions_elsewhere > 0:
        attention.append(
            f"+{decisions_elsewhere} in other projects" if attention
            else f"{decisions_elsewhere} decision{'s' * (decisions_elsewhere != 1)} in other projects"
        )
    if decisions_fyi > 0:
        attention.append(f"{decisions_fyi} FYI")
    decisions_marker = "● " + " · ".join(attention) if attention else None

    state = loop_state if parent_state is not None else display_state(loop_state)
    if show_spinner and state not in {"interrupted", "compacting", IDLE_COMPACTING}:
        state_text = f"{SPINNER_FRAMES[spinner_frame % len(SPINNER_FRAMES)]} {state}"
    else:
        state_text = "" if state == "idle" else state
    state_segment = "  ".join(part for part in (state_text, context_text) if part)
    if parent_state is not None:
        state_segment = "  ".join(
            part
            for part in (
                state_text,
                parent_state != "idle" and f"parent: {display_state(parent_state)}",
            )
            if part
        )
    if context_warning:
        state_segment = "  ".join(part for part in (context_warning, state_segment) if part)
    policy_prefix = "root policy" if parent_state is not None else "policy"
    policy_label = delivery_policy_label(delivery_tool_policy, prefix=policy_prefix)
    compact_policy = policy_prefix if policy_label else ""
    label = model_display_name(model)
    model_segment: str | None = label if label != model else None
    # ask is the default mode; any other mode stays visible as a warning.
    approval_segment = approval_mode if approval_mode != "ask" else None
    cwd_segment: str | None = None
    if approval_mode is not None or cwd is not None:
        if model_segment is None:
            # claude model names are unambiguous; other providers keep their prefix.
            model_segment = model if provider in {"", "claude"} else f"{provider}/{model}"
        if cwd is not None:
            path = Path(cwd).expanduser()
            try:
                path = path.relative_to(Path.home())
                cwd_text = f"~/{path}" if str(path) != "." else "~"
            except ValueError:
                cwd_text = str(path)
            if len(cwd_text) > 20:
                cwd_text = f"{'~/' if cwd_text.startswith('~/') else ''}…/{path.name}"
            cwd_segment = cwd_text

    def build_left(
        *,
        include_model: bool = True,
        include_approval: bool = True,
        include_cwd: bool = True,
        include_vim: bool = True,
    ) -> str:
        segments: list[str] = []
        if plan_state:
            segments.append(plan_state)
        if include_vim and vim_state:
            segments.append(vim_state)
        if include_model and model_segment:
            segments.append(model_segment)
        if include_approval and approval_segment:
            segments.append(approval_segment)
        if include_cwd and cwd_segment:
            segments.append(cwd_segment)
        if state_segment:
            segments.append(state_segment)
        if worktree_label:
            segments.append(worktree_label)
        if budget_label:
            segments.append(budget_label)
        if policy_label:
            segments.append(policy_label)
        if background_count > 0:
            segments.append(f"bg {background_count}")
        if decisions_error is not None:
            segments.append(f"decisions unavailable: {decisions_error}")
        elif decisions_marker:
            segments.append(decisions_marker)
        if main_active:
            segments.append("◆ main")
        if transcript_position:
            segments.append(transcript_position)
        return "  ".join(segments)

    if width is not None and label != model and model_segment:
        # Give the model a bounded share of the line without displacing the context warning.
        fitted = Text(model_segment)
        room = width - cell_len(state_segment) - cell_len(vim_state or "") - 6
        fitted.truncate(max(1, room), overflow="ellipsis")
        model_segment = fitted.plain
    left = build_left()
    if transcript_search is not None:
        current, total = transcript_match or (0, 0)
        left = f'find "{transcript_search}" {current}/{total}  {left}'
    right_segments: list[str] = []
    if background_count > 0:
        right_segments.append("/tasks")
    if transcript_search is not None:
        right_segments.extend(("enter/n next", "N prev", "esc close"))
    if undo_available:
        right_segments.append("ctrl+u undo")
    if session_id:
        right_segments.append(session_id)
    if width is None:
        value = "  ".join(part for part in (left, " · ".join(right_segments)) if part)
    else:
        value = left
        if transcript_search is not None:
            search_current, search_total = transcript_match or (0, 0)
            search_prefix = 'find "'
            search_suffix = f'" {search_current}/{search_total}'
            minimum_search_width = cell_len(f"{search_prefix}…{search_suffix}")

            def search_segment(max_width: int) -> str:
                if max_width < minimum_search_width:
                    return ""
                full = f"{search_prefix}{transcript_search}{search_suffix}"
                if cell_len(full) <= max_width:
                    return full
                available = (
                    max_width - cell_len(search_prefix) - cell_len(search_suffix)
                )
                query = Text(
                    transcript_search,
                    no_wrap=True,
                    overflow="ellipsis",
                )
                query.truncate(max(1, available), overflow="ellipsis")
                return f"{search_prefix}{query.plain}{search_suffix}"

            position_segment = transcript_position or ""
            navigation_candidates = (
                (state_segment, position_segment),
                (state_text, position_segment),
                ("", position_segment),
                (state_segment, ""),
                (state_text, ""),
                ("", ""),
            )
            for state, position in navigation_candidates:
                details = [part for part in (state, compact_policy, position) if part]
                fixed = sum(map(cell_len, details))
                gaps = 2 * len(details)
                if fixed + gaps >= width:
                    continue
                search = search_segment(width - fixed - gaps)
                if not search:
                    continue
                candidate = "  ".join([search, *details])
                if cell_len(candidate) <= width:
                    value = candidate
                    break
        if transcript_search is None:
            candidates = (
                (True, True, True, True),
                (True, True, False, True),
                (True, False, False, True),
                (False, False, False, True),
                (False, False, False, False),
            )
            context_present = any((model_segment, approval_segment, cwd_segment))
            selected: str | None = None
            for candidate_index, (
                include_model,
                include_approval,
                include_cwd,
                include_vim,
            ) in enumerate(candidates):
                starts = (
                    range(len(right_segments) + 1)
                    if candidate_index == 0
                    else (len(right_segments),)
                )
                candidate_left = build_left(
                    include_model=include_model,
                    include_approval=include_approval,
                    include_cwd=include_cwd,
                    include_vim=include_vim,
                )
                if cell_len(candidate_left) > width:
                    continue
                for start in starts:
                    right = " · ".join(right_segments[start:])
                    gap = width - cell_len(candidate_left) - cell_len(right)
                    if gap < 2 and right:
                        continue
                    if not right and include_vim and not context_present:
                        continue
                    selected = (
                        f"{candidate_left}{' ' * gap}{right}"
                        if right
                        else candidate_left
                    )
                    break
                if selected is not None:
                    value = selected
                    break
            if selected is None:
                value = build_left(
                    include_model=False,
                    include_approval=False,
                    include_cwd=False,
                    include_vim=False,
                )
        if compact_policy and cell_len(value) > width:
            # Drop context before shortening the active restriction indicator.
            for state, label in (
                (state_text, policy_label), ("", policy_label),
                (state_segment, compact_policy), (state_text, compact_policy), ("", compact_policy),
            ):
                value = "  ".join(part for part in (state, label) if part)
                if cell_len(value) <= width:
                    break
        if cell_len(value) > width:
            fitted = Text(value, no_wrap=True, overflow="ellipsis")
            fitted.truncate(width, overflow="ellipsis")
            value = fitted.plain.rstrip(" ·")
    rendered = Text(value, style=theme.CHROME)
    offset = 0
    if context_warning and (start := value.find(context_warning)) >= 0:
        rendered.stylize(theme.WARNING, start, start + len(context_warning))
    if decisions_error is not None:
        marker = f"decisions unavailable: {decisions_error}"
        marker_start = value.find(marker)
        if marker_start >= 0:
            rendered.stylize(theme.ERROR, marker_start, marker_start + len(marker))
    elif decisions_marker:
        marker = decisions_marker
        marker_start = value.find(marker)
        if marker_start >= 0:
            rendered.stylize(
                theme.WARNING, marker_start, marker_start + len(marker)
            )
    if main_active:
        marker = "◆ main"
        marker_start = value.find(marker)
        if marker_start >= 0:
            rendered.stylize(
                theme.WARNING, marker_start, marker_start + len(marker)
            )
    if approval_segment and model_segment:
        marker = f"{model_segment}  {approval_segment}"
        marker_start = value.find(marker)
        if marker_start >= 0:
            rendered.stylize(
                theme.WARNING, marker_start + len(model_segment) + 2, marker_start + len(marker)
            )
    if plan_state and value.startswith(plan_state):
        rendered.stylize(theme.PLAN_STATE, 0, len(plan_state))
        offset = len(plan_state) + 2
    if vim_state and value[offset:].startswith(vim_state):
        rendered.stylize(theme.VIM_STATE, offset, offset + len(vim_state))
    if show_spinner:
        # The spinner plus loop state is the main agent working; colour it with
        # the main-agent role so its identity reads at a glance. The slice is
        # skipped when truncation has clipped the state text out of the footer.
        state_start = value.find(state_text)
        if state_start >= 0:
            rendered.stylize(
                theme.AGENT_MAIN, state_start, state_start + len(state_text)
            )
    return rendered
