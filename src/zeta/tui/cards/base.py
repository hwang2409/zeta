"""Neutral rendering support shared by the TUI card implementations."""

from __future__ import annotations

import json
import re
from collections.abc import Hashable
from dataclasses import dataclass
from itertools import islice
from typing import Any

from rich import box
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from ...protocol.types import (
    StreamEvent,
    ToolCall,
    ToolResult,
    flatten_tool_content,
    memory_exclusion_summary,
)
from .. import theme
from ..hyperlinks import linkify
from .shared import PARTIAL_ESC_RE, BoundedToolOutput, scan_tool_output

MAX_TOOL_LINES = 15
MAX_HEADER_COMMAND_LINES = 3
SECTION_LABELS = frozenset({"stdout:", "stderr:", "result:"})
SECTION_LABEL_RE = re.compile(r"^(stdout|stderr|result):\r?$", re.MULTILINE)
# Receipts carry at most one label of each kind; later label lines stay in the last section.
MAX_TOOL_SECTIONS = len(SECTION_LABELS)
# Each body class excludes the start bytes, so a match attempt stops at the
# next sequence start and many unterminated starts stay linear.
OSC_RE = re.compile(r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c\x9d]*(?:\x07|\x1b\\|\x9c)")
ESC_RE = re.compile(r"\x1b[PX^_][^\x1b\n]*\x1b\\")
C1_DCS_RE = re.compile(r"\x90[^\x90\x9c\x1b]*(?:\x9c|\x1b\\)")
CSI_UNSUPPORTED_RE = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*(?!m)[@-~]")
CSI_SGR_RE = re.compile(r"\x1b\[[0-?]*[ -/]*m")
# Every character strip_terminal_controls can change: C0 except tab and newline
# (includes ESC), and all of C1 (includes CSI, OSC, DCS, ST).
UNSAFE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x80-\x9f]")


def truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)] + "..."


def readable_argument(value: Any) -> str:
    if isinstance(value, dict):
        pairs = " ".join(
            f"{key}={readable_argument(nested)}"
            for key, nested in sorted(value.items(), key=lambda item: str(item[0]))
        )
        return "{" + pairs + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(readable_argument(item) for item in value) + "]"
    return str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _safe_line(value: str, limit: int) -> str:
    # Cut before stripping (the strip loop is slow on huge arguments), and drop
    # an escape sequence the cut split before the "..." hides its end.
    if len(value) > limit:
        value = PARTIAL_ESC_RE.sub("", value[: limit - 3]) + "..."
    return strip_terminal_controls(value)


def arguments(arguments: dict[str, Any], limit: int = 140) -> str:
    parts = [f"{key}={readable_argument(arguments[key])}" for key in sorted(arguments)]
    return _safe_line(" ".join(parts), limit)


def command(arguments: dict[str, Any]) -> str | None:
    for key in ("command", "cmd"):
        if key in arguments:
            return str(arguments[key])
    return None


def call_detail(values: dict[str, Any], limit: int = 140) -> str:
    """A call's command, else its arguments, on one safe line of at most ``limit``."""
    shell = command(values)
    if shell is None:
        return arguments(values, limit)
    return _safe_line(readable_argument(shell), limit)


def shell_syntax(value: str) -> Syntax:
    return Syntax(
        strip_terminal_controls(value),
        "bash",
        theme=theme.CODE_THEME,
        word_wrap=True,
        background_color=theme.active_palette().shell_bg or "default",
    )


def tool_content(event: StreamEvent) -> str:
    result = event.tool_result
    if result is None:
        return ""
    blocks = result.content_blocks or []
    if not blocks:
        if result.content:
            return result.content
        if result.structured_content:
            return json.dumps(result.structured_content, sort_keys=True, separators=(",", ":"))
        return ""
    tool_name = event.tool_call.name if event.tool_call is not None else "tool"
    return flatten_tool_content(blocks, detailed_images=True, tool_name=tool_name)


def strip_terminal_controls(value: str) -> str:
    """Remove terminal controls that are unsafe in transcript scrollback."""

    if UNSAFE_CONTROL_RE.search(value) is None:
        return value
    value = value.replace("\x9b", "\x1b[")
    value = OSC_RE.sub("", value)
    value = C1_DCS_RE.sub("", value)
    value = ESC_RE.sub("", value)
    value = CSI_UNSUPPORTED_RE.sub("", value)
    result: list[str] = []
    index = 0
    while index < len(value):
        if value[index] == "\x1b":
            match = CSI_SGR_RE.match(value, index)
            if match is not None:
                result.append(match.group())
                index = match.end()
                continue
            index += 1
            continue
        character = value[index]
        if (
            character in {"\n", "\t"}
            or ord(character) >= 0x20
            and not 0x80 <= ord(character) <= 0x9F
        ):
            result.append(character)
        index += 1
    return "".join(result)


def safe_text(value: str, *, style: str, wrap: bool = False) -> Text:
    clean = strip_terminal_controls(value)
    # Rich's ANSI decoder normalizes control-separated lines, so only bypass it
    # for text whose shape cannot be changed by decoding.
    if not any(
        character in value
        for character in "\x1b\x9b\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
    ) and not value.endswith("\n"):
        return linkify(
            Text(
                clean,
                style=style,
                overflow="fold" if wrap else "ellipsis",
                no_wrap=not wrap,
                tab_size=8,
            )
        )
    return linkify(
        Text.from_ansi(
            clean,
            style=style,
            overflow="fold" if wrap else "ellipsis",
            no_wrap=not wrap,
        )
    )


def tool_header(call: ToolCall) -> RenderableType:
    value = command(call.arguments)
    if value is not None:
        lines = value.rstrip("\n").split("\n", MAX_HEADER_COMMAND_LINES)
        shown: RenderableType = shell_syntax("\n".join(lines[:MAX_HEADER_COMMAND_LINES]))
        if len(lines) > MAX_HEADER_COMMAND_LINES:
            # A heredoc must not fill the header and push the output down.
            hidden = lines[MAX_HEADER_COMMAND_LINES].count("\n") + 1
            shown = Group(shown, Text(f"… +{hidden} lines", style=theme.AFFORDANCE))
        return header_row(Text.assemble((call.name, theme.COMMAND)), shown)
    return Text.assemble((call.name, theme.COMMAND), (f" {arguments(call.arguments)}", theme.DIM))


def render_tool_output(scan: BoundedToolOutput) -> Text:
    visible = scan.lines[:MAX_TOOL_LINES]
    rendered = Text(style=theme.BODY, overflow="ellipsis", no_wrap=True)
    for index, line in enumerate(visible):
        if index:
            rendered.append("\n")
        style = theme.DIM if line.startswith("[image block]") else theme.BODY
        rendered.append(safe_text(line, style=style))
    if _cut(scan):
        omitted = max(0, scan.total_lines - MAX_TOOL_LINES) if scan.total_lines is not None else None
        rendered.append(f"\n… +{omitted} lines" if omitted else "\n… more lines", style=theme.AFFORDANCE)
    return rendered


def _cut(scan: BoundedToolOutput) -> bool:
    return scan.truncated or (scan.total_lines or 0) > MAX_TOOL_LINES


def split_tool_output(
    content: str,
    *,
    scan: BoundedToolOutput | None = None,
) -> list[tuple[str | None, BoundedToolOutput]]:
    """Split standard command receipts into separately scanned sections."""

    scan = scan_tool_output(content) if scan is None else scan
    # Labels past the bounded prefix still split: a long stdout must not hide stderr.
    labels = (
        list(islice(SECTION_LABEL_RE.finditer(content), MAX_TOOL_SECTIONS))
        if any(line in SECTION_LABELS for line in scan.lines)
        else []
    )
    if not labels:
        return [(None, scan)]
    sections: list[tuple[str | None, BoundedToolOutput]] = [
        (None, scan_tool_output(content[: labels[0].start()].removesuffix("\n")))
    ]
    for label, following in zip(labels, [*labels[1:], None], strict=True):
        end = len(content) if following is None else following.start()
        value = content[label.end() + 1 : end].removesuffix("\n")
        sections.append((label.group(1), scan_tool_output(value)))
    return sections


def tool_body(
    event: StreamEvent,
    *,
    scan: BoundedToolOutput | None = None,
    content: str | None = None,
) -> Text | None:
    content = tool_content(event) if content is None else content
    rendered = Text(style=theme.BODY, overflow="ellipsis", no_wrap=True)
    cut = False
    for label, section in split_tool_output(content, scan=scan):
        if not any(line.strip() for line in section.lines):
            continue
        if rendered:
            rendered.append("\n\n")
        if label is not None:
            rendered.append(f"{label}:\n", style=theme.DIM)
        rendered.append_text(render_tool_output(section))
        cut = _cut(section)
    result = event.tool_result
    if cut and result is not None and result.content_blocks:
        # The flattened content ends with its own truncation note; repeat it only when the last section's cut hid it.
        char_sizes = [
            block["full_size_chars"]
            for block in result.content_blocks
            if block.get("type") == "text" and block.get("truncated") and "full_size_chars" in block
        ]
        byte_sizes = [
            block["full_size"]
            for block in result.content_blocks
            if block.get("type") == "text" and block.get("truncated") and "full_size_chars" not in block
        ]
        if char_sizes:
            rendered.append(f"\n[truncated; full_size_chars={max(char_sizes)} chars]")
        if byte_sizes:
            rendered.append(f"\n[truncated; full_size={max(byte_sizes)} bytes]")
    return rendered if rendered else None


def tool_panel(
    call: ToolCall,
    body: RenderableType | None,
    *,
    header: RenderableType | None = None,
) -> Panel:
    header = tool_header(call) if header is None else header
    if body is None:
        content: RenderableType = header
    elif isinstance(header, Text) and isinstance(body, Text):
        content = Text.assemble(header, "\n", body)
        content.no_wrap = True
        content.overflow = "ellipsis"
    else:
        content = Group(header, body)
    name = call.name.casefold()
    surface = {
        "read": theme.READ_BG,
        "bash": theme.SHELL_BG,
        "exec": theme.SHELL_BG,
        "write": theme.EDIT_BG,
        "edit": theme.EDIT_BG,
    }.get(name, theme.CARD_BG)
    # Failure is communicated in the card text (status lines, receipts, and the
    # "· error" marker on generic cards), never with a red frame. Keep the box
    # and border identical to the successful card so the layout never shifts.
    return Panel(
        content,
        box=box.MINIMAL if surface else box.ROUNDED,
        border_style=theme.CARD_BORDER,
        style=surface,
        padding=(0, 1),
        expand=True,
    )


def tool_card(
    event: StreamEvent,
    *,
    running: bool = False,
    scan: BoundedToolOutput | None = None,
) -> Panel:
    call = event.tool_call or ToolCall(
        event.tool_result.tool_call_id if event.tool_result is not None else "unknown",
        "tool",
        {},
    )
    marker: Text | None = None
    exclusion_marker: Text | None = None
    visible_marker: Text | None = None
    if running:
        body: RenderableType | None = Text("running…", style=theme.DIM)
    else:
        body = tool_body(event, scan=scan)
        if event.tool_result is not None:
            # Generic cards (failed read/write/edit and other tools) have no
            # dedicated status line, so surface the outcome in the header
            # instead of with a red frame.
            marker = failure_status(event.tool_result)
            exclusion_marker = memory_exclusion_status(event.tool_result)
            visible_marker = visible_response_status(event.tool_result)
    header = tool_header(call)
    if marker is not None:
        header = header_with_status(header, marker)
    if exclusion_marker is not None:
        header = header_with_status(header, exclusion_marker)
    if visible_marker is not None:
        header = header_with_status(header, visible_marker)
    return tool_panel(call, body, header=header)


def memory_exclusion_label(result: ToolResult) -> str | None:
    """Return the narrow auto-memory exclusion suffix label for a completed tool result."""
    summary = memory_exclusion_summary(
        result.content_blocks,
        has_structured_content=result.structured_content is not None,
    )
    if summary is None:
        return None
    count = summary["excluded_items"]
    noun = "span" if count == 1 else "spans"
    return f"auto-memory excluded: {count} {noun}"


def memory_exclusion_status(result: ToolResult) -> Text | None:
    """Return the dim header status marker for MCP auto-memory excluded spans."""
    label = memory_exclusion_label(result)
    if label is None:
        return None
    return Text(f"· {label}", style=theme.DIM)


def visible_response_label(result: ToolResult) -> str | None:
    """Return the live visible-response receipt suffix for a completed successful tool result."""
    if not result.visible_response or result.is_error or result.is_canceled:
        return None
    return "visible response delivered"


def visible_response_status(result: ToolResult) -> Text | None:
    """Return the dim header status marker for a live visible-response MCP tool result."""
    label = visible_response_label(result)
    if label is None:
        return None
    return Text(f"· {label}", style=theme.DIM)


def error_kind(result: ToolResult) -> str | None:
    """Return the typed error kind recorded in structuredContent, if any."""

    structured = result.structured_content
    if not isinstance(structured, dict):
        return None
    error = structured.get("error")
    if not isinstance(error, dict):
        return None
    kind = error.get("kind")
    return kind if isinstance(kind, str) else None


def failure_status(result: ToolResult) -> Text | None:
    """Return the status marker for a failed generic tool card.

    User-directed outcomes (cancellation and approval denial) already render
    their own ``tool execution canceled`` / ``tool execution denied`` body text,
    so they get a neutral dim marker rather than being misclassified as errors.
    Only genuine failures without a dedicated status use the error color.
    Returns ``None`` when the result is not a failure.
    """

    if not result.is_error:
        return None
    kind = error_kind(result)
    if result.is_canceled or kind == "canceled":
        return Text("· canceled", style=theme.DIM)
    if kind == "denied":
        return Text("· denied", style=theme.DIM)
    return Text("· error", style=theme.ERROR)


def header_with_status(header: RenderableType, marker: Text) -> RenderableType:
    """Attach a status marker to a tool header so it stays on the header line.

    The header row is the first thing the user reads, so the outcome sits on
    it rather than at the end of a long body.
    """

    if isinstance(header, Text):
        return Text.assemble(header, " ", marker)
    return header_row(header, marker)


def header_row(*cells: RenderableType) -> Table:
    # A one-row grid keeps every cell on the first line; Columns wrapped the
    # status onto its own row because a command measures as full width.
    row = Table.grid(padding=(0, 1))
    for _ in cells:
        row.add_column()
    row.add_row(*cells)
    return row


@dataclass(eq=False)
class Fold:
    """A finished card that the transcript shows open or folded.

    The transcript widget owns the user's choice per ``key``; outside it the
    default shows. Search reads ``search_renderable``, so folded text is found.
    """

    key: Hashable
    summary: RenderableType
    full: RenderableType
    default_open: bool

    @property
    def search_renderable(self) -> RenderableType:
        return self.full

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield self.full if self.default_open else self.summary


@dataclass(frozen=True)
class TallFallback:
    """A card the transcript shows as ``taller`` when ``fits`` has more rows than its screen.

    Outside the transcript every row prints, so ``fits`` shows.
    """

    fits: RenderableType
    taller: RenderableType

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield self.fits
