"""Neutral rendering support shared by the TUI card implementations."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.text import Text

from .. import theme
from .shared import BoundedToolOutput, scan_tool_output

if TYPE_CHECKING:
    from rich.syntax import Syntax

    from ...protocol.types import StreamEvent, ToolCall, ToolResult

MAX_TOOL_LINES = 15
OSC_RE = re.compile(r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)")
ESC_RE = re.compile(r"\x1b(?:[PX^_].*?\x1b\\|\][^\x07]*(?:\x07|\x1b\\))")
C1_DCS_RE = re.compile(r"\x90.*?(?:\x9c|\x1b\\)", re.DOTALL)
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


def arguments(arguments: dict[str, Any]) -> str:
    parts = [f"{key}={readable_argument(arguments[key])}" for key in sorted(arguments)]
    return truncate(" ".join(parts), 140)


def command(arguments: dict[str, Any]) -> str | None:
    for key in ("command", "cmd"):
        if key in arguments:
            return str(arguments[key])
    return None


def shell_syntax(value: str) -> Syntax:
    from rich.syntax import Syntax

    return Syntax(
        value,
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
    from ...protocol.types import flatten_tool_content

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
        return Text(
            clean,
            style=style,
            overflow="fold" if wrap else "ellipsis",
            no_wrap=not wrap,
            tab_size=8,
        )
    return Text.from_ansi(
        clean,
        style=style,
        overflow="fold" if wrap else "ellipsis",
        no_wrap=not wrap,
    )


def tool_header(call: ToolCall) -> RenderableType:
    value = command(call.arguments)
    if value is not None:
        from rich.columns import Columns

        return Columns(
            [Text.assemble((call.name, theme.COMMAND)), shell_syntax(value)],
            padding=(0, 1),
            expand=False,
        )
    return Text.assemble((call.name, theme.COMMAND), (f" {arguments(call.arguments)}", theme.DIM))


def render_tool_output(
    content: str,
    extra_lines: list[str] | None = None,
    *,
    scan: BoundedToolOutput | None = None,
) -> Text:
    scan = scan_tool_output(content) if scan is None else scan
    visible = list(scan.lines[:MAX_TOOL_LINES])
    omitted = max(0, scan.total_lines - MAX_TOOL_LINES) if scan.total_lines is not None else None
    if extra_lines:
        visible.extend(extra_lines)
    rendered = Text(style=theme.BODY, overflow="ellipsis", no_wrap=True)
    for index, line in enumerate(visible):
        if index:
            rendered.append("\n")
        style = theme.DIM if line.startswith("[image block]") else theme.BODY
        rendered.append(safe_text(line, style=style))
    if omitted:
        rendered.append(f"\n… +{omitted} lines", style=theme.AFFORDANCE)
    elif scan.truncated:
        rendered.append("\n… more lines", style=theme.AFFORDANCE)
    return rendered


def split_tool_output(
    content: str,
    *,
    scan: BoundedToolOutput | None = None,
) -> tuple[list[tuple[str, str]], str]:
    """Split standard command receipts without hiding generic tool output."""

    scan = scan_tool_output(content) if scan is None else scan
    lines = scan.lines
    section_labels = {"stdout:", "stderr:", "result:"}
    if not any(line in section_labels for line in lines):
        generic = "\n".join(line for line in lines if not line.startswith("exit_code:"))
        return [], generic

    sections: list[tuple[str, str]] = []
    generic_lines: list[str] = []
    current_label: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        if current_label is not None:
            sections.append((current_label, "\n".join(current_lines)))

    for line in lines:
        if line in section_labels:
            flush()
            current_label = line[:-1]
            current_lines = []
        elif line.startswith("exit_code:"):
            continue
        elif current_label is not None:
            current_lines.append(line)
        else:
            generic_lines.append(line)
    flush()
    return sections, "\n".join(generic_lines)


def tool_body(
    event: StreamEvent,
    *,
    scan: BoundedToolOutput | None = None,
) -> Text | None:
    content = tool_content(event)
    scan = scan_tool_output(content) if scan is None else scan
    sections, generic = split_tool_output(content, scan=scan)
    result = event.tool_result
    extra_lines: list[str] = []
    if result is not None and result.content_blocks:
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
            extra_lines.append(f"[truncated; full_size_chars={max(char_sizes)} chars]")
        if byte_sizes:
            extra_lines.append(f"[truncated; full_size={max(byte_sizes)} bytes]")
    rendered = Text(style=theme.BODY, overflow="ellipsis", no_wrap=True)
    visible_sections = [(label, value) for label, value in sections if value.strip()]
    if generic.strip():
        rendered.append_text(render_tool_output(generic, extra_lines))
        extra_lines = []
    if sections:
        for label, value in visible_sections:
            if rendered:
                rendered.append("\n\n")
            rendered.append(f"{label}:\n", style=theme.DIM)
            rendered.append_text(render_tool_output(value, extra_lines))
            extra_lines = []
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
    call = event.tool_call
    if call is None:
        from ...protocol.types import ToolCall

        call = ToolCall(
            event.tool_result.tool_call_id if event.tool_result is not None else "unknown",
            "tool",
            {},
        )
    marker: Text | None = None
    if running:
        body: RenderableType | None = Text("running…", style=theme.DIM)
    else:
        body = tool_body(event, scan=scan)
        if event.tool_result is not None:
            # Generic cards (failed read/write/edit and other tools) have no
            # dedicated status line, so surface the outcome in the header
            # instead of with a red frame. Keeping it in the header means the
            # marker survives the collapse to a header-only compact card.
            marker = failure_status(event.tool_result)
    header = tool_header(call)
    if marker is not None:
        header = header_with_status(header, marker)
    return tool_panel(call, body, header=header)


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

    The compact card keeps only the header, so markers must live here (not in
    the body) to remain visible in both the expanded and collapsed views.
    """

    if isinstance(header, Text):
        return Text.assemble(header, " ", marker)
    from rich.columns import Columns

    return Columns([header, marker], padding=(0, 1), expand=False)


def compact_tool_card(rendered: RenderableType) -> RenderableType:
    if not isinstance(rendered, Panel):
        return rendered
    content = rendered.renderable
    if isinstance(content, Group) and content.renderables:
        header = content.renderables[0]
    elif isinstance(content, Text):
        header = content.split("\n")[0]
    else:
        return rendered
    return Panel(
        header,
        border_style=rendered.border_style,
        style=rendered.style,
        padding=rendered.padding,
        expand=rendered.expand,
    )
