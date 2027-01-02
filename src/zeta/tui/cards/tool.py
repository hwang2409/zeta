"""Per-tool TUI cards."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from difflib import unified_diff
from typing import Any

from rich.console import ConsoleOptions, Group, RenderableType
from rich.syntax import Syntax
from rich.text import Text

from ...core.context_parts.code_audit import code_projection
from ...protocol.types import StreamEvent, ToolCall, flatten_tool_content
from .. import theme
from ..hyperlinks import linked_lines
from .base import (
    Fold,
    failure_status,
    header_with_status,
    safe_text,
    strip_terminal_controls,
    tool_body,
    tool_card,
    tool_content,
    tool_header,
    tool_panel,
)
from .shared import (
    MAX_CARD_COLUMNS,
    MAX_CARD_LINES,
    hard_wrap_by_cells,
    infer_language,
)

ToolCardRenderer = Callable[[StreamEvent, bool], RenderableType]
TOOL_CARD_REGISTRY: dict[str, ToolCardRenderer] = {}
DIFF_CONTEXT_LINES = 3
SHORT_DIFF_LINES = 8
LEADING_EXIT_CODE_RE = re.compile(r"\Aexit_code:[^\n]*\n?")
# The bash tool appends one `hint:` line for the model after the output (and
# before any truncation note); the transcript shows the output only.
BASH_MODEL_HINT_RE = re.compile(r"\nhint: [^\n]*(?=(?:\n\[truncated: [^\n]*)?\Z)")


def register_tool_card(*tool_names: str) -> Callable[[ToolCardRenderer], ToolCardRenderer]:
    """Register one renderer for one or more normalized tool names."""

    def register(renderer: ToolCardRenderer) -> ToolCardRenderer:
        for tool_name in tool_names:
            TOOL_CARD_REGISTRY[tool_name.strip().lower()] = renderer
        return renderer

    return register


def card_path(call: ToolCall, result: Any | None = None) -> str:
    arguments_path = call.arguments.get("path")
    if isinstance(arguments_path, str) and arguments_path:
        return strip_terminal_controls(arguments_path)
    if isinstance(files := call.arguments.get("files"), list):
        return f"{len(files)} files"
    structured = getattr(result, "structured_content", None)
    result_path = structured.get("path") if isinstance(structured, dict) else None
    return strip_terminal_controls(result_path) if isinstance(result_path, str) else "<unknown>"


def read_content(event: StreamEvent) -> tuple[str, list[str]]:
    """Return the read text and its truncation notes, kept apart from the text."""

    result = event.tool_result
    if result is None:
        return "", []
    blocks = [block for block in result.content_blocks or [] if block["type"] == "text"]
    if not blocks:
        return result.content, []
    notes = [
        flatten_tool_content([block])[len(block["text"]) :].strip()
        for block in blocks
        if block["truncated"]
    ]
    return "\n".join(block["text"] for block in blocks), notes


def card_line_count(value: str) -> int:
    if not value:
        return 0
    return value.count("\n") + (0 if value.endswith("\n") else 1)


def bounded_card_lines(value: str) -> tuple[list[str], int]:
    visible: list[str] = []
    start = 0
    while start < len(value) and len(visible) < MAX_CARD_LINES:
        end = value.find("\n", start)
        if end < 0:
            line = value[start:]
            start = len(value)
        else:
            line = value[start:end]
            start = end + 1
        visible.append(line.removesuffix("\r")[:MAX_CARD_COLUMNS])
    total = card_line_count(value)
    return visible, max(0, total - len(visible))


def read_header(call: ToolCall, content: str, result: Any, image_read: bool) -> Text:
    path = card_path(call, result)
    if image_read:
        original = result.structured_content.get("original")
        span = (
            f"image {original.get('width')}x{original.get('height')}"
            if isinstance(original, dict)
            else "image"
        )
    elif isinstance(files := call.arguments.get("files"), list):
        ranges = sum(len(file["ranges"]) for file in files
                     if isinstance(file, dict) and isinstance(file.get("ranges"), list))
        span = f"{ranges} requested ranges" if ranges else "whole files"
    elif not content:
        span = "empty"
    else:
        offset = call.arguments.get("offset", 0)
        line_start = offset + 1 if type(offset) is int and offset >= 0 else 1
        span = f"lines {line_start}-{line_start + card_line_count(content) - 1}"
    return Text.assemble(
        (call.name, theme.COMMAND),
        (f" {path}", theme.BODY),
        (f" · {span}", theme.DIM),
    )


def is_image_read(result: Any) -> bool:
    return bool(
        result.content_blocks
        and any(block.get("type") == "image" for block in result.content_blocks)
        and isinstance(result.structured_content, dict)
        and result.structured_content.get("format") in {"png", "jpeg", "gif", "webp"}
    )


def read_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None:
        return tool_card(event, running=running)
    if running or event.tool_result is None:
        return Text(
            f"⏺ {call.name} {card_path(call)} · running",
            style=theme.RECEIPT,
            overflow="ellipsis",
            no_wrap=True,
        )
    result = event.tool_result
    image_read = is_image_read(result)
    if result.is_error or (
        any(block.get("type") != "text" for block in result.content_blocks or [])
        and not image_read
    ):
        return tool_card(event)
    content, notes = read_content(event)
    raw_visible, omitted = bounded_card_lines(content)
    visible = [strip_terminal_controls(line) for line in raw_visible]
    syntax = Syntax(
        "\n".join(visible),
        infer_language(card_path(call, result)),
        theme=theme.CODE_THEME,
        word_wrap=True,
        background_color=theme.active_palette().read_bg or "default",
    )
    footer = [f"… +{omitted} lines"] if omitted else []
    footer.extend(notes)
    body: RenderableType = syntax
    if footer:
        body = Group(syntax, safe_text("\n".join(footer), style=theme.AFFORDANCE))
    return tool_panel(call, body, header=read_header(call, content, result, image_read))


def cap_diff_lines(lines: list[str]) -> tuple[list[str], int]:
    head = diff_head(lines, MAX_CARD_LINES, free_hunks=False)
    visible = [line[:MAX_CARD_COLUMNS] for line in head]
    return visible, max(0, len(lines) - len(visible))


def iter_card_lines(value: str, *, reverse: bool = False):
    if not reverse:
        start = 0
        while start < len(value):
            end = value.find("\n", start)
            if end < 0:
                end = len(value)
            yield value[start:end].removesuffix("\r")
            start = end + 1
        return

    end = len(value)
    if end and value[end - 1] == "\n":
        end -= 1
    while end > 0:
        start = value.rfind("\n", 0, end)
        yield value[start + 1 : end].removesuffix("\r")
        if start < 0:
            return
        end = start


def common_line_prefix(old: str, new: str, limit: int) -> int:
    count = 0
    for old_line, new_line in zip(iter_card_lines(old), iter_card_lines(new), strict=False):
        if old_line != new_line:
            break
        count += 1
        if count >= limit:
            break
    return count


def common_line_suffix(old: str, new: str, limit: int) -> int:
    if limit <= 0:
        return 0
    count = 0
    for old_line, new_line in zip(
        iter_card_lines(old, reverse=True),
        iter_card_lines(new, reverse=True),
        strict=False,
    ):
        if old_line != new_line:
            break
        count += 1
        if count >= limit:
            break
    return count


def card_line_window(value: str, start: int, end: int) -> list[str]:
    lines: list[str] = []
    for index, line in enumerate(iter_card_lines(value)):
        if index >= end:
            break
        if index >= start:
            lines.append(line[:MAX_CARD_COLUMNS])
            if len(lines) >= MAX_CARD_LINES:
                break
    return lines


def diff_window_bounds(total: int, change_start: int, change_end: int) -> tuple[int, int]:
    if total == 0:
        return 0, 0
    start = max(0, change_start - DIFF_CONTEXT_LINES)
    preview_end = min(change_end, start + MAX_CARD_LINES - DIFF_CONTEXT_LINES)
    end = min(total, max(start + 1, preview_end + DIFF_CONTEXT_LINES))
    return start, min(end, start + MAX_CARD_LINES)


HUNK_RE = re.compile(
    r"^@@ -(\d+)(,\d+)? \+(\d+)(,\d+)? @@(.*)$"
)


def offset_hunk_header(line: str, old_start: int, new_start: int) -> str:
    match = HUNK_RE.match(line)
    if match is None:
        return line
    old_line = int(match.group(1)) + old_start
    new_line = int(match.group(3)) + new_start
    return (
        f"@@ -{old_line}{match.group(2) or ''} +{new_line}"
        f"{match.group(4) or ''} @@{match.group(5)}"
    )


def unnumbered_hunks(lines: list[str]) -> list[str]:
    # An edit diffs old_string, not the file, so its hunk line numbers are not file lines.
    return ["@@" if HUNK_RE.match(line) else line for line in lines]


def changed_line_bounds(old: str, new: str) -> tuple[int, int, int]:
    """The shared prefix length and the end of the changed lines in old and in new."""

    old_count = card_line_count(old)
    new_count = card_line_count(new)
    prefix = common_line_prefix(old, new, min(old_count, new_count))
    suffix_limit = min(old_count - prefix, new_count - prefix)
    suffix = common_line_suffix(old, new, suffix_limit)
    return prefix, old_count - suffix, new_count - suffix


def bounded_unified_diff(old: str, new: str) -> tuple[list[str], int]:
    """Hunks of the change from old to new, with no ---/+++ file header rows."""

    if old == new:
        return [], 0
    prefix, old_change_end, new_change_end = changed_line_bounds(old, new)
    if prefix == old_change_end == new_change_end:
        return [], 0

    old_count = card_line_count(old)
    new_count = card_line_count(new)
    old_start, old_end = diff_window_bounds(old_count, prefix, old_change_end)
    new_start, new_end = diff_window_bounds(new_count, prefix, new_change_end)
    old_window = card_line_window(old, old_start, old_end)
    new_window = card_line_window(new, new_start, new_end)
    lines = list(unified_diff(old_window, new_window, lineterm=""))[2:]
    if not lines:
        return [f"  … change past column {MAX_CARD_COLUMNS}"], 0
    lines = [
        offset_hunk_header(line, old_start, new_start) if line.startswith("@@") else line
        for line in lines
    ]
    if old_start or new_start:
        lines.insert(1, "  … unchanged lines omitted")
    if old_end < old_count or new_end < new_count:
        lines.append("  … unchanged lines omitted")
    return cap_diff_lines(lines)


def edit_line_range(call: ToolCall, result: Any) -> str:
    """`:first-last` new-file lines of a single edit, or "" when the result has no start line."""

    structured = result.structured_content
    start = structured.get("start_line") if isinstance(structured, dict) else None
    old = call.arguments.get("old_string")
    new = call.arguments.get("new_string")
    if type(start) is not int or start < 1 or not isinstance(old, str) or not isinstance(new, str):
        return ""
    # The full span from the first to the last changed line, so a multi-hunk edit stays one title.
    # shortcut: the range comes from the old/new strings, so an edit that splits or joins a line
    # mid-line can be one line off; compute it from the whole file if that matters.
    prefix, _, new_change_end = changed_line_bounds(old, new)
    if new_change_end == prefix:
        # A pure deletion leaves no new line; name the line before the deletion point.
        return f":{start + max(prefix - 1, 0)}"
    first = start + prefix
    last = start + new_change_end - 1
    return f":{first}" if first == last else f":{first}-{last}"


def diff_from_structured(result: Any, path: str) -> tuple[list[str], str, int] | None:
    structured = result.structured_content
    if not isinstance(structured, dict):
        return None
    for key in ("diff", "unified_diff"):
        value = structured.get(key)
        if isinstance(value, str):
            lines, omitted = bounded_card_lines(value)
            return lines, "structured diff", omitted
    old = next((structured.get(key) for key in ("old_content", "before", "pre_image")), None)
    new = next((structured.get(key) for key in ("new_content", "after")), None)
    if isinstance(old, str) and isinstance(new, str):
        body, omitted = bounded_unified_diff(old, new)
        visible, hidden = cap_diff_lines([f"--- {path}", f"+++ {path}", *body])
        return visible, "structured pre-image", omitted + hidden
    return None


def _valid_edit(edit: Any) -> bool:
    return (
        isinstance(edit, dict)
        and isinstance(edit.get("old_string"), str)
        and isinstance(edit.get("new_string"), str)
    )


def _count_valid_edits(edits: Any) -> int:
    if not isinstance(edits, list):
        return 0
    return sum(1 for edit in edits if _valid_edit(edit))


def _trailing_removed_run(lines: list[str]) -> bool:
    return len(lines) >= MAX_CARD_LINES and all(
        line.startswith("-") for line in lines[MAX_CARD_LINES - 1 :]
    )


def _edits_argument_diff(
    edits: list[Any], *, row_limit: int = MAX_CARD_LINES
) -> tuple[list[str], int, int]:
    """Diff ``edits`` until ``row_limit`` rows are collected, counting un-diffed replacements."""

    lines: list[str] = []
    omitted = 0
    omitted_edits = 0
    for index, edit in enumerate(edits, start=1):
        if len(lines) >= row_limit and (
            len(lines) >= MAX_CARD_LINES or not lines[-1].startswith("-")
        ):
            omitted_edits = _count_valid_edits(edits[index - 1 :])
            break
        if not _valid_edit(edit):
            continue
        snippet, skipped = bounded_unified_diff(edit["old_string"], edit["new_string"])
        if snippet:
            body = unnumbered_hunks(snippet)
            if body[:1] == ["@@"]:
                body = body[1:]
            lines.extend((f"@@ replacement {index} @@", *body))
            omitted += skipped
    visible, hidden = cap_diff_lines(lines)
    return visible, omitted + hidden, omitted_edits


def edit_argument_diff(arguments: dict[str, Any]) -> tuple[list[str], str, int, int] | None:
    """The diff an edit call's arguments describe, or None when they hold no edit."""

    if isinstance(files := arguments.get("files"), list):
        lines: list[str] = []
        omitted = 0
        omitted_edits = 0
        capped_files = files[:16]
        for file_index, file in enumerate(capped_files):
            if len(lines) >= MAX_CARD_LINES and not _trailing_removed_run(lines):
                omitted_edits += sum(
                    _count_valid_edits(rest.get("edits"))
                    for rest in capped_files[file_index:]
                    if isinstance(rest, dict) and isinstance(rest.get("path"), str)
                )
                break
            if not isinstance(file, dict) or not isinstance(file.get("path"), str):
                continue
            edits = file.get("edits")
            if not isinstance(edits, list):
                continue
            row_limit = max(1, MAX_CARD_LINES - len(lines) - 2)
            diff_body, diff_omitted, diff_omitted_edits = _edits_argument_diff(
                edits, row_limit=row_limit
            )
            if diff_body:
                path = strip_terminal_controls(file["path"])[:MAX_CARD_COLUMNS]
                lines.extend((f"--- {path}", f"+++ {path}", *diff_body))
                omitted += diff_omitted
                omitted_edits += diff_omitted_edits
        visible, hidden = cap_diff_lines(lines)
        return visible, f"{len(files)} files", omitted + hidden, omitted_edits
    old = arguments.get("old_string")
    new = arguments.get("new_string")
    if isinstance(old, str) and isinstance(new, str):
        visible, omitted = bounded_unified_diff(old, new)
        return unnumbered_hunks(visible), "", omitted, 0
    edits = arguments.get("edits")
    if isinstance(edits, list):
        visible, omitted, omitted_edits = _edits_argument_diff(edits)
        return visible, f"{len(edits)} replacements", omitted, omitted_edits
    return None


def diff_lines(event: StreamEvent, path: str) -> tuple[list[str], str, int, int]:
    call = event.tool_call
    result = event.tool_result
    assert call is not None and result is not None
    if call.name.strip().lower() == "edit":
        edit_diff = edit_argument_diff(call.arguments)
        if edit_diff is not None:
            return edit_diff
    structured_diff = diff_from_structured(result, path)
    if structured_diff is not None:
        return (*structured_diff, 0)
    content = call.arguments.get("content")
    if not isinstance(content, str):
        return [], "", 0, 0
    content_lines, content_omitted = bounded_card_lines(content)
    if not content_lines:
        return [], "", 0, 0
    total = len(content_lines) + content_omitted
    structured = result.structured_content
    if isinstance(structured, dict) and structured.get("was_overwritten") is True:
        header = [f"+++ {path}"]
        note = "overwritten · pre-image unavailable"
    else:
        header = ["--- /dev/null", f"+++ {path}", f"@@ -0,0 +1,{total} @@"]
        note = "new file · pre-image unavailable"
    lines = [*header, *(f"+{line}" for line in content_lines)]
    visible = [line[:MAX_CARD_COLUMNS] for line in lines[:MAX_CARD_LINES]]
    omitted = total + len(header) - len(visible)
    return visible, note, omitted, 0


def _omitted_label(count: int, unit: str, omitted_edits: int) -> str:
    more = "1 more edit" if omitted_edits == 1 else f"{omitted_edits} more edits"
    if count > 0 and omitted_edits > 0:
        return f"… +{count} {unit} and {more}"
    if count > 0:
        return f"… +{count} {unit}"
    return f"… +{more}"


def render_diff(
    lines: list[str], note: str, omitted: int = 0, omitted_edits: int = 0
) -> Text:
    rendered = Text(overflow="ellipsis", no_wrap=True)
    for index, line in enumerate(lines):
        if index:
            rendered.append("\n")
        if line.startswith("+"):
            style = theme.DIFF_ADD
        elif line.startswith("-"):
            style = theme.DIFF_REMOVE
        elif line.startswith(("@@", " ")):
            style = theme.DIFF_CONTEXT
        else:
            style = theme.DIM
        rendered.append(strip_terminal_controls(line)[:MAX_CARD_COLUMNS], style=style)
    if omitted > 0 or omitted_edits > 0:
        if rendered:
            rendered.append("\n")
        rendered.append(
            _omitted_label(omitted, "diff lines", omitted_edits),
            style=theme.AFFORDANCE,
        )
    if note:
        if rendered:
            rendered.append("\n")
        rendered.append(note, style=theme.DIM)
    return rendered


def _run_length(lines: list[str], start: int, prefix: str) -> int:
    end = start
    while end < len(lines) and lines[end].startswith(prefix):
        end += 1
    return end - start


def diff_head(lines: list[str], budget: int, *, free_hunks: bool) -> list[str]:
    """Head of a diff in at most ``budget`` rows; ``free_hunks`` rows of '@@' cost none.

    A replace too long for the budget keeps the head of its removed rows and of its
    added rows, so the head shows what was written as well as what was removed.
    """

    preview: list[str] = []
    index = 0
    while index < len(lines) and budget > 0:
        if free_hunks and lines[index].startswith("@@"):
            preview.append(lines[index])
            index += 1
            continue
        removed = _run_length(lines, index, "-")
        added = _run_length(lines, index + removed, "+")
        if removed and removed + added > budget:
            keep_removed = min(removed, budget - min(added, budget // 2))
            keep_added = min(added, budget - keep_removed)
            added_start = index + removed
            preview += lines[index : index + keep_removed]
            preview += lines[added_start : added_start + keep_added]
            return preview
        preview.append(lines[index])
        index += 1
        budget -= 1
    return preview


def short_diff(lines: list[str]) -> list[str]:
    """Head of a diff with SHORT_DIFF_LINES change rows; header rows are not counted."""

    index = 0
    while index < len(lines) and lines[index].startswith(("--- ", "+++ ")):
        index += 1
    return lines[:index] + diff_head(lines[index:], SHORT_DIFF_LINES, free_hunks=True)


def diff_preview(
    lines: list[str],
    note: str,
    omitted: int,
    omitted_edits: int = 0,
    *,
    hint_style: str = theme.AFFORDANCE,
) -> tuple[Text, bool]:
    """The folded view of a diff, and whether it hides any of the diff's rows.

    ``hint_style`` styles the hidden-rows count: a view with no fold to open passes a plain style.
    """

    preview = short_diff(lines)
    hidden = len(lines) + omitted - len(preview)
    short = render_diff(preview, "")
    if hidden > 0 or omitted_edits > 0:
        short.append(f"\n{_omitted_label(hidden, 'lines', omitted_edits)}", style=hint_style)
    if note:
        short.append(f"\n{note}", style=theme.DIM)
    return short, hidden > 0


@register_tool_card("write", "edit")
def write_edit_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None:
        return tool_card(event, running=running)
    if running or event.tool_result is None:
        return tool_panel(call, Text("running…", style=theme.DIM))
    result = event.tool_result
    if result.is_error:
        return tool_card(event)
    structured = result.structured_content or {}
    warnings = structured.get("cleanup_warnings")
    has_cleanup = structured.get("outcome") == "committed" and isinstance(warnings, list) and bool(warnings)
    path = card_path(call, result)
    lines, note, omitted, omitted_edits = diff_lines(event, path)
    if not lines and not has_cleanup:
        return tool_card(event)
    header = Text.assemble(
        (call.name, theme.COMMAND),
        (f" {path}{edit_line_range(call, result)}", theme.BODY),
        (" · diff" if lines else "", theme.DIM),
    )
    body = render_diff(lines, note, omitted, omitted_edits) if lines else None
    short, diff_folds = (
        diff_preview(lines, note, omitted, omitted_edits) if lines else (None, False)
    )
    if not has_cleanup:
        card = tool_panel(call, body, header=header)
        if not diff_folds:
            return card
    else:
        assert isinstance(warnings, list)
        noun = "warning" if len(warnings) == 1 else "warnings"
        header = header_with_status(header, Text(f"· committed with {len(warnings)} cleanup {noun}", style=theme.WARNING))
        details = Text(style=theme.WARNING)
        for warning in warnings[:4]:
            if isinstance(warning, str):
                visible = strip_terminal_controls(warning[:4096]).replace("\n", "\\n").replace("\r", "\\r")
                details.append(f"Cleanup: {visible}{'…' if len(warning) > 4096 else ''}\n")
        if len(warnings) > 4:
            details.append(f"… {len(warnings) - 4} more cleanup warnings")
        details.rstrip()
        card = tool_panel(call, Group(body, details) if body is not None else Group(details), header=header)
    # Cleanup adds a fold even if there are no diff rows to hide.
    return Fold(
        ("tool", result.tool_call_id), tool_panel(call, short, header=header), card, default_open=False
    )


@register_tool_card("read")
def registered_read_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    return read_tool_card(event, running)


@register_tool_card("bash", "exec")
def bash_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None:
        return tool_card(event, running=running)
    if running or event.tool_result is None:
        return tool_panel(call, Text("running…", style=theme.DIM))
    result = event.tool_result
    structured = result.structured_content
    if not isinstance(structured, dict) or "exit_code" not in structured:
        return tool_card(event)
    # Old exec results open with an `exit_code:` line; the header already states it.
    content = LEADING_EXIT_CODE_RE.sub("", tool_content(event), count=1)
    hint = BASH_MODEL_HINT_RE.search(content) if call.name == "bash" else None
    stderr = structured.get("stderr")
    # A real stderr that ends in a `hint:` line (git prints them) stays visible.
    if hint is not None and not (isinstance(stderr, str) and stderr.rstrip("\n").endswith(hint.group()[1:])):
        content = content[: hint.start()] + content[hint.end() :]
    body = tool_body(event, content=content)
    exit_code = structured["exit_code"]
    failed = result.is_error or (type(exit_code) is int and exit_code != 0)
    status = (
        "timed out"
        if structured.get("timed_out") is True
        else f"exit {exit_code}"
        if type(exit_code) is int
        else "finished"
    )
    if body is None:
        body = Text("no output", style=theme.DIM)
    if (sandbox := sandbox_status_line(structured.get("sandbox"))) is not None:
        body = Group(body, Text(strip_terminal_controls(sandbox), style=theme.WARNING))
    status_text = Text(f"· {status}", style=theme.ERROR if failed else theme.DIM)
    return tool_panel(
        call,
        body,
        header=header_with_status(tool_header(call), status_text),
    )


def sandbox_status_line(record: object) -> str | None:
    """A child bash card's sandbox line: its denials and an unusual state; a plain ``on`` needs none."""

    if not isinstance(record, dict) or not isinstance(state := record.get("state"), str):
        return None
    parts = []
    reason = record.get("reason")
    if state != "on" or reason:
        parts.append(f"sandbox {state}: {reason}" if isinstance(reason, str) and reason else f"sandbox {state}")
    denials = [item for item in record.get("denials") or () if isinstance(item, dict)]
    dropped = record.get("dropped") if type(record.get("dropped")) is int else 0
    if denials:
        total = len(denials) + dropped
        path = str(denials[0].get("path", ""))
        home = os.path.expanduser("~")
        if home != "/" and (path == home or path.startswith(home + "/")):
            path = "~" + path[len(home):]
        more = f" (+{total - 1})" if total > 1 else ""
        if record.get("source") == "stderr":
            parts.append(f"sandbox probable denial{'s' if total > 1 else ''} · {path}{more}")
        else:
            parts.append(f"sandbox denied {total} write{'s' if total > 1 else ''} · {path}{more}")
    if record.get("complete") is False:
        parts.append("sandbox denial report incomplete")
    return " · ".join(parts) or None


def code_label(event: StreamEvent) -> str:
    """The code cell's size: its calls and output once finished, else its script lines."""

    assert event.tool_call is not None
    script = event.tool_call.arguments.get("script", "")
    result = event.tool_result
    projection = code_projection(result.structured_content if result else None)
    calls = projection.get("calls")
    if not isinstance(calls, list) or result is None:
        return f"{len(script.splitlines()) if isinstance(script, str) else 0} lines"
    omitted = projection.get("omitted_calls", 0)
    label = f"{len(calls) + (omitted if type(omitted) is int else 0)} calls"
    output_bytes = projection.get("output_bytes")
    if type(output_bytes) is int:
        label += f" · emitted {output_bytes} bytes"
    return label


@register_tool_card("code")
def code_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None:
        return tool_card(event, running=running)
    script = call.arguments.get("script", "")
    if not isinstance(script, str):
        script = ""
    result = event.tool_result
    header = header_with_status(
        Text("code", style=theme.COMMAND), Text(f"· {code_label(event)}", style=theme.DIM)
    )
    marker = failure_status(result) if result is not None else None
    if marker is not None:
        header = header_with_status(header, marker)
    if running:
        return tool_panel(call, Text("running…", style=theme.DIM), header=header)
    raw_visible, omitted_lines = bounded_card_lines(script)
    source: RenderableType = Syntax(
        "\n".join(strip_terminal_controls(line) for line in raw_visible),
        "javascript",
        theme=theme.CODE_THEME,
        word_wrap=True,
        background_color="default",
    )
    if omitted_lines:
        source = Group(source, Text(f"… +{omitted_lines} lines", style=theme.AFFORDANCE))
    output = tool_body(event)
    return tool_panel(call, Group(source, output) if output is not None else source, header=header)


def lane_label(arguments: dict, structured: object) -> str | None:
    if not isinstance(structured, dict):
        return None
    if isinstance(lanes := structured.get("lanes"), list):
        return f"lane list · {len(lanes)} lanes"
    lane = structured.get("lane")
    if not isinstance(lane, dict):
        return None
    name = strip_terminal_controls(str(lane.get("name", "")))
    return f"lane {arguments.get('action', '')} · {name} · {lane.get('status')}"


def todo_label(structured: Any) -> str | None:
    counts = structured.get("counts") if isinstance(structured, dict) else None
    if not isinstance(counts, dict):
        return None
    active = counts.get("in_progress", 0)
    pending = counts.get("pending", 0)
    complete = counts.get("completed", 0)
    return f"{active} active · {pending} pending · {complete} done"


@register_tool_card("todo")
def todo_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None:
        return tool_card(event, running=running)
    if running or event.tool_result is None or event.tool_result.is_error:
        return tool_card(event, running=running)
    structured = event.tool_result.structured_content
    label = todo_label(structured)
    if label is None:
        return tool_card(event)
    header = Text.assemble(("todo", theme.COMMAND), (f" · {label}", theme.DIM))
    items = structured.get("items", [])
    current = (
        next(
            (
                item.get("content")
                for item in items
                if isinstance(item, dict) and item.get("status") == "in_progress"
            ),
            None,
        )
        if isinstance(items, list)
        else None
    )
    body = (
        Text(strip_terminal_controls(current), style=theme.BODY)
        if isinstance(current, str)
        else None
    )
    return tool_panel(call, body, header=header)


class _BoundedDetail:
    def __init__(self, fields: list[tuple[str, str]]) -> None:
        self.fields = fields

    def __rich_console__(self, _console: Any, options: ConsoleOptions):
        width = max(1, options.max_width)
        rendered: list[Text] = []
        for label, value in self.fields:
            prefix = f"{label}: " if label else ""
            lines = hard_wrap_by_cells(value, max(1, width - len(prefix)))
            lines = lines or [""]
            visible = lines[:MAX_CARD_LINES]
            prefixes = [prefix, *[" " * len(prefix)] * (len(visible) - 1)]
            if strip_terminal_controls(value) == value:
                # Link from the unfolded value, so a folded URL stays whole.
                rendered.extend(
                    Text(lead, style=theme.BODY) + line
                    for lead, line in zip(
                        prefixes, linked_lines(value, visible, theme.BODY)
                    )
                )
            else:
                rendered.append(
                    safe_text(
                        "\n".join(map(str.__add__, prefixes, visible)),
                        style=theme.BODY,
                    )
                )
            omitted = len(lines) - len(visible)
            if omitted:
                rendered.append(Text(f"… +{omitted} lines", style=theme.BODY))
        yield Text("\n", overflow="ellipsis", no_wrap=True).join(rendered)


def _wrapped_detail_card(
    call: ToolCall,
    fields: list[tuple[str, str]],
    *,
    header: RenderableType | None = None,
) -> RenderableType:
    return tool_panel(call, Group(_BoundedDetail(fields)), header=header)


@register_tool_card("finish")
def finish_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None or running or event.tool_result is None:
        return tool_card(event, running=running)
    structured = event.tool_result.structured_content
    if not isinstance(structured, dict):
        return tool_card(event)
    fields = [
        (key, value)
        for key in ("status", "summary", "verdict", "head_sha")
        if isinstance(value := structured.get(key), str)
    ]
    if not fields:
        return tool_card(event)
    return _wrapped_detail_card(call, fields)


@register_tool_card("agent_handoff")
def agent_handoff_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None or running or event.tool_result is None or event.tool_result.is_error:
        return tool_card(event, running=running)
    detail = tool_content(event)
    if not detail:
        return tool_card(event)
    return _wrapped_detail_card(call, [("", detail)])




@register_tool_card("skill")
def skill_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None:
        return tool_card(event, running=running)
    if running or event.tool_result is None or event.tool_result.is_error:
        return tool_card(event, running=running)
    name = call.arguments.get("name")
    label = strip_terminal_controls(name) if isinstance(name, str) else "skill"
    return tool_panel(
        call,
        Text("prompt loaded", style=theme.DIM),
        header=Text.assemble(("skill", theme.COMMAND), (f" {label}", theme.BODY)),
    )


def mcp_discover_label(call: ToolCall, structured: Any) -> str | None:
    """Summarize a catalog search result from its structured payload."""

    if not isinstance(structured, dict) or structured.get("action") != "search":
        return None
    matches = structured.get("matches")
    if not isinstance(matches, list):
        return None
    query = structured.get("query")
    if not isinstance(query, str):
        raw_query = call.arguments.get("query", "")
        query = raw_query if isinstance(raw_query, str) else ""
    server = structured.get("server")
    callable_count = sum(
        1
        for item in matches
        if isinstance(item, dict) and item.get("availability") == "callable"
    )
    activatable_count = sum(
        1
        for item in matches
        if isinstance(item, dict) and item.get("availability") == "activatable"
    )
    count = len(matches)
    noun = "match" if count == 1 else "matches"
    parts = [f'search "{strip_terminal_controls(query)}"' if query else "search"]
    if isinstance(server, str) and server:
        parts.append(f"server={strip_terminal_controls(server)}")
    breakdown = [
        f"{n} {kind}"
        for n, kind in ((callable_count, "callable"), (activatable_count, "activatable"))
        if n
    ]
    detail = f"{count} {noun}" + (f" ({', '.join(breakdown)})" if breakdown else "")
    parts.append(detail)
    return " · ".join(parts)


@register_tool_card("mcp_discover")
def mcp_discover_tool_card(event: StreamEvent, running: bool) -> RenderableType:
    call = event.tool_call
    if call is None or running or event.tool_result is None or event.tool_result.is_error:
        return tool_card(event, running=running)
    label = mcp_discover_label(call, event.tool_result.structured_content)
    if label is None:
        return tool_card(event)
    header = Text.assemble(("mcp_discover", theme.COMMAND), (f" · {label}", theme.DIM))
    return tool_panel(call, tool_body(event), header=header)
