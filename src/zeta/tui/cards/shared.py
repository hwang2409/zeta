"""Shared bounded helpers for TUI cards."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import PurePath
from typing import TYPE_CHECKING, NamedTuple

from prompt_toolkit.utils import get_cwidth

if TYPE_CHECKING:
    from ...protocol.types import ToolResult

MAX_RESULT = 180
MAX_CARD_LINES = 15
MAX_CARD_COLUMNS = 240
MAX_TOOL_SCAN_LINES = MAX_CARD_LINES * 4
MAX_TOOL_SCAN_BYTES = 64 * 1024
# An escape sequence that a cut left at the end of one line.
PARTIAL_ESC_RE = re.compile(
    r"(?:(?:\x1b\[|\x9b)[0-?]*[ -/]*|(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*|\x1b)\Z"
)

def format_elapsed(seconds: float) -> str:
    """A child's run time as every agent row and card shows it: 30.4s, 1m01s, 1h02m."""

    seconds = round(seconds, 1)
    if seconds >= 3600:
        return f"{int(seconds // 3600)}h{int(seconds // 60) % 60:02d}m"
    if seconds >= 60:
        minutes, remainder = divmod(int(seconds), 60)
        return f"{minutes}m{remainder:02d}s"
    return f"{seconds:.1f}s"


def tool_duration(result: ToolResult | None) -> str | None:
    """A timed tool result's run time (dispatch to result), or None when it is untimed."""

    if result is None or result.started_at is None or result.ended_at is None:
        return None
    elapsed = datetime.fromisoformat(result.ended_at) - datetime.fromisoformat(result.started_at)
    return format_elapsed(max(elapsed.total_seconds(), 0.0))


LANGUAGE_BY_EXTENSION = {
    ".bash": "bash",
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".css": "css",
    ".go": "go",
    ".h": "c",
    ".hpp": "cpp",
    ".html": "html",
    ".ini": "ini",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "jsx",
    ".json": "json",
    ".md": "markdown",
    ".py": "python",
    ".rs": "rust",
    ".sh": "bash",
    ".sql": "sql",
    ".toml": "toml",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".xml": "xml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".zsh": "bash",
}


class BoundedToolOutput(NamedTuple):
    lines: tuple[str, ...]
    total_lines: int | None
    truncated: bool


def scan_tool_output(content: str) -> BoundedToolOutput:
    """Read a bounded prefix of tool output without building line lists."""

    lines: list[str] = []
    start = 0
    scan_end = min(len(content), MAX_TOOL_SCAN_BYTES)
    truncated = False
    while start < len(content) and len(lines) < MAX_TOOL_SCAN_LINES:
        newline = content.find("\n", start, scan_end)
        if newline < 0:
            end = scan_end
            line = content[start:end]
            lines.append(_cut_line(line))
            if end < len(content):
                truncated = True
            start = len(content)
            break
        lines.append(_cut_line(content[start:newline]))
        start = newline + 1
    if start < len(content):
        truncated = True
    return BoundedToolOutput(
        tuple(lines),
        None if truncated else len(lines),
        truncated,
    )


def _cut_line(line: str) -> str:
    line = line.removesuffix("\r")
    if len(line) <= MAX_RESULT + 1:
        return line
    # Drop an escape sequence the cut split, or its tail shows as text.
    return PARTIAL_ESC_RE.sub("", line[: MAX_RESULT + 1])


def infer_language(path: str) -> str:
    """Return the syntax lexer for a path, with text as the safe fallback."""

    return LANGUAGE_BY_EXTENSION.get(PurePath(path).suffix.lower(), "text")


def _cell_prefix(text: str, width: int) -> int:
    cells = 0
    for index, character in enumerate(text):
        step = get_cwidth(character)
        if cells + step > width:
            return max(1, index)
        cells += step
    return len(text)


def _wrap_prefix(text: str, width: int, *, prefer_boundaries: bool) -> int:
    split = _cell_prefix(text, width)
    if not prefer_boundaries:
        return split
    separator = max(text.rfind(mark, 0, split) for mark in "/-_.")
    if separator < 0:
        return split
    split = separator + 1
    while split < len(text) and get_cwidth(text[split]) == 0:
        split += 1
    return split


def _wrap_by_cells(text: str, width: int, *, prefer_boundaries: bool) -> list[str]:
    width = max(1, width)
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        current = ""
        for word in paragraph.split() or [""]:
            piece = f"{current} {word}".strip()
            if get_cwidth(piece) <= width:
                current = piece
                continue
            if current:
                lines.append(current)
            while get_cwidth(word) > width:
                split = _wrap_prefix(word, width, prefer_boundaries=prefer_boundaries)
                lines.append(word[:split])
                word = word[split:]
            current = word
        lines.append(current)
    return lines


def wrap_by_cells(text: str, width: int) -> list[str]:
    """Wrap text by terminal cells, preferring spaces and path separators."""

    return _wrap_by_cells(text, width, prefer_boundaries=True)


def hard_wrap_by_cells(text: str, width: int) -> list[str]:
    """Wrap text by terminal cells without selecting word boundaries."""

    return _wrap_by_cells(text, width, prefer_boundaries=False)
