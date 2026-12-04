"""Shared bounded helpers for TUI cards."""

from __future__ import annotations

from pathlib import PurePath
from typing import NamedTuple

from prompt_toolkit.utils import get_cwidth

MAX_RESULT = 180
MAX_CARD_LINES = 15
MAX_CARD_COLUMNS = 240
MAX_TOOL_SCAN_LINES = MAX_CARD_LINES * 4
MAX_TOOL_SCAN_BYTES = 64 * 1024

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
    append = lines.append
    find = content.find
    content_len = len(content)
    start = 0
    scan_end = min(content_len, MAX_TOOL_SCAN_BYTES)
    max_slice = MAX_RESULT + 1
    truncated = False
    while start < content_len and len(lines) < MAX_TOOL_SCAN_LINES:
        newline = find("\n", start, scan_end)
        if newline < 0:
            end = scan_end
            line_end = end - 1 if end > start and content[end - 1] == "\r" else end
            append(content[start : min(line_end, start + max_slice)])
            if end < content_len:
                truncated = True
            start = content_len
            break
        line_end = (
            newline - 1 if newline > start and content[newline - 1] == "\r" else newline
        )
        append(content[start : min(line_end, start + max_slice)])
        start = newline + 1
    if start < content_len:
        truncated = True
    return BoundedToolOutput(
        tuple(lines),
        None if truncated else len(lines),
        truncated,
    )


def infer_language(path: str) -> str:
    """Return the syntax lexer for a path, with text as the safe fallback."""

    if "\\" not in path:
        name = path.rstrip("/").rsplit("/", 1)[-1]
        dot = name.rfind(".")
        if 0 < dot < len(name) - 1:
            return LANGUAGE_BY_EXTENSION.get(name[dot:].lower(), "text")
        return "text"
    return LANGUAGE_BY_EXTENSION.get(PurePath(path).suffix.lower(), "text")


def _cell_prefix(text: str, width: int) -> int:
    if text.isascii() and text.isprintable():
        return min(len(text), max(1, width))
    cells = 0
    for index, character in enumerate(text):
        step = get_cwidth(character)
        if cells + step > width:
            return max(1, index)
        cells += step
    return len(text)


def _wrap_prefix(
    text: str,
    width: int,
    *,
    prefer_boundaries: bool,
    ascii_printable: bool = False,
) -> int:
    split = min(len(text), width) if ascii_printable else _cell_prefix(text, width)
    if not prefer_boundaries:
        return split
    separator = max(
        text.rfind("/", 0, split),
        text.rfind("-", 0, split),
        text.rfind("_", 0, split),
        text.rfind(".", 0, split),
    )
    if separator < 0:
        return split
    split = separator + 1
    if not ascii_printable:
        while split < len(text) and get_cwidth(text[split]) == 0:
            split += 1
    return split


def _wrap_by_cells(text: str, width: int, *, prefer_boundaries: bool) -> list[str]:
    width = max(1, width)
    lines: list[str] = []
    append = lines.append
    for paragraph in text.splitlines() or [""]:
        ascii_printable = paragraph.isascii() and paragraph.isprintable()
        current = ""
        current_width = 0
        for word in paragraph.split() or [""]:
            word_width = len(word) if ascii_printable else get_cwidth(word)
            if not current:
                if word_width <= width:
                    current = word
                    current_width = word_width
                    continue
            elif current_width + 1 + word_width <= width:
                current = f"{current} {word}"
                current_width += 1 + word_width
                continue
            else:
                append(current)
            while word_width > width:
                split = _wrap_prefix(
                    word,
                    width,
                    prefer_boundaries=prefer_boundaries,
                    ascii_printable=ascii_printable,
                )
                append(word[:split])
                word = word[split:]
                word_width = len(word) if ascii_printable else get_cwidth(word)
            current = word
            current_width = word_width
        append(current)
    return lines


def wrap_by_cells(text: str, width: int) -> list[str]:
    """Wrap text by terminal cells, preferring spaces and path separators."""

    return _wrap_by_cells(text, width, prefer_boundaries=True)


def hard_wrap_by_cells(text: str, width: int) -> list[str]:
    """Wrap text by terminal cells without selecting word boundaries."""

    return _wrap_by_cells(text, width, prefer_boundaries=False)
