"""Pure output shaping for process tools."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ...protocol import TOOL_OUTPUT_MAX_BYTES


def command_headline(command: str, limit: int = 80) -> str:
    headline = " ".join(command.split())
    if len(headline) <= limit:
        return headline
    return headline[: max(0, limit - 3)] + "..."


def task_exit_headline(task_id: str, exit_code: int | None, command: str, note: str) -> str:
    text = f"background task {task_id} exited ({exit_code}): {command_headline(command)}"
    return f"{text}; {note}" if note else text


def output_tail(output: bytearray | None) -> str:
    if not output:
        return ""
    return "\n".join(bytes(output)[-2_048:].decode(errors="replace").splitlines()[-20:])


COMPLETION_GUIDANCE = (
    "Completion wakes you automatically. Do other work or end your turn; "
    "do not poll or sleep to wait."
)


class OutputBudgetError(ValueError):
    """A page cannot fit a complete token and its required metadata."""


def _utf8_tokens(data: bytes, *, live_tail: bool) -> Iterator[tuple[int, str, int]]:
    """Yield raw endpoints, scalars and rendered byte widths, including replacements."""
    pos = 0
    while pos < len(data):
        first = data[pos]
        if first < 128:
            pos += 1
            yield pos, chr(first), 1
            continue
        width = 2 if first < 0xE0 else 3 if first < 0xF0 else 4
        token = data[pos : pos + width]
        try:
            text = token.decode()
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data" and live_tail:
                return
            pos += exc.end
            yield pos, "�", 3
        else:
            pos += width
            yield pos, text, width


@dataclass(frozen=True, slots=True)
class OutputPage:
    content: str
    result: dict[str, Any]


def fit_output_page(
    data: bytes, *, task_id: str, start: int, total: int, running: bool,
    exit_code: int | None, note: str | None, raw_limit: int, text_budget: int | None,
) -> OutputPage:
    """Select one raw prefix whose rendered result survives all downstream caps."""
    wire = TOOL_OUTPUT_MAX_BYTES
    location = f"task-output://{task_id}"
    status = f"running: {running}\nexit_code: {exit_code}\n"

    def header(cursor: int) -> str:
        return f"task_id: {task_id}\ncursor: {cursor}\n{status}"

    def footer(cursor: int, remaining: int) -> str:
        return (
            "\nhas_more: true\n"
            f"next_cursor: {cursor}\n"
            f"total_bytes: {total}\n"
            f"remaining_bytes: {remaining}\n"
            f"output_location: {location}\n"
            f"retrieve with task_output (since={cursor}); do not use read"
        )

    # Endpoint digits occur once in the header and twice more in the footer.
    header_ch, header_bytes = len(header(0)) - 1, len(header(0).encode()) - 1
    footer_ch, footer_bytes = len(footer(0, 0)) - 3, len(footer(0, 0).encode()) - 3
    chars: list[str] = []
    shown_bytes = 0
    selected = consumed = 0
    live_tail = running and start + len(data) == total
    offered = False
    for end, token, width in _utf8_tokens(data, live_tail=live_tail):
        offered = True
        if end > raw_limit:
            break
        shown_bytes += width
        chars.append(token)
        cursor = start + end
        left = total - cursor
        digits = len(str(cursor))
        overhead_chars, overhead_bytes = header_ch + digits, header_bytes + digits
        if left:
            extra = 2 * digits + len(str(left))
            overhead_chars += footer_ch + extra
            overhead_bytes += footer_bytes + extra
        if shown_bytes + overhead_bytes <= wire and (
            text_budget is None or len(chars) + overhead_chars <= text_budget
        ):
            consumed, selected = end, len(chars)
        # A later EOF page can fit without a continuation footer, so only
        # stop early once even the shorter form would overflow.
        if shown_bytes + header_bytes + digits > wire or (
            text_budget is not None and len(chars) + header_ch + digits > text_budget
        ):
            break
    output = "".join(chars[:selected])
    cursor = start + consumed
    left = total - cursor
    # Incomplete live tails have no complete token yet. Do not suggest polling
    # the same cursor, but retain accounting for their pending raw bytes.
    no_new = running and not offered
    if not selected and left and not no_new:
        raise OutputBudgetError("task_output budget too small for a complete page")
    prefix = header(cursor)
    suffix = f"\nNo new output. {COMPLETION_GUIDANCE}" if no_new else footer(cursor, left) if left else ""
    extra_text = len(prefix) + len(suffix)
    extra_bytes = len(prefix.encode()) + len(suffix.encode())
    if extra_bytes > wire or (text_budget is not None and extra_text > text_budget):
        raise OutputBudgetError("task_output budget too small for status")
    if note is not None:
        note_bytes = wire if output else wire - extra_bytes
        if not output and text_budget is not None:
            note = note[:text_budget - extra_text]
        note = note.encode()[:note_bytes].decode(errors="ignore")
    result = {
        "task_id": task_id, "output": output, "cursor": cursor, "running": running,
        "exit_code": exit_code, "has_more": left > 0, "total_bytes": total,
        "remaining_bytes": left, "output_location": location,
    }
    if note is not None:
        result["note"] = note
    if no_new:
        result["no_new_output"] = True
    content = prefix + (output or note or "")
    return OutputPage((content.rstrip() if no_new else content) + suffix, result)
