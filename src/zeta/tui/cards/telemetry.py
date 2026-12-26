"""Pure ``/telemetry`` command parser and the scalar detail overlay card renderer."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from prompt_toolkit.utils import get_cwidth

from ...read_page import InvalidParams
from ...telemetry.viewer import FactDetail, OperationDetail, SessionDetailPage, _parse
from ...telemetry.viewer.evidence import parse_content, parse_evidence
from .. import overlay, theme
from ..overlay import FragmentLine

MAX_FACT_VALUE_CHARS = 240
TELEMETRY_USAGE = (
    "usage: /telemetry [<operation_id> | --turn <turn_id> | --parent <operation_id>] "
    "[--cursor <cursor>] [--limit 1..100] | /telemetry evidence <operation_id> "
    "[--cursor <cursor>] [--limit 1..100] | /telemetry content <operation_id> <relation> <series_id> "
    "[--unit N] [--offset N] [--limit 1024..262144]"
)
DETAIL_METHOD = "telemetry_session_detail"
EVIDENCE_METHOD = "telemetry_operation_evidence"
CONTENT_METHOD = "telemetry_content"
# The overlay reads smaller slices than serve's default so a content card stays fast to wrap and paint.
TUI_CONTENT_LIMIT = 16_384
CHILD_SCOPE_WARNING = (
    "view context: child; source scope includes root and child operations"
)
KEY_HINT = "esc close · ↑/↓ scroll · pgup/pgdn page · home/end"

_DIGITS = re.compile(r"[0-9]+")
_OPTION_KEYS = {
    "--turn": "turn_id",
    "--parent": "parent_operation_id",
    "--cursor": "cursor",
    "--limit": "limit",
}
_EVIDENCE_OPTION_KEYS = {"--cursor": "cursor", "--limit": "limit"}
_CONTENT_OPTION_KEYS = {"--unit": "unit", "--offset": "offset", "--limit": "limit"}
_INTEGER_OPTIONS = {"limit", "unit", "offset"}
_NAMED_FACT_SECTIONS: tuple[tuple[str, str], ...] = (
    ("decisions", "decision"),
    ("phases", "phase"),
    ("versions", "version"),
    ("links", "link"),
)
_NAMED_FACT_KINDS = frozenset(kind for _, kind in _NAMED_FACT_SECTIONS)


@dataclass(frozen=True, slots=True)
class TelemetryViewScope:
    """Immutable viewed-session scope and canonical query captured on-loop."""

    root_session_id: str
    viewed_path: Path
    child_view_active: bool
    view_generation: int
    method: str
    params: MappingProxyType[str, str | int]


@dataclass(frozen=True, slots=True)
class TelemetryCommandOutput:
    """Worker-computed overlay lines and plain fallback tagged with the captured scope."""

    scope: TelemetryViewScope
    full_screen: bool
    usage_error: str | None = None
    lines: tuple[FragmentLine, ...] = ()
    plain_text: str = ""


def short_id(identifier: str) -> str:
    return identifier[:8]


def parse_telemetry_args(
    args: str, root_session_id: str
) -> tuple[tuple[str, MappingProxyType[str, str | int]] | None, str | None]:
    """Parse ``/telemetry`` arguments into a serve method and its canonical params."""

    parsed: dict[str, str | int] = {"session_id": root_session_id}
    tokens = args.split()
    try:
        if tokens[:1] == ["evidence"]:
            if len(tokens) < 2 or tokens[1].startswith("-"):
                raise InvalidParams("missing operation id")
            parsed["operation_id"] = tokens[1]
            parsed.update(_parse_option_pairs(tokens[2:], _EVIDENCE_OPTION_KEYS))
            parse_evidence(parsed)
            return (EVIDENCE_METHOD, MappingProxyType(parsed)), None
        if tokens[:1] == ["content"]:
            if len(tokens) < 4 or any(token.startswith("-") for token in tokens[1:4]):
                raise InvalidParams("missing content reference")
            parsed.update(operation_id=tokens[1], relation=tokens[2], series_id=tokens[3])
            parsed.update(_parse_option_pairs(tokens[4:], _CONTENT_OPTION_KEYS))
            parsed.setdefault("limit", TUI_CONTENT_LIMIT)
            parse_content(parsed)
            return (CONTENT_METHOD, MappingProxyType(parsed)), None
        if len(tokens) == 1 and not tokens[0].startswith("-"):
            parsed["operation_id"] = tokens[0]
        else:
            parsed.update(_parse_option_pairs(tokens, _OPTION_KEYS))
        _parse(parsed)
    except InvalidParams:
        return None, TELEMETRY_USAGE
    return (DETAIL_METHOD, MappingProxyType(parsed)), None


def _parse_option_pairs(tokens: Sequence[str], options: Mapping[str, str]) -> dict[str, str | int]:
    parsed: dict[str, str | int] = {}
    if len(tokens) % 2:
        raise InvalidParams("missing telemetry option value")
    for option, raw in zip(tokens[::2], tokens[1::2], strict=True):
        key = options.get(option)
        if key is None or key in parsed:
            raise InvalidParams("unknown or repeated telemetry option")
        if key in _INTEGER_OPTIONS:
            if not _DIGITS.fullmatch(raw):
                raise InvalidParams("invalid telemetry number")
            parsed[key] = int(raw)
        else:
            parsed[key] = raw
    return parsed


def evidence_command(operation_id: str) -> str:
    return f"/telemetry evidence {operation_id}"


def continuation_command(params: Mapping[str, object], next_cursor: str) -> str:
    """Build the exact ``/telemetry`` command to fetch the next page."""

    parts = ["/telemetry"]
    if "turn_id" in params:
        parts.extend(("--turn", str(params["turn_id"])))
    elif "parent_operation_id" in params:
        parts.extend(("--parent", str(params["parent_operation_id"])))
    parts.extend(("--cursor", next_cursor))
    if "limit" in params:
        parts.extend(("--limit", str(params["limit"])))
    return " ".join(parts)


def format_fact_value(value: Mapping[str, object]) -> str:
    """Format a scalar fact payload deterministically and boundedly."""

    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if len(raw) > MAX_FACT_VALUE_CHARS:
        return raw[: MAX_FACT_VALUE_CHARS - 1] + "…"
    return raw


def _completeness_style(completeness: str) -> str:
    return {
        "complete": theme.SUCCESS,
        "open": theme.ACCENT,
        "telemetry_loss": theme.WARNING,
        "process_loss": theme.ERROR,
    }.get(completeness, theme.BODY)


def _wrap_line(line: FragmentLine, width: int) -> Iterator[FragmentLine]:
    """Wrap one styled row by terminal cells without changing its text."""

    if not line or line == overlay.rule():
        yield line
        return
    row: FragmentLine = []
    cells = 0
    for style, text, *_ in line:
        start = 0
        for index, char in enumerate(text):
            size = max(0, get_cwidth(char))
            if cells and cells + size > width:
                if start < index:
                    row.append((style, text[start:index]))
                yield row
                row = []
                start = index
                cells = 0
            cells += size
        if start < len(text):
            row.append((style, text[start:]))
    yield row


def _wrap_lines(lines: list[FragmentLine], width: int) -> tuple[FragmentLine, ...]:
    return tuple(row for line in lines for row in _wrap_line(line, width))


def _turn_label(operation: OperationDetail) -> str:
    turn_id = operation["turn_id"]
    turn_number = operation["turn_number"]
    if turn_id is not None and turn_number is not None:
        return f"{turn_id} (#{turn_number})"
    if turn_id is not None:
        return turn_id
    if turn_number is not None:
        return f"#{turn_number}"
    return "none"


def _header_lines(scope: TelemetryViewScope) -> list[FragmentLine]:
    lines: list[FragmentLine] = [
        overlay.title(f"telemetry · source root {short_id(scope.root_session_id)}"),
        overlay.rule(),
    ]
    if scope.child_view_active:
        lines.append([overlay.value(CHILD_SCOPE_WARNING, theme.WARNING)])
    return lines


def _footer_hint() -> list[FragmentLine]:
    return [overlay.rule(), overlay.hint(KEY_HINT)]


def _fact_section_lines(
    heading: str, facts: Sequence[FactDetail], *, include_kind: bool
) -> list[FragmentLine]:
    lines: list[FragmentLine] = [[overlay.label(f"  {heading}:")]]
    for fact in facts:
        label = f"{fact['kind']}:{fact['subtype']}" if include_kind else fact["subtype"]
        entry = (
            f"#{fact['ordinal']} {label} (+{fact['offset_ns']}ns) "
            f"{format_fact_value(fact['value'])}"
        )
        lines.append([overlay.value(f"    {entry}")])
    return lines


def _operation_lines(operation: OperationDetail) -> list[FragmentLine]:
    terminal = operation["terminal_kind"] or "none"
    completeness = operation["fact_completeness"]
    lines: list[FragmentLine] = [
        overlay.blank(),
        [
            overlay.value(
                f"{operation['operation_kind']} {short_id(operation['operation_id'])}",
                f"bold {theme.BODY}",
            ),
            overlay.value(f" · terminal {terminal} · ", theme.DIM),
            overlay.value(completeness, _completeness_style(completeness)),
        ],
    ]
    lines.extend([
        overlay.field("start", f"{operation['started_ns']} ns", width=8),
        overlay.field("turn", _turn_label(operation), width=8),
        overlay.field("parent", operation["parent_operation_id"] or "none", width=8),
        overlay.field(
            "order", f"{operation['order_state']} (seq {operation['operation_sequence']})",
            width=8,
        ),
    ])
    facts = operation["facts"]
    emitted_section = False
    for heading, kind in _NAMED_FACT_SECTIONS:
        grouped = [fact for fact in facts if fact["kind"] == kind]
        if grouped:
            lines.extend(_fact_section_lines(heading, grouped, include_kind=False))
            emitted_section = True
    remaining = [fact for fact in facts if fact["kind"] not in _NAMED_FACT_KINDS]
    if remaining:
        lines.extend(_fact_section_lines("other facts", remaining, include_kind=True))
        emitted_section = True
    if not emitted_section:
        lines.append([overlay.label("  facts: "), overlay.value("none", theme.DIM)])
    return lines


def _wrap_continuation(command: str, width: int) -> list[str]:
    """Slice a single-spaced command across lines without losing spaces at line breaks."""

    width = max(1, width)
    chunks: list[str] = []
    index = 0
    total = len(command)
    while index < total:
        end = min(total, index + width)
        if end < total:
            candidate = end
            while candidate > index and (
                command[candidate - 1] == " " or command[candidate] == " "
            ):
                candidate -= 1
            if candidate > index:
                end = candidate
        chunks.append(command[index:end])
        index = end
    return chunks


def render_telemetry_page(
    page: SessionDetailPage, scope: TelemetryViewScope, *, width: int,
) -> tuple[FragmentLine, ...]:
    """Render one canonical ``SessionDetailPage`` into precomputed overlay lines."""

    lines = _header_lines(scope)
    if page["owner_state"] == "deleted":
        lines.extend([
            [overlay.value("owner: deleted", theme.WARNING)],
            [overlay.value("source session is no longer live; retained operations are unavailable", theme.DIM)],
            [overlay.value("switch to a live session or start a new session to inspect telemetry", theme.DIM)],
            *_footer_hint(),
        ])
        return _wrap_lines(lines, width)

    items = page["items"]
    lines.append(
        [overlay.value(f"as of {page['as_of_sequence']} · {len(items)} operations", theme.DIM)]
    )
    if not items:
        lines.extend([
            overlay.blank(),
            [overlay.value("no retained operations match this query", theme.DIM)],
            [overlay.value("run a turn or broaden /telemetry filters to inspect operations", theme.DIM)],
        ])
    else:
        for operation in items:
            lines.extend(_operation_lines(operation))
        if "operation_id" in scope.params:
            lines.append([overlay.label("  evidence: "), overlay.value(evidence_command(items[0]["operation_id"]))])

    next_cursor = page["next_cursor"]
    if next_cursor is not None:
        lines.append(overlay.blank())
        lines.append([overlay.label("next page:")])
        command = continuation_command(scope.params, next_cursor)
        indent = "  " if width > 2 else ""
        for chunk in _wrap_continuation(command, width - len(indent)):
            lines.append([overlay.value(f"{indent}{chunk}")])

    lines.extend(_footer_hint())
    return _wrap_lines(lines, width)


def render_telemetry_error(
    headline: str,
    recovery: str,
    scope: TelemetryViewScope,
    *,
    width: int,
    warning: bool = False,
) -> tuple[FragmentLine, ...]:
    """Render one typed telemetry read failure with concise recovery text."""

    return _wrap_lines([
        *_header_lines(scope),
        [overlay.value(headline, theme.WARNING if warning else theme.ERROR)],
        [overlay.value(recovery, theme.DIM)],
        *_footer_hint(),
    ], width)


def plain_lines_text(lines: Sequence[FragmentLine]) -> str:
    """Convert precomputed overlay lines to plain text for non-full-screen output."""

    rendered: list[str] = []
    for line in lines:
        if len(line) == 1 and line[0][1] == overlay._RULE_MARK:
            continue
        rendered.append("".join(fragment[1] for fragment in line))
    return "\n".join(rendered)


__all__ = [
    "CHILD_SCOPE_WARNING",
    "KEY_HINT",
    "MAX_FACT_VALUE_CHARS",
    "TELEMETRY_USAGE",
    "TelemetryCommandOutput",
    "TelemetryViewScope",
    "continuation_command",
    "evidence_command",
    "format_fact_value",
    "parse_telemetry_args",
    "plain_lines_text",
    "render_telemetry_error",
    "render_telemetry_page",
    "short_id",
]
