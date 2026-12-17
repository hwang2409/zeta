"""Pure metadata-only telemetry command parser and overlay card renderer."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ...read_page import InvalidParams
from ...telemetry.viewer import FactDetail, OperationDetail, SessionDetailPage, _parse
from .. import overlay, theme
from ..overlay import FragmentLine
from .shared import wrap_by_cells

CONTENT_WIDTH = 68
MAX_FACT_VALUE_CHARS = 240
TELEMETRY_USAGE = (
    "usage: /telemetry [<operation_id> | --turn <turn_id> | --parent <operation_id>] "
    "[--cursor <cursor>] [--limit 1..100]"
)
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
    params: MappingProxyType[str, str | int]


@dataclass(frozen=True, slots=True)
class TelemetryCommandInput:
    """Frozen input passed from prepare to the off-loop slash worker."""

    home: Path
    scope: TelemetryViewScope
    full_screen: bool
    usage_error: str | None = None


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
) -> tuple[MappingProxyType[str, str | int] | None, str | None]:
    """Parse ``/telemetry`` arguments into canonical ``telemetry_session_detail`` params."""

    tokens = args.split()
    parsed: dict[str, str | int] = {"session_id": root_session_id}
    index = 0
    seen_positional = False
    while index < len(tokens):
        token = tokens[index]
        if token in _OPTION_KEYS:
            key = _OPTION_KEYS[token]
            if seen_positional or key in parsed or index + 1 >= len(tokens):
                return None, TELEMETRY_USAGE
            raw = tokens[index + 1]
            if key == "limit":
                if not _DIGITS.fullmatch(raw):
                    return None, TELEMETRY_USAGE
                parsed[key] = int(raw)
            else:
                parsed[key] = raw
            index += 2
            continue
        if token.startswith("-") or seen_positional or len(parsed) > 1:
            return None, TELEMETRY_USAGE
        parsed["operation_id"] = token
        seen_positional = True
        index += 1
    try:
        _parse(parsed)
    except InvalidParams:
        return None, TELEMETRY_USAGE
    return MappingProxyType(parsed), None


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


def _wrapped_value_lines(
    text: str, *, style: str | None = None, indent: str = "", width: int = CONTENT_WIDTH
) -> list[FragmentLine]:
    limit = max(1, width - len(indent))
    return [
        [overlay.value(f"{indent}{chunk}", style)]
        for chunk in wrap_by_cells(text, limit)
    ]


def _field_lines(name: str, text: str, *, label_width: int = 8) -> list[FragmentLine]:
    wrapped = wrap_by_cells(text, max(1, CONTENT_WIDTH - label_width))
    rows: list[FragmentLine] = [overlay.field(name, wrapped[0], width=label_width)]
    indent = " " * label_width
    for chunk in wrapped[1:]:
        rows.append([overlay.value(f"{indent}{chunk}")])
    return rows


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
        lines.extend(_wrapped_value_lines(CHILD_SCOPE_WARNING, style=theme.WARNING))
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
        lines.extend(_wrapped_value_lines(entry, indent="    "))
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
    lines.extend(_field_lines("start", f"{operation['started_ns']} ns"))
    lines.extend(_field_lines("turn", _turn_label(operation)))
    lines.extend(_field_lines("parent", operation["parent_operation_id"] or "none"))
    lines.extend(
        _field_lines(
            "order", f"{operation['order_state']} (seq {operation['operation_sequence']})"
        )
    )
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
    page: SessionDetailPage, scope: TelemetryViewScope
) -> tuple[FragmentLine, ...]:
    """Render one canonical ``SessionDetailPage`` into precomputed overlay lines."""

    lines = _header_lines(scope)
    if page["owner_state"] == "deleted":
        lines.append([overlay.value("owner: deleted", theme.WARNING)])
        lines.extend(
            _wrapped_value_lines(
                "source session is no longer live; retained operations are unavailable",
                style=theme.DIM,
            )
        )
        lines.extend(
            _wrapped_value_lines(
                "switch to a live session or start a new session to inspect telemetry",
                style=theme.DIM,
            )
        )
        lines.extend(_footer_hint())
        return tuple(lines)

    items = page["items"]
    lines.append(
        [overlay.value(f"as of {page['as_of_sequence']} · {len(items)} operations", theme.DIM)]
    )
    if not items:
        lines.append(overlay.blank())
        lines.append([overlay.value("no retained operations match this query", theme.DIM)])
        lines.extend(
            _wrapped_value_lines(
                "run a turn or broaden /telemetry filters to inspect operations",
                style=theme.DIM,
            )
        )
    else:
        for operation in items:
            lines.extend(_operation_lines(operation))

    next_cursor = page["next_cursor"]
    if next_cursor is not None:
        lines.append(overlay.blank())
        lines.append([overlay.label("next page:")])
        command = continuation_command(scope.params, next_cursor)
        for chunk in _wrap_continuation(command, CONTENT_WIDTH - 2):
            lines.append([overlay.value(f"  {chunk}")])

    lines.extend(_footer_hint())
    return tuple(lines)


def render_telemetry_error(
    headline: str,
    recovery: str,
    scope: TelemetryViewScope,
    *,
    warning: bool = False,
) -> tuple[FragmentLine, ...]:
    """Render one typed telemetry read failure with concise recovery text."""

    lines = _header_lines(scope)
    lines.extend(
        _wrapped_value_lines(headline, style=theme.WARNING if warning else theme.ERROR)
    )
    lines.extend(_wrapped_value_lines(recovery, style=theme.DIM))
    lines.extend(_footer_hint())
    return tuple(lines)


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
    "CONTENT_WIDTH",
    "KEY_HINT",
    "MAX_FACT_VALUE_CHARS",
    "TELEMETRY_USAGE",
    "TelemetryCommandInput",
    "TelemetryCommandOutput",
    "TelemetryViewScope",
    "continuation_command",
    "format_fact_value",
    "parse_telemetry_args",
    "plain_lines_text",
    "render_telemetry_error",
    "render_telemetry_page",
    "short_id",
]
