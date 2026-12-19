"""Pure ``/telemetry evidence`` and ``/telemetry content`` cards: evidence states, loss, and paged content."""

from __future__ import annotations

from collections.abc import Mapping

from ...telemetry.viewer.evidence import ContentChunk, EvidenceItem, EvidencePage
from .. import overlay, theme
from ..overlay import FragmentLine
from .telemetry import (
    TUI_CONTENT_LIMIT,
    TelemetryViewScope,
    _footer_hint,
    _header_lines,
    _wrap_continuation,
    _wrap_lines,
    evidence_command,
    short_id,
)

RECLAIM_WARNING = "reclaim may have removed evidence: the soft cap reclaimed content of this period"
COVERAGE_NOTE = "recorded before join identity: only request and output are listed"


def _state_style(state: str) -> str:
    if state == "complete":
        return theme.SUCCESS
    if state in ("open", "pending"):  # capture may still arrive: not loss
        return theme.ACCENT
    if state in ("process_lost", "kind_conflict"):
        return theme.ERROR
    return theme.WARNING


def _item_line(item: EvidenceItem) -> FragmentLine:
    parts = [f"terminal {item['terminal'] or 'none'}", f"units {item['units']}"]
    if item["reason"] is not None:
        parts.insert(1, f"reason {item['reason']}")
    line: FragmentLine = [
        overlay.value(f"  {item['relation']:<13} {short_id(item['series_id'])} ", theme.BODY),
        overlay.value(item["state"], _state_style(item["state"])),
        overlay.value(" · " + " · ".join(parts), theme.DIM),
    ]
    if item["reclaim_may_affect"]:
        line.append(overlay.value(" · reclaim may affect", theme.WARNING))
    return line


def continuation_command(params: Mapping[str, object], next_cursor: str) -> str:
    parts = [evidence_command(str(params["operation_id"])), "--cursor", next_cursor]
    if "limit" in params:
        parts.extend(("--limit", str(params["limit"])))
    return " ".join(parts)


def content_command(operation_id: str, relation: str, series_id: str, *, unit: int = 0, offset: int = 0,
                    limit: object = TUI_CONTENT_LIMIT) -> str:
    """The exact ``/telemetry content`` command for one slice; defaults are left out to keep it short."""
    parts = ["/telemetry content", operation_id, relation, series_id]
    for option, value, default in (("--unit", unit, 0), ("--offset", offset, 0), ("--limit", limit, TUI_CONTENT_LIMIT)):
        if value != default:
            parts.extend((option, str(value)))
    return " ".join(parts)


def _command_lines(label: str | None, command: str, width: int, indent: str) -> list[FragmentLine]:
    """A copyable command, sliced across rows without losing its spaces."""
    indent = indent if width > len(indent) else ""
    lines: list[FragmentLine] = [] if label is None else [overlay.blank(), [overlay.label(label)]]
    lines.extend([overlay.value(f"{indent}{chunk}")] for chunk in _wrap_continuation(command, width - len(indent)))
    return lines


def render_evidence_page(page: EvidencePage, scope: TelemetryViewScope, *, width: int) -> tuple[FragmentLine, ...]:
    """Render one ``telemetry_operation_evidence.v1`` page into precomputed overlay lines."""

    lines = _header_lines(scope)
    if page["owner_state"] == "deleted":
        lines.extend([
            [overlay.value("owner: deleted", theme.WARNING)],
            [overlay.value("source session is no longer live; its evidence is unavailable", theme.DIM)],
            *_footer_hint(),
        ])
        return _wrap_lines(lines, width)
    lines.append([
        overlay.value(f"evidence · {page['operation_kind']} {short_id(page['operation_id'])}", f"bold {theme.BODY}"),
        overlay.value(f" · {page['join_coverage']}", theme.DIM),
    ])
    runs = {item["child_run_id"] for item in page["items"]} - {None}
    if runs:  # every series of a child operation belongs to its one linked run
        lines.append([overlay.label("run "), overlay.value(", ".join(sorted(runs)))])
    if page["join_coverage"] == "before_join_identity":
        lines.append([overlay.value(COVERAGE_NOTE, theme.DIM)])
    if page["reclaim_may_affect"]:
        lines.append([overlay.value(RECLAIM_WARNING, theme.WARNING)])
    items = [*page["primary"], *page["items"]]
    lines.append(overlay.blank())
    if not items:
        lines.append([overlay.value("no evidence relation is stored or expected for this operation", theme.DIM)])
    for item in items:
        lines.append(_item_line(item))
        if item["units"] > 0:  # readable: the full command keeps every id copyable
            lines.extend(_command_lines(None, content_command(page["operation_id"], item["relation"], item["series_id"]),
                                        width, "    "))
    if page["next_cursor"] is not None:
        lines.extend(_command_lines("next page:", continuation_command(scope.params, page["next_cursor"]), width, "  "))
    lines.extend(_footer_hint())
    return _wrap_lines(lines, width)


_CONTENT_STATE = {
    "available": theme.SUCCESS,
    "missing": theme.WARNING,
    "corrupt": theme.ERROR,
}
_CONTENT_NOTE = {
    "missing": "the stored unit is gone: reclaimed or deleted after it was listed",
    "corrupt": "the stored unit failed its integrity check; no text is shown",
}


def render_content_chunk(chunk: ContentChunk, scope: TelemetryViewScope, *, width: int) -> tuple[FragmentLine, ...]:
    """Render one ``telemetry_content.v1`` slice: header, the redacted canonical text, and the next command."""

    lines = _header_lines(scope)
    if chunk["owner_state"] == "deleted":
        lines.extend([
            [overlay.value("owner: deleted", theme.WARNING)],
            [overlay.value("source session is no longer live; its content is unavailable", theme.DIM)],
            *_footer_hint(),
        ])
        return _wrap_lines(lines, width)
    unit, units, state = chunk["unit"], chunk["units"], chunk["state"]
    header: FragmentLine = [
        overlay.value(f"content · {chunk['relation']} {short_id(chunk['series_id'])}", f"bold {theme.BODY}"),
        overlay.value(f" · unit {unit + 1} of {units} · ", theme.DIM),
        overlay.value(state, _CONTENT_STATE.get(state, theme.WARNING)),
    ]
    lines.append(header)
    text, total, next_offset = chunk["text"], chunk["total_bytes"], chunk["next_offset"]
    if text is None:
        lines.append([overlay.value(_CONTENT_NOTE.get(state, state), theme.DIM)])
    else:
        end = total if next_offset is None else next_offset
        lines.append([overlay.value(f"bytes {chunk['offset']}..{end} of {total} · redacted canonical v2", theme.DIM)])
        lines.append(overlay.blank())
        lines.append([overlay.value(text, theme.BODY)])
    reference = (chunk["operation_id"], chunk["relation"], chunk["series_id"])
    limit = scope.params.get("limit", TUI_CONTENT_LIMIT)
    if next_offset is not None:
        lines.extend(_command_lines("next slice:", content_command(*reference, unit=unit, offset=next_offset, limit=limit),
                                    width, "  "))
    elif units is not None and unit + 1 < units:
        lines.extend(_command_lines("next unit:", content_command(*reference, unit=unit + 1, limit=limit), width, "  "))
    lines.extend(_footer_hint())
    return _wrap_lines(lines, width)
