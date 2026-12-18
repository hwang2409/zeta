"""Pure ``/telemetry evidence`` card: one operation's evidence states, loss, and continuation."""

from __future__ import annotations

from collections.abc import Mapping

from ...telemetry.viewer.evidence import EvidenceItem, EvidencePage
from .. import overlay, theme
from ..overlay import FragmentLine
from .telemetry import (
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
    lines.extend(_item_line(item) for item in items)
    if page["next_cursor"] is not None:
        lines.extend([overlay.blank(), [overlay.label("next page:")]])
        indent = "  " if width > 2 else ""
        for chunk in _wrap_continuation(continuation_command(scope.params, page["next_cursor"]), width - len(indent)):
            lines.append([overlay.value(f"{indent}{chunk}")])
    lines.extend(_footer_hint())
    return _wrap_lines(lines, width)
