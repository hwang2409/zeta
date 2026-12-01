"""Compact, bounded model-facing text for a desktop observation."""

from __future__ import annotations

import json
import math
import re

from .backend import AccessibilityCell, AccessibilityNode, AccessibilitySnapshot
from .scaling import ScreenGeometry

MAX_AX_NODES = 300
_MAX_CELLS = 12
_MAX_CELL_TEXT = 40
_MAX_TEXT = 10_000
_HEADER_RESERVE = 120
_ELEMENT_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}:[1-9][0-9]{0,2}")


def valid_element_id(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 40 and _ELEMENT_ID.fullmatch(value) is not None


def _image_bounds(geometry: ScreenGeometry, bounds: list[float]) -> str:
    x, y, width, height = bounds
    xscale = geometry.scale * geometry.image_width / geometry.frame_width
    yscale = geometry.scale * geometry.image_height / geometry.frame_height
    x0 = max(0, math.floor((x - geometry.origin_x) * xscale))
    y0 = max(0, math.floor((y - geometry.origin_y) * yscale))
    x1 = min(geometry.image_width, math.ceil((x + width - geometry.origin_x) * xscale))
    y1 = min(geometry.image_height, math.ceil((y + height - geometry.origin_y) * yscale))
    return f" bounds=[{x0},{y0},{x1 - x0},{y1 - y0}]" if x1 > x0 and y1 > y0 else ""


def _describe_node(node: AccessibilityNode | AccessibilityCell, geometry: ScreenGeometry) -> str:
    role, subrole = node["role"], node.get("subrole")
    secure = "AXSecureTextField" in (role, subrole)
    line = (f"{node['id']} " if "id" in node else "") + role + (f"/{subrole}" if subrole else "")
    if not secure:
        for key in ("label", "value"):
            if isinstance(value := node.get(key), str) and value:
                line += f" {key}=" + json.dumps(value[:120], ensure_ascii=False)
    if node.get("enabled") is False:
        line += " disabled"
    if node.get("focused") is True:
        line += " focused"
    if bounds := node.get("bounds"):
        line += _image_bounds(geometry, bounds)
    return line


def _describe_cell(cell: object, geometry: ScreenGeometry) -> str:
    """One cell as ``[<control>] text``; anything the helper sent malformed renders as an empty cell."""

    if not isinstance(cell, dict):
        return ""
    parts = []
    if isinstance(cell.get("role"), str):
        control = {key: value for key, value in cell.items() if key != "id" or valid_element_id(value)}
        parts.append(f"[{_describe_node(control, geometry)}]")
    if isinstance(text := cell.get("text"), str) and (text := " ".join(text.split())[:_MAX_CELL_TEXT]):
        parts.append(text.replace("|", "\\|"))
    return " ".join(parts)


def _describe_row(node: AccessibilityNode, geometry: ScreenGeometry) -> str:
    line = _describe_node(node, geometry)
    if isinstance(cells := node.get("cells"), list):
        line += "".join(f" | {_describe_cell(cell, geometry)}" for cell in cells[:_MAX_CELLS])
    return line


def describe_snapshot(
    snapshot: AccessibilitySnapshot, geometry: ScreenGeometry, *, text_budget: int,
) -> tuple[str, int, bool]:
    budget = min(_MAX_TEXT, text_budget)
    partial = snapshot.partial or len(snapshot.nodes) > MAX_AX_NODES
    lines: list[str] = []
    rows = 0
    size = 0
    # A table row is one line, so the budget drops whole rows.
    for node in snapshot.nodes[:MAX_AX_NODES]:
        line = _describe_row(node, geometry)
        size += len(line.encode("utf-8")) + 1
        if size + _HEADER_RESERVE > budget:
            partial = True
            break
        lines.append(line)
        rows += "cells" in node
    title = f"AX snapshot: {len(lines)} elements"
    if not snapshot.has_window:
        title += "; no focused window"
    if partial:
        title += " (partial)"
        if rows:
            title += f"; table rows 1-{rows} shown"
    if lines:
        title += "; bounds=[x,y,width,height] in screenshot pixels"
    return "\n".join([title[:budget], *lines]), len(lines), partial


def text_budget(max_output_chars: int) -> int:
    """UTF-8 bytes of document text one read may return without spilling to disk."""

    return max(0, min(_MAX_TEXT, max_output_chars) - 2 * _HEADER_RESERVE)


def describe_text(value: str, start_line: int, budget: int) -> tuple[str, str, list[int], bool]:
    """Return a header, the verbatim window of whole lines from ``start_line``, [start, end, total], and completeness.

    The window holds at most ``budget`` UTF-8 bytes. A single longer line is cut at a scalar boundary,
    and the next read continues with the following line.
    """

    parts = value.split("\n")
    lines = [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    total = len(lines)
    if not 1 <= start_line <= max(total, 1):
        raise ValueError(f"start_line {start_line} is past the last line ({total})")
    if not total:
        return "read_text: the element text is empty", "", [0, 0, 0], True
    window: list[str] = []
    size = 0
    for line in lines[start_line - 1:]:
        size += len(line.encode("utf-8"))
        if size > budget:
            break
        window.append(line)
    end = start_line - 1 + len(window)
    cut = None
    if not window:
        encoded = lines[start_line - 1].encode("utf-8")
        window = [encoded[:budget].decode("utf-8", "ignore")]
        end = start_line
        cut = (len(window[0].encode("utf-8")), len(encoded))
    complete = start_line == 1 and end == total and cut is None
    span = f"line {start_line}" if start_line == end else f"lines {start_line}-{end}"
    header = f"read_text {span} of {total}, {len(value):,} chars total"
    if cut is not None:
        header += f"; line {start_line} truncated at {cut[0]:,} of {cut[1]:,} bytes"
    elif end == total:
        header += ", ends with newline" if value.endswith("\n") else ", no final newline"
    if not complete:
        header += " (partial)"
        if end < total:
            header += f"; continue with start_line={end + 1}"
    return header, "".join(window), [start_line, end, total], complete
