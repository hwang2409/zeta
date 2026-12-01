"""Compact, bounded model-facing text for a desktop observation."""

from __future__ import annotations

import json
import math
import re

from .backend import AccessibilityNode, AccessibilitySnapshot
from .scaling import ScreenGeometry

MAX_AX_NODES = 300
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


def _describe_node(node: AccessibilityNode, geometry: ScreenGeometry) -> str:
    role, subrole = node["role"], node.get("subrole")
    secure = "AXSecureTextField" in (role, subrole)
    line = f"{node['id']} {role}" + (f"/{subrole}" if subrole else "")
    if not secure:
        for key in ("label", "value"):
            if value := node.get(key):
                line += f" {key}=" + json.dumps(value[:120], ensure_ascii=False)
    if node.get("enabled") is False:
        line += " disabled"
    if node.get("focused") is True:
        line += " focused"
    if bounds := node.get("bounds"):
        line += _image_bounds(geometry, bounds)
    return line


def describe_snapshot(
    snapshot: AccessibilitySnapshot, geometry: ScreenGeometry, *, text_budget: int,
) -> tuple[str, int, bool]:
    budget = min(_MAX_TEXT, text_budget)
    partial = snapshot.partial or len(snapshot.nodes) > MAX_AX_NODES
    lines: list[str] = []
    size = 0
    for node in snapshot.nodes[:MAX_AX_NODES]:
        line = _describe_node(node, geometry)
        size += len(line.encode("utf-8")) + 1
        if size + _HEADER_RESERVE > budget:
            partial = True
            break
        lines.append(line)
    title = f"AX snapshot: {len(lines)} elements"
    if not snapshot.has_window:
        title += "; no focused window"
    if partial:
        title += " (partial)"
    if lines:
        title += "; bounds=[x,y,width,height] in screenshot pixels"
    return "\n".join([title[:budget], *lines]), len(lines), partial
