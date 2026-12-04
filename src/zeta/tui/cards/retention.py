"""Rich card for session retention results."""

from __future__ import annotations

from collections.abc import Mapping

from rich.panel import Panel
from rich.text import Text

from .. import theme


def render_retention_card(projection: Mapping[str, object]) -> Panel:
    mode = str(projection["mode"])
    lines = [f"retention · {mode}", f"days: {projection['days']}"]
    preview_id = projection.get("preview_id")
    if preview_id is not None:
        lines.append(f"preview: {preview_id}")
    lines.append(f"sessions: {projection['count']}")
    byte_count = projection.get("bytes")
    if byte_count:
        lines.append(f"bytes: {byte_count}")
    skips = projection.get("skip_counts")
    if skips:
        lines.extend(f"skipped: {skips[reason]} {reason}" for reason in sorted(skips))
    errors = projection.get("errors")
    if errors:
        lines.extend(f"error: {error}" for error in errors)
    if projection.get("disable_pending"):
        lines.append("disable pending")
    return Panel(
        Text("\n".join(lines)),
        border_style=theme.WARNING if errors else theme.COMMAND,
        style=theme.CARD_BG,
        padding=(0, 1),
        expand=True,
    )
