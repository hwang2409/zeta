"""``/usage``: retained token usage for the viewed session, or the local home with ``fleet``.

The query and its formatting run on the slash lock's off-loop reader. The panel
reuses the scrollable ``/telemetry`` overlay: it opens on a loading line at once,
and a late result is dropped when the panel was dismissed, replaced, or the
viewed session changed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

from ...cli.usage import (
    USAGE_GROUPS,
    UsageArgs,
    parse_since,
    parse_usage_args,
    render_usage,
    short_handle,
    usage_payload,
)
from ...cli.usage_query import query_usage
from ...core.session import env_home
from .. import overlay, theme
from ..composer import FullScreenPromptSession
from ..layout import STATUS_CARD_MAX_WIDTH, status_card_frame_limit
from ..overlay import FragmentLine
from .telemetry_panel import TelemetryPanelMixin

USAGE_STALE_MESSAGE = "usage result discarded: viewed session changed"
USAGE_REMOTE_MESSAGE = "usage unavailable in a remote view: run /usage on the host"
_HINT = "f session/fleet · g group · esc close"
_STYLES = {"title": "bold {body}", "dim": "{dim}", "warn": "{warning}", "row": "{body}", "total": "bold {body}"}


def viewed_handle(home: Path, viewed: Path) -> str | None:
    """``root`` or ``root:1:2`` for a session directory under this home, else None."""
    try:
        parts = viewed.relative_to(home / "sessions").parts
    except ValueError:
        return None
    if not parts or len(parts) % 2 == 0 or any(name != "agents" for name in parts[1::2]):
        return None
    children = parts[2::2]
    if not all(name.isdigit() and not name.startswith("0") for name in children):
        return None
    return ":".join((parts[0], *children))


def _fragments(lines: Sequence[tuple[str, str]]) -> list[FragmentLine]:
    palette = {"body": theme.BODY, "dim": theme.DIM, "warning": theme.WARNING}
    return [[overlay.value(text, _STYLES[style].format(**palette))] for style, text in lines]


def _usage_lines(home: Path, handle: str | None, args: UsageArgs, width: int) -> list[tuple[str, str]]:
    """Blocking: query and format off the event loop."""
    result = query_usage(home, session=handle, since=parse_since(args.since), group=args.by)
    payload = usage_payload(result, scope="home" if handle is None else "session", since=args.since)
    return render_usage(payload, width, target=handle)


class UsagePanelMixin(TelemetryPanelMixin):
    """``/usage`` on the shared read-only overlay; ``f`` and ``g`` re-run it with another scope or group."""

    def _init_telemetry_panel(self) -> None:
        super()._init_telemetry_panel()
        self._usage_shown: UsageArgs | None = None
        self._usage_generation = 0

    def open_telemetry_panel(self, lines: Sequence[FragmentLine]) -> None:
        self._usage_shown = None  # /telemetry replaces a usage panel
        super().open_telemetry_panel(lines)

    def close_telemetry_panel(self) -> None:
        self._usage_shown = None
        super().close_telemetry_panel()

    def _telemetry_key(self, key: str) -> None:
        shown = self._usage_shown
        if shown is None or key not in ("f", "g"):
            super()._telemetry_key(key)
            return
        if key == "f":
            following = replace(shown, fleet=not shown.fleet)
            if following.fleet and parse_since(following.since) is None:
                following = replace(following, since="7d")
        else:
            following = replace(shown, by=USAGE_GROUPS[(USAGE_GROUPS.index(shown.by) + 1) % len(USAGE_GROUPS)])

        async def rerun() -> None:
            output = await self._slash_commands.dispatch_async(self, following.command())
            if isinstance(output, str):
                self._handle_slash_output(output)

        self._usage_rerun = asyncio.ensure_future(rerun())  # held so the task is not collected

    async def slash_usage(self, args: str) -> str:
        parsed = parse_usage_args(args)
        if isinstance(parsed, str):
            return parsed
        if self._remote_view is not None:
            return USAGE_REMOTE_MESSAGE  # never this machine's home for a remote session
        home = Path(self._zeta_home or env_home())
        handle = None if parsed.fleet else viewed_handle(home, self._viewed_session_path())
        if handle is None and not parsed.fleet:
            return "usage unavailable: the viewed session is not stored in this zeta home"
        self._usage_generation += 1
        generation = self._usage_generation
        scope = self._telemetry_scope_tuple()
        session = self._active_session
        full_screen = isinstance(session, FullScreenPromptSession) and self._full_screen_active()
        width = status_card_frame_limit(session.app.output.get_size().columns) if full_screen else STATUS_CARD_MAX_WIDTH
        if full_screen:
            self._consume_overlay_submission()
            target = "local home" if parsed.fleet else f"session {short_handle(handle)}"
            self.open_telemetry_panel(_fragments([("title", f"usage · {target}"), ("dim", "loading retained usage…")]))
            self._usage_shown = parsed
        lines = await self.slash_lock.offload(partial(_usage_lines, home, handle, parsed, max(20, width - 2)))
        if generation != self._usage_generation or (full_screen and self._usage_shown != parsed):
            return ""  # dismissed or replaced while loading
        if scope != self._telemetry_scope_tuple():
            if full_screen:
                self.close_telemetry_panel()
            return USAGE_STALE_MESSAGE
        if not full_screen:
            return "\n".join(text for _style, text in lines)
        self._telemetry_panel_control.set_lines([*_fragments(lines), overlay.blank(), *_fragments([("dim", _HINT)])],
                                                overflow_hint=True)
        self._invalidate_prompt()
        return ""


__all__ = ["USAGE_REMOTE_MESSAGE", "USAGE_STALE_MESSAGE", "UsagePanelMixin", "viewed_handle"]
