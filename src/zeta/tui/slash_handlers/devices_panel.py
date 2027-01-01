"""``/devices``: list, pair, or revoke web devices of this zeta home.

The file work runs on the slash lock's off-loop reader. A pairing code is shown
only in the read-only overlay; it is never returned as slash output, so it never
reaches the transcript.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ...cli.devices import devices_action
from ...core.session import env_home
from ...web_devices import WebDevicesError
from .. import overlay, theme
from .usage_panel import UsagePanelMixin

DEVICES_USAGE = "usage: /devices [list | pair | revoke <device_id>|all]"
DEVICES_REMOTE_MESSAGE = "devices unavailable in a remote view: run /devices on the host"
PAIR_NEEDS_OVERLAY = "/devices pair shows its code only in the full-screen TUI; or run `zeta serve devices pair`"


class DevicesPanelMixin(UsagePanelMixin):
    async def slash_devices(self, args: str) -> str:
        words = args.split()
        action = words[0] if words else "list"
        allowed = 2 if action == "revoke" else 1
        if action not in {"list", "pair", "revoke"} or len(words) > allowed or (action == "revoke" and len(words) < 2):
            return DEVICES_USAGE
        if self._remote_view is not None:
            return DEVICES_REMOTE_MESSAGE  # never this machine's home for a remote session
        full_screen = self._full_screen_active()
        if action == "pair" and not full_screen:
            return PAIR_NEEDS_OVERLAY
        home = Path(self._zeta_home or env_home())
        try:
            lines = await self.slash_lock.offload(partial(devices_action, home, action, words[1] if action == "revoke" else None))
        except WebDevicesError as exc:
            return f"devices: {exc}"
        except OSError as exc:
            return f"devices: unavailable ({type(exc).__name__})"
        if action != "pair":
            return "\n".join(lines)
        self._consume_overlay_submission()
        self.open_telemetry_panel([
            [overlay.value("pair a web device", f"bold {theme.BODY}")],
            *([overlay.value(line, theme.BODY)] for line in lines),
            overlay.blank(),
            [overlay.value("esc close · the code is not saved in the transcript", theme.DIM)],
        ])
        self._invalidate_prompt()
        return ""


__all__ = ["DEVICES_USAGE", "DevicesPanelMixin"]
