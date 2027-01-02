"""``/devices``: list, sign out, or allow the web app's tailnet devices of this zeta home.

The file work runs on the slash lock's off-loop reader.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ...cli.devices import devices_action
from ...core.session import env_home
from ...web_devices import WebDevicesError
from .usage_panel import UsagePanelMixin

DEVICES_USAGE = "usage: /devices [list | revoke <device_id> | allow <device_id>]"
DEVICES_REMOTE_MESSAGE = "devices unavailable in a remote view: run /devices on the host"


class DevicesPanelMixin(UsagePanelMixin):
    async def slash_devices(self, args: str) -> str:
        words = args.split()
        action = words[0] if words else "list"
        wanted = 1 if action == "list" else 2
        if action not in {"list", "revoke", "allow"} or len(words) > wanted or (wanted == 2 and len(words) < 2):
            return DEVICES_USAGE
        if self._remote_view is not None:
            return DEVICES_REMOTE_MESSAGE  # never this machine's home for a remote session
        home = Path(self._zeta_home or env_home())
        target = words[1] if wanted == 2 else None
        try:
            lines = await self.slash_lock.offload(partial(devices_action, home, action, target))
        except WebDevicesError as exc:
            return f"devices: {exc}"
        except OSError as exc:
            return f"devices: unavailable ({type(exc).__name__})"
        return "\n".join(lines)


__all__ = ["DEVICES_USAGE", "DevicesPanelMixin"]
