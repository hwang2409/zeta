"""``zeta serve devices list|revoke|allow``: the tailnet devices that opened this home's web app.

The commands edit ``run/web-devices.json`` under its lock, with or without a
running serve; a running serve sees a sign-out and closes that device's sockets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ..web_devices import WebDevices, WebDevicesError


def add_subcommand(serve_parser: argparse.ArgumentParser) -> None:
    actions = serve_parser.add_subparsers(dest="serve_devices", metavar="devices")
    devices = actions.add_parser("devices", help="list, sign out, or allow the web app's tailnet devices")
    commands = devices.add_subparsers(dest="devices_action", required=True)
    commands.add_parser("list", help="list this Mac and every tailnet device that opened the web app")
    commands.add_parser("revoke", help="sign a device out: its sockets close and it is refused").add_argument("device_id")
    commands.add_parser("allow", help="allow a signed-out device again").add_argument("device_id")


def device_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    for row in rows:
        if row["login"] is None:
            lines.append(f"{row['device_id']}  {row['label']}  (this Mac; cannot be signed out)")
            continue
        state = "signed out" if row["blocked"] else "allowed"
        lines.append(f"{row['device_id']}  {row['label']}  {row['login']}  seen {row['last_seen_at']}  {state}")
    if len(rows) == 1:
        lines.append("no tailnet device has opened the web app yet")
    return lines


def devices_action(home: Path, action: str, target: str | None = None) -> list[str]:
    """Blocking: run one action and return its text lines. Raises WebDevicesError."""
    store = WebDevices(home)
    if action == "list":
        return device_lines(store.listing())
    assert target is not None
    if not store.set_blocked(target, action == "revoke"):
        return [f"no recorded device has id {target}"]
    return [f"signed out {target}" if action == "revoke" else f"allowed {target} again"]


def run(args: argparse.Namespace) -> int:
    from ..core.session import env_home

    try:
        lines = devices_action(env_home(), args.devices_action, getattr(args, "device_id", None))
    except WebDevicesError as exc:
        print(f"zeta serve devices: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"zeta serve devices: cannot use run/web-devices.json ({exc.strerror or 'error'})", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0
