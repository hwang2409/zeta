"""``zeta serve devices pair|list|revoke``: paired web devices of this zeta home.

The commands edit ``run/web-devices.json`` under its lock, with or without a
running serve; a running serve sees the change and closes revoked sockets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..server.handlers.devices import WebDevices, WebDevicesError


def add_subcommand(serve_parser: argparse.ArgumentParser) -> None:
    actions = serve_parser.add_subparsers(dest="serve_devices", metavar="devices")
    devices = actions.add_parser("devices", help="pair, list, or revoke web devices for this zeta home")
    commands = devices.add_subparsers(dest="devices_action", required=True)
    pair = commands.add_parser("pair", help="print a one-time pairing code (10 minutes, single use)")
    # accepted for the fixed interface; the code has no stored label, the device names itself on completion
    pair.add_argument("--label", help="unused: the device sends its own label when it completes pairing")
    commands.add_parser("list", help="list paired devices")
    revoke = commands.add_parser("revoke", help="revoke one device, or --all")
    target = revoke.add_mutually_exclusive_group(required=True)
    target.add_argument("device_id", nargs="?")
    target.add_argument("--all", action="store_true")


def device_lines(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return ["no paired devices; pair one with /devices pair or `zeta serve devices pair`"]
    return [
        f"{row['device_id']}  {row['label']}  paired {row['created_at']}  seen {row['last_seen_at']}"
        for row in rows
    ]


def pair_lines(code: str, expires_at: str) -> list[str]:
    return [
        f"pairing code: {code}",
        f"type it in the web client within 10 minutes (expires {expires_at}); it works once",
    ]


def devices_action(home: Path, action: str, target: str | None = None) -> list[str]:
    """Blocking: run one action and return its text lines. Raises WebDevicesError."""
    store = WebDevices(home)
    if action == "pair":
        return pair_lines(*store.pair_start())
    if action == "list":
        return device_lines(store.devices())
    revoked = store.revoke(None if target == "all" else target)
    return [f"revoked {revoked} device{'' if revoked == 1 else 's'}"]


def run(args: argparse.Namespace) -> int:
    from ..core.session import env_home

    target = "all" if getattr(args, "all", False) else getattr(args, "device_id", None)
    try:
        lines = devices_action(env_home(), args.devices_action, target)
    except WebDevicesError as exc:
        print(f"zeta serve devices: {exc}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0
