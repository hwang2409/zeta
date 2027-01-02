"""`zeta web`: keep the web app always on as a user service."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    web = commands.add_parser("web", help="run the web app as an always-on user service")
    actions = web.add_subparsers(dest="web_action", required=True)
    actions.add_parser("install", help="install or update the service, start it, and print its URL")
    actions.add_parser("status", help="show the service, its pid, URLs, and log")
    uninstall = actions.add_parser("uninstall", help="stop and remove the service")
    uninstall.add_argument(
        "--tailscale", action="store_true", help="also remove this service's tailscale serve mapping"
    )


def run(args: argparse.Namespace) -> int:
    from ..config.settings import SettingsError, load_settings
    from ..core.session import env_home
    from ..web_service import HostSystem, WebServiceError, install, status, uninstall

    home = env_home().resolve()
    system = HostSystem()
    user_home = Path.home()
    try:
        settings = load_settings(home=home).settings
        if args.web_action == "install":
            urls = install(
                home=home, port=settings.web_port, https_port=settings.web_https_port, argv0=sys.argv[0],
                system=system, user_home=user_home, path_env=os.environ.get("PATH", os.defpath),
            )
            print("zeta web: open " + "\n  ".join(urls))
            return 0
        if args.web_action == "uninstall":
            uninstall(home=home, https_port=settings.web_https_port, tailscale=args.tailscale,
                      system=system, user_home=user_home)
            return 0
        state = status(home=home, system=system, user_home=user_home)
    except (WebServiceError, SettingsError) as exc:
        print(f"zeta web: {exc}", file=sys.stderr)
        return 1
    print(f"service: {state.name} ({'installed' if state.installed else 'not installed'}: {state.unit_path})")
    print(f"running: {'pid ' + str(state.pid) if state.pid else 'no'}")
    if state.port is not None:
        print(f"port: {state.port}")
    for url in state.urls:
        print(f"url: {url}")
    print(f"log: {state.log}")
    if state.last_exit is not None:
        print(f"last exit: {state.last_exit}")
    return 0
