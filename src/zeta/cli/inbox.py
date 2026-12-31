"""CLI inspection and operator maintenance for project inboxes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import IO

from .. import storage_format
from ..core.session import env_home
from ..project_inbox import InboxError, ProjectInbox
from ..project_registry import ProjectRegistry


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("inbox", help="list a project's inbox")
    parser.add_argument("--project", help="project name or ID (default: current directory)")
    # Inspection writes nothing, so it must not publish the macOS process alias.
    parser.set_defaults(names_process=False, inbox_route="list")
    actions = parser.add_subparsers(dest="inbox_command", metavar="{maintain}")
    maintain = actions.add_parser(
        "maintain", help="preview, then retire named rows that can never be delivered"
    )
    steps = maintain.add_subparsers(dest="maintain_step", metavar="{preview,apply}", required=True)
    preview = steps.add_parser("preview", help="show new rows with the action each allows and its token")
    preview.add_argument("--project", dest="maintain_project", metavar="PROJECT", required=True, help="project name or ID")
    preview.add_argument("--offset", type=int, default=0, help="first row of the page")
    preview.set_defaults(inbox_route="preview")
    apply = steps.add_parser("apply", help="retire named rows with their preview tokens")
    apply.add_argument("--project", dest="maintain_project", metavar="PROJECT", required=True, help="project name or ID")
    apply.add_argument("--action", required=True, choices=("retire-exact", "discard-info"))
    apply.add_argument("--reason", required=True, help="why these rows are retired (kept on each row)")
    apply.add_argument(
        "--retired-session",
        help="retire-exact: the full id of the gone session every named row is addressed to",
    )
    apply.add_argument("rows", nargs="+", metavar="ID=TOKEN", help="row id and its preview token")
    # Only apply writes; it keeps the stable macOS process name.
    apply.set_defaults(inbox_route="apply", names_process=True)


def run(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    home = env_home()
    try:
        if getattr(args, "inbox_route", "list") == "apply":
            value = _apply(home, args)
        else:
            value = _read(home, args)
    except storage_format.StorageFormatError:
        raise  # The console reports an absent or unsupported home.
    except (ValueError, OSError) as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    print(json.dumps(value, indent=2, sort_keys=True), file=out)
    return 0


def _read(home: Path, args: argparse.Namespace) -> dict[str, object]:
    from ..project_inbox_retirement.maintenance import preview

    # A reader: validate the existing home without a writer lease, and select and
    # read without creating any lock, directory, or file.
    with storage_format.open_reader(home) as epoch:
        registry = ProjectRegistry.for_state_read(home / "projects", epoch)
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        if getattr(args, "inbox_route", "list") == "preview":
            project = registry.select_project_read_only(args.maintain_project)
            return preview(inbox, project.project_id, offset=args.offset)
        project = registry.select_project_read_only(args.project or None, directory=Path.cwd())
        return {"project": project.to_dict(), **inbox.snapshot(project.project_id)}


def _apply(home: Path, args: argparse.Namespace) -> dict[str, object]:
    from ..project_inbox_retirement.maintenance import apply
    from ..runtime.project_registry_state import project_registry

    items = []
    for row in args.rows:
        message_id, separator, token = row.partition("=")
        if not separator or not token:
            raise InboxError(f"name each row as ID=TOKEN: {row}")
        items.append((message_id, token))
    # Apply never initializes a home: it needs an existing admitted one.
    with storage_format.open_reader(home):
        pass
    registry = project_registry(home / "projects")
    project = registry.select_project_read_only(args.maintain_project)
    results = apply(
        ProjectInbox(registry, sessions_root=home / "sessions"),
        project.project_id,
        action=args.action,
        items=items,
        reason=args.reason,
        retired_session=args.retired_session,
    )
    return {"project_id": project.project_id, "action": args.action, "results": results}


__all__ = ["add_subcommand", "run"]
