"""CLI inspection for project inboxes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import IO

from .. import storage_format
from ..core.session import env_home
from ..project_inbox import ProjectInbox
from ..project_registry import ProjectRegistry


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("inbox", help="list a project's inbox")
    parser.add_argument("--project", help="project name or ID (default: current directory)")
    # Inspection writes nothing, so it must not publish the macOS process alias.
    parser.set_defaults(names_process=False)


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
        # A reader: validate the existing home without a writer lease, and select
        # and read without creating any lock, directory, or file.
        with storage_format.open_reader(home) as epoch:
            registry = ProjectRegistry.for_state_read(home / "projects", epoch)
            project = registry.select_project_read_only(
                args.project or None, directory=Path.cwd()
            )
            state = ProjectInbox(registry, sessions_root=home / "sessions").snapshot(
                project.project_id
            )
    except storage_format.StorageFormatError:
        raise  # The console reports an absent or unsupported home.
    except (ValueError, OSError) as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    print(
        json.dumps({"project": project.to_dict(), **state}, indent=2, sort_keys=True),
        file=out,
    )
    return 0


__all__ = ["add_subcommand", "run"]
