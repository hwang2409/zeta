"""CLI subcommand for the home stored-format gate."""

from __future__ import annotations

import argparse
import sys

from ..core.session import env_home
from ..storage_format import StorageFormatError, advance, writer_epoch


def add_storage_format_parser(commands: argparse._SubParsersAction) -> None:
    storage_format_parser = commands.add_parser(
        "storage-format", help="manage the home stored-format gate"
    )
    storage_format_parser.set_defaults(storage_format_handler=_run)
    storage_format_commands = storage_format_parser.add_subparsers(
        dest="storage_format_action", required=True
    )
    storage_format_advance = storage_format_commands.add_parser("advance")
    storage_format_advance.add_argument("--expected-epoch", type=int, required=True)
    storage_format_advance.add_argument(
        "--target-epoch", type=int, default=writer_epoch()
    )


def _run(args: argparse.Namespace) -> int:
    try:
        advance(
            env_home(),
            expected_epoch=args.expected_epoch,
            target_epoch=args.target_epoch,
        )
    except StorageFormatError as exc:
        print(f"zeta storage-format: {exc}", file=sys.stderr)
        return 2
    print(f"stored format advanced to epoch {args.target_epoch}")
    return 0
