"""``zeta session`` subcommands for stored-session management."""

from __future__ import annotations

import argparse
import sys
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.session import SessionManager

_TRANSFER_VERBS = frozenset({"push", "pull"})
_CONFIRM_YES = frozenset({"y", "yes"})


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    """Register ``zeta session <verb>`` on the shared subparser action."""

    parser = commands.add_parser("session", help="manage stored zeta sessions")
    verbs = parser.add_subparsers(dest="session_verb", required=True)
    verbs.add_parser("list", help="list stored sessions (id, name, age, preview)")
    rename = verbs.add_parser("rename", help="set a session name (empty clears it)")
    rename.add_argument("session_id", help="session id or unique prefix")
    rename.add_argument("name", help="display name; pass an empty string to clear")
    delete = verbs.add_parser("delete", help="delete a stored session by id")
    delete.add_argument("session_id", help="session id to delete")
    delete.add_argument(
        "--force",
        action="store_true",
        help="skip the confirmation prompt",
    )
    export = verbs.add_parser("export", help="export a session as portable JSONL")
    export.add_argument("session_id", help="session id to export")
    export.add_argument(
        "--out",
        default=None,
        help="write to a file instead of stdout",
    )
    push = verbs.add_parser("push", help="upload a session through SSH")
    push.add_argument("host", help="configured remote alias or explicit SSH host")
    push.add_argument("session_id", nargs="?", help="session id (default: most recent)")
    push.add_argument("--force", action="store_true", help="replace divergent remote state")
    push.add_argument("--remote-home", help="remote ZETA_HOME (default: ~/.zeta)")
    pull = verbs.add_parser("pull", help="download a session through SSH")
    pull.add_argument("host", help="configured remote alias or explicit SSH host")
    pull.add_argument("session_id", help="session id")
    pull.add_argument("--cwd", help="existing or new cwd for the imported session")
    pull.add_argument("--force", action="store_true", help="replace divergent local state")
    pull.add_argument("--remote-home", help="remote ZETA_HOME (default: ~/.zeta)")


def run(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
    input_reader=None,
) -> int:
    """Dispatch to the verb handler and return its exit code."""

    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    reader = input_reader if input_reader is not None else input
    verb = args.session_verb
    if verb in _TRANSFER_VERBS:
        return _run_transfer(args, out, err)
    from ..core.session import SessionError, SessionManager, env_home

    manager = SessionManager(env_home())
    if verb == "list":
        return _run_list(manager, out)
    if verb == "rename":
        try:
            metadata = manager.rename(args.session_id, args.name)
        except SessionError as exc:
            print(f"zeta: {exc}", file=err)
            return 1
        print(f"renamed {metadata.session_id}", file=out)
        return 0
    if verb == "delete":
        return _run_delete(manager, args, out, err, reader)
    if verb == "export":
        return _run_export(manager, args, out, err)
    print(f"zeta: unknown session verb: {verb}", file=err)
    return 2


def _run_list(manager: SessionManager, out: IO[str]) -> int:
    from ..core.session import format_relative_age

    previews = manager.list_session_previews(limit=1000)
    if not previews:
        print("no stored zeta sessions", file=out)
        return 0
    lines = [f"{'ID':10}  {'AGE':>10}  {'NAME':20}  PREVIEW"]
    for preview in previews:
        age = format_relative_age(preview.updated_at)
        name = (preview.name or "-")[:20]
        # Server preview is now the literal first user message with no
        # placeholder text — mirror the TUI/frontend client empty-state label here so
        # a session that has not sent its first turn still renders as
        # something readable, not a blank column (ZETA-134 review r2).
        text = preview.preview or "(no user message)"
        usage = ""
        if preview.in_use:
            usage = (
                f" [in use, pid {preview.owner_pid}]"
                if preview.owner_pid
                else " [in use]"
            )
        lines.append(
            f"{preview.session_id[:8]:10}  {age:>10}  {name:20}{usage}  {text}"
        )
    out.write("\n".join(lines) + "\n")
    return 0


def _run_delete(
    manager: SessionManager,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
    input_reader,
) -> int:
    from ..core.session import SessionError

    try:
        full_id = manager.resolve_id(args.session_id)
    except SessionError as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    label = ""
    try:
        metadata = manager._read(full_id)
    except SessionError:
        metadata = None
    if metadata is not None and metadata.name:
        label = f" [{metadata.name}]"
    if not args.force:
        prompt = f"delete session {full_id[:8]}{label}? [y/N] "
        try:
            answer = input_reader(prompt)
        except EOFError:
            answer = ""
        if answer.strip().lower() not in _CONFIRM_YES:
            print("aborted", file=out)
            return 1
    try:
        manager.delete(full_id)
    except SessionError as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    print(f"deleted {full_id}", file=out)
    return 0


def _run_export(
    manager: SessionManager,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
) -> int:
    from pathlib import Path

    from ..core.session import SessionError

    try:
        payload = manager.export(args.session_id)
    except SessionError as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    if args.out is None:
        out.write(payload)
        out.flush()
        return 0
    Path(args.out).write_text(payload, encoding="utf-8")
    print(f"wrote {args.out}", file=out)
    return 0


def _run_transfer(args: argparse.Namespace, out: IO[str], err: IO[str]) -> int:
    import orjson

    from ..core.session import env_home
    from ..remote_sync import (
        RemoteSyncError,
        pull_session,
        push_session,
        resolve_transport,
    )

    home = env_home()
    try:
        transport = resolve_transport(
            home, args.host, remote_home=args.remote_home
        )
        result = (
            push_session(
                home,
                transport,
                session_id=args.session_id,
                force=args.force,
            )
            if args.session_verb == "push"
            else pull_session(
                home,
                transport,
                session_id=args.session_id,
                cwd=args.cwd,
                force=args.force,
            )
        )
    except (RemoteSyncError, OSError, ValueError) as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    payload = {
        "session_id": result.session_id,
        "last_seq": result.last_seq,
        "digest": result.digest,
        "resume_notice": result.resume_notice,
    }
    try:
        rendered = orjson.dumps(
            payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS
        ).decode("utf-8")
    except TypeError:
        import json

        rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered, file=out)
    return 0



__all__ = ["add_subcommand", "run"]
