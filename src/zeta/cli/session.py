"""``zeta session`` subcommands for stored-session management."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from typing import IO

from ..core.session import (
    SessionError,
    SessionManager,
    env_home,
    format_relative_age,
)


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    """Register ``zeta session <verb>`` on the shared subparser action."""

    parser = commands.add_parser("session", help="manage stored zeta sessions")
    verbs = parser.add_subparsers(dest="session_verb", required=True)
    verbs.add_parser(
        "scrub", help="offline: redact pasted OAuth callbacks in stored sessions",
        description=(
            "Stop all zeta processes using this ZETA_HOME first. Redacts callback URLs "
            "from persisted session text, drops rebuildable history indexes, and makes no backup. "
            "Does not erase filesystem snapshots, remote copies, or logs."
        ),
    )
    listing = verbs.add_parser("list", help="list stored sessions (id, name, age, preview)")
    listing.add_argument(
        "--retention-dry-run",
        action="store_true",
        help="list only the sessions retention would delete now; read-only",
    )
    listing.add_argument(
        "--query",
        metavar="TEXT",
        default=None,
        help="filter sessions by title, preview, cwd, or session id prefix",
    )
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
    from .session_stats import STATS_HELP

    stats = verbs.add_parser(
        "stats",
        help="count tool calls in a session and its agents (read-only)",
        description=STATS_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    stats.add_argument("session_id", help="session id or unique prefix")
    stats.add_argument("--json", action="store_true", help="print the stable JSON shape below")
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
    if verb in {"push", "pull"}:
        return _run_transfer(args, out, err)
    if verb == "stats":
        from .session_stats import run_stats

        return run_stats(args.session_id, as_json=args.json, out=out, err=err)
    if verb == "list" and args.retention_dry_run:
        if args.query is not None:
            print("zeta: --query cannot be combined with --retention-dry-run", file=err)
            return 2
        return _run_retention_dry_run(out, err)
    if verb == "scrub":
        from ..core.store.session_scrub import SessionScrubError, scrub_sessions

        try:
            count = scrub_sessions(env_home())
        except SessionScrubError as exc:
            print(f"zeta: {exc}", file=err)
            return 1
        print(f"scrub complete: {count} files rewritten", file=out)
        return 0
    manager = SessionManager(env_home())
    if verb == "list":
        return _run_list(manager, out, err, query=args.query)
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


def _print_session_rows(
    rows: list[tuple[str, str, str | None, str, bool, int | None]],
    out: IO[str],
) -> None:
    print(f"{'ID':10}  {'AGE':>10}  {'NAME':20}  PREVIEW", file=out)
    for session_id, updated_at, raw_name, preview_text, in_use, owner_pid in rows:
        age = format_relative_age(updated_at)
        name = (raw_name or "-")[:20]
        # Server preview is now the literal first user message with no
        # placeholder text — mirror the TUI/frontend client empty-state label here so
        # a session that has not sent its first turn still renders as
        # something readable, not a blank column (ZETA-134 review r2).
        text = preview_text or "(no user message)"
        usage = ""
        if in_use:
            usage = f" [in use, pid {owner_pid}]" if owner_pid else " [in use]"
        print(f"{session_id[:8]:10}  {age:>10}  {name:20}{usage}  {text}", file=out)


def _run_list(
    manager: SessionManager,
    out: IO[str],
    err: IO[str],
    *,
    query: str | None = None,
) -> int:
    if query is not None:
        return _run_query_list(manager, query, out, err)
    previews = manager.list_session_previews(limit=1000)
    if not previews:
        print("no stored zeta sessions", file=out)
        return 0
    _print_session_rows(
        [
            (p.session_id, p.updated_at, p.name, p.preview, p.in_use, p.owner_pid)
            for p in previews
        ],
        out,
    )
    return 0


def _query_row_tuple(
    manager: SessionManager, row: dict[str, object],
) -> tuple[str, str, str | None, str, bool, int | None]:
    from datetime import UTC, datetime

    sid = str(row["session_id"])
    updated_ns = int(row["updated_ns"])  # type: ignore[arg-type]
    updated_at = datetime.fromtimestamp(updated_ns / 1_000_000_000, tz=UTC).isoformat()
    title = row["title"]
    preview = row["preview"]
    try:
        in_use, owner_pid = manager.session_owner_status(sid)
    except SessionError:
        in_use, owner_pid = False, None
    return (
        sid,
        updated_at,
        str(title) if title else None,
        str(preview) if preview else "",
        in_use,
        owner_pid,
    )


def _run_query_list(
    manager: SessionManager,
    query: str,
    out: IO[str],
    err: IO[str],
) -> int:
    from ..read_page import InvalidParams
    from ..server.protocol import MethodDescriptor, ProtocolError
    from ..server.read_sessions import QUERY_MAX_CHARS, read_session_page

    if not 1 <= len(query) <= QUERY_MAX_CHARS:
        print(f"zeta: --query must be 1 to {QUERY_MAX_CHARS} characters", file=err)
        return 2
    rows: list[dict[str, object]] = []
    cursor: str | None = None
    while len(rows) < 1000:
        page_limit = min(200, 1000 - len(rows))
        params: dict[str, object] = {"query": query, "limit": page_limit}
        if cursor is not None:
            params["cursor"] = cursor
        try:
            page = read_session_page(
                manager.home,
                MethodDescriptor.STATE_SESSIONS,
                params,
                lambda _: True,
                {},
                session_query=True,
            )
        except InvalidParams as exc:
            print(f"zeta: {exc}", file=err)
            return 2
        except ProtocolError as exc:
            print(f"zeta: {exc}", file=err)
            return 1
        rows.extend(page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    if not rows:
        print("no matching stored zeta sessions", file=out)
        return 0
    _print_session_rows([_query_row_tuple(manager, row) for row in rows], out)
    return 0


def _run_retention_dry_run(out: IO[str], err: IO[str]) -> int:
    # no SessionManager: opening it takes the home's writer lease
    from ..config.settings import load_settings
    from ..session_retention import RetentionPlannerError, retention_dry_run
    from ..storage_format import StorageFormatError

    home = env_home()
    days = load_settings(home=home).settings.retention_days
    try:
        candidates = retention_dry_run(home, days=days)
    except (OSError, RetentionPlannerError, StorageFormatError) as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    print(f"retention dry run: days={days}, {len(candidates)} sessions would be deleted", file=out)
    print(f"{'ID':32}  {'AGE_DAYS':>8}  PREVIEW", file=out)
    for candidate in sorted(candidates, key=lambda item: -item.age_days):
        text = candidate.preview or "(no user message)"
        print(f"{candidate.session_id:32}  {candidate.age_days:>8.1f}  {text}", file=out)
    return 0


def _run_delete(
    manager: SessionManager,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
    input_reader,
) -> int:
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
        if answer.strip().lower() not in {"y", "yes"}:
            print("aborted", file=out)
            return 1
    try:
        index_repair = manager.delete(full_id)
    except SessionError as exc:
        print(f"zeta: {exc}", file=err)
        return 1
    print(f"deleted {full_id}", file=out)
    if index_repair is not None:
        print(f"zeta: warning: {index_repair}", file=err)
    return 0


def _run_export(
    manager: SessionManager,
    args: argparse.Namespace,
    out: IO[str],
    err: IO[str],
) -> int:
    # Spool to disk so a late malformed row fails before any output, in bounded memory.
    with tempfile.TemporaryFile("w+", encoding="utf-8") as spool:
        try:
            manager.export(args.session_id, spool)
        except SessionError as exc:
            print(f"zeta: {exc}", file=err)
            return 1
        spool.seek(0)
        if args.out is None:
            shutil.copyfileobj(spool, out)
            out.flush()
            return 0
        with open(args.out, "w", encoding="utf-8") as target:
            shutil.copyfileobj(spool, target)
    print(f"wrote {args.out}", file=out)
    return 0


def _run_transfer(args: argparse.Namespace, out: IO[str], err: IO[str]) -> int:
    from ..remote_sync import (
        RemoteSyncError,
        pull_session,
        push_session,
        resolve_transport,
    )
    from ..telemetry import builtin_capture_home
    from ..telemetry.receiver.process import set_producer_kind

    set_producer_kind("session_sync")
    home = env_home()
    try:
        transport = resolve_transport(
            home, args.host, remote_home=args.remote_home,
            capture_home=builtin_capture_home(home),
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
    print(json.dumps({
        "session_id": result.session_id,
        "last_seq": result.last_seq,
        "digest": result.digest,
        "resume_notice": result.resume_notice,
    }, indent=2, sort_keys=True), file=out)
    return 0



__all__ = ["add_subcommand", "run"]
