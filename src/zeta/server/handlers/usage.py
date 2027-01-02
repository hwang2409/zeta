"""``usage_read_v1``: retained token usage inside the connection's authorized scope.

Serve has no home-owner authority, so it never answers for the whole home: a
request without ``session_id`` covers only the stored roots that the launch read
scope can see, and a ``session_id`` request needs that root to be visible (or
resident). Authorization is applied before the reader lists or groups anything;
a hidden and a missing session give the same error.
"""

from __future__ import annotations

import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ...cli.usage import (
    DEFAULT_SINCE,
    USAGE_GROUPS,
    UsageArgs,
    ordered_rows,
    parse_since,
    public_row,
    render_usage,
    usage_payload,
)
from ...cli.usage_query import query_usage
from ...core.session import list_session_metadata_read_only
from ...project_registry import ProjectRegistryError
from ...read_page import InvalidParams, Key, TooLarge, descending_page, resume
from ..protocol import (
    ErrorDescriptor,
    FrameCodec,
    ProtocolError,
    invalid_resource_params,
    resource_error,
)
from ..resource_protocol import require_params
from ..session_visibility import ListedSessions, ReadScope

_CODEC = FrameCodec()
_HANDLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}(?::[1-9][0-9]{0,17}){0,16}")
_ORDER = (Key("sort_tokens", int, descending=True), Key("sort_key", str, descending=True))
DEFAULT_LIMIT = 50
MAX_LIMIT = 200
SLASH_ROWS = 20
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _ms(stamp: datetime) -> int:
    return (stamp - _EPOCH) // timedelta(milliseconds=1)


class _Hidden(Exception):
    """The session is missing or outside the scope; callers cannot tell which."""


def _invalid() -> ProtocolError:
    return invalid_resource_params()


def scoped_usage(
    home: Path, registry: Any, scope: ReadScope, *, session: str | None, since: str, by: str,
    resident: Callable[[str], bool], as_of: datetime | None = None,
) -> tuple[Any, bool]:
    """Blocking: the visible roots, then the bounded query over only them.

    An unreadable registry or unresolved scope fails closed (``state_unavailable``).
    Return the result and whether any root was withheld for unknown authorization.
    """
    if scope.is_home:
        projects: list[Any] | None = None
    else:
        try:
            if registry is None:
                raise ProjectRegistryError("no project registry")
            projects = registry.list_projects_read_only()
            scope.resolve(projects)
        except (ProjectRegistryError, OSError, ValueError):
            raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    stored = home / "sessions"
    try:
        entries = {name for name in os.listdir(stored) if not name.startswith(".")}
        readable = list_session_metadata_read_only(stored)
    except FileNotFoundError:
        entries, readable = set(), []
    except OSError:
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    listed = ListedSessions(projects, scope)
    decided = {metadata.session_id: listed.in_scope(metadata) for metadata in readable}
    visible = frozenset(ident for ident, allowed in decided.items() if allowed)
    # A root whose meta.json cannot be read has no known project, so it is unresolved too.
    unresolved = None in decided.values() or bool(entries - decided.keys())
    root = None if session is None else session.split(":", 1)[0]
    if root is not None and root not in visible:
        if not resident(root) or not (stored / root).is_dir():
            raise _Hidden
        visible = visible | {root}
    result = query_usage(home, session=session, since=parse_since(since), group=by, as_of=as_of, roots=visible)
    # A session request is decided by its own root, not by other unresolved roots.
    return result, unresolved and session is None


def _parse(params: dict[str, Any]) -> tuple[str, str, str | None, int]:
    require_params(params, optional=("since", "by", "session_id", "limit", "cursor"))
    since = params.get("since", DEFAULT_SINCE)
    by = params.get("by", "session")
    session = params.get("session_id")
    limit = params.get("limit", DEFAULT_LIMIT)
    if (
        by not in USAGE_GROUPS or type(limit) is not int or not 1 <= limit <= MAX_LIMIT
        or session is not None and (not isinstance(session, str) or not _HANDLE.fullmatch(session))
    ):
        raise _invalid()
    if since is None or since == "all":
        if session is None:
            raise _invalid()  # lifetime is only for one session
        since = "all"
    else:
        try:
            parse_since(since)
        except ValueError:
            raise _invalid() from None
    return since, by, session, limit


async def usage_query(client, request_id, params, controller):
    since, by, session, limit = _parse(params)
    server = client.server
    scope = server.read_scope()  # unresolved launch scope: state_unavailable, before any read
    cursor = params.get("cursor")
    scope_key = "home" if scope.is_home else ("" if scope.project_id is None else scope.project_id)

    def run() -> dict[str, Any]:
        try:
            start = resume(cursor, ("usage_query", since, by, session or "", scope_key), (0, 0, 0), _ORDER)
            now = datetime.now(UTC)
            # Later pages read at the first page's instant, so the window and totals agree.
            as_of = _EPOCH + timedelta(milliseconds=start.pinned[0] if cursor is not None else _ms(now))
            result, unresolved = scoped_usage(
                server.home, server.manager.project_registry, scope, session=session, since=since, by=by,
                resident=lambda root: server.controllers.resident(root) is not None, as_of=as_of,
            )
        except _Hidden:
            raise ProtocolError(
                ErrorDescriptor.SESSION_NOT_FOUND, "session not found", {"session_id": session},
            ) from None
        except (InvalidParams, ValueError, OverflowError):
            raise _invalid() from None
        rows = ordered_rows(result)
        generation = (_ms(result.as_of), result.total.requests, len(rows))
        if cursor is not None and start.pinned != generation:
            raise _invalid()  # the retained usage changed under this cursor: start a fresh page
        start = replace(start, pinned=generation)
        base = usage_payload(
            result, scope="project" if session is None else "session", since=since, rows=[],
            scope_unresolved=unresolved,
        )

        def shape(items: list[dict[str, Any]], next_cursor: str | None) -> dict[str, Any]:
            return {**base, "rows": [public_row(row) for row in items], "next_cursor": next_cursor}

        try:
            return descending_page(
                rows, _ORDER, start, limit, total=len(rows) or None,
                fits=lambda value: _CODEC.response_fits(request_id, value), shape=shape,
            )
        except InvalidParams:
            raise _invalid() from None
        except TooLarge:
            raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit") from None

    return await client.connections.run_read(client, run, None, fence=False)


async def slash_usage_text(
    runtime: Any, scope: ReadScope, args: UsageArgs, offload: Callable[[Callable[[], Any]], Awaitable[Any]],
) -> str:
    """``/usage`` over serve: the attached session, or ``fleet`` as the authorized project scope."""
    opened = runtime.opened
    if opened is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
    attached = opened.metadata.session_id
    session = None if args.fleet else attached

    def run() -> str:
        try:
            result, unresolved = scoped_usage(
                runtime.home, runtime.manager.project_registry, scope, session=session, since=args.since,
                by=args.by, resident=lambda root: root == attached,
            )
        except _Hidden:
            return "usage unavailable: this session is not readable here"
        rows = ordered_rows(result)
        payload = usage_payload(
            result, scope="project" if args.fleet else "session", since=args.since, rows=rows[:SLASH_ROWS],
            scope_unresolved=unresolved,
        )
        lines = render_usage(payload, 96, more=max(0, len(rows) - SLASH_ROWS), target=session)
        return "\n".join(text for _style, text in lines)

    return await offload(run)
