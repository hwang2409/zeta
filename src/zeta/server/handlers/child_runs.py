"""Child-run list and safe-point follow-up request bodies.

A root resident on this serve is read through its open store. Any other root (stored,
or owned by another process) is read-only from its stored child files, after the
session visibility check: never its transcript, and never a write.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...agent.pending_delivery import FollowUpQueued, send_rejection, send_to_run
from ...core.child_runs import (
    child_run_for_features,
    child_run_rows,
    stored_child_run_rows,
)
from ...core.session import validate_session_id
from ...core.session_files import (
    SessionError,
    SessionNotFoundError,
    child_directory,
    session_root,
)
from ...protocol.types import MessageOrigin
from ...storage_format import StorageFormatError, WriterLease, open_reader
from ..protocol import ErrorDescriptor, ProtocolError, resource_error
from ..session_visibility import require_visible
from . import validation

_MAX_PAGE_SIZE = 100
# the client shows at most this many runs; a stored tree walk stops here
STORED_RUN_LIMIT = 1000


@dataclass(frozen=True)
class ChildRoot:
    """The root directory that child history readers open children under."""

    session_id: str
    session_dir: Path
    directory_fd: int
    storage_lease: WriterLease

    @classmethod
    def of(cls, store: Any) -> ChildRoot:
        return cls(store.session_id, store.session_dir, store.directory_fd, store._storage_lease)


def not_resident(error: ProtocolError) -> bool:
    """The session is not (or no longer) resident on this serve: ``selected`` found no
    record, or the record left during the read. Either way the stored read applies."""
    return error.descriptor is ErrorDescriptor.NO_ACTIVE_SESSION


@contextmanager
def stored_root(server: Any, session_id: str) -> Iterator[ChildRoot]:
    """Open a root that is not resident here, after the session visibility check. Blocking:
    call it off the event loop. Absent: ``session_not_found``; outside the read scope:
    ``session_out_of_scope``; unreadable: ``state_unavailable``."""
    try:
        validate_session_id(session_id)
    except SessionError:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid session id") from None
    scope, manager = server.read_scope(), server.manager
    stack = ExitStack()
    try:
        stack.enter_context(open_reader(server.home))
        sessions = stack.enter_context(session_root(manager.sessions_dir))
        directory_fd = stack.enter_context(child_directory(sessions, session_id))
        metadata = manager.read_metadata(session_id)
    except (SessionNotFoundError, FileNotFoundError):
        stack.close()
        raise resource_error(ErrorDescriptor.SESSION_NOT_FOUND) from None
    except (OSError, SessionError, StorageFormatError):
        stack.close()
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    with stack:
        require_visible(scope, manager.project_registry, metadata)
        yield ChildRoot(session_id, manager.sessions_dir / session_id, directory_fd, manager._storage_lease)


def _stored_rows(server: Any, session_id: str) -> tuple[list[dict[str, Any]], bool]:
    with stored_root(server, session_id) as root:
        try:
            return stored_child_run_rows(root.directory_fd, root.session_dir, session_id, limit=STORED_RUN_LIMIT)
        except (OSError, ValueError):
            raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None


async def list_stored_runs(client: Any, params: dict[str, Any]) -> dict[str, object]:
    """``child_run_list`` of a root that is not resident on this serve: read-only rows."""
    session_id = validation.required_string(params, "session_id")
    offset, limit = _page(params)
    rows, truncated = await client.connections.run_blocking(lambda: _stored_rows(client.server, session_id))
    page = [
        {**child_run_for_features(row, child_recovery="child_recovery" in client.features), "accepts_send": False}
        for row in rows[offset : offset + limit]
    ]
    result: dict[str, object] = {"runs": page}
    end = offset + len(page)
    # A cut tree points past its last listed run, so a client can say the list is partial.
    if end < len(rows) or (truncated and page and end == len(rows)):
        result["next_offset"] = end
    return result


def _page(params: dict[str, Any]) -> tuple[int, int]:
    offset = params.get("offset", 0)
    limit = params.get("limit", _MAX_PAGE_SIZE)
    if type(offset) is not int or offset < 0:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "offset must be a nonnegative integer"
        )
    if type(limit) is not int or not 1 <= limit <= _MAX_PAGE_SIZE:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            f"limit must be an integer from 1 to {_MAX_PAGE_SIZE}",
        )
    return offset, limit


async def list_runs(client: Any, params: dict[str, Any], controller) -> dict[str, object]:
    runtime = controller.runtime
    store = validation.active(runtime, params)
    offset, limit = _page(params)
    loop = runtime.loop
    running_handles = (
        loop._background_owner.active_instance_ids
        if loop is not None
        else frozenset()
    )
    rows = await client.connections.run_read(
        client, lambda: child_run_rows(store, running_handles=running_handles), controller
    )
    if not isinstance(rows, list):
        raise ProtocolError(
            ErrorDescriptor.STATE_UNAVAILABLE, "child run state is unavailable"
        )
    # Owner state is live and loop-bound, so read it here rather than off-loop.
    markers = store.agent_children()
    page = [
        {
            **child_run_for_features(row, child_recovery="child_recovery" in client.features),
            "accepts_send": loop is not None
            and send_rejection(store, row["run_id"], markers, owner=loop._background_owner) is None,
        }
        for row in rows[offset : offset + limit]
    ]
    page = [project_policy(client, loop, row) for row in page]
    result: dict[str, object] = {"runs": page}
    next_offset = offset + len(page)
    if next_offset < len(rows):
        result["next_offset"] = next_offset
    return result


def project_policy(client: Any, loop: Any, row: dict[str, Any]) -> dict[str, Any]:
    if "delivery_tool_policy_v1" in client.features:
        from ...runtime.status import viewed_delivery_policy

        if (summary := viewed_delivery_policy(loop, row["run_id"])) is not None:
            return {**row, "delivery_tool_policy": summary}
    return row


async def send(params: dict[str, Any], controller) -> dict[str, object]:
    from ...input_redaction import redact_oauth_callbacks

    runtime = controller.runtime
    store = validation.active(runtime, params)
    run_id = params.get("run_id")
    text = params.get("text")
    if type(run_id) is not str or not run_id:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "run_id must be a nonempty string"
        )
    if type(text) is not str or not text.strip():
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "text must be a nonempty string"
        )
    loop = runtime.loop
    if loop is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "session is not active")
    sent = await send_to_run(
        store,
        run_id,
        redact_oauth_callbacks(text),
        owner=loop._background_owner,
        channel=loop._background_owner.conversation_channel,
        origin=MessageOrigin.USER,
    )
    if not isinstance(sent, FollowUpQueued):
        raise ProtocolError(ErrorDescriptor.STATE_UNAVAILABLE, sent)
    return {"accepted": True, "run_id": run_id}


def read_stored[T](server: Any, session_id: str, read: Callable[[ChildRoot], T]) -> T:
    """Run one child read of a root that is not resident here (blocking)."""
    with stored_root(server, session_id) as root:
        return read(root)
