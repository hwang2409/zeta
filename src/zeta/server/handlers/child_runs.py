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
    child_slot_count,
    stored_child_run_rows,
)
from ...core.session import validate_session_id
from ...core.session_files import (
    SessionError,
    SessionNotFoundError,
    child_directory,
    session_root,
)
from ...core.store._child_runs import parse_child_run_id
from ...protocol.types import MessageOrigin
from ...storage_format import StorageFormatError, WriterLease, open_reader
from ..protocol import ErrorDescriptor, ProtocolError, resource_error
from ..session_visibility import require_visible
from . import validation

_MAX_PAGE_SIZE = 100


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


def _parent_run_id(params: dict[str, Any]) -> str | None:
    parent = params.get("parent_run_id")
    if parent is not None and (type(parent) is not str or not parent):
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "parent_run_id must be a nonempty string")
    return parent


def level_rows(root: ChildRoot, parent_run_id: str | None) -> list[dict[str, Any]]:
    """One level of the root's child tree from its lifecycle files (blocking)."""
    if parent_run_id is not None:
        try:
            parse_child_run_id(root.session_id, parent_run_id)
        except ValueError:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid parent run id") from None
    try:
        return stored_child_run_rows(root.directory_fd, root.session_dir, root.session_id, parent_run_id)
    except LookupError:
        raise ProtocolError(ErrorDescriptor.CHILD_RUN_NOT_FOUND, "child run was not found") from None
    except (OSError, ValueError):
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None


def _paged(rows: list[dict[str, Any]], offset: int, limit: int) -> tuple[list[dict[str, Any]], int | None]:
    page = rows[offset : offset + limit]
    end = offset + len(page)
    return page, (end if end < len(rows) else None)


def _result(page: list[dict[str, Any]], next_offset: int | None) -> dict[str, object]:
    result: dict[str, object] = {"runs": page}
    if next_offset is not None:
        result["next_offset"] = next_offset
    return result


async def list_stored_runs(client: Any, params: dict[str, Any]) -> dict[str, object]:
    """``child_run_list`` of a root that is not resident on this serve: read-only rows."""
    session_id = validation.required_string(params, "session_id")
    parent_run_id = _parent_run_id(params)
    offset, limit = _page(params)

    def read() -> list[dict[str, Any]]:
        with stored_root(client.server, session_id) as root:
            return level_rows(root, parent_run_id)

    rows, next_offset = _paged(await client.connections.run_blocking(read), offset, limit)
    page = [
        {**child_run_for_features(row, child_recovery="child_recovery" in client.features), "accepts_send": False}
        for row in rows
    ]
    return _result(page, next_offset)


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
    parent_run_id = _parent_run_id(params)
    offset, limit = _page(params)
    loop = runtime.loop
    running_handles = (
        loop._background_owner.active_instance_ids
        if loop is not None
        else frozenset()
    )

    def read() -> list[dict[str, Any]]:
        if parent_run_id is not None:  # nested runs: their lifecycle files, as for a stored root
            return level_rows(ChildRoot.of(store), parent_run_id)
        return [
            {**row, "child_count": child_slot_count(store.directory_fd, str(row["run_id"]))}
            for row in child_run_rows(store, running_handles=running_handles)
        ]

    rows = await client.connections.run_read(client, read, controller)
    if not isinstance(rows, list):
        raise ProtocolError(
            ErrorDescriptor.STATE_UNAVAILABLE, "child run state is unavailable"
        )
    rows, next_offset = _paged(rows, offset, limit)
    # Owner state is live and loop-bound, so read it here rather than off-loop.
    markers = store.agent_children()
    page = [
        {
            **child_run_for_features(row, child_recovery="child_recovery" in client.features),
            "accepts_send": loop is not None
            and send_rejection(store, row["run_id"], markers, owner=loop._background_owner) is None,
        }
        for row in rows
    ]
    page = [project_policy(client, loop, row) for row in page]
    return _result(page, next_offset)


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
