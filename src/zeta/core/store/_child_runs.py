"""Identity and durable payload rules for child runs."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from ...storage_format import reject_unknown_keys
from ._async_writes import _AppendChildRunStartedCommand

if TYPE_CHECKING:
    from ..checkpoints import ConversationEntry
    from ._store import ConversationStore

_MAX_RUN_ID_BYTES = 256
_MAX_RUN_DEPTH = 64
_RUN_SEGMENT = re.compile(r"[1-9][0-9]*\Z")
_MAX_STORED_TEXT_BYTES = 1024
_MAX_TIMESTAMP_BYTES = 64


def _utf8_len_exceeds(value: str, limit: int) -> bool:
    if len(value) > limit:
        return True
    if value.isascii():
        return False
    return len(value.encode("utf-8")) > limit


def _is_valid_run_segment(segment: str) -> bool:
    return bool(segment) and segment[0] != "0" and segment.isascii() and segment.isdigit()


def _bounded_utf8(value: str, limit: int) -> str:
    if len(value) <= limit and value.isascii():
        return value
    return value.encode("utf-8")[:limit].decode("utf-8", "ignore")


def child_run_segments(parent_session_id: str, run_id: str | None) -> tuple[int, ...]:
    """Map one public child id to its validated numeric directory segments."""
    if run_id is None:
        return ()
    if type(parent_session_id) is not str or not parent_session_id:
        raise ValueError("invalid parent session id")
    if type(run_id) is not str or _utf8_len_exceeds(run_id, _MAX_RUN_ID_BYTES):
        raise ValueError("invalid child run id")
    prefix_len = len(parent_session_id)
    if (
        len(run_id) <= prefix_len
        or run_id[prefix_len] != ":"
        or not run_id.startswith(parent_session_id)
    ):
        raise ValueError("child run id has the wrong parent")
    segments = run_id[prefix_len + 1 :].split(":")
    if not 1 <= len(segments) <= _MAX_RUN_DEPTH:
        raise ValueError("invalid child run id depth")
    if not all(_is_valid_run_segment(segment) for segment in segments):
        raise ValueError("invalid child run id segment")
    return tuple(int(segment) for segment in segments)


def parse_child_run_id(parent_session_id: str, run_id: str) -> tuple[int, str | None]:
    """Validate a public run id and return its leaf number and parent id."""
    if type(parent_session_id) is not str or not parent_session_id:
        raise ValueError("invalid parent session id")
    if type(run_id) is not str or _utf8_len_exceeds(run_id, _MAX_RUN_ID_BYTES):
        raise ValueError("invalid child run id")
    prefix_len = len(parent_session_id)
    if (
        len(run_id) <= prefix_len
        or run_id[prefix_len] != ":"
        or not run_id.startswith(parent_session_id)
    ):
        raise ValueError("child run id has the wrong parent")
    segments = run_id[prefix_len + 1 :].split(":")
    if not 1 <= len(segments) <= _MAX_RUN_DEPTH:
        raise ValueError("invalid child run id depth")
    if not all(_is_valid_run_segment(segment) for segment in segments):
        raise ValueError("invalid child run id segment")
    return int(segments[-1]), run_id.rpartition(":")[0] if len(segments) > 1 else None


def run_row_identity(run_id: str) -> tuple[str, str | None]:
    """The one owner of a child-run row's identity: its top-level session id and
    its parent run id (null for a direct child, whose parent is the session).
    Lenient by design: it derives, never validates. Callers that need a validated
    id call ``parse_child_run_id`` at the trust boundary first."""
    first = run_id.find(":")
    if first == -1:
        return run_id, None
    last = run_id.rfind(":")
    return run_id[:first], run_id[:last] if last != first else None


def verify_child_run_directory(directory_fd: int, run_id: str) -> None:
    """Verify that a pinned child directory belongs to the selected public id."""
    from ..checkpoints import load_session_json
    from ..session_files import read_session_file

    value = load_session_json(read_session_file(directory_fd, "agent_lifecycle.json"))
    if not isinstance(value, Mapping) or value.get("handle") != run_id:
        raise ValueError("child directory identity does not match child run id")


def validate_child_run_started_data(data: Mapping[str, Any]) -> None:
    """Validate the bounded internal start-row payload."""
    reject_unknown_keys(data, "child_run")
    run_id = data.get("run_id")
    parent_run_id = data.get("parent_run_id")
    name = data.get("name")
    task = data.get("task")
    started_at = data.get("started_at")
    if (
        type(run_id) is not str
        or not run_id
        or _utf8_len_exceeds(run_id, _MAX_RUN_ID_BYTES)
        or (parent_run_id is not None and type(parent_run_id) is not str)
        or parent_run_id == ""
        or type(task) is not str
        or not task
        or _utf8_len_exceeds(task, _MAX_STORED_TEXT_BYTES)
        or type(started_at) is not str
        or not started_at
        or _utf8_len_exceeds(started_at, _MAX_TIMESTAMP_BYTES)
        or (
            name is not None
            and (
                type(name) is not str
                or not name
                or _utf8_len_exceeds(name, _MAX_STORED_TEXT_BYTES)
            )
        )
    ):
        raise ValueError("invalid child run started payload")
    parts = run_id.split(":")
    if (
        len(parts) < 2
        or len(parts) - 1 > _MAX_RUN_DEPTH
        or not all(_is_valid_run_segment(part) for part in parts[1:])
    ):
        raise ValueError("invalid child run id")
    expected_parent = ":".join(parts[:-1]) if len(parts) > 2 else None
    if parent_run_id != expected_parent:
        raise ValueError("invalid child run parent")


class ChildRunStoreMixin:
    # process-local, never persisted: the runner sets it before the child starts
    accepts_follow_ups: bool = False

    def append_child_run_started(
        self: ConversationStore,
        run_id: str,
        parent_run_id: str | None,
        name: str | None,
        task: str,
        started_at: str,
    ) -> ConversationEntry:
        data: dict[str, Any] = {
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "task": _bounded_utf8(task, _MAX_STORED_TEXT_BYTES),
            "started_at": started_at,
        }
        if name is not None:
            data["name"] = _bounded_utf8(name, _MAX_STORED_TEXT_BYTES)
        return self._append_row("child_run_started", data)

    async def append_child_run_started_async(
        self: ConversationStore,
        run_id: str,
        parent_run_id: str | None,
        name: str | None,
        task: str,
        started_at: str,
        *,
        on_persisted: Callable[[], None] | None = None,
    ) -> ConversationEntry:
        """Append the spawn row off-loop and publish it before returning."""
        return await self._commit_storage_command(
            _AppendChildRunStartedCommand(
                run_id=run_id,
                parent_run_id=parent_run_id,
                name=name,
                task=task,
                started_at=started_at,
                callback=on_persisted,
            )
        )
