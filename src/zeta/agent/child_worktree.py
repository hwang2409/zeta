"""The worktree an agent call creates for its child, and its removal when the child ends.

The child owns `<repo>/.worktrees/<name>` through a receipt (`zeta.worktrees`). Its lifecycle
records `worktree: {name, path, branch}` so removal works after resume; the end result is
recorded as `worktree.state`. The plain functions block on git; the async ones run them in a thread.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import worktrees
from ..core.store._async_writes import _RecordWorktreeStateCommand
from ..runtime.offload import await_joined_offload

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorktreeRequest:
    name: str
    base: str
    branch: str


def parse_request(value: object) -> WorktreeRequest | str:
    """The request, or the error text for a malformed `worktree` argument."""
    if type(value) is not dict or not {"name", "base"} <= value.keys() <= {"name", "base", "branch"}:
        return "worktree must be an object with name, base, and optional branch"
    name, base, branch = value["name"], value["base"], value.get("branch", value["name"])
    if not all(type(item) is str and item.strip() for item in (name, base, branch)):
        return "worktree name, base, and branch must be nonempty strings"
    if not worktrees.NAME.fullmatch(name):
        return f"bad worktree name {name!r}: use letters, digits, '.', '_', '-'"
    return WorktreeRequest(name, base, branch)


def create(request: WorktreeRequest, repo_cwd: Path, owner: str) -> dict[str, str]:
    """Create the worktree in the repository of repo_cwd; worktrees.Refused creates nothing."""
    repo = worktrees.Repo(repo_cwd)
    receipt = worktrees.create(
        repo, request.name, branch=request.branch, base=request.base, owner=owner, owner_pid=os.getpid(),
    )
    return {"name": request.name, "path": receipt["path"], "branch": request.branch}


def read_record(lifecycle: dict | None) -> dict[str, str] | None:
    record = (lifecycle or {}).get("worktree")
    if type(record) is not dict or not all(type(record.get(key)) is str for key in ("name", "path", "branch")):
        return None
    return record


def release(record: dict[str, str], owner: str, busy_cwds: Iterable[str]) -> tuple[str, str]:
    """Remove a finished child's worktree when nothing can be lost; else keep it.

    Returns (state, line): state is `removed` or `kept: <reason>`; line is the report for the parent.
    """
    path = Path(record["path"])
    try:
        busy = next((cwd for cwd in busy_cwds if Path(cwd).resolve().is_relative_to(path.resolve())), None)
        if busy is not None:
            raise worktrees.Refused(f"a running agent works in {busy}")
        worktrees.remove_finished(worktrees.Repo(path.parents[1]), record["name"], owner)
    except worktrees.Refused as error:
        reason = str(error).removeprefix("refusing: ")
        return f"kept: {reason}", f"worktree {path} kept: {reason}."
    except OSError as error:
        return f"kept: {error.strerror or error}", f"worktree {path} kept: {error.strerror or error}."
    return "removed", f"worktree {path} removed (clean; branch {record['branch']} stays)."


class SetupWorktree:
    """The worktree an agent call created, until an installed child owns it."""

    def __init__(self) -> None:
        self._record: dict[str, str] | None = None
        self._owner = ""

    async def create(self, request: WorktreeRequest, repo_cwd: Callable[[], Path], owner: str) -> dict[str, str]:
        def run() -> dict[str, str]:
            # Kept before the result returns, so a cancel during the git call still discards it.
            self._record, self._owner = create(request, repo_cwd(), owner), owner
            return self._record

        return await await_joined_offload(run)

    def installed(self) -> None:
        self._record = None

    async def discard(self) -> None:
        if self._record is None:
            return
        record, self._record = self._record, None
        state, line = await await_joined_offload(release, record, self._owner, ())
        if state != "removed":
            logger.warning("child setup ended; %s", line)


async def release_finished_worktree(loop: Any, child_store: Any, child_instance_id: str) -> str | None:
    """At the child's terminal transition, release its worktree once; returns the report line."""
    record = read_record(child_store.agent_lifecycle())
    if record is None or "state" in record:
        return None
    busy = loop._background_owner.running_cwds(child_instance_id)
    state, line = await await_joined_offload(release, record, child_instance_id, busy)
    try:
        await child_store._commit_storage_command(_RecordWorktreeStateCommand(state=state))
    except Exception:
        # The report line still reaches the parent; a failed record write must not block the terminal receipt.
        logger.exception("could not record the worktree state of child %s", child_instance_id)
    return line
