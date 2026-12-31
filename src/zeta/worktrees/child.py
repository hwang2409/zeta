"""Where an agent call starts its child: the caller's directory, an explicit cwd, or a new worktree.

A worktree created for the child is owned through a receipt (`zeta.worktrees`, owner = child
handle). Its lifecycle records `worktree: {name, path, branch}` so removal works after resume;
the end result is recorded as `worktree.state` (`removed` or `kept: <reason>`).
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import subprocess
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..core.child_spawn_operation import (
    ChildSpawnLockKind,
    RepositoryIdentity,
    WorktreeReservation,
    WorktreeTarget,
    assert_off_loop_child_spawn,
    track_child_spawn_lock,
)
from ..core.store._async_writes import _RecordWorktreeStateCommand
from ..runtime.offload import await_joined_offload
from ..tools._shared.cwd_state import require_bash_cwd
from . import (
    NAME,
    Refused,
    Repo,
    ReservedTarget,
    ResolvedRepository,
    create,
    remove_finished,
    reserve_or_recover_worktree,
    resolve_repository_root,
    resolve_worktree_target,
    verify_existing_worktree,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorktreeRequest:
    name: str
    base: str
    branch: str
    # The checkout root a serve controller named; None means the repository of the caller's bash cwd.
    repository: str | None = None

    def repo(self, cwd: Path | None) -> Repo:
        """The repository to create in; a named root must be exactly a checkout root. Blocks on git."""
        if self.repository is not None:
            return resolve_repository_root(self.repository)
        assert cwd is not None
        return Repo(cwd)


@dataclass(frozen=True, slots=True)
class ReservedWorktree:
    """Proved worktree reservation ready to adopt into ChildDirectory and lifecycle."""

    outcome: Literal["created", "adopted_without_receipt", "adopted_with_receipt"]
    target: WorktreeTarget
    owner: str
    record: dict[str, str]


def _parse_request(value: object, *, allow_repository: bool) -> WorktreeRequest | str:
    """`repository` is a serve-controller field (validated by the handler); an agent tool call cannot set it."""
    keys = {"name", "base", "branch", "repository"} if allow_repository else {"name", "base", "branch"}
    if type(value) is not dict or not {"name", "base"} <= value.keys() <= keys:
        return "worktree must be an object with name, base, and optional branch"
    name, base, branch = value["name"], value["base"], value.get("branch", value["name"])
    if not all(type(item) is str and item.strip() for item in (name, base, branch)):
        return "worktree name, base, and branch must be nonempty strings"
    if not NAME.fullmatch(name):
        return f"bad worktree name {name!r}: use letters, digits, '.', '_', '-'"
    repository = value.get("repository")
    if repository is not None and type(repository) is not str:
        return "worktree repository must be a string"
    return WorktreeRequest(name, base, branch, repository)


def resolve_target(request: WorktreeRequest, repository_cwd: Path | None) -> WorktreeTarget:
    """Resolve immutable repository identity, exact path, branch, and base SHA off-loop."""
    assert_off_loop_child_spawn("worktree target resolution")
    resolved = resolve_worktree_target(
        request.repo(repository_cwd), name=request.name, base=request.base, branch=request.branch
    )
    return WorktreeTarget(
        repository=RepositoryIdentity(
            root=str(resolved.repository.root),
            common_dir=str(resolved.repository.common_dir),
            device=resolved.repository.device,
            inode=resolved.repository.inode,
        ),
        worktree=WorktreeReservation(
            name=resolved.name,
            path=str(resolved.path),
            branch=resolved.branch,
            base=request.base,
            base_sha=resolved.base_sha,
        ),
    )


async def resolve_target_async(
    request: WorktreeRequest, repository_cwd: Path | None
) -> WorktreeTarget:
    """Resolve an immutable worktree target off-loop without detaching on cancellation."""
    return await await_joined_offload(resolve_target, request, repository_cwd)


def reserve_or_recover(
    target: WorktreeTarget,
    owner: str,
    *,
    owner_pid: int | None = None,
    require_head_at_base: bool = True,
    after_worktree_add: Callable[[Path], None] | None = None,
) -> ReservedWorktree:
    """Create or recover one reserved worktree off-loop under the per-name lock order."""
    assert_off_loop_child_spawn("worktree reserve or recovery")
    reserved_target = ReservedTarget(
        repository=ResolvedRepository(
            root=Path(target.repository.root),
            common_dir=Path(target.repository.common_dir),
            device=target.repository.device,
            inode=target.repository.inode,
        ),
        name=target.name,
        path=Path(target.path),
        branch=target.branch,
        base_sha=target.base_sha,
        base=target.base,
    )
    with track_child_spawn_lock(ChildSpawnLockKind.WORKTREE_NAME, enter_shape_rank=True):
        result = reserve_or_recover_worktree(
            reserved_target,
            owner=owner,
            owner_pid=os.getpid() if owner_pid is None else owner_pid,
            require_head_at_base=require_head_at_base,
            after_worktree_add=after_worktree_add,
        )
    return ReservedWorktree(
        outcome=result.outcome,
        target=target,
        owner=owner,
        record={
            "name": target.name,
            "path": target.path,
            "branch": target.branch,
            "base": target.base,
            "base_sha": target.base_sha,
        },
    )


async def reserve_or_recover_async(
    target: WorktreeTarget,
    owner: str,
    *,
    owner_pid: int | None = None,
    require_head_at_base: bool = True,
    after_worktree_add: Callable[[Path], None] | None = None,
) -> ReservedWorktree:
    """Create or recover one reserved worktree off-loop without detaching on cancellation."""
    return await await_joined_offload(
        reserve_or_recover,
        target,
        owner,
        owner_pid=owner_pid,
        require_head_at_base=require_head_at_base,
        after_worktree_add=after_worktree_add,
    )


def verify_adopted(
    target: WorktreeTarget,
    owner: str,
    *,
    require_head_at_base: bool = False,
) -> dict[str, Any]:
    """Verify an already-adopted worktree/receipt off-loop without creating or mutating."""
    assert_off_loop_child_spawn("worktree adopted verification")
    reserved_target = ReservedTarget(
        repository=ResolvedRepository(
            root=Path(target.repository.root),
            common_dir=Path(target.repository.common_dir),
            device=target.repository.device,
            inode=target.repository.inode,
        ),
        name=target.name,
        path=Path(target.path),
        branch=target.branch,
        base_sha=target.base_sha,
        base=target.base,
    )
    with track_child_spawn_lock(ChildSpawnLockKind.WORKTREE_NAME, enter_shape_rank=True):
        return verify_existing_worktree(
            reserved_target,
            owner=owner,
            require_head_at_base=require_head_at_base,
        )


async def verify_adopted_async(
    target: WorktreeTarget,
    owner: str,
    *,
    require_head_at_base: bool = False,
) -> dict[str, Any]:
    """Verify an already-adopted worktree/receipt off-loop without detaching on cancellation."""
    return await await_joined_offload(
        verify_adopted,
        target,
        owner,
        require_head_at_base=require_head_at_base,
    )


def create_worktree(
    request: WorktreeRequest,
    repo_cwd: Path | None,
    owner: str,
    *,
    include_base_sha: bool = False,
) -> dict[str, str]:
    """Create the worktree in the requested repository (else that of repo_cwd); Refused creates nothing. Blocks on git."""
    receipt = create(request.repo(repo_cwd), request.name, branch=request.branch, base=request.base, owner=owner, owner_pid=os.getpid())
    record = {"name": request.name, "path": receipt["path"], "branch": request.branch}
    if include_base_sha:
        record["base"] = request.base
        record["base_sha"] = receipt["base"]
    return record


class ChildDirectory:
    """The starting directory of one agent call's child, and the worktree it created until a child owns it."""

    def __init__(self) -> None:
        self.cwd_override: str | None = None
        self.request: WorktreeRequest | None = None
        self.record: dict[str, str] | None = None
        self._pending = False
        self._owner = ""
        self._run_owner: Any = None

    async def prepare(self, arguments: dict[str, Any], loop: Any, preset: Any, *, external: bool) -> tuple[str, bool] | None:
        """Read cwd and worktree and resolve an explicit cwd; returns (error text, public detail) on refusal."""
        cwd, worktree = arguments.get("cwd"), arguments.get("worktree")
        if worktree is not None:
            if cwd is not None:
                return "agent error: pass cwd or worktree, not both", False
            if loop.plan_mode:
                return "agent error: worktree is unavailable in plan mode; it creates a git worktree", False
            request = _parse_request(worktree, allow_repository=external)
            if isinstance(request, str):
                return f"agent error: {request}", False
            self.request = request
        elif cwd is None and preset.requires_cwd:
            return f"agent error: preset {preset.name!r} requires cwd; pass the intended worktree path", True
        elif cwd is not None:
            if type(cwd) is not str or not cwd.strip():
                return "agent error: cwd must be a nonempty string", False
            registry = loop.tool_registry

            def resolve_cwd() -> str:
                if external and not Path(cwd).is_absolute():
                    raise ValueError("cwd must be absolute")
                candidate = Path(cwd).expanduser()
                if not candidate.is_absolute():
                    candidate = require_bash_cwd(registry.bash_cwd) / candidate
                resolved = Path(os.path.abspath(candidate))
                if not resolved.is_dir():
                    raise ValueError(f"cwd is not an existing directory: {resolved}")
                return str(resolved)

            try:
                self.cwd_override = await asyncio.to_thread(resolve_cwd)
            except (OSError, RuntimeError, ValueError) as exc:
                return f"agent error: {exc}", False
        return None

    async def create(self, registry: Any, owner: str) -> str | None:
        """Create the requested worktree in its repository (default: the caller's bash cwd); returns the refusal."""
        request = self.request
        if request is None:
            return None

        def run() -> None:
            # Kept before the call returns, so a cancel during the git call still discards it.
            self.record = create_worktree(
                request,
                require_bash_cwd(registry.bash_cwd) if request.repository is None else None,
                owner,
                include_base_sha=True,
            )
            self._owner, self._pending, self.cwd_override = owner, True, self.record["path"]

        try:
            await await_joined_offload(run)
        except (Refused, OSError, ValueError) as error:
            return str(error)
        return None

    def adopt(self, reservation: ReservedWorktree) -> dict[str, str]:
        """Install a proved reserved/recovered worktree onto this ChildDirectory."""
        self.request = WorktreeRequest(
            reservation.target.name,
            reservation.target.base,
            reservation.target.branch,
        )
        self.record = dict(reservation.record)
        self.cwd_override = reservation.target.path
        self._owner = reservation.owner
        self._pending = True
        return dict(self.record)

    def keep_if_suspended(self, run_owner: Any) -> None:
        """A setup canceled into suspension leaves the worktree to the resumed child."""
        self._run_owner = run_owner

    def installed(self) -> None:
        self._pending = False

    async def discard(self) -> None:
        if not self._pending or (self._run_owner is not None and self._run_owner.suspending):
            return
        self._pending = False
        assert self.record is not None
        state, line = await await_joined_offload(release, self.record, self._owner, ())
        if state != "removed":
            logger.warning("child setup ended; %s", line)


def owns_child_directory[**P, R](start: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    """Give the call a ChildDirectory; a worktree no child was installed to own is removed when it ends."""

    @functools.wraps(start)
    async def run(*args: P.args, **kwargs: P.kwargs) -> R:
        directory = ChildDirectory()
        try:
            return await start(*args, **kwargs, directory=directory)
        finally:
            await directory.discard()
    return run


def read_record(lifecycle: dict | None) -> dict[str, str] | None:
    record = (lifecycle or {}).get("worktree")
    if type(record) is not dict or not all(type(record.get(key)) is str for key in ("name", "path", "branch")):
        return None
    return record


def release(record: dict[str, str], owner: str, busy_cwds: Iterable[str]) -> tuple[str, str]:
    """Remove a finished child's worktree when nothing can be lost; else keep it. Blocks on git.

    Returns (state, line): state is `removed` or `kept: <reason>`; line is the report for the parent.
    """
    path = Path(record["path"])
    try:
        busy = next((cwd for cwd in busy_cwds if Path(cwd).resolve().is_relative_to(path.resolve())), None)
        if busy is not None:
            raise Refused(f"a running agent works in {busy}")
        remove_finished(Repo(path.parents[1]), record["name"], owner)
    except Refused as error:
        reason = str(error).removeprefix("refusing: ")
        return f"kept: {reason}", f"worktree {path} kept: {reason}."
    except OSError as error:
        return f"kept: {error.strerror or error}", f"worktree {path} kept: {error.strerror or error}."
    return "removed", f"worktree {path} removed (clean; branch {record['branch']} stays)."


@dataclass(frozen=True)
class RetainedWorktree:
    """A canceled child's kept worktree as observed after its tools closed."""

    state: str
    line: str
    head: str | None = None
    dirty: bool | None = None


_INSPECT_TIMEOUT_SECONDS = 5.0


def _read_only_git(path: Path, *args: str) -> str:
    # Never take optional index locks or run fsmonitor hooks in a tree we only report on.
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", *args], cwd=path, capture_output=True, text=True,
        timeout=_INSPECT_TIMEOUT_SECONDS, check=False, env=env,
    )
    if proc.returncode:
        raise Refused(f"git {args[0]} failed")
    return proc.stdout


def retain_canceled(record: dict[str, str], owner: str) -> RetainedWorktree:
    """Keep a canceled child's worktree, clean or not, and read where its work is. Blocks on git.

    Read-only: nothing in the tree, its index, or its branch changes.
    """
    path = Path(record["path"])
    try:
        repo = Repo(path.parents[1])
        receipt = repo.read_receipt(record["name"])
        if receipt is None or receipt.get("owner") != owner or Path(receipt.get("path", "")) != path:
            raise Refused("not owned by this child")
        if not path.is_dir():
            return RetainedWorktree("kept: canceled; missing", f"worktree {path} is missing.")
        head = _read_only_git(path, "rev-parse", "--verify", "HEAD").strip()
        dirty = bool(_read_only_git(path, "status", "--porcelain", "--untracked-files=normal"))
    except (Refused, OSError, subprocess.SubprocessError, ValueError) as error:
        reason = str(error).removeprefix("refusing: ") or type(error).__name__
        return RetainedWorktree(
            f"kept: canceled; unavailable: {reason}"[:512], f"worktree {path} kept (canceled); state unavailable: {reason}.",
        )
    if len(head) not in (40, 64) or any(ch not in "0123456789abcdef" for ch in head):
        return RetainedWorktree("kept: canceled; unavailable: no HEAD", f"worktree {path} kept (canceled); no HEAD.")
    shown = "dirty" if dirty else "clean"
    return RetainedWorktree(
        "kept: canceled", f"worktree {path} kept (canceled): HEAD {head[:12]}, {shown}; branch {record['branch']}.",
        head, dirty,
    )


async def release_finished_worktree(background_owner: Any, child_store: Any, child_instance_id: str) -> str | None:
    """At the child's terminal transition, after its tools are closed, release its worktree once; returns the report line.

    A canceled child's worktree is always kept, with its HEAD and dirty state, so its work can be recovered.
    """
    lifecycle = child_store.agent_lifecycle()
    record = read_record(lifecycle)
    if record is None or "state" in record:
        return None
    head: str | None = None
    dirty: bool | None = None
    if (lifecycle or {}).get("state") == "canceled":
        retained = await await_joined_offload(retain_canceled, record, child_instance_id)
        state, line, head, dirty = retained.state, retained.line, retained.head, retained.dirty
    else:
        busy = background_owner.running_cwds(child_instance_id)
        state, line = await await_joined_offload(release, record, child_instance_id, busy)
    try:
        await child_store._commit_storage_command(_RecordWorktreeStateCommand(state=state, head=head, dirty=dirty))
    except Exception:
        # The report line still reaches the parent; a failed record write must not block the terminal receipt.
        logger.exception("could not record the worktree state of child %s", child_instance_id)
    return line
