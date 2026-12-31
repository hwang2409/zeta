"""The agent tool's `worktree` argument: create the child's worktree, and remove it only when nothing can be lost."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

import zeta.runtime.loop as agent_loop_module
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import OfflineBackend
from tests.support.owned import await_or_fail
from tests.support.processes import read_pid_file
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolSchema,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.worktrees import child as child_worktree

GUARD = 30


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, check=True, timeout=GUARD, capture_output=True, text=True,
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A checkout whose main is pushed to a bare remote."""
    remote, root = tmp_path / "remote.git", tmp_path / "repo"
    git(tmp_path, "init", "-q", "--bare", str(remote))
    git(tmp_path, "init", "-q", "-b", "main", str(root))
    (root / ".gitignore").write_text(".worktrees/\n.venv/\n.env\n")
    (root / "README").write_text("base\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "-q", "origin", "main")
    return root


def receipts(repo: Path) -> list[Path]:
    return sorted((repo / ".git/worktree-receipts").glob("*.json"))


def commit(path: Path, name: str) -> None:
    (path / name).write_text(name)
    git(path, "add", name)
    git(path, "commit", "-qm", name)


def nested(repo: Path, path: Path) -> None:
    # the base .gitignore ignores .worktrees/, so git status in the outer worktree cannot see it
    git(repo, "worktree", "add", "-q", "-b", "inner", str(path / ".worktrees/inner"), "main")


# (change made in the child's worktree, owner asking to remove, expected state prefix)
CASES = {
    "head-is-base": (lambda repo, path: None, "removed"),
    "pushed": (lambda repo, path: (commit(path, "a"), git(path, "push", "-q", "origin", "HEAD")), "removed"),
    "tracked-change": (lambda repo, path: (path / "README").write_text("changed\n"), "kept: "),
    "untracked": (lambda repo, path: (path / "new.txt").write_text("x"), "kept: "),
    "unpushed": (lambda repo, path: (commit(path, "a"), commit(path, "b")), "kept: 2 unpushed commits on w1"),
    "nested-worktree": (nested, "kept: "),
}


@pytest.mark.parametrize("case", CASES)
def test_release_removes_only_worktrees_with_nothing_to_lose(repo: Path, case: str) -> None:
    change, expected = CASES[case]
    record = child_worktree.create_worktree(child_worktree.WorktreeRequest("w1", "main", "w1"), repo, "parent:1")
    path = Path(record["path"])
    change(repo, path)

    state, line = child_worktree.release(record, "parent:1", ())

    assert state.startswith(expected), line
    assert path.exists() == (expected != "removed"), line
    assert bool(receipts(repo)) == (expected != "removed")
    assert "w1" in git(repo, "branch", "--list", "w1"), "the branch always stays"


@pytest.mark.platform
@pytest.mark.parametrize("case", ["leaf-link", "parent-link", "gone"])
def test_release_cleans_receipt_only_for_a_truly_gone_checkout(repo: Path, case: str) -> None:
    record = child_worktree.create_worktree(child_worktree.WorktreeRequest("w1", "main", "w1"), repo, "parent:1")
    path = Path(record["path"])
    receipt, = receipts(repo)
    original = receipt.read_bytes()
    git(repo, "worktree", "remove", str(path))
    target = repo / "absent"
    link = None
    if case == "leaf-link":
        link = path
    elif case == "parent-link":
        path.parent.rename(repo / "former-worktrees")
        link = path.parent
    if link is not None:
        link.symlink_to(target, target_is_directory=True)

    state, line = child_worktree.release(record, "parent:1", ())

    if link is None:
        assert state == "removed", line
        assert not receipt.exists()
    else:
        assert state.startswith("kept: "), line
        assert link.readlink() == target
        assert receipt.read_bytes() == original


@pytest.mark.parametrize("relative", [".env", ".venv/private.txt", ".worktrees/unregistered/notes"])
def test_release_preserves_ignored_data(repo: Path, relative: str) -> None:
    record = child_worktree.create_worktree(child_worktree.WorktreeRequest("w1", "main", "w1"), repo, "parent:1")
    private = Path(record["path"]) / relative
    private.parent.mkdir(parents=True, exist_ok=True)
    private.write_text("fixture data")

    state, _ = child_worktree.release(record, "parent:1", ())

    assert private.is_file(), f"release deleted ignored fixture data: {relative} ({state})"
    assert private.read_text() == "fixture data" and receipts(repo)
    assert state.startswith("kept: ") and "ignored paths" in state


def test_release_keeps_a_worktree_of_another_owner_or_in_use(repo: Path) -> None:
    record = child_worktree.create_worktree(child_worktree.WorktreeRequest("w1", "main", "w1"), repo, "parent:1")

    state, _ = child_worktree.release(record, "parent:2", ())
    assert state == "kept: owned by 'parent:1', not 'parent:2'"
    state, _ = child_worktree.release(record, "parent:1", (str(Path(record["path"]) / "sub"),))
    assert state.startswith("kept: a running agent works in")
    assert Path(record["path"]).is_dir() and receipts(repo)


class WorktreeChildBackend(OfflineBackend):
    """The parent calls agent once; the child runs one bash command, then answers."""

    def __init__(self, arguments: dict[str, object], child_command: str | None = None) -> None:
        self.arguments = {"prompt": "child-work", "description": "worktree child", **arguments}
        self.child_command = child_command

    @owned_completion
    async def complete(self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            block.text for message in reversed(messages) if message.role is MessageRole.USER
            for block in message.content if isinstance(block, TextContent)
        )
        pending = messages[-1].role is MessageRole.TOOL_RESULT
        if last_user == "start" and not pending:
            blocks = [ToolUseContent(ToolCall("child-1", "agent", dict(self.arguments)))]
        elif last_user == "child-work" and not pending and self.child_command is not None:
            blocks = [ToolUseContent(ToolCall("child-bash", "bash", {"command": self.child_command}))]
        else:
            blocks = [TextContent("child done" if last_user == "child-work" else "done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, blocks))


async def spawn(tmp_path: Path, repo: Path, arguments: dict[str, object], child_command: str | None = None) -> tuple[ToolResult, dict]:
    store = ConversationStore(tmp_path / "sessions", cwd=repo)
    loop = AgentLoop(WorktreeChildBackend(arguments, child_command), store, max_turns=2, skill_catalog=SkillCatalog.empty())
    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
        result = next(message.tool_result for message in branch_messages(store) if message.tool_result)
    finally:
        await loop.close()
        store.close()
    lifecycles = list((store.session_dir / "agents").glob("*/agent_lifecycle.json"))
    return result, json.loads(lifecycles[0].read_text()) if lifecycles else {}


@pytest.mark.asyncio
async def test_child_runs_in_its_worktree_and_a_clean_one_is_removed(tmp_path: Path, repo: Path) -> None:
    base_sha = git(repo, "rev-parse", "HEAD").strip()
    result, lifecycle = await spawn(tmp_path, repo, {"worktree": {"name": "w1", "base": "main"}}, "pwd > ../w1-pwd")

    assert result.is_error is not True, result.content
    path = repo / ".worktrees/w1"
    assert Path((repo / ".worktrees/w1-pwd").read_text().strip()).resolve() == path.resolve()
    assert lifecycle["cwd"] == str(path)
    assert lifecycle["worktree"] == {
        "name": "w1",
        "path": str(path),
        "branch": "w1",
        "base": "main",
        "base_sha": base_sha,
        "state": "removed",
    }
    assert not path.exists() and not receipts(repo)


@pytest.mark.asyncio
async def test_child_worktree_with_new_files_is_kept(tmp_path: Path, repo: Path) -> None:
    _, lifecycle = await spawn(tmp_path, repo, {"worktree": {"name": "w1", "base": "main", "branch": "b1"}}, "touch work.txt")

    assert lifecycle["worktree"]["state"].startswith("kept: ") and "untracked" in lifecycle["worktree"]["state"]
    assert (repo / ".worktrees/w1/work.txt").exists() and receipts(repo)


@pytest.mark.asyncio
async def test_background_completion_reports_a_kept_worktree(tmp_path: Path, repo: Path) -> None:
    arguments = {"worktree": {"name": "w1", "base": "main"}, "background": True}
    store = ConversationStore(tmp_path / "sessions", cwd=repo)
    loop = AgentLoop(WorktreeChildBackend(arguments, "touch work.txt"), store, max_turns=2, skill_catalog=SkillCatalog.empty())
    finished = asyncio.Event()
    loop.set_background_event_sink(
        lambda event: finished.set() if event.type is StreamEventType.TOOL_EXECUTION_END and event.data.get("notification_id") else None
    )
    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
        await await_or_fail(finished.wait(), what="background child completion")
        text = store.agent_notifications(pending_only=False)[0].data["text"]
    finally:
        await loop.close()
        store.close()

    assert f"worktree {repo / '.worktrees/w1'} kept: " in text and "untracked" in text, text
    assert (repo / ".worktrees/w1/work.txt").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"worktree": {"name": "w1", "base": "main"}, "cwd": "."}, "pass cwd or worktree, not both"),
        ({"worktree": {"name": "w1", "base": "main"}, "model": "no-such-model"}, "agent error: "),
        ({"worktree": {"name": "w1", "base": "no-such-rev"}}, "agent error: worktree: git rev-parse"),
        ({"worktree": {"name": "../w1", "base": "main"}}, "bad worktree name"),
    ],
)
async def test_refused_spawn_creates_nothing(tmp_path: Path, repo: Path, arguments: dict[str, object], error: str) -> None:
    result, _ = await spawn(tmp_path, repo, arguments)

    assert result.is_error is True and error in result.content, result.content
    assert not (repo / ".worktrees").exists() and not receipts(repo)
    assert not git(repo, "branch", "--list", "w1")


@pytest.mark.asyncio
async def test_failed_child_setup_removes_its_new_worktree(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_init = agent_loop_module.AgentLoop.__init__
    parents: list[AgentLoop] = []

    def fail_child_init(self: AgentLoop, *args: object, **kwargs: object) -> None:
        if parents:
            raise RuntimeError("child setup failed")
        parents.append(self)
        original_init(self, *args, **kwargs)

    # test-contract: seam fail the child loop build, the last setup step before the child owns its worktree.
    monkeypatch.setattr(agent_loop_module.AgentLoop, "__init__", fail_child_init)
    result, _ = await spawn(tmp_path, repo, {"worktree": {"name": "w1", "base": "main"}})

    assert result.is_error is True and "child setup failed" in result.content, result.content
    assert not (repo / ".worktrees/w1").exists() and not receipts(repo)
    assert git(repo, "branch", "--list", "w1"), "the branch always stays"


def _git_config_get(cwd: Path, key: str) -> str | None:
    proc = subprocess.run(
        ["git", "config", "--get", key],
        cwd=cwd,
        check=False,
        timeout=GUARD,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def test_create_sets_upstream_from_base_remote_or_sole_remote(tmp_path: Path, repo: Path) -> None:
    # Base on upstream/main in a multi-remote repo selects upstream.
    upstream = tmp_path / "upstream.git"
    git(tmp_path, "init", "-q", "--bare", str(upstream))
    git(repo, "remote", "add", "upstream", str(upstream))
    git(repo, "push", "-q", "upstream", "main")
    git(repo, "fetch", "-q", "upstream")

    child_worktree.create_worktree(child_worktree.WorktreeRequest("w-up", "upstream/main", "feat/up"), repo, "parent:1")
    assert _git_config_get(repo, "branch.feat/up.remote") == "upstream"
    assert _git_config_get(repo, "branch.feat/up.merge") == "refs/heads/feat/up"

    # Base as a SHA in a multi-remote repo is ambiguous: no upstream, no error.
    head_sha = git(repo, "rev-parse", "HEAD").strip()
    child_worktree.create_worktree(child_worktree.WorktreeRequest("w-ambig", head_sha, "feat/ambig"), repo, "parent:1")
    assert _git_config_get(repo, "branch.feat/ambig.remote") is None
    assert _git_config_get(repo, "branch.feat/ambig.merge") is None

    # Base as a SHA in a single-remote repo selects that sole remote.
    git(repo, "remote", "remove", "upstream")
    child_worktree.create_worktree(child_worktree.WorktreeRequest("w-sha", head_sha, "feat/sha"), repo, "parent:1")
    assert _git_config_get(repo, "branch.feat/sha.remote") == "origin"
    assert _git_config_get(repo, "branch.feat/sha.merge") == "refs/heads/feat/sha"

    # Repo with no remote sets no upstream and raises no error.
    no_remote = tmp_path / "no-remote"
    git(tmp_path, "init", "-q", "-b", "main", str(no_remote))
    (no_remote / "README").write_text("base\n")
    git(no_remote, "add", ".")
    git(no_remote, "commit", "-qm", "base")
    child_worktree.create_worktree(child_worktree.WorktreeRequest("w-none", "main", "feat/none"), no_remote, "parent:1")
    assert _git_config_get(no_remote, "branch.feat/none.remote") is None
    assert _git_config_get(no_remote, "branch.feat/none.merge") is None


def test_create_allows_plain_git_push_without_u(tmp_path: Path, repo: Path) -> None:
    record = child_worktree.create_worktree(child_worktree.WorktreeRequest("w-push", "main", "feat/push"), repo, "parent:1")
    wt = Path(record["path"])
    commit(wt, "pushed.txt")
    pushed_sha = git(wt, "rev-parse", "HEAD").strip()

    git(wt, "-c", "push.autoSetupRemote=false", "push", "-q")

    remote_sha = git(tmp_path / "remote.git", "rev-parse", "refs/heads/feat/push").strip()
    assert remote_sha == pushed_sha


def test_create_succeeds_without_upstream_when_config_lock_is_held(repo: Path) -> None:
    lock_file = repo / ".git" / "config.lock"
    lock_file.write_text("")
    try:
        record = child_worktree.create_worktree(
            child_worktree.WorktreeRequest("w-locked", "main", "feat/locked"), repo, "parent:1"
        )
    finally:
        lock_file.unlink(missing_ok=True)

    assert Path(record["path"]).is_dir()
    assert (repo / ".git/worktree-receipts/w-locked.json").is_file()
    assert _git_config_get(repo, "branch.feat/locked.remote") is None
    assert _git_config_get(repo, "branch.feat/locked.merge") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("epoch", "how", "reason"), [
    (34, "agent_cancel", None),
    (35, "agent_cancel", "superseded"),
    # the child's task is canceled before any owner cancel is recorded
    (35, "task_cancel", "caller_aborted"),
])
async def test_canceled_child_keeps_its_clean_worktree_and_records_why(
    tmp_path: Path, repo: Path, epoch: int, how: str, reason: str | None,
) -> None:
    from zeta.core.abort import AbortSignal
    from zeta.tools.agent_control import agent_cancel

    # Pin the home manifest before first open: epoch 35 records the reason and HEAD; 34 keeps the tree only.
    (tmp_path / "storage-format.json").write_text(json.dumps({"writer_epoch": epoch}) + "\n")
    ready = repo / ".worktrees/w1-ready"
    arguments = {"worktree": {"name": "w1", "base": "main"}, "background": True}
    store = ConversationStore(tmp_path / "sessions", cwd=repo)
    loop = AgentLoop(
        WorktreeChildBackend(arguments, f"echo $$ > {ready} && sleep 60"), store, max_turns=2,
        skill_catalog=SkillCatalog.empty(),
    )
    finished = asyncio.Event()
    loop.set_background_event_sink(
        lambda event: finished.set() if event.type is StreamEventType.TOOL_EXECUTION_END and event.data.get("notification_id") else None
    )

    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
        await read_pid_file(ready)  # the child is inside its long command
        lifecycle_path = next((store.session_dir / "agents").glob("*/agent_lifecycle.json"))
        handle = json.loads(lifecycle_path.read_text())["handle"]
        if how == "agent_cancel":
            result = await await_or_fail(
                agent_cancel(loop.tool_registry, {"handle": handle, "reason": "superseded"}, AbortSignal()),
                what="cancel the child",
            )
            assert result["structuredContent"]["status"] == "cancellation_confirmed", result
        else:
            (child_task,) = [task for task in asyncio.all_tasks() if task.get_coro().__name__ == "run_child"]
            child_task.cancel()
        await await_or_fail(finished.wait(), what="background child completion")
        text = store.agent_notifications(pending_only=False)[0].data["text"]
    finally:
        await loop.close()
        store.close()

    path = repo / ".worktrees/w1"
    assert path.is_dir() and receipts(repo), "a canceled child's clean worktree must be kept for recovery"
    lifecycle = json.loads(lifecycle_path.read_text())
    head = git(path, "rev-parse", "HEAD").strip()
    assert lifecycle["state"] == "canceled"
    assert lifecycle["worktree"]["state"] == "kept: canceled"
    if epoch >= 35:
        from zeta.tui.layout import _child_state_label, _child_worktree_label

        assert lifecycle["cancel_reason"] == reason
        assert (lifecycle["worktree"]["head"], lifecycle["worktree"]["dirty"]) == (head, False)
        # the viewed child's status bar
        assert _child_state_label(lifecycle) == f"canceled: {reason.replace('_', ' ')}"
        assert _child_worktree_label(lifecycle) == f"wt w1 @{head[:12]} clean (kept: canceled)"
    else:
        assert "cancel_reason" not in lifecycle and "head" not in lifecycle["worktree"], "an older home stores no new keys"
    assert f"worktree {path} kept (canceled): HEAD {head[:12]}, clean" in text, text
