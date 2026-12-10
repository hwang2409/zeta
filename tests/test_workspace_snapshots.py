from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import threading
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_entries
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, close_owned_app, hang_guard
from zeta.core.checkpoints import workspace as workspace_module
from zeta.core.checkpoints.workspace import (
    DEFAULT_SNAPSHOT_CAP,
    SIZE_NOTICE_THRESHOLD_BYTES,
    SNAPSHOT_MODE_GIT,
    SNAPSHOT_MODE_UNAVAILABLE,
    SNAPSHOT_REF_NAMESPACE,
    SNAPSHOT_SAFETY_REF_NAMESPACE,
    WorkspaceSnapshotStore,
    git_repo_root,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, with_message_origin
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


def _init_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@zeta.local"], cwd=root, check=True
    )
    subprocess.run(["git", "config", "user.name", "zeta test"], cwd=root, check=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=root, check=True)


def _commit_all(root: Path, message: str) -> None:
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=root, check=True)


def _shadow_git(shadow: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", f"--git-dir={shadow}", *args])


def _hash(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_workspace_files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "tracked.txt").write_text("initial tracked\n")
    _commit_all(repo, "initial")
    return repo


def _make_tui(store: ConversationStore) -> TUIApp:
    return TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, color_system="truecolor"),
    )


def test_snapshot_and_restore_round_trip(git_repo: Path, tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")

    (git_repo / "tracked.txt").write_text("staged edit\n")
    (git_repo / "untracked.txt").write_text("untracked payload\n")

    snapshot = store.take(git_repo, label="snap-1")
    assert snapshot.mode == SNAPSHOT_MODE_GIT
    assert snapshot.file_count == 2
    assert snapshot.commit_sha
    assert snapshot.tree_sha

    (git_repo / "tracked.txt").write_text("later drift\n")
    (git_repo / "untracked.txt").unlink()
    (git_repo / "added.txt").write_text("added later\n")

    store.restore(snapshot.id)

    files = _repo_workspace_files(git_repo)
    assert files == {
        "tracked.txt": "staged edit\n",
        "untracked.txt": "untracked payload\n",
    }
    assert store.dirty_paths(git_repo) is None


def test_restore_never_deletes_ignored_files(git_repo: Path, tmp_path: Path) -> None:
    (git_repo / ".gitignore").write_text("build/\n")
    _commit_all(git_repo, "add gitignore")
    (git_repo / "build").mkdir()
    (git_repo / "build" / "artifact.bin").write_text("compiled")

    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    snapshot = store.take(git_repo, label="ignored-safe")

    (git_repo / "tracked.txt").write_text("edited")
    (git_repo / "build" / "artifact.bin").write_text("compiled newer")

    store.restore(snapshot.id)

    assert (git_repo / "build" / "artifact.bin").read_text() == "compiled newer"
    assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"


def test_undo_leaves_excluded_files_and_nested_repos_alone(
    git_repo: Path, tmp_path: Path
) -> None:
    (git_repo / ".git" / "info" / "exclude").write_text("local.env\n")
    (git_repo / "local.env").write_text("TOKEN=v1\n")
    store = WorkspaceSnapshotStore(tmp_path / "session", "session-1")
    try:
        before = store.take(git_repo, label="before")
        (git_repo / "local.env").write_text("TOKEN=v2\n")
        assert store.dirty_paths(git_repo) is None
        nested = git_repo / "nested"
        nested.mkdir()
        _init_repo(nested)
        (nested / "work.txt").write_text("committed\n")
        _commit_all(nested, "nested")
        (nested / "work.txt").write_text("uncommitted\n")
        store.take(git_repo, label="after")

        store.restore(before.id)
        assert (git_repo / "local.env").read_text() == "TOKEN=v2\n"
        assert (nested / "work.txt").read_text() == "uncommitted\n"
    finally:
        store.close()


def _excluded_file_where_folder_was(repo: Path) -> Iterator[Path | None]:
    (repo / "x").mkdir()
    (repo / "x" / "y").write_text("snapshot\n")
    yield
    (repo / "x" / "y").unlink()
    (repo / "x").rmdir()
    (repo / ".git" / "info" / "exclude").write_text("x\n")
    (repo / "x").write_text("excluded work\n")
    yield repo / "x"


def _ignored_files_in_folder_at_file_path(repo: Path) -> Iterator[Path | None]:
    yield
    (repo / "tracked.txt").unlink()
    (repo / "tracked.txt").mkdir()
    (repo / ".git" / "info" / "exclude").write_text("*.log\n")
    (repo / "tracked.txt" / "run.log").write_text("ignored work\n")
    yield repo / "tracked.txt" / "run.log"


def _nested_repo_at_target_path(repo: Path) -> Iterator[Path | None]:
    (repo / "n").mkdir()
    (repo / "n" / "f.txt").write_text("snapshot\n")
    yield
    _init_repo(repo / "n")
    _commit_all(repo / "n", "nested")
    (repo / "n" / "f.txt").write_text("nested work\n")
    yield repo / "n" / "f.txt"


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(_excluded_file_where_folder_was, id="excluded-file-at-folder"),
        pytest.param(_ignored_files_in_folder_at_file_path, id="ignored-in-folder-at-file"),
        pytest.param(_nested_repo_at_target_path, id="nested-repo-at-target"),
    ],
)
def test_undo_refuses_to_destroy_unsnapshotted_content(
    git_repo: Path, tmp_path: Path, scenario
) -> None:
    steps = scenario(git_repo)
    store = WorkspaceSnapshotStore(tmp_path / "session", "session-1")
    try:
        next(steps)
        before = store.take(git_repo, label="before")
        kept = next(steps)
        content = kept.read_text()
        after = store.take(git_repo, label="after")
        refusal = ""
        try:
            store.restore(before.id)
        except workspace_module.WorkspaceSnapshotError as exc:
            refusal = str(exc)
        assert kept.is_file() and kept.read_text() == content, "unsnapshotted work lost"
        assert "no snapshot holds" in refusal
        assert str(kept.relative_to(git_repo)) in refusal
        assert store.current_id == after.id
        assert _shadow_refs(tmp_path / "session", SNAPSHOT_SAFETY_REF_NAMESPACE) == []
    finally:
        store.close()


def _tree_state(root: Path) -> dict[str, object]:
    # Every path under root without following links: the file set undo must keep.
    if not root.exists():
        return {}
    state: dict[str, object] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        if Path(dirpath) == root and ".git" in dirnames:
            dirnames.remove(".git")
        for name in [*dirnames, *filenames]:
            path = Path(dirpath) / name
            rel = str(path.relative_to(root))
            if path.is_symlink():
                state[rel] = ("link", os.readlink(path))
            elif path.is_dir():
                state[rel] = ("dir",)
            else:
                state[rel] = ("file", path.read_bytes())
    return state


def _replace_dir_with_link(repo: Path, target: Path) -> None:
    target.mkdir()
    (target / "b").write_text("link target work\n")
    (repo / "a" / "b").unlink()
    (repo / "a").rmdir()
    (repo / "a").symlink_to(target)


def _setup_tracked_dir(repo: Path, _tmp: Path) -> None:
    (repo / "a").mkdir()
    (repo / "a" / "b").write_text("tracked\n")
    _commit_all(repo, "dir")


def _setup_dir_link(repo: Path, tmp: Path) -> None:
    (tmp / "outside").mkdir()
    (tmp / "outside" / "b").write_text("outside work\n")
    (repo / "a").symlink_to(tmp / "outside")
    _commit_all(repo, "link")


def _setup_deinited_submodule(repo: Path, tmp: Path) -> None:
    source = tmp / "sub-source"
    source.mkdir()
    _init_repo(source)
    (source / "lib.txt").write_text("lib\n")
    _commit_all(source, "lib")
    subprocess.run(
        ["git", "-c", "protocol.file.allow=always", "submodule", "add", "-q",
         str(source), "sub"],
        cwd=repo,
        check=True,
    )
    _commit_all(repo, "add submodule")
    subprocess.run(["git", "submodule", "deinit", "-q", "-f", "sub"], cwd=repo, check=True)


def _setup_case_file(repo: Path, _tmp: Path) -> None:
    (repo / "Foo.txt").write_text("user work\n")
    if not (repo / "foo.txt").exists():
        pytest.skip("case-sensitive filesystem")


def _setup_force_added(repo: Path, _tmp: Path) -> None:
    (repo / ".gitignore").write_text("secret.cfg\n")
    (repo / "secret.cfg").write_text("committed\n")
    subprocess.run(["git", "add", "-f", ".gitignore", "secret.cfg"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "force-add"], cwd=repo, check=True)


def _dir_to_real_dir(repo: Path, _tmp: Path) -> None:
    (repo / "a").unlink()
    (repo / "a").mkdir()
    (repo / "a" / "b").write_text("repo work\n")


def _file_to_dir(repo: Path, _tmp: Path) -> None:
    (repo / "tracked.txt").unlink()
    (repo / "tracked.txt").mkdir()
    (repo / "tracked.txt" / "inner.txt").write_text("user work\n")


@pytest.mark.parametrize(
    ("setup", "change"),
    [
        pytest.param(
            _setup_tracked_dir,
            lambda repo, tmp: _replace_dir_with_link(repo, tmp / "outside"),
            id="tracked-dir-to-outside-link",
        ),
        pytest.param(
            _setup_tracked_dir,
            lambda repo, _tmp: _replace_dir_with_link(repo, repo / "d"),
            id="tracked-dir-to-in-repo-link",
        ),
        pytest.param(
            _setup_deinited_submodule,
            lambda repo, _tmp: (repo / "tracked.txt").write_text("edit\n"),
            id="deinited-submodule",
        ),
        pytest.param(lambda _repo, _tmp: None, _file_to_dir, id="tracked-file-to-dir"),
        pytest.param(_setup_dir_link, _dir_to_real_dir, id="dir-link-to-real-dir"),
        pytest.param(
            _setup_case_file,
            lambda repo, _tmp: (repo / "Foo.txt").rename(repo / "foo.txt"),
            id="untracked-case-only-rename",
        ),
        pytest.param(
            _setup_force_added,
            lambda repo, _tmp: (repo / "secret.cfg").write_text("uncommitted edit\n"),
            id="force-added-ignored-file",
        ),
    ],
)
def test_undo_and_redo_keep_every_file(
    git_repo: Path, tmp_path: Path, setup, change
) -> None:
    setup(git_repo, tmp_path)
    outside = tmp_path / "outside"
    store = WorkspaceSnapshotStore(tmp_path / "session", "session-1")
    try:
        before_state = _tree_state(git_repo)
        before = store.take(git_repo, label="before")
        change(git_repo, tmp_path)
        assert store.dirty_paths(git_repo) is not None
        after_state = _tree_state(git_repo)
        outside_state = _tree_state(outside)
        after = store.take(git_repo, label="after")
        assert store.dirty_paths(git_repo) is None

        store.restore(before.id)
        assert _tree_state(git_repo) == before_state
        assert _tree_state(outside) == outside_state
        assert store.dirty_paths(git_repo) is None
        store.restore(after.id)
        assert _tree_state(git_repo) == after_state
        assert _tree_state(outside) == outside_state
        assert _shadow_refs(tmp_path / "session", SNAPSHOT_SAFETY_REF_NAMESPACE) == []
    finally:
        store.close()


def test_failed_take_after_undo_keeps_redo_point(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    try:
        first = store.take(git_repo, label="v1")
        (git_repo / "tracked.txt").write_text("v2\n")
        second = store.take(git_repo, label="v2")
        store.restore(first.id)

        def fail(*_args: object) -> None:
            raise workspace_module.WorkspaceSnapshotError("git update-index failed")

        with monkeypatch.context() as patch:
            # test-contract: seam a failed shadow capture is the fault under test
            patch.setattr(workspace_module, "_write_shadow_commit", fail)
            with pytest.raises(workspace_module.WorkspaceSnapshotError):
                store.take(git_repo, label="v3")
        redo = store.redo_target()
        assert redo is not None and redo.id == second.id
    finally:
        store.close()
    reopened = WorkspaceSnapshotStore(session_dir, "session-1")
    try:
        reopened.restore(second.id)
        assert (git_repo / "tracked.txt").read_text() == "v2\n"
    finally:
        reopened.close()


def test_snapshot_and_restore_preserve_user_git_state(
    git_repo: Path, tmp_path: Path
) -> None:
    (git_repo / "tracked.txt").write_text("post-init edit")
    index_before = _hash(git_repo / ".git" / "index")
    head_before = (git_repo / ".git" / "HEAD").read_text()
    branches_before = subprocess.check_output(
        ["git", "branch", "-a"], cwd=git_repo, text=True
    )
    reflog_before = subprocess.check_output(
        ["git", "reflog", "HEAD"], cwd=git_repo, text=True
    )

    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    snapshot = store.take(git_repo, label="invariance")
    (git_repo / "tracked.txt").write_text("drift")
    store.restore(snapshot.id)

    assert _hash(git_repo / ".git" / "index") == index_before
    assert (git_repo / ".git" / "HEAD").read_text() == head_before
    assert (
        subprocess.check_output(["git", "branch", "-a"], cwd=git_repo, text=True)
        == branches_before
    )
    assert (
        subprocess.check_output(["git", "reflog", "HEAD"], cwd=git_repo, text=True)
        == reflog_before
    )


def test_shadow_refs_live_outside_the_user_git_repo(
    git_repo: Path, tmp_path: Path
) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    store.take(git_repo, label="hidden")

    branches = subprocess.check_output(
        ["git", "branch", "-a"], cwd=git_repo, text=True
    )
    tags = subprocess.check_output(["git", "tag"], cwd=git_repo, text=True)
    stash = subprocess.check_output(
        ["git", "stash", "list"], cwd=git_repo, text=True
    )
    every_user_ref = subprocess.check_output(
        ["git", "for-each-ref"], cwd=git_repo, text=True
    )

    assert "refs/zeta" not in branches
    assert tags.strip() == ""
    assert stash.strip() == ""
    assert "refs/zeta" not in every_user_ref

    shadow_dir = session_dir / "workspace_shadow.git"
    assert shadow_dir.is_dir()
    shadow_refs = subprocess.check_output(
        ["git", "for-each-ref", "refs/zeta/"],
        cwd=shadow_dir,
        text=True,
        env={**os.environ, "GIT_DIR": str(shadow_dir)},
    )
    assert "refs/zeta/checkpoints/" in shadow_refs


def test_undo_redo_stack_navigation(git_repo: Path, tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")

    (git_repo / "tracked.txt").write_text("v1")
    snap_1 = store.take(git_repo, label="v1")
    (git_repo / "tracked.txt").write_text("v2")
    snap_2 = store.take(git_repo, label="v2")
    (git_repo / "tracked.txt").write_text("v3")
    snap_3 = store.take(git_repo, label="v3")

    assert store.current_id == snap_3.id
    target = store.undo_target()
    assert target and target.id == snap_2.id
    store.restore(snap_2.id)
    assert (git_repo / "tracked.txt").read_text() == "v2"
    target = store.undo_target()
    assert target and target.id == snap_1.id
    store.restore(snap_1.id)
    assert (git_repo / "tracked.txt").read_text() == "v1"

    forward = store.redo_target()
    assert forward and forward.id == snap_2.id
    store.restore(snap_2.id)
    assert (git_repo / "tracked.txt").read_text() == "v2"
    forward = store.redo_target()
    assert forward and forward.id == snap_3.id
    store.restore(snap_3.id)
    assert (git_repo / "tracked.txt").read_text() == "v3"
    assert store.redo_target() is None


def test_dirty_paths_detects_workspace_drift(git_repo: Path, tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    try:
        store.take(git_repo, label="base")
        assert store.dirty_paths(git_repo) is None
        (git_repo / "tracked.txt").write_text("drift\n")
        assert store.dirty_paths(git_repo) is not None
    finally:
        store.close()


def test_dirty_guard_names_the_changed_paths(git_repo: Path, tmp_path: Path) -> None:
    from zeta.tui.checkpoints import _dirty_guard

    store = WorkspaceSnapshotStore(tmp_path / "session", "session-1")
    try:
        store.take(git_repo, label="base")
        (git_repo / "tracked.txt").write_text("drift\n")
        assert _dirty_guard(store, str(git_repo), forced=False) == (
            "workspace has uncommitted edits since the last snapshot (tracked.txt); "
            "re-run with --force to overwrite"
        )
        for name in ("a.txt", "b.txt", "c.txt"):
            (git_repo / name).write_text("new\n")
        assert _dirty_guard(store, str(git_repo), forced=False) == (
            "workspace has uncommitted edits since the last snapshot "
            "(a.txt, b.txt, c.txt and 1 more); re-run with --force to overwrite"
        )
    finally:
        store.close()


def test_non_git_workspace_records_unavailable_snapshot(tmp_path: Path) -> None:
    workspace = tmp_path / "plain"
    workspace.mkdir()
    (workspace / "file.txt").write_text("hi")
    assert git_repo_root(workspace) is None

    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    snapshot = store.take(workspace, label="conv-only")
    assert snapshot.mode == SNAPSHOT_MODE_UNAVAILABLE
    (workspace / "file.txt").write_text("edited")
    restored = store.restore(snapshot.id)
    assert restored.mode == SNAPSHOT_MODE_UNAVAILABLE
    assert (workspace / "file.txt").read_text() == "edited"


def test_snapshot_state_survives_reopen(git_repo: Path, tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    (git_repo / "tracked.txt").write_text("persisted")
    snapshot = store.take(git_repo, label="persist")

    reopened = WorkspaceSnapshotStore(session_dir, "session-1")
    assert reopened.current_id == snapshot.id
    assert reopened.by_id(snapshot.id) is not None


def _make_store(session_dir: Path, cwd: Path) -> ConversationStore:
    return ConversationStore(
        session_dir=session_dir,
        session_id="tui",
        cwd=cwd,
        bash_cwd=cwd,
    )


async def test_slash_checkpoint_captures_workspace(git_repo: Path, tmp_path: Path) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)

    result = await app.slash_checkpoint("save")
    assert "workspace snapshot" in result
    assert "1 files" in result


async def test_slash_fork_restores_tree(git_repo: Path, tmp_path: Path) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    await app.slash_checkpoint("baseline")

    (git_repo / "tracked.txt").write_text("post-checkpoint edit")
    result = await app.slash_fork("baseline --force")
    assert "workspace restored" in result
    assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"
    await close_owned_app(app)


async def test_fork_rebuild_keeps_the_checkpoint_snapshot_detail(
    git_repo: Path, tmp_path: Path
) -> None:
    from rich.text import Text

    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    try:
        app._active_session = app._make_session()
        live = await app.slash_checkpoint("baseline")
        assert "(workspace snapshot: 1 files" in live
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("later")]), MessageOrigin.USER))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("reply")]))

        result = await app.slash_fork("baseline")
        assert result.startswith("forked to checkpoint 'baseline'"), result

        rendered = Text.from_ansi(app._transcript.render(160)).plain
        assert "later" not in rendered, rendered
        assert "checkpoint 'baseline' at seq 3 (workspace snapshot: 1 files" in rendered, rendered
    finally:
        await close_owned_app(app)


@pytest.mark.parametrize("selector", ["1 --force", "baseline --force"])
async def test_refused_fork_restore_writes_no_fork(
    git_repo: Path, tmp_path: Path, selector: str
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    user = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    try:
        (git_repo / "x").mkdir()
        (git_repo / "x" / "y").write_text("snapshot\n")
        await app.slash_checkpoint("baseline")
        app._snapshots().take(git_repo, label="message", checkpoint_entry_id=user.id)
        (git_repo / "x" / "y").unlink()
        (git_repo / "x").rmdir()
        (git_repo / ".git" / "info" / "exclude").write_text("x\n")
        (git_repo / "x").write_text("excluded work\n")

        result = await app.slash_fork(selector)

        assert "no snapshot holds" in result and "run the command again" in result
        assert [entry for entry in branch_entries(store) if entry.type == "fork"] == []
        assert (git_repo / "x").read_text() == "excluded work\n"
    finally:
        await close_owned_app(app)


@pytest.mark.parametrize("selector", ["1 --force", "baseline --force"])
async def test_git_error_forks_conversation_only(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    user = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    try:
        await app.slash_checkpoint("baseline")
        app._snapshots().take(git_repo, label="message", checkpoint_entry_id=user.id)
        (git_repo / "tracked.txt").write_text("post-checkpoint edit")

        def ls_files_fails(repo_root: str) -> list[str]:
            raise workspace_module.WorkspaceSnapshotError("git ls-files failed: broken index")

        # test-contract: seam a git failure is hard to cause portably.
        monkeypatch.setattr(workspace_module, "_tracked_and_untracked", ls_files_fails)
        result = await app.slash_fork(selector)

        # A git error is no refusal: the fork goes on conversation-only and says why.
        assert "forked to" in result
        assert "workspace restore failed: git ls-files failed" in result
        assert "run the command again" not in result
        assert [entry.type for entry in branch_entries(store)].count("fork") == 1
        assert (git_repo / "tracked.txt").read_text() == "post-checkpoint edit"
    finally:
        await close_owned_app(app)


@pytest.mark.parametrize("selector", ["1 --force", "baseline --force"])
async def test_notification_wake_waits_for_fork_restore(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str
) -> None:
    from tests.support.notification_fixtures import seed_completion
    from tests.test_steering import _NotificationBackend
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    user = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    backend = _NotificationBackend()
    app = TUIApp(
        AgentLoop(backend, store, max_turns=3, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=False),
    )
    in_restore = threading.Event()
    release = threading.Event()
    original_restore = WorkspaceSnapshotStore.restore

    def held_restore(self, *args, **kwargs):
        in_restore.set()
        release.wait(hang_guard(10))
        return original_restore(self, *args, **kwargs)

    fork: asyncio.Task[None] | None = None
    try:
        await app.slash_checkpoint("baseline")
        app._snapshots().take(git_repo, label="message", checkpoint_entry_id=user.id)
        (git_repo / "tracked.txt").write_text("post-checkpoint edit")
        # test-contract: seam holds the restore thread so the test owns the window.
        monkeypatch.setattr(WorkspaceSnapshotStore, "restore", held_restore)
        fork = asyncio.create_task(app._submissions.submit_text(f"/fork {selector}"))
        assert await await_or_fail(
            asyncio.to_thread(in_restore.wait, hang_guard(10)), what="fork restore thread"
        )

        seed_completion(
            store, "child-1", child_session_path="/tmp/child-1",
            description="child", status="completed", text="done",
        )
        app._submissions.wake()
        # test-contract: seam the wake's consumer settles once it has dispatched or deferred.
        await await_or_fail(app._submissions._consumer, what="wake dispatch")

        # A model turn in the restore window could edit files under the restore.
        assert app._submissions.provider_task is None
        assert backend.calls == []

        release.set()
        await await_or_fail(fork, what="fork")
        await await_or_fail(backend.call_started[0].wait(), what="delayed wake turn")

        # The wake ran after the fork, on the forked branch, with the notification.
        assert [entry.type for entry in branch_entries(store)].count("fork") == 1
        assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"
        assert "child-1" in str(backend.calls[0])
    finally:
        release.set()
        if fork is not None and not fork.done():
            fork.cancel()
        await close_owned_app(app)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("/checkpoint save", "workspace snapshot"),
        ("/fork baseline", "forked to checkpoint"),
        ("/fork 1", "forked to user message 1"),
        ("/undo", "undone"),
    ],
)
async def test_snapshot_commands_run_git_off_the_event_loop(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, expected: str
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    user = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    on_loop: list[str] = []
    run_git = workspace_module._run_git
    shadow_workspace = WorkspaceSnapshotStore._shadow_workspace

    def record_if_on_loop(what: str) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        on_loop.append(what)

    def watched_run_git(args, **kwargs):
        record_if_on_loop(f"git {args[0]}")
        return run_git(args, **kwargs)

    def watched_shadow_workspace(self, **kwargs):
        record_if_on_loop("shadow workspace")
        return shadow_workspace(self, **kwargs)

    try:
        await app._slash_commands.dispatch_async(app, "/checkpoint baseline")
        app._snapshots().take(git_repo, label="message", checkpoint_entry_id=user.id)
        # test-contract: seam every Git call and shadow-repo lock passes these two functions.
        monkeypatch.setattr(workspace_module, "_run_git", watched_run_git)
        # test-contract: seam the shadow repo lock wraps every other Git step.
        monkeypatch.setattr(WorkspaceSnapshotStore, "_shadow_workspace", watched_shadow_workspace)
        result = await await_or_fail(
            app._slash_commands.dispatch_async(app, command), what=command
        )

        assert expected in result
        # Git work on the loop freezes the TUI for seconds in a large repo.
        assert on_loop == []
    finally:
        await close_owned_app(app)


@pytest.mark.parametrize("interrupt", ["abort", "undo"])
async def test_interrupted_undo_reports_its_restore_once(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: str
) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from tests.support.submissions import await_submission_pipeline
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    user = store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    output = StringIO()
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        console=Console(file=output, force_terminal=False, width=200),
    )
    in_restore = threading.Event()
    release = threading.Event()
    original_restore = WorkspaceSnapshotStore.restore

    def held_restore(self, *args, **kwargs):
        in_restore.set()
        release.wait(hang_guard(10))
        return original_restore(self, *args, **kwargs)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        app._session = app._make_session()
        try:
            await app.slash_checkpoint("baseline")
            app._snapshots().take(git_repo, label="message", checkpoint_entry_id=user.id)
            # test-contract: seam holds the restore thread so the test owns the window.
            monkeypatch.setattr(WorkspaceSnapshotStore, "restore", held_restore)
            app._submissions.submit("/undo")
            assert await await_or_fail(
                asyncio.to_thread(in_restore.wait, hang_guard(10)), what="undo restore thread"
            )
            if interrupt == "abort":
                app.abort_active()
            else:
                app.undo_sent_turn()
            release.set()
            await await_submission_pipeline(app)

            # The restore committed: its result shows once, and /undo is not offered again.
            assert output.getvalue().count("undone to workspace snapshot 'baseline'") == 1, output.getvalue()
            assert app._session.default_buffer.text == ""
        finally:
            release.set()
            await close_owned_app(app)


def test_unreadable_path_refuses_restore(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WorkspaceSnapshotStore(tmp_path / "session", "session-1")
    try:
        (git_repo / "d").mkdir()
        (git_repo / "d" / "f.txt").write_text("snapshot\n")
        before = store.take(git_repo, label="before")
        after = store.take(git_repo, label="after")
        real_lstat = os.lstat
        blocked = git_repo / "d"

        def lstat(path, *args, **kwargs):
            if Path(path) == blocked:
                raise PermissionError(13, "Permission denied", str(path))
            return real_lstat(path, *args, **kwargs)

        # test-contract: seam an unreadable path is hard to make portably (root ignores modes).
        monkeypatch.setattr(workspace_module.os, "lstat", lstat)
        with pytest.raises(workspace_module.WorkspaceRestoreRefused, match="Permission denied"):
            store.restore(before.id)
        with pytest.raises(workspace_module.WorkspaceRestoreRefused, match="Permission denied"):
            store.check_restore(before)
        assert store.current_id == after.id
    finally:
        store.close()


async def test_slash_fork_refuses_dirty_workspace_without_force(
    git_repo: Path, tmp_path: Path
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    await app.slash_checkpoint("baseline")

    (git_repo / "tracked.txt").write_text("drift")
    result = await app.slash_fork("baseline")
    assert "uncommitted edits" in result
    assert "--force" in result
    assert (git_repo / "tracked.txt").read_text() == "drift"


async def test_slash_undo_and_redo_flow(git_repo: Path, tmp_path: Path) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("u1")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("a1")]))
    app = _make_tui(store)
    await app.slash_checkpoint("first")
    (git_repo / "tracked.txt").write_text("edit-1\n")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("u2")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("a2")]))
    await app.slash_checkpoint("second")

    undo_result = await app.slash_undo("")
    assert "undone" in undo_result
    assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"

    redo_result = await app.slash_redo("")
    assert "redone" in redo_result
    assert (git_repo / "tracked.txt").read_text() == "edit-1\n"


async def test_workspace_commands_run_after_a_fork_to_a_user_message(
    git_repo: Path, tmp_path: Path
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("u1")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("a1")]))
    app = _make_tui(store)
    try:
        await app._slash_commands.dispatch_async(app, "/checkpoint first")
        (git_repo / "tracked.txt").write_text("edit-1\n")
        await app._slash_commands.dispatch_async(app, "/checkpoint second")
        forked = await app._slash_commands.dispatch_async(app, "/fork 1 --force")
        assert "forked to user message 1" in forked
        # The branch tip is now the unanswered prompt "u1"; no turn runs.

        checkpoint = await app._slash_commands.dispatch_async(app, "/checkpoint after-fork")
        assert "checkpoint 'after-fork'" in checkpoint, checkpoint
        undo = await app._slash_commands.dispatch_async(app, "/undo")
        assert "undone" in undo, undo
    finally:
        await close_owned_app(app)


async def test_slash_undo_refuses_when_no_earlier_snapshot(
    git_repo: Path, tmp_path: Path
) -> None:
    store = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(store)
    result = await app.slash_undo("")
    assert "no earlier" in result


async def test_slash_checkpoint_soft_fails_on_git_error(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)

    real_run = subprocess.run

    def failing_run(cmd, *args, **kwargs):
        if (
            len(cmd) >= 2
            and cmd[0] == "git"
            and cmd[1] == "update-index"
            and kwargs.get("check")
        ):
            raise subprocess.CalledProcessError(
                returncode=128, cmd=cmd, stderr="fatal: forced failure\n"
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(workspace_module.subprocess, "run", failing_run)
    result = await app.slash_checkpoint("break")
    assert "workspace snapshot skipped" in result
    assert "forced failure" in result
    assert "Traceback" not in result


async def test_slash_undo_soft_fails_on_git_error(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    await app.slash_checkpoint("first")
    (git_repo / "tracked.txt").write_text("edit-1\n")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("u2")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("a2")]))
    await app.slash_checkpoint("second")

    real_run = subprocess.run

    def failing_run(cmd, *args, **kwargs):
        if (
            len(cmd) >= 2
            and cmd[0] == "git"
            and cmd[1] == "read-tree"
            and kwargs.get("check")
        ):
            raise subprocess.CalledProcessError(
                returncode=128, cmd=cmd, stderr="fatal: read-tree boom\n"
            )
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(workspace_module.subprocess, "run", failing_run)
    result = await app.slash_undo("--force")
    assert "workspace restore failed" in result
    assert "undone" not in result
    assert "read-tree boom" in result
    assert "Traceback" not in result


async def test_slash_checkpoint_in_non_git_directory(tmp_path: Path) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent

    workspace = tmp_path / "plain"
    workspace.mkdir()
    (workspace / "hello.txt").write_text("hi")
    store = _make_store(tmp_path / "session", workspace)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    result = await app.slash_checkpoint("noop")
    assert "not a git repository" in result


async def test_snapshot_size_notice_flags_large_working_tree(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.protocol.types import Message, MessageRole, TextContent
    from zeta.tui import checkpoints as checkpoints_module

    monkeypatch.setattr(checkpoints_module, "SIZE_NOTICE_THRESHOLD_BYTES", 8)
    store = _make_store(tmp_path / "session", git_repo)
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("hi")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("hey")]))
    app = _make_tui(store)
    (git_repo / "big.bin").write_bytes(b"0" * 128)
    result = await app.slash_checkpoint("big")
    assert "WARNING: workspace snapshot is large" in result


def test_size_threshold_constant_is_bounded() -> None:
    assert SIZE_NOTICE_THRESHOLD_BYTES == 100 * 1024 * 1024


def _shadow_refs(session_dir: Path, namespace: str) -> list[str]:
    shadow = session_dir / "workspace_shadow.git"
    if not shadow.exists():
        return []
    result = subprocess.check_output(
        ["git", "for-each-ref", "--format=%(refname)", namespace],
        cwd=shadow,
        text=True,
        env={**os.environ, "GIT_DIR": str(shadow)},
    )
    return [line for line in result.splitlines() if line]


def _cat_shadow_file(session_dir: Path, tree_sha: str, entry: str) -> str:
    shadow = session_dir / "workspace_shadow.git"
    return subprocess.check_output(
        ["git", "cat-file", "-p", f"{tree_sha}:{entry}"],
        cwd=shadow,
        text=True,
        env={**os.environ, "GIT_DIR": str(shadow)},
    )


def test_restore_interrupt_leaves_pre_restore_state_recoverable(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    (git_repo / "tracked.txt").write_text("baseline\n")
    (git_repo / "keep.txt").write_text("keep-baseline\n")
    baseline = store.take(git_repo, label="baseline")

    (git_repo / "tracked.txt").write_text("dirty-content\n")
    (git_repo / "keep.txt").write_text("dirty-keep\n")
    (git_repo / "new_stale.txt").write_text("only-in-dirty\n")

    real_run_git = workspace_module._run_git

    def interrupt_at(target: str):
        def wrapper(args, **kwargs):
            if args and args[0] == target:
                raise KeyboardInterrupt(f"interrupt at git {target}")
            return real_run_git(args, **kwargs)

        return wrapper

    for target in ("checkout-index", "read-tree"):
        # Reset the working tree to the dirty state each iteration
        (git_repo / "tracked.txt").write_text("dirty-content\n")
        (git_repo / "keep.txt").write_text("dirty-keep\n")
        (git_repo / "new_stale.txt").write_text("only-in-dirty\n")

        monkeypatch.setattr(workspace_module, "_run_git", interrupt_at(target))
        with pytest.raises(KeyboardInterrupt):
            store.restore(baseline.id)
        monkeypatch.setattr(workspace_module, "_run_git", real_run_git)

        # Safety ref must exist and reference blobs matching the pre-restore state
        safety_refs = _shadow_refs(session_dir, SNAPSHOT_SAFETY_REF_NAMESPACE)
        assert safety_refs, f"no safety ref after interrupt at {target}"
        safety_commit = subprocess.check_output(
            ["git", "rev-parse", safety_refs[-1]],
            cwd=session_dir / "workspace_shadow.git",
            text=True,
            env={
                **os.environ,
                "GIT_DIR": str(session_dir / "workspace_shadow.git"),
            },
        ).strip()
        safety_tree = subprocess.check_output(
            ["git", "rev-parse", f"{safety_commit}^{{tree}}"],
            cwd=session_dir / "workspace_shadow.git",
            text=True,
            env={
                **os.environ,
                "GIT_DIR": str(session_dir / "workspace_shadow.git"),
            },
        ).strip()

        # Every dirty file's pre-restore blob is intact and readable
        assert _cat_shadow_file(session_dir, safety_tree, "tracked.txt") == (
            "dirty-content\n"
        )
        assert _cat_shadow_file(session_dir, safety_tree, "keep.txt") == (
            "dirty-keep\n"
        )
        assert _cat_shadow_file(session_dir, safety_tree, "new_stale.txt") == (
            "only-in-dirty\n"
        )

        # Clean up safety ref for the next iteration
        for ref in safety_refs:
            subprocess.run(
                ["git", "update-ref", "-d", ref],
                cwd=session_dir / "workspace_shadow.git",
                env={
                    **os.environ,
                    "GIT_DIR": str(session_dir / "workspace_shadow.git"),
                },
                check=True,
            )


def test_restore_succeeds_and_cleans_up_safety_ref(
    git_repo: Path, tmp_path: Path
) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    (git_repo / "tracked.txt").write_text("v1\n")
    snap = store.take(git_repo, label="v1")
    (git_repo / "tracked.txt").write_text("v2\n")
    store.restore(snap.id)

    # Successful restore leaves no orphan safety refs behind
    assert _shadow_refs(session_dir, SNAPSHOT_SAFETY_REF_NAMESPACE) == []


def test_git_log_all_and_push_mirror_ignore_shadow_refs(
    git_repo: Path, tmp_path: Path
) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    (git_repo / "tracked.txt").write_text("snap-content\n")
    store.take(git_repo, label="private")

    log_all = subprocess.check_output(
        ["git", "log", "--all", "--pretty=%s"], cwd=git_repo, text=True
    )
    assert "zeta shadow checkpoint" not in log_all
    assert "pre-restore safety" not in log_all

    fsck_out = subprocess.run(
        ["git", "fsck", "--full", "--strict"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "zeta" not in (fsck_out.stdout + fsck_out.stderr)

    # Simulate `git push --mirror` — it advertises every ref under refs/*
    mirror_refs = subprocess.check_output(
        ["git", "for-each-ref", "refs/"], cwd=git_repo, text=True
    )
    assert "refs/zeta" not in mirror_refs


def test_take_after_restore_earlier_truncates_abandoned_tail(
    git_repo: Path, tmp_path: Path
) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    (git_repo / "tracked.txt").write_text("v1")
    snap_1 = store.take(git_repo, label="v1")
    (git_repo / "tracked.txt").write_text("v2")
    snap_2 = store.take(git_repo, label="v2")
    (git_repo / "tracked.txt").write_text("v3")
    snap_3 = store.take(git_repo, label="v3")

    store.restore(snap_1.id)
    (git_repo / "tracked.txt").write_text("branch-checkpoint")
    new_snap = store.take(git_repo, label="branch")

    ids = [snap.id for snap in store.snapshots]
    assert ids == [snap_1.id, new_snap.id]
    assert snap_2.id not in ids
    assert snap_3.id not in ids

    # Orphaned snapshot refs are actually removed from the shadow repo
    ref_names = _shadow_refs(session_dir, SNAPSHOT_REF_NAMESPACE)
    assert f"{SNAPSHOT_REF_NAMESPACE}/{snap_2.id}" not in ref_names
    assert f"{SNAPSHOT_REF_NAMESPACE}/{snap_3.id}" not in ref_names
    assert f"{SNAPSHOT_REF_NAMESPACE}/{snap_1.id}" in ref_names
    assert f"{SNAPSHOT_REF_NAMESPACE}/{new_snap.id}" in ref_names

    # /undo now stops at snap_1's predecessor chain, never at v3
    store.restore(new_snap.id)
    undo_target = store.undo_target()
    assert undo_target is not None and undo_target.id == snap_1.id
    assert store.by_id(snap_3.id) is None


def test_snapshot_ring_cap_drops_oldest_and_frees_refs(
    git_repo: Path, tmp_path: Path
) -> None:
    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1", cap=3)
    ids: list[str] = []
    for index in range(5):
        (git_repo / "tracked.txt").write_text(f"v{index}\n")
        ids.append(store.take(git_repo, label=f"v{index}").id)

    surviving = [snap.id for snap in store.snapshots]
    assert surviving == ids[-3:]

    ref_names = _shadow_refs(session_dir, SNAPSHOT_REF_NAMESPACE)
    for dropped in ids[:-3]:
        assert f"{SNAPSHOT_REF_NAMESPACE}/{dropped}" not in ref_names
    for kept in ids[-3:]:
        assert f"{SNAPSHOT_REF_NAMESPACE}/{kept}" in ref_names


def test_default_snapshot_cap_is_bounded() -> None:
    assert DEFAULT_SNAPSHOT_CAP == 50


def test_dirty_guard_still_confirms_when_current_id_is_stale(
    git_repo: Path, tmp_path: Path
) -> None:
    from zeta.tui.checkpoints import _dirty_guard

    session_dir = tmp_path / "session"
    store = WorkspaceSnapshotStore(session_dir, "session-1")
    (git_repo / "tracked.txt").write_text("clean\n")
    store.take(git_repo, label="baseline")

    # Corrupt the state file so current_id points at a snapshot that no
    # longer exists — a scenario that previously bypassed the guard.
    state = json.loads(store.state_path.read_text())
    state["current_id"] = "does-not-exist"
    store.state_path.write_text(json.dumps(state))
    reopened = WorkspaceSnapshotStore(session_dir, "session-1")

    # Even with the stale current_id, the guard sees the restorable
    # snapshot and detects the drift.
    (git_repo / "tracked.txt").write_text("drift\n")
    warning = _dirty_guard(reopened, str(git_repo), forced=False)
    assert warning is not None and "--force" in warning


@pytest.mark.parametrize(
    "row",
    [
        {"id": "x", "size_bytes": {}},
        {
            "id": "x",
            "created_at": "2026-09-09T00:00:00+00:00",
            "mode": "unavailable",
            "size_bytes": {},
        },
        {"id": "x", "created_at": {}, "mode": "unavailable"},
        {
            "id": "x",
            "created_at": "2026-09-09T00:00:00+00:00",
            "mode": "unavailable",
            "repo_root": {},
        },
    ],
)
async def test_corrupt_snapshot_rows_degrade_in_store_and_tui(
    tmp_path: Path, row: dict
) -> None:
    conversation = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    path = conversation.session_dir / "workspace_snapshots.json"
    path.write_text(json.dumps({"snapshots": [row], "current_id": "x"}))
    snapshots = WorkspaceSnapshotStore(
        conversation.session_dir, conversation.session_id
    )
    assert snapshots.snapshots == ()
    assert snapshots.current_id is None
    app = _make_tui(conversation)
    result = await app.slash_checkpoint("save")
    assert "checkpoint 'save'" in result
    assert "snapshot skipped" in result and "corrupt" in result
    assert app._snapshots().snapshots == ()


async def test_checkpoint_reports_snapshot_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    app = _make_tui(conversation)

    def fail():
        raise workspace_module.WorkspaceSnapshotError(
            "cannot initialize snapshot store"
        )

    monkeypatch.setattr(app, "_snapshots", fail)
    assert (
        "workspace snapshot skipped: cannot initialize snapshot store"
        in await app.slash_checkpoint("save")
    )


@pytest.mark.parametrize("field", ["tree_sha", "commit_sha", "repo_root"])
@pytest.mark.parametrize("invalid", ["missing", None, ""])
async def test_incomplete_current_snapshot_cannot_overwrite_dirty_files(
    git_repo: Path, tmp_path: Path, field: str, invalid: str | None
) -> None:
    from zeta.tui.checkpoints import _dirty_guard

    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("older")
    (git_repo / "tracked.txt").write_text("current snapshot\n")
    await app.slash_checkpoint("current")
    path = conversation.session_dir / "workspace_snapshots.json"
    state = json.loads(path.read_text())
    if invalid == "missing":
        del state["snapshots"][-1][field]
    else:
        state["snapshots"][-1][field] = invalid
    path.write_text(json.dumps(state))
    (git_repo / "tracked.txt").write_text("unsaved work\n")

    reopened = _make_tui(conversation)
    result = await reopened.slash_undo("")
    assert (git_repo / "tracked.txt").read_text() == "unsaved work\n"
    assert "undone" not in result
    snapshots = reopened._snapshots()
    assert [snap.label for snap in snapshots.snapshots] == ["older"]
    assert snapshots.current_id is None
    assert snapshots.dirty_paths(git_repo) is not None
    assert _dirty_guard(snapshots, str(git_repo), forced=False) is not None
    assert _dirty_guard(snapshots, str(git_repo), forced=True) is None


@pytest.mark.parametrize("row", [None, [], "invalid", {"id": "invalid"}])
def test_invalid_snapshot_row_preserves_valid_rows(
    git_repo: Path, tmp_path: Path, row: object
) -> None:
    store = WorkspaceSnapshotStore(tmp_path / "session", "session-1")
    store.take(git_repo, label="valid")
    state = json.loads(store.state_path.read_text())
    state["snapshots"].append(row)
    store.state_path.write_text(json.dumps(state))
    reopened = WorkspaceSnapshotStore(store.session_dir, "session-1")
    assert [snap.label for snap in reopened.snapshots] == ["valid"]
    assert reopened.current_id == reopened.snapshots[0].id
    assert reopened.is_corrupt
    assert reopened.dirty_paths(git_repo) is not None


def test_empty_snapshot_store_does_not_report_clean(git_repo: Path, tmp_path: Path) -> None:
    from zeta.tui.checkpoints import _dirty_guard

    store = WorkspaceSnapshotStore(tmp_path / "session", "session-1")
    assert store.dirty_paths(git_repo) is not None
    assert _dirty_guard(store, str(git_repo), forced=False) is not None


async def test_failed_dirty_comparison_cannot_overwrite_files(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("older")
    (git_repo / "tracked.txt").write_text("current snapshot\n")
    await app.slash_checkpoint("current")
    (git_repo / "tracked.txt").write_text("unsaved work\n")

    def fail(*args):
        raise workspace_module.WorkspaceSnapshotError("cannot compare workspace")

    monkeypatch.setattr(workspace_module, "_current_tree_sha", fail)
    result = await app.slash_undo("")
    assert (git_repo / "tracked.txt").read_text() == "unsaved work\n"
    assert "--force" in result


async def test_corrupt_current_snapshot_allows_only_forced_recovery(
    git_repo: Path, tmp_path: Path
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("oldest")
    (git_repo / "tracked.txt").write_text("older snapshot\n")
    await app.slash_checkpoint("older")
    (git_repo / "tracked.txt").write_text("current snapshot\n")
    await app.slash_checkpoint("current")
    path = app._snapshots().state_path
    state = json.loads(path.read_text())
    del state["snapshots"][-1]["tree_sha"]
    path.write_text(json.dumps(state))
    original = path.read_bytes()
    (git_repo / "tracked.txt").write_text("unsaved work\n")
    reopened = _make_tui(conversation)

    result = await reopened.slash_undo("")
    assert "corrupt" in result
    assert "--force" in result and "/checkpoint --reset" in result
    assert (git_repo / "tracked.txt").read_text() == "unsaved work\n"
    assert "workspace restored" in await reopened.slash_undo("--force")
    assert (git_repo / "tracked.txt").read_text() == "older snapshot\n"
    # Matching a valid tree must not clear the corrupt-state safety guard.
    assert reopened._snapshots().dirty_paths(git_repo) is not None
    assert "corrupt" in await reopened.slash_undo("")
    assert "workspace restored" in await reopened.slash_undo("--force")
    assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"
    assert path.read_bytes() == original


async def test_checkpoint_preserves_corrupt_manifest_and_all_shadow_refs(
    git_repo: Path, tmp_path: Path
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    for label in ("oldest", "older", "current"):
        (git_repo / "tracked.txt").write_text(label)
        await app.slash_checkpoint(label)
    path = app._snapshots().state_path
    state = json.loads(path.read_text())
    state["snapshots"][-1]["size_bytes"] = {}
    path.write_text(json.dumps(state))
    original = path.read_bytes()
    shadow = conversation.session_dir / workspace_module.SHADOW_REPO_DIRNAME
    refs_before = _shadow_git(shadow, "show-ref")
    reopened = _make_tui(conversation)
    reopened._workspace_snapshot_cap = 1

    result = await reopened.slash_checkpoint("after-corruption")
    assert "snapshot skipped" in result and "corrupt" in result
    assert path.read_bytes() == original
    assert _shadow_git(shadow, "show-ref") == refs_before
    loaded = WorkspaceSnapshotStore(conversation.session_dir, conversation.session_id)
    assert [snap.label for snap in loaded.snapshots] == ["oldest", "older"]


async def test_corrupt_snapshot_marker_clears_only_through_explicit_reset(
    git_repo: Path, tmp_path: Path
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("older")
    await app.slash_checkpoint("current")
    path = app._snapshots().state_path
    state = json.loads(path.read_text())
    del state["snapshots"][-1]["tree_sha"]
    path.write_text(json.dumps(state))
    original = path.read_bytes()
    reopened = _make_tui(conversation)
    snapshots = reopened._snapshots()
    assert snapshots.is_corrupt
    older = snapshots.snapshots[0]
    with pytest.raises(workspace_module.WorkspaceSnapshotError, match="corrupt"):
        snapshots.restore(older.id)
    snapshots.restore(older.id, force=True)
    snapshots.set_current(older.id)
    await reopened.slash_checkpoint("blocked-write")
    assert snapshots.is_corrupt
    assert path.read_bytes() == original
    assert _make_tui(conversation)._snapshots().is_corrupt

    result = await reopened.slash_checkpoint("--reset")
    assert "snapshot state reset" in result
    assert not snapshots.is_corrupt
    backups = list(conversation.session_dir.glob("workspace_snapshots.corrupt.*.json"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    loaded = _make_tui(conversation)._snapshots()
    assert not loaded.is_corrupt
    assert loaded.snapshots == (older,)
    assert loaded.dirty_paths(git_repo) is None
    assert "snapshot skipped" not in await reopened.slash_checkpoint("after-reset")


@pytest.mark.parametrize("damage", ["ref", "pruned", "commit", "tree"])
@pytest.mark.parametrize("malformed_row", [False, True])
async def test_reset_discards_unrestorable_snapshots(
    git_repo: Path, tmp_path: Path, damage: str, malformed_row: bool
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("valid")
    (git_repo / "tracked.txt").write_text("damaged snapshot\n")
    await app.slash_checkpoint("damaged")
    snapshots = app._snapshots()
    valid, damaged = snapshots.snapshots
    shadow = conversation.session_dir / "workspace_shadow.git"
    state = json.loads(snapshots.state_path.read_text())
    if damage in {"ref", "pruned"}:
        _shadow_git(shadow, "update-ref", "-d", f"{SNAPSHOT_REF_NAMESPACE}/{damaged.id}")
        if damage == "pruned":
            _shadow_git(shadow, "prune", "--expire=now")
    elif damage == "commit":
        state["snapshots"][-1]["commit_sha"] = valid.commit_sha
    else:
        state["snapshots"][-1]["tree_sha"] = valid.tree_sha
    if malformed_row:
        state["snapshots"].append({"id": "invalid"})
    snapshots.state_path.write_text(json.dumps(state))
    original = snapshots.state_path.read_bytes()
    (git_repo / "tracked.txt").write_text("unsaved work\n")
    reopened = _make_tui(conversation)

    assert "snapshot state reset" in await reopened.slash_checkpoint("--reset")
    loaded = _make_tui(conversation)
    assert loaded._snapshots().snapshots == (valid,)
    assert loaded._snapshots().current_id is None
    assert not loaded._snapshots().is_corrupt
    backups = list(conversation.session_dir.glob("workspace_snapshots.corrupt.*.json"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    assert "undone" in await loaded.slash_undo("--force")
    assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"
    assert loaded._snapshots().current_id == valid.id


@pytest.mark.parametrize("prune", [False, True])
async def test_failed_forced_undo_reports_failure_without_changing_workspace(
    git_repo: Path, tmp_path: Path, prune: bool
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("older")
    (git_repo / "tracked.txt").write_text("current snapshot\n")
    await app.slash_checkpoint("current")
    snapshots = app._snapshots()
    older, current = snapshots.snapshots
    shadow = conversation.session_dir / "workspace_shadow.git"
    _shadow_git(shadow, "update-ref", "-d", f"{SNAPSHOT_REF_NAMESPACE}/{older.id}")
    if prune:
        _shadow_git(shadow, "prune", "--expire=now")
    (git_repo / "tracked.txt").write_text("unsaved work\n")
    original = snapshots.state_path.read_bytes()

    result = await app.slash_undo("--force")

    assert "restore failed" in result
    assert "undone" not in result and "workspace restored" not in result
    assert "rev-parse" in result
    assert (git_repo / "tracked.txt").read_text() == "unsaved work\n"
    assert snapshots.current_id == current.id
    assert snapshots.state_path.read_bytes() == original


@pytest.mark.parametrize("args", ["", "--force"])
async def test_all_invalid_history_points_undo_to_reset(tmp_path: Path, args: str) -> None:
    conversation = _make_store(tmp_path / "session", tmp_path)
    path = conversation.session_dir / "workspace_snapshots.json"
    path.write_text(json.dumps({"snapshots": [{"id": "invalid"}], "current_id": "invalid"}))
    original = path.read_bytes()

    result = await _make_tui(conversation).slash_undo(args)

    assert "no valid" in result and "snapshot" in result
    assert "/checkpoint --reset" in result
    assert "--force" not in result
    assert path.read_bytes() == original


@pytest.mark.parametrize("root_kind", ["missing", "non-git", "file", "nul"])
async def test_reset_discards_invalid_restore_root(
    git_repo: Path, tmp_path: Path, root_kind: str
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("valid")
    await app.slash_checkpoint("bad-root")
    snapshots = app._snapshots()
    valid = snapshots.snapshots[0]
    root = tmp_path / "invalid-root"
    if root_kind == "non-git":
        root.mkdir()
    elif root_kind == "file":
        root.write_text("not a directory")
    state = json.loads(snapshots.state_path.read_text())
    state["snapshots"][-1]["repo_root"] = str(root) + ("\x00" if root_kind == "nul" else "")
    snapshots.state_path.write_text(json.dumps(state))
    original = snapshots.state_path.read_bytes()

    reopened = _make_tui(conversation)
    assert "snapshot state reset" in await reopened.slash_checkpoint("--reset")
    loaded = _make_tui(conversation)._snapshots()
    assert loaded.snapshots == (valid,)
    assert loaded.current_id is None
    archives = list(conversation.session_dir.glob("workspace_snapshots.corrupt.*.json"))
    assert len(archives) == 1 and archives[0].read_bytes() == original


@pytest.mark.parametrize("malformed_row", [False, True])
async def test_reset_preserves_unavailable_snapshots(tmp_path: Path, malformed_row: bool) -> None:
    conversation = _make_store(tmp_path / "session", tmp_path)
    app = _make_tui(conversation)
    await app.slash_checkpoint("older")
    await app.slash_checkpoint("current")
    snapshots = app._snapshots()
    expected = snapshots.snapshots
    if malformed_row:
        state = json.loads(snapshots.state_path.read_text())
        state["snapshots"].append({"id": "invalid"})
        snapshots.state_path.write_text(json.dumps(state))
    original = snapshots.state_path.read_bytes()
    original_stat = snapshots.state_path.stat()

    reopened = _make_tui(conversation)
    assert "snapshot state reset" in await reopened.slash_checkpoint("--reset")
    loaded = _make_tui(conversation)._snapshots()
    assert loaded.snapshots == expected
    assert loaded.current_id == expected[-1].id
    assert not loaded.is_corrupt
    archives = list(conversation.session_dir.glob("workspace_snapshots.corrupt.*.json"))
    if malformed_row:
        assert len(archives) == 1 and archives[0].read_bytes() == original
    else:
        assert archives == []
        assert snapshots.state_path.read_bytes() == original
        assert snapshots.state_path.stat().st_ino == original_stat.st_ino
        assert snapshots.state_path.stat().st_mtime_ns == original_stat.st_mtime_ns


@pytest.mark.parametrize("target_kind", ["unavailable", "non-git-root", "nul"])
async def test_failed_forced_undo_preserves_cursor_and_files(
    git_repo: Path, tmp_path: Path, target_kind: str
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    snapshots = app._snapshots()
    snapshots.take(tmp_path if target_kind == "unavailable" else git_repo, label="older")
    snapshots.take(git_repo, label="current")
    state = json.loads(snapshots.state_path.read_text())
    non_git_root = tmp_path / "non-git"
    non_git_root.mkdir()
    (non_git_root / "tracked.txt").write_text("keep non-git files")
    if target_kind == "non-git-root":
        state["snapshots"][0]["repo_root"] = str(non_git_root)
    elif target_kind == "nul":
        state["snapshots"][0]["repo_root"] = str(git_repo) + "\x00"
    snapshots.state_path.write_text(json.dumps(state))
    original = snapshots.state_path.read_bytes()
    (git_repo / "tracked.txt").write_text("unsaved work")
    before = _repo_workspace_files(git_repo)
    non_git_before = _repo_workspace_files(non_git_root)
    reopened = _make_tui(conversation)

    result = await reopened.slash_undo("--force")

    assert "undo failed" in result
    assert "undone" not in result
    assert reopened._snapshots().current_id == state["current_id"]
    assert snapshots.state_path.read_bytes() == original
    assert _repo_workspace_files(git_repo) == before
    assert _repo_workspace_files(non_git_root) == non_git_before


def test_corruption_warning_rejects_missing_restore_root(git_repo: Path, tmp_path: Path) -> None:
    store = WorkspaceSnapshotStore(tmp_path / "session", "session")
    store.take(git_repo, label="missing-root")
    state = json.loads(store.state_path.read_text())
    state["snapshots"][0]["repo_root"] = str(tmp_path / "missing")
    state["snapshots"].append({"id": "invalid"})
    store.state_path.write_text(json.dumps(state))
    reopened = WorkspaceSnapshotStore(store.session_dir, "session")

    assert "--force" not in reopened.corruption_message
    assert "no valid workspace snapshot" in reopened.corruption_message


@pytest.mark.parametrize("snapshot_count", [3, 50])
@pytest.mark.parametrize("target_kind", ["healthy", "damaged", "unavailable"])
def test_corruption_warning_resolves_only_undo_target(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    snapshot_count: int, target_kind: str,
) -> None:
    store = WorkspaceSnapshotStore(tmp_path / "session", "session")
    for index in range(snapshot_count):
        store.take(git_repo, label=str(index))
    state = json.loads(store.state_path.read_text())
    if target_kind == "damaged":
        state["snapshots"][-2]["repo_root"] = str(tmp_path / "missing")
    elif target_kind == "unavailable":
        state["snapshots"][-2]["mode"] = SNAPSHOT_MODE_UNAVAILABLE
    state["snapshots"].append({"id": "invalid"})
    store.state_path.write_text(json.dumps(state))
    reopened = WorkspaceSnapshotStore(store.session_dir, "session")
    calls = []
    targets = []
    run_git = workspace_module._run_git
    resolve = reopened.resolve_restore_target

    def counted_git(args, **kwargs):
        calls.append(args)
        return run_git(args, **kwargs)

    def counted_resolve(snapshot):
        targets.append(snapshot.id)
        return resolve(snapshot)

    monkeypatch.setattr(workspace_module, "_run_git", counted_git)
    monkeypatch.setattr(reopened, "resolve_restore_target", counted_resolve)
    message = reopened.corruption_message
    assert targets == [reopened.undo_target().id]
    if target_kind == "healthy":
        assert "--force" in message
    else:
        assert "--force" not in message
        assert reopened.undo_target().id in message
        assert ("damaged" if target_kind == "damaged" else "unavailable-by-design") in message
        assert "/checkpoint --reset" in message
    # One root lookup and one ref/commit/tree/object resolution, independent
    # of history length. Full history validation belongs only to reset.
    assert len(calls) <= 4
    reopened.close()
    store.close()


async def test_corrupt_undo_advice_names_damaged_target_before_healthy_history(
    git_repo: Path, tmp_path: Path,
) -> None:
    conversation = _make_store(tmp_path / "session", git_repo)
    app = _make_tui(conversation)
    await app.slash_checkpoint("healthy")
    (git_repo / "tracked.txt").write_text("next snapshot\n")
    await app.slash_checkpoint("damaged-next")
    await app.slash_checkpoint("current")
    path = app._snapshots().state_path
    state = json.loads(path.read_text())
    state["snapshots"][1]["repo_root"] = str(tmp_path / "missing")
    state["snapshots"].append({"id": "invalid"})
    path.write_text(json.dumps(state))
    original = path.read_bytes()
    (git_repo / "tracked.txt").write_text("unsaved work\n")
    reopened = _make_tui(conversation)

    message = await reopened.slash_undo("")

    assert "--force" not in message
    assert state["snapshots"][1]["id"] in message
    assert "damaged" in message and "/checkpoint --reset" in message
    assert "undo failed" in await reopened.slash_undo("--force")
    assert (git_repo / "tracked.txt").read_text() == "unsaved work\n"
    assert reopened._snapshots().current_id == state["current_id"]
    # /undo accepts no selector; /fork can explicitly select the healthy checkpoint.
    assert "workspace restored" in await reopened.slash_fork("healthy --force")
    assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"
    assert reopened._snapshots().current_id == state["snapshots"][0]["id"]
    assert path.read_bytes() == original
    await close_owned_app(reopened)


def test_restore_resolver_classifies_nul_root_as_damaged(
    git_repo: Path, tmp_path: Path,
) -> None:
    store = WorkspaceSnapshotStore(tmp_path / "session", "session")
    store.take(git_repo, label="nul-root")
    state = json.loads(store.state_path.read_text())
    state["snapshots"][0]["repo_root"] = str(git_repo) + "\x00"
    store.state_path.write_text(json.dumps(state))
    reopened = WorkspaceSnapshotStore(store.session_dir, "session")

    resolution = reopened.resolve_restore_target(reopened.snapshots[0])

    assert resolution.status == "damaged"
    assert resolution.reason


@pytest.mark.parametrize("location", ["workspace_snapshots.json", ".workspace.lock", "workspace_shadow.git", "workspace_shadow.git/HEAD"])
def test_snapshot_files_reject_symlinks_without_external_writes(git_repo, tmp_path, location):
    from zeta.core.session_files import SessionError

    session_dir = tmp_path / "home" / "sessions" / "safe"
    store = WorkspaceSnapshotStore(session_dir, "safe")
    outside = tmp_path / "outside"
    outside.mkdir()
    target = session_dir / location
    if "/" in location:
        target.parent.mkdir()
    target.symlink_to(outside / "must-not-create")
    try:
        with pytest.raises((SessionError, OSError)):
            if location == "workspace_snapshots.json":
                store._load()
            else:
                store.take(git_repo, label="unsafe")
        assert list(outside.iterdir()) == []
    finally:
        store.close()


def test_snapshot_manifest_and_archive_use_pinned_directory(tmp_path):
    directory = tmp_path / "home" / "sessions" / "safe"
    store = WorkspaceSnapshotStore(directory, "safe")
    pinned = directory.with_name("pinned")
    directory.rename(pinned)
    outside = tmp_path / "outside"
    outside.mkdir()
    directory.symlink_to(outside, target_is_directory=True)
    try:
        store.take(tmp_path, label="conversation only")
        assert (pinned / "workspace_snapshots.json").is_file()
        (pinned / "workspace_snapshots.json").write_bytes(b"corrupt")
        store._load()
        store.reset_corruption()
        archives = list(pinned.glob("workspace_snapshots.corrupt.*.json"))
        assert len(archives) == 1
        assert archives[0].read_bytes() == b"corrupt"
        assert list(outside.iterdir()) == []
    finally:
        store.close()


def test_shadow_git_uses_pinned_directory_after_path_swap(git_repo, tmp_path):
    directory = tmp_path / "home" / "sessions" / "safe"
    store = WorkspaceSnapshotStore(directory, "safe")
    first = store.take(git_repo, label="first")
    pinned = directory.with_name("pinned")
    directory.rename(pinned)
    outside = tmp_path / "outside"
    outside.mkdir()
    directory.symlink_to(outside, target_is_directory=True)
    try:
        (git_repo / "tracked.txt").write_text("changed")
        second = store.take(git_repo, label="second")
        assert second.tree_sha != first.tree_sha
        store.restore(first.id)
        assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"
        assert list(outside.iterdir()) == []
        assert (pinned / "workspace_shadow.git" / "HEAD").is_file()
    finally:
        store.close()


def test_restore_persists_safety_ref_before_workspace_changes(git_repo, tmp_path, monkeypatch):
    from zeta.core.checkpoints import workspace

    store = WorkspaceSnapshotStore(tmp_path / "sessions" / "safe", "safe")
    snapshot = store.take(git_repo, label="initial")
    (git_repo / "tracked.txt").write_text("save before restore")
    materialise = workspace._materialise_tree

    def checked_materialise(*args):
        # Inspect durable storage while the scratch transaction is still open.
        refs = list((store.session_dir / "workspace_shadow.git" / "refs" / "zeta" / "safety").iterdir())
        assert len(refs) == 1
        commit = refs[0].read_text().strip()
        saved = subprocess.check_output(
            ["git", "--git-dir", str(store.session_dir / "workspace_shadow.git"), "show", f"{commit}:tracked.txt"],
            text=True,
        )
        assert saved == "save before restore"
        materialise(*args)

    monkeypatch.setattr(workspace, "_materialise_tree", checked_materialise)
    try:
        store.restore(snapshot.id)
        assert (git_repo / "tracked.txt").read_text() == "initial tracked\n"
    finally:
        store.close()
