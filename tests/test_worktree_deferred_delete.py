"""A released worktree is moved to `.worktrees/.trash-*` and deleted in the background, after the same checks."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

import zeta.worktrees as core
from tests.support.owned import hang_guard
from zeta.worktrees import child as child_worktree

GUARD = 60
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "worktree.py"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, check=True, timeout=GUARD, capture_output=True, text=True,
    ).stdout


def make_repo(root: Path, files: int = 0) -> Path:
    """A checkout whose main is pushed to a bare remote; a large one gets `files` more tracked files on main only."""
    remote = root.parent / f"{root.name}-remote.git"
    git(root.parent, "init", "-q", "--bare", str(remote))
    git(root.parent, "init", "-q", "-b", "main", str(root))
    (root / ".gitignore").write_text(".worktrees/\n")
    (root / "README").write_text("base\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "-q", "origin", "main")
    if files:
        # one fast-import stream instead of `git add` of every file; the main checkout is not refreshed
        stream = ["commit refs/heads/main", "committer t <t@example.com> 0 +0000", "data 4", "many", "from refs/heads/main^0"]
        stream += [f"M 100644 inline tree/d{index // 500}/f{index}\ndata {len(str(index)) + 1}\n{index}" for index in range(files)]
        subprocess.run(["git", "fast-import", "--quiet"], cwd=root, input="\n".join(stream) + "\n", text=True, check=True, timeout=GUARD)
    return root


def settle() -> None:
    """Wait (bounded) until every background delete started here has exited and its watch thread logged."""
    deadline = time.monotonic() + hang_guard(GUARD)
    for thread in [t for t in threading.enumerate() if t.name == "zeta-worktree-delete"]:
        thread.join(max(0.0, deadline - time.monotonic()))
        assert not thread.is_alive(), f"a background worktree delete did not finish within {hang_guard(GUARD):g} s"


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[Path]:
    try:
        yield make_repo(tmp_path / "repo")
    finally:
        settle()


def trash(repo: Path) -> list[Path]:
    return sorted((repo / ".worktrees").glob(".trash-*"))


def registered_trash(repo: Path) -> list[str]:
    return [line for line in git(repo, "worktree", "list", "--porcelain").splitlines() if "/.trash-" in line]


def new_worktree(repo: Path, name: str) -> dict[str, str]:
    return child_worktree.create_worktree(child_worktree.WorktreeRequest(name, "main", name), repo, "parent:1")


def test_release_returns_before_the_delete_and_frees_the_name(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "big", 20_000)
    try:
        record = new_worktree(repo, "w1")

        state, line = child_worktree.release(record, "parent:1", ())

        assert state == "removed", line
        assert not Path(record["path"]).exists()
        assert trash(repo), "release must return before the worktree's files are deleted"
        assert "refs/heads/w1" not in git(repo, "worktree", "list", "--porcelain"), "the branch is free at once"
        empty = git(repo, "commit-tree", "-m", "empty", EMPTY_TREE).strip()
        reused = child_worktree.create_worktree(child_worktree.WorktreeRequest("w1", empty, "w1b"), repo, "parent:1")
        assert Path(reused["path"]) == Path(record["path"]) and Path(reused["path"]).is_dir()

        settle()
        assert trash(repo) == [] and registered_trash(repo) == []
        assert "w1" in git(repo, "branch", "--list", "w1"), "the branch always stays"
    finally:
        settle()


def crashed_after_move(repo: Path, name: str) -> Path:
    """The state a removal killed after its move leaves: a registered trash worktree, no receipt."""
    moved = repo / ".worktrees" / f".trash-{name}-0000000{name[-1]}"
    git(repo, "worktree", "move", str(repo / ".worktrees" / name), str(moved))
    (repo / ".git/worktree-receipts" / f"{name}.json").unlink()
    return moved


def test_a_crash_between_move_and_delete_is_cleaned_by_the_next_removal(repo: Path) -> None:
    new_worktree(repo, "w1")
    second = new_worktree(repo, "w2")
    crashed_after_move(repo, "w1")
    assert len(registered_trash(repo)) == 1
    listing = subprocess.run(
        [sys.executable, str(SCRIPT), "list"], cwd=repo, capture_output=True, text=True, timeout=GUARD, check=True,
    ).stdout
    assert listing.startswith("present") and "\ntrash" in listing and ".trash-w1-" in listing, listing

    assert child_worktree.release(second, "parent:1", ())[0] == "removed"

    settle()
    assert trash(repo) == [] and registered_trash(repo) == []


def test_a_delete_killed_part_way_is_finished_but_new_work_is_kept_quietly(repo: Path, caplog: pytest.LogCaptureFixture) -> None:
    for name in ("w1", "w2"):
        path = Path(new_worktree(repo, name)["path"])
        (path / "tracked.txt").write_text(name)
        git(path, "add", "tracked.txt")
        git(path, "commit", "-qm", name)
        git(path, "push", "-q", "origin", "HEAD")
    half, touched = crashed_after_move(repo, "w1"), crashed_after_move(repo, "w2")
    (half / "tracked.txt").unlink()  # a delete killed after some files
    (touched / "new.txt").write_text("written after the move")
    third = new_worktree(repo, "w3")

    with caplog.at_level(logging.WARNING, logger=core.__name__):
        assert child_worktree.release(third, "parent:1", ())[0] == "removed"
        settle()

    assert trash(repo) == [touched], "an untracked file is never deleted"
    assert (touched / "new.txt").read_text() == "written after the move"
    assert not [r.message for r in caplog.records if "deferred worktree delete failed" in r.message], (
        "a leftover git keeps for good is not reported again by every later removal"
    )


def test_a_trash_without_git_metadata_is_never_forced(repo: Path, caplog: pytest.LogCaptureFixture) -> None:
    new_worktree(repo, "w1")
    second = new_worktree(repo, "w2")
    orphan = crashed_after_move(repo, "w1")
    (orphan / ".git").unlink()  # a delete killed after it unlinked the worktree's .git file
    (repo / "README").unlink()  # the primary's status now shows only ` D `: it must not pass for the trash's
    try:
        with caplog.at_level(logging.WARNING, logger=core.__name__):
            assert child_worktree.release(second, "parent:1", ())[0] == "removed"
            settle()

        assert trash(repo) == [orphan] and (orphan / "README").read_text() == "base\n"
        assert any("has no git metadata of its own" in r.message for r in caplog.records), caplog.text
        assert git(repo, "status", "--porcelain") == " D README\n", "the primary checkout is untouched"
    finally:
        git(repo, "checkout", "--", "README")


@pytest.mark.parametrize("case", ["dirty", "unpushed", "locked"])
def test_refusals_are_unchanged_and_move_nothing(repo: Path, case: str) -> None:
    record = new_worktree(repo, "w1")
    path = Path(record["path"])
    if case == "dirty":
        (path / "README").write_text("changed\n")
    elif case == "unpushed":
        (path / "a").write_text("a")
        git(path, "add", "a")
        git(path, "commit", "-qm", "a")
    else:
        git(repo, "worktree", "lock", str(path))

    state, line = child_worktree.release(record, "parent:1", ())

    assert state.startswith("kept: "), line
    assert {"dirty": "has tracked changes", "unpushed": "1 unpushed commit", "locked": "locked"}[case] in state
    assert path.is_dir() and (repo / ".git/worktree-receipts/w1.json").exists()
    assert trash(repo) == [] and registered_trash(repo) == []
    assert "refs/heads/w1" in git(repo, "worktree", "list", "--porcelain")
