"""Focused real-git tests for scripts/macos_revert_tree.py."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/macos_revert_tree.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("macos_revert_tree", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["macos_revert_tree"] = mod
    spec.loader.exec_module(mod)
    return mod


mrt = _load_module()


class Repo:
    """Minimal real git repository helper with a Gate.git-compatible runner."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.env = {
            **os.environ,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }
        self._must("init", "-b", "main")
        self._must("config", "user.name", "Test User")
        self._must("config", "user.email", "test@example.com")

    def git(self, *args: str) -> tuple[int, str]:
        """Matches merge_gate.Gate.git: returns (returncode, stdout.strip())."""
        proc = subprocess.run(
            ["git", "-C", str(self.root), *args],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()

    def _must(self, *args: str) -> str:
        code, out = self.git(*args)
        assert code == 0, f"git {' '.join(args)} failed ({code}): {out}"
        return out

    def write_and_commit(self, files: dict[str, str], message: str) -> str:
        for rel, content in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            self._must("add", rel)
        self._must("commit", "-m", message)
        return self._must("rev-parse", "HEAD")

    def land_pr(self, branch: str, files: dict[str, str], message: str, *, base: str = "main") -> tuple[str, str]:
        """Create a side branch from base, commit files, and --no-ff merge into main.

        Returns (merge_commit_oid, side_head_oid).
        """
        self._must("checkout", "-b", branch, base)
        side_head = self.write_and_commit(files, f"{branch}: {message}")
        self._must("checkout", "main")
        self._must("merge", "--no-ff", branch, "-m", f"Merge pull request ({branch}): {message}")
        merge_oid = self._must("rev-parse", "HEAD")
        return merge_oid, side_head

    def tree_files(self, tree_oid: str) -> dict[str, str]:
        listing = self._must("ls-tree", "-r", "--name-only", tree_oid)
        result: dict[str, str] = {}
        for rel in listing.splitlines():
            if rel:
                proc = subprocess.run(
                    ["git", "-C", str(self.root), "show", f"{tree_oid}:{rel}"],
                    capture_output=True,
                    text=True,
                    env=self.env,
                    check=True,
                )
                result[rel] = proc.stdout
        return result

    def snapshot_state(self) -> tuple[str, str, str, dict[str, str]]:
        refs = self._must("show-ref")
        head = self._must("symbolic-ref", "HEAD")
        status = self._must("status", "--porcelain")
        worktree = {
            str(p.relative_to(self.root)): p.read_text(encoding="utf-8")
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and ".git" not in p.parts
        }
        return refs, head, status, worktree


def test_single_merge_at_tip_and_deterministic_verification(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"base.txt": "v1\n"}, "initial")
    m1, _ = repo.land_pr("pr-1", {"feature.txt": "broken\n", "base.txt": "v2\n"}, "bad change")

    res1 = mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m1, main_tip=m1)
    res2 = mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m1, main_tip="main")

    assert res1 == res2
    assert res1.merge_commits == (m1,)
    assert res1.good_commit == good
    assert res1.red_commit == m1
    assert res1.main_tip == m1
    assert res1.tree == repo._must("rev-parse", f"{good}^{{tree}}")
    assert repo.tree_files(res1.tree) == {"base.txt": "v1\n"}


def test_two_merges_with_red_behind_tip_and_order_sensitive_edits(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"app.txt": "line1\n"}, "initial")
    # M1 edits app.txt; M2 edits the same line in app.txt again.
    # Reversing M2 then M1 succeeds cleanly; forward order would conflict.
    m1, _ = repo.land_pr("pr-1", {"app.txt": "line1-m1\n", "m1.txt": "from m1\n"}, "pr 1")
    m2, _ = repo.land_pr("pr-2", {"app.txt": "line1-m2\n", "m2.txt": "from m2\n"}, "pr 2")
    # M3 lands after the red commit on main and must be preserved.
    m3, _ = repo.land_pr("pr-3", {"later.txt": "keep me\n"}, "pr 3")

    # Dirty the working tree to prove compute_revert_tree never touches index or worktree.
    (tmp_path / "dirty.txt").write_text("untracked\n", encoding="utf-8")
    before = repo.snapshot_state()

    result = mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m2, main_tip=m3)

    assert result.merge_commits == (m2, m1)
    assert result.good_commit == good
    assert result.red_commit == m2
    assert result.main_tip == m3
    assert repo.tree_files(result.tree) == {
        "app.txt": "line1\n",
        "later.txt": "keep me\n",
    }
    assert repo.snapshot_state() == before


def test_merge_train_reverted_as_atomic_unit(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"base.txt": "ok\n"}, "initial")

    # Build a gate-style train branch containing two --no-ff PR merges.
    repo._must("checkout", "-b", "pr-a", good)
    pr_a = repo.write_and_commit({"a.txt": "from pr a\n"}, "pr a")
    repo._must("checkout", "-b", "pr-b", good)
    pr_b = repo.write_and_commit({"b.txt": "from pr b\n"}, "pr b")

    repo._must("checkout", "-b", "train/gate-1", good)
    repo._must("merge", "--no-ff", pr_a, "-m", "Merge PR #1 into train/gate-1")
    repo._must("merge", "--no-ff", pr_b, "-m", "Merge PR #2 into train/gate-1")

    repo._must("checkout", "main")
    repo._must("merge", "--no-ff", "train/gate-1", "-m", "Merge pull request #100 from train/gate-1")
    train_merge = repo._must("rev-parse", "HEAD")

    # Another PR lands on main after the train.
    later_merge, _ = repo.land_pr("pr-after", {"after.txt": "still here\n"}, "after train")

    result = mrt.compute_revert_tree(
        repo.git,
        good_commit=good,
        red_commit=train_merge,
        main_tip=later_merge,
    )

    assert result.merge_commits == (train_merge,)
    assert repo.tree_files(result.tree) == {
        "base.txt": "ok\n",
        "after.txt": "still here\n",
    }


def test_conflict_aborts_and_leaves_refs_index_worktree_untouched(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"shared.txt": "v0\n"}, "initial")
    m1, _ = repo.land_pr("pr-1", {"shared.txt": "v1-from-m1\n"}, "pr 1")
    m2, _ = repo.land_pr("pr-2", {"shared.txt": "v2-from-m2\n"}, "pr 2")

    before = repo.snapshot_state()

    with pytest.raises(mrt.RevertConflictError) as exc_info:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m1, main_tip=m2)

    err = exc_info.value
    assert err.reason == "conflict"
    assert err.commit == m1
    assert "shared.txt" in err.conflicts
    assert repo.snapshot_state() == before


def test_range_not_on_first_parent_refused(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"base.txt": "v0\n"}, "initial")
    m1, side1 = repo.land_pr("pr-1", {"a.txt": "a\n"}, "pr 1")
    m2, side2 = repo.land_pr("pr-2", {"b.txt": "b\n"}, "pr 2")

    # Side branch commit as red_commit (ancestor of main_tip, but NOT on first-parent).
    with pytest.raises(mrt.RevertRangeError) as exc_red_side:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=side1, main_tip=m2)
    assert exc_red_side.value.reason == "not_on_first_parent"

    # Side branch commit as good_commit (ancestor of red_commit, but NOT on first-parent).
    with pytest.raises(mrt.RevertRangeError) as exc_good_side:
        mrt.compute_revert_tree(repo.git, good_commit=side1, red_commit=m2, main_tip=m2)
    assert exc_good_side.value.reason == "not_on_first_parent"

    # Reversed range: good_commit is ahead of red_commit.
    with pytest.raises(mrt.RevertRangeError) as exc_reversed:
        mrt.compute_revert_tree(repo.git, good_commit=m2, red_commit=m1, main_tip=m2)
    assert exc_reversed.value.reason == "not_on_first_parent"

    # red_commit is ahead of main_tip.
    with pytest.raises(mrt.RevertRangeError) as exc_ahead:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m2, main_tip=m1)
    assert exc_ahead.value.reason == "not_on_first_parent"

    # Unrelated branch commit as main_tip.
    repo._must("checkout", "--orphan", "orphan-branch")
    repo._must("rm", "-rf", ".")
    orphan = repo.write_and_commit({"orphan.txt": "x\n"}, "orphan")
    with pytest.raises(mrt.RevertRangeError) as exc_orphan:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m1, main_tip=orphan)
    assert exc_orphan.value.reason == "not_on_first_parent"

    # Side commit as red_commit when main_tip is m1 (side2 is unrelated to m1).
    with pytest.raises(mrt.RevertRangeError) as exc_other_side:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=side2, main_tip=m1)
    assert exc_other_side.value.reason == "not_on_first_parent"


def test_unsupported_nonmerge_and_octopus_commits_refused(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"base.txt": "v0\n"}, "initial")
    m1, _ = repo.land_pr("pr-1", {"a.txt": "a\n"}, "pr 1")
    # Direct 1-parent commit on main.
    direct = repo.write_and_commit({"direct.txt": "oops\n"}, "direct commit")
    m2, _ = repo.land_pr("pr-2", {"b.txt": "b\n"}, "pr 2")

    with pytest.raises(mrt.RevertRangeError) as exc_direct:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m2, main_tip=m2)
    assert exc_direct.value.reason == "unsupported_commit"
    assert exc_direct.value.commit == direct

    # Octopus merge (3 parents) on main.
    repo._must("checkout", "-b", "oct-1", m2)
    oct1 = repo.write_and_commit({"o1.txt": "1\n"}, "oct 1")
    repo._must("checkout", "-b", "oct-2", m2)
    oct2 = repo.write_and_commit({"o2.txt": "2\n"}, "oct 2")
    repo._must("checkout", "main")
    repo._must("merge", "--no-ff", oct1, oct2, "-m", "octopus merge")
    octopus = repo._must("rev-parse", "HEAD")

    with pytest.raises(mrt.RevertRangeError) as exc_oct:
        mrt.compute_revert_tree(repo.git, good_commit=m2, red_commit=octopus, main_tip=octopus)
    assert exc_oct.value.reason == "unsupported_commit"
    assert exc_oct.value.commit == octopus
    assert m1  # keep lint clean


def test_empty_range_and_empty_rollback_refused(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"base.txt": "v0\n"}, "initial")
    m1, _ = repo.land_pr("pr-1", {"a.txt": "a\n"}, "pr 1")

    with pytest.raises(mrt.RevertRangeError) as exc_empty_range:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=good, main_tip=m1)
    assert exc_empty_range.value.reason == "empty_range"

    # Land a second PR that already reverts pr-1's tree change completely.
    repo._must("checkout", "-b", "manual-revert", m1)
    (tmp_path / "a.txt").unlink()
    repo._must("add", "-A")
    repo._must("commit", "-m", "manual revert of pr-1")
    repo._must("checkout", "main")
    repo._must("merge", "--no-ff", "manual-revert", "-m", "Merge manual revert")
    already_reverted_tip = repo._must("rev-parse", "HEAD")

    with pytest.raises(mrt.RevertRangeError) as exc_empty_rollback:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m1, main_tip=already_reverted_tip)
    assert exc_empty_rollback.value.reason == "empty_rollback"


def test_range_too_long_invalid_limit_and_invalid_refs_refused(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"base.txt": "v0\n"}, "initial")
    m1, _ = repo.land_pr("pr-1", {"a.txt": "a\n"}, "pr 1")
    m2, _ = repo.land_pr("pr-2", {"b.txt": "b\n"}, "pr 2")

    with pytest.raises(mrt.RevertRangeError) as exc_too_long:
        mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m2, main_tip=m2, max_commits=1)
    assert exc_too_long.value.reason == "range_too_long"

    for bad_limit in (0, -1, True):
        with pytest.raises(mrt.RevertRangeError) as exc_limit:
            mrt.compute_revert_tree(
                repo.git,
                good_commit=good,
                red_commit=m1,
                main_tip=m2,
                max_commits=bad_limit,  # type: ignore[arg-type]
            )
        assert exc_limit.value.reason == "invalid_limit"

    for bad_ref in ("", " ", "--all", f"{good}..{m1}", "does-not-exist"):
        with pytest.raises(mrt.RevertRangeError) as exc_ref:
            mrt.compute_revert_tree(repo.git, good_commit=bad_ref, red_commit=m1, main_tip=m2)
        assert exc_ref.value.reason == "invalid_ref"


def test_disposable_commit_tree_works_without_git_user_identity(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.write_and_commit({"base.txt": "v0\n"}, "initial")
    m1, _ = repo.land_pr("pr-1", {"a.txt": "a\n"}, "pr 1")
    m2, _ = repo.land_pr("pr-2", {"b.txt": "b\n"}, "pr 2")

    # Remove repo-local git identity so commit-tree would fail unless overridden via -c.
    repo._must("config", "--unset", "user.name")
    repo._must("config", "--unset", "user.email")

    result = mrt.compute_revert_tree(repo.git, good_commit=good, red_commit=m2, main_tip=m2)
    assert result.merge_commits == (m2, m1)
    assert repo.tree_files(result.tree) == {"base.txt": "v0\n"}
