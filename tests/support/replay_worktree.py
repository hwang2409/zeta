"""A tiny clean git worktree that replay attestation accepts as the measured tree."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def make_clean_worktree(tmp_path: Path) -> tuple[Path, str]:
    """Create a tiny clean git worktree whose src/zeta delegates submodules to the repo."""
    repo_root = Path(__file__).resolve().parents[2]
    wt = tmp_path / "clean-worktree"
    pkg = wt / "src" / "zeta"
    pkg.mkdir(parents=True)
    real_pkg = str((repo_root / "src" / "zeta").resolve())
    (wt / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    (pkg / "__init__.py").write_text(f"__path__ = [{real_pkg!r}]\n", encoding="utf-8")
    git_env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "test",
               "GIT_AUTHOR_EMAIL": "test@example.com", "GIT_COMMITTER_NAME": "test",
               "GIT_COMMITTER_EMAIL": "test@example.com"}
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(wt)],
        env=git_env, check=True, capture_output=True, text=True,
    )
    subprocess.run(
        ["git", "-C", str(wt), "add", ".gitignore", "src/zeta/__init__.py"],
        env=git_env, check=True, capture_output=True, text=True,
    )
    subprocess.run(
        ["git", "-C", str(wt), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"],
        env=git_env, check=True, capture_output=True, text=True,
    )
    head = subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "--verify", "HEAD"],
        env=git_env, check=True, capture_output=True, text=True,
    ).stdout.strip()
    return wt, head
