"""The child write sandbox's Linux rows under the real kernel (ZETA-620 S2).

Linux CI runs every row with no skip; the rows that hold on both OSes (S2-d, S2-f, S2-k)
also run on macOS. The S1 rows in ``tests/test_child_write_sandbox.py`` run on Linux too
(S2-c).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

from tests.support.child_sandbox import Layout, git, make_checkout, make_layout
from tests.test_child_write_sandbox import EPERM, LINUX, code, enforced, run, stderr
from zeta.config.settings import Settings
from zeta.core.process.os_sandbox import landlock_abi, landlock_unavailable
from zeta.tools._shared.write_scope import child_write_scope, production_temp_roots

pytestmark = [
    pytest.mark.platform,
    pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="no child write sandbox on this OS"),
]
linux_only = pytest.mark.skipif(not LINUX, reason="landlock (Linux kernel)")
ROOT = Path(__file__).parents[1]


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Layout:
    built = make_layout(tmp_path)
    monkeypatch.setenv("TMPDIR", str(built.tmp))
    return built


@linux_only
def test_the_kernel_has_landlock_abi_2() -> None:
    """S2-a (M6): Linux CI enforces the child write sandbox; no skip when landlock is missing."""
    assert landlock_abi() >= 2 and landlock_unavailable(landlock_abi()) is None, landlock_abi()


def test_renames_and_links_inside_one_root_work(layout: Layout) -> None:
    """S2-d (M6): REFER is granted, so cross-directory mv and ln inside a root pass."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    [result] = run(
        layout, enforced(layout.scope(work)), work,
        "mkdir a b && echo x > a/f && mv a/f b/f && ln b/f a/g && mv a b/a && ln b/f \"$TMPDIR/h\"",
    )
    assert code(result) == 0, stderr(result)
    assert (work / "b" / "a" / "g").read_text() == "x\n" and (layout.tmp / "h").exists()


@linux_only
def test_a_root_is_expanded_around_a_deep_protected_entry(layout: Layout) -> None:
    """S2-e (M6): cwd = $HOME with a protected <home>/a/b/c; <home>/a/x stays writable."""
    home = layout.home
    checkout = make_checkout(home / "a" / "b" / "c")
    (home / "a" / "x").mkdir()
    scope = enforced(layout.scope(home, zeta_file=str(checkout / "src" / "zeta" / "__init__.py")))
    results = run(
        layout, scope, home,
        f"touch {home}/a/x/f",
        f"touch {home}/a/b/c/x",
        f"echo y >> {home}/a/b/c/src/zeta/__init__.py",
        f"touch {home}/a/new",  # the cost: no new entries directly in an expanded dir
    )
    assert code(results[0]) == 0, stderr(results[0])
    assert (home / "a" / "x" / "f").exists()
    assert (checkout / "src" / "zeta" / "__init__.py").read_text() == ""
    for denied in results[1:]:
        assert code(denied) != 0 and EPERM in stderr(denied)
    assert not (checkout / "x").exists() and not (home / "a" / "new").exists()


def _wheel(directory: Path) -> Path:
    path = directory / "s2dep-1.0-py3-none-any.whl"
    files = {
        "s2dep/__init__.py": "VALUE = 42\n",
        "s2dep-1.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: s2dep\nVersion: 1.0\n",
        "s2dep-1.0.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
        archive.writestr("s2dep-1.0.dist-info/RECORD", "".join(f"{name},,\n" for name in files) + "s2dep-1.0.dist-info/RECORD,,\n")
    return path


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_uv_sync_and_run_work_in_a_child(layout: Layout) -> None:
    """S2-f (M6): uv links the cache ($TMPDIR) into the venv (cwd), which needs REFER on Linux."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    wheel = _wheel(layout.t / "fake")
    (work / "pyproject.toml").write_text(
        f'[project]\nname = "s2f"\nversion = "0"\nrequires-python = ">=3.12"\n'
        f'dependencies = ["s2dep @ {wheel.as_uri()}"]\n'
    )
    [result] = run(
        layout, enforced(layout.scope(work)), work,
        f"env -u VIRTUAL_ENV UV_CACHE_DIR=\"$TMPDIR/uv-cache\" UV_PYTHON={sys.executable} sh -c"
        " 'uv sync --offline -q && uv run --offline -q python -c \"import s2dep; print(s2dep.VALUE)\"'",
    )
    assert code(result) == 0, stderr(result)
    assert result["structuredContent"]["stdout"].strip().endswith("42")


@linux_only
def test_tmp_works_with_tmpdir_unset(tmp_path: Path) -> None:
    """S2-g (N4): the production temp roots are granted whole; mktemp and tempfile work."""
    layout = make_layout(tmp_path)
    work = layout.t / "fake" / "work"
    work.mkdir()
    scope = enforced(child_write_scope(
        work, layout.home, layout.zeta_home, Settings(), layout.zeta_file, production_temp_roots(), "g",
    ))
    assert scope.landlock is not None and "/tmp" in scope.landlock.grants
    [result] = run(
        layout, scope, work,
        "env -u TMPDIR sh -c 'd=$(mktemp -d) && rmdir \"$d\" && f=$(mktemp /tmp/zeta-s2.XXXXXX) && rm \"$f\""
        " && python3 -c \"import os, tempfile; fd, p = tempfile.mkstemp(); os.unlink(p)\"'",
    )
    assert code(result) == 0, stderr(result)
    scope.release()


@linux_only
def test_a_zeta_home_in_tmp_is_a_named_residual(tmp_path: Path) -> None:
    """S2-j (X2): with the production temp roots, a ZETA_HOME under /tmp is writable and named."""
    layout = make_layout(tmp_path)
    work = layout.t / "fake" / "work"
    work.mkdir()
    zeta_home = Path(tempfile.mkdtemp(prefix="zeta-s2j-", dir="/tmp")).resolve()
    try:
        (zeta_home / "sessions").mkdir()
        scope = enforced(child_write_scope(
            work, layout.home, zeta_home, Settings(), layout.zeta_file, production_temp_roots(), "j",
        ))
        assert f"linux: {zeta_home} inside temp root /tmp not protected" in (scope.reason or "")
        [result] = run(layout, scope, work, f"touch {zeta_home}/sessions/x")
        assert code(result) == 0, stderr(result)
        assert f"zeta sandbox: on (linux: {zeta_home} inside temp root /tmp" in result["content"][0]["text"]
        scope.release()
    finally:
        shutil.rmtree(zeta_home)


def test_merge_gate_and_worktree_prepare_run_in_a_fresh_repository(layout: Layout) -> None:
    """S2-k (m1): no merge-gate, receipts, or .worktrees yet; a linked-worktree child makes them."""
    repo = make_checkout(layout.t / "fake" / "repo")
    for relative in (
        "scripts/merge_gate.py",
        "src/zeta/fleet_board/_ci_facts.py",
        "scripts/worktree.py",
        "src/zeta/__init__.py",
        "src/zeta/locking/__init__.py",
        "src/zeta/worktrees/__init__.py",
    ):
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, repo / relative)
    (repo / "uv.lock").write_text("")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "tools")
    worktree = layout.t / "fake" / "wt"
    git(repo, "worktree", "add", "-q", "--detach", str(worktree), "main")
    # Stands in for `uv sync --locked`: a venv whose python reports zeta from the worktree's src.
    fake_bin = layout.t / "fake" / "bin"
    fake_bin.mkdir()
    (fake_bin / "uv").write_text(
        "#!/bin/sh\nmkdir -p .venv/bin\n"
        "printf '#!/bin/sh\\necho \"$PWD/src/zeta/__init__.py\"\\n' > .venv/bin/python\n"
        "chmod +x .venv/bin/python\n"
    )
    (fake_bin / "uv").chmod(0o755)
    common = repo / ".git"
    assert not (common / "merge-gate").exists() and not (repo / ".worktrees").exists()
    missing = layout.t / "fake" / "missing-extra"
    scope = enforced(layout.scope(worktree, sandbox_write=(str(missing),)))
    results = run(
        layout, scope, worktree,
        f"cd {repo} && {sys.executable} {repo}/scripts/merge_gate.py status",
        f"PATH={fake_bin}:$PATH {sys.executable} scripts/worktree.py prepare t2 --branch t2 --base main --owner s2k",
        f"touch {repo}/x",
    )
    for result in results[:2]:
        assert code(result) == 0, stderr(result)
    assert (common / "merge-gate").is_dir() and (common / "worktree-receipts" / "t2.json").is_file()
    assert (repo / ".worktrees" / "t2" / ".venv" / "bin" / "python").is_file()
    assert code(results[2]) != 0 and EPERM in stderr(results[2])
    if LINUX:
        assert f"linux: missing root {missing} not granted" in (scope.reason or "")
