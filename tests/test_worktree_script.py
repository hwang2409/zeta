"""scripts/worktree.py against temporary repositories with real git and a fake `uv` first on PATH."""

from __future__ import annotations

import fcntl
import json
import os
import select
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/worktree.py"
GUARD = 30

# Stands in for `uv sync --locked`: builds the worktree's own .venv offline. STUB_MODE picks the behavior.
STUB_SYNC = """\
import os, pathlib, subprocess, sys
mode, elsewhere = os.environ.get("STUB_MODE", "ok"), sys.argv[1]
if mode == "stale-lock":
    sys.exit("error: The lockfile at `uv.lock` needs to be updated, but `--locked` was provided.")
if mode in ("block", "hang"):
    print("sync-started", flush=True)
    sys.stdin.read()
    if mode == "hang":
        sys.exit(1)
subprocess.run([sys.executable, "-m", "venv", "--without-pip", ".venv"], check=True)
site = next(pathlib.Path(".venv/lib").glob("python*/site-packages"))
source = pathlib.Path(elsewhere if mode == "wrong-import" else "src").resolve()
(site / "editable.pth").write_text(f"{source}\\n")
"""


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, check=True, timeout=GUARD, capture_output=True, text=True,
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "src/zeta").mkdir(parents=True)
    (root / "src/zeta/__init__.py").write_text("")
    (root / "uv.lock").write_text("version = 1\n")
    (root / ".gitignore").write_text(".venv/\n.worktrees/\n")
    git(tmp_path, "init", "-q", "-b", "main", str(root))
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    (tmp_path / "stub_sync.py").write_text(STUB_SYNC)
    (tmp_path / "bin").mkdir()
    uv = tmp_path / "bin/uv"
    uv.write_text(f'#!/bin/sh\nexec {sys.executable} {tmp_path / "stub_sync.py"} {tmp_path / "elsewhere"}\n')
    uv.chmod(0o755)
    (tmp_path / "elsewhere/zeta").mkdir(parents=True)
    (tmp_path / "elsewhere/zeta/__init__.py").write_text("")
    return root


def env(repo: Path, mode: str = "ok") -> dict[str, str]:
    return {**os.environ, "PATH": f"{repo.parent / 'bin'}{os.pathsep}{os.environ['PATH']}", "STUB_MODE": mode}


def run(repo: Path, *args: str, mode: str = "ok") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=repo, env=env(repo, mode),
        capture_output=True, text=True, timeout=GUARD, check=False,
    )


def prepare(repo: Path, name: str = "w1", mode: str = "ok", owner: str = "lead-a") -> subprocess.CompletedProcess[str]:
    return run(repo, "prepare", name, "--branch", f"b-{name}", "--base", "main", "--owner", owner, mode=mode)


def start_blocked_prepare(repo: Path, mode: str) -> subprocess.Popen[str]:
    """Start a prepare whose stub sync waits on stdin; return once the sync has started."""
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "prepare", "w1", "--branch", "b-w1", "--base", "main", "--owner", "lead-a"],
        cwd=repo, env=env(repo, mode), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    ready, _, _ = select.select([proc.stdout], [], [], GUARD)
    assert ready and proc.stdout.readline() == "sync-started\n", "stub sync never started"
    return proc


def receipt(repo: Path, name: str = "w1") -> Path:
    return repo / ".git/worktree-receipts" / f"{name}.json"


def listing(repo: Path) -> str:
    result = run(repo, "list")
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_prepare_writes_receipt_and_exact_cleanup_removes_only_it(repo: Path) -> None:
    result = prepare(repo)
    assert result.returncode == 0, result.stderr
    path = (repo / ".worktrees/w1").resolve()
    data = json.loads(receipt(repo).read_text())
    head = git(repo, "rev-parse", "main").strip()
    assert data["path"] == str(path) and data["owner"] == "lead-a" and data["branch"] == "b-w1"
    assert data["base"] == head and data["head"] == head and data["created_at"]
    assert data["python"] == str(path / ".venv/bin/python")
    assert len(data["lockfile_sha256"]) == 64
    assert listing(repo).startswith("present ")

    git(repo, "worktree", "add", "-q", "-b", "other", str(repo / ".worktrees/other"))
    before = git(repo, "worktree", "list", "--porcelain")
    dry = run(repo, "cleanup", "w1", "--owner", "lead-a")
    assert dry.returncode == 0 and "dry run: would remove" in dry.stdout, dry.stderr
    assert git(repo, "worktree", "list", "--porcelain") == before and path.is_dir() and receipt(repo).exists()

    applied = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert not path.exists() and not receipt(repo).exists()
    assert (repo / ".worktrees/other").is_dir() and git(repo, "branch", "--list", "b-w1")
    assert listing(repo) == ""


@pytest.mark.platform
def test_prepare_marks_only_managed_directories(repo: Path) -> None:
    marker = ".metadata_never_index"
    (repo / ".venv").mkdir()
    result = prepare(repo, "w1")
    assert result.returncode == 0, result.stderr
    root_marker = repo / ".worktrees" / marker
    first_inode = root_marker.stat().st_ino if root_marker.is_file() else None
    result = prepare(repo, "w2")
    assert result.returncode == 0, result.stderr
    directories = [repo / ".worktrees", *(repo / ".worktrees" / name / ".venv" for name in ("w1", "w2"))]
    marked = sum((path / marker).is_file() for path in directories)
    expected = len(directories) if sys.platform == "darwin" else 0
    assert marked == expected, f"marked {marked}/{len(directories)} managed directories; expected {expected}"
    if expected:
        assert root_marker.stat().st_ino == first_inode
        assert all((path / marker).stat().st_size == 0 for path in directories)
    assert not (repo / marker).exists() and not (repo / ".venv" / marker).exists()


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only marker")
@pytest.mark.parametrize("linked", ["directory", "marker"])
def test_prepare_does_not_write_through_spotlight_links(repo: Path, linked: str) -> None:
    marker = ".metadata_never_index"
    outside = repo.parent / "outside"
    outside.mkdir()
    worktrees = repo / ".worktrees"
    if linked == "directory":
        worktrees.symlink_to(outside, target_is_directory=True)
        result = prepare(repo)
        assert result.returncode == 1 and "is a symbolic link" in result.stderr, result.stderr
        assert not (outside / "w1").exists()
    else:
        worktrees.mkdir()
        (worktrees / marker).symlink_to(outside / marker)
        result = prepare(repo)
        assert result.returncode == 0, result.stderr
        assert "could not mark" in result.stderr and (worktrees / marker).is_symlink()
    assert not (outside / marker).exists()


@pytest.mark.parametrize(
    ("mode", "message"),
    [("stale-lock", "failed (is uv.lock out of date"), ("wrong-import", "zeta does not import from")],
)
def test_failed_sync_or_wrong_import_writes_no_receipt_and_deletes_nothing(repo: Path, mode: str, message: str) -> None:
    result = prepare(repo, mode=mode)
    assert result.returncode == 1 and message in result.stderr, result.stderr
    assert not receipt(repo).exists() and (repo / ".worktrees/w1").is_dir()
    assert listing(repo).startswith("orphan ")
    refused = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert refused.returncode == 1 and "has no receipt" in refused.stderr
    assert (repo / ".worktrees/w1").is_dir()


@pytest.mark.parametrize("change", ["tracked", "untracked"])
def test_dirty_worktree_refused(repo: Path, change: str) -> None:
    assert prepare(repo).returncode == 0
    path = repo / ".worktrees/w1"
    (path / ("uv.lock" if change == "tracked" else "notes.txt")).write_text("edit\n")
    assert listing(repo).startswith("dirty ")
    result = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert result.returncode == 1 and "has tracked changes or untracked files" in result.stderr
    assert path.is_dir() and receipt(repo).exists()


def test_gone_worktree_drops_only_its_receipt(repo: Path) -> None:
    assert prepare(repo).returncode == 0
    git(repo, "worktree", "move", ".worktrees/w1", ".worktrees/moved")
    assert listing(repo).startswith("gone ")
    dry = run(repo, "cleanup", "w1", "--owner", "lead-a")
    assert dry.returncode == 0 and "would delete only its receipt" in dry.stdout, dry.stderr
    assert receipt(repo).exists()
    applied = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert applied.returncode == 0 and "deleted its receipt" in applied.stdout, applied.stderr
    assert not receipt(repo).exists() and (repo / ".worktrees/moved").is_dir()
    assert git(repo, "branch", "--list", "b-w1")


def test_deleted_but_registered_worktree_is_missing_and_refused(repo: Path) -> None:
    assert prepare(repo).returncode == 0
    shutil.rmtree(repo / ".worktrees/w1")
    assert listing(repo).startswith("missing ")
    result = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert result.returncode == 1 and "is not a registered worktree directory" in result.stderr
    assert receipt(repo).exists()


def test_nested_worktree_blocks_cleanup(repo: Path) -> None:
    assert prepare(repo).returncode == 0
    outer = repo / ".worktrees/w1"
    git(outer, "worktree", "add", "-q", "-b", "nested", ".worktrees/inner")
    (outer / ".worktrees/inner/work.txt").write_text("uncommitted\n")
    result = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert (outer / ".worktrees/inner/work.txt").read_text() == "uncommitted\n", "nested worktree was deleted"
    assert result.returncode == 1 and "contains other worktrees" in result.stderr, result.stderr
    assert receipt(repo).exists()


@pytest.mark.parametrize("text", ["{bad", "[]", json.dumps({"path": "/x", "owner": "lead-a"})])
def test_invalid_receipt_is_listed_and_refused(repo: Path, text: str) -> None:
    assert prepare(repo, name="good").returncode == 0
    assert prepare(repo).returncode == 0
    receipt(repo).write_text(text)
    lines = listing(repo).splitlines()
    assert lines[0].startswith("present ") and " good " in lines[0]
    assert lines[1].startswith("invalid ") and " w1 " in lines[1]
    result = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert result.returncode == 1 and "is invalid" in result.stderr and "Traceback" not in result.stderr
    assert (repo / ".worktrees/w1").is_dir() and receipt(repo).read_text() == text


def test_missing_uv_refused_without_traceback(repo: Path) -> None:
    (repo.parent / "gitonly").mkdir()
    (repo.parent / "gitonly/git").symlink_to(shutil.which("git"))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "prepare", "w1", "--branch", "b-w1", "--base", "main", "--owner", "lead-a"],
        cwd=repo, env={**os.environ, "PATH": str(repo.parent / "gitonly")},
        capture_output=True, text=True, timeout=GUARD, check=False,
    )
    assert result.returncode == 1 and "uv is not on PATH" in result.stderr, result.stderr
    assert "Traceback" not in result.stderr
    assert (repo / ".worktrees/w1").is_dir() and not receipt(repo).exists()


def test_mismatched_branch_or_receipt_path_refused(repo: Path) -> None:
    assert prepare(repo).returncode == 0
    path = repo / ".worktrees/w1"
    git(path, "switch", "-q", "-c", "elsewhere")
    assert listing(repo).startswith("mismatched ")
    result = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert result.returncode == 1 and "is not on branch b-w1" in result.stderr

    git(path, "switch", "-q", "b-w1")
    data = json.loads(receipt(repo).read_text())
    receipt(repo).write_text(json.dumps({**data, "path": str(repo / "src")}))
    result = run(repo, "cleanup", "w1", "--owner", "lead-a", "--apply")
    assert result.returncode == 1 and "receipt path" in result.stderr
    assert path.is_dir() and (repo / "src").is_dir()


def test_wrong_owner_and_missing_receipt_refused(repo: Path) -> None:
    assert prepare(repo).returncode == 0
    result = run(repo, "cleanup", "w1", "--owner", "lead-b", "--apply")
    assert result.returncode == 1 and "owned by 'lead-a'" in result.stderr
    assert (repo / ".worktrees/w1").is_dir()

    git(repo, "worktree", "add", "-q", "-b", "manual", str(repo / ".worktrees/manual"))
    result = run(repo, "cleanup", "manual", "--owner", "lead-a", "--apply")
    assert result.returncode == 1 and "has no receipt" in result.stderr
    assert (repo / ".worktrees/manual").is_dir()
    assert "manual" not in listing(repo)

    result = run(repo, "cleanup", "../w1", "--owner", "lead-a", "--apply")
    assert result.returncode == 2 and "bad worktree name" in result.stderr


def test_concurrent_prepare_of_one_name_fails_cleanly(repo: Path) -> None:
    first = start_blocked_prepare(repo, "block")
    try:
        second = run(repo, "prepare", "w1", "--branch", "b-w1-again", "--base", "main", "--owner", "lead-b")
        assert second.returncode == 1 and "another prepare or cleanup of w1 is running" in second.stderr
        assert not git(repo, "branch", "--list", "b-w1-again")
    finally:
        first.stdin.close()
        first.wait(GUARD)
    assert first.returncode == 0, first.stderr.read()
    assert json.loads(receipt(repo).read_text())["owner"] == "lead-a"
    again = prepare(repo, owner="lead-b")
    assert again.returncode == 1 and "already has a receipt" in again.stderr


def test_cancelled_prepare_leaves_orphan_and_deletes_nothing(repo: Path) -> None:
    proc = start_blocked_prepare(repo, "hang")
    try:
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(GUARD) == -signal.SIGTERM
    finally:
        proc.stdin.close()
        proc.kill()
        proc.wait(GUARD)
    assert not receipt(repo).exists() and (repo / ".worktrees/w1").is_dir()
    assert listing(repo).startswith("orphan ")
    again = prepare(repo)
    assert again.returncode == 1 and "already exists without a receipt" in again.stderr
    assert (repo / ".worktrees/w1").is_dir()


def test_stale_apply_refuses_partial_lsof_results_without_changes(repo: Path) -> None:
    assert prepare(repo).returncode == 0
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait(GUARD)
    record = receipt(repo)
    data = json.loads(record.read_text())
    record.write_text(json.dumps({**data, "owner_pid": ended.pid, "created_at": "2000-01-01T00:00:00Z"}))
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    worktrees = (repo / ".worktrees").resolve()
    shim = repo.parent / "bin/lsof"
    # A partial scan still finds the root cwd; only stderr distinguishes it from a usable result.
    shim.write_text(
        '#!/bin/sh\n'
        'warn=yes\nscope=\n'
        'while [ "$#" -gt 0 ]; do\n'
        '    case "$1" in\n'
        '        +w) warn=no ;;\n'
        '        -w) warn=yes ;;\n'
        '        +D) shift; scope=$1 ;;\n'
        '    esac\n'
        '    shift\n'
        'done\n'
        f'[ "$scope" = {shlex.quote(str(worktrees))} ] && [ "$PWD" = "$scope" ] || exit 3\n'
        'printf "p123\\000\\nfcwd\\000n%s\\000\\n" "$scope"\n'
        'if [ "$warn" = yes ]; then\n'
        '    echo "lsof: WARNING: incomplete traversal" >&2\n'
        'fi\n'
        'exit 1\n'
    )
    shim.chmod(0o755)
    before = record.read_bytes()
    registered = git(repo, "worktree", "list", "--porcelain")

    result = run(repo, "stale", "--apply")

    assert (worktrees / "w1").is_dir(), "stale removed a worktree after a partial lsof scan"
    assert record.read_bytes() == before
    assert git(repo, "worktree", "list", "--porcelain") == registered
    assert result.returncode == 2, result
    assert "cannot check which worktrees are in use" in result.stderr
    assert "lsof: WARNING: incomplete traversal" in result.stderr
    assert not result.stdout


def test_stale_removes_only_clean_pushed_unused_worktrees_of_dead_owners(repo: Path) -> None:
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait(GUARD)
    recorded = {}
    for name in ("dead", "dirty", "unpushed", "busy", "live", "legacy", "young", "notime", "gone"):
        assert prepare(repo, name).returncode == 0
        data = json.loads(receipt(repo, name).read_text())
        recorded[name] = data.get("owner_pid")
        data["owner_pid"] = os.getpid() if name in ("live", "gone") else ended.pid
        if name == "legacy":
            del data["owner_pid"]
        if name == "notime":
            del data["created_at"]
        elif name != "young":
            data["created_at"] = "2000-01-01T00:00:00Z"
        receipt(repo, name).write_text(json.dumps(data))
    git(repo, "worktree", "remove", str(repo / ".worktrees/gone"))
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    (repo / ".worktrees/dirty/new.txt").write_text("work")
    git(repo / ".worktrees/unpushed", "commit", "-q", "--allow-empty", "-m", "local only")
    # Require source-side scoping without handing the script any protected path.
    lsof = shutil.which("lsof")
    assert lsof is not None
    worktrees = (repo / ".worktrees").resolve()
    shim = repo.parent / "bin/lsof"
    shim.write_text(
        '#!/bin/sh\nprev=\nfor arg do\n'
        f'    if [ "$prev" = +D ] && [ "$arg" = {shlex.quote(str(worktrees))} ]; then\n'
        f'        exec {shlex.quote(lsof)} "$@"\n'
        '    fi\n    prev=$arg\ndone\necho "expected lsof scoped to .worktrees" >&2\nexit 1\n'
    )
    shim.chmod(0o755)
    nested = worktrees / "busy/src/zeta"
    busy = subprocess.Popen(["sleep", str(GUARD)], cwd=nested)
    try:
        dry = run(repo, "stale")
        assert f"dry run: would remove {(repo / '.worktrees/dead').resolve()} " in dry.stdout, dry.stderr
        assert dry.stdout.count("dry run: would remove") == 1 and dry.returncode == 0
        assert (repo / ".worktrees/dead").is_dir()
        applied = run(repo, "stale", "--apply")
    finally:
        busy.kill()
        busy.wait(GUARD)
    assert not (repo / ".worktrees/dead").exists() and not receipt(repo, "dead").exists(), applied.stdout
    assert applied.returncode == 0, applied.stderr
    for name in ("dirty", "unpushed", "busy", "live", "legacy", "young", "notime"):
        assert (repo / ".worktrees" / name).is_dir() and receipt(repo, name).exists(), applied.stdout
    assert receipt(repo, "gone").exists(), applied.stdout
    assert "kept dirty: refusing: " in applied.stdout and "untracked" in applied.stdout
    assert "kept unpushed: refusing: HEAD" in applied.stdout
    assert "kept busy: refusing: " in applied.stdout and "cwd of a running process" in applied.stdout
    assert "kept live: refusing: live owner 'lead-a' is alive" in applied.stdout
    assert "kept gone: refusing: gone owner 'lead-a' is alive" in applied.stdout
    assert "kept legacy: refusing: legacy has no owner_pid" in applied.stdout
    assert "kept young: refusing: young is younger than 6h" in applied.stdout
    assert "kept notime: refusing: notime is younger than 6h" in applied.stdout
    assert set(recorded.values()) == {os.getpid()}, "prepare records the calling process as owner"


def test_sweep_reports_exact_head_but_will_not_remove_an_unobserved_lane(repo: Path) -> None:
    assert prepare(repo).returncode == 0
    assert prepare(repo, "other", owner="lead-b").returncode == 0
    git(repo, "worktree", "add", "-qb", "legacy", str(repo / ".worktrees/legacy"))
    path = repo / ".worktrees/w1"
    (path / "uv.lock").write_text("version = 2\n")
    git(path, "commit", "-qam", "landed change")
    git(repo, "merge", "-q", "--ff-only", "b-w1")
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    data = json.loads(receipt(repo).read_text())
    receipt(repo).write_text(json.dumps({**data, "owner_pid": 2_000_000_000}))
    head = git(path, "rev-parse", "HEAD").strip()
    assert data["head"] != head
    before = git(repo, "worktree", "list", "--porcelain")
    receipts_before = {p: p.read_bytes() for p in receipt(repo).parent.iterdir()}

    dry = run(repo, "sweep", "--owner", "lead-a")
    assert dry.returncode == 0, dry.stderr
    assert f"dry run: w1: HEAD {head} merged into origin/main ({head})" in dry.stdout
    assert "kept other: other is owned by 'lead-b'" in dry.stdout
    assert "kept legacy: no receipt" in dry.stdout
    assert "sweep is report-only" in dry.stdout and "use cleanup" not in dry.stdout
    for selection in ((), ("w1",), ("--owner", "lead-a")):
        assert run(repo, "sweep", *selection, "--apply").returncode == 2
    assert run(repo, "sweep", "w*", "--owner", "lead-a", "--apply").returncode == 2
    wrong_owner = run(repo, "sweep", "w1", "--owner", "lead-b", "--apply")
    assert wrong_owner.returncode == 1 and "is owned by 'lead-a'" in wrong_owner.stderr
    applied = run(repo, "sweep", "w1", "--owner", "lead-a", "--apply")
    assert applied.returncode == 1 and "cannot verify that the lane is inactive" in applied.stderr
    assert "sweep is report-only" in applied.stderr and "use cleanup" not in applied.stderr
    assert f"HEAD {head}" in applied.stderr
    assert git(repo, "worktree", "list", "--porcelain") == before
    assert {p: p.read_bytes() for p in receipt(repo).parent.iterdir()} == receipts_before
    assert git(repo, "rev-parse", "refs/heads/b-w1").strip() == head


@pytest.mark.parametrize(
    ("change", "reason"),
    [("commit", "not merged into origin/main"), ("untracked", "dirty worktree"),
     ("owner", "not 'lead-a'"), ("locked", "protected by git worktree lock"),
     ("live", "receipt owner PID"), ("concurrent", "another prepare or cleanup of w1 is running")],
)
def test_sweep_apply_rechecks_after_the_plan(repo: Path, change: str, reason: str) -> None:
    assert prepare(repo).returncode == 0
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    path = repo / ".worktrees/w1"
    data = json.loads(receipt(repo).read_text())
    data["owner_pid"] = 2_000_000_000
    receipt(repo).write_text(json.dumps(data))
    selection = ("sweep", "w1", "--owner", "lead-a")
    assert "merged into origin/main" in run(repo, *selection).stdout
    if change == "commit":
        git(path, "commit", "--allow-empty", "-qm", "unpushed change")
        git(repo, "update-ref", "refs/remotes/origin/topic", "b-w1")
    elif change == "untracked":
        (path / "untracked.txt").write_text("keep me")
    elif change == "owner":
        receipt(repo).write_text(json.dumps({**data, "owner": "lead-b"}))
    elif change == "locked":
        git(repo, "worktree", "lock", "--reason", "keep this checkout", str(path))
    elif change == "live":
        receipt(repo).write_text(json.dumps({**data, "owner_pid": os.getpid()}))
    with receipt(repo).with_suffix(".lock").open() as lock:
        if change == "concurrent":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run(repo, *selection, "--apply")
    assert result.returncode == 1 and reason in result.stderr, result.stderr
    assert path.is_dir() and receipt(repo).is_file() and git(repo, "branch", "--list", "b-w1")
