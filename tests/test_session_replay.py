"""Replay only synthetic retained sessions through the production store."""

import fcntl
import hashlib
import importlib
import json
import os
import re
import runpy
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from zeta.core.session import SessionManager
from zeta.project_registry import ProjectRegistry
from zeta.storage_format import advance

BENCH = Path(__file__).resolve().parents[1] / "scripts/bench"
OPEN = """
import json, os, sys
from pathlib import Path

home = Path(os.environ['ZETA_HOME'])
sid = sys.argv[1]
meta = home / 'sessions' / sid / 'meta.json'
info = meta.stat()
print(json.dumps([str(home), info.st_ino, info.st_nlink,
                  sorted(str(p.relative_to(home)) for p in home.rglob('*'))]), flush=True)

from zeta.core.session import SessionManager
from zeta.core.session_files import SessionError
manager = SessionManager(home)
manager.open(sid, _read_only=True).store.close()
if '--check-project-memory' in sys.argv:
    project = json.loads(meta.read_text())['project_id']
    from zeta.project_registry import ProjectRegistry
    assert ProjectRegistry(home / 'projects')._entry_memory_state(project).state.project_id == project
meta.unlink()
try:
    manager.open(sid, _read_only=True)
except SessionError:
    sys.exit(42)
raise AssertionError('expected open failure')
"""


def test_session_replay_copy_uses_independent_inodes_and_cleans_up_on_open_failure(
    tmp_path: Path,
) -> None:
    source, sid = _session(tmp_path, with_project=True)
    meta = source / "sessions" / sid / "meta.json"
    project_id = json.loads(meta.read_text())["project_id"]
    excluded = f"projects/{project_id}/auth.json"
    (source / excluded).write_text("fake project credential")
    result = subprocess.run(
        [sys.executable, "-c", """
import shutil, sys
from pathlib import Path
from types import SimpleNamespace

bench, source, sid, open_code = sys.argv[1:]
sys.path.insert(0, bench)
import sandbox
import store_probes

# A read-only store open never uses Ollama. Do not start a server or resolve a hostname.
sandbox.StubOllama = lambda: SimpleNamespace(url='http://127.0.0.1:0', close=lambda: None)
shutil.disk_usage = lambda _: shutil._ntuple_diskusage(0, 0, 20 * 1024**3)
store_probes.SOURCES['fixture'] = Path(source) / 'sessions' / sid
with store_probes.Sandbox('fixture-replay') as store_probes.BOX:
    _, copied = store_probes.make_home('fixture')
    sys.argv = ['-c', copied]
    exec(open_code, {'__name__': '__main__'})
""", str(BENCH), str(source), sid, OPEN],
        env={**os.environ, "HOME": str(tmp_path), "ZETA_HOME": str(source)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 42, result.stderr
    home, inode, nlink, files = json.loads(result.stdout)
    assert not Path(home).exists()
    assert inode != meta.stat().st_ino
    assert nlink == meta.stat().st_nlink == 1
    assert excluded not in files, f"copied unallowlisted project credential: {excluded}"


def test_replay_command_selects_allowlisted_data_and_cleans_up_on_open_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    runner,
) -> None:
    source, sid = _session(tmp_path, with_project=True)
    session = source / "sessions" / sid
    project_id = json.loads((session / "meta.json").read_text())["project_id"]
    project = source / "projects" / project_id
    (project / "AGENTS.md").write_text("project context")
    (project / "auth.json").write_text("fake project credential")
    (source / "sessions" / "unselected").mkdir()
    (source / "accounts").mkdir()
    (source / "secrets").mkdir()
    (source / "accounts" / "auth.json").write_text("fake credential")
    (session / "credentials.json").write_text("fake credential")
    (source / "AGENTS.md").write_text("unrelated identity")
    command = [sys.executable, "-c", OPEN, sid, "--check-project-memory"]
    status = _replay(monkeypatch, source, sid, command)
    result = capfd.readouterr()
    assert status == 42, result.err
    home, inode, nlink, files = json.loads(result.out)
    assert not Path(home).exists()
    assert inode != (session / "meta.json").stat().st_ino
    assert nlink == (session / "meta.json").stat().st_nlink == 1
    excluded = {"AGENTS.md", "accounts", "secrets", "sessions/unselected",
                f"sessions/{sid}/credentials.json"}
    assert not excluded & set(files)
    assert f"projects/{project_id}/auth.json" not in files
    assert f"projects/{project_id}/AGENTS.md" in files
    assert f"projects/{project_id}/memory-current.json" in files
    assert f"projects/{project_id}/inbox" not in files


def _session(tmp_path: Path, *, with_project: bool = False) -> tuple[Path, str]:
    tmp_path.mkdir(mode=0o700, exist_ok=True)
    source = tmp_path / ".zeta"
    project_id = None
    if with_project:
        advance(source, expected_epoch=0)
        project = ProjectRegistry(source / "projects").create_project(
            "synthetic", "test replay", memory_profile="zeta"
        )
        project_id = project.project_id
    opened = SessionManager(source).create(
        provider="ollama", model="fake", cwd=tmp_path, auto_project=False, project_id=project_id
    )
    try:
        return source, opened.metadata.session_id
    finally:
        opened.store.close()


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.syspath_prepend(str(BENCH))
    temp = tmp_path / "owned"
    temp.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temp))
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(0, 0, 20 * 1024**3))
    yield temp
    assert not list(temp.iterdir())


def _replay(monkeypatch, source, sid, command):
    monkeypatch.setenv("ZETA_HOME", str(source))
    script = str(BENCH / "replay_session.py")
    monkeypatch.setattr(sys, "argv", [script, "--session", sid, "--", *command])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(script, run_name="__main__")
    return result.value.code


def test_replay_checks_free_space_before_each_copy(tmp_path, monkeypatch, capfd, runner) -> None:
    source, sid = _session(tmp_path)
    free = iter([20 * 1024**3, 20 * 1024**3 - 1])
    checks = []

    def disk_usage(path):
        checks.append(list(path.rglob("*")))
        return shutil._ntuple_diskusage(0, 0, next(free))

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    status = _replay(monkeypatch, source, sid, [sys.executable, "-c", "print('started')"])
    result = capfd.readouterr()
    assert status == 1
    assert result.out == ""
    assert "at least 20 GiB free" in result.err
    assert checks[0] == []
    assert {path.name for path in checks[1]} == {"projects", "sessions"}


def test_replay_refuses_a_held_runtime_lease_without_mutating_source(
    tmp_path, monkeypatch, capfd, runner,
) -> None:
    source, sid = _session(tmp_path)
    session = source / "sessions" / sid
    lease = session / "runtime.lease"
    before = {path.name: path.read_bytes() for path in session.iterdir() if path.is_file()}
    with lease.open("rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = _replay(monkeypatch, source, sid, [sys.executable, "-c", "print('started')"])
    result = capfd.readouterr()
    assert status == 1
    assert result.out == ""
    assert "active or in use" in result.err
    assert before == {path.name: path.read_bytes() for path in session.iterdir() if path.is_file()}


def test_replay_checks_destination_link_count_before_starting_command(
    tmp_path, monkeypatch, capfd, runner,
) -> None:
    source, sid = _session(tmp_path)
    temp = runner
    original = Path.lstat

    def lstat(path):
        info = original(path)
        if path.name == "meta.json" and path.is_relative_to(temp):
            fields = list(info)
            fields[3] = 2  # Fault injection without creating a hard link.
            return os.stat_result(fields)
        return info

    monkeypatch.setattr(Path, "lstat", lstat)
    status = _replay(monkeypatch, source, sid, [sys.executable, "-c", "print('started')"])
    result = capfd.readouterr()
    assert status == 1
    assert result.out == ""
    assert "unsafe replay destination" in result.err


def test_replay_releases_home_on_sigterm(tmp_path, monkeypatch, runner) -> None:
    source, sid = _session(tmp_path)
    marker = tmp_path / "started"
    command = [sys.executable, "-c", """
import os, signal, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(os.environ['ZETA_HOME'])
os.kill(os.getppid(), signal.SIGTERM)
time.sleep(30)
""", str(marker)]
    assert _replay(monkeypatch, source, sid, command) == 143
    assert not Path(marker.read_text()).exists()



def test_replay_holds_directory_lease_until_copy_finishes(
    tmp_path, monkeypatch, capfd, runner,
) -> None:
    source, sid = _session(tmp_path)
    session = source / "sessions" / sid
    lease = session / "runtime.lease"
    lease.unlink()  # A retained session from before leases were introduced.
    sandbox = importlib.import_module("sandbox")
    copy_file = sandbox._copy_file

    def copy_with_racing_open(parent, name, target, **kwargs):
        if name == "meta.json":
            with lease.open("xb") as runtime:
                fcntl.flock(runtime, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fd = os.open(session, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
        return copy_file(parent, name, target, **kwargs)

    # test-contract: seam inject a competing opener after the directory lease is acquired.
    monkeypatch.setattr(sandbox, "_copy_file", copy_with_racing_open)
    status = _replay(monkeypatch, source, sid, [sys.executable, "-c", "print('started')"])
    result = capfd.readouterr()
    assert status == 1
    assert result.out == ""
    assert "session changed during replay copy" in result.err
    assert lease.read_bytes() == b""


@pytest.mark.platform
def test_replay_command_gives_selected_session_a_fresh_incarnation(tmp_path, monkeypatch, runner):
    from zeta.session_incarnation import current_owner

    source, sid = _session(tmp_path)
    owner = current_owner(source, sid)
    assert owner is not None
    probe = """
import os, sys
from pathlib import Path
from zeta.session_incarnation import current_owner
owner = current_owner(Path(os.environ['ZETA_HOME']), sys.argv[1])
assert owner is not None and owner.source_incarnation_id != sys.argv[2]
"""
    assert _replay(monkeypatch, source, sid, [sys.executable, "-c", probe, sid, owner.source_incarnation_id]) == 0
    assert current_owner(source, sid) == owner


def _tree_snapshot(root: Path) -> list[tuple[str, str, str | None, int, int, int, int]]:
    """Recursive names, content hashes, and mutation-relevant stats (excluding atime)."""
    entries: list[tuple[str, str, str | None, int, int, int, int]] = []
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        rel = str(path.relative_to(root))
        if stat.S_ISDIR(info.st_mode):
            entries.append((rel, "dir", None, 0, stat.S_IMODE(info.st_mode), info.st_nlink, info.st_mtime_ns))
        elif stat.S_ISREG(info.st_mode):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            entries.append((rel, "file", digest, info.st_size, stat.S_IMODE(info.st_mode), info.st_nlink, info.st_mtime_ns))
        elif stat.S_ISLNK(info.st_mode):
            entries.append((rel, "symlink", os.readlink(path), info.st_size, stat.S_IMODE(info.st_mode), info.st_nlink, info.st_mtime_ns))
    return entries


def _make_clean_worktree(tmp_path: Path) -> tuple[Path, str]:
    """Create a tiny clean git worktree whose src/zeta delegates submodules to the repo."""
    repo_root = Path(__file__).resolve().parents[1]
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


def _write_test_attestation(
    home: Path,
    run_id: str,
    allowed_session_ids: list[str],
    *,
    mode: int = 0o600,
    payload: dict | None = None,
) -> Path:
    path = home / ".replay-home-v1.json"
    body = payload if payload is not None else {
        "version": 1,
        "run_id": run_id,
        "allowed_session_ids": allowed_session_ids,
    }
    path.write_text(json.dumps(body, separators=(",", ":")), encoding="utf-8")
    os.chmod(path, mode)
    return path


def _load_bench_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(BENCH))
    sys.modules.pop("bench", None)
    sys.modules.pop("replay_attestation", None)
    return importlib.import_module("bench")


@pytest.mark.platform
def test_replay_wrapper_writes_v1_attestation_and_child_only_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], runner
) -> None:
    """Group 1: wrapper spy sees one copied home, v1 attestation, matching child env, sorted unique IDs."""
    source, sid1 = _session(tmp_path)
    opened2 = SessionManager(source).create(
        provider="ollama", model="fake", cwd=tmp_path, auto_project=False
    )
    sid2 = opened2.metadata.session_id
    opened2.store.close()
    unsorted = [max(sid1, sid2), min(sid1, sid2), max(sid1, sid2)]

    monkeypatch.delenv("ZETA_REPLAY_RUN_ID", raising=False)
    spy = """
import json, os, stat
from pathlib import Path

home = Path(os.environ["ZETA_HOME"])
att = home / ".replay-home-v1.json"
info = att.lstat()
raw = att.read_text(encoding="utf-8")
print(json.dumps({
    "home": str(home),
    "env_run_id": os.environ.get("ZETA_REPLAY_RUN_ID"),
    "raw": raw,
    "data": json.loads(raw),
    "mode": stat.S_IMODE(info.st_mode),
    "nlink": info.st_nlink,
    "is_symlink": att.is_symlink(),
}), flush=True)
"""
    monkeypatch.setenv("ZETA_HOME", str(source))
    script = str(BENCH / "replay_session.py")
    argv = [script]
    for sid in unsorted:
        argv.extend(["--session", sid])
    argv.extend(["--", sys.executable, "-c", spy])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(script, run_name="__main__")
    assert result.value.code == 0
    captured = capfd.readouterr()
    observed = json.loads(captured.out)

    assert "ZETA_REPLAY_RUN_ID" not in os.environ
    assert not Path(observed["home"]).exists()
    assert observed["mode"] == 0o600
    assert observed["nlink"] == 1
    assert observed["is_symlink"] is False
    data = observed["data"]
    assert list(data.keys()) == ["version", "run_id", "allowed_session_ids"]
    assert data["version"] == 1
    assert re.fullmatch(r"[0-9a-f]{32}", data["run_id"])
    assert observed["env_run_id"] == data["run_id"]
    assert data["allowed_session_ids"] == sorted({sid1, sid2})
    assert str(source) not in observed["raw"]
    assert observed["raw"] == json.dumps(data, separators=(",", ":"))


@pytest.mark.platform
def test_direct_replay_mode_refuses_ordinary_home_before_open_and_leaves_source_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Group 2: direct --replay-home against ordinary home refuses before SessionManager.open; tree unchanged."""
    source, sid = _session(tmp_path, with_project=True)
    wt, head = _make_clean_worktree(tmp_path)
    before = _tree_snapshot(source)

    open_calls: list[tuple] = []
    monkeypatch.setattr(SessionManager, "open", lambda *a, **kw: open_calls.append((a, kw)))
    monkeypatch.setenv("ZETA_HOME", str(source))
    monkeypatch.delenv("ZETA_REPLAY_RUN_ID", raising=False)

    bench = _load_bench_module(monkeypatch)
    sys.modules.pop("sandbox", None)
    status = bench.main(["--replay-home", "--session-id", sid, "--head", head, "--tree", str(wt)])
    err = capsys.readouterr().err

    assert status == 1
    assert "replay-home refused" in err
    assert open_calls == []
    assert bench.copy_replay_home is None
    assert "sandbox" not in sys.modules
    assert _tree_snapshot(source) == before


@pytest.mark.platform
def test_replay_attestation_refuses_mismatch_symlinks_permissions_and_path_escape_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Group 3: id/session mismatch, symlinked attestation/session, bad mode, and path escape refuse before open."""
    wt, head = _make_clean_worktree(tmp_path)
    run_id = "a" * 32
    open_calls: list[tuple] = []
    monkeypatch.setattr(SessionManager, "open", lambda *a, **kw: open_calls.append((a, kw)))
    bench = _load_bench_module(monkeypatch)
    ra = importlib.import_module("replay_attestation")

    def run_case(home: Path, sid: str, env_id: str | None) -> tuple[int, str]:
        monkeypatch.setenv("ZETA_HOME", str(home))
        if env_id is None:
            monkeypatch.delenv("ZETA_REPLAY_RUN_ID", raising=False)
        else:
            monkeypatch.setenv("ZETA_REPLAY_RUN_ID", env_id)
        # Point zeta_file inside wt so only attestation/path checks are exercised here.
        real_validate = ra.validate_replay_home
        monkeypatch.setattr(
            bench,
            "validate_replay_home",
            lambda **kw: real_validate(**kw, zeta_file=wt / "src" / "zeta" / "__init__.py"),
        )
        code = bench.main(["--replay-home", "--session-id", sid, "--head", head, "--tree", str(wt)])
        return code, capsys.readouterr().err

    # 3a. Run ID mismatch
    home1, sid1 = _session(tmp_path / "c1")
    _write_test_attestation(home1, run_id, [sid1])
    code, err = run_case(home1, sid1, "b" * 32)
    assert code == 1 and "ZETA_REPLAY_RUN_ID" in err

    # 3b. Requested session not in allowed_session_ids
    code, err = run_case(home1, "other-session", run_id)
    assert code == 1 and "allowed_session_ids" in err

    # 3c. Non-owner-only attestation permissions (0644)
    os.chmod(home1 / ".replay-home-v1.json", 0o644)
    code, err = run_case(home1, sid1, run_id)
    assert code == 1 and "owner-only" in err

    # 3d. Symlinked attestation file
    home2, sid2 = _session(tmp_path / "c2")
    outside_att = tmp_path / "outside-att.json"
    outside_att.write_text(
        json.dumps({"version": 1, "run_id": run_id, "allowed_session_ids": [sid2]}),
        encoding="utf-8",
    )
    os.chmod(outside_att, 0o600)
    (home2 / ".replay-home-v1.json").symlink_to(outside_att)
    code, err = run_case(home2, sid2, run_id)
    assert code == 1 and "replay-home refused" in err

    # 3e. Symlinked selected session directory
    home3, sid3 = _session(tmp_path / "c3")
    outside_session = tmp_path / "outside-session"
    shutil.move(str(home3 / "sessions" / sid3), str(outside_session))
    (home3 / "sessions" / sid3).symlink_to(outside_session)
    _write_test_attestation(home3, run_id, [sid3])
    code, err = run_case(home3, sid3, run_id)
    assert code == 1 and "replay-home refused" in err

    # 3f. Symlinked sessions/ directory
    home4, sid4 = _session(tmp_path / "c4")
    outside_sessions = tmp_path / "outside-sessions"
    shutil.move(str(home4 / "sessions"), str(outside_sessions))
    (home4 / "sessions").symlink_to(outside_sessions)
    _write_test_attestation(home4, run_id, [sid4])
    code, err = run_case(home4, sid4, run_id)
    assert code == 1 and "replay-home refused" in err

    # 3g. Path escape in requested session_id and in allowed_session_ids
    home5, sid5 = _session(tmp_path / "c5")
    _write_test_attestation(home5, run_id, [sid5])
    code, err = run_case(home5, f"../{sid5}", run_id)
    assert code == 1 and "invalid replay session id" in err
    _write_test_attestation(home5, run_id, [f"../{sid5}"])
    code, err = run_case(home5, sid5, run_id)
    assert code == 1 and "invalid replay session id" in err

    # 3h. Malformed / wrong-version / extra-key attestation
    _write_test_attestation(
        home5, run_id, [sid5],
        payload={"version": 2, "run_id": run_id, "allowed_session_ids": [sid5]},
    )
    code, err = run_case(home5, sid5, run_id)
    assert code == 1 and "version" in err

    assert open_calls == []


@pytest.mark.platform
def test_replay_attestation_refuses_head_mismatch_dirty_tree_and_wrong_import_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Group 4: requested head mismatch, dirty tree, and imported-zeta outside worktree refuse before open."""
    home, sid = _session(tmp_path / "home")
    wt, head = _make_clean_worktree(tmp_path)
    run_id = "c" * 32
    _write_test_attestation(home, run_id, [sid])

    open_calls: list[tuple] = []
    monkeypatch.setattr(SessionManager, "open", lambda *a, **kw: open_calls.append((a, kw)))
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_REPLAY_RUN_ID", run_id)

    bench = _load_bench_module(monkeypatch)
    ra = importlib.import_module("replay_attestation")

    # 4a. Imported zeta.__file__ outside the measured worktree (default repo zeta != wt/src/zeta)
    code = bench.main(["--replay-home", "--session-id", sid, "--head", head, "--tree", str(wt)])
    err = capsys.readouterr().err
    assert code == 1 and "outside measured worktree" in err

    # With zeta_file pointing inside wt, test head mismatch and dirty tree.
    real_validate = ra.validate_replay_home
    monkeypatch.setattr(
        bench,
        "validate_replay_home",
        lambda **kw: real_validate(**kw, zeta_file=wt / "src" / "zeta" / "__init__.py"),
    )

    # 4b. Requested --head mismatch
    wrong_head = ("0" if head[0] != "0" else "1") + head[1:]
    code = bench.main(["--replay-home", "--session-id", sid, "--head", wrong_head, "--tree", str(wt)])
    err = capsys.readouterr().err
    assert code == 1 and "does not match requested --head" in err

    # 4c. Dirty worktree (untracked file)
    dirty_file = wt / "untracked.txt"
    dirty_file.write_text("dirty", encoding="utf-8")
    code = bench.main(["--replay-home", "--session-id", sid, "--head", head, "--tree", str(wt)])
    err = capsys.readouterr().err
    assert code == 1 and "dirty" in err
    dirty_file.unlink()

    # 4d. Dirty worktree (modified tracked file)
    tracked = wt / "src" / "zeta" / "__init__.py"
    tracked.write_text(tracked.read_text(encoding="utf-8") + "# modified\n", encoding="utf-8")
    code = bench.main(["--replay-home", "--session-id", sid, "--head", head, "--tree", str(wt)])
    err = capsys.readouterr().err
    assert code == 1 and "dirty" in err

    assert open_calls == []


@pytest.mark.platform
def test_replay_valid_attestation_succeeds_cleans_up_and_preserves_single_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], runner
) -> None:
    """Group 5: valid wrapper-attested replay succeeds, cleans up copy, and preserves link count 1."""
    source, sid = _session(tmp_path / "src-home", with_project=True)
    wt, head = _make_clean_worktree(tmp_path)
    before = _tree_snapshot(source)

    # Child script verifies destination link counts, runs bench.py --replay-home
    # importing zeta from the clean worktree, and confirms sandbox was never imported.
    child_code = """
import json, os, stat, sys
from pathlib import Path

wt_src, bench_dir, sid, head, wt = sys.argv[1:]
sys.path.insert(0, wt_src)
sys.path.insert(0, bench_dir)
home = Path(os.environ["ZETA_HOME"])
dest_links = [
    (str(p.relative_to(home)), p.lstat().st_nlink)
    for p in sorted(home.rglob("*"))
    if stat.S_ISREG(p.lstat().st_mode)
]
import bench
code = bench.main(["--replay-home", "--session-id", sid, "--head", head, "--tree", wt])
assert code == 0, f"expected 0, got {code}"
assert bench.copy_replay_home is None
assert "sandbox" not in sys.modules
print(json.dumps({"home": str(home), "dest_links": dest_links}), flush=True)
"""
    status = _replay(
        monkeypatch,
        source,
        sid,
        [sys.executable, "-c", child_code, str(wt / "src"), str(BENCH), sid, head, str(wt)],
    )
    captured = capfd.readouterr()
    assert status == 0, captured.err

    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 2
    attested = json.loads(lines[0])
    child_report = json.loads(lines[1])

    assert attested["status"] == "attested"
    assert attested["session_id"] == sid
    assert attested["head"] == head
    assert re.fullmatch(r"[0-9a-f]{32}", attested["run_id"])
    assert Path(attested["zeta_file"]).is_relative_to((wt / "src" / "zeta").resolve())

    # Cleanup removed the temporary replay home.
    assert not Path(child_report["home"]).exists()
    # Every copied destination regular file had link count 1.
    assert child_report["dest_links"]
    assert all(nlink == 1 for _, nlink in child_report["dest_links"])
    # Every source file still has link count 1 and the entire source tree is unchanged.
    for path in source.rglob("*"):
        if path.is_file():
            assert path.lstat().st_nlink == 1
    assert _tree_snapshot(source) == before
