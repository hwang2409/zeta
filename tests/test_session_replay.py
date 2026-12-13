"""Replay only synthetic retained sessions through the production store."""

import fcntl
import importlib
import json
import os
import runpy
import shutil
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
