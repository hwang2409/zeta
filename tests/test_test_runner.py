from __future__ import annotations

import ctypes
import errno
import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from select import select

import pytest

from tests.support.owned import hang_guard

ROOT = Path(__file__).parents[1]
RUNNER = ROOT / "scripts" / "test-pr.sh"


def test_repository_pytest_rejects_external_import(tmp_path: Path) -> None:
    external_src = tmp_path / "src"
    shutil.copytree(ROOT / "src", external_src)
    external = external_src / "zeta"
    probe = ROOT / "tests" / "test_import_guard_probe.py"
    probe.write_text("def test_probe():\n    assert True\n")
    try:
        result = subprocess.run(
            ["uv", "run", "pytest", "-q", str(probe)],
            cwd=ROOT,
            env={
                **os.environ,
                "PYTHONPATH": str(external.parent),
                "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
            },
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        probe.unlink()
    assert result.returncode == 2
    assert "wrong zeta import:" in result.stdout


def test_repository_pytest_rejects_external_import_with_external_rootdir(
    tmp_path: Path,
) -> None:
    decoy = tmp_path / "decoy" / "zeta"
    shutil.copytree(ROOT / "src" / "zeta", decoy)
    probe = tmp_path / "test_import_guard_rootdir_probe.py"
    probe.write_text("def test_probe():\n    assert True\n")
    rootdir = tmp_path / "rootdir"
    rootdir.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tests.conftest",
            str(probe),
            "--rootdir",
            str(rootdir),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(decoy.parent)},
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 2
    assert "wrong zeta import:" in output


@pytest.fixture
def runner_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A linked worktree, like .worktrees/<name>; its main checkout is tmp_path/main."""
    repo = tmp_path / "main"
    (repo / "scripts").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "zeta").mkdir(parents=True)
    monkeypatch.setenv("ZETA_TEST_SLOT_DIR", str(tmp_path / "slots"))
    for name in ("test-pr.sh", "test_pr.py", "test_pr_owner.py", "test_pr_xdist.py", "test_slot.py"):
        shutil.copy2(RUNNER.with_name(name), repo / "scripts" / name)
    (repo / "src" / "zeta" / "__init__.py").touch()
    for core in (Path("src/zeta/worktrees/__init__.py"), Path("src/zeta/locking/__init__.py")):
        (repo / core).parent.mkdir()
        shutil.copy2(ROOT / core, repo / core)
    (repo / "tests" / "test_deleted.py").touch()
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=repo, check=True
    )
    worktree = tmp_path / "repo"
    subprocess.run(["git", "worktree", "add", "-q", str(worktree)], cwd=repo, check=True)
    return worktree


def pytest_call(*targets: str) -> str:
    plugin = " -p scripts.test_pr_xdist" if os.environ.get("GITHUB_ACTIONS") != "true" else ""
    return f"-m pytest{plugin} -q {' '.join(targets)}".rstrip()


def fake_venv(tmp_path: Path, repo: Path, pytest_body: str) -> dict[str, str]:
    """Stub `uv sync` on PATH and the repo's .venv python; pytest_body runs for `-m pytest`."""
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    python = repo / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = -c ]; then printf \'%s\\n\' "$PWD/src/zeta/__init__.py"; exit 0; fi\n'
        + pytest_body
    )
    python.chmod(0o755)
    return {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}


def assert_not_running(pid: int) -> None:
    """The runner killed pid. On Darwin the killed orphan's parent is launchd, which
    reaps it asynchronously, so it may still be a zombie that kill(pid, 0) accepts."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    if sys.platform == "linux":
        try:
            stat = Path(f"/proc/{pid}/stat").read_bytes()
        except FileNotFoundError:
            return
        state = stat.rpartition(b")")[2].split()[0]
        assert state in (b"Z", b"X"), f"pid {pid} still runs (state {state!r})"
        return
    # proc_pidinfo(PROC_PIDTBSDINFO) fails with ESRCH once a process has exited,
    # zombie or not; a running process returns its struct proc_bsdinfo (136 bytes).
    libc = ctypes.CDLL(None, use_errno=True)
    info = ctypes.create_string_buffer(136)
    size = libc.proc_pidinfo(pid, 3, ctypes.c_uint64(0), info, len(info))
    assert size <= 0 and ctypes.get_errno() == errno.ESRCH, f"pid {pid} still runs"


def run_with_default_record(tmp_path: Path, worktree: Path, home: Path, override: Path | None = None):
    env = fake_venv(tmp_path, worktree, "printf '1 passed\\n'\n")
    env.pop("ZETA_TEST_RECORD_DIR", None)
    if override is not None:
        env["ZETA_TEST_RECORD_DIR"] = str(override)
    env["HOME"] = str(home)
    return subprocess.run(
        ["sh", "scripts/test-pr.sh", "tests/test_deleted.py"],
        cwd=worktree, env=env, text=True, capture_output=True, timeout=hang_guard(30), check=False,
    )


@pytest.mark.platform
def test_runner_prunes_only_expired_default_artifacts(tmp_path: Path, runner_repo: Path) -> None:
    home = tmp_path.resolve() / "home"
    records = home / ".zeta/scratch/test-runs"
    records.mkdir(parents=True)
    cutoff = time.time() - 14 * 24 * 60 * 60
    dead = 2_000_000_000

    def artifact(name: str, mtime: float = cutoff - 60) -> Path:
        path = records / name
        path.write_text("keep or prune")
        os.utime(path, (mtime, mtime))
        return path

    seed = run_with_default_record(tmp_path, runner_repo, home)
    assert seed.returncode == 0, seed.stdout + seed.stderr
    (record,) = records.glob("repo-*.txt")
    plan = record.with_suffix(".plan.json")
    expired = [record, plan]
    for path in expired:
        os.utime(path, (cutoff - 60, cutoff - 60))
    raw_record, raw_plan = record.read_bytes(), plan.read_bytes()
    removed_bytes = sum(path.stat().st_size for path in expired)

    def candidate(label: str, pid: int, log: bytes | None, plan_bytes: bytes | None, *, recent: bool = False):
        stem = f"{label}-abcd-20000101T000000Z-{pid}"
        result = []
        for suffix, raw in ((".txt", log), (".plan.json", plan_bytes)):
            if raw is not None:
                path = records / (stem + suffix)
                path.write_bytes(raw)
                mtime = cutoff + 60 if recent and suffix == ".txt" else cutoff - 60
                os.utime(path, (mtime, mtime))
                result.append(path)
        return result

    notes = artifact("notes.txt")
    kept = [notes, artifact("note.plan.json"), artifact(f"../sibling-abcd-20000101T000000Z-{dead}.txt")]
    kept += candidate("active", os.getpid(), raw_record, raw_plan)
    kept += candidate("recent", dead, raw_record, raw_plan, recent=True)
    kept += candidate("log-orphan", dead, raw_record, None)
    kept += candidate("plan-orphan", dead, None, raw_plan)
    kept += candidate("incomplete", dead, raw_record.rsplit(b"\n", 2)[0] + b"\n", raw_plan)
    kept += candidate("mismatched", dead, raw_record, raw_plan + b"\n")
    kept += candidate("unrecognized", dead, b"unrelated log", b"unrelated plan")
    nested = records / f"directory-abcd-20000101T000000Z-{dead}.txt"
    nested.mkdir()
    kept.append(artifact(f"{nested.name}/nested-abcd-20000101T000000Z-{dead}.txt"))
    link = records / f"link-abcd-20000101T000000Z-{dead}.txt"
    link.symlink_to(notes)
    retained = {path: path.read_bytes() for path in kept}
    result = run_with_default_record(tmp_path, runner_repo, home)
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(not p.exists() for p in expired)
    assert all(path.is_file() and path.read_bytes() == data for path, data in retained.items())
    assert link.is_symlink()
    print(f"retention fixture: {removed_bytes} bytes removed, {sum(map(len, retained.values()))} bytes retained")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=runner_repo, text=True).strip()
    (new_record,) = records.glob("repo-*.txt")
    assert f"head sha: {head}\n" in new_record.read_text()
    assert json.loads(new_record.with_suffix(".plan.json").read_text())["head"] == head


@pytest.mark.platform
@pytest.mark.parametrize("destination", ["symlink-parent", "symlink-root", "custom"])
def test_runner_does_not_prune_other_directories(tmp_path: Path, runner_repo: Path, destination: str) -> None:
    home = tmp_path.resolve() / "home"
    default_records = home / ".zeta/scratch/test-runs"
    outside = tmp_path / "outside/test-runs"
    seed = run_with_default_record(tmp_path, runner_repo, home)
    assert seed.returncode == 0, seed.stdout + seed.stderr
    outside.parent.mkdir()
    default_records.rename(outside)
    pair = {path: path.read_bytes() for path in outside.iterdir()}
    assert len(pair) == 2
    for path in pair:
        os.utime(path, (1, 1))
    if destination == "symlink-parent":
        default_records.parent.rmdir()
        default_records.parent.symlink_to(outside.parent, target_is_directory=True)
    elif destination == "symlink-root":
        default_records.symlink_to(outside, target_is_directory=True)
    result = run_with_default_record(tmp_path, runner_repo, home, outside if destination == "custom" else None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(path.is_file() and path.read_bytes() == data for path, data in pair.items())


def test_runner_refuses_main_checkout(tmp_path: Path, runner_repo: Path) -> None:
    main = tmp_path / "main"
    env = fake_venv(tmp_path, main, "echo 'unexpected pytest call'; exit 1\n")
    (tmp_path / "uv").write_text("#!/bin/sh\necho 'unexpected uv call'; exit 1\n")
    result = run_runner(main, env, tmp_path / "record.txt", "tests/test_deleted.py")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "is the main checkout" in result.stderr
    assert "unexpected" not in result.stdout + result.stderr
    assert not (main / ".venv/.metadata_never_index").exists()


def test_runner_refuses_wrong_import(tmp_path: Path, runner_repo: Path) -> None:
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected pytest call'; exit 1\n")
    (runner_repo / ".venv" / "bin" / "python").write_text(
        "#!/bin/sh\nprintf '%s\\n' /outside/site-packages/zeta/__init__.py\n"
    )
    result = run_runner(runner_repo, env, tmp_path / "record.txt", "tests/test_deleted.py")
    assert result.returncode == 2
    assert (
        "refusing: zeta imports from /outside/site-packages/zeta/__init__.py"
        in result.stderr
    )


def test_runner_records_explicit_test(tmp_path: Path, runner_repo: Path) -> None:
    test_file = tmp_path / "test probe.py"
    test_file.touch()
    record = tmp_path / "record.txt"
    env = fake_venv(tmp_path, runner_repo, "printf '1 passed\\n'\n")
    result = run_runner(runner_repo, env, record, str(test_file))
    assert result.returncode == 0, result.stdout + result.stderr
    contents = record.read_text()
    assert "head sha:" in contents
    assert "dirty-tree digest:" in contents
    assert "zeta.__file__: " in contents
    assert f"/.venv/bin/python {pytest_call()}" in contents
    assert "pytest exit 0" in contents
    assert "1 passed" in contents


@pytest.mark.platform
def test_runner_marks_venv_after_sync(tmp_path: Path, runner_repo: Path) -> None:
    env = fake_venv(tmp_path, runner_repo, "printf '1 passed\\n'\n")
    # Simulate uv replacing the existing environment, not just reusing it.
    (runner_repo / ".venv").rename(runner_repo / "new-venv")
    (tmp_path / "uv").write_text("#!/bin/sh\nmv new-venv .venv\n")
    result = run_runner(runner_repo, env, tmp_path / "record.txt", "tests/test_deleted.py")
    assert result.returncode == 0, result.stdout + result.stderr
    marker = runner_repo / ".venv/.metadata_never_index"
    assert marker.is_file() == (sys.platform == "darwin"), "runner did not mark the synced environment on Darwin"
    if marker.exists():
        assert marker.stat().st_size == 0


def test_runner_ignores_deleted_tests_during_discovery(
    tmp_path: Path, runner_repo: Path
) -> None:
    (runner_repo / "tests" / "test_deleted.py").unlink()
    subprocess.run(["git", "commit", "-qam", "delete test"], cwd=runner_repo, check=True)
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected pytest call'; exit 1\n")
    result = subprocess.run(
        [
            str(runner_repo / "scripts" / "test-pr.sh"),
            "--record",
            str(tmp_path / "record.txt"),
        ],
        cwd=runner_repo,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no changed tests; no tests run" in result.stdout


@pytest.mark.parametrize("target_count", [1, 2])
def test_runner_invokes_discovered_tests(
    tmp_path: Path, runner_repo: Path, target_count: int
) -> None:
    targets = [f"tests/test_{idx}.py" for idx in range(target_count)]
    for target in reversed(targets):
        (runner_repo / target).touch()
    record = tmp_path / "record.txt"
    log = tmp_path / "pytest.log"
    env = fake_venv(
        tmp_path,
        runner_repo,
        f"printf '%s\\n' \"$*\" >> {shlex.quote(str(log))}\nprintf '1 passed\\n'\n",
    )
    result = subprocess.run(
        ["sh", "scripts/test-pr.sh", "--record", str(record)],
        cwd=runner_repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = log.read_text().splitlines()
    contents = record.read_text()
    if target_count == 1:
        assert calls == [pytest_call(targets[0])], "one changed file must run once"
        assert f"run: file {targets[0]} (all changed tests)\n" in contents
    else:
        assert calls == [
            *(pytest_call(target) for target in targets),
            pytest_call(*targets),
        ]
        labels = [line for line in contents.splitlines() if line.startswith("run: ")]
        assert labels == [*(f"run: file {target}" for target in targets), "run: all changed tests"]
    assert contents.count("counts: 1 passed \npytest exit 0\n") == len(calls)


@pytest.mark.parametrize(("stop", "status"), [("exit 7", 7), ("kill -TERM $$", 143)])
def test_runner_streams_and_records_failed_output(
    tmp_path: Path, runner_repo: Path, stop: str, status: int
) -> None:
    target = "tests/test_probe.py"
    (runner_repo / target).touch()
    record = tmp_path / "record.txt"
    gate = tmp_path / "release"
    os.mkfifo(gate)
    early = b"started on stdout\nstarted on stderr\n"
    env = fake_venv(
        tmp_path,
        runner_repo,
        "printf 'started on stdout\\n'\nprintf 'started on stderr\\n' >&2\n"
        f"read -r release < {shlex.quote(str(gate))}\n"
        "dd if=/dev/zero bs=65536 count=16 2>/dev/null | tr '\\000' x\n"
        "printf '\\n1 failed\\n\\n\\n'\n"
        f"{stop}\n",
    )
    with (
        os.fdopen(os.open(gate, os.O_RDWR), "wb", buffering=0) as release,
        subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(record)],
            cwd=runner_repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as proc,
    ):
        prefix = b""
        try:
            assert proc.stdout is not None
            while early not in prefix:
                ready, _, _ = select([proc.stdout], [], [], 10)
                assert ready, "pytest output must be visible before pytest exits"
                chunk = os.read(proc.stdout.fileno(), 4096)
                assert chunk, "runner exited before forwarding pytest output"
                prefix += chunk
            release.write(b"continue\n")
            stdout, stderr = proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
    assert proc.returncode == 1
    assert f"test-pr: failed: file {target} (all changed tests) (pytest exit {status})".encode() in stderr
    pytest_output = early + b"x" * 1048576 + b"\n1 failed\n\n\n"
    python = runner_repo / ".venv" / "bin" / "python"
    command = f"\ncommand: isolated {python} {pytest_call(target)}\n".encode()
    streamed = (prefix + stdout).removeprefix(command)
    if status == 7:
        assert streamed == pytest_output
    else:
        # The shell may append a signal diagnostic to the merged stream.
        assert streamed.startswith(pytest_output)
    footer = (
        f"\nrun: file {target} (all changed tests)\ncounts: 1 failed \npytest exit {status}\n"
    ).encode()
    assert record.read_bytes().partition(command)[2] == streamed + footer


def run_runner(
    repo: Path, env: dict[str, str], record: Path, *args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", "scripts/test-pr.sh", "--record", str(record), *args],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def commit_file(repo: Path, path: str) -> str:
    (repo / path).write_text("# change\n")
    subprocess.run(["git", "add", path], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", path], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True, check=True
    ).stdout.strip()


def test_runner_production_only_change_is_not_success(
    tmp_path: Path, runner_repo: Path
) -> None:
    commit_file(runner_repo, "src/zeta/__init__.py")
    record = tmp_path / "record.txt"
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected pytest call'; exit 1\n")
    result = run_runner(runner_repo, env, record)
    assert result.returncode == 3, result.stdout + result.stderr
    assert "no behavioral target selected" in result.stderr
    assert "result: no behavioral target selected; no tests run\n" in record.read_text()
    plan = json.loads((tmp_path / "record.plan.json").read_text())
    assert (plan["status"], plan["targets"]) == ("no_behavioral_target", [])

    planned = run_runner(runner_repo, env, tmp_path / "plan.txt", "--plan")
    assert planned.returncode == 3, planned.stdout + planned.stderr
    assert json.loads(planned.stdout)["status"] == "no_behavioral_target"


def test_runner_test_helper_only_change_is_not_success(
    tmp_path: Path, runner_repo: Path
) -> None:
    commit_file(runner_repo, "tests/conftest.py")
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected pytest call'; exit 1\n")
    planned = run_runner(runner_repo, env, tmp_path / "plan.txt", "--plan")
    assert json.loads(planned.stdout)["status"] == "no_behavioral_target"
    assert planned.returncode == 3, planned.stdout + planned.stderr


def test_runner_plan_records_exact_head_targets(tmp_path: Path, runner_repo: Path) -> None:
    commit_file(runner_repo, "tests/test_changed.py")
    head = commit_file(runner_repo, "src/zeta/__init__.py")
    record = tmp_path / "record.txt"
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected pytest call'; exit 1\n")
    result = run_runner(runner_repo, env, record, "--plan")
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)
    assert plan["head"] == head
    assert plan["dirty"] is False
    assert plan["status"] == "selected"
    assert plan["targets"] == [
        {"path": "tests/test_changed.py", "reason": "changed since origin/main merge base"}
    ]
    plan_path = tmp_path / "record.plan.json"
    assert json.loads(plan_path.read_text()) == plan
    contents = record.read_text()
    assert f"head sha: {head}\n" in contents
    assert f"plan: {plan_path}\n" in contents
    assert "result: plan only (selected); no tests run\n" in contents


def test_runner_plan_marks_dirty_head(tmp_path: Path, runner_repo: Path) -> None:
    (runner_repo / "tests" / "test_new.py").touch()
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected pytest call'; exit 1\n")
    result = run_runner(runner_repo, env, tmp_path / "record.txt", "--plan")
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)
    assert plan["dirty"] is True
    empty_digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert plan["dirty_tree_digest"] != empty_digest
    assert plan["targets"] == [{"path": "tests/test_new.py", "reason": "untracked test file"}]


def test_runner_rejects_missing_explicit_path(tmp_path: Path, runner_repo: Path) -> None:
    record = tmp_path / "record.txt"
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected uv call'; exit 1\n")
    result = run_runner(
        runner_repo, env, record, "tests/test_deleted.py", "tests/test_gone.py::test_a"
    )
    assert result.returncode == 2
    assert "test-pr: explicit path not found: tests/test_gone.py::test_a" in result.stderr
    assert "unexpected" not in result.stdout
    assert not record.exists()


def test_runner_explicit_paths_override_discovery(tmp_path: Path, runner_repo: Path) -> None:
    commit_file(runner_repo, "tests/test_changed.py")
    (runner_repo / "tests" / "test_extra.py").touch()
    record = tmp_path / "record.txt"
    log = tmp_path / "pytest.log"
    env = fake_venv(
        tmp_path,
        runner_repo,
        f"printf '%s\\n' \"$*\" >> {shlex.quote(str(log))}\nprintf '1 passed\\n'\n",
    )
    result = run_runner(
        runner_repo,
        env,
        record,
        "tests/test_deleted.py::test_a",
        "tests/test_extra.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text().splitlines() == [
        pytest_call("tests/test_deleted.py::test_a", "tests/test_extra.py")
    ]
    contents = record.read_text()
    assert [line for line in contents.splitlines() if line.startswith("run: ")] == [
        "run: explicit tests"
    ]
    assert json.loads((tmp_path / "record.plan.json").read_text())["targets"] == [
        {"path": "tests/test_deleted.py::test_a", "reason": "explicit path"},
        {"path": "tests/test_extra.py", "reason": "explicit path"},
    ]


def test_runner_needs_origin_main_only_for_discovery(
    tmp_path: Path, runner_repo: Path
) -> None:
    subprocess.run(
        ["git", "update-ref", "-d", "refs/remotes/origin/main"], cwd=runner_repo, check=True
    )
    env = fake_venv(tmp_path, runner_repo, "printf '1 passed\\n'\n")
    explicit = run_runner(runner_repo, env, tmp_path / "explicit.txt", "tests/test_deleted.py")
    assert explicit.returncode == 0, explicit.stdout + explicit.stderr
    discovery = run_runner(runner_repo, env, tmp_path / "discovery.txt")
    assert discovery.returncode == 2, discovery.stdout + discovery.stderr
    assert "test-pr: no origin/main merge base" in discovery.stderr


def test_runner_untracked_non_test_file_is_not_a_change(
    tmp_path: Path, runner_repo: Path
) -> None:
    (runner_repo / "notes.txt").write_text("scratch\n")
    env = fake_venv(tmp_path, runner_repo, "echo 'unexpected pytest call'; exit 1\n")
    result = run_runner(runner_repo, env, tmp_path / "record.txt", "--plan")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["status"] == "no_changes"

    (runner_repo / "src" / "zeta" / "__init__.py").write_text("# uncommitted\n")
    tracked = run_runner(runner_repo, env, tmp_path / "tracked.txt", "--plan")
    assert tracked.returncode == 3, tracked.stdout + tracked.stderr
    assert json.loads(tracked.stdout)["status"] == "no_behavioral_target"


def test_runner_plan_skips_uv_sync_and_venv_import(tmp_path: Path, runner_repo: Path) -> None:
    commit_file(runner_repo, "tests/test_changed.py")
    (runner_repo / "tests" / "test_untracked.py").write_text("def test_u():\n    assert True\n")
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\necho 'unexpected uv call' >&2\nexit 1\n")
    uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    record = tmp_path / "plan-novenv.txt"
    assert not (runner_repo / ".venv").exists()

    result = run_runner(runner_repo, env, record, "--plan")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "unexpected uv call" not in result.stderr
    assert not (runner_repo / ".venv").exists()
    plan = json.loads(result.stdout)
    assert plan["status"] == "selected"
    assert plan["dirty"] is True
    assert plan["targets"] == [
        {"path": "tests/test_changed.py", "reason": "changed since origin/main merge base"},
        {"path": "tests/test_untracked.py", "reason": "untracked test file"},
    ]
    assert json.loads((tmp_path / "plan-novenv.plan.json").read_text()) == plan
    assert "result: plan only (selected); no tests run\n" in record.read_text()


def test_runner_plan_refuses_main_checkout(tmp_path: Path, runner_repo: Path) -> None:
    main = tmp_path / "main"
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\necho 'unexpected uv call' >&2\nexit 1\n")
    uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    record = tmp_path / "main-plan.txt"

    result = run_runner(main, env, record, "--plan")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "is the main checkout" in result.stderr
    assert "unexpected uv call" not in result.stderr
    assert not record.exists()
    assert not (tmp_path / "main-plan.plan.json").exists()


def test_runner_plan_handles_renamed_and_deleted_tests(
    tmp_path: Path, runner_repo: Path
) -> None:
    (runner_repo / "tests" / "test_deleted.py").write_text("def test_one():\n    assert 1 == 1\n")
    subprocess.run(["git", "commit", "-qam", "populate test_deleted"], cwd=runner_repo, check=True)
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=runner_repo, check=True
    )
    subprocess.run(
        ["git", "mv", "tests/test_deleted.py", "tests/test_renamed.py"],
        cwd=runner_repo,
        check=True,
    )
    subprocess.run(["git", "commit", "-qam", "rename test"], cwd=runner_repo, check=True)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    result = run_runner(runner_repo, env, tmp_path / "renamed.txt", "--plan")
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)
    assert plan["status"] == "selected"
    assert plan["targets"] == [
        {"path": "tests/test_renamed.py", "reason": "changed since origin/main merge base"}
    ]


def test_runner_plan_reports_git_subcommand_on_failure(
    tmp_path: Path, runner_repo: Path
) -> None:
    real_git = shutil.which("git")
    assert real_git is not None
    fake_git = tmp_path / "git"
    fake_git.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '    if [ "$arg" = "ls-files" ]; then exit 17; fi\n'
        "done\n"
        f"exec {shlex.quote(real_git)} \"$@\"\n"
    )
    fake_git.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}

    result = run_runner(runner_repo, env, tmp_path / "fail.txt", "--plan")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "git ls-files failed (exit 17)" in result.stderr
    assert "--no-optional-locks" not in result.stderr


def test_runner_plan_missing_git_exits_2(tmp_path: Path, runner_repo: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("sh", "dirname", "python3"):
        tool_path = shutil.which(tool)
        assert tool_path is not None
        (bin_dir / tool).symlink_to(tool_path)
    env = {**os.environ, "PATH": str(bin_dir)}

    result = run_runner(runner_repo, env, tmp_path / "nogit.txt", "--plan")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "git rev-parse failed (exit 127)" in result.stderr


def test_direct_runner_run_git_many_reaps_children_on_launch_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import test_pr

    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []

    def fake_popen(*_args: object, **_kwargs: object) -> subprocess.Popen[bytes]:
        if not spawned:
            proc = real_popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                stdout=subprocess.PIPE,
            )
            spawned.append(proc)
            return proc
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(test_pr.subprocess, "Popen", fake_popen)
    try:
        with pytest.raises(test_pr.Refused, match=r"git ls-files failed \(exit 126\)"):
            test_pr.DirectRunner().run_git_many(
                [
                    (["--no-optional-locks", "diff", "HEAD"], True),
                    (["--no-optional-locks", "ls-files"], True),
                ]
            )
        assert len(spawned) == 1
        assert spawned[0].poll() is not None
        assert spawned[0].stdout is not None
        assert spawned[0].stdout.closed
    finally:
        for proc in spawned:
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=hang_guard())
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()


@pytest.mark.platform
@pytest.mark.parametrize(
    ("stage", "sig", "expected"),
    [
        ("success", None, 0),
        ("leaked-grandchild", None, 1),
        ("leaked-grandchild-primary-failure", None, 1),
        pytest.param(
            "success-with-pid-churn", None, 0,
            marks=pytest.mark.skipif(
                sys.platform != "darwin", reason="Darwin uses a UID-wide PID scan"
            ),
        ),
        pytest.param(
            "leaked-grandchild-with-pid-churn", None, 1,
            marks=pytest.mark.skipif(
                sys.platform != "darwin", reason="Darwin uses a UID-wide PID scan"
            ),
        ),
        ("active", signal.SIGHUP, -signal.SIGHUP),
        ("active", signal.SIGINT, -signal.SIGINT),
        ("active", signal.SIGTERM, -signal.SIGTERM),
        ("active", signal.SIGQUIT, -signal.SIGQUIT),
        ("sync-failure", None, 2),
        ("import-failure", None, 2),
        ("plan-publication-failure", None, 1),
        ("record-publication-failure", None, 1),
        ("exec-failure", None, 1),
        ("restart-after-duplicate-signal", signal.SIGTERM, -signal.SIGTERM),
    ],
)
def test_runner_owns_lifecycle(
    tmp_path: Path, runner_repo: Path, stage: str, sig: signal.Signals | None, expected: int
) -> None:
    target = "tests/test_deleted.py"
    record = tmp_path / "record.txt"
    plan = record.with_suffix(".plan.json")
    env = fake_venv(tmp_path, runner_repo, "echo '1 passed'\n")
    venv_python = runner_repo / ".venv/bin/python"
    escaped = tmp_path / "escaped.pid"
    scratch_file = tmp_path / "scratch"
    launcher = tmp_path / "launcher.py"
    launcher.write_text(
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "if sys.argv[1] in ('grandchild', 'grandchild-exit'):\n"
        "    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGQUIT):\n"
        "        signal.signal(sig, signal.SIG_IGN)\n"
        "    assert os.getsid(0) == os.getpid()\n"
        f"    Path({str(escaped)!r}).write_text(str(os.getpid()))\n"
        "    if sys.argv[1] == 'grandchild-exit':\n"
        "        sys.exit(0)\n"
        "    while True: signal.pause()\n"
        "elif sys.argv[1] in ('child', 'child-exit'):\n"
        "    mode = 'grandchild-exit' if sys.argv[1] == 'child-exit' else 'grandchild'\n"
        "    subprocess.Popen([sys.executable, '-I', '-S', __file__, mode],\n"
        "                     start_new_session=True, stdin=subprocess.DEVNULL)\n"
        "else:\n"
        "    child_mode = 'child-exit' if sys.argv[1] == 'clean' else 'child'\n"
        "    subprocess.run([sys.executable, '-I', '-S', __file__, child_mode], check=True)\n"
        f"    marker = Path({str(escaped)!r})\n"
        "    while not marker.exists() or not marker.read_text(): time.sleep(0.01)\n"
        "    if sys.argv[1] == 'clean':\n"
        "        pid = int(marker.read_text())\n"
        "        while True:\n"
        "            if sys.platform == 'linux':\n"
        "                try:\n"
        "                    st = Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()[0]\n"
        "                except OSError:\n"
        "                    break\n"
        "                if st in ('Z', 'X', 'x'):\n"
        "                    break\n"
        "            else:\n"
        "                try:\n"
        "                    os.kill(pid, 0)\n"
        "                except ProcessLookupError:\n"
        "                    break\n"
        "            time.sleep(0.005)\n"
        "    print('READY', flush=True)\n"
        "    if sys.argv[1] == 'hold':\n"
        "        while True: signal.pause()\n"
        "    print('1 passed', flush=True)\n"
        "    if sys.argv[1] == 'fail':\n"
        "        sys.exit(7)\n"
    )
    def q(path):
        return shlex.quote(str(path))


    start = f"{q(sys.executable)} -I -S {q(launcher)}"
    mark_scratch = (
        f'printf "%s\\n" "$TMPDIR" > {q(scratch_file)}\n'
        'mkdir "$TMPDIR/readonly"\nchmod 500 "$TMPDIR/readonly"\n'
    )
    good_import = "printf '%s\\n' \"$PWD/src/zeta/__init__.py\"\n"
    import_body = good_import
    suite_mode = (
        "hold"
        if sig
        else "clean"
        if stage in {"success", "success-with-pid-churn"}
        else "fail"
        if stage == "leaked-grandchild-primary-failure"
        else "exit"
    )
    suite_body = f"{mark_scratch}exec {start} {suite_mode}\n"
    if stage == "sync-failure":
        (tmp_path / "uv").write_text(f"#!/bin/sh\n{start} exit\nexit 7\n")
    elif stage == "import-failure":
        import_body = f"{mark_scratch}{start} exit\nexit 7\n"
    elif stage.endswith("publication-failure"):
        # The import has already launched (and left an escaped grandchild).
        import_body = f"{mark_scratch}{start} exit >&2\n{good_import}"
        (plan if stage.startswith("plan") else record).mkdir()
    elif stage == "exec-failure":
        # Import succeeds; its executable disappears before the pytest launch.
        import_body = f"{mark_scratch}{start} exit >&2\nrm -- {q(venv_python)}\n{good_import}"
    venv_python.write_text(f'#!/bin/sh\nif [ "$1" = -c ]; then\n{import_body}exit 0\nfi\n{suite_body}')

    unrelated_file = tmp_path / "unrelated.pid"
    caller = (
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        "p = subprocess.Popen(['sleep', '120'], stdin=-3, stdout=-3, stderr=-3)\n"
        f"Path({str(unrelated_file)!r}).write_text(str(p.pid))\n"
        "os.execvp(sys.argv[1], sys.argv[1:])\n"
    )
    try:
        with ExitStack() as churn, subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", caller,
             "sh", "scripts/test-pr.sh", "--record", str(record), target],
            cwd=runner_repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        ) as proc:
            try:
                churners = []
                if stage.endswith("-with-pid-churn"):
                    # Sibling processes keep the same-UID inventory changing
                    # without belonging to the runner's responsibility scope.
                    for _ in range(4):
                        worker = churn.enter_context(subprocess.Popen(
                            ["/bin/sh", "-c", "while :; do /usr/bin/true; done"],
                        ))
                        churn.callback(worker.kill)
                        churners.append(worker)
                if sig:
                    assert proc.stdout is not None
                    seen = b""
                    while b"READY\n" not in seen:
                        ready, _, _ = select([proc.stdout], [], [], hang_guard(10))
                        assert ready, "runner did not reach the launch gate"
                        chunk = os.read(proc.stdout.fileno(), 4096)
                        assert chunk, "runner exited before READY"
                        seen += chunk
                    assert os.getsid(int(escaped.read_text())) != proc.pid
                    assert os.getpgid(int(unrelated_file.read_text())) == proc.pid
                    proc.send_signal(sig)
                    if stage == "restart-after-duplicate-signal":
                        proc.send_signal(sig)
                stdout, stderr = proc.communicate(timeout=hang_guard(15))
                assert all(worker.poll() is None for worker in churners)
            finally:
                churn.close()
                if proc.poll() is None:
                    proc.kill()
        assert proc.returncode == expected, (stdout, stderr)
        escaped_pid = int(escaped.read_text())
        unrelated_pid = int(unrelated_file.read_text())
        assert_not_running(escaped_pid)
        if stage != "sync-failure":
            assert not Path(scratch_file.read_text().strip()).parents[1].exists()
        if stage == "exec-failure":
            assert "pytest exit 127" in record.read_text()
            assert "leaked live descendants" not in record.read_text()
        if stage in {"sync-failure", "import-failure", "plan-publication-failure"}:
            assert not record.exists()
        if stage in {"success", "success-with-pid-churn"}:
            contents = record.read_text()
            assert "pytest exit 0" in contents
            assert "leaked live descendants" not in contents
            assert b"leaked" not in stderr
        if stage in {"leaked-grandchild", "leaked-grandchild-with-pid-churn"}:
            contents = record.read_text()
            assert "pytest exit 0" in contents
            assert f"leaked live descendants killed (1): {escaped_pid}\n" in contents
            assert str(unrelated_pid) not in contents
            assert f"leaked 1 live descendant(s) after pytest exit: {escaped_pid}".encode() in stderr
        if stage == "leaked-grandchild-primary-failure":
            contents = record.read_text()
            assert "pytest exit 7" in contents
            assert f"leaked live descendants killed (1): {escaped_pid}\n" in contents
            assert b"(pytest exit 7)" in stderr
        if stage == "restart-after-duplicate-signal":
            # Reuse the same public record after an interrupted invocation;
            # neither old cleanup nor status may affect the restarted run.
            venv_python.write_text(f'#!/bin/sh\nif [ "$1" = -c ]; then\n{good_import}exit 0\nfi\n'
                                   f"{mark_scratch}exec {start} clean\n")
            escaped.unlink()
            result = run_runner(runner_repo, env, record, target)
            assert result.returncode == 0, result.stdout + result.stderr
            assert record.read_text().count("pytest exit 0") == 1
            assert_not_running(int(escaped.read_text()))
            assert not Path(scratch_file.read_text().strip()).parents[1].exists()
        # The caller started this child before exec, in the public runner's
        # own group. It has no ownership relationship with the test worker.
        os.kill(unrelated_pid, 0)
    finally:
        for marker in (escaped, unrelated_file):
            try:
                os.kill(int(marker.read_text()), signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError, ValueError):
                pass


def test_linux_tree_live_parses_non_utf8_proc_stat_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location(
        "test_pr_owner_bytes_probe", ROOT / "scripts" / "test_pr_owner.py"
    )
    assert spec is not None and spec.loader is not None
    owner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner_mod)

    proc_root = tmp_path / "proc"

    def fake_path(raw: str) -> Path:
        if raw.startswith("/proc/"):
            return proc_root / raw.removeprefix("/proc/")
        return Path(raw)

    monkeypatch.setattr(owner_mod, "Path", fake_path)
    tree = owner_mod.LinuxTree.__new__(owner_mod.LinuxTree)

    cases = [
        (4242, b"4242 (bad\xff)comm) S 1 2 3\n", True),
        (4243, b"4243 (bad\xfe)comm) Z 1 2 3\n", False),
        (4244, b"4244 (bad\x80) X 1 2 3\n", False),
        (4245, b"4245 (bad\x80) x 1 2 3\n", False),
        (4246, b"4246 (truncated\xff", False),
        (4247, b"4247 (empty\xff) \n", False),
    ]
    for pid, payload, expected in cases:
        stat_path = proc_root / str(pid) / "stat"
        stat_path.parent.mkdir(parents=True, exist_ok=True)
        stat_path.write_bytes(payload)
        assert tree._live(pid) is expected

    # Missing /proc/<pid>/stat (process exited racing the scan) stays False.
    assert tree._live(9999) is False
