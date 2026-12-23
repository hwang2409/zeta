from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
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
    shutil.copy2(RUNNER, repo / "scripts" / "test-pr.sh")
    (repo / "src" / "zeta" / "__init__.py").touch()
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


def fake_venv(tmp_path: Path, repo: Path, pytest_body: str) -> dict[str, str]:
    """Stub `uv sync` on PATH and the repo's .venv python; pytest_body runs for `-m pytest`."""
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    python = repo / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = -c ]; then printf \'%s\\n\' "$PWD/src/zeta/__init__.py"; exit 0; fi\n'
        + pytest_body
    )
    python.chmod(0o755)
    return {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}


def test_runner_refuses_main_checkout(tmp_path: Path, runner_repo: Path) -> None:
    main = tmp_path / "main"
    env = fake_venv(tmp_path, main, "echo 'unexpected pytest call'; exit 1\n")
    (tmp_path / "uv").write_text("#!/bin/sh\necho 'unexpected uv call'; exit 1\n")
    result = run_runner(main, env, tmp_path / "record.txt", "tests/test_deleted.py")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "is the main checkout" in result.stderr
    assert "unexpected" not in result.stdout + result.stderr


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
    assert "/.venv/bin/python -m pytest -q" in contents
    assert "pytest exit 0" in contents
    assert "1 passed" in contents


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
        assert calls == [f"-m pytest -q {targets[0]}"], "one changed file must run once"
        assert f"run: file {targets[0]} (all changed tests)\n" in contents
    else:
        assert calls == [
            *(f"-m pytest -q {target}" for target in targets),
            f"-m pytest -q {' '.join(targets)}",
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
    command = f"\ncommand: isolated {python} -m pytest -q {target}\n".encode()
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
    record = tmp_path / "record.txt"
    log = tmp_path / "pytest.log"
    env = fake_venv(
        tmp_path,
        runner_repo,
        f"printf '%s\\n' \"$*\" >> {shlex.quote(str(log))}\nprintf '1 passed\\n'\n",
    )
    result = run_runner(runner_repo, env, record, "tests/test_deleted.py::test_a")
    assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text().splitlines() == ["-m pytest -q tests/test_deleted.py::test_a"]
    assert json.loads((tmp_path / "record.plan.json").read_text())["targets"] == [
        {"path": "tests/test_deleted.py::test_a", "reason": "explicit path"}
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


@pytest.mark.platform
def test_runner_removes_temp_dir_on_normal_exit_even_with_readonly_files(
    tmp_path: Path, runner_repo: Path
) -> None:
    target = "tests/test_probe.py"
    (runner_repo / target).touch()
    record = tmp_path / "record.txt"
    temp_marker = tmp_path / "temp-dir.txt"
    env = fake_venv(
        tmp_path,
        runner_repo,
        f"printf '%s\\n' \"$TMPDIR\" > {shlex.quote(str(temp_marker))}\n"
        "mkdir -p \"$TMPDIR/ro\"\n"
        "printf 'x' > \"$TMPDIR/ro/file\"\n"
        "chmod 400 \"$TMPDIR/ro/file\"\n"
        "chmod 500 \"$TMPDIR/ro\"\n"
        "printf '1 passed\\n'\n",
    )
    result = run_runner(runner_repo, env, record, target)
    assert result.returncode == 0, result.stdout + result.stderr
    recorded_tmpdir = Path(temp_marker.read_text().strip())
    # recorded_tmpdir is <session_tmp>/r1/s/tmp; session_tmp itself must be gone.
    session_tmp = recorded_tmpdir.parents[2]
    assert session_tmp.name.startswith("zeta-test-pr.")
    assert not session_tmp.exists()


@pytest.mark.platform
@pytest.mark.parametrize(
    ("sig", "mode"),
    [
        (signal.SIGTERM, "pid"),
        (signal.SIGINT, "pid"),
        (signal.SIGHUP, "pid"),
        (signal.SIGQUIT, "pid"),
        (signal.SIGTERM, "pgid"),
        (signal.SIGINT, "pgid"),
    ],
)
def test_runner_kills_descendant_process_group_and_removes_temp_dir_on_catchable_signals(
    tmp_path: Path, runner_repo: Path, sig: signal.Signals, mode: str
) -> None:
    target = "tests/test_probe.py"
    (runner_repo / target).touch()
    record = tmp_path / "record.txt"
    temp_marker = tmp_path / "temp-dir.txt"
    leader_pid_file = tmp_path / "leader.pid"
    child_pid_file = tmp_path / "child.pid"
    sibling_pid_file = tmp_path / "sibling.pid"
    gate = tmp_path / "hold"
    os.mkfifo(gate)

    # Spawn a descendant that ignores catchable signals so cleanup must escalate to
    # SIGKILL on the isolated command's owned process group.
    child_script = (
        "trap '' HUP INT TERM QUIT\n"
        f"printf '%s\\n' \"$$\" > {shlex.quote(str(child_pid_file))}\n"
        "while :; do sleep 1; done\n"
    )
    env = fake_venv(
        tmp_path,
        runner_repo,
        f"printf '%s\\n' \"$TMPDIR\" > {shlex.quote(str(temp_marker))}\n"
        f"printf '%s\\n' \"$$\" > {shlex.quote(str(leader_pid_file))}\n"
        f"sh -c {shlex.quote(child_script)} </dev/null >/dev/null 2>&1 &\n"
        f"while [ ! -s {shlex.quote(str(child_pid_file))} ]; do sleep 0.02; done\n"
        "printf 'READY\\n'\n"
        f"exec < {shlex.quote(str(gate))}\n"
        "read -r _\n",
    )
    # Launch a sibling in the runner's own process group to prove pid-mode cleanup
    # never signals the runner's or caller's process group.
    launcher = (
        "import os, signal, subprocess, sys; "
        "[signal.signal(s, signal.SIG_DFL) for s in "
        "(signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGQUIT)]; "
        "sib = subprocess.Popen(['sleep', '60'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        f"open({str(sibling_pid_file)!r}, 'w').write(str(sib.pid)); "
        "os.execvp(sys.argv[1], sys.argv[1:])"
    )
    sibling_pid: int | None = None
    child_pid: int | None = None
    sibling_alive = False
    with (
        os.fdopen(os.open(gate, os.O_RDWR), "wb", buffering=0),
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                launcher,
                "sh",
                "scripts/test-pr.sh",
                "--record",
                str(record),
                target,
            ],
            cwd=runner_repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as proc,
    ):
        assert proc.stdout is not None
        seen = b""
        try:
            while b"READY\n" not in seen:
                ready, _, _ = select([proc.stdout], [], [], hang_guard(10))
                assert ready, "runner did not reach ready marker"
                chunk = os.read(proc.stdout.fileno(), 4096)
                assert chunk, "runner exited before ready marker"
                seen += chunk
            session_tmp = Path(temp_marker.read_text().strip()).parents[2]
            assert session_tmp.name.startswith("zeta-test-pr.")
            assert session_tmp.is_dir()
            leader_pid = int(leader_pid_file.read_text().strip())
            child_pid = int(child_pid_file.read_text().strip())
            sibling_pid = int(sibling_pid_file.read_text().strip())
            assert os.getpgid(leader_pid) == leader_pid
            assert os.getpgid(child_pid) == leader_pid
            assert os.getpgid(child_pid) != proc.pid
            assert os.getpgid(sibling_pid) == proc.pid

            if mode == "pid":
                os.kill(proc.pid, sig)
            else:
                os.killpg(proc.pid, sig)
            proc.communicate(timeout=hang_guard(10))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            if child_pid is not None:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if sibling_pid is not None:
                if mode == "pid":
                    try:
                        os.kill(sibling_pid, 0)
                        sibling_alive = True
                    except ProcessLookupError:
                        sibling_alive = False
                try:
                    os.kill(sibling_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    assert proc.returncode == -sig.value
    assert not session_tmp.exists()
    assert child_pid is not None
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    if mode == "pid":
        assert sibling_alive, "runner must never signal its own process group"
