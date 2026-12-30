from __future__ import annotations

import os
import pwd
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from select import select

import pytest

from tests.support.owned import hang_guard

ROOT = Path(__file__).parents[1]
RUNNER = ROOT / "scripts" / "test-pr.sh"
HOST_TEST_SLOT_SH = (
    Path(pwd.getpwuid(os.getuid()).pw_dir)
    / ".zeta"
    / "scratch"
    / "neenmachine"
    / "local-ci"
    / "test-slot.sh"
)


def _import_slots_module():
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import test_pr_slots

    return test_pr_slots


@pytest.fixture
def slot_runner_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Linked worktree copy of scripts/test-pr.sh and its helper modules."""
    repo = tmp_path / "main"
    (repo / "scripts").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "zeta").mkdir(parents=True)
    for name in ("test-pr.sh", "test_pr.py", "test_pr_owner.py", "test_pr_slots.py"):
        shutil.copy2(ROOT / "scripts" / name, repo / "scripts" / name)
    (repo / "src" / "zeta" / "__init__.py").touch()
    (repo / "tests" / "test_inert.py").write_text("def test_ok():\n    assert True\n")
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


def _fake_venv(tmp_path: Path, repo: Path, pytest_body: str) -> dict[str, str]:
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
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    env.pop("_ZETA_TEST_PR_SLOT_OWNER", None)
    return env


def _read_until(stream, needle: bytes, timeout: float | None = None) -> bytes:
    limit = hang_guard(15) if timeout is None else timeout
    deadline = time.monotonic() + limit
    buf = b""
    while needle not in buf:
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"timed out waiting for {needle!r}; saw {buf!r}"
        ready, _, _ = select([stream], [], [], remaining)
        assert ready, f"stream idle waiting for {needle!r}; saw {buf!r}"
        chunk = os.read(stream.fileno(), 4096)
        assert chunk, f"EOF waiting for {needle!r}; saw {buf!r}"
        buf += chunk
    return buf


def _make_sibling_slot(slot_dir: Path, index: int) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", "import signal; signal.pause()"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    slot = slot_dir / f"slot.{index}"
    slot.mkdir(parents=True, exist_ok=False)
    (slot / "pid").write_text(f"{proc.pid}\n", encoding="utf-8")
    (slot / "cmd").write_text("sibling-holder\n", encoding="utf-8")
    return proc


def _stop_procs(procs: list[subprocess.Popen[bytes]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=hang_guard(10))


def test_slot_dir_ignores_isolated_home(tmp_path: Path) -> None:
    slots = _import_slots_module()
    isolated_home = tmp_path / "isolated-home"
    isolated_home.mkdir()
    login_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    expected = login_home / ".zeta" / "scratch" / "neenmachine" / "local-ci" / "test-slots"

    resolved = slots.resolve_slot_dir({"HOME": str(isolated_home)})
    assert resolved == expected
    assert not resolved.is_relative_to(isolated_home)

    custom = tmp_path / "custom-slots"
    assert slots.resolve_slot_dir({"HOME": str(isolated_home), "ZETA_TEST_SLOT_DIR": str(custom)}) == custom


@pytest.mark.parametrize("bad_value", ["0", "-2", "abc"])
def test_invalid_test_slots_refused(
    tmp_path: Path, slot_runner_repo: Path, bad_value: str
) -> None:
    env = _fake_venv(tmp_path, slot_runner_repo, "echo 'unexpected pytest'; exit 1\n")
    env["ZETA_TEST_SLOT_DIR"] = str(tmp_path / "slots")
    env["TEST_SLOTS"] = bad_value
    result = subprocess.run(
        ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "rec.txt"), "tests/test_inert.py"],
        cwd=slot_runner_repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=hang_guard(15),
        check=False,
    )
    assert result.returncode == 2
    assert "refusing:" in result.stderr
    assert "unexpected pytest" not in result.stdout


@pytest.mark.platform
def test_help_and_plan_skip_slot_wait(tmp_path: Path, slot_runner_repo: Path) -> None:
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    holders = [_make_sibling_slot(slot_dir, i) for i in (1, 2, 3)]
    try:
        env = _fake_venv(tmp_path, slot_runner_repo, "echo 'unexpected pytest'; exit 1\n")
        env["ZETA_TEST_SLOT_DIR"] = str(slot_dir)

        help_res = subprocess.run(
            ["sh", "scripts/test-pr.sh", "--help"],
            cwd=slot_runner_repo,
            env=env,
            text=True,
            capture_output=True,
            timeout=hang_guard(15),
            check=False,
        )
        assert help_res.returncode == 0
        assert "usage:" in help_res.stdout

        plan_res = subprocess.run(
            ["sh", "scripts/test-pr.sh", "--plan", "--record", str(tmp_path / "plan.txt")],
            cwd=slot_runner_repo,
            env=env,
            text=True,
            capture_output=True,
            timeout=hang_guard(15),
            check=False,
        )
        assert plan_res.returncode == 0, plan_res.stderr
        assert "all 3 test slots busy" not in plan_res.stderr
        assert sorted(p.name for p in slot_dir.glob("slot.*")) == ["slot.1", "slot.2", "slot.3"]
    finally:
        _stop_procs(holders)


@pytest.mark.platform
def test_host_slot_pool_caps_at_3_and_admits_4th_on_release(
    tmp_path: Path, slot_runner_repo: Path
) -> None:
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    gates = [tmp_path / f"gate-{i}" for i in range(4)]
    markers = [tmp_path / f"entered-{i}" for i in range(4)]
    for gate in gates:
        os.mkfifo(gate)

    base_env = _fake_venv(
        tmp_path,
        slot_runner_repo,
        'printf "%s\\n" "$$" > "$TEST_MARKER"\n'
        'printf "READY\\n"\n'
        'read -r _line < "$TEST_GATE"\n'
        'printf "1 passed\\n"\n',
    )
    base_env["ZETA_TEST_SLOT_DIR"] = str(slot_dir)
    base_env.pop("TEST_SLOTS", None)

    procs: list[subprocess.Popen[bytes]] = []
    gate_fds = [os.open(gate, os.O_RDWR) for gate in gates]
    try:
        for i in range(3):
            env = {**base_env, "TEST_GATE": str(gates[i]), "TEST_MARKER": str(markers[i])}
            proc = subprocess.Popen(
                [
                    "sh",
                    "scripts/test-pr.sh",
                    "--record",
                    str(tmp_path / f"rec-{i}.txt"),
                    "tests/test_inert.py",
                ],
                cwd=slot_runner_repo,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            procs.append(proc)

        for i in range(3):
            assert procs[i].stdout is not None
            _read_until(procs[i].stdout, b"READY\n")

        slot_pids = {
            int((slot_dir / f"slot.{n}" / "pid").read_text().strip()) for n in (1, 2, 3)
        }
        assert slot_pids == {procs[0].pid, procs[1].pid, procs[2].pid}
        for n in (1, 2, 3):
            assert "test-pr.sh" in (slot_dir / f"slot.{n}" / "cmd").read_text()

        env4 = {**base_env, "TEST_GATE": str(gates[3]), "TEST_MARKER": str(markers[3])}
        proc4 = subprocess.Popen(
            [
                "sh",
                "scripts/test-pr.sh",
                "--record",
                str(tmp_path / "rec-3.txt"),
                "tests/test_inert.py",
            ],
            cwd=slot_runner_repo,
            env=env4,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(proc4)
        assert proc4.stderr is not None
        assert proc4.stdout is not None
        _read_until(proc4.stderr, b"all 3 test slots busy, waiting")
        assert not markers[3].exists(), "4th runner must wait until a slot frees"

        os.write(gate_fds[0], b"go\n")
        assert procs[0].wait(timeout=hang_guard(15)) == 0

        _read_until(proc4.stdout, b"READY\n")
        assert markers[3].exists()
        slot_pids_after = {
            int((slot_dir / f"slot.{n}" / "pid").read_text().strip()) for n in (1, 2, 3)
        }
        assert slot_pids_after == {procs[1].pid, procs[2].pid, proc4.pid}

        for i in (1, 2, 3):
            os.write(gate_fds[i], b"go\n")
        for proc in procs[1:]:
            assert proc.wait(timeout=hang_guard(15)) == 0

        assert list(slot_dir.glob("slot.*")) == []
    finally:
        for fd in gate_fds:
            os.close(fd)
        _stop_procs(procs)


@pytest.mark.platform
def test_cancellation_releases_slot_and_interrupts_waiter_with_exact_signal(
    tmp_path: Path, slot_runner_repo: Path
) -> None:
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    holders = [_make_sibling_slot(slot_dir, 1), _make_sibling_slot(slot_dir, 2)]
    gate_a = tmp_path / "gate-a"
    gate_b = tmp_path / "gate-b"
    os.mkfifo(gate_a)
    os.mkfifo(gate_b)
    fd_a = os.open(gate_a, os.O_RDWR)
    fd_b = os.open(gate_b, os.O_RDWR)

    base_env = _fake_venv(
        tmp_path,
        slot_runner_repo,
        'printf "READY\\n"\n'
        'read -r _line < "$TEST_GATE"\n'
        'printf "1 passed\\n"\n',
    )
    base_env["ZETA_TEST_SLOT_DIR"] = str(slot_dir)
    base_env["TEST_SLOTS"] = "3"

    procs: list[subprocess.Popen[bytes]] = []
    try:
        proc_a = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "a.txt"), "tests/test_inert.py"],
            cwd=slot_runner_repo,
            env={**base_env, "TEST_GATE": str(gate_a)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(proc_a)
        assert proc_a.stdout is not None
        _read_until(proc_a.stdout, b"READY\n")
        assert int((slot_dir / "slot.3" / "pid").read_text().strip()) == proc_a.pid

        # Waiter interrupted while queued must die with exact signal and never start pytest.
        proc_c = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "c.txt"), "tests/test_inert.py"],
            cwd=slot_runner_repo,
            env={**base_env, "TEST_GATE": str(gate_b)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(proc_c)
        assert proc_c.stderr is not None
        _read_until(proc_c.stderr, b"all 3 test slots busy, waiting")
        proc_c.send_signal(signal.SIGINT)
        assert proc_c.wait(timeout=hang_guard(15)) == -signal.SIGINT
        assert not (tmp_path / "c.txt").exists()
        assert int((slot_dir / "slot.3" / "pid").read_text().strip()) == proc_a.pid

        # Waiter B blocks on slot.3, then canceling A frees slot.3 and admits B.
        proc_b = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "b.txt"), "tests/test_inert.py"],
            cwd=slot_runner_repo,
            env={**base_env, "TEST_GATE": str(gate_b)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(proc_b)
        assert proc_b.stderr is not None
        assert proc_b.stdout is not None
        _read_until(proc_b.stderr, b"all 3 test slots busy, waiting")

        proc_a.send_signal(signal.SIGTERM)
        assert proc_a.wait(timeout=hang_guard(15)) == -signal.SIGTERM

        _read_until(proc_b.stdout, b"READY\n")
        assert int((slot_dir / "slot.3" / "pid").read_text().strip()) == proc_b.pid

        os.write(fd_b, b"go\n")
        assert proc_b.wait(timeout=hang_guard(15)) == 0
        assert not (slot_dir / "slot.3").exists()
    finally:
        os.close(fd_a)
        os.close(fd_b)
        _stop_procs(procs)
        _stop_procs(holders)


@pytest.mark.platform
def test_reclaims_dead_pid_and_stale_empty_slots_but_respects_fresh_empty(
    tmp_path: Path, slot_runner_repo: Path
) -> None:
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()

    dead = subprocess.Popen([sys.executable, "-I", "-S", "-c", "pass"])
    dead_pid = dead.pid
    dead.wait(timeout=hang_guard(10))

    # slot.1: fresh empty slot (mtime = now) must NOT be reclaimed yet.
    fresh_empty = slot_dir / "slot.1"
    fresh_empty.mkdir()
    # slot.2: dead PID -> reclaimable immediately.
    dead_slot = slot_dir / "slot.2"
    dead_slot.mkdir()
    (dead_slot / "pid").write_text(f"{dead_pid}\n", encoding="utf-8")
    # slot.3: stale corrupt pid ("0") older than 5s -> reclaimable (must not treat kill(0,0) as live).
    stale_corrupt = slot_dir / "slot.3"
    stale_corrupt.mkdir()
    (stale_corrupt / "pid").write_text("0\n", encoding="utf-8")
    old_time = time.time() - 15
    os.utime(stale_corrupt, (old_time, old_time))

    env = _fake_venv(tmp_path, slot_runner_repo, "printf '1 passed\\n'\n")
    env["ZETA_TEST_SLOT_DIR"] = str(slot_dir)
    env["TEST_SLOTS"] = "3"

    res = subprocess.run(
        ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "r1.txt"), "tests/test_inert.py"],
        cwd=slot_runner_repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=hang_guard(15),
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert fresh_empty.is_dir(), "fresh empty slot within 5s grace period must be preserved"
    assert not dead_slot.exists(), "dead-PID slot should be reclaimed and released"

    # Now make slot.1 and slot.2 held by live siblings; runner must reclaim stale slot.3.
    holders = [_make_sibling_slot(slot_dir, 2)]
    try:
        os.utime(fresh_empty, (old_time, old_time))
        res2 = subprocess.run(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "r2.txt"), "tests/test_inert.py"],
            cwd=slot_runner_repo,
            env=env,
            text=True,
            capture_output=True,
            timeout=hang_guard(15),
            check=False,
        )
        assert res2.returncode == 0, res2.stderr
        assert not fresh_empty.exists(), "stale empty slot older than 5s should be reclaimed"
        assert (slot_dir / "slot.2").is_dir()
    finally:
        _stop_procs(holders)


@pytest.mark.platform
def test_interop_with_test_slot_wrapper_avoids_recursion_and_shares_pool(
    tmp_path: Path, slot_runner_repo: Path
) -> None:
    fake_home = tmp_path / "home"
    slot_dir = fake_home / ".zeta" / "scratch" / "neenmachine" / "local-ci" / "test-slots"
    slot_dir.mkdir(parents=True)

    # Use the real host test-slot.sh when available on macOS; otherwise use a protocol-equivalent stub.
    if HOST_TEST_SLOT_SH.is_file() and sys.platform == "darwin":
        wrapper = str(HOST_TEST_SLOT_SH)
    else:
        stub = tmp_path / "test-slot.sh"
        stub.write_text(
            "#!/bin/bash\n"
            "set -uo pipefail\n"
            'D="$HOME/.zeta/scratch/neenmachine/local-ci/test-slots"\n'
            'mkdir -p "$D"\n'
            "slots=${TEST_SLOTS:-3}\n"
            'held=""\n'
            'for i in $(seq 1 "$slots"); do\n'
            '  s="$D/slot.$i"\n'
            '  if mkdir "$s" 2>/dev/null; then echo $$ > "$s/pid"; echo "$PWD: $*" > "$s/cmd"; held="$s"; break; fi\n'
            "done\n"
            'trap \'rm -rf "$held"\' EXIT\n'
            '"$@"\n'
        )
        stub.chmod(0o755)
        wrapper = str(stub)

    env = _fake_venv(tmp_path, slot_runner_repo, "printf '1 passed\\n'\n")
    env["HOME"] = str(fake_home)
    env["ZETA_TEST_SLOT_DIR"] = str(slot_dir)
    env["TEST_SLOTS"] = "1"

    # 1) Wrapped invocation with TEST_SLOTS=1 must not deadlock on recursive acquisition.
    wrapped = subprocess.run(
        [
            "bash",
            wrapper,
            "sh",
            "scripts/test-pr.sh",
            "--record",
            str(tmp_path / "wrapped.txt"),
            "tests/test_inert.py",
        ],
        cwd=slot_runner_repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=hang_guard(15),
        check=False,
    )
    assert wrapped.returncode == 0, wrapped.stdout + wrapped.stderr
    assert "all 1 test slots busy" not in wrapped.stderr
    assert list(slot_dir.glob("slot.*")) == []

    # 2) Independent test-pr.sh waits while wrapper holds the only slot, then runs.
    gate = tmp_path / "wrap-gate"
    os.mkfifo(gate)
    gate_fd = os.open(gate, os.O_RDWR)
    procs: list[subprocess.Popen[bytes]] = []
    try:
        holder = subprocess.Popen(
            [
                "bash",
                wrapper,
                "sh",
                "-c",
                f"printf 'HELD\\n'; read -r _ < {shlex.quote(str(gate))}",
            ],
            cwd=slot_runner_repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(holder)
        assert holder.stdout is not None
        _read_until(holder.stdout, b"HELD\n")
        assert int((slot_dir / "slot.1" / "pid").read_text().strip()) == holder.pid

        waiter = subprocess.Popen(
            [
                "sh",
                "scripts/test-pr.sh",
                "--record",
                str(tmp_path / "waiter.txt"),
                "tests/test_inert.py",
            ],
            cwd=slot_runner_repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(waiter)
        assert waiter.stderr is not None
        _read_until(waiter.stderr, b"all 1 test slots busy, waiting")

        os.write(gate_fd, b"release\n")
        assert holder.wait(timeout=hang_guard(15)) == 0
        assert waiter.wait(timeout=hang_guard(15)) == 0
        assert list(slot_dir.glob("slot.*")) == []
    finally:
        os.close(gate_fd)
        _stop_procs(procs)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("-q -k test_foo", "-q -k test_foo"),
        ("-kn8 -m not_n10", "-kn8 -m not_n10"),
        ("-n 0", "-n 0"),
        ("-n 2", "-n 2"),
        ("-n 4", "-n 4"),
        ("-n 8", "-n 4"),
        ("-n8", "-n4"),
        ("-n=10", "-n=4"),
        ("-qn12", "-qn4"),
        ("--numprocesses 9", "--numprocesses 4"),
        ("--numprocesses=10", "--numprocesses=4"),
        ("-n auto", "-n auto --maxprocesses=4"),
        ("-n logical", "-n logical --maxprocesses=4"),
        ("--numprocesses=auto", "--numprocesses=auto --maxprocesses=4"),
        ("-qnauto", "-qnauto --maxprocesses=4"),
        ("-n auto --maxprocesses=2", "-n auto --maxprocesses=2"),
        ("-n auto --maxprocesses=8", "-n auto --maxprocesses=4"),
        ("-n auto --maxprocesses=0", "-n auto --maxprocesses=4"),
        ("-n auto -- tests/foo.py", "-n auto --maxprocesses=4 -- tests/foo.py"),
        ("--tx 8*popen", "--tx 4*popen"),
        ("--tx=3*popen --tx=3*popen", "--tx=3*popen --tx=1*popen"),
        ("-n 8 -- -n 10", "-n 4 -- -n 10"),
    ],
)
def test_cap_pytest_addopts(raw: str, expected: str) -> None:
    slots = _import_slots_module()
    result = slots.cap_pytest_addopts(raw, max_workers=4)
    if raw == expected:
        assert result == expected
    else:
        assert shlex.split(result) == shlex.split(expected)


def test_cap_xdist_env_does_not_introduce_xdist_and_caps_auto() -> None:
    slots = _import_slots_module()

    plain = slots.cap_xdist_env({"PATH": "/usr/bin"})
    assert "PYTEST_ADDOPTS" not in plain
    assert int(plain["PYTEST_XDIST_AUTO_NUM_WORKERS"]) <= 4
    assert int(plain["PYTEST_XDIST_AUTO_NUM_WORKERS"]) >= 1

    smaller = slots.cap_xdist_env({"PYTEST_XDIST_AUTO_NUM_WORKERS": "2"})
    assert smaller["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "2"

    larger = slots.cap_xdist_env({"PYTEST_XDIST_AUTO_NUM_WORKERS": "12"})
    assert larger["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "4"

    auto_opts = slots.cap_xdist_env({"PYTEST_ADDOPTS": "-n auto"})
    assert auto_opts["PYTEST_ADDOPTS"] == "-n auto --maxprocesses=4"
    assert int(auto_opts["PYTEST_XDIST_AUTO_NUM_WORKERS"]) <= 4


def test_runner_caps_xdist_env_without_introducing_xdist(
    tmp_path: Path, slot_runner_repo: Path
) -> None:
    log = tmp_path / "env.log"
    base_env = _fake_venv(
        tmp_path,
        slot_runner_repo,
        f'printf "ARGS=%s|ADDOPTS=%s|AUTO=%s\\n" "$*" "${{PYTEST_ADDOPTS-<UNSET>}}" "${{PYTEST_XDIST_AUTO_NUM_WORKERS-<UNSET>}}" >> {shlex.quote(str(log))}\n'
        "printf '1 passed\\n'\n",
    )
    base_env["ZETA_TEST_SLOT_DIR"] = str(tmp_path / "slots")
    base_env.pop("PYTEST_ADDOPTS", None)
    base_env.pop("PYTEST_XDIST_AUTO_NUM_WORKERS", None)

    for idx, addopts in enumerate((None, "-n auto", "-n 8", "-n 2")):
        env = dict(base_env)
        if addopts is not None:
            env["PYTEST_ADDOPTS"] = addopts
        res = subprocess.run(
            [
                "sh",
                "scripts/test-pr.sh",
                "--record",
                str(tmp_path / f"rec-{idx}.txt"),
                "tests/test_inert.py",
            ],
            cwd=slot_runner_repo,
            env=env,
            text=True,
            capture_output=True,
            timeout=hang_guard(15),
            check=False,
        )
        assert res.returncode == 0, res.stderr

    lines = log.read_text().splitlines()
    assert len(lines) == 4
    assert "ARGS=-m pytest -q tests/test_inert.py|ADDOPTS=<UNSET>|AUTO=" in lines[0]
    assert "ADDOPTS=-n auto --maxprocesses=4|" in lines[1]
    assert "ADDOPTS=-n 4|" in lines[2]
    assert "ADDOPTS=-n 2|" in lines[3]
    for line in lines:
        auto_val = int(line.rsplit("AUTO=", 1)[1])
        assert 1 <= auto_val <= 4
