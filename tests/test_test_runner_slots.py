from __future__ import annotations

import importlib.util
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
from types import SimpleNamespace

import pytest

from tests.support.owned import hang_guard

ROOT = Path(__file__).parents[1]
HOST_TEST_SLOT_SH = (
    Path(pwd.getpwuid(os.getuid()).pw_dir)
    / ".zeta/scratch/neenmachine/local-ci/test-slots"
).with_name("test-slot.sh")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def slot_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "main"
    (repo / "scripts").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "zeta").mkdir(parents=True)
    for name in ("test-pr.sh", "test_pr.py", "test_pr_owner.py"):
        shutil.copy2(ROOT / "scripts" / name, repo / "scripts" / name)
    (repo / "src" / "zeta" / "__init__.py").touch()
    (repo / "tests" / "test_inert.py").write_text("def test_ok():\n    assert True\n")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=repo, check=True)
    wt = tmp_path / "repo"
    subprocess.run(["git", "worktree", "add", "-q", str(wt)], cwd=repo, check=True)
    return wt


def _fake_venv(tmp_path: Path, repo: Path, pytest_body: str) -> dict[str, str]:
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    py = repo / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = -c ]; then printf \'%s\\n\' "$PWD/src/zeta/__init__.py"; exit 0; fi\n'
        + pytest_body
    )
    py.chmod(0o755)
    return {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}


def _read_until(stream, needle: bytes) -> bytes:
    deadline = time.monotonic() + hang_guard(15)
    buf = b""
    while needle not in buf:
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"timed out waiting for {needle!r}; saw {buf!r}"
        ready, _, _ = select([stream], [], [], remaining)
        assert ready, f"idle waiting for {needle!r}; saw {buf!r}"
        chunk = os.read(stream.fileno(), 4096)
        assert chunk, f"EOF waiting for {needle!r}; saw {buf!r}"
        buf += chunk
    return buf


def _sibling_slot(slot_dir: Path, idx: int) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", "import signal; signal.pause()"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    slot = slot_dir / f"slot.{idx}"
    slot.mkdir(parents=True)
    (slot / "pid").write_text(f"{proc.pid}\n", encoding="utf-8")
    return proc


def _stop(procs: list[subprocess.Popen[bytes]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=hang_guard(10))


def test_slot_dir_ignores_isolated_home_and_refuses_bad_count(
    tmp_path: Path, slot_repo: Path
) -> None:
    owner = _load_module("test_pr_owner_probe", ROOT / "scripts" / "test_pr_owner.py")
    isolated = tmp_path / "isolated-home"
    isolated.mkdir()
    login_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    assert owner.slot_dir({"HOME": str(isolated)}) == (
        login_home / ".zeta/scratch/neenmachine/local-ci/test-slots"
    )
    env = _fake_venv(tmp_path, slot_repo, "exit 1\n")
    env.update(ZETA_TEST_SLOT_DIR=str(tmp_path / "slots"), TEST_SLOTS="0")
    res = subprocess.run(
        ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "r.txt"), "tests/test_inert.py"],
        cwd=slot_repo, env=env, text=True, capture_output=True, timeout=hang_guard(15), check=False,
    )
    assert res.returncode == 2 and "refusing:" in res.stderr


@pytest.mark.platform
def test_three_slots_cap_4th_admission_and_plan_bypass(tmp_path: Path, slot_repo: Path) -> None:
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    gates = [tmp_path / f"g{i}" for i in range(4)]
    markers = [tmp_path / f"m{i}" for i in range(4)]
    for g in gates:
        os.mkfifo(g)
    fds = [os.open(g, os.O_RDWR) for g in gates]
    base_env = _fake_venv(
        tmp_path, slot_repo,
        'printf "%s\\n" "$$" > "$M"; printf "READY\\n"; read -r _ < "$G"; printf "1 passed\\n"\n',
    )
    base_env["ZETA_TEST_SLOT_DIR"] = str(slot_dir)
    base_env.pop("TEST_SLOTS", None)
    procs: list[subprocess.Popen[bytes]] = []
    try:
        for i in range(3):
            p = subprocess.Popen(
                ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / f"r{i}.txt"), "tests/test_inert.py"],
                cwd=slot_repo, env={**base_env, "G": str(gates[i]), "M": str(markers[i])},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            procs.append(p)
        for p in procs:
            assert p.stdout is not None
            _read_until(p.stdout, b"READY\n")
        assert {int((slot_dir / f"slot.{n}/pid").read_text()) for n in (1, 2, 3)} == {p.pid for p in procs}

        # --plan must not block when all 3 slots are busy.
        plan = subprocess.run(
            ["sh", "scripts/test-pr.sh", "--plan", "--record", str(tmp_path / "plan.txt")],
            cwd=slot_repo, env=base_env, text=True, capture_output=True, timeout=hang_guard(15), check=False,
        )
        assert plan.returncode == 0 and "all 3 test slots busy" not in plan.stderr

        p4 = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "r3.txt"), "tests/test_inert.py"],
            cwd=slot_repo, env={**base_env, "G": str(gates[3]), "M": str(markers[3])},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(p4)
        assert p4.stderr is not None and p4.stdout is not None
        _read_until(p4.stderr, b"all 3 test slots busy, waiting")
        assert not markers[3].exists()

        os.write(fds[0], b"go\n")
        assert procs[0].wait(timeout=hang_guard(15)) == 0
        _read_until(p4.stdout, b"READY\n")
        assert {int((slot_dir / f"slot.{n}/pid").read_text()) for n in (1, 2, 3)} == {
            procs[1].pid, procs[2].pid, p4.pid,
        }
        for i in (1, 2, 3):
            os.write(fds[i], b"go\n")
        for p in procs[1:]:
            assert p.wait(timeout=hang_guard(15)) == 0
        assert list(slot_dir.glob("slot.*")) == []
    finally:
        for fd in fds:
            os.close(fd)
        _stop(procs)


@pytest.mark.platform
def test_cancellation_and_stale_reclaim(tmp_path: Path, slot_repo: Path) -> None:
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    holders = [_sibling_slot(slot_dir, 1), _sibling_slot(slot_dir, 2)]
    gate = tmp_path / "gate"
    os.mkfifo(gate)
    fd = os.open(gate, os.O_RDWR)
    env = _fake_venv(
        tmp_path, slot_repo,
        f'printf "READY\\n"; read -r _ < {shlex.quote(str(gate))}; printf "1 passed\\n"\n',
    )
    env.update(ZETA_TEST_SLOT_DIR=str(slot_dir), TEST_SLOTS="3")
    procs: list[subprocess.Popen[bytes]] = []
    try:
        # Active holder cancelled via SIGTERM -> exact -SIGTERM and slot freed for waiter.
        pa = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "a.txt"), "tests/test_inert.py"],
            cwd=slot_repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(pa)
        assert pa.stdout is not None
        _read_until(pa.stdout, b"READY\n")
        assert int((slot_dir / "slot.3/pid").read_text()) == pa.pid

        # Queued waiter cancelled via SIGINT -> exact -SIGINT without launching pytest.
        pc = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "c.txt"), "tests/test_inert.py"],
            cwd=slot_repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(pc)
        assert pc.stderr is not None
        _read_until(pc.stderr, b"all 3 test slots busy, waiting")
        pc.send_signal(signal.SIGINT)
        assert pc.wait(timeout=hang_guard(15)) == -signal.SIGINT
        assert not (tmp_path / "c.txt").exists()

        pb = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "b.txt"), "tests/test_inert.py"],
            cwd=slot_repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(pb)
        assert pb.stderr is not None and pb.stdout is not None
        _read_until(pb.stderr, b"all 3 test slots busy, waiting")
        pa.send_signal(signal.SIGTERM)
        assert pa.wait(timeout=hang_guard(15)) == -signal.SIGTERM
        _read_until(pb.stdout, b"READY\n")
        assert int((slot_dir / "slot.3/pid").read_text()) == pb.pid
        os.write(fd, b"go\n")
        assert pb.wait(timeout=hang_guard(15)) == 0
        assert not (slot_dir / "slot.3").exists()

        # Dead PID and >5s empty/corrupt slots reclaimed; fresh empty slot preserved.
        dead = subprocess.Popen([sys.executable, "-I", "-S", "-c", "pass"])
        dead.wait(timeout=hang_guard(10))
        _stop(holders)
        holders.clear()
        shutil.rmtree(slot_dir / "slot.1")
        shutil.rmtree(slot_dir / "slot.2")
        (slot_dir / "slot.1").mkdir()  # fresh empty (<5s): must stay
        (slot_dir / "slot.2").mkdir()
        (slot_dir / "slot.2/pid").write_text(f"{dead.pid}\n")
        (slot_dir / "slot.3").mkdir()
        (slot_dir / "slot.3/pid").write_text("0\n")
        old = time.time() - 15
        os.utime(slot_dir / "slot.3", (old, old))
        fast_env = _fake_venv(tmp_path, slot_repo, "printf '1 passed\\n'\n")
        fast_env.update(ZETA_TEST_SLOT_DIR=str(slot_dir), TEST_SLOTS="3")
        r1 = subprocess.run(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "r1.txt"), "tests/test_inert.py"],
            cwd=slot_repo, env=fast_env, text=True, capture_output=True, timeout=hang_guard(15), check=False,
        )
        assert r1.returncode == 0 and (slot_dir / "slot.1").is_dir() and not (slot_dir / "slot.2").exists()
        os.utime(slot_dir / "slot.1", (old, old))
        r2 = subprocess.run(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "r2.txt"), "tests/test_inert.py"],
            cwd=slot_repo, env=fast_env, text=True, capture_output=True, timeout=hang_guard(15), check=False,
        )
        assert r2.returncode == 0 and not (slot_dir / "slot.1").exists()
    finally:
        os.close(fd)
        _stop(procs)
        _stop(holders)


@pytest.mark.platform
def test_test_slot_wrapper_coexistence(tmp_path: Path, slot_repo: Path) -> None:
    fake_home = tmp_path / "home"
    slot_dir = fake_home / ".zeta/scratch/neenmachine/local-ci/test-slots"
    slot_dir.mkdir(parents=True)
    if HOST_TEST_SLOT_SH.is_file() and sys.platform == "darwin":
        wrapper = str(HOST_TEST_SLOT_SH)
    else:
        stub = tmp_path / "test-slot.sh"
        stub.write_text(
            "#!/bin/bash\nset -uo pipefail\n"
            'D="$HOME/.zeta/scratch/neenmachine/local-ci/test-slots"; mkdir -p "$D"\n'
            'mkdir "$D/slot.1" && echo $$ > "$D/slot.1/pid"\n'
            'trap \'rm -rf "$D/slot.1"\' EXIT\n"$@"\n'
        )
        stub.chmod(0o755)
        wrapper = str(stub)
    env = _fake_venv(tmp_path, slot_repo, "printf '1 passed\\n'\n")
    env.update(HOME=str(fake_home), ZETA_TEST_SLOT_DIR=str(slot_dir), TEST_SLOTS="1")

    wrapped = subprocess.run(
        ["bash", wrapper, "sh", "scripts/test-pr.sh", "--record", str(tmp_path / "w.txt"), "tests/test_inert.py"],
        cwd=slot_repo, env=env, text=True, capture_output=True, timeout=hang_guard(15), check=False,
    )
    assert wrapped.returncode == 0, wrapped.stdout + wrapped.stderr
    assert "all 1 test slots busy" not in wrapped.stderr
    assert list(slot_dir.glob("slot.*")) == []

    gate = tmp_path / "wg"
    os.mkfifo(gate)
    gfd = os.open(gate, os.O_RDWR)
    procs: list[subprocess.Popen[bytes]] = []
    try:
        holder = subprocess.Popen(
            ["bash", wrapper, "sh", "-c", f"printf 'HELD\\n'; read -r _ < {shlex.quote(str(gate))}"],
            cwd=slot_repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(holder)
        assert holder.stdout is not None
        _read_until(holder.stdout, b"HELD\n")
        waiter = subprocess.Popen(
            ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "wt.txt"), "tests/test_inert.py"],
            cwd=slot_repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        procs.append(waiter)
        assert waiter.stderr is not None
        _read_until(waiter.stderr, b"all 1 test slots busy, waiting")
        os.write(gfd, b"go\n")
        assert holder.wait(timeout=hang_guard(15)) == 0
        assert waiter.wait(timeout=hang_guard(15)) == 0
        assert list(slot_dir.glob("slot.*")) == []
    finally:
        os.close(gfd)
        _stop(procs)


def test_xdist_cap_at_conftest_and_runner_seam(
    tmp_path: Path, slot_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_conftest = _load_module("root_conftest_probe", ROOT / "conftest.py")

    def run_hook(tx, num, cap_env):
        if cap_env is None:
            monkeypatch.delenv("_ZETA_TEST_PR_MAX_XDIST_WORKERS", raising=False)
        else:
            monkeypatch.setenv("_ZETA_TEST_PR_MAX_XDIST_WORKERS", cap_env)
        cfg = SimpleNamespace(option=SimpleNamespace(tx=list(tx), numprocesses=num))
        root_conftest.pytest_configure(cfg)
        return cfg.option.tx, cfg.option.numprocesses

    # Unset (GitHub CI / direct pytest): uncapped.
    assert run_hook(["popen"] * 8, 8, None) == (["popen"] * 8, 8)
    # No xdist requested: never introduces xdist.
    assert run_hook([], None, "4") == ([], None)
    # -n 8 and --tx 8*popen capped at 4; -n 2 preserved.
    assert run_hook(["popen"] * 8, 8, "4") == (["popen"] * 4, 4)
    assert run_hook(["8*popen"], None, "4") == (["popen"] * 4, None)
    assert run_hook(["popen"] * 2, 2, "4") == (["popen"] * 2, 2)

    # Runner dispatch sets cap env vars without injecting PYTEST_ADDOPTS.
    log = tmp_path / "env.log"
    env = _fake_venv(
        tmp_path, slot_repo,
        f'printf "%s|%s|%s\\n" "${{PYTEST_ADDOPTS-<UNSET>}}" "${{_ZETA_TEST_PR_MAX_XDIST_WORKERS-<UNSET>}}" "${{PYTEST_XDIST_AUTO_NUM_WORKERS-<UNSET>}}" > {shlex.quote(str(log))}\n'
        "printf '1 passed\\n'\n",
    )
    env["ZETA_TEST_SLOT_DIR"] = str(tmp_path / "slots")
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_XDIST_AUTO_NUM_WORKERS", None)
    res = subprocess.run(
        ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "x.txt"), "tests/test_inert.py"],
        cwd=slot_repo, env=env, text=True, capture_output=True, timeout=hang_guard(15), check=False,
    )
    assert res.returncode == 0, res.stderr
    addopts, max_w, auto_w = log.read_text().strip().split("|")
    assert addopts == "<UNSET>" and max_w == "4" and 1 <= int(auto_w) <= 4
