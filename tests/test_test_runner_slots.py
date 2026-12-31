from __future__ import annotations

import ctypes
import importlib.util
import os
import pwd
import shlex
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from select import select

import pytest

from tests import test_test_runner as runner_tests
from tests.support.owned import hang_guard
from tests.test_test_runner import fake_venv

ROOT = Path(__file__).parents[1]
LEGACY_SH = ROOT / "tests/fixtures/test-slot/legacy.sh"
runner_repo = runner_tests.runner_repo


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def slot_repo(runner_repo, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return runner_repo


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


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=hang_guard(10))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=hang_guard(10))


def test_slot_dir_ignores_isolated_home_and_refuses_bad_count(
    tmp_path: Path, slot_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = _load_module("test_slot_probe", ROOT / "scripts" / "test_slot.py")
    monkeypatch.delenv("ZETA_TEST_SLOT_DIR", raising=False)
    isolated = tmp_path / "isolated-home"
    isolated.mkdir()
    login_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    monkeypatch.setenv("HOME", str(isolated))
    assert pool.slot_dir() == (
        login_home / ".zeta/scratch/neenmachine/local-ci/test-slots"
    )
    env = fake_venv(tmp_path, slot_repo, "exit 1\n")
    env.update(ZETA_TEST_SLOT_DIR=str(tmp_path / "slots"), TEST_SLOTS="0")
    res = subprocess.run(
        ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / "r.txt"), "tests/test_deleted.py"],
        cwd=slot_repo, env=env, text=True, capture_output=True, timeout=hang_guard(15), check=False,
    )
    assert res.returncode == 2 and "refusing:" in res.stderr


@pytest.mark.parametrize(
    ("opts", "hosted", "root_loaded", "workers"),
    [
        pytest.param("-n 8 --noconftest --maxprocesses=9", False, False, 4, id="noconftest"),
        pytest.param("-n8 --confcutdir tests", False, False, 4, id="confcutdir"),
        pytest.param("-n auto", False, True, 4, id="auto"),
        pytest.param("-n 2", False, True, 2, id="small"),
        pytest.param("-n 8 --maxprocesses=2", False, True, 2, id="smaller-max"),
        pytest.param("--dist=load --tx 8*popen", False, True, 4, id="tx"),
        pytest.param("", False, True, 0, id="serial"),
        pytest.param("-n 5 --noconftest", True, False, 5, id="hosted"),
    ],
)
def test_local_pytest_worker_limit(tmp_path, slot_repo, opts, hosted, root_loaded, workers):
    (slot_repo / "conftest.py").write_text(
        "from pathlib import Path\nPath('root-loaded').touch()\n"
    )
    (slot_repo / "tests/test_deleted.py").write_text("def test_probe():\n    assert True\n")
    (slot_repo / "tests/worker_probe.py").write_text(
        "from pathlib import Path\n"
        "def pytest_testnodeready(node):\n"
        "    with Path('workers').open('a') as log:\n"
        "        print(node.gateway.id, file=log)\n"
    )
    env = fake_venv(tmp_path, slot_repo, "")
    python = slot_repo / ".venv/bin/python"
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    env.update(
        PYTHONPATH=str(slot_repo / "src"), PYTEST_ADDOPTS=f"-p worker_probe {opts}",
        PYTEST_XDIST_AUTO_NUM_WORKERS="8", TEST_SLOTS="0" if hosted else "1",
        GITHUB_ACTIONS="true" if hosted else "false",
    )
    res = subprocess.run(
        runner(tmp_path, "xdist"), cwd=slot_repo, env=env, text=True,
        capture_output=True, timeout=hang_guard(30), check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert (slot_repo / "root-loaded").exists() == root_loaded
    log = slot_repo / "workers"
    actual = log.read_text().splitlines() if log.exists() else []
    assert sorted(actual) == [f"gw{i}" for i in range(workers)], f"workers actually ready: {actual}"
    if hosted:
        assert not (tmp_path / "slots").exists()


def runner(tmp_path, label):
    return ["sh", "scripts/test-pr.sh", "--record", str(tmp_path / f"{label}.txt"), "tests/test_deleted.py"]


@pytest.fixture
def shim(tmp_path, slot_repo):
    wrapper = tmp_path / "test-slot.sh"
    entry = shlex.quote(str(slot_repo / "scripts/test_slot.py"))
    wrapper.write_text(f'#!/bin/sh\nexec python3 -E -S {entry} "$@"\n')
    return ["sh", str(wrapper)]


def start(stack, repo, env, cmd):
    proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stack.callback(_stop, proc)
    stack.callback(proc.stderr.close)
    stack.callback(proc.stdout.close)
    return proc


def fifo(stack, tmp_path, name):
    gate = tmp_path / name
    os.mkfifo(gate)
    fd = os.open(gate, os.O_RDWR)
    stack.callback(os.close, fd)
    return gate, fd


@pytest.mark.platform
def test_legacy_and_repo_share_three_live_slots(tmp_path, slot_repo, shim):
    home = tmp_path / "home"
    root = home / ".zeta/scratch/neenmachine/local-ci/test-slots"
    env = fake_venv(tmp_path, slot_repo, 'echo READY; read -r _ < "$G"; echo "1 passed"\n')
    env.update(HOME=str(home), ZETA_TEST_SLOT_DIR=str(root))
    env.pop("TEST_SLOTS", None)
    with ExitStack() as stack:
        gates = [fifo(stack, tmp_path, f"gate{i}") for i in range(4)]
        starts = [{**env, "G": str(gate)} for gate, _ in gates]
        legacy = ["bash", str(LEGACY_SH), "sh", "-c", 'echo READY; read -r _ < "$G"']
        old1 = start(stack, slot_repo, starts[0], legacy)
        _read_until(old1.stdout, b"READY\n")
        new = start(stack, slot_repo, starts[1], runner(tmp_path, "mixed"))
        _read_until(new.stdout, b"READY\n")
        old2 = start(stack, slot_repo, starts[2], legacy)
        _read_until(old2.stdout, b"READY\n")
        pgid = int((root / "slot.2/pgid").read_text())
        assert [int((root / f"slot.{i}/pid").read_text()) for i in (1, 2, 3)] == [old1.pid, pgid, old2.pid]
        assert pgid != new.pid
        plan = subprocess.run(
            ["sh", "scripts/test-pr.sh", "--plan", "--record", str(tmp_path / "plan.txt")],
            cwd=slot_repo, env=env, capture_output=True, check=False, timeout=hang_guard(10),
        )
        assert plan.returncode == 0, plan.stderr
        # New shim + test-pr holds one lease, not two, when a legacy holder exits.
        cancel = start(stack, slot_repo, starts[3], runner(tmp_path, "cancel"))
        _read_until(cancel.stderr, b"all 3 test slots busy")
        cancel.send_signal(signal.SIGINT)
        assert cancel.wait(timeout=hang_guard(10)) == -signal.SIGINT, cancel.stderr.read()
        assert not (tmp_path / "cancel.txt").exists()
        queued = start(stack, slot_repo, starts[3], [*shim, *runner(tmp_path, "nested")])
        _read_until(queued.stderr, b"all 3 test slots busy")
        assert not (tmp_path / "nested.txt").exists()
        os.write(gates[0][1], b"go\n")
        assert old1.wait(timeout=hang_guard(10)) == 0
        _read_until(queued.stdout, b"READY\n")
        assert len(list(root.glob("slot.*"))) == 3
        for _, fd in gates[1:]:
            os.write(fd, b"go\n")
        assert [p.wait(timeout=hang_guard(10)) for p in (new, old2, queued)] == [0, 0, 0]
        assert not list(root.glob("slot.*"))


@pytest.mark.platform
def test_group_keeps_lease_after_leader_dies(tmp_path, slot_repo):
    root = tmp_path / "slots"
    marker = tmp_path / "worker"
    env = fake_venv(tmp_path, slot_repo, (
        'if [ -n "${G:-}" ]; then echo "$$ $PPID" > "$M"; echo HOLDING; read -r _ < "$G"; fi\n'
        'echo ADMITTED; echo "1 passed"\n'
    ))
    env.update(ZETA_TEST_SLOT_DIR=str(root), TEST_SLOTS="1", M=str(marker))
    with ExitStack() as stack:
        if sys.platform == "linux":
            # Adopt the deliberately orphaned worker, even when container init doesn't reap.
            lib = ctypes.CDLL(None, use_errno=True)
            old = ctypes.c_int()
            assert lib.prctl(37, ctypes.byref(old), 0, 0, 0) == 0
            assert lib.prctl(36, 1, 0, 0, 0) == 0
            stack.callback(lib.prctl, 36, old.value, 0, 0, 0)
        gate, fd = fifo(stack, tmp_path, "gate")
        holder = start(stack, slot_repo, {**env, "G": str(gate)}, runner(tmp_path, "holder"))
        _read_until(holder.stdout, b"HOLDING\n")
        worker, leader = map(int, marker.read_text().split())
        pidfd = None
        if sys.platform == "linux":
            pidfd = os.pidfd_open(worker)
            stack.callback(os.close, pidfd)
        try:
            os.kill(leader, signal.SIGKILL)
            holder.wait(timeout=hang_guard(10))
            os.kill(worker, 0)
            queued = start(stack, slot_repo, env, runner(tmp_path, "queued"))
            _assert_queued(queued, "a surviving worker still owns the slot")
            assert holder.returncode == -signal.SIGKILL, holder.stderr.read()
            assert int((root / "slot.1/pgid").read_text()) == os.getpgid(worker) == leader
        finally:
            os.write(fd, b"go\n")
            if pidfd is not None:
                ready, _, _ = select([pidfd], [], [], hang_guard(10))
                assert ready, "orphan did not exit after opening the gate"
                assert os.waitpid(worker, os.WNOHANG)[0] == worker
        _read_until(queued.stdout, b"ADMITTED\n")
        assert queued.wait(timeout=hang_guard(10)) == 0
        assert not (root / "slot.1").exists()


@pytest.mark.platform
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["int", "term"])
def test_shim_signals_descendants_and_cleans_stubborn_group(tmp_path, slot_repo, shim, sig):
    root = tmp_path / "slots"
    worker = tmp_path / "worker.py"
    worker.write_text('''
import os, signal, sys

def received(sig, _frame):
    # Not print(): CPython runs handlers inside stdout's flush after each
    # write, with its buffer lock held, so a signal right after READY made a
    # handler print raise "reentrant call" and kill the worker.
    os.write(1, f"WORKER SIGNAL {sig}\\n".encode())

signal.signal(signal.SIGINT, received)
signal.signal(signal.SIGTERM, received)
with open(sys.argv[1]) as gate:
    print(f"READY {os.getpid()}", flush=True)
    gate.readline()
'''.lstrip())
    env = {**os.environ, "ZETA_TEST_SLOT_DIR": str(root), "TEST_SLOTS": "1"}
    with ExitStack() as stack:
        gate, release = fifo(stack, tmp_path, "worker-gate")
        proc = start(stack, slot_repo, env, [
            *shim, "sh", "-c", 'trap "" INT TERM; "$@" & wait', "shim-command",
            sys.executable, str(worker), str(gate),
        ])
        # On red, let the worker and then its shell exit normally. Do not leave
        # an orphan behind merely because the shim didn't forward the signal.
        stack.callback(os.write, release, b"go\n")
        ready = _read_until(proc.stdout, b"\n")
        assert ready.startswith(b"READY "), ready
        worker_pid = int(ready.split()[1])
        assert os.getpgid(worker_pid) == int((root / "slot.1/pgid").read_text())
        proc.send_signal(sig)
        try:
            _read_until(proc.stdout, f"WORKER SIGNAL {sig.value}\n".encode())
        except AssertionError as exc:
            raise AssertionError(f"shim did not relay {sig.name} to the shell's worker") from exc
        assert proc.wait(timeout=hang_guard(10)) == -sig
        with pytest.raises(ProcessLookupError):
            os.kill(worker_pid, 0)
        assert not list(root.glob("slot.*"))


@pytest.mark.platform
@pytest.mark.parametrize(
    ("script", "status"),
    [("exit 23", 23), ("exit 143", 143), ("kill -TERM $$", -signal.SIGTERM), ("kill -KILL $$", -signal.SIGKILL)],
)
def test_shim_preserves_command_exit_status(tmp_path, slot_repo, shim, script, status):
    root = tmp_path / "slots"
    result = subprocess.run(
        [*shim, "sh", "-c", script], cwd=slot_repo,
        env={**os.environ, "ZETA_TEST_SLOT_DIR": str(root), "TEST_SLOTS": "1"},
        capture_output=True, check=False, timeout=hang_guard(10),
    )
    assert result.returncode == status, result.stderr
    assert not list(root.glob("slot.*"))


def _assert_queued(proc, why):
    try:
        _read_until(proc.stderr, b"all 1 test slots busy")
    except AssertionError as exc:
        raise AssertionError(why) from exc


@pytest.mark.platform
def test_stale_deletion_serializes_reopening(tmp_path, slot_repo):
    root = tmp_path / "slots"
    env = fake_venv(tmp_path, slot_repo, 'echo "$LABEL"; if [ -n "${G:-}" ]; then read -r _ < "$G"; fi\n')
    env.update(ZETA_TEST_SLOT_DIR=str(root), TEST_SLOTS="1")
    # Pause the first claimant after unlink, before deletion returns. A second
    # caller must not enter even though slot.1 is absent.
    hook = tmp_path / "pause_delete.py"
    hook.write_text('''
import os, runpy, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'scripts'))
remove = shutil.rmtree
def paused(path, *args, **kwargs):
    remove(path, *args, **kwargs)
    if not Path(os.environ['DELETED']).exists():
        Path(os.environ['DELETED']).touch()
        print('DELETING', flush=True)
        with open(os.environ['DELETE_GATE']) as gate:
            gate.readline()
shutil.rmtree = paused
sys.argv = ['scripts/test_pr_owner.py', *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name='__main__')
'''.lstrip())
    with ExitStack() as stack:
        with subprocess.Popen(["/bin/sh", "-c", "exit 0"], start_new_session=True) as stale:
            assert stale.wait(timeout=hang_guard(10)) == 0
        (root / "slot.1").mkdir(parents=True)
        for key in ("pgid", "pid"):
            (root / "slot.1" / key).write_text(str(stale.pid))
        delete_gate, release_delete = fifo(stack, tmp_path, "delete")
        hold_gate, release_hold = fifo(stack, tmp_path, "hold")
        first = start(stack, slot_repo, {
            **env, "DELETED": str(tmp_path / "deleted"), "DELETE_GATE": str(delete_gate), "G": str(hold_gate),
            "LABEL": "FIRST",
        }, [sys.executable, "-E", "-S", str(hook), *runner(tmp_path, "first")[2:]])
        # An assertion failure must still release the first claimant's gates.
        stack.callback(os.write, release_hold, b"go\n")
        stack.callback(os.write, release_delete, b"go\n")
        _read_until(first.stdout, b"DELETING\n")
        assert not (root / "slot.1").exists()
        second = start(stack, slot_repo, {**env, "LABEL": "SECOND"}, runner(tmp_path, "second"))
        _assert_queued(second, "admission reopened before the stale deletion finished")
        assert not (root / "slot.1").exists()
        os.write(release_delete, b"go\n")
        _read_until(first.stdout, b"FIRST\n")
        assert second.poll() is None, second.stderr.read()
        assert (root / "slot.1/pgid").is_file()
        os.write(release_hold, b"go\n")
        _read_until(second.stdout, b"SECOND\n")
        assert [p.wait(timeout=hang_guard(10)) for p in (first, second)] == [0, 0]
        assert not (root / "slot.1").exists()
