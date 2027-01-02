"""Disposable local homes and Git fixtures; no host drain, writes, or exec in production."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from tests.support.processes import wait_for_path_command
from zeta.upgrade import lifecycle as life

pytestmark = pytest.mark.platform


class Fixture:
    def __init__(self, home, monkeypatch, surface):
        self.home = home
        self.monkeypatch = monkeypatch
        self.root = life.Root("lead", "1" * 32)
        self.second = life.Root("other", "2" * 32)
        for root in (self.root, self.second):
            session = home / "sessions" / root.session_id
            session.mkdir(parents=True, mode=0o700)
            state_file(session / ".session-incarnation", root.incarnation + "\n")
        self.epoch(26)
        self.process = life.process_identity()
        self.handoff = life.Handoff("a" * 32, surface, *self.process, "c" * 32)
        self.old = life.Build("1" * 40, "/old/src/zeta/__init__.py", "/old/bin/python")
        self.target = life.Build("2" * 40, "/target/src/zeta/__init__.py", "/target/bin/python")
        self.attempt = life.Attempt(self.handoff.attempt_id, life.identify_home(home), self.old, self.target, 26, 27)
        # test-contract: seam reset process-local activation ledger for each fake launch.
        monkeypatch.setattr(life, "_activated", set())
        self.launch(self.old, None)

    def launch(self, build, handoff):
        # test-contract: seam inject pinned evidence; real provenance has a subprocess test.
        self.monkeypatch.setattr(life, "_launch", life._Launch(build, self.process))
        # test-contract: seam simulate trusted waiter inheritance without host exec.
        self.monkeypatch.setattr(life, "_handoff", handoff)

    def epoch(self, value):
        state_file(self.home / "storage-format.json", json.dumps({"writer_epoch": value}))

    def resolve(self, root=None, *, surface=None):
        return life.resolve_resume(home=self.home, root_session_id=(root or self.root).session_id,
                                   surface=surface or self.handoff.surface)

    def pending(self):
        return life.pending_reopens(home=self.home, surface=self.handoff.surface)

    def activate(self, claim):
        return life.record_activation(home=self.home, claim=claim)

    @property
    def terminal(self):
        return self.home / "run" / "upgrade" / f"{self.attempt.attempt_id}.json"

    async def prove(self, *roots, recoverable=None, seconds=5):
        return await life.prove_finish(home=self.home, attempt=self.attempt, handoff=self.handoff,
                                       roots=roots, deadline=time.monotonic() + seconds, recoverable=recoverable)

    def park(self, *, clean=True, released=True):
        return life.publish_parked(home=self.home, attempt=self.attempt, handoff=self.handoff,
                                   clean_teardown=clean, writers_released=released)

    def publish(self, outcome):
        life.publish_outcome(home=self.home, attempt=self.attempt, outcome=outcome, parked=(self.handoff,))


def state_file(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)


@pytest.fixture
def upgrade_home(tmp_path, monkeypatch):
    home = tmp_path.resolve() / "home"
    home.mkdir(mode=0o700)
    return lambda surface="tui": Fixture(home, monkeypatch, surface)


class Check:
    def __init__(self, result=True, *, gate=None):
        self.result = result
        self.gate = gate
        self.calls = []

    def is_state_recoverable(self, *, home, session_id, attempt_id):
        self.calls.append((home, session_id, attempt_id, threading.get_ident()))
        if self.gate is not None:
            self.gate.wait(hang_guard(10))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def quiet(root, *, kind="finished"):
    return life.RootDrain(root, True, True, True, (), kind)


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [False, 1, "true", RuntimeError("adapter error")])
async def test_adapter_negative_or_invalid_is_not_a_proof(upgrade_home, result):
    f = upgrade_home()
    parked = quiet(f.root, kind="parked_recoverable")
    check = Check(result)
    assert await f.prove(parked, recoverable=check) is None
    assert check.calls == [(f.home, f.root.session_id, f.attempt.attempt_id, check.calls[0][3])]
    assert check.calls[0][3] != threading.get_ident()
    assert not f.terminal.parent.exists()


@pytest.mark.asyncio
async def test_adapter_waits_for_real_quiescence_and_times_out_off_loop(upgrade_home):
    f = upgrade_home()
    check = Check()
    parked = quiet(f.root, kind="parked_recoverable")
    assert await f.prove(parked) is None
    writer = asyncio.get_running_loop().create_future()
    failed = asyncio.get_running_loop().create_future()
    failed.set_exception(RuntimeError("writer did not commit"))
    try:
        for blocked in (replace(parked, admission_closed=False), replace(parked, committed=False),
                        replace(parked, children_terminal=False), replace(parked, writer_joins=(writer,)),
                        replace(parked, writer_joins=(failed,))):
            assert await f.prove(blocked, recoverable=check) is None
        assert check.calls == []
        writer.set_result(None)
        gate = threading.Event()
        try:
            assert await f.prove(replace(parked, writer_joins=(writer,)), recoverable=Check(gate=gate),
                                 seconds=0.05) is None
            assert not gate.is_set()
        finally:
            gate.set()
        proof = await f.prove(replace(parked, writer_joins=(writer,)), recoverable=check)
        assert proof.roots == (life.RootProof(f.root, "parked_recoverable"),)
    finally:
        writer.cancel()
        failed.exception()


@pytest.mark.asyncio
@pytest.mark.parametrize(("surface", "outcome"), [("tui", "done"), ("serve", "done"),
                                                  ("tui", "aborted"), ("serve", "aborted")])
async def test_same_roots_can_retry_uncommitted_activation(upgrade_home, surface, outcome):
    f = upgrade_home(surface)
    proof = await f.prove(quiet(f.root, kind="parked_recoverable"), quiet(f.second), recoverable=Check())
    life.publish_finish(home=f.home, proof=proof)
    life.publish_finish(home=f.home, proof=proof)
    with pytest.raises(FileNotFoundError):
        f.publish("aborted")  # pre-release proof alone is not authorization
    with pytest.raises(ValueError, match="did not park"):
        f.park(released=False)
    with pytest.raises(ValueError, match="did not park"):
        f.park(clean=False)
    assert f.park() == f.park()
    if outcome == "done":
        f.epoch(27)
    f.publish(outcome)
    f.publish(outcome)
    content = f.terminal.read_bytes()
    f.launch(f.target if outcome == "done" else f.old, f.handoff)
    first, second = f.pending()
    assert (first.root, second.root) == (f.root, f.second)
    assert f.resolve() is None  # failure before the ordinary host acknowledges activation
    assert f.activate(second)
    assert f.pending() == (first,)  # retry only the failed root
    assert f.activate(first)
    assert f.activate(first)
    assert f.pending() == ()
    expected = life.UpgradeResume(f.attempt.attempt_id, f.target.sha, f.target.sha) if outcome == "done" else None
    assert f.resolve() == f.resolve() == expected
    assert f.resolve(surface="tui" if surface == "serve" else "serve") is None
    assert f.terminal.read_bytes() == content


@pytest.mark.asyncio
async def test_retry_after_uncommitted_receipt_publish(upgrade_home, monkeypatch):
    f = upgrade_home()
    proof = await f.prove(quiet(f.root))
    rename = os.rename

    def fail_at_publish(*args, **kwargs):
        raise OSError("publication failed")

    # test-contract: durability fail the atomic rename, after the staged file is fsynced.
    monkeypatch.setattr(os, "rename", fail_at_publish)
    with pytest.raises(OSError, match="publication failed"):
        life.publish_finish(home=f.home, proof=proof)
    with pytest.raises(FileNotFoundError):
        f.park()
    assert list(f.terminal.parent.iterdir()) == []
    monkeypatch.setattr(os, "rename", rename)
    life.publish_finish(home=f.home, proof=proof)
    f.park()
    f.publish("aborted")
    f.launch(f.old, f.handoff)
    assert tuple(claim.root for claim in f.pending()) == (f.root,)


@pytest.mark.asyncio
async def test_resume_verifies_receipt_home_build_epoch_incarnation_and_selected_holder(upgrade_home):
    f = upgrade_home()
    proof = await f.prove(quiet(f.root))
    life.publish_finish(home=f.home, proof=proof)
    f.park()
    f.epoch(27)
    f.publish("done")
    f.launch(f.target, f.handoff)
    (claim,) = f.pending()
    assert f.activate(claim)
    assert f.resolve() is not None
    mismatch = (
        (f.old, f.handoff), (replace(f.target, origin=f.old.origin), f.handoff),
        (replace(f.target, executable=f.old.executable), f.handoff),
        (f.target, replace(f.handoff, surface="serve")), (f.target, replace(f.handoff, pid=f.handoff.pid + 1)),
        (f.target, replace(f.handoff, birth="9")), (f.target, replace(f.handoff, generation="f" * 32)),
        (f.target, replace(f.handoff, attempt_id="b" * 32)),
    )
    for build, handoff in mismatch:
        f.launch(build, handoff)
        assert f.resolve() is None
        with pytest.raises(life.RecoveryRequired, match="no compatible terminal"):
            f.pending()
    f.launch(f.target, f.handoff)
    other = f.home.with_name("other-home")
    shutil.copytree(f.home, other)
    assert life.resolve_resume(home=other, root_session_id=f.root.session_id, surface="tui") is None
    f.epoch(26)
    assert f.resolve() is None
    f.epoch(27)
    state_file(f.home / "sessions" / f.root.session_id / ".session-incarnation", "e" * 32 + "\n")
    assert f.resolve() is None
    assert not f.activate(claim)


@pytest.mark.parametrize("problem", ["absent", "legacy", "duplicate", "decode", "symlink", "fifo", "mode", "oversize"])
def test_invalid_receipts_are_not_upgrade_context_or_ordinary_startup_errors(upgrade_home, problem):
    f = upgrade_home()
    f.terminal.parent.parent.mkdir(mode=0o700)
    f.terminal.parent.mkdir(mode=0o700)
    match problem:
        case "legacy":
            state_file(f.terminal, '{"outcome":"done"}')
        case "duplicate":
            state_file(f.terminal, '{"version":1,"version":1}')
        case "decode":
            state_file(f.terminal, '[' * 3000)
        case "symlink":
            f.terminal.symlink_to(f.home / "storage-format.json")
        case "fifo":
            os.mkfifo(f.terminal, 0o600)
        case "mode":
            state_file(f.terminal, '{}')
            f.terminal.chmod(0o644)
        case "oversize":
            state_file(f.terminal, ' ' * (300 * 1024))
    f.launch(f.target, f.handoff)
    assert f.resolve() is None
    with pytest.raises(life.RecoveryRequired):
        f.pending()
    f.launch(f.old, None)
    assert f.pending() == ()
    assert f.resolve() is None


def make_builds(tmp_path):
    # A deliberately tiny source fixture, not a checkout of the product repo.
    package = tmp_path.resolve() / "src" / "zeta"
    package.mkdir(parents=True)
    source = Path(life.__file__).resolve().parents[1]
    for name in ("__init__.py", "_unix_permissions.py", "session_incarnation/__init__.py",
                 "subscription_proxy/status.py", "upgrade/__init__.py", "upgrade/_receipt.py",
                 "upgrade/_provenance.py", "upgrade/lifecycle.py", "upgrade/_waiter.py", "upgrade/_fallback.py", "upgrade/hooks.py",
                 "upgrade/host.py", "upgrade/drain.py", "upgrade/reopen.py", "upgrade/_launch.py", "cli/__init__.py",
                 "cli/process_name.py", "locking/__init__.py"):
        destination = package / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, destination)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "PYTHONPATH": str(package.parent)}
    git = ["/usr/bin/git", "-C", str(tmp_path)]

    def run_git(*args):
        return subprocess.check_output([*git, *args], env=env, stderr=subprocess.PIPE, timeout=hang_guard(10)).decode().strip()

    run_git("init", "--object-format=sha1")
    run_git("add", "src")
    commit = ("-c", "user.name=fixture", "-c", "user.email=fixture@example.test", "-c", "commit.gpgsign=false", "commit")
    run_git(*commit, "-m", "old")
    old = run_git("rev-parse", "HEAD")
    run_git(*commit, "--allow-empty", "-m", "target")
    target = run_git("rev-parse", "HEAD")
    run_git("update-ref", "HEAD", old)
    return package, env, run_git, old, target


def test_process_provenance_is_source_verified_and_launch_pinned(tmp_path):
    package, env, _, old, target = make_builds(tmp_path)
    script = """
import os, subprocess, sys
from pathlib import Path
from zeta.upgrade import lifecycle as life

root, old, target = sys.argv[1:]
assert life.verify_build().sha == old
assert life._capture_launch()
assert life._actual_build().sha == old
assert Path(life._actual_build().origin) == Path(root) / 'src/zeta/__init__.py'
subprocess.run(['/usr/bin/git', '-C', root, 'update-ref', 'HEAD', target], check=True)
assert life._actual_build().sha == old != os.environ['ZETA_BUILD_SHA']
"""
    env["ZETA_BUILD_SHA"] = target
    subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path.resolve()), old, target], env=env,
                   cwd=tmp_path, check=True, timeout=hang_guard(20))
    (package / "overlay.py").write_text("untracked = True\n", encoding="utf-8")
    subprocess.run([sys.executable, "-B", "-c",
                    "from zeta.upgrade import lifecycle as life; assert not life._capture_launch()"],
                   cwd=tmp_path, env=env, check=True, timeout=hang_guard(20))


@pytest.mark.parametrize("case", ["clean", "bytecode-cache", "unignored-bytecode-cache", "same-size-edit", "assume-unchanged", "staged",
                                  "ignored-bytecode", "deleted"])
def test_launch_proof_trusts_only_a_source_tree_git_finds_exact(tmp_path, case):
    # The proof reads Git's own status instead of hashing every file: each dirty form must still fail.
    package, env, run_git, old, _ = make_builds(tmp_path)
    source = package / "upgrade" / "hooks.py"
    if case != "unignored-bytecode-cache":
        (tmp_path / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    if case in {"bytecode-cache", "unignored-bytecode-cache"}:
        (package / "__pycache__").mkdir()
        (package / "__pycache__" / "__init__.cpython-314.pyc").write_bytes(b"derived")
    elif case in {"same-size-edit", "assume-unchanged", "staged"}:
        if case == "assume-unchanged":
            run_git("update-index", "--assume-unchanged", str(source.relative_to(tmp_path)))
        info = source.stat()
        data = source.read_bytes()
        source.write_bytes(data[:-2] + (b"#\n" if data[-2:] != b"#\n" else b"!\n"))
        os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))  # only ctime still moves
        if case == "staged":
            run_git("add", str(source.relative_to(tmp_path)))
    elif case == "ignored-bytecode":
        (package / "stray.pyc").write_bytes(b"not derived from a tracked source")
    elif case == "deleted":
        (package / "upgrade" / "reopen.py").unlink()
    script = ("from zeta.upgrade import _provenance as p\n"
              "try:\n    print(p.verify_build().sha)\nexcept ValueError as exc:\n    print('refused:', exc)\n")
    result = subprocess.run([sys.executable, "-B", "-c", script], env=env, cwd=tmp_path, check=True,
                            capture_output=True, text=True, timeout=hang_guard(20))
    expected = old if case in {"clean", "bytecode-cache", "unignored-bytecode-cache"} else "refused:"
    assert result.stdout.startswith(expected), (case, result.stdout, result.stderr)


@pytest.mark.parametrize("case", ["done", "aborted", "wrong_build", "corrupt"])
def test_parked_waiter_exec_preserves_identity_and_checks_outcome(tmp_path, upgrade_home, case):
    fixture = upgrade_home("serve")
    _, env, run_git, old, target = make_builds(tmp_path)
    program = tmp_path / "console.py"
    program.write_text("""
import asyncio, fcntl, json, os, sys, time
from dataclasses import asdict, replace
from pathlib import Path
from zeta.upgrade import lifecycle as life, _waiter

home = Path('home').resolve()
root = life.Root('lead', '1' * 32)
try:
    assert life._capture_launch()
    if '_ZETA_UPGRADE_FALLBACK' in os.environ:  # the waiter could not relaunch: an ordinary start
        print(json.dumps({'pid': os.getpid(), 'fallback': _waiter._INHERITED not in os.environ,
                          'args': sys.argv[1:]}))
        sys.exit(0)
    handoff = _waiter.take_handoff()
    if handoff is not None:
        assert life._inherit_handoff(handoff)
        claim, = life.pending_reopens(home=home, surface='serve')
        assert claim.root == root
        with Path('writer.lock').open('rb') as writer:
            fcntl.flock(writer, fcntl.LOCK_SH | fcntl.LOCK_NB)
            assert life.record_activation(home=home, claim=claim)
            context = life.resolve_resume(home=home, root_session_id='lead', surface='serve')
        print(json.dumps({'pid': os.getpid(), 'birth': handoff.birth, 'cwd': os.getcwd(),
                          'args': sys.argv[1:], 'context': asdict(context) if context else None}))
        sys.exit(0)
except life.RecoveryRequired:
    sys.exit('fresh console rejected upgrade handoff')

handoff = life.Handoff('a' * 32, 'serve', *life.process_identity(), 'c' * 32)
old = life._actual_build()
attempt = life.Attempt(handoff.attempt_id, life.identify_home(home), old, replace(old, sha=sys.argv[1]), 26, 26)
with Path('writer.lock').open('wb') as writer:
    fcntl.flock(writer, fcntl.LOCK_SH)
    snapshot = life.RootDrain(root, True, True, True, ())
    proof = asyncio.run(life.prove_finish(home=home, attempt=attempt, handoff=handoff, roots=(snapshot,),
                                         deadline=time.monotonic() + 10))
    assert proof is not None
    life.publish_finish(home=home, proof=proof)
_waiter.exec_waiter(home=home, handoff=handoff, command=(sys.executable, *sys.argv),
                    deadline=time.monotonic() + float(sys.argv[2]))
""", encoding="utf-8")
    timeout = hang_guard(20)
    args = [target, str(timeout), "--original-flag=unchanged"]
    with subprocess.Popen([sys.executable, "-B", str(program), *args], env=env, cwd=tmp_path,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as host:
        try:
            parked_path = fixture.terminal.parent / f"{fixture.handoff.key}.parked.json"
            ready = subprocess.run(shlex.split(wait_for_path_command(parked_path, timeout=timeout)),
                                   timeout=hang_guard(30), check=False)
            if ready.returncode != 0:
                if host.poll() is not None:
                    pytest.fail(f"fixture host exited before parking: {host.communicate()[1]}")
                pytest.fail("fixture host did not park before deadline")
            handoff = life.Handoff(**json.loads(parked_path.read_text(encoding="utf-8"))["handoff"])
            assert handoff.pid == host.pid
            with (tmp_path / "writer.lock").open("rb") as writer:
                fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with life._receipt.home_dir(fixture.home) as (fd, _), life._receipt.records(fd) as records:
                proof = life._receipt.read(records, f"{handoff.key}.finish.json")
            attempt = life._decode_attempt(proof["attempt"])
            assert attempt.old_build.sha == old
            if case == "done":
                run_git("update-ref", "HEAD", target)
            if case == "corrupt":
                state_file(fixture.terminal, "{}")
            else:
                outcome = "aborted" if case == "aborted" else "done"
                life.publish_outcome(home=fixture.home, attempt=attempt, outcome=outcome, parked=(handoff,))
            stdout, stderr = host.communicate(timeout=timeout)
        finally:
            if host.poll() is None:
                host.kill()
                host.communicate(timeout=timeout)

    if case == "wrong_build":
        assert host.returncode != 0 and not stdout and "fresh console rejected upgrade handoff" in stderr
        return
    if case == "corrupt":
        # The waiter never ends the host: it records why and starts the same command, ordinary.
        assert host.returncode == 0, stderr
        assert json.loads(stdout) == {"pid": host.pid, "fallback": True, "args": args}
        failed = json.loads((fixture.terminal.parent / f"{handoff.key}.failed.json").read_text(encoding="utf-8"))
        assert (failed["pid"], failed["stage"], failed["error"]) == (host.pid, "waiter", "ValueError")
        return
    assert host.returncode == 0, stderr
    result = json.loads(stdout)
    assert result == {"pid": host.pid, "birth": handoff.birth, "cwd": str(tmp_path.resolve()), "args": args,
                      "context": {"attempt_id": attempt.attempt_id, "target_sha": target, "actual_sha": target}
                      if case == "done" else None}


_CONSOLE = """
import asyncio, json, os, sys, time, types
from dataclasses import replace
from pathlib import Path
from zeta.upgrade import _waiter, hooks, lifecycle as life

home = Path('home').resolve()
root = life.Root('lead', '1' * 32)


named = []


def run(*, name_process, enter):
    # Stand-in for `cli.main._main`: name only on a writing route, then enter on every route.
    # On macOS the console entry names a writing route itself, before the host imports.
    if name_process is not None and sys.argv[2] != 'readonly':
        name_process()
    enter()
    activated = []

    async def reopen_root(session_id):
        activated.append(session_id)

    armed = life._handoff is not None
    if armed:
        asyncio.run(hooks.serve_startup(home, reopen_root))
    print(json.dumps({'pid': os.getpid(), 'armed': armed, 'activated': activated,
                      'pending': [claim.root.session_id for claim in life.pending_reopens(home=home, surface='serve')],
                      'admitting': hooks.tui_input_admission(None, settles=False), 'args': sys.argv[1:], 'named': named}))
    return 0


if hooks.HANDOFF_ENV in os.environ or 'FIXTURE_ALIASED' in os.environ:
    # The relaunch enters through the installed console entry, unchanged.
    from zeta.cli import process_name

    def name_process():
        # The handoff is still unconsumed here; the final image consumes it.
        assert hooks.HANDOFF_ENV in os.environ and life._handoff is None
        named.append(sys.argv[2])
        # Stand-in for the Darwin alias exec: a fresh image with the same pid, env and fds.
        if sys.argv[2] == 'alias' and 'FIXTURE_ALIASED' not in os.environ:
            os.environ['FIXTURE_ALIASED'] = '1'
            os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

    startup = process_name.cli_startup

    def startup_then_host():
        startup()
        sys.modules['zeta.cli.main'] = types.SimpleNamespace(main=run)  # no real host imports

    process_name._name_console_process = name_process
    process_name._UNNAMED_ROUTES = frozenset({'readonly'})
    process_name.cli_startup = startup_then_host
    sys.exit(process_name.main())

assert life._capture_launch()
handoff = life.Handoff('a' * 32, 'serve', *life.process_identity(), 'c' * 32)
old = life._actual_build()
attempt = life.Attempt(handoff.attempt_id, life.identify_home(home), old, replace(old, sha='2' * 40), 26, 27)
snapshot = life.RootDrain(root, True, True, True, ())
proof = asyncio.run(life.prove_finish(home=home, attempt=attempt, handoff=handoff, roots=(snapshot,),
                                     deadline=time.monotonic() + 10))
life.publish_finish(home=home, proof=proof)
# The ordinary installed command: no interpreter flags.
_waiter.exec_waiter(home=home, handoff=handoff, command=(sys.executable, *sys.argv),
                    deadline=time.monotonic() + float(sys.argv[1]))
"""


@pytest.mark.parametrize("entry", ["direct", "alias", "readonly"])
def test_relaunch_through_console_entry_reopens_its_roots(tmp_path, upgrade_home, entry):
    fixture = upgrade_home("serve")
    _, env, _, _, _ = make_builds(tmp_path)
    program = tmp_path / "console.py"
    program.write_text(_CONSOLE, encoding="utf-8")
    timeout = hang_guard(20)
    args = [str(timeout), entry]
    # Only the parked host itself starts uncached; its relaunch command has no -B.
    with subprocess.Popen([sys.executable, "-B", str(program), *args], env=env, cwd=tmp_path,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as host:
        try:
            parked_path = fixture.terminal.parent / f"{fixture.handoff.key}.parked.json"
            ready = subprocess.run(shlex.split(wait_for_path_command(parked_path, timeout=timeout)),
                                   timeout=hang_guard(30), check=False)
            if ready.returncode != 0:
                if host.poll() is not None:
                    pytest.fail(f"fixture host exited before parking: {host.communicate()[1]}")
                pytest.fail("fixture host did not park before deadline")
            handoff = life.Handoff(**json.loads(parked_path.read_text(encoding="utf-8"))["handoff"])
            with life._receipt.home_dir(fixture.home) as (fd, _), life._receipt.records(fd) as records:
                attempt = life._decode_attempt(life._receipt.read(records, f"{handoff.key}.finish.json")["attempt"])
            life.publish_outcome(home=fixture.home, attempt=attempt, outcome="aborted", parked=(handoff,))
            stdout, stderr = host.communicate(timeout=timeout)
        finally:
            if host.poll() is None:
                host.kill()
                host.communicate(timeout=timeout)

    assert host.returncode == 0, stderr
    assert json.loads(stdout) == {"pid": host.pid, "armed": True, "activated": ["lead"], "pending": [],
                                  "admitting": True, "args": args,
                                  "named": [] if entry == "readonly" else [entry]}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["allow", "refuse", "child-running", "unknown-ingress", "epoch-moved",
                                  "root-replaced"])
async def test_finish_host_retains_pin_and_fence_only_for_positive_proof(upgrade_home, monkeypatch, kind):
    from zeta import storage_format
    from zeta.storage_format import open_writer
    from zeta.upgrade import _waiter
    from zeta.upgrade.drain import Blocked, finish_host

    fixture = upgrade_home()
    home = fixture.home
    writer = await asyncio.to_thread(open_writer, home)
    joined = asyncio.get_running_loop().create_future()
    joined.set_result(None)
    pins = []

    def pin_writer(*args, **kwargs):
        pins.append(lease := open_writer(*args, **kwargs))
        return lease

    # test-contract: seam observe the drain's retained lease pin; the lease itself is real.
    monkeypatch.setattr(storage_format, "open_writer", pin_writer)

    class Fence:
        closed = False
        snapshots = 0

        def close_admission(self):
            self.closed = True

        def reopen_admission(self):
            self.closed = False

        def declined(self):
            return None

        async def refresh(self):
            pass

        def inventory(self):
            assert self.closed
            if kind == "unknown-ingress":
                return Blocked.because("serve request in flight: x")
            self.snapshots += 1
            if self.snapshots == 2:  # after the proof, before its publication
                if kind == "epoch-moved":
                    fixture.epoch(27)
                if kind == "root-replaced":
                    state_file(home / "sessions" / fixture.root.session_id / ".session-incarnation", "3" * 32 + "\n")
            return (life.RootDrain(fixture.root, True, True, kind != "child-running", (joined,), "parked_recoverable"),)

    fence = Fence()
    check = Check(kind in {"allow", "epoch-moved", "root-replaced"})
    parked = []

    def capture_exec(**kwargs):
        parked.append(kwargs)
        raise SystemExit(0)

    # test-contract: seam intercept only the final destructive process replacement.
    monkeypatch.setattr(_waiter, "exec_waiter", capture_exec)
    deadline = time.monotonic() + (0.01 if kind in {"child-running", "unknown-ingress"} else hang_guard(10))
    finished = None
    try:
        try:
            finished = await finish_host(home=home, surface="tui", attempt=fixture.attempt, fence=fence,
                                         deadline=deadline, recoverable=check)
        finally:
            if kind != "allow":
                # A refusal, including a publication check that wrote nothing, leaves the host admitting.
                assert not fence.closed and all(pin._closed for pin in pins), "refused drain kept the host fenced"
        if kind != "allow":
            # Every refusal names why, including the ones after the inventory was quiet.
            assert isinstance(finished, Blocked) and finished.text(), finished
            named = {"refuse": "finish proof refused", "child-running": f"root {fixture.root.session_id[:8]} not quiet",
                     "unknown-ingress": "serve request in flight: x"}
            assert finished.text() == named.get(kind, finished.text()), finished
            assert not fixture.terminal.parent.exists()
            assert len(check.calls) == (0 if kind in {"child-running", "unknown-ingress"} else 1)
            return
        assert finished is not None and fence.closed and not parked
        assert finished.proof.roots == (life.RootProof(fixture.root, "parked_recoverable"),)
        assert (fixture.terminal.parent / f"{finished.proof.handoff.key}.finish.json").is_file()
        writer.close()  # ordinary host close; the finished host still pins the lease until park
        with pytest.raises(SystemExit) as result:
            finished.park_after_close(command=("/installed/zeta", "--resume", "lead"), deadline=deadline)
        assert result.value.code == 0
        assert parked == [{"home": home, "handoff": finished.proof.handoff,
                           "command": ("/installed/zeta", "--resume", "lead"), "deadline": deadline}]
    finally:
        writer.close()
        if finished is not None and not isinstance(finished, Blocked):
            finished._pin.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["done", "aborted"])
async def test_ordered_reopen_does_not_acknowledge_replaced_root(upgrade_home, outcome):
    from zeta.upgrade.reopen import reopen_roots, verify_opened_root

    fixture = upgrade_home("serve")
    proof = await fixture.prove(quiet(fixture.root), quiet(fixture.second))
    life.publish_finish(home=fixture.home, proof=proof)
    fixture.park()
    if outcome == "done":
        fixture.epoch(27)
    fixture.publish(outcome)
    fixture.launch(fixture.target if outcome == "done" else fixture.old, fixture.handoff)
    restored = []

    async def activate(claim):
        session_id = claim.root.session_id
        if claim.root == fixture.second:
            # A replacement between the precheck and the leased, pre-composition check.
            state_file(fixture.home / "sessions" / session_id / ".session-incarnation", "3" * 32 + "\n")
        verify_opened_root(home=fixture.home, session_id=session_id)
        restored.append(session_id)

    with pytest.raises(life.RecoveryRequired, match=f"session {fixture.second.session_id}"):
        await reopen_roots(home=fixture.home, surface="serve", activate=activate)
    assert restored == [fixture.root.session_id]
    assert tuple(claim.root for claim in fixture.pending()) == (fixture.second,)
    assert fixture.resolve(fixture.second) is None
    assert (fixture.resolve() is not None) == (outcome == "done")


@pytest.mark.asyncio
async def test_a_host_with_no_roots_proves_parks_and_reopens_nothing(upgrade_home):
    fixture = upgrade_home("serve")
    proof = await fixture.prove()
    assert proof is not None and proof.roots == (), "a serve host with nothing resident must be provable"
    life.publish_finish(home=fixture.home, proof=proof)
    fixture.park()
    fixture.publish("aborted")
    fixture.launch(fixture.old, fixture.handoff)
    assert fixture.pending() == ()
