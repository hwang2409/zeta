"""The benchmark sandbox keeps the serve probe off the real provider.

The serve probe runs as bench.py itself in a child process, inside a
replay_session.py-attested copy of a fixture source session: the harness's own
provider pinning and serve probe, with the session used in place.
The sandbox installs a permanent audit hook and replaces os.environ; neither
may leak into the pytest process.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pwd
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from tests.support.replay_worktree import make_clean_worktree

ROOT = Path(__file__).resolve().parents[1]


def _load_sandbox(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/bench"))
    spec = importlib.util.spec_from_file_location(
        "bench_sandbox", ROOT / "scripts/bench/sandbox.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bench_store_probe_runs_on_synthetic_session(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.update(HOME=str(tmp_path), ZETA_HOME=str(tmp_path / ".zeta"))
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/bench/bench.py"),
            "--tree",
            str(ROOT),
            "--probe",
            "store",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=hang_guard(120),
        check=False,
    )

    assert run.returncode == 0, run.stderr
    result, _meta = json.JSONDecoder().raw_decode(run.stdout)
    store = result["fresh"]["store"]
    assert store["snapshot_rows"] == 0
    assert "snapshot" in store
    assert not {"replay", "messages", "rows_replayed", "messages_count"} & store.keys()


def test_store_eviction_probe_runs_on_synthetic_session(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.update(HOME=str(tmp_path), ZETA_HOME=str(tmp_path / ".zeta"))
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/bench/store_probes.py"),
            "evict",
            "--fresh",
            "-n",
            "1",
            "--events",
            "1",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=hang_guard(120),
        check=False,
    )

    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["events"][0]["event"] == 1


# Installed as sitecustomize in the bench.py process, so it applies to the
# unmodified harness. It records the provider traffic of the run: each TCP
# connect to a loopback host (the local stub), each read of the Claude keychain
# fallback (stubbed: fake tokens, the real keychain is never read), each
# connect or name lookup to a non-local host, and each file open, listing,
# change, copy, or spawned command line that names a path under the real
# ~/.zeta (BENCH_TEST_FORBIDDEN). The last two end the process at once, so
# nothing reaches the network or the real sessions. Once the harness adds its
# own audit hook (the sandbox network guard), the recorder moves behind it and
# sees only what the guard let through, and it makes one lookup of a .invalid
# host that the guard must refuse and log.
SITECUSTOMIZE = r"""
import os, sys, time

_LOCAL = {"127.0.0.1", "localhost", "::1"}
_PROBE_HOST = "bench-guard-probe.invalid"
_moved = []


def _note(line):
    with open(os.environ["BENCH_TEST_RECORD"], "a") as handle:
        handle.write(line + "\n")


_FORBIDDEN = os.path.realpath(os.environ["BENCH_TEST_FORBIDDEN"])
# Events that name a path (first, and for two-path events second, argument).
_PATH_EVENTS = {
    "open", "os.mkdir", "os.rmdir", "os.remove", "os.listdir", "os.scandir",
    "os.chmod", "os.chown", "os.chflags", "os.utime", "os.truncate",
    "os.rename", "os.link", "os.symlink", "shutil.copyfile", "shutil.copymode",
    "shutil.copystat", "shutil.copytree", "shutil.move", "shutil.rmtree",
    "shutil.chown",
}


def _forbidden(path):
    if path is None or isinstance(path, int):
        return False
    try:
        path = os.path.realpath(os.fsdecode(path))
    except (TypeError, ValueError):
        return False
    return path == _FORBIDDEN or path.startswith(_FORBIDDEN + os.sep)


def _paths(event, args):
    if event in _PATH_EVENTS:
        return [args[0] if args[0] is not None else "."] + (
            [args[1]] if event.startswith(("os.rename", "os.link", "os.symlink",
                                           "shutil.copy", "shutil.move"))
            else []
        )
    if event == "subprocess.Popen":  # (executable, args, cwd, env): cp, rm, ...
        argv = args[1] if isinstance(args[1], (list, tuple)) else [args[1]]
        return [args[0], *argv, args[2]]
    if event in ("os.posix_spawn", "os.exec"):  # (path, argv, env)
        return [args[0], *args[1]]
    return []


def _record(event, args):
    for path in _paths(event, args):
        if _forbidden(path):
            _note(f"forbidden {event} {os.fsdecode(path)}")
            os._exit(98)
    host = None
    if event == "socket.getaddrinfo":
        host = args[0].decode() if isinstance(args[0], bytes) else args[0]
    elif event == "socket.connect" and isinstance(args[1], tuple):
        host = args[1][0]
    if host in _LOCAL and event == "socket.connect":
        _note("loopback connect")
    elif host and host not in _LOCAL:
        _note(f"{event} {host}")
        os._exit(97)


def _early(event, args):
    if not _moved:
        _record(event, args)


_add = sys.addaudithook


def _probe_guard():
    # One controlled non-local lookup right after the harness guard is in
    # place: the guard must refuse it (PermissionError) and log the refusal.
    # Without the guard, the recorder sees the lookup and ends the run (97).
    import socket

    try:
        socket.getaddrinfo(_PROBE_HOST, 443)
    except PermissionError:
        _note("guard refused probe")
    log = os.environ.get("ZETA_BENCH_GUARD_LOG")
    if log and os.path.exists(log):
        with open(log) as handle:
            lines = handle.read().splitlines()
        for line in lines:
            if _PROBE_HOST in line:
                _note(f"guard log: {line}")
        # Drop only the probe's own line, so the harness still fails the run
        # on any other refusal.
        with open(log, "w") as handle:
            handle.writelines(f"{x}\n" for x in lines if _PROBE_HOST not in x)


def _add_then_record(hook):
    _add(hook)
    if not _moved:
        _moved.append(hook)
        _add(_record)
        _probe_guard()


sys.addaudithook = _add_then_record
_add(_early)

from zeta.oauth import OAuthTokens
from zeta.providers import anthropic


def _fake_keychain():
    _note("keychain read")
    return OAuthTokens("fake-access", "fake-refresh", time.time() + 3600)


anthropic._keychain_claude_tokens = _fake_keychain
"""

# One bench.py serve progress line: "serve <sid> lifetime <n>: <step> +<s>s".
PROGRESS = re.compile(r"serve \S+ lifetime (\d+): (.+) \+[\d.]+s$")

# The fixture source session, created under the throwaway HOME.
SOURCE_SESSION = "7897c1aed2e5444caba907f462306b10"


def _source_session(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session stored with provider claude and an undelivered child
    notification, so a serve resume starts a turn on the stored provider."""
    from tests.support.notification_fixtures import seed_completion
    from zeta.core import session
    from zeta.core.session import SessionManager

    real_uuid4 = uuid.uuid4
    ids = iter([uuid.UUID(SOURCE_SESSION)])
    monkeypatch.setattr(session.uuid, "uuid4", lambda: next(ids, None) or real_uuid4())
    opened = SessionManager(home / ".zeta").create(
        provider="claude",
        model="claude-opus-5-5",
        cwd=home,
        auto_project=False,
    )
    try:
        assert opened.metadata.session_id == SOURCE_SESSION
        seed_completion(opened.store,
            f"{SOURCE_SESSION}:1",
            child_session_path=str(home / "child"),
            description="child",
            status="completed",
            text="done",
        )
    finally:
        opened.store.close()
    monkeypatch.setattr(session.uuid, "uuid4", real_uuid4)


# Runs replay_session.py as the wrapper; CI runners can have under 20 GiB free.
REPLAY_WRAPPER = """
import os, runpy, shutil, sys
shutil.disk_usage = lambda _: shutil._ntuple_diskusage(0, 0, 20 * 1024**3)
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.fixture
def short_home() -> Iterator[Path]:
    # bench.py binds its serve socket inside the home; AF_UNIX paths are
    # limited to about 100 bytes, which pytest's tmp_path can exceed.
    home = Path(tempfile.mkdtemp(prefix="zb-", dir=Path("/tmp").resolve()))
    try:
        yield home
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_bench_serve_probe_reaches_only_the_local_stub(
    tmp_path: Path, short_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real home, resolved from the account database before anything
    # changes HOME. The child's audit hook ends the run on any path under it.
    real_zeta = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".zeta"
    # Any zeta code in this process resolves its home to a temp dir.
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "pytest-zeta-home"))
    home = short_home
    _source_session(home, monkeypatch)
    wt, head = make_clean_worktree(tmp_path)
    tree_src = str(wt.resolve() / "src")
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITECUSTOMIZE)
    record = tmp_path / "record.log"
    (home / "t").mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        # No zeta home, account home, Claude config dir, scripted provider, or
        # credential variable is exported. replay_session.py sets ZETA_HOME and
        # CLAUDE_CONFIG_DIR inside its copy, so a session left on claude cannot
        # reach the (stubbed) keychain either. The real ~/.zeta is protected by
        # the throwaway HOME and the audit hook (BENCH_TEST_FORBIDDEN).
        if not key.startswith("ZETA_")
        and not any(
            m in key.upper() for m in ("ANTHROPIC", "CLAUDE", "OPENAI", "CODEX")
        )
    }
    env.update(
        HOME=str(home),  # throwaway: the replay source is ~/.zeta under it
        ZETA_HOME=str(home / ".zeta"),
        TMPDIR=str(home / "t"),  # short: bench.py binds its serve socket in the home
        PYTHONPATH=os.pathsep.join([str(site), tree_src]),
        ZETA_BENCH_TREE=tree_src,  # already on the tree, so bench.py keeps PYTHONPATH
        BENCH_TEST_RECORD=str(record),
        BENCH_TEST_FORBIDDEN=str(real_zeta),
    )
    try:
        run = subprocess.run(
            [
                sys.executable,
                "-c",
                REPLAY_WRAPPER,
                str(ROOT / "scripts/bench/replay_session.py"),
                *("--session", SOURCE_SESSION, "--"),
                sys.executable,
                str(ROOT / "scripts/bench/bench.py"),
                *("--tree", str(wt.resolve()), "--head", head),
                *("--replay-home", "--session-id", SOURCE_SESSION),
                *("--probe", "serve", "--serve-traffic-only"),
            ],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=hang_guard(120),
            check=False,
        )
        returncode, stderr = run.returncode, run.stderr
    except subprocess.TimeoutExpired as exc:
        # The run is killed; the traffic it recorded is still checked first.
        # The last progress line names the step that was still running.
        err = exc.stderr or b""
        tail = (err.decode() if isinstance(err, bytes) else err).splitlines()[-20:]
        steps = [m for line in tail if (m := PROGRESS.match(line))]
        last = f"{steps[-1][2]} (lifetime {steps[-1][1]})" if steps else "none"
        headline = f"bench serve probe timed out after step: {last}"
        run, returncode, stderr = None, "timed out", "\n".join([headline, *tail])

    # Provider traffic went to the local stub only: no keychain read and no
    # connect or lookup to a non-local host got past the harness. The harness
    # guard refused the controlled probe lookup and logged it. No path under
    # the real ~/.zeta was opened, listed, changed, or passed to a command.
    lines = record.read_text().splitlines() if record.exists() else []
    forbidden = [line for line in lines if line.startswith("forbidden ")]
    probe = [line for line in lines if line.startswith("guard ")]
    assert {
        "forbidden": forbidden,
        "guard_probe": [re.sub(r"pid \d+:", "pid N:", line) for line in probe],
        "outside": [
            line
            for line in lines
            if line != "loopback connect" and line not in forbidden + probe
        ],
        "reached_loopback": "loopback connect" in lines,
    } == {
        "forbidden": [],
        "guard_probe": [
            "guard refused probe",
            "guard log: pid N: resolve 'bench-guard-probe.invalid'",
        ],
        "outside": [],
        "reached_loopback": True,
    }, stderr
    assert returncode == 0, stderr
    assert run is not None
    decoder, text, results = json.JSONDecoder(), run.stdout, {}
    while text := text.lstrip():
        value, end = decoder.raw_decode(text)
        results.update(value)
        text = text[end:]
    # The resume of the replayed session looked up its model at the local stub.
    assert results[SOURCE_SESSION]["serve"]["stub_lookups_per_server"] == [1]


@pytest.mark.parametrize("failing", ["stub", "env"])
def test_sandbox_setup_failure_removes_root_and_closes_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    sandbox = _load_sandbox(monkeypatch)
    perf = tmp_path / "perf"
    monkeypatch.setattr(sandbox, "PERF", perf)
    stubs = []

    class RecordingStub(sandbox.StubOllama):
        def __init__(self) -> None:
            if failing == "stub":
                raise OSError("stub bind failed")
            super().__init__()
            self.closed = False
            stubs.append(self)

        def close(self) -> None:
            super().close()
            self.closed = True

    def failing_env(self, *args, **kwargs):
        raise RuntimeError("env failed")

    monkeypatch.setattr(sandbox, "StubOllama", RecordingStub)
    if failing == "env":
        # Fails after the stub starts and before the environment or guard change.
        monkeypatch.setattr(sandbox.Sandbox, "env", failing_env)
    sigterm = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises((OSError, RuntimeError)), sandbox.Sandbox("setup-failure"):
            pytest.fail("the with body must not run")
    finally:
        signal.signal(signal.SIGTERM, sigterm)
        for stub in stubs:
            if not stub.closed:
                stub.close()

    assert list(perf.iterdir()) == []
    assert [stub.closed for stub in stubs] == ([] if failing == "stub" else [True])


@pytest.mark.parametrize(("scenario", "options", "parse_error"), [
    ("selected", ["--eviction-window", "large=200000", "--eviction-window", "small=32768"], None),
    ("eviction", [], None),
    ("fallback", [], None),
    ("low-disk", [], None),
    ("symlink", [], None),
    ("hardlink", [], None),
    ("wrong-probe", ["--eviction-window", "large=200000"], "requires --probe eviction"),
    ("malformed", ["--eviction-window", "200000"], "expected LABEL=INTEGER"),
    ("noninteger", ["--eviction-window", "large=32k"], "expected LABEL=INTEGER"),
    ("bad-label", ["--eviction-window", "bad.label=32768"], "expected LABEL=INTEGER"),
    ("duplicate", ["--eviction-window", "same=200000", "--eviction-window", "same=32768"], "duplicate label"),
    ("zero", ["--eviction-window", "small=0"], "at least 8192"),
    ("negative", ["--eviction-window", "small=-1"], "at least 8192"),
    ("too-small", ["--eviction-window", "small=8191"], "at least 8192"),
])
def test_eviction_replay_owns_only_private_top_level_files(tmp_path, scenario, options, parse_error):
    from zeta.core.session import SessionManager
    from zeta.protocol.types import Message, MessageRole, ToolCall, ToolUseContent

    fake_home = tmp_path / "replay"
    home = fake_home / ".zeta"
    home.mkdir(mode=0o700, parents=True)
    opened = SessionManager(home).create(provider="ollama", model="fixture", cwd=tmp_path, auto_project=False)
    sid = opened.metadata.session_id
    try:
        if scenario == "fallback":
            # Eviction protects agent calls that have no durable result.
            opened.store.append_message(Message(MessageRole.ASSISTANT, [
                ToolUseContent(ToolCall("interrupted", "agent", {"message": "detail " * 130_000})),
            ]))
    finally:
        opened.store.close()
    source = home / "sessions" / sid
    log = source / "conversation.jsonl"
    if not log.exists():
        log.touch()
    child = source / "agents" / "child"
    child.mkdir(parents=True)
    (child / "conversation.jsonl").symlink_to("missing-never-follow")
    if scenario in {"symlink", "hardlink"}:
        target = tmp_path / "target"
        log.rename(target)
        if scenario == "symlink":
            log.symlink_to(target)
        else:
            os.link(target, log)
    files = {p.name: (p.lstat(), p.read_bytes()) for p in source.iterdir() if p.is_file()}

    wt, head = make_clean_worktree(tmp_path)
    tree_src = str(wt.resolve() / "src")
    env = {key: value for key, value in os.environ.items() if not key.startswith("ZETA_")}
    env.update(HOME=str(fake_home), ZETA_HOME=str(home), ZETA_BENCH_TREE=tree_src)
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text('''
import os, shutil
from pathlib import Path
original = shutil.disk_usage
def disk_usage(path):
    if Path(path).name == os.environ["REPLAY_SESSION"]:
        with open(os.environ["REPLAY_CHECKS"], "a") as handle:
            handle.write("check\\n")
        return type(original(path))(40 * 2**30, 0, int(os.environ["REPLAY_FREE"]))
    return original(path)
shutil.disk_usage = disk_usage
# Only the attested bench child records constructions, not the replay wrapper.
if (windows := os.environ.get("REPLAY_WINDOWS")) and os.environ.get("ZETA_REPLAY_SOURCE_HOME"):
    import atexit, json
    from unittest.mock import patch
    from zeta.providers.ollama import OllamaBackend

    constructor = patch.object(
        OllamaBackend, "__init__", autospec=True, side_effect=OllamaBackend.__init__,
    ).start()
    atexit.register(lambda: Path(windows).write_text(json.dumps([
        call.args[0].model_context_window for call in constructor.call_args_list
    ])))
''')
    record = tmp_path / "disk-checks"
    windows = tmp_path / "stub-windows.json"
    if scenario in {"selected", "fallback"}:
        env["REPLAY_WINDOWS"] = str(windows)
    env.update(
        PYTHONPATH=os.pathsep.join([str(site), tree_src]),
        REPLAY_SESSION=sid, REPLAY_CHECKS=str(record),
        REPLAY_FREE=str(20 * 2**30 - (scenario == "low-disk")),
    )
    probe = "store" if scenario == "wrong-probe" else "eviction"
    bench = [
        sys.executable, str(ROOT / "scripts/bench/bench.py"), "--tree", str(wt.resolve()), "--head", head,
        "--replay-home", "--session-id", sid, "--probe", probe, *options,
    ]
    # Parse errors stop before attestation; every run goes through the attested wrapper.
    command = bench if parse_error else [
        sys.executable, "-c", REPLAY_WRAPPER, str(ROOT / "scripts/bench/replay_session.py"),
        "--session", sid, "--", *bench,
    ]
    run = subprocess.run(
        command, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=hang_guard(120), check=False,
    )
    assert not list((fake_home / ".zeta" / "scratch" / "perf").glob("sandbox-eviction-*"))
    for name, (info, data) in files.items():
        path = source / name
        after = path.lstat()
        assert (after.st_ino, after.st_size, after.st_mtime_ns, after.st_nlink) == (
            info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink,
        )
        assert path.read_bytes() == data
    if parse_error:
        assert run.returncode == 2 and parse_error in run.stderr, run.stderr
        assert not record.exists() and not (home / "scratch").exists()
        return
    if scenario not in {"selected", "eviction", "fallback"}:
        assert run.returncode != 0
        error = {
            "low-disk": "needs at least 20 GiB free",
            "symlink": "symbolic links",
            "hardlink": "expected one regular link",
        }[scenario]
        assert error in run.stderr
        return
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["source_unchanged"] and result["sandbox_removed"]
    assert result["session"] == sid and Path(result["zeta_file"]).is_relative_to(wt.resolve() / "src")
    assert set(result["source_files"]) <= {"meta.json", "conversation.jsonl", "session_state.json"}
    expected_windows = (
        {"large": 200_000, "small": 32_768} if scenario == "selected"
        else {"baseline": 200_000, "known": 32_768, "unknown": 8_192}
    )
    assert list(result["budgets"]) == list(expected_windows)
    # Every copy checks free space before each file it writes into the session.
    checks = len(record.read_text().splitlines())
    assert checks and checks % len(expected_windows) == 0
    if scenario in {"selected", "fallback"}:
        assert json.loads(windows.read_text()) == list(expected_windows.values())
    for label, expected in expected_windows.items():
        budget = result["budgets"][label]
        assert budget["token_budget"] == expected
        assert budget["metadata_window"] == (None if label == "baseline" else expected)
        first, second, third = budget["cycles"]
        assert first["compaction_kind"] == ("summary" if scenario == "fallback" else "evict")
        assert first["source_seq_end"] < second["source_seq_end"] < third["source_seq_end"]
        assert all(row["estimated_tokens"] <= expected for row in budget["cycles"])
