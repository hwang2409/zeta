from __future__ import annotations

import fcntl
import os
import pty
import re
import selectors
import subprocess
import sys
import threading
import time
from pathlib import Path

from tests.support.processes import (
    SPAWN_DEADLINE_SECONDS,
    read_pty_until,
    reap_process,
    wait_readable,
)

NOISE = (
    "ZNOISE-warning",
    "ZNOISE-logging",
    "ZNOISE-unraisable",
    "ZNOISE-thread",
    "ZNOISE-child",
    "ZNOISE-teardown",
)


def _drain_until_eof(master_fd: int, output: bytearray, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        selector.register(master_fd, selectors.EVENT_READ)
        while (remaining := deadline - time.monotonic()) > 0:
            if not selector.select(remaining):
                continue
            try:
                chunk = os.read(master_fd, 65536)
            except OSError:
                return
            if not chunk:
                return
            output.extend(chunk)
    raise AssertionError(f"PTY did not close; captured: {bytes(output[-2000:])!r}")


def _run_pty_python(
    code: str, env: dict[str, str], timeout: float = SPAWN_DEADLINE_SECONDS
) -> tuple[bytes, int]:
    master_fd, slave_fd = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)
    output = bytearray()
    try:
        _drain_until_eof(master_fd, output, timeout)
        return bytes(output), reap_process(process, timeout=timeout)
    finally:
        if process.poll() is None:
            process.kill()
            reap_process(process, timeout=timeout)
        os.close(master_fd)


def _run_pty_python_with_stderr_pipe(
    code: str, env: dict[str, str], timeout: float = SPAWN_DEADLINE_SECONDS
) -> tuple[bytes, bytes, int]:
    master_fd, slave_fd = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=subprocess.PIPE,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)
    output = bytearray()
    try:
        _drain_until_eof(master_fd, output, timeout)
        stderr = process.stderr.read() if process.stderr is not None else b""
        return bytes(output), stderr, reap_process(process, timeout=timeout)
    finally:
        if process.poll() is None:
            process.kill()
            reap_process(process, timeout=timeout)
        os.close(master_fd)


def _capture_env(home: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        ZETA_HOME=str(home),
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(Path(__file__).parents[1]), env.get("PYTHONPATH")))
        ),
    )
    return env


def test_capture_uses_temp_fallback_when_home_log_is_unavailable(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    (home / "logs").mkdir(parents=True)
    (home / "logs" / "tui-stderr").write_text("not a directory")
    fallback = tmp_path / "fallback"
    fallback.mkdir()
    env = _capture_env(home) | {"TMPDIR": str(fallback)}
    code = """
import os
from zeta.tui.stderr_capture import stderr_to_log
with stderr_to_log():
    os.write(2, b'ZFALLBACK\\n')
"""
    terminal, returncode = _run_pty_python(code, env)
    assert returncode == 0
    assert b"ZFALLBACK" not in terminal
    logs = list((fallback / "zeta-tui-stderr").glob("*.log"))
    assert len(logs) == 1
    assert b"ZFALLBACK" in logs[0].read_bytes()


def test_captured_tracebacks_carry_utc_headers(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    code = """
import logging, threading
from zeta.tui.stderr_capture import stderr_to_log
with stderr_to_log():
    try:
        raise ValueError("ZLOGGED")
    except ValueError:
        logging.getLogger("probe").exception("probe failed")
    thread = threading.Thread(target=lambda: 1 / 0)
    thread.start()
    thread.join()
"""
    _terminal, returncode = _run_pty_python(code, _capture_env(home))

    assert returncode == 0
    (log,) = (home / "logs" / "tui-stderr").glob("*.log")
    text = log.read_text()
    stamp = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
    assert re.search(rf"^{stamp} probe failed\nTraceback", text, re.MULTILINE), text
    assert re.search(rf"^--- {stamp} ---\nException in thread", text, re.MULTILINE), text


def test_pre_capture_atexit_stderr_stays_captured(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    code = """
import atexit, os
from zeta.tui.stderr_capture import stderr_to_log
atexit.register(lambda: os.write(2, b'ZATEXIT-LEAK\\n'))
with stderr_to_log():
    os.write(2, b'ZATEXIT-SETUP\\n')
"""
    terminal, returncode = _run_pty_python(code, _capture_env(home))

    assert returncode == 0
    assert b"ZATEXIT-LEAK" not in terminal
    logs = list((home / "logs" / "tui-stderr").glob("*.log"))
    assert len(logs) == 1
    assert b"ZATEXIT-LEAK" in logs[0].read_bytes()


def test_four_mib_stderr_flood_is_exact(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    ready_read, ready_write = os.pipe()
    release_read, release_write = os.pipe()
    code = """
import os
import zeta.tui.stderr_capture as sc
if hasattr(sc, "_open_log"):
    original = sc._open_log
    def delayed(path):
        os.write(int(os.environ["READY_FD"]), b"ready")
        os.read(int(os.environ["RELEASE_FD"]), 1)
        return original(path)
    sc._open_log = delayed
expected = b"".join(bytes([i]) * 65536 for i in range(64))
with sc.stderr_to_log():
    os.write(2, expected)
"""
    env = _capture_env(home) | {
        "READY_FD": str(ready_write),
        "RELEASE_FD": str(release_read),
    }
    process = subprocess.Popen(
        [sys.executable, "-c", code], env=env, pass_fds=(ready_write, release_read)
    )
    os.close(ready_write)
    os.close(release_read)
    try:
        # EOF (no ready) means the child has no _open_log seam; it then just exits.
        wait_readable(ready_read, what="stderr flood child before log open")
        ready = os.read(ready_read, 5)
        if ready:
            assert ready == b"ready"
            os.write(release_write, b"x")
        assert process.wait(timeout=10) == 0
    finally:
        if process.poll() is None:
            try:
                os.write(release_write, b"x")
            except BrokenPipeError:
                pass
            reap_process(process, timeout=10)
        os.close(ready_read)
        os.close(release_write)
    logs = list((home / "logs" / "tui-stderr").glob("*.log"))
    expected = b"".join(bytes([i]) * 65536 for i in range(64))
    assert len(logs) == 1
    assert logs[0].read_bytes() == expected


def test_new_log_is_not_visible_before_it_is_locked(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    ready_read, ready_write = os.pipe()
    release_read, release_write = os.pipe()
    code = """
import fcntl
import os
from zeta.tui import stderr_capture
original_flock = fcntl.flock
blocked = False
def delayed_flock(fd, operation):
    global blocked
    if operation == (fcntl.LOCK_EX | fcntl.LOCK_NB) and not blocked:
        blocked = True
        os.write(int(os.environ["READY_FD"]), b"ready")
        os.read(int(os.environ["RELEASE_FD"]), 1)
    return original_flock(fd, operation)
stderr_capture.fcntl.flock = delayed_flock
with stderr_capture.stderr_to_log():
    os.write(2, b'ZLOCKED\\n')
"""
    env = _capture_env(home) | {
        "READY_FD": str(ready_write),
        "RELEASE_FD": str(release_read),
    }
    process = subprocess.Popen(
        [sys.executable, "-c", code], env=env, pass_fds=(ready_write, release_read)
    )
    os.close(ready_write)
    os.close(release_read)
    try:
        assert os.read(ready_read, 5) == b"ready"
        visible = list((home / "logs" / "tui-stderr").glob("*.log"))
        if visible:
            os.utime(visible[0], (1, 1))
            (home / "logs" / "tui-stderr" / "retention.log").write_bytes(
                b"x" * (50 * 1024 * 1024 + 1)
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; import sys; from zeta.tui.stderr_capture import _retain_logs; _retain_logs(Path(sys.argv[1]))",
                    str(home / "logs" / "tui-stderr"),
                ],
                env=_capture_env(home),
                check=True,
            )
        else:
            assert not visible
        os.write(release_write, b"x")
        assert process.wait(timeout=10) == 0
    finally:
        if process.poll() is None:
            os.write(release_write, b"x")
            reap_process(process, timeout=10)
        os.close(ready_read)
        os.close(release_write)
    logs = list((home / "logs" / "tui-stderr").glob("*.log"))
    assert any("ZLOCKED\n" in log.read_text() for log in logs)
    assert len(logs) == 1
    assert logs[0].read_text() == "ZLOCKED\n"


def test_log_name_collision_keeps_both_files(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    code = """
import os
from pathlib import Path
import zeta.tui.stderr_capture as sc
log_dir = Path(os.environ["ZETA_HOME"]) / "logs" / "tui-stderr"
log_dir.mkdir(parents=True)
(log_dir / "collision.log").write_bytes(b"old\\n")
sc._log_path = lambda directory: directory / "collision.log"
with sc.stderr_to_log():
    os.write(2, b"new\\n")
"""
    terminal, returncode = _run_pty_python(code, _capture_env(home))
    assert returncode == 0
    assert b"new" not in terminal
    logs = list((home / "logs" / "tui-stderr").glob("*.log"))
    assert len(logs) == 2
    assert sorted(log.read_text() for log in logs) == ["new\n", "old\n"]


def test_stale_temporary_logs_are_pruned_but_live_ones_are_kept(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    directory = home / "logs" / "tui-stderr"
    directory.mkdir(parents=True)
    stale = directory / ".stale.tmp"
    stale.write_bytes(b"stale")
    os.utime(stale, (1, 1))
    live = directory / ".live.tmp"
    live_fd = os.open(live, os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(live_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        code = "from pathlib import Path; from zeta.tui.stderr_capture import _retain_logs; _retain_logs(Path(__import__('os').environ['LOG_DIR']))"
        subprocess.run(
            [sys.executable, "-c", code],
            env=_capture_env(home) | {"LOG_DIR": str(directory)},
            check=True,
        )
        assert not stale.exists()
        assert live.exists()
    finally:
        fcntl.flock(live_fd, fcntl.LOCK_UN)
        os.close(live_fd)


def test_stale_temp_retention_holds_lock_until_unlink(tmp_path: Path, monkeypatch) -> None:
    import zeta.tui.stderr_capture as capture

    directory = tmp_path / "logs"
    directory.mkdir()
    stale = directory / ".stale.tmp"
    stale.write_bytes(b"stale")
    os.utime(stale, (1, 1))
    live = directory / ".live.tmp"
    live_fd = os.open(live, os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(live_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    unlink_started = threading.Event()
    holder_done = threading.Event()
    holder_locked: list[bool] = []
    original_unlink = capture.os.unlink

    def hold_unlink(path: Path) -> None:
        if path == stale:
            unlink_started.set()
            holder_fd = os.open(path, os.O_RDONLY)
            try:
                try:
                    fcntl.flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    holder_locked.append(False)
                else:
                    holder_locked.append(True)
            finally:
                os.close(holder_fd)
            holder_done.set()
        original_unlink(path)

    monkeypatch.setattr(capture.os, "unlink", hold_unlink)
    try:
        capture._retain_logs(directory)
    finally:
        fcntl.flock(live_fd, fcntl.LOCK_UN)
        os.close(live_fd)
    assert unlink_started.is_set()
    assert holder_done.is_set()
    assert holder_locked == [False]
    assert not stale.exists()
    assert live.exists()


def test_completed_log_retention_holds_lock_until_unlink(tmp_path: Path, monkeypatch) -> None:
    import zeta.tui.stderr_capture as capture

    directory = tmp_path / "logs"
    directory.mkdir()
    old = directory / "old.log"
    with old.open("wb") as file:
        file.truncate(capture._TUI_STDERR_MAX_BYTES + 1)
    live = directory / "live.log"
    live_fd = os.open(live, os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(live_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    unlink_started = threading.Event()
    holder_done = threading.Event()
    holder_locked: list[bool] = []
    original_unlink = capture.os.unlink

    def hold_unlink(path: Path) -> None:
        if path == old:
            unlink_started.set()
            holder_fd = os.open(path, os.O_RDONLY)
            try:
                try:
                    fcntl.flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    holder_locked.append(False)
                else:
                    holder_locked.append(True)
            finally:
                os.close(holder_fd)
            holder_done.set()
        original_unlink(path)

    monkeypatch.setattr(capture.os, "unlink", hold_unlink)
    try:
        capture._retain_logs(directory)
    finally:
        fcntl.flock(live_fd, fcntl.LOCK_UN)
        os.close(live_fd)
    assert unlink_started.is_set()
    assert holder_done.is_set()
    assert holder_locked == [False]
    assert not old.exists()
    assert live.exists()


def test_completed_log_retention_holds_at_most_one_fd(tmp_path: Path, monkeypatch) -> None:
    import zeta.tui.stderr_capture as capture

    directory = tmp_path / "logs"
    directory.mkdir()
    for index in range(250):
        path = directory / f"{index:03d}.log"
        with path.open("wb") as file:
            file.truncate(1024 * 1024)
        os.utime(path, (index + 1, index + 1))

    original_open = capture.os.open
    original_close = capture.os.close
    open_fds: set[int] = set()
    peak = 0

    def track_open(path, flags, mode=0o777):
        nonlocal peak
        fd = original_open(path, flags, mode)
        if str(path).endswith(".log"):
            open_fds.add(fd)
            peak = max(peak, len(open_fds))
        return fd

    def track_close(fd: int) -> None:
        open_fds.discard(fd)
        original_close(fd)

    monkeypatch.setattr(capture.os, "open", track_open)
    monkeypatch.setattr(capture.os, "close", track_close)
    capture._retain_logs(directory)
    assert peak == 1
    assert not open_fds


def test_retention_skips_replaced_path(tmp_path: Path, monkeypatch) -> None:
    import zeta.tui.stderr_capture as capture

    directory = tmp_path / "logs"
    directory.mkdir()
    stale = directory / ".stale.tmp"
    stale.write_bytes(b"stale")
    os.utime(stale, (1, 1))
    original_flock = capture.fcntl.flock
    replaced = False

    def replace_after_lock(fd: int, operation: int) -> None:
        nonlocal replaced
        original_flock(fd, operation)
        if operation == (fcntl.LOCK_EX | fcntl.LOCK_NB) and not replaced:
            replaced = True
            stale.unlink()
            stale.write_bytes(b"replacement")

    monkeypatch.setattr(capture.fcntl, "flock", replace_after_lock)
    capture._retain_logs(directory)
    assert stale.read_bytes() == b"replacement"


def test_concurrent_retention_does_not_push_fresh_log_out_of_primary_dir(
    tmp_path: Path, monkeypatch
) -> None:
    import zeta.tui.stderr_capture as capture

    directory = tmp_path / "logs"
    path = directory / "1-1.log"
    original_open = capture.os.open
    original_fstat = capture.os.fstat
    original_flock = capture.fcntl.flock
    retention = threading.Thread(target=capture._retain_logs, args=(directory,))
    retention_inside = threading.Event()
    owner_locked = threading.Event()

    def open_then_race_retention(target, flags, mode=0o777):
        fd = original_open(target, flags, mode)
        if flags & os.O_EXCL and not retention.is_alive():
            # another process's retention pass reaches the temp before its owner locks it
            retention.start()
            assert retention_inside.wait(10)
        return fd

    def pause_retention_on_temp(fd: int):
        result = original_fstat(fd)
        if threading.current_thread() is retention and not retention_inside.is_set():
            retention_inside.set()
            assert owner_locked.wait(10)
        return result

    def owner_flock(fd: int, operation: int) -> None:
        try:
            original_flock(fd, operation)
        finally:
            if threading.current_thread() is not retention:
                owner_locked.set()

    monkeypatch.setattr(capture.os, "open", open_then_race_retention)
    monkeypatch.setattr(capture.os, "fstat", pause_retention_on_temp)
    monkeypatch.setattr(capture.fcntl, "flock", owner_flock)
    fd = None
    try:
        try:
            fd = capture._open_capture(path)
        except OSError:
            pass
        assert list(directory.glob("*.log")) == [path]
    finally:
        owner_locked.set()
        retention.join(10)
        if fd is not None:
            os.close(fd)
    assert not retention.is_alive()


def test_twenty_processes_keep_private_complete_logs(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    code = """
import os, sys
from zeta.tui.stderr_capture import stderr_to_log
with stderr_to_log():
    os.write(2, (sys.argv[1] + "\\n").encode())
"""
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code, f"ZMARKER-{index:02d}"],
            env=_capture_env(home),
        )
        for index in range(20)
    ]
    assert [process.wait(timeout=SPAWN_DEADLINE_SECONDS) for process in processes] == [0] * 20
    logs = list((home / "logs" / "tui-stderr").glob("*.log"))
    assert len(logs) == 20
    contents = [path.read_text() for path in logs]
    for index in range(20):
        marker = f"ZMARKER-{index:02d}"
        assert sum(marker in content for content in contents) == 1
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in logs)
    assert (home / "logs" / "tui-stderr").stat().st_mode & 0o777 == 0o700


def test_capture_fails_cleanly_when_home_and_temp_logs_are_unavailable(
    tmp_path: Path,
) -> None:
    home = tmp_path / "zeta-home"
    (home / "logs").mkdir(parents=True)
    (home / "logs" / "tui-stderr").write_text("not a directory")
    fallback = tmp_path / "fallback"
    fallback.mkdir()
    (fallback / "zeta-tui-stderr").write_text("not a directory")
    sentinel = tmp_path / "writers-called"
    home.chmod(0o700)
    code = f"""
from pathlib import Path
from zeta.cli import main
from zeta.tui import bootstrap
bootstrap.AccountStore.migrate = lambda *args: Path({str(sentinel)!r}).write_text('called')
raise SystemExit(main._main(['--provider', 'ollama']))
"""
    terminal, stderr, returncode = _run_pty_python_with_stderr_pipe(
        code, _capture_env(home) | {"TMPDIR": str(fallback)}
    )
    lines = stderr.decode().splitlines()
    assert returncode == 1
    assert len(lines) == 1
    assert lines[0].startswith(
        "zeta: could not start TUI; stderr log unavailable: "
    )
    assert "Traceback" not in stderr.decode()
    assert b"zeta: could not start TUI" not in terminal
    assert not sentinel.exists()


def test_startup_retention_skips_locked_logs(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    logs = home / "logs" / "tui-stderr"
    logs.mkdir(parents=True)
    old = logs / "1-1.log"
    old.write_bytes(b"x" * (50 * 1024 * 1024))
    old.touch()
    code = """
import os
from zeta.tui.stderr_capture import stderr_to_log
with stderr_to_log():
    os.write(2, b'ZPRIVATE\\n')
"""
    terminal, returncode = _run_pty_python(code, _capture_env(home))
    assert returncode == 0
    assert b"ZPRIVATE" not in terminal
    assert old.exists()
    current = next(path for path in logs.glob("*.log") if path != old)
    assert current.stat().st_mode & 0o777 == 0o600


def test_restart_replacement_gets_terminal_stderr(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    replacement = tmp_path / "replacement.py"
    replacement.write_text("#!/usr/bin/env python3\nimport os; os.write(2, b'AFTER-EXEC\\n')")
    replacement.chmod(0o755)
    code = f"""
from zeta.cli.main import _exec_restart
from zeta.tui.stderr_capture import stderr_to_log
with stderr_to_log():
    _exec_restart({str(replacement)!r}, [], 'session')
"""
    terminal, returncode = _run_pty_python(code, _capture_env(home))

    assert returncode == 0
    assert b"AFTER-EXEC" in terminal


def test_restart_exec_failure_is_user_visible(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    code = """
from zeta.cli.main import _exec_restart
from zeta.tui.stderr_capture import stderr_to_log
with stderr_to_log():
    raise SystemExit(_exec_restart('/missing/zeta', [], 'session'))
"""
    terminal, returncode = _run_pty_python(code, _capture_env(home))

    assert returncode == 1
    assert b"restart failed: " in terminal
    assert b"resume manually: zeta --resume session" in terminal


def test_stderr_flood_does_not_block_event_loop(tmp_path: Path) -> None:
    code = "import os\nfrom zeta.tui.stderr_capture import stderr_to_log\nwith stderr_to_log():\n    os.write(2, b'x' * 1048576)"
    env = os.environ | {"ZETA_HOME": str(tmp_path / "zeta-home")}
    child = subprocess.run(
        [sys.executable, "-c", code], env=env, timeout=SPAWN_DEADLINE_SECONDS, check=False
    )
    assert child.returncode == 0
    logs = list((tmp_path / "zeta-home" / "logs" / "tui-stderr").glob("*.log"))
    assert len(logs) == 1
    assert logs[0].stat().st_size >= 1048576


def test_stray_stderr_never_reaches_the_terminal(tmp_path: Path) -> None:
    home = tmp_path / "zeta-home"
    env = os.environ.copy()
    for name in ("COLORTERM", "NO_COLOR", "TERM"):
        env.pop(name, None)
    env.update(
        ZETA_HOME=str(home),
        TERM="xterm-256color",
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(Path(__file__).parents[1]), env.get("PYTHONPATH")))
        ),
    )
    master_fd, slave_fd = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.support.noisy_tui", "--provider", "codex"],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)
    output = bytearray()
    try:
        read_pty_until(master_fd, b" \xe2\x80\xba ", process=process, output=output)
        start = len(output)
        # The backend makes all its noise before it streams this reply.
        os.write(master_fd, b"hello\r")
        read_pty_until(
            master_fd, b"scripted test backend", process=process, output=output, start=start
        )
        os.write(master_fd, b"\x03")
        os.write(master_fd, b"\x04")
        _drain_until_eof(master_fd, output)
        assert reap_process(process, timeout=10) == 0
    finally:
        if process.poll() is None:
            process.kill()
            reap_process(process, timeout=10)
        os.close(master_fd)

    terminal = output.decode("utf-8", "replace")
    # Check the user-visible terminal before checking that capture persisted the noise.
    for text in (*NOISE, "Traceback"):
        assert text not in terminal, f"terminal showed stray stderr: {text}"
    assert "resume with:" in terminal
    log = next((home / "logs" / "tui-stderr").glob("*.log")).read_text()
    assert [text for text in NOISE if text not in log] == []


def test_resume_override_rejection_reaches_the_terminal(tmp_path: Path, monkeypatch) -> None:
    import asyncio

    from tests.support.owned import owned_app
    from zeta.cli.main import build_parser
    from zeta.tui.bootstrap import create_app

    home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    async def stored_session() -> str:
        app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
        async with owned_app(app):
            return app.loop.store.session_id

    session_id = asyncio.run(stored_session())
    code = (
        "import sys; from zeta.cli.main import main; "
        f"sys.exit(main(['--resume', {session_id!r}, '--provider', 'claude']))"
    )
    output, returncode = _run_pty_python(code, _capture_env(home), timeout=30)
    assert b"session override rejected" in output, output
    assert b"'claude' (from --provider)" in output, output
    assert returncode == 1


def test_bootstrap_wait_notice_reaches_the_terminal_until_the_tui_owns_it(
    tmp_path: Path,
) -> None:
    home = tmp_path / "zeta-home"
    code = f"""
import os
from pathlib import Path
from zeta import storage_format
from zeta.tui.stderr_capture import run_tui_session, stderr_to_log
lock = os.open({str(tmp_path / "lock")!r}, os.O_RDWR | os.O_CREAT, 0o600)
with stderr_to_log():
    storage_format._say_waiting(lock, Path('/before-paint'))

    async def painted(_app, _args):
        storage_format._say_waiting(lock, Path('/after-paint'))
        return False, False

    run_tui_session(None, None, painted)
    storage_format._say_waiting(lock, Path('/after-exit'))
"""
    terminal, returncode = _run_pty_python(code, _capture_env(home))

    assert returncode == 0, terminal
    waiting = b"zeta: waiting for another zeta process to finish creating "
    assert waiting + b"/before-paint" in terminal, terminal
    assert waiting + b"/after-exit" in terminal, terminal
    # once the TUI owns the screen a raw line would corrupt it: it goes to the log
    assert b"/after-paint" not in terminal, terminal
    (log,) = (home / "logs" / "tui-stderr").glob("*.log")
    assert (waiting + b"/after-paint") in log.read_bytes()
