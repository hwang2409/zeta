"""Receiver write accounting, hard stop, and per-home auto-start admission."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.owned import hang_guard
from zeta.telemetry import OTLP_URL
from zeta.telemetry.receiver import autostart, process
from zeta.telemetry.receiver import write_guard as guard


def test_rolling_counter_window_and_inclusive_limit() -> None:
    rate = guard._Rate(100)
    assert rate.sample(0, 0, 9000) is None  # startup uses a baseline, not the process total
    assert rate.sample(0.25, 0.25, 9040) is None
    for tick in range(2, 240):
        at = tick * guard.INTERVAL
        assert rate.sample(at, at, 9040) is None
    assert rate.sample(60, 60, 9099) is None
    assert rate.sample(60.25, 60.25, 9099) is None
    assert rate.sample(60.5, 60.5, 9100) is None  # the first 40 bytes expired by the previous read
    assert rate.sample(60.75, 60.75, 9140) == ("write_budget_exceeded", 100)


@pytest.mark.parametrize(("delay", "retained"), [(0, 242), (0.125, 243)])
def test_rolling_history_keeps_only_one_baseline_at_or_before_cutoff(delay: float, retained: int) -> None:
    rate = guard._Rate(100)
    for tick in range(1000):
        at = tick * guard.INTERVAL
        assert rate.sample(at, at + delay, 9140) is None
        assert len(rate.samples) == min(tick + 1, retained)
        assert rate.samples[0].start == max(0, tick + 1 - retained) * guard.INTERVAL


@pytest.mark.parametrize(("first", "last"), [(0.25, 60.25), (0.20, 60.30)], ids=["aligned", "nonaligned"])
def test_bursts_less_than_a_window_apart_cannot_hide_between_samples(first: float, last: float) -> None:
    rate = guard._Rate(100)
    assert rate.sample(0, 0, 0) is None
    # The first burst arrived at 0.19s, the second at 60.05s.
    for tick in range(240):
        at = first + tick * guard.INTERVAL
        assert rate.sample(at, at, 99) is None
    assert rate.sample(last, last, 198) == ("write_budget_exceeded", 198)


@pytest.mark.parametrize(("final", "last_end", "expected"), [
    (False, 60.450, ("write_budget_exceeded", 198)),
    (True, 60.450, ("write_budget_exceeded", 198)),
    (True, 62.500, ("write_counter_unavailable", 0)),
], ids=["periodic", "final", "deadline"])
def test_delayed_native_return_preserves_unchecked_window(
    monkeypatch: pytest.MonkeyPatch, final: bool, last_end: float, expected: tuple[str, int],
) -> None:
    now = end = 0.0
    writes = [(0.100, 99), (60.050, 99)]

    def read() -> int:
        nonlocal now
        count = sum(size for at, size in writes if at <= now)
        now = end  # the counter has already captured its value before returning
        return count

    monkeypatch.setattr(guard, "time", SimpleNamespace(monotonic=lambda: now))
    watch = guard.WriteGuard(-1, limit=100, counter=read)

    def sample(start: float, returned: float, *, baseline: bool = False, final: bool = False) -> bool:
        nonlocal now, end
        now, end = start, returned
        return watch._sample(baseline=baseline, final=final)

    assert sample(0, 0, baseline=True)
    for tick in range(240):
        at = 0.125 + tick * guard.INTERVAL
        assert sample(at, at)
    assert sample(60.000, 60.200)
    # Both writes fit in (0.075, 60.075], but the read at 60.000 saw only one.
    assert sum(size for at, size in writes if 0.075 < at <= 60.075) == 198
    sample(60.450, last_end, final=final)
    assert (watch._trip[:2] if watch._trip else None, watch._sampled_final.is_set()) == (expected, False)


def test_jitter_and_transient_counter_errors_preserve_unchecked_windows() -> None:
    rate = guard._Rate(100)
    assert rate.sample(0, 0, 0) is None
    for tick in range(1, 240):
        at = tick * guard.INTERVAL
        assert rate.sample(at, at, 99) is None
    assert rate.sample(60.125, 60.125, 99) is None
    assert rate.sample(60.375, 60.375, None) is None
    assert rate.sample(60.625, 60.625, None) is None

    # Bursts at 0.20s and 60.15s fit in a window ending at 60.16s, between
    # the last success and the first error. A late second burst at 60.86s
    # would not fit, but gives the same readings, so stop conservatively.
    assert rate.sample(60.875, 60.875, 198) == ("write_budget_exceeded", 198)


def test_counter_failure_preserves_history_and_fails_closed() -> None:
    rate = guard._Rate(100)
    assert rate.sample(0, 0, None) == ("write_counter_unavailable", 0)
    assert rate.sample(1, 1, 500) is None
    assert rate.sample(1.25, 1.25, None) is None
    assert rate.sample(1.375, 1.50, 600) == ("write_budget_exceeded", 100)
    assert rate.sample(2, 2, 599) == ("write_counter_unavailable", 0)
    assert rate.sample(2.25, 2.25, 1 << 64) == ("write_counter_unavailable", 0)
    assert rate.sample(3.25, 3.49, None) is None
    assert rate.sample(3.49, 3.50, None) == ("write_counter_unavailable", 0)


def _home(home: Path) -> Path:
    home.mkdir()
    (home / "settings.toml").write_text(f'[otel]\nendpoint = "{OTLP_URL}"\n')
    directory = home / "telemetry"
    directory.mkdir(mode=0o700)
    return directory


@pytest.mark.platform
@pytest.mark.parametrize("artifact", ["symlink", "hardlink", "fifo", "malformed", "oversized", "unknown"])
def test_unsafe_records_fail_closed_without_mutation(tmp_path: Path, artifact: str) -> None:
    home = tmp_path / "home"
    directory = _home(home)
    marker = directory / guard.MARKER
    target = tmp_path / "untouched"
    target.write_bytes(b"unchanged")
    target.chmod(0o600)
    if artifact == "symlink":
        marker.symlink_to(target)
    elif artifact == "hardlink":
        os.link(target, marker)
    elif artifact == "fifo":
        os.mkfifo(marker, 0o600)
    else:
        marker.write_bytes({"malformed": b"{", "oversized": b" " * 513, "unknown": b'{"v":2,"state":"armed"}'}[artifact])
        marker.chmod(0o600)
    before = marker.lstat()
    assert "inspect permissions" in (guard.blocked_detail(directory) or "")
    with guard.open_directory(directory) as fd, pytest.raises(OSError, match="receiver write-stop record"):
        guard.WriteGuard(fd).admission_error(auto=False)
    after = marker.lstat()
    assert (after.st_ino, after.st_mode, after.st_mtime_ns) == (before.st_ino, before.st_mode, before.st_mtime_ns)
    assert target.read_bytes() == b"unchanged"


def test_cooldown_is_shared_by_supervisors_and_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    directory = _home(home)
    with guard.open_directory(directory) as fd:
        # test-contract: durability seed a measured cooldown without writing GiBs
        guard._write(fd, guard._stop_record("write_budget_exceeded", guard.LIMIT, guard.LIMIT))
    starters = [autostart.supervisor_for(home, OTLP_URL) for _ in range(2)]
    # test-contract: seam both launch paths must distinguish a cooldown from a failed launch
    monkeypatch.setattr(autostart, "_launch", lambda _: pytest.fail("cooldown allowed a launch"))
    monkeypatch.setattr(autostart, "retire_receiver", lambda *_: pytest.fail("cooldown allowed retirement"))
    for starter in starters:
        assert starter._launch_once() is autostart._Launch.BLOCKED
        assert starter._replace() is autostart._Launch.BLOCKED
        assert not starter._check_version({"home_id": starter.home_id})
        # test-contract: seam blocking the replacement must not consume the relaunch allowance
        assert starter.home_id not in autostart._replaced_homes
        assert starter.snapshot().state == "error"
        assert "write_budget_exceeded" in starter.snapshot().error
    monkeypatch.setattr(process, "running_health", lambda *_: None)
    assert process.home_health(home) == starters[0].snapshot()
    assert guard.blocked_detail(tmp_path / "another" / "telemetry") is None


def test_only_lock_owner_converts_stale_arm_and_expiry_is_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _home(tmp_path / "home")
    marker = directory / guard.MARKER
    monkeypatch.setattr(guard.time, "time", lambda: 1000)
    with guard.open_directory(directory) as fd:
        guard._write(fd, {"v": 1, "state": "armed"})
        assert guard.blocked_detail(directory) is None
        watch = guard.WriteGuard(fd)
        detail = watch.admission_error(auto=True)
        assert detail is not None and detail.startswith("unclean_receiver_stop")
        assert watch.admission_error(auto=False) is None
        record = marker.read_bytes()
        assert guard.blocked_detail(directory) == detail
        monkeypatch.setattr(guard.time, "time", lambda: 999)
        assert guard.blocked_detail(directory) == detail
        monkeypatch.setattr(guard.time, "time", lambda: 1900)
        assert watch.admission_error(auto=True) is None
        assert marker.read_bytes() == record


# Real receiver ownership and actual Writer.start call site, but bounded disk writes
# instead of a migration. Never use the shared port, real home or a production knob.
_RUN = """
import os, socket, sys, threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from zeta.telemetry.receiver import process, write_guard
from zeta.telemetry.receiver.store import Writer
home, mode = Path(sys.argv[1]), sys.argv[2]
if mode == 'retry':
    def no_bind(*args, **kwargs):
        raise AssertionError('auto admission reached bind')
    process.socket.create_server = no_bind
    sys.exit(process.run_receiver(home, idle_exit=True))
write_guard.WriteGuard = partial(write_guard.WriteGuard, limit=2 * 2**20)
if mode == 'wedged-marker':
    write = write_guard._write
    def stall(fd, record):
        if record['state'] == 'cooldown':
            print('marker write wedged', flush=True)
            threading.Event().wait(30)
            raise AssertionError('hard exit did not interrupt marker I/O')
        write(fd, record)
    write_guard._write = stall
if mode == 'no-counter':
    def unavailable():
        raise OSError('native counter unavailable')
    write_guard._native_counter = unavailable

def startup(self):
    assert mode != 'no-counter', 'Writer started without a native baseline'
    with (home / 'synthetic').open('wb') as file:
        for _ in range(4):
            file.write(os.urandom(2**20))
        file.flush()
        os.fsync(file.fileno())
    print('startup write complete', flush=True)
    threading.Event().wait(30)
    raise AssertionError('hard exit did not stop a blocked Writer.start')

Writer.start = startup
with socket.create_server(('127.0.0.1', 0)) as listener:
    sys.exit(process.run_receiver(home, listener=listener))
"""


@pytest.mark.platform
@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="requires native process I/O accounting")
@pytest.mark.parametrize("mode", ["native", "wedged-marker", "no-counter"])
def test_hard_stop_during_writer_start_and_refusal_before_bind(tmp_path: Path, mode: str) -> None:
    pytest.importorskip("uvicorn")
    pytest.importorskip("starlette")
    home = tmp_path / "home"
    directory = _home(home)
    db = directory / "telemetry.sqlite3"
    db.write_bytes(b"must not be migrated")
    before = db.stat()
    env = {**os.environ, "ZETA_HOME": str(home)}
    started = time.monotonic()
    stopped = subprocess.run([sys.executable, "-c", _RUN, str(home), mode], env=env, capture_output=True, check=False, timeout=hang_guard(20))
    assert stopped.returncode == guard.EXIT_CODE, stopped
    elapsed = time.monotonic() - started
    marker = directory / guard.MARKER
    if mode == "wedged-marker":
        assert b"marker write wedged" in stopped.stdout
        # test-contract: latency the independent deadline fired rather than returning from marker I/O
        assert elapsed >= guard.HARD_TIMEOUT
        assert json.loads(marker.read_bytes())["state"] == "armed"
        reason = "unclean_receiver_stop"
    elif mode == "no-counter":
        assert not (home / "synthetic").exists()
        reason = "write_counter_unavailable"
    else:
        record = json.loads(marker.read_bytes())
        assert record["limit"] == 2 * 2**20
        assert record["bytes"] >= record["limit"]
        reason = "write_budget_exceeded"
        assert reason.encode() in stopped.stderr
    for _ in range(2):
        retry = subprocess.run([sys.executable, "-c", _RUN, str(home), "retry"], env=env, capture_output=True, check=False, timeout=hang_guard(10))
        assert retry.returncode == guard.EXIT_CODE, retry
        assert reason.encode() in retry.stderr
        assert json.loads(marker.read_bytes())["reason"] == reason
        assert db.stat() == before
        assert sorted(p.name for p in directory.glob("telemetry.sqlite3*")) == [db.name]
    assert db.read_bytes() == b"must not be migrated"


_STALL = """
import os, socket, sys, threading
from pathlib import Path
from types import SimpleNamespace
from zeta.telemetry.receiver import process, write_guard

home, phase, marker_stalls = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == 'True'
write_guard.COUNTER_TIMEOUT = 0.25
write_guard.HARD_TIMEOUT = 0.5
write_guard.INTERVAL = {'final': 10, 'final-error': 10, 'idle': 0.6}.get(phase, 0.1)
second_read = threading.Event()

def stall():
    print('counter stalled', flush=True)
    threading.Event().wait(2)
    os._exit(91)  # fixture escape, never the expected stop

def load():
    if phase == 'load':
        stall()
    calls = 0
    def read():
        nonlocal calls
        calls += 1
        if phase == 'idle':
            if calls == 2:
                second_read.set()
        elif calls > 1 or phase == 'baseline':
            if phase == 'final-error':
                print('final counter error', flush=True)
                raise OSError('injected final read error')
            stall()
        return 0
    return read

write_guard._native_counter = load
if marker_stalls:
    write = write_guard._write
    def publish(fd, record):
        if record['state'] == 'cooldown':
            print('counter fault marker stalled', flush=True)
            threading.Event().wait(2)
            os._exit(92)
        write(fd, record)
    write_guard._write = publish

def serve(*args):
    print('entered serve', flush=True)
    if phase == 'periodic':
        threading.Event().wait(3)
        os._exit(93)
    if phase == 'idle':
        assert second_read.wait(3), 'scheduled sample never ran'
    return 0, True, None

process._serve = serve
with socket.create_server(('127.0.0.1', 0)) as listener:
    sys.exit(process.run_receiver(home, listener=listener))
"""


@pytest.mark.platform
@pytest.mark.parametrize(("phase", "marker_stalls"), [("load", False), ("baseline", False), ("periodic", False), ("final", False), ("baseline", True)])
def test_stalled_counter_cannot_hold_receiver_ownership(tmp_path: Path, phase: str, marker_stalls: bool) -> None:
    pytest.importorskip("uvicorn")
    pytest.importorskip("starlette")
    home = tmp_path / "home"
    directory = _home(home)
    stopped = subprocess.run([sys.executable, "-c", _STALL, str(home), phase, str(marker_stalls)],
                             capture_output=True, check=False, timeout=hang_guard(10))
    assert b"counter stalled" in stopped.stdout
    assert stopped.returncode == guard.EXIT_CODE, f"{phase} stall outlived the watchdog: {stopped!r}"
    assert (b"entered serve" in stopped.stdout) == (phase in {"periodic", "final"})
    record = json.loads((directory / guard.MARKER).read_bytes())
    if marker_stalls:
        assert b"counter fault marker stalled" in stopped.stdout
        assert record["state"] == "armed"
    else:
        assert record["reason"] == "write_counter_unavailable"


@pytest.mark.platform
def test_failed_final_sample_keeps_receiver_cooldown(tmp_path: Path) -> None:
    pytest.importorskip("uvicorn")
    pytest.importorskip("starlette")
    home = tmp_path / "home"
    directory = _home(home)
    stopped = subprocess.run([sys.executable, "-c", _STALL, str(home), "final-error", "False"],
                             capture_output=True, check=False, timeout=hang_guard(10))
    assert b"entered serve" in stopped.stdout and b"final counter error" in stopped.stdout
    assert stopped.returncode == guard.EXIT_CODE, stopped
    assert json.loads((directory / guard.MARKER).read_bytes())["reason"] == "write_counter_unavailable"


@pytest.mark.platform
def test_waiting_for_a_scheduled_sample_is_not_a_counter_stall(tmp_path: Path) -> None:
    pytest.importorskip("uvicorn")
    pytest.importorskip("starlette")
    home = tmp_path / "home"
    directory = _home(home)
    stopped = subprocess.run([sys.executable, "-c", _STALL, str(home), "idle", "False"],
                             capture_output=True, check=False, timeout=hang_guard(10))
    assert stopped.returncode == 0, stopped
    assert not (directory / guard.MARKER).exists()


_TEARDOWN = """
import errno, os, signal, socket, sys
from pathlib import Path
from types import SimpleNamespace
from zeta.telemetry.receiver import process
from zeta.telemetry.receiver.capture import CaptureServer
from zeta.telemetry.receiver.store import Writer

home, phase = Path(sys.argv[1]), sys.argv[2]
start = Writer.start
close = Writer.close

def startup(self):
    start(self)
    if phase == 'writer-failure':
        raise OSError('synthetic writer startup failure after opening SQLite')
    if phase == 'startup-signal':
        os.kill(os.getpid(), signal.SIGTERM)

def shutdown(self):
    close(self)
    if self.stopped:
        print('writer closed', flush=True)

Writer.start = startup
Writer.close = shutdown
if phase == 'capture-bind-failure':
    def fail_bind(self):
        print('capture bind failed after worker startup', flush=True)
        raise OSError(errno.EADDRINUSE, 'synthetic capture bind failure')
    CaptureServer._bind_socket = fail_bind
    process.IDLE_EXIT_SECONDS = 0
with socket.create_server(('127.0.0.1', 0)) as listener:
    sys.exit(process.run_receiver(home, idle_exit=phase == 'capture-bind-failure', listener=listener))
"""


@pytest.mark.platform
@pytest.mark.parametrize(("phase", "status"), [("writer-failure", 3), ("capture-bind-failure", 0), ("startup-signal", -signal.SIGTERM)])
def test_receiver_disarms_after_verified_teardown(tmp_path: Path, phase: str, status: int) -> None:
    pytest.importorskip("uvicorn")
    pytest.importorskip("starlette")
    home = tmp_path / "home"
    directory = _home(home)
    stopped = subprocess.run([sys.executable, "-c", _TEARDOWN, str(home), phase],
                             capture_output=True, check=False, timeout=hang_guard(15))
    if phase == "capture-bind-failure":
        assert b"capture bind failed after worker startup" in stopped.stdout
    assert b"writer closed" in stopped.stdout
    assert stopped.returncode == status, f"{phase} replaced the receiver result after clean teardown: {stopped!r}"
    assert not (directory / guard.MARKER).exists(), "a verified stop must not leave a cooldown"
