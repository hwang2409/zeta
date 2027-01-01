"""Built-in receiver auto-start: real receiver processes, the receiver lock, and non-blocking status."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("opentelemetry.sdk")
pytest.importorskip("starlette")

from tests.support.owned import hang_guard
from tests.support.serve_close import close_serve
from tests.telemetry.test_serve_propagation import (  # noqa: F401 - traced is a fixture
    Wire,
    _server,
    traced,
)
from zeta.telemetry import OTLP_URL, ReceiverState, Telemetry
from zeta.telemetry.health import live_view
from zeta.telemetry.receiver import autostart, paths, process
from zeta.telemetry.receiver.process import receiver_ready
from zeta.telemetry.spool import CAPTURE_PROTOCOL


class Checks:
    """Wake the test after each of the supervisors' health checks, which run on their own threads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, health: Callable[[], dict | None] = autostart._health) -> None:
        self._changed = threading.Condition()
        self._health = health
        monkeypatch.setattr(autostart, "POLL_SECONDS", 0.1)
        # test-contract: seam the health check is where the supervisor observes the receiver process
        monkeypatch.setattr(autostart, "_health", self._check)

    def _check(self) -> dict | None:
        try:
            return self._health()
        finally:
            with self._changed:
                self._changed.notify_all()

    def until(self, condition: Callable[[], bool], what: str) -> None:
        with self._changed:
            assert self._changed.wait_for(condition, timeout=30), what


class Launches:
    """Run the real ``_launch`` but send each receiver's output to a file the test can read."""

    def __init__(self, directory: Path, barrier: threading.Barrier | None = None) -> None:
        self.directory, self.barrier = directory, barrier
        self.children: list[tuple[subprocess.Popen, Path]] = []
        self.options: list[dict] = []
        self._popen = subprocess.Popen
        self._lock = threading.Lock()

    def __call__(self, command: list[str], **options: object) -> subprocess.Popen:
        if self.barrier is not None:
            self.barrier.wait(timeout=20)  # both starters launch together, before either sees a receiver
        with self._lock:
            self.options.append({**options, "command": command})
            output = self.directory / f"receiver-{len(self.children)}.log"
            with output.open("wb") as file:
                child = self._popen(command, **{**options, "stdout": file, "stderr": file})
            self.children.append((child, output))
        return child

    def alive(self) -> list[subprocess.Popen]:
        return [child for child, _ in self.children if child.poll() is None]

    def close(self) -> None:
        for child, _ in self.children:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)


@pytest.mark.platform
def test_first_start_waits_for_owner_to_publish_home_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "telemetry"
    home_id = "a" * 32

    def publish(seconds: float) -> None:
        assert seconds > 0
        (directory / "home-id").write_text(home_id)

    monkeypatch.setattr(autostart.time, "sleep", publish)
    with process.receiver_lock(directory, create_directory=True):
        try:
            starter = autostart.supervisor_for(tmp_path, OTLP_URL)
        except autostart.TelemetryError as exc:
            pytest.fail(f"concurrent first start failed before home-id was published: {exc}")
    assert starter is not None and starter.home_id == home_id


@pytest.mark.platform
def test_receiver_io_failure_after_acquisition_is_not_contention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    (tmp_path / "settings.toml").write_text(f'[otel]\nendpoint = "{OTLP_URL}"\n')

    def fail(*args) -> str:
        raise BlockingIOError("injected receiver I/O failure")

    # an unclean exit after the write guard arms is the guard's stop, so fail before it arms
    # test-contract: seam inject a transient I/O failure after receiver lock acquisition
    monkeypatch.setattr(process, "_home_id", fail)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        assert process.run_receiver(tmp_path, listener=listener) == 1
    assert capsys.readouterr().err == "zeta otel receiver: injected receiver I/O failure\n"


def test_concurrent_starters_produce_one_receiver(tmp_path: Path, builtin_port: None, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text(f'[otel]\nendpoint = "{OTLP_URL}"\n')
    launches = Launches(tmp_path, threading.Barrier(2))
    monkeypatch.setattr(autostart, "Popen", launches)
    checks = Checks(monkeypatch)
    starters = [autostart.supervisor_for(home, OTLP_URL), autostart.supervisor_for(home, OTLP_URL)]
    try:
        for starter in starters:
            starter.start()
        checks.until(lambda: all(starter.snapshot().state == "ready" for starter in starters), "both starters see the receiver")
        checks.until(lambda: len(launches.alive()) == 1, "the losing launch exits")

        assert len(launches.children) == 2
        assert len(launches.alive()) == 1, "two receivers are running"
        (loser_output,) = [output.read_text() for child, output in launches.children if child.poll() is not None]
        assert "cannot listen" not in loser_output, f"the loser got past the receiver lock: {loser_output!r}"
        assert "already running at http://127.0.0.1:4323" in loser_output or "another owner holds" in loser_output, loser_output
        assert all(options["start_new_session"] is True and options["stdin"] == subprocess.DEVNULL for options in launches.options)
        assert all(options["command"][-3:] == ["otel", "receiver", "--idle-exit"] for options in launches.options)
        assert receiver_ready(home)
    finally:
        for starter in starters:
            starter.stop()
        launches.close()


def test_a_crashed_receiver_pauses_autostart(tmp_path: Path, builtin_port: None, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text(f'[otel]\nendpoint = "{OTLP_URL}"\n')
    launches = Launches(tmp_path)
    monkeypatch.setattr(autostart, "Popen", launches)
    checks = Checks(monkeypatch)
    supervisor = autostart.supervisor_for(home, OTLP_URL)
    try:
        supervisor.start()
        checks.until(lambda: supervisor.snapshot().state == "ready", "the first receiver starts")
        (first,) = launches.alive()
        assert os.getsid(first.pid) == first.pid, "the receiver shares the starter's session and dies with its terminal"

        first.send_signal(signal.SIGKILL)  # a crash: no cleanup runs, the lock file stays behind
        first.wait(timeout=10)
        assert (home / "telemetry" / "receiver.lock").exists()

        def decided() -> bool:
            snapshot = supervisor.snapshot()
            return "unclean_receiver_stop" in (snapshot.error or "") or (
                len(launches.children) == 2 and snapshot.state == "ready" and bool(launches.alive())
            )

        checks.until(decided, "stale lock was inspected")
        assert "unclean_receiver_stop" in (supervisor.snapshot().error or ""), "a crash must pause auto-start, not start another writer"
        assert not receiver_ready(home)
        probe, _ = launches.children[1]
        probe.wait(timeout=hang_guard())  # cooldown can be visible before the rejecting process exits
        assert not launches.alive()
        assert len(launches.children) == 2  # just one launch to inspect the stale arm under the lock
        marker = home / "telemetry" / "receiver-write-stop.json"
        assert json.loads(marker.read_bytes())["reason"] == "unclean_receiver_stop"
        command = launches.options[0]["command"]
        options = {key: value for key, value in launches.options[0].items() if key != "command"}
        manual = launches(command[:-1], **options)  # no --idle-exit: the foreground CLI may recover
        checks.until(lambda: supervisor.snapshot().state == "ready", "manual recovery over cooldown")
        assert manual.poll() is None
    finally:
        supervisor.stop()
        launches.close()
    assert not marker.exists(), "a clean SIGTERM must disarm before the receiver releases ownership"


def test_a_receiver_that_starts_slower_than_the_startup_deadline_is_not_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    children: list[subprocess.Popen] = []
    popen = subprocess.Popen
    started: list[float] = []

    def launch(command: list[str], **options: object) -> subprocess.Popen:
        started.append(time.monotonic())
        child = popen([sys.executable, "-c", "import time; time.sleep(60)"], **options)  # alive, not yet serving
        children.append(child)
        return child

    monkeypatch.setattr(autostart, "Popen", launch)
    # test-contract: seam a short deadline stands in for a loaded machine where startup takes longer than 15 s
    monkeypatch.setattr(autostart, "STARTUP_SECONDS", 0.2)
    serving = threading.Event()
    late_checks: list[float] = []

    def health() -> dict | None:
        if started and time.monotonic() >= started[0] + autostart.STARTUP_SECONDS:
            late_checks.append(time.monotonic())
        return {"home_id": supervisor.home_id, "capture_protocol": CAPTURE_PROTOCOL} if serving.is_set() else None

    checks = Checks(monkeypatch, health=health)
    supervisor = autostart.supervisor_for(home, OTLP_URL)
    try:
        supervisor.start()
        checks.until(lambda: len(late_checks) >= 3, "the supervisor keeps checking past the startup deadline")
        serving.set()  # the slow receiver answers at last
        checks.until(lambda: supervisor.snapshot().state == "ready", "the slow receiver is seen")

        assert len(children) == 1, "a receiver that was still starting was killed and launched again"
        assert children[0].poll() is None, "the starting receiver was killed"
    finally:
        supervisor.stop()
        for child in children:
            child.kill()
            child.wait(timeout=hang_guard())


def _receiver_stand_in(script: str, children: list[subprocess.Popen]) -> Callable[..., subprocess.Popen]:
    """A launch that runs ``script`` with the real launch options: alive, holding no port, never serving."""
    popen = subprocess.Popen

    def launch(command: list[str], **options: object) -> subprocess.Popen:
        child = popen([sys.executable, "-c", script], **options)
        children.append(child)
        return child

    return launch


def test_a_receiver_start_that_makes_no_progress_is_killed_and_launched_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    children: list[subprocess.Popen] = []
    monkeypatch.setattr(autostart, "Popen", _receiver_stand_in("import time; time.sleep(60)", children))  # hung before serving
    # test-contract: seam a short stall window stands in for ten minutes without progress
    monkeypatch.setattr(autostart, "STARTUP_STALL_SECONDS", 0.5, raising=False)  # absent before ZETA-607
    checks = Checks(monkeypatch, health=lambda: None)
    supervisor = autostart.supervisor_for(home, OTLP_URL)
    try:
        supervisor.start()
        checks.until(lambda: len(children) >= 2, "the hung receiver is killed and launched again")

        assert children[0].wait(timeout=hang_guard()) == -signal.SIGKILL, "the hung receiver was not killed"
    finally:
        supervisor.stop()
        for child in children:
            child.kill()
            child.wait(timeout=hang_guard())


def test_a_receiver_start_that_keeps_progressing_is_never_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    marker = home / "telemetry" / "receiver-startup"
    children: list[subprocess.Popen] = []
    touching = f"import pathlib, time\nwhile True:\n    pathlib.Path({str(marker)!r}).touch(); time.sleep(0.4)"
    monkeypatch.setattr(autostart, "Popen", _receiver_stand_in(touching, children))  # a long migration
    # test-contract: seam a short stall window; the start below runs four windows long. The stand-in touches
    # slower than the 0.2 s poll, like the real writer, so most polls see no change and the stall clock must reset.
    monkeypatch.setattr(autostart, "STARTUP_STALL_SECONDS", 1.5, raising=False)  # absent before ZETA-607
    serving = threading.Event()
    late_checks: list[ReceiverState] = []

    def health() -> dict | None:
        if children and time.monotonic() >= started + 4 * autostart.STARTUP_STALL_SECONDS:
            late_checks.append(supervisor.snapshot())
        return {"home_id": supervisor.home_id, "capture_protocol": CAPTURE_PROTOCOL} if serving.is_set() else None

    checks = Checks(monkeypatch, health=health)
    supervisor = autostart.supervisor_for(home, OTLP_URL)
    started = time.monotonic()
    try:
        supervisor.start()
        checks.until(lambda: len(late_checks) >= 3, "the start runs four stall windows")
        serving.set()  # the migration ends and the receiver answers
        checks.until(lambda: supervisor.snapshot().state == "ready", "the slow receiver is seen")

        assert len(children) == 1, "a receiver that kept progressing was killed and launched again"
        assert children[0].poll() is None, "the progressing receiver was killed"
        assert late_checks[2].state == "starting"
        assert re.fullmatch(r"for \d+s, last progress \d+s ago", late_checks[2].error or ""), late_checks[2].error
    finally:
        supervisor.stop()
        for child in children:
            child.kill()
            child.wait(timeout=hang_guard())


def test_one_long_startup_statement_moves_the_progress_mark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "receiver-startup"
    marker.touch()
    os.utime(marker, ns=(0, 0))
    # test-contract: seam every handler call may touch, so one fast statement shows it
    monkeypatch.setattr(paths, "PROGRESS_TOUCH_SECONDS", 0.0)
    progress = paths.StartupProgress(marker)
    connection = sqlite3.connect(":memory:")
    try:
        progress.watch(connection)
        rows = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 100000) SELECT count(*) FROM n"
        assert connection.execute(rows).fetchone() == (100000,)

        assert marker.stat().st_mtime_ns > 0, "a long statement did not touch the progress mark"
        progress.close()
        assert not marker.exists(), "the progress mark outlived startup"
    finally:
        connection.close()


def test_stop_waits_for_the_in_flight_health_check_and_launches_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[Path] = []
    # test-contract: seam a launch after stop would start a real process; the test records that none happens
    monkeypatch.setattr(autostart, "_launch", launched.append)
    with socket.create_server(("127.0.0.1", 0)) as silent:  # accepts the health request and never answers it
        # test-contract: seam the health check targets this silent port instead of the shared built-in one
        monkeypatch.setattr(autostart, "PORT", silent.getsockname()[1])
        supervisor = autostart.ReceiverSupervisor(tmp_path, "ab" * 16)
        supervisor.start()
        silent.settimeout(10)
        connection, _ = silent.accept()  # the supervisor's first health check is now in flight
        with connection:
            supervisor.stop()

            assert not supervisor._thread.is_alive(), "stop returned while the supervisor thread still ran"
            assert launched == [], "the supervisor launched a receiver after stop"


@pytest.mark.parametrize("endpoint", [
    "http://127.0.0.1:4318/v1/traces",
    "http://127.0.0.2:4323/v1/traces",
    "http://[::1]:4323/v1/traces",
    "https://127.0.0.1:4323/v1/traces",
    "http://127.0.0.1:4323/v1/traces/",
])
def test_an_external_endpoint_never_starts_a_receiver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    launched: list[Path] = []
    # test-contract: seam a launch would start a real process; the test only needs to see that none starts
    monkeypatch.setattr(autostart, "_launch", launched.append)
    instance = Telemetry.configure(endpoint, tmp_path)
    try:
        assert instance.receiver() is None, f"{endpoint} supervises the built-in receiver"
        assert not [thread for thread in threading.enumerate() if thread.name == "zeta-otel-receiver"]
        assert launched == []
    finally:
        instance.shutdown()


def test_status_reads_never_check_health_on_the_caller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home_id = "ab" * 16
    (tmp_path / "telemetry").mkdir()
    (tmp_path / "telemetry" / "home-id").write_text(home_id + "\n")
    callers: list[int] = []

    def health(host: str, port: int) -> dict:
        callers.append(threading.get_ident())
        return {"home_id": home_id, "capture_protocol": CAPTURE_PROTOCOL}

    # test-contract: seam the /health request is the I/O a status read must never do
    monkeypatch.setattr(process, "running_health", health)
    # test-contract: seam a ready receiver is never launched again
    monkeypatch.setattr(autostart, "_launch", lambda home: pytest.fail("a ready receiver was launched again"))
    checks = Checks(monkeypatch)
    instance = Telemetry.configure(OTLP_URL, tmp_path)
    try:
        checks.until(lambda: instance.receiver().state == "ready", "the supervisor sees the receiver")
        reads = [instance.receiver(), live_view(instance), instance.receiver()]

        assert threading.get_ident() not in callers, "a status read checked health on the caller's thread"
        assert reads[1]["receiver"] == "ready"
        assert reads[1]["health"]["receiver"] is None  # old receiver, no health extension
        assert reads[1]["health"]["exporter"]["version"]
    finally:
        instance.shutdown()


class _Fixed:
    def __init__(self, state: ReceiverState) -> None:
        self.state = state

    def snapshot(self) -> ReceiverState:
        return self.state

    def stop(self) -> None:
        pass


@pytest.mark.asyncio
async def test_serve_status_and_telemetry_status_show_the_same_receiver(tmp_path: Path, traced, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    configured, _memory = traced
    (tmp_path / "settings.toml").write_text(f'[otel]\nendpoint = "{OTLP_URL}"\n')
    telemetry = Telemetry(configured._implementation, _Fixed(ReceiverState("starting")))
    configured._implementation._cell.publish("export_unavailable")
    server = _server(tmp_path, "websocket", telemetry, monkeypatch)
    wire = Wire(server, "websocket")
    await wire.open()
    try:
        await wire.rpc("hello", "hello", {"protocol_version": "1.2", "features": ["telemetry_read_v1"]})
        status = json.loads(await wire.rpc("status", "status"))["result"]
        read = json.loads(await wire.rpc("telemetry", "telemetry_status"))["result"]
    finally:
        await close_serve(server, wire.writer)

    assert status["telemetry"]["receiver"] == read["receiver"] == "starting"
    assert status["telemetry"]["last_export"] == read["last_export"] == "error"
    assert status["telemetry"]["last_export_ns"] == read["last_export_ns"]
    assert isinstance(read["last_export_ns"], int)
    assert read["endpoint"] == "builtin"
    exporter = read["health"]["exporter"]
    assert exporter["process_generation"] == status["telemetry"]["health"]["exporter"]["process_generation"]
    assert 0 <= exporter["queue_depth"] <= 2048
    assert exporter["queue_byte_high_water"] is None
    assert exporter["version"]
    assert read["health"]["receiver"] is None


_STALE = {"pid": 4000, "kind": "session_sync", "producer_protocol": 0, "first_seen_ns": 7, "unsent": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize(("state", "version"), [
    ("error", {"state": "receiver_version_mismatch", "action": "stop_receiver", "receiver_protocol": 0}),
    ("error", {"state": "receiver_version_mismatch", "action": "wait_idle", "receiver_protocol": 0}),
    ("error", {"state": "receiver_version_mismatch", "action": "restart_session", "receiver_protocol": 2,
               "relaunched": True}),
    ("starting", {"state": "replacing", "action": None, "receiver_protocol": 0}),
    ("ready", {"state": "compatible", "action": None, "receiver_protocol": CAPTURE_PROTOCOL,
               "stale_producers": [_STALE]}),
])
async def test_serve_shows_the_receiver_version(tmp_path: Path, traced, monkeypatch: pytest.MonkeyPatch, state: str, version: dict) -> None:  # noqa: F811
    from tests.support.serve_contract import validate_reply
    from zeta.telemetry.receiver import store
    from zeta.telemetry.receiver.paths import database_path

    configured, _memory = traced
    (tmp_path / "settings.toml").write_text(f'[otel]\nendpoint = "{OTLP_URL}"\n')
    (tmp_path / "telemetry").mkdir(mode=0o700)
    writer = store.Writer(database_path(tmp_path))
    writer.start()
    writer.close()
    full = {"producer_protocol": CAPTURE_PROTOCOL, "relaunched": False, "stale_producers": [],
            "stale_producers_omitted": 0, **version}
    error = "receiver_version_mismatch" if state == "error" else None
    telemetry = Telemetry(configured._implementation, _Fixed(ReceiverState(state, error, version=full)))
    server = _server(tmp_path, "websocket", telemetry, monkeypatch)
    wire = Wire(server, "websocket")
    await wire.open()
    replies = {}
    try:
        await wire.rpc("hello", "hello", {"protocol_version": "1.2", "features": ["telemetry_read_v1"]})
        for method in ("status", "telemetry_status", "telemetry_overview"):
            replies[method] = json.loads(await wire.rpc(method, method))
    finally:
        await close_serve(server, wire.writer)

    for method, reply in replies.items():
        validate_reply(method, {}, reply)
    assert replies["status"]["result"]["telemetry"]["receiver_version"] == full
    assert replies["telemetry_status"]["result"]["receiver_version"] == full
    assert replies["telemetry_status"]["result"]["receiver"] == state
    assert replies["telemetry_overview"]["result"]["status"]["receiver_version"] == full


def test_a_foreign_home_receiver_is_reported_and_gets_no_spans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry.exporter.otlp.proto.http import trace_exporter
    from opentelemetry.sdk.trace.export import SpanExportResult

    sent: list[object] = []

    class Recorder:
        def __init__(self, **_options: object) -> None:
            pass

        def export(self, spans: object) -> SpanExportResult:
            sent.append(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            pass

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", Recorder)
    # test-contract: seam a launch would start a real process; none may start while another home holds the port
    monkeypatch.setattr(autostart, "_launch", lambda home: pytest.fail("started a receiver over another home's"))
    checks = Checks(monkeypatch, health=lambda: {"home_id": "e" * 32})
    instance = Telemetry.configure(OTLP_URL, tmp_path)
    try:
        checks.until(lambda: instance.receiver() == ReceiverState("error", autostart.FOREIGN_HOME), "the supervisor reports the other home")
        with instance.turn_span(conversation_id="test", turn_number=1, notification=False):
            pass
        assert instance._implementation._provider.force_flush(10_000)

        assert sent == [], "spans were exported to another home's receiver"
        assert live_view(instance)["last_export"] == "error"
    finally:
        instance.shutdown()


def test_a_flush_before_the_first_health_check_sends_nothing_to_a_foreign_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry.exporter.otlp.proto.http import trace_exporter
    from opentelemetry.sdk.trace.export import SpanExportResult

    sent: list[object] = []
    flush_requested, released = threading.Event(), threading.Event()

    class Recorder:
        def __init__(self, **_options: object) -> None:
            pass

        def export(self, spans: object) -> SpanExportResult:
            sent.append(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            pass

    def health() -> dict | None:
        if threading.current_thread().name == "zeta-otel-receiver":
            released.wait(30)  # the supervisor's first check answers only after the test ends
            return {"home_id": "e" * 32}
        assert flush_requested.is_set(), "health was checked before the flush"
        return {"home_id": "e" * 32}  # another home's receiver, answering only now

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", Recorder)
    # test-contract: seam a launch would start a real process; this test needs the supervisor still starting
    monkeypatch.setattr(autostart, "_launch", lambda home: pytest.fail("launched a receiver"))
    # test-contract: seam the health check is where the receiver on the port identifies its home
    monkeypatch.setattr(autostart, "_health", health)
    instance = Telemetry.configure(OTLP_URL, tmp_path)
    try:
        with instance.turn_span(conversation_id="test", turn_number=1, notification=False):
            pass
        assert instance.receiver() == ReceiverState("starting")
        flush_requested.set()
        assert instance._implementation._provider.force_flush(10_000)

        assert sent == [], "a flush before the first health check exported to another home's receiver"
        assert live_view(instance)["health"]["exporter"]["observations"] == [
            {"kind": "span", "outcome": "dropped", "reason": "receiver_unavailable", "count": 1},
        ]
        assert live_view(instance)["last_export"] == "error"
    finally:
        released.set()
        instance.shutdown()


@pytest.mark.skipif(not hasattr(os, "waitid"), reason="requires os.waitid")
def test_launched_receivers_that_exit_while_the_starter_lives_are_reaped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    barrier = threading.Barrier(2)
    children: list[subprocess.Popen] = []
    popen = subprocess.Popen

    def launch(command: list[str], **options: object) -> subprocess.Popen:
        barrier.wait(timeout=20)  # both starters launch before either sees a receiver
        child = popen([sys.executable, "-c", "pass"], **options)  # a losing launch, or a winner's idle exit
        children.append(child)
        return child

    monkeypatch.setattr(autostart, "Popen", launch)
    starters = [autostart.supervisor_for(home, OTLP_URL), autostart.supervisor_for(home, OTLP_URL)]
    checks = Checks(monkeypatch, health=lambda: {"home_id": starters[0].home_id, "capture_protocol": CAPTURE_PROTOCOL} if len(children) == 2 else None)
    try:
        for starter in starters:
            starter.start()
        checks.until(lambda: all(starter.snapshot().state == "ready" for starter in starters), "both starters see a receiver")
        for child in children:
            try:
                os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # until it exits; leaves it for the reaper
            except ChildProcessError:
                pass  # already reaped
        for reaper in [thread for thread in threading.enumerate() if thread.name == "zeta-otel-reaper"]:
            reaper.join(10)

        states = {child.pid: _ps_state(popen, child.pid) for child in children}
        assert not [pid for pid, state in states.items() if state.startswith("Z")], f"launched receivers left zombies: {states}"
    finally:
        for starter in starters:
            starter.stop()
        for child in children:
            child.wait(timeout=10)


def _ps_state(popen: type[subprocess.Popen], pid: int) -> str:
    """The process state letters ``ps`` reports for ``pid`` (Z for a zombie), or "" when it is gone."""
    with popen(["ps", "-o", "stat=", "-p", str(pid)], stdout=subprocess.PIPE, text=True) as ps:
        return ps.communicate(timeout=10)[0].strip()
