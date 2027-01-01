"""Capture protocol handshake between producers and the home's receiver.

Legacy means exactly what feature head 93b7c16aa binds, sends, and answers: the
socket ``capture-v2.sock``, a ``/health`` without ``capture_protocol``, and no
reply to an unknown first frame type.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from tests.support.capture import durable_terminal, settle
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import hang_guard
from tests.support.processes import wait_readable
from zeta.session_incarnation import create_incarnation, current_owner
from zeta.telemetry import OTLP_URL, attempt_output, capture_client
from zeta.telemetry.attempt_output import drain_capture
from zeta.telemetry.capture_client import (
    ATTEMPT_TERMINALS,
    CONTROL_FRAME_BYTES,
    MAX_CHUNK_BYTES,
    OUTPUT_RECEIPT_REASONS,
    SERIES_KINDS,
    BytesBodyRef,
    CaptureFacts,
    FrameType,
    SeriesJoin,
    _frame_limit,
    decode_json_payload,
    flush_controls,
    recv_frame,
    retire_receiver,
    send_json_frame,
    start_capture,
)
from zeta.telemetry.capture_control import COUNTERS
from zeta.telemetry.capture_sender import sender_for
from zeta.telemetry.fact_versions import publication
from zeta.telemetry.facts import Kind, Operation
from zeta.telemetry.health import receiver_health
from zeta.telemetry.receiver import app, autostart, capture, process, store
from zeta.telemetry.receiver.capture import CaptureServer
from zeta.telemetry.receiver.paths import database_path
from zeta.telemetry.spool import (
    CAPTURE_PROTOCOL,
    CAPTURE_SOCKET_NAME,
    LEGACY_CAPTURE_SOCKET_NAME,
    SpoolLedger,
    UnsafeSpoolError,
    capture_socket_name,
)

pytestmark = pytest.mark.platform


def _until(condition: Callable[[], bool], what: str, limit: float | None = None) -> None:
    deadline = time.monotonic() + (hang_guard() if limit is None else limit)
    while not condition():
        # test-contract: latency a hang guard on state published by another thread
        assert time.monotonic() < deadline, what
        # test-contract: latency supervisor and receiver threads publish state with no event to wait on
        time.sleep(0.02)


@contextmanager
def _home() -> Iterator[Path]:
    """A short real home: its capture socket path fits sun_path on Linux and macOS."""
    with TemporaryDirectory(prefix="zv-", dir="/tmp") as name:
        home = Path(name)
        (home / "settings.toml").write_text(f'[otel]\nendpoint = "{OTLP_URL}"\n')
        (home / "telemetry").mkdir(mode=0o700)
        (home / "sessions" / "session").mkdir(parents=True)
        create_incarnation(home / "sessions" / "session")
        yield home


def _capture(home: Path, attempt: str, socket_path: Path | None = None):
    owner = current_owner(home, "session")
    assert owner is not None
    raw = b"{}"
    facts = CaptureFacts("POST", "messages", "application/json", "v2", len(raw), "session", 0, attempt)
    return owner, start_capture(home=home, owner=owner, attempt_id=attempt, body_ref=BytesBodyRef(raw),
                                facts=facts, socket_path=socket_path)


def _unavailable(home: Path) -> int:
    # test-contract: seam the live bank is where a lost capture is counted until a receiver takes it
    return sender_for(home)._live.counters.get("receiver_unavailable", 0)


def _receiver_side(monkeypatch: pytest.MonkeyPatch, protocol: int) -> None:
    """The receiver of another build: one process cannot patch the shared spool constant."""
    # test-contract: seam the receiver's advertised protocol and its socket name are the other build's
    monkeypatch.setattr(app, "CAPTURE_PROTOCOL", protocol)
    monkeypatch.setattr(capture, "CAPTURE_PROTOCOL", protocol)
    monkeypatch.setattr(capture, "CAPTURE_SOCKET_NAME", capture_socket_name(protocol))


def _producer_side(monkeypatch: pytest.MonkeyPatch, protocol: int) -> None:
    # test-contract: seam this process compares and retires as the other build's producer
    monkeypatch.setattr(process, "CAPTURE_PROTOCOL", protocol)


class Receiver:
    """``run_receiver`` in a thread on its own loopback listener; stops through its own idle timer."""

    timers: ClassVar[list[app.IdleTimer]] = []

    def __init__(self, home: Path, idle_exit: bool = True) -> None:
        self.home, self.idle_exit = home, idle_exit
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.code: int | None = None
        self._timer_index = -1
        self.thread = threading.Thread(target=self._run, name="test-receiver", daemon=True)

    def _run(self) -> None:
        self.code = process.run_receiver(self.home, idle_exit=self.idle_exit, listener=self.listener)

    def health(self) -> dict[str, Any] | None:
        return process.running_health("127.0.0.1", self.port)

    def begin(self) -> Receiver:
        self._timer_index = len(Receiver.timers)
        self.thread.start()
        return self

    def start(self) -> Receiver:
        self.begin()

        def ready() -> bool:
            payload = self.health()
            return payload is not None and (payload["capture"] or {}).get("state") == "ready"

        _until(ready, "the receiver serves capture")
        return self

    def stop(self) -> None:
        if self.thread.is_alive():
            _until(lambda: len(Receiver.timers) > self._timer_index, "the receiver made its idle timer")
            Receiver.timers[self._timer_index].expire_now()
            self.thread.join(hang_guard())
        self.listener.close()


@pytest.fixture
def receivers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Receiver]]:
    class Timer(app.IdleTimer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            Receiver.timers.append(self)

    # test-contract: seam each in-process receiver's idle timer is how the test stops it
    monkeypatch.setattr(app, "IdleTimer", Timer)
    started: list[Receiver] = []
    try:
        yield started
    finally:
        for receiver in reversed(started):
            receiver.stop()


class FakeChild:
    """A Popen-like launched receiver: ``run_receiver`` in a thread."""

    def __init__(self, receiver: Receiver) -> None:
        self.receiver = receiver

    def wait(self, timeout: float | None = None) -> int | None:
        self.receiver.thread.join(timeout)
        return self.receiver.code

    def poll(self) -> int | None:
        return None if self.receiver.thread.is_alive() else self.receiver.code

    def kill(self) -> None:
        self.receiver.stop()


class _Exited:
    """A launched child that has already exited (the fake health keeps answering for it)."""

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def poll(self) -> int:
        return 0

    def kill(self) -> None:
        pass


class Supervised:
    """A real supervisor whose health checks and launches reach the test's receivers, never port 4323."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, health: Callable[[], dict | None]) -> None:
        self.launches: list[dict[str, Any]] = []
        self.retires: list[tuple[int, int]] = []
        self.launch: Callable[[Path], Any] = lambda home: pytest.fail("launched a receiver")
        # test-contract: seam the health check targets the test's receiver instead of the shared built-in port
        monkeypatch.setattr(autostart, "_health", health)
        # test-contract: seam a launch starts the test's receiver build, not a real process
        monkeypatch.setattr(autostart, "_launch", self._launch)
        monkeypatch.setattr(autostart, "POLL_SECONDS", 0.05)
        monkeypatch.setattr(autostart, "STARTUP_POLL_SECONDS", 0.02)
        self.supervisors: list[autostart.ReceiverSupervisor] = []

    def _launch(self, home: Path) -> Any:
        self.launches.append({"state": self.supervisors[-1].snapshot()})
        return self.launch(home)

    def start(self, home: Path) -> autostart.ReceiverSupervisor:
        supervisor = autostart.supervisor_for(home, OTLP_URL)
        assert supervisor is not None
        self.supervisors.append(supervisor)
        supervisor.start()
        return supervisor

    def stop(self) -> None:
        for supervisor in self.supervisors:
            supervisor.stop()


def _version(supervisor: autostart.ReceiverSupervisor) -> dict[str, Any] | None:
    return supervisor.snapshot().version


# 1. same protocol
def test_same_protocol_is_compatible_and_captures_are_recorded(receivers, monkeypatch: pytest.MonkeyPatch) -> None:
    with _home() as home:
        receiver = Receiver(home)
        receivers.append(receiver.start())
        supervised = Supervised(monkeypatch, receiver.health)
        # test-contract: seam a compatible receiver is never asked to exit
        monkeypatch.setattr(autostart, "retire_receiver", lambda *args: pytest.fail("sent RETIRE"))
        try:
            supervisor = supervised.start(home)
            _until(lambda: _version(supervisor) is not None, "the supervisor checked the protocol")
            owner, handle = _capture(home, "same")
            assert settle(home, owner, handle).status == "available"
        finally:
            supervised.stop()
    assert supervisor.snapshot().state == "ready"
    assert _version(supervisor) | {"stale_producers": []} == {
        "state": "compatible", "producer_protocol": CAPTURE_PROTOCOL, "receiver_protocol": CAPTURE_PROTOCOL,
        "action": None, "relaunched": False, "stale_producers": [], "stale_producers_omitted": 0,
    }


# legacy emulation: a golden copy of the 93b7c16aa /health and its capture-v2 listener
_LEGACY_HEALTH_KEYS = {
    "health", "home_id", "schema_version", "protocol", "otlp_url", "ready", "not_ready_reason", "storage", "capture",
    "dropped",
}


def _legacy_health(home_id: str, port: int) -> dict[str, Any]:
    return {
        "health": {"receiver": None}, "home_id": home_id, "schema_version": store.SCHEMA_VERSION,
        "protocol": "http/protobuf", "otlp_url": f"http://127.0.0.1:{port}/v1/traces", "ready": True,
        "not_ready_reason": None, "storage": None,
        "capture": {"mode": None, "state": "ready", "receiver_generation": "0123abcd"},
        "dropped": {"foreign_home": 0},
    }


class LegacyReceiver:
    """Answers the golden legacy ``/health``; its capture listener counts connects and never replies to type 34."""

    def __init__(self, home: Path) -> None:
        self.home_id = process._home_id(home / "telemetry")
        self.connects = 0
        self.first_types: list[int] = []
        legacy = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps(_legacy_health(legacy.home_id, legacy.port)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self.http = LoopbackHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.http.server_address[1]
        self.path = home / "telemetry" / LEGACY_CAPTURE_SOCKET_NAME
        self.unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.unix.bind(str(self.path))
        self.unix.listen(8)
        self.unix.settimeout(0.1)
        self._stopped = threading.Event()
        self._threads = [
            threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True),
            threading.Thread(target=self._accept, daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _accept(self) -> None:
        while not self._stopped.is_set():
            try:
                conn, _ = self.unix.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.connects += 1
            with conn:
                conn.settimeout(1)
                with suppress(OSError):
                    header = conn.recv(5)
                    if len(header) == 5:
                        self.first_types.append(header[4])
                # an unknown first type (34) closes with no reply, like capture_client.recv_frame + _handle_connection

    def health(self) -> dict[str, Any] | None:
        return process.running_health("127.0.0.1", self.port)

    def close(self) -> None:
        self._stopped.set()
        self.http.shutdown()
        self.http.server_close()
        self.unix.close()
        for thread in self._threads:
            thread.join(hang_guard())


def test_golden_legacy_health_is_the_current_health_minus_the_protocol(receivers) -> None:
    with _home() as home:
        receiver = Receiver(home)
        receivers.append(receiver.start())
        current = receiver.health()
    assert current is not None
    assert set(current) - {"capture_protocol"} == _LEGACY_HEALTH_KEYS
    assert current["capture_protocol"] == CAPTURE_PROTOCOL
    # 4. the new /health still parses with the allowlist old and new readers share
    _health, _storage, parsed = receiver_health(current)
    assert parsed is not None and parsed["state"] == "ready"


def _send_every_kind(home: Path) -> None:
    """One output, one fact, one upload, and a control flush, all to the default socket."""
    frame = capture_client.encode_json_frame(FrameType.OUTPUT_RECEIPT, {})
    # test-contract: seam the output lane's transport, called with an exact frame
    assert attempt_output._exchange(home, None, frame, tries=2) == "receiver_unavailable"
    publication(home, Operation(Kind.PUBLICATION))
    _owner, handle = _capture(home, "legacy")
    assert handle.wait(timeout=hang_guard()).status == "receiver_unavailable"
    assert drain_capture(hang_guard())
    flush_controls(1.0)


# 2. new supervised producer, legacy receiver
def test_new_supervised_producer_sends_nothing_to_a_legacy_receiver(monkeypatch: pytest.MonkeyPatch) -> None:
    with _home() as home:
        legacy = LegacyReceiver(home)
        supervised = Supervised(monkeypatch, legacy.health)
        try:
            supervisor = supervised.start(home)
            _until(lambda: _version(supervisor) is not None, "the supervisor checked the protocol")
            before = _unavailable(home)
            _send_every_kind(home)
            after = _unavailable(home)
        finally:
            supervised.stop()
            legacy.close()
    assert supervisor.snapshot().state == "error" and supervisor.snapshot().error == "receiver_version_mismatch"
    assert _version(supervisor)["receiver_protocol"] == 0
    assert _version(supervisor)["action"] == "stop_receiver"
    assert legacy.connects == 0, "a frame reached the legacy receiver (outputs, facts, uploads, flush, or RETIRE)"
    assert after - before >= 2, "the fact and the upload were not counted as receiver_unavailable"


# 3. new unsupervised producer, legacy receiver
def test_new_unsupervised_producer_counts_its_loss_and_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    noted: list[Path] = []
    # test-contract: seam the unsupervised version check runs in its own child-process test (16)
    monkeypatch.setattr(process, "note_unavailable", noted.append)
    with _home() as home:
        legacy = LegacyReceiver(home)
        try:
            before = _unavailable(home)
            _owner, handle = _capture(home, "unsupervised")
            assert handle.wait(timeout=hang_guard()).status == "receiver_unavailable"
            assert drain_capture(hang_guard())
            after = _unavailable(home)
        finally:
            legacy.close()
    assert legacy.connects == 0
    assert after == before + 1
    assert noted == [home]


# 4. legacy producer, new receiver
def test_legacy_producer_never_reaches_a_new_receiver(receivers, monkeypatch: pytest.MonkeyPatch) -> None:
    accepted: list[object] = []
    original = CaptureServer._admit_connection

    def admit(self: CaptureServer, conn: socket.socket) -> None:
        accepted.append(conn)
        original(self, conn)

    # test-contract: seam counts every connection the new receiver accepts
    monkeypatch.setattr(CaptureServer, "_admit_connection", admit)
    with _home() as home:
        receivers.append(Receiver(home).start())
        # a legacy producer is this client bound to the legacy socket name
        # test-contract: seam the producer of the legacy build
        monkeypatch.setattr(capture_client, "CAPTURE_SOCKET_NAME", LEGACY_CAPTURE_SOCKET_NAME)
        monkeypatch.setattr(attempt_output, "CAPTURE_SOCKET_NAME", LEGACY_CAPTURE_SOCKET_NAME)
        monkeypatch.setattr(process, "note_unavailable", lambda home: None)
        _owner, handle = _capture(home, "legacy-producer")
        outcome = handle.wait(timeout=hang_guard())
    assert outcome.status == "receiver_unavailable", "a legacy producer got a refusal instead of no receiver"
    assert accepted == []


# 5. owned idle receiver of an older protocol: retire and replace
def test_owned_idle_receiver_is_retired_and_replaced(receivers, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capture, "RETIRE_QUIET_SECONDS", 0.3)
    with _home() as home:
        old = Receiver(home)
        receivers.append(old.start())
        owner, handle = _capture(home, "before-retire")
        assert settle(home, owner, handle).status == "available"
        current = {"receiver": old}
        exited_before_launch: list[bool] = []

        def launch(home: Path) -> FakeChild:
            exited_before_launch.append(not old.thread.is_alive())
            _receiver_side(monkeypatch, 2)
            new = Receiver(home)
            receivers.append(new)
            current["receiver"] = new
            return FakeChild(new.begin())

        supervised = Supervised(monkeypatch, lambda: current["receiver"].health())
        supervised.launch = launch
        _producer_side(monkeypatch, 2)
        try:
            supervisor = supervised.start(home)
            _until(lambda: (_version(supervisor) or {}).get("state") == "compatible", "the receiver was replaced",
                   hang_guard(60))
        finally:
            supervised.stop()
        terminal = durable_terminal(home, owner, "before-retire")
    assert old.code == 0, "the retired receiver did not exit cleanly"
    assert exited_before_launch == [True]
    (launched,) = supervised.launches
    assert launched["state"].state == "starting" and launched["state"].version["state"] == "replacing"
    assert _version(supervisor)["receiver_protocol"] == 2
    assert terminal == "available", "the committed capture was lost by the replace"


def _server(home: Path, retire: Callable[[], None] | None) -> tuple[CaptureServer, store.Writer]:
    writer = store.Writer(database_path(home))
    writer.start()
    server = CaptureServer(home / "telemetry", writer, retire=retire)
    server.start()
    return server, writer


@contextmanager
def _capture_server(retire: Callable[[], None] | None = None) -> Iterator[tuple[Path, CaptureServer]]:
    with _home() as home:
        server, writer = _server(home, retire)
        try:
            yield home, server
        finally:
            server.close()
            writer.close()


# 6. owned busy: an open capture connection refuses the RETIRE
def test_an_open_capture_connection_makes_a_retire_busy() -> None:
    retired: list[int] = []
    with _capture_server(lambda: retired.append(1)) as (home, server):
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as pending:
            pending.connect(str(home / "telemetry" / CAPTURE_SOCKET_NAME))
            _until(lambda: server.health_snapshot["active_streams"] == 1, "the receiver accepted the connection")
            busy = retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL + 1)
        state = server.health_snapshot["state"]
    assert busy == "busy"
    assert retired == [] and state == "ready"


# 7. not owned: a receiver started by hand
def test_a_receiver_started_by_hand_is_not_retired(receivers, monkeypatch: pytest.MonkeyPatch) -> None:
    with _home() as home:
        receiver = Receiver(home, idle_exit=False)
        receivers.append(receiver.start())
        supervised = Supervised(monkeypatch, receiver.health)
        _producer_side(monkeypatch, 2)
        try:
            supervisor = supervised.start(home)
            _until(lambda: (_version(supervisor) or {}).get("action") == "stop_receiver", "the mismatch shows")
        finally:
            supervised.stop()
        alive = receiver.health()
    assert supervised.launches == []
    assert alive is not None and alive["capture"]["state"] == "ready", "a receiver started by hand exited"


# 8. the producer is the stale side
def test_an_older_producer_shows_restart_session_and_never_retires(receivers, monkeypatch: pytest.MonkeyPatch) -> None:
    _receiver_side(monkeypatch, 2)
    with _home() as home:
        receiver = Receiver(home)
        receivers.append(receiver.start())
        supervised = Supervised(monkeypatch, receiver.health)
        # test-contract: seam an older producer never asks a newer receiver to exit
        monkeypatch.setattr(autostart, "retire_receiver", lambda *args: pytest.fail("sent RETIRE"))
        try:
            supervisor = supervised.start(home)
            _until(lambda: _version(supervisor) is not None, "the supervisor checked the protocol")
        finally:
            supervised.stop()
        forced = retire_receiver(home, 2, CAPTURE_PROTOCOL)
    assert _version(supervisor)["action"] == "restart_session"
    assert _version(supervisor)["relaunched"] is False
    assert forced == "not_stale"


# 9. B3: quiet period and concurrent RETIREs
def test_retire_waits_for_a_quiet_period_after_the_last_capture() -> None:
    retired: list[int] = []
    with _capture_server(lambda: retired.append(1)) as (home, server):
        with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as conn:
            conn.connect(str(home / "telemetry" / CAPTURE_SOCKET_NAME))

        def closed() -> bool:
            # test-contract: seam zero active streams is also the state before the accept; only the
            # handler's recorded close shows the receiver took and closed this connection
            with server._lock:
                return server._last_capture_close != float("-inf")

        _until(closed, "the receiver recorded the capture close")
        results = []
        for age in (1, 4, 7):
            # test-contract: seam stands in for a clock: the last capture closed ``age`` seconds ago
            server._last_capture_close = time.monotonic() - age
            results.append(retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL + 1))
    assert results == ["busy", "busy", "complete"]
    assert retired == [1]


def test_two_concurrent_retires_retire_once() -> None:
    retired: list[int] = []
    with _capture_server(lambda: retired.append(1)) as (home, _server):
        barrier = threading.Barrier(2)
        results: list[str] = []

        def ask() -> None:
            barrier.wait(hang_guard())
            results.append(retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL + 1))

        threads = [threading.Thread(target=ask) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(hang_guard())
    assert results.count("complete") == 1, results
    (other,) = [result for result in results if result != "complete"]
    assert other in {"stopping", "unanswered", "busy"}
    assert retired == [1]


def test_a_retire_whose_client_closed_before_the_reply_still_retires() -> None:
    retired: list[int] = []
    with _capture_server(lambda: retired.append(1)) as (home, server):
        # test-contract: seam holds the decision until the client closed, so COMPLETE cannot be sent
        with server._lock, closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as conn:
            conn.connect(str(home / "telemetry" / CAPTURE_SOCKET_NAME))
            send_json_frame(conn, FrameType.RETIRE, {"capture_protocol": CAPTURE_PROTOCOL + 1})
        _until(lambda: server.health_snapshot["state"] == "stopping", "the receiver decided the RETIRE")
        assert server.wait_idle(timeout=hang_guard()), "the RETIRE handler did not finish"
    assert retired == [1], "admission stopped but the receiver never retired"


# 10. M2: a granted RETIRE is sticky
def test_expire_now_survives_a_later_touch() -> None:
    timer = app.IdleTimer(3600)
    timer.expire_now()
    timer.touch()
    assert timer.expired()


# 11. stop() during the replace loop
def test_stop_during_the_replace_loop_returns_and_launches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    with _home() as home:
        home_id = process._home_id(home / "telemetry")
        stopping = {"home_id": home_id, "capture_protocol": 1,
                    "capture": {"state": "stopping", "receiver_generation": "0123abcd"}}
        supervised = Supervised(monkeypatch, lambda: stopping)
        _producer_side(monkeypatch, 2)
        lock = process.open_receiver_lock(home / "telemetry")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the old receiver has not exited
        try:
            supervisor = supervised.start(home)
            _until(lambda: (_version(supervisor) or {}).get("state") == "replacing", "the replace loop runs")
            started = time.monotonic()
            supervisor.stop()
            elapsed = time.monotonic() - started
            started = time.monotonic()
            flush_controls(0.5)
            assert drain_capture(0.5)
            flushed = time.monotonic() - started
        finally:
            supervised.stop()
            os.close(lock)
    # test-contract: latency stop() must not wait out the 30 s replace bound
    assert elapsed < process.HEALTH_TIMEOUT_SECONDS + 1
    # test-contract: latency shutdown drains keep their own deadlines during a replace
    assert flushed < 2
    assert supervised.launches == []


def _payload(home_id: str, capture_state: dict | None) -> dict[str, Any]:
    return {"home_id": home_id, "capture_protocol": 1, "capture": capture_state}


@pytest.mark.parametrize("capture_state", [
    None,
    {"state": "ready"},
    {"state": "failed", "receiver_generation": "0123abcd"},
])
def test_no_answering_capture_socket_means_stop_receiver_without_retire(monkeypatch: pytest.MonkeyPatch, capture_state) -> None:
    with _home() as home:
        payload = _payload(process._home_id(home / "telemetry"), capture_state)
        supervised = Supervised(monkeypatch, lambda: payload)
        # test-contract: seam no socket of a failed or absent capture server can answer a RETIRE
        monkeypatch.setattr(autostart, "retire_receiver", lambda *args: pytest.fail("sent RETIRE"))
        _producer_side(monkeypatch, 2)
        try:
            supervisor = supervised.start(home)
            _until(lambda: _version(supervisor) is not None, "the supervisor checked the protocol")
        finally:
            supervised.stop()
    assert _version(supervisor)["action"] == "stop_receiver"
    assert supervised.launches == []


# 12. pre-check, guard, and RETIRE outcomes
@pytest.mark.parametrize(("capture_state", "answers"), [
    ("stopping", []),  # another producer's RETIRE won: replace without asking
    ("ready", ["unanswered"]),  # EOF: the receiver already decided another RETIRE
    ("ready", ["busy", "complete"]),  # busy shows wait_idle, the next poll retires
])
def test_replace_guard_retires_once_per_process(monkeypatch: pytest.MonkeyPatch, capture_state: str, answers: list[str]) -> None:
    with _home() as home:
        payload = _payload(process._home_id(home / "telemetry"),
                           {"state": capture_state, "receiver_generation": "0123abcd"})
        supervised = Supervised(monkeypatch, lambda: payload)

        def launch(home: Path) -> _Exited:
            # the relaunch serves, but this process's own build still speaks the older protocol
            payload["capture"] = {"state": "ready", "receiver_generation": "4567cdef"}
            return _Exited()

        supervised.launch = launch
        shown: list[str | None] = []
        asked: list[tuple[Path, int, int]] = []
        script = list(answers)

        def retire(home: Path, theirs: int, ours: int) -> str:
            asked.append((home, theirs, ours))
            shown.append((_version(supervised.supervisors[-1]) or {}).get("action"))
            return script.pop(0)

        # test-contract: seam scripted receiver answers to RETIRE
        monkeypatch.setattr(autostart, "retire_receiver", retire)
        _producer_side(monkeypatch, 2)
        try:
            first = supervised.start(home)
            # the relaunched receiver still speaks 1: this process's build launched it
            _until(lambda: (_version(first) or {}).get("relaunched") is True, "the loop guard shows")
            second = supervised.start(home)
            _until(lambda: _version(second) is not None and _version(second)["state"] != "compatible", "checked")
            _until(lambda: (_version(second) or {}).get("relaunched") is True, "a second supervisor obeys the guard")
        finally:
            supervised.stop()
    assert asked == [(home, 1, 2)] * len(answers)
    assert len(supervised.launches) == 1
    assert _version(first)["action"] == _version(second)["action"] == "restart_session"
    if answers == ["busy", "complete"]:
        assert shown[1] == "wait_idle"


def test_connections_after_the_retire_decision_get_no_service_and_close_counts_once() -> None:
    with _home() as home:
        retired: list[int] = []
        server, writer = _server(home, lambda: retired.append(1))
        try:
            assert retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL + 1) == "complete"
            late = retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL + 1)
            state = server.health_snapshot["state"]
        finally:
            server.close()
            server.close()
            writer.close()
    assert late in {"stopping", "unanswered"}
    assert state == "stopping"
    assert server.health_snapshot["shutdown_count"] == 1
    assert retired == [1]


# 13. contract pins
_FRAME_CONTRACT = {
    1: {
        "frames": {
            "HELLO": 1, "ADMIT": 2, "REFUSE": 3, "PASS1_BEGIN": 4, "PASS1_CHUNK": 5, "PASS1_END": 6, "PASS1_READY": 7,
            "PASS2_BEGIN": 8, "PASS2_CHUNK": 9, "PASS2_END": 10, "COMPLETE": 11, "ERROR": 12, "CANCEL": 13,
            "INIT_LEASE_REQUEST": 14, "INIT_LEASE": 15, "CLIENT_HELLO": 16, "CLIENT_STATE": 17, "CONTROL_BATCH": 18,
            "CONTROL_ACK": 19, "CONTROL_DRAIN": 20, "CONTROL_DRAIN_ACK": 21, "CLIENT_CLOSE": 22, "CLIENT_CLOSE_ACK": 23,
            "PROGRESS": 24, "OUTPUT_BATCH": 26, "OUTPUT_LINK": 27, "OUTPUT_RECEIPT": 28, "FACT_BATCH": 29,
            "UPLOAD_BEGIN": 30, "UPLOAD_CHUNK": 31, "UPLOAD_END": 32, "UPLOADED": 33, "RETIRE": 34,
        },
        "limits": {"OUTPUT_RECEIPT": 4096, "OUTPUT_BATCH": 2 * 65_536 + 4096, "CONTROL_BATCH": CONTROL_FRAME_BYTES,
                   "other": {65_536 + 4096}},
        "chunk": 65_536,
        "facts": ["attempt_ordinal", "endpoint_class", "group_id", "kind", "logical_owner_class", "media_type",
                  "method", "serializer_version", "wire_bytes"],
        "series": {"provider_attempt": [], "native_tool": [], "effect": ["tool_activity_id"],
                   "acp_process": ["child_run_id"], "acp_prompt": ["child_run_id"]},
        "receipt_reasons": [
            "capacity_refused", "connection_lost", "content_invalid", "output_active_limit", "queue_full",
            "receiver_unavailable", "telemetry_queue_budget",
        ],
        "terminals": [
            "auth_replay", "cancelled", "client_disconnected", "closing", "connect_replay", "failed", "frame_rejected",
            "generator_closed", "header_rejected", "partial", "process_exit", "refused", "success", "timeout",
            "transient_replay", "transport_error", "upstream_status",
        ],
        "counters": [
            "admission_timeout", "body_changed", "cancelled", "capacity_refused", "connection_lost", "content_invalid",
            "control_history_lost", "control_outcome_unknown", "facts_open_handle_limit", "facts_record_limit",
            "owner_deleted", "owner_replaced", "queue_full", "receiver_unavailable", "redacted_conflict",
            "source_absent", "source_replaced", "stopping", "transform_integrity_failed", "transform_mismatch",
            "unsupported_format",
        ],
    },
}


def _contract() -> dict[str, Any]:
    other = [kind for kind in FrameType if kind not in (FrameType.OUTPUT_RECEIPT, FrameType.OUTPUT_BATCH, FrameType.CONTROL_BATCH)]
    facts = CaptureFacts("POST", "messages", "application/json", "v2", 2, "session", 0, "g")
    series = {
        kind: sorted(set(SeriesJoin(kind, "r:1" if kind.startswith("acp") else None,
                                    "a" if kind == "effect" else None).to_wire()) - {"kind"})
        for kind in SERIES_KINDS
    }
    return {
        "frames": {kind.name: int(kind) for kind in FrameType},
        "limits": {
            **{name: _frame_limit(FrameType[name]) for name in ("OUTPUT_RECEIPT", "OUTPUT_BATCH", "CONTROL_BATCH")},
            "other": {_frame_limit(kind) for kind in other},
        },
        "chunk": MAX_CHUNK_BYTES,
        "facts": sorted(facts.to_safe_dict()),
        "series": series,
        "receipt_reasons": sorted(OUTPUT_RECEIPT_REASONS),
        "terminals": sorted(ATTEMPT_TERMINALS),
        "counters": sorted(COUNTERS),
    }


def test_the_frame_contract_is_pinned_to_its_protocol() -> None:
    assert _contract() == _FRAME_CONTRACT[CAPTURE_PROTOCOL], (
        "the capture frame contract changed: bump CAPTURE_PROTOCOL and pin the new contract"
    )


def test_retire_and_its_replies_never_change() -> None:
    assert capture_client._FRAME_HEADER.format == "!IB"
    assert (int(FrameType.RETIRE), int(FrameType.COMPLETE), int(FrameType.REFUSE)) == (34, 11, 3)
    with _home() as home, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(home / "telemetry" / capture_socket_name(7)))
        listener.listen(1)
        sent: list[tuple[FrameType, dict]] = []

        def answer() -> None:
            listener.settimeout(hang_guard())
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(hang_guard())
                kind, payload = recv_frame(conn)
                sent.append((kind, decode_json_payload(payload)))
                send_json_frame(conn, FrameType.REFUSE, {"reason": "busy", "receiver_generation": "0" * 32})

        thread = threading.Thread(target=answer)
        thread.start()
        reply = retire_receiver(home, 7, 8)
        thread.join(hang_guard())
    assert sent == [(FrameType.RETIRE, {"capture_protocol": 8})]
    assert reply == "busy"


def test_the_producer_marker_never_changes() -> None:
    assert process.MARKER_KEYS == {"pid", "kind", "producer_protocol", "receiver_protocol", "first_seen_ns", "unsent"}
    assert process.PRODUCER_KINDS == ("zeta", "subscription_proxy", "subscription_proxy_codex", "session_sync")
    with _home() as home:
        directory = home / "telemetry" / "producers"
        directory.mkdir(mode=0o700)
        lock = os.open(directory / "4242.lock", os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)  # a live producer of a newer build
        (directory / "4242.json").write_text(json.dumps({
            "pid": 4242, "kind": "future_kind", "producer_protocol": 9, "receiver_protocol": 1,
            "first_seen_ns": 5, "unsent": 3,
        }))
        try:
            listed = process.stale_producers(home, 1)
        finally:
            os.close(lock)
    assert listed == ([{"pid": 4242, "kind": "zeta", "producer_protocol": 9, "first_seen_ns": 5, "unsent": 3}], 0)


# 14. spool scan
def test_spool_scan_skips_other_protocols_sockets_and_the_producers_directory() -> None:
    with _home() as home:
        directory = home / "telemetry"
        sockets = []
        for name in (LEGACY_CAPTURE_SOCKET_NAME, capture_socket_name(2)):
            leftover = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            leftover.bind(str(directory / name))
            sockets.append(leftover)
        (directory / "producers").mkdir(mode=0o700)
        try:
            scan = SpoolLedger(directory)
            try:
                assert scan.open_and_cleanup() == {}
            finally:
                scan.close()
            for leftover in sockets:
                leftover.close()
            (directory / LEGACY_CAPTURE_SOCKET_NAME).unlink()
            (directory / LEGACY_CAPTURE_SOCKET_NAME).write_bytes(b"")
            ledger = SpoolLedger(directory)
            with pytest.raises(UnsafeSpoolError):
                ledger.open_and_cleanup()
        finally:
            for leftover in sockets:
                leftover.close()


# 15. home_health covers a serve with no supervisor
def test_home_health_fills_the_version_without_a_supervisor(monkeypatch: pytest.MonkeyPatch) -> None:
    from zeta.telemetry.health import health_view
    from zeta.telemetry.receiver.reader import with_receiver_health

    with _home() as home:
        home_id = process._home_id(home / "telemetry")
        # test-contract: seam the /health request of the legacy receiver on the fixed port
        monkeypatch.setattr(process, "running_health", lambda host, port: _legacy_health(home_id, port))
        live = {"receiver": None, "receiver_version": None, "last_export": None, "last_export_ns": None,
                "health": health_view()}
        seen = with_receiver_health(home, live)
    assert seen["receiver"] == "error"
    assert seen["receiver_version"]["action"] == "stop_receiver"
    assert seen["receiver_version"]["receiver_protocol"] == 0


async def test_serve_status_and_overview_show_the_mismatch_over_a_legacy_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The port rollout: main's receiver keeps the database at schema 11 and answers a /health without a protocol."""
    from tests.support.serve_contract import validate_reply
    from tests.telemetry.test_serve_read_contract import _serve

    with TemporaryDirectory(prefix="zv-", dir="/tmp") as name:
        home = Path(name)
        (home / "telemetry").mkdir(mode=0o700)
        path = database_path(home)
        store.open_database(path)
        with closing(sqlite3.connect(path)) as db:
            db.execute("UPDATE viewer_meta SET schema_version = 11")
            db.execute("PRAGMA user_version = 11")
            db.commit()
        legacy = LegacyReceiver(home)
        try:
            # test-contract: seam the fixed receiver port; serve reads the legacy /health over real HTTP
            monkeypatch.setattr(process, "PORT", legacy.port)
            async with _serve(home) as client:
                replies = {method: await client.request(method, method) for method in ("telemetry_status", "telemetry_overview")}
        finally:
            legacy.close()
    for method, reply in replies.items():
        assert "error" not in reply, (method, reply)
        validate_reply(method, {}, reply)
        status = reply["result"] if method == "telemetry_status" else reply["result"]["status"]
        assert status["receiver"] == "error" and status["enabled"] is False, (method, status)
        assert status["receiver_version"]["state"] == "receiver_version_mismatch", (method, status)
        assert status["receiver_version"]["action"] == "stop_receiver", (method, status)
    assert legacy.connects == 0


# 16. unsupervised producers of an older build: notice, marker, surfaces
_CHILD = """\
import os, sys, time
from pathlib import Path
from zeta.telemetry.receiver import process

home, mode = Path(sys.argv[1]), sys.argv[3]
process.PORT = int(sys.argv[2])
process.set_producer_kind("subscription_proxy")
if mode == "capture":
    from zeta.session_incarnation import current_owner
    from zeta.telemetry.capture_client import BytesBodyRef, CaptureFacts, start_capture

    owner = current_owner(home, "session")
    for seq in range(3):
        facts = CaptureFacts("POST", "messages", "application/json", "v2", 2, "session", seq, "stale")
        handle = start_capture(home=home, owner=owner, attempt_id=f"stale-{seq}", body_ref=BytesBodyRef(b"{}"), facts=facts)
        assert handle.wait(timeout=30).status == "receiver_unavailable"
else:
    from zeta.telemetry.fact_versions import publication
    from zeta.telemetry.facts import Kind, Operation

    publication(home, Operation(Kind.PUBLICATION))
marker = home / "telemetry" / "producers" / f"{os.getpid()}.json"
deadline = time.monotonic() + 60
while not marker.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
print("READY", flush=True)
sys.stdin.read()
"""


@contextmanager
def _stale_child(home: Path, port: int, mode: str) -> Iterator[subprocess.Popen]:
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(home), str(port), mode],
        env={**os.environ, "ZETA_HOME": str(home)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    try:
        wait_readable(child.stdout, what="the stale producer's marker", timeout=hang_guard(60))
        assert child.stdout.readline() == "READY\n"
        yield child
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=hang_guard())
        for stream in (child.stdin, child.stdout, child.stderr):
            with suppress(OSError):
                stream.close()


def _notices(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if line.startswith("zeta telemetry:")]


@pytest.mark.parametrize("mode", ["capture", "fact"])
def test_a_stale_unsupervised_producer_is_visible_on_the_home(receivers, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    accepted: list[object] = []
    original = CaptureServer._admit_connection

    def admit(self: CaptureServer, conn: socket.socket) -> None:
        accepted.append(conn)
        original(self, conn)

    # test-contract: seam counts every connection the newer receiver accepts
    monkeypatch.setattr(CaptureServer, "_admit_connection", admit)
    _receiver_side(monkeypatch, 2)
    with _home() as home:
        receiver = Receiver(home)
        receivers.append(receiver.start())
        directory = home / "telemetry" / "producers"
        with _stale_child(home, receiver.port, mode) as child:
            marker = json.loads((directory / f"{child.pid}.json").read_text())
            modes = (stat.S_IMODE((directory / f"{child.pid}.json").stat().st_mode), stat.S_IMODE(directory.stat().st_mode))
            # the supervisor path (TUI, serve, headless) at the receiver's protocol, and home_health (serve alone)
            _producer_side(monkeypatch, 2)
            supervised = Supervised(monkeypatch, receiver.health)
            try:
                supervisor = supervised.start(home)
                _until(lambda: bool((_version(supervisor) or {}).get("stale_producers")), "the supervisor lists it")
            finally:
                supervised.stop()
            # test-contract: seam home_health reads the test receiver instead of port 4323
            monkeypatch.setattr(process, "PORT", receiver.port)
            unsupervised = process.home_health(home)
            child.stdin.close()
            stderr = child.stderr.read()
            assert child.wait(timeout=hang_guard()) == 0
        left = sorted(path.name for path in directory.iterdir())
    assert accepted == [], "a capture of the older producer reached the newer receiver"
    assert len(_notices(stderr)) == 1, stderr
    assert "receiver protocol 2, this build 1" in _notices(stderr)[0]
    assert set(marker) == process.MARKER_KEYS
    assert marker["kind"] == "subscription_proxy" and marker["producer_protocol"] == 1 and marker["unsent"] >= 1
    assert modes == (0o600, 0o700)
    expected = {"pid": child.pid, "kind": "subscription_proxy", "producer_protocol": 1}
    for version in (_version(supervisor), unsupervised.version):
        (listed,) = version["stale_producers"]
        assert {key: listed[key] for key in expected} == expected
    assert left == [], "a clean exit left its marker"


def test_a_killed_producer_marker_is_ignored_and_removed(receivers, monkeypatch: pytest.MonkeyPatch) -> None:
    _receiver_side(monkeypatch, 2)
    with _home() as home:
        receiver = Receiver(home)
        receivers.append(receiver.start())
        directory = home / "telemetry" / "producers"
        with _stale_child(home, receiver.port, "fact") as child:
            child.send_signal(signal.SIGKILL)
            child.wait(timeout=hang_guard())
        left = sorted(path.name for path in directory.iterdir())
        # a live marker at the receiver's own protocol is not shown either
        lock = os.open(directory / "4343.lock", os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        (directory / "4343.json").write_text(json.dumps({
            "pid": 4343, "kind": "zeta", "producer_protocol": 2, "receiver_protocol": 1, "first_seen_ns": 1, "unsent": 1,
        }))
        try:
            listed = process.stale_producers(home, 2)
            after = sorted(path.name for path in directory.iterdir())
        finally:
            os.close(lock)
    assert left == [f"{child.pid}.json", f"{child.pid}.lock"]
    assert listed == ([], 0)
    assert after == ["4343.json", "4343.lock"], "the dead producer's files were not removed"


def test_leftover_lock_and_temp_files_of_dead_producers_are_removed() -> None:
    with _home() as home:
        directory = home / "telemetry" / "producers"
        directory.mkdir(mode=0o700)
        for name in ("5151.lock", ".5252.json.tmp"):
            (directory / name).write_bytes(b"")
        listed = process.stale_producers(home, 1)
        left = sorted(path.name for path in directory.iterdir())
    assert listed == ([], 0)
    assert left == []



def test_a_supervised_home_starts_no_version_check_and_writes_no_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    checked: list[Path] = []
    # test-contract: seam isolates this process's registry of supervised and unsupervised homes
    monkeypatch.setattr(process, "_supervised", set())
    # test-contract: seam isolates this process's registry of supervised and unsupervised homes
    monkeypatch.setattr(process, "_unsupervised", {})
    # test-contract: seam records the off-thread version check instead of reading a receiver
    monkeypatch.setattr(process, "_check_version", checked.append)
    with _home() as home:
        process.register_supervised(home)
        process.note_unavailable(home)
        producers = (home / "telemetry" / "producers").exists()
    assert checked == [], "a supervised home started the unsupervised version check"
    # test-contract: seam the unsupervised entry is set before the check thread starts, so this is not racy
    assert process._unsupervised == {} and not producers


# 10. a local upgrade drains an idle supervised receiver of the same protocol
def test_an_upgrade_retires_only_an_idle_supervised_receiver() -> None:
    retired: list[int] = []
    with _capture_server(lambda: retired.append(1)) as (home, _server):
        assert retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL) == "not_stale"
        assert retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL, upgrade=True) == "complete"
    assert retired == [1]
    with _capture_server(None) as (home, _server):
        assert retire_receiver(home, CAPTURE_PROTOCOL, CAPTURE_PROTOCOL, upgrade=True) == "not_owned"
