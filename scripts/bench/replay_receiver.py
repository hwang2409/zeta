"""Own the built-in receiver for one replay and collect numeric-only evidence.

The production app still owns ingest, capture, commits, and its health cache.
The bench observes queue insertions and published capacity snapshots to retain
peaks that would be missed by polling /health.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import http.client
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from replay_receipts import COMPONENTS, LIMITS, LOSS, SIGNALS, require


def install_child_report() -> None:
    def report() -> None:
        from replay_workload import _imports

        root = Path(os.environ["ZETA_BENCH_REPORT_DIR"])
        (root / f"imports-{os.getpid()}.json").write_text(json.dumps(_imports()))

    atexit.register(report)


def launch_tui(receiver_address: tuple[str, int] | None = None) -> None:
    """Run the real TUI with benchmark-only readiness and exporter reports."""
    import fcntl
    import termios

    from replay_composer import ComposerReadiness

    from zeta.cli.main import main
    from zeta.telemetry import OTLP_URL, Telemetry
    from zeta.telemetry import runtime as otel_runtime
    from zeta.telemetry.receiver import autostart, process
    from zeta.tui.app import TUIApp

    composer = ComposerReadiness(Path(os.environ["ZETA_BENCH_REPORT_DIR"]), os.environ["ZETA_BENCH_COMPOSER_TOKEN"])
    TUIApp._prepare_prompt = composer.wrap_prepare(TUIApp._prepare_prompt, pid=os.getpid())

    def no_launch(_home):
        raise OSError("the replay owns its receiver")

    autostart._launch = no_launch
    if receiver_address is not None:
        host, port = receiver_address
        url = f"http://{host}:{port}/v1/traces"
        configure = otel_runtime.configure

        def configure_owned(endpoint, receiver=None):
            # Keep the built-in supervisor, home identity and capture semantics.
            require(endpoint == OTLP_URL and receiver is not None, "expected the built-in receiver")
            return configure(url, receiver)

        autostart._health = lambda: process.running_health(*receiver_address)
        otel_runtime.configure = configure_owned
    shutdown = Telemetry.shutdown

    def report_shutdown(telemetry):
        shutdown(telemetry)
        if (health := telemetry.exporter_health()) is not None:
            loss = _loss(health["observations"])
            loss["unknown"] += health["queue_depth"]
            path = Path(os.environ["ZETA_BENCH_REPORT_DIR"]) / "exporter.json"
            path.write_text(json.dumps(loss))

    Telemetry.shutdown = report_shutdown
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    sys.exit(main())


def _limits(cap: int) -> dict:
    from zeta.telemetry.receiver.capture import (
        _RAW_CREDIT_WINDOW,
        MAX_CHUNK_BYTES,
        STAGING_FACTOR,
    )
    from zeta.telemetry.receiver.projector import MAX_BODY_BYTES
    from zeta.telemetry.receiver.store import INGEST_QUEUE_CAPACITY

    return dict(zip(LIMITS, (INGEST_QUEUE_CAPACITY, MAX_BODY_BYTES, _RAW_CREDIT_WINDOW, MAX_CHUNK_BYTES, cap, STAGING_FACTOR), strict=True))


def empty_evidence() -> tuple[dict, dict]:
    from zeta.telemetry.receiver.store import MAX_BYTES

    return (
        {"limits": _limits(MAX_BYTES), "loss": dict.fromkeys(LOSS, 0),
         **{k: dict.fromkeys(SIGNALS, 0) for k in ("start", "end", "peak")}},
        {"schema_version": None, "volume_7d": None, "retained_window_ns": None,
         **{k: dict.fromkeys(COMPONENTS, 0) for k in ("start", "end", "peak", "net")}},
    )


def _loss(observations: list[dict]) -> dict:
    loss = dict.fromkeys(LOSS, 0)
    for observation in observations:
        outcome, reason, count = (observation[k] for k in ("outcome", "reason", "count"))
        if outcome != "accepted":
            key = {"queue_full": "queue_full", "capacity_refused": "capacity_refused"}.get(reason, outcome)
            loss[key if key in loss else "unknown"] += count
    return loss


class Peaks:
    """Measure under the same insertion/snapshot seams, never infer by polling."""

    def __init__(self, writer: Any) -> None:
        self.lock = threading.Lock()
        self.depth = 0
        self.retained = dict.fromkeys(COMPONENTS, 0)
        self.unsafe = False
        queue = writer._queue
        put = queue._put

        def observe_put(item):
            put(item)
            with self.lock:
                self.depth = max(self.depth, len(queue.queue))

        queue._put = observe_put
        monitor = writer.capacity
        publish = monitor._publish_locked

        def observe_snapshot():
            snap = publish()
            with self.lock:
                for key in COMPONENTS:
                    value = getattr(snap, key)
                    if value is not None:
                        self.retained[key] = max(self.retained[key], value)
                    elif snap.last_measurement_ns is not None:
                        self.unsafe = True
            return snap

        monitor._publish_locked = observe_snapshot

    def read(self) -> dict:
        with self.lock:
            return {"queue_depth": self.depth, "retained": dict(self.retained), "unsafe": self.unsafe}


def _bench_app(factory: Any, *args: Any, stop: threading.Event, **kwargs: Any) -> Any:
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from zeta.telemetry.receiver.capture import CaptureServer

    class ObservedCapture(CaptureServer):
        def __init__(self, *args, **kwargs):
            self.reservation_over = False
            super().__init__(*args, **kwargs)

        def _publish_health_locked(self) -> None:
            super()._publish_health_locked()
            snap = self._writer.capacity.snapshot()
            if self._admission.reserved > snap.max_bytes:
                self.reservation_over = True

    app = factory(*args, **{**kwargs, "capture_factory": lambda writer: ObservedCapture(args[0], writer)})
    writer = app.state.writer
    peaks = Peaks(writer)

    def replay_state(_request):
        capture = app.state.capture
        # The receiver publishes the cached public health at /health. These
        # are benchmark-only queue, reservation and quiescence witnesses.
        with writer._queue.mutex:
            current = {"queue_depth": len(writer._queue.queue), "queue_bytes": writer._queue._bytes}
            controls = writer._queue._control_entries
        admission = capture._admission
        with capture._ingress:
            current.update(raw_bytes=admission.credits * _limits(writer.capacity.snapshot().max_bytes)["max_chunk_bytes"],
                           reservations=admission.reserved)
            res_peak = admission.reserved_high_water
            # Uploads in progress and receiver-owned jobs both keep the receiver busy.
            active = len(capture._connections) + admission.admitted
        cap = writer.capacity.snapshot()
        current["spool_bytes"] = cap.spool_bytes
        return JSONResponse({"now": current, "limits": _limits(cap.max_bytes), "peaks": peaks.read(),
                             "reservations_peak": res_peak, "reservation_over": capture.reservation_over,
                             "idle": not controls and not active and not writer._step_lock.locked() and all(v == 0 for v in current.values())})

    def replay_stop(_request):
        stop.set()
        return JSONResponse({}, status_code=202)

    app.router.routes.append(Route("/bench-replay-state", replay_state))
    app.router.routes.append(Route("/bench-replay-stop", replay_stop, methods=["POST"]))
    return app


def launch_receiver(fd: int) -> None:
    """Serve the inherited listener with the real receiver lock, lifespan and protocol.

    The bench stops the receiver through its benchmark-only stop route. Uvicorn
    then shuts down like on SIGTERM but returns, so the interpreter exits normally
    and the import report covers the whole receiver lifetime. A receiver stopped
    by a signal publishes no report and the replay fails closed.
    """
    from zeta.telemetry.receiver import app, process

    stop = threading.Event()

    class BenchStoppedServer(app.IdleExitServer):
        async def on_tick(self, counter: int) -> bool:
            return await super().on_tick(counter) or stop.is_set()

    factory = app.create_app
    app.create_app = lambda *args, **kwargs: _bench_app(factory, *args, stop=stop, **kwargs)
    app.IdleExitServer = BenchStoppedServer
    with socket.socket(fileno=fd) as listener:
        code = process.run_receiver(Path(os.environ["ZETA_HOME"]), listener=listener)
    sys.exit(code)


def _terminal_loss(database: Path, sid: str) -> dict:
    # Query only aggregate outcomes, after all producer queues and the writer
    # have stopped. No content, ids or free-form SQLite values enter evidence.
    failures: collections.Counter[str] = collections.Counter()
    with contextlib.closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        failures["incomplete"] = db.execute(
            "SELECT COUNT(*) FROM output_attempts WHERE source_session_id=? AND "
            "(terminal IS NULL OR terminal!='success' OR incomplete_reason IS NOT NULL)", (sid,),
        ).fetchone()[0]
        results = db.execute("SELECT status,COUNT(*) FROM capture_terminals WHERE session=? GROUP BY status", (sid,))
        for status, count in results:
            if status != "available":
                known = {"queue_full", "timeout", "transform_integrity", "capacity_refused"}
                failures[status if status in known else "unknown"] += count
        for reason, count in db.execute("SELECT reason, SUM(count) FROM capture_control_counts GROUP BY reason"):
            failures[reason if reason in LOSS else "unknown"] += count
        # Missing entire request/output legs must not masquerade as zero loss.
        requests = db.execute(
            "SELECT COUNT(*) FROM content_attempts WHERE source_session_id=? AND kind='provider_attempt'", (sid,),
        ).fetchone()[0]
        outputs = db.execute(
            "SELECT COUNT(*) FROM output_attempts WHERE source_session_id=? AND terminal='success'", (sid,),
        ).fetchone()[0]
        failures["incomplete"] += abs(12 - requests) + abs(12 - outputs)
    return dict(failures)


class Receiver:
    def __init__(self, home: Path, runtime: Any, sid: str) -> None:
        self.home, self.runtime, self.sid = home, runtime, sid
        self.process: subprocess.Popen | None = None
        self.listener: socket.socket | None = None
        self.address: tuple[str, int]

    def __enter__(self):
        from zeta.telemetry.receiver.process import HOST, _read_home_id

        try:
            self.listener = socket.create_server((HOST, 0))
            self.address = self.listener.getsockname()
            fd = self.listener.fileno()
            self.process = self.runtime.spawn(
                [sys.executable, "-c", f"from replay_receiver import launch_receiver; launch_receiver({fd})"],
                pass_fds=(fd,),
                cwd=self.home, env=self.runtime.env(self.home), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self.start_health, self.start = self._wait()
            self.home_id = _read_home_id(self.home / "telemetry/home-id")
            require(self.start_health["home_id"] == self.home_id, "receiver belongs to another home")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_exc):
        try:
            if self.process is not None and self.process.poll() is None:
                self.runtime.stop(self.process)
        finally:
            if self.listener is not None:
                self.listener.close()

    def _wait(self) -> tuple[dict, dict]:
        from zeta.telemetry.receiver.process import running_health

        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            require(self.process is not None and self.process.poll() is None, "receiver exited")
            health = running_health(*self.address)
            if health is not None and health.get("ready"):
                from zeta.telemetry.receiver.process import _read_home_id

                require(health["home_id"] == _read_home_id(self.home / "telemetry/home-id"), "foreign receiver")
                bench = json.loads(self._bench_request("GET", "/bench-replay-state", 200))
                if bench["idle"]:
                    require(health["capture"]["state"] == "ready", "capture is not ready")
                    return health, bench
            time.sleep(0.05)
        raise TimeoutError

    def _bench_request(self, method: str, path: str, status: int) -> bytes:
        conn = http.client.HTTPConnection(*self.address, timeout=2)
        try:
            conn.request(method, path)
            response = conn.getresponse()
            require(response.status == status, f"bench {path} failed")
            return response.read(32768)
        finally:
            conn.close()

    def finish(self) -> tuple[dict, dict]:
        health, bench = self._wait()
        require(bench["limits"] == self.start["limits"] and not bench["reservation_over"] and not bench["peaks"]["unsafe"], "unsafe capacity measurements")
        capture = health["capture"]
        process = health["health"]["receiver"]
        require(health["schema_version"] == self.start_health["schema_version"] == 12, "receiver schema is not v12")
        storage = health["storage"]
        start_storage = self.start_health["storage"]
        limits = bench["limits"]
        peak = {
            "queue_depth": bench["peaks"]["queue_depth"], "queue_bytes": process["queue_byte_high_water"],
            "raw_bytes": capture["raw_credits_high_water"] * limits["max_chunk_bytes"],
            "spool_bytes": bench["peaks"]["retained"]["spool_bytes"], "reservations": bench["reservations_peak"],
        }
        loss = collections.Counter(_loss(process["observations"]))
        loss.update(json.loads((self.runtime.site / "exporter.json").read_text()))
        loss["dropped"] += health["dropped"]["foreign_home"]
        loss["unknown"] += capture["crash_count"] + capture["worker_restart_count"]
        require(self.process is not None, "receiver was not started")
        self._bench_request("POST", "/bench-replay-stop", 202)
        # The same bound stop_process_group gives a SIGTERM; __exit__ still reaps a hung receiver.
        self.process.wait(timeout=10)
        self.__exit__()
        require(self.process.returncode == 0, "receiver shutdown failed")
        loss.update(_terminal_loss(self.home / "telemetry/telemetry.sqlite3", self.sid))
        start, end = ({k: values[k] for k in COMPONENTS} for values in (start_storage, storage))
        return (
            {"limits": limits, "start": self.start["now"], "end": bench["now"], "peak": peak, "loss": dict(loss)},
            {"start": start, "end": end, "peak": bench["peaks"]["retained"],
             "net": {k: end[k] - start[k] for k in COMPONENTS}, "volume_7d": storage.get("volume_7d"),
             "schema_version": health["schema_version"], "retained_window_ns": storage.get("raw_retained_ns")},
        )
