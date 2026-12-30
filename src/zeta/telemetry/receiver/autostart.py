"""Keep the home's built-in receiver running from any zeta process configured for it.

Only the exact built-in endpoint starts a receiver; any other endpoint is an external collector.
The receiver's own lock decides the owner, so concurrent starters are safe: a losing launch exits
and the next health check finds the winner. A launched receiver runs in its own session and
outlives the process that started it, because the home's other zeta processes export to it too;
it exits by itself after ``IDLE_EXIT_SECONDS`` without ingest or health checks, so after the last
supervisor stops, or stop it with a signal. Health checks and launches run on one daemon thread, and ``snapshot()``
only reads an attribute, so status never waits on the receiver. When another home's receiver
holds the port, the supervisor starts nothing. Export sends only after a health check confirmed
this home's receiver. Every launched child is reaped by a daemon thread, so none stays a zombie.

Each health check also compares capture protocols (``process.receiver_version``). A receiver
older than this build is asked to exit with a capture RETIRE; it agrees only when a supervisor
started it and it is idle. Then the supervisor waits for its lock to free and launches this
build's receiver. Any other mismatch shows in the state as ``receiver_version_mismatch`` with
the action that fixes it; captures meanwhile find no socket of their protocol and are counted
as ``receiver_unavailable``, never sent to a receiver that would refuse them.

A launched receiver that is still starting is never killed for being slow: its migration and
retention catch-up grow with the database. Its writer touches ``telemetry/receiver-startup``
while that work moves; only when the mark has not changed for ``STARTUP_STALL_SECONDS`` does the
supervisor that launched it kill it (its own child only) and count a failed launch.
"""

from __future__ import annotations

import importlib.util
import os
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from subprocess import DEVNULL, Popen, TimeoutExpired
from typing import Any

from ...core.process_env import subprocess_env
from .. import HOST, OTLP_URL, PORT, ReceiverState, TelemetryError
from ..capture_client import retire_receiver
from ..health import receiver_health
from . import process
from .paths import STARTUP_PROGRESS, startup_progress_mark
from .process import MISMATCH, ReceiverBusy, _home_id, _read_home_id, receiver_lock

POLL_SECONDS = 10.0
STARTUP_SECONDS = 15.0
STARTUP_POLL_SECONDS = 0.2
# A start whose progress mark has not changed for this long is hung, not slow: the writer touches it
# about once a second while it moves, so ten minutes is far past any I/O stall of a loaded machine.
STARTUP_STALL_SECONDS = 600.0
MAX_LAUNCHES = 5  # consecutive failed launches before the supervisor only watches
MAX_BACKOFF_SECONDS = 30.0
# A retired receiver drains its capture threads (5 s + 5 s) and closes its writer (2 x 5 s) before its lock frees.
RETIRE_EXIT_SECONDS = 30.0
_COMMAND = "import sys; from zeta.cli.main import main; sys.exit(main())"


def supervisor_for(home: Path, endpoint: str) -> ReceiverSupervisor | None:
    """A supervisor for ``home``'s receiver when ``endpoint`` is the built-in one; the caller starts it."""
    if endpoint != OTLP_URL:
        return None
    if importlib.util.find_spec("uvicorn") is None or importlib.util.find_spec("starlette") is None:
        raise TelemetryError("OpenTelemetry support is not installed; install zeta[otel]")
    directory = home / "telemetry"
    deadline = time.monotonic() + STARTUP_SECONDS
    try:
        while True:
            try:
                home_id = _read_home_id(directory / "home-id")
            except FileNotFoundError:
                try:
                    with receiver_lock(directory, create_directory=True):
                        home_id = _home_id(directory)
                except ReceiverBusy:
                    # A first starter may hold EX but not yet have published the id.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError("receiver lock is busy") from None
                    time.sleep(min(STARTUP_POLL_SECONDS, remaining))
                    continue
            return ReceiverSupervisor(home, home_id)
    except (OSError, RuntimeError) as exc:
        raise TelemetryError(f"cannot read the telemetry home id: {exc}") from None


def _health() -> dict[str, Any] | None:
    """The home id the receiver on the fixed port reports; blocks up to the health timeout."""
    return process.running_health(HOST, PORT)


def _launch(home: Path) -> Popen:
    # no pipes: the receiver outlives this process, and a write to a closed pipe would kill it
    return Popen(
        [sys.executable, "-c", _COMMAND, "otel", "receiver", "--idle-exit"],
        env=subprocess_env({"ZETA_HOME": str(home)}),
        stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL,
        start_new_session=True,  # a terminal's SIGINT or SIGHUP to this process group does not reach it
    )


FOREIGN_HOME = "port 4323 held by another zeta home"
# Home ids this process already replaced a stale receiver for: a relaunch that still speaks
# an older protocol is this process's own build, so a second RETIRE would only loop.
_replaced_homes: set[str] = set()
_replaced_lock = threading.Lock()


class ReceiverSupervisor:
    def __init__(self, home: Path, home_id: str) -> None:
        self._home = home
        self.home_id = home_id  # exported as the zeta.home.id resource attribute
        self._state = ReceiverState("starting")
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, name="zeta-otel-receiver", daemon=True)

    def start(self) -> None:
        process.register_supervised(self._home)
        self._thread.start()

    def snapshot(self) -> ReceiverState:
        return self._state

    def may_export(self) -> bool:
        """True only when a health check confirmed this home's receiver, so no span reaches another home's.

        Until the supervisor confirms it, the caller (the SDK exporter thread, never an event loop) makes
        one bounded check of its own.
        """
        if self._state.state == "ready":
            return True
        payload = _health()
        return payload is not None and payload["home_id"] == self.home_id

    def stop(self) -> None:
        """Stop supervising and wait for the in-flight check or launch; the receiver process keeps running."""
        self._stopped.set()
        if self._thread.is_alive():
            self._thread.join()

    def _run(self) -> None:
        failures = 0
        while not self._stopped.is_set():
            running = _health()
            if running is not None:
                failures = 0
                if running["home_id"] != self.home_id:
                    self._state = ReceiverState("error", FOREIGN_HOME)
                elif self._check_version(running):
                    continue  # a replacement receiver was launched: check it at once
                self._stopped.wait(POLL_SECONDS)
                continue
            if failures >= MAX_LAUNCHES:
                self._state = ReceiverState("error", f"it did not start after {MAX_LAUNCHES} tries; run `zeta otel receiver` to see why")
                self._stopped.wait(POLL_SECONDS)
                continue
            if failures:
                self._state = ReceiverState("stopped")
                if self._stopped.wait(min(2.0 ** (failures - 1), MAX_BACKOFF_SECONDS)):
                    return
            if self._stopped.is_set():  # stopped during the health check: launch nothing
                return
            self._state = ReceiverState("starting")
            if not self._launch_once():
                failures += 1

    def _check_version(self, running: dict[str, Any]) -> bool:
        """Publish this home's receiver state; True after it replaced a stale receiver."""
        health, storage, capture = receiver_health(running)
        version = process.receiver_version(running, self._home)

        def show(action: str | None = None, **changes: Any) -> None:
            if version["state"] == "compatible":
                self._state = ReceiverState("ready", health=health, storage=storage, capture=capture, version=version)
            else:
                self._state = ReceiverState("error", MISMATCH, health=health, storage=storage, capture=capture,
                                            version={**version, "action": action or version["action"], **changes})

        protocol, ours = version["receiver_protocol"], version["producer_protocol"]
        if not 1 <= protocol < ours:  # compatible, a newer receiver, or a legacy one nothing can retire
            show()
            return False
        if capture is None or capture["receiver_generation"] is None or capture["state"] == "failed":
            show("stop_receiver")  # no capture socket can answer a RETIRE
            return False
        if capture["state"] != "stopping":  # stopping: another producer's RETIRE won
            with _replaced_lock:
                relaunched = self.home_id in _replaced_homes
            if relaunched:
                show("restart_session", relaunched=True)
                return False
            result = retire_receiver(self._home, protocol, ours)
            if result in ("busy", "queue_full"):
                show("wait_idle")
                return False
            if result not in ("complete", "stopping", "unanswered"):
                show("stop_receiver")  # not_owned, not_stale, or a reason this build does not know
                return False
        else:
            result = "stopping"
        self._state = ReceiverState("starting", health=health, storage=storage, capture=capture,
                                    version={**version, "state": "replacing", "action": None})
        if self._replace():
            return True
        if not self._stopped.is_set():
            # a receiver that agreed and did not exit needs a manual stop; any other one may
            # still be serving a capture we did not see: wait and ask again
            show("stop_receiver" if result == "complete" else "wait_idle")
        return False

    def _replace(self) -> bool:
        """Launch ours once the stale receiver exited; False when it did not exit in time or on stop()."""
        deadline = time.monotonic() + RETIRE_EXIT_SECONDS
        while not self._receiver_exited():
            if time.monotonic() >= deadline or self._stopped.wait(STARTUP_POLL_SECONDS):
                return False
        if self._stopped.is_set():
            return False
        self._launch_once()
        with _replaced_lock:
            _replaced_homes.add(self.home_id)
        return True

    def _receiver_exited(self) -> bool:
        """The old receiver released the home's receiver lock (this probe frees it at once)."""
        try:
            with receiver_lock(self._home / "telemetry"):
                return True
        except (OSError, RuntimeError):
            return False

    def _launch_once(self) -> bool:
        """Launch one receiver and wait until some receiver of this home answers."""
        try:
            child = _launch(self._home)
        except OSError:
            return False
        # the child outlives this call and maybe this process; while this process lives, reap it when it exits
        threading.Thread(target=child.wait, name="zeta-otel-reaper", daemon=True).start()
        launched = progressed = time.monotonic()
        deadline = launched + STARTUP_SECONDS
        marker = self._home / "telemetry" / STARTUP_PROGRESS
        mark = startup_progress_mark(marker)
        while not self._stopped.is_set():
            if _health() is not None:  # this home's receiver, or another home's that the next check reports
                return True
            now = time.monotonic()
            if child.poll() is not None:
                # A launch that lost the lock exits at once; watch until the deadline, the winner may still be starting.
                if now >= deadline:
                    return False
            elif (seen := startup_progress_mark(marker)) != mark:
                mark, progressed = seen, now
            elif now - progressed >= STARTUP_STALL_SECONDS:
                _kill(child)  # a live child that stopped progressing is hung; a slow one keeps touching the mark
                return False
            self._state = replace(self._state, error=f"for {now - launched:.0f}s, last progress {now - progressed:.0f}s ago")
            self._stopped.wait(STARTUP_POLL_SECONDS)
        return False


def _kill(child: Popen) -> None:
    """End the hung receiver and its process group (it leads its own session); the reaper thread reaps it."""
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except OSError:  # it exited meanwhile
        return
    try:
        child.wait(timeout=STARTUP_SECONDS)  # its lock is free before the next launch
    except TimeoutExpired:
        pass
