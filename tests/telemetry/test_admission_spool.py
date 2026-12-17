"""Request capture admission into the receiver spool: refusal ownership and worker failure."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from tests.support.capture import durable_terminal
from tests.support.owned import hang_guard
from tests.telemetry.test_capture_v2 import _capture_env, _facts
from zeta.telemetry import Telemetry
from zeta.telemetry.capture_client import MAX_CHUNK_BYTES, BytesBodyRef
from zeta.telemetry.receiver import capture
from zeta.telemetry.receiver.capacity import measure_retained_files
from zeta.telemetry.receiver.paths import database_path

_BODY = b'{"safe":"' + b"A" * (2 * MAX_CHUNK_BYTES) + b'"}'


class _HeldBody(BytesBodyRef):
    """A body whose upload stops after its first chunk until ``release`` is set."""

    def __init__(self, body: bytes) -> None:
        super().__init__(body)
        self.reached = threading.Event()
        self.release = threading.Event()

    def read_at(self, offset: int, max_bytes: int) -> bytes:
        if offset > 0 and not self.release.is_set():
            self.reached.set()
            assert self.release.wait(hang_guard())
        return super().read_at(offset, max_bytes)


def _terminals(home: Path) -> list[tuple[str, str]]:
    with closing(sqlite3.connect(database_path(home))) as db:
        return db.execute("SELECT attempt, status FROM capture_terminals ORDER BY attempt").fetchall()


def _admission_idle(server: capture.CaptureServer) -> bool:
    deadline = time.monotonic() + hang_guard()
    admission = server._admission
    while time.monotonic() < deadline:
        if (admission.credits, admission.admitted, admission.reserved) == (0, 0, 0):
            return True
        time.sleep(0.01)
    return False


@pytest.mark.platform
def test_duplicate_hello_is_refused_without_a_row_while_the_first_upload_is_held(tmp_path: Path) -> None:
    with _capture_env(tmp_path) as env:
        body = _HeldBody(_BODY)
        first = env.recorder.begin_final_body(env.owner, "att", body, _facts(len(_BODY)), socket_path=env.socket_path)
        try:
            assert body.reached.wait(hang_guard())
            duplicate = env.recorder.begin_final_body(
                env.owner, "att", BytesBodyRef(_BODY), _facts(len(_BODY)), socket_path=env.socket_path,
            )
            # The duplicate waits one admission deadline for the held upload's cut.
            assert duplicate.handle.wait(hang_guard()).status == "queue_full"
            assert _terminals(env.home) == [], "a duplicate refusal is a reply only"
        finally:
            body.release.set()
        assert first.wait(hang_guard()).status == "available"
        assert _terminals(env.home) == [("att", "available")]
        assert _admission_idle(env.server)


@pytest.mark.platform
def test_worker_that_cannot_restart_fails_queued_and_uploading_captures_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    held, killed, pids = threading.Event(), threading.Event(), []

    def fault(point: str, data: dict[str, object]) -> None:
        if point == "pass1_chunk" and not pids:
            pids.append(data["worker_pid"])
            held.set()
            assert killed.wait(hang_guard())

    class Unstartable(capture.CaptureWorker):
        def start(self) -> None:
            raise OSError("no sandbox")

    with _capture_env(tmp_path, fault_hook=fault, worker_failed_after=0.2) as env:
        transforming = env.recorder.begin_final_body(
            env.owner, "a-transforming", BytesBodyRef(_BODY), _facts(len(_BODY)), socket_path=env.socket_path,
        )
        assert held.wait(hang_guard())
        queued = env.recorder.begin_final_body(
            env.owner, "b-queued", BytesBodyRef(_BODY), _facts(len(_BODY), group_id="call-2"),
            socket_path=env.socket_path,
        )
        assert queued.handle.wait(hang_guard()).status == "uploaded"
        body = _HeldBody(_BODY)
        uploading = env.recorder.begin_final_body(
            env.owner, "c-uploading", body, _facts(len(_BODY), group_id="call-3"), socket_path=env.socket_path,
        )
        assert body.reached.wait(hang_guard())
        # test-contract: seam a replacement child that cannot start.
        monkeypatch.setattr(capture, "CaptureWorker", Unstartable)
        env.server._worker.process.kill()
        killed.set()
        deadline = time.monotonic() + hang_guard()
        while env.server._worker_state != "failed" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert env.server._worker_state == "failed"
        body.release.set()
        # Each admitted capture ends once, with a receiver-written terminal.
        assert transforming.wait(hang_guard()).status == "connection_lost"
        assert queued.wait(hang_guard()).status == "connection_lost"
        assert uploading.handle.wait(hang_guard()).status == "connection_lost"
        assert durable_terminal(env.home, env.owner, "c-uploading") == "connection_lost"
        refused = env.recorder.begin_final_body(
            env.owner, "d-refused", BytesBodyRef(_BODY), _facts(len(_BODY), group_id="call-4"),
            socket_path=env.socket_path,
        )
        assert refused.handle.wait(hang_guard()).status == "receiver_unavailable"
        assert _admission_idle(env.server)
        assert env.server.ledger.snapshot()["file_count"] == 0


@pytest.mark.platform
def test_shutdown_sends_the_last_client_terminal(tmp_path: Path) -> None:
    probe = tmp_path / "probe"
    (probe / "telemetry").mkdir(parents=True, mode=0o700)
    from zeta.telemetry.receiver import store

    store.open_database(database_path(probe))
    floor = measure_retained_files(database_path(probe)).used_bytes
    with _capture_env(tmp_path, max_bytes=floor + 4 * len(_BODY) // 3) as env:
        handle = env.recorder.begin_final_body(
            env.owner, "last", BytesBodyRef(_BODY), _facts(len(_BODY)), socket_path=env.socket_path,
        )
        # Above the cap: the client reads the refusal and records it in its bank.
        assert handle.handle.wait(hang_guard()).status == "capacity_refused"
        Telemetry(capture_home=env.home).shutdown()
        assert _terminals(env.home) == [("last", "capacity_refused")]
