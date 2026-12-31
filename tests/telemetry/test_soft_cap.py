"""Focused tests for ZETA-501 slice 2b sampled soft cap, sole-writer cut, reclaim, and warnings."""

from __future__ import annotations

import base64
import os
import random
import shutil
import sqlite3
import threading
import time
import warnings
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from tests.support.capture import SettlingRecorder, durable_terminal
from tests.support.owned import await_or_fail, hang_guard
from tests.support.sockets import short_socket_path
from zeta.session_incarnation import SessionOwner, create_incarnation, current_owner
from zeta.telemetry.capture_client import BytesBodyRef, CaptureFacts
from zeta.telemetry.health import CapacityState, CapacityWarning
from zeta.telemetry.receiver import content, facts, reader, store
from zeta.telemetry.receiver.app import create_app
from zeta.telemetry.receiver.capacity import (
    CAP_BYTES,
    LOW_WATER_BYTES,
    NORMAL_OVERSHOOT_BYTES,
    CapacityMonitor,
    CapacitySnapshot,
    RetainedMeasurement,
    low_water_bytes,
    measure_retained_files,
    normal_overshoot_bytes,
)
from zeta.telemetry.receiver.capture import CaptureServer
from zeta.telemetry.receiver.paths import database_path
from zeta.telemetry.recorder import ObservationRecorder
from zeta.telemetry.spool import SpoolLedger, UnsafeSpoolError

pytest.importorskip("opentelemetry.proto")
pytest.importorskip("starlette")

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span, Status

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from starlette.testclient import TestClient

HOME_ID = "a" * 32
ROOT = "0123456789abcdef0123456789abcdef"
PROTOBUF = {"content-type": "application/x-protobuf"}


def _make_owner(home: Path, session_id: str = "session") -> SessionOwner:
    sdir = home / "sessions" / session_id
    sdir.mkdir(parents=True, exist_ok=True)
    create_incarnation(sdir)
    owner = current_owner(home, session_id)
    assert owner is not None
    return owner


def _facts(
    wire_bytes: int,
    *,
    media_type: str = "text/plain",
    group_id: str = "call-1",
    attempt_ordinal: int = 0,
    kind: str = "provider_attempt",
) -> CaptureFacts:
    return CaptureFacts(
        method="POST",
        endpoint_class="messages",
        media_type=media_type,
        serializer_version="v2",
        wire_bytes=wire_bytes,
        logical_owner_class="session",
        attempt_ordinal=attempt_ordinal,
        group_id=group_id,
        kind=kind,
    )


def _incompressible_text(seed: int, size: int) -> bytes:
    """Deterministic ASCII payload that stays near-1:1 under zlib level 1."""
    raw = random.Random(seed).randbytes((size * 3) // 4 + 16)
    return base64.b64encode(raw)[:size]


def _otlp_batch(count: int, *, start_ns: int, trace_seed: int = 1, target_bytes: int = 0) -> bytes:
    import importlib.metadata

    version = importlib.metadata.version("zeta")
    request = ExportTraceServiceRequest()
    rs = request.resource_spans.add()
    for key, val in (("service.name", "zeta"), ("service.version", version), ("zeta.home.id", HOME_ID)):
        rs.resource.attributes.append(KeyValue(key=key, value=AnyValue(string_value=val)))
    ss = rs.scope_spans.add()
    ss.scope.name = "zeta"
    ss.scope.version = version

    def add_span(idx: int) -> None:
        span = Span(
            trace_id=(trace_seed + (idx // 64)).to_bytes(16, "big"),
            span_id=(idx + 1).to_bytes(8, "big"),
            name="chat qwen3:4b",
            kind=Span.SPAN_KIND_INTERNAL,
            start_time_unix_nano=start_ns + idx,
            end_time_unix_nano=start_ns + idx + 100,
            status=Status(code=Status.STATUS_CODE_OK),
        )
        for key, val in (
            ("gen_ai.conversation.id", ROOT),
            ("gen_ai.request.model", "qwen3:4b"),
            ("gen_ai.provider.name", "ollama"),
        ):
            span.attributes.append(KeyValue(key=key, value=AnyValue(string_value=val)))
        span.attributes.append(KeyValue(key="gen_ai.usage.input_tokens", value=AnyValue(int_value=10)))
        ss.spans.append(span)

    for i in range(count):
        add_span(i)
    data = request.SerializeToString()
    idx = count
    while target_bytes and len(data) < target_bytes:
        for _ in range(128):
            add_span(idx)
            idx += 1
        data = request.SerializeToString()
    return data


def _wait_for_capacity(
    monitor: CapacityMonitor,
    predicate: Callable[[CapacitySnapshot], bool],
    *,
    timeout: float,
    message: str,
) -> None:
    ready = threading.Event()
    previous = monitor._on_snapshot

    def observe(snap: CapacitySnapshot) -> None:
        if previous is not None:
            previous(snap)
        if predicate(monitor.snapshot()):
            ready.set()

    monitor._on_snapshot = observe
    try:
        # Check after subscribing so a transition before or during setup is not lost.
        if not predicate(monitor.snapshot()):
            assert ready.wait(timeout=hang_guard(timeout)), message
    finally:
        monitor._on_snapshot = previous


def _row_counts(home: Path) -> tuple[int, int, int, int]:
    with closing(sqlite3.connect(database_path(home))) as db:
        return tuple(
            db.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0]
            for tbl in ("content_observations", "content_refs", "content_blobs", "content_attempts")
        )


def test_constants_and_formulas_match_design() -> None:
    assert CAP_BYTES == 1 << 30
    assert LOW_WATER_BYTES == 896 << 20
    assert NORMAL_OVERSHOOT_BYTES == (2 << 30) + (64 << 20)
    cap32 = 32 << 20
    assert low_water_bytes(cap32) == 28 << 20
    assert normal_overshoot_bytes(cap32) == 66 << 20
    assert cap32 + normal_overshoot_bytes(cap32) == 98 << 20


@pytest.mark.platform
def test_complete_measurement_inode_dedup_unlinked_fds_and_exclusions(tmp_path: Path) -> None:
    """Measure DB/WAL/SHM/journal + named/open/dup/writer-pinned spools once by inode; exclude non-payload files."""
    tdir = tmp_path / "telemetry"
    tdir.mkdir(mode=0o700)
    os.chmod(tdir, 0o700)
    db_path = tdir / "telemetry.sqlite3"
    db_path.write_bytes(b"D" * 4096)
    (tdir / "telemetry.sqlite3-wal").write_bytes(b"W" * 8192)
    (tdir / "telemetry.sqlite3-shm").write_bytes(b"S" * 32768)
    (tdir / "telemetry.sqlite3-journal").write_bytes(b"J" * 2048)
    # Non-payload files must be excluded.
    (tdir / "receiver.lock").write_bytes(b"L" * 1234)
    (tdir / "home-id").write_text(HOME_ID + "\n")

    ledger = SpoolLedger(tdir)
    ledger.open_and_cleanup()
    try:
        sf = ledger.create_file("compressed", ("s", "i"), "att-1")
        ledger.write(sf, b"P" * 5000)
        _dup_fd, release_dup = ledger.duplicate_fd(sf)
        _writer_fd, release_writer = ledger.pin_for_writer(sf)
        try:
            # Named path + open fd + duplicated fd + writer-pinned fd share ONE inode -> counted ONCE.
            m1 = measure_retained_files(db_path, ledger, require_db=True)
            assert m1.db_bytes == 4096
            assert m1.wal_bytes == 8192
            assert m1.shm_bytes == 32768
            assert m1.journal_bytes == 2048
            assert m1.spool_bytes == 5000
            assert m1.used_bytes == 4096 + 8192 + 32768 + 2048 + 5000

            # Unlink named spool while writer_fd and dup_fd stay open -> unlinked inode STILL counted once!
            ledger.purge_file(sf)
            assert not (tdir / sf.name).exists()
            m2 = measure_retained_files(db_path, ledger, require_db=True)
            assert m2.spool_bytes == 5000
            assert m2.used_bytes == m1.used_bytes

            # Release dup_fd; writer_fd still pins the unlinked inode -> still counted!
            release_dup()
            m3 = measure_retained_files(db_path, ledger, require_db=True)
            assert m3.spool_bytes == 5000

            # Release writer_fd -> unlinked inode is finally gone -> spool_bytes drops to 0.
            release_writer()
            m4 = measure_retained_files(db_path, ledger, require_db=True)
            assert m4.spool_bytes == 0
            assert m4.used_bytes == 4096 + 8192 + 32768 + 2048
        finally:
            release_dup()
            release_writer()

        # Unsafe spool entry (mode 0644) fails measurement closed.
        bad = tdir / "capture-stage-unsafe.enc"
        bad.write_bytes(b"bad")
        os.chmod(bad, 0o644)
        with pytest.raises(UnsafeSpoolError):
            measure_retained_files(db_path, ledger, require_db=True)
        bad.unlink()
    finally:
        ledger.close()


@pytest.mark.parametrize("with_ledger", [True, False])
def test_spool_unlinked_by_its_owner_during_measurement_retains_no_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_ledger: bool,
) -> None:
    """A capture stage its owner unlinks between the directory listing and its stat retains nothing; the sample stays valid."""
    tdir = tmp_path / "telemetry"
    tdir.mkdir(mode=0o700)
    os.chmod(tdir, 0o700)
    db_path = tdir / "telemetry.sqlite3"
    db_path.write_bytes(b"D" * 4096)
    stage = tdir / "capture-stage-vanishing.enc"
    fd = os.open(stage, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, b"P" * 5000)
    finally:
        os.close(fd)
    ledger = SpoolLedger(tdir) if with_ledger else None  # no startup cleanup: the stage is live
    listdir = os.listdir

    def listdir_then_owner_unlinks(path):
        names = listdir(path)
        stage.unlink(missing_ok=True)  # the session's encrypted stage removes its ciphertext
        return names

    try:
        monitor = CapacityMonitor(db_path, cap_bytes=1 << 20, ledger=ledger)
        monkeypatch.setattr(os, "listdir", listdir_then_owner_unlinks)
        snap = monitor.sample("timer")
        assert snap.used_bytes == 4096
        assert snap.capacity_warning is None
        assert snap.capacity_state == CapacityState.AVAILABLE
    finally:
        monkeypatch.undo()
        if ledger is not None:
            ledger.close()


@pytest.mark.platform
def test_scaled_32mib_normal_path_real_socket_worker_writer_reclaim_checkpoint_and_low_water_resume(
    tmp_path: Path,
) -> None:
    """Real recorder -> AF_UNIX socket -> worker/spools -> sole writer 32 MiB normal-path proof."""
    cap = 32 << 20
    low = 28 << 20
    ceiling = 98 << 20  # 32 MiB cap + 66 MiB scaled allowance

    home = tmp_path / "home"
    tdir = home / "telemetry"
    tdir.mkdir(parents=True, mode=0o700)
    os.chmod(tdir, 0o700)
    owner = _make_owner(home, "session")
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
    assert recorder is not None
    (tdir / "home-id").write_text(HOME_ID + "\n")
    sock_path = short_socket_path(home, "cap32")

    snapshots: list[CapacitySnapshot] = []
    snapshots_lock = threading.Lock()
    hold_pinned_entered = threading.Event()
    release_pinned = threading.Event()
    release_reclaim = threading.Event()
    pinned_attempt_id = "att-near-cap-pinned"

    def fault_hook(cut: str, info: dict[str, object]) -> None:
        if cut == "before_commit_sql" and info.get("attempt_id") == pinned_attempt_id:
            hold_pinned_entered.set()
            assert release_pinned.wait(timeout=hang_guard(20))

    def make_capture(writer: store.Writer) -> CaptureServer:
        return CaptureServer(tdir, writer, home=home, socket_path=sock_path, fault_hook=fault_hook)

    app = create_app(tdir, HOME_ID, capture_factory=make_capture, max_bytes=cap)
    writer = app.state.writer
    orig_on_snap = writer.capacity._on_snapshot
    admission_cap = cap
    # test-contract: seam vary the sampled cap without shrinking the payload or changing the 32 MiB reclaim checks.
    writer.capacity._cap_bytes = lambda: admission_cap

    def record_snapshot(snap: CapacitySnapshot) -> None:
        with snapshots_lock:
            snapshots.append(snap)
        if orig_on_snap is not None:
            orig_on_snap(snap)

    writer.capacity._on_snapshot = record_snapshot
    orig_maintain_capacity = writer._maintain_capacity

    def gated_maintain_capacity() -> None:
        if not release_reclaim.is_set():
            return
        orig_maintain_capacity()

    writer._maintain_capacity = gated_maintain_capacity  # type: ignore[method-assign]

    try:
        with TestClient(app, base_url="http://127.0.0.1:4323") as client:
            # Begins below cap.
            init_health = client.get("/health").json()["storage"]
            assert init_health["capacity_state"] == "available"
            assert init_health["used_bytes"] < cap
            assert init_health["max_bytes"] == cap
            assert init_health["low_water_bytes"] == low
            assert init_health["normal_overshoot_bytes"] == 66 << 20

            # Seed two 4 MiB incompressible captures (each transform stays well below 32 MiB).
            for idx in range(2):
                payload = _incompressible_text(100 + idx, 4 << 20)
                res = recorder.begin_final_body(
                    owner, f"seed-{idx}", BytesBodyRef(payload),
                    _facts(len(payload), group_id=f"seed-{idx}"), socket_path=sock_path,
                ).wait(timeout=hang_guard(30))
                assert res.status == "available"

            # Proportionally scaled 256 KiB OTLP data (seeds 90-day scalar rollups and checkpoints seed WAL -> ~8.5 MiB DB).
            otlp_body = _otlp_batch(10, start_ns=time.time_ns() - 10_000, target_bytes=256 << 10)
            assert len(otlp_body) >= 256 << 10
            assert client.post("/v1/traces", content=otlp_body, headers=PROTOBUF).status_code == 200
            with closing(sqlite3.connect(database_path(home))) as db:
                rollups_before = db.execute("SELECT sum(spans) FROM hourly_series WHERE group_by='operation'").fetchone()[0]
                assert rollups_before > 0
            assert writer.capacity.admits_raw()
            assert (writer.capacity.snapshot().used_bytes or 0) < 12 << 20

            # Admit the unchanged 22 MiB payload under a cap that fits its 44 MiB
            # charge plus the retained seed. Restore the 32 MiB cap at the pinned
            # copy so the timer measures the originally intended overlap.
            writer.stop_capacity_timer()
            admission_cap = 2 * cap
            writer.capacity.sample("timer")
            big_payload = _incompressible_text(999, 22 << 20)
            h_big = recorder.begin_final_body(
                owner, pinned_attempt_id, BytesBodyRef(big_payload),
                _facts(len(big_payload), group_id="near-cap"), socket_path=sock_path,
            )
            # The two-pass transform can still be progressing after 30 s on loaded Linux.
            # This bounds a hang, not transform latency; the timer starts only after the cut.
            if not hold_pinned_entered.wait(timeout=hang_guard(90)):
                status = h_big.wait(timeout=0).status if h_big.done else "pending"
                pytest.fail(f"near-cap attempt did not reach pinned SQLite copy (capture status: {status})")

            # Restart the real timer only once the admitted SQLite copy is held in flight.
            # DB + WAL + pinned spool must now exceed 32 MiB and latch refusal.
            admission_cap = cap
            writer.start_capacity_timer()
            _wait_for_capacity(
                writer.capacity,
                lambda snap: snap.capacity_state != CapacityState.AVAILABLE,
                timeout=10,
                message="250 ms timer did not latch refusal while pinned spool + SQLite copy exceeded 32 MiB",
            )
            overlap_snap = writer.capacity.snapshot()
            assert overlap_snap.capacity_state in (CapacityState.REFUSING, CapacityState.RECLAIMING)
            assert overlap_snap.used_bytes is not None and overlap_snap.used_bytes > cap
            assert overlap_snap.peak_bytes is not None and overlap_snap.peak_bytes <= ceiling

            # Release the pinned in-flight task (past the sole-writer cut -> must commit and return available!).
            release_pinned.set()
            big_outcome = h_big.wait(timeout=hang_guard(30))
            assert big_outcome.status == "available"

            # While still over cap and refusing (reclaim paused so writer is free for safe control + refusal),
            # submit proportionally scaled 1 MiB concurrent capture -> must get terminal capacity_refused!
            refused_payload = _incompressible_text(500, 1 << 20)
            refused_outcome = recorder.begin_final_body(
                owner, "att-refused-1mib", BytesBodyRef(refused_payload),
                _facts(len(refused_payload), group_id="refused-1mib"), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert refused_outcome.status == "capacity_refused"
            assert refused_outcome.redacted_hash is None
            assert reader.observation_content(home, owner, "refused-1mib", "provider_attempt", 0).status == "unavailable"

            # Now release bounded reclaim + checkpoint to exercise main/WAL overlap and drop strictly below 28 MiB.
            release_reclaim.set()
            writer._reclaim_wake.set()
            writer._queue.wake()
            _wait_for_capacity(
                writer.capacity,
                lambda snap: snap.capacity_state == CapacityState.AVAILABLE,
                timeout=20,
                message="reclaim did not recover strictly below 28 MiB low-water",
            )

            # Verify peak across the entire episode stayed <= 98 MiB and no normal-path overshoot warning fired.
            with snapshots_lock:
                episode_snaps = [s for s in snapshots if s.episode_started_ns is not None]
            assert episode_snaps, "expected at least one refusal episode snapshot"
            max_peak = max(s.peak_bytes for s in episode_snaps if s.peak_bytes is not None)
            assert max_peak > cap
            assert max_peak <= ceiling, f"measured peak {max_peak} exceeded 98 MiB ceiling {ceiling}"
            assert all(s.capacity_warning is None for s in episode_snaps), [s.capacity_warning for s in episode_snaps]

            resumed = writer.capacity.snapshot()
            assert resumed.capacity_state == CapacityState.AVAILABLE
            assert resumed.used_bytes is not None and resumed.used_bytes < low
            assert resumed.last_checkpoint_ns is not None
            assert resumed.peak_bytes is None
            assert resumed.episode_started_ns is None

            # Verify 90-day scalar rollups survived adaptive raw/content reclaim.
            with closing(sqlite3.connect(database_path(home))) as db:
                rollups_after = db.execute("SELECT sum(spans) FROM hourly_series WHERE group_by='operation'").fetchone()[0]
                assert rollups_after == rollups_before

            # Prove strict low-water hysteresis: exact 28 MiB equality does NOT resume, strictly below 28 MiB DOES resume!
            eq_mon = CapacityMonitor(database_path(home), cap_bytes=cap)
            seq = iter([
                RetainedMeasurement(cap + 4096, 0, 0, 0, 0, cap + 4096),  # cross cap -> refusing
                RetainedMeasurement(low, 0, 0, 0, 0, low),                 # exact 28 MiB equality -> MUST NOT resume
                RetainedMeasurement(low - 1, 0, 0, 0, 0, low - 1),         # strictly below 28 MiB -> resumes!
            ])
            eq_mon._measurer = lambda _p, _l: next(seq)
            assert eq_mon.sample("commit").capacity_state == CapacityState.REFUSING
            eq_mon.record_checkpoint(succeeded=True, busy=False, bytes_reduced=True)
            at_low = eq_mon.sample("checkpoint")
            assert at_low.capacity_state != CapacityState.AVAILABLE, "equality at 28 MiB must not resume"
            below_low = eq_mon.sample("checkpoint")
            assert below_low.capacity_state == CapacityState.AVAILABLE

            # After real recovery, a fresh capture succeeds AND flushes the refused attempt's safe r17 control terminal!
            after_payload = b"recovered capture payload"
            ok_after = recorder.begin_final_body(
                owner, "att-after-resume", BytesBodyRef(after_payload),
                _facts(len(after_payload), group_id="after-resume"), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert ok_after.status == "available"
            with closing(sqlite3.connect(database_path(home))) as db:
                term = db.execute(
                    "SELECT status FROM capture_terminals WHERE session=? AND owner=? AND attempt=?",
                    (owner.source_session_id, owner.source_incarnation_id, "att-refused-1mib"),
                ).fetchone()
                assert term == ("capacity_refused",)
                assert db.execute(
                    "SELECT count(*) FROM content_attempts WHERE attempt_id='att-refused-1mib'",
                ).fetchone()[0] == 0
        from zeta.telemetry.owner import HomeOwner

        reclaim = [row for row in reader.iter_operations(home, HomeOwner(HOME_ID))
                   if row['operation_kind'] == 'reclaim']
        decisions = [record['scalar'] for row in reclaim for record in row['records']
                     if record['record_kind'] == 'decision']
        triggers = [entry['trigger'] for entry in decisions]
        assert triggers.index('capacity_refused') < triggers.index('reclaim') < triggers.index('resume')
        assert any(entry['trigger'] == 'checkpoint' and entry['before'] is not None for entry in decisions)
        assert next(entry['after'] for entry in decisions if entry['trigger'] == 'resume') < low
    finally:
        release_pinned.set()
        release_reclaim.set()


@pytest.mark.platform
def test_timer_only_crossing_serialized_acquisition_and_decreasing_current_vs_monotonic_peak(tmp_path: Path) -> None:
    """Off-loop 250 ms timer crossing, serialized acquisition+publication, decreasing current vs monotonic peak."""
    tdir = tmp_path / "telemetry"
    tdir.mkdir(mode=0o700)
    os.chmod(tdir, 0o700)
    cap = 1 << 20  # 1 MiB
    app = create_app(tdir, HOME_ID, max_bytes=cap)
    writer = app.state.writer

    # Part A: Real 250 ms timer-only crossing (no writer commit) off the event loop.
    timer_threads: list[int] = []
    timer_crossed_cap = threading.Event()
    orig_sample = writer.capacity.sample

    def spy_sample(source: str) -> CapacitySnapshot:
        if source == "timer":
            timer_threads.append(threading.get_ident())
        snap = orig_sample(source)
        if (
            source == "timer"
            and snap.capacity_state != CapacityState.AVAILABLE
            and snap.used_bytes is not None
            and snap.used_bytes > cap
        ):
            timer_crossed_cap.set()
        return snap

    writer.capacity.sample = spy_sample  # type: ignore[method-assign]
    spool_path = tdir / "capture-stage-timeronly01.enc"
    with TestClient(app, base_url="http://127.0.0.1:4323"):
        main_tid = threading.get_ident()
        assert writer.capacity.snapshot().capacity_state == CapacityState.AVAILABLE
        fd = os.open(spool_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.write(fd, b"T" * (cap + 65_536))
        finally:
            os.close(fd)
        try:
            start = time.monotonic()
            assert timer_crossed_cap.wait(timeout=hang_guard(10)), (
                "250 ms timer did not latch refusal without a writer commit"
            )
            elapsed = time.monotonic() - start
            # test-contract: latency the real 250 ms timer must detect crossing without a writer commit.
            assert elapsed < 1.5, f"timer took too long: {elapsed:.3f}s"
            assert timer_threads and all(tid != main_tid for tid in timer_threads)
        finally:
            spool_path.unlink(missing_ok=True)

    # Part B: Deterministic race — pause a timer sample during acquisition while a commit sample runs;
    # prove acquisition + publication are serialized so stale low cannot overwrite newer over-cap state.
    db_path = tdir / "race.sqlite3"
    db_path.write_bytes(b"0" * 100)
    timer_in_acquire = threading.Event()
    commit_contended = threading.Event()
    release_timer = threading.Event()
    call_order: list[tuple[str, int]] = []
    before_commit: list[CapacitySnapshot] = []
    current_size = [100]

    def controlled_measure(_p: Path, _l: SpoolLedger | None) -> RetainedMeasurement:
        tid = threading.current_thread().name
        size = current_size[0]
        if tid == "timer-racer":
            timer_in_acquire.set()
            assert release_timer.wait(timeout=hang_guard(30))
        elif tid == "commit-racer":
            # Check publication at acquisition, not the order in which sample() returns.
            before_commit.append(mon.snapshot())
        call_order.append((tid, size))
        return RetainedMeasurement(size, 0, 0, 0, 0, size)

    mon = CapacityMonitor(db_path, cap_bytes=1000, measurer=controlled_measure)
    sample_lock = mon._lock

    class ObserveContention:
        """Signal only after the commit tries and fails to acquire the held lock."""

        def __enter__(self) -> None:
            if sample_lock.acquire(blocking=False):
                return
            if threading.current_thread().name == "commit-racer":
                commit_contended.set()
            sample_lock.acquire()

        def __exit__(self, *_exc: object) -> None:
            sample_lock.release()

    mon._lock = ObserveContention()  # type: ignore[assignment]
    timer_result: list[CapacitySnapshot] = []
    commit_result: list[CapacitySnapshot] = []
    t_timer = threading.Thread(target=lambda: timer_result.append(mon.sample("timer")), name="timer-racer")
    t_commit = threading.Thread(target=lambda: commit_result.append(mon.sample("commit")), name="commit-racer")
    t_timer.start()
    try:
        assert timer_in_acquire.wait(timeout=hang_guard(10))
        current_size[0] = 1500
        t_commit.start()
        assert commit_contended.wait(timeout=hang_guard(10)), "commit must contend for the timer's sample lock"
    finally:
        release_timer.set()
        t_timer.join(timeout=hang_guard(10))
        if t_commit.ident is not None:
            t_commit.join(timeout=hang_guard(10))
    assert not t_timer.is_alive() and not t_commit.is_alive()
    assert call_order == [("timer-racer", 100), ("commit-racer", 1500)]
    assert len(timer_result) == 1
    assert before_commit == timer_result
    assert timer_result[0].capacity_state == CapacityState.AVAILABLE
    assert timer_result[0].used_bytes == 100
    assert commit_result == [mon.snapshot()]
    assert mon.snapshot().capacity_state == CapacityState.REFUSING
    assert mon.snapshot().used_bytes == 1500
    assert mon.snapshot().peak_bytes == 1500

    # Part C: current_bytes decreases after reclaim while episode peak_bytes stays monotonic.
    current_size[0] = 2000
    s_high = mon.sample("timer")
    assert s_high.current_bytes == 2000 and s_high.peak_bytes == 2000

    current_size[0] = 950  # decreased, still >= low_water (875)
    s_lower = mon.sample("reclaim")
    assert s_lower.current_bytes == 950
    assert s_lower.peak_bytes == 2000, "episode peak_bytes must be monotonic while current_bytes decreases"
    assert s_lower.capacity_state == CapacityState.REFUSING


@pytest.mark.platform
@pytest.mark.parametrize("side", ["before_cut", "after_cut_and_lost_ack", "after_cut_owner_deleted"])
def test_sole_writer_admission_cut_both_sides(tmp_path: Path, side: str) -> None:
    """Deterministic race tests on both sides of the sole-writer admission cut."""
    home = tmp_path / "home"
    tdir = home / "telemetry"
    tdir.mkdir(parents=True, mode=0o700)
    os.chmod(tdir, 0o700)
    owner = _make_owner(home, "session")
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
    assert recorder is not None
    sock_path = short_socket_path(home, f"cut-{side[:6]}")

    cap = 1 << 20
    big_spool = tdir / "capture-stage-cutlatch01.enc"
    writer_box: list[store.Writer] = []
    drop_ack_once = [side == "after_cut_and_lost_ack"]
    latched = threading.Event()

    def latch_over_cap() -> None:
        fd = os.open(big_spool, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.write(fd, b"Z" * (cap + 65_536))
        finally:
            os.close(fd)
        snap = writer_box[0].capacity.sample("timer")
        assert snap.capacity_state == CapacityState.REFUSING
        latched.set()

    def hook(cut: str, info: dict[str, object]) -> None:
        if side == "before_cut" and cut == "before_writer_admission_cut" and not latched.is_set():
            latch_over_cap()
        elif side == "after_cut_and_lost_ack":
            if cut == "after_writer_admission_cut" and not latched.is_set():
                latch_over_cap()
            elif cut == "after_commit_before_ack" and drop_ack_once[0]:
                drop_ack_once[0] = False
                raise OSError("simulated lost ack after commit")
        elif side == "after_cut_owner_deleted":
            if cut == "after_writer_admission_cut" and not latched.is_set():
                latch_over_cap()
            elif cut == "before_commit_sql":
                shutil.rmtree(home / "sessions" / "session")

        elif side == "after_cut_and_lost_ack":
            # Hold a read snapshot so reclaim doesn't evict att-cut before we verify readback and replay!
            pass

    writer = store.Writer(database_path(home), max_bytes=cap)
    writer_box.append(writer)
    writer.start()
    server = CaptureServer(tdir, writer, home=home, socket_path=sock_path, fault_hook=hook)
    server.start()
    pinned_reader: sqlite3.Connection | None = None
    try:
        if side != "after_cut_owner_deleted":
            # Pin a read transaction so background reclaim cannot evict the committed row before we verify replay.
            pinned_reader = sqlite3.connect(f"{database_path(home).as_uri()}?mode=ro", uri=True, isolation_level=None)
            pinned_reader.execute("BEGIN")
            pinned_reader.execute("SELECT count(*) FROM content_observations").fetchone()
        body = b'{"safe":"cut-payload"}'
        facts = _facts(len(body), media_type="application/json", group_id="cut-group")
        handle = recorder.begin_final_body(owner, "att-cut", BytesBodyRef(body), facts, socket_path=sock_path)
        if side == "after_cut_owner_deleted":
            # The deleted owner's capture leaves with its session: no durable terminal is written.
            outcome = handle.handle.wait(timeout=hang_guard(20))
            assert server.wait_idle(timeout=hang_guard())
        else:
            outcome = handle.wait(timeout=hang_guard(20))
        assert latched.is_set()

        if side == "before_cut":
            assert outcome.status == "available"
            assert outcome.redacted_hash is not None
            assert server.wait_idle(timeout=5.0)
            # Only our synthetic big_spool should remain; attempt's spools and pinned fd are completely gone.
            assert server.ledger.snapshot()["tracked_fd_count"] == 0
        elif side == "after_cut_and_lost_ack":
            # A failure after the commit cannot replace the ``available`` the commit wrote.
            assert outcome.status == "available"
            assert _row_counts(home) == (1, 1, 1, 1)
            assert reader.observation_content(home, owner, "cut-group", "provider_attempt", 0).status == "available"
            assert server.wait_idle(timeout=5.0)
            # Even while STILL refusing, retrying the exact committed attempt replays "available", NEVER capacity_refused!
            assert not writer.capacity.admits_raw()
            replayed = recorder.begin_final_body(
                owner, "att-cut", BytesBodyRef(body), facts, socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert replayed.status == "available"
            assert replayed.redacted_hash is not None
            # And a DIFFERENT new attempt while still refusing gets terminal capacity_refused.
            other = recorder.begin_final_body(
                owner, "att-new-while-refusing", BytesBodyRef(body),
                _facts(len(body), media_type="application/json", group_id="other"), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert other.status == "capacity_refused"
        else:
            # Past the cut, the commit fails because the owner is gone, never with capacity_refused.
            assert outcome.status == "uploaded"
            assert server.wait_idle(timeout=5.0)
            assert durable_terminal(home, owner, "att-cut") is None
            assert _row_counts(home) == (0, 0, 0, 0)
            assert server.ledger.snapshot()["tracked_fd_count"] == 0
    finally:
        if pinned_reader is not None:
            pinned_reader.execute("ROLLBACK")
            pinned_reader.close()
        big_spool.unlink(missing_ok=True)
        server.close()
        writer.close()


@pytest.mark.platform
def test_restart_above_cap_refuses_until_reclaim_below_low_water(tmp_path: Path) -> None:
    """Restart above cap is unready for raw/content until reclaim+checkpoint reaches strictly below low water."""
    home = tmp_path / "home"
    tdir = home / "telemetry"
    tdir.mkdir(parents=True, mode=0o700)
    os.chmod(tdir, 0o700)
    owner = _make_owner(home, "session")
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
    assert recorder is not None
    sock_path = short_socket_path(home, "restart")

    # Run 1: seed ~2 MiB of content with a high cap, then shut down cleanly.
    w1 = store.Writer(database_path(home), max_bytes=32 << 20)
    w1.start()
    s1 = CaptureServer(tdir, w1, home=home, socket_path=sock_path)
    s1.start()
    try:
        for i in range(4):
            payload = _incompressible_text(10 + i, 512 << 10)
            res = recorder.begin_final_body(
                owner, f"pre-{i}", BytesBodyRef(payload),
                _facts(len(payload), group_id=f"pre-{i}"), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert res.status == "available"
    finally:
        s1.close()
        w1.close()

    # Hold a pinned reader at startup of Run 2 so we can observe startup above cap BEFORE reclaim finishes!
    cap = 1 << 20  # DB is ~2 MiB > 1 MiB cap
    with closing(sqlite3.connect(f"{database_path(home).as_uri()}?mode=ro", uri=True, isolation_level=None)) as pinned:
        pinned.execute("BEGIN")
        pinned.execute("SELECT count(*) FROM content_observations").fetchone()

        w2 = store.Writer(database_path(home), max_bytes=cap, sample_interval=0.05)
        w2.start()
        s2 = CaptureServer(tdir, w2, home=home, socket_path=sock_path)
        s2.start()
        w2.start_capacity_timer()
        try:
            assert not w2.capacity.admits_raw()
            assert w2.capacity.snapshot().capacity_state in (
                CapacityState.REFUSING, CapacityState.RECLAIMING, CapacityState.RECLAIM_STALLED,
            )
            # Raw HELLO must be refused with capacity_refused.
            refused = recorder.begin_final_body(
                owner, "during-restart-refusal", BytesBodyRef(b"blocked"),
                _facts(7, group_id="blocked"), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert refused.status == "capacity_refused"

            # Release the reader; timer wakes reclaim -> deletes oldest content + checkpoints below 7/8 cap -> resumes!
            pinned.execute("ROLLBACK")
            _wait_for_capacity(
                w2.capacity,
                lambda snap: snap.capacity_state == CapacityState.AVAILABLE,
                timeout=15,
                message="restart above cap did not recover below low water after reader release",
            )
            snap = w2.capacity.snapshot()
            assert snap.used_bytes is not None and snap.used_bytes < low_water_bytes(cap)
            assert snap.last_checkpoint_ns is not None

            ok = recorder.begin_final_body(
                owner, "after-restart-resume", BytesBodyRef(b"allowed"),
                _facts(7, group_id="allowed"), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert ok.status == "available"
        finally:
            w2.stop_capacity_timer()
            s2.close()
            w2.close()


@pytest.mark.platform
def test_pinned_reader_warning_exceeding_allowance_and_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real pinned reader makes checkpoint busy -> pinned_reader warning, stays refused past allowance, then recovers."""
    from zeta.telemetry.owner import HomeOwner

    home = tmp_path / "home"
    tdir = home / "telemetry"
    tdir.mkdir(parents=True, mode=0o700)
    os.chmod(tdir, 0o700)
    owner = _make_owner(home, "session")
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
    assert recorder is not None
    (tdir / "home-id").write_text(HOME_ID + "\n")
    sock_path = short_socket_path(home, "pin")

    cap = 1 << 20
    overshoot_ceiling = cap + normal_overshoot_bytes(cap)

    writer = store.Writer(database_path(home), max_bytes=cap, sample_interval=0.05)
    writer.start()
    fact_frames = []

    def track_fact_frame(_connection, packet):
        fact_frames.append(packet)

    server = CaptureServer(tdir, writer, home=home, socket_path=sock_path)
    # test-contract: seam watch raw fact frames on the receiver socket; local writer facts bypass it.
    monkeypatch.setattr(server, '_serve_facts', track_fact_frame)
    server.start()
    writer.start_capacity_timer()
    pin_spool = tdir / "capture-stage-overshootpin.enc"
    try:
        # Commit one small payload well below cap so WAL exists, then pin a real SQLite read transaction.
        res = recorder.begin_final_body(
            owner, "pin-seed", BytesBodyRef(_incompressible_text(7, 64 << 10)),
            _facts(64 << 10, group_id="pin-seed"), socket_path=sock_path,
        ).wait(timeout=hang_guard(20))
        assert res.status == "available"

        pinned = sqlite3.connect(f"{database_path(home).as_uri()}?mode=ro", uri=True, isolation_level=None)
        try:
            pinned.execute("BEGIN")
            pinned.execute("SELECT count(*) FROM content_observations").fetchone()

            # Write a capture payload that creates WAL frames + spool exceeding cap (and then > allowance!).
            fd = os.open(pin_spool, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                os.write(fd, b"P" * (cap + 65_536))
            finally:
                os.close(fd)
            _wait_for_capacity(
                writer.capacity,
                lambda snap: snap.capacity_warning == CapacityWarning.PINNED_READER,
                timeout=10,
                message="pinned reader did not publish pinned_reader warning",
            )
            # Each timer tick retries reclaim: begin_reclaim publishes RECLAIMING until the busy
            # checkpoint stalls it again, so read the state between retries under the step lock.
            # test-contract: seam the writer exposes no public between-reclaim-steps hook.
            with writer._step_lock:
                warned = writer.capacity.snapshot()
            assert warned.capacity_state == CapacityState.RECLAIM_STALLED
            assert warned.warning_since_ns is not None
            refused = recorder.begin_final_body(
                owner, "pin-refused", BytesBodyRef(b"blocked"),
                _facts(7, group_id="pin-refused"), socket_path=sock_path,
            ).wait(timeout=hang_guard(20))
            assert refused.status == "capacity_refused"
            refusal, = [record['scalar'] for row in reader.iter_operations(home, HomeOwner(HOME_ID))
                        if row['operation_kind'] == 'reclaim' for record in row['records']
                        if record['subtype'] == 'capacity_refused']
            assert refusal['before'] <= cap < refusal['after']

            # Grow past cap + normal_overshoot_bytes while pinned_reader is active -> stays pinned_reader (NOT normal_path_overshoot)!
            fd2 = os.open(pin_spool, os.O_WRONLY | os.O_APPEND)
            try:
                os.write(fd2, b"P" * (overshoot_ceiling - cap + 131_072))
            finally:
                os.close(fd2)
            # test-contract: seam sample between reclaim retries, as above.
            with writer._step_lock:
                over = writer.capacity.sample("timer")
            assert over.peak_bytes is not None and over.peak_bytes > overshoot_ceiling
            assert over.capacity_warning == CapacityWarning.PINNED_READER
            assert over.capacity_state == CapacityState.RECLAIM_STALLED
        finally:
            pin_spool.unlink(missing_ok=True)
            pinned.execute("ROLLBACK")
            pinned.close()

        # After reader release + below-low-water checkpoint, episode resumes and clears warning.
        _wait_for_capacity(
            writer.capacity,
            lambda snap: snap.capacity_state == CapacityState.AVAILABLE,
            timeout=10,
            message="pinned reader episode did not recover after reader release",
        )
        recovered = writer.capacity.snapshot()
        assert recovered.capacity_warning is None
        assert recovered.warning_since_ns is None
        assert recovered.peak_bytes is None
        # Closing joins the writer, including its final capacity observation.
    finally:
        writer.stop_capacity_timer()
        server.close()
        writer.close()


    reclaim = [row for row in reader.iter_operations(home, HomeOwner(HOME_ID)) if row['operation_kind'] == 'reclaim']
    stages = [(record['scalar'], row['terminal_kind']) for row in reclaim for record in row['records']
              if record['record_kind'] == 'decision']
    busy = [detail for detail, result in stages if detail['trigger'] == 'checkpoint_busy' and result == 'refused']
    stalled = [detail for detail, result in stages if detail['trigger'] == 'stall' and result == 'success']
    assert busy and all(d['before'] is not None and d['after'] is not None for d in busy)
    assert stalled and all(d['after'] is not None for d in stalled)
    assert fact_frames == []

@pytest.mark.platform
def test_schema_or_page_size_change_warning_and_recovery(tmp_path: Path) -> None:
    """Controlled schema-version or page-size transition publishes schema_or_page_size_change and recovers below low water."""
    home = tmp_path / "home"
    tdir = home / "telemetry"
    tdir.mkdir(parents=True, mode=0o700)
    os.chmod(tdir, 0o700)
    cap = 1 << 20
    overshoot_ceiling = cap + normal_overshoot_bytes(cap)

    writer = store.Writer(database_path(home), max_bytes=cap)
    writer.start()
    try:
        # Enter an episode, then apply a controlled schema/page-size change.
        writer.capacity.observe_db_layout(user_version=8, schema_version=999, page_size=8192)
        spool = tdir / "capture-stage-schemachange.enc"
        fd = os.open(spool, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.write(fd, b"S" * (overshoot_ceiling + 65_536))
        finally:
            os.close(fd)
        try:
            snap = writer.capacity.sample("timer")
            assert snap.capacity_state in (CapacityState.REFUSING, CapacityState.RECLAIMING, CapacityState.RECLAIM_STALLED)
            assert snap.capacity_warning == CapacityWarning.SCHEMA_OR_PAGE_SIZE_CHANGE
            assert snap.warning_since_ns is not None
            assert snap.peak_bytes is not None and snap.peak_bytes > overshoot_ceiling
            # Even after exceeding normal allowance, warning stays schema_or_page_size_change (excluded from normal bound).
            snap2 = writer.capacity.sample("timer")
            assert snap2.capacity_warning == CapacityWarning.SCHEMA_OR_PAGE_SIZE_CHANGE
            assert not writer.capacity.admits_raw()
            _wait_for_capacity(
                writer.capacity,
                lambda snap: snap.capacity_state == CapacityState.RECLAIM_STALLED,
                timeout=10,
                message="reclaim did not stall with the external spool still present",
            )
        finally:
            spool.unlink(missing_ok=True)

        # External unlink does not wake the writer. In the receiver the timer
        # discovers it; a standalone Writer must explicitly start that timer.
        writer.start_capacity_timer()
        _wait_for_capacity(
            writer.capacity,
            lambda snap: snap.capacity_state == CapacityState.AVAILABLE,
            timeout=10,
            message="schema_or_page_size_change episode did not recover after checkpoint below low water",
        )
        recovered = writer.capacity.snapshot()
        assert recovered.last_checkpoint_ns is not None
        assert recovered.used_bytes is not None and recovered.used_bytes < low_water_bytes(cap)
        assert recovered.capacity_warning is None
        assert recovered.warning_since_ns is None
    finally:
        writer.close()


@pytest.mark.platform
def test_measurement_failure_fails_closed_and_recovers_only_after_complete_sample_and_checkpoint(
    tmp_path: Path,
) -> None:
    """Injected measurement failure publishes measurement_failed, never resumes alone, recovers after sample + checkpoint."""
    tdir = tmp_path / "telemetry"
    tdir.mkdir(mode=0o700)
    os.chmod(tdir, 0o700)
    db_path = tdir / "telemetry.sqlite3"
    db_path.write_bytes(b"0" * 4096)

    fail = [True]

    def flaky_measure(path: Path, ledger: SpoolLedger | None) -> RetainedMeasurement:
        if fail[0]:
            raise OSError("injected stat failure")
        return measure_retained_files(path, ledger, require_db=True)

    mon = CapacityMonitor(db_path, cap_bytes=1 << 20, measurer=flaky_measure)
    failed = mon.sample("timer")
    assert failed.capacity_state == CapacityState.RECLAIM_STALLED
    assert failed.capacity_warning == CapacityWarning.MEASUREMENT_FAILED
    assert failed.used_bytes is None
    assert failed.warning_since_ns is not None
    assert not mon.admits_raw()

    # Even once measurement succeeds below low-water, without a checkpoint it MUST NOT resume!
    fail[0] = False
    after_ok_sample = mon.sample("timer")
    assert after_ok_sample.used_bytes == 4096
    assert after_ok_sample.capacity_state == CapacityState.RECLAIM_STALLED
    assert after_ok_sample.capacity_warning == CapacityWarning.MEASUREMENT_FAILED
    assert not mon.admits_raw()

    # Control commit sample also cannot clear refusal.
    mon.record_checkpoint(succeeded=True, busy=False)
    control_sample = mon.sample("control")
    assert control_sample.capacity_state != CapacityState.AVAILABLE

    # Complete below-low-water sample after successful checkpoint resumes cleanly.
    resumed = mon.sample("checkpoint")
    assert resumed.capacity_state == CapacityState.AVAILABLE
    assert resumed.capacity_warning is None
    assert resumed.warning_since_ns is None


def test_normal_path_overshoot_warning_without_crash(tmp_path: Path) -> None:
    """An otherwise normal eligible run exceeding cap + normal_overshoot publishes normal_path_overshoot and recovers."""
    tdir = tmp_path / "telemetry"
    tdir.mkdir(mode=0o700)
    db_path = tdir / "telemetry.sqlite3"
    db_path.write_bytes(b"0" * 4096)

    cap = 1 << 20
    ceiling = cap + normal_overshoot_bytes(cap)
    size = [ceiling + 4096]

    mon = CapacityMonitor(
        db_path,
        cap_bytes=cap,
        measurer=lambda _p, _l: RetainedMeasurement(size[0], 0, 0, 0, 0, size[0]),
    )
    over = mon.sample("commit")
    assert over.capacity_state == CapacityState.REFUSING
    assert over.capacity_warning == CapacityWarning.NORMAL_PATH_OVERSHOOT
    assert over.warning_since_ns is not None
    assert over.peak_bytes == ceiling + 4096
    assert not mon.admits_raw()

    # If a pinned reader is subsequently detected in the same episode, the episode is no longer
    # normal-path eligible and the warning upgrades truthfully to pinned_reader.
    pinned = mon.record_checkpoint(succeeded=False, busy=True)
    assert pinned.capacity_warning == CapacityWarning.PINNED_READER
    assert pinned.capacity_state == CapacityState.RECLAIM_STALLED

    # Reclaims cleanly and clears warning on below-low-water resume after checkpoint.
    size[0] = low_water_bytes(cap) - 1
    mon.record_checkpoint(succeeded=True, busy=False, bytes_reduced=True)
    resumed = mon.sample("checkpoint")
    assert resumed.capacity_state == CapacityState.AVAILABLE
    assert resumed.capacity_warning is None
    assert resumed.warning_since_ns is None
    assert resumed.peak_bytes is None


@pytest.mark.platform
def test_owner_deletion_queued_behind_admitted_commit_purges_before_resume(tmp_path: Path) -> None:
    """Owner deletion arriving while an admitted task is past the cut purges dead owner content before resume."""
    home = tmp_path / "home"
    tdir = home / "telemetry"
    tdir.mkdir(parents=True, mode=0o700)
    os.chmod(tdir, 0o700)
    owner = _make_owner(home, "session")
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
    assert recorder is not None
    sock_path = short_socket_path(home, "own-purge")

    cap = 1 << 20
    big_spool = tdir / "capture-stage-ownpurge01.enc"
    writer_box: list[store.Writer] = []
    did_cut = threading.Event()

    def hook(cut: str, _info: dict[str, object]) -> None:
        if cut == "after_writer_admission_cut" and not did_cut.is_set():
            did_cut.set()
            fd = os.open(big_spool, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                os.write(fd, b"O" * (cap + 65_536))
            finally:
                os.close(fd)
            assert writer_box[0].capacity.sample("timer").capacity_state == CapacityState.REFUSING
        elif cut == "after_commit_before_ack":
            # Owner is deleted right after commit while refusal is active; request owner purge.
            shutil.rmtree(home / "sessions" / "session")
            writer_box[0].request_owner_purge()
            big_spool.unlink(missing_ok=True)

    writer = store.Writer(database_path(home), max_bytes=cap, sample_interval=0.05)
    writer_box.append(writer)
    writer.start()
    server = CaptureServer(tdir, writer, home=home, socket_path=sock_path, fault_hook=hook)
    server.start()
    writer.start_capacity_timer()
    try:
        body = b'{"safe":"owner-purge-after-cut"}'
        outcome = recorder.begin_final_body(
            owner, "att-owner-purge", BytesBodyRef(body),
            _facts(len(body), media_type="application/json", group_id="own-purge"), socket_path=sock_path,
        ).wait(timeout=hang_guard(20))
        # Task was past the cut and committed before owner deletion; its normal committed ack is preserved.
        assert outcome.status == "available"
        # Resume waits for the queued owner deletion sweep to purge the dead owner's content before AVAILABLE.
        _wait_for_capacity(
            writer.capacity,
            lambda snap: snap.capacity_state == CapacityState.AVAILABLE,
            timeout=10,
            message="reclaim did not resume after queued owner purge",
        )
        assert _row_counts(home) == (0, 0, 0, 0)
        assert reader.observation_content(home, owner, "own-purge", "provider_attempt", 0).status == "deleted"
    finally:
        big_spool.unlink(missing_ok=True)
        writer.stop_capacity_timer()
        server.close()
        writer.close()


@pytest.mark.platform
@pytest.mark.parametrize('deny_checkpoint', [False, True])
def test_reclaim_quantities_at_receiver(tmp_path, deny_checkpoint):
    from zeta.telemetry.owner import HomeOwner

    home = tmp_path / 'home'
    path = database_path(home)
    path.parent.mkdir(parents=True, mode=0o700)
    initialized = store.Writer(path)
    initialized.start()
    initialized.close()
    path.with_name('home-id').write_text(HOME_ID + '\n')
    writer = store.Writer(path, max_bytes=128 << 10)
    with closing(store._connect(path)) as db:
        # No writer thread is active. Drive one real maintenance cut on this connection.
        writer._connection = db
        writer._incremental = db.execute('PRAGMA auto_vacuum').fetchone()[0] == 2
        assert writer._incremental
        with db:
            db.executemany('''INSERT INTO spans (trace_id, span_id, operation, kind, start_ns, end_ns,
                            duration_ns, status, service_version, scope_version)
                            VALUES (zeroblob(16), ?, 'chat', 0, 0, 0, 0, 'ok', ?, 'test')''',
                           [(i.to_bytes(8, 'big'), 'x' * 8192) for i in range(12)])
        rows_before = db.execute('SELECT count(*) FROM spans').fetchone()[0]
        before = measure_retained_files(path, None).used_bytes
        assert writer.capacity.sample('reclaim').used_bytes == before
        assert writer.capacity.begin_reclaim().capacity_state == CapacityState.RECLAIMING
        page_counts = []
        checkpoint = writer._checkpoint_and_vacuum

        def observe_checkpoint():
            page_counts.append(db.execute('PRAGMA page_count').fetchone()[0])
            if deny_checkpoint:
                def authorize(action, argument, *_):
                    return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_PRAGMA and argument == 'wal_checkpoint' else sqlite3.SQLITE_OK

                db.set_authorizer(authorize)
            try:
                return checkpoint()
            finally:
                db.set_authorizer(None)
                page_counts.append(db.execute('PRAGMA page_count').fetchone()[0])
                measured_after.append(measure_retained_files(path, None).used_bytes)

        measured_after = []
        writer._checkpoint_and_vacuum = observe_checkpoint
        if deny_checkpoint:
            with pytest.raises(sqlite3.DatabaseError, match='not authorized') as error:
                writer._size_step(before, 128 << 10)
            assert error.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
        else:
            deleted, _ = writer._size_step(before, 128 << 10)
            assert deleted == rows_before
        remaining = db.execute('SELECT count(*) FROM spans').fetchone()[0]
        assert remaining == 0
        reclaim, = [row for row in reader.iter_operations(home, HomeOwner(HOME_ID)) if row['operation_kind'] == 'reclaim']
        detail, = [r['scalar'] for r in reclaim['records'] if r['subtype'] == 'checkpoint']
        assert detail['deleted_rows'] == rows_before - remaining
        assert detail['before'] == before
        if deny_checkpoint:
            assert reclaim['terminal_kind'] == 'failed'
            assert detail['after'] is None and detail['reclaimed_pages'] is None
        else:
            assert reclaim['terminal_kind'] == 'success'
            assert detail['after'] == measured_after[0] < before
            assert detail['reclaimed_pages'] == page_counts[0] - page_counts[1] > 0


def test_reclaim_does_not_evict_its_own_facts_to_make_progress(tmp_path: Path) -> None:
    from zeta.telemetry.owner import HomeOwner

    home = tmp_path / 'home'
    path = database_path(home)
    path.parent.mkdir(parents=True, mode=0o700)
    initialized = store.Writer(path)
    initialized.start()
    initialized.close()
    path.with_name('home-id').write_text(HOME_ID + '\n')

    writer = store.Writer(path, max_bytes=1 << 20)
    spool = path.with_name('capture-stage-pinned.enc')
    with os.fdopen(os.open(spool, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as f:
        f.truncate(2 << 20)  # Simulate a live spool without writing its payload.

    with closing(store._connect(path)) as db:
        # No writer thread or sampler races this bounded sequence of real SQLite turns.
        writer._connection = db
        writer._incremental = db.execute('PRAGMA auto_vacuum').fetchone()[0] == 2
        assert writer._incremental
        writer._volume.bind_writer_thread()
        facts.startup(db, home, store.SCHEMA_VERSION)
        writer._fact_capacity = writer.capacity.snapshot()
        writer.capacity.sample('reclaim')
        assert writer.capacity.snapshot().capacity_state == CapacityState.REFUSING

        for _ in range(8):
            writer._maintain_capacity()
            if not writer._reclaim_should_continue():
                break
        assert not writer._reclaim_should_continue(), 'own checkpoint facts kept the writer in immediate reclaim'
        assert writer.capacity.snapshot().capacity_state == CapacityState.RECLAIM_STALLED

        def triggers() -> list[str]:
            operations = list(reader.iter_operations(home, HomeOwner(HOME_ID)))
            assert operations and all(row['operation_kind'] == 'reclaim' for row in operations)
            return [r['scalar']['trigger'] for row in operations for r in row['records']
                    if r['record_kind'] == 'decision']

        observed = triggers()
        assert {'capacity_refused', 'reclaim', 'checkpoint'} <= set(observed)
        writer.capacity.sample('timer')
        writer._maintain_capacity()
        assert writer.capacity.snapshot().capacity_state == CapacityState.RECLAIM_STALLED
        assert triggers()[:len(observed)] == observed

        spool.unlink()
        writer.capacity.sample('timer')
        writer._maintain_capacity()
        writer._maintain_capacity()  # Publish the resume fact.
        assert writer.capacity.snapshot().capacity_state == CapacityState.AVAILABLE
        assert 'resume' in triggers()


def test_reclaim_records_the_newest_deleted_content_and_spares_receipt_only_series(tmp_path):
    from zeta.telemetry.receiver import content

    path = tmp_path / "telemetry.sqlite3"
    store.open_database(path)
    with closing(store._connect(path)) as db:
        owner = ("session", "i" * 32)
        for group, kind, created in (("old", "tool", 100), ("new", "tool", 300), ("receipt", "attempt_output", 50)):
            db.execute("INSERT INTO content_observations VALUES (?, ?, ?, ?, 0, ?)", (*owner, group, kind, created))
        db.execute("INSERT INTO output_attempts (source_session_id, source_incarnation_id, group_id, next_ordinal, "
                   "terminal, incomplete_reason, pid, birth, series_kind, child_run_id) "
                   "VALUES (?, ?, 'receipt', 0, 'refused', 'output_active_limit', 1, '[]', 'acp_prompt', 'session:1')", owner)
        db.commit()

        def floor() -> int:
            return db.execute("SELECT content_reclaimed_through_ns FROM viewer_meta").fetchone()[0]

        assert floor() == 0
        assert content.delete_oldest_chunk(db, limit=1)[0] == 1
        assert floor() == 100
        db.execute("UPDATE viewer_meta SET content_reclaimed_through_ns = 500")
        db.commit()
        assert content.delete_oldest_chunk(db, limit=1)[0] == 1
        assert floor() == 500  # never lowered
        assert content.delete_oldest_chunk(db)[0] == 0
        assert db.execute("SELECT group_id, series_kind, child_run_id FROM output_attempts").fetchall() == [
            ("receipt", "acp_prompt", "session:1"),
        ]


def _writer_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / "telemetry").mkdir(parents=True, mode=0o700)
    return home


@pytest.mark.asyncio
async def test_writer_survives_maintenance_error_and_keeps_committing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disk-full error in one reclaim step backs off and retries; it never ends the sole writer."""
    from zeta.telemetry.health import Counts
    from zeta.telemetry.receiver.projector import project_request

    home = _writer_home(tmp_path)
    monkeypatch.setattr(store, "MAX_BYTES", 1)  # any database is over this cap: reclaim runs at once
    counts = Counts()
    writer = store.Writer(database_path(home), counts=counts, sample_interval=0.05)
    reclaim = writer._reclaim_step_locked
    failed = threading.Event()

    def full_once(now_ns: int) -> None:
        if not failed.is_set():
            failed.set()
            raise sqlite3.OperationalError("database or disk is full")
        reclaim(now_ns)

    writer._reclaim_step_locked = full_once
    writer.start()
    writer.start_capacity_timer()
    try:
        assert failed.wait(hang_guard(10)), "reclaim never ran above the cap"
        monkeypatch.setattr(store, "MAX_BYTES", 64 << 20)  # the disk is free again
        _wait_for_capacity(
            writer.capacity,
            lambda snap: snap.capacity_state == CapacityState.AVAILABLE,
            timeout=15,
            message="the writer did not reclaim after a maintenance error",
        )
        rows, _ = project_request(_otlp_batch(1, start_ns=time.time_ns()), HOME_ID)
        sequence = await await_or_fail(writer.submit(rows), what="commit after a maintenance error")
        assert sequence == 1
        assert writer.alive
        assert {"kind": "fact", "outcome": "failed", "reason": "store_failed", "count": 1} in counts.view()
    finally:
        writer.stop_capacity_timer()
        writer.close()


def test_health_not_ready_when_writer_dead(tmp_path: Path) -> None:
    """A writer thread that ended makes /health unready and ingest refuse at once instead of hanging."""
    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    app = create_app(directory, HOME_ID)
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        writer = app.state.writer
        assert client.get("/health").json()["ready"] is True
        # test-contract: end the sole writer thread the way an uncaught error would
        writer._queue.put(None)
        writer._thread.join(hang_guard(10))
        assert not writer._thread.is_alive()
        health = client.get("/health").json()
        assert health["ready"] is False, "a dead writer still reports ready"
        assert health["not_ready_reason"] == "writer_stopped"
        refused = client.post("/v1/traces", content=_otlp_batch(1, start_ns=time.time_ns()), headers=PROTOBUF)
        assert refused.status_code == 503
        observations = client.get("/health").json()["health"]["receiver"]["observations"]
        assert {"kind": "otlp_request", "outcome": "rejected", "reason": "stopping", "count": 1} in observations


def test_expired_backlog_reclaim_converges_in_bounded_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Above the cap, an expired backlog is deleted in time-bounded quanta, not one chunk per reclaim pass."""
    home = _writer_home(tmp_path)
    monkeypatch.setattr(store, "MAX_BYTES", 1 << 30)
    rows = 100 * store.PRUNE_CHUNK
    writer = store.Writer(database_path(home), sample_interval=0.05)
    passes: list[list[tuple[int, float]]] = []
    reclaim, age_step = writer._reclaim_step_locked, writer._age_step

    def counted_pass(now_ns: int) -> None:
        passes.append([])
        reclaim(now_ns)

    def timed_age_step(now_ns: int) -> tuple[str | None, int]:
        started = time.monotonic()
        result = age_step(now_ns)
        if passes:
            passes[-1].append((result[1], time.monotonic() - started))
        return result

    writer._reclaim_step_locked = counted_pass
    writer._age_step = timed_age_step
    writer.start()
    try:
        expired = time.time_ns() - (store.RAW_DAYS + 1) * store.DAY_NS
        with closing(sqlite3.connect(database_path(home))) as db, db:
            db.executemany(
                "INSERT INTO span_fingerprints VALUES(?,?,?)",
                ((index.to_bytes(16, "big"), index.to_bytes(8, "big"), expired + index) for index in range(rows)),
            )
        cap = 4 << 20
        assert measure_retained_files(database_path(home), None).used_bytes > cap
        monkeypatch.setattr(store, "MAX_BYTES", cap)
        # Sample now, so the wait below cannot pass on the stale snapshot taken before the backlog existed.
        assert writer.capacity.sample("timer").capacity_state != CapacityState.AVAILABLE
        writer.start_capacity_timer()
        _wait_for_capacity(
            writer.capacity,
            lambda snap: snap.capacity_state == CapacityState.AVAILABLE,
            timeout=60,
            message="reclaim did not reach the low-water mark",
        )
        assert writer.capacity.snapshot().used_bytes < low_water_bytes(cap)
    finally:
        writer.stop_capacity_timer()
        writer.close()
    # Each pass vacuums up to VACUUM_PAGES pages, so freeing the backlog's pages takes few passes.
    assert len(passes) <= rows // store.PRUNE_CHUNK, f"{len(passes)} reclaim passes for {rows} expired rows"
    age_passes = [steps for steps in passes if sum(deleted for deleted, _ in steps)]
    deleted = sum(deleted for steps in age_passes for deleted, _ in steps)
    assert deleted >= rows // 2
    # One chunk per pass needs `deleted / PRUNE_CHUNK` passes; a quantum deletes many chunks per pass.
    assert len(age_passes) <= deleted // (4 * store.PRUNE_CHUNK), f"{len(age_passes)} age passes for {deleted} rows"
    longest_chunk = max(seconds for steps in age_passes for _, seconds in steps)
    for steps in age_passes:
        assert sum(seconds for _, seconds in steps) <= content.WRITER_QUANTUM_SECONDS + longest_chunk
