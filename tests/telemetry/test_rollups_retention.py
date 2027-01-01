from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.support.owned import await_or_fail
from zeta.telemetry.capture_client import SeriesJoin
from zeta.telemetry.health import health_view
from zeta.telemetry.receiver import _schema, reader, store
from zeta.telemetry.receiver.capacity import CapacityTimer, measure_retained_files
from zeta.telemetry.receiver.paths import RAW_DAYS
from zeta.telemetry.receiver.projector import SPAN_COLUMNS
from zeta.telemetry.receiver.store import Writer, open_database

DAY = 86_400 * 10**9


def span(trace: int, start: int, *, operation: str = "chat", duration: int = 10, session: str | None = None) -> dict:
    row = dict.fromkeys(SPAN_COLUMNS)
    row.update(
        trace_id=trace.to_bytes(16, "big"), span_id=(trace + 1).to_bytes(8, "big"),
        parent_span_id=None, operation=operation, kind=1, start_ns=start,
        end_ns=start + duration, duration_ns=duration, status="ok", session_id=session,
        service_version="test", scope_version="test", events=[], provider="p",
        request_model="m", input_tokens=2, output_tokens=3, total_tokens=5,
    )
    return row


async def write(path: Path, rows: list[dict], clock: int) -> None:
    writer = Writer(path, clock_ns=lambda: clock)
    writer.start()
    try:
        await await_or_fail(writer.submit(rows), what="rollup commit")
    finally:
        await asyncio.to_thread(writer.close)


async def submit(writer: Writer, rows: list[dict], what: str) -> int:
    return await await_or_fail(writer.submit(rows), what=what)


def test_rollups_survive_raw_age_pruning_and_duplicates_do_not_change_them(tmp_path: Path) -> None:
    home = tmp_path / "home"
    directory = home / "telemetry"
    directory.mkdir(parents=True)
    path = directory / "telemetry.sqlite3"
    open_database(path)
    now = 200 * DAY
    old = span(1, now - 15 * DAY, duration=20)
    recent = span(2, now - DAY, duration=40)
    asyncio.run(write(path, [old, recent], now - 2 * DAY))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM spans").fetchone()[0] == 2
        before = db.execute("SELECT sum(spans), sum(duration_ns) FROM hourly_series WHERE group_by='operation'").fetchone()
        assert before == (2, 60)
        assert db.execute("SELECT spans, duration_ns FROM hourly_series WHERE group_by='operation' ORDER BY hour_ns").fetchall() == [(1, 20), (1, 40)]
    # the old span ages out of raw and of the fingerprints; its late duplicate is refused, the recent one deduplicated
    asyncio.run(write(path, [old, recent], now))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM spans").fetchone()[0] == 1
        assert db.execute("SELECT sum(spans), sum(duration_ns) FROM hourly_series WHERE group_by='operation'").fetchone() == before
    status = reader.status(home, None, {"receiver": None, "receiver_version": None, "last_export": None, "last_export_ns": None, "health": health_view()})
    assert status["oldest_raw_ns"] == recent["start_ns"]
    assert status["oldest_rollup_ns"] is not None


def test_non_chat_model_metadata_does_not_create_model_rows(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.sqlite3"
    open_database(path)
    row = span(1, 1, operation="turn")
    writer = Writer(path, clock_ns=lambda: 1)
    writer.start()
    try:
        asyncio.run(submit(writer, [row], "family purity commit"))
        assert writer._connection.execute("SELECT count(*) FROM hourly_models").fetchone()[0] == 0
    finally:
        asyncio.run(asyncio.to_thread(writer.close))


def test_rollup_dimensions_and_histogram_are_bounded(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.sqlite3"
    open_database(path)
    asyncio.run(write(path, [span(i, i + 1, duration=i + 1) for i in range(1, 100)], 1_000_000))
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM hourly_series WHERE group_by='operation'").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM hourly_latency").fetchone()[0] > 0


NOW = 200 * DAY
A, B = "a" * 32, "b" * 32


def _measured_minus_one(path: Path) -> int:
    return measure_retained_files(path).used_bytes - 1


@dataclass(frozen=True)
class Case:
    """One storage-bounds contract row: seed, start the receiver, run ``maintenance_step`` at ``NOW``, check."""

    id: str
    expect: dict[str, int]  # a table's row count, or a ``PRAGMA``/``SELECT`` scalar
    result: dict[str, Any] = field(default_factory=dict)  # a subset of the last step's result
    seed: tuple[dict, ...] = ()  # spans written before startup, at clock 0
    schema: int | None = None  # when set, seed an existing database at this version
    start_at_now: bool = False  # startup catch-up runs at NOW instead of clock 0
    chunk: int = store.PRUNE_CHUNK
    orphans: int = 0  # traces and sessions without spans, inserted after startup
    early_orphans: int = 0  # the same, inserted before startup
    vacuum_max: int | None = None  # ``VACUUM_MAX_BYTES`` for the migration
    cap: Callable[[Path], int] | None = None
    steps: int = 0
    late: tuple[dict, ...] = ()  # spans submitted again after the steps


CASES = (
    Case("raw age expiry keeps younger spans", seed=(span(1, NOW - 15 * DAY), span(3, NOW - DAY)), steps=1,
         expect={"spans": 1, "span_fingerprints": 2, "traces": 1}, result={"age_family": "raw"}),
    Case("fingerprints expire with raw spans", seed=(span(1, NOW - 15 * DAY), span(3, NOW - DAY)), steps=2,
         expect={"spans": 1, "span_fingerprints": 1, "hourly_series": 6}, result={"age_family": "fingerprints"}),
    Case("ingest refuses a span older than the fingerprint window", start_at_now=True, late=(span(1, NOW - 15 * DAY),),
         expect={"spans": 0, "span_fingerprints": 0, "hourly_series": 0}),
    Case("fingerprint age expiry after raw", seed=(span(1, NOW - 100 * DAY),), steps=2,
         expect={"spans": 0, "span_fingerprints": 0, "hourly_series": 3}, result={"age_family": "fingerprints"}),
    Case("rollup age expiry keeps rollups younger than 90 days", seed=(span(1, NOW - 100 * DAY), span(3, NOW - 30 * DAY)), steps=7,
         expect={"spans": 0, "span_fingerprints": 0, "hourly_series": 3, "hourly_distinct": 3, "hourly_models": 1, "hourly_latency": 1},
         result={"age_family": None, "caught_up": True}),
    Case("size chunk deletes raw spans first", seed=(span(1, NOW - DAY), span(3, NOW - DAY)), chunk=1, cap=_measured_minus_one, steps=1,
         expect={"spans": 1, "span_fingerprints": 2}, result={"size_family": "raw", "size_rows": 1}),
    Case("cap counts WAL and SHM bytes", seed=(span(1, NOW - DAY),), cap=lambda path: path.stat().st_size + 1, steps=1,
         expect={"span_fingerprints": 1}, result={"over_cap": True, "cap_state": "pruning"}),
    Case("stall at a 172,031-byte cap keeps the other families", seed=(span(1, NOW - DAY, session=A),), cap=lambda path: 172_031, steps=1,
         expect={"spans": 0, "traces": 0, "sessions": 0, "span_fingerprints": 1, "hourly_series": 3},
         result={"size_family": "raw", "over_cap": True, "stalled": True}),
    Case("no second size victim after a stall", seed=(span(1, NOW - DAY), span(3, NOW - DAY)), chunk=1, cap=_measured_minus_one, steps=2,
         expect={"spans": 1, "span_fingerprints": 2}, result={"size_rows": 0, "over_cap": True, "stalled": True}),
    Case("size chunk that frees pages does not stall", seed=tuple(span(2 * i + 1, NOW - DAY) for i in range(400)), chunk=200,
         cap=_measured_minus_one, steps=1, expect={"spans": 200}, result={"size_rows": 200, "stalled": False}),
    Case("orphan sweep is bounded by the chunk", orphans=3, chunk=1, steps=1, expect={"traces": 2, "sessions": 2}),
    Case("orphan sweep completes over steps", orphans=3, chunk=1, steps=3, expect={"traces": 0, "sessions": 0}),
    Case("logical age and orphan cleanup is idempotent", seed=(span(1, NOW - 15 * DAY, session=A),), orphans=2, steps=5,
         expect={"spans": 0, "span_fingerprints": 0, "traces": 0, "sessions": 0, "hourly_series": 3},
         result={"age_rows": 0, "size_rows": 0, "caught_up": True, "cap_state": "within_cap"}),
    Case("a clean key before an orphan does not end startup catch-up", seed=(span(1, NOW - DAY, session=A),), early_orphans=1,
         chunk=1, expect={"spans": 1, "traces": 1, "sessions": 1}),
    Case("expired span removes its session projection in the same step",
         seed=(span(1, NOW - 15 * DAY, session=A), span(3, NOW - DAY, session=B)), chunk=1, steps=1,
         expect={"spans": 1, "traces": 1, "sessions": 1}),
    Case("schema 1 migrates to incremental vacuum", schema=1, seed=(span(1, NOW - DAY),),
         expect={"PRAGMA auto_vacuum": 2, "PRAGMA user_version": store.SCHEMA_VERSION, "spans": 1, "hourly_series": 3}),
    Case("schema 2 migrates to incremental vacuum", schema=2, seed=(span(1, NOW - DAY),),
         expect={"PRAGMA auto_vacuum": 2, "PRAGMA user_version": store.SCHEMA_VERSION, "spans": 1, "hourly_series": 3}),
    Case("a file over the vacuum bound migrates without vacuum", schema=2, seed=(span(1, NOW - DAY),), vacuum_max=0,
         expect={"PRAGMA auto_vacuum": 0, "PRAGMA user_version": store.SCHEMA_VERSION, "spans": 1, "hourly_series": 3}),
    Case("schema 3 migrates to an indexed span range", schema=3, seed=(span(1, NOW - DAY),),
         expect={"PRAGMA auto_vacuum": 2, "PRAGMA user_version": store.SCHEMA_VERSION, "SELECT schema_version FROM viewer_meta": 10,
                 "SELECT start_ns FROM spans": NOW - DAY, "SELECT sum(spans) FROM hourly_series": 3}),
    Case("late duplicate after a migrated prune is not recounted", schema=2, seed=(span(1, NOW - 30 * DAY),), start_at_now=True,
         late=(span(1, NOW - 30 * DAY),),
         expect={"spans": 0, "span_fingerprints": 0, "SELECT sum(spans) FROM hourly_series WHERE group_by='operation'": 1}),
    Case("startup catches up over several steps", seed=tuple(span(2 * i + 1, NOW - 20 * DAY) for i in range(3)), chunk=1,
         start_at_now=True, expect={"spans": 0, "span_fingerprints": 0}),
)


def _old_database(path: Path, schema: int, rows: tuple[dict, ...]) -> None:
    """Create a database from the DDL of an older receiver."""
    db = sqlite3.connect(path)
    try:
        if schema >= 3:
            db.execute("PRAGMA auto_vacuum = INCREMENTAL")
        db.executescript(store.SCHEMA)
        if schema >= 2:
            for statement in store.MIGRATIONS_2:
                db.execute(statement)
        if schema >= 3:
            for statement in _schema.V3_SCHEMA:
                if statement.strip():
                    db.execute(statement)
            for row in rows:
                store._project_rollup(db, row)
        if schema >= 4:
            db.execute("CREATE INDEX spans_start ON spans(start_ns)")
        columns = [column[1] for column in db.execute("PRAGMA table_info(spans)")]
        db.executemany(f"INSERT INTO spans ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
                       [[row.get(column) for column in columns] for row in rows])
        db.execute("INSERT INTO viewer_meta (singleton, schema_version) VALUES (1, ?)", (schema,))
        db.execute(f"PRAGMA user_version = {schema}")
        db.commit()
        assert db.execute("PRAGMA auto_vacuum").fetchone()[0] == (2 if schema >= 3 else 0)
    finally:
        db.close()


class _FastCapacityTimer(CapacityTimer):
    def __init__(self, monitor: Any, *, interval_seconds: float) -> None:
        super().__init__(monitor, interval_seconds=0.001)


def _insert_orphans(connection: sqlite3.Connection, count: int) -> None:
    """Traces and sessions without spans, keyed after every seeded trace and session."""
    for index in range(count):
        trace = (1_000 + index).to_bytes(16, "big")
        connection.execute("INSERT INTO traces (trace_id, first_ns, last_ns, status) VALUES (?, 1, 1, 'ok')", (trace,))
        connection.execute("INSERT INTO sessions (root_session_id, first_ns, last_ns, last_trace_id, last_span_id) "
                           "VALUES (?, 1, 1, ?, ?)", (f"f{index:031x}", trace, bytes(8)))
    connection.commit()


async def _drive(case: Case, directory: Path, monkeypatch) -> tuple[dict | None, list[tuple[bool, bool]]]:
    from zeta.telemetry.receiver.app import create_app

    path = directory / "telemetry.sqlite3"
    loop, loop_thread = asyncio.get_running_loop(), threading.current_thread()
    calls: list[tuple[bool, bool]] = []  # per startup call: (off the loop thread, the loop ran a callback meanwhile)

    def recorded(function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            off_loop, loop_ran = threading.current_thread() is not loop_thread, False
            if off_loop:
                with contextlib.suppress(TimeoutError):
                    loop_ran = asyncio.run_coroutine_threadsafe(asyncio.sleep(0, True), loop).result(timeout=10)
            calls.append((off_loop, loop_ran))
            return function(*args)
        return call

    monkeypatch.setattr(store, "open_database", recorded(store.open_database))
    monkeypatch.setattr(Writer, "maintenance_step", recorded(Writer.maintenance_step))
    app = create_app(directory, "f" * 32)
    writer = app.state.writer
    writer._clock_ns = lambda: NOW if case.start_at_now else 0
    result = None
    async with app.router.lifespan_context(app):
        startup_calls = list(calls)
        # the timer's reclaim over the patched cap would delete rows beside the steps under test
        await asyncio.to_thread(writer.stop_capacity_timer)
        _insert_orphans(writer._connection, case.orphans)
        if case.cap is not None:
            monkeypatch.setattr(store, "MAX_BYTES", case.cap(path))
        for _ in range(case.steps):
            result = writer.maintenance_step(NOW)
        if case.late:
            await submit(writer, list(case.late), "late duplicate commit")
    return result, startup_calls


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_storage_bounds_contract(case: Case, tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("starlette")
    path = tmp_path / "telemetry.sqlite3"
    # a capacity timer tick every millisecond: a tick over the patched cap must not reclaim beside the steps
    monkeypatch.setattr(store, "CapacityTimer", _FastCapacityTimer)
    monkeypatch.setattr(store, "PRUNE_CHUNK", case.chunk)
    if case.vacuum_max is not None:
        monkeypatch.setattr(store, "VACUUM_MAX_BYTES", case.vacuum_max)
    if case.schema is not None:
        _old_database(path, case.schema, case.seed)
    elif case.seed:
        open_database(path)
        asyncio.run(write(path, list(case.seed), 0))
    if case.early_orphans:
        with contextlib.closing(sqlite3.connect(path)) as db:
            _insert_orphans(db, case.early_orphans)
    result, startup_calls = asyncio.run(_drive(case, tmp_path, monkeypatch))
    if case.result:
        assert result is not None and {key: result[key] for key in case.result} == case.result
    with contextlib.closing(sqlite3.connect(path)) as db:
        if case.schema == 3:
            plan = [row[3] for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT count(*) FROM spans WHERE start_ns >= ? AND start_ns < ?", (NOW - DAY, NOW),
            )]
            assert any("SEARCH spans" in step and "INDEX spans_start " in step for step in plan), plan
            assert not any("SCAN spans" in step for step in plan), plan
            assert db.execute("SELECT name FROM sqlite_master WHERE type='index' AND name='spans_start'").fetchone()
        actual = {key: db.execute(key if key.startswith(("PRAGMA", "SELECT")) else f"SELECT count(*) FROM {key}").fetchone()[0]
                  for key in case.expect}
    assert actual == case.expect
    # migration and catch-up ran on the writer thread, never on the event loop, and the loop kept running meanwhile
    assert startup_calls and set(startup_calls) == {(True, True)}


@pytest.mark.platform
@pytest.mark.parametrize(
    ("fail_at", "error_code"),
    [
        pytest.param(None, None, id="success"),
        pytest.param(1, sqlite3.SQLITE_BUSY, id="first-checkpoint-busy"),
        pytest.param(1, sqlite3.SQLITE_LOCKED, id="first-checkpoint-locked"),
        pytest.param(2, sqlite3.SQLITE_BUSY, id="vacuum-busy"),
        pytest.param(2, sqlite3.SQLITE_LOCKED, id="vacuum-locked"),
        pytest.param(3, sqlite3.SQLITE_BUSY, id="final-checkpoint-busy"),
        pytest.param(3, sqlite3.SQLITE_LOCKED, id="final-checkpoint-locked"),
        pytest.param(3, sqlite3.SQLITE_LOCKED_SHAREDCACHE, id="final-checkpoint-extended-locked"),
        pytest.param(1, sqlite3.SQLITE_IOERR, id="unrelated-error"),
    ],
)
def test_maintenance_checkpoint_contention(tmp_path, monkeypatch, fail_at, error_code):
    checkpoint = "PRAGMA wal_checkpoint(TRUNCATE)"
    vacuum = f"PRAGMA incremental_vacuum({store.VACUUM_PAGES})"
    statements = []
    injected = sqlite3.OperationalError("injected SQLite failure")
    injected.sqlite_errorcode = error_code
    armed = False
    connect = sqlite3.connect

    class Connection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if armed and sql in (checkpoint, vacuum):
                statements.append(sql)
                if len(statements) == fail_at:
                    raise injected
            return super().execute(sql, parameters)

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(*args, factory=Connection, **kwargs))
    now = NOW
    writer = Writer(tmp_path / "telemetry.sqlite3", clock_ns=lambda: now)
    writer.start()
    try:
        previous_checkpoint = writer.storage_status["last_checkpoint_ns"]
        now += 1
        armed = True
        if error_code == sqlite3.SQLITE_IOERR:
            with pytest.raises(sqlite3.OperationalError) as raised:
                writer.maintenance_step(now)
            assert raised.value is injected
        else:
            try:
                result = writer.maintenance_step(now)
            except sqlite3.OperationalError as exc:
                result = exc
            assert isinstance(result, dict), f"maintenance must return normally for checkpoint contention, got {result!r}"
            assert result["size_rows"] == 0
            assert writer.storage_status["last_checkpoint_ns"] == (now if fail_at is None else previous_checkpoint)
        assert statements == [checkpoint, vacuum, checkpoint][:fail_at]
        assert writer._connection.execute("PRAGMA busy_timeout").fetchone() == (store.BUSY_TIMEOUT_MS,)
    finally:
        writer.close()


def test_legacy_oversize_does_not_delete_fresh_raw_to_free_physical_space(tmp_path, monkeypatch):
    path = tmp_path / "telemetry.sqlite3"
    _old_database(path, 2, (span(1, NOW - DAY),))
    monkeypatch.setattr(store, "VACUUM_MAX_BYTES", 0)
    monkeypatch.setattr(store, "MAX_BYTES", path.stat().st_size - 1)
    writer = Writer(path, clock_ns=lambda: NOW)
    writer.start()
    try:
        assert writer._connection.execute("SELECT count(*) FROM spans").fetchone()[0] == 1, "logical size pruning cannot shrink a legacy database"
    finally:
        writer.close()


def test_size_pressure_does_not_delete_unexpired_rollups(tmp_path, monkeypatch):
    path = tmp_path / "telemetry.sqlite3"
    asyncio.run(write(path, [span(1, NOW - 30 * DAY)], 0))
    asyncio.run(write(path, [], NOW))
    monkeypatch.setattr(store, "MAX_BYTES", 1)
    writer = Writer(path, clock_ns=lambda: NOW)
    writer.start()
    try:
        assert writer._connection.execute("SELECT count(*) FROM hourly_series").fetchone()[0] == 3, "size pressure must not erase 90-day rollups"
    finally:
        writer.close()


@pytest.fixture
def reclaimable_db(tmp_path, monkeypatch):
    from zeta.telemetry.receiver import reclaim

    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    directory = tmp_path / "telemetry"
    directory.mkdir()
    path = directory / "telemetry.sqlite3"
    _old_database(path, 2, (span(1, NOW - DAY, session=A),))
    monkeypatch.setattr(store, "VACUUM_MAX_BYTES", 0)
    asyncio.run(write(path, [span(3, NOW - DAY, session=B)], NOW))
    compact_upper_bound = path.stat().st_size + (64 << 10)
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE bloat(payload BLOB)")
        db.execute("INSERT INTO bloat VALUES(zeroblob(4 * 1024 * 1024))")
        db.execute("DROP TABLE bloat")
    monkeypatch.setattr(store, "MAX_BYTES", compact_upper_bound)
    monkeypatch.setattr(reclaim, "MAX_BYTES", compact_upper_bound)
    return path


@pytest.mark.platform
def test_offline_reclaim_compacts_legacy_database_and_preserves_rows(reclaimable_db, capsys):
    import json

    from starlette.testclient import TestClient

    from zeta.cli.main import main
    from zeta.telemetry.health import receiver_health
    from zeta.telemetry.receiver.app import create_app

    path = reclaimable_db
    def health_storage():
        app = create_app(path.parent, "f" * 32)
        app.state.writer._clock_ns = lambda: NOW
        with TestClient(app, base_url="http://127.0.0.1:4323") as client:
            payload = client.get("/health").json()
            status = payload["storage"]
            measured = measure_retained_files(path)
            assert (status["db_bytes"], status["wal_bytes"], status["shm_bytes"]) == (
                measured.db_bytes, measured.wal_bytes, measured.shm_bytes,
            )
            assert status["used_bytes"] == measured.used_bytes
            assert status["max_bytes"] == store.MAX_BYTES
            _, projected, _ = receiver_health(payload)
            assert projected["cap_state"] == status["cap_state"]
            assert projected["logical_bytes"] > 0
            return status["cap_state"]

    def retained_rows():
        with contextlib.closing(sqlite3.connect(path)) as db:
            return [db.execute(f"SELECT * FROM {table} ORDER BY 1,2").fetchall()
                    for table in ("spans", "traces", "sessions", "span_fingerprints", "hourly_series", "viewer_meta")]

    before = retained_rows()
    assert health_storage() == "over_cap_reclaim_required"
    inode, original_size = path.stat().st_ino, path.stat().st_size
    assert main(["otel", "reclaim"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "reclaimed"
    assert result["bytes_before"] == original_size > store.MAX_BYTES >= result["bytes_after"] == path.stat().st_size
    assert path.stat().st_ino == inode
    assert retained_rows() == before
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("PRAGMA auto_vacuum").fetchone() == (2,)
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert health_storage() == "within_cap"


@pytest.mark.platform
@pytest.mark.parametrize("obstruction", ["space", "receiver", "reader", "symlink"])
def test_offline_reclaim_refuses_without_rewriting(reclaimable_db, capsys, monkeypatch, obstruction):
    import fcntl
    import json
    import os
    import shutil
    from types import SimpleNamespace

    from zeta.cli.main import main
    from zeta.telemetry.receiver.process import open_receiver_lock

    path = reclaimable_db
    with contextlib.ExitStack() as stack:
        if obstruction == "space":
            monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
        elif obstruction == "receiver":
            lock = open_receiver_lock(path.parent)
            stack.callback(os.close, lock)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif obstruction == "reader":
            db = stack.enter_context(contextlib.closing(sqlite3.connect(path)))
            db.execute("BEGIN")
            db.execute("SELECT * FROM spans").fetchall()
        else:
            alias = path.with_suffix(".target")
            path.rename(alias)
            path.symlink_to(alias)
        before = path.read_bytes()
        assert main(["otel", "reclaim"]) != 0
        result = json.loads(capsys.readouterr().out)
        assert result["status"] == "refused"
        assert {"space": "free bytes", "receiver": "stop the receiver", "reader": "busy", "symlink": "regular file"}[obstruction] in result["error"]
        assert path.read_bytes() == before


@pytest.mark.platform
def test_offline_reclaim_does_not_claim_success_when_still_over_cap(reclaimable_db, capsys, monkeypatch):
    import json

    from zeta.cli.main import main
    from zeta.telemetry.receiver import reclaim

    monkeypatch.setattr(reclaim, "MAX_BYTES", 1)
    assert main(["otel", "reclaim"]) != 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "still_over_cap"
    assert 1 < result["bytes_after"] == reclaimable_db.stat().st_size < result["bytes_before"]


def _build_v10_database(path: Path) -> None:
    """Create a real schema-v10 database before v11 volume tables exist."""
    from zeta.telemetry.receiver import content, control, facts

    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA auto_vacuum = INCREMENTAL")
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(store.SCHEMA)
        for statement in store.MIGRATIONS_2:
            db.execute(statement)
        for statement in _schema.V3_SCHEMA:
            if statement.strip():
                db.execute(statement)
        db.execute("CREATE INDEX spans_start ON spans(start_ns)")
        for statement in store._V5_SCHEMA:
            db.execute(statement)
        for statement in content.SCHEMA:
            db.execute(statement)
        for statement in content.MIGRATION_7:
            db.execute(statement)
        for statement in control.SCHEMA:
            db.execute(statement)
        for statement in content.ATTEMPT_OUTPUT_SCHEMA:
            db.execute(statement)
        for statement in facts.SCHEMA:
            db.execute(statement)
        db.execute("INSERT INTO viewer_meta (singleton, schema_version) VALUES (1, 10)")
        db.execute("PRAGMA user_version = 10")
        db.commit()
    finally:
        db.close()


def _make_telemetry_dir(home: Path) -> Path:
    import os

    directory = home / "telemetry"
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(directory, 0o700)
    return directory / "telemetry.sqlite3"


def _make_live_owner(home: Path, name: str):
    from zeta.session_incarnation import create_incarnation, current_owner

    root = home / "sessions" / name
    root.mkdir(parents=True, exist_ok=True)
    create_incarnation(root)
    owner = current_owner(home, name)
    assert owner is not None
    return owner


def _make_finalized_spool(
    ledger,
    owner,
    attempt_id: str,
    group_id: str,
    ordinal: int,
    payload_obj: object,
    wire_bytes: int,
    *,
    validated_wire_bytes: int | None = None,
    kind: str = "provider_attempt",
):
    from zeta.telemetry.capture_client import CaptureFacts
    from zeta.telemetry.owner import owner_storage_key
    from zeta.telemetry.receiver import content
    from zeta.telemetry.redaction import canonicalize

    canonical = canonicalize(payload_obj)
    compressed = content._stream_compress_bytes(canonical.data)
    spool = ledger.create_file("compressed", owner_storage_key(owner), attempt_id)
    ledger.write(spool, compressed)
    facts_obj = CaptureFacts(
        method="POST",
        endpoint_class="responses",
        media_type="application/json",
        serializer_version="v1",
        wire_bytes=wire_bytes,
        logical_owner_class="session",
        attempt_ordinal=ordinal,
        group_id=group_id,
        kind=kind,
    )
    obs = content.FinalizedObservation(
        owner=owner,
        attempt_id=attempt_id,
        group_id=group_id,
        kind=kind,
        ordinal=ordinal,
        redacted_hash=canonical.hash,
        canonical_bytes=len(canonical.data),
        compressed_bytes=len(compressed),
        compressed_fd=spool.fd,
        safe_facts_json=facts_obj.to_safe_json(),
        validated_wire_bytes=wire_bytes if validated_wire_bytes is None else validated_wire_bytes,
    )
    return obs, spool, len(canonical.data), len(compressed)


@pytest.mark.platform
@pytest.mark.parametrize("same_hour", [False, True], ids=["earlier-hour", "same-hour"])
def test_v11_current_partial_after_clock_retreat(tmp_path: Path, monkeypatch, same_hour: bool) -> None:
    from zeta.telemetry.receiver import content
    from zeta.telemetry.receiver.capacity import RetainedMeasurement

    db_path = tmp_path / "telemetry" / "telemetry.sqlite3"
    db_path.parent.mkdir()
    owner = _make_live_owner(tmp_path, "a" * 32)
    midnight = 20_000 * DAY
    hour = store.HOUR_NS
    earlier = midnight + hour
    later = midnight + 3 * hour + 1
    clock = [midnight]
    size = [100_000]
    writer = Writer(db_path, clock_ns=lambda: clock[0])
    # test-contract: seam inject deterministic retained-size samples through the normal writer path.
    monkeypatch.setattr(writer.capacity, "_measurer", lambda _p, _l: RetainedMeasurement(
        db_bytes=size[0], wal_bytes=0, shm_bytes=0, journal_bytes=0, spool_bytes=0, used_bytes=size[0],
    ))

    async def record(key: str) -> None:
        await await_or_fail(
            writer.submit_content(content.Observation(owner, key, "tool", 0, {"at": key})),
            what="content commit",
        )

    writer.start()
    try:
        clock[0] = earlier
        asyncio.run(record("early"))
        clock[0] = later
        size[0] = 900_000
        asyncio.run(record("late"))
        partial = writer.storage_status["volume_7d"]["current_partial"]
        assert partial["content"]["accepted_observations"] == 2
        assert partial["retained"]["used_bytes"]["peak"] == 900_000

        clock[0] = later - 1 if same_hour else earlier
        size[0] = 100_000
        writer.maintenance_step(clock[0])
        projection = writer.storage_status["volume_7d"]
        assert projection["last_sample_ns"] == clock[0]
        partial = projection["current_partial"]
        if same_hour:
            assert partial is None, "a mixed hour cannot report exact content or retained totals"
        else:
            assert partial["covered_through_ns"] == clock[0]
            assert partial["content"]["accepted_observations"] == 1, "exclude the future-hour observation"
            assert partial["covered_ns"] == hour
            assert partial["retained"]["used_bytes"] == {
                "start": 100_000, "end": 100_000, "peak": 100_000, "net_change": 0, "peak_excursion": 0,
            }

        clock[0] = later
        writer.maintenance_step(clock[0])
        recovered = writer.storage_status["volume_7d"]["current_partial"]
        assert recovered["covered_through_ns"] == later
        assert recovered["content"]["accepted_observations"] == 2
        assert recovered["retained"]["used_bytes"]["peak"] == 900_000
    finally:
        writer.close()


@pytest.mark.platform
@pytest.mark.parametrize(
    "case_id",
    [
        "migration-rollback-and-retry",
        "fresh-v11-vs-migrated-v10-parity",
        "utc-midnight-clipping-and-window",
        "event-free-covered-vs-uncovered-collecting",
        "nearest-rank-percentiles-7-days",
        "retry-dedup-and-rollback-idempotence",
        "wire-bytes-agreement-and-unknown-source-ref",
        "negative-net-retained-size-change",
        "pruning-keeps-7-complete-days-plus-partial",
        "writer-thread-sole-owner",
    ],
)
def test_v11_volume_accounting_matrix(case_id: str, tmp_path: Path, monkeypatch) -> None:
    """Clock-controlled 10-case v11 volume accounting matrix."""
    import json

    from zeta.telemetry.encrypted_stage import TransformIntegrityError
    from zeta.telemetry.receiver import content, volume
    from zeta.telemetry.receiver.capacity import RetainedMeasurement
    from zeta.telemetry.redaction import canonicalize
    from zeta.telemetry.spool import SpoolLedger

    hour = store.HOUR_NS
    day = store.DAY_NS
    base_day = 20_000 * day  # Exact UTC midnight well after Unix epoch.

    def run_submit_content(writer: Writer, item: content.Observation) -> None:
        async def _go() -> None:
            await await_or_fail(writer.submit_content(item), what="content commit")

        asyncio.run(_go())

    if case_id == "migration-rollback-and-retry":
        path = tmp_path / "telemetry" / "telemetry.sqlite3"
        _build_v10_database(path)
        t0 = base_day + 3 * hour
        real_connect = sqlite3.connect

        class FailingV11Connection(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if "CREATE TABLE hourly_retained_size" in sql:
                    raise sqlite3.OperationalError("injected v11 migration failure")
                return super().execute(sql, parameters)

        # test-contract: seam inject SQLite failure mid-v11 migration to verify transactional rollback
        monkeypatch.setattr(
            sqlite3, "connect", lambda *args, **kwargs: real_connect(*args, factory=FailingV11Connection, **kwargs),
        )
        with pytest.raises(sqlite3.OperationalError, match="injected v11 migration failure"):
            open_database(path, lambda: t0)
        monkeypatch.setattr(sqlite3, "connect", real_connect)

        with contextlib.closing(sqlite3.connect(path)) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (10,)
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name IN ('volume_coverage','hourly_content_volume','hourly_retained_size')"
                )
            }
            assert tables == set()

        open_database(path, lambda: t0)
        with contextlib.closing(sqlite3.connect(path)) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (store.SCHEMA_VERSION,)
            assert db.execute("SELECT schema_version FROM viewer_meta").fetchone() == (10,)
            assert db.execute(
                "SELECT singleton, segment_started_ns, last_sample_ns, first_fully_covered_hour_ns FROM volume_coverage"
            ).fetchone() == (1, t0, t0, None)
        return

    if case_id == "fresh-v11-vs-migrated-v10-parity":
        def run_home(name: str, *, migrate_from_v10: bool) -> str:
            home = tmp_path / name
            db_path = _make_telemetry_dir(home)
            if migrate_from_v10:
                _build_v10_database(db_path)
            owner = _make_live_owner(home, "a" * 32)
            clock = [base_day]
            measured = RetainedMeasurement(
                db_bytes=16_384, wal_bytes=4_096, shm_bytes=32_768,
                journal_bytes=0, spool_bytes=1_024, used_bytes=54_272,
            )
            writer = Writer(db_path, clock_ns=lambda: clock[0])
            writer.capacity._measurer = lambda _p, _l: measured
            ledger = SpoolLedger(db_path.parent)
            writer.attach_capture_ledger(ledger)
            writer.start()
            try:
                clock[0] = base_day + 10 * 10**9
                run_submit_content(writer, content.Observation(owner, "g1", "acp", 0, {"k": "hello"}))
                run_submit_content(writer, content.Observation(owner, "g2", "acp", 0, {"k": "hello"}))
                obs, spool, _, _ = _make_finalized_spool(
                    ledger, owner, "att-1", "fg1", 0, {"msg": "ok"}, wire_bytes=256,
                )
                writer.submit_finalized_sync(obs, spool=spool)
                ledger.purge_attempt(
                    (owner.source_session_id, owner.source_incarnation_id), "att-1",
                )
                clock[0] = base_day + 2 * hour
                writer.maintenance_step(clock[0])
                proj = writer.storage_status["volume_7d"]
                assert proj is not None
                return json.dumps(proj, sort_keys=True, separators=(",", ":"))
            finally:
                writer.close()
                ledger.close()

        fresh_json = run_home("fresh", migrate_from_v10=False)
        migrated_json = run_home("migrated", migrate_from_v10=True)
        assert fresh_json == migrated_json
        return

    if case_id == "utc-midnight-clipping-and-window":
        home = tmp_path / "midnight"
        db_path = home / "telemetry" / "telemetry.sqlite3"
        db_path.parent.mkdir(parents=True)
        owner = _make_live_owner(home, "a" * 32)
        clock = [base_day + 23 * hour + 30 * 60 * 10**9]
        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.start()
        try:
            # 1 minute before UTC midnight -> belongs to base_day (day 0), NOT day 1.
            clock[0] = base_day + day - 60 * 10**9
            run_submit_content(writer, content.Observation(owner, "pre", "tool", 0, {"at": "pre"}))
            # Exact UTC midnight of day 1 -> belongs to day 1.
            clock[0] = base_day + day
            run_submit_content(writer, content.Observation(owner, "at", "tool", 0, {"at": "midnight"}))
            # Advance across days 1..7 to day 8 + 15m so window is [day 1, day 8).
            for d in range(1, 8):
                clock[0] = base_day + (d + 1) * day
                writer.maintenance_step(clock[0])
            clock[0] = base_day + 8 * day + 15 * 60 * 10**9
            run_submit_content(writer, content.Observation(owner, "partial", "tool", 0, {"at": "partial"}))
            writer.maintenance_step(clock[0])
            proj = writer.storage_status["volume_7d"]
            assert proj["state"] == "complete"
            assert proj["window_start_ns"] == base_day + day
            assert proj["window_end_ns"] == base_day + 8 * day
            assert proj["first_fully_covered_hour_ns"] == base_day + day
            assert [d["day_start_ns"] for d in proj["days"]] == [base_day + i * day for i in range(1, 8)]
            # Only the midnight observation landed in day 1; pre-midnight was in expired day 0; partial is separate.
            assert proj["days"][0]["content"]["accepted_observations"] == 1
            assert all(d["content"]["accepted_observations"] == 0 for d in proj["days"][1:])
            assert proj["summary"]["accepted_observations"]["total"] == 1
            assert proj["current_partial"]["day_start_ns"] == base_day + 8 * day
            assert proj["current_partial"]["covered_through_ns"] == clock[0]
            assert proj["current_partial"]["content"]["accepted_observations"] == 1
        finally:
            writer.close()
        return

    if case_id == "event-free-covered-vs-uncovered-collecting":
        home = tmp_path / "coverage"
        db_path = home / "telemetry" / "telemetry.sqlite3"
        db_path.parent.mkdir(parents=True)
        owner = _make_live_owner(home, "a" * 32)
        clock = [base_day]
        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.start()
        try:
            # Day 0: completely covered with zero events.
            clock[0] = base_day + day
            writer.maintenance_step(clock[0])
            # Day 1: one event, completely covered.
            clock[0] = base_day + day + hour
            run_submit_content(writer, content.Observation(owner, "d1", "decision", 0, {"d": 1}))
            clock[0] = base_day + 2 * day + 12 * hour
            writer.maintenance_step(clock[0])
        finally:
            writer.close()

        # Restart 1 second later -> gap inside hour (day 2 + 12h); restarts must NOT bridge coverage.
        clock[0] = base_day + 2 * day + 12 * hour + 10**9
        writer2 = Writer(db_path, clock_ns=lambda: clock[0])
        writer2.start()
        try:
            clock[0] = base_day + 7 * day + 2 * hour
            run_submit_content(writer2, content.Observation(owner, "d7p", "decision", 0, {"d": 7}))
            writer2.maintenance_step(clock[0])
            proj = writer2.storage_status["volume_7d"]
            assert proj["state"] == "collecting"
            assert proj["covered_days"] == 6
            assert proj["uncovered_days"] == 1
            assert proj["covered_hours"] == 167
            assert proj["uncovered_hours"] == 1
            # Day 0 is covered and event-free -> exact zeros.
            day0 = proj["days"][0]
            assert day0["covered"] is True
            assert day0["covered_hours"] == 24
            assert day0["uncovered_hours"] == 0
            assert day0["content"]["accepted_observations"] == 0
            assert day0["content"]["canonical_bytes_known"] == 0
            # Day 2 had a 1-second restart gap -> uncovered and NEVER zero-filled.
            day2 = proj["days"][2]
            assert day2["covered"] is False
            assert day2["covered_hours"] == 23
            assert day2["uncovered_hours"] == 1
            assert day2["content"] is None
            assert day2["retained"] is None
            # Percentiles unavailable while collecting, but current_partial watermark is visible.
            assert proj["summary"]["accepted_observations"]["available"] is False
            assert proj["summary"]["accepted_observations"]["low"] is None
            assert proj["summary"]["accepted_observations"]["p50"] is None
            assert proj["summary"]["accepted_observations"]["p95"] is None
            assert proj["current_partial"]["covered_through_ns"] == clock[0]
            assert proj["current_partial"]["covered_hours"] == 2
            assert proj["current_partial"]["content"]["accepted_observations"] == 1
        finally:
            writer2.close()
        return

    if case_id == "nearest-rank-percentiles-7-days":
        home = tmp_path / "percentiles"
        db_path = _make_telemetry_dir(home)
        owner = _make_live_owner(home, "a" * 32)
        ledger = SpoolLedger(db_path.parent)
        clock = [base_day]
        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.attach_capture_ledger(ledger)
        writer.start()
        try:
            daily_counts = [3, 1, 7, 2, 5, 4, 6]
            daily_canon: list[int] = []
            daily_comp: list[int] = []
            daily_wire: list[int] = []
            for d_idx, count in enumerate(daily_counts):
                d_canon = d_comp = d_wire = 0
                for j in range(count):
                    clock[0] = base_day + d_idx * day + (j + 1) * 60 * 10**9
                    w = 100 * (d_idx + 1) + j
                    obs, spool, c_len, z_len = _make_finalized_spool(
                        ledger, owner, f"att-{d_idx}-{j}", f"g-{d_idx}-{j}", 0,
                        {"day": d_idx, "seq": j, "pad": "x" * (10 * (d_idx + 1) + j)},
                        wire_bytes=w,
                    )
                    writer.submit_finalized_sync(obs, spool=spool)
                    ledger.purge_attempt((owner.source_session_id, owner.source_incarnation_id), f"att-{d_idx}-{j}")
                    d_canon += c_len
                    d_comp += z_len
                    d_wire += w
                daily_canon.append(d_canon)
                daily_comp.append(d_comp)
                daily_wire.append(d_wire)
            clock[0] = base_day + 7 * day
            writer.maintenance_step(clock[0])
            proj = writer.storage_status["volume_7d"]
            assert proj["state"] == "complete"
            assert proj["covered_days"] == 7
            assert proj["covered_hours"] == 168

            def check_pct(entry: dict[str, Any], values: list[int]) -> None:
                ordered = sorted(values)
                assert entry["available"] is True
                assert (entry["low"], entry["p50"], entry["p95"]) == (ordered[0], ordered[3], ordered[6])

            check_pct(proj["summary"]["accepted_observations"], daily_counts)
            check_pct(proj["summary"]["canonical_bytes"], daily_canon)
            check_pct(proj["summary"]["logical_compressed_bytes"], daily_comp)
            check_pct(proj["summary"]["new_unique_blob_bytes"], daily_comp)
            check_pct(proj["summary"]["wire_bytes"], daily_wire)
        finally:
            writer.close()
            ledger.close()
        return

    if case_id == "retry-dedup-and-rollback-idempotence":
        home = tmp_path / "dedup"
        db_path = _make_telemetry_dir(home)
        owner = _make_live_owner(home, "a" * 32)
        ledger = SpoolLedger(db_path.parent)
        clock = [base_day + hour]
        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.attach_capture_ledger(ledger)
        writer.start()
        try:
            payload = {"shared": "same-body-for-dedup"}
            canon = canonicalize(payload)
            comp = content._stream_compress_bytes(canon.data)
            c_len, z_len = len(canon.data), len(comp)

            # 1. First observation: new blob.
            run_submit_content(writer, content.Observation(owner, "g1", "acp", 0, payload))
            p1 = writer.storage_status["volume_7d"]["current_partial"]["content"]
            assert p1["accepted_observations"] == 1
            assert p1["canonical_bytes_known"] == c_len
            assert p1["logical_compressed_bytes_known"] == z_len
            assert p1["new_unique_blob_bytes"] == z_len

            # 2. Distinct observation with identical payload -> shared blob increments unique bytes 0.
            run_submit_content(writer, content.Observation(owner, "g2", "acp", 0, payload))
            p2 = writer.storage_status["volume_7d"]["current_partial"]["content"]
            assert p2["accepted_observations"] == 2
            assert p2["canonical_bytes_known"] == 2 * c_len
            assert p2["logical_compressed_bytes_known"] == 2 * z_len
            assert p2["new_unique_blob_bytes"] == z_len

            # 3. OutputBatch insert + exact replay -> replay increments nothing.
            out_canon = canonicalize(["a", [{"text": "chunk"}]])
            out_comp = content._stream_compress_bytes(out_canon.data)
            batch = content.OutputBatch(owner, "out-1", 0, "success", 123, (1,), out_canon, out_comp, SeriesJoin("provider_attempt"))
            writer.commit_output(batch)
            after_out = dict(writer.storage_status["volume_7d"]["current_partial"]["content"])
            assert after_out["accepted_observations"] == 3
            assert after_out["new_unique_blob_bytes"] == z_len + len(out_comp)
            writer.commit_output(batch)
            assert writer.storage_status["volume_7d"]["current_partial"]["content"] == after_out

            # 4. Finalized capture insert + exact replay -> replay increments nothing.
            obs1, spool1, fc_len, fz_len = _make_finalized_spool(
                ledger, owner, "att-cap-1", "fg-cap-1", 0, {"req": "capture-body"}, wire_bytes=512,
            )
            writer.submit_finalized_sync(obs1, spool=spool1)
            ledger.purge_attempt((owner.source_session_id, owner.source_incarnation_id), "att-cap-1")
            after_cap = dict(writer.storage_status["volume_7d"]["current_partial"]["content"])
            assert after_cap["accepted_observations"] == 4
            assert after_cap["known_wire_bytes"] == 512
            assert after_cap["wire_observations_known"] == 1
            assert after_cap["canonical_bytes_known"] == 2 * c_len + len(out_canon.data) + fc_len
            assert after_cap["new_unique_blob_bytes"] == z_len + len(out_comp) + fz_len

            obs1_retry, spool1_retry, _, _ = _make_finalized_spool(
                ledger, owner, "att-cap-1", "fg-cap-1", 0, {"req": "capture-body"}, wire_bytes=512,
            )
            writer.submit_finalized_sync(obs1_retry, spool=spool1_retry)
            ledger.purge_attempt((owner.source_session_id, owner.source_incarnation_id), "att-cap-1")
            assert writer.storage_status["volume_7d"]["current_partial"]["content"] == after_cap

            # 5. Rollback on before_commit_sql leaves counters unchanged.
            obs2, spool2, _, _ = _make_finalized_spool(
                ledger, owner, "att-cap-rb", "fg-cap-rb", 0, {"req": "rollback-body"}, wire_bytes=777,
            )

            def fail_before_commit(point: str, _fields: dict[str, Any]) -> None:
                if point == "before_commit_sql":
                    raise RuntimeError("injected sql rollback")

            with pytest.raises(RuntimeError, match="injected sql rollback"):
                writer.submit_finalized_sync(obs2, spool=spool2, fault_hook=fail_before_commit)
            ledger.purge_attempt((owner.source_session_id, owner.source_incarnation_id), "att-cap-rb")
            assert writer.storage_status["volume_7d"]["current_partial"]["content"] == after_cap
        finally:
            writer.close()
            ledger.close()
        return

    if case_id == "wire-bytes-agreement-and-unknown-source-ref":
        home = tmp_path / "wire"
        db_path = _make_telemetry_dir(home)
        owner = _make_live_owner(home, "a" * 32)
        ledger = SpoolLedger(db_path.parent)
        clock = [base_day]
        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.attach_capture_ledger(ledger)
        writer.start()
        try:
            # Matching safe_facts.wire_bytes and validated stream wire total counts once.
            clock[0] = base_day + hour
            obs, spool, _, _ = _make_finalized_spool(
                ledger, owner, "att-ok", "fg-ok", 0, {"req": "wire"}, wire_bytes=321, validated_wire_bytes=321,
            )
            writer.submit_finalized_sync(obs, spool=spool)
            ledger.purge_attempt((owner.source_session_id, owner.source_incarnation_id), "att-ok")

            # Mismatched validated wire total fails closed without incrementing counters.
            bad_obs, bad_spool, _, _ = _make_finalized_spool(
                ledger, owner, "att-bad", "fg-bad", 0, {"req": "bad"}, wire_bytes=321, validated_wire_bytes=999,
            )
            with pytest.raises(TransformIntegrityError):
                writer.submit_finalized_sync(bad_obs, spool=bad_spool)
            ledger.purge_attempt((owner.source_session_id, owner.source_incarnation_id), "att-bad")

            # Source-ref observation has unknown canonical, compressed, and wire bytes (never zero).
            ref = content.TranscriptRef(owner, owner.source_session_id, 1, "entry-1", "a" * 64)
            run_submit_content(writer, content.Observation(owner, "sr-1", "logical_call_part", 0, source=ref))

            clock[0] = base_day + 7 * day
            writer.maintenance_step(clock[0])
            proj = writer.storage_status["volume_7d"]
            assert proj["state"] == "complete"
            s = proj["summary"]
            assert s["accepted_observations"]["available"] is True
            assert s["accepted_observations"]["total"] == 2
            assert s["new_unique_blob_bytes"]["available"] is True
            assert s["canonical_bytes"]["available"] is False
            assert s["canonical_bytes"]["known_observations"] == 1
            assert s["canonical_bytes"]["unknown_observations"] == 1
            assert s["canonical_bytes"]["low"] is None
            assert s["logical_compressed_bytes"]["available"] is False
            assert s["logical_compressed_bytes"]["unknown_observations"] == 1
            assert s["wire_bytes"]["available"] is False
            assert s["wire_bytes"]["known_bytes"] == 321
            assert s["wire_bytes"]["known_observations"] == 1
            assert s["wire_bytes"]["unknown_observations"] == 1
            assert s["wire_bytes"]["low"] is None
        finally:
            writer.close()
            ledger.close()
        return

    if case_id == "negative-net-retained-size-change":
        home = tmp_path / "retained"
        db_path = home / "telemetry" / "telemetry.sqlite3"
        db_path.parent.mkdir(parents=True)
        owner = _make_live_owner(home, "a" * 32)
        clock = [base_day + hour]
        samples = [
            RetainedMeasurement(db_bytes=100_000, wal_bytes=20_000, shm_bytes=32_768, journal_bytes=0, spool_bytes=0, used_bytes=152_768),
            RetainedMeasurement(db_bytes=100_000, wal_bytes=300_000, shm_bytes=32_768, journal_bytes=0, spool_bytes=0, used_bytes=432_768),
            RetainedMeasurement(db_bytes=80_000, wal_bytes=0, shm_bytes=32_768, journal_bytes=0, spool_bytes=0, used_bytes=112_768),
        ]
        sample_idx = [0]

        def fake_measure(_p, _l):
            return samples[sample_idx[0]]

        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.capacity._measurer = fake_measure
        writer.start()
        try:
            sample_idx[0] = 1
            clock[0] = base_day + hour + 10 * 10**9
            run_submit_content(writer, content.Observation(owner, "r1", "tool", 0, {"v": 1}))
            run_submit_content(writer, content.Observation(owner, "r2", "effect", 0, {"v": 2}))
            sample_idx[0] = 2
            clock[0] = base_day + hour + 20 * 10**9
            writer.maintenance_step(clock[0])

            proj = writer.storage_status["volume_7d"]
            assert "amplification" not in json.dumps(proj).lower()
            ret = proj["current_partial"]["retained"]
            assert ret["wal_bytes"] == {
                "start": 20_000, "end": 0, "peak": 300_000, "net_change": -20_000, "peak_excursion": 280_000,
            }
            assert ret["used_bytes"] == {
                "start": 152_768, "end": 112_768, "peak": 432_768, "net_change": -40_000, "peak_excursion": 280_000,
            }
            # A failed measurement is not a zero or a stale end value.
            clock[0] += 10**9
            # test-contract: seam inject a failed retained-size measurement only.
            monkeypatch.setattr(writer.capacity, "_measurer", lambda _p, _l: None)
            writer.maintenance_step(clock[0])
            unavailable = writer.storage_status["volume_7d"]["current_partial"]["retained"]["used_bytes"]
            assert unavailable["end"] is None
            assert unavailable["net_change"] is None
            assert unavailable["peak"] == 432_768

            # Global table must have exactly one row for the hour (never duplicated per kind).
            with contextlib.closing(sqlite3.connect(db_path)) as db:
                assert db.execute("SELECT count(*) FROM hourly_retained_size WHERE hour_ns = ?", (base_day + hour,)).fetchone() == (1,)
        finally:
            writer.close()
        return

    if case_id == "pruning-keeps-7-complete-days-plus-partial":
        home = tmp_path / "prune"
        db_path = home / "telemetry" / "telemetry.sqlite3"
        db_path.parent.mkdir(parents=True)
        owner = _make_live_owner(home, "a" * 32)
        clock = [base_day]
        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.start()
        try:
            for d_idx in range(9):
                clock[0] = base_day + d_idx * day + hour
                run_submit_content(writer, content.Observation(owner, f"d-{d_idx}", "version", 0, {"d": d_idx}))
            clock[0] = base_day + 8 * day + 2 * hour
            writer.maintenance_step(clock[0])
            proj = writer.storage_status["volume_7d"]
            assert proj["state"] == "complete"
            assert proj["window_start_ns"] == base_day + day
            assert proj["window_end_ns"] == base_day + 8 * day
            assert proj["summary"]["accepted_observations"]["total"] == 7
            assert proj["current_partial"]["content"]["accepted_observations"] == 1
            with contextlib.closing(sqlite3.connect(db_path)) as db:
                assert db.execute("SELECT count(*) FROM hourly_content_volume WHERE hour_ns < ?", (base_day + day,)).fetchone() == (0,)
                assert db.execute("SELECT count(*) FROM hourly_retained_size WHERE hour_ns < ?", (base_day + day,)).fetchone() == (0,)
                assert db.execute("SELECT count(*) FROM hourly_content_volume WHERE hour_ns >= ?", (base_day + 8 * day,)).fetchone() == (1,)
        finally:
            writer.close()
        return

    if case_id == "writer-thread-sole-owner":
        home = tmp_path / "owner"
        db_path = home / "telemetry" / "telemetry.sqlite3"
        db_path.parent.mkdir(parents=True)
        clock = [base_day + hour]
        writer = Writer(db_path, clock_ns=lambda: clock[0])
        writer.start()
        try:
            before_proj = writer.storage_status["volume_7d"]
            assert writer.volume.owner_thread_id == writer._thread.ident
            assert writer.volume.owner_thread_id != threading.get_ident()
            with contextlib.closing(sqlite3.connect(db_path)) as db:
                with pytest.raises(RuntimeError, match="receiver writer thread"):
                    writer.volume.record_accepted_tx(
                        db, clock[0], content.InsertAccounting(accepted=True, kind="acp", canonical_bytes=10),
                    )
                with pytest.raises(RuntimeError, match="receiver writer thread"):
                    writer.volume.record_sample(db, clock[0] + hour, writer.capacity.snapshot())
                with pytest.raises(RuntimeError, match="receiver writer thread"):
                    writer.volume.start_segment(db, clock[0] + hour, writer.capacity.snapshot())
            # Capacity timer sampling off-writer never writes SQLite or mutates cached projection.
            clock[0] = base_day + 2 * hour
            writer.capacity.sample("timer")
            assert writer.storage_status["volume_7d"] == before_proj
            # Maintenance step runs on the writer thread and advances the cached projection.
            writer.maintenance_step(clock[0])
            assert writer.storage_status["volume_7d"]["last_sample_ns"] == clock[0]
            assert isinstance(volume.nearest_rank_7([7, 1, 5, 2, 6, 3, 4]), tuple)
        finally:
            writer.close()
        return
    raise AssertionError(f"unhandled case: {case_id}")


EXPIRED_FINGERPRINTS = 120_000  # above the rebuild minimum; the row path needs 120 passes of PRUNE_CHUNK


def _seed_fingerprints(path: Path, *, expired: int, live: int) -> None:
    """Seed after the writer started, so the bounded startup catch-up does not prune them first."""
    insert = "INSERT INTO span_fingerprints VALUES(?,?,?)"
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.executemany(insert, ((t.to_bytes(16, "big"), (t + 1).to_bytes(8, "big"), NOW - (RAW_DAYS + 1) * DAY)
                                for t in range(10**6, 10**6 + expired)))
        db.executemany(insert, ((t.to_bytes(16, "big"), (t + 1).to_bytes(8, "big"), NOW - DAY) for t in range(1, live + 1)))
        db.commit()


def _fingerprint_counts(path: Path) -> tuple[int, int]:
    with contextlib.closing(sqlite3.connect(path)) as db:
        return db.execute(
            "SELECT count(*) FILTER (WHERE seen_ns < ?), count(*) FILTER (WHERE seen_ns >= ?) FROM span_fingerprints",
            (NOW - RAW_DAYS * DAY, NOW - RAW_DAYS * DAY),
        ).fetchone()


def test_mostly_expired_fingerprints_are_pruned_in_one_step(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.sqlite3"
    writer = Writer(path, clock_ns=lambda: NOW)
    writer.start()
    try:
        _seed_fingerprints(path, expired=EXPIRED_FINGERPRINTS, live=1_000)
        result = writer.maintenance_step(NOW)
        assert _fingerprint_counts(path) == (0, 1_000), "one step must remove every expired fingerprint and keep the live ones"
        assert (result["age_family"], result["age_rows"]) == ("fingerprints", EXPIRED_FINGERPRINTS)
        assert writer._connection.execute("SELECT count(*) FROM temp.sqlite_master").fetchone() == (0,), "the rebuild drops its temp table"
        # a live fingerprint still deduplicates ingest; a new span is stored
        asyncio.run(submit(writer, [span(1, NOW - DAY), span(5_000, NOW - DAY)], "dedup after rebuild"))
        with contextlib.closing(sqlite3.connect(path)) as db:
            assert db.execute("SELECT trace_id FROM spans").fetchall() == [((5_000).to_bytes(16, "big"),)]
    finally:
        writer.close()


def test_failed_fingerprint_rebuild_rolls_back_to_the_row_path(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "telemetry.sqlite3"
    connect = sqlite3.connect

    class Connection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if sql == "DELETE FROM span_fingerprints":
                raise sqlite3.OperationalError("injected rebuild failure")
            return super().execute(sql, parameters)

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(*args, factory=Connection, **kwargs))
    writer = Writer(path, clock_ns=lambda: NOW)
    writer.start()
    try:
        _seed_fingerprints(path, expired=EXPIRED_FINGERPRINTS, live=1_000)
        result = writer.maintenance_step(NOW)
        assert (result["age_family"], result["age_rows"]) == ("fingerprints", store.PRUNE_CHUNK)
        assert _fingerprint_counts(path) == (EXPIRED_FINGERPRINTS - store.PRUNE_CHUNK, 1_000)
        assert writer._connection.execute("SELECT count(*) FROM temp.sqlite_master").fetchone() == (0,)
    finally:
        writer.close()
