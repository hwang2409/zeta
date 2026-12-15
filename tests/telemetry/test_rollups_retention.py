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
from zeta.telemetry.health import health_view
from zeta.telemetry.receiver import reader, store
from zeta.telemetry.receiver.capacity import measure_retained_files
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
    status = reader.status(home, None, {"receiver": None, "last_export": None, "last_export_ns": None, "health": health_view()})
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
            for statement in store.V3_SCHEMA:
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
