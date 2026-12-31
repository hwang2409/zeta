from __future__ import annotations

import fcntl
import functools
import http.client
import importlib.metadata
import json
import os
import queue
import signal
import sqlite3
import stat
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

from tests.support.capture import SettlingRecorder
from tests.support.processes import wait_readable

pytest.importorskip("opentelemetry.proto")
pytest.importorskip("starlette")

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span, Status

with warnings.catch_warnings():  # starlette warns that its test client prefers httpx2
    warnings.simplefilter("ignore")
    from starlette.testclient import TestClient

from zeta.telemetry.receiver import reader
from zeta.telemetry.receiver import store as store_module
from zeta.telemetry.receiver.app import create_app

VERSION = importlib.metadata.version("zeta")
ROOT = "0123456789abcdef0123456789abcdef"
TRACE = bytes.fromhex("00112233445566778899aabbccddeeff")
PROTOBUF = {"content-type": "application/x-protobuf"}
HOME_ID = "f" * 32


def _value(value: object) -> AnyValue:
    if isinstance(value, bool):
        return AnyValue(bool_value=value)
    if isinstance(value, int):
        return AnyValue(int_value=value)
    return AnyValue(string_value=str(value))


def _attributes(values: dict[str, object]) -> list[KeyValue]:
    return [KeyValue(key=key, value=_value(value)) for key, value in values.items()]


def _span(
    span_id: int,
    *,
    trace: bytes = TRACE,
    parent: int | None = None,
    name: str = "zeta.turn",
    start: int | None = None,
    end: int | None = None,
    status: int = Status.STATUS_CODE_OK,
    attributes: dict[str, object] | None = None,
    events: tuple[Span.Event, ...] = (),
) -> Span:
    if start is None:
        start = time.time_ns() - 100
    if end is None:
        end = start + 100
    return Span(
        trace_id=trace,
        span_id=span_id.to_bytes(8, "big"),
        parent_span_id=parent.to_bytes(8, "big") if parent is not None else b"",
        name=name,
        kind=Span.SPAN_KIND_INTERNAL,
        start_time_unix_nano=start,
        end_time_unix_nano=end,
        status=Status(code=status),
        attributes=_attributes({"gen_ai.conversation.id": ROOT, **(attributes or {})}),
        events=list(events),
    )


def _body(*spans: Span, resource: dict[str, object] | None = None, scope_name: str = "zeta") -> bytes:
    request = ExportTraceServiceRequest()
    resource_spans = request.resource_spans.add()
    resource_spans.resource.attributes.extend(_attributes(resource or {"service.name": "zeta", "service.version": VERSION, "zeta.home.id": HOME_ID}))
    scope_spans = resource_spans.scope_spans.add()
    scope_spans.scope.name = scope_name
    scope_spans.scope.version = VERSION
    scope_spans.spans.extend(spans)
    return request.SerializeToString()


@pytest.fixture
def receiver(tmp_path):
    directory = tmp_path / "telemetry"
    directory.mkdir()
    app = create_app(directory, HOME_ID)
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        yield client, app, directory / "telemetry.sqlite3"


def _sessions(database: Path, **params) -> dict:
    return reader.sessions(database.parents[1], {"start_ns": 0, **params}, lambda result: True)


def _trace(database: Path, trace_id: str) -> dict:
    return reader.trace(database.parents[1], {"trace_id": trace_id}, lambda result: True)


def _rows(database: Path, table: str) -> list[tuple]:
    connection = sqlite3.connect(database)
    try:
        return connection.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()
    finally:
        connection.close()


def _committed_sequence(database: Path) -> int:
    connection = sqlite3.connect(database)
    try:
        return connection.execute("SELECT committed_sequence FROM viewer_meta").fetchone()[0]
    finally:
        connection.close()


def test_receiver_retains_only_allowlisted_metadata(receiver):
    client, _, database = receiver
    secret = "SECRET-CONTENT-MARKER"
    span = _span(
        1,
        name="chat qwen3:4b",
        status=Status.STATUS_CODE_ERROR,
        attributes={
            "gen_ai.request.model": "qwen3:4b",
            "gen_ai.response.model": f"../{secret}",  # fails the model rule
            "gen_ai.provider.name": "ollama",
            "gen_ai.usage.input_tokens": 12,
            "error.type": "TimeoutError",
            "gen_ai.input.messages": secret,  # content key, not allowlisted
            "zeta.custom": secret,
        },
        events=(
            Span.Event(name="gen_ai.client.retry", time_unix_nano=150, attributes=_attributes({
                "gen_ai.retry.attempt": 1, "gen_ai.retry.reason": "overloaded_error", "prompt": secret,
            })),
            Span.Event(name="exception", time_unix_nano=160, attributes=_attributes({"exception.message": secret})),
        ),
    )
    span.status.message = secret
    span.trace_state = secret
    span.links.add(trace_id=TRACE, span_id=(9).to_bytes(8, "big"), attributes=_attributes({"link": secret}))
    body = _body(span, resource={"service.name": "zeta", "service.version": VERSION, "zeta.home.id": HOME_ID, "host.name": secret})

    assert client.post("/v1/traces", content=body, headers=PROTOBUF).status_code == 200

    stored = _trace(database, TRACE.hex())["spans"][0]
    assert stored["operation"] == "chat"
    assert stored["response_model"] == "_invalid"
    assert stored["request_model"] == "qwen3:4b"
    assert stored["error_type"] == "TimeoutError"
    assert [event["name"] for event in stored["events"]] == ["gen_ai.client.retry"]
    dump = "\n".join(sqlite3.connect(database).iterdump())
    assert secret not in dump
    assert "SECRET" not in dump


def test_schema_2_fields_are_closed(receiver):
    client, _, database = receiver
    secret = "SECRET-CONTENT-MARKER"
    chat = _span(1, name="chat qwen3:4b", status=Status.STATUS_CODE_ERROR, attributes={
        "gen_ai.request.model": "qwen3:4b",
        "zeta.error.code": f"rate_limit: {secret}",  # a message, not a closed code
        "gen_ai.usage.cache_read.input_tokens": secret,  # not an integer
        "gen_ai.usage.cache_creation.input_tokens": 4,
        "zeta.response.time_to_first_token": 1_500_000,
        "zeta.retry.count": 2,
    })
    agent = _span(2, name="invoke_agent worker", attributes={
        "zeta.agent.name": "worker", "zeta.agent.run_id": f"{ROOT}:1:{secret}",
        "zeta.agent.parent_run_id": f"{ROOT}:1", "zeta.outcome": secret,
    })
    turn = _span(3, attributes={"zeta.outcome": "turn_limit", "zeta.error.code": "overloaded"})

    assert client.post("/v1/traces", content=_body(chat, agent, turn), headers=PROTOBUF).status_code == 200

    stored = {span["span_id"]: span for span in _trace(database, TRACE.hex())["spans"]}
    chat_row, agent_row, turn_row = (stored[n.to_bytes(8, "big").hex()] for n in (1, 2, 3))
    assert (chat_row["error_code"], chat_row["cache_read_tokens"], chat_row["cache_write_tokens"]) == ("_invalid", 0, 4)
    assert (chat_row["ttft_ns"], chat_row["retry_count"]) == (1_500_000, 2)
    assert (agent_row["run_id"], agent_row["parent_run_id"], agent_row["outcome"]) == ("_invalid", f"{ROOT}:1", "_invalid")
    assert (turn_row["outcome"], turn_row["error_code"], turn_row["run_id"]) == ("turn_limit", "overloaded", None)
    assert secret not in "\n".join(sqlite3.connect(database).iterdump())


def _schema_1_database(path: Path) -> None:
    """A database exactly as the schema-1 receiver left it, with one span, event, trace, and session."""
    connection = sqlite3.connect(path)
    try:
        connection.executescript(store_module.SCHEMA)
        connection.execute("INSERT INTO viewer_meta (singleton, schema_version, committed_sequence) VALUES (1, 1, 1)")
        connection.execute(
            "INSERT INTO spans (trace_id, span_id, operation, kind, start_ns, end_ns, duration_ns, status, session_id, "
            "root_session_id, service_version, scope_version, request_model, input_tokens) "
            "VALUES (?, ?, 'chat', 1, 100, 200, 100, 'ok', ?, ?, 'v', 'v', 'qwen3:4b', 9)",
            (TRACE, (1).to_bytes(8, "big"), ROOT, ROOT),
        )
        connection.execute(
            "INSERT INTO span_events (trace_id, span_id, event_index, name, time_ns, retry_attempt) "
            "VALUES (?, ?, 0, 'gen_ai.client.retry', 150, 1)", (TRACE, (1).to_bytes(8, "big")),
        )
        connection.execute(
            "INSERT INTO traces (trace_id, first_ns, last_ns, root_span_id, root_session_id, status, span_count) "
            "VALUES (?, 100, 200, ?, ?, 'ok', 1)", (TRACE, (1).to_bytes(8, "big"), ROOT),
        )
        connection.execute(
            "INSERT INTO sessions (root_session_id, first_ns, last_ns, last_trace_id, last_span_id, span_count, model_count, "
            "input_tokens) VALUES (?, 100, 200, ?, ?, 1, 1, 9)", (ROOT, TRACE, (1).to_bytes(8, "big")),
        )
        connection.execute("PRAGMA user_version = 1")
        connection.commit()
    finally:
        connection.close()


_V11_SERIES = ("provider", "native", "effect_" + "0" * 24, "acp")


def _v11_database(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A database exactly as the v11 receiver left it, with one output series of each producer kind."""
    # test-contract: seam stop the real migration ladder at v11 to build the previous schema
    with monkeypatch.context() as patch:
        patch.setattr(store_module, "SCHEMA_VERSION", 11)
        patch.setattr(store_module, "V12_SCHEMA", ())
        store_module.open_database(path)
    connection = sqlite3.connect(path)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 11
        for created, group in enumerate(_V11_SERIES):
            connection.execute("INSERT INTO content_observations VALUES (?, ?, ?, 'attempt_output', 0, ?)",
                               (ROOT, "i" * 32, group, created))
            connection.execute("INSERT INTO output_attempts (source_session_id, source_incarnation_id, group_id, "
                               "next_ordinal, terminal, pid, birth) VALUES (?, ?, ?, 1, 'success', 1, '[]')",
                               (ROOT, "i" * 32, group))
        connection.execute("UPDATE viewer_meta SET committed_sequence = 41")
        connection.commit()
    finally:
        connection.close()


def test_v12_migration_keeps_legacy_series_and_checks_the_join_projection(tmp_path, monkeypatch):
    database = tmp_path / "telemetry.sqlite3"
    _v11_database(database, monkeypatch)
    store_module.open_database(database)
    fresh = tmp_path / "fresh.sqlite3"
    store_module.open_database(fresh)
    connection = sqlite3.connect(database)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == store_module.SCHEMA_VERSION == 12
        assert connection.execute(
            "SELECT group_id, series_kind, child_run_id, tool_activity_id FROM output_attempts ORDER BY group_id"
        ).fetchall() == sorted((group, None, None, None) for group in _V11_SERIES)
        # Operations committed before v12 have no join identity; the viewer says so instead of "no activity".
        assert connection.execute(
            "SELECT committed_sequence, join_identity_since_sequence, content_reclaimed_through_ns FROM viewer_meta"
        ).fetchone() == (41, 41, 0)
        assert {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'output_attempts'"
        )} >= {"output_child_run", "output_tool_activity"}
        accepted = [
            ("provider", "provider_attempt", None, None), ("native", "native_tool", None, None),
            ("effect_" + "0" * 24, "effect", None, "activity"), ("acp", "acp_prompt", "root:1:2", None),
            ("acp", "acp_process", "root:1", None),
        ]
        rejected = [
            ("acp", "acp_prompt", None, None), ("acp", "acp_process", "root:1", "activity"),
            ("native", "native_tool", "root:1", None), ("provider", "provider_attempt", None, "activity"),
            ("effect_" + "0" * 24, "effect", None, None), ("acp", None, "root:1", None), ("native", None, None, "activity"),
            ("native", "unknown", None, None),
        ]
        for group, kind, run, activity in accepted + rejected:
            update = ("UPDATE output_attempts SET series_kind = ?, child_run_id = ?, tool_activity_id = ? WHERE group_id = ?",
                      (kind, run, activity, group))
            if (group, kind, run, activity) in accepted:
                connection.execute(*update)
            else:
                with pytest.raises(sqlite3.IntegrityError):
                    connection.execute(*update)
        connection.rollback()
    finally:
        connection.close()
    connection = sqlite3.connect(fresh)
    try:
        assert connection.execute(
            "SELECT join_identity_since_sequence, content_reclaimed_through_ns FROM viewer_meta"
        ).fetchone() == (0, 0)
    finally:
        connection.close()


def test_receiver_start_migrates_a_schema_1_database_and_keeps_its_rows(tmp_path):
    directory = tmp_path / "telemetry"
    directory.mkdir()
    database = directory / "telemetry.sqlite3"
    _schema_1_database(database)
    with pytest.raises(reader.SchemaMismatch):  # serve refuses it and never migrates it
        _trace(database, TRACE.hex())

    app = create_app(directory, "f" * 32)  # receiver start migrates
    app.state.writer._clock_ns = lambda: 0
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        body = _body(_span(2, trace=TRACE, name="chat qwen3:4b", start=300, end=400,
                           attributes={"gen_ai.request.model": "qwen3:4b", "zeta.retry.count": 1}))
        assert client.post("/v1/traces", content=body, headers=PROTOBUF).status_code == 200

    old, new = _trace(database, TRACE.hex())["spans"]
    assert (old["request_model"], old["input_tokens"], old["retry_count"], old["ttft_ns"]) == ("qwen3:4b", 9, None, None)
    assert [event["retry_attempt"] for event in old["events"]] == [1]
    assert new["retry_count"] == 1
    assert _sessions(database)["items"][0]["span_count"] == 2
    connection = sqlite3.connect(database)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == store_module.SCHEMA_VERSION
        assert connection.execute("SELECT schema_version, committed_sequence FROM viewer_meta").fetchone() == (10, 2)
    finally:
        connection.close()


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"\xff\xff\xff", id="malformed protobuf"),
        pytest.param(_body(_span(1), _span(2, name="chat_without_space")), id="unknown operation"),
        pytest.param(_body(_span(1), _span(2, name="chat m1", attributes={"gen_ai.request.model": "m2"})), id="name disagrees"),
        pytest.param(_body(_span(1), _span(2, name="execute_tool rm -rf")), id="invalid suffix"),
        pytest.param(_body(_span(1), _span(2, trace=bytes(16))), id="zero trace id"),
        pytest.param(_body(_span(1), _span(2, start=300, end=200)), id="end before start"),
        pytest.param(_body(_span(1), _span(2, attributes={"zeta.agent.name": "a" * 257})), id="string over 256 bytes"),
        pytest.param(_body(_span(1), scope_name="other"), id="foreign scope"),
    ],
)
def test_invalid_batch_is_rejected_whole(receiver, body):
    client, app, database = receiver

    response = client.post("/v1/traces", content=body, headers=PROTOBUF)

    assert response.status_code == 400
    assert _rows(database, "spans") == []
    assert _committed_sequence(database) == 0
    assert app.state.writer.committed_sequence == 0
    assert client.get("/health").json()["health"]["receiver"]["observations"] == [
        {"kind": "otlp_request", "outcome": "rejected", "reason": "invalid_batch", "count": 1},
    ]


def test_oversize_body_is_refused_while_streaming(receiver):
    client, _, database = receiver

    def chunks():
        for _ in range(9):
            yield b"\0" * (1024 * 1024)

    streamed = client.post("/v1/traces", content=chunks(), headers=PROTOBUF)
    declared = client.post("/v1/traces", content=b"", headers={**PROTOBUF, "content-length": str(8 * 1024 * 1024 + 1)})

    assert streamed.status_code == 413
    assert declared.status_code == 413
    assert _rows(database, "spans") == []


@pytest.mark.parametrize("host", ["localhost:4323", "127.0.0.1:4324", "127.0.0.1", "[::1]:4323", "attacker.example"])
def test_foreign_host_is_refused(receiver, host):
    client, _, database = receiver

    ingest = client.post("/v1/traces", content=_body(_span(1)), headers={**PROTOBUF, "host": host})
    health = client.get("/health", headers={"host": host})

    assert ingest.status_code == 400
    assert health.status_code == 400
    assert _rows(database, "spans") == []


def test_request_shape_rules(receiver):
    client, _, database = receiver
    body = _body(_span(1))

    assert client.post("/v1/traces", content=body, headers={"content-type": "application/json"}).status_code == 415
    assert client.post("/v1/traces", content=body, headers={**PROTOBUF, "content-encoding": "gzip"}).status_code == 415
    assert client.post("/v1/logs", content=body, headers=PROTOBUF).status_code == 404
    assert client.get("/v1/traces").status_code == 405
    assert client.post("/v1/traces", content=body, headers={**PROTOBUF, "origin": "http://evil.example"}).status_code == 403
    assert _rows(database, "spans") == []
    for path in ("/", "/api/sessions", f"/api/traces/{TRACE.hex()}", "/app.js"):
        assert client.get(path).status_code == 404  # the receiver serves no page and no read routes
    health = client.get("/health")
    assert health.status_code == 200
    assert health.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    assert health.headers["x-content-type-options"] == "nosniff"


def test_spans_from_another_home_are_dropped_and_counted(receiver):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceResponse,
    )

    client, _app, database = receiver
    other = {"service.name": "zeta", "service.version": VERSION, "zeta.home.id": "e" * 32}
    unmarked = {"service.name": "zeta", "service.version": VERSION}

    own = client.post("/v1/traces", content=_body(_span(1)), headers=PROTOBUF)
    foreign = client.post("/v1/traces", content=_body(_span(2), _span(3), resource=other), headers=PROTOBUF)
    legacy = client.post("/v1/traces", content=_body(_span(4), resource=unmarked), headers=PROTOBUF)
    health = client.get("/health").json()

    assert [response.status_code for response in (own, foreign, legacy)] == [200, 200, 200]
    assert [span["span_id"] for span in _trace(database, TRACE.hex())["spans"]] == [(1).to_bytes(8, "big").hex()], "another home's spans were stored"
    rejected = ExportTraceServiceResponse.FromString(foreign.content).partial_success
    assert (rejected.rejected_spans, rejected.error_message) == (2, "foreign_home")
    assert health["dropped"] == {"foreign_home": 3}


def test_health_response_reaches_the_tui_status_card(receiver):
    from zeta.core.slash import SlashStatus
    from zeta.telemetry.health import health_view, receiver_health
    from zeta.tui.app import _status_card_lines

    client, _, database = receiver
    initial = client.get("/health").json()["health"]["receiver"]
    body = _body(_span(1), _span(2, start=time.time_ns() - 15 * store_module.DAY_NS))
    assert client.post("/v1/traces", content=body, headers=PROTOBUF).status_code == 200
    live, storage, _ = receiver_health(client.get("/health").json())
    assert live is not None and storage is not None
    assert live["process_generation"] == initial["process_generation"]
    assert live["uptime_ns"] >= initial["uptime_ns"]
    assert live["queue_depth"] == 0
    assert live["queue_byte_high_water"] == len(body)
    assert live["last_ingest_ns"] <= storage["last_commit_ns"]
    assert storage["db_bytes"] == database.stat().st_size
    assert storage["logical_bytes"] > 0
    assert storage["raw_cutoff_ns"] < live["last_ingest_ns"]
    assert storage["raw_retained_ns"] >= 0

    status = SlashStatus(
        session_id="status", provider="codex", model="test", retained_tail=6,
        tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
        pending_approvals=(), otel_live={
            "receiver": "ready", "last_export": None, "last_export_ns": None,
            "health": health_view(receiver=live, storage=storage),
        },
    )
    rendered = "\n".join("".join(text for _, text in row) for row in _status_card_lines(status, width=80))
    assert f"queue byte high water: {len(body)}" in rendered
    assert f"process generation: {live['process_generation']}" in rendered
    assert "otlp_request accepted/ok: 1" in rendered
    assert "span dropped/expired: 1" in rendered
    assert "cap state: within_cap" in rendered
    assert "raw retained:" in rendered
    assert "otel exporter health: unavailable" in rendered
    assert "otel content metrics" not in rendered


@pytest.mark.asyncio
async def test_receiver_health_reaches_the_serve_wire(tmp_path, receiver, monkeypatch):
    import asyncio

    from tests.support.serve_contract import validate_reply
    from tests.telemetry.test_serve_read_contract import _serve
    from zeta.core.slash import SlashStatus
    from zeta.telemetry.facts import Anchor, Batch, Uncertain
    from zeta.telemetry.owner import HomeOwner
    from zeta.telemetry.receiver import process
    from zeta.tui.app import _status_card_lines

    client, app, _ = receiver
    (tmp_path / "telemetry" / "home-id").write_text(HOME_ID + "\n")
    report = Batch(HomeOwner(HOME_ID), "a" * 32, Anchor("b" * 32, 1, (), 1, 1), 0, None, Uncertain(0, 0, 0))
    assert await asyncio.to_thread(app.state.writer.commit_facts, report) == "facts_expired_report"
    payload = client.get("/health").json()
    # test-contract: seam the loopback transport only; the payload comes from the actual ASGI health handler
    monkeypatch.setattr(process, "running_health", lambda host, port: payload)
    async with _serve(tmp_path) as serve:
        reply = await serve.request("health", "telemetry_status")
        overview = await serve.request("overview", "telemetry_overview")

    validate_reply("telemetry_status", {}, reply)
    validate_reply("telemetry_overview", {}, overview)
    result = reply["result"]
    assert result["receiver"] == "ready"
    assert result["health"]["receiver"] == payload["health"]["receiver"]
    assert result["health"]["storage"]["raw_cutoff_ns"] == payload["storage"]["raw_cutoff_ns"]
    assert result["health"]["storage"]["logical_bytes"] > 0
    assert set(result["health"]) == {"receiver", "exporter", "storage", "capture"}
    observations = result["health"]["receiver"]["observations"]
    assert observations == overview["result"]["status"]["health"]["receiver"]["observations"]
    assert {"kind": "fact", "outcome": "dropped", "reason": "facts_expired_report", "count": 1} in observations

    status = SlashStatus(
        session_id="status", provider="codex", model="test", retained_tail=0,
        tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
        pending_approvals=(), otel_live=result,
    )
    rendered = "\n".join("".join(text for _, text in row) for row in _status_card_lines(status, width=80))
    assert "fact dropped/facts_expired_report: 1" in rendered


def test_duplicate_batch_and_span_count_once(receiver):
    client, app, database = receiver
    event = Span.Event(name="zeta.approval.requested", time_unix_nano=150, attributes=_attributes({"decision": "ask", "scope": "once"}))
    body = _body(_span(1, events=(event,)), _span(1, events=(event,)))

    first = client.post("/v1/traces", content=body, headers=PROTOBUF)
    sequence = app.state.writer.committed_sequence
    second = client.post("/v1/traces", content=body, headers=PROTOBUF)

    assert first.status_code == second.status_code == 200
    session = _sessions(database)["items"][0]
    assert session["span_count"] == 1
    assert session["turn_count"] == 1
    assert _trace(database, TRACE.hex())["trace"]["span_count"] == 1
    assert len(_rows(database, "span_events")) == 1
    assert sequence == 1
    assert app.state.writer.committed_sequence == _committed_sequence(database) == 1


def test_full_writer_queue_counts_every_refused_span(receiver, monkeypatch):
    client, app, _ = receiver

    def full(*args, **kwargs):
        raise queue.Full

    # test-contract: seam the writer admission result so overload is deterministic
    monkeypatch.setattr(app.state.writer, "submit", full)
    body = _body(_span(1), _span(2), _span(3))
    assert client.post("/v1/traces", content=body, headers=PROTOBUF).status_code == 503
    observations = client.get("/health").json()["health"]["receiver"]["observations"]
    assert {"kind": "otlp_request", "outcome": "rejected", "reason": "queue_full", "count": 1} in observations
    assert {"kind": "span", "outcome": "dropped", "reason": "queue_full", "count": 3} in observations


def test_commit_failure_acknowledges_and_publishes_nothing(tmp_path, monkeypatch):
    crash = {"armed": False}

    class CrashingConnection(sqlite3.Connection):
        def commit(self) -> None:
            if crash["armed"]:
                raise sqlite3.OperationalError("disk I/O error")
            super().commit()

    monkeypatch.setattr(store_module.sqlite3, "connect", functools.partial(sqlite3.connect, factory=CrashingConnection))
    directory = tmp_path / "telemetry"
    directory.mkdir()
    app = create_app(directory, HOME_ID)
    database = directory / "telemetry.sqlite3"
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        body = _body(_span(1), _span(2, parent=1, name="execute_tool read", attributes={"zeta.tool.name": "read"}))
        crash["armed"] = True
        failed = client.post("/v1/traces", content=body, headers=PROTOBUF)

        assert failed.status_code == 503
        assert app.state.writer.committed_sequence == 0
        assert _rows(database, "spans") == []
        assert _rows(database, "traces") == []
        assert _rows(database, "sessions") == []
        assert _committed_sequence(database) == 0
        health = client.get("/health").json()
        assert health["storage"]["last_commit_ns"] is None
        observations = health["health"]["receiver"]["observations"]
        assert {"kind": "otlp_request", "outcome": "failed", "reason": "store_failed", "count": 1} in observations
        assert {"kind": "span", "outcome": "failed", "reason": "store_failed", "count": 2} in observations

        crash["armed"] = False
        retried = client.post("/v1/traces", content=body, headers=PROTOBUF)

        assert retried.status_code == 200
        assert app.state.writer.committed_sequence == 1
        assert _sessions(database)["items"][0]["span_count"] == 2


def test_projection_is_identical_in_both_orders(tmp_path):
    other_trace = bytes.fromhex("ff112233445566778899aabbccddeeff")
    spans = [
        _span(1, start=100, end=900),  # parentless turn root
        _span(2, parent=1, name="invoke_agent worker", start=110, end=800, attributes={"zeta.agent.name": "worker"}),
        _span(3, parent=2, name="chat m-low", start=120, end=500, status=Status.STATUS_CODE_ERROR,
              attributes={"gen_ai.request.model": "m-low", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 2,
                          "gen_ai.usage.total_tokens": 12, "gen_ai.conversation.id": f"{ROOT}:1"}),
        _span(4, parent=2, name="chat m-high", start=130, end=500,
              attributes={"gen_ai.request.model": "m-high", "gen_ai.usage.input_tokens": 5, "gen_ai.usage.total_tokens": 5}),
        _span(5, parent=2, name="execute_tool read", start=140, end=150, attributes={"zeta.tool.name": "read"}),
        # same session, same end_ns and span_id as span 2, larger trace id: it wins every latest-value tie
        _span(2, trace=other_trace, name="invoke_agent reviewer", start=50, end=800, attributes={"zeta.agent.name": "reviewer"}),
        # ties span 1 on end_ns and span_id from the other trace: the larger trace id becomes the latest trace
        _span(1, trace=other_trace, parent=2, start=60, end=900),
    ]

    def ingest(order: list[Span], home: Path) -> tuple[list[tuple], list[tuple]]:
        home.mkdir()
        app = create_app(home, HOME_ID)
        app.state.writer._clock_ns = lambda: 0
        with TestClient(app, base_url="http://127.0.0.1:4323") as client:
            for span in order:
                assert client.post("/v1/traces", content=_body(span), headers=PROTOBUF).status_code == 200
        database = home / "telemetry.sqlite3"
        return _rows(database, "traces"), _rows(database, "sessions")

    forward = ingest(spans, tmp_path / "forward")
    backward = ingest(list(reversed(spans)), tmp_path / "backward")

    assert forward == backward
    traces, sessions = forward
    first = next(row for row in traces if row[0] == TRACE)
    assert first[1:] == (100, 900, (1).to_bytes(8, "big"), ROOT, "error", 5, 1)
    assert len(sessions) == 1
    session = dict(zip(
        ("root_session_id", "first_ns", "last_ns", "last_trace_id", "span_count", "turn_count", "model_count", "tool_count",
         "error_count", "input_tokens", "output_tokens", "total_tokens", "profile", "model", "last_span_id"),
        sessions[0],
    ))
    assert session["first_ns"] == 50
    assert session["last_ns"] == 900
    assert (session["span_count"], session["turn_count"], session["model_count"], session["tool_count"]) == (7, 2, 2, 1)
    assert (session["error_count"], session["input_tokens"], session["output_tokens"], session["total_tokens"]) == (1, 15, 2, 17)
    assert session["last_trace_id"] == other_trace
    assert session["profile"] == "reviewer"
    assert session["model"] == "m-high"


def _enable_receiver(home: Path) -> None:
    home.mkdir(exist_ok=True)
    (home / "settings.toml").write_text('[otel]\nendpoint = "http://127.0.0.1:4323/v1/traces"\n')


def _receiver_command(home: Path) -> tuple[list[str], dict[str, str]]:
    _enable_receiver(home)
    command = [sys.executable, "-c", "import sys; from zeta.cli.main import main; sys.exit(main())", "otel", "receiver"]
    return command, {**os.environ, "ZETA_HOME": str(home)}


@pytest.mark.parametrize("settings", [None, '[otel]\nendpoint = ""\n'], ids=["unset", "empty"])
def test_receiver_cli_refuses_to_start_with_telemetry_off(tmp_path, monkeypatch, capsys, settings):
    from zeta.cli.main import main
    from zeta.telemetry.receiver import process

    if settings is not None:
        (tmp_path / "settings.toml").write_text(settings)
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    bound = []
    create_server = process.socket.create_server

    def listen(address):
        listener = create_server((address[0], 0))
        bound.append(listener.getsockname())
        return listener

    monkeypatch.setattr(process.socket, "create_server", listen)  # use a free port if the guard is missing
    # test-contract: seam stop just after listen() so a broken receiver command cannot hang the test
    monkeypatch.setattr(process, "_serve", lambda *args: (0, True, None))

    assert main(["otel", "receiver"]) != 0, "receiver started with telemetry off"
    assert not (tmp_path / "telemetry").exists()
    assert not bound
    out, err = capsys.readouterr()
    assert not out
    assert len(err.splitlines()) == 1
    assert "Set the endpoint in ~/.zeta/settings.toml (or $ZETA_HOME/settings.toml)" in err


def test_second_process_exits_and_bind_failure_releases_lock(tmp_path, builtin_port):
    owner_home, other_home = tmp_path / "owner", tmp_path / "other"
    command, environment = _receiver_command(owner_home)
    owner = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_readable(owner.stdout, what="receiver ready")
        assert owner.stdout.readline().startswith(b"zeta otel receiver: http://127.0.0.1:4323/v1/traces")
        home_id = (owner_home / "telemetry" / "home-id").read_text().strip()
        # the ready line follows listen(), so this request waits in the backlog until uvicorn serves it
        connection = http.client.HTTPConnection("127.0.0.1", 4323, timeout=10)
        try:
            connection.request("GET", "/health")
            health = json.loads(connection.getresponse().read())
        finally:
            connection.close()
        assert health["home_id"] == home_id
        assert stat.S_IMODE((owner_home / "telemetry").stat().st_mode) == 0o700
        assert stat.S_IMODE((owner_home / "telemetry" / "home-id").stat().st_mode) == 0o600
        assert stat.S_IMODE((owner_home / "telemetry" / "telemetry.sqlite3").stat().st_mode) == 0o600

        same_home = subprocess.run(command, env=environment, capture_output=True, timeout=30, check=False)
        command_b, environment_b = _receiver_command(other_home)
        other = subprocess.run(command_b, env=environment_b, capture_output=True, timeout=30, check=False)

        assert same_home.returncode == 1
        assert same_home.stdout.decode().strip() == "already running at http://127.0.0.1:4323"
        assert other.returncode == 1
        assert b"cannot listen on 127.0.0.1:4323" in other.stderr
        assert not (other_home / "telemetry" / "telemetry.sqlite3").exists()
        descriptor = os.open(other_home / "telemetry" / "receiver.lock", os.O_RDWR)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if bind failure kept the lock
        finally:
            os.close(descriptor)
    finally:
        owner.send_signal(signal.SIGTERM)
        try:
            owner.wait(timeout=10)
        except subprocess.TimeoutExpired:
            owner.kill()
            owner.wait(timeout=10)
        owner.stdout.close()
        owner.stderr.close()
    assert owner.returncode == -signal.SIGTERM  # uvicorn shuts down gracefully, then re-raises the signal


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_idle_receiver_exits_after_the_timeout(tmp_path):
    import asyncio
    import socket

    import uvicorn

    from zeta.telemetry.receiver.app import IdleExitServer, IdleTimer
    from zeta.telemetry.receiver.process import IDLE_EXIT_SECONDS

    clock = _Clock()
    idle = IdleTimer(IDLE_EXIT_SECONDS, clock)
    clock.now = IDLE_EXIT_SECONDS - 1
    assert not idle.expired()
    clock.now = IDLE_EXIT_SECONDS
    assert idle.expired()

    directory = tmp_path / "telemetry"
    directory.mkdir()
    app = create_app(directory, HOME_ID, idle)
    server = IdleExitServer(uvicorn.Config(app, log_level="warning", lifespan="on"), idle)
    listener = socket.create_server(("127.0.0.1", 0))
    try:
        asyncio.run(asyncio.wait_for(server.serve(sockets=[listener]), 10))  # returns only when the idle tick stops it
    finally:
        listener.close()
    assert server.started
    assert not app.state.writer._thread.is_alive()  # the lifespan closed the writer: a clean shutdown


@pytest.mark.parametrize("request_kind", ["health", "ingest"])
def test_health_or_ingest_resets_the_idle_timer(tmp_path, request_kind):
    from zeta.telemetry.receiver.app import IdleTimer
    from zeta.telemetry.receiver.process import IDLE_EXIT_SECONDS

    clock = _Clock()
    idle = IdleTimer(IDLE_EXIT_SECONDS, clock)
    directory = tmp_path / "telemetry"
    directory.mkdir()
    with TestClient(create_app(directory, HOME_ID, idle), base_url="http://127.0.0.1:4323") as client:
        clock.now = IDLE_EXIT_SECONDS - 1
        if request_kind == "health":
            assert client.get("/health").status_code == 200
        else:
            assert client.post("/v1/traces", content=_body(_span(1)), headers=PROTOBUF).status_code == 200
        clock.now = 2 * IDLE_EXIT_SECONDS - 2
        assert not idle.expired(), f"{request_kind} did not reset the idle timer"
        clock.now = 2 * IDLE_EXIT_SECONDS - 1
        assert idle.expired()


@pytest.mark.parametrize(("arguments", "exits_when_idle"), [([], False), (["--idle-exit"], True)], ids=["manual", "auto-started"])
def test_only_the_auto_started_receiver_idle_exits(tmp_path, monkeypatch, arguments, exits_when_idle):
    import socket

    from zeta.cli.main import main
    from zeta.telemetry.receiver import process
    from zeta.telemetry.receiver.app import IdleTimer

    served: list[float] = []
    _enable_receiver(tmp_path)
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    create_server = socket.create_server
    monkeypatch.setattr(process.socket, "create_server", lambda address: create_server(("127.0.0.1", 0)))  # not the fixed port

    def serve(listener, directory, home_id, idle_seconds):
        served.append(idle_seconds)
        return 0, True, None  # clean stop, no signal

    # test-contract: seam _serve takes the idle timeout the CLI chose; a manual receiver can only be shown not to expire
    monkeypatch.setattr(process, "_serve", serve)

    assert main(["otel", "receiver", *arguments]) == 0
    clock = _Clock()
    idle = IdleTimer(served[0], clock)
    clock.now = 10.0**12
    assert idle.expired() is exits_when_idle


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("replace_owner", [False, True], ids=["delete", "replace"])
async def test_receiver_rejects_delete_or_replace_during_ingest(tmp_path, monkeypatch, replace_owner):
    """The slice 1a pre-commit guard already exists; this proves the writer's reply."""
    import asyncio
    import shutil

    from tests.support.owned import await_or_fail
    from zeta.session_incarnation import create_incarnation, current_owner
    from zeta.telemetry.receiver import content
    from zeta.telemetry.receiver.paths import database_path

    root = tmp_path / "sessions" / "session"
    root.mkdir(parents=True)
    create_incarnation(root)
    original = current_owner(tmp_path, root.name)
    assert original is not None
    path = database_path(tmp_path)
    path.parent.mkdir()
    connect = store_module._connect
    changed = []

    def trace(statement):
        if statement.startswith("INSERT INTO content_refs") and not changed:
            shutil.rmtree(root)
            if replace_owner:
                root.mkdir()
                create_incarnation(root)
            changed.append(current_owner(tmp_path, root.name))

    def connect_with_race(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(trace)
        return connection

    # test-contract: seam inject owner loss at an actual SQL write before commit
    monkeypatch.setattr(store_module, "_connect", connect_with_race)
    writer = store_module.Writer(path)
    try:
        await await_or_fail(asyncio.to_thread(writer.start), what="start content writer")
        item = content.Observation(original, "call", "acp", 0, "private")
        error = "source_replaced" if replace_owner else "source_absent"
        with pytest.raises(content.ContentRefused, match=f"^{error}$"):
            await await_or_fail(writer.submit_content(item), what="reject stale owner")
        assert len(changed) == 1 and changed[0] != original
        assert (changed[0] is not None) == replace_owner
        with pytest.raises(content.ContentRefused, match=f"^{error}$"):
            await await_or_fail(writer.submit_content(item), what="reject already stale owner")
        for table in ("content_observations", "content_refs", "content_blobs"):
            assert _rows(path, table) == [], f"writer committed {table} after {error}"
    finally:
        await await_or_fail(asyncio.to_thread(writer.close), what="close content writer")


@pytest.mark.platform
@pytest.mark.asyncio
async def test_soft_cap_health_serve_tui_parity_and_old_payload_compat(tmp_path, monkeypatch):
    """Receiver /health -> allowlist -> zeta serve telemetry_status -> real TUI renderer parity."""
    from tests.telemetry.test_serve_read_contract import _serve
    from zeta.core.slash import SlashStatus
    from zeta.telemetry.health import health_view, receiver_health
    from zeta.telemetry.receiver import process
    from zeta.telemetry.receiver.capacity import low_water_bytes, normal_overshoot_bytes
    from zeta.tui.app import _status_card_lines

    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    os.chmod(directory, 0o700)
    (directory / "home-id").write_text(HOME_ID + "\n")
    cap = 2 << 20
    app = create_app(directory, HOME_ID, max_bytes=cap)
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        assert client.post("/v1/traces", content=_body(_span(1)), headers=PROTOBUF).status_code == 200
        # Create a validated named capture spool pushing usage over cap so spool_bytes and episode fields are non-null.
        spool_path = directory / "capture-stage-paritytest01.enc"
        fd = os.open(spool_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.write(fd, b"X" * (cap + 65_536))
        finally:
            os.close(fd)
        try:
            app.state.writer.capacity.sample("timer")
            # OTLP /v1/traces must be refused with 503 capacity_refused while latched.
            refused = client.post("/v1/traces", content=_body(_span(2)), headers=PROTOBUF)
            assert refused.status_code == 503
            assert refused.json() == {"error": "capacity_refused"}
            payload = client.get("/health").json()
        finally:
            spool_path.unlink(missing_ok=True)

    storage = payload["storage"]
    assert storage["capacity_state"] in ("refusing", "reclaiming", "reclaim_stalled")
    assert storage["max_bytes"] == cap
    assert storage["low_water_bytes"] == low_water_bytes(cap)
    assert storage["normal_overshoot_bytes"] == normal_overshoot_bytes(cap)
    assert storage["spool_bytes"] >= cap + 65_536
    assert storage["used_bytes"] > storage["db_bytes"] + storage["wal_bytes"] + storage["shm_bytes"]
    assert storage["peak_bytes"] >= storage["used_bytes"]
    assert storage["episode_started_ns"] is not None
    assert storage["last_measurement_ns"] is not None

    live_health, allowlisted_storage, _ = receiver_health(payload)
    assert live_health is not None and allowlisted_storage is not None
    for field in (
        "db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes",
        "used_bytes", "peak_bytes", "max_bytes", "low_water_bytes", "normal_overshoot_bytes",
        "capacity_state", "capacity_warning", "episode_started_ns", "warning_since_ns",
        "last_measurement_ns", "last_checkpoint_ns", "last_reclaim_ns",
    ):
        assert allowlisted_storage[field] == storage[field], field

    # Serve wire path must preserve exact receiver snapshot (never recompute used_bytes as DB+WAL+SHM only).
    monkeypatch.setattr(process, "running_health", lambda host, port: payload)
    async with _serve(tmp_path) as serve:
        reply = await serve.request("cap-status", "telemetry_status")
    result = reply["result"]
    assert result["max_bytes"] == cap
    assert result["used_bytes"] == storage["used_bytes"]
    assert result["over_cap"] is True
    for field in (
        "db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes",
        "used_bytes", "peak_bytes", "max_bytes", "low_water_bytes", "normal_overshoot_bytes",
        "capacity_state", "capacity_warning", "episode_started_ns", "warning_since_ns",
        "last_measurement_ns", "last_checkpoint_ns", "last_reclaim_ns",
    ):
        assert result["health"]["storage"][field] == storage[field], field

    # Real TUI /status card renderer must display all soft-cap state, thresholds, totals, and timestamps.
    status = SlashStatus(
        session_id="status", provider="codex", model="test", retained_tail=6,
        tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
        pending_approvals=(), otel_live={
            "receiver": "ready", "last_export": None, "last_export_ns": None,
            "health": result["health"],
        },
    )
    rendered = "\n".join("".join(text for _, text in row) for row in _status_card_lines(status, width=120))
    assert f"capacity state: {storage['capacity_state']}" in rendered
    assert "capacity warning: none" in rendered
    assert f"used bytes: {storage['used_bytes']}" in rendered
    assert f"peak bytes: {storage['peak_bytes']}" in rendered
    assert f"max bytes: {cap}" in rendered
    assert f"low water bytes: {low_water_bytes(cap)}" in rendered
    assert f"normal overshoot bytes: {normal_overshoot_bytes(cap)}" in rendered
    assert f"spool bytes: {storage['spool_bytes']}" in rendered
    assert "journal bytes: 0" in rendered
    assert "episode started:" in rendered
    assert "last measurement:" in rendered
    assert "last checkpoint:" in rendered
    assert "last reclaim:" in rendered
    assert "warning since:" in rendered
    assert "otlp_request rejected/capacity_refused: 1" in rendered

    # Real TUI renderer also surfaces non-null capacity_warning and warning_since_ns faithfully.
    warned_storage = {
        **result["health"]["storage"],
        "capacity_warning": "pinned_reader",
        "warning_since_ns": storage["episode_started_ns"],
        "last_checkpoint_ns": storage["last_measurement_ns"],
        "last_reclaim_ns": storage["last_measurement_ns"],
    }
    warned_status = SlashStatus(
        session_id="status", provider="codex", model="test", retained_tail=6,
        tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
        pending_approvals=(), otel_live={
            "receiver": "ready", "last_export": None, "last_export_ns": None,
            "health": health_view(receiver=live_health, storage=warned_storage),
        },
    )
    warned_rendered = "\n".join("".join(text for _, text in row) for row in _status_card_lines(warned_status, width=120))
    assert "capacity warning: pinned_reader" in warned_rendered
    assert "warning since: 20" in warned_rendered
    assert "last checkpoint: 20" in warned_rendered
    assert "last reclaim: 20" in warned_rendered

    # Cached volume_7d (live collecting, injected collecting with boundary noise, and complete with negative net_change)
    # traverses /health -> allowlist -> serve telemetry_status schema -> real TUI _status_card_lines identically.
    from tests.support.serve_contract import validate_reply

    assert storage["volume_7d"] is not None
    assert storage["volume_7d"]["state"] == "collecting"
    assert allowlisted_storage["volume_7d"] == storage["volume_7d"]
    assert result["volume_7d"] == storage["volume_7d"]
    assert result["health"]["storage"]["volume_7d"] == storage["volume_7d"]
    validate_reply("telemetry_status", {}, reply)
    assert "volume 7d state: collecting" in rendered
    assert "amplification" not in rendered.lower()

    day_ns = 86_400 * 10**9
    d0 = 20_000 * day_ns
    zero_content = {
        "accepted_observations": 0, "canonical_bytes_known": 0, "canonical_observations_known": 0,
        "canonical_observations_unknown": 0, "logical_compressed_bytes_known": 0, "compressed_observations_known": 0,
        "compressed_observations_unknown": 0, "new_unique_blob_bytes": 0, "known_wire_bytes": 0,
        "wire_observations_known": 0, "wire_observations_unknown": 0,
    }
    zero_comp = {"start": 0, "end": 0, "peak": 0, "net_change": 0, "peak_excursion": 0}
    complete_retained = {
        "db_bytes": {"start": 65_536, "end": 49_152, "peak": 98_304, "net_change": -16_384, "peak_excursion": 32_768},
        "wal_bytes": {"start": 32_768, "end": 0, "peak": 131_072, "net_change": -32_768, "peak_excursion": 98_304},
        "shm_bytes": {"start": 32_768, "end": 32_768, "peak": 32_768, "net_change": 0, "peak_excursion": 0},
        "journal_bytes": zero_comp,
        "spool_bytes": zero_comp,
        "used_bytes": {"start": 131_072, "end": 81_920, "peak": 262_144, "net_change": -49_152, "peak_excursion": 131_072},
    }
    collecting_volume = {
        "state": "collecting",
        "window_start_ns": d0,
        "window_end_ns": d0 + 7 * day_ns,
        "segment_started_ns": d0 + 5 * day_ns,
        "last_sample_ns": d0 + 7 * day_ns + 3_600 * 10**9,
        "first_fully_covered_hour_ns": d0 + 5 * day_ns,
        "covered_days": 2,
        "uncovered_days": 5,
        "covered_hours": 48,
        "uncovered_hours": 120,
        "days": [
            {
                "day_start_ns": d0 + i * day_ns,
                "covered": i >= 5,
                "covered_hours": 24 if i >= 5 else 0,
                "uncovered_hours": 0 if i >= 5 else 24,
                "content": zero_content if i >= 5 else None,
                "retained": complete_retained if i >= 5 else None,
            }
            for i in range(7)
        ],
        "summary": {
            "accepted_observations": {"available": False, "total": 0, "low": None, "p50": None, "p95": None},
            "new_unique_blob_bytes": {"available": False, "total": 0, "low": None, "p50": None, "p95": None},
            "canonical_bytes": {
                "available": False, "known_bytes": 0, "known_observations": 0, "unknown_observations": 0,
                "low": None, "p50": None, "p95": None,
            },
            "logical_compressed_bytes": {
                "available": False, "known_bytes": 0, "known_observations": 0, "unknown_observations": 0,
                "low": None, "p50": None, "p95": None,
            },
            "wire_bytes": {
                "available": False, "known_bytes": 0, "known_observations": 0, "unknown_observations": 0,
                "low": None, "p50": None, "p95": None,
            },
        },
        "retained": complete_retained,
        "current_partial": {
            "day_start_ns": d0 + 7 * day_ns,
            "covered_through_ns": d0 + 7 * day_ns + 3_600 * 10**9,
            "covered_ns": 3_600 * 10**9,
            "covered_hours": 1,
            "content": {**zero_content, "accepted_observations": 3, "canonical_bytes_known": 900, "canonical_observations_known": 3},
            "retained": complete_retained,
        },
    }
    complete_volume = {
        "state": "complete",
        "window_start_ns": d0,
        "window_end_ns": d0 + 7 * day_ns,
        "segment_started_ns": d0,
        "last_sample_ns": d0 + 7 * day_ns + 3_600 * 10**9,
        "first_fully_covered_hour_ns": d0,
        "covered_days": 7,
        "uncovered_days": 0,
        "covered_hours": 168,
        "uncovered_hours": 0,
        "days": [
            {
                "day_start_ns": d0 + i * day_ns,
                "covered": True,
                "covered_hours": 24,
                "uncovered_hours": 0,
                "content": {
                    **zero_content,
                    "accepted_observations": i + 1,
                    "canonical_bytes_known": (i + 1) * 100,
                    "canonical_observations_known": i + 1,
                    "logical_compressed_bytes_known": (i + 1) * 50,
                    "compressed_observations_known": i + 1,
                    "new_unique_blob_bytes": (i + 1) * 40,
                    "known_wire_bytes": (i + 1) * 80,
                    "wire_observations_known": i,
                    "wire_observations_unknown": 1,
                },
                "retained": complete_retained,
            }
            for i in range(7)
        ],
        "summary": {
            "accepted_observations": {"available": True, "total": 28, "low": 1, "p50": 4, "p95": 7},
            "new_unique_blob_bytes": {"available": True, "total": 1120, "low": 40, "p50": 160, "p95": 280},
            "canonical_bytes": {
                "available": True, "known_bytes": 2800, "known_observations": 28, "unknown_observations": 0,
                "low": 100, "p50": 400, "p95": 700,
            },
            "logical_compressed_bytes": {
                "available": True, "known_bytes": 1400, "known_observations": 28, "unknown_observations": 0,
                "low": 50, "p50": 200, "p95": 350,
            },
            "wire_bytes": {
                "available": False, "known_bytes": 2240, "known_observations": 21, "unknown_observations": 7,
                "low": None, "p50": None, "p95": None,
            },
        },
        "retained": complete_retained,
        "current_partial": {
            "day_start_ns": d0 + 7 * day_ns,
            "covered_through_ns": d0 + 7 * day_ns + 3_600 * 10**9,
            "covered_ns": 3_600 * 10**9,
            "covered_hours": 1,
            "content": zero_content,
            "retained": complete_retained,
        },
    }

    for label, raw_vol, expected_vol, expected_lines in (
        (
            "collecting-cached",
            {**collecting_volume, "unexpected_secret": "must-not-escape"},
            collecting_volume,
            [
                "volume 7d state: collecting (covered 2/7 days, 48/168 hours; uncovered 5 days, 120 hours)",
                "volume 7d accepted observations: total=0 low=unavailable p50=unavailable p95=unavailable",
                "volume 7d current partial:",
                "accepted=3",
            ],
        ),
        (
            "partial-unavailable",
            {**collecting_volume, "current_partial": None},
            {**collecting_volume, "current_partial": None},
            ["volume 7d current partial: unavailable"],
        ),
        (
            "complete-cached",
            complete_volume,
            complete_volume,
            [
                "volume 7d state: complete (covered 7/7 days, 168/168 hours; uncovered 0 days, 0 hours)",
                "volume 7d accepted observations: total=28 low=1 p50=4 p95=7",
                "volume 7d canonical bytes: known=2800 (28 known, 0 unknown) low=100 p50=400 p95=700",
                "volume 7d logical compressed bytes: known=1400 (28 known, 0 unknown) low=50 p50=200 p95=350",
                "volume 7d new unique blob bytes: total=1120 low=40 p50=160 p95=280",
                "volume 7d wire bytes: known=2240 (21 known, 7 unknown) low=unavailable p50=unavailable p95=unavailable",
                "volume 7d retained used bytes: start=131072 end=81920 peak=262144 net change=-49152 peak excursion=131072",
            ],
        ),
    ):
        # test-contract: seam replace only the writer-published projection; serialize via real /health.
        with monkeypatch.context() as cached:
            from zeta.telemetry.receiver.volume import VolumeTracker

            cached.setattr(VolumeTracker, "projection", property(lambda self, value=raw_vol: value))
            with TestClient(create_app(directory, HOME_ID, max_bytes=cap), base_url="http://127.0.0.1:4323") as client:
                injected_payload = client.get("/health").json()
        _, proj_storage, _ = receiver_health(injected_payload)
        assert proj_storage is not None
        assert proj_storage["volume_7d"] == expected_vol, label
        assert "unexpected_secret" not in json.dumps(proj_storage)

        # test-contract: seam loopback /health transport only; tests real allowlist, serve schema, and TUI renderer
        monkeypatch.setattr(process, "running_health", lambda host, port, p=injected_payload: p)
        async with _serve(tmp_path) as serve:
            vol_reply = await serve.request(f"vol-{label}", "telemetry_status")
            detail_reply = await serve.request(f"detail-{label}", "telemetry_session_detail", {"session_id": "a" * 32})
        validate_reply("telemetry_status", {}, vol_reply)
        vol_result = vol_reply["result"]
        assert vol_result["volume_7d"] == expected_vol, label
        assert vol_result["health"]["storage"]["volume_7d"] == expected_vol, label
        assert "volume_7d" not in detail_reply.get("result", {})

        vol_status = SlashStatus(
            session_id="status", provider="codex", model="test", retained_tail=6,
            tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
            pending_approvals=(), otel_live={
                "receiver": "ready", "last_export": None, "last_export_ns": None,
                "health": vol_result["health"],
            },
        )
        vol_rendered = "\n".join("".join(text for _, text in row) for row in _status_card_lines(vol_status, width=160))
        for expected_line in expected_lines:
            assert expected_line in vol_rendered, (label, expected_line)
        assert "must-not-escape" not in vol_rendered
        assert "amplification" not in vol_rendered.lower()

    # Old receiver payload (missing new slice-2b/8a fields) stays readable via nullable allowlisted fields.
    old_payload = {
        "home_id": HOME_ID,
        "health": payload["health"],
        "storage": {
            "db_bytes": 4096, "wal_bytes": 0, "shm_bytes": 0, "logical_bytes": 4096,
            "raw_cutoff_ns": 100, "raw_retained_ns": 50, "last_commit_ns": 200,
            "last_prune_ns": None, "last_reclaim_ns": None, "orphan_count": 0, "cap_state": "within_cap",
        },
    }
    _, old_storage, old_capture = receiver_health(old_payload)
    assert old_storage is not None
    assert old_capture is None
    assert old_storage["db_bytes"] == 4096
    assert old_storage["capacity_state"] is None
    assert old_storage["capacity_warning"] is None
    assert old_storage["peak_bytes"] is None
    assert old_storage["journal_bytes"] is None
    assert old_storage["spool_bytes"] is None
    assert old_storage["volume_7d"] is None
    old_status = SlashStatus(
        session_id="status", provider="codex", model="test", retained_tail=6,
        tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
        pending_approvals=(), otel_live={
            "receiver": "ready", "last_export": None, "last_export_ns": None,
            "health": health_view(receiver=live_health, storage=old_storage),
        },
    )
    old_rendered = "\n".join("".join(text for _, text in row) for row in _status_card_lines(old_status, width=120))
    assert "capacity state: unavailable" in old_rendered
    assert "capacity warning: unavailable" in old_rendered
    assert "volume 7d: unavailable" in old_rendered


@pytest.mark.platform
@pytest.mark.asyncio
async def test_capture_health_table_through_receiver_serve_and_tui(tmp_path, monkeypatch):
    """Receiver /health -> allowlist -> JSON-RPC telemetry_status -> actual _status_card_lines table."""
    from tests.telemetry.test_serve_read_contract import _serve
    from zeta.core.slash import SlashStatus
    from zeta.telemetry.health import (
        CAPTURE_NUMBERS,
        CaptureMode,
        CaptureState,
        receiver_health,
    )
    from zeta.telemetry.receiver import process
    from zeta.telemetry.receiver.capture import CaptureServer
    from zeta.tui.app import _status_card_lines

    directory = tmp_path / "telemetry"
    directory.mkdir(mode=0o700)
    os.chmod(directory, 0o700)
    (directory / "home-id").write_text(HOME_ID + "\n")

    all_null_capture = {
        "mode": None,
        "state": None,
        "receiver_generation": None,
        **dict.fromkeys(CAPTURE_NUMBERS),
        "outcomes_not_durable_while_receiver_down": None,
        "selected_mode": None,
        "qualification_evidence_version": None,
    }
    populated_numbers = {key: index + 1 for index, key in enumerate(CAPTURE_NUMBERS)}
    populated_numbers.update({
        "safe_spool_oldest_age_ns": 1_500_000_000,
        "encrypted_staging_oldest_age_ns": 2_250_000_000,
        "last_progress_age_ns": 250_000_000,
        "last_terminal_ack_age_ns": 500_000_000,
        "control_history_lost": (1 << 63) - 1,
        "control_outcome_unknown": 7,
    })
    populated_capture = {
        "mode": CaptureMode.RECEIVER_CHILD.value,
        "state": CaptureState.READY.value,
        "receiver_generation": "01234567",
        **populated_numbers,
        "outcomes_not_durable_while_receiver_down": True,
        "selected_mode": CaptureMode.RECEIVER_CHILD.value,
        "qualification_evidence_version": "r7-v1",
    }

    rows: list[tuple[str, dict[str, object] | None, dict[str, object] | None, list[str], list[str]]] = [
        (
            "process-disabled",
            {"mode": "receiver_process", "state": "disabled"},
            {**all_null_capture, "mode": "receiver_process", "state": "disabled"},
            ["otel capture health:", "mode: receiver_process", "state: disabled", "active streams: unavailable"],
            [],
        ),
        (
            "child-starting",
            {"mode": "receiver_child", "state": "starting"},
            {**all_null_capture, "mode": "receiver_child", "state": "starting"},
            ["otel capture health:", "mode: receiver_child", "state: starting"],
            [],
        ),
        (
            "populated-ready",
            populated_capture,
            populated_capture,
            [
                "otel capture health:",
                "mode: receiver_child",
                "state: ready",
                "receiver generation: 01234567",
                f"control history lost: {(1 << 63) - 1}",
                "control outcome unknown: 7",
                "outcomes not durable while receiver down: true",
                "safe spool oldest age: 1.50 s",
                "encrypted staging oldest age: 2.25 s",
                "last progress age: 0.25 s",
                "last terminal ack age: 0.50 s",
                "selected mode: receiver_child",
                "qualification evidence version: r7-v1",
            ],
            [],
        ),
        (
            "process-degraded",
            {"mode": "receiver_process", "state": "degraded", "outcomes_not_durable_while_receiver_down": False},
            {
                **all_null_capture,
                "mode": "receiver_process",
                "state": "degraded",
                "outcomes_not_durable_while_receiver_down": False,
            },
            ["mode: receiver_process", "state: degraded", "outcomes not durable while receiver down: false"],
            [],
        ),
        (
            "child-stopping",
            {"mode": "receiver_child", "state": "stopping"},
            {**all_null_capture, "mode": "receiver_child", "state": "stopping"},
            ["mode: receiver_child", "state: stopping"],
            [],
        ),
        (
            "process-failed",
            {"mode": "receiver_process", "state": "failed"},
            {**all_null_capture, "mode": "receiver_process", "state": "failed"},
            ["mode: receiver_process", "state: failed"],
            [],
        ),
        (
            "all-null-optional",
            all_null_capture,
            all_null_capture,
            [
                "otel capture health:",
                "mode: unavailable",
                "state: unavailable",
                "receiver generation: unavailable",
                "outcomes not durable while receiver down: unavailable",
                "selected mode: unavailable",
                "qualification evidence version: unavailable",
            ],
            [],
        ),
        (
            "invalid-boundary",
            {
                "mode": "unknown_mode",
                "state": "bogus_state",
                "selected_mode": "wrong_mode",
                "receiver_generation": "0123456789abcdef0123456789abcdef",
                "qualification_evidence_version": "bad version\n",
                "active_streams": -1,
                "raw_credits": 1 << 63,
                "accepted_count": True,
                "available_count": 1.5,
                "crash_count": "7",
                "outcomes_not_durable_while_receiver_down": "yes",
                "deleted_count": 3,
                "unexpected_secret": "must-not-escape",
            },
            {**all_null_capture, "deleted_count": 3},
            [
                "otel capture health:",
                "mode: unavailable",
                "state: unavailable",
                "receiver generation: unavailable",
                "active streams: unavailable",
                "raw credits: unavailable",
                "accepted count: unavailable",
                "available count: unavailable",
                "crash count: unavailable",
                "deleted count: 3",
                "outcomes not durable while receiver down: unavailable",
                "selected mode: unavailable",
                "qualification evidence version: unavailable",
            ],
            ["unknown_mode", "bogus_state", "wrong_mode", "0123456789abcdef0123456789abcdef", "must-not-escape"],
        ),
        (
            "old-receiver-compat",
            None,
            None,
            ["otel capture health: unavailable"],
            [],
        ),
    ]

    assert {row[2]["mode"] for row in rows if row[2] is not None} == {*(m.value for m in CaptureMode), None}
    assert {row[2]["state"] for row in rows if row[2] is not None} == {*(s.value for s in CaptureState), None}

    synthetic: dict[str, object] = {"snapshot": None}
    current_payload: dict[str, object] = {"payload": None}
    # test-contract: seam loopback /health transport only; payloads come from the actual ASGI health handler
    monkeypatch.setattr(process, "running_health", lambda host, port: current_payload["payload"])

    app = create_app(directory, HOME_ID, capture_health=lambda: synthetic["snapshot"])
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        async with _serve(tmp_path) as serve:
            for name, raw_capture, expected_capture, must_contain, must_exclude in rows:
                synthetic["snapshot"] = raw_capture
                payload = client.get("/health").json()
                if name == "old-receiver-compat":
                    payload.pop("capture", None)
                current_payload["payload"] = payload

                _, _, projected_capture = receiver_health(payload)
                assert projected_capture == expected_capture, name

                reply = await serve.request(f"cap-{name}", "telemetry_status")
                result = reply["result"]
                assert result["health"]["capture"] == expected_capture, name

                status = SlashStatus(
                    session_id="status", provider="codex", model="test", retained_tail=6,
                    tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
                    pending_approvals=(), otel_live={
                        "receiver": "ready", "last_export": None, "last_export_ns": None,
                        "health": result["health"],
                    },
                )
                rendered = "\n".join("".join(text for _, text in line) for line in _status_card_lines(status, width=120))
                for expected_line in must_contain:
                    assert expected_line in rendered, (name, expected_line)
                for forbidden in must_exclude:
                    assert forbidden not in rendered, (name, forbidden)

                if name == "populated-ready":
                    child_status = SlashStatus(
                        session_id="status:1", provider="codex", model="test", retained_tail=6,
                        tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
                        pending_approvals=(), parent_status=True, otel_live={
                            "receiver": "ready", "last_export": None, "last_export_ns": None,
                            "health": result["health"],
                        },
                    )
                    child_rendered = "\n".join(
                        "".join(text for _, text in line) for line in _status_card_lines(child_status, width=120)
                    )
                    assert "parent otel capture health:" in child_rendered
                    assert "\notel capture health:" not in child_rendered

    # Real CaptureServer cached snapshot traverses the same path without leaking full generation or inventing zeros.
    live_app = create_app(directory, HOME_ID, capture_factory=lambda writer: CaptureServer(directory, writer))
    with TestClient(live_app, base_url="http://127.0.0.1:4323") as client:
        capture = live_app.state.capture
        assert capture is not None
        live_payload = client.get("/health").json()
        current_payload["payload"] = live_payload
        _, _, live_capture = receiver_health(live_payload)
        assert live_capture is not None
        assert live_capture["mode"] == CaptureMode.RECEIVER_CHILD.value
        assert live_capture["state"] == CaptureState.READY.value
        assert live_capture["receiver_generation"] == capture.generation[:8]
        assert capture.generation not in json.dumps(live_payload)
        assert live_capture["active_streams"] == 0
        assert live_capture["crash_count"] == 0
        assert live_capture["shutdown_count"] == 0
        assert live_capture["worker_restart_count"] == 0
        assert live_capture["outcomes_not_durable_while_receiver_down"] is True
        assert live_capture["raw_credits"] == 0
        assert live_capture["raw_credits_high_water"] == 0
        # A started receiver knows its restart loss: 0, not unknown.
        assert live_capture["receiver_down_unrecorded_attempts"] == 0
        owned_numbers = {
            "active_streams", "crash_count", "shutdown_count", "worker_restart_count",
            "raw_credits", "raw_credits_high_water", "receiver_down_unrecorded_attempts",
        }
        for key in CAPTURE_NUMBERS:
            if key not in owned_numbers:
                assert live_capture[key] is None, key
        assert live_capture["selected_mode"] == CaptureMode.RECEIVER_CHILD.value
        assert live_capture["qualification_evidence_version"] == "zeta501-2d-r2"

        async with _serve(tmp_path) as serve:
            live_reply = await serve.request("cap-live", "telemetry_status")
        assert live_reply["result"]["health"]["capture"] == live_capture
        live_status = SlashStatus(
            session_id="status", provider="codex", model="test", retained_tail=6,
            tokens_used_this_session=0, tokens_in_current_context=0, compaction_marker_count=0,
            pending_approvals=(), otel_live={
                "receiver": "ready", "last_export": None, "last_export_ns": None,
                "health": live_reply["result"]["health"],
            },
        )
        live_rendered = "\n".join("".join(text for _, text in line) for line in _status_card_lines(live_status, width=120))
        assert "otel capture health:" in live_rendered
        assert "mode: receiver_child" in live_rendered
        assert "selected mode: receiver_child" in live_rendered
        assert "qualification evidence version: zeta501-2d-r2" in live_rendered
        assert "state: ready" in live_rendered
        assert f"receiver generation: {capture.generation[:8]}" in live_rendered
        assert capture.generation not in live_rendered
        assert "raw credits: 0" in live_rendered
        assert "raw credits high water: 0" in live_rendered
    assert capture.health_snapshot["state"] == CaptureState.STOPPING.value
    assert capture.health_snapshot["shutdown_count"] == 1


@pytest.mark.platform
def test_capture_child_idle_and_active_deaths_count_crash_and_restart_once(tmp_path: Path) -> None:
    import threading

    from tests.support.owned import hang_guard
    from tests.support.sockets import short_socket_path
    from zeta.session_incarnation import create_incarnation, current_owner
    from zeta.telemetry.capture_client import BytesBodyRef, CaptureFacts
    from zeta.telemetry.health import CaptureState, receiver_health
    from zeta.telemetry.receiver.capture import CaptureServer
    from zeta.telemetry.recorder import ObservationRecorder

    home = tmp_path / "home"
    directory = home / "telemetry"
    directory.mkdir(parents=True, mode=0o700)
    os.chmod(directory, 0o700)
    session_root = home / "sessions" / "session"
    session_root.mkdir(parents=True)
    create_incarnation(session_root)
    owner = current_owner(home, "session")
    assert owner is not None
    recorder = SettlingRecorder(ObservationRecorder.capture(home, "session"))
    assert recorder is not None
    sock_path = short_socket_path(home, "cap-health")

    replaced = threading.Event()
    kill_active = threading.Event()
    active_killed = threading.Event()

    def hook(point: str, info: dict[str, object]) -> None:
        if point == "worker_replaced":
            replaced.set()
        elif point == "pass1_chunk" and kill_active.is_set() and not active_killed.is_set():
            pid = info["worker_pid"]
            assert isinstance(pid, int) and pid != os.getpid()
            active_killed.set()
            os.kill(pid, signal.SIGKILL)

    app = create_app(
        directory,
        HOME_ID,
        capture_factory=lambda writer: CaptureServer(
            directory, writer, home=home, socket_path=sock_path, fault_hook=hook,
        ),
    )
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        capture = app.state.capture
        assert capture is not None
        initial_generation = capture.generation
        initial_proc = capture._worker.process
        assert initial_proc is not None
        initial_pid = initial_proc.pid

        initial_snap = capture.health_snapshot
        assert initial_snap["state"] == CaptureState.READY.value
        assert initial_snap["receiver_generation"] == initial_generation[:8]
        assert initial_snap["crash_count"] == 0
        assert initial_snap["worker_restart_count"] == 0

        # Idle child death: real accept-loop restore must count both one crash and one restart.
        replaced.clear()
        os.kill(initial_pid, signal.SIGKILL)
        assert replaced.wait(timeout=hang_guard(10))

        after_idle_generation = capture.generation
        assert after_idle_generation != initial_generation
        assert capture._worker.process is not None
        assert capture._worker.process.pid != initial_pid

        idle_snap = capture.health_snapshot
        assert idle_snap["state"] == CaptureState.READY.value
        assert idle_snap["receiver_generation"] == after_idle_generation[:8]
        assert idle_snap["receiver_generation"] != initial_generation[:8]
        assert idle_snap["worker_restart_count"] == 1
        assert idle_snap["crash_count"] == 1

        _, _, idle_projected = receiver_health(client.get("/health").json())
        assert idle_projected is not None
        assert idle_projected["state"] == CaptureState.READY.value
        assert idle_projected["receiver_generation"] == after_idle_generation[:8]
        assert idle_projected["worker_restart_count"] == 1
        assert idle_projected["crash_count"] == 1

        # Repeated restore ticks and /health reads must not double-count.
        capture._restore_worker()
        capture._restore_worker()
        assert client.get("/health").json()["capture"]["crash_count"] == 1
        assert capture.health_snapshot["crash_count"] == 1
        assert capture.health_snapshot["worker_restart_count"] == 1

        # Active-work child death: must count exactly one additional crash and one additional restart.
        replaced.clear()
        kill_active.set()
        body = b'{"safe":"active-death-health-proof"}'
        facts = CaptureFacts(
            method="POST",
            endpoint_class="messages",
            media_type="application/json",
            serializer_version="v2",
            wire_bytes=len(body),
            logical_owner_class="session",
            attempt_ordinal=0,
            group_id="active-death",
            kind="provider_attempt",
        )
        handle = recorder.begin_final_body(
            owner, "active-death-1", BytesBodyRef(body), facts, socket_path=sock_path,
        )
        assert active_killed.wait(timeout=hang_guard(10))
        result = handle.wait(timeout=hang_guard(10))
        assert result.status != "available"
        assert replaced.wait(timeout=hang_guard(10))

        after_active_generation = capture.generation
        assert after_active_generation != after_idle_generation
        active_snap = capture.health_snapshot
        assert active_snap["state"] == CaptureState.READY.value
        assert active_snap["receiver_generation"] == after_active_generation[:8]
        assert active_snap["receiver_generation"] != after_idle_generation[:8]
        assert active_snap["crash_count"] == 2
        assert active_snap["worker_restart_count"] == 2

        _, _, active_projected = receiver_health(client.get("/health").json())
        assert active_projected is not None
        assert active_projected["state"] == CaptureState.READY.value
        assert active_projected["receiver_generation"] == after_active_generation[:8]
        assert active_projected["crash_count"] == 2
        assert active_projected["worker_restart_count"] == 2

        # Repeated restore ticks and /health reads after active death must not double-count.
        capture._restore_worker()
        capture._restore_worker()
        assert client.get("/health").json()["capture"]["crash_count"] == 2
        assert capture.health_snapshot["crash_count"] == 2
        assert capture.health_snapshot["worker_restart_count"] == 2

    assert capture.health_snapshot["state"] == CaptureState.STOPPING.value
    assert capture.health_snapshot["shutdown_count"] == 1
    assert capture.health_snapshot["crash_count"] == 2
    assert capture.health_snapshot["worker_restart_count"] == 2


def test_receiver_serves_otlp_when_capture_server_fails_to_start(tmp_path: Path, monkeypatch) -> None:
    from tests.support.sockets import short_socket_path
    from zeta.telemetry.health import CaptureState
    from zeta.telemetry.receiver._capture_worker import CaptureWorker
    from zeta.telemetry.receiver.capture import CaptureServer

    def no_sandbox(self) -> None:
        raise RuntimeError("libseccomp.so.2 not found")

    # test-contract: a platform with no capture sandbox; the worker never starts
    monkeypatch.setattr(CaptureWorker, "start", no_sandbox)
    home = tmp_path / "home"
    directory = home / "telemetry"
    directory.mkdir(parents=True, mode=0o700)
    sock_path = short_socket_path(home, "cap-fail")
    app = create_app(
        directory, HOME_ID,
        capture_factory=lambda writer: CaptureServer(directory, writer, home=home, socket_path=sock_path),
    )
    client = TestClient(app, base_url="http://127.0.0.1:4323")
    try:
        client.__enter__()
        started = True
    except RuntimeError:
        started = False
    assert started, "a capture start failure took OTLP ingest down with it"
    try:
        health = client.get("/health").json()
        assert health["ready"] is True
        assert health["capture"]["state"] == CaptureState.FAILED.value
        assert not sock_path.exists()
        accepted = client.post("/v1/traces", content=_body(_span(1)), headers=PROTOBUF)
        assert accepted.status_code == 200
        assert _sessions(directory / "telemetry.sqlite3")["items"][0]["span_count"] == 1
    finally:
        client.__exit__(None, None, None)
