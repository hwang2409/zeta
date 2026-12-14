"""The telemetry database: its schema, forward migrations, and its one writer thread.

While the receiver holds its lock, only its writer thread writes. ``zeta serve`` reads through ``reader.py`` with a
read-only connection. An OTLP batch is acknowledged only after its transaction commits.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sqlite3
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..encrypted_stage import FaultCallback, TransformIntegrityError
from ..health import (
    STORAGE_NUMBERS,
    CapacityState,
    CapState,
    Counts,
    Kind,
    Outcome,
    Reason,
)
from ..owner import CaptureOwner, owner_storage_key
from ..spool import CapacityRefused, SpoolFile, SpoolLedger
from . import content, control
from .capacity import (
    SAMPLE_INTERVAL_SECONDS,
    CapacityMonitor,
    CapacitySnapshot,
    CapacityTimer,
)
from .paths import MAX_BYTES, RAW_DAYS, ROLLUP_DAYS
from .projector import EVENT_COLUMNS, SPAN_COLUMNS, root_session_id

SCHEMA_VERSION = 9
SCALAR_PROJECTION_VERSION = 5
PRUNE_CHUNK = 1_000
VACUUM_MAX_BYTES = 64 << 20  # the one-time VACUUM of a larger pre-v3 file could outlast the auto-start deadline
INGEST_QUEUE_CAPACITY = 64
GRACEFUL_COMMIT_TIMEOUT_SECONDS = 5.0
BUSY_TIMEOUT_MS = 5_000

# the schema-1 tables; a new database also runs all migrations
SCHEMA = """
CREATE TABLE viewer_meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
    committed_sequence INTEGER NOT NULL DEFAULT 0 CHECK (committed_sequence >= 0)
) STRICT;

CREATE TABLE spans (
    trace_id BLOB NOT NULL CHECK (length(trace_id) = 16),
    span_id BLOB NOT NULL CHECK (length(span_id) = 8),
    parent_span_id BLOB CHECK (parent_span_id IS NULL OR length(parent_span_id) = 8),
    operation TEXT NOT NULL CHECK (operation IN ('invoke_agent','turn','chat','execute_tool','context_compact','serve','mcp')),
    kind INTEGER NOT NULL CHECK (kind BETWEEN 0 AND 5),
    start_ns INTEGER NOT NULL CHECK (start_ns >= 0),
    end_ns INTEGER NOT NULL CHECK (end_ns >= start_ns),
    duration_ns INTEGER NOT NULL CHECK (duration_ns = end_ns - start_ns),
    status TEXT NOT NULL CHECK (status IN ('unset','ok','error')),
    error_type TEXT,
    session_id TEXT,
    root_session_id TEXT,
    service_version TEXT NOT NULL,
    scope_version TEXT NOT NULL,
    agent_name TEXT,
    agent_depth INTEGER CHECK (agent_depth IS NULL OR agent_depth >= 0),
    background INTEGER CHECK (background IS NULL OR background IN (0,1)),
    turn_number INTEGER CHECK (turn_number IS NULL OR turn_number >= 0),
    notification INTEGER CHECK (notification IS NULL OR notification IN (0,1)),
    provider TEXT,
    request_model TEXT,
    response_model TEXT,
    stream INTEGER CHECK (stream IS NULL OR stream IN (0,1)),
    input_tokens INTEGER CHECK (input_tokens IS NULL OR input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens IS NULL OR output_tokens >= 0),
    total_tokens INTEGER CHECK (total_tokens IS NULL OR total_tokens >= 0),
    finish_reason TEXT,
    tool_name TEXT,
    tool_type TEXT,
    tool_call_id TEXT,
    tool_argument_bytes INTEGER CHECK (tool_argument_bytes IS NULL OR tool_argument_bytes >= 0),
    tool_result_bytes INTEGER CHECK (tool_result_bytes IS NULL OR tool_result_bytes >= 0),
    tool_count INTEGER CHECK (tool_count IS NULL OR tool_count >= 0),
    emergency INTEGER CHECK (emergency IS NULL OR emergency IN (0,1)),
    tokens_before INTEGER CHECK (tokens_before IS NULL OR tokens_before >= 0),
    tokens_after INTEGER CHECK (tokens_after IS NULL OR tokens_after >= 0),
    rpc_method TEXT,
    mcp_method TEXT,
    mcp_server TEXT,
    mcp_tool TEXT,
    mcp_prompt TEXT,
    mcp_protocol TEXT,
    request_id TEXT,
    PRIMARY KEY (trace_id, span_id)
) STRICT;

CREATE TABLE span_events (
    trace_id BLOB NOT NULL CHECK (length(trace_id) = 16),
    span_id BLOB NOT NULL CHECK (length(span_id) = 8),
    event_index INTEGER NOT NULL CHECK (event_index >= 0),
    name TEXT NOT NULL CHECK (name IN ('gen_ai.client.retry','zeta.approval.requested','zeta.approval.resolved','zeta.serve.invalid_propagation')),
    time_ns INTEGER NOT NULL CHECK (time_ns >= 0),
    retry_attempt INTEGER CHECK (retry_attempt IS NULL OR retry_attempt >= 0),
    retry_reason TEXT,
    retry_delay INTEGER CHECK (retry_delay IS NULL OR retry_delay >= 0),
    retry_after INTEGER CHECK (retry_after IS NULL OR retry_after IN (0,1)),
    decision TEXT,
    scope TEXT,
    duration_ns INTEGER CHECK (duration_ns IS NULL OR duration_ns >= 0),
    PRIMARY KEY (trace_id, span_id, event_index),
    FOREIGN KEY (trace_id, span_id) REFERENCES spans(trace_id, span_id) ON DELETE CASCADE
) STRICT;

CREATE TABLE traces (
    trace_id BLOB PRIMARY KEY CHECK (length(trace_id) = 16),
    first_ns INTEGER NOT NULL CHECK (first_ns >= 0),
    last_ns INTEGER NOT NULL CHECK (last_ns >= first_ns),
    root_span_id BLOB CHECK (root_span_id IS NULL OR length(root_span_id) = 8),
    root_session_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('unset','ok','error')),
    span_count INTEGER NOT NULL DEFAULT 0 CHECK (span_count >= 0),
    error_count INTEGER NOT NULL DEFAULT 0 CHECK (error_count >= 0)
) STRICT;

CREATE TABLE sessions (
    root_session_id TEXT PRIMARY KEY,
    first_ns INTEGER NOT NULL CHECK (first_ns >= 0),
    last_ns INTEGER NOT NULL CHECK (last_ns >= first_ns),
    last_trace_id BLOB NOT NULL CHECK (length(last_trace_id) = 16),
    span_count INTEGER NOT NULL DEFAULT 0 CHECK (span_count >= 0),
    turn_count INTEGER NOT NULL DEFAULT 0 CHECK (turn_count >= 0),
    model_count INTEGER NOT NULL DEFAULT 0 CHECK (model_count >= 0),
    tool_count INTEGER NOT NULL DEFAULT 0 CHECK (tool_count >= 0),
    error_count INTEGER NOT NULL DEFAULT 0 CHECK (error_count >= 0),
    input_tokens INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    total_tokens INTEGER NOT NULL DEFAULT 0 CHECK (total_tokens >= 0),
    profile TEXT,
    model TEXT,
    last_span_id BLOB NOT NULL CHECK (length(last_span_id) = 8),
    profile_last_ns INTEGER CHECK (profile_last_ns IS NULL OR profile_last_ns >= 0),
    profile_trace_id BLOB CHECK (profile_trace_id IS NULL OR length(profile_trace_id) = 16),
    profile_span_id BLOB CHECK (profile_span_id IS NULL OR length(profile_span_id) = 8),
    model_last_ns INTEGER CHECK (model_last_ns IS NULL OR model_last_ns >= 0),
    model_trace_id BLOB CHECK (model_trace_id IS NULL OR length(model_trace_id) = 16),
    model_span_id BLOB CHECK (model_span_id IS NULL OR length(model_span_id) = 8),
    CHECK ((profile IS NULL) = (profile_last_ns IS NULL)),
    CHECK ((profile IS NULL) = (profile_trace_id IS NULL)),
    CHECK ((profile IS NULL) = (profile_span_id IS NULL)),
    CHECK ((model IS NULL) = (model_last_ns IS NULL)),
    CHECK ((model IS NULL) = (model_trace_id IS NULL)),
    CHECK ((model IS NULL) = (model_span_id IS NULL))
) STRICT;

CREATE INDEX spans_trace_start ON spans(trace_id, start_ns, span_id);
CREATE INDEX spans_parent ON spans(trace_id, parent_span_id);
CREATE INDEX spans_session_start ON spans(root_session_id, start_ns);
CREATE INDEX spans_provider_model_start ON spans(provider, request_model, start_ns);
CREATE INDEX spans_tool_start ON spans(tool_name, start_ns);
CREATE INDEX spans_error_start ON spans(start_ns) WHERE status = 'error';
CREATE INDEX span_events_span_time ON span_events(trace_id, span_id, time_ns);
CREATE INDEX span_events_name_time ON span_events(name, time_ns);
CREATE INDEX traces_first ON traces(first_ns);
CREATE INDEX traces_last ON traces(last_ns DESC);
CREATE INDEX traces_session_last ON traces(root_session_id, last_ns DESC);
CREATE INDEX traces_status_last ON traces(status, last_ns DESC);
CREATE INDEX sessions_last ON sessions(last_ns DESC, root_session_id DESC);
CREATE INDEX sessions_profile_last ON sessions(profile, last_ns DESC, root_session_id DESC);
CREATE INDEX sessions_model_last ON sessions(model, last_ns DESC, root_session_id DESC);
"""

# v3 replaces the unreleased rollup table with family-specific projections.
V3_SCHEMA = (  # noqa: SIM905
"""CREATE TABLE span_fingerprints(trace_id BLOB NOT NULL, span_id BLOB NOT NULL, seen_ns INTEGER NOT NULL CHECK(seen_ns>=0), PRIMARY KEY(trace_id,span_id)) STRICT;
CREATE INDEX span_fingerprints_seen ON span_fingerprints(seen_ns,trace_id,span_id);
CREATE TABLE hourly_series(hour_ns INTEGER NOT NULL, group_by TEXT NOT NULL CHECK(group_by IN('none','model','tool','operation')), group_key TEXT NOT NULL, spans INTEGER NOT NULL CHECK(spans>=0), errors INTEGER NOT NULL CHECK(errors>=0), model_calls INTEGER NOT NULL CHECK(model_calls>=0), tool_calls INTEGER NOT NULL CHECK(tool_calls>=0), input_tokens INTEGER NOT NULL CHECK(input_tokens>=0), output_tokens INTEGER NOT NULL CHECK(output_tokens>=0), total_tokens INTEGER NOT NULL CHECK(total_tokens>=0), duration_ns INTEGER NOT NULL CHECK(duration_ns>=0), PRIMARY KEY(hour_ns,group_by,group_key)) STRICT;
CREATE TABLE hourly_distinct(hour_ns INTEGER NOT NULL, group_by TEXT NOT NULL CHECK(group_by IN('none','model','tool','operation')), group_key TEXT NOT NULL, identity_kind TEXT NOT NULL CHECK(identity_kind IN('session','trace')), identity_key BLOB NOT NULL, PRIMARY KEY(hour_ns,group_by,group_key,identity_kind,identity_key)) STRICT;
CREATE TABLE hourly_models(hour_ns INTEGER NOT NULL, model_key TEXT NOT NULL, provider TEXT, model TEXT NOT NULL, calls INTEGER NOT NULL CHECK(calls>=0), errors INTEGER NOT NULL CHECK(errors>=0), duration_ns INTEGER NOT NULL CHECK(duration_ns>=0), input_tokens INTEGER NOT NULL CHECK(input_tokens>=0), output_tokens INTEGER NOT NULL CHECK(output_tokens>=0), total_tokens INTEGER NOT NULL CHECK(total_tokens>=0), last_ns INTEGER NOT NULL CHECK(last_ns>=0), PRIMARY KEY(hour_ns,model_key)) STRICT;
CREATE TABLE hourly_tools(hour_ns INTEGER NOT NULL, tool_key TEXT NOT NULL, tool_name TEXT NOT NULL, tool_type TEXT, calls INTEGER NOT NULL CHECK(calls>=0), errors INTEGER NOT NULL CHECK(errors>=0), duration_ns INTEGER NOT NULL CHECK(duration_ns>=0), argument_bytes INTEGER NOT NULL CHECK(argument_bytes>=0), result_bytes INTEGER NOT NULL CHECK(result_bytes>=0), last_ns INTEGER NOT NULL CHECK(last_ns>=0), PRIMARY KEY(hour_ns,tool_key)) STRICT;
CREATE TABLE hourly_latency(hour_ns INTEGER NOT NULL, family TEXT NOT NULL CHECK(family IN('model','tool')), family_key TEXT NOT NULL, bucket INTEGER NOT NULL CHECK(bucket BETWEEN 0 AND 63), calls INTEGER NOT NULL CHECK(calls>=0), PRIMARY KEY(hour_ns,family,family_key,bucket)) STRICT;
CREATE INDEX hourly_distinct_range ON hourly_distinct(group_by,group_key,hour_ns,identity_kind);
CREATE INDEX hourly_models_range ON hourly_models(hour_ns,provider,model);
CREATE INDEX hourly_tools_range ON hourly_tools(hour_ns,tool_name,tool_type);
CREATE INDEX hourly_latency_range ON hourly_latency(family,family_key,hour_ns,bucket);""").split(';')

MIGRATIONS_2 = (

        "ALTER TABLE spans ADD COLUMN error_code TEXT",
        "ALTER TABLE spans ADD COLUMN run_id TEXT",
        "ALTER TABLE spans ADD COLUMN parent_run_id TEXT",
        "ALTER TABLE spans ADD COLUMN outcome TEXT",
        "ALTER TABLE spans ADD COLUMN cache_read_tokens INTEGER CHECK (cache_read_tokens IS NULL OR cache_read_tokens >= 0)",
        "ALTER TABLE spans ADD COLUMN cache_write_tokens INTEGER CHECK (cache_write_tokens IS NULL OR cache_write_tokens >= 0)",
        "ALTER TABLE spans ADD COLUMN ttft_ns INTEGER CHECK (ttft_ns IS NULL OR ttft_ns >= 0)",
        "ALTER TABLE spans ADD COLUMN retry_count INTEGER CHECK (retry_count IS NULL OR retry_count >= 0)",

)
_V5_SCHEMA = (
    "ALTER TABLE viewer_meta ADD COLUMN v5_backfill_key BLOB",
    "ALTER TABLE hourly_models ADD COLUMN cache_read_tokens INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE hourly_models ADD COLUMN cache_write_tokens INTEGER NOT NULL DEFAULT 0",
    """CREATE TABLE hourly_ttft(hour_ns INTEGER NOT NULL, model_key TEXT NOT NULL,
        bucket INTEGER NOT NULL CHECK(bucket BETWEEN 0 AND 63), calls INTEGER NOT NULL CHECK(calls>0),
        PRIMARY KEY(hour_ns,model_key,bucket)) STRICT""",
    "CREATE INDEX hourly_ttft_range ON hourly_ttft(model_key,hour_ns,bucket,calls)",
    """CREATE TABLE hourly_errors(hour_ns INTEGER NOT NULL, operation TEXT NOT NULL,
        class_key TEXT NOT NULL, calls INTEGER NOT NULL CHECK(calls>0),
        PRIMARY KEY(hour_ns,operation,class_key)) STRICT""",
)

_TRACE_UPSERT = """
INSERT INTO traces (
    trace_id, first_ns, last_ns, root_span_id, root_session_id,
    status, span_count, error_count
) VALUES (
    :trace_id, :first_ns, :last_ns, :root_span_id, :root_session_id,
    :status, :span_count, :error_count
)
ON CONFLICT(trace_id) DO UPDATE SET
    first_ns = MIN(traces.first_ns, excluded.first_ns),
    last_ns = MAX(traces.last_ns, excluded.last_ns),
    root_span_id = COALESCE(traces.root_span_id, excluded.root_span_id),
    root_session_id = COALESCE(traces.root_session_id, excluded.root_session_id),
    status = CASE
        WHEN traces.status = 'error' OR excluded.status = 'error' THEN 'error'
        WHEN traces.status = 'ok' OR excluded.status = 'ok' THEN 'ok'
        ELSE 'unset'
    END,
    span_count = traces.span_count + excluded.span_count,
    error_count = traces.error_count + excluded.error_count;
"""

_SESSION_UPSERT = """
INSERT INTO sessions (
    root_session_id, first_ns, last_ns, last_trace_id,
    span_count, turn_count, model_count, tool_count, error_count,
    input_tokens, output_tokens, total_tokens,
    profile, model, last_span_id,
    profile_last_ns, profile_trace_id, profile_span_id,
    model_last_ns, model_trace_id, model_span_id
) VALUES (
    :root_session_id, :first_ns, :last_ns, :last_trace_id,
    :span_count, :turn_count, :model_count, :tool_count, :error_count,
    :input_tokens, :output_tokens, :total_tokens,
    :profile, :model, :last_span_id,
    :profile_last_ns, :profile_trace_id, :profile_span_id,
    :model_last_ns, :model_trace_id, :model_span_id
)
ON CONFLICT(root_session_id) DO UPDATE SET
    first_ns = MIN(sessions.first_ns, excluded.first_ns),
    last_ns = MAX(sessions.last_ns, excluded.last_ns),
    last_trace_id = CASE
        WHEN (excluded.last_ns, excluded.last_trace_id, excluded.last_span_id) >
        (sessions.last_ns, sessions.last_trace_id, sessions.last_span_id)
        THEN excluded.last_trace_id ELSE sessions.last_trace_id
    END,
    last_span_id = CASE
        WHEN (excluded.last_ns, excluded.last_trace_id, excluded.last_span_id) >
        (sessions.last_ns, sessions.last_trace_id, sessions.last_span_id)
        THEN excluded.last_span_id ELSE sessions.last_span_id
    END,
    span_count = sessions.span_count + excluded.span_count,
    turn_count = sessions.turn_count + excluded.turn_count,
    model_count = sessions.model_count + excluded.model_count,
    tool_count = sessions.tool_count + excluded.tool_count,
    error_count = sessions.error_count + excluded.error_count,
    input_tokens = sessions.input_tokens + excluded.input_tokens,
    output_tokens = sessions.output_tokens + excluded.output_tokens,
    total_tokens = sessions.total_tokens + excluded.total_tokens,
    profile = CASE
        WHEN excluded.profile IS NOT NULL AND (
            sessions.profile IS NULL OR
            (excluded.profile_last_ns, excluded.profile_trace_id, excluded.profile_span_id) >
            (sessions.profile_last_ns, sessions.profile_trace_id, sessions.profile_span_id)
        ) THEN excluded.profile ELSE sessions.profile
    END,
    profile_last_ns = CASE
        WHEN excluded.profile IS NOT NULL AND (
            sessions.profile IS NULL OR
            (excluded.profile_last_ns, excluded.profile_trace_id, excluded.profile_span_id) >
            (sessions.profile_last_ns, sessions.profile_trace_id, sessions.profile_span_id)
        ) THEN excluded.profile_last_ns ELSE sessions.profile_last_ns
    END,
    profile_trace_id = CASE
        WHEN excluded.profile IS NOT NULL AND (
            sessions.profile IS NULL OR
            (excluded.profile_last_ns, excluded.profile_trace_id, excluded.profile_span_id) >
            (sessions.profile_last_ns, sessions.profile_trace_id, sessions.profile_span_id)
        ) THEN excluded.profile_trace_id ELSE sessions.profile_trace_id
    END,
    profile_span_id = CASE
        WHEN excluded.profile IS NOT NULL AND (
            sessions.profile IS NULL OR
            (excluded.profile_last_ns, excluded.profile_trace_id, excluded.profile_span_id) >
            (sessions.profile_last_ns, sessions.profile_trace_id, sessions.profile_span_id)
        ) THEN excluded.profile_span_id ELSE sessions.profile_span_id
    END,
    model = CASE
        WHEN excluded.model IS NOT NULL AND (
            sessions.model IS NULL OR
            (excluded.model_last_ns, excluded.model_trace_id, excluded.model_span_id) >
            (sessions.model_last_ns, sessions.model_trace_id, sessions.model_span_id)
        ) THEN excluded.model ELSE sessions.model
    END,
    model_last_ns = CASE
        WHEN excluded.model IS NOT NULL AND (
            sessions.model IS NULL OR
            (excluded.model_last_ns, excluded.model_trace_id, excluded.model_span_id) >
            (sessions.model_last_ns, sessions.model_trace_id, sessions.model_span_id)
        ) THEN excluded.model_last_ns ELSE sessions.model_last_ns
    END,
    model_trace_id = CASE
        WHEN excluded.model IS NOT NULL AND (
            sessions.model IS NULL OR
            (excluded.model_last_ns, excluded.model_trace_id, excluded.model_span_id) >
            (sessions.model_last_ns, sessions.model_trace_id, sessions.model_span_id)
        ) THEN excluded.model_trace_id ELSE sessions.model_trace_id
    END,
    model_span_id = CASE
        WHEN excluded.model IS NOT NULL AND (
            sessions.model IS NULL OR
            (excluded.model_last_ns, excluded.model_trace_id, excluded.model_span_id) >
            (sessions.model_last_ns, sessions.model_trace_id, sessions.model_span_id)
        ) THEN excluded.model_span_id ELSE sessions.model_span_id
    END;
"""

_FINGERPRINT_INSERT = "INSERT INTO span_fingerprints (trace_id, span_id, seen_ns) VALUES (?, ?, ?) ON CONFLICT(trace_id, span_id) DO NOTHING"

_SPAN_INSERT = (
    f"INSERT INTO spans ({', '.join(SPAN_COLUMNS)}) VALUES ({', '.join(':' + name for name in SPAN_COLUMNS)}) "
    "ON CONFLICT(trace_id, span_id) DO NOTHING"
)
_EVENT_INSERT = f"INSERT INTO span_events ({', '.join(EVENT_COLUMNS)}) VALUES ({', '.join(':' + name for name in EVENT_COLUMNS)})"
def project_span(span: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The trace candidate and optional session candidate of one newly inserted span."""
    root = root_session_id(span["session_id"])
    error_count = 1 if span["status"] == "error" else 0
    trace = _trace_candidate(span, root, error_count)
    return trace, None if root is None else _session_candidate(span, root, error_count)


def _trace_candidate(span: dict[str, Any], root: str | None, error_count: int) -> dict[str, Any]:
    return {
        "trace_id": span["trace_id"],
        "first_ns": span["start_ns"],
        "last_ns": span["end_ns"],
        "root_span_id": span["span_id"] if span["parent_span_id"] is None else None,
        "root_session_id": root,
        "status": span["status"],
        "span_count": 1,
        "error_count": error_count,
    }


def _session_candidate(span: dict[str, Any], root: str, error_count: int) -> dict[str, Any]:
    operation = span["operation"]
    is_chat = operation == "chat"
    profile = span["agent_name"] if operation == "invoke_agent" else None
    model = None
    if is_chat:
        model = span["response_model"] if span["response_model"] is not None else span["request_model"]
    session = {
        "root_session_id": root,
        "first_ns": span["start_ns"],
        "last_ns": span["end_ns"],
        "last_trace_id": span["trace_id"],
        "last_span_id": span["span_id"],
        "span_count": 1,
        "turn_count": int(operation == "turn"),
        "model_count": int(is_chat),
        "tool_count": int(operation == "execute_tool"),
        "error_count": error_count,
        "input_tokens": (span["input_tokens"] or 0) if is_chat else 0,
        "output_tokens": (span["output_tokens"] or 0) if is_chat else 0,
        "total_tokens": (span["total_tokens"] or 0) if is_chat else 0,
        "profile": profile,
        "model": model,
    }
    for name, value in (("profile", profile), ("model", model)):
        latest = value is not None
        session[f"{name}_last_ns"] = span["end_ns"] if latest else None
        session[f"{name}_trace_id"] = span["trace_id"] if latest else None
        session[f"{name}_span_id"] = span["span_id"] if latest else None
    return session



def _connect(path: Path, **options: Any) -> sqlite3.Connection:
    connection = sqlite3.connect(path, check_same_thread=False, **options)
    connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA synchronous = NORMAL")
    return connection


def _set_v3_tables(connection: sqlite3.Connection) -> None:
    for statement in V3_SCHEMA:
        if statement.strip():
            connection.execute(statement)


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result.setdefault("events", [])
    return result


def _model_key(row: dict[str, Any]) -> str:
    return json.dumps([row.get("provider"), row.get("response_model") or row.get("request_model")], separators=(",", ":"))


def _tool_key(row: dict[str, Any]) -> str:
    return json.dumps([row.get("tool_name"), row.get("tool_type")], separators=(",", ":"))


def _upsert_series(connection: sqlite3.Connection, row: dict[str, Any], hour: int, group: str, key: str) -> None:
    model = row["operation"] == "chat" and (row.get("response_model") or row.get("request_model")) is not None
    tool = row["operation"] == "execute_tool" and row.get("tool_name") is not None
    connection.execute("""INSERT INTO hourly_series VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(hour_ns,group_by,group_key) DO UPDATE SET spans=spans+1,errors=errors+excluded.errors,model_calls=model_calls+excluded.model_calls,tool_calls=tool_calls+excluded.tool_calls,input_tokens=input_tokens+excluded.input_tokens,output_tokens=output_tokens+excluded.output_tokens,total_tokens=total_tokens+excluded.total_tokens,duration_ns=duration_ns+excluded.duration_ns""", (hour, group, key, 1, int(row["status"] == "error"), int(model), int(tool), row.get("input_tokens") or 0 if model else 0, row.get("output_tokens") or 0 if model else 0, row.get("total_tokens") or 0 if model else 0, row["duration_ns"]))
    _insert_distinct(connection, row, hour, group, key)


def _insert_distinct(connection: sqlite3.Connection, row: dict[str, Any], hour: int, group: str, key: str) -> None:
    for kind, identity in (("trace", row["trace_id"]), ("session", root_session_id(row.get("session_id")))):
        if identity is not None:
            connection.execute("INSERT OR IGNORE INTO hourly_distinct VALUES(?,?,?,?,?)", (hour, group, key, kind, identity.encode() if isinstance(identity, str) else identity))


def _project_rollup(connection: sqlite3.Connection, row: dict[str, Any]) -> None:
    hour = row["start_ns"] // HOUR_NS * HOUR_NS
    _upsert_series(connection, row, hour, "none", "")
    _upsert_series(connection, row, hour, "operation", row["operation"])
    model = row["operation"] == "chat" and (row.get("response_model") or row.get("request_model")) is not None
    tool = row["operation"] == "execute_tool" and row.get("tool_name") is not None
    if model:
        key = _model_key(row)
        connection.execute("""INSERT INTO hourly_models (hour_ns,model_key,provider,model,calls,errors,duration_ns,input_tokens,output_tokens,total_tokens,last_ns) VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(hour_ns,model_key) DO UPDATE SET calls=calls+1,errors=errors+excluded.errors,duration_ns=duration_ns+excluded.duration_ns,input_tokens=input_tokens+excluded.input_tokens,output_tokens=output_tokens+excluded.output_tokens,total_tokens=total_tokens+excluded.total_tokens,last_ns=MAX(last_ns,excluded.last_ns)""", (hour,key,row.get("provider"),row.get("response_model") or row.get("request_model"),1,int(row["status"]=="error"),row["duration_ns"],row.get("input_tokens") or 0,row.get("output_tokens") or 0,row.get("total_tokens") or 0,row["end_ns"]))
        bucket = _histogram_bucket(row["duration_ns"])
        connection.execute("INSERT INTO hourly_latency VALUES(?,?,?,?,1) ON CONFLICT(hour_ns,family,family_key,bucket) DO UPDATE SET calls=calls+1", (hour,"model",key,bucket))
        _upsert_series(connection, row, hour, "model", key)
    if tool:
        key = _tool_key(row)
        connection.execute("""INSERT INTO hourly_tools VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(hour_ns,tool_key) DO UPDATE SET calls=calls+1,errors=errors+excluded.errors,duration_ns=duration_ns+excluded.duration_ns,argument_bytes=argument_bytes+excluded.argument_bytes,result_bytes=result_bytes+excluded.result_bytes,last_ns=MAX(last_ns,excluded.last_ns)""", (hour,key,row["tool_name"],row.get("tool_type"),1,int(row["status"]=="error"),row["duration_ns"],row.get("tool_argument_bytes") or 0,row.get("tool_result_bytes") or 0,row["end_ns"]))
        bucket = _histogram_bucket(row["duration_ns"])
        connection.execute("INSERT INTO hourly_latency VALUES(?,?,?,?,1) ON CONFLICT(hour_ns,family,family_key,bucket) DO UPDATE SET calls=calls+1", (hour,"tool",key,bucket))
        _upsert_series(connection, row, hour, "tool", key)


def _project_v5(connection: sqlite3.Connection, row: dict[str, Any]) -> None:
    hour = row["start_ns"] // HOUR_NS * HOUR_NS
    model = row["response_model"] or row["request_model"]
    if row["operation"] == "chat" and model is not None:
        if row["cache_read_tokens"] or row["cache_write_tokens"]:
            connection.execute(
                "UPDATE hourly_models SET cache_read_tokens=cache_read_tokens+?, cache_write_tokens=cache_write_tokens+? "
                "WHERE hour_ns=? AND model_key=?",
                (row["cache_read_tokens"] or 0, row["cache_write_tokens"] or 0, hour, _model_key(row)),
            )
        if row["ttft_ns"] is not None:
            connection.execute(
                "INSERT INTO hourly_ttft VALUES(?,json_array(?,?),?,1) "
                "ON CONFLICT(hour_ns,model_key,bucket) DO UPDATE SET calls=calls+1",
                (hour, row["provider"], model, _histogram_bucket(row["ttft_ns"])),
            )
    if row["status"] == "error":
        # JSON null is a unique rollup key, unlike SQL NULL, and cannot collide with a string.
        connection.execute(
            "INSERT INTO hourly_errors VALUES(?,?,json_quote(?),1) "
            "ON CONFLICT(hour_ns,operation,class_key) DO UPDATE SET calls=calls+1",
            (hour, row["operation"], row["error_type"]),
        )


def open_database(path: Path) -> None:
    """Create or migrate the database to ``SCHEMA_VERSION``; the receiver's writer thread calls it before serving."""
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    os.close(descriptor); os.chmod(path, 0o600)
    connection = _connect(path)
    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if not 0 <= version <= SCHEMA_VERSION: raise RuntimeError(f"telemetry database schema {version} is not supported (expected {SCHEMA_VERSION})")
        _enable_incremental_vacuum(connection, path)
        # An interrupted explicit reclaim may have left a valid database in rollback-journal mode.
        if connection.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
            raise RuntimeError("telemetry database could not enter WAL mode")
        if version == SCHEMA_VERSION: return
        connection.execute("BEGIN IMMEDIATE")
        try:
            if version == 0:
                for statement in SCHEMA.split(";"):
                    if statement.strip(): connection.execute(statement)
                connection.execute("INSERT INTO viewer_meta (singleton,schema_version) VALUES (1,1)"); version = 1
            if version == 1:
                for statement in MIGRATIONS_2:
                    connection.execute(statement)
            if version < 3:
                _migrate_v3(connection)
            if version < 5:
                # Slice-4 preview databases can already have this index at v3.
                connection.execute("CREATE INDEX IF NOT EXISTS spans_start ON spans(start_ns)")
                for statement in _V5_SCHEMA:
                    connection.execute(statement)
                connection.execute("""UPDATE viewer_meta SET
                    schema_version=CASE WHEN EXISTS(SELECT 1 FROM spans) THEN 4 ELSE 5 END,
                    v5_backfill_key=CASE WHEN EXISTS(SELECT 1 FROM spans) THEN X'' ELSE NULL END
                    WHERE singleton=1""")
            if version < 6:
                for statement in content.SCHEMA:
                    connection.execute(statement)
            if version < 7:
                for statement in content.MIGRATION_7:
                    connection.execute(statement)
            if version < 8:
                for statement in control.SCHEMA:
                    connection.execute(statement)
            if version < 9:
                connection.execute(content.ATTEMPT_OUTPUT_SCHEMA)
            connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            connection.commit()
        except BaseException:
            connection.rollback(); raise
    finally: connection.close()


def _enable_incremental_vacuum(connection: sqlite3.Connection, path: Path) -> None:
    """Size reclaim needs ``auto_vacuum=INCREMENTAL``; an existing file only changes mode through ``VACUUM``."""
    if connection.execute("PRAGMA auto_vacuum").fetchone()[0] == 2: return
    if path.stat().st_size > VACUUM_MAX_BYTES:  # keep auto_vacuum=0; the size stall rule and page reuse still bound it
        print("zeta otel receiver: database is too large to enable incremental vacuum; size reclaim is limited", file=sys.stderr)
        return
    connection.execute("PRAGMA auto_vacuum = INCREMENTAL")
    try: connection.execute("VACUUM")
    except sqlite3.OperationalError:  # disk full: keep auto_vacuum=0; the size stall rule still keeps the rows
        print("zeta otel receiver: could not enable incremental vacuum; size reclaim is limited", file=sys.stderr)


def _migrate_v3(connection: sqlite3.Connection) -> None:
    """Create the v3 tables and backfill fingerprints and rollups from every raw span."""
    _set_v3_tables(connection)
    connection.row_factory = sqlite3.Row
    for raw in connection.execute("SELECT * FROM spans"):
        row = _row_dict(raw)
        connection.execute("INSERT OR IGNORE INTO span_fingerprints VALUES(?,?,?)", (row["trace_id"],row["span_id"],row["start_ns"]))
        _project_rollup(connection, row)


def _histogram_bucket(duration_ns: int) -> int:
    return 0 if duration_ns == 0 else min(63, duration_ns.bit_length())


DAY_NS = 86_400 * 10**9
HOUR_NS = 3_600 * 10**9
STARTUP_SECONDS = 2.0
VACUUM_PAGES = 1_000
_ROLLUP_TABLES = (
    ("hourly_series", "hour_ns,group_by,group_key"), ("hourly_distinct", "hour_ns,group_by,group_key,identity_kind,identity_key"),
    ("hourly_models", "hour_ns,model_key"), ("hourly_tools", "hour_ns,tool_key"), ("hourly_latency", "hour_ns,family,family_key,bucket"),
    ("hourly_ttft", "hour_ns,model_key,bucket"), ("hourly_errors", "hour_ns,operation,class_key"),
)
# (family, table, age column, oldest-first order)
_RETENTION_ORDER = (
    ("raw", "spans", "start_ns", "start_ns,trace_id,span_id"),
    ("fingerprints", "span_fingerprints", "seen_ns", "seen_ns,trace_id,span_id"),
    *(("rollups", table, "hour_ns", order) for table, order in _ROLLUP_TABLES),
)
# an orphan trace has no spans left; an orphan session has no traces left
_ORPHAN_DELETE = {
    "traces": "DELETE FROM traces WHERE trace_id=?1 AND NOT EXISTS(SELECT 1 FROM spans WHERE trace_id=?1)",
    "sessions": "DELETE FROM sessions WHERE root_session_id=?1 AND NOT EXISTS(SELECT 1 FROM traces WHERE root_session_id=?1)",
}
_SWEEP_START: dict[str, bytes | str] = {"traces": b"", "sessions": ""}
_SWEEP_KEY = {"traces": "trace_id", "sessions": "root_session_id"}


@dataclass(frozen=True, slots=True)
class _LookupAttempt:
    owner: CaptureOwner
    attempt_id: str
    facts_json: str


_WAKE = object()
type _FinalizedTask = tuple[content.FinalizedObservation, SpoolFile, FaultCallback | None, Callable[[], None] | None]
type _Payload = list[dict[str, Any]] | content.Observation | _FinalizedTask | control.Request | _LookupAttempt | content.OutputBatch | content.OutputLink
type _Work = tuple[_Payload, Callable[[object], None], int]


class _IngestQueue(queue.Queue[_Work | None]):
    """Count pending request wire bytes atomically with insertion/removal, not Python heap size."""

    def __init__(self) -> None:
        super().__init__(INGEST_QUEUE_CAPACITY)
        self._bytes = self._high_water = 0
        self._control_entries = 0
        self._controls = deque()
        self._woken = False

    def wake(self) -> None:
        with self.not_empty:
            self._woken = True
            self.not_empty.notify()

    def put_control(self, item: _Work) -> None:
        request = item[0]
        if isinstance(request, control.Request):
            cost = max(1, len(request.batch.entries)) if request.batch else 1
        elif isinstance(request, (_LookupAttempt, content.OutputBatch, content.OutputLink)):
            cost = 1
        else:
            raise TypeError(f"unexpected control-lane payload {type(request).__name__}")
        with self.not_empty:
            if self._control_entries + cost > 16_384:
                raise queue.Full
            self._control_entries += cost
            self._controls.append((item, cost))
            self.unfinished_tasks += 1
            self.not_empty.notify()

    def put(self, item: _Work | None, block: bool = True, timeout: float | None = None) -> None:
        # Queue.get uses the combined size; ordinary producers use only their lane.
        with self.not_full:
            if len(self.queue) >= self.maxsize and (not block or not self.not_full.wait_for(
                lambda: len(self.queue) < self.maxsize, timeout=timeout,
            )):
                raise queue.Full
            super()._put(item)
            if item is not None:
                self._bytes += item[2]
                self._high_water = max(self._high_water, self._bytes)
            self.unfinished_tasks += 1
            self.not_empty.notify()

    def _qsize(self) -> int:
        return len(self.queue) + len(self._controls) + int(self._woken)

    def _get(self) -> Any:
        if self._controls:
            item, cost = self._controls.popleft()
            self._control_entries -= cost
            return item
        if self.queue:
            item = super()._get()
            if item is not None:
                self._bytes -= item[2]
            return item
        self._woken = False
        return _WAKE

    def snapshot(self) -> tuple[int, int]:
        with self.mutex:
            return len(self.queue), self._high_water


def storage_usage(connection: sqlite3.Connection, oldest_raw_ns: int | None, now_ns: int) -> dict[str, Any]:
    pages = connection.execute("PRAGMA page_count").fetchone()[0]
    free = connection.execute("PRAGMA freelist_count").fetchone()[0]
    page_size = connection.execute("PRAGMA page_size").fetchone()[0]
    return {
        "logical_bytes": (pages - free) * page_size,
        "raw_retained_ns": None if oldest_raw_ns is None else max(0, now_ns - oldest_raw_ns),
    }


def _probe_layout(path: Path) -> tuple[int, int, int] | None:
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0)
    except sqlite3.Error:
        return None
    try:
        user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
        page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
        return user_version, schema_version, page_size
    except sqlite3.Error:
        return None
    finally:
        conn.close()


class Writer:
    """The receiver's one writer thread: it migrates, catches up retention, then commits ingest batches."""

    def __init__(self, path: Path, *, clock_ns: Callable[[], int] = time.time_ns,
                 counts: Counts | None = None, sweep_clock: Callable[[], float] = time.monotonic,
                 max_bytes: int | None = None,
                 sample_interval: float = SAMPLE_INTERVAL_SECONDS) -> None:
        self._path = path; self._clock_ns = clock_ns
        self._home = path.parent.parent
        self._explicit_max_bytes = max_bytes
        self._sweep_clock = sweep_clock
        self._content_sweep: content.Sweep | None = None
        self._next_sweep = 0.0
        self._stopping = threading.Event()
        self._connection: sqlite3.Connection
        self._queue = _IngestQueue()
        self._capture_ledger: SpoolLedger | None = None
        self._counts = counts or Counts()
        self._last_commit_ns: int | None = None
        self._last_prune_ns: int | None = None
        self._last_reclaim_ns: int | None = None
        self._thread = threading.Thread(target=self._run, name="zeta-otel-receiver-writer", daemon=True)
        self._ready = threading.Event(); self._startup_error: BaseException | None = None
        self._step_lock = threading.Lock()
        self._reclaim_wake = threading.Event()
        self._reclaim_pending_blobs: list[str] = []
        self._owner_req_lock = threading.Lock()
        self._owner_sweep_requested = False
        self._stalled_bytes: int | None = None  # in memory only: a restart may try one size victim again
        self._incremental = False
        self._sweep = dict(_SWEEP_START)
        # a projection is swept once its cursor ends a pass that began at the start after the last deletion and found no orphan
        self._clean_pass = dict.fromkeys(_SWEEP_KEY, True)
        self._swept: set[str] = set()
        self.committed_sequence = 0
        self._sql_meta: dict[str, Any] | None = None
        cap_source: int | Callable[[], int] = max_bytes if max_bytes is not None else (lambda: MAX_BYTES)
        self._capacity = CapacityMonitor(
            path,
            cap_bytes=cap_source,
            clock_ns=clock_ns,
            require_db=False,
            on_need_reclaim=self._on_need_reclaim,
        )
        self._capacity_timer = CapacityTimer(self._capacity, interval_seconds=sample_interval)

    @property
    def capacity(self) -> CapacityMonitor:
        return self._capacity

    @property
    def storage_status(self) -> dict[str, Any] | None:
        meta = self._sql_meta
        if meta is None:
            return None
        snap = self._capacity.snapshot()
        if snap.used_bytes is None:
            cap_state = CapState.OVER_CAP
        elif snap.capacity_state == CapacityState.AVAILABLE and snap.used_bytes <= snap.max_bytes:
            cap_state = CapState.WITHIN_CAP
        elif snap.db_bytes is not None and snap.db_bytes > snap.max_bytes and (meta["stalled"] or not meta["incremental"]):
            cap_state = CapState.RECLAIM_REQUIRED
        else:
            cap_state = CapState.PRUNING
        snap_fields = snap.to_storage_dict()
        last_reclaim = snap_fields["last_reclaim_ns"]
        meta_reclaim = meta["fields"].get("last_reclaim_ns")
        if meta_reclaim is not None and (last_reclaim is None or meta_reclaim > last_reclaim):
            snap_fields["last_reclaim_ns"] = meta_reclaim
        merged = {**dict.fromkeys(STORAGE_NUMBERS), **meta["fields"], **snap_fields}
        return {
            **{key: merged.get(key) for key in STORAGE_NUMBERS},
            "cap_state": cap_state,
            "capacity_state": snap.capacity_state,
            "capacity_warning": snap.capacity_warning,
        }

    def start(self) -> None:
        """Start the writer thread and block until it has migrated and caught up; call it off the event loop."""
        self._thread.start(); self._ready.wait()
        if self._startup_error is not None: raise self._startup_error

    def start_capacity_timer(self) -> None:
        """Start the dedicated off-loop 250 ms capacity sampling timer."""
        self._capacity_timer.start()

    def stop_capacity_timer(self) -> None:
        """Stop the dedicated off-loop capacity sampling timer."""
        self._capacity_timer.stop()

    def attach_capture_ledger(
        self,
        ledger: SpoolLedger | None,
    ) -> None:
        """Attach the receiver-owned spool inventory to the capacity monitor while capture is active."""
        self._capture_ledger = ledger
        self._capacity.attach_ledger(ledger)

    def _on_need_reclaim(self, snap: CapacitySnapshot) -> None:
        self._reclaim_wake.set()
        if self._thread.is_alive() and not self._stopping.is_set():
            self._queue.wake()

    def request_owner_purge(self) -> None:
        """Schedule an exact-owner deletion sweep (deferred behind any admitted in-flight commit)."""
        with self._owner_req_lock:
            self._owner_sweep_requested = True
            self._capacity.set_owner_purge_pending(True)
        self._reclaim_wake.set()
        if self._thread.is_alive() and not self._stopping.is_set():
            self._queue.wake()

    def _consume_owner_sweep_request(self) -> bool:
        with self._owner_req_lock:
            requested = self._owner_sweep_requested
            self._owner_sweep_requested = False
            return requested

    def _clear_owner_purge_if_idle(self) -> bool:
        with self._owner_req_lock:
            if self._owner_sweep_requested:
                return False
            self._capacity.set_owner_purge_pending(False)
            return True

    def queue_health(self) -> tuple[int, int]:
        return self._queue.snapshot()

    def submit(self, rows: list[dict[str, Any]], *, wire_bytes: int = 0) -> asyncio.Future[int]:
        return self._enqueue(rows, wire_bytes=wire_bytes)

    def submit_content(self, observation: content.Observation) -> asyncio.Future[None]:
        """Nonblocking admission; only the writer processes the immutable payload."""
        return self._enqueue(observation)

    def lookup_committed_attempt(
        self,
        owner: CaptureOwner,
        attempt_id: str,
        facts_json: str,
        *,
        timeout: float = 1.0,
    ) -> tuple[str, str | None, int | None]:
        """Read-only lookup on the sole writer control lane for lost-ack replay during refusal."""
        if self._stopping.is_set() or not self._thread.is_alive():
            return "stopping", None, None
        done = threading.Event()
        result: list[object] = []

        def reply(value: object) -> None:
            result.append(value)
            done.set()

        try:
            self._queue.put_control((_LookupAttempt(owner, attempt_id, facts_json), reply, 0))
        except queue.Full:
            return "absent", None, None
        if not done.wait(timeout=timeout):
            return "absent", None, None
        outcome = result[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome  # type: ignore[return-value]

    def submit_finalized_sync(
        self,
        observation: content.FinalizedObservation,
        *,
        spool: SpoolFile,
        fault_hook: FaultCallback | None = None,
        check_active: Callable[[], None] | None = None,
        timeout: float = 30.0,
    ) -> None:
        """Submit finalized canonical v2 content to the sole SQLite writer thread and await commit."""
        if self._stopping.is_set() or not self._thread.is_alive():
            raise content.ContentRefused("stopping")
        done = threading.Event()
        cancelled = threading.Event()
        box: list[object] = []
        # The writer mailbox owns its duplicate until it completes, even if the
        # submitting socket times out and purges its side of the attempt.
        ledger = self._capture_ledger
        if ledger is None:
            raise content.ContentRefused("stopping")
        writer_fd, release = ledger.pin_for_writer(spool)
        observation = replace(observation, compressed_fd=writer_fd)

        def guard() -> None:
            if cancelled.is_set():
                raise content.ContentRefused("cancelled")
            if check_active is not None:
                check_active()

        def reply(outcome: object) -> None:
            release()
            box.append(outcome)
            done.set()

        try:
            self._queue.put(((observation, spool, fault_hook, guard), reply, observation.compressed_bytes), timeout=timeout)
        except BaseException:
            release()
            raise
        if not done.wait(timeout=timeout):
            cancelled.set()
            raise TimeoutError("sole writer commit timed out")
        outcome = box[0]
        if isinstance(outcome, BaseException):
            raise outcome

    def commit_output(self, batch: content.OutputBatch | content.OutputLink) -> None:
        """Commit a receiver-redacted, independently admitted output batch."""
        if self._stopping.is_set() or not self._thread.is_alive():
            raise control.ControlRefused("stopping")
        done = threading.Event()
        result: list[object] = []

        def reply(value: object) -> None:
            result.append(value)
            done.set()

        try:
            self._queue.put_control((batch, reply, 0))
        except queue.Full:
            raise control.ControlRefused("queue_full") from None
        if not done.wait(4):
            raise TimeoutError("output commit acknowledgement timeout")
        if isinstance(result[0], BaseException):
            raise result[0]

    def capture_control(self, request: control.Request) -> dict:
        """Execute a safe control operation through the same SQLite writer mailbox."""
        if self._stopping.is_set() or not self._thread.is_alive():
            raise control.ControlRefused("stopping")
        done = threading.Event()
        result: list[object] = []

        def reply(value: object) -> None:
            result.append(value)
            done.set()

        try:
            self._queue.put_control((request, reply, 0))
        except queue.Full:
            raise control.ControlRefused("queue_full") from None
        if not done.wait(1):
            raise TimeoutError("capture control acknowledgement timeout")
        if isinstance(result[0], BaseException):
            raise result[0]
        return result[0]

    def _control(self, request: control.Request) -> dict:
        try:
            return control.transact(self._connection, self._home, request, self._clock_ns)
        finally:
            self._observe_layout()
            self._update_sql_meta(self._clock_ns())
            self._capacity.sample("control")

    def _enqueue(self, item: _Payload, *, wire_bytes: int = 0) -> asyncio.Future:
        loop = asyncio.get_running_loop(); future = loop.create_future()
        def settle(outcome: object) -> None:
            if future.done(): return
            future.set_exception(outcome) if isinstance(outcome, BaseException) else future.set_result(outcome)
        self._queue.put_nowait((item, lambda outcome: loop.call_soon_threadsafe(settle, outcome), wire_bytes)); return future

    def close(self) -> None:
        self._stopping.set()
        self.stop_capacity_timer()
        try: self._queue.put(None, timeout=GRACEFUL_COMMIT_TIMEOUT_SECONDS)
        except queue.Full: return
        if self._thread.ident is not None:
            self._thread.join(GRACEFUL_COMMIT_TIMEOUT_SECONDS)

    def _observe_layout(self) -> None:
        c = self._connection
        user_version = int(c.execute("PRAGMA user_version").fetchone()[0])
        schema_version = int(c.execute("PRAGMA schema_version").fetchone()[0])
        page_size = int(c.execute("PRAGMA page_size").fetchone()[0])
        self._capacity.observe_db_layout(
            user_version=user_version,
            schema_version=schema_version,
            page_size=page_size,
        )

    def _update_sql_meta(self, now_ns: int, *, stalled: bool | None = None) -> None:
        c = self._connection
        oldest = c.execute("SELECT MIN(start_ns) FROM spans").fetchone()[0]
        prev_stalled = False if self._sql_meta is None else bool(self._sql_meta["stalled"])
        self._sql_meta = {
            "incremental": self._incremental,
            "stalled": prev_stalled if stalled is None else stalled,
            "fields": {
                **storage_usage(c, oldest, self._clock_ns()),
                "last_commit_ns": self._last_commit_ns,
                "last_prune_ns": self._last_prune_ns,
                "last_reclaim_ns": self._last_reclaim_ns,
                "raw_cutoff_ns": now_ns - RAW_DAYS * DAY_NS,
                "orphan_count": 0 if self._swept == set(_SWEEP_KEY) else None,
            },
        }

    def _catch_up(self) -> None:
        try:
            self._control(control.Request("sweep"))
        except control.ControlRefused:
            # OTLP remains available; capture rechecks trusted time on every operation.
            pass
        self.committed_sequence = self._connection.execute("SELECT committed_sequence FROM viewer_meta").fetchone()[0]
        # Finish before serving so reads never see partial projections and ingest never replays a backfilled span.
        while not self._stopping.is_set() and not self._backfill_step(self._clock_ns()):
            self._capacity.sample("commit")
        sweep = content.Sweep(self._home, clock=self._sweep_clock)
        while not self._stopping.is_set() and not sweep.step(self._connection):
            self._capacity.sample("reclaim")
        self._next_sweep = self._sweep_clock() + content.SWEEP_INTERVAL_SECONDS
        deadline = time.monotonic() + STARTUP_SECONDS
        while not self._stopping.is_set() and time.monotonic() < deadline:
            result = self.maintenance_step(self._clock_ns())
            if result["caught_up"] or (result["stalled"] and not result["age_rows"] and self._swept == set(_SWEEP_KEY)):
                break

    def _run(self) -> None:
        try:
            pre_layout = _probe_layout(self._path)
            if pre_layout is not None:
                self._capacity.observe_db_layout(
                    user_version=pre_layout[0],
                    schema_version=pre_layout[1],
                    page_size=pre_layout[2],
                )
                self._capacity.sample("startup")
            open_database(self._path)
            self._connection = _connect(self._path)
            try:
                self._capacity.set_require_db(True)
                self._incremental = self._connection.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
                self._observe_layout()
                self._update_sql_meta(self._clock_ns())
                self._capacity.sample("startup")
                self._catch_up()
            except BaseException: self._connection.close(); raise
        except BaseException as exc:  # noqa: BLE001 - start() re-raises it to the lifespan
            self._startup_error = exc; return
        finally: self._ready.set()
        try:
            while True:
                reclaim_active = self._reclaim_should_continue()
                try:
                    timeout = (
                        0 if (self._content_sweep is not None or reclaim_active or self._owner_sweep_requested)
                        else max(0, self._next_sweep - self._sweep_clock())
                    )
                    item = self._queue.get(timeout=timeout)
                except queue.Empty:
                    item = ()
                if item is None:
                    break
                if item and item is not _WAKE:
                    rows, reply, _ = item
                    self._dispatch(rows, reply)
                if not self._stopping.is_set():
                    self._maintain_content()
                if not self._stopping.is_set():
                    self._maintain_capacity()
        finally:
            self._connection.close()

    def _reclaim_should_continue(self) -> bool:
        state = self._capacity.snapshot().capacity_state
        if state in (CapacityState.REFUSING, CapacityState.RECLAIMING):
            return True
        return state == CapacityState.RECLAIM_STALLED and self._reclaim_wake.is_set()

    def _dispatch(self, rows: _Payload,
                  reply: Callable[[object], None]) -> None:
        if isinstance(rows, tuple) and len(rows) == 4 and isinstance(rows[0], content.FinalizedObservation):
            self._dispatch_finalized(rows, reply)
            return
        with self._step_lock:
            try:
                if isinstance(rows, _LookupAttempt):
                    outcome: object = content.lookup_committed_attempt(
                        self._connection, self._home, rows.owner, rows.attempt_id, rows.facts_json,
                    )
                elif isinstance(rows, control.Request):
                    outcome = self._control(rows)
                elif isinstance(rows, (content.OutputBatch, content.OutputLink)):
                    if not self._capacity.admits_raw():
                        raise content.ContentRefused("capacity_refused")
                    if isinstance(rows, content.OutputLink):
                        outcome = content.insert_output_link(self._connection, self._home, rows)
                    else:
                        outcome = content.insert_output(self._connection, self._home, rows, self._clock_ns())
                    self._observe_layout()
                    self._update_sql_meta(self._clock_ns())
                    self._capacity.sample("commit")
                elif isinstance(rows, content.Observation):
                    if not self._capacity.admits_raw():
                        raise content.ContentRefused("capacity_refused")
                    outcome = content.insert(self._connection, self._home, rows, self._clock_ns())
                    self._observe_layout()
                    self._update_sql_meta(self._clock_ns())
                    self._capacity.sample("commit")
                else:
                    if not self._capacity.admits_raw():
                        self._counts.add(Kind.SPAN, Outcome.DROPPED, Reason.CAPACITY_REFUSED, len(rows))
                        raise CapacityRefused("capacity_refused")
                    outcome = self._commit(rows)
            except Exception as exc:  # noqa: BLE001 - send failures to the ingest caller
                outcome = exc
        reply(outcome)

    def _dispatch_finalized(self, task: _FinalizedTask, reply: Callable[[object], None]) -> None:
        finalized, spool, fault_hook, check_active = task
        ledger = self._capture_ledger
        owner_tag = owner_storage_key(finalized.owner)
        if fault_hook is not None:
            try:
                fault_hook("before_writer_admission_cut", {"attempt_id": finalized.attempt_id})
            except Exception as exc:  # noqa: BLE001
                reply(exc)
                return
        if ledger is None:
            reply(content.ContentRefused("stopping"))
            return
        if not self._capacity.try_admit_finalized(
            spool, finalized.compressed_fd, ledger, owner_tag, finalized.attempt_id,
        ):
            reply(TransformIntegrityError("invalid finalized capture descriptor"))
            return
        outcome: object
        try:
            if fault_hook is not None:
                fault_hook("after_writer_admission_cut", {"attempt_id": finalized.attempt_id})
            with self._step_lock:
                outcome = content.insert_finalized(
                    self._connection, self._home, finalized, self._clock_ns(),
                    fault_hook=fault_hook, check_active=check_active,
                )
        except Exception as exc:  # noqa: BLE001 - preserve non-capacity r17 failure truth past the cut
            outcome = exc
        with self._step_lock:
            self._observe_layout()
            self._update_sql_meta(self._clock_ns())
        self._capacity.sample("commit")
        try:
            reply(outcome)
        finally:
            self._capacity.finish_admitted_finalized(spool.file_id)

    def _maintain_content(self) -> None:
        now = self._sweep_clock()
        if self._content_sweep is None:
            if not self._consume_owner_sweep_request() and now < self._next_sweep:
                return
            try:
                self._control(control.Request("sweep"))
            except control.ControlRefused:
                pass
            self._content_sweep = content.Sweep(self._home, clock=self._sweep_clock)
            self._next_sweep = now + content.SWEEP_INTERVAL_SECONDS
        deadline = now + content.WRITER_QUANTUM_SECONDS
        # Do not spend the 5s ingest busy timeout in a running maintenance turn.
        with self._step_lock:
            self._connection.execute("PRAGMA busy_timeout = 0")
            try:
                while not self._stopping.is_set() and self._sweep_clock() < deadline:
                    try:
                        done = self._content_sweep.step(self._connection)
                        self._observe_layout()
                        self._update_sql_meta(self._clock_ns())
                        self._capacity.sample("reclaim")
                        if done:
                            self._content_sweep = None
                            self._clear_owner_purge_if_idle()
                            return
                    except sqlite3.OperationalError:
                        # Busy disk or a concurrent read snapshot: try again on a later turn.
                        self._content_sweep = None
                        self._next_sweep = min(self._next_sweep, self._sweep_clock() + 1)
                        return
                    if not self._queue.empty():
                        return
            finally:
                self._connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")

    def _maintain_capacity(self) -> None:
        snap = self._capacity.snapshot()
        if snap.capacity_state == CapacityState.AVAILABLE:
            self._reclaim_wake.clear()
            self._reclaim_pending_blobs.clear()
            return
        if snap.capacity_state == CapacityState.RECLAIM_STALLED and not self._reclaim_wake.is_set():
            return
        self._reclaim_wake.clear()
        with self._step_lock:
            self._reclaim_step_locked(self._clock_ns())

    def _reclaim_step_locked(self, now_ns: int) -> None:
        self._observe_layout()
        snap = self._capacity.snapshot()
        if snap.used_bytes is None:
            snap = self._capacity.sample("reclaim")
            if snap.used_bytes is None:
                self._update_sql_meta(now_ns, stalled=True)
                return

        self._capacity.begin_reclaim()

        # 1. Exact-owner deletion has priority over size reclamation and must finish before resume.
        if self._content_sweep is None and self._consume_owner_sweep_request():
            self._content_sweep = content.Sweep(self._home, clock=self._sweep_clock)
        if self._content_sweep is not None:
            self._capacity.set_owner_purge_pending(True)
            done = self._content_sweep.step(self._connection)
            self._observe_layout()
            self._update_sql_meta(now_ns)
            self._capacity.sample("reclaim")
            if done:
                self._content_sweep = None
                if not self._clear_owner_purge_if_idle():
                    return
            else:
                return
        elif not self._clear_owner_purge_if_idle():
            return

        # Live capture spools are owned by reserved attempts through cleanup.
        # Startup handles crash leftovers; reclaim never unlinks a live attempt.

        # Checkpoint and vacuum any existing WAL/freelist before evicting live rows.
        freelist_before = int(self._connection.execute("PRAGMA freelist_count").fetchone()[0])
        before_bytes = self._capacity.sample("reclaim").used_bytes
        if before_bytes is None:
            self._update_sql_meta(now_ns, stalled=True)
            return
        checkpointed = self._reclaim_pages(before_bytes=before_bytes)
        if not checkpointed:
            self._update_sql_meta(now_ns, stalled=True)
            return
        after_cp = self._capacity.sample("checkpoint")
        if after_cp.capacity_state == CapacityState.AVAILABLE:
            self._stalled_bytes = None
            self._reclaim_pending_blobs.clear()
            self._update_sql_meta(now_ns, stalled=False)
            return
        if after_cp.used_bytes is None:
            self._update_sql_meta(now_ns, stalled=True)
            return
        freelist_after = int(self._connection.execute("PRAGMA freelist_count").fetchone()[0])
        if self._incremental and (freelist_after < freelist_before or (after_cp.used_bytes < before_bytes and freelist_after > 0)):
            self._update_sql_meta(now_ns, stalled=False)
            return

        # Bounded age expiry and orphan projection cleanup.
        _, age_rows = self._age_step(now_ns)
        _, orphans = self._sweep_orphans()
        if age_rows or orphans:
            self._forget_sweeps()
            self._last_prune_ns = self._clock_ns()
            cp_ok = self._reclaim_pages(before_bytes=after_cp.used_bytes)
            self._update_sql_meta(now_ns, stalled=not cp_ok)
            self._capacity.sample("checkpoint" if cp_ok else "reclaim")
            return

        # 5. Bounded orphan blob cleanup (from previous content deletions or interrupted sweeps).
        removed_blobs, self._reclaim_pending_blobs = content.purge_orphan_blobs(
            self._connection, self._reclaim_pending_blobs,
        )
        if removed_blobs:
            self._last_prune_ns = self._clock_ns()
            cp_ok = self._reclaim_pages(before_bytes=after_cp.used_bytes)
            self._update_sql_meta(now_ns, stalled=not cp_ok)
            self._capacity.sample("checkpoint" if cp_ok else "reclaim")
            return

        if not self._incremental:
            self._capacity.mark_reclaim_stalled()
            self._update_sql_meta(now_ns, stalled=True)
            return

        # 6. Delete oldest retained content observations in bounded chunks.
        deleted_content, freed_blobs = content.delete_oldest_chunk(self._connection)
        if deleted_content:
            self._last_prune_ns = self._clock_ns()
            self._reclaim_pending_blobs.extend(freed_blobs)
            if self._reclaim_pending_blobs:
                _, self._reclaim_pending_blobs = content.purge_orphan_blobs(
                    self._connection, self._reclaim_pending_blobs,
                )
            cp_ok = self._reclaim_pages(before_bytes=after_cp.used_bytes)
            self._update_sql_meta(now_ns, stalled=not cp_ok)
            self._capacity.sample("checkpoint" if cp_ok else "reclaim")
            return

        # 7. Delete oldest retained raw spans in bounded chunks (preserve 90-day scalar rollups).
        freelist_pre_span = int(self._connection.execute("PRAGMA freelist_count").fetchone()[0])
        deleted_spans = self._delete_chunk("spans", "1", (), "start_ns,trace_id,span_id")
        if deleted_spans:
            self._forget_sweeps()
            self._last_prune_ns = self._clock_ns()
            cp_ok = self._reclaim_pages(before_bytes=after_cp.used_bytes)
            final_snap = self._capacity.sample("checkpoint" if cp_ok else "reclaim")
            freelist_post_span = int(self._connection.execute("PRAGMA freelist_count").fetchone()[0])
            if not cp_ok or final_snap.used_bytes is None:
                self._update_sql_meta(now_ns, stalled=True)
                return
            if final_snap.capacity_state == CapacityState.AVAILABLE or final_snap.used_bytes < after_cp.used_bytes or freelist_post_span > freelist_pre_span:
                self._update_sql_meta(now_ns, stalled=False)
                return

        # 8. No further reclaimable victim (or deletion freed no pages).
        self._capacity.mark_reclaim_stalled()
        self._update_sql_meta(now_ns, stalled=True)

    def _commit(self, rows: list[dict[str, Any]]) -> int:
        c = self._connection
        try:
            c.execute("BEGIN IMMEDIATE")
            inserted = expired = 0
            # a span older than the fingerprint window may be a duplicate whose fingerprint already expired
            fingerprint_cutoff = self._clock_ns() - RAW_DAYS * DAY_NS
            for row in rows:
                if row["start_ns"] < fingerprint_cutoff:
                    expired += 1
                    continue
                c.execute(_FINGERPRINT_INSERT, (row["trace_id"],row["span_id"],row["start_ns"]))
                if c.execute("SELECT changes()").fetchone()[0] != 1: continue
                c.execute(_SPAN_INSERT, row)
                if c.execute("SELECT changes()").fetchone()[0] != 1: continue
                inserted += 1; c.executemany(_EVENT_INSERT, row["events"])
                trace, session = project_span(row); c.execute(_TRACE_UPSERT, trace)
                if session is not None: c.execute(_SESSION_UPSERT, session)
                _project_rollup(c, row)
                _project_v5(c, row)
            if inserted: c.execute("UPDATE viewer_meta SET committed_sequence=committed_sequence+1 WHERE singleton=1")
            sequence = c.execute("SELECT committed_sequence FROM viewer_meta").fetchone()[0]; c.commit()
        except Exception:
            self._counts.add(Kind.SPAN, Outcome.FAILED, Reason.STORE_FAILED, len(rows))
            c.rollback()
            raise
        except BaseException:
            c.rollback()
            raise
        self._last_commit_ns = self._clock_ns()
        self._counts.add(Kind.SPAN, Outcome.DROPPED, Reason.EXPIRED, expired)
        self._counts.add(Kind.SPAN, Outcome.ACCEPTED, Reason.OK, len(rows) - expired)
        self.committed_sequence = sequence
        self._observe_layout()
        self._update_sql_meta(self._last_commit_ns)
        self._capacity.sample("commit")
        self._maintenance_step_locked(self._last_commit_ns)
        if self._content_sweep is None:
            self._next_sweep = self._sweep_clock()
        return sequence

    def _backfill_step(self, now_ns: int) -> bool:
        """Maintenance at startup: project at most one chunk and commit its resume key with it."""
        c = self._connection
        key = c.execute("SELECT v5_backfill_key FROM viewer_meta").fetchone()[0]
        if key is None:
            return True
        c.execute("BEGIN IMMEDIATE")
        try:
            c.row_factory = sqlite3.Row
            rows = c.execute(
                """SELECT trace_id,span_id,start_ns,operation,status,error_type,provider,response_model,request_model,
                    ttft_ns,cache_read_tokens,cache_write_tokens FROM spans
                    WHERE (trace_id,span_id) > (?,?) ORDER BY trace_id,span_id LIMIT ?""",
                (key[:16], key[16:], PRUNE_CHUNK),
            ).fetchall()
            c.row_factory = None
            for row in rows:
                if row["start_ns"] >= now_ns - RAW_DAYS * DAY_NS:
                    _project_v5(c, dict(row))
            if len(rows) == PRUNE_CHUNK:
                c.execute("UPDATE viewer_meta SET v5_backfill_key=?", (rows[-1]["trace_id"] + rows[-1]["span_id"],))
            else:
                c.execute("UPDATE viewer_meta SET v5_backfill_key=NULL, schema_version=5")
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.row_factory = None
        return len(rows) < PRUNE_CHUNK

    def _reclaim_pages(self, *, before_bytes: int | None = None) -> bool:
        if before_bytes is None:
            before_bytes = self._capacity.snapshot().used_bytes
        checkpointed, busy = self._checkpoint_and_vacuum()
        after_bytes = self._capacity.sample("reclaim").used_bytes
        reduced = (
            before_bytes is not None
            and after_bytes is not None
            and after_bytes < before_bytes
        )
        if reduced:
            self._last_reclaim_ns = self._clock_ns()
        self._capacity.record_checkpoint(succeeded=checkpointed, busy=busy, bytes_reduced=reduced)
        return checkpointed

    def _checkpoint_and_vacuum(self) -> tuple[bool, bool]:
        """Bounded non-blocking incremental reclaim; return ``(succeeded, busy)`` immediately if a reader pins WAL."""
        c = self._connection
        c.execute("PRAGMA busy_timeout = 0")
        try:
            if c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                return False, True
            if self._incremental:
                c.execute(f"PRAGMA incremental_vacuum({VACUUM_PAGES})")
                if c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    return False, True
            return True, False
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", 0) & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                return False, True
            raise
        finally:
            c.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")

    def _delete_chunk(self, table: str, where: str, args: tuple[Any, ...], order: str) -> int:
        """Delete up to ``PRUNE_CHUNK`` oldest rows in one transaction, with the traces and sessions they orphan."""
        c = self._connection; c.execute("BEGIN IMMEDIATE")
        try:
            columns = "rowid,trace_id,session_id" if table == "spans" else "rowid"
            victims = c.execute(f"SELECT {columns} FROM {table} WHERE {where} ORDER BY {order} LIMIT ?", (*args, PRUNE_CHUNK)).fetchall()
            c.executemany(f"DELETE FROM {table} WHERE rowid=?", [victim[:1] for victim in victims])
            if table == "spans":
                c.executemany(_ORPHAN_DELETE["traces"], {(victim[1],) for victim in victims})
                c.executemany(_ORPHAN_DELETE["sessions"], {(root,) for victim in victims if (root := root_session_id(victim[2]))})
            c.commit()
        except BaseException: c.rollback(); raise
        return len(victims)

    def _sweep_orphans(self) -> tuple[int, int]:
        """Delete leftover orphans, examining at most ``PRUNE_CHUNK`` keys of each projection from a cursor.

        Returns the keys examined and the orphans deleted, and records each projection whose cursor ended a clean pass.
        """
        c = self._connection; changes = c.total_changes; examined = 0; wrapped = []; c.execute("BEGIN IMMEDIATE")
        try:
            for table, key in _SWEEP_KEY.items():
                keys = c.execute(f"SELECT {key} FROM {table} WHERE {key} > ? ORDER BY {key} LIMIT ?", (self._sweep[table], PRUNE_CHUNK)).fetchall()
                c.executemany(_ORPHAN_DELETE[table], keys); examined += len(keys)
                if len(keys) == PRUNE_CHUNK: self._sweep[table] = keys[-1][0]
                else: self._sweep[table] = _SWEEP_START[table]; wrapped.append(table)
            c.commit()
        except BaseException: c.rollback(); raise
        deleted = c.total_changes - changes
        if not deleted: self._swept.update(table for table in wrapped if self._clean_pass[table])
        self._clean_pass.update(dict.fromkeys(wrapped, True))
        return examined, deleted

    def _forget_sweeps(self) -> None:
        """After any deletion, only a pass that starts after it can prove there are no orphans."""
        self._swept.clear()
        self._clean_pass = {table: self._sweep[table] == _SWEEP_START[table] for table in _SWEEP_KEY}

    def _age_step(self, now_ns: int) -> tuple[str | None, int]:
        """Delete one chunk from the oldest family with rows past its age."""
        # fingerprints dedup ingest; they live as long as raw spans, and ingest refuses spans older than that
        raw_cutoff = now_ns - RAW_DAYS * DAY_NS
        expired_content = 0
        if not self._reclaim_pending_blobs:
            expired_content, self._reclaim_pending_blobs = content.delete_expired_non_session_chunk(
                self._connection, raw_cutoff,
            )
        if self._reclaim_pending_blobs:
            _, self._reclaim_pending_blobs = content.purge_orphan_blobs(
                self._connection, self._reclaim_pending_blobs,
            )
        if expired_content:
            return "raw", expired_content
        cutoffs = {"raw": raw_cutoff, "fingerprints": raw_cutoff, "rollups": (now_ns - ROLLUP_DAYS * DAY_NS) // HOUR_NS * HOUR_NS}
        for family, table, column, order in _RETENTION_ORDER:
            if rows := self._delete_chunk(table, f"{column} < ?", (cutoffs[family],), order):
                return family, rows
        return None, 0

    def _size_step(self, measured: int, max_bytes: int) -> tuple[int, bool]:
        """Try one oldest raw chunk when physical reclaim is possible. Keep rollups and dedup history."""
        if measured <= max_bytes:
            self._stalled_bytes = None
            return 0, False
        if not self._incremental or (self._stalled_bytes is not None and measured <= self._stalled_bytes):
            return 0, True
        rows = self._delete_chunk("spans", "1", (), "start_ns,trace_id,span_id")
        checkpointed = not rows or self._reclaim_pages(before_bytes=measured)
        after_snap = self._capacity.sample("checkpoint" if checkpointed else "reclaim")
        after = after_snap.used_bytes
        if after is None:
            return rows, True
        stalled = checkpointed and (not rows or after >= measured)
        self._stalled_bytes = after if stalled else None
        return rows, stalled

    def maintenance_step(self, now_ns: int) -> dict[str, Any]:
        """One bounded age, orphan, and cap pass. Cap pressure never overrides age on rollups or fingerprints."""
        with self._step_lock:
            return self._maintenance_step_locked(now_ns)

    def _maintenance_step_locked(self, now_ns: int) -> dict[str, Any]:
        self._observe_layout()
        before_snap = self._capacity.sample("reclaim")
        before = before_snap.used_bytes or 0
        age_family, age_rows = self._age_step(now_ns)
        swept_keys, orphans = self._sweep_orphans()
        size_rows, stalled = 0, False
        checkpointed = self._reclaim_pages(before_bytes=before_snap.used_bytes)
        if checkpointed:
            mid_snap = self._capacity.sample("checkpoint")
            if mid_snap.used_bytes is not None:
                size_rows, stalled = self._size_step(mid_snap.used_bytes, mid_snap.max_bytes)
            else:
                stalled = True
        if age_rows or orphans or size_rows:
            self._forget_sweeps()
            self._last_prune_ns = self._clock_ns()
        if stalled or not checkpointed:
            self._capacity.mark_reclaim_stalled()
        after_snap = self._capacity.sample("checkpoint" if checkpointed else "reclaim")
        after = after_snap.used_bytes
        over = after is None or after > after_snap.max_bytes or after_snap.capacity_state != CapacityState.AVAILABLE
        is_stalled = over and (stalled or not checkpointed or after is None)
        self._update_sql_meta(now_ns, stalled=is_stalled)
        status = self.storage_status
        assert status is not None
        return {
            "age_family": age_family,
            "age_rows": age_rows,
            "size_family": "raw" if size_rows else None,
            "size_rows": size_rows,
            "swept_keys": swept_keys,
            "bytes_before": before,
            "bytes_after": after,
            "cap_state": status["cap_state"],
            "capacity_state": status["capacity_state"],
            "caught_up": age_family is None and self._swept == set(_SWEEP_KEY) and not over,
            "over_cap": over,
            "stalled": is_stalled,
        }
