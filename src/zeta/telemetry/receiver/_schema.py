"""Historical telemetry schema and scalar projection migrations."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from .content import _KINDS_SQL
from .projector import root_session_id

HOUR_NS = 3_600 * 10**9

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

_V11_RETAINED_COLUMNS = ",\n    ".join(
    f"{comp}_{stat} INTEGER CHECK ({comp}_{stat} IS NULL OR {comp}_{stat} >= 0)"
    for comp in ("db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes", "used_bytes")
    for stat in ("start", "end", "peak")
)

V11_SCHEMA = (
    """CREATE TABLE volume_coverage (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    segment_started_ns INTEGER NOT NULL CHECK (segment_started_ns >= 0),
    last_sample_ns INTEGER NOT NULL CHECK (last_sample_ns >= segment_started_ns),
    first_fully_covered_hour_ns INTEGER CHECK (
        first_fully_covered_hour_ns IS NULL
        OR (first_fully_covered_hour_ns >= 0 AND first_fully_covered_hour_ns % 3600000000000 = 0)
    )
) STRICT""",
    f"""CREATE TABLE hourly_content_volume (
    hour_ns INTEGER NOT NULL CHECK (hour_ns >= 0 AND hour_ns % 3600000000000 = 0),
    kind TEXT NOT NULL CHECK (kind IN ({_KINDS_SQL})),
    latest_ns INTEGER NOT NULL CHECK (latest_ns >= hour_ns AND latest_ns < hour_ns + 3600000000000),
    accepted_observations INTEGER NOT NULL DEFAULT 0 CHECK (accepted_observations >= 0),
    canonical_bytes_known INTEGER NOT NULL DEFAULT 0 CHECK (canonical_bytes_known >= 0),
    canonical_observations_known INTEGER NOT NULL DEFAULT 0 CHECK (canonical_observations_known >= 0),
    canonical_observations_unknown INTEGER NOT NULL DEFAULT 0 CHECK (canonical_observations_unknown >= 0),
    logical_compressed_bytes_known INTEGER NOT NULL DEFAULT 0 CHECK (logical_compressed_bytes_known >= 0),
    compressed_observations_known INTEGER NOT NULL DEFAULT 0 CHECK (compressed_observations_known >= 0),
    compressed_observations_unknown INTEGER NOT NULL DEFAULT 0 CHECK (compressed_observations_unknown >= 0),
    new_unique_blob_bytes INTEGER NOT NULL DEFAULT 0 CHECK (new_unique_blob_bytes >= 0),
    known_wire_bytes INTEGER NOT NULL DEFAULT 0 CHECK (known_wire_bytes >= 0),
    wire_observations_known INTEGER NOT NULL DEFAULT 0 CHECK (wire_observations_known >= 0),
    wire_observations_unknown INTEGER NOT NULL DEFAULT 0 CHECK (wire_observations_unknown >= 0),
    PRIMARY KEY (hour_ns, kind)
) STRICT""",
    f"""CREATE TABLE hourly_retained_size (
    hour_ns INTEGER PRIMARY KEY CHECK (hour_ns >= 0 AND hour_ns % 3600000000000 = 0),
    latest_sample_ns INTEGER CHECK (latest_sample_ns >= hour_ns AND latest_sample_ns < hour_ns + 3600000000000),
    covered_ns INTEGER NOT NULL DEFAULT 0 CHECK (covered_ns BETWEEN 0 AND 3600000000000),
    covered_end_ns INTEGER CHECK (
        covered_end_ns IS NULL
        OR (covered_end_ns >= hour_ns AND covered_end_ns <= hour_ns + 3600000000000)
    ),
    {_V11_RETAINED_COLUMNS}
) STRICT""",
)

_SERIES_KINDS_SQL = "'provider_attempt','native_tool','effect','acp_process','acp_prompt'"

# Join projection of each output series (written only from the producer-validated
# series header) and the viewer's coverage and reclaim floors.
V12_SCHEMA = (
    f"""ALTER TABLE output_attempts ADD COLUMN series_kind TEXT
  CHECK (series_kind IS NULL OR series_kind IN ({_SERIES_KINDS_SQL}))""",
    "ALTER TABLE output_attempts ADD COLUMN child_run_id TEXT",
    """ALTER TABLE output_attempts ADD COLUMN tool_activity_id TEXT
  CHECK ((series_kind IS NULL AND child_run_id IS NULL AND tool_activity_id IS NULL)
      OR (series_kind IS NOT NULL
          AND (series_kind IN ('acp_process','acp_prompt')) = (child_run_id IS NOT NULL)
          AND (series_kind = 'effect') = (tool_activity_id IS NOT NULL)))""",
    """CREATE INDEX output_child_run ON output_attempts
  (source_session_id, source_incarnation_id, child_run_id) WHERE child_run_id IS NOT NULL""",
    """CREATE INDEX output_tool_activity ON output_attempts
  (source_session_id, source_incarnation_id, tool_activity_id) WHERE tool_activity_id IS NOT NULL""",
    """ALTER TABLE viewer_meta ADD COLUMN join_identity_since_sequence INTEGER NOT NULL DEFAULT 0
  CHECK (join_identity_since_sequence >= 0)""",
    "UPDATE viewer_meta SET join_identity_since_sequence = committed_sequence",
    """ALTER TABLE viewer_meta ADD COLUMN content_reclaimed_through_ns INTEGER NOT NULL DEFAULT 0
  CHECK (content_reclaimed_through_ns >= 0)""",
)


def _set_v3_tables(connection: sqlite3.Connection) -> None:
    for statement in V3_SCHEMA:
        if statement.strip():
            connection.execute(statement)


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


def _histogram_bucket(duration_ns: int) -> int:
    return 0 if duration_ns == 0 else min(63, duration_ns.bit_length())


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result.setdefault("events", [])
    return result


def _migrate_v3(connection: sqlite3.Connection) -> None:
    """Create the v3 tables and backfill fingerprints and rollups from every raw span."""
    _set_v3_tables(connection)
    connection.row_factory = sqlite3.Row
    for raw in connection.execute("SELECT * FROM spans"):
        row = _row_dict(raw)
        connection.execute("INSERT OR IGNORE INTO span_fingerprints VALUES(?,?,?)", (row["trace_id"],row["span_id"],row["start_ns"]))
        _project_rollup(connection, row)
