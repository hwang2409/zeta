from __future__ import annotations

import queue
import warnings

import pytest

pytest.importorskip("opentelemetry.proto")
pytest.importorskip("starlette")

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceResponse,
)

with warnings.catch_warnings():  # starlette warns that its test client prefers httpx2
    warnings.simplefilter("ignore")
    from starlette.testclient import TestClient

from tests.telemetry.test_receiver import HOME_ID, PROTOBUF, _body, _rows, _span
from zeta.telemetry import runtime
from zeta.telemetry.receiver import app as app_module
from zeta.telemetry.receiver.app import create_app

BURST, RATE = app_module._SESSION_BUCKET
RUNAWAY = "a" * 32
OTHER = "b" * 32


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def limited(tmp_path):
    directory = tmp_path / "telemetry"
    directory.mkdir()
    clock = FakeClock()
    app = create_app(directory, HOME_ID, clock=clock)
    with TestClient(app, base_url="http://127.0.0.1:4323") as client:
        yield client, app, clock, directory / "telemetry.sqlite3"


def _post(client, session: str, first: int, count: int, trace: bytes | None = None):
    extra = {} if trace is None else {"trace": trace}
    spans = [_span(span_id, attributes={"gen_ai.conversation.id": session}, **extra) for span_id in range(first, first + count)]
    response = client.post("/v1/traces", content=_body(*spans), headers=PROTOBUF)
    assert response.status_code == 200, "a rate-limited batch must be accepted, not refused for retry"
    return ExportTraceServiceResponse.FromString(response.content).partial_success


def _rate_limited(client) -> int:
    rows = client.get("/health").json()["health"]["receiver"]["observations"]
    return sum(row["count"] for row in rows if (row["kind"], row["outcome"], row["reason"]) == ("span", "dropped", "rate_limited"))


def _stored(database, session: str) -> int:
    return sum(1 for row in _rows(database, "spans") if session in row)


def test_runaway_session_is_bounded_without_touching_others_and_refills(limited):
    client, _, clock, database = limited

    partial = _post(client, RUNAWAY, 1, BURST + 7)
    assert (partial.rejected_spans, partial.error_message) == (7, "rate_limited")
    assert _rate_limited(client) == 7
    assert _stored(database, RUNAWAY) == BURST

    other = _post(client, OTHER, 100_000, 10)
    assert other.rejected_spans == 0, "another session paid for the runaway"
    assert _stored(database, OTHER) == 10

    # a retry of already-stored spans plus new ones: still accepted, stored rows unchanged
    assert _post(client, RUNAWAY, 1, 3).rejected_spans == 3
    assert _stored(database, RUNAWAY) == BURST

    clock.now += 2.0  # refills 2 * RATE tokens
    partial = _post(client, RUNAWAY, 200_000, 20)
    assert partial.rejected_spans == 20 - int(2 * RATE)
    assert _stored(database, RUNAWAY) == BURST + int(2 * RATE)
    assert _rate_limited(client) == 7 + 3 + 20 - int(2 * RATE)


def test_spans_without_a_session_share_one_bound_across_traces(limited):
    client, app, _, database = limited
    burst = app_module._SESSIONLESS_BUCKET[0]
    spans = [_span(span_id, trace=span_id.to_bytes(16, "big")) for span_id in range(1, burst + 3)]
    for span in spans:
        del span.attributes[:]  # no session attribute, and each span in its own trace
    response = client.post("/v1/traces", content=_body(*spans), headers=PROTOBUF)
    assert ExportTraceServiceResponse.FromString(response.content).partial_success.rejected_spans == 2

    new_trace = [_span(burst + 10, trace=bytes([0xFF]) * 16)]
    del new_trace[0].attributes[:]
    response = client.post("/v1/traces", content=_body(*new_trace), headers=PROTOBUF)
    assert ExportTraceServiceResponse.FromString(response.content).partial_success.rejected_spans == 1, "a new trace escaped the sessionless bound"
    assert _post(client, OTHER, 100_000, 1).rejected_spans == 0, "a session paid for sessionless spans"
    assert len(_rows(database, "spans")) == burst + 1
    assert len(app.state.span_limit) == 1, "sessionless spans took session keys"


def test_a_refused_batch_does_not_count_its_drops_before_the_retry(limited, monkeypatch):
    client, app, _, _ = limited
    _post(client, RUNAWAY, 1, BURST)
    submit = app.state.writer.submit

    def full(*args, **kwargs):
        raise queue.Full

    monkeypatch.setattr(app.state.writer, "submit", full)
    spans = [_span(span_id, attributes={"gen_ai.conversation.id": RUNAWAY}) for span_id in range(10_000, 10_004)]
    assert client.post("/v1/traces", content=_body(*spans), headers=PROTOBUF).status_code == 503
    assert _rate_limited(client) == 0, "drops of a refused batch were counted before its retry"

    monkeypatch.setattr(app.state.writer, "submit", submit)
    assert _post(client, RUNAWAY, 10_000, 4).rejected_spans == 4
    assert _rate_limited(client) == 4


def test_session_key_map_stays_bounded(limited, monkeypatch):
    client, app, _, _ = limited
    # test-contract: seam the key cap is shrunk so a fast test reaches the LRU bound (4,096 in production)
    monkeypatch.setattr(runtime, "_RATE_KEYS_MAX", 8)
    first = f"{0:032x}"
    _post(client, first, 1, BURST)
    assert _post(client, first, 10_000, 1).rejected_spans == 1

    for index in range(1, 9):  # eight newer sessions push the exhausted one out
        _post(client, f"{index:032x}", 20_000 + index, 1)
    assert len(app.state.span_limit) == 8

    assert _post(client, first, 30_000, 1).rejected_spans == 0, "an evicted session starts with a full bucket"
    assert len(app.state.span_limit) == 8
