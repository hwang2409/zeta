from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from tests.support.owned import hang_guard
from zeta import telemetry
from zeta.telemetry import runtime
from zeta.telemetry.health import Kind, Outcome, ProcessHealth, Reason

RUN = "0123456789abcdef0123456789abcdef:1"
CONVERSATION = "0123456789abcdef0123456789abcdef"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _rate_limited(health: ProcessHealth) -> int:
    return sum(row["count"] for row in health.counts.view() if (row["kind"], row["outcome"], row["reason"]) == (Kind.SPAN, Outcome.DROPPED, Reason.RATE_LIMITED))


@pytest.fixture
def limited() -> Iterator[tuple[object, object, ProcessHealth, FakeClock, runtime._SpanRateLimit]]:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    memory = InMemorySpanExporter()
    health = ProcessHealth()
    clock = FakeClock()
    limiter = runtime._SpanRateLimit(SimpleSpanProcessor(memory), health, clock=clock)
    provider = TracerProvider()
    provider.add_span_processor(limiter)
    try:
        yield provider.get_tracer("test"), memory, health, clock, limiter
    finally:
        provider.shutdown()


def _agent(tracer: object, run: str | None = RUN) -> None:
    attributes = {"gen_ai.operation.name": "invoke_agent", "gen_ai.conversation.id": CONVERSATION}
    if run is not None:
        attributes["zeta.agent.run_id"] = run
    with tracer.start_as_current_span("invoke_agent general", attributes=attributes):
        pass


def test_runaway_run_exports_its_burst_and_counts_every_drop(limited) -> None:
    tracer, memory, health, clock, _ = limited
    for _ in range(10_000):
        clock.now += 1 / 10_000
        _agent(tracer)
    exported = len(memory.get_finished_spans())
    assert exported <= 21, f"a run looping 10k invoke_agent spans in 1 s exported {exported}"
    assert _rate_limited(health) == 10_000 - exported


def test_top_level_run_is_keyed_by_conversation(limited) -> None:
    tracer, memory, health, _, _ = limited
    for _ in range(50):
        _agent(tracer, run=None)
    assert len(memory.get_finished_spans()) == 20
    assert _rate_limited(health) == 30


def test_normal_peak_rates_drop_nothing(limited) -> None:
    # one run at its sustained ceiling (1 invoke_agent per 10 s for an hour) plus the home-wide
    # all-operation peak of 16,550 spans/h from tool and model calls in a handful of traces
    tracer, memory, health, clock, _ = limited
    other_per_tick = 16_550 // 360 + 1
    for tick in range(360):
        clock.now += 10.0
        _agent(tracer)
        for index in range(other_per_tick):
            with tracer.start_as_current_span("execute_tool noop", attributes={"gen_ai.operation.name": "chat" if index % 2 else "execute_tool"}):
                pass
    assert _rate_limited(health) == 0
    assert len(memory.get_finished_spans()) == 360 * (1 + other_per_tick)


def test_concurrent_ends_keep_the_bound_and_the_count_exact(limited) -> None:
    tracer, memory, health, _, _ = limited
    start = threading.Barrier(8)

    def worker() -> None:
        start.wait(hang_guard())
        for _ in range(2_000):
            _agent(tracer)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(hang_guard(30))
    assert not any(thread.is_alive() for thread in threads)
    # the fake clock is frozen, so the run bucket holds exactly its burst
    assert len(memory.get_finished_spans()) == 20
    assert _rate_limited(health) == 16_000 - 20


def test_key_maps_stay_capped(limited) -> None:
    tracer, _, _, clock, limiter = limited
    for index in range(runtime._RATE_KEYS_MAX + 500):
        clock.now += 1.0
        # each top-level span is a new trace; each run id is a new run key
        _agent(tracer, run=f"{index + 1:032x}:1")
    assert len(limiter._traces) == runtime._RATE_KEYS_MAX
    assert len(limiter._runs) == runtime._RATE_KEYS_MAX


def test_configured_runtime_bounds_spans_before_export(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry.exporter.otlp.proto.http import trace_exporter
    from opentelemetry.sdk.trace.export import SpanExportResult

    exported: list = []

    class MemoryExporter:
        def __init__(self, **_kwargs):
            pass

        def export(self, spans):
            exported.extend(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self):
            pass

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", MemoryExporter)
    instance = telemetry.Telemetry.configure("http://127.0.0.1:4318/v1/traces")
    try:
        for _ in range(100):
            with instance.agent_span("general", agent_name="general", conversation_id=CONVERSATION, model="claude-opus-5-5", depth=1, background=True, run_id=RUN):
                pass
        health = instance.exporter_health()
    finally:
        instance.shutdown()
    assert 20 <= len(exported) <= 21, f"exported {len(exported)} of 100 invoke_agent spans on one run"
    dropped = [row["count"] for row in health["observations"] if row["reason"] == "rate_limited"]
    assert dropped == [100 - len(exported)]
