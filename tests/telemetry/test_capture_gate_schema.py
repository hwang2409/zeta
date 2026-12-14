"""Check the gate's fixture and report math without running the benchmark."""

import json

import pytest

from scripts.bench.telemetry_capture_gate import (
    CANARY,
    SIZES,
    STAGES,
    distribution,
    fixture,
    loop_samples,
    memory_receipt,
    paired_stats,
    record,
    score_pairs,
)


@pytest.mark.platform
def test_capture_gate_report_and_fixture_contract():
    assert SIZES == {"raw_proxy": 8_388_608, "anthropic": 10_000_000, "codex": 21_037_056,
                     "streaming": 16_777_216, "unbounded": 33_554_432}
    for name in SIZES:
        body = fixture(name, smoke=True)
        assert len(body) == 4096
        assert body == fixture(name, smoke=True)
        assert body.count(CANARY) == 1
        parsed = json.loads(body)
        assert parsed["safe"] == "gate-readable" and parsed["tail"].encode() == CANARY
        assert parsed["tools"] == ["\\\"é\n" * 8]
    metric = paired_stats([10, 20], [11, 24])
    assert metric == {"count": 2, "regression_percent": 15.0, "ci95_percent": [10.0, 20.0],
                      "seed": 50102, "resamples": 10_000}
    report = record("block", latency_ns=distribution([3, 1, 2]))
    assert json.loads(json.dumps(report)) == {
        "schema": "zeta501-2d-r1", "kind": "block",
        "latency_ns": {"p50": 2, "p95": 3, "p99": 3, "count": 3, "max": 3},
    }

    assert json.loads(fixture("anthropic", smoke=True))["image"] == {
        "type": "base64", "media_type": "image/png", "data": "A" * 128,
    }
    image = json.loads(fixture("codex", smoke=True))["image"]
    assert len(image) == 128 and image.startswith("data:image/png;base64,")

    def pair(on):
        return {mode: {"latency_ns": {kind: {"p50": value, "p95": value}
                                        for kind in ("otlp", "health", "send_start")}}
                for mode, value in (("off", 100), ("on", on))}

    assert score_pairs([pair(101), pair(101)])["outcome"] == "pass"
    inconclusive = score_pairs([pair(100), pair(102)])
    assert inconclusive["outcome"] == "inconclusive"
    assert inconclusive["metrics"]["otlp.p50"]["ci95_percent"] == [0.0, 2.0]
    assert inconclusive["metrics"]["otlp.p95"]["outcome"] == "pass"
    assert score_pairs([pair(106), pair(107)])["outcome"] == "fail"

    memory = memory_receipt([(1, [10, 20, 30]), (2, [30, 20, 30]), (3, [10, 20, 60])], 2, 3)
    assert memory["increment"] == [20, 0, 30]
    assert memory["aggregate_peak"] == 90
    assert memory["aggregate_increment"] == 30

    assert STAGES == (10, 20, 30)
    staged = score_pairs([pair(99)] * 5 + [pair(103)] * 5)
    assert staged["pairs"] == STAGES[0]
    assert staged["metrics"]["otlp.p50"]["regression_percent"] == 1.0
    assert staged["metrics"]["otlp.p50"]["outcome"] == "inconclusive"
    assert score_pairs([pair(99)] * 15 + [pair(103)] * 5)["outcome"] == "pass"

    # Include gaps that straddle either edge of the capture window.
    assert loop_samples([2, 2, 11, 9, 13, 2, 20, 7], [5, 12]) == [(11, 9), (13, 2)]


def test_integrated_gate_does_not_hide_one_route_or_memory_budget():
    from scripts.bench.telemetry_capture_gate import (
        LATENCY_BUDGET,
        PROVIDER_ROUTES,
        provider_rss,
        resources_ok,
    )

    latency = {kind: {'p50': 100, 'p95': 100} for kind in
               (*LATENCY_BUDGET, *(f'send_start.{route}' for route in PROVIDER_ROUTES))}
    on = latency | {'send_start.codex': {'p50': 101, 'p95': 102}}
    result = score_pairs([{'off': {'latency_ns': latency}, 'on': {'latency_ns': on}}] * 10)
    assert result['outcome'] == 'fail'
    assert result['metrics']['send_start.codex.p50']['outcome'] == 'pass'
    assert result['metrics']['send_start.codex.p95']['outcome'] == 'fail'

    mib = 1 << 20
    off = {'peak': [100 * mib, 40 * mib, 20 * mib], 'aggregate_peak': 160 * mib}
    on = {'peak': [108 * mib, 40 * mib, 36 * mib], 'aggregate_peak': 184 * mib}
    assert resources_ok(provider_rss(off, on), 1)
    assert not resources_ok(provider_rss(off, on | {'aggregate_peak': 184 * mib + 1}), 1)
