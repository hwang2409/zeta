"""Check the gate's fixture and report math without running the benchmark."""

import json

import pytest

from scripts.bench.telemetry_capture_gate import (
    CANARY,
    SIZES,
    distribution,
    fixture,
    paired_stats,
    record,
)


@pytest.mark.platform
def test_capture_gate_report_and_fixture_contract():
    assert SIZES == {"raw_proxy": 8_388_608, "anthropic": 10_000_000, "codex": 21_037_056,
                     "streaming": 16_777_216, "unbounded": 33_554_432}
    for name in SIZES:
        body = fixture(name, smoke=True)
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
