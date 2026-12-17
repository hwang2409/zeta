"""Check the gate's fixture and report math without running the benchmark."""

import json
import subprocess
import sys

import pytest

from scripts.bench import telemetry_capture_gate as gate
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
from tests.support.owned import hang_guard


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
        "schema": "zeta501-2d-r2", "kind": "block",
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


@pytest.mark.platform
@pytest.mark.parametrize(
    ("setting", "outage_reasons", "expected"),
    [
        pytest.param([], [], 2, id="missing-context"),
        pytest.param(["--ollama-num-ctx", "0"], [], 2, id="zero-context"),
        pytest.param(["--ollama-num-ctx", "4096"], [], 0, id="integrated-pass"),
        pytest.param(["--ollama-num-ctx", "4096"], ["host-invalid"], 1, id="outage-invalid"),
    ],
)
def test_capture_gate_qualification_cli(tmp_path, setting, outage_reasons, expected):
    output = tmp_path / "evidence" / "gate.jsonl"
    result = _run_cli_case("_run_qualification_case", output, json.dumps([setting, outage_reasons]))
    if expected == 2:
        assert not output.parent.exists(), "invalid Ollama context must be refused before workload"
    else:
        summary = json.loads(output.with_suffix(".summary.json").read_text())
        assert summary["test_context"] == "4096"
        assert "provider:outage" in summary["test_phases"]
        assert summary["qualification"] == ("integrated-platform-pass" if expected == 0 else "not-qualified")
    assert result.returncode == expected, result.stderr


def _run_qualification_case(setting_and_reasons):
    import os

    setting, outage_reasons = json.loads(setting_and_reasons)
    sys.argv[1:] = ["--output", sys.argv[1], *setting]
    phases = []

    def conduct(_args, summary, raw, log, run, deadline, stopped):
        summary.update(test_context=os.environ.get(gate.PROVIDER_CONTEXT_ENV), test_phases=phases)
        gate.qualification(summary, raw, log, run, deadline, stopped, None)

    def supervised(_argv, *_args, phase):
        phases.append(phase)
        return outage_reasons if phase == "provider:outage" else []

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(gate.PROVIDER_CONTEXT_ENV, "2048")  # Child-process setting is not CLI input.
        patch.setattr(gate, "conduct", conduct)
        patch.setattr(gate, "run_pair", lambda *_: ({}, []))
        patch.setattr(gate, "pair_failures", lambda *_: [])
        patch.setattr(gate, "score_pairs", lambda _: {"outcome": "pass"})
        patch.setattr(gate, "supervised", supervised)
        raise SystemExit(gate.main())


def _run_cli_case(helper, output, argument):
    invoke = "import runpy, sys; runpy.run_path(sys.argv.pop(1))[sys.argv.pop(1)](sys.argv.pop(2))"
    return subprocess.run(
        [sys.executable, "-c", invoke, __file__, helper, str(output), argument],
        capture_output=True, text=True, timeout=hang_guard(), check=False,
    )


def _run_finalization_case(fault):
    """Run the CLI with conduct stubbed and an actual process exit."""
    import os
    import signal
    from pathlib import Path

    output = Path(sys.argv[1])
    setting = ["--smoke"] if fault == "smoke" else ["--ollama-num-ctx", "4096"]
    sys.argv[1:] = ["--output", str(output), *setting]
    dump, chmod, sync, replace = json.dump, os.fchmod, os.fsync, os.replace
    candidate_fd = None

    def fail_at(operation):
        print(f"injected {operation}", file=sys.stderr)
        raise OSError(f"injected {operation}")

    def dump_summary(summary, file, **kwargs):
        nonlocal candidate_fd
        dump(summary, file, **kwargs)
        if summary.get("qualification") == "integrated-platform-pass":
            candidate_fd = file.fileno()
            if fault == "flush":
                flush = file.flush

                def fail_flush():
                    file.flush = flush
                    flush()
                    fail_at("flush")

                file.flush = fail_flush

    def chmod_file(fd, mode):
        if fd == candidate_fd and fault == "fchmod":
            fail_at("fchmod")
        chmod(fd, mode)

    def sync_file(fd):
        if fd == candidate_fd and fault == "fsync":
            fail_at("fsync")
        if fd == candidate_fd and fault == "stop":
            print("injected stop", file=sys.stderr)
            signal.raise_signal(signal.SIGTERM)
        sync(fd)

    def replace_file(src, dst):
        if fault == "replace" and Path(dst) == output.with_suffix(".summary.json"):
            fail_at("replace")
        replace(src, dst)
        if fault == "commit-stop":
            print("injected commit-stop", file=sys.stderr)
            signal.raise_signal(signal.SIGTERM)

    def conduct(_args, _summary, raw, *_rest):
        if fault == "canary":
            raw.write(CANARY.decode())

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gate, "conduct", conduct)
        patch.setattr(json, "dump", dump_summary)
        patch.setattr(os, "fchmod", chmod_file)
        patch.setattr(os, "fsync", sync_file)
        patch.setattr(os, "replace", replace_file)
        raise SystemExit(gate.main())


@pytest.mark.platform
@pytest.mark.parametrize("fault", ["stop", "flush", "fchmod", "fsync", "replace"])
def test_capture_gate_finalization_refuses_qualifying_evidence(tmp_path, fault):
    output = tmp_path / "gate.jsonl"
    result = _run_cli_case("_run_finalization_case", output, fault)
    summary_path = output.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    assert summary is None or summary["qualification"] == "not-qualified", result.stderr
    assert result.returncode > 0, result.stderr
    assert f"injected {fault}" in result.stderr
    assert not list(tmp_path.glob(".qualification-*"))


@pytest.mark.platform
@pytest.mark.parametrize(
    ("case", "status", "qualification", "passed_smoke"),
    [
        ("smoke", 0, "not-qualified", True),
        ("canary", 1, "not-qualified", False),
        ("commit-stop", 0, "integrated-platform-pass", False),
    ],
)
def test_capture_gate_terminal_result(tmp_path, case, status, qualification, passed_smoke):
    output = tmp_path / "gate.jsonl"
    result = _run_cli_case("_run_finalization_case", output, case)
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["qualification"] == qualification
    assert summary["passed_smoke"] is passed_smoke
    assert result.returncode == status, result.stderr
    if case == "commit-stop":
        assert "injected commit-stop" in result.stderr
