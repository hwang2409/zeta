"""Synthetic telemetry-v1 evidence: no retained home, live port, or wall-time gate."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.owned import await_or_fail, hang_guard

BENCH = Path(__file__).resolve().parents[1] / "scripts/bench"
HEAD = "a" * 40


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    import replay_primitives
    import replay_receipts
    import replay_receiver
    import replay_workload

    return SimpleNamespace(primitives=replay_primitives, receipts=replay_receipts,
                           receiver=replay_receiver, workload=replay_workload)


def collecting_volume():
    day_ns = 86_400 * 10**9
    content = dict.fromkeys((
        "accepted_observations", "new_unique_blob_bytes",
        "canonical_bytes_known", "canonical_observations_known", "canonical_observations_unknown",
        "logical_compressed_bytes_known", "compressed_observations_known", "compressed_observations_unknown",
        "known_wire_bytes", "wire_observations_known", "wire_observations_unknown",
    ), 0)
    retained = {component: dict.fromkeys(("start", "end", "peak", "net_change", "peak_excursion"))
                for component in ("db_bytes", "wal_bytes", "shm_bytes", "journal_bytes", "spool_bytes", "used_bytes")}
    end = 7 * day_ns
    segment = end + 10**9
    sample = segment + 2 * 10**9
    ranks = {"available": False, "low": None, "p50": None, "p95": None}
    return {
        "state": "collecting", "window_start_ns": 0, "window_end_ns": end,
        "segment_started_ns": segment, "last_sample_ns": sample, "first_fully_covered_hour_ns": None,
        "covered_days": 0, "uncovered_days": 7, "covered_hours": 0, "uncovered_hours": 168,
        "days": [{"day_start_ns": index * day_ns, "covered": False, "covered_hours": 0, "uncovered_hours": 24,
                  "content": None, "retained": None} for index in range(7)],
        "summary": {
            **{key: {**ranks, "total": 0} for key in ("accepted_observations", "new_unique_blob_bytes")},
            **{key: {**ranks, "known_bytes": 0, "known_observations": 0, "unknown_observations": 0}
               for key in ("canonical_bytes", "logical_compressed_bytes", "wire_bytes")},
        },
        "retained": retained,
        "current_partial": {
            "day_start_ns": end, "covered_through_ns": sample, "covered_ns": sample - segment, "covered_hours": 0,
            "content": content,
            "retained": {key: {"start": 2, "end": 1, "peak": 3, "net_change": -1, "peak_excursion": 1}
                         for key in retained},
        },
    }


@pytest.fixture
def evidence(modules, tmp_path):
    rows = []
    r = modules.receipts
    for sid_index in range(2):
        budget = 5000 + 1000 * sid_index
        for index in range(10):
            run = len(rows) + 1
            state = "off" if index % 4 in (0, 3) else "on"
            args = SimpleNamespace(
                run_id=f"{run:032x}", sample_id=f"{100 + run:032x}", pair_id=f"{sid_index * 5 + index // 2:032x}",
                session_id=f"{sid_index:032x}", order=index + 1, telemetry=state, head=HEAD,
                tree=tmp_path, output=tmp_path / "summary.json",
            )
            path = tmp_path / f"receipt-{run}.json"
            row = modules.workload._receipt(args, [], path, tmp_path / f".{path.name}.tmp")
            row["clock"].update(utc_start_ns=run * 2, mono_start_ns=run * 2,
                                utc_end_ns=run * 2 + 1, mono_end_ns=run * 2 + 1)
            row["head"].update(start=HEAD, end=HEAD, start_clean=True, end_clean=True,
                               imports=[str(tmp_path / "src/zeta/__init__.py")])
            values = {key: r.digest(key) for key in r.PARITY}
            start = dict.fromkeys(r.SCALE, sid_index + 1)
            health, retained = modules.receiver.empty_evidence()
            if state == "on":
                retained.update(schema_version=12, volume_7d=collecting_volume())
                retained["end"]["db_bytes"] = retained["peak"]["db_bytes"] = retained["net"]["db_bytes"] = 1
                health["peak"]["queue_depth"] = 1
            row.update(
                verdict="passed", fixture={
                    "pressure_pairs": 20, "pressure_messages": 40, "fixed_floor_tokens": budget - 500,
                    "pressured_context_tokens": budget + 500, "target_budget_tokens": budget,
                    "pinned_provider_budget": budget, "assembly_budget_tokens": budget,
                }, attestation={"version": 1, "run_id": f"{1000 + run:032x}",
                    "allowed_digest": r.digest([args.session_id]), "isolated": True},
                scale={"start": start, "end": {**start, "markers": start["markers"] + 1, "budget": budget}, "pinned_budget": budget},
                settings={key: r.endpoint(state) for key in ("home", "production")},
                transport={"requests": 12, "terminals": 12, "frames": r.FRAMES.copy(), "unexpected": 0},
                samples={key: [[100.0, 1.5] for _ in range(count)] for key, count in r.SAMPLE_COUNTS.items()},
                watchdog={"count": 0, "max_ms": 0}, parity={"inputs": values, "input_digest": r.digest(values), "digest": r.digest("fixture")},
                processes={"tui": 0, "receiver": 0 if state == "on" else None, "idle": True, "clean": True},
                health=health, retained=retained,
            )
            row["fixture_proof_digest"] = r.fixture_proof_digest(row["fixture"], args.session_id, HEAD)
            rows.append(row)
    return rows


@pytest.fixture
def preflights(evidence):
    return [{
        **{key: row[key] for key in ("version", "workload", "session_id", "verdict", "fixture_proof_digest",
                                     "failure_step", "failure_code")},
        "fixture": row["fixture"].copy(),
        "head": {key: value for key, value in row["head"].items() if key not in ("worktree", "imports")},
        "attestation": {**row["attestation"], "run_id": f"{2000 + index:032x}"},
    } for index, row in enumerate(evidence[::10])]


@pytest.fixture
def preflight_paths(preflights, tmp_path):
    paths = [tmp_path / f"preflight-{index}.json" for index in range(2)]
    for path, row in zip(paths, preflights, strict=True):
        path.write_text(json.dumps(row))
    return paths


def test_exact_alternation_and_raw_nearest_rank_threshold(modules, evidence, preflights):
    result = modules.receipts.evaluate(evidence, preflights, HEAD)
    assert result["verdict"] == "passed"
    assert [p["index"] for p in result["pairs"]] == list(range(1, 6)) * 2
    assert [[run["state"] for run in p["runs"]] for p in result["pairs"]] == [["off", "on"], ["on", "off"]] * 2 + [["off", "on"]] + [["off", "on"], ["on", "off"]] * 2 + [["off", "on"]]
    assert result["timings"]["on"]["provider_send"]["n"] == 100
    on = [sample for row in evidence if row["state"] == "on" for sample in row["samples"]["provider_send"]]
    for sample in on[:49]:
        sample[0] = 99
    for sample in on[49:95]:
        sample[0] = 101
    for sample in on[95:]:
        sample[0] = 1000
    boundary = modules.receipts.evaluate(evidence, preflights, HEAD)
    assert boundary["timings"]["on"]["provider_send"]["p50_ms"] == 101
    assert boundary["timings"]["on"]["provider_send"]["p95_ms"] == 101
    assert boundary["verdict"] == "passed"
    on[94][0] = 101.001
    assert modules.receipts.evaluate(evidence, preflights, HEAD)["verdict"] == "failed"


@pytest.mark.parametrize(("field", "change", "message"), [
    ("version", 1, "wrong receipt version"),
    ("workload", "telemetry-v2", "wrong workload"),
    ("head.end", "b" * 40, "mixed head"),
    ("head.end_clean", False, "dirty head"),
    ("verdict", "running", "nonterminal"),
    ("attestation.isolated", False, "not an attested replay"),
    ("settings.production.source", "builtin", "wrong telemetry readback"),
    ("transport.terminals", 11, "wrong frame or request counts"),
    ("samples.turn", [], "invalid turn samples"),
    ("parity.digest", "b" * 64, "pair parity mismatch"),
    ("parity.input_digest", "b" * 64, "wrong parity digest"),
    ("paths.raw", "relative", "invalid evidence paths"),
    ("pair_id", "f" * 32, "mixed pair"),
    ("session_id", "c" * 32, "unexpected session"),
    ("health.loss.unknown", 1, "telemetry loss"),
    ("health.peak.queue_depth", 65, "queue bound exceeded"),
    ("health.peak.reservations", 100, "off run has receiver evidence"),
    ("watchdog.count", 1, "TUI watchdog stall"),
    ("processes.clean", False, "nonterminal process"),
])
def test_invalid_evidence_cannot_qualify(modules, evidence, preflights, field, change, message):
    leaf = evidence[0]
    *parents, key = field.split(".")
    for parent in parents:
        leaf = leaf[parent]
    leaf[key] = change
    with pytest.raises(ValueError, match=message):
        modules.receipts.evaluate(evidence, preflights, HEAD)


def test_exact_20_fresh_receipts_can_qualify(modules, evidence, preflight_paths, tmp_path):
    paths = [Path(row["paths"]["terminal"]) for row in evidence]
    for path, row in zip(paths, evidence, strict=True):
        path.write_text(json.dumps(row))
    output = tmp_path / "summary.json"
    modules.receipts.score(paths, preflight_paths, output, HEAD)
    summary = json.loads(output.read_text())
    assert summary["verdict"] == "passed", summary["failure_code"]
    assert sum(len(pair["runs"]) for pair in summary["pairs"]) == 20
    assert {state: summary["timings"][state]["provider_send"]["n"] for state in ("off", "on")} == {"off": 100, "on": 100}


@pytest.mark.parametrize(("field", "value", "error"), [
    (("state",), "complete", "expected fresh v11 volume state"),
    (("covered_days",), 1, "invalid fresh v11 volume coverage"),
    (("covered_hours",), 1, "invalid fresh v11 volume coverage"),
    (("days", 0, "covered"), True, "invalid fresh v11 volume day"),
    (("days", 0, "covered_hours"), 1, "invalid fresh v11 volume day"),
    (("days", 1, "day_start_ns"), 0, "invalid fresh v11 volume day"),
    (("days", 0, "content"), {}, "invalid fresh v11 volume day"),
    (("days", 0, "retained"), {}, "invalid fresh v11 volume day"),
    (("summary", "accepted_observations", "available"), True, "invalid v11 volume distribution"),
    (("summary", "wire_bytes", "p95"), 0, "invalid v11 volume distribution"),
    (("summary", "new_unique_blob_bytes", "total"), -1, "invalid counters"),
    (("summary", "wire_bytes", "known_bytes"), 0.5, "invalid counters"),
    (("summary", "canonical_bytes", "known_observations"), True, "invalid counters"),
    (("summary", "logical_compressed_bytes", "unknown_observations"), "0", "invalid counters"),
    (("retained", "db_bytes", "net_change"), 0, "invalid v11 retained statistics"),
    (("current_partial", "retained", "db_bytes", "peak"), 1, "invalid v11 retained statistics"),
    (("current_partial", "retained", "db_bytes", "peak_excursion"), 0, "invalid v11 retained statistics"),
    (("first_fully_covered_hour_ns",), 0, "invalid v11 volume window"),
    (("window_start_ns",), 1, "invalid v11 volume window"),
    (("last_sample_ns",), 0, "invalid v11 volume window"),
    (("segment_started_ns",), 10**18, "invalid v11 volume window"),
    (("current_partial", "day_start_ns"), 0, "invalid v11 volume partial"),
    (("current_partial", "covered_through_ns"), 0, "invalid v11 volume partial"),
    (("current_partial", "covered_ns"), 4 * 10**9, "invalid v11 volume partial"),
    (("current_partial", "covered_hours"), 1, "invalid v11 volume partial"),
    (("current_partial", "content", "accepted_observations"), -1, "invalid counters"),
    (("current_partial", "content", "extra"), 0, "wrong receipt fields"),
])
def test_fresh_projection_cannot_forge_coverage_or_schema(modules, evidence, preflights, field, value, error):
    projection = evidence[1]["retained"]["volume_7d"]
    *parents, key = field
    for parent in parents:
        projection = projection[parent]
    projection[key] = value
    with pytest.raises(ValueError, match=error):
        modules.receipts.evaluate(evidence, preflights, HEAD)


def test_missing_on_schema_cannot_qualify(modules, evidence, preflights):
    del evidence[1]["retained"]["schema_version"]
    with pytest.raises(ValueError, match="wrong receipt fields"):
        modules.receipts.evaluate(evidence, preflights, HEAD)


@pytest.mark.parametrize(("index", "field", "value", "error"), [
    (1, "schema_version", None, "receiver schema is not v12"),
    (1, "schema_version", 11, "receiver schema is not v12"),
    (1, "schema_version", 12.0, "receiver schema is not v12"),
    (1, "volume_7d", {"state": "collecting", "covered_days": 0}, "wrong v11 volume fields"),
    (0, "schema_version", 11, "off run has receiver evidence"),
    (0, "volume_7d", {}, "off run has receiver evidence"),
])
def test_wrong_off_or_on_evidence_cannot_qualify(modules, evidence, preflights, index, field, value, error):
    evidence[index]["retained"][field] = value
    with pytest.raises(ValueError, match=error):
        modules.receipts.evaluate(evidence, preflights, HEAD)


@pytest.mark.platform
@pytest.mark.parametrize("artifact", ["receipt", "summary"])
def test_signal_after_rename_cannot_leave_passing_artifact(modules, evidence, preflight_paths, tmp_path, monkeypatch, artifact):
    work = modules.workload
    if artifact == "receipt":
        row = evidence[0]
        path = Path(row["paths"]["terminal"])
        args = SimpleNamespace(receipt=[path], preflight=[preflight_paths[0]], output=tmp_path / "summary.json", head=HEAD,
                               tree=tmp_path, telemetry="off", **{k: row[k] for k in ("run_id", "pair_id", "sample_id", "order", "session_id")})
        att = SimpleNamespace(version=1, run_id=row["attestation"]["run_id"],
                              allowed_session_ids=[args.session_id], head=HEAD, worktree=tmp_path, home=tmp_path)
        monkeypatch.setattr(work, "validate_replay_home", lambda **_kwargs: att)
        # test-contract: seam supply synthetic completed measurements without a replay
        monkeypatch.setattr(work, "_run_production", lambda _att, receipt, _tui, _preflight: receipt.update(row))
        # test-contract: seam provide the synthetic worktree import list
        monkeypatch.setattr(work, "_imports", list)
        def invoke():
            return work.run(args, [], None)
    else:
        path = tmp_path / "summary.json"
        paths = [Path(row["paths"]["terminal"]) for row in evidence]
        for source, row in zip(paths, evidence, strict=True):
            source.write_text(json.dumps(row))
        def invoke():
            return modules.receipts.score(paths, preflight_paths, path, HEAD)

    real_fsync = os.fsync
    delivered = False

    def interrupt_directory_sync(fd):
        nonlocal delivered
        if not delivered and stat.S_ISDIR(os.fstat(fd).st_mode):
            delivered = True
            signal.raise_signal(signal.SIGINT)
        real_fsync(fd)

    # test-contract: expose the signal cut after rename and before directory sync
    monkeypatch.setattr(modules.primitives.os, "fsync", interrupt_directory_sync)
    try:
        status = invoke()
    except KeyboardInterrupt:
        status = 130
    assert delivered
    visible = json.loads(path.read_text())["verdict"] if path.exists() else None
    assert visible == ("failed" if artifact == "receipt" else None)
    assert status == 1


def test_pair_positions_are_executed_in_order(modules, evidence, preflights):
    first, second = evidence[:2]
    first["order"], second["order"] = second["order"], first["order"]
    first["clock"], second["clock"] = second["clock"], first["clock"]
    with pytest.raises(ValueError, match="nonalternating pair order"):
        modules.receipts.evaluate(evidence, preflights, HEAD)


def test_scorer_cli_uses_only_receipts_and_no_home(evidence, preflight_paths, tmp_path):
    code = """
import os, sys
from pathlib import Path
script, prefix, head, output, a, b, *paths = sys.argv[1:]
sys.path.insert(0, str(Path(script).parent))
def audit(event, args):
    if event == 'import' and (args[0] in ('zeta', 'sandbox', 'replay_workload', 'replay_receiver')):
        raise AssertionError('imported production or copier')
    if event == 'open' and isinstance(args[0], (str, bytes)) and os.fsdecode(args[0]).startswith(prefix):
        raise AssertionError('opened home')
sys.addaudithook(audit)
import bench
sys.exit(bench.main(['--score-telemetry-pairs', '--head', head, '--output', output, '--preflight', a, '--preflight', b,
                     *(value for p in paths for value in ('--receipt', p))]))
"""
    paths = [Path(row["paths"]["terminal"]) for row in evidence]
    for path, row in zip(paths, evidence, strict=True):
        path.write_text(json.dumps(row))
    output = tmp_path / "summary.json"
    source = tmp_path / "do-not-open"
    env = {**os.environ, "ZETA_HOME": str(source)}
    argv = [sys.executable, "-c", code, str(BENCH / "bench.py"), str(source), HEAD, str(output), *map(str, [*preflight_paths, *paths])]
    result = subprocess.run(argv, env=env, capture_output=True, timeout=hang_guard(15), check=False)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(output.read_text())["verdict"] == "passed"
    output.unlink()
    paths[0].rename(paths[0].with_suffix(".tmp"))
    result = subprocess.run(argv, env=env, capture_output=True, timeout=hang_guard(15), check=False)
    assert result.returncode == 1, result.stderr.decode()
    assert json.loads(output.read_text())["verdict"] == "failed"
    assert not source.exists()


_PUBLISH_STEPS = ("dir-open", "encode", "temp-open", "write", "flush", "file-sync", "file-close", "rename", "dir-sync")


@pytest.mark.platform
@pytest.mark.parametrize("artifact", ["receipt", "summary"])
@pytest.mark.parametrize(("case", "cut"), [
    ("success", None), ("signal", "prepare"), ("restart", None), ("duplicate", None),
    *((case, cut) for case in ("signal", "failure") for cut in _PUBLISH_STEPS),
])
def test_terminal_publication(modules, tmp_path, monkeypatch, artifact, case, cut):
    p = modules.primitives
    final, staging = tmp_path / f"{artifact}.json", tmp_path / f".{artifact}.json.tmp"
    events = []
    fired = False
    real_open, real_fdopen, real_sync, real_rename = os.open, os.fdopen, os.fsync, p._rename_exclusive
    real_dumps = json.dumps
    old_handler = signal.getsignal(signal.SIGTERM)

    def step(name):
        nonlocal fired
        events.append(name)
        if cut == name and not fired:
            fired = True
            if case == "signal":
                signal.raise_signal(signal.SIGTERM)
            else:
                raise OSError(f"injected {name}")

    def encode(*args, **kwargs):
        step("encode")
        return real_dumps(*args, **kwargs)

    def open_path(*args, **kwargs):
        step("temp-open" if kwargs else "dir-open")
        return real_open(*args, **kwargs)

    def open_file(*args):
        handle = real_fdopen(*args)

        class File:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                handle.close()
                step("file-close")

            def write(self, raw):
                step("write")
                return handle.write(raw)

            def flush(self):
                step("flush")
                return handle.flush()

            def fileno(self):
                return handle.fileno()

        return File()

    def sync(fd):
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            step("file-sync")
        elif final.exists():
            step("dir-sync")
        else:
            events.append("withdraw-sync")
        real_sync(fd)

    def rename(*args):
        step("rename")
        return real_rename(*args)

    def prepare():
        step("prepare")
        return {"verdict": "passed"}

    def failed_receipt():
        events.append("failed-receipt")
        return {"verdict": "failed", "failure_step": "publication", "failure_code": "interrupted"}

    def publish():
        return p.publish_json_exclusive(final, prepare, temporary=staging,
                                        interrupted_receipt=failed_receipt if artifact == "receipt" else None)

    with monkeypatch.context() as patch:
        patch.setattr(p, "json", SimpleNamespace(dumps=encode))
        # test-contract: fault injection at the real file/directory operations
        patch.setattr(p, "os", SimpleNamespace(**{**vars(os), "open": open_path, "fdopen": open_file, "fsync": sync}))
        # test-contract: durability inject before the exclusive rename syscall
        patch.setattr(p, "_rename_exclusive", rename)
        if case == "failure":
            with pytest.raises(OSError, match=f"injected {cut}"):
                publish()
            assert not final.exists()
            assert ("withdraw-sync" in events) == (cut == "dir-sync")
        elif case == "signal":
            assert publish() is False
            assert fired
            if cut == "prepare":
                assert "withdraw-sync" not in events
                assert events.count("dir-sync") == int(artifact == "receipt")
            else:
                first_commit = ["prepare", *_PUBLISH_STEPS]
                assert events[:len(first_commit) + 1] == [*first_commit, "withdraw-sync"]
            if artifact == "receipt":
                assert json.loads(final.read_text()) == {"verdict": "failed", "failure_step": "publication", "failure_code": "interrupted"}
            else:
                assert not final.exists()
        elif case == "restart":
            staging.write_text('{"verdict":"passed"}')
            with pytest.raises(FileExistsError):
                publish()
            assert not final.exists()
            assert staging.read_text() == '{"verdict":"passed"}'
            assert p.publish_json_exclusive(final, prepare) is True
            assert staging.read_text() == '{"verdict":"passed"}'
            staging.unlink()
        elif case == "duplicate":
            final.write_text('{"verdict":"failed"}')
            with pytest.raises(FileExistsError):
                publish()
            assert final.read_text() == '{"verdict":"failed"}'
        else:
            assert publish() is True
            assert events == ["prepare", *_PUBLISH_STEPS]
            assert json.loads(final.read_text()) == {"verdict": "passed"}
            assert final.stat().st_nlink == 1
            assert stat.S_IMODE(final.stat().st_mode) == 0o600
    assert not staging.exists()
    assert signal.getsignal(signal.SIGTERM) is old_handler


@pytest.mark.parametrize(("exception", "step", "code"), [
    (TimeoutError, "settings", "timeout"), (RuntimeError, "settings", "settings_failed"),
    (None, "settings", "interrupted"), (RuntimeError, "fixture_measure", "fixture_measure_failed"),
])
def test_catchable_failure_publishes_terminal_receipt(modules, tmp_path, monkeypatch, capsys, exception, step, code):
    work = modules.workload
    args = SimpleNamespace(receipt=[tmp_path / "out.json"], preflight=[tmp_path / "preflight.json"],
                           output=tmp_path / "summary.json", run_id="1" * 32, pair_id="2" * 32, sample_id="3" * 32,
                           order=1, session_id="0" * 32, telemetry="on", head=HEAD, tree=tmp_path)
    att = SimpleNamespace(version=1, run_id="4" * 32, allowed_session_ids=[args.session_id], head=HEAD,
                          worktree=tmp_path, home=tmp_path, session_id=args.session_id)
    monkeypatch.setattr(work, "validate_replay_home", lambda **_kwargs: att)
    private = ("/private/home", "provider-payload", "PRIVATE source transcript", "PrivateFailure")

    def failed(*_args):
        if exception is not None:
            raise type(private[-1], (exception,), {})(" ".join(private[:-1]))
        signal.raise_signal(signal.SIGTERM)

    # test-contract: inject at named operations and keep all private error detail out of evidence
    if step == "fixture_measure":
        from zeta.core.session import SessionManager

        # test-contract: seam simulate a failed store open
        monkeypatch.setattr(SessionManager, "open", failed)
    else:
        # test-contract: seam isolate settings from fixture evidence
        monkeypatch.setattr(work, "_measure_fixture", lambda *_: None)
        # test-contract: seam isolate settings from preflight input
        monkeypatch.setattr(work, "_verify_fixture", lambda *_: None)
        # test-contract: seam simulate private settings errors
        monkeypatch.setattr(work, "_settings", failed)
    assert work.run(args, [], None) == 1
    raw = args.receipt[0].read_text()
    receipt = json.loads(raw)
    assert receipt["verdict"] == "failed"
    assert (receipt["failure_step"], receipt["failure_code"]) == (step, code)
    assert receipt.keys() == set(modules.receipts.FIELDS)
    stderr = capsys.readouterr().err
    assert stderr == f"replay workload failed: {step} / {code}\n"
    assert all(value not in raw + stderr for value in private)
    assert not Path(receipt["paths"]["raw"]).exists()


def test_ordinary_home_refuses_before_production(modules, tmp_path, monkeypatch):
    home = tmp_path / "source"
    home.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.delenv("ZETA_REPLAY_RUN_ID", raising=False)
    args = SimpleNamespace(receipt=[tmp_path / "out.json"], output=tmp_path / "summary.json", run_id="1" * 32,
                           pair_id="2" * 32, sample_id="3" * 32, order=1, session_id="0" * 32, telemetry="off", head=HEAD, tree=tmp_path)

    def production(*_args):
        pytest.fail("opened production before attestation")

    # test-contract: seam forbid any production open after attestation refusal
    monkeypatch.setattr(modules.workload, "_run_production", production)
    assert modules.workload.run(args, [], None) == 1
    assert json.loads(args.receipt[0].read_text())["failure_code"] == "attestation_refused"
    assert not list(home.iterdir())


class ComposerPty:
    """Drive the readiness seam with explicit render and PTY delivery steps."""

    master = 123
    exit_code = None

    def __init__(self, root, *, pid=42, fault=None):
        from replay_composer import PROMPT, ComposerReadiness

        self.box = SimpleNamespace(composer=ComposerReadiness(root))
        self.process = SimpleNamespace(pid=pid)
        self.prompt = PROMPT
        self.output = bytearray(PROMPT)
        self.pending = bytearray()
        self.steps = []
        self.fault = fault
        self.raw_writes = 0
        buffer = object()
        toolkit = SimpleNamespace(
            current_buffer=buffer,
            renderer=SimpleNamespace(render=self.render, reset=self.reset),
            output=SimpleNamespace(write_raw=self.write_raw, flush=self.flush),
            invalidate=self.invalidate,
        )
        self.app = SimpleNamespace(_active_session=SimpleNamespace(app=toolkit, default_buffer=buffer))

    def check(self, step):
        if self.fault == step:
            raise OSError(step)

    def invalidate(self):
        self.check("invalidate")
        self.steps.append(self.paint)

    def paint(self):
        app = self.app._active_session.app
        app.renderer.render(app, None)

    def reset(self, *, leave_alternate_screen):
        assert not leave_alternate_screen
        self.check("reset")

    def render(self, _app, _layout, *, is_done=False):
        self.pending.extend(self.prompt)
        self.flush()
        self.check("paint")

    def write_raw(self, value):
        self.check("end" if self.raw_writes else "begin")
        self.raw_writes += 1
        self.pending.extend(value.encode())

    @property
    def painted(self):
        return len(self.output) > len(self.prompt)

    def flush(self):
        if self.painted:
            self.check("flush")
        self.output.extend(self.pending)
        self.pending.clear()

    def wrap_prepare(self, prepare):
        from replay_composer import ComposerReadiness

        parent = self.box.composer
        child = ComposerReadiness(parent.root, parent.token)
        return child.wrap_prepare(prepare, pid=self.process.pid)


def test_composer_readiness_then_drives_one_pass_of_all_turns(modules, monkeypatch, tmp_path):
    work = modules.workload
    sent, turns, probes = [], [], []
    stub = SimpleNamespace(requests=[], completions=[])
    monkeypatch.setattr(work, "load1", lambda: 1)
    pair_id = "2" * 32
    prompts = work.replay_prompts(pair_id)
    monkeypatch.setattr(work, "time", SimpleNamespace(perf_counter_ns=lambda: 100, monotonic=lambda: 0))

    def write(_fd, data):
        assert tui.painted, "typed before post-startup composer readiness"
        if data == b"\r":
            turns.append(sent[-1])
            stub.requests.append(200)
            if turns[-1] != prompts[-1].encode():
                stub.completions.append(300)
        else:
            sent.append(data)

    monkeypatch.setattr(work, "os", SimpleNamespace(write=write))

    class Driver(ComposerPty):
        def quiet(self, *_args, **_kwargs):
            return 1

        def keys(self, count, *, gap, raw):
            probes.append((count, gap, raw, len(stub.completions)))
            stub.completions.append(300)
            return {"raw": [{"first_byte_ms": 1, "render_ms": 2, "load": 1} for _ in range(count)]}

        def clear_composer(self):
            assert self.painted, "cleared before post-startup composer readiness"
            sent.append(b"clear")

        def read(self, _timeout):
            if self.steps:
                self.steps.pop(0)()
            else:
                self.exit_code = 0
            return 0

    async def prepare(_app, *, resume_ui):
        return not resume_ui

    tui = Driver(tmp_path)
    asyncio.run(tui.wrap_prepare(prepare)(tui.app, resume_ui=False))
    samples = work.drive_tui(tui, stub, prompts)
    labels = ["bench ready", *(f"bench turn {n:02d}" for n in range(10)), "bench stream"]
    assert turns == [f"{label} [replay:{pair_id}]".encode() for label in labels]
    assert set(prompts).isdisjoint(work.replay_prompts("5" * 32))
    assert probes == [(30, 0.1, True, 11)]
    assert sent == [b"clear", *turns, b"\x04"]
    assert {k: len(v) for k, v in samples.items()} == modules.receipts.SAMPLE_COUNTS
    assert list(work.eviction_messages()) == [
        (role, f"slice8 eviction {role} {i:02d}: " + "word " * 400)
        for i in range(20) for role in ("user", "assistant")
    ]


@pytest.mark.parametrize("case", [
    "success", "prepare-false", "prepare-error", "prepare-cancel", "resume-ui",
    "marker", "invalidate", "reset", "begin", "paint", "end", "flush", "paint-exit",
    "wrong-pid", "restart-stale", "pre-wait-frame", "missing-marker", "duplicate",
])
async def test_composer_readiness_handshake_matrix(modules, tmp_path, monkeypatch, case):
    work = modules.workload
    tui = ComposerPty(tmp_path, fault=case)
    started = asyncio.Event()

    async def prepare(_app, *, resume_ui):
        if case == "prepare-cancel":
            started.set()
            await asyncio.wait_for(asyncio.Event().wait(), hang_guard())
        if case == "prepare-error":
            raise OSError(case)
        return case != "prepare-false"

    root = tmp_path
    if case == "marker":
        root.rmdir()  # exclusive marker publication cannot run
    wrapped = tui.wrap_prepare(prepare)
    if case == "prepare-cancel":
        task = asyncio.create_task(wrapped(tui.app, resume_ui=False))
        try:
            await await_or_fail(started.wait(), what="prepare entered")
            assert not list(root.iterdir()), "published readiness while prepare was still awaiting"
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, what="prepare cancelled")
    elif case in {"prepare-error", "marker", "invalidate"}:
        with pytest.raises(OSError):
            await wrapped(tui.app, resume_ui=False)
    else:
        assert await wrapped(tui.app, resume_ui=case == "resume-ui") is (case != "prepare-false")

    if case in {"prepare-false", "prepare-error", "prepare-cancel", "resume-ui"}:
        assert not list(root.iterdir())
    if case == "duplicate":
        assert await wrapped(tui.app, resume_ui=True)
        assert await wrapped(tui.app, resume_ui=False)
    if case in {"success", "duplicate", "wrong-pid", "restart-stale", "pre-wait-frame", "missing-marker"}:
        markers = list(root.iterdir())
        assert len(markers) == 1 and markers[0].stat().st_size == 0
        assert stat.S_IMODE(markers[0].stat().st_mode) == 0o600
        assert len(tui.steps) == 1
        if case == "missing-marker":
            markers[0].unlink()
    if case == "pre-wait-frame":
        tui.steps.pop()()  # even a complete frame before the offset is historical
    if case in {"wrong-pid", "restart-stale"}:
        stale = tui
        tui = ComposerPty(root, pid=43 if case == "wrong-pid" else 42)
        if case == "wrong-pid":
            tui.box = stale.box

        def deliver_stale():
            stale.steps.pop()()
            tui.output.extend(stale.output)

        tui.steps.append(deliver_stale)

    if case == "success":
        # Old unread PTY bytes can arrive after the marker file.
        tui.steps.insert(0, lambda: tui.output.extend(tui.prompt))

    writes, reads, failures = [], [], []
    stub = SimpleNamespace(requests=[], completions=[])
    prompts = work.replay_prompts("2" * 32)

    class FirstTurnDone(Exception):
        pass

    def write(_fd, data):
        writes.append(data)
        if data == b"\r":
            raise FirstTurnDone

    def read(timeout):
        reads.append(timeout)
        if tui.steps and case != "paint-exit":
            try:
                tui.steps.pop(0)()
            except OSError as exc:
                failures.append(str(exc))
        return -1 if case == "paint-exit" else 0

    tui.read = read
    tui.clear_composer = lambda: writes.append(b"clear")
    tui.quiet = lambda *_args, **_kwargs: 1
    monkeypatch.setattr(work, "os", SimpleNamespace(write=write))
    monkeypatch.setattr(work, "time", SimpleNamespace(monotonic=lambda: 60 * len(reads), perf_counter_ns=lambda: 100))
    if case in {"success", "duplicate"}:
        with pytest.raises(FirstTurnDone):
            work.drive_tui(tui, stub, prompts)
        assert len(reads) == (2 if case == "success" else 1)
        if case == "duplicate":
            tui.output.extend(tui.output)  # duplicate delivery cannot admit a second input
            with pytest.raises(ValueError, match="already consumed"):
                work.drive_tui(tui, stub, prompts)
        assert writes == [b"clear", prompts[0].encode(), b"\r"]
    else:
        error = ValueError if case == "paint-exit" else TimeoutError
        with pytest.raises(error):
            work.drive_tui(tui, stub, prompts)
        assert len(reads) == (1 if case == "paint-exit" else 2)
        assert not writes, "a failed, cancelled, or stale handshake must not admit input"
    assert failures == ([case] if case in {"reset", "begin", "paint", "end", "flush"} else [])


def test_missing_interaction_ready_fails_once_without_typing(modules, tmp_path, monkeypatch, capsys):
    work = modules.workload
    args = SimpleNamespace(receipt=[tmp_path / "out.json"], preflight=[tmp_path / "preflight.json"],
                           output=tmp_path / "summary.json", run_id="1" * 32, pair_id="2" * 32, sample_id="3" * 32,
                           order=1, session_id="0" * 32, telemetry="off", head=HEAD, tree=tmp_path)
    att = SimpleNamespace(version=1, run_id="4" * 32, allowed_session_ids=[args.session_id], head=HEAD,
                          worktree=tmp_path, home=tmp_path, session_id=args.session_id)
    writes, reads, attempts = [], [], []

    def read(timeout):
        reads.append(timeout)
        return 0

    def production(_att, row, _tui_type, _preflight):
        attempts.append(1)
        row.update(failure_step="tui_drive", failure_code="tui_failed")
        tui = ComposerPty(tmp_path)
        tui.read = read
        work.drive_tui(tui, SimpleNamespace(requests=[]), work.replay_prompts(args.pair_id))

    monkeypatch.setattr(work, "validate_replay_home", lambda **_kwargs: att)
    # test-contract: seam exercise the real driver and terminal publisher without a child process
    monkeypatch.setattr(work, "_run_production", production)
    monkeypatch.setattr(work, "os", SimpleNamespace(environ=os.environ, path=os.path, write=lambda _fd, data: writes.append(data)))
    monkeypatch.setattr(work, "time", SimpleNamespace(
        perf_counter_ns=lambda: 100, monotonic=lambda: 60 * len(reads),
        monotonic_ns=time.monotonic_ns, time_ns=time.time_ns,
    ))
    assert work.run(args, [], None) == 1
    assert not writes, "missing readiness must not type or submit even once"
    assert attempts == [1]
    assert len(reads) == 2  # one 120-second readiness deadline, no retry
    receipt = json.loads(args.receipt[0].read_text())
    assert (receipt["verdict"], receipt["failure_step"], receipt["failure_code"]) == ("failed", "tui_drive", "timeout")
    assert receipt.keys() == set(modules.receipts.FIELDS)
    assert capsys.readouterr().err == "replay workload failed: tui_drive / timeout\n"
    assert list(tmp_path.iterdir()) == args.receipt


@pytest.mark.parametrize(("case", "status"), [
    ("later-history", 200), ("missing", 500), ("partial", 500),
    ("duplicate", 500), ("wrong-turn", 500),
])
def test_scripted_stub_requires_one_exact_replay_turn_among_user_rows(modules, case, status):
    import http.client

    primitives = modules.primitives
    expected = "bench ready [replay:" + "2" * 32 + "]"
    rows = {
        "later-history": [expected], "missing": [], "partial": [expected + " extra"],
        "duplicate": [expected, expected], "wrong-turn": [expected.replace("ready", "turn 00")],
    }[case]
    stub = primitives.StubOllama(scripted_responses=[primitives.ScriptedResponse(1, prompt=expected)])
    connection = http.client.HTTPConnection(*stub.server.server_address, timeout=hang_guard())
    try:
        contents = ["bench ready", *rows, "later resumed user history"]
        body = json.dumps({"messages": [{"role": "user", "content": text} for text in contents]})
        connection.request("POST", "/api/chat", body=body)
        response = connection.getresponse()
        response.read()
        assert response.status == status, "later resumed user history must not hide the exact benchmark turn"
        assert stub.finished.wait(hang_guard())
        assert len(stub.requests) == 1
        assert len(stub.completions) == int(status == 200)
        assert stub.unexpected_requests == int(status != 200)
    finally:
        connection.close()
        stub.close()


@pytest.mark.platform
def test_resumed_pty_waits_for_post_startup_composer_paint(modules, tmp_path, monkeypatch):
    from functools import partial

    from bench import PROMPT, Tui

    from zeta.core.session import SessionManager
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        user_message_for_turn,
    )

    work, primitives = modules.workload, modules.primitives
    home = tmp_path / "copy"
    opened = SessionManager(home).create(provider="ollama", model="bench-stub", cwd=home, auto_project=False)
    sid = opened.metadata.session_id
    with opened.store as store:
        for index in range(160):
            store.append_message(user_message_for_turn(f"synthetic replay question {index}", origin=MessageOrigin.USER))
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"synthetic replay answer {index}")]))
    work._settings(home, "off", {})

    class FirstTurnDone(Exception):
        pass

    prompts = work.replay_prompts("2" * 32)
    stub = primitives.StubOllama(scripted_responses=[primitives.ScriptedResponse(1, prompt=prompts[0])])
    gate_read, gate_write = os.pipe()
    try:
        runtime = work.LocalRuntime(home, BENCH.parents[1], stub)
        runtime.spawn = partial(runtime.spawn, pass_fds=(gate_read,))
        # Block the real invalidate after the interaction flag flips. The pipe
        # also prevents prompt-toolkit from painting or accepting input here.
        runtime.tui_launcher = f"""
import os
from zeta.tui.app import TUIApp
finish = TUIApp._finish_startup_replay
invalidate = TUIApp._invalidate_prompt
def finish_and_arm(app, *, completed):
    finish(app, completed=completed)
    app._test_hold_paint = completed
def hold_paint(app):
    if getattr(app, '_test_hold_paint', False):
        app._test_hold_paint = False
        os.write(1, b'\\x1b[0mTEST-PAINT-HELD')
        os.read({gate_read}, 1)
        os.close({gate_read})
    return invalidate(app)
TUIApp._finish_startup_replay = finish_and_arm
TUIApp._invalidate_prompt = hold_paint
""" + runtime.tui_launcher
        tui = Tui(runtime, home, sid, home)
        try:
            assert tui.wait_for(lambda: PROMPT in tui.output and b"TEST-PAINT-HELD" in tui.output,
                                hang_guard(15)) is not None
            assert not stub.requests
            offset = len(tui.output)
            read = tui.read
            writes = []
            released = False

            def read_and_release(timeout):
                nonlocal released
                if not released:
                    os.write(gate_write, b"1")
                    released = True
                return read(timeout)

            def write(fd, data):
                if data == prompts[1].encode():
                    raise FirstTurnDone
                writes.append(data)
                size = os.write(fd, data)
                assert not (not released and not stub.requests), "typed against the old prompt while fresh paint was blocked; no request was accepted"
                assert tui.output.find(PROMPT, offset) >= 0, "typed before a fresh composer paint"
                return size

            tui.read = read_and_release
            monkeypatch.setattr(work, "os", SimpleNamespace(write=write))
            with pytest.raises(FirstTurnDone):
                work.drive_tui(tui, stub, prompts)
            assert writes == [prompts[0].encode(), b"\r"]
            assert (len(stub.requests), len(stub.completions), stub.unexpected_requests) == (1, 1, 0)
        finally:
            os.close(gate_write)
            gate_write = None
            tui.close()
    finally:
        if gate_write is not None:
            os.close(gate_write)
        os.close(gate_read)
        stub.close()


@pytest.mark.platform
@pytest.mark.parametrize("draft", ["draft", ""], ids=["saved-draft", "empty-draft"])
def test_resumed_pty_clears_composer_before_first_scripted_turn(modules, tmp_path, monkeypatch, draft):
    from bench import Tui
    from sandbox import copy_replay_home

    from zeta.core.session import SessionManager
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        user_message_for_turn,
    )
    from zeta.runtime.loop.persistence import DraftPersistence

    work, primitives = modules.workload, modules.primitives
    source, home = tmp_path / "source", tmp_path / "copy"
    opened = SessionManager(source).create(provider="ollama", model="bench-stub", cwd=source, auto_project=False)
    sid = opened.metadata.session_id
    with opened.store as store:
        for index in range(160):
            store.append_message(user_message_for_turn(f"synthetic replay question {index}", origin=MessageOrigin.USER))
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"synthetic replay answer {index}")]))
        draft_path = store.session_dir / "draft"
        if draft:
            persistence = DraftPersistence(draft_path)
            persistence.schedule(draft)
            asyncio.run(persistence.shutdown_pending())
    assert DraftPersistence(draft_path).load() == draft
    copy_replay_home(source, home, [sid])
    work._settings(home, "off", {})

    class FirstTurnDone(Exception):
        pass

    prompts = work.replay_prompts("2" * 32)
    stub = primitives.StubOllama(scripted_responses=[primitives.ScriptedResponse(1, prompt=prompts[0])])
    actions = []

    class TracedTui(Tui):
        def clear_composer(self):
            actions.append("clear")
            super().clear_composer()

    def write(fd, data):
        if data == prompts[1].encode():
            raise FirstTurnDone
        actions.append(data)
        size = os.write(fd, data)
        if data == b"\r":
            # Observe either terminal stub outcome without waiting 60s for an impossible completion.
            work._wait_tui(tui, stub.finished.is_set, timeout=hang_guard(15))
            transport = (len(stub.requests), len(stub.completions), stub.unexpected_requests)
            assert transport == (1, 1, 0), "the exact first scripted prompt must complete once"
        return size

    try:
        runtime = work.LocalRuntime(home, BENCH.parents[1], stub)
        tui = TracedTui(runtime, home, sid, home)
        try:
            monkeypatch.setattr(work, "os", SimpleNamespace(write=write))
            with pytest.raises(FirstTurnDone):
                work.drive_tui(tui, stub, prompts)
            assert actions == ["clear", prompts[0].encode(), b"\r"]
        finally:
            tui.close()
    finally:
        stub.close()
    assert DraftPersistence(draft_path).load() == draft


@pytest.mark.parametrize("prompt_words", [1, 7000])
def test_production_eviction_parity_on_independent_synthetic_sessions(modules, tmp_path, monkeypatch, prompt_words):
    from zeta.core.session import SessionManager
    from zeta.protocol.types import Message, MessageRole, TextContent

    work = modules.workload
    sid = "0" * 32
    state = SimpleNamespace(att=None)
    monkeypatch.setattr(work, "validate_replay_home", lambda **_: state.att)
    # test-contract: seam simulate imports from the synthetic worktree
    monkeypatch.setattr(work, "_imports", list)

    def no_transport(*_a, **_kw):
        raise RuntimeError("private test transport cut")

    # test-contract: run real measurement and forced compaction before cutting at transport startup
    monkeypatch.setattr(work, "StubOllama", no_transport)
    runs = []
    preflight_path = tmp_path / "preflight.json"
    for index, mode in enumerate(("preflight", "off", "on", "changed"), 1):
        home = tmp_path / mode
        manager = SessionManager(home)
        # one cwd for every mode: the request carries it, so the fixture measures it
        opened = manager.create(provider="ollama", model="bench-stub", cwd=tmp_path, auto_project=False, _session_id=sid,
                                system_prompt="synthetic floor " * (prompt_words + (mode == "changed")))
        opened.store.append_message(Message(MessageRole.ASSISTANT, [TextContent("private synthetic turn")],
                                            metadata={"context_calibration_ratio": 1.5}))
        opened.store.close()
        before = {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}
        state.att = SimpleNamespace(version=1, run_id=f"{index:032x}", allowed_session_ids=[sid], head=HEAD,
                                    worktree=tmp_path, home=home, session_id=sid, session_dir=home / "sessions" / sid)
        path = tmp_path / f"{mode}.json"
        args = SimpleNamespace(receipt=[path], session_id=sid, head=HEAD, tree=tmp_path, telemetry=mode,
                               run_id="1" * 32, pair_id="2" * 32, sample_id="3" * 32, order=1,
                               preflight=[preflight_path], output=tmp_path / "summary.json")
        if mode == "preflight":
            assert work.preflight(args) == 0
            assert {p: p.read_bytes() for p in home.rglob("*") if p.is_file()} == before
            preflight = json.loads(path.read_text())
            assert preflight.keys() == set(modules.receipts.PREFLIGHT_FIELDS)
            assert (preflight["fixture"]["fixed_floor_tokens"] > 8192) == (prompt_words == 7000)
        else:
            assert work.run(args, [], None) == 1
            run = json.loads(path.read_text())
            if mode == "changed":
                assert (run["failure_step"], run["failure_code"]) == ("fixture_measure", "fixture_changed")
                assert {p: p.read_bytes() for p in home.rglob("*") if p.is_file()} == before
            else:
                assert run["failure_step"] == "receiver_start"
                assert run["fixture"] == preflight["fixture"]
                assert run["fixture_proof_digest"] == preflight["fixture_proof_digest"]
                fixture = run["fixture"]
                assert fixture["fixed_floor_tokens"] < fixture["assembly_budget_tokens"] < fixture["pressured_context_tokens"]
                assert fixture["pinned_provider_budget"] > fixture["assembly_budget_tokens"]
                assert run["scale"]["end"]["budget"] == fixture["pinned_provider_budget"]
                assert run["scale"]["end"]["markers"] == 1
                assert run["scale"]["end"]["branch_head"] - run["scale"]["start"]["branch_head"] == 41
                runs.append(run["parity"])
        assert all(secret not in path.read_text() for secret in ("private synthetic turn", "synthetic floor", "slice8 eviction"))
    assert runs[0] == runs[1]


_GUARD_CHILD = "REPLAY_GUARD_CHILD_PYTEST"  # no ZETA_ prefix: pytest isolation removes those


def _ran_in_child_pytest(request) -> bool:
    # A full replay installs the bench network guard, a permanent audit hook. Run such a
    # test in its own pytest process so the guard stays real there and never outlives it.
    if os.environ.get(_GUARD_CHILD):
        return False
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTEST_")}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", request.node.nodeid],
        cwd=request.config.rootpath, env={**env, _GUARD_CHILD: "1"},
        capture_output=True, text=True, timeout=hang_guard(300), check=False,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-4000:]
    return True


@pytest.mark.platform
def test_telemetry_on_replay_owns_a_private_receiver_endpoint_when_builtin_port_is_in_use(
    modules, tmp_path, monkeypatch, request,
):
    if _ran_in_child_pytest(request):
        return
    from bench import Tui
    from sandbox import copy_replay_home

    from zeta.core.session import SessionManager
    from zeta.telemetry.receiver import process

    work = modules.workload
    source = tmp_path / "source"
    home = tmp_path / "copy"
    opened = SessionManager(source).create(provider="ollama", model="bench-stub", cwd=source, auto_project=False)
    sid = opened.metadata.session_id
    opened.store.close()
    preflight_home = tmp_path / "preflight-copy"
    copy_replay_home(source, preflight_home, [sid])
    copy_replay_home(source, home, [sid])
    att = SimpleNamespace(version=1, run_id="1" * 32, allowed_session_ids=[sid], head=HEAD,
                          worktree=BENCH.parents[1], home=home, session_id=sid, session_dir=home / "sessions" / sid)
    # test-contract: synthetic attestation; run real preflight, eviction, receiver and TUI
    monkeypatch.setattr(work, "validate_replay_home", lambda **_: att if args.receipt == [receipt] else preflight_att)
    receipt = tmp_path / "run.json"
    preflight = tmp_path / "preflight.json"
    args = SimpleNamespace(receipt=[preflight], session_id=sid, head=HEAD, tree=att.worktree, telemetry="on",
                           run_id="2" * 32, pair_id="3" * 32, sample_id="4" * 32, order=1,
                           preflight=[preflight], output=tmp_path / "summary.json")
    preflight_att = SimpleNamespace(**{**vars(att), "home": preflight_home, "run_id": "5" * 32})
    assert work.preflight(args) == 0
    args.receipt = [receipt]
    spawned = []
    probes = set()
    spawn = work.LocalRuntime.spawn
    health = process.running_health

    listeners = []
    exported = []

    def observe_health(host, port):
        probes.add((host, port))
        result = health(host, port)
        if result is not None:
            assert result["otlp_url"] == f"http://{host}:{port}/v1/traces"
            exported.append(result["health"]["receiver"]["last_ingest_ns"])
        return result

    def observe_spawn(argv, **kwargs):
        for fd in kwargs.get("pass_fds", ()):
            with socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM) as listener:
                address = listener.getsockname()
                with pytest.raises(OSError) as exc, socket.create_server(address):
                    pytest.fail("listener address was not reserved before spawn")
                assert exc.value.errno == errno.EADDRINUSE
                listeners.append(address)
        child = spawn(argv, **kwargs)
        spawned.append(child)
        return child

    # Use a test-owned stand-in for the fixed port, never touch the host's real receiver.
    with socket.create_server((process.HOST, 0)) as occupied:
        default = occupied.getsockname()
        monkeypatch.setattr(process, "PORT", default[1])
        monkeypatch.setattr(process, "running_health", observe_health)
        monkeypatch.setattr(work.LocalRuntime, "spawn", staticmethod(observe_spawn))
        runtime_init = work.LocalRuntime.__init__

        def use_test_default(runtime, *values):
            runtime_init(runtime, *values)
            with (runtime.site / "sitecustomize.py").open("a") as hook:
                hook.write("from zeta.telemetry.receiver import process, autostart\n"
                           f"process.PORT = autostart.PORT = {default[1]}\n")

        # test-contract: seam hold the default listener in both parent and children without using a fixed port
        monkeypatch.setattr(work.LocalRuntime, "__init__", use_test_default)
        try:
            code = work.run(args, [], Tui)
            row = json.loads(receipt.read_text())
            failure = (row["failure_step"], row["failure_code"])
            assert row["failure_step"] != "receiver_start", f"replay did not own a private receiver endpoint: {failure}"
            # The receiver stops gracefully and attests its imports, so the run reaches final attestation.
            assert row["processes"] == {"tui": 0, "receiver": 0, "idle": True, "clean": True}, f"cleanup failed: {failure}"
            assert row["head"]["end_clean"] is True
            assert code == (row["verdict"] != "passed")
            receiver_imports = json.loads((home / ".bench-runtime" / f"imports-{spawned[0].pid}.json").read_text())
            assert str(BENCH.parents[1] / "src/zeta/telemetry/receiver/app.py") in receiver_imports
            assert set(receiver_imports) <= set(row["head"]["imports"])
            assert row["transport"]["requests"] == row["transport"]["terminals"] == 12
            assert any(value is not None for value in exported), "the replay did not export to its receiver"
            assert row["retained"]["schema_version"] == 12
            assert len(listeners) == 1 and probes == set(listeners) and default not in probes
            assert len(spawned) == 2 and spawned[0].poll() == 0 and spawned[1].poll() == 0
            for child in spawned:
                with pytest.raises(ProcessLookupError):
                    os.killpg(child.pid, 0)
            with socket.create_server(listeners[0]):
                assert occupied.getsockname() == default
            occupied.setblocking(False)
            with pytest.raises(BlockingIOError):
                occupied.accept()
        finally:
            for child in spawned:
                if child.poll() is None:
                    work.LocalRuntime.stop(child)


@pytest.mark.platform
@pytest.mark.parametrize("fault", ["spawn", "readiness"])
def test_replay_receiver_releases_listener_and_child_after_startup_failure(modules, tmp_path, monkeypatch, fault):
    from zeta.telemetry.receiver import process

    work = modules.workload
    work._settings(tmp_path, "on", {})
    runtime = work.LocalRuntime(tmp_path, BENCH.parents[1], SimpleNamespace(url="http://127.0.0.1"))
    addresses = []
    children = []
    spawn = runtime.spawn
    health = process.running_health

    def fail_at_spawn(argv, *, pass_fds, **kwargs):
        (fd,) = pass_fds
        with socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM) as listener:
            addresses.append(listener.getsockname())
        if fault == "spawn":
            raise OSError("injected startup failure")
        child = spawn(argv, pass_fds=pass_fds, **kwargs)
        children.append(child)
        return child

    def fail_at_readiness(host, port):
        if health(host, port) is not None:
            raise OSError("injected startup failure")

    monkeypatch.setattr(runtime, "spawn", fail_at_spawn)
    monkeypatch.setattr(process, "running_health", fail_at_readiness)
    try:
        with pytest.raises(OSError, match="injected startup failure"), modules.receiver.Receiver(tmp_path, runtime, "0" * 32):
            pytest.fail("receiver entered after failed startup")
        (address,) = addresses
        assert len(children) == (fault == "readiness")
        for child in children:
            assert child.poll() is not None
            with pytest.raises(ProcessLookupError):
                os.killpg(child.pid, 0)
        with socket.create_server(address) as rebound:
            assert rebound.getsockname() == address
    finally:
        for child in children:
            if child.poll() is None:
                runtime.stop(child)


def test_signal_during_staging_cannot_publish_a_pass(modules, tmp_path, monkeypatch):
    work, primitives = modules.workload, modules.primitives
    args = SimpleNamespace(
        receipt=[tmp_path / "result.json"], preflight=[tmp_path / "preflight.json"], output=tmp_path / "summary.json", run_id="3" * 32,
        sample_id="4" * 32, pair_id="5" * 32, order=1, session_id="0" * 32, telemetry="off", head=HEAD, tree=tmp_path,
    )
    att = SimpleNamespace(version=1, run_id="1" * 32, allowed_session_ids=[args.session_id], head=HEAD, worktree=tmp_path)
    monkeypatch.setattr(work, "validate_replay_home", lambda **_: att)
    # test-contract: seam simulate imports from the synthetic worktree
    monkeypatch.setattr(work, "_imports", list)
    # test-contract: seam inject faults without opening the retained workload
    monkeypatch.setattr(work, "_run_production", lambda *_: None)
    monkeypatch.setattr(work, "validate_evidence", lambda *_: None)
    real_fsync = os.fsync
    interrupted = False

    def interrupt_once(fd):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            assert not args.receipt[0].exists()
            signal.raise_signal(signal.SIGINT)
        real_fsync(fd)

    monkeypatch.setattr(primitives.os, "fsync", interrupt_once)
    assert work.run(args, [], None) == 1
    terminal = json.loads(args.receipt[0].read_text())
    assert terminal["verdict"] == "failed"
    assert (terminal["failure_step"], terminal["failure_code"]) == ("publication", "interrupted")
    assert not Path(terminal["paths"]["raw"]).exists()


@pytest.mark.parametrize(("step", "codes"), [
    ("attestation", "attestation_refused"),
    ("fixture_measure", "fixture_measure_failed fixture_changed"), ("fixture_select", "fixture_incompatible"),
    ("settings", "settings_failed settings_mismatch"), ("provider_pin", "provider_pin_failed"),
    ("session_open", "session_open_failed"), ("budget_write", "budget_write_failed"),
    ("budget_readback", "budget_readback_mismatch"), ("pressure_append", "pressure_append_failed"),
    ("forced_compaction", "compaction_failed budget_exceeded"), ("marker_check", "marker_missing"),
    ("parity_build", "parity_build_failed"), ("receiver_start", "receiver_failed"), ("tui_drive", "tui_failed"),
    ("health_readback", "health_failed"), ("watchdog_read", "watchdog_failed"), ("cleanup", "cleanup_failed"),
    ("final_attestation", "head_or_import_changed"), ("evidence_validation", "evidence_invalid"),
    ("publication", "publication_failed"),
])
def test_closed_failure_pairs(modules, step, codes):
    receipts = modules.receipts
    allowed = {*codes.split(), "timeout", "interrupted"}
    for code in allowed:
        row = {"failure_step": step, "failure_code": code, "verdict": "failed"}
        receipts.validate_terminal(row)
        with pytest.raises(ValueError, match="unexpected failure pair"):
            receipts.validate_terminal({**row, "verdict": "passed"})
    for invalid in ({code for values in receipts.FAILURES.values() for code in values} - allowed) | {None, "private"}:
        with pytest.raises(ValueError, match="invalid failure pair"):
            receipts.validate_terminal({"failure_step": step, "failure_code": invalid, "verdict": "failed"})


@pytest.mark.parametrize(("artifact", "key", "value", "error"), [
    ("run", "fixture.pressure_pairs", 21, "pressure size"),
    ("run", "fixture.pressure_messages", True, "invalid counters"),
    ("run", "fixture.assembly_budget_tokens", 9999, "fixture interval"),
    ("run", "fixture_proof_digest", "fixture-v1:" + "0" * 64, "wrong fixture proof"),
    ("run", "scale.pinned_budget", 5001, "wrong eviction fixture"),
    ("run", "scale.end.budget", 5001, "wrong eviction fixture"),
    ("run", "reason", "eviction", "wrong receipt fields"),
    ("preflight", "head.requested", "b" * 40, "mixed head"),
    ("preflight", "session_id", "e" * 32, "wrong fixture proof"),
    ("preflight", "fixture.pinned_provider_budget", 5001, "wrong fixture proof"),
    ("preflight", "verdict", "failed", "invalid failure pair"),
])
def test_fixture_changes_cannot_qualify(modules, evidence, preflights, artifact, key, value, error):
    leaf = preflights[0] if artifact == "preflight" else evidence[9]
    *parents, field = key.split(".")
    for parent in parents:
        leaf = leaf[parent]
    leaf[field] = value
    with pytest.raises(ValueError, match=error):
        modules.receipts.evaluate(evidence, preflights, HEAD)


@pytest.mark.parametrize("which", ["last_run", "preflight", "missing", "extra", "duplicate", "substitute"])
def test_preflight_identity_required_for_all_ten(modules, evidence, preflights, which):
    if which == "missing":
        preflights.pop()
    elif which in ("extra", "duplicate"):
        preflights[-1 if which == "duplicate" else len(preflights):] = [preflights[0]]
    else:
        changed = evidence[9] if which == "last_run" else preflights[0]
        if which == "substitute":
            changed["session_id"] = "e" * 32
        else:
            changed["fixture"]["pressured_context_tokens"] += 1  # same valid midpoint
        changed["fixture_proof_digest"] = modules.receipts.fixture_proof_digest(changed["fixture"], changed["session_id"], HEAD)
    with pytest.raises(ValueError, match="preflight|unexpected session"):
        modules.receipts.evaluate(evidence, preflights, HEAD)


def test_fixture_proof_is_canonical_and_closed(modules, preflights):
    import hashlib

    row = preflights[0]
    digest = modules.receipts.fixture_proof_digest
    payload = {
        "proof_schema": "telemetry-v1-fixture-proof-v1", "receipt_schema": 2,
        "workload": "telemetry-v1", "session_id": row["session_id"], "head": HEAD, "fixture": row["fixture"],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert row["fixture_proof_digest"] == "fixture-v1:" + hashlib.sha256(canonical).hexdigest()
    assert digest(dict(reversed(list(row["fixture"].items()))), row["session_id"], HEAD) == row["fixture_proof_digest"]
    for key in ("messages", "row_id", "path", "content_hash", "attestation", "clock", "parity"):
        with pytest.raises(ValueError, match="wrong receipt fields"):
            digest({**row["fixture"], key: "private"}, row["session_id"], HEAD)


def test_bench_readme_commands_match_parser(modules):
    import re
    import shlex

    import bench

    readme = (BENCH / "README.md").read_text().split("### `telemetry-v1` qualification", 1)[1]
    commands = re.findall(r"```sh\n(.*?)\n```", readme, re.DOTALL)
    args = [shlex.split(command.replace("\\\n", "").split("bench.py ", 1)[1]) for command in commands]
    preflight = bench.parse_args(args[0])
    assert preflight.preflight_telemetry_v1 and preflight.replay_home
    assert preflight.receipt == [Path("$PREFLIGHT")]
    run = bench.parse_args([{"$STATE": "on", "$ORDER": "1"}.get(token, token) for token in args[1]])
    assert run.workload == "telemetry-v1" and run.preflight == [Path("$PREFLIGHT")]
    for invalid in ("--workload telemetry-v1", "--score-telemetry-pairs", "--session fresh", "--probe context",
                    "--telemetry off", "--pair-id pair", "--run-id run", "--sample-id sample", "--order 1",
                    "--output summary.json", "--receipt second.json", "--preflight other.json"):
        with pytest.raises(SystemExit) as exc:
            bench.parse_args([*args[0], *invalid.split()])
        assert exc.value.code == 2


@pytest.mark.parametrize("fault", ["gap", "snapshot", "accounting", "measurement"])
def test_preflight_measurement_failures_do_not_mutate(modules, tmp_path, monkeypatch, capsys, fault):
    from zeta.core.context import ContextAssembler
    from zeta.core.context_parts.pressure import CompactionPressure
    from zeta.core.session import SessionManager
    from zeta.core.store import ConversationStore

    home = tmp_path / "copy"
    opened = SessionManager(home).create(provider="ollama", model="bench-stub", cwd=home, auto_project=False)
    sid = opened.metadata.session_id
    opened.store.close()
    before = {p: p.read_bytes() for p in home.rglob("*") if p.is_file()}
    att = SimpleNamespace(version=1, run_id="1" * 32, allowed_session_ids=[sid], head=HEAD, worktree=tmp_path, home=home)
    work = modules.workload
    monkeypatch.setattr(work, "validate_replay_home", lambda **_: att)
    private = "/private/file PRIVATE provider payload and transcript text"

    def fail(*_a, **_kw):
        raise type("PrivateException", (RuntimeError,), {})(private)

    if fault == "gap":
        async def measure(*_a):
            return CompactionPressure(1, 2)

        monkeypatch.setattr(ContextAssembler, "measure_compaction_pressure", measure)
    elif fault == "snapshot":
        # test-contract: seam inject read failure during snapshot load
        monkeypatch.setattr(ConversationStore, "stream_rows", fail)
    elif fault == "accounting":
        # test-contract: seam inject failure inside production accounting
        monkeypatch.setattr(ContextAssembler, "_count", fail)
    else:
        monkeypatch.setattr(ContextAssembler, "measure_compaction_pressure", fail)
    args = SimpleNamespace(receipt=[tmp_path / "preflight.json"], session_id=sid, head=HEAD, tree=tmp_path)
    assert work.preflight(args) == 1
    raw = args.receipt[0].read_text()
    result = json.loads(raw)
    pair = ("fixture_select", "fixture_incompatible") if fault == "gap" else ("fixture_measure", "fixture_measure_failed")
    assert result["verdict"] == "failed" and (result["failure_step"], result["failure_code"]) == pair
    stderr = capsys.readouterr().err
    assert stderr == f"replay workload failed: {pair[0]} / {pair[1]}\n"
    assert all(s not in raw + stderr for s in (private, "PrivateException", str(tmp_path)))
    assert {p: p.read_bytes() for p in home.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("fault", ["ordinary", "head", "import", "session_symlink", "output_inside_home"])
def test_preflight_refuses_before_open(modules, tmp_path, monkeypatch, capsys, fault):
    from zeta.core.session import SessionManager

    home = tmp_path / "copy"
    sid, run_id = "1" * 32, "2" * 32
    session = home / "sessions" / sid
    session.mkdir(parents=True)
    if fault == "session_symlink":
        session.rmdir()
        session.symlink_to(tmp_path)
    if fault != "ordinary":
        att = home / ".replay-home-v1.json"
        att.write_text(json.dumps({"version": 1, "run_id": run_id, "allowed_session_ids": [sid]}))
        att.chmod(0o600)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_REPLAY_RUN_ID", run_id)

    def opened(*_a, **_kw):
        pytest.fail("preflight opened an unattested session")

    monkeypatch.setattr(SessionManager, "open", opened)
    tree = BENCH.parents[1]
    if fault == "import":
        tree = tmp_path / "foreign-tree"
        (tree / "src/zeta").mkdir(parents=True)
    path = (home if fault == "output_inside_home" else tmp_path) / "preflight.json"
    assert modules.workload.preflight(SimpleNamespace(receipt=[path], tree=tree, head=HEAD, session_id=sid)) == 1
    stderr = capsys.readouterr().err
    if fault == "output_inside_home":
        assert not path.exists() and stderr.endswith("publication / publication_failed\n")
    else:
        raw = path.read_text()
        result = json.loads(raw)
        assert (result["failure_step"], result["failure_code"]) == ("attestation", "attestation_refused")
        assert stderr.endswith("attestation / attestation_refused\n")
        assert str(tmp_path) not in raw
    assert str(tmp_path) not in stderr
