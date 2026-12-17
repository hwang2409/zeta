"""Synthetic telemetry-v1 evidence: no retained home, live port, or wall-time gate."""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.owned import hang_guard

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
                retained.update(schema_version=11, volume_7d=collecting_volume())
                retained["end"]["db_bytes"] = retained["peak"]["db_bytes"] = retained["net"]["db_bytes"] = 1
                health["peak"]["queue_depth"] = 1
            row.update(
                verdict="passed", reason=None, attestation={"version": 1, "run_id": f"{1000 + run:032x}",
                    "allowed_digest": r.digest([args.session_id]), "isolated": True},
                scale={"start": start, "end": {**start, "markers": start["markers"] + 1, "budget": 8192}, "pinned_budget": 8192},
                settings={key: r.endpoint(state) for key in ("home", "production")},
                transport={"requests": 12, "terminals": 12, "frames": r.FRAMES.copy(), "unexpected": 0},
                samples={key: [[100.0, 1.5] for _ in range(count)] for key, count in r.SAMPLE_COUNTS.items()},
                watchdog={"count": 0, "max_ms": 0}, parity={"inputs": values, "input_digest": r.digest(values), "digest": r.digest("fixture")},
                processes={"tui": 0, "receiver": 0 if state == "on" else None, "idle": True, "clean": True},
                health=health, retained=retained,
            )
            rows.append(row)
    return rows


def test_exact_alternation_and_raw_nearest_rank_threshold(modules, evidence):
    result = modules.receipts.evaluate(evidence, HEAD)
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
    boundary = modules.receipts.evaluate(evidence, HEAD)
    assert boundary["timings"]["on"]["provider_send"]["p50_ms"] == 101
    assert boundary["timings"]["on"]["provider_send"]["p95_ms"] == 101
    assert boundary["verdict"] == "passed"
    on[94][0] = 101.001
    assert modules.receipts.evaluate(evidence, HEAD)["verdict"] == "failed"


@pytest.mark.parametrize(("field", "change", "message"), [
    ("version", 2, "wrong receipt version"),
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
    ("session_id", "c" * 32, "expected two sessions"),
    ("health.loss.unknown", 1, "telemetry loss"),
    ("health.peak.queue_depth", 65, "queue bound exceeded"),
    ("health.peak.reservations", 100, "off run has receiver evidence"),
    ("watchdog.count", 1, "TUI watchdog stall"),
    ("processes.clean", False, "nonterminal process"),
])
def test_invalid_evidence_cannot_qualify(modules, evidence, field, change, message):
    leaf = evidence[0]
    *parents, key = field.split(".")
    for parent in parents:
        leaf = leaf[parent]
    leaf[key] = change
    with pytest.raises(ValueError, match=message):
        modules.receipts.evaluate(evidence, HEAD)


def test_exact_20_fresh_receipts_can_qualify(modules, evidence, tmp_path):
    paths = [Path(row["paths"]["terminal"]) for row in evidence]
    for path, row in zip(paths, evidence, strict=True):
        path.write_text(json.dumps(row))
    output = tmp_path / "summary.json"
    modules.receipts.score(paths, output, HEAD)
    summary = json.loads(output.read_text())
    assert summary["verdict"] == "passed", summary["reason"]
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
def test_fresh_projection_cannot_forge_coverage_or_schema(modules, evidence, field, value, error):
    projection = evidence[1]["retained"]["volume_7d"]
    *parents, key = field
    for parent in parents:
        projection = projection[parent]
    projection[key] = value
    with pytest.raises(ValueError, match=error):
        modules.receipts.evaluate(evidence, HEAD)


def test_missing_on_schema_cannot_qualify(modules, evidence):
    del evidence[1]["retained"]["schema_version"]
    with pytest.raises(ValueError, match="wrong receipt fields"):
        modules.receipts.evaluate(evidence, HEAD)


@pytest.mark.parametrize(("index", "field", "value", "error"), [
    (1, "schema_version", None, "receiver schema is not v11"),
    (1, "schema_version", 10, "receiver schema is not v11"),
    (1, "schema_version", 11.0, "receiver schema is not v11"),
    (1, "volume_7d", {"state": "collecting", "covered_days": 0}, "wrong v11 volume fields"),
    (0, "schema_version", 11, "off run has receiver evidence"),
    (0, "volume_7d", {}, "off run has receiver evidence"),
])
def test_wrong_off_or_on_evidence_cannot_qualify(modules, evidence, index, field, value, error):
    evidence[index]["retained"][field] = value
    with pytest.raises(ValueError, match=error):
        modules.receipts.evaluate(evidence, HEAD)


@pytest.mark.platform
@pytest.mark.parametrize("artifact", ["receipt", "summary"])
def test_signal_after_rename_cannot_leave_passing_artifact(modules, evidence, tmp_path, monkeypatch, artifact):
    work = modules.workload
    if artifact == "receipt":
        row = evidence[0]
        path = Path(row["paths"]["terminal"])
        args = SimpleNamespace(receipt=[path], output=tmp_path / "summary.json", head=HEAD,
                               tree=tmp_path, telemetry="off", **{k: row[k] for k in ("run_id", "pair_id", "sample_id", "order", "session_id")})
        att = SimpleNamespace(version=1, run_id=row["attestation"]["run_id"],
                              allowed_session_ids=[args.session_id], head=HEAD, worktree=tmp_path, home=tmp_path)
        monkeypatch.setattr(work, "validate_replay_home", lambda **_kwargs: att)
        # test-contract: seam supply synthetic completed measurements without a replay
        monkeypatch.setattr(work, "_run_production", lambda _att, receipt, _tui: receipt.update(row))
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
            return modules.receipts.score(paths, path, HEAD)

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


def test_pair_positions_are_executed_in_order(modules, evidence):
    first, second = evidence[:2]
    first["order"], second["order"] = second["order"], first["order"]
    first["clock"], second["clock"] = second["clock"], first["clock"]
    with pytest.raises(ValueError, match="nonalternating pair order"):
        modules.receipts.evaluate(evidence, HEAD)


def test_scorer_cli_uses_only_receipts_and_no_home(evidence, tmp_path):
    code = """
import os, sys
from pathlib import Path
script, prefix, head, output, *paths = sys.argv[1:]
sys.path.insert(0, str(Path(script).parent))
def audit(event, args):
    if event == 'import' and (args[0] in ('zeta', 'sandbox', 'replay_workload', 'replay_receiver')):
        raise AssertionError('imported production or copier')
    if event == 'open' and isinstance(args[0], (str, bytes)) and os.fsdecode(args[0]).startswith(prefix):
        raise AssertionError('opened home')
sys.addaudithook(audit)
import bench
sys.exit(bench.main(['--score-telemetry-pairs', '--head', head, '--output', output,
                     *(value for p in paths for value in ('--receipt', p))]))
"""
    paths = [Path(row["paths"]["terminal"]) for row in evidence]
    for path, row in zip(paths, evidence, strict=True):
        path.write_text(json.dumps(row))
    output = tmp_path / "summary.json"
    source = tmp_path / "do-not-open"
    env = {**os.environ, "ZETA_HOME": str(source)}
    argv = [sys.executable, "-c", code, str(BENCH / "bench.py"), str(source), HEAD, str(output), *map(str, paths)]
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
        return {"verdict": "failed", "reason": "interrupted"}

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
                assert json.loads(final.read_text()) == {"verdict": "failed", "reason": "interrupted"}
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


@pytest.mark.parametrize(("exception", "reason"), [(TimeoutError, "timeout"), (RuntimeError, "settings"), (None, "interrupted")])
def test_catchable_failure_publishes_terminal_receipt(modules, tmp_path, monkeypatch, exception, reason):
    work = modules.workload
    args = SimpleNamespace(receipt=[tmp_path / "out.json"], output=tmp_path / "summary.json", run_id="1" * 32,
                           pair_id="2" * 32, sample_id="3" * 32, order=1, session_id="0" * 32, telemetry="on", head=HEAD, tree=tmp_path)
    att = SimpleNamespace(version=1, run_id="4" * 32, allowed_session_ids=[args.session_id], head=HEAD, worktree=tmp_path)
    monkeypatch.setattr(work, "validate_replay_home", lambda **_kwargs: att)

    def failed(*args):
        args[1]["reason"] = "settings"
        if exception is not None:
            raise exception("PRIVATE source transcript")
        signal.raise_signal(signal.SIGTERM)

    # test-contract: seam inject faults without opening the retained workload
    monkeypatch.setattr(work, "_run_production", failed)
    assert work.run(args, [], None) == 1
    raw = args.receipt[0].read_text()
    receipt = json.loads(raw)
    assert receipt["verdict"] == "failed"
    assert receipt["reason"] == reason
    assert receipt.keys() == set(modules.receipts.FIELDS)
    assert "PRIVATE source transcript" not in raw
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
    assert json.loads(args.receipt[0].read_text())["reason"] == "attestation"
    assert not list(home.iterdir())


def test_fixed_order_turns_and_probes_without_wall_clock(modules, monkeypatch):
    work = modules.workload
    sent, turns, probes = [], [], []
    stub = SimpleNamespace(requests=[], completions=[])
    monkeypatch.setattr(work, "load1", lambda: 1)
    monkeypatch.setattr(work, "time", SimpleNamespace(perf_counter_ns=lambda: 100, monotonic=lambda: 0))

    def write(_fd, data):
        if data == b"\r":
            turns.append(sent[-1])
            stub.requests.append(200)
            if turns[-1] != b"bench stream":
                stub.completions.append(300)
        else:
            sent.append(data)

    monkeypatch.setattr(work, "os", SimpleNamespace(write=write))

    class Driver:
        exit_code = None
        master = 123
        output = work.PROMPT

        def quiet(self, *_args, **_kwargs):
            return 1

        def keys(self, count, *, gap, raw):
            probes.append((count, gap, raw, len(stub.completions)))
            stub.completions.append(300)
            return {"raw": [{"first_byte_ms": 1, "render_ms": 2, "load": 1} for _ in range(count)]}

        def clear_composer(self):
            sent.append(b"clear")

        def read(self, _timeout):
            self.exit_code = 0

    samples = work.drive_tui(Driver(), stub)
    assert turns == [b"bench ready", *(f"bench turn {n:02d}".encode() for n in range(10)), b"bench stream"]
    assert probes == [(30, 0.1, True, 11)]
    assert sent[-2:] == [b"clear", b"\x04"]
    assert {k: len(v) for k, v in samples.items()} == modules.receipts.SAMPLE_COUNTS
    assert list(work.eviction_messages()) == [
        (role, f"slice8 eviction {role} {i:02d}: " + "word " * 400)
        for i in range(20) for role in ("user", "assistant")
    ]


def test_production_eviction_parity_on_independent_synthetic_sessions(modules, tmp_path):
    from zeta.core.session import SessionManager

    runs = []
    for state in ("off", "on"):
        home = tmp_path / state
        manager = SessionManager(home)
        opened = manager.create(provider="ollama", model="bench-stub", cwd=home, auto_project=False)
        sid = opened.metadata.session_id
        opened.store.close()
        scale, parity = modules.workload._evict(home, sid)
        assert scale["start"]["markers"] == 0
        assert scale["end"]["markers"] == 1
        assert scale["end"]["budget"] == 8192
        assert "slice8 eviction" not in json.dumps(parity)
        runs.append(parity)
    assert runs[0] == runs[1]


def test_signal_during_staging_cannot_publish_a_pass(modules, tmp_path, monkeypatch):
    work, primitives = modules.workload, modules.primitives
    args = SimpleNamespace(
        receipt=[tmp_path / "result.json"], output=tmp_path / "summary.json", run_id="3" * 32,
        sample_id="4" * 32, pair_id="5" * 32, order=1, session_id="0" * 32, telemetry="off", head=HEAD, tree=tmp_path,
    )
    att = SimpleNamespace(version=1, run_id="1" * 32, allowed_session_ids=[args.session_id], head=HEAD, worktree=tmp_path)
    monkeypatch.setattr(work, "validate_replay_home", lambda **_: att)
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
    assert terminal["reason"] == "interrupted"
    assert not Path(terminal["paths"]["raw"]).exists()
