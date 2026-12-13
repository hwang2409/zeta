#!/usr/bin/env python3
"""Non-CI ZETA-501 receiver-child gate. Use --smoke to exercise the harness only."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import signal
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from array import array
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
VERSION = "zeta501-2d-r1"
SEED = 50102
MIB = 1 << 20
FULL_PAIRS = 10
BLOCK_SECONDS = 120
AUTHORITY = "127.0.0.1:4323"  # Production Host guard; TCP destination is ephemeral.
CANARY = b"sk-ant-api03-" + b"ZetaSyntheticGateCanary1234567890" * 3
SIZES = {
    "raw_proxy": 8 * MIB,
    "anthropic": 10_000_000,
    "codex": 20 * MIB + 65536,
    "streaming": 16 * MIB,
    "unbounded": 32 * MIB,
}


def fixture(name, *, smoke=False):
    """Freeze a synthetic body before measurement; split padding into bounded JSON scalars."""
    size = 4096 if smoke else SIZES[name]
    data = [b'{"safe":"gate-readable","image":']
    if name == "anthropic":
        data += [b'{"type":"base64","media_type":"image/png","data":"',
                 b'A' * (128 if smoke else size), b'"}']
        size = 4096 if smoke else size + 4096
    elif name == "codex":
        prefix = b'data:image/png;base64,'
        data += [b'"', prefix, b'A' * ((128 if smoke else 20 * MIB) - len(prefix)), b'"']
    else:
        data += [b'null']
    data += [b',"tools":', json.dumps(["\\\"é\n" * (8 if smoke else 4096)], ensure_ascii=False).encode(), b',"padding":[']
    tail = b'],"tail":"' + CANARY + b'"}'
    remaining = size - sum(map(len, data)) - len(tail)
    while remaining > MIB:
        data.extend((b'"', b'x' * (MIB - 3), b'",'))
        remaining -= MIB
    if remaining < 2:
        raise ValueError("fixture padding does not fit")
    data.extend((b'"', b'x' * (remaining - 2), b'"', tail))
    return b''.join(data)


def distribution(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[((len(ordered) - 1) * p + 50) // 100] for p in (50, 95, 99)} | {
        "count": len(ordered), "max": ordered[-1],
    }


def paired_stats(off, on):
    changes = [(b - a) / a * 100 for a, b in zip(off, on, strict=True)]
    rng = random.Random(SEED)
    samples = sorted(statistics.mean(rng.choices(changes, k=len(changes))) for _ in range(10_000))
    return {"count": len(changes), "regression_percent": statistics.mean(changes),
            "ci95_percent": [samples[249], samples[9749]], "seed": SEED, "resamples": len(samples)}


LATENCY_BUDGET = {"otlp": (1.0, 5.0), "health": (1.0, 5.0), "send_start": (1.0, 1.0)}


def score_pairs(pairs):
    metrics = {}
    for kind, budgets in LATENCY_BUDGET.items():
        for percentile, budget in zip(("p50", "p95"), budgets, strict=True):
            off, on = ([pair[mode]["latency_ns"][kind][percentile] for pair in pairs] for mode in ("off", "on"))
            scores = paired_stats(off, on)
            lower, upper = scores["ci95_percent"]
            outcome = ("pass" if scores["regression_percent"] <= budget and upper <= budget
                       else "fail" if lower > budget else "inconclusive")
            metrics[f"{kind}.{percentile}"] = scores | {"budget_percent": budget, "outcome": outcome}
    outcomes = {metric["outcome"] for metric in metrics.values()}
    outcome = "fail" if "fail" in outcomes else "inconclusive" if "inconclusive" in outcomes else "pass"
    return {"pairs": len(pairs), "outcome": outcome, "metrics": metrics}


def resources_ok(report, clients):
    provider, _, child = report["increment"]
    return (provider <= clients * 8 * MIB and child <= 16 * MIB
            and report["aggregate_increment"] <= (clients * 8 + 16) * MIB)


def record(kind, **fields):
    return {"schema": VERSION, "kind": kind, **fields}


def emit(file, kind, **fields):
    print(json.dumps(record(kind, **fields), separators=(",", ":")), file=file)


def now():
    return time.monotonic_ns()


async def heartbeat(samples):
    previous = now()
    while True:
        await asyncio.sleep(.001)
        stamp = now()
        samples.extend((stamp, stamp - previous))
        previous = stamp


async def serve(home, home_id, heart_path):
    import fcntl

    import uvicorn

    from zeta.telemetry.receiver import control
    from zeta.telemetry.receiver.app import create_app
    from zeta.telemetry.receiver.capture import CaptureServer
    from zeta.telemetry.receiver.process import open_receiver_lock

    class GateServer(uvicorn.Server):
        @contextmanager
        def capture_signals(self):
            # Uvicorn normally re-raises SIGTERM after lifespan exits. Keep
            # the benchmark observer alive long enough to flush heartbeat data.
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGTERM, self.handle_exit, signal.SIGTERM, None)
            try:
                yield
            finally:
                loop.remove_signal_handler(signal.SIGTERM)

    directory = home / "telemetry"
    directory.mkdir(mode=0o700, exist_ok=True)
    app = create_app(directory, home_id, capture_factory=lambda writer: CaptureServer(directory, writer, home=home))
    writer = app.state.writer
    original_control = writer._control

    def checkpoint(request):
        # Injected only through the private benchmark pipe; SQLite stays on its sole writer.
        if request.action == "gate_checkpoint":
            return writer._reclaim_pages()
        return original_control(request)

    writer._control = checkpoint
    pulses = array("Q")
    ticker = asyncio.create_task(heartbeat(pulses))
    with socket.create_server(("127.0.0.1", 0)) as listener, closing(os.fdopen(open_receiver_lock(directory), "rb")) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        server = GateServer(uvicorn.Config(app, access_log=False, log_level="warning", lifespan="on"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                if serving.done():
                    raise RuntimeError("receiver startup failed")
                await asyncio.sleep(.01)
            child = app.state.capture._worker.process
            print(listener.getsockname()[1], child.pid, flush=True)
            async def maintenance_commands():
                reader = asyncio.StreamReader()
                await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
                while command := await reader.readline():
                    if command != b"checkpoint\n":
                        raise RuntimeError("unknown benchmark maintenance command")
                    ok = await asyncio.to_thread(writer.capture_control, control.Request("gate_checkpoint"))
                    print("checkpoint-ok" if ok else "checkpoint-failed", flush=True)

            async with asyncio.TaskGroup() as tasks:
                maintenance = tasks.create_task(maintenance_commands())
                try:
                    await serving
                finally:
                    maintenance.cancel()
        finally:
            ticker.cancel()
            with heart_path.open("wb") as file:
                pulses.tofile(file)


@contextmanager
def receiver(home, home_id, log):
    import selectors

    heart_path = home / "heartbeats"
    child_env = {**os.environ, "ZETA_HOME": str(home)}
    proc = subprocess.Popen([sys.executable, __file__, "--receiver", str(home), home_id, str(heart_path)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=child_env)
    try:
        def reply():
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if not selector.select(timeout=20):
                    raise RuntimeError("receiver did not reply to benchmark pipe")
            return proc.stdout.readline().strip()

        def checkpoint():
            proc.stdin.write("checkpoint\n")
            proc.stdin.flush()
            if reply() != "checkpoint-ok":
                raise RuntimeError("writer warm-up checkpoint failed")

        port, child = map(int, reply().split())
        if child == proc.pid:
            raise RuntimeError("capture worker is not a separate process")
        yield port, (os.getpid(), proc.pid, child), heart_path, checkpoint
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise RuntimeError("receiver shutdown exceeded its hang guard") from None
        finally:
            proc.stdin.close()
            proc.stdout.close()
        if proc.returncode:
            raise RuntimeError(f"receiver exited with {proc.returncode}")


def batch(home_id, trace, version):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    request = ExportTraceServiceRequest()
    resource = request.resource_spans.add()
    for key, value in {"service.name": "zeta", "service.version": version, "zeta.home.id": home_id}.items():
        attr = resource.resource.attributes.add(key=key)
        attr.value.string_value = value
    scope = resource.scope_spans.add()
    scope.scope.name, scope.scope.version = "zeta", version
    start = time.time_ns()
    for i in range(1, 9):
        scope.spans.add(trace_id=trace, span_id=i.to_bytes(8, "big"), name="zeta.turn", kind=1,
                        start_time_unix_nano=start, end_time_unix_nano=start + 100)
    return request.SerializeToString()


async def http(port, path, scheduled, body=None):
    async with asyncio.timeout(5):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        connected = now()
        try:
            method = "GET" if body is None else "POST"
            writer.write(f"{method} {path} HTTP/1.1\r\nHost: {AUTHORITY}\r\nConnection: close\r\n".encode())
            if body is not None:
                writer.write(f"Content-Type: application/x-protobuf\r\nContent-Length: {len(body)}\r\n".encode())
            writer.write(b"\r\n" + (body or b""))
            await writer.drain()
            written = now()
            head = await reader.readuntil(b"\r\n\r\n")
            headers = now()
            payload = await reader.read()
            return {"scheduled_ns": scheduled, "connected_ns": connected, "written_ns": written,
                    "headers_ns": headers, "body_ns": now(), "status": int(head.split(b" ", 2)[1])}, payload
        finally:
            writer.close()
            await writer.wait_closed()


def rss(pids):
    if sys.platform == "linux":
        return [int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") for pid in pids]
    out = subprocess.check_output(["ps", "-o", "pid=,rss=", "-p", ",".join(map(str, pids))], text=True)
    samples = {int(pid): 1024 * int(kib) for pid, kib in map(str.split, out.splitlines())}
    return [samples[pid] for pid in pids]


async def measure_rss(pids, until, samples, *, smoke=False):
    target = now()
    cadence = 10_000_000 if smoke else 50_000_000
    while until is None or target < until:
        await asyncio.sleep(max(0, (target - now()) / 1e9))
        started = now()
        sizes = await asyncio.to_thread(rss, pids)
        samples.append(((started + now()) // 2, sizes))
        target = max(target + cadence, now())


@contextmanager
def capture_wire():
    from zeta.telemetry.capture_client import FrameType, _CancellableStream

    original = _CancellableStream.recv_frame
    frames = {}

    def observe(stream, **kwargs):
        kind, data = original(stream, **kwargs)
        stamp = now()
        if kind in (FrameType.ADMIT, FrameType.START, FrameType.COMPLETE, FrameType.REFUSE, FrameType.ERROR):
            frames.setdefault(threading.current_thread().name, {}).setdefault(kind.name, stamp)
        return kind, data

    with patch.object(_CancellableStream, "recv_frame", observe):
        yield frames


def begin(recorder, owner, name, body, *, socket_path=None):
    from zeta.telemetry.capture_client import BytesBodyRef, CaptureFacts

    lease = BytesBodyRef(body)
    facts = CaptureFacts("POST", "messages", "application/json", "v2", len(body), "session", 0, name)
    return recorder.begin_final_body(owner, name, lease, facts, socket_path=socket_path), lease


def content_receipt(home, owner, name, handle, lease, size, timeout, *, capacity_ok=False):
    from zeta.telemetry.lexical import REDACTED_SECRET
    from zeta.telemetry.receiver import reader

    result = handle.wait(timeout)
    receipt = {"attempt": name, "status": result.status, "reads": lease.read_passes, "read_bytes": lease.total_bytes_read,
               "generation": result.receiver_generation, "released": lease.released}
    if result.status == "available":
        status, manifest = reader.attempt_manifest(home, owner, name)
        readback = reader.observation_content(home, owner, name, "provider_attempt", 0)
        fields = {key: value for _, key, value in readback.content[1]} if readback.status == "available" else {}
        receipt["verified"] = (status == "available" and manifest is not None and manifest.representation_version == 2
                               and fields.get("safe") == "gate-readable" and fields.get("tail") == REDACTED_SECRET
                               and lease.released and lease.read_passes == 2 and lease.total_bytes_read == size * 2)
    else:
        receipt["verified"] = capacity_ok and result.status == "capacity_refused" and lease.released
    return receipt


def memory_receipt(memory, cutoff, terminal, *, smoke=False):
    baseline = [sizes for stamp, sizes in memory if cutoff - 10_000_000_000 <= stamp < cutoff]
    active = [sizes for stamp, sizes in memory if cutoff <= stamp <= terminal]
    if smoke and not active:
        # A miniature capture can complete between RSS samples. Smoke only checks plumbing.
        active = [sizes for stamp, sizes in memory if stamp >= cutoff]
    if not baseline or not active:
        raise RuntimeError("missing RSS baseline or active samples")
    absolute = [statistics.median(col) for col in zip(*baseline, strict=True)]
    peak = list(map(max, zip(*active, strict=True)))
    increments = [max(0, a - b) for a, b in zip(peak, absolute, strict=True)]
    simultaneous = max(map(sum, active))
    aggregate = max(0, simultaneous - sum(absolute))
    return {"baseline": absolute, "peak": peak, "increment": increments,
            "aggregate_baseline": sum(absolute), "aggregate_peak": simultaneous,
            "aggregate_increment": aggregate, "baseline_samples": len(baseline), "active_samples": len(active)}


def snapshot(home):
    path = home / "telemetry" / "telemetry.sqlite3"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return (db.execute("SELECT committed_sequence FROM viewer_meta").fetchone()[0],
                set(db.execute("SELECT trace_id, span_id FROM spans")),
                set(db.execute("SELECT source_session_id,source_incarnation_id,attempt_id,terminal_status FROM content_attempts")))


def observations(health):
    return {(row["kind"], row["outcome"], row["reason"]): row["count"]
            for row in health["health"]["receiver"]["observations"]}


async def health_status(port):
    sample, body = await http(port, "/health", now())
    if sample["status"] != 200:
        raise RuntimeError("receiver /health failed")
    return json.loads(body)


async def quiescent(port):
    async with asyncio.timeout(5):
        while True:
            health = await health_status(port)
            if health["capture"]["active_streams"] == health["health"]["receiver"]["queue_depth"] == 0:
                return health
            await asyncio.sleep(.025)


async def block(port, pids, home, home_id, recorder, owner, bodies, label, seconds, smoke, raw, wire):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceResponse,
    )

    version = importlib.metadata.version("zeta")
    previous = await quiescent(port)
    if previous["capture"]["selected_mode"] != "receiver_child":
        raise RuntimeError("wrong live capture mode")
    seq_before, spans_before, attempts_before = await asyncio.to_thread(snapshot, home)
    metrics = {key: [] for key in ("otlp", "health", "send_start")}
    rows, offered, accepted, memory = [], set(), set(), []
    capture_window, captures = [], []
    start = now() + 30_000_000
    end = start + int(seconds * 1e9)

    async def traffic(kind):
        for i in range(int(seconds * 40)):
            target = start + i * 25_000_000
            await asyncio.sleep(max(0, (target - now()) / 1e9))
            trace = hashlib.blake2b(f"{label}-{i}".encode(), digest_size=16).digest()
            if kind == "otlp":
                offered.add(trace)
                sample, response = await http(port, "/v1/traces", target, batch(home_id, trace, version))
                if sample["status"] == 200 and not ExportTraceServiceResponse.FromString(response).partial_success.rejected_spans:
                    accepted.add(trace)
            else:
                sample, _ = await http(port, "/health", target)
            rows.append((kind, sample | {"ordinal": i, "trace": trace.hex() if kind == "otlp" else None}))
            metrics[kind].append(sample["headers_ns"] - target)

    async def probes():
        count = 12 if smoke else 1000
        for i in range(count):
            target = start + (end - start) * i // count
            await asyncio.sleep(max(0, (target - now()) / 1e9))
            name = f"{label}-probe-{i}"
            before = now()
            # Use the same unavailable socket in both blocks so probes do not take either raw slot.
            handle, _ = begin(recorder, owner, name, json.dumps({"probe": i}).encode(),
                              socket_path=home / "no-receiver.sock")
            sent = now()
            metrics["send_start"].append(sent - target)
            rows.append(("send_start", {"ordinal": i, "scheduled_ns": target, "started_ns": before, "send_ns": sent}))
            if (await asyncio.to_thread(handle.wait, 2)).status != "receiver_unavailable":
                raise RuntimeError("send probe was not isolated")

    async def contend():
        if label.endswith("-off"):
            return
        await asyncio.sleep(max(0, (start - now()) / 1e9 + (.1 if smoke else 10)))
        handles = []
        for name in ("codex", "streaming"):
            body = bodies[name]
            attempt = f"{name}-{label}"
            before = now()
            handle, lease = begin(recorder, owner, attempt, body)
            handles.append((attempt, len(body), handle, lease, before))
        try:
            # This is only a hang guard; time-to-available is not a percentile or admission gate.
            timeout = max(.1, (end - now()) / 1e9 - (.1 if smoke else 10))
            await asyncio.gather(*(asyncio.to_thread(handle.wait, timeout) for _, _, handle, _, _ in handles))
        finally:
            for _, _, handle, _, _ in handles:
                if not handle.done:
                    handle.cancel()
        return handles

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(traffic("otlp"))
            group.create_task(traffic("health"))
            group.create_task(probes())
            group.create_task(measure_rss(pids, end, memory, smoke=smoke))
            contention = group.create_task(contend())
        await asyncio.sleep(max(0, (end - now()) / 1e9))
    finally:
        for kind, sample in rows:
            emit(raw, kind, block=label, **sample)
        for stamp, sizes in memory:
            emit(raw, "rss", block=label, monotonic_ns=stamp, bytes=sizes)
        raw.flush()
    current = await quiescent(port)
    for attempt, size, handle, lease, before in contention.result() or ():
        receipt = await asyncio.to_thread(content_receipt, home, owner, attempt, handle, lease, size, 0)
        frames = wire.pop(f"zeta-capture-{attempt[:16]}", {})
        admitted, terminal = frames.get("ADMIT"), frames.get("COMPLETE")
        receipt.update(begin_ns=before, frames_ns=frames, admission_ns=admitted, terminal_ns=terminal,
                       admission_latency_ns=None if admitted is None else admitted - before,
                       time_to_available_ns=None if terminal is None else terminal - before)
        captures.append(receipt)
        emit(raw, "capture", block=label, **receipt)
    overlap = False
    if len(captures) == 2 and all(row["admission_ns"] and row["terminal_ns"] for row in captures):
        admissions = [row["admission_ns"] for row in captures]
        terminals = [row["terminal_ns"] for row in captures]
        capture_window[:] = [min(admissions), max(terminals)]
        overlap = max(admissions) < min(terminals)
    seq_after, spans_after, attempts_after = await asyncio.to_thread(snapshot, home)
    committed = spans_after - spans_before
    before_counts, after_counts = observations(previous), observations(current)
    delta = {key: count - before_counts.get(key, 0) for key, count in after_counts.items()}
    req_count = delta.pop(("otlp_request", "accepted", "ok"), 0)
    span_count = delta.pop(("span", "accepted", "ok"), 0)
    reconcile = {
        "submitted_batches": len(offered), "http_accepted_batches": len(accepted), "receiver_accepted_batches": req_count,
        "committed_batches": len({trace for trace, _ in committed}), "submitted_spans": 8 * len(offered),
        "accepted_spans": 8 * len(accepted), "projected_spans": span_count, "committed_spans": len(committed),
        "sequence": [seq_before, seq_after], "capture_attempts": sorted(attempts_after - attempts_before),
        "attempts_exact": attempts_before <= attempts_after and attempts_after - attempts_before == {
            (owner.source_session_id, owner.source_incarnation_id, row["attempt"], "available") for row in captures
        },
        "zero_loss": (offered == accepted and len(offered) == req_count and len(committed) == span_count == 8 * len(offered)
                      and committed == {(trace, i.to_bytes(8, "big")) for trace in offered for i in range(1, 9)}
                      and spans_before <= spans_after and not any(delta.values()) and seq_after > seq_before),
    }
    cutoff = capture_window[0] if capture_window else start + int((.1 if smoke else 10) * 1e9)
    memory_stats = memory_receipt(memory, cutoff, capture_window[-1] if capture_window else end, smoke=smoke)
    result = {
        "label": label, "window_ns": [start, end], "capture_window_ns": capture_window, "pids": pids,
        "rss": memory_stats, "reconciliation": reconcile, "overlap": overlap,
        "admission_ok": overlap and all(0 <= row["admission_latency_ns"] <= 250_000_000 for row in captures),
        "resource_ok": resources_ok(memory_stats, 2),
        "captures": captures, "latency_ns": {key: distribution(values) for key, values in metrics.items()},
        "child_replaced": current["capture"]["worker_restart_count"] != previous["capture"]["worker_restart_count"],
        "all_http_ok": all(row["status"] == 200 for metric, row in rows if metric != "send_start"),
        "counts_ok": len(metrics["otlp"]) == len(metrics["health"]) == int(seconds * 40)
                     and len(metrics["send_start"]) == (12 if smoke else 1000),
        "workload_overrun": any(row["body_ns"] > end for metric, row in rows if metric != "send_start"),
    }
    emit(raw, "block", **result)
    return result


async def standalone(home, pids, port, recorder, owner, wire, name, body, smoke, raw, index):
    memory = []
    sampler = asyncio.create_task(measure_rss(pids, None, memory, smoke=smoke))
    begin_ns = None
    try:
        await asyncio.sleep(.1 if smoke else 10)
        begin_ns = now()
        handle, lease = begin(recorder, owner, name, body)
        try:
            await asyncio.to_thread(handle.wait, 110)
        finally:
            if not handle.done:
                handle.cancel()
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
        for stamp, sizes in memory:
            emit(raw, "rss", pair=index, fixture=name, monotonic_ns=stamp, bytes=sizes)
    receipt = await asyncio.to_thread(content_receipt, home, owner, name, handle, lease, len(body), 0,
                                      capacity_ok=name == "unbounded")
    frames = wire.pop(f"zeta-capture-{name[:16]}", {})
    admitted = frames.get("ADMIT")
    terminal = frames.get("COMPLETE") or frames.get("REFUSE") or frames.get("ERROR")
    receipt.update(begin_ns=begin_ns, frames_ns=frames, terminal_ns=terminal,
                   admission_latency_ns=None if admitted is None else admitted - begin_ns,
                   time_to_available_ns=None if receipt["status"] != "available" or terminal is None else terminal - begin_ns)
    # A very short smoke transform or true capacity refusal can fit between two RSS samples.
    if not smoke and receipt["status"] == "available" and admitted and terminal:
        receipt["rss"] = memory_receipt(memory, admitted, terminal)
    await quiescent(port)
    emit(raw, "fixture_receipt", pair=index, **receipt)
    if not receipt["verified"] or (not smoke and receipt["status"] == "available" and (
            not receipt.get("rss") or not resources_ok(receipt["rss"], 1)
            or not 0 <= receipt["admission_latency_ns"] <= 250_000_000)):
        raise RuntimeError(f"standalone fixture failed: {name}")


def no_canary(path):
    with path.open("rb") as file:
        tail = b""
        while data := file.read(MIB):
            joined = tail + data
            if CANARY in joined:
                return False
            tail = joined[-len(CANARY):]
    return True


async def pair(index, duration, smoke, run, raw, log):
    from zeta.session_incarnation import create_incarnation, current_owner
    from zeta.telemetry.recorder import ObservationRecorder

    with tempfile.TemporaryDirectory(prefix="zgate-", dir="/tmp") as path:
        home = Path(path)
        root = home / "sessions" / "session"
        root.mkdir(parents=True)
        create_incarnation(root)
        owner = current_owner(home, "session")
        recorder = ObservationRecorder.capture(home, "session")
        if owner is None or recorder is None:
            raise RuntimeError("synthetic owner was not created")
        home_id = uuid.uuid4().hex
        bodies = {name: fixture(name, smoke=smoke) for name in SIZES}
        emit(raw, "fixtures", pair=index, fixtures={name: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                                                   for name, body in bodies.items()})
        provider = array("Q")
        ticker = asyncio.create_task(heartbeat(provider))
        try:
            with capture_wire() as wire, receiver(home, home_id, log) as (port, pids, heart_path, checkpoint):
                version = importlib.metadata.version("zeta")
                for _ in range(3 if smoke else 100):
                    await health_status(port)
                    sample, _ = await http(port, "/v1/traces", now(), batch(home_id, uuid.uuid4().bytes, version))
                    if sample["status"] != 200:
                        raise RuntimeError("warm-up ingest failed")
                handle, lease = begin(recorder, owner, "warmup", fixture("raw_proxy", smoke=True))
                receipt = await asyncio.to_thread(content_receipt, home, owner, "warmup", handle, lease, 4096, 10)
                if not receipt["verified"]:
                    raise RuntimeError(f"warm-up capture failed: {receipt}")
                await quiescent(port)
                await asyncio.to_thread(checkpoint)
                await quiescent(port)
                emit(raw, "warmup", pair=index, checkpointed=True)
                order = ("off", "on") if index % 2 == 0 else ("on", "off")
                reports = {mode: await block(port, pids, home, home_id, recorder, owner, bodies,
                                             f"{run}-{index}-{mode}", duration, smoke, raw, wire) for mode in order}
                for name in ("raw_proxy", "anthropic", "unbounded"):
                    await standalone(home, pids, port, recorder, owner, wire, name, bodies[name], smoke, raw, index)
        finally:
            ticker.cancel()
        receiver_samples = array("Q")
        with heart_path.open("rb") as file:
            receiver_samples.frombytes(file.read())
        for role, samples in (("provider", provider), ("receiver", receiver_samples)):
            for report in reports.values():
                begin_ns, end_ns = report["window_ns"]
                window = report["capture_window_ns"]
                gaps, active = [], []
                for stamp, gap in zip(samples[::2], samples[1::2], strict=True):
                    if begin_ns <= stamp <= end_ns:
                        gaps.append(gap)
                        emit(raw, "heartbeat", block=report["label"], role=role, monotonic_ns=stamp, gap_ns=gap)
                        if window and window[0] <= stamp - gap and stamp <= window[-1]:
                            active.append(gap)
                report.setdefault("heartbeat", {})[role] = distribution(gaps)
                if active:
                    report.setdefault("capture_heartbeat", {})[role] = distribution(active)
        on, off = reports["on"], reports["off"]
        on["attributable_heartbeat"] = {
            role: on.get("capture_heartbeat", {}).get(role, {}).get("max", 0)
            for role in ("provider", "receiver")
            if on.get("capture_heartbeat", {}).get(role, {}).get("max", 0) > off["heartbeat"][role]["max"]
        }
        emit(raw, "pair_result", pair=index, reports=reports)
        if not all(no_canary(file) for file in (home / "telemetry").iterdir() if file.is_file()):
            raise RuntimeError("stored synthetic canary was found")
        if (home / "telemetry" / "capture-v2.sock").exists():
            raise RuntimeError("capture socket survived receiver shutdown")
        return reports


def run_pair(index, duration, smoke, run, raw, log):
    raw.flush()
    log.flush()
    with tempfile.TemporaryDirectory(prefix="zgate-receipt-", dir="/tmp") as work:
        result = Path(work) / "result.json"
        completed = subprocess.run(
            [sys.executable, __file__, "--provider", str(index), str(duration), str(int(smoke)), run, str(result)],
            stdout=raw, stderr=log, check=False,
        )
        if completed.returncode:
            raise RuntimeError(f"pair {index} provider exited with {completed.returncode}; see log")
        return json.loads(result.read_text())


@contextmanager
def bench_lock():
    import fcntl

    lock = Path.home() / ".zeta/scratch/perf/bench.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield str(lock)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=FULL_PAIRS)
    parser.add_argument("--block-seconds", type=int, default=BLOCK_SECONDS)
    parser.add_argument("--smoke", action="store_true", help="one two-second pair with miniature fixtures; not qualification")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL path; also writes .summary.json and .log")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.output.with_suffix(".summary.json")
    log_path = args.output.with_suffix(".log")
    if len({args.output, summary_path, log_path}) != 3 or any(p.exists() for p in (args.output, summary_path, log_path)):
        parser.error("output paths must be distinct and must not exist")
    run = uuid.uuid4().hex[:16]
    summary = record("summary", run=run, qualification="not-qualified", pairs=[], passed_smoke=False)
    with args.output.open("x") as raw, log_path.open("x") as log, summary_path.open("x") as output:
        try:
            import zeta

            metadata = {"head": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
                        "status": git("status", "--porcelain"), "import_path": zeta.__file__,
                        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
                        "platform": platform.platform(), "python": platform.python_version(),
                        "cpus": os.cpu_count(), "load": os.getloadavg(), "wall_ns": time.time_ns(),
                        "monotonic_ns": now(), "smoke": args.smoke, "selected_mode": "receiver_child",
                        "requested_pairs": args.pairs, "requested_block_seconds": args.block_seconds,
                        "argv": sys.argv[1:], "machine": platform.machine(), "os_build": platform.version(),
                        "tmp_free_bytes": shutil.disk_usage("/tmp").free,
                        "output_free_bytes": shutil.disk_usage(args.output.parent).free}
            summary.update(metadata)
            emit(raw, "run", **metadata, run=run)
            if not Path(zeta.__file__).is_relative_to(ROOT / "src"):
                raise RuntimeError("zeta must import from this worktree")
            if not args.smoke:
                raise RuntimeError("full qualification is unavailable at this implementation checkpoint")
            with bench_lock() as lock:
                emit(raw, "preflight", lock=lock, smoke=True, quietness_scored=False)
                reports = run_pair(0, 2, True, run, raw, log)
            summary["diagnostic_scores"] = score_pairs([reports])
            summary["pairs"].append(reports)
            summary["passed_smoke"] = all(row["reconciliation"]["zero_loss"] and row["reconciliation"]["attempts_exact"]
                                           and row["all_http_ok"] and not row["child_replaced"] for row in reports.values()) and (
                len(reports["on"]["captures"]) == 2 and all(row["verified"] for row in reports["on"]["captures"]))
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve failed-run artifacts
            summary["error"] = str(exc)
            traceback.print_exc(file=log)
            emit(raw, "error", name=type(exc).__name__, detail=str(exc))
        finally:
            raw.flush()
            log.flush()
            if not all(no_canary(path) for path in (args.output, log_path)):
                summary["passed_smoke"] = False
                summary["error"] = "synthetic canary found"
            json.dump(summary, output, indent=2)
            output.write("\n")
            for file in (raw, output, log):
                file.flush()
                os.fsync(file.fileno())
                os.fchmod(file.fileno(), 0o444)
    if not args.smoke:
        print(f"qualification unavailable; {summary_path}")
        return 1
    print(f"smoke {'passed' if summary['passed_smoke'] else 'failed'}; not qualification; {summary_path}")
    return 0 if summary["passed_smoke"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--receiver"]:
        asyncio.run(serve(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])))
    elif sys.argv[1:2] == ["--provider"]:
        _, _, index, duration, smoke, run, result = sys.argv
        reports = asyncio.run(pair(int(index), int(duration), bool(int(smoke)), run, sys.stdout, sys.stderr))
        Path(result).write_text(json.dumps(reports))
    else:
        raise SystemExit(main())
