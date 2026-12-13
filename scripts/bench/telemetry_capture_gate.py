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
import signal
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from array import array
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = "zeta501-2d-r1"
SEED = 50102
MIB = 1 << 20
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
        data += [b'"', b'A' * (128 if smoke else size), b'"']
        size = sum(map(len, data)) + 4096 if smoke else size + 4096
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
    directory.mkdir(mode=0o700)
    app = create_app(directory, home_id, capture_factory=lambda writer: CaptureServer(directory, writer, home=home))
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
            await serving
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
                            stdout=subprocess.PIPE, stderr=log, text=True, env=child_env)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            if not selector.select(timeout=20):
                raise RuntimeError("receiver did not become ready")
        port, child = map(int, proc.stdout.readline().split())
        if child == proc.pid:
            raise RuntimeError("capture worker is not a separate process")
        yield port, (os.getpid(), proc.pid, child), heart_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise RuntimeError("receiver shutdown exceeded its hang guard") from None
        finally:
            proc.stdout.close()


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


async def measure_rss(pids, until, samples):
    target = now()
    while target < until:
        await asyncio.sleep(max(0, (target - now()) / 1e9))
        samples.append((now(), await asyncio.to_thread(rss, pids)))
        target += 50_000_000


def begin(recorder, owner, name, body, *, socket_path=None):
    from zeta.telemetry.capture_client import BytesBodyRef, CaptureFacts

    lease = BytesBodyRef(body)
    facts = CaptureFacts("POST", "messages", "application/json", "v2", len(body), "session", 0, name)
    return recorder.begin_final_body(owner, name, lease, facts, socket_path=socket_path), lease


def content_receipt(home, owner, name, handle, lease, size, timeout, *, capacity_ok=False):
    from zeta.telemetry.lexical import REDACTED_SECRET
    from zeta.telemetry.receiver import reader

    result = handle.wait(timeout)
    receipt = {"attempt": name, "status": result.status, "reads": lease.read_passes, "read_bytes": lease.total_bytes_read}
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


def snapshot(home):
    path = home / "telemetry" / "telemetry.sqlite3"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return (db.execute("SELECT committed_sequence FROM viewer_meta").fetchone()[0],
                set(db.execute("SELECT trace_id, span_id FROM spans")),
                db.execute("SELECT count(*) FROM content_attempts").fetchone()[0])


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


async def block(port, pids, home, home_id, recorder, owner, bodies, label, seconds, smoke, raw):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceResponse,
    )

    version = importlib.metadata.version("zeta")
    previous = await quiescent(port)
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
            await asyncio.to_thread(handle.wait, 2)

    async def contend():
        if label.endswith("-off"):
            return
        await asyncio.sleep(max(0, (start - now()) / 1e9 + (.1 if smoke else 10)))
        handles = [(name, len(body), *begin(recorder, owner, f"{label}-{name}", body))
                   for name, body in bodies.items() if name in ("codex", "streaming")]
        capture_window.append(now())
        try:
            timeout = 1.5 if smoke else 100
            outcomes = await asyncio.gather(*(asyncio.to_thread(handle.wait, timeout) for _, _, handle, _ in handles))
            capture_window.append(now())
        finally:
            for _, _, handle, _ in handles:
                if not handle.done:
                    handle.cancel()
        # Validate stored content outside traffic; reading decodes the canonical value.
        return handles, outcomes

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(traffic("otlp"))
            group.create_task(traffic("health"))
            group.create_task(probes())
            group.create_task(measure_rss(pids, end, memory))
            contention = group.create_task(contend())
        await asyncio.sleep(max(0, (end - now()) / 1e9))
    finally:
        for kind, sample in rows:
            emit(raw, kind, block=label, **sample)
        for stamp, sizes in memory:
            emit(raw, "rss", block=label, monotonic_ns=stamp, bytes=sizes)
        raw.flush()
    current = await quiescent(port)
    if contention.result():
        handles, outcomes = contention.result()
        for (name, size, handle, lease), outcome in zip(handles, outcomes, strict=True):
            captures.append(await asyncio.to_thread(content_receipt, home, owner, f"{label}-{name}", handle, lease, size, 0))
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
        "sequence": [seq_before, seq_after], "capture_attempts": attempts_after - attempts_before,
        "zero_loss": (offered == accepted and len(offered) == req_count and len(committed) == span_count == 8 * len(offered)
                      and committed == {(trace, i.to_bytes(8, "big")) for trace in offered for i in range(1, 9)}
                      and spans_before <= spans_after and not any(delta.values()) and seq_after > seq_before),
    }
    cutoff = capture_window[0] if capture_window else start + int((.1 if smoke else 10) * 1e9)
    baseline = [sizes for stamp, sizes in memory if cutoff - 10_000_000_000 <= stamp < cutoff]
    peaks = list(map(max, zip(*(sizes for stamp, sizes in memory if stamp >= cutoff), strict=True)))
    absolute = [statistics.median(col) for col in zip(*baseline, strict=True)]
    increments = [max(0, peak - base) for peak, base in zip(peaks, absolute, strict=True)]
    result = {
        "label": label, "window_ns": [start, end], "capture_window_ns": capture_window, "pids": pids,
        "rss": {"baseline": absolute, "peak": peaks, "increment": increments}, "reconciliation": reconcile,
        "captures": captures, "latency_ns": {key: distribution(values) for key, values in metrics.items()},
        "child_replaced": current["capture"]["worker_restart_count"] != previous["capture"]["worker_restart_count"],
        "all_http_ok": all(row["status"] == 200 for metric, row in rows if metric != "send_start"),
        "workload_overrun": any(row["body_ns"] > end for metric, row in rows if metric != "send_start"),
    }
    emit(raw, "block", **result)
    return result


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
            with receiver(home, home_id, log) as (port, pids, heart_path):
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
                order = ("off", "on") if index % 2 == 0 else ("on", "off")
                reports = {mode: await block(port, pids, home, home_id, recorder, owner, bodies,
                                             f"{run}-{index}-{mode}", duration, smoke, raw) for mode in order}
                for name in ("raw_proxy", "anthropic", "unbounded"):
                    body = bodies[name]
                    handle, lease = begin(recorder, owner, name, body)
                    receipt = await asyncio.to_thread(content_receipt, home, owner, name, handle, lease, len(body), 110,
                                                      capacity_ok=name == "unbounded")
                    emit(raw, "fixture_receipt", pair=index, **receipt)
                    if not receipt["verified"]:
                        raise RuntimeError(f"fixture failed: {name}")
                await quiescent(port)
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
                        if window and window[0] <= stamp <= window[-1]:
                            active.append(gap)
                report.setdefault("heartbeat", {})[role] = distribution(gaps)
                if active:
                    report.setdefault("capture_heartbeat", {})[role] = distribution(active)
        if not all(no_canary(file) for file in (home / "telemetry").iterdir() if file.is_file()):
            raise RuntimeError("stored synthetic canary was found")
        if (home / "telemetry" / "capture-v2.sock").exists():
            raise RuntimeError("capture socket survived receiver shutdown")
        return reports


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--block-seconds", type=int, default=120)
    parser.add_argument("--smoke", action="store_true", help="one two-second pair with miniature fixtures; not qualification")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL path; also writes .summary.json and .log")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("full qualification is unavailable at this implementation checkpoint")
    import zeta

    if not Path(zeta.__file__).is_relative_to(ROOT / "src"):
        parser.error("zeta must import from this worktree")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.output.with_suffix(".summary.json")
    log_path = args.output.with_suffix(".log")
    if len({args.output, summary_path, log_path}) != 3 or any(p.exists() for p in (args.output, summary_path, log_path)):
        parser.error("output paths must be distinct and must not exist")
    metadata = {"head": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
                "status": git("status", "--porcelain"), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(), "platform": platform.platform(),
                "python": platform.python_version(), "cpus": os.cpu_count(), "load": os.getloadavg(), "wall_ns": time.time_ns(),
                "monotonic_ns": now(), "smoke": args.smoke, "selected_mode": "receiver_child"}
    run = uuid.uuid4().hex[:16]
    summary = record("summary", **metadata, run=run, qualification="not-qualified", pairs=[])
    with args.output.open("x") as raw, log_path.open("x") as log, summary_path.open("x") as output:
        emit(raw, "run", **metadata, run=run)
        try:
            reports = asyncio.run(pair(0, 2, True, run, raw, log))
            summary["pairs"].append(reports)
            summary["passed_smoke"] = all(row["reconciliation"]["zero_loss"] and row["all_http_ok"]
                                           and not row["child_replaced"] for row in reports.values()) and (
                len(reports["on"]["captures"]) == 2 and all(row["verified"] for row in reports["on"]["captures"]))
        except Exception as exc:  # noqa: BLE001 - preserve failed-run artifacts
            summary["passed_smoke"] = False
            summary["error"] = type(exc).__name__
            import traceback

            traceback.print_exc(file=log)
        finally:
            raw.flush()
            log.flush()
            if not all(no_canary(path) for path in (args.output, log_path)):
                summary["passed_smoke"] = False
                summary["error"] = "synthetic canary found"
            json.dump(summary, output, indent=2)
            output.write("\n")
    print(f"smoke {'passed' if summary['passed_smoke'] else 'failed'}; not qualification; {summary_path}")
    return 0 if summary["passed_smoke"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--receiver"]:
        asyncio.run(serve(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])))
    else:
        raise SystemExit(main())
