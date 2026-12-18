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
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
STOP_SIGNALS = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
PROVIDER_CONTEXT_ENV = "ZETA_GATE_OLLAMA_NUM_CTX"
PROVIDER_ROUTES = ("anthropic", "codex", "ollama", "raw", "websearch")
VERSION = "zeta501-2d-r2"
SEED = 50102
MIB = 1 << 20
FULL_PAIRS = 10
BLOCK_SECONDS = 120
STAGES = (10, 20, 30)
MAX_RERUNS = 4
TOTAL_SECONDS = 3 * 3600
TOOLS_TEXT = "\\\"é\n"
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
    data += [b',"tools":', json.dumps([TOOLS_TEXT * (8 if smoke else 4096)], ensure_ascii=False).encode(), b',"padding":[']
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
    integrated = any(kind.startswith("send_start.") for kind in pairs[0]["on"]["latency_ns"])
    budgets_by_kind = LATENCY_BUDGET | ({f"send_start.{route}": (1.0, 1.0) for route in PROVIDER_ROUTES}
                                       if integrated else {})
    for kind, budgets in budgets_by_kind.items():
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
    line = (json.dumps(record(kind, **fields), separators=(",", ":")) + "\n").encode()
    if os.write(file.fileno(), line) != len(line):
        raise OSError("short raw evidence write")


def now():
    return time.monotonic_ns()


async def heartbeat(samples):
    previous = now()
    while True:
        await asyncio.sleep(.001)
        stamp = now()
        samples.extend((stamp, stamp - previous))
        previous = stamp


def storage_sample(capture, directory):
    import stat

    ledger = capture.ledger
    stamp = now()
    fds = []
    try:
        # Inventory, then pin the exact open descriptions under their lifetime lock.
        # pread never changes the transform/writer's shared open-file offset.
        inventory = ledger.snapshot()
        with ledger._lock:
            for item in ledger._files.values():
                for fd in ledger._tracked_fds_locked(item):
                    fds.append(os.dup(fd))
        with capture._lock:
            health = capture.health_snapshot
            child = capture._worker.process
            cap = capture._writer.capacity.snapshot()
            receipt = dict(monotonic_ns=stamp, child=child.pid if child and child.poll() is None else None,
                           generation=capture.generation, raw_credits=health["raw_credits"],
                           raw_high=health["raw_credits_high_water"], reserved=capture._admission.reserved,
                           reserved_high=capture._admission.reserved_high_water, used_bytes=cap.used_bytes,
                           max_bytes=cap.max_bytes, capacity_state=str(cap.capacity_state),
                           active_streams=health["active_streams"], **inventory)
        pinned = len(fds)
        for path in directory.iterdir():
            with suppress(FileNotFoundError):
                if stat.S_ISREG(path.lstat().st_mode):
                    fds.append(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK))
        seen = set()
        clean = True
        for fd in fds:
            info = os.fstat(fd)
            key = (info.st_dev, info.st_ino)
            if key not in seen:
                clean &= scan_fd(fd, info.st_size)
                seen.add(key)
        return receipt | {"scanned_inodes": len(seen), "scanned_descriptors": pinned, "canary_free": clean}
    finally:
        for fd in fds:
            os.close(fd)


def storage_peak(samples):
    return {field: max(row[field] for row in samples) for field in
            ("spool_bytes", "file_count", "tracked_fd_count", "scanned_descriptors", "raw_credits", "reserved")}


def storage_ok(samples, idle, captures, size):
    return (bool(samples) and all(row["canary_free"] and row["generation"] == idle["generation"] for row in [*samples, idle])
            and all(idle[field] == 0 for field in ("spool_bytes", "file_count", "tracked_fd_count", "raw_credits", "reserved", "active_streams"))
            and idle["raw_high"] <= 32 and idle["reserved_high"] <= 2 * size
            # Upload credits are held only while a body uploads; the reservation is held to the terminal.
            and (not captures or 16 <= idle["raw_high"] <= 16 * len(captures) and idle["reserved_high"] == 2 * size))


def drain_controls(home):
    from zeta.telemetry.capture_client import (
        FrameType,
        decode_json_payload,
        recv_frame,
        send_json_frame,
    )
    from zeta.telemetry.capture_path import capture_address
    from zeta.telemetry.capture_sender import sender_for
    from zeta.telemetry.spool import CAPTURE_SOCKET_NAME

    sender = sender_for(home)
    committed = {}
    with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as peer:
        peer.settimeout(5)
        with capture_address(home / "telemetry" / CAPTURE_SOCKET_NAME) as address:
            peer.connect(address)

        def exchange(name, payload, reply):
            from zeta.telemetry.capture_control import Batch

            send_json_frame(peer, FrameType[name], payload)
            kind, data = recv_frame(peer)
            if kind != FrameType[reply]:
                raise RuntimeError(f"control exchange failed: {name} -> {kind.name}")
            response = decode_json_payload(data)
            if name == "CONTROL_BATCH":
                batch = Batch.parse(payload)
                if committed or batch.counters or batch.final:
                    raise RuntimeError("unexpected control batch during benchmark drain")
                committed.update(incarnation=batch.incarnation, sequence=batch.seq,
                                 sha256=batch.safe_hash.hex(), entries=len(batch.entries))
            if name == "CONTROL_DRAIN":
                committed["watermark"] = response["watermark"]
            return response

        if not sender.recover(exchange, home / "telemetry" / CAPTURE_SOCKET_NAME) or (
                "sequence" in committed and committed["sequence"] != committed["watermark"]):
            raise RuntimeError("capture control drain not proven")
    # Empty when no client terminal was pending: the receiver writes ``available`` with the content.
    return committed if "sequence" in committed else {}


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
                    if command == b"inspect\n":
                        result = await asyncio.to_thread(storage_sample, app.state.capture, directory)
                    elif command == b"checkpoint\n":
                        result = await asyncio.to_thread(writer.capture_control, control.Request("gate_checkpoint"))
                    else:
                        raise RuntimeError("unknown benchmark maintenance command")
                    print(json.dumps(result), flush=True)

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

        def command(action):
            with pipe_lock:
                proc.stdin.write(action + "\n")
                proc.stdin.flush()
                return json.loads(reply())

        pipe_lock = threading.Lock()
        port, child = map(int, reply().split())
        if child == proc.pid:
            raise RuntimeError("capture worker is not a separate process")
        yield port, (os.getpid(), proc.pid, child), heart_path, command
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=12)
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


async def http(port, path, scheduled, body=None, *, sample=None):
    sample = {"scheduled_ns": scheduled} if sample is None else sample
    sample["started_ns"] = now()
    async with asyncio.timeout(5):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        sample["connected_ns"] = now()
        try:
            method = "GET" if body is None else "POST"
            writer.write(f"{method} {path} HTTP/1.1\r\nHost: {AUTHORITY}\r\nConnection: close\r\n".encode())
            if body is not None:
                writer.write(f"Content-Type: application/x-protobuf\r\nContent-Length: {len(body)}\r\n".encode())
            writer.write(b"\r\n" + (body or b""))
            await writer.drain()
            sample["written_ns"] = now()
            head = await reader.readuntil(b"\r\n\r\n")
            sample.update(headers_ns=now(), status=int(head.split(b" ", 2)[1]))
            payload = await reader.read()
            sample["body_ns"] = now()
            return sample, payload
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
    from zeta.telemetry.capture_client import (
        FrameType,
        _CancellableStream,
        decode_json_payload,
    )

    original = _CancellableStream.recv_frame
    frames = {}

    def observe(stream, **kwargs):
        kind, data = original(stream, **kwargs)
        stamp = now()
        if kind in (FrameType.ADMIT, FrameType.UPLOADED, FrameType.REFUSE, FrameType.ERROR):
            observed = frames.setdefault(threading.current_thread().name, {})
            observed.setdefault(kind.name, stamp)
            payload = decode_json_payload(data)
            for field in ("receiver_generation", "reason"):
                if field in payload:
                    observed[f"{kind.name}_{field}"] = payload[field]
        return kind, data

    with patch.object(_CancellableStream, "recv_frame", observe):
        yield frames


def begin(recorder, owner, name, body, *, socket_path=None):
    from zeta.telemetry.capture_client import BytesBodyRef, CaptureFacts

    lease = BytesBodyRef(body)
    facts = CaptureFacts("POST", "messages", "application/json", "v2", len(body), "session", 0, name)
    return recorder.begin_final_body(owner, name, lease, facts, socket_path=socket_path), lease


def durable_outcome(home, owner, name, timeout):
    """Wait for the receiver-written terminal; return status, the time it was seen, hash, and size."""
    from zeta.telemetry.receiver.paths import database_path

    key = (owner.source_session_id, owner.source_incarnation_id, name)
    deadline = time.monotonic() + timeout
    while True:
        with closing(sqlite3.connect(database_path(home))) as db:
            row = db.execute("SELECT status FROM capture_terminals WHERE session=? AND owner=? AND attempt=?", key).fetchone()
            content = db.execute("SELECT blob_hash, canonical_bytes FROM content_attempts WHERE source_session_id=? "
                                 "AND source_incarnation_id=? AND attempt_id=?", key).fetchone()
        if row is not None:
            seen = now()
            if row[0] == "available" and content is not None:
                return row[0], seen, content[0].removeprefix("v2:"), content[1]
            return row[0], seen, None, None
        if time.monotonic() >= deadline:
            raise TimeoutError(f"capture {name} has no durable terminal")
        time.sleep(.005)


def content_receipt(home, owner, name, handle, lease, size, timeout, *, capacity_ok=False, smoke=False):
    from zeta.telemetry.lexical import REDACTED_SECRET
    from zeta.telemetry.receiver import reader

    result = handle.wait(timeout)
    status, terminal_ns, redacted, canonical = result.status, None, None, None
    if status in ("uploaded", "uploaded_unknown"):
        # After UPLOADED the receiver owns the capture; its durable terminal is the outcome.
        status, terminal_ns, redacted, canonical = durable_outcome(home, owner, name, timeout)
    receipt = {"attempt": name, "status": status, "reads": lease.read_passes, "read_bytes": lease.total_bytes_read,
               "generation": None, "released": lease.released, "outcome_attempt": result.attempt_id,
               "read_calls": lease.read_calls, "redacted_sha256": redacted, "terminal_ns": terminal_ns}
    if status == "available":
        status, manifest = reader.attempt_manifest(home, owner, name)
        readback = reader.observation_content(home, owner, name, "provider_attempt", 0)
        fields = {key: value for _, key, value in readback.content[1]} if readback.status == "available" else {}
        receipt["verified"] = (status == "available" and manifest is not None and manifest.representation_version == 2
                               and manifest.attempt_id == manifest.group_id == result.attempt_id == name
                               and manifest.kind == "provider_attempt" and manifest.ordinal == 0
                               and manifest.terminal_status == status and manifest.blob_hash == redacted
                               and manifest.canonical_bytes == canonical
                               and fields.get("tools") == ["a", [TOOLS_TEXT * (8 if smoke else 4096)]]
                               and fields.get("safe") == "gate-readable"
                               and fields.get("tail") == REDACTED_SECRET
                               and lease.released and lease.read_passes == 1 and lease.total_bytes_read == size
                               and lease.read_calls == (size + 65535) // 65536)
    else:
        receipt["verified"] = capacity_ok and status == "capacity_refused" and lease.released and result.attempt_id == name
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
                set(db.execute("SELECT source_session_id,source_incarnation_id,attempt_id,terminal_status FROM content_attempts")),
                set(db.execute("SELECT session,owner,attempt,status FROM capture_terminals")),
                tuple(db.execute("SELECT day,reason,count FROM capture_control_counts ORDER BY day,reason")),
                set(db.execute("SELECT incarnation,sequence,safe_payload_hash FROM capture_commits")),
                set(db.execute("SELECT source_session_id,source_incarnation_id,group_id,kind,ordinal FROM content_refs")))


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


async def block(port, pids, home, home_id, recorder, owner, probe_recorder, probe_owner,
                bodies, label, seconds, smoke, raw, wire, inspect_receiver, windows, adapters=None):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceResponse,
    )

    version = importlib.metadata.version("zeta")
    previous = await quiescent(port)
    if any(previous["capture"][key] != "receiver_child" for key in ("mode", "selected_mode")) or (
            previous["capture"]["qualification_evidence_version"] != VERSION):
        raise RuntimeError("wrong live capture mode")
    seq_before, spans_before, attempts_before, terminals_before, counts_before, commits_before, refs_before = (
        await asyncio.to_thread(snapshot, home))
    metrics = {key: [] for key in ("otlp", "health", "send_start")}
    rows, offered, accepted, memory = [], set(), set(), []
    traffic_stop = threading.Event()
    capture_window, captures, live = [], [], []
    provider_terminals, provider_refs = set(), set()
    provider_window = []
    start = now() + 30_000_000
    end = start + int(seconds * 1e9)
    windows[label] = (start, end)
    emit(raw, "block_start", block=label, window_ns=[start, end], pids=pids)

    async def traffic(kind):
        for i in range(int(seconds * 40)):
            target = start + i * 25_000_000
            await asyncio.sleep(max(0, (target - now()) / 1e9))
            if traffic_stop.is_set():
                return
            trace = hashlib.blake2b(f"{label}-{i}".encode(), digest_size=16).digest()
            sample = {"ordinal": i, "trace": trace.hex() if kind == "otlp" else None, "scheduled_ns": target}
            rows.append((kind, sample))
            try:
                if kind == "otlp":
                    offered.add(trace)
                    _, response = await http(port, "/v1/traces", target, batch(home_id, trace, version), sample=sample)
                    if sample["status"] == 200 and not ExportTraceServiceResponse.FromString(response).partial_success.rejected_spans:
                        accepted.add(trace)
                else:
                    await http(port, "/health", target, sample=sample)
                metrics[kind].append(sample["headers_ns"] - target)
            except BaseException as exc:
                sample["failure"] = type(exc).__name__
                sample["failed_ns"] = now()
                raise

    async def run_traffic():
        async with asyncio.TaskGroup() as group:
            group.create_task(traffic("otlp"))
            group.create_task(traffic("health"))

    async def independent_traffic():
        worker = asyncio.create_task(asyncio.to_thread(lambda: asyncio.run(run_traffic())))
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            traffic_stop.set()
            # Finish a request already on the wire (bounded by http's timeout)
            # before the parent exhausts or writes its partial timelines.
            await asyncio.gather(worker, return_exceptions=True)
            raise

    async def scan():
        while now() < end:
            live.append(await asyncio.to_thread(inspect_receiver, "inspect"))
            await asyncio.sleep(.05 if smoke else .5)

    async def probes():
        if adapters is not None:
            from tests.support.provider_gate import observed_offers
            from zeta.telemetry.owner import owner_storage_key

            count = 1 if smoke else 50
            interval = 8_000_000 if smoke else 36_000_000
            provider_window.append(start)
            for i in range(count):
                for j, (route, workload) in enumerate(adapters.items()):
                    target = start + interval * (i * len(adapters) + j)
                    await asyncio.sleep(max(0, (target - now()) / 1e9))
                    async with observed_offers() as offers:
                        sends = await workload.send(recorder if label.endswith("-on") else None)
                        require(len(offers) == int(label.endswith("-on")), "wrong capture mode at transport")
                        sent, = sends
                        if offers:
                            offer, = offers
                            status = (await asyncio.to_thread(offer.handle.wait, 3)).status
                            if status in ("uploaded", "uploaded_unknown"):
                                status = (await asyncio.to_thread(durable_outcome, home, offer.owner, offer.attempt, 3))[0]
                            require(status == "available" and offer.lease.released
                                    and offer.body_id == sent.body_id and offer.lease.total_bytes_read == sent.size,
                                    "real send probe lost capture")
                            identity = owner_storage_key(offer.owner)
                            provider_terminals.add((*identity, offer.attempt, status))
                            provider_refs.add((*identity, offer.facts.group_id, "provider_attempt", 0))
                            control = await asyncio.to_thread(drain_controls, home)
                            require(not control, "a committed capture left a client terminal batch")
                    elapsed = sent.wire_ns - sent.started_ns
                    metrics.setdefault(f"send_start.{route}", []).append(elapsed)
                    metrics["send_start"].append(elapsed)
                    rows.append(("send_start", {"route": route, "ordinal": i, "scheduled_ns": target,
                                                "started_ns": sent.started_ns, "send_ns": sent.wire_ns}))
            provider_window.append(now())
            require(provider_window[-1] < start + (100_000_000 if smoke else 10_000_000_000),
                    "real send probe window overran contention start")
            return
        count = 12 if smoke else 1000
        for i in range(count):
            target = start + (end - start) * i // count
            await asyncio.sleep(max(0, (target - now()) / 1e9))
            name = f"{label}-probe-{i}"
            before = now()
            # Use the same unavailable socket in both blocks so probes do not take either raw slot.
            handle, _ = begin(probe_recorder, probe_owner, name, json.dumps({"probe": i}).encode(),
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
        try:
            for name in ("codex", "streaming"):
                body = bodies[name]
                attempt = f"{name}-{label}"
                before = now()
                handle, lease = begin(recorder, owner, attempt, body)
                handles.append((attempt, len(body), handle, lease, before))
            # This is only a hang guard; time-to-available is not a percentile or admission gate.
            timeout = max(.1, (end - now()) / 1e9 - (.1 if smoke else 10))
            await asyncio.gather(*(asyncio.to_thread(handle.wait, timeout) for _, _, handle, _, _ in handles))
        except BaseException as error:
            for attempt, _, handle, lease, before in handles:
                emit(raw, "capture_failure", block=label, attempt=attempt, begin_ns=before, failed_ns=now(),
                     error=type(error).__name__, done=handle.done, bytes_read=lease.total_bytes_read,
                     frames_ns=wire.get(f"zeta-capture-{attempt[:16]}", {}).copy())
            raise
        finally:
            for _, _, handle, _, _ in handles:
                if not handle.done:
                    handle.cancel()
        return handles

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(independent_traffic())
            group.create_task(scan())
            group.create_task(probes())
            group.create_task(measure_rss(pids, end, memory, smoke=smoke))
            contention = group.create_task(contend())
        await asyncio.sleep(max(0, (end - now()) / 1e9))
    finally:
        await asyncio.sleep(.002)  # close the heartbeat sample that straddles block end before writing evidence
        for kind, sample in rows:
            emit(raw, kind, block=label, **sample)
        for stamp, sizes in memory:
            emit(raw, "rss", block=label, monotonic_ns=stamp, bytes=sizes)
        for observation in live:
            emit(raw, "live_storage", block=label, **observation)
        raw.flush()
    current = await quiescent(port)
    for attempt, size, handle, lease, before in contention.result() or ():
        receipt = await asyncio.to_thread(content_receipt, home, owner, attempt, handle, lease, size, 0, smoke=smoke)
        frames = wire.pop(f"zeta-capture-{attempt[:16]}", {})
        receipt["generation"] = frames.get("ADMIT_receiver_generation")
        # Admission is acceptance into the spool: from start_capture to UPLOADED (binding 2d gate).
        admitted, terminal = frames.get("UPLOADED"), receipt["terminal_ns"]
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
    drained = await asyncio.to_thread(drain_controls, home) if captures else None
    current = await quiescent(port)
    idle = await asyncio.to_thread(inspect_receiver, "inspect")
    seq_after, spans_after, attempts_after, terminals_after, counts_after, commits_after, refs_after = (
        await asyncio.to_thread(snapshot, home))
    exact_terminals = {(owner.source_session_id, owner.source_incarnation_id, row["attempt"], row["status"])
                       for row in captures}
    expected_commit = {(drained["incarnation"], drained["sequence"].to_bytes(8), bytes.fromhex(drained["sha256"]))} if drained else set()
    exact_terminals |= provider_terminals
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
        "attempts_exact": (attempts_after == attempts_before | {row for row in exact_terminals if row[-1] == "available"}
                           and refs_after == refs_before | provider_refs | {(owner.source_session_id, owner.source_incarnation_id, row["attempt"],
                                                                            "provider_attempt", 0) for row in captures
                                                                           if row["status"] == "available"}),
        "terminals": sorted(terminals_after - terminals_before),
        "controls_exact": (terminals_after == terminals_before | exact_terminals and counts_after == counts_before
                           and commits_after == commits_before | expected_commit
                           and not drained),
        "control_drain": drained,
        "zero_loss": (offered == accepted and len(offered) == req_count and len(committed) == span_count == 8 * len(offered)
                      and committed == {(trace, i.to_bytes(8, "big")) for trace in offered for i in range(1, 9)}
                      and spans_before <= spans_after and not any(delta.values()) and seq_after > seq_before),
    }
    cutoff = capture_window[0] if capture_window else start + int((.1 if smoke else 10) * 1e9)
    memory_stats = memory_receipt(memory, cutoff, capture_window[-1] if capture_window else end, smoke=smoke)
    result = {
        "label": label, "window_ns": [start, end], "capture_window_ns": capture_window, "pids": pids,
        "rss": memory_stats, "reconciliation": reconcile, "provider_window_ns": provider_window, "overlap": overlap,
        "admission_ok": overlap and all(0 <= row["admission_latency_ns"] <= 250_000_000 for row in captures),
        "resource_ok": resources_ok(memory_stats, 2),
        "captures": captures, "latency_ns": {key: distribution(values) for key, values in metrics.items()},
        "child_replaced": any(row["child"] != pids[-1] for row in [*live, idle])
                          or current["capture"]["worker_restart_count"] != previous["capture"]["worker_restart_count"],
        "generation_ok": (current["capture"]["receiver_generation"] == previous["capture"]["receiver_generation"]
                          and all(row["generation"] == idle["generation"] == row["frames_ns"].get("ADMIT_receiver_generation")
                                  for row in captures)),
        "terminal_deadline_ok": all(row["terminal_ns"] is not None and row["terminal_ns"] <= end - (100_000_000 if smoke else 10_000_000_000)
                                    for row in captures),
        "storage_ok": storage_ok(live, idle, captures, sum(len(b) for b in bodies.values())),
        "storage_idle": idle,
        "storage_peak": storage_peak(live),
        "all_http_ok": all(row["status"] == 200 for metric, row in rows if metric != "send_start"),
        "counts_ok": len(metrics["otlp"]) == len(metrics["health"]) == int(seconds * 40)
                     and len(metrics["send_start"]) == ((1 if smoke else 50) * len(adapters) if adapters is not None
                                                       else 12 if smoke else 1000),
        "workload_overrun": any(row["body_ns"] > end for metric, row in rows if metric != "send_start"),
    }
    emit(raw, "block", **result)
    return result


async def standalone(home, pids, port, recorder, owner, wire, name, body, smoke, raw, command):
    memory, live = [], []
    before = await asyncio.to_thread(snapshot, home)
    idle_before = await asyncio.to_thread(command, "inspect")
    sampler = asyncio.create_task(measure_rss(pids, None, memory, smoke=smoke))

    async def scan():
        while True:
            live.append(await asyncio.to_thread(command, "inspect"))
            await asyncio.sleep(.05 if smoke else .5)

    scan_task = asyncio.create_task(scan())
    try:
        await asyncio.sleep(.1 if smoke else 10.1)
        begin_ns = now()
        handle, lease = begin(recorder, owner, name, body)
        try:
            receipt = await asyncio.to_thread(content_receipt, home, owner, name, handle, lease, len(body), 110,
                                              capacity_ok=name == "unbounded", smoke=smoke)
            await asyncio.sleep(.02 if smoke else .05)
        finally:
            if not handle.done:
                handle.cancel()
    finally:
        for task in (sampler, scan_task):
            task.cancel()
        outcomes = await asyncio.gather(sampler, scan_task, return_exceptions=True)
        for stamp, sizes in memory:
            emit(raw, "rss", fixture=name, monotonic_ns=stamp, bytes=sizes)
        for row in live:
            emit(raw, "live_storage", fixture=name, **row)
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                raise outcome
    frames = wire.pop(f"zeta-capture-{name[:16]}", {})
    receipt["generation"] = frames.get("ADMIT_receiver_generation")
    admitted = frames.get("UPLOADED")
    terminal = receipt["terminal_ns"] or frames.get("REFUSE") or frames.get("ERROR")
    available = receipt["status"] == "available"
    drained = await asyncio.to_thread(drain_controls, home)
    await quiescent(port)
    idle_after = await asyncio.to_thread(command, "inspect")
    after = await asyncio.to_thread(snapshot, home)
    DB_terminal = (owner.source_session_id, owner.source_incarnation_id, name, receipt["status"])
    # Only a client-side refusal leaves a client terminal batch; ``available`` is receiver-written.
    commits = {(drained["incarnation"], drained["sequence"].to_bytes(8), bytes.fromhex(drained["sha256"]))} if drained else set()
    content_ok = (after[2] == before[2] | ({DB_terminal} if available else set())
                  and after[6] == before[6] | ({(*DB_terminal[:3], "provider_attempt", 0)} if available else set()))
    exact = (after[3] == before[3] | {DB_terminal} and after[4] == before[4] and after[5] == before[5] | commits
             and drained.get("entries", 0) == (0 if available else 1) and content_ok)
    capacity_proven = (not available and name == "unbounded" and admitted is None and receipt["reads"] == 0
                       and frames.get("REFUSE_reason", frames.get("ERROR_reason")) == "capacity_refused"
                       and any(row["used_bytes"] is not None and (row["capacity_state"] != "available"
                               or 2 * len(body) > row["max_bytes"] - row["used_bytes"] - row["reserved"])
                               for row in (idle_before, *live, idle_after)))
    receipt.update(begin_ns=begin_ns, frames_ns=frames, terminal_ns=terminal,
                   admission_latency_ns=None if admitted is None else admitted - begin_ns,
                   time_to_available_ns=None if not available or terminal is None else terminal - begin_ns,
                   reconciliation_ok=exact, control_drain=drained, storage_idle=idle_after, storage_peak=storage_peak(live),
                   refusal_proven=capacity_proven)
    if admitted and terminal:
        receipt["rss"] = memory_receipt(memory, admitted, terminal, smoke=smoke)
    generation_ok = all(row["generation"] == idle_before["generation"] and row["child"] == pids[-1]
                        for row in [*live, idle_after])
    wire_ok = (admitted is not None and terminal is not None and admitted <= terminal and
               (smoke or 0 <= receipt["admission_latency_ns"] <= 250_000_000) and
               frames.get("ADMIT_receiver_generation") == receipt["generation"] == idle_after["generation"])
    receipt["passed"] = (receipt["verified"] and exact and generation_ok and
                         storage_ok(live, idle_after, [receipt] if available else [], len(body)) and
                         ((available and wire_ok and (smoke or resources_ok(receipt["rss"], 1))) or capacity_proven))
    emit(raw, "fixture_receipt", **receipt)
    require(receipt["passed"], f"standalone fixture failed: {name}")


async def validate_fixture(home, name, smoke, raw, log):
    recorder, owner = synthetic_owner(home)
    body = fixture(name, smoke=smoke)
    home_id = uuid.uuid4().hex
    emit(raw, "fixture", fixture=name, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    with capture_wire() as wire, receiver(home, home_id, log) as (port, pids, _, command):
        await quiescent(port)
        await standalone(home, pids, port, recorder, owner, wire, name, body, smoke, raw, command)
    verify_stopped(home)



async def provider_outage(home, recorder, workload, open_receiver):
    """A real send succeeds while the receiver is absent; recovery counts it once."""
    from tests.support.provider_gate import observed_offers, verify_available
    from zeta.telemetry.owner import owner_storage_key

    async with observed_offers() as offers:
        sends = await workload.send(recorder, keep_body=True)
        offer, = offers
        outcome = await asyncio.to_thread(offer.handle.wait, 5)
        require(outcome.status == "receiver_unavailable" and offer.lease.released
                and offer.lease.total_bytes_read == 0 and offer.body_id == sends[0].body_id,
                "absent receiver had an untruthful terminal")
    with open_receiver():
        async with observed_offers() as recovered:
            sends = await workload.send(recorder, keep_body=True)
            rows = await asyncio.to_thread(verify_available, home, sends, recovered, timeout=20)
        control = await asyncio.to_thread(drain_controls, home)
        _, _, attempts, terminals, counts, _, refs = await asyncio.to_thread(snapshot, home)
        restored, = recovered
        identity = owner_storage_key(restored.owner)
        expected = (*identity, restored.attempt, "available")
        require(attempts == terminals == {expected} and refs == {(*identity, restored.facts.group_id, "provider_attempt", 0)}
                and not control
                and [(reason, count) for _, reason, count in counts] == [("receiver_unavailable", 1)],
                "outage emitted content/terminal or recovery did not commit exactly once")
    return {"outage": outcome.status, "outage_bytes_read": 0, "recovered": rows, "controls": control}


def provider_rss(off, on):
    """Subtract matching transport-only peaks, not a pre-serialization baseline."""
    return {"increment": [max(0, b - a) for a, b in zip(off["peak"], on["peak"], strict=True)],
            "aggregate_increment": max(0, on["aggregate_peak"] - off["aggregate_peak"])}


async def validate_provider(home, name, smoke, num_ctx, raw, log):
    from tests.support.provider_gate import (
        ProviderWorkload,
        observed_offers,
        verify_available,
    )
    from zeta.telemetry.owner import owner_storage_key

    recorder, _ = synthetic_owner(home)
    workload = ProviderWorkload("ollama" if name == "outage" else name, home, full=not smoke, num_ctx=num_ctx)
    home_id = uuid.uuid4().hex
    if name == "outage":
        result = await provider_outage(home, recorder, workload, lambda: receiver(home, home_id, log))
        emit(raw, "provider_outage", **result)
        verify_stopped(home)
        return
    reports = {}
    with receiver(home, home_id, log) as (port, pids, heart_path, inspect_receiver):
        await quiescent(port)
        pulses = array("Q")
        ticker = asyncio.create_task(heartbeat(pulses))
        before = await asyncio.to_thread(snapshot, home)
        try:
            for mode in ("off", "on"):
                samples = []
                sampler = asyncio.create_task(measure_rss(pids, None, samples, smoke=smoke))
                try:
                    await asyncio.sleep(.1 if smoke else 1)
                    async with observed_offers() as offers:
                        start = now()
                        sent = await workload.send(recorder if mode == "on" else None, keep_body=True)
                        require(len(offers) == (len(sent) if mode == "on" else 0), "wrong number of body offers")
                        # Hold the exact transport body in both modes. Do not include the
                        # large decoded readback/oracle allocations in telemetry RSS.
                        if offers:
                            outcomes = await asyncio.gather(*(asyncio.to_thread(item.handle.wait, 240) for item in offers))
                            require(all(outcome.status == "available" for outcome in outcomes), "healthy receiver lost content")
                        await asyncio.sleep(.1)
                        stop = now()
                        reports[mode] = {"rss": memory_receipt(samples, start, stop, smoke=smoke),
                                         "window_ns": [start, stop], "wire_bytes": [item.size for item in sent],
                                         "send_start_ns": [item.wire_ns - item.started_ns for item in sent],
                                         "last_send_ns": sent[-1].wire_ns}
                        if offers:
                            rows = await asyncio.to_thread(verify_available, home, sent, offers, timeout=0)
                            control = await asyncio.to_thread(drain_controls, home)
                            expected = {(*owner_storage_key(item.owner), item.attempt, "available") for item in offers}
                            refs = {(*owner_storage_key(item.owner), item.facts.group_id, "provider_attempt",
                                     item.facts.attempt_ordinal) for item in offers}
                            _, _, attempts, terminals, counts, _, stored_refs = await asyncio.to_thread(snapshot, home)
                            require(attempts == before[2] | expected and terminals == before[3] | expected
                                    and counts == before[4] and stored_refs == before[6] | refs
                                    and control["entries"] == len(offers), "provider fixture reconciliation failed")
                            reports[mode].update(captures=rows, controls=control)
                        del sent
                finally:
                    sampler.cancel()
                    await asyncio.gather(sampler, return_exceptions=True)
                    for stamp, sizes in samples:
                        emit(raw, "rss", fixture=name, mode=mode, monotonic_ns=stamp, bytes=sizes)
            await quiescent(port)
            idle = await asyncio.to_thread(inspect_receiver, "inspect")
            require(idle["child"] == pids[-1] and idle["canary_free"]
                    and all(row["generation"] == idle["generation"] for row in reports["on"]["captures"])
                    and not any(idle[key] for key in ("spool_bytes", "file_count", "tracked_fd_count", "raw_credits",
                                                       "reserved", "active_streams")), "provider fixture did not clean up")
        finally:
            ticker.cancel()
            await asyncio.gather(ticker, return_exceptions=True)
    received = array("Q")
    received.frombytes(heart_path.read_bytes())
    for mode, report in reports.items():
        report["heartbeat"] = {}
        for role, samples in (("provider", pulses), ("receiver", received)):
            gaps = loop_samples(samples, report["window_ns"])
            report["heartbeat"][role] = distribution([gap for _, gap in gaps])
            for stamp, gap in gaps:
                emit(raw, "heartbeat", fixture=name, mode=mode, role=role, monotonic_ns=stamp, gap_ns=gap)
    rss_delta = provider_rss(reports["off"]["rss"], reports["on"]["rss"])
    # Large product serialization can block with capture either off or on. For
    # the capture-only tail, use the absolute bound, not the serialization maximum.
    tail_start = reports["on"]["last_send_ns"]
    tail = [gap for stamp, gap in loop_samples(pulses, [tail_start, reports["on"]["window_ns"][1]])
            if stamp - gap >= tail_start]
    heartbeat_ok = bool(tail) and max(tail) <= 10_000_000 and all(
        reports["on"]["heartbeat"][role]["max"] <= max(10_000_000, reports["off"]["heartbeat"][role]["max"])
        for role in ("provider", "receiver")
    )
    emit(raw, "provider_fixture", fixture=name, num_ctx=num_ctx, modes=reports, rss_delta=rss_delta,
         heartbeat_ok=heartbeat_ok, resource_ok=resources_ok(rss_delta, 1), storage_idle=idle)
    verify_stopped(home)
    require(smoke or (resources_ok(rss_delta, 1) and heartbeat_ok), f"provider resource gate failed: {name}")

def scan_fd(fd, length):
    tail = b""
    for offset in range(0, length, 64 * 1024):
        joined = tail + os.pread(fd, min(64 * 1024, length - offset), offset)
        if CANARY in joined:
            return False
        tail = joined[-len(CANARY):]
    return True


def no_canary(path):
    with path.open("rb") as file:
        return scan_fd(file.fileno(), os.fstat(file.fileno()).st_size)


def synthetic_owner(home, name="session"):
    from zeta.session_incarnation import create_incarnation, current_owner
    from zeta.telemetry.recorder import ObservationRecorder

    root = home / "sessions" / name
    root.mkdir(parents=True)
    create_incarnation(root)
    owner = current_owner(home, name)
    recorder = ObservationRecorder.capture(home, name)
    if owner is None or recorder is None:
        raise RuntimeError("synthetic owner was not created")
    return recorder, owner


def loop_samples(samples, window):
    low, high = window
    return [(stamp, gap) for stamp, gap in zip(samples[::2], samples[1::2], strict=True)
            if stamp >= low and stamp - gap <= high]


def reconcile_heartbeat(raw, reports, windows, heart_path, provider, index):
    received = array("Q")
    if heart_path.exists():
        received.frombytes(heart_path.read_bytes())
    for role, samples in (("provider", provider), ("receiver", received)):
        # Always retain the full trace, including startup and failed blocks.
        for stamp, gap in zip(samples[::2], samples[1::2], strict=True):
            emit(raw, "heartbeat", pair=index, role=role, monotonic_ns=stamp, gap_ns=gap)
        for report in reports.values():
            gaps = loop_samples(samples, windows[report["label"]])
            active = loop_samples(samples, report["capture_window_ns"]) if report["capture_window_ns"] else []
            report.setdefault("heartbeat", {})[role] = distribution([gap for _, gap in gaps]) if gaps else None
            report.setdefault("capture_heartbeat", {})[role] = distribution([gap for _, gap in active]) if active else None
            probe_window = report.get("provider_window_ns")
            if probe_window:
                probe_gaps = loop_samples(samples, probe_window)
                report.setdefault("adapter_heartbeat", {})[role] = distribution([gap for _, gap in probe_gaps])
            report.setdefault("heartbeat_coverage", {})[role] = bool(
                gaps and gaps[0][0] - gaps[0][1] <= report["window_ns"][0] and gaps[-1][0] >= report["window_ns"][1]
                and (not report["capture_window_ns"] or active))


async def pair(index, duration, smoke, run, raw, log):
    with tempfile.TemporaryDirectory(prefix="p-", dir=os.environ["ZETA_HOME"]) as path:
        home = Path(path)
        with capture_wire() as wire:
            return await exercise_pair(home, index, duration, smoke, run, raw, log, wire)


async def exercise_pair(home, index, duration, smoke, run, raw, log, wire):
    recorder, owner = synthetic_owner(home)
    probe_recorder, probe_owner = synthetic_owner(home / "probe")
    home_id = uuid.uuid4().hex
    bodies = {name: fixture(name, smoke=smoke) for name in ("codex", "streaming")}
    emit(raw, "fixtures", pair=index, fixtures={name: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                                               for name, body in bodies.items()})
    adapters = None
    if setting := os.environ.get(PROVIDER_CONTEXT_ENV):
        sys.path.insert(0, str(ROOT))
        from tests.support.provider_gate import ProviderWorkload

        adapters = {route: ProviderWorkload(route, home, full=False, num_ctx=int(setting)) for route in PROVIDER_ROUTES}
    provider = array("Q")
    reports, windows = {}, {}
    heart_path = home / "heartbeats"
    ticker = asyncio.create_task(heartbeat(provider))
    try:
        with receiver(home, home_id, log) as (port, pids, _, command):
            version = importlib.metadata.version("zeta")
            emit(raw, "warmup_start", pair=index, monotonic_ns=now())
            for _ in range(3 if smoke else 100):
                await health_status(port)
                sample, _ = await http(port, "/v1/traces", now(), batch(home_id, uuid.uuid4().bytes, version))
                if sample["status"] != 200:
                    raise RuntimeError("warm-up ingest failed")
            handle, lease = begin(recorder, owner, "warmup", fixture("raw_proxy", smoke=True))
            receipt = await asyncio.to_thread(content_receipt, home, owner, "warmup", handle, lease, 4096, 10, smoke=True)
            if not receipt["verified"]:
                raise RuntimeError(f"warm-up capture failed: {receipt}")
            await asyncio.to_thread(drain_controls, home)
            await quiescent(port)
            if not await asyncio.to_thread(command, "checkpoint"):
                raise RuntimeError("writer warm-up checkpoint failed")
            await quiescent(port)
            emit(raw, "warmup", pair=index, checkpointed=True, monotonic_ns=now())
            order = ("off", "on") if index % 2 == 0 else ("on", "off")
            for mode in order:
                reports[mode] = await block(port, pids, home, home_id, recorder, owner, probe_recorder, probe_owner,
                                            bodies, f"{run}-{index}-{mode}", duration, smoke, raw, wire, command, windows, adapters)
    finally:
        ticker.cancel()
        reconcile_heartbeat(raw, reports, windows, heart_path, provider, index)
        emit(raw, "pair_blocks", pair=index, reports=reports)
    on, off = reports["on"], reports["off"]
    on["attributable_heartbeat"] = {}
    for role in ("provider", "receiver"):
        active = on["capture_heartbeat"][role]
        if adapters is not None:
            active = {"max": max(active["max"], on["adapter_heartbeat"][role]["max"])}
        baseline = off["heartbeat"][role]
        if active and baseline and active["max"] > baseline["max"]:
            on["attributable_heartbeat"][role] = active["max"]
    emit(raw, "pair_result", pair=index, reports=reports)
    verify_stopped(home)
    return reports


def verify_stopped(home):
    if not all(no_canary(file) for file in home.rglob("*") if file.is_file()):
        raise RuntimeError("stored synthetic canary was found")
    if list((home / "telemetry").glob("capture-*")):
        raise RuntimeError("capture socket or spool survived receiver shutdown")


def pair_failures(reports, smoke):
    failures = []
    for mode, row in reports.items():
        checks = {key: row[key] for key in ("all_http_ok", "counts_ok", "generation_ok", "storage_ok")}
        checks |= {key: row["reconciliation"][key] for key in ("zero_loss", "attempts_exact", "controls_exact")}
        checks["stable_child"] = not row["child_replaced"]
        checks["captures"] = len(row["captures"]) == (2 if mode == "on" else 0) and all(
            receipt["verified"] for receipt in row["captures"])
        if not smoke:
            checks.update(workload_on_time=not row["workload_overrun"],
                          heartbeat_coverage=all(row["heartbeat_coverage"].values()))
            if mode == "on":
                if row.get("adapter_heartbeat"):
                    # The timed probe payloads are small; do not subtract an unrelated baseline spike.
                    checks["adapter_heartbeat_ok"] = all(value["max"] <= 10_000_000
                                                         for value in row["adapter_heartbeat"].values())
                checks.update(resource_ok=row["resource_ok"], admission_ok=row["admission_ok"], terminal_deadline_ok=row["terminal_deadline_ok"],
                              heartbeat_ok=max(row["attributable_heartbeat"].values(), default=0) <= 10_000_000)
        failures.extend(f"{mode}:{key}" for key, ok in checks.items() if not ok)
    return failures


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def control_recovery(home, raw, *, smoke):
    from zeta.telemetry.capture_client import (
        FrameType,
        decode_json_payload,
        encode_json_frame,
        recv_frame,
        send_json_frame,
    )
    from zeta.telemetry.capture_control import (
        CONTROL_BANK_SIZE,
        CONTROL_ENTRY_BYTES,
        DAY_NS,
        Batch,
        canonical,
    )
    from zeta.telemetry.capture_path import capture_address
    from zeta.telemetry.receiver import control
    from zeta.telemetry.receiver.capture import CaptureServer
    from zeta.telemetry.receiver.store import Writer
    from zeta.telemetry.spool import CAPTURE_SOCKET_NAME

    session = "s" * 96
    _, owner = synthetic_owner(home, session)
    directory = home / "telemetry"
    directory.mkdir(mode=0o700)
    path = directory / CAPTURE_SOCKET_NAME
    db_path = directory / "telemetry.sqlite3"
    clock = 10**18
    generations = set()

    def read(peer, expected):
        kind, payload = recv_frame(peer)
        require(kind == expected, f"control recovery expected {expected.name}, got {kind.name}")
        return decode_json_payload(payload)

    @contextmanager
    def reopened(cut=None):
        def fault(point, info):
            if point == cut and info["action"] == "batch":
                raise OSError("benchmark deliberately disconnected without ACK")

        writer = Writer(db_path, clock_ns=lambda: clock)
        original = writer._control

        def checkpoint(request):
            if request.action == "gate_recovery_checkpoint":
                return writer._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
            return original(request)

        writer._control = checkpoint
        writer.start()
        server = CaptureServer(directory, writer, home=home, socket_path=path, fault_hook=fault)
        child = None
        try:
            require(server.start() == 0, "recovery reopened with leftover spools")
            child = server._worker.process
            require(child is not None and child.poll() is None and server.generation not in generations,
                    "recovery child/generation not fresh")
            generations.add(server.generation)
            with closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as peer:
                peer.settimeout(15)
                with capture_address(path) as address:
                    peer.connect(address)
                yield peer, server.generation
            require(server.wait_idle(timeout=10), "control recovery stream did not drain")
            inventory = storage_sample(server, directory)
            require(inventory["canary_free"] and not any(inventory[key] for key in
                    ("tracked_fd_count", "spool_bytes", "raw_high", "reserved_high")), "control-only path used raw resources")
            writer.capture_control(control.Request("sweep"))
            require(writer.capture_control(control.Request("gate_recovery_checkpoint")), "recovery checkpoint failed")
        finally:
            try:
                server.close()
            finally:
                writer.close()
        require(child.poll() is not None and not writer._thread.is_alive() and not path.exists(),
                "recovery failed to stop child/writer/socket")

    def new(peer):
        send_json_frame(peer, FrameType.INIT_LEASE_REQUEST, {})
        lease = read(peer, FrameType.INIT_LEASE)
        send_json_frame(peer, FrameType.CLIENT_HELLO, {"incarnation": lease["incarnation"], "token": lease["token"],
                                                      "history_mode": "new", "observed_generation": None})
        state = read(peer, FrameType.CLIENT_STATE)
        require((state["history_state"], state["watermark"]) == ("current", 0), "new lease state mismatch")
        return lease["incarnation"], state["retire_at"]

    def resume(peer, incarnation, generation, history, watermark):
        send_json_frame(peer, FrameType.CLIENT_HELLO, {"incarnation": incarnation, "history_mode": "resume",
                                                      "observed_generation": generation})
        state = read(peer, FrameType.CLIENT_STATE)
        require((state["history_state"], state["watermark"]) == (history, watermark), "resume state mismatch")

    def reconcile(phase, terminals, commits, incarnations):
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            require(set(db.execute("SELECT session,owner,attempt,status,committed_at FROM capture_terminals")) == terminals,
                    f"{phase}: wrong terminal identities")
            require(set(db.execute("SELECT incarnation,sequence,safe_payload_hash,committed_at FROM capture_commits")) == commits,
                    f"{phase}: wrong hash rows")
            counts = db.execute("SELECT day,reason,count FROM capture_control_counts").fetchall()
            require(counts == ([(next(iter(commits))[3] // DAY_NS, "queue_full", len(commits))] if commits else []),
                    f"{phase}: wrong counter effects")
            require({row[0] for row in db.execute("SELECT id FROM capture_incarnations")} == incarnations,
                    f"{phase}: wrong incarnations")
            require(db.execute("SELECT count(*) FROM content_attempts").fetchone() == (0,), f"{phase}: partial content")
            pages = db.execute("PRAGMA page_count").fetchone()[0]
            free = db.execute("PRAGMA freelist_count").fetchone()[0]
        retained = {suffix or "main": p.stat().st_size if p.exists() else 0 for suffix in ("", "-wal", "-shm", "-journal")
                    for p in (db_path.with_name(db_path.name + suffix),)}
        require(not retained["-wal"], f"{phase}: WAL not checkpointed")
        emit(raw, "recovery", phase=phase, clock_ns=clock, terminals=len(terminals), commits=len(commits),
             hashes=sorted(row[2].hex() for row in commits), incarnations=len(incarnations), counters=counts,
             pages=pages, free_pages=free, bytes=retained)
        return retained["main"], free

    with reopened():
        pass
    baseline, _ = reconcile("baseline", set(), set(), set())
    filled_sizes = []
    for cycle in range(2):
        terminals, commits, incarnations = set(), set(), set()
        for bank in range(2):
            with reopened("before_control_commit") as (peer, generation):
                incarnation, expiry = new(peer)
                incarnations.add(incarnation)
                entries = []
                for i in range(8 if smoke else CONTROL_BANK_SIZE):
                    entry = {"session": session, "owner": owner.source_incarnation_id,
                                 "attempt": f"{cycle}-{bank}-{i:04d}", "status": "cancelled"}
                    entry["attempt"] += "x" * (CONTROL_ENTRY_BYTES - len(canonical(entry)))
                    require(len(canonical(entry)) == CONTROL_ENTRY_BYTES, "wrong canonical terminal width")
                    entries.append(entry)
                payload = {"incarnation": incarnation, "seq": 1, "final": False, "entries": entries,
                               "saturated_counters": {"queue_full": {"count": 1, "saturated": False}}}
                wire = encode_json_frame(FrameType.CONTROL_BATCH, payload)
                digest = Batch.parse(payload).safe_hash
                emit(raw, "recovery_bank", cycle=cycle, bank=bank, entries=len(entries), entry_bytes=CONTROL_ENTRY_BYTES,
                     sealed_bytes=len(wire), sealed_sha256=hashlib.sha256(wire).hexdigest(), safe_sha256=digest.hex())
                peer.sendall(wire)
                require(peer.recv(1) == b"", "pre-commit disconnect returned data")
            reconcile("before_commit", terminals, commits, incarnations)
            with reopened("after_control_commit") as (peer, restarted):
                resume(peer, incarnation, generation, "current", 0)
                peer.sendall(wire)
                require(peer.recv(1) == b"", "lost ACK cut returned data")
            terminals.update((e["session"], e["owner"], e["attempt"], e["status"], clock) for e in entries)
            commits.add((incarnation, (1).to_bytes(8), digest, clock))
            reconcile("lost_ack", terminals, commits, incarnations)
            with reopened() as (peer, generation):
                resume(peer, incarnation, restarted, "current", 1)
                peer.sendall(wire)
                require(read(peer, FrameType.CONTROL_ACK) == {"incarnation": incarnation, "seq": 1}, "replay ACK mismatch")
                send_json_frame(peer, FrameType.CONTROL_DRAIN, {"watermark": 1})
                require(read(peer, FrameType.CONTROL_DRAIN_ACK) == {"watermark": 1}, "replay drain mismatch")
            filled, _ = reconcile("identical_replay", terminals, commits, incarnations)
        filled_sizes.append(filled)
        clock = expiry
        with reopened() as (peer, day89):
            resume(peer, incarnation, generation, "control_history_lost", 1)
            send_json_frame(peer, FrameType.CONTROL_DRAIN, {"watermark": 1})
            require(read(peer, FrameType.REFUSE)["reason"] == "control_history_lost", "day 89 refusal mismatch")
        reconcile("day89_control_history_lost", terminals, commits, incarnations)
        clock += DAY_NS
        with reopened() as (peer, _):
            resume(peer, incarnation, day89, "control_outcome_unknown", 0)
            peer.sendall(wire)
            require(read(peer, FrameType.REFUSE)["reason"] == "control_outcome_unknown", "day 90 refusal mismatch")
        retired, free = reconcile("day90_control_outcome_unknown", set(), set(), set())
        require(retired <= filled and (smoke or free > 0), "retirement did not return reusable pages")
    require((smoke or baseline < filled_sizes[0]) and filled_sizes[1] <= filled_sizes[0], "replacement banks did not reuse pages")
    emit(raw, "recovery_result", passed=True, baseline_bytes=baseline, filled_bytes=filled_sizes)
    verify_stopped(home)


def host_command(*argv):
    return subprocess.check_output(argv, text=True, timeout=5, env={**os.environ, "LC_ALL": "C"}).strip()


def cpu_ticks():
    if sys.platform == "linux":
        ticks = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        return sum(ticks), ticks[3]
    import ctypes

    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    ticks = (ctypes.c_uint * 4)()
    length = ctypes.c_uint(4)
    if lib.host_statistics(lib.mach_host_self(), 3, ticks, ctypes.byref(length)) != 0 or length.value != 4:
        raise RuntimeError("macOS CPU counters unavailable")
    return sum(ticks), ticks[2]


def power_thermal_swap():
    if sys.platform == "darwin":
        power = host_command("pmset", "-g", "batt").splitlines()[0]
        thermal = host_command("pmset", "-g", "therm").splitlines()
        vm = host_command("vm_stat")
        swap = [int(line.split(":", 1)[1].strip().rstrip(".")) for line in vm.splitlines()
                if line.startswith(("Swapins:", "Swapouts:"))]
        require(len(swap) == 2, "macOS swap counters unavailable")
        thermal_ok = (any("No thermal warning" in line for line in thermal)
                      and any("No performance warning" in line for line in thermal)
                      and all("CPU_Speed_Limit" not in line or line.split("=")[-1].strip() == "100" for line in thermal))
        return "'AC Power'" in power, thermal_ok, swap, {}, {"power": power, "thermal": thermal}

    sensors = Path("/sys/class/power_supply")
    supplies = {p.name: (p / "type").read_text().strip() for p in sensors.glob("*") if (p / "type").exists()}
    online = {name: (sensors / name / "online").read_text().strip() for name in supplies
              if (sensors / name / "online").exists()}
    ac = (any(value == "1" for value in online.values()) if online else "Battery" not in supplies.values())
    zones = {}
    for path in Path("/sys/class/thermal").glob("thermal_zone*"):
        if not (path / "temp").exists():
            continue
        temp = int((path / "temp").read_text())
        limits = [int(p.with_name(p.name.replace("_type", "_temp")).read_text())
                  for p in path.glob("trip_point_*_type") if p.read_text().strip() in ("passive", "hot", "critical")]
        zones[path.name] = [temp, min([85_000, *limits])]
    throttle = {str(p): int(p.read_text()) for p in Path("/sys/devices/system/cpu").glob("cpu*/thermal_throttle/*_throttle_count")}
    require(bool(zones or throttle), "Linux thermal evidence unavailable; run on a host with readable thermal sensors")
    swap_ticks = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return ac, all(temp < limit for temp, limit in zones.values()), [int(swap_ticks[k]) for k in ("pswpin", "pswpout")], throttle, {
        "power_supplies": supplies, "online": online, "thermal_zones": zones,
        "power_basis": "online-supply" if online else "no-reported-battery"}


def machine_details(output):
    if sys.platform == "darwin":
        hardware, ram, cpu = host_command("sysctl", "-n", "hw.model", "hw.memsize", "machdep.cpu.brand_string").splitlines()
        mounts = host_command("mount").splitlines()
        filesystem = {}
        for key, path in (("temporary", Path("/tmp")), ("output", output)):
            mount = host_command("df", str(path)).splitlines()[-1].split()[-1]
            filesystem[key] = next(line.split(" (")[1].split(",")[0] for line in mounts if f" on {mount} (" in line)
    else:
        fields = dict(line.split(":", 1) for line in Path("/proc/cpuinfo").read_text().splitlines() if ":" in line)
        cpu = fields.get("model name\t", platform.processor()).strip()
        hardware = next((p.read_text().strip() for p in (Path("/sys/class/dmi/id/product_name"),
                        Path("/sys/firmware/devicetree/base/model")) if p.exists()), platform.machine()).rstrip("\x00")
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        filesystem = {"temporary": host_command("stat", "-f", "-c", "%T", "/tmp"),
                      "output": host_command("stat", "-f", "-c", "%T", str(output))}
    return {"hardware": hardware, "cpu_model": cpu, "ram_bytes": int(ram), "filesystem": filesystem}


def other_workloads(group):
    # Do not record argv: unrelated processes can carry credentials there.
    patterns = ("otel receiver", "zeta.telemetry.receiver", "telemetry_capture_gate.py", "scripts/test-pr.sh",
                "pytest", "scripts/bench/", "stress-ng", "sysbench", "iperf", "fio ")
    others, stopped = [], []
    table = [line.split(None, 5) for line in host_command("ps", "-axo", "pid=,ppid=,pgid=,state=,%cpu=,command=").splitlines()]
    parents = {int(pid): int(ppid) for pid, ppid, *_ in table}
    ancestors = {os.getpid()}
    pid = os.getpid()
    while (pid := parents.get(pid, 0)) and pid not in ancestors:
        ancestors.add(pid)
    for pid, _, pgid, state, cpu, command in table:
        if int(pgid) == group:
            if state.startswith("T"):
                stopped.append(int(pid))
            continue
        if int(pid) in ancestors or command.startswith(("ps -axo", "/bin/ps -axo")):
            continue
        words = command.split()
        label = Path(words[0]).name
        if label in ("sh", "bash", "zsh") and len(words) > 1 and words[1] == "-c":
            continue  # the actual subprocesses, rather than shell wrappers
        matches = [pattern.strip() for pattern in patterns if pattern in command]
        if matches or float(cpu) >= 5:
            others.append({"pid": int(pid), "state": state, "cpu_percent": float(cpu), "workload": matches})
    return others, stopped


class HostValidity:
    def __init__(self, raw, output):
        self.raw = raw
        self.output = output
        self.previous = None
        self.load_since = None

    def sample(self, phase, group=None, *, quiet=False):
        stamp = time.monotonic()
        ac, thermal_ok, swap, throttle, evidence = power_thermal_swap()
        ticks, idle_ticks = cpu_ticks()
        load = os.getloadavg()
        previous = self.previous
        self.previous = (ticks, idle_ticks, swap, throttle)
        idle = None if not previous or ticks <= previous[0] else (idle_ticks - previous[1]) / (ticks - previous[0])
        others, stopped = other_workloads(group)
        disk = {label: shutil.disk_usage(path).free for label, path in (("temporary", "/tmp"), ("output", self.output))}
        reasons = []
        if not ac:
            reasons.append("not_ac_power")
        if not thermal_ok or (previous and previous[3] != throttle):
            reasons.append("thermal_warning_or_throttling")
        if previous and swap != previous[2]:
            reasons.append("swap_changed")
        if stopped:
            reasons.append("benchmark_group_stopped")
        if any(row["workload"] for row in others):
            reasons.append("unrelated_workload")
        high_load = load[0] > os.cpu_count() / 2
        if high_load and (quiet or any(row["cpu_percent"] >= 5 for row in others)):
            self.load_since = stamp if self.load_since is None else self.load_since
            if quiet or stamp - self.load_since > 5:
                reasons.append("unrelated_load")
        else:
            self.load_since = None
        if quiet and idle is not None and idle < .80:
            reasons.append("cpu_idle_below_80_percent")
        if min(disk.values()) < 20 * 1024**3:
            reasons.append("free_disk_below_20_gib")
        emit(self.raw, "host", phase=phase, monotonic_ns=int(stamp * 1e9), ac=ac, thermal_ok=thermal_ok,
             swap=swap, throttle=throttle, cpu_ticks=ticks, idle_ticks=idle_ticks, idle_fraction=idle, load=load,
             other_processes=others, stopped_processes=stopped, free_bytes=disk, validity_reasons=reasons, **evidence)
        self.raw.flush()
        return reasons

    def preflight(self, deadline, stopped):
        reasons = self.sample("preflight-start", quiet=True)
        start = time.monotonic()
        require(not reasons, f"preflight refused: {reasons}")
        while time.monotonic() - start < 30:
            time.sleep(1)
            require(time.monotonic() < deadline and not stopped, "qualification stopped or wall budget exhausted during preflight")
            reasons = self.sample("preflight-idle", quiet=True)
            require(not reasons, f"preflight refused: {reasons}")


@contextmanager
def interruption():
    stopped = []

    def requested(signum, _frame):
        stopped.append(signal.Signals(signum).name)

    handlers = {sig: signal.signal(sig, requested) for sig in STOP_SIGNALS}
    try:
        yield stopped
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


def group_exists(group):
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def supervised(argv, raw, log, work, deadline, stopped, host=None, *, phase):
    raw.flush()
    log.flush()
    proc = subprocess.Popen([sys.executable, __file__, *argv], cwd=ROOT, stdin=subprocess.DEVNULL,
                            stdout=raw, stderr=log, start_new_session=True,
                            env={**os.environ, "ZETA_HOME": str(work)})
    reasons = set()
    next_sample = 0
    try:
        while proc.poll() is None:
            require(not stopped, f"qualification interrupted: {stopped}")
            current = time.monotonic()
            require(current < deadline, f"{phase} exceeded its wall deadline")
            if host and current >= next_sample:
                reasons.update(host.sample(phase, group=proc.pid))
                next_sample = current + 1
            time.sleep(.1)
        if host:
            reasons.update(host.sample(f"{phase}-end", group=proc.pid))
        require(proc.returncode == 0, f"{phase} exited with {proc.returncode}; see raw events and run log")
    finally:
        interrupted = proc.poll() is None
        if interrupted:
            with suppress(ProcessLookupError):
                proc.send_signal(signal.SIGINT)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=8)
        leaked = group_exists(proc.pid)
        if leaked:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
                proc.wait(timeout=5)
                until = time.monotonic() + 2
                while group_exists(proc.pid) and time.monotonic() < until:
                    time.sleep(.05)
                if not group_exists(proc.pid):
                    break
        emit(raw, "process_tree", phase=phase, group=proc.pid, returncode=proc.returncode,
             interrupted=interrupted, residual_group_after_exit=leaked, group_gone=not group_exists(proc.pid))
        require(not group_exists(proc.pid), f"{phase} process tree did not exit")
        require(interrupted or not leaked, f"{phase} left benchmark descendants running")
    return sorted(reasons)


def run_pair(index, duration, smoke, run, raw, log, deadline, stopped, host):
    with tempfile.TemporaryDirectory(prefix="zg-", dir="/tmp") as work:
        work = Path(work)
        result = work / "result.json"
        reasons = supervised(["--provider", str(index), str(duration), str(int(smoke)), run, str(result)], raw, log,
                             work, min(deadline, time.monotonic() + duration * 2 + 90), stopped, host, phase=f"pair-{index}")
        return json.loads(result.read_text()), reasons


def checkout():
    return {"head": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
            "status": git("status", "--porcelain", "--untracked-files=all")}


def qualification(summary, raw, log, run, deadline, stopped, host):
    require(int(os.environ.get(PROVIDER_CONTEXT_ENV, "0")) > 0, "qualification requires a positive Ollama context")
    valid = []
    pending = []
    attempts = reruns = 0
    for target in STAGES:
        # First finish this stage's original slots; only then replay external-invalid slots.
        pending.extend((slot, None) for slot in range(len(valid), target))
        while pending:
            slot, original = pending.pop(0)
            if original is not None:
                require(reruns < MAX_RERUNS, "external invalid-pair rerun budget exhausted")
                reruns += 1
            require(time.monotonic() < deadline and not stopped, "qualification stopped or wall budget exhausted")
            item = {"attempt": attempts, "slot": slot, "rerun_of": original}
            summary["pairs"].append(item)
            emit(raw, "pair_attempt", **item)
            reports, reasons = run_pair(attempts, BLOCK_SECONDS, False, run, raw, log, deadline, stopped, host)
            failures = pair_failures(reports, False)
            item.update(reports=reports, external_validity_reasons=reasons, product_failures=failures,
                        verdict="product_fail" if failures else "external_invalid" if reasons else "valid")
            emit(raw, "pair_verdict", attempt=attempts, slot=slot, rerun_of=original, verdict=item["verdict"],
                 product_failures=failures, external_validity_reasons=reasons)
            require(not failures, f"scored block failed: {failures}")
            if reasons:
                pending.append((slot, attempts if original is None else original))
            else:
                valid.append(reports)
            attempts += 1
        require(len(valid) == target, "incorrect valid-pair stage count")
        scores = score_pairs(valid)
        summary["stages"].append(scores)
        emit(raw, "stage", **scores)
        if scores["outcome"] != "inconclusive":
            break
    summary.update(valid_pairs=len(valid), excluded_pairs=attempts - len(valid), reruns=reruns,
                   latency_outcome=scores["outcome"])
    require(scores["outcome"] == "pass", f"paired latency {scores['outcome']}")
    validate_supplemental(raw, log, deadline, stopped, host, smoke=False)


def validate_supplemental(raw, log, deadline, stopped, host, *, smoke):
    names = (*SIZES, "control_recovery")
    if os.environ.get(PROVIDER_CONTEXT_ENV):
        sys.path.insert(0, str(ROOT))
        from tests.support.provider_gate import MATRIX

        names += tuple(f"provider:{name}" for name in (*MATRIX, "outage"))
    for name in names:
        with tempfile.TemporaryDirectory(prefix="zg-", dir="/tmp") as work:
            reasons = supervised(["--validate", work, name, str(int(smoke))], raw, log, work,
                                 min(deadline, time.monotonic() + (540 if name.startswith("provider:") else 180)),
                                 stopped, host, phase=name)
            require(not reasons, f"external validity failed during {name}: {reasons}")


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
    parser.add_argument("--ollama-num-ctx", type=int, help="effective Ollama context (required for qualification)")
    parser.add_argument("--head", help="required full commit SHA for qualification")
    parser.add_argument("--pairs", type=int, default=FULL_PAIRS, choices=[FULL_PAIRS])
    parser.add_argument("--block-seconds", type=int, default=BLOCK_SECONDS, choices=[BLOCK_SECONDS])
    parser.add_argument("--smoke", action="store_true", help="miniature fixtures and one two-second pair; not qualification")
    parser.add_argument("--output", type=Path, required=True, help="new raw JSONL path; also writes .summary.json and .log")
    args = parser.parse_args()
    if args.ollama_num_ctx is None and not args.smoke:
        parser.error("--ollama-num-ctx is required for qualification")
    if args.ollama_num_ctx is not None and args.ollama_num_ctx <= 0:
        parser.error("--ollama-num-ctx must be positive")
    if args.ollama_num_ctx is not None:
        os.environ[PROVIDER_CONTEXT_ENV] = str(args.ollama_num_ctx)
    else:
        os.environ.pop(PROVIDER_CONTEXT_ENV, None)
    args.output = args.output.absolute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.output.with_suffix(".summary.json")
    log_path = args.output.with_suffix(".log")
    paths = (args.output, summary_path, log_path)
    if len(set(paths)) != 3 or any(os.path.lexists(p) for p in paths):
        parser.error("output paths must be distinct and must not exist")
    run = uuid.uuid4().hex[:16]
    summary = record("summary", run=run, pairs=[], stages=[])
    with interruption() as stopped:
        with args.output.open("x") as raw, log_path.open("x") as log:
            deadline = time.monotonic() + TOTAL_SECONDS
            try:
                conduct(args, summary, raw, log, run, deadline, stopped)
            except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve failed-run artifacts
                summary["error"] = str(exc)
                traceback.print_exc(file=log)
                emit(raw, "error", name=type(exc).__name__, detail=str(exc))
            sync_artifact(raw)
            sync_artifact(log)
        return publish_terminal_evidence(summary_path, summary, (args.output, log_path), stopped, smoke=args.smoke)


def sync_artifact(file):
    file.flush()
    os.fchmod(file.fileno(), 0o444)
    os.fsync(file.fileno())


def write_summary(file, summary):
    json.dump(summary, file, indent=2)
    file.write("\n")
    sync_artifact(file)


def publish_terminal_evidence(path, summary, artifacts, stopped, *, smoke):
    """Keep the final path nonqualifying until the CLI can commit and exit."""
    if not all(no_canary(artifact) for artifact in artifacts) or CANARY in json.dumps(summary).encode():
        summary["error"] = "synthetic canary found"
    if stopped:
        summary["error"] = f"interrupted: {stopped}"
    ok = "error" not in summary
    summary.update(qualification="not-qualified", passed_smoke=ok and smoke,
                   valid_pairs=sum(item.get("verdict") == "valid" for item in summary["pairs"]),
                   excluded_pairs=sum(item.get("verdict") == "external_invalid" for item in summary["pairs"]))
    with path.open("x") as baseline:
        write_summary(baseline, summary)
    # Persist the baseline name and the raw/log directory entries before staging a pass.
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    print(f"{'smoke (not qualification)' if smoke else 'platform qualification'} evidence: {path}", flush=True)
    if not ok or smoke:
        return 0 if ok and not stopped else 1

    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".qualification-", delete=False) as candidate:
            staged = Path(candidate.name)
            # Only the private candidate may say pass before the final check.
            write_summary(candidate, summary | {"qualification": "integrated-platform-pass"})
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
        try:
            if stopped or signal.sigpending() & STOP_SIGNALS:
                return 1
            os.replace(staged, path)
            # The commit is terminal. Do not unblock a pending stop or run Python
            # shutdown/cleanup after the qualifying summary becomes authoritative.
            os._exit(0)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def conduct(args, summary, raw, log, run, deadline, stopped):
    import zeta

    with bench_lock() as lock:
        start = checkout()
        metadata = start | {
            "import_path": zeta.__file__, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(), "argv": sys.argv[1:],
            "platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "machine": platform.machine(), "os_build": platform.version(), "wall_ns": time.time_ns(), "monotonic_ns": now(),
            "smoke": args.smoke, "ollama_num_ctx": args.ollama_num_ctx, "selected_mode": "receiver_child", "requested_head": args.head,
            "requested_pairs": args.pairs, "requested_block_seconds": args.block_seconds, "lock": lock,
            "stages": STAGES, "wall_budget_seconds": TOTAL_SECONDS, "external_rerun_budget": MAX_RERUNS,
        }
        summary.update({k: v for k, v in metadata.items() if k != "stages"}, scoring_stages=STAGES)
        emit(raw, "run", **metadata, run=run)
        try:
            require(sys.platform in ("linux", "darwin"), "benchmark requires Linux or macOS")
            require(not start["status"], "benchmark requires a clean checkout and output outside the tracked tree")
            require(Path(zeta.__file__).resolve().is_relative_to(ROOT / "src"), "zeta must import from this worktree")
            require((args.smoke and args.head is None) or args.head == start["head"], "pass --head with the exact full checkout SHA")
            details = machine_details(args.output.parent)
            summary.update(details)
            emit(raw, "machine", **details)
            if args.smoke:
                emit(raw, "preflight", quietness_scored=False)
                reports, _ = run_pair(0, 2, True, run, raw, log, deadline, stopped, None)
                summary["diagnostic_scores"] = score_pairs([reports])
                summary["pairs"].append({"attempt": 0, "verdict": "smoke", "reports": reports})
                summary["failures"] = pair_failures(reports, True)
                require(not summary["failures"], f"smoke block failed: {summary['failures']}")
                validate_supplemental(raw, log, deadline, stopped, None, smoke=True)
            else:
                host = HostValidity(raw, args.output.parent)
                host.preflight(deadline, stopped)
                qualification(summary, raw, log, run, deadline, stopped, host)
        finally:
            end = checkout()
            summary["end_checkout"] = end
            emit(raw, "end_checkout", **end, wall_ns=time.time_ns(), monotonic_ns=now())
            require(end == start and not end["status"], "benchmark did not end on the same clean head/tree")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--receiver"]:
        asyncio.run(serve(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])))
    elif sys.argv[1:2] == ["--provider"]:
        _, _, index, duration, smoke, run, result = sys.argv
        reports = asyncio.run(pair(int(index), int(duration), bool(int(smoke)), run, sys.stdout, sys.stderr))
        Path(result).write_text(json.dumps(reports))
    elif sys.argv[1:2] == ["--validate"]:
        _, _, work, name, smoke = sys.argv
        home = Path(work)
        if name == "control_recovery":
            control_recovery(home, sys.stdout, smoke=bool(int(smoke)))
        elif name.startswith("provider:"):
            sys.path.insert(0, str(ROOT))
            asyncio.run(validate_provider(home, name.removeprefix("provider:"), bool(int(smoke)),
                                          int(os.environ[PROVIDER_CONTEXT_ENV]), sys.stdout, sys.stderr))
        else:
            asyncio.run(validate_fixture(home, name, bool(int(smoke)), sys.stdout, sys.stderr))
    else:
        raise SystemExit(main())
