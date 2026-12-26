"""Non-copier benchmark primitives shared by exploratory sandbox and attested replay.

This module contains only stdlib code and never imports or defines any home/session
copier (`copy_replay_home`) or production `zeta` modules, so attested `--replay-home`
and receipt-only scorer modes can reuse stub, summary, guard, and atomic publication
helpers without bringing any copy path into the process.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import http.server
import json
import math
import os
import secrets
import signal
import socketserver
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

STUB_PROVIDER = "ollama"
STUB_MODEL = "bench-stub"
CREDENTIAL_MARKERS = ("ANTHROPIC", "OPENAI", "CLAUDE", "CODEX")
CREDENTIAL_SUFFIXES = ("API_KEY", "_TOKEN", "_SECRET", "PASSWORD")

# Runs in-process (exec) and in every child (as sitecustomize). Any connect or name
# lookup to a non-local host, or a keychain read, is logged and refused, so no
# provider credential or endpoint can be reached even through a fallback path.
GUARD_SOURCE = """
import os as _os, sys as _sys
_guard_log = _os.environ.get("ZETA_BENCH_GUARD_LOG")
if _guard_log:
    _guard_local = {"127.0.0.1", "localhost", "::1"}
    def _guard_deny(what):
        with open(_guard_log, "a") as handle:
            handle.write(f"pid {_os.getpid()}: {what}\\n")
        raise PermissionError(f"zeta bench network guard refused {what}")
    def _guard_hook(event, args):
        if event == "socket.connect":
            address = args[1]
            if isinstance(address, tuple) and address[0] not in _guard_local:
                _guard_deny(f"connect {address!r}")
        elif event == "socket.getaddrinfo":
            host = args[0]
            if isinstance(host, bytes):
                host = host.decode(errors="replace")
            if host and host not in _guard_local:
                _guard_deny(f"resolve {host!r}")
        elif event == "subprocess.Popen":
            argv = args[1]
            first = args[0] or (argv[0] if isinstance(argv, (list, tuple)) and argv else argv)
            if first and _os.path.basename(_os.fsdecode(first)) == "security":
                _guard_deny("keychain read")
    _sys.addaudithook(_guard_hook)
"""


def is_credential_name(name: str) -> bool:
    upper = name.upper()
    return (
        any(marker in upper for marker in CREDENTIAL_MARKERS)
        or upper.endswith(CREDENTIAL_SUFFIXES)
        or upper == "ZETA_ALLOW_API_KEY"
    )


def load1() -> float:
    return round(os.getloadavg()[0], 2)


def timed(fn: Callable[[], Any]) -> tuple[Any, tuple[float, float]]:
    """Run fn once; return its value and one (elapsed ms, 1-minute load) sample."""
    started = time.perf_counter_ns()
    value = fn()
    return value, ((time.perf_counter_ns() - started) / 1e6, load1())


def summary(samples: list[tuple[float, float]]) -> dict[str, Any]:
    """p50/p95 from the elapsed values; every sample keeps its own load reading."""
    if not samples:
        return {"n": 0}
    ordered = sorted(ms for ms, _ in samples)
    loads = [load for _, load in samples]
    return {
        "n": len(ordered),
        "p50_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
        "load_range": [min(loads), max(loads)],
        "samples": [[round(ms, 3), load] for ms, load in samples],
    }


def pin_stub_provider(session: Path) -> dict[str, Any]:
    """Point a copied session at the local stub; return the copy's metadata."""
    meta_path = session / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # Resume uses the provider stored here, not the CLI or constructor provider.
    meta.update(provider=STUB_PROVIDER, model=STUB_MODEL, selected_accounts={})
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


class _LoopbackHTTPServer(http.server.ThreadingHTTPServer):
    """Skip `server_bind`'s `socket.getfqdn`, which blocks ~35 s on macOS CI
    runners (ZETA-91); same class as tests/support/http_servers.py."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = "localhost"
        self.server_port = self.server_address[1]


@dataclass(frozen=True, slots=True)
class ScriptedResponse:
    """One deterministic NDJSON reply frame schedule for StubOllama."""

    content_frames: int
    prompt: str
    frame_interval_seconds: float = 0.0
    content_text: str = ". "


class StubOllama:
    """A local Ollama-compatible server, so the production client streams over HTTP."""

    def __init__(
        self,
        *,
        scripted_responses: list[ScriptedResponse] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.requests: list[int] = []  # perf_counter_ns at request-line arrival
        self.completions: list[int] = []  # perf_counter_ns after terminal frame flush
        self.response_frames: list[int] = []  # content frames emitted per chat request
        self.unexpected_requests = 0
        self.lookups = 0  # model lookups (/api/show), e.g. one per resume
        self.stream_seconds: list[float] = []  # per-request stream length; default 0
        self._scripted: list[ScriptedResponse] | None = (
            list(scripted_responses) if scripted_responses is not None else None
        )
        self.finished = threading.Event()
        self.on_request: Callable[[], None] | None = None
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _line(self, content: str, done: bool) -> None:
                frame: dict[str, Any] = {
                    "message": {"role": "assistant", "content": content},
                    "done": done,
                }
                if done:
                    frame.update(done_reason="stop", prompt_eval_count=1, eval_count=1)
                self.wfile.write(json.dumps(frame).encode("utf-8") + b"\n")
                self.wfile.flush()

            def _matches(self, body: bytes, prompt: str) -> bool:
                if self.path != "/api/chat":
                    return False
                try:
                    messages = json.loads(body)["messages"]
                    # The exact tagged turn must occur once. The adapter can place
                    # other user-role rows after it, so position is not identity.
                    return sum(msg["role"] == "user" and msg["content"] == prompt for msg in messages) == 1
                except (KeyError, TypeError, ValueError):
                    return False

            def do_GET(self) -> None:
                # The OpenAI-compatible catalog for eviction replay windows.
                if urlsplit(self.path).path != "/v1/models":
                    self.send_error(404)
                    return
                reply = b'{"data":[{"id":"known","context_length":32768}]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def do_POST(self) -> None:
                arrived = time.perf_counter_ns()
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path == "/api/show":
                    with stub._lock:
                        stub.lookups += 1
                    reply = json.dumps(
                        {"model_info": {"stub.context_length": 400000}}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(reply)))
                    self.end_headers()
                    self.wfile.write(reply)
                    return

                spec: ScriptedResponse | None = None
                with stub._lock:
                    stub.requests.append(arrived)
                    if stub._scripted is not None:
                        if not stub._scripted:
                            stub.unexpected_requests += 1
                            exhausted = True
                        else:
                            spec = stub._scripted.pop(0)
                            exhausted = False
                    else:
                        exhausted = False
                if spec is not None and not self._matches(body, spec.prompt):
                    with stub._lock:
                        stub.unexpected_requests += 1
                    exhausted = True
                if stub.on_request is not None:
                    stub.on_request()
                if exhausted:
                    body = b'{"error":"unexpected scripted request"}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    stub.finished.set()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                frames_sent = 0
                if spec is not None:
                    origin = time.monotonic()
                    for index in range(spec.content_frames):
                        if index and spec.frame_interval_seconds:
                            remaining = origin + index * spec.frame_interval_seconds - time.monotonic()
                            if remaining > 0:
                                time.sleep(remaining)
                        self._line(spec.content_text, False)
                        frames_sent += 1
                else:
                    seconds = stub.stream_seconds.pop(0) if stub.stream_seconds else 0.0
                    deadline = time.monotonic() + seconds
                    while True:
                        self._line(". ", False)  # dots keep typed letters distinguishable
                        frames_sent += 1
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.05)
                self._line("", True)
                completed_at = time.perf_counter_ns()
                with stub._lock:
                    stub.response_frames.append(frames_sent)
                    stub.completions.append(completed_at)
                stub.finished.set()

        self.server = _LoopbackHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def stop_process_group(process: subprocess.Popen[Any]) -> None:
    """SIGTERM the group, wait, then SIGKILL what is left of it and wait again."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # Also reaches descendants that outlived the group leader.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _rename_exclusive(dir_fd: int, source: str, target: str) -> None:
    # rename(2) silently clobbers, while linking has a crash window in which
    # the final receipt still has two links. Both supported hosts have an
    # exclusive same-directory rename operation.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flags = libc.renameatx_np, 0x4  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        rename, flags = libc.renameat2, 1  # RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "exclusive rename is unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(dir_fd, os.fsencode(source), dir_fd, os.fsencode(target), flags):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), target)


_EXIT_SIGNALS = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)


class _Interrupted(BaseException):
    """Unwind preparation once; ordinary workload error handlers must not catch it."""


def publish_json_exclusive(
    path: Path,
    prepare: Callable[[], dict[str, Any]],
    *,
    temporary: Path | None = None,
    interrupted_receipt: Callable[[], dict[str, Any]] | None = None,
) -> bool:
    """Prepare and publish terminal evidence; return whether it passed.

    A signal can unwind preparation, but only latches once publication starts.
    After the exclusive rename is durable, withdraw an interrupted publication
    before returning. Receipts then commit a failed row; summaries stay absent.
    Only this invocation's own final entry may be withdrawn.
    """
    tmp = temporary or path.with_name(f".{path.name}.{secrets.token_hex(16)}.tmp")
    if tmp.parent != path.parent or tmp == path:
        raise ValueError("output staging must be a distinct sibling")
    interrupted = preparing = False

    def latch(_sig: int, _frame: object) -> None:
        nonlocal interrupted
        first = not interrupted
        interrupted = True
        if first and preparing:
            raise _Interrupted

    with contextlib.ExitStack() as handlers:
        for sig in _EXIT_SIGNALS:
            handlers.callback(signal.signal, sig, signal.signal(sig, latch))
        try:
            try:
                preparing = True
                if not interrupted:
                    payload = prepare()
            finally:
                preparing = False
        except _Interrupted:
            pass

        publish_candidate = not interrupted
        if not publish_candidate and interrupted_receipt is None:
            return False
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if publish_candidate:
                _commit_json(dir_fd, tmp.name, path.name, payload)
                if not interrupted:
                    return payload["verdict"] == "passed"
                _withdraw_json(dir_fd, path.name)
            if interrupted_receipt is not None:
                _commit_json(dir_fd, tmp.name, path.name, interrupted_receipt())
            return False
        finally:
            os.close(dir_fd)


def _commit_json(dir_fd: int, tmp: str, final: str, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        _rename_exclusive(dir_fd, tmp, final)
    except BaseException:
        os.unlink(tmp, dir_fd=dir_fd)
        raise
    try:
        os.fsync(dir_fd)
    except OSError:
        _withdraw_json(dir_fd, final)
        raise


def _withdraw_json(dir_fd: int, final: str) -> None:
    os.unlink(final, dir_fd=dir_fd)
    os.fsync(dir_fd)
