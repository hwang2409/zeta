"""The receiver's one HTTP app: OTLP ingest and health. Reads go through ``zeta serve``."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import queue
import signal
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .. import AUTHORITY
from ..health import Kind, Outcome, ProcessHealth, Reason
from ..runtime import _RATE_WARN_INTERVAL, _Bucket, _lru_bucket
from ..spool import CAPTURE_PROTOCOL, CapacityRefused
from .capacity import SAMPLE_INTERVAL_SECONDS
from .control import ControlRefused
from .projector import MAX_BODY_BYTES, Reject, project_request
from .store import SCHEMA_VERSION, Writer

_SECURITY_HEADERS = [
    (b"content-security-policy", (
        b"default-src 'none'; frame-ancestors 'none'"
    )),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"cache-control", b"no-store"),
]


class IdleTimer:
    """Time since the last ingest or ``/health`` request; ``seconds=math.inf`` never expires.

    ``expire_now`` (a granted capture RETIRE) is sticky: a later request does not undo it.
    """

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.seconds, self._clock = seconds, clock
        self._last = clock()
        self._retired = False

    def touch(self) -> None:
        self._last = self._clock()

    def expire_now(self) -> None:
        self._retired = True

    def expired(self) -> bool:
        return self._retired or self._clock() - self._last >= self.seconds


class IdleExitServer(uvicorn.Server):
    """A uvicorn server that shuts down gracefully, like on SIGTERM, once ``idle`` expires."""

    def __init__(self, config: uvicorn.Config, idle: IdleTimer) -> None:
        super().__init__(config)
        self._idle = idle
        self.exit_signal: int | None = None

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self.exit_signal = sig
        super().handle_exit(sig, frame)

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        # Uvicorn re-raises captured signals when run() returns. We must finish
        # the guard under receiver.lock before allowing a normal process exit.
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        handlers = {sig: signal.signal(sig, self.handle_exit) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            yield
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    async def on_tick(self, counter: int) -> bool:
        return await super().on_tick(counter) or self._idle.expired()


# Receiver span bounds (ZETA-604) as (burst, refill per second). The producer bound
# (runtime._SpanRateLimit) covers only producers of this build and still lets a non-agent runaway
# write 20 spans/s per trace. The normal home-wide peak is 16,550 spans/h (about 4.6/s) for all
# sessions together, so one session refilling at 5/s (18,000/h) never drops in normal use, and the
# 5,000 burst covers more than two producer trace bursts (2,000). A runaway session is held to 5/s.
_SESSION_BUCKET = (5_000, 5.0)
# All spans with no session share one bucket with the session numbers, so a producer cannot escape
# the bound by sending each span in a new trace. serve and mcp spans carry no session and grow with
# normal work, so this bucket must also sit above the 4.6/s home-wide peak for all spans.
_rate_logger = logging.getLogger(__name__)


class _SessionSpanLimit:
    """Drops projected span rows past their session's token bucket; rows with no session share one bucket.

    Only the event loop calls ``admit``, so it takes no lock. Session keys are least-recently-used
    first out past ``_RATE_KEYS_MAX``; a forgotten session starts again with a full bucket."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()
        self._sessionless = _Bucket(_SESSION_BUCKET[0], clock())
        self._warned = float("-inf")

    def __len__(self) -> int:
        return len(self._buckets)

    def admit(self, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """The rows within their bucket, and the number dropped."""
        now = self._clock()
        kept = []
        for row in rows:
            session = row["session_id"]
            if session is None:
                bucket, limit = self._sessionless, _SESSION_BUCKET
            else:
                bucket, limit = _lru_bucket(self._buckets, session, _SESSION_BUCKET[0], now), _SESSION_BUCKET
            if bucket.refill(*limit, now):
                bucket.tokens -= 1.0
                kept.append(row)
        dropped = len(rows) - len(kept)
        if dropped and now - self._warned >= _RATE_WARN_INTERVAL:
            self._warned = now
            _rate_logger.warning("telemetry receiver span limit reached; dropping spans")
        return kept, dropped


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


class _Guard:
    """Refuses any request not addressed to the exact loopback authority, and adds security headers.

    The exact ``Host`` check stops DNS-rebinding pages; a present ``Origin`` must be the receiver's own.
    """

    def __init__(self, app: Any, health: ProcessHealth, authority: str) -> None:
        self.app = app
        self.health = health
        self.authority = authority

    def _reject(self, scope: Any, reason: Reason, status: int, message: str) -> JSONResponse:
        if scope["path"] == "/v1/traces" and scope["method"] == "POST":
            self.health.counts.add(Kind.REQUEST, Outcome.REJECTED, reason)
        return _error(status, message)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *_SECURITY_HEADERS]
            await send(message)

        headers = Headers(scope=scope)
        origins = headers.getlist("origin")
        if headers.getlist("host") != [self.authority]:
            await self._reject(scope, Reason.INVALID_HOST, 400, "invalid host")(scope, receive, send_with_headers)
        elif origins and origins != [f"http://{self.authority}"]:
            await self._reject(scope, Reason.INVALID_ORIGIN, 403, "invalid origin")(scope, receive, send_with_headers)
        else:
            await self.app(scope, receive, send_with_headers)


def create_app(
    directory: Path,
    home_id: str,
    idle: IdleTimer | None = None,
    *,
    authority: str = AUTHORITY,
    capture_factory=None,
    capture_health: Callable[[], dict[str, Any] | None] | None = None,
    max_bytes: int | None = None,
    sample_interval: float = SAMPLE_INTERVAL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> Starlette:
    """Build the app; during its lifespan the writer thread migrates ``directory/telemetry.sqlite3`` and catches up.

    Each ingest and ``/health`` request touches ``idle``. ``clock`` drives the per-session span bound.
    """
    idle = idle or IdleTimer(math.inf)
    process_health = ProcessHealth()
    writer = Writer(
        directory / "telemetry.sqlite3",
        counts=process_health.counts,
        max_bytes=max_bytes,
        sample_interval=sample_interval,
    )
    accepting = True
    capture = None
    dropped_foreign_home = 0  # spans from another zeta home's exporter; only the count is kept
    span_limit = _SessionSpanLimit(clock)

    last_ingest_ns = None

    def reject(reason: Reason, status: int, message: str) -> JSONResponse:
        process_health.counts.add(Kind.REQUEST, Outcome.REJECTED, reason)
        return _error(status, message)

    async def ingest(request: Request) -> Response:
        nonlocal dropped_foreign_home, last_ingest_ns
        idle.touch()
        last_ingest_ns = time.time_ns()
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type != "application/x-protobuf":
            return reject(Reason.MEDIA_TYPE, 415, "content type must be application/x-protobuf")
        if request.headers.get("content-encoding", "identity").strip().lower() != "identity":
            return reject(Reason.ENCODING, 415, "compressed bodies are not accepted")
        declared = request.headers.get("content-length")
        if declared is not None and (not declared.isascii() or not declared.isdigit() or len(declared) > 20 or int(declared) > MAX_BODY_BYTES):
            return reject(Reason.OVERSIZE, 413, "body too large")
        if not accepting:
            return reject(Reason.STOPPING, 503, "receiver stopping")
        if not writer.capacity.admits_raw():
            return reject(Reason.CAPACITY_REFUSED, 503, "capacity_refused")
        body = bytearray()
        try:
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    return reject(Reason.OVERSIZE, 413, "body too large")
                body += chunk
        except ClientDisconnect:
            return reject(Reason.DISCONNECTED, 400, "client disconnected")
        try:
            rows, foreign = await asyncio.to_thread(project_request, bytes(body), home_id)
        except Reject as exc:
            return reject(Reason.INVALID_BATCH, 400, str(exc))
        dropped_foreign_home += foreign
        process_health.counts.add(Kind.SPAN, Outcome.DROPPED, Reason.FOREIGN_HOME, foreign)
        # dropped rows are not retried: the request is accepted with a partial success below
        rows, limited = span_limit.admit(rows)
        try:
            committed = writer.submit(rows, wire_bytes=len(body))
        except queue.Full:
            process_health.counts.add(Kind.SPAN, Outcome.DROPPED, Reason.QUEUE_FULL, len(rows))
            return reject(Reason.QUEUE_FULL, 503, "receiver busy")
        except ControlRefused:
            process_health.counts.add(Kind.SPAN, Outcome.DROPPED, Reason.STOPPING, len(rows))
            return reject(Reason.STOPPING, 503, "receiver writer stopped")
        try:
            await committed
        except CapacityRefused:
            return reject(Reason.CAPACITY_REFUSED, 503, "capacity_refused")
        except Exception:  # noqa: BLE001 - writer failure is a retryable refusal
            process_health.counts.add(Kind.REQUEST, Outcome.FAILED, Reason.STORE_FAILED)
            return _error(503, "receiver could not store the batch")
        process_health.counts.add(Kind.REQUEST, Outcome.ACCEPTED, Reason.OK)
        # counted only once committed: a 503 above makes the producer retry, and the retry counts its own drops
        process_health.counts.add(Kind.SPAN, Outcome.DROPPED, Reason.RATE_LIMITED, limited)
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
            ExportTraceServiceResponse,
        )

        response = ExportTraceServiceResponse()
        reasons = []
        if foreign:
            reasons.append("foreign_home")
        if limited:
            reasons.append("rate_limited")
        if reasons:
            response.partial_success.rejected_spans = foreign + limited
            response.partial_success.error_message = ", ".join(reasons)
        return Response(response.SerializeToString(), media_type="application/x-protobuf")

    async def health(request: Request) -> Response:
        idle.touch()
        depth, high_water = writer.queue_health()
        capture_snapshot = (
            capture_health()
            if capture_health is not None
            else (None if capture is None else capture.health_snapshot)
        )
        ready = writer.alive
        return JSONResponse({
            "health": {
                "receiver": process_health.view(depth, queue_byte_high_water=high_water, last_ingest_ns=last_ingest_ns),
            },
            "home_id": home_id,
            "schema_version": SCHEMA_VERSION,
            "protocol": "http/protobuf",
            "capture_protocol": CAPTURE_PROTOCOL,
            "otlp_url": f"http://{authority}/v1/traces",
            "ready": ready,
            "not_ready_reason": None if ready else "writer_stopped",
            "storage": writer.storage_status,
            "capture": capture_snapshot,
            "dropped": {"foreign_home": dropped_foreign_home},
        })

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        nonlocal accepting, capture
        capture = capture_factory(writer) if capture_factory is not None else None
        app.state.capture = capture
        capture_start_attempted = False
        try:
            await asyncio.to_thread(writer.start)
            if capture is not None:
                capture_start_attempted = True
                try:
                    await asyncio.to_thread(capture.start)
                except Exception:  # OTLP ingest stays up; capture health shows the failed state
                    logging.getLogger(__name__).exception("capture server failed to start; serving OTLP only")
            await asyncio.to_thread(writer.start_capacity_timer)
            yield
        finally:
            accepting = False
            await asyncio.to_thread(writer.stop_capacity_timer)
            capture_stopped = not capture_start_attempted
            try:
                if capture_start_attempted:
                    capture_stopped = await asyncio.to_thread(capture.close)
            finally:
                await asyncio.to_thread(writer.close)
            app.state.write_owners_stopped = capture_stopped and writer.stopped

    routes = [
        Route("/v1/traces", ingest, methods=["POST"]),
        Route("/health", health, methods=["GET"]),
    ]
    app = Starlette(routes=routes, middleware=[Middleware(_Guard, health=process_health, authority=authority)], lifespan=lifespan)
    app.state.write_owners_stopped = False
    app.state.writer = writer
    app.state.span_limit = span_limit
    return app
