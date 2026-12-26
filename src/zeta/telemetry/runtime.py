"""Enabled telemetry implementation. imports from this module stay lazy."""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Mapping
from contextlib import contextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import SpanHandle, TelemetryError, TelemetryStatus
from .attributes import GEN_AI_PROVIDER_NAMES, RESERVED_CONTENT_ATTRIBUTES
from .errors import ERROR_CODES, error_code
from .health import Kind, Outcome, ProcessHealth, Reason

_OPERATION_ATTRIBUTE_KEYS = {
    "agent": frozenset({"gen_ai.operation.name", "zeta.agent.name", "gen_ai.conversation.id", "gen_ai.request.model", "zeta.agent.depth", "zeta.background", "zeta.agent.run_id", "zeta.agent.parent_run_id"}),
    "turn": frozenset({"gen_ai.conversation.id", "zeta.turn.number", "zeta.notification"}),
    "inference": frozenset({"gen_ai.operation.name", "gen_ai.provider.name", "gen_ai.request.model", "gen_ai.conversation.id", "zeta.stream"}),
    "tool": frozenset({"gen_ai.operation.name", "zeta.tool.name", "zeta.tool.type", "zeta.tool.call.id", "zeta.agent.name", "gen_ai.conversation.id"}),
    "context": frozenset({"zeta.emergency", "zeta.tokens.before", "zeta.tokens.after"}),
    "serve": frozenset({"rpc.system", "rpc.method"}),
    "mcp": frozenset({"mcp.method.name", "zeta.mcp.server.name", "gen_ai.tool.name", "gen_ai.prompt.name", "mcp.protocol.version", "jsonrpc.request.id"}),
}
_EVENT_ATTRIBUTE_KEYS = {"gen_ai.client.retry": frozenset({"gen_ai.retry.attempt", "gen_ai.retry.reason", "gen_ai.retry.delay", "gen_ai.retry.after"}), "zeta.approval.requested": frozenset({"decision", "scope"}), "zeta.approval.resolved": frozenset({"decision", "scope", "duration"}), "zeta.serve.invalid_propagation": frozenset()}
_ALLOWED_ATTRIBUTE_KEYS = frozenset().union(*_OPERATION_ATTRIBUTE_KEYS.values(), {"error.type", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "gen_ai.usage.total_tokens", "gen_ai.response.model", "gen_ai.response.finish_reasons", "zeta.tool.call.arguments.size", "zeta.tool.call.result.size", "zeta.tool.count", "zeta.error.code", "zeta.outcome", "gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_creation.input_tokens", "zeta.response.time_to_first_token", "zeta.retry.count"})
# Closed sets mirror repository values; tests/telemetry/test_telemetry.py checks each mirror against its source.
# provider names are the GenAI values; the facade maps every catalog provider onto them.
_PROVIDERS = frozenset(GEN_AI_PROVIDER_NAMES.values())
_OPERATION_NAMES = frozenset({"invoke_agent", "chat", "execute_tool"})
# zeta-owned tool families; no repository enum exists yet (slice 3a is the first caller).
_TOOL_TYPES = frozenset({"function", "computer", "mcp", "agent"})
# stop_reason literals set in providers/codex.py and providers/ollama.py, plus the Anthropic API's
# message_delta stop_reason values that providers/anthropic.py passes through unchanged.
_FINISH_REASONS = frozenset({"end_turn", "max_tokens", "tool_use", "content_filter", "refusal", "stop_sequence", "pause_turn", "model_context_window_exceeded"})
# RetryPlan.reason values from CompletionRetryBudget.plan() and retry_reason() in providers/completion.py.
_RETRY_REASONS = frozenset({
    "subscription_limit", "stream_error", "stream_stall", "stream_inconsistent", "overloaded_error",
    "rate_limit_error", "server_error", "http_error", "transport_error", "backend_error", "account_lock_timeout",
})
# how an invoke_agent run or a turn ended: the loop's own ends (agent/notifications.py), plus
# "redispatched" for a turn the loop restarted without TURN_END.
_OUTCOMES = frozenset({"finished", "failed", "cancelled", "interrupted", "turn_limit", "redispatched"})
# core.approval.ApprovalDecision values plus server.protocol.ApprovalDecision values.
_APPROVAL_DECISIONS = frozenset({"allow", "deny", "ask", "approve"})
# server.protocol.APPROVAL_SCOPES.
_APPROVAL_SCOPES = frozenset({"once", "always_tool"})


def _serve_methods() -> frozenset[str]:
    # one source: the served method table, plus hello, which the connection routes before that table
    from ..server.protocol import served_methods

    return frozenset({"hello", *(descriptor.wire for descriptor in served_methods())})


_SERVE_METHODS = _serve_methods()
# the caller methods that carry a trace context; zeta.mcp.client.CALLER_METHODS is the source.
_MCP_METHODS = frozenset({"tools/call", "prompts/get", "resources/list", "resources/read"})
# MCP protocol versions are dates (2025-06-18); zeta's JSON-RPC request ids are positive integers.
_MCP_PROTOCOL = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_REQUEST_ID = re.compile(r"[0-9]{1,19}\Z")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
# a session id, or a child agent instance id: the root session id plus ":<n>" per nesting level.
_SESSION_ID = re.compile(r"[0-9a-f]{32}(?::[1-9][0-9]{0,8}){0,5}\Z")
_RUN_ID = re.compile(r"[0-9a-f]{32}(?::[1-9][0-9]{0,8}){1,5}\Z")
_TOOL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}(?:__[A-Za-z0-9][A-Za-z0-9_-]{0,127})?\Z")
_CALL_ID = re.compile(r"(?=.{1,128}\Z)(?:toolu_[A-Za-z0-9_-]+|call_[A-Za-z0-9_-]+|fc_[A-Za-z0-9_-]+|ollama-[0-9a-f-]+|inline-[0-9a-f-]+)\Z")
# catalog ids and ollama names: [host/][namespace/]model[:tag], e.g. locally-created-model, qwen3:4b, hf.co/user/model:Q4_K_M.
_MODEL = re.compile(r"(?=.{1,128}\Z)(?:[A-Za-z0-9][A-Za-z0-9_.-]*/){0,2}[A-Za-z0-9][A-Za-z0-9_.-]*(?::[A-Za-z0-9_.-]+)?\Z")
_PYTHON_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
_STRING_RULES = {
    "gen_ai.operation.name": _OPERATION_NAMES, "gen_ai.provider.name": _PROVIDERS, "gen_ai.conversation.id": _SESSION_ID,
    "gen_ai.request.model": _MODEL, "gen_ai.response.model": _MODEL, "zeta.agent.name": _IDENTIFIER,
    "zeta.tool.name": _TOOL_NAME, "zeta.tool.type": _TOOL_TYPES, "zeta.tool.call.id": _CALL_ID,
    "gen_ai.response.finish_reasons": _FINISH_REASONS, "gen_ai.retry.reason": _RETRY_REASONS,
    "zeta.agent.run_id": _RUN_ID, "zeta.agent.parent_run_id": _RUN_ID,
    "zeta.error.code": ERROR_CODES, "zeta.outcome": _OUTCOMES, "decision": _APPROVAL_DECISIONS, "scope": _APPROVAL_SCOPES, "error.type": _PYTHON_NAME,
    "rpc.system": frozenset({"jsonrpc"}), "rpc.method": _SERVE_METHODS,
    "mcp.method.name": _MCP_METHODS, "zeta.mcp.server.name": _IDENTIFIER, "gen_ai.tool.name": _IDENTIFIER,
    "gen_ai.prompt.name": _IDENTIFIER, "mcp.protocol.version": _MCP_PROTOCOL, "jsonrpc.request.id": _REQUEST_ID,
}
_INT_KEYS = frozenset({"gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "gen_ai.usage.total_tokens", "zeta.tool.call.arguments.size", "zeta.tool.call.result.size", "zeta.agent.depth", "zeta.turn.number", "zeta.tool.count", "zeta.tokens.before", "zeta.tokens.after", "gen_ai.retry.attempt", "gen_ai.retry.delay", "duration", "gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_creation.input_tokens", "zeta.response.time_to_first_token", "zeta.retry.count"})
_BOOL_KEYS = frozenset({"zeta.background", "zeta.notification", "zeta.stream", "zeta.emergency", "gen_ai.retry.after"})


def _field_value(key: str, value: object) -> object:
    if key in _INT_KEYS:
        return value if type(value) is int and value >= 0 else 0
    if key in _BOOL_KEYS:
        return value if type(value) is bool else False
    rule = _STRING_RULES[key]
    if not isinstance(value, str) or any(name in value for name in RESERVED_CONTENT_ATTRIBUTES):
        return "_invalid"
    if isinstance(rule, frozenset):
        return value if value in rule else "_invalid"
    return value if rule.fullmatch(value) else "_invalid"


def _safe_attributes(attributes: Mapping[str, object] | None, allowed_keys: frozenset[str]) -> dict[str, object]:
    return {key: _field_value(key, value) if isinstance(value, (str, int, bool)) else "_invalid" for key, value in (attributes or {}).items() if key in allowed_keys and value is not None}


# This is the single owner of the loopback endpoint policy.
def validate_loopback_endpoint(endpoint: str) -> str:
    try:
        parsed = urlsplit(endpoint)
        host = parsed.hostname
        address = ipaddress.ip_address(host) if host else None
        port = parsed.port
        if port is not None and not 0 <= port <= 65535:
            raise ValueError
        if (
            parsed.scheme not in {"http", "https"}
            or address is None
            or not address.is_loopback
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
    except (AttributeError, TypeError, ValueError):
        raise TelemetryError("otel.endpoint must be an http(s) URL with a literal loopback host") from None
    return endpoint


class StatusCell:
    """A one-slot handoff from the exporter thread to the event-loop owner."""

    def __init__(self) -> None:
        self._values: deque[tuple[str, int]] = deque(maxlen=1)

    def publish(self, state: str) -> None:
        self._values.append((state, time.time_ns()))

    def read(self) -> tuple[str, int] | None:
        """The latest export state and when it was published, or None when nothing is new."""
        return self._values.pop() if self._values else None


class _SpanHandle(SpanHandle):
    """Owns one span through ``scope``; with no scope it only enriches ``span``, whose owner ends it."""

    def __init__(self, scope: object | None, span: object | None = None) -> None:
        super().__init__(self)
        self._scope = scope
        self._span: object | None = span

    def enter(self) -> None:
        if self._scope is not None:
            self._span = self._scope.__enter__()

    def exit(self, exc_type: object, exc: object, traceback: object) -> bool:
        if self._scope is None:
            return False
        if exc_type is not None and isinstance(exc, BaseException):
            self.fail(exc)
        self._scope.__exit__(None, None, None)
        return False

    def _set(self, name: str, value: object) -> None:
        if name not in _ALLOWED_ATTRIBUTE_KEYS:
            return
        self._span.set_attribute(name, _field_value(name, value))

    def set_usage(self, *, input_tokens: int, output_tokens: int, total_tokens: int, cache_read_tokens: int | None = None, cache_write_tokens: int | None = None) -> None:
        self._set("gen_ai.usage.input_tokens", input_tokens)
        self._set("gen_ai.usage.output_tokens", output_tokens)
        self._set("gen_ai.usage.total_tokens", total_tokens)
        # unreported cache counts stay absent: 0 would claim the provider reported no cache use
        if cache_read_tokens is not None:
            self._set("gen_ai.usage.cache_read.input_tokens", cache_read_tokens)
        if cache_write_tokens is not None:
            self._set("gen_ai.usage.cache_creation.input_tokens", cache_write_tokens)

    def set_response(self, *, finish_reason: str | None = None, model: str | None = None, ttft_ns: int | None = None, retry_count: int | None = None) -> None:
        if model is not None:
            self._set("gen_ai.response.model", model)
        if finish_reason is not None:
            self._set("gen_ai.response.finish_reasons", finish_reason)
        if ttft_ns is not None:
            self._set("zeta.response.time_to_first_token", ttft_ns)
        if retry_count is not None:
            self._set("zeta.retry.count", retry_count)

    def set_outcome(self, outcome: str) -> None:
        self._set("zeta.outcome", outcome)

    def set_tool_count(self, *, tool_count: int) -> None:
        self._set("zeta.tool.count", tool_count)

    def set_sizes(self, *, argument_bytes: int, result_bytes: int) -> None:
        self._set("zeta.tool.call.arguments.size", argument_bytes)
        self._set("zeta.tool.call.result.size", result_bytes)

    def set_compaction(self, *, tokens_after: int) -> None:
        self._set("zeta.tokens.after", tokens_after)

    def set_mcp_request(self, *, request_id: int, protocol_version: str | None) -> None:
        # the transport writes from the operation task, which can outlive a caller that stopped waiting
        if not self._span.is_recording():
            return
        self._set("jsonrpc.request.id", str(request_id))
        if protocol_version is not None:
            self._set("mcp.protocol.version", protocol_version)

    def retry(self, *, attempt: int, reason: str, delay: int, after: bool) -> None:
        self._span.add_event("gen_ai.client.retry", attributes=_safe_attributes({
            "gen_ai.retry.attempt": attempt, "gen_ai.retry.reason": reason,
            "gen_ai.retry.delay": delay, "gen_ai.retry.after": after,
        }, _EVENT_ATTRIBUTE_KEYS["gen_ai.client.retry"]))

    def approval_requested(self, *, decision: str, scope: str | None = None) -> None:
        self._span.add_event("zeta.approval.requested", attributes=_safe_attributes({"decision": decision, "scope": scope}, _EVENT_ATTRIBUTE_KEYS["zeta.approval.requested"]))

    def approval_resolved(self, *, decision: str | None, duration: int, scope: str | None = None) -> None:
        self._span.add_event("zeta.approval.resolved", attributes=_safe_attributes({"decision": decision, "scope": scope, "duration": duration}, _EVENT_ATTRIBUTE_KEYS["zeta.approval.resolved"]))

    def invalid_propagation(self) -> None:
        self._span.add_event("zeta.serve.invalid_propagation", attributes=_safe_attributes({}, _EVENT_ATTRIBUTE_KEYS["zeta.serve.invalid_propagation"]))

    def fail(self, error: object | None, *, code: str | None = None) -> None:
        # _OTHER is the semconv fallback when no exception class names the failure
        if isinstance(error, type) and issubclass(error, BaseException):
            error_type = error.__qualname__
        else:
            error_type = type(error).__qualname__ if isinstance(error, BaseException) else "_OTHER"
        self._set("error.type", error_type)
        self._set("zeta.error.code", code if code is not None else error_code(error))
        from opentelemetry.trace import Status, StatusCode

        self._span.set_status(Status(StatusCode.ERROR))


class _QueueHealth:
    """Adapter to the pinned SDK BatchProcessor metrics seam; keep the SDK's own metrics."""

    def __init__(self, processor: object, health: ProcessHealth) -> None:
        self.health = health
        self.batch = processor._batch_processor
        self.delegate = self.batch._metrics
        self.batch._metrics = self

    def drop_items(self, count: int, error_type: str = "queue_full") -> None:
        reason = Reason.QUEUE_FULL if error_type == "queue_full" else Reason.STOPPING
        self.health.counts.add(Kind.SPAN, Outcome.DROPPED, reason, count)
        self.delegate.drop_items(count, error_type)

    def finish_items(self, count: int) -> None:
        self.delegate.finish_items(count)

    def view(self) -> dict:
        # The SDK queues Python span objects; there is no meaningful byte high-water yet.
        return self.health.view(len(self.batch._queue))


# Span-rate bound (ZETA-469): token buckets as (burst, refill per second). Normal home-wide peaks
# are 390 invoke_agent spans/h and 16,550 spans/h for all operations (about 4.6/s); each bucket sits
# well above that, so only a runaway loop (one emitted ~1,400 invoke_agent spans/s for 10 h) drops.
_RUN_BUCKETS = {"invoke_agent": (20, 0.1)}  # per (operation, run); other operations have no run bucket
_TRACE_BUCKET = (2_000, 20.0)
_PROCESS_BUCKET = (5_000, 50.0)
_RATE_KEYS_MAX = 4_096  # per key map; least recently used keys go first
_RATE_WARN_INTERVAL = 60.0
_rate_logger = logging.getLogger(__name__)


class _Bucket:
    __slots__ = ("at", "tokens", "warned")

    def __init__(self, burst: int, now: float) -> None:
        self.tokens = float(burst)
        self.at = now
        self.warned = float("-inf")

    def refill(self, burst: int, rate: float, now: float) -> bool:
        self.tokens = min(float(burst), self.tokens + (now - self.at) * rate)
        self.at = now
        return self.tokens >= 1.0


def _lru_bucket(buckets: OrderedDict, key: object, burst: int, now: float) -> _Bucket:
    """The bucket for ``key``, created full when new; past ``_RATE_KEYS_MAX`` keys the least recently used goes."""
    bucket = buckets.get(key)
    if bucket is None:
        bucket = buckets[key] = _Bucket(burst, now)
        if len(buckets) > _RATE_KEYS_MAX:
            buckets.popitem(last=False)
    else:
        buckets.move_to_end(key)
    return bucket


class _SpanRateLimit:
    """Span processor in front of the exporting processor: drops ended spans past their token buckets.

    A span passes only when its run bucket (if its operation has one), its trace bucket, and the
    process bucket each hold a token; it then takes one from each. Dropped spans are counted as
    ``span/dropped/rate_limited`` and warned once per bucket per minute. A dropped parent leaves its
    kept children with a parent id the receiver does not have; the receiver stores such spans as is."""

    def __init__(self, delegate: object, health: ProcessHealth, clock=time.monotonic) -> None:
        self._delegate = delegate
        self._counts = health.counts
        self._clock = clock
        self.run_buckets = _RUN_BUCKETS
        self._lock = threading.Lock()
        self._runs: OrderedDict[tuple[str, str], _Bucket] = OrderedDict()
        self._traces: OrderedDict[int, _Bucket] = OrderedDict()
        self._process = _Bucket(_PROCESS_BUCKET[0], clock())

    def on_start(self, span: object, parent_context: object = None) -> None:
        self._delegate.on_start(span, parent_context=parent_context)

    def _on_ending(self, span: object) -> None:
        self._delegate._on_ending(span)

    def on_end(self, span: object) -> None:
        attributes = span.attributes or {}
        operation = attributes.get("gen_ai.operation.name") or span.name
        trace_id = span.context.trace_id
        run_limit = self.run_buckets.get(operation)
        run_key = None
        if run_limit is not None:
            run_key = (operation, str(attributes.get("zeta.agent.run_id") or attributes.get("gen_ai.conversation.id") or f"{trace_id:032x}"))
        warn = None
        with self._lock:
            now = self._clock()
            # narrowest first, so a drop warns about the bucket closest to its cause
            checks = [] if run_key is None else [(_lru_bucket(self._runs, run_key, run_limit[0], now), run_limit, f"{run_key[0]} run {run_key[1]}")]
            checks.append((_lru_bucket(self._traces, trace_id, _TRACE_BUCKET[0], now), _TRACE_BUCKET, f"trace {trace_id:032x}"))
            checks.append((self._process, _PROCESS_BUCKET, "process"))
            full = [bucket.refill(*limit, now) for bucket, limit, _ in checks]
            kept = all(full)
            if kept:
                for bucket, _, _ in checks:
                    bucket.tokens -= 1.0
            else:
                bucket, _, label = checks[full.index(False)]
                if now - bucket.warned >= _RATE_WARN_INTERVAL:
                    bucket.warned = now
                    warn = label
        if kept:
            self._delegate.on_end(span)
            return
        self._counts.add(Kind.SPAN, Outcome.DROPPED, Reason.RATE_LIMITED)
        if warn is not None:
            _rate_logger.warning("telemetry span rate limit reached for %s; dropping spans", warn)

    def shutdown(self) -> None:
        self._delegate.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._delegate.force_flush(timeout_millis)


class _Exporter:
    def __init__(self, delegate: object, cell: StatusCell, session: object, receiver: object | None, health: ProcessHealth) -> None:
        self._delegate = delegate
        self._cell = cell
        self._session = session
        self._receiver = receiver
        self._counts = health.counts

    def export(self, spans: object) -> object:
        from opentelemetry.sdk.trace.export import SpanExportResult

        if self._receiver is not None and not self._receiver.may_export():
            self._counts.add(Kind.SPAN, Outcome.DROPPED, Reason.RECEIVER_UNAVAILABLE, len(spans))
            self._cell.publish("export_unavailable")  # this home's receiver is not confirmed: send nothing
            return SpanExportResult.FAILURE
        try:
            result = self._delegate.export(spans)
        except Exception:  # noqa: BLE001 - exporter failures must never escape the SDK worker
            result = SpanExportResult.FAILURE
        if result != SpanExportResult.SUCCESS:
            self._counts.add(Kind.SPAN, Outcome.FAILED, Reason.EXPORT_FAILED, len(spans))
            self._cell.publish("export_unavailable")
        else:
            self._counts.add(Kind.SPAN, Outcome.ACCEPTED, Reason.OK, len(spans))
            self._cell.publish("healthy")
        return result

    def shutdown(self) -> None:
        self._delegate.shutdown()
        self._session.close()


class _Runtime:
    def __init__(self, provider: object, tracer: object, propagator: object, cell: StatusCell, queue_health: _QueueHealth, log_state: list[tuple[logging.Logger, bool, bool, int, list[logging.Handler]]]) -> None:
        self._provider = provider
        self._tracer = tracer
        self._propagator = propagator
        self._cell = cell
        self._queue_health = queue_health
        self._log_state = log_state
        self._status = TelemetryStatus(True, "healthy")
        self._closed = False
        self._lock = threading.Lock()

    def exporter_health(self) -> dict:
        return self._queue_health.view()

    def status(self) -> TelemetryStatus:
        published = self._cell.read()
        if published is not None:
            state, at_ns = published
            failed = state == "export_unavailable"
            self._status = TelemetryStatus(True, "degraded" if failed else "healthy", "export_unavailable" if failed else None, at_ns)
        return self._status

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._provider.shutdown()
        finally:
            for logger, disabled, propagate, level, handlers in self._log_state:
                logger.disabled = disabled
                logger.propagate = propagate
                logger.setLevel(level)
                logger.handlers[:] = handlers

    def _span(self, name: str, *, kind: str, attributes: Mapping[str, object] | None, operation: str) -> object:
        from opentelemetry.trace import SpanKind

        span_kind = {"internal": SpanKind.INTERNAL, "client": SpanKind.CLIENT, "server": SpanKind.SERVER}[kind]
        if " " in name:
            prefix, suffix = name.split(" ", 1)
            key = {"tool": "zeta.tool.name", "inference": "gen_ai.request.model", "serve": "rpc.method"}.get(operation, "zeta.agent.name")
            name = f"{prefix} {_field_value(key, suffix)}"
        safe_attributes = _safe_attributes(attributes, _OPERATION_ATTRIBUTE_KEYS[operation])
        return _SpanHandle(self._tracer.start_as_current_span(name, kind=span_kind, attributes=safe_attributes, record_exception=False, set_status_on_exception=False))

    def mcp_span(self, method: str, *, server: str, target: str | None) -> _SpanHandle:
        from opentelemetry import trace

        method = _field_value("mcp.method.name", method)
        target_key = "gen_ai.prompt.name" if method == "prompts/get" else "gen_ai.tool.name"
        attributes = {"mcp.method.name": method, "zeta.mcp.server.name": server}
        if method in {"tools/call", "prompts/get"} and target is not None:
            attributes[target_key] = target
        safe_attributes = _safe_attributes(attributes, _OPERATION_ATTRIBUTE_KEYS["mcp"])
        current = trace.get_current_span()
        if current.is_recording() and getattr(current, "attributes", {}).get("gen_ai.operation.name") == "execute_tool":
            # a model-issued call: its execute_tool span is the one span for this work
            current.set_attributes(safe_attributes)
            return _SpanHandle(None, current)
        name = f"{method} {safe_attributes[target_key]}" if target_key in safe_attributes else method
        return _SpanHandle(self._tracer.start_as_current_span(name, kind=trace.SpanKind.CLIENT, attributes=safe_attributes, record_exception=False, set_status_on_exception=False))

    def current_trace_context(self) -> dict[str, str]:
        carrier: dict[str, str] = {}
        self.inject(carrier)
        return carrier

    def inject(self, carrier: dict[str, str]) -> None:
        self._propagator.inject(carrier)

    def extract(self, carrier: Mapping[str, str]) -> dict[str, str]:
        context = self._propagator.extract(carrier)
        result: dict[str, str] = {}
        self._propagator.inject(result, context=context)
        return result

    @contextmanager
    def use_trace_context(self, carrier: Mapping[str, str]):
        from opentelemetry import context

        extracted = self._propagator.extract(carrier)
        token = context.attach(extracted)
        try:
            yield
        finally:
            context.detach(token)


def preflight() -> SimpleNamespace:
    """The checks ``configure`` runs before it builds anything: the OTEL environment and the SDK
    imports. Raises ``TelemetryError`` when configured telemetry could not start in this process;
    returns the imported SDK names."""
    for name, value in os.environ.items():
        if name.startswith(("OTEL_EXPORTER_OTLP", "OTEL_PYTHON_EXPORTER_OTLP")) and value:
            raise TelemetryError("OTEL exporter environment is not allowed; configure zeta telemetry explicitly")
    if os.environ.get("OTEL_SDK_DISABLED", "").strip().lower() == "true":
        raise TelemetryError("OTEL_SDK_DISABLED cannot disable configured zeta telemetry; remove it or disable [otel]")
    try:
        import requests
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import SpanLimits, TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON, ParentBased
        from opentelemetry.trace.propagation.tracecontext import (
            TraceContextTextMapPropagator,
        )
    except ModuleNotFoundError:
        raise TelemetryError("OpenTelemetry support is not installed; install zeta[otel]") from None
    return SimpleNamespace(
        requests=requests, OTLPSpanExporter=OTLPSpanExporter, Resource=Resource, SpanLimits=SpanLimits,
        TracerProvider=TracerProvider, BatchSpanProcessor=BatchSpanProcessor, ALWAYS_ON=ALWAYS_ON,
        ParentBased=ParentBased, TraceContextTextMapPropagator=TraceContextTextMapPropagator,
    )


def configure(endpoint: str, receiver: object | None = None) -> _Runtime:
    """``receiver`` is the built-in receiver's supervisor: spans carry its ``home_id``, and
    export sends only while its ``may_export()`` is true."""
    endpoint = validate_loopback_endpoint(endpoint)
    sdk = preflight()

    session = sdk.requests.Session()
    session.trust_env = False
    cell = StatusCell()
    delegate = sdk.OTLPSpanExporter(endpoint=endpoint, headers={}, timeout=5, session=session)
    health = ProcessHealth()
    exporter = _Exporter(delegate, cell, session, receiver, health)
    limits = sdk.SpanLimits(
        max_attributes=128,
        max_events=128,
        max_links=128,
        max_span_attributes=128,
        max_event_attributes=128,
        max_link_attributes=128,
        max_attribute_length=4096,
        max_span_attribute_length=4096,
    )
    from importlib.metadata import version

    provider = sdk.TracerProvider(
        resource=sdk.Resource({
            "service.name": "zeta", "service.version": version("zeta"),
            **({} if receiver is None else {"zeta.home.id": receiver.home_id}),
        }),
        sampler=sdk.ParentBased(sdk.ALWAYS_ON),
        span_limits=limits,
    )
    processor = sdk.BatchSpanProcessor(exporter, max_queue_size=2048, max_export_batch_size=256, schedule_delay_millis=5000)
    queue_health = _QueueHealth(processor, health)
    provider.add_span_processor(_SpanRateLimit(processor, health))
    logger_state: list[tuple[logging.Logger, bool, bool, int, list[logging.Handler]]] = []
    # the trace-context loggers print received tracestate members, which are client input
    for name in ("opentelemetry.exporter", "opentelemetry.sdk._shared_internal", "opentelemetry.trace.span", "opentelemetry.trace.propagation.tracecontext"):
        logger = logging.getLogger(name)
        logger_state.append((logger, logger.disabled, logger.propagate, logger.level, list(logger.handlers)))
        logger.disabled = True
        logger.propagate = False
        # module loggers below "opentelemetry.exporter" stop here; with no handler found, logging prints them to stderr
        logger.handlers[:] = [logging.NullHandler()]
    return _Runtime(provider, provider.get_tracer("zeta"), sdk.TraceContextTextMapPropagator(), cell, queue_health, logger_state)
