"""Bounded, local-only diagnostics for salvaged provider streams."""

from __future__ import annotations

import asyncio
from zeta.protocol._fast_json import dumps_bytes as fast_json_dumps_bytes
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeAlias

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    _resource = None  # type: ignore[assignment]

from ..protocol.terminal_error import safe_provider_code


STREAM_DIAGNOSTICS_MAX_BYTES = 1024 * 1024
_TEXT_MAX_BYTES = 300
Cause: TypeAlias = str | type[BaseException]
_CAUSE_SENTINELS = frozenset({"clean-eof", "message_stop", "provider_stream_failure"})
_FD_DIRS = ("/proc/self/fd", "/dev/fd")


def fd_diagnostics() -> dict[str, int]:
    """Return best-effort FD pressure facts without changing process limits."""

    result: dict[str, int] = {}
    for directory in _FD_DIRS:
        try:
            result["open_fd_count"] = len(os.listdir(directory))
            break
        except Exception:  # noqa: BLE001, S112 - diagnostics must not mask provider
            continue
    if _resource is not None:
        try:
            soft_limit, _ = _resource.getrlimit(_resource.RLIMIT_NOFILE)
            if soft_limit != getattr(_resource, "RLIM_INFINITY", -1):
                result["fd_soft_limit"] = soft_limit
        except Exception:  # noqa: BLE001, S110 - diagnostics must not mask provider
            pass
    return result


class StreamDiagnostics:
    """Build and write at most one diagnostic record for a stream."""

    def __init__(
        self,
        path: Path,
        *,
        provider: str,
        headers: Mapping[str, str],
        model: str | None,
        started_at: float,
    ) -> None:
        self.path = path
        self.provider = provider
        self.headers = headers
        self.model = model
        self.started_at = started_at
        self.written = False

    def record(
        self,
        cause: Cause,
        *,
        bytes_received: int,
        sse_events_received: int,
        last_event_at: float,
        max_progress_gap_s: float,
        open_blocks: int,
        closed_blocks: int,
        stop_reason: str | None,
    ) -> None:
        if self.written:
            return
        now = time.monotonic()
        request_id = self.headers.get("request-id") or self.headers.get("x-request-id")
        response_model = (
            self.headers.get("model")
            or self.headers.get("x-model")
            or self.headers.get("anthropic-model")
            or self.model
        )
        record = {
            "timestamp": time.time(),
            "provider": self.provider,
            "cause": cause,
            "stream_age_seconds": max(0.0, now - self.started_at),
            "bytes_received": bytes_received,
            "sse_events_received": sse_events_received,
            "idle_gap_seconds": max(0.0, now - last_event_at),
            "max_progress_gap_s": max_progress_gap_s,
            "open_blocks": open_blocks,
            "closed_blocks": closed_blocks,
            "stop_reason": stop_reason,
            "request_id": request_id,
            "model": response_model,
            **fd_diagnostics(),
        }
        write_stream_diagnostic(self.path, record)
        self.written = True

    @staticmethod
    def record_failure_decision(
        error: BaseException, *, provider: str, will_retry: bool
    ) -> None:
        """Record one Codex failure after its retry owner makes the decision."""
        diagnostic = getattr(error, "stream_diagnostic", None)
        if not isinstance(diagnostic, tuple) or len(diagnostic) != 4:
            return
        path, model, context, attempt = diagnostic
        status = getattr(error, "status_code", None)
        if getattr(error, "stream_diagnostic_recorded", False):
            return
        error.stream_diagnostic_recorded = True
        write_stream_diagnostic(
            path,
            {
                "timestamp": time.time(),
                "cause": "provider_stream_failure",
                "model": model,
                "provider": provider,
                "code": safe_provider_code(getattr(error, "code", None)),
                "status": status if type(status) is int and 100 <= status <= 599 else None,
                "response_id": context.get("response_id"),
                "terminal_event_type": context.get("terminal_event_type"),
                "last_event_type": context.get("last_event_type"),
                "stream_age_seconds": context.get("stream_age_seconds", 0.0),
                "max_progress_gap_s": context.get("max_progress_gap_s", 0.0),
                "event_count": context.get("event_count", 0),
                "attempt": attempt,
                "retryable": getattr(error, "retryable", False),
                "will_retry": will_retry,
                **fd_diagnostics(),
            },
        )

    @staticmethod
    async def record_cleanup_failure(
        path: Path,
        *,
        provider: str,
        stage: str,
        index: int,
        exception_type: str,
        primary_outcome: str,
    ) -> None:
        """Record sanitized close facts without blocking the provider loop."""

        await asyncio.to_thread(
            _write_cleanup_failure,
            path,
            {
                "provider": provider,
                "type": "provider_cleanup_failed",
                "stage": stage,
                "resource": stage,
                "index": index,
                "exception": exception_type,
                "primary_outcome": primary_outcome,
                "cancelled": primary_outcome == "cancelled",
            },
        )

    @staticmethod
    def record_reassembly_mismatches(
        path: Path, *, provider: str, count: int
    ) -> None:
        """Record mismatch frequency without logging provider content."""

        write_stream_diagnostic(
            path,
            {
                "timestamp": time.time(),
                "provider": provider,
                "cause": "codex_reassembly_mismatch",
                "reassembly_mismatches": count,
                **fd_diagnostics(),
            },
        )

    @staticmethod
    def record_retry_exhausted(
        path: Path,
        error: BaseException,
        *,
        provider: str,
        retries: int,
        decision: str = "budget-exhausted",
    ) -> None:
        write_stream_diagnostic(
            path,
            {
                "timestamp": time.time(),
                "provider": provider,
                "cause": type(error),
                "retries": retries,
                "decision": decision,
                **fd_diagnostics(),
            },
        )


def _write_cleanup_failure(path: Path, record: Mapping[str, Any]) -> None:
    if not write_stream_diagnostic(
        path,
        {"timestamp": time.time(), **record, **fd_diagnostics()},
    ):
        raise OSError("cleanup diagnostic write failed")


def write_stream_diagnostic(
    path: Path,
    record: Mapping[str, Any],
    *,
    max_bytes: int | None = None,
) -> bool:
    """Append one bounded record and report whether the write succeeded."""

    try:
        cap = STREAM_DIAGNOSTICS_MAX_BYTES if max_bytes is None else max_bytes
        encoded = _encode_record(record, cap)
        if not encoded:
            return True
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(path.parent, 0o700)
        if path.exists() and path.stat().st_size + len(encoded) > cap:
            rotated = path.with_name(f"{path.name}.1")
            rotated.unlink(missing_ok=True)
            path.replace(rotated)
        with path.open("ab") as handle:
            handle.write(encoded)
        os.chmod(path, 0o600)
    except OSError:
        return False
    return True


def _encode_record(record: Mapping[str, Any], cap: int) -> bytes:
    max_text = min(_TEXT_MAX_BYTES, cap)
    bounded: dict[str, Any] = {}
    normalized_cause: str | None = None
    for key, value in record.items():
        if key == "cause":
            if isinstance(value, str):
                if value in _CAUSE_SENTINELS:
                    normalized_cause = value
                    bounded[key] = _truncate(value, max_text)
            elif isinstance(value, type) and issubclass(value, BaseException):
                normalized_cause = f"{value.__module__}.{value.__qualname__}"
                bounded[key] = _truncate(normalized_cause, max_text)
            continue
        if type(value) is str or isinstance(value, str):
            bounded[key] = _truncate(value, max_text)
        else:
            bounded[key] = value
    encoded = _json_line(bounded)
    while len(encoded) > cap:
        text_fields = [
            key for key, value in bounded.items() if isinstance(value, str) and value
        ]
        if not text_fields:
            break
        key = max(text_fields, key=lambda item: len(bounded[item].encode()))
        value = bounded[key]
        bounded[key] = _truncate(value, max(0, len(value.encode()) // 2))
        encoded = _json_line(bounded)
    if len(encoded) <= cap:
        return encoded
    fallback = {}
    if normalized_cause is not None:
        fallback["cause"] = _truncate(normalized_cause, max(0, cap // 4))
    encoded = _json_line(fallback)
    return encoded if len(encoded) <= cap else b""


def _bound_value(value: Any, cap: int) -> Any:
    if type(value) is str or isinstance(value, str):
        return _truncate(value, min(_TEXT_MAX_BYTES, cap))
    return value


def _truncate(value: str, max_bytes: int) -> str:
    if len(value) <= max_bytes and value.isascii():
        return value
    return value.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def _json_line(value: Mapping[str, Any]) -> bytes:
    return fast_json_dumps_bytes(value) + b"\n"
