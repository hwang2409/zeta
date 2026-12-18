"""``telemetry_read_v1``: read-only telemetry methods over the built-in receiver's database."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ...config.settings import load_settings
from ...read_page import InvalidParams, TooLarge
from ...telemetry.health import live_view
from ...telemetry.viewer.evidence import parse_evidence
from ..protocol import ErrorDescriptor, FrameCodec, ProtocolError
from ..session_visibility import require_session_visible

_CODEC = FrameCodec()


async def telemetry_status(client, request_id, params, controller):
    if params:
        raise ProtocolError(ErrorDescriptor.INVALID_TELEMETRY_PARAMS, "invalid params")
    home = client.server.home
    live = live_view(client.server.telemetry)
    return await _read(client, request_id, lambda reader, fits: reader.status(home, _endpoint(home), live))


async def telemetry_sessions(client, request_id, params, controller):
    return await _read(client, request_id, lambda reader, fits: reader.sessions(client.server.home, params, fits))


async def telemetry_trace(client, request_id, params, controller):
    return await _read(client, request_id, lambda reader, fits: reader.trace(client.server.home, params, fits))


async def telemetry_overview(client, request_id, params, controller):
    home = client.server.home
    live = live_view(client.server.telemetry)
    return await _read(client, request_id, lambda reader, fits: reader.overview(home, params, fits, _endpoint(home), live))


async def telemetry_models(client, request_id, params, controller):
    return await _read(client, request_id, lambda reader, fits: reader.models(client.server.home, params, fits))


async def telemetry_tools(client, request_id, params, controller):
    return await _read(client, request_id, lambda reader, fits: reader.tools(client.server.home, params, fits))


async def telemetry_errors(client, request_id, params, controller):
    return await _read(client, request_id, lambda reader, fits: reader.errors(client.server.home, params, fits))


async def telemetry_series(client, request_id, params, controller):
    return await _read(client, request_id, lambda reader, fits: reader.series(client.server.home, params, fits))


async def telemetry_agent_tree(client, request_id, params, controller):
    return await _read(client, request_id, lambda reader, fits: reader.agent_tree(client.server.home, params, fits))


async def telemetry_session_detail(client, request_id, params, controller):
    return await _read(
        client,
        request_id,
        lambda reader, fits: reader.TelemetryDetailReader(client.server.home).session_detail(params, fits),
    )


async def telemetry_operation_evidence(client, request_id, params, controller):
    """Params, then the stored-session visibility rule (with the resident exemption), then the read."""
    try:
        session_id = parse_evidence(params).session_id
    except InvalidParams:
        raise ProtocolError(ErrorDescriptor.INVALID_TELEMETRY_PARAMS, "invalid params") from None
    server = client.server
    await require_session_visible(server, session_id, resident=server.controllers.resident(session_id) is not None)
    return await _read(
        client,
        request_id,
        lambda reader, fits: _evidence_reader(server.home).operation_evidence(params, fits),
    )


def _evidence_reader(home):
    from ...telemetry.receiver.evidence import TelemetryEvidenceReader

    return TelemetryEvidenceReader(home)


def _endpoint(home):
    """The configured ``[otel].endpoint``; read in the read executor, never on the event loop."""
    return load_settings(home=home).settings.otel_endpoint


async def _read(client, request_id, read: Callable[[Any, Callable[[object], bool]], dict[str, Any]]) -> dict[str, Any]:
    def fits(result: object) -> bool:
        return _CODEC.response_fits(request_id, result)

    def run() -> dict[str, Any]:
        # imported here: the projector imports serve's method table, so a top-level import is circular
        from ...telemetry.receiver import reader

        try:
            result = read(reader, fits)
        except InvalidParams:
            raise ProtocolError(ErrorDescriptor.INVALID_TELEMETRY_PARAMS, "invalid params") from None
        except reader.TraceNotFound as exc:
            raise ProtocolError(ErrorDescriptor.TRACE_NOT_FOUND, "resource not found", {"id": exc.trace_id}) from None
        except reader.OperationNotFound as exc:
            raise ProtocolError(
                ErrorDescriptor.TELEMETRY_OPERATION_NOT_FOUND,
                "resource not found",
                {"operation_id": exc.operation_id},
            ) from None
        except reader.Unavailable:
            raise ProtocolError(ErrorDescriptor.TELEMETRY_OFF, "state unavailable", {"retryable": True}) from None
        except reader.SchemaMismatch:
            raise ProtocolError(ErrorDescriptor.TELEMETRY_SCHEMA_MISMATCH, "telemetry schema is unsupported") from None
        except TooLarge:
            raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit") from None
        if not fits(result):  # every page is cut to fit; status is bounded far below the frame; this is the backstop
            raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit")
        return result

    return await client.connections.run_read(client, run)
