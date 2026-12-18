"""The stored evidence of one telemetry operation and its redacted content (``telemetry_content_v1``)."""

from ....read_page import InvalidParams
from ....telemetry.viewer.evidence import parse_content, parse_evidence
from ...resource_protocol import Access, ResourceMethod

FEATURE = "telemetry_content_v1"


async def telemetry_operation_evidence(client, request_id, params, controller):
    """Params, then the stored-session visibility rule (with the resident exemption), then the read."""
    await _require_visible(client, parse_evidence, params)
    home = client.server.home
    return await _read(client, request_id, lambda fits: _reader_for(home).operation_evidence(params, fits))


async def telemetry_content(client, request_id, params, controller):
    """The same steps; the reader re-derives the content reference from the operation's stored links."""
    await _require_visible(client, parse_content, params)
    home = client.server.home
    return await _read(client, request_id, lambda fits: _reader_for(home).content(params, fits))


async def _require_visible(client, parse, params) -> None:
    # imported here: serve's protocol module collects this family while it loads
    from ...protocol import ErrorDescriptor, ProtocolError
    from ...session_visibility import require_session_visible

    try:
        session_id = parse(params).session_id
    except InvalidParams:
        raise ProtocolError(ErrorDescriptor.INVALID_TELEMETRY_PARAMS, "invalid params") from None
    await require_session_visible(client.server, session_id)


async def _read(client, request_id, read):
    from ..telemetry import read_telemetry

    return await read_telemetry(client, request_id, lambda _reader, fits: read(fits))


def _reader_for(home):
    # imported here: the receiver imports serve's method table, so a top-level import is circular
    from ....telemetry.receiver.evidence import TelemetryEvidenceReader

    return TelemetryEvidenceReader(home)


METHODS = (
    ResourceMethod("telemetry_operation_evidence", Access.READ, telemetry_operation_evidence),
    ResourceMethod("telemetry_content", Access.READ, telemetry_content),
)
