"""The stored evidence of one telemetry operation (``telemetry_content_v1``); content reads are not here."""

from ....read_page import InvalidParams
from ....telemetry.viewer.evidence import parse_evidence
from ...resource_protocol import Access, ResourceMethod

FEATURE = "telemetry_content_v1"


async def telemetry_operation_evidence(client, request_id, params, controller):
    """Params, then the stored-session visibility rule (with the resident exemption), then the read."""
    # imported here: serve's protocol module collects this family while it loads
    from ...protocol import ErrorDescriptor, ProtocolError
    from ...session_visibility import require_session_visible
    from ..telemetry import read_telemetry

    try:
        session_id = parse_evidence(params).session_id
    except InvalidParams:
        raise ProtocolError(ErrorDescriptor.INVALID_TELEMETRY_PARAMS, "invalid params") from None
    home = client.server.home
    await require_session_visible(client.server, session_id)
    return await read_telemetry(client, request_id, lambda _reader, fits: _reader_for(home).operation_evidence(params, fits))


def _reader_for(home):
    # imported here: the receiver imports serve's method table, so a top-level import is circular
    from ....telemetry.receiver.evidence import TelemetryEvidenceReader

    return TelemetryEvidenceReader(home)


METHODS = (ResourceMethod("telemetry_operation_evidence", Access.READ, telemetry_operation_evidence),)
