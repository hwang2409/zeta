"""Wire mapping for exceptions that escape a serve request handler."""

from __future__ import annotations

from ...core.session import SessionError
from ...core.store import ConversationIntegrityError, TranscriptLoadError
from ...core.transcript_recovery.runtime import TranscriptRepairRequiresUpgrade
from ...project_errors import ProjectRegistryBusyError
from ..protocol import ErrorDescriptor, FrameCodec, _Frame
from .projects import PROJECT_REQUEST_EXCEPTIONS, project_request_error


def request_error_frame(
    codec: FrameCodec, request_id: str | int | None, error: Exception,
) -> tuple[_Frame, bool]:
    """Encode the unchanged error and identify unexpected request failures."""
    if isinstance(error, PROJECT_REQUEST_EXCEPTIONS):
        descriptor, message, data = project_request_error(error)
        return codec.error_response(request_id, descriptor, message, data), False
    message = str(error)
    if isinstance(error, ProjectRegistryBusyError):
        return codec.error_response(
            request_id, ErrorDescriptor.PROJECT_REGISTRY_BUSY, message,
            {"retryable": error.retryable},
        ), False
    if isinstance(error, TranscriptRepairRequiresUpgrade):
        return codec.error_response(
            request_id, ErrorDescriptor.TRANSCRIPT_REPAIR_REQUIRES_UPGRADE, message,
            {"home_epoch": error.home_epoch, "required_epoch": error.required_epoch},
        ), False
    if isinstance(error, TranscriptLoadError):
        return codec.error_response(
            request_id, ErrorDescriptor.CORRUPT_TRANSCRIPT, message, error.protocol_data(),
        ), False
    if not isinstance(error, ConversationIntegrityError) and isinstance(error, (SessionError, ValueError)):
        return codec.error_response(request_id, ErrorDescriptor.INVALID_PARAMS, message), False
    return codec.error_response(request_id, ErrorDescriptor.INTERNAL_ERROR, message), True
