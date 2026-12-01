"""Wire mapping for exceptions that escape a serve request handler."""

from __future__ import annotations

from ...core.session import SessionError
from ...core.store import ConversationIntegrityError, TranscriptLoadError
from ...core.transcript_recovery.runtime import TranscriptRepairRequiresUpgrade
from ...project_errors import ProjectRegistryBusyError
from ..protocol import ErrorDescriptor
from .projects import PROJECT_REQUEST_EXCEPTIONS, project_request_error


def request_error(error: Exception) -> tuple[ErrorDescriptor, str, dict[str, object] | None]:
    if isinstance(error, PROJECT_REQUEST_EXCEPTIONS):
        return project_request_error(error)
    message = str(error)
    if isinstance(error, ProjectRegistryBusyError):
        return ErrorDescriptor.PROJECT_REGISTRY_BUSY, message, {"retryable": error.retryable}
    if isinstance(error, TranscriptRepairRequiresUpgrade):
        return ErrorDescriptor.TRANSCRIPT_REPAIR_REQUIRES_UPGRADE, message, {
            "home_epoch": error.home_epoch,
            "required_epoch": error.required_epoch,
        }
    if isinstance(error, TranscriptLoadError):
        return ErrorDescriptor.CORRUPT_TRANSCRIPT, message, error.protocol_data()
    if not isinstance(error, ConversationIntegrityError) and isinstance(error, (SessionError, ValueError)):
        return ErrorDescriptor.INVALID_PARAMS, message, None
    return ErrorDescriptor.INTERNAL_ERROR, message, None
