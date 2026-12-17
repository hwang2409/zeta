"""Serve adapter for the durable notification context registry."""

from ....core.store.notification_context import (
    CAPACITY,
    InvalidRegistration,
    NotificationContextRegistry,
    RegistrationRefusal,
)
from ....protocol.host_context import MAX_BYTES
from ...resource_protocol import Access, ResourceMethod

FEATURE = "notification_context_v1"
REGISTER = "notification_context_register"

_REQUIRED = {"session_id", "work", "correlation_key", "context"}


async def register(client, request_id, params, controller):
    from ...protocol import ErrorDescriptor, ProtocolError

    try:
        if not _REQUIRED <= params.keys() <= _REQUIRED | {"ttl_seconds"}:
            raise InvalidRegistration("keys")
        session_id = params["session_id"]
        if type(session_id) is not str or not session_id:
            raise InvalidRegistration("keys")
        runtime = controller.runtime
        opened = runtime.opened
        if opened is None:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
        if session_id != runtime.session_id:
            raise ProtocolError(
                ErrorDescriptor.SESSION_MISMATCH, "session is not active",
                {"attached_session_id": runtime.session_id, "session_id": session_id},
            )
        terminal_association = "notification_context_terminal_association_v1" in client.features
        result = await NotificationContextRegistry(opened.store).register(
            params, terminal_association=terminal_association,
            publish=lambda data, seq: controller.control.publish_terminal_association(session_id, data, seq),
        )
    except InvalidRegistration as exc:
        if exc.byte_count is not None:
            error = ErrorDescriptor.NOTIFICATION_CONTEXT_TOO_LARGE
            raise ProtocolError(error, error.meaning, {"limit_bytes": MAX_BYTES, "bytes": exc.byte_count}) from None
        error = ErrorDescriptor.NOTIFICATION_CONTEXT_INVALID
        raise ProtocolError(error, error.meaning, {"reason": exc.reason}) from None
    if isinstance(result, RegistrationRefusal):
        refusals = {
            "work_not_found": ErrorDescriptor.NOTIFICATION_CONTEXT_WORK_NOT_FOUND,
            "conflict": ErrorDescriptor.NOTIFICATION_CONTEXT_CONFLICT,
            "work_retired": ErrorDescriptor.NOTIFICATION_CONTEXT_WORK_RETIRED,
            "capacity": ErrorDescriptor.NOTIFICATION_CONTEXT_CAPACITY,
        }
        error = refusals[result.reason]
        data = None
        if result.reason == "work_not_found":
            data = {"work": params["work"]}
        elif result.reason == "capacity":
            data = {"limit": CAPACITY}
        raise ProtocolError(error, error.meaning, data)
    return result


METHODS = (ResourceMethod(REGISTER, Access.SESSION_MUTATION, register, since="1.2"),)
