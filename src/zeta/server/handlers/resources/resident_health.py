"""Controller-only resident session health snapshot resource."""

from __future__ import annotations

from ....resident.health import (
    ResidentHealthError,
    ResidentHealthInvalidError,
    read_resident_health,
    valid_resident_session_id,
)
from ... import resident_budget_wire
from ...resource_protocol import Access, ResourceMethod, require_params, run_owner

FEATURE = "resident_health_v1"


async def resident_health(client, request_id, params, controller):
    from ...protocol import ErrorDescriptor, ProtocolError, invalid_resource_params

    del request_id, controller
    require_params(params, "session_id")
    session_id = params["session_id"]
    if not valid_resident_session_id(session_id):
        raise invalid_resource_params()

    def _read():
        try:
            return read_resident_health(client.server.home, session_id)
        except ResidentHealthInvalidError:
            raise ProtocolError(
                ErrorDescriptor.CORRUPT_STATE,
                "stored state is invalid",
                {"resource": "resident_health"},
            ) from None

    def _project(snapshot):
        shaped = resident_budget_wire.health(snapshot.to_dict(), client.features)
        if shaped is None:
            raise ProtocolError(
                ErrorDescriptor.STATE_READ_UNAVAILABLE,
                ErrorDescriptor.STATE_READ_UNAVAILABLE.meaning,
                {"resource": "resident_health", "requires": resident_budget_wire.FEATURE},
            )
        return shaped

    return await run_owner(
        client,
        _read,
        family="resident_health",
        project=_project,
        owner_error=ResidentHealthError,
        errors={
            "state_unavailable": ErrorDescriptor.STATE_READ_UNAVAILABLE,
            "corrupt_state": ErrorDescriptor.CORRUPT_STATE,
        },
    )


METHODS = (
    ResourceMethod("resident_health", Access.CONTROLLER_READ, resident_health, since="1.2"),
)
