"""Addressed external fleet send resource (``fleet_send_v1``)."""

from __future__ import annotations

from .....fleet.provenance import FleetIngress, FleetSendRequest, InvalidFleetSend
from .....fleet.spool import FleetSpoolError, accept_fleet_send
from ....resource_protocol import Access, ResourceMethod, require_params, run_owner

FEATURE = "fleet_send_v1"
SEND = "fleet.send"


async def fleet_send(client, request_id, params, controller):
    from ....protocol import ErrorDescriptor, ProtocolError, invalid_resource_params

    del request_id, controller
    role = getattr(client, "role", None)
    if role is not None and role != "fleet_controller":
        raise ProtocolError(
            ErrorDescriptor.METHOD_NOT_FOUND,
            f"method requires role 'fleet_controller': {SEND}",
        )
    require_params(params, "target", "operation_id", "text", optional=("on_behalf_of",))
    try:
        request = FleetSendRequest.from_wire(params)
    except InvalidFleetSend:
        raise invalid_resource_params() from None

    return await run_owner(
        client,
        lambda: accept_fleet_send(
            client.server.home,
            request,
            ingress=FleetIngress.FLEET_CONTROLLER,
        ),
        family="fleet_send",
        project=lambda receipt: receipt.to_wire(),
        owner_error=FleetSpoolError,
        errors={
            "fleet_target_offline": ErrorDescriptor.FLEET_TARGET_OFFLINE,
            "fleet_operation_conflict": ErrorDescriptor.FLEET_OPERATION_CONFLICT,
            "fleet_spool_full": ErrorDescriptor.FLEET_SPOOL_FULL,
        },
    )


METHODS = (ResourceMethod(SEND, Access.FLEET_WRITE, fleet_send, since="1.1"),)
