"""Read-only fleet presence listing resource (``fleet_read_v1``)."""

from __future__ import annotations

from .....fleet.machine import FleetMachineIdError
from .....fleet.presence import FleetPresenceError, read_fleet_list_page
from .....read_page import InvalidParams, TooLarge
from ....resource_protocol import Access, ResourceMethod, require_params

FEATURE = "fleet_read_v1"


async def fleet_list(client, request_id, params, controller):
    from ....protocol import (
        ErrorDescriptor,
        ProtocolError,
        closed_error,
        invalid_resource_params,
    )

    del controller
    require_params(params, optional=("limit", "cursor", "project_id", "role"))

    def _read():
        try:
            return read_fleet_list_page(
                client.server.home,
                params,
                lambda result: client.codec.response_fits(request_id, result),
            )
        except InvalidParams:
            raise invalid_resource_params() from None
        except TooLarge:
            raise ProtocolError(
                ErrorDescriptor.RESULT_TOO_LARGE,
                "result exceeds frame limit",
            ) from None
        except (FleetPresenceError, FleetMachineIdError):
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None

    return await client.connections.run_blocking(_read)


METHODS = (ResourceMethod("fleet.list", Access.READ, fleet_list),)
