"""Read-only fleet presence list and root brief resources (``fleet_read_v1``)."""

from __future__ import annotations

from .....core.session import SessionNotFoundError
from .....fleet.machine_identity import MachineIdError
from .....fleet.presence import FleetPresenceError, read_fleet_list_page
from .....fleet_brief import FleetRemoteRoot, parse_root_address, read_fleet_brief_page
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
        except (FleetPresenceError, MachineIdError):
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None

    return await client.connections.run_blocking(_read)


async def fleet_brief(client, request_id, params, controller):
    """One root's structured brief. A sessionless ``fleet_controller`` reads any root of this
    home; every other connection reads only roots that serve's session visibility rule shows it."""
    from ....protocol import (
        ErrorDescriptor,
        ProtocolError,
        closed_error,
        invalid_resource_params,
    )
    from ....session_visibility import require_session_visible

    del controller
    require_params(params, "root", optional=("limit", "cursor"))
    try:
        session_id = parse_root_address(params["root"]).session_id
    except InvalidParams:
        raise invalid_resource_params() from None
    if getattr(client, "role", None) != "fleet_controller":
        await require_session_visible(client.server, session_id)

    def _read():
        try:
            return read_fleet_brief_page(
                client.server.home,
                params,
                lambda result: client.codec.response_fits(request_id, result),
            )
        except InvalidParams:
            raise invalid_resource_params() from None
        except FleetRemoteRoot:
            raise closed_error(ErrorDescriptor.FLEET_REMOTE_ROOT) from None
        except SessionNotFoundError as exc:
            raise ProtocolError(ErrorDescriptor.SESSION_NOT_FOUND, str(exc), {"session_id": session_id}) from None
        except TooLarge:
            raise ProtocolError(
                ErrorDescriptor.RESULT_TOO_LARGE,
                "result exceeds frame limit",
            ) from None
        except (OSError, ValueError, FleetPresenceError, MachineIdError):
            raise closed_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None

    return await client.connections.run_blocking(_read)


METHODS = (
    ResourceMethod("fleet.list", Access.READ, fleet_list),
    ResourceMethod("fleet.brief", Access.READ, fleet_brief),
)
