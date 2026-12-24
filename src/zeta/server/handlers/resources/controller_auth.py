"""Direct-only authentication requests; the connection registry owns the proof."""

from ...resource_protocol import Access, ResourceMethod

FEATURE = "serve_controller_auth_v1"


async def begin(client, request_id, params, controller):
    return await client.connections.begin_controller_auth(client, params)


async def complete(client, request_id, params, controller):
    return await client.connections.complete_controller_auth(client, params)


METHODS = (
    ResourceMethod("serve_controller_auth_begin", Access.CONTROLLER_READ, begin, since="1.1", direct_only=True),
    ResourceMethod("serve_controller_auth_complete", Access.CONTROLLER_READ, complete, since="1.1", direct_only=True),
)
