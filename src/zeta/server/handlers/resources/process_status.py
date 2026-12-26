"""A live process snapshot, independent of the selected session."""

from ....subscription_proxy.status import project, read_process_status
from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "process_status_v1"


async def process_status(client, request_id, params, controller):
    require_params(params)
    return await client.connections.run_blocking(lambda: project(read_process_status(client.server.home)))


METHODS = (ResourceMethod("process_status", Access.READ, process_status),)
