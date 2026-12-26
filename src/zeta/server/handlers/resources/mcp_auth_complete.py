"""Finish a pending MCP OAuth attempt with a redirect URL from a browser on another device."""

from ....mcp.oauth import MAX_CALLBACK_URL_LENGTH
from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "mcp_auth_complete_v1"


async def mcp_auth_complete(client, request_id, params, controller):
    from ...protocol import invalid_resource_params

    require_params(params, "name", "callback_url")
    name, url = params["name"], params["callback_url"]
    if not isinstance(name, str) or not 0 < len(name) <= 256 or "\0" in name:
        raise invalid_resource_params()
    if not isinstance(url, str) or len(url) > MAX_CALLBACK_URL_LENGTH:
        raise invalid_resource_params(reason="callback_url_invalid")
    return {"data": client.server._mcp_auth.complete(client.mcp_auth_owner, name, url)}


METHODS = (ResourceMethod("mcp_auth_complete", Access.CONTROLLER_WRITE, mcp_auth_complete),)
