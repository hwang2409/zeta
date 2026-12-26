"""Finish a pending login with a redirect URL pasted from another device."""

from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "login_callback_submit_v1"


async def login_complete(client, request_id, params, controller):
    require_params(params, "provider", "callback_url")
    return await client.logins.login_complete(params)


METHODS = (ResourceMethod("login_complete", Access.CONTROLLER_WRITE, login_complete, "1.1"),)
