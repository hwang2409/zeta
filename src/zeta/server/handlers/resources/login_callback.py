"""Finish a pending login with a redirect URL pasted from another device."""

from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "login_callback_submit_v1"


async def login_complete(client, request_id, params, controller):
    from ...protocol import invalid_resource_params
    from .account_list import REMOTE_FEATURE

    if "login_id" in params:
        # a remote attempt from login_start {remote: true}, on any controller connection
        if REMOTE_FEATURE not in client.features:
            raise invalid_resource_params()
        require_params(params, "login_id", "callback_url")
    else:
        require_params(params, "provider", "callback_url")
    return await client.logins.login_complete(params)


METHODS = (ResourceMethod("login_complete", Access.CONTROLLER_WRITE, login_complete, "1.1"),)
