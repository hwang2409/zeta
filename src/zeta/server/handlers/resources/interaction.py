"""The opt-in serve request for interaction with a resident session."""

from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "shared_session_interaction"
JOIN = "session_interaction_join"


async def join(client, request_id, params, controller):
    from ...session_replay import join_interaction

    require_params(params, "session_id")
    return await join_interaction(client, params["session_id"])


METHODS = (ResourceMethod(JOIN, Access.CONTROLLER_WRITE, join, since="1.1"),)
