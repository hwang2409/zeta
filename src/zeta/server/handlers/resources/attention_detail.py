"""One attention item with the question text the decisions view shows (``state_attention_detail_v1``)."""

from ...resource_protocol import Access, ResourceMethod

FEATURE = "state_attention_detail_v1"


async def state_attention_detail(client, request_id, params, controller):
    # imported here: serve's protocol module collects this family while it loads
    from ..state import project_state_handler

    return await project_state_handler("attention_detail")(client, request_id, params, controller)


METHODS = (ResourceMethod("state_attention_detail", Access.CONTROLLER_READ, state_attention_detail),)
