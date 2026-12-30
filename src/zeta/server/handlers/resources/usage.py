"""``usage_read_v1``: the controller-only ``usage_query`` resource (adapter in ``handlers/usage.py``)."""

from __future__ import annotations

from ...resource_protocol import Access, ResourceMethod

FEATURE = "usage_read_v1"


async def usage_query(client, request_id, params, controller):
    # imported here: the adapter imports serve's protocol table, which collects this family
    from ..usage import usage_query as read

    return await read(client, request_id, params, controller)


METHODS = (ResourceMethod("usage_query", Access.CONTROLLER_READ, usage_query),)
