"""Serve methods of ``web_push_v1``: push subscriptions of the hosted web app's devices.

Web transport only: each method binds to the socket's admitted device (This Mac is
``local``). Endpoints and keys go into the store and never come back out.
"""

from __future__ import annotations

from functools import partial

from ...web_push import WebPushError, WebPushStore
from ...web_push.store import SUBSCRIPTION_ID
from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "web_push_v1"


def _push(client):
    from ..protocol import ErrorDescriptor, resource_error

    push = client.server.web_push
    if push is None or client.web_identity is None:
        raise resource_error(ErrorDescriptor.WEB_PUSH_UNAVAILABLE)
    return push


def _refusal(exc: Exception) -> Exception:
    from ..protocol import ErrorDescriptor, invalid_resource_params, resource_error

    if isinstance(exc, WebPushError) and exc.reason == "busy":
        return resource_error(ErrorDescriptor.RESOURCE_BUSY)
    if isinstance(exc, WebPushError) and exc.reason != "file_refused":
        return invalid_resource_params(reason=exc.reason)
    # a refused file, or a transient errno that leaves it intact
    return resource_error(ErrorDescriptor.WEB_PUSH_UNAVAILABLE)


async def _run(client, call):
    push = _push(client)
    try:
        return await client.connections.run_blocking(partial(call, push.store))
    except (WebPushError, OSError) as exc:
        raise _refusal(exc) from None


def _subscription_id(params) -> str:
    from ..protocol import invalid_resource_params

    require_params(params, "subscription_id")
    value = params["subscription_id"]
    if type(value) is not str or SUBSCRIPTION_ID.fullmatch(value) is None:
        raise invalid_resource_params(reason="unknown_subscription")
    return value


async def web_push_config(client, request_id, params, controller):
    require_params(params)

    def read(store: WebPushStore):
        return {"public_key": store.public_key(), "subscriptions": store.listing()}

    return await _run(client, read)


async def web_push_subscribe(client, request_id, params, controller):
    require_params(params, "endpoint", "keys", "kinds")
    device_id = client.web_identity.device_id if client.web_identity is not None else ""
    subscription_id = await _run(
        client, lambda store: store.subscribe(device_id, params["endpoint"], params["keys"], params["kinds"]),
    )
    return {"subscription_id": subscription_id}


async def web_push_unsubscribe(client, request_id, params, controller):
    subscription_id = _subscription_id(params)
    return {"removed": await _run(client, lambda store: store.unsubscribe(subscription_id))}


async def web_push_test(client, request_id, params, controller):
    from ..protocol import invalid_resource_params

    subscription_id = _subscription_id(params)
    push = _push(client)
    try:
        status = await push.send_test(subscription_id)
    except (WebPushError, OSError) as exc:
        raise _refusal(exc) from None
    if status is None:
        raise invalid_resource_params(reason="unknown_subscription")
    return {"sent": 200 <= status < 300, "status": status}


async def web_presence(client, request_id, params, controller):
    from ..protocol import invalid_resource_params

    require_params(params, "visible")
    if type(params["visible"]) is not bool:
        raise invalid_resource_params()
    _push(client).set_presence(client, client.web_identity.device_id, params["visible"])
    return {}


METHODS = (
    ResourceMethod("web_push_config", Access.CONTROLLER_READ, web_push_config, "1.1"),
    ResourceMethod("web_push_subscribe", Access.CONTROLLER_WRITE, web_push_subscribe, "1.1"),
    ResourceMethod("web_push_unsubscribe", Access.CONTROLLER_WRITE, web_push_unsubscribe, "1.1"),
    ResourceMethod("web_push_test", Access.CONTROLLER_WRITE, web_push_test, "1.1"),
    ResourceMethod("web_presence", Access.CONTROLLER_READ, web_presence, "1.1"),
)
