"""Serve methods of ``web_devices_v2`` over the ``zeta.web_devices`` store: list, sign out, allow."""

from __future__ import annotations

from functools import partial

from ...web_devices import LOCAL_DEVICE, WebDevices, WebDevicesError, valid_device_id
from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "web_devices_v2"


async def _run(client, call):
    from ..protocol import ErrorDescriptor, invalid_resource_params, resource_error

    store = client.server.web_devices
    if store is None:
        raise resource_error(ErrorDescriptor.WEB_DEVICES_UNAVAILABLE)
    try:
        return await client.connections.run_blocking(partial(call, store))
    except WebDevicesError as exc:
        if exc.reason in {"invalid_params", "cannot_revoke_local"}:
            raise invalid_resource_params(reason=exc.reason) from None
        if exc.reason == "busy":
            raise resource_error(ErrorDescriptor.RESOURCE_BUSY) from None
        raise resource_error(ErrorDescriptor.WEB_DEVICES_UNAVAILABLE) from None
    except OSError:
        # a transient errno (out of descriptors or memory) leaves the file intact; report the store as unavailable
        raise resource_error(ErrorDescriptor.WEB_DEVICES_UNAVAILABLE) from None


def _device_id(params) -> str:
    from ..protocol import invalid_resource_params

    require_params(params, "device_id")
    device_id = params["device_id"]
    if device_id == LOCAL_DEVICE:
        return device_id
    if not valid_device_id(device_id):
        raise invalid_resource_params(reason="invalid_params")
    return device_id


async def device_list(client, request_id, params, controller):
    require_params(params)
    rows = await _run(client, WebDevices.listing)
    identity = client.web_identity
    current = identity.device_id if identity is not None else None
    return {"devices": [{**row, "current": row["device_id"] == current} for row in rows]}


async def device_revoke(client, request_id, params, controller):
    device_id = _device_id(params)
    revoked = await _run(client, lambda store: store.set_blocked(device_id, True))
    push = client.server.web_push
    if revoked and push is not None:
        # a signed-out device gets no push; a CLI or TUI sign-out is dropped at the next send
        await push.forget_devices([device_id])
    websocket = client.server._websocket
    if websocket is not None:
        await websocket.check_devices()  # close the device's live sockets now, not on the next poll
    return {"revoked": revoked}


async def device_allow(client, request_id, params, controller):
    device_id = _device_id(params)
    return {"allowed": await _run(client, lambda store: store.set_blocked(device_id, False))}


METHODS = (
    ResourceMethod("device_list", Access.CONTROLLER_READ, device_list, "1.1"),
    ResourceMethod("device_revoke", Access.CONTROLLER_WRITE, device_revoke, "1.1"),
    ResourceMethod("device_allow", Access.CONTROLLER_WRITE, device_allow, "1.1"),
)
