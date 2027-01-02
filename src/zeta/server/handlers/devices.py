"""Serve methods of ``web_devices_v1`` over the ``zeta.web_devices`` store, and the pairing hello."""

from __future__ import annotations

from functools import partial

from ...web_devices import DEVICE_ID, WebDevices, WebDevicesError, valid_label
from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "web_devices_v1"
PAIR_COMPLETE = "device_pair_complete"  # the one method a pairing connection may call after hello


def _wire_error(exc: WebDevicesError):
    from ..protocol import ErrorDescriptor, invalid_resource_params, resource_error

    if exc.reason == "invalid_params":
        return invalid_resource_params(reason="invalid_params")
    return resource_error({
        "pairing_code_consumed": ErrorDescriptor.PAIRING_CODE_CONSUMED,
        "device_limit": ErrorDescriptor.DEVICE_LIMIT,
        "device_not_found": ErrorDescriptor.DEVICE_NOT_FOUND,
        "busy": ErrorDescriptor.RESOURCE_BUSY,
    }.get(exc.reason, ErrorDescriptor.WEB_DEVICES_UNAVAILABLE))


async def _run(client, call):
    from ..protocol import ErrorDescriptor, resource_error

    store = client.server.web_devices
    if store is None:
        raise resource_error(ErrorDescriptor.WEB_DEVICES_UNAVAILABLE)
    try:
        return await client.connections.run_blocking(partial(call, store))
    except WebDevicesError as exc:
        raise _wire_error(exc) from None
    except OSError:
        # a transient errno (out of descriptors or memory) leaves the file intact; report the store as unavailable
        raise resource_error(ErrorDescriptor.WEB_DEVICES_UNAVAILABLE) from None


def pairing_hello(client, params) -> dict[str, object]:
    """A pairing connection claims no role slot; after hello it may call only ``device_pair_complete``."""
    from ..protocol import ErrorDescriptor, FrameCodec
    from .hello import hello_reply, negotiate_hello

    hello = negotiate_hello(client, {**params, "role": "pairing"})
    # no role slot is claimed, so no event reaches this connection; replies still need an output bound
    output = client.connections.output_state(client)
    if output is not None:
        overflow = ErrorDescriptor.OBSERVER_OUTPUT_OVERFLOW
        output.overflow_frame = FrameCodec().error_response(None, overflow, overflow.meaning)
    client.protocol_version, client._client_version = hello.protocol_version, hello.client_version
    client.features = frozenset(hello.features)
    client.role = "pairing"
    result = hello_reply(client, hello, "pairing")
    result["capabilities"]["requests"] = [PAIR_COMPLETE] if FEATURE in client.features else []
    client.handshaken = True
    return result


def unauthorized():
    from ..protocol import ErrorDescriptor, resource_error

    return resource_error(ErrorDescriptor.UNAUTHORIZED)


async def device_pair_complete(client, request_id, params, controller):
    from ..protocol import invalid_resource_params

    if client.max_role != "pairing":
        raise unauthorized()
    require_params(params, "label")
    if not valid_label(params["label"]):
        raise invalid_resource_params(reason="invalid_params")
    device_id, token = await _run(client, lambda store: store.pair_complete(client.pairing_code, params["label"]))
    return {"device_id": device_id, "device_token": token}


async def device_pair_start(client, request_id, params, controller):
    from ..protocol import ErrorDescriptor, resource_error

    if client.device_id is not None:
        raise resource_error(ErrorDescriptor.DEVICE_CANNOT_PAIR)
    require_params(params)
    code, expires_at = await _run(client, WebDevices.pair_start)
    return {"code": code, "expires_at": expires_at}


async def device_list(client, request_id, params, controller):
    require_params(params)
    rows = await _run(client, WebDevices.devices)
    return {"devices": [{**row, "current": row["device_id"] == client.device_id} for row in rows]}


async def device_revoke(client, request_id, params, controller):
    from ..protocol import invalid_resource_params

    if not isinstance(params, dict) or len(params) != 1 or not (
        (type(params.get("device_id")) is str and DEVICE_ID.fullmatch(params["device_id"]))
        or params.get("all") is True
    ):
        raise invalid_resource_params(reason="invalid_params")
    revoked = await _run(client, lambda store: store.revoke(params.get("device_id")))
    websocket = client.server._websocket
    if websocket is not None:
        await websocket.check_devices()  # close the revoked device's live sockets now, not on the next poll
    return {"revoked": revoked}


METHODS = (
    ResourceMethod(PAIR_COMPLETE, Access.CONTROLLER_READ, device_pair_complete, "1.1"),
    ResourceMethod("device_pair_start", Access.CONTROLLER_WRITE, device_pair_start, "1.1"),
    ResourceMethod("device_list", Access.CONTROLLER_READ, device_list, "1.1"),
    ResourceMethod("device_revoke", Access.CONTROLLER_WRITE, device_revoke, "1.1"),
)
