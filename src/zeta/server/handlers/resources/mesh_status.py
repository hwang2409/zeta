"""Negotiated status publication and verified reads; no remote ingress/rebuild."""

import asyncio

from ....authority import wire as w
from ....mesh_status import projection, store
from ....mesh_status.receiver import (
    EVENT_CHANGED,
    EVENT_INVALIDATED,
    EVENT_VERIFIED,
    MeshStatusReceiver,
    subscribe,
)
from ...resource_protocol import Access, ResourceMethod
from .mesh import _work

FEATURE = "mesh_status_v1"


def _receiver(client):
    return MeshStatusReceiver(client.server.home, client.server.manager.observed_storage_epoch)


def _read(keys, method, *fields):
    async def handle(client, request_id, params, controller):
        from ...protocol import (
            ErrorDescriptor,
            FrameCodec,
            ProtocolError,
            mesh_status_read_error,
        )

        def work():
            w.exact(params, keys)
            return method(_receiver(client), *(params[field] for field in fields))

        result = await _work(client, work)
        if "code" in result:
            raise mesh_status_read_error(result)
        if not FrameCodec().response_fits(request_id, result):
            raise ProtocolError(ErrorDescriptor.MESH_STATUS_UNAVAILABLE, "mesh status read unavailable")
        return result

    return handle


def _local(operation):
    async def local(client, request_id, params, controller):
        from ...protocol import ErrorDescriptor, ProtocolError

        try:
            params = projection.request(operation, params)
            loop = controller.runtime.loop
            owner = loop.mesh_status_owner if loop is not None else None
            w.require(owner is not None, "setup_required")
            return await owner.request(operation, params)
        except w.AuthorityRefusal as exc:
            raise ProtocolError(ErrorDescriptor.MESH_AUTHORITY_REFUSED, "mesh status refused", {"reason": exc.code}) from None
        except OSError:
            raise ProtocolError(ErrorDescriptor.MESH_AUTHORITY_REFUSED, "mesh status unavailable") from None

    return local


async def status(runtime, session):
    loop = runtime.loop
    owner = loop.mesh_status_owner if loop is not None else None
    local = {"state": "setup_required", "delivery": "not_joined", "status": None}
    if owner is not None:
        try:
            local = await owner.request("get", {})
        except (w.AuthorityRefusal, OSError):
            local["state"] = "unavailable"
    viewed = session.get("session_id")
    return projection.local_view(local, viewed=viewed, owner=session.get("parent_session_id") or runtime.session_id)


async def watch(server):
    from ...protocol import EventDescriptor

    if not store.enabled(server.manager.observed_storage_epoch):
        return None
    receiver = MeshStatusReceiver(server.home, server.manager.observed_storage_epoch)
    loop = asyncio.get_running_loop()

    def publish(event: EventDescriptor, data):
        for client in server.connections.clients():
            server.connections.publish_connection(client, event, None, data=data)

    receiver_events = {
        EVENT_CHANGED: EventDescriptor.MESH_STATUS_CHANGED,

        EVENT_VERIFIED: EventDescriptor.MESH_STATUS_VERIFIED,
        EVENT_INVALIDATED: EventDescriptor.MESH_STATUS_INVALIDATED,
    }

    def receive(event, data):
        loop.call_soon_threadsafe(publish, receiver_events[event], data)

    unsubscribe = subscribe(server.home, receive)

    def reconcile():
        try:
            receiver.list_verified()
        except (OSError, w.AuthorityRefusal):
            pass

    await asyncio.to_thread(reconcile)

    async def expiry():
        while True:
            await asyncio.sleep(1)
            await asyncio.to_thread(reconcile)

    task = asyncio.create_task(expiry())

    async def close():
        unsubscribe()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    return close


async def watch_mesh_events(server):
    """Start and stop both mesh event sources as one serve lifetime."""
    from contextlib import AsyncExitStack

    from .mesh import watch_mismatches, watch_root_authorizations

    async with AsyncExitStack() as owners:
        if (stop := await watch_mismatches(server)) is not None:
            owners.callback(stop)
        if (stop_root := await watch_root_authorizations(server)) is not None:
            owners.push_async_callback(stop_root)
        if (stop_status := await watch(server)) is not None:
            owners.push_async_callback(stop_status)
        return owners.pop_all().aclose


METHODS = (
    ResourceMethod("mesh_status_publish", Access.CONTROLLER_WRITE, _local("publish"), since="1.1"),
    ResourceMethod("mesh_status_get", Access.READ, _local("get"), since="1.1"),
    ResourceMethod("mesh_status_rotate", Access.CONTROLLER_WRITE, _local("rotate"), since="1.1"),
    ResourceMethod("mesh_status_recover", Access.CONTROLLER_WRITE, _local("recover"), since="1.1"),
    ResourceMethod("mesh_status_verified_list", Access.READ, _read("", lambda receiver, *args: receiver.metadata(*args)), since="1.1"),
    ResourceMethod("mesh_status_verified_get", Access.READ,
                   _read("identity expected_identity_revision", lambda receiver, *args: receiver.verified_unit(*args), "identity", "expected_identity_revision"),
                   since="1.1"),
    ResourceMethod("mesh_status_history_list", Access.READ,
                   _read("since_day", lambda receiver, *args: receiver.history_metadata(*args), "since_day"), since="1.1"),
    ResourceMethod("mesh_status_history_day_get", Access.READ,
                   _read("utc_day", lambda receiver, *args: receiver.history_day(*args), "utc_day"), since="1.1"),
)
