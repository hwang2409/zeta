"""Negotiated authority requests. There is no trust-import interface here."""

from dataclasses import asdict

from ....authority import AuthorityPolicy, AuthorityRefusal, AuthorityTarget
from ....authority import wire as w
from ....authority.signer import AuthoritySigner, inspect_authority
from ....storage_format import StorageFormatError
from ...resource_protocol import Access, ResourceMethod

FEATURE = "mesh_authority_v1"


def _policy(client) -> AuthorityPolicy:
    signer = client.server.authority_signer
    return signer.policy if signer is not None else client.server.authority_policy


def _inspect(client, session_id=None, parent_session_id=None) -> dict:
    result = asdict(inspect_authority(_policy(client), client.server.authority_signer, session_id, parent_session_id))
    for key in ("root_authorization", "parent_root_authorization"):
        if result[key] is None:
            del result[key]
    return result


async def _work(client, job):
    from ...protocol import ErrorDescriptor, ProtocolError

    try:
        return await client.connections.run_blocking(job)
    except AuthorityRefusal as exc:
        raise ProtocolError(ErrorDescriptor.MESH_AUTHORITY_REFUSED, "mesh authority refused", {"reason": exc.code}) from None
    except (OSError, StorageFormatError):
        raise ProtocolError(ErrorDescriptor.MESH_AUTHORITY_REFUSED, "mesh authority refused", {"reason": "authority_unavailable"}) from None


async def inspect(client, request_id, params, controller):
    def job():
        w.exact(params, "")
        return _inspect(client)

    return await _work(client, job)


async def status(client, session: dict) -> dict:
    return await _work(client, lambda: _inspect(client, session.get("session_id"), session.get("parent_session_id")))


async def attest(client, request_id, params, controller):
    from ...protocol import ErrorDescriptor, ProtocolError

    runtime = controller.runtime
    if runtime.opened is None:
        raise ProtocolError(ErrorDescriptor.MESH_AUTHORITY_REFUSED, "mesh authority refused", {"reason": "no_active_session"})
    session_id = runtime.session_id
    signer: AuthoritySigner | None = client.server.authority_signer
    delivery = signer.current_delivery(client) if signer is not None and signer.session_id == session_id else None

    def job():
        w.exact(params, "capability target operation_id payload_digest")
        target = AuthorityTarget(**w.exact(params["target"], "device_id project_id session_id attention_id"))
        if signer is None:
            raise AuthorityRefusal("signer_not_configured")
        return signer.attest(delivery, params["capability"], target, params["operation_id"], params["payload_digest"])

    return await _work(client, job)


async def activate_policy(client, request_id, params, controller):
    def job():
        w.exact(params, "policy expected_state_revision")
        expected = w.integer(params["expected_state_revision"], 1)
        _policy(client).activate_policy(params["policy"], expected)
        return _inspect(client)

    return await _work(client, job)


async def recover(client, request_id, params, controller):
    def job():
        w.exact(params, "recovery expected_state_revision")
        expected = w.integer(params["expected_state_revision"], 1)
        result = asdict(_policy(client).recover(params["recovery"], expected))
        return {key: value for key, value in result.items() if key not in {"issuer_key_id", "duplicate"}}

    return await _work(client, job)


async def watch_mismatches(server):
    """Relay the authority owner's existing deduplicated event, not its evidence."""
    import asyncio

    from ....authority.store import subscribe_mismatches
    from ....storage_format import StorageFeature, feature_enabled
    from ...protocol import EventDescriptor

    if not feature_enabled(server.manager.observed_storage_epoch, StorageFeature.MESH_AUTHORITY):
        return None
    loop = asyncio.get_running_loop()

    def publish(body):
        for client in server.connections.clients():
            server.connections.publish_connection(client, EventDescriptor.MESH_AUTHORITY_EFFECT_MISMATCH, None, data=body)

    def receive(body):
        loop.call_soon_threadsafe(publish, body)

    return await asyncio.to_thread(subscribe_mismatches, server.home, receive)



async def watch_root_authorizations(server):
    import asyncio

    from ....protocol.types import StreamEventType
    from ....storage_format import StorageFeature, feature_enabled
    from ...event_contract import STREAM_EVENT_WIRE_EVENTS
    from ...protocol import EventDescriptor

    if not feature_enabled(server.manager.observed_storage_epoch, StorageFeature.ROOT_AUTHORIZATION):
        return None
    loop = asyncio.get_running_loop()
    connections = server.connections
    policy = server.authority_signer.policy if server.authority_signer is not None else server.authority_policy

    def publish(event: EventDescriptor, body):
        for client in connections.clients():
            connections.publish_connection(client, event, None, data=body)

    def receive(kind, body):
        if not loop.is_closed():
            loop.call_soon_threadsafe(publish, STREAM_EVENT_WIRE_EVENTS[StreamEventType(kind)], body)

    close = await asyncio.to_thread(policy._root_effects.subscribe, receive)

    async def stop():
        await asyncio.to_thread(close)

    return stop


async def root_list(client, request_id, params, controller):
    from ....storage_format import StorageFeature, feature_enabled

    def job():
        w.exact(params, "")
        if not feature_enabled(client.server.manager.observed_storage_epoch, StorageFeature.ROOT_AUTHORIZATION):
            return {"availability": "unavailable", "code": "authority_unavailable"}
        return _policy(client)._root_effects.list()

    return await _work(client, job)


async def root_begin(client, request_id, params, controller):
    def job():
        w.exact(params, "challenge_id expected_revision")
        return _policy(client)._root_effects.begin(params["challenge_id"], params["expected_revision"])

    return await _work(client, job)


async def root_complete(client, request_id, params, controller):
    def job():
        if "invoke_local" in params:
            w.exact(params, "challenge_id handoff_secret invoke_local")
            w.require(params["invoke_local"] is True)
            return _policy(client)._root_effects.complete(params["challenge_id"], params["handoff_secret"],
                                                         None, invoke_local=True)
        w.exact(params, "challenge_id handoff_secret root_proof")
        return _policy(client)._root_effects.complete(params["challenge_id"], params["handoff_secret"],
                                                     params["root_proof"], browser_only=True)

    return await _work(client, job)


async def root_cancel(client, request_id, params, controller):
    def job():
        w.exact(params, "challenge_id expected_revision")
        return _policy(client)._root_effects.cancel(params["challenge_id"], params["expected_revision"])

    return await _work(client, job)

METHODS = (
    ResourceMethod("mesh_inspect", Access.READ, inspect, since="1.1"),
    ResourceMethod("mesh_attest", Access.CONTROLLER_WRITE, attest, since="1.1"),
    ResourceMethod("mesh_activate_policy", Access.CONTROLLER_WRITE, activate_policy, since="1.1"),
    ResourceMethod("mesh_recover", Access.CONTROLLER_WRITE, recover, since="1.1"),
    ResourceMethod("mesh_root_authorization_list", Access.READ, root_list, since="1.1"),
    ResourceMethod("mesh_root_authorization_begin", Access.TRUSTED_CONTROLLER_WRITE, root_begin, since="1.1", direct_only=True),
    ResourceMethod("mesh_root_authorization_complete", Access.TRUSTED_CONTROLLER_WRITE, root_complete, since="1.1", direct_only=True),
    ResourceMethod("mesh_root_authorization_cancel", Access.TRUSTED_CONTROLLER_WRITE, root_cancel, since="1.1"),
)
