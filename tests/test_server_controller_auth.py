"""Listener admission and registered controller proof are separate on every transport."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from websockets.asyncio.client import connect

from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from tests.test_authority_policy import make_trust
from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
from tests.test_mesh_root_effects import (
    CAP,
    FACTS,
    INTENT,
    TestDeployOperation,
    plain_digest,
    runtime,
)
from zeta.authority import wire as w
from zeta.authority.controller_policy import offline_command
from zeta.authority.root_authorization import b64, bounded_binary
from zeta.server import ZetaServer
from zeta.server.handlers.resources import mesh as authority_resource
from zeta.storage_format import StorageFormatError, advance

pytestmark = pytest.mark.platform
pytest_plugins = ("tests.support.socket_fixtures", "tests.test_mesh_root_effects")
FEATURES = ["serve_controller_auth_v1", "mesh_authority_v1", "serve_observers"]
BEGIN = "serve_controller_auth_begin"
COMPLETE = "serve_controller_auth_complete"
ROOT = "mesh_root_authorization_"


def _signature(key, challenge, features):
    body = {field: challenge[field] for field in ("auth_id", "challenge", "instance_id", "connection_id")}
    body.update(credential_name="door", credential_generation=challenge["generation"],
                protocol_version="1.1", features=sorted(features))
    return {"auth_id": challenge["auth_id"], "signature": b64(key.sign(
        b"zeta.serve.trusted-controller.v1\0" + w.canonical(body)
    ))}


@pytest.mark.asyncio
@pytest.mark.parametrize(("transport", "local"), [("unix", False), ("tcp", False), ("websocket", False), ("unix", True)])
async def test_controller_requires_bound_proof_and_live_policy(mesh, tmp_path, monkeypatch, transport, local):
    trust, root_key, root, domain = mesh
    if local:
        trust = make_trust(tmp_path / "enclave-home", epoch=31)
        root = bootstrap_v2(trust, root_key, kind="secure_enclave")
    home = trust.home
    key = Ed25519PrivateKey.generate()
    public = tmp_path / "door.pub"
    public.write_text(b64(key.public_key().public_bytes_raw()))
    saved = offline_command(home, "enroll", credential_name="door", public_key_file=public)
    assert saved["controllers"][0]["generation"] == 1
    artifact = home / "mesh" / "controller-policy.json"
    assert artifact.read_bytes() == w.canonical(saved)
    # test-contract: seam inject the durable test owner; production has no registered effect owner
    coordinator = runtime(trust, TestDeployOperation(domain))
    projection = await await_or_fail(asyncio.to_thread(coordinator.reserve, CAP, INTENT), what="reserve test effect")
    cid = projection["challenge_id"]
    reads = []

    def policy(_client):
        reads.append(True)
        return SimpleNamespace(_root_effects=coordinator)

    # test-contract: seam route the wire handler to the test owner and observe unauthorized owner entry
    monkeypatch.setattr(authority_resource, "_policy", policy)
    server = ZetaServer(home=home, cwd=home, **({"port": 0} if transport == "tcp" else {
        "socket_path": short_socket_path(tmp_path), **({"ws_port": 0} if transport == "websocket" else {}),
    }))
    clients = []

    async def open_client():
        params = {"protocol_version": "1.1", "features": FEATURES}
        if transport == "websocket":
            data = json.loads((home / "run" / "serve.ws.json").read_text())
            ws = await await_or_fail(connect(f"ws://127.0.0.1:{data['port']}/", subprotocols=[
                "zeta.v1", f"zeta.bearer.{data['controller_token']}",
            ]), what="test WebSocket")
            client = ServeClient(websocket=ws)
        else:
            if transport == "tcp":
                params["token"] = json.loads((home / "run" / f"serve.tcp.{server.port}.json").read_text())["token"]
                opened = asyncio.open_connection("127.0.0.1", server.port)
            else:
                opened = asyncio.open_unix_connection(str(server.socket_path))
            reader, writer = await await_or_fail(opened, what="test socket")
            client = ServeClient(reader=reader, writer=writer)
        clients.append(client)
        return client, params

    async def call(client, method, params=None):
        return await client.request(method, method, params)

    def code(reply):
        return reply["error"]["data"]["code"]

    args = {"challenge_id": cid, "expected_revision": projection["challenge_revision"]}
    try:
        await server.start()
        with pytest.raises(StorageFormatError, match="active writers"):
            offline_command(home, "revoke", credential_name="door", expected_generation=1)
        observer, observer_params = await open_client()
        observed = (await call(observer, "hello", observer_params | {"role": "observer"}))["result"]
        assert ROOT + "begin" not in observed["capabilities"]["requests"]
        assert code(await call(observer, ROOT + "begin", args)) == "trusted_controller_required"
        assert code(await call(observer, BEGIN, {"name": "door"})) == "observer_read_only"
        client, params = await open_client()
        hello = (await call(client, "hello", params))["result"]
        features = hello["capabilities"]["features"]
        assert set(FEATURES) <= set(features)
        for method in ("begin", "complete", "cancel"):
            assert code(await call(client, ROOT + method, {"delivery_tool_policy": "invalid"})) == "trusted_controller_required"
        assert reads == []
        assert (await call(client, ROOT + "list"))["result"]["rows"] == [projection]
        first = (await call(client, BEGIN, {"name": "door"}))["result"]
        second = (await call(client, BEGIN, {"name": "door"}))["result"]
        assert first["auth_id"] != second["auth_id"] and first["challenge"] != second["challenge"]
        assert first["connection_id"] == second["connection_id"]
        assert second["instance_id"] == hello["instance_id"]
        assert code(await call(client, COMPLETE, _signature(key, first, features))) == "trusted_controller_auth_failed"
        assert code(await call(client, COMPLETE, _signature(key, second, features))) == "trusted_controller_auth_failed"
        third = (await call(client, BEGIN, {"name": "door"}))["result"]
        assert (await call(client, COMPLETE, _signature(key, third, features)))["result"] == {
            "authenticated": True, "class": "trusted_controller", "name": "door", "generation": 1,
        }
        handoff = (await call(client, ROOT + "begin", args))["result"]
        assert handoff["confirmation_facts"] == FACTS
        tbs = trust.stored()["root_authorizations"][0]["challenge_tbs"]
        proof = prove(root_key, root, "root_authorization", tbs, counter=3)
        completion = {"challenge_id": cid, "handoff_secret": handoff["handoff_secret"]}
        prompts = []
        if local:
            from zeta.authority import _mac_secure_enclave as mac
            from zeta.authority import root_effects

            class Security:
                def sign(self, _tag, _public_key, message):
                    prompts.append(message)
                    return bounded_binary(proof["signature"], 8, 72)

            # test-contract: seam exercise the RPC and adapter without local hardware or platform changes.
            monkeypatch.setattr(mac, "_Security", Security)
            monkeypatch.setattr(root_effects, "sys", SimpleNamespace(platform="darwin"))
            completion["invoke_local"] = True
        else:
            completion["root_proof"] = proof
        completed = (await call(client, ROOT + "complete", completion))["result"]
        assert completed["state"] == "authorized" and completed["confirmation_facts"] == FACTS
        raw = trust.record.read_bytes()
        for value in (third["auth_id"], third["challenge"], handoff["handoff_secret"], proof["signature"]):
            assert value.encode() not in raw
        if local:
            # Simulate retrying the identical request after the first reply was lost.
            retry = await call(client, ROOT + "complete", completion)
            assert retry["result"] == {**completed, "duplicate": True}
            assert len(prompts) == 1
            assert "result" not in w.decode((domain / (cid + ".json")).read_bytes())
        else:
            assert code(await call(client, ROOT + "complete", {"challenge_id": cid,
                "handoff_secret": handoff["handoff_secret"], "invoke_local": True})) == "mesh_authority_refused"
        saved["revision"] += 1
        saved["controllers"][0].update(generation=2, state="revoked")
        artifact.write_bytes(w.canonical(saved))  # simulate an external policy change in this temp home
        reads.clear()
        assert code(await call(client, ROOT + "cancel", args)) == "trusted_controller_required"
        assert reads == [] and trust.record.read_bytes() == raw
    finally:
        try:
            for client in clients:
                await client.close()
        finally:
            await await_or_fail(server.close(), what="controller test server close")


def test_offline_controller_compare_and_swap_and_unsafe_policy(tmp_path):
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=28)
    file = tmp_path / "credential.pub"
    file.write_text(b64(Ed25519PrivateKey.generate().public_key().public_bytes_raw()))
    offline_command(home, "enroll", credential_name="door", public_key_file=file)
    file.write_text(b64(Ed25519PrivateKey.generate().public_key().public_bytes_raw()))
    with pytest.raises(w.AuthorityRefusal, match="^stale_generation$"):
        offline_command(home, "rotate", credential_name="door", public_key_file=file, expected_generation=2)
    data = offline_command(home, "rotate", credential_name="door", public_key_file=file, expected_generation=1)
    assert data["controllers"][0]["generation"] == 2
    data = offline_command(home, "revoke", credential_name="door", expected_generation=2)
    assert data["controllers"][0]["state"] == "revoked"
    assert data["controllers"][0]["generation"] == 3
    artifact = home / "mesh" / "controller-policy.json"
    artifact.chmod(0o644)
    from zeta.authority.controller_policy import PolicyUnavailable

    with pytest.raises(PolicyUnavailable):
        offline_command(home, "list")


@pytest.mark.asyncio
async def test_negotiated_root_events_are_live_and_reconcile_from_status(mesh, tmp_path):
    from tests.support.replay_transport import connect_replay, negotiate
    from tests.support.serve_contract import check_schema
    from tests.test_server_replay_table import _backend_factory
    from zeta.authority import AuthorityPolicy, root_effects

    trust, key, root, domain = mesh
    server = ZetaServer(home=trust.home, cwd=trust.home, socket_path=short_socket_path(tmp_path),
                        provider="codex", backend_factory=_backend_factory)
    owner = TestDeployOperation(domain)
    server.authority_policy = AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=root_effects.RootEffectRegistry({
        CAP: root_effects.Registration(INTENT["effect_kind"], lambda _home: owner, root_effects.four_field_target, plain_digest),
    }))
    coordinator = server.authority_policy._root_effects
    prefix = "root_authorization_"
    try:
        await server.start()
        client = await connect_replay(server, "unix")
        try:
            assert "result" in await negotiate(client, extra=("mesh_authority_v1",))
            created = await client.request(2, "new_session", {})
            session_id = created["result"]["session"]["session_id"]
            params = {"session_id": session_id}
            joined = await client.request(3, "session_history_and_subscribe", params)
            cursor = joined["result"]["replay"]["history_seq"]

            async def hint(suffix):
                name = prefix + suffix
                event = await client.event(name)
                check_schema(event, f"/events/{name}/params")
                assert "stream_id" not in event and "seq" not in event
                return event["data"]

            pending = await asyncio.to_thread(coordinator.reserve, CAP, INTENT)
            cid = pending["challenge_id"]
            required = await hint("required")
            assert required["confirmation_facts"] == FACTS and required["challenge_id"] == cid
            began = await asyncio.to_thread(coordinator.begin, cid, pending["challenge_revision"])
            tbs = (await asyncio.to_thread(trust.stored))["root_authorizations"][0]["challenge_tbs"]
            assertion = prove(key, root, "root_authorization", tbs, counter=3)

            def fail_owner(changes):
                if changes.get("state") == "authorized":
                    raise OSError("test A2 cut")

            owner.injector = fail_owner
            with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
                await asyncio.to_thread(coordinator.complete, cid, began["handoff_secret"], assertion)
            assert (await hint("availability_changed"))["availability"] == "unavailable"
            status = await client.request(4, "status", {})
            assert status["result"]["mesh_authority"]["root_authorization"]["availability"] == "unavailable"
            owner.injector = lambda _changes: None
            assert (await hint("availability_changed"))["availability"] == "available"
            authorized = await asyncio.to_thread(coordinator.list)
            canceled = await asyncio.to_thread(coordinator.cancel, cid, authorized["rows"][0]["challenge_revision"])
            changed = await hint("changed")
            assert changed["state"] == "canceled_after_authorization" and changed["challenge_id"] == cid
            listed = (await client.request(5, ROOT + "list", {}))["result"]
            assert listed["rows"] == [{key: value for key, value in canceled.items() if key != "duplicate"}]
            status = (await client.request(6, "status", {}))["result"]
            assert status["mesh_authority"]["root_authorization"] == listed
            rejoined = await client.request(7, "session_history_and_subscribe", params)
            assert rejoined["result"]["replay"]["history_seq"] == cursor
            await client.request(8, "status", {})
            assert [event["event"] for frame in client.wire_received if
                    (event := frame.get("params", {})).get("event", "").startswith(prefix)] == [
                prefix + suffix for suffix in ("required", "availability_changed", "availability_changed", "changed")
            ]
        finally:
            owner.injector = lambda _changes: None
            await client.close()
    finally:
        await server.close()
