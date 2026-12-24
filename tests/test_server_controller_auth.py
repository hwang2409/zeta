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
from tests.test_mesh_authority_upgrade import prove
from tests.test_mesh_root_effects import (
    CAP,
    FACTS,
    INTENT,
    TestDeployOperation,
    runtime,
)
from zeta.authority import wire as w
from zeta.authority.controller_policy import offline_command
from zeta.authority.root_authorization import b64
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
@pytest.mark.parametrize("transport", ["unix", "tcp", "websocket"])
async def test_controller_requires_bound_proof_and_live_policy(mesh, tmp_path, monkeypatch, transport):
    trust, root_key, root, domain = mesh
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
        completed = (await call(client, ROOT + "complete", {
            "challenge_id": cid, "handoff_secret": handoff["handoff_secret"], "root_proof": proof,
        }))["result"]
        assert completed["state"] == "authorized" and completed["confirmation_facts"] == FACTS
        raw = trust.record.read_bytes()
        for value in (third["auth_id"], third["challenge"], handoff["handoff_secret"], proof["signature"]):
            assert value.encode() not in raw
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
async def test_negotiated_root_event_is_live_and_reconciles_from_list(mesh, tmp_path):
    from zeta.authority import AuthorityPolicy, root_effects

    trust, _, _, domain = mesh
    server = ZetaServer(home=trust.home, cwd=trust.home, socket_path=short_socket_path(tmp_path))
    owner = TestDeployOperation(domain)
    server.authority_policy = AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=root_effects.RootEffectRegistry({
        CAP: root_effects.Registration(INTENT["effect_kind"], lambda: owner),
    }))
    try:
        await server.start()
        reader, writer = await await_or_fail(asyncio.open_unix_connection(str(server.socket_path)), what="test socket")
        client = ServeClient(reader=reader, writer=writer)
        try:
            await client.request("hello", "hello", {"protocol_version": "1.1", "features": ["mesh_authority_v1"]})
            coordinator = server.authority_policy._root_effects
            projection = await asyncio.to_thread(coordinator.reserve, CAP, INTENT)
            hint = await client.event("root_authorization_required")
            assert hint["data"]["confirmation_facts"] == FACTS
            assert hint["data"]["challenge_id"] == projection["challenge_id"]
            listed = await client.request("list", ROOT + "list", {})
            assert listed["result"]["rows"] == [projection]
            inspected = await client.request("inspect", "mesh_inspect", {})
            assert inspected["result"]["root_authorization"] == listed["result"]
        finally:
            await client.close()
    finally:
        await server.close()
