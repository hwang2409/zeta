"""The same temp-home authority through the production signer and render paths."""

import asyncio
import json
import threading
from dataclasses import asdict
from io import StringIO

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from rich.console import Console

from tests.support.fake_backend import FakeBackend
from tests.support.owned import hang_guard, owned_app
from tests.support.serve_close import close_serve
from tests.support.server_client import read, request
from tests.support.sockets import short_socket_path
from tests.test_authority_policy import (
    TARGET,
    key_id,
    make_trust,
    recovery_bundle,
    sign,
)
from tests.test_autonomy_source import (
    MemoryRootAdapter,
    install_certificate,
    write_source,
)
from tests.test_mesh_authority_upgrade import bootstrap_v2
from zeta.authority import AdmissionFacts, AuthorityRefusal, AutonomySource, wire
from zeta.authority.signer import ActiveDelivery, AuthoritySigner
from zeta.cli import mesh as mesh_cli
from zeta.cli.main import main
from zeta.core.store import ConversationStore
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.storage_format import advance
from zeta.tui.app import TUIApp
from zeta.tui.slash_handlers.status_card import status_card_lines

pytestmark = pytest.mark.platform
pytest_plugins = ("tests.support.socket_fixtures",)
FEATURE = "mesh_authority_v1"
INPUT = {"capability": "work.request", "target": asdict(TARGET), "operation_id": "exact-work",
         "payload_digest": wire.sha(b"work")}


class MemoryAdapter:
    def __init__(self, subject):
        self.subject = subject
        self.key_id = key_id(subject)
        self.available = True
        self.signing_thread = None

    def healthy(self):
        self.signing_thread = threading.get_ident()
        return self.available

    def sign(self, message):
        assert threading.get_ident() == self.signing_thread
        return self.subject.sign(message)


def test_active_delivery_cannot_be_forged_reused_or_inherited(tmp_path):
    trust = make_trust(tmp_path)
    trust.bootstrap(grants=[{"capability": "work.request", "projects": ["example"], "machines": ["receiver"], "conditions": []}])
    trust.install(trust.certificate(source_ceiling=["front_door_agent", "imessage", "web"]))
    signer = AuthoritySigner(trust.policy, "front-door", MemoryAdapter(trust.subject))
    owner = object()

    def attest(delivery, capability="work.request"):
        return signer.attest(delivery, capability, TARGET, "exact-work", INPUT["payload_digest"])

    for source in ("imessage", "web"):
        with signer.authenticated_delivery(owner, source, "event", notify_on_complete=False) as delivery:
            with pytest.raises(AuthorityRefusal, match="^invalid_delivery$"):
                attest(ActiveDelivery(source, "event", False))
            with pytest.raises(AuthorityRefusal):
                attest(delivery, "deploy.production")
            signed = attest(delivery)
            assert signed["tbs"]["authority"] == "operator_originated"
            assert signed["tbs"]["source"] == {"class": source, "event_id": "event"}
            for wrong in (("imessage" if source == "web" else "web", "event"), (source, "other"), None):
                with pytest.raises(AuthorityRefusal, match="^invalid_delivery$"):
                    trust.policy.admit(signed, b"work", TARGET, AdmissionFacts(authenticated_delivery=wrong))
        with pytest.raises(AuthorityRefusal, match="^invalid_delivery$"):
            attest(delivery)
    assert trust.policy.admit(signed, b"work", TARGET, AdmissionFacts(authenticated_delivery=("web", "event"))).reason == "budget_counter_unavailable"
    with signer.autonomous_delivery(owner, "follow-on", notify_on_complete=False) as follow_on:
        envelope = attest(follow_on)
        assert envelope["tbs"]["authority"] == "agent_delegated"
        assert envelope["tbs"]["source"] == {"class": "front_door_agent", "event_id": "follow-on"}


@pytest.mark.asyncio
async def test_negotiated_mesh_attest_without_active_session(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=25)
    server = ZetaServer(home=tmp_path, cwd=tmp_path, socket_path=short_socket_path(tmp_path))
    writer = None
    try:
        await server.start()
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(server.socket_path)), hang_guard(10))
        hello = (await request(reader, writer, "hello", "hello", {
            "protocol_version": "1.1", "features": [FEATURE],
        }))[-1]
        assert FEATURE in hello["result"]["capabilities"]["features"]

        reply = (await request(reader, writer, "attest", "mesh_attest", INPUT))[-1]
        error = reply["error"]
        data = error.get("data", {})
        assert (error["code"], data.get("reason")) == (-32005, "no_active_session")
        assert data == {"code": "mesh_authority_refused", "reason": "no_active_session"}
        assert set(reply) == {"jsonrpc", "id", "error"}
        assert reply["jsonrpc"] == "2.0"
        assert reply["id"] == "attest"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_negotiated_serve_signing_and_signed_cas(tmp_path):
    trust = make_trust(tmp_path)
    trust.bootstrap()
    trust.install()
    backend = FakeBackend([])
    server = ZetaServer(home=tmp_path, cwd=tmp_path, socket_path=short_socket_path(tmp_path),
                        provider="codex", backend_factory=lambda *_: (backend, "offline"))
    writer = None
    try:
        await server.start()
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(server.socket_path)), hang_guard(10))

        async def call(method, params=None):
            return (await request(reader, writer, method, method, params or {}))[-1]

        hello = await call("hello", {"protocol_version": "1.1", "features": [FEATURE]})
        assert FEATURE in hello["result"]["capabilities"]["features"]
        for method in ("mesh_bootstrap", "mesh_certificate_install", "mesh_import_root"):
            assert (await call(method))["error"]["code"] == -32601
        assert (await call("mesh_inspect"))["result"]["signing"] == "not_applicable"
        created = await call("new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        adapter = MemoryAdapter(trust.subject)
        signer = AuthoritySigner(trust.policy, session_id, adapter)
        server.authority_signer = signer
        [client] = server.connections.clients()
        assert (await call("mesh_attest", INPUT))["error"]["data"]["reason"] == "invalid_delivery"
        with signer.authenticated_delivery(object(), "imessage", "elsewhere", notify_on_complete=False):
            assert (await call("mesh_attest", INPUT))["error"]["data"]["reason"] == "invalid_delivery"
        with signer.authenticated_delivery(client, "imessage", "exact-event", notify_on_complete=False):
            for claim in ({"authority": "operator"}, {"source": {"class": "web", "event_id": "different"}},
                          {"authenticated": True}):
                assert (await call("mesh_attest", INPUT | claim))["error"]["data"]["reason"] == "invalid_schema"
            result = (await call("mesh_attest", INPUT))["result"]
            assert result["tbs"]["source"] == {"class": "imessage", "event_id": "exact-event"}
            assert result["tbs"]["authority"] == "operator_originated"
            assert adapter.signing_thread != threading.get_ident()
            duplicate = json.dumps({"jsonrpc": "2.0", "id": "duplicate", "method": "mesh_attest", "params": INPUT})
            writer.write((duplicate.replace('"capability":', '"capability": "repo.merge", "capability":') + "\n").encode())
            await writer.drain()
            assert (await read(reader))["error"]["code"] == -32602
            adapter.available = False
            assert (await call("mesh_attest", INPUT))["error"]["data"]["reason"] == "signer_unhealthy"
        status = (await call("status"))["result"]["mesh_authority"]
        assert (status["receiving"], status["signing"]) == ("ready", "unhealthy")
        slash = (await call("slash_run", {"text": "/mesh status", "session_id": session_id}))["result"]
        assert "receiving=ready signing=unhealthy" in slash["text"]
        commands = (await call("slash_list", {"session_id": session_id}))["result"]["commands"]
        assert "mesh" in {command["name"] for command in commands}
        policy = sign("policy", trust.successor(), trust.operator)
        assert (await call("mesh_activate_policy", {"policy": policy, "expected_state_revision": 1}))["error"]["data"]["reason"] == "state_revision_conflict"
        updated = (await call("mesh_activate_policy", {"policy": policy, "expected_state_revision": status["state_revision"]}))["result"]
        assert updated["policy_revision"] == 2
        receipt = (await call("mesh_recover", {"recovery": recovery_bundle(trust), "expected_state_revision": updated["state_revision"]}))["result"]
        assert receipt["effect"]["kind"] == "recovery"
        restored = (await call("mesh_inspect"))["result"]
        assert (restored["receiving"], restored["signing"]) == ("policy_required", "policy_required")
    finally:
        await close_serve(server, writer)


def test_cli_autonomy_artifact_activates_through_negotiated_serve(tmp_path, monkeypatch, capsys):
    source = make_trust(tmp_path / "source", epoch=28)
    receiver = make_trust(tmp_path / "receiver", epoch=28)
    receiver.recovery = source.recovery
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(source, key, kind="secure_enclave")
    assert bootstrap_v2(receiver, key, kind="secure_enclave") == descriptor
    before = source.policy.prepare_policy_activation()
    assert receiver.policy.prepare_policy_activation() == before
    cert_ids = [install_certificate(home, key, descriptor) for home in (source, receiver)]
    monkeypatch.setenv("ZETA_HOME", str(source.home))
    monkeypatch.setattr(mesh_cli, "AutonomySource", lambda policy: AutonomySource(
        policy, clock=source.clock, adapter_factory=lambda: MemoryRootAdapter(key)))
    command = ["mesh", "autonomy", "activate", "--expected-state-revision"]
    assert main([*command, str(before.expected_state_revision)]) == 2
    refusal = capsys.readouterr()
    assert refusal.out == ""
    assert refusal.err == (
        "zeta mesh: autonomy_source_unavailable: $ZETA_HOME/mesh/autonomy.toml "
        "must be a single-link, owner-only regular file (mode 0600)\n"
    )
    local_file = write_source(source.home)
    assert main([*command, str(before.expected_state_revision)]) == 2
    assert capsys.readouterr().err == "zeta mesh: state_revision_conflict\n"
    assert main([*command, str(source.policy.inspect().state_revision)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"policy", "projection"}
    assert set(result["policy"]) == {"tbs", "root_proof"}
    assert wire.decode(wire.canonical(result["policy"])) == result["policy"]
    assert result["projection"]["policy_revision"] == 2

    monkeypatch.setenv("ZETA_HOME", str(receiver.home))

    async def exchange():
        server = ZetaServer(home=receiver.home, cwd=receiver.home, socket_path=short_socket_path(tmp_path),
                            provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"))
        writer = None
        try:
            await server.start()
            reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(server.socket_path)), hang_guard(10))

            async def call(method, params=None):
                return (await request(reader, writer, method, method, params or {}))[-1]["result"]

            hello = await call("hello", {"protocol_version": "1.1", "features": [FEATURE]})
            assert FEATURE in hello["capabilities"]["features"]
            current = await call("mesh_inspect")
            assert current["policy_revision"] == 1
            applied = await call("mesh_activate_policy", {"policy": result["policy"],
                                                          "expected_state_revision": current["state_revision"]})
            assert applied["policy_revision"] == 2
            local_file.unlink()
            assert (await call("mesh_inspect"))["policy_revision"] == 2
            assert (await call("status"))["mesh_authority"]["policy_revision"] == 2
        finally:
            await close_serve(server, writer)

    asyncio.run(exchange())
    assert receiver.policy.prepare_policy_activation() == source.policy.prepare_policy_activation()
    assert source.policy.inspect().policy_revision == 2
    for home, cert_id in zip((source, receiver), cert_ids, strict=True):
        envelope = home.envelope("work.request", b"work", one_shot=False,
                                 certificate_id=cert_id, policy_revision=2)
        admission = home.policy.admit(envelope, b"work", TARGET, AdmissionFacts())
        assert (admission.result, admission.reason, admission.policy_revision) == (
            "tap_required", "policy_requires_tap", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("epoch", [20, 21, 22])
async def test_mesh_wire_is_opt_in_and_epoch_gated(tmp_path, epoch):
    make_trust(tmp_path, epoch=epoch)
    commands_dir = tmp_path / "commands"
    commands_dir.mkdir()
    (commands_dir / "mesh.md").write_text("A colliding custom prompt must not run.", encoding="utf-8")
    skill_dir = tmp_path / "skills" / "mesh"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: mesh\ndescription: colliding skill\n---\n\nSkill body.\n", encoding="utf-8")
    server = ZetaServer(home=tmp_path, cwd=tmp_path, socket_path=short_socket_path(tmp_path),
                        provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"))
    writer = None
    try:
        await server.start()
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(server.socket_path)), hang_guard(10))
        hello = (await request(reader, writer, 1, "hello", {"protocol_version": "1.1", "features": [FEATURE] if epoch < 22 else []}))[-1]
        assert FEATURE not in hello["result"]["capabilities"]["features"]
        created = (await request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]["result"]
        session = {"session_id": created["session"]["session_id"]}
        for include_unavailable in (False, True):
            listed = (await request(reader, writer, "list", "slash_list", session | {
                "include_unavailable": include_unavailable,
            }))[-1]
            assert "result" in listed
            assert "mesh" not in json.dumps(listed)
        rejected = (await request(reader, writer, "slash", "slash_run", session | {"text": "/mesh status"}))[-1]
        assert rejected["result"] == {"kind": "unknown", "name": "mesh"}
        assert "mesh_authority" not in (await request(reader, writer, 2, "status"))[-1]["result"]
        assert "error" in (await request(reader, writer, 3, "mesh_inspect"))[-1]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cli_tui_and_child_status_render_public_projection(tmp_path, monkeypatch, capsys):
    from zeta.cli.main import main

    trust = make_trust(tmp_path)
    trust.bootstrap()
    trust.install()
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    # test-contract: seam bind the CLI to the fixture clock without using a live home.
    monkeypatch.setattr("zeta.authority.policy.AuthorityPolicy._now", lambda _: trust.clock.now)
    assert main(["mesh", "inspect"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["receiving"] == "ready"
    assert cli["signing"] == "not_applicable"

    loop = AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty())
    output = StringIO()
    signer = AuthoritySigner(trust.policy, loop.store.session_id)
    app = TUIApp(loop, provider="codex", model="offline", zeta_home=tmp_path, authority_signer=signer,
                 console=Console(file=output, force_terminal=False))
    async with owned_app(app):
        app._handle_slash_output(await app._slash_commands.dispatch_async(app, "/mesh status"))
        assert "mesh: receiving=ready signing=not_configured" in output.getvalue()
        # test-contract: seam select a child for the production slash and console renderer.
        monkeypatch.setattr(app, "_viewed_session_path", lambda: tmp_path / "sessions" / "child")
        app._handle_slash_output(await app._slash_commands.dispatch_async(app, "/status text"))
        assert "mesh: receiving=ready signing=not_applicable" in output.getvalue()
        assert "parent mesh: signing=not_configured" in output.getvalue()


@pytest.mark.asyncio
async def test_mismatch_event_and_tui_render_only_aggregate(tmp_path, monkeypatch):
    from datetime import timedelta

    from tests.support.server_client import event
    from tests.test_authority_session import (
        SimulatedCrash,
        bootstrap_signed,
        mesh_admit,
        session_path,
    )
    from zeta.authority import AuthorityPolicy, store

    trust = make_trust(tmp_path, epoch=29)
    bootstrap_signed(trust)
    server = ZetaServer(home=tmp_path, cwd=tmp_path, socket_path=short_socket_path(tmp_path))
    trust.policy = AuthorityPolicy(tmp_path, clock=trust.clock, sessions=server.manager)
    server.authority_signer = AuthoritySigner(trust.policy, "front-door")
    writer = None
    try:
        await server.start()
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(server.socket_path)), hang_guard(10))
        await request(reader, writer, 1, "hello", {"protocol_version": "1.1", "features": [FEATURE]})
        commit = store.Transaction.commit

        def before_accept(transaction, state, now):
            if any(row["capability"] == "session.create" and row["state"] == "accepted" for row in state["replay"]):
                raise SimulatedCrash
            return commit(transaction, state, now)

        with monkeypatch.context() as fault:
            fault.setattr(store.Transaction, "commit", before_accept)
            with pytest.raises(SimulatedCrash):
                await asyncio.to_thread(mesh_admit, trust)
        artifact = session_path(trust, "new-session-operation.json")
        damaged = artifact.read_bytes().replace(b'test-model', b'mesh-private-canary')
        artifact.write_bytes(damaged)
        trust.clock.now += timedelta(minutes=10)
        await asyncio.to_thread(trust.policy.inspect)
        notice = await asyncio.wait_for(event(reader, "mesh_authority_effect_mismatch"), hang_guard(10))
        aggregate = notice["data"]
        assert set(aggregate) == {"count", "digest"}
        assert aggregate["count"] == 1 and len(aggregate["digest"]) == 64
        inspect = (await request(reader, writer, 2, "mesh_inspect"))[-1]["result"]
        assert inspect["receiving"] == "invalid" and inspect["effect_mismatch"] == aggregate
        assert "mesh-private-canary" not in json.dumps([notice, inspect])

        loop = AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty())
        output = StringIO()
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=tmp_path, authority_signer=server.authority_signer,
                     console=Console(file=output, force_terminal=False, width=200))
        async with owned_app(app):
            app._handle_slash_output(await app._slash_commands.dispatch_async(app, "/mesh status"))
            expected = f"mesh authority effect mismatch: count=1 digest={aggregate['digest']}"
            assert expected in output.getvalue()
            projection = await asyncio.to_thread(app.slash_status)
            card = "\n".join("".join(text for _, text in row) for row in status_card_lines(projection))
            assert expected in card
            assert "mesh-private-canary" not in output.getvalue() + card
    finally:
        await close_serve(server, writer)
