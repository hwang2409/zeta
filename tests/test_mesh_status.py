from __future__ import annotations

import os
from datetime import timedelta

import pytest

from tests.support.owned import hang_guard
from tests.test_authority_policy import NOW, key_id, make_trust, sign
from zeta.authority import AuthorityRefusal
from zeta.authority import wire as w
from zeta.mesh_status import schema, store
from zeta.mesh_status.producer import MeshStatus
from zeta.mesh_status.receiver import (
    MeshStatusReceiver,
    authenticated_ingress,
    message_id,
    subscribe,
)
from zeta.storage_format import StorageFormatError, advance, verify

PROJECT = "p_" + "a" * 32
SENDER = f"sender/{PROJECT}/status"
DECLARED = {"lanes": [], "blockers": [], "recent_merges": []}
GRANT = {"capability": "status.publish", "projects": [PROJECT], "machines": ["receiver"], "conditions": []}


def facts():
    return {"session_id": "a" * 32, "project_id": PROJECT, "relay_address": SENDER, "observed": {
        "runtime": {"state": "idle", "resident": True, "launcher": "serve", "health": "unknown"},
        "budgets": {"tokens": None, "assignments": None, "in_flight": 0},
        "attention": {"action_required_total": 0, "info_total": 0, "items": [], "truncated": False},
        "children": {"running": 0, "blocked": 0, "failed": 0}, "last_result": None,
    }}


def sample():
    source = facts()
    digest = w.sha(b"fixture")
    return {"tbs": {"schema": "mesh_status.v1", "mesh_id": digest, "device_id": "receiver",
                    "orchestrator_id": "b" * 32, "revision": 1, "observed_at": w.ts(NOW),
                    "expires_at": w.ts(NOW + schema.LIFETIME), "project_id": PROJECT, "relay_address": SENDER,
                    "signer": {"key_id": digest, "certificate_id": digest}, "rotation": None,
                    "observed": source["observed"] | {"policy": {"id": "policy", "revision": 1,
                                                                "hash": digest, "source": "standing"}},
                    "declared": DECLARED}, "signature": "A" * 86}


class MemorySigner:
    def __init__(self, key):
        self.key = key
        self.key_id = key_id(key)

    def healthy(self):
        return True

    def sign(self, message):
        return self.key.sign(message)


@pytest.fixture
def pair(tmp_path):
    trust = make_trust(tmp_path / "test-home", epoch=26)
    trust.bootstrap(grants=[GRANT])
    cert = trust.certificate(kind="device", principal="device", authority_ceiling=["trusted_agent"],
                             capability_ceiling=["status.publish"], source_ceiling=["mesh_device"],
                             target_ceiling={"device_ids": ["receiver"], "project_ids": [PROJECT]})
    certificate = trust.install(cert)
    directory = trust.home / "test-session"
    directory.mkdir(mode=0o700)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        producer = MeshStatus(trust.home, 26, fd, device_id="receiver", certificate_id=certificate,
                              signer=MemorySigner(trust.subject), clock=trust.clock)
        receiver = MeshStatusReceiver(trust.home, 26, clock=trust.clock)
        yield trust, producer, receiver, directory
    finally:
        os.close(fd)


def deliver(receiver, signed, created=NOW):
    raw = w.canonical(signed)
    return receiver.import_relay(authenticated_ingress(SENDER, "a" * 32, message_id(raw), created), raw)


@pytest.mark.platform
def test_publish_retry_rotate_revoke_and_receiver_metadata(pair):
    trust, producer, receiver, directory = pair
    seen = []
    close = subscribe(trust.home, lambda event, body: seen.append((event, body)))
    try:
        first = producer.publish(DECLARED, 0, facts=facts())
        assert (directory / store.LOCAL).read_bytes() == w.canonical(first)
        assert producer.retry(facts=facts()) == first
        assert deliver(receiver, first) == "verified"
        assert deliver(receiver, first) == "duplicate"
        second = producer.rotate_controlled(1, facts=facts())
        assert deliver(receiver, second) == "verified"
        assert receiver.get_verified("receiver") == second["tbs"]
        durable = (trust.home / "mesh" / store.RECEIVERS).read_bytes()
        assert not {b"signature", b"observed", b"declared", b"public_text", b"subject_public_key"}.intersection(
            key.encode() for key in w.decode(durable)["heads"][0])
        with pytest.raises(AuthorityRefusal, match="invalidated_status"):
            deliver(receiver, first)
        policy = sign("policy", trust.successor(grants=[]), trust.operator)
        trust.policy.activate_policy(policy, trust.policy.inspect().state_revision)
        assert receiver.list_verified() == []
        assert receiver.list_verified() == []
        invalidations = [body for event, body in seen if event == "mesh_status_invalidated"]
        assert [b["reason"] for b in invalidations] == ["rotated", "authority_changed"]
        assert len([event for event, _ in seen if event == "mesh_status_verified"]) == 2
        with pytest.raises(AuthorityRefusal, match="policy_denied"):
            producer.refresh("heartbeat", facts=facts())
        with pytest.raises(AuthorityRefusal, match="policy_denied"):
            deliver(receiver, second)
    finally:
        close()


@pytest.mark.platform
def test_rebuild_accepts_fresh_high_revision_only_while_rebuilding(pair):
    trust, producer, receiver, _ = pair
    producer.publish(DECLARED, 0, facts=facts())
    old = producer.refresh("heartbeat", facts=facts())
    with pytest.raises(AuthorityRefusal, match="status_initial_revision"):
        deliver(receiver, old)
    receiver_file = trust.home / "mesh" / store.RECEIVERS
    receiver_file.unlink()
    assert receiver.list_verified() == []
    with pytest.raises(AuthorityRefusal, match="receiver_missing"):
        deliver(receiver, old)
    trust.clock.now += timedelta(seconds=1)
    assert receiver.rebuild("missing") == "rebuilding"
    with pytest.raises(AuthorityRefusal, match="historical_status"):
        deliver(receiver, old)
    new = producer.refresh("heartbeat", facts=facts())
    assert new["tbs"]["revision"] == 3
    assert deliver(receiver, new, trust.clock.now) == "verified"
    assert receiver.get_verified("receiver") == new["tbs"]
    assert w.decode(receiver_file.read_bytes())["state"] == "ready"


@pytest.mark.platform
def test_no_control_only_replaces_live_head_at_skew_boundary(pair):
    trust, producer, receiver, directory = pair
    first = producer.publish(DECLARED, 0, facts=facts())
    deliver(receiver, first)
    (directory / store.LOCAL).write_bytes(b"torn")
    with pytest.raises(AuthorityRefusal, match="local_state_corrupt"):
        producer.get_local()
    trust.clock.now += schema.LIFETIME + schema.SKEW - timedelta(microseconds=1)
    recovered = producer.recover_without_control("corrupt", facts=facts())
    with pytest.raises(AuthorityRefusal, match="recovery_waiting_for_expiry"):
        deliver(receiver, recovered, trust.clock.now)
    assert producer.retry(facts=facts()) == recovered
    with pytest.raises(AuthorityRefusal, match="recovery_pending"):
        producer.refresh("heartbeat", facts=facts())
    trust.clock.now += timedelta(microseconds=1)
    assert deliver(receiver, recovered, trust.clock.now) == "verified"
    assert deliver(receiver, recovered, trust.clock.now) == "duplicate"
    assert receiver.get_verified("receiver")["orchestrator_id"] != first["tbs"]["orchestrator_id"]
    trust.clock.now += schema.LIFETIME + schema.SKEW
    assert producer.retry(facts=facts()) is None
    replacement = producer.refresh("heartbeat", facts=facts())
    assert replacement["tbs"]["rotation"] == {"kind": "no_control"}
    assert replacement["tbs"]["revision"] == 1
    assert replacement["tbs"]["orchestrator_id"] != recovered["tbs"]["orchestrator_id"]
    with pytest.raises(AuthorityRefusal, match="outside_validity"):
        deliver(receiver, recovered, trust.clock.now)
    assert deliver(receiver, replacement, trust.clock.now) == "verified"


@pytest.mark.platform
def test_epoch_and_persistent_fence(tmp_path):
    home = tmp_path / "test-home"
    advance(home, expected_epoch=0, target_epoch=25)
    assert not (home / "mesh" / store.FENCE).exists()
    with pytest.raises(AuthorityRefusal, match="feature_disabled"):
        MeshStatusReceiver(home, 25).list_verified()
    advance(home, expected_epoch=25, target_epoch=26)
    fence = home / "mesh" / store.FENCE
    initial = fence.stat().st_ino
    assert MeshStatusReceiver(home, 26).list_verified() == []
    assert fence.stat().st_ino == initial
    with pytest.raises(StorageFormatError):
        verify(home, capability=25)
    fence.chmod(0o644)
    with pytest.raises(AuthorityRefusal, match="invalid_status_fence"):
        MeshStatusReceiver(home, 26).list_verified()
    assert fence.stat().st_ino == initial


@pytest.mark.parametrize(("field", "offset", "code"), [
    ("expires_at", timedelta(0), "invalid_status_interval"),
    ("expires_at", schema.LIFETIME + timedelta(microseconds=1), "status_lifetime"),
    ("observed_at", schema.SKEW + timedelta(microseconds=1), "status_from_future"),
])
def test_status_time_boundary(field, offset, code):
    payload = sample()["tbs"]
    bounds = (NOW - schema.LIFETIME, NOW + 2 * schema.LIFETIME)
    schema.validate_time(payload, NOW, bounds, bounds)
    payload[field] = w.ts(NOW + offset)
    with pytest.raises(AuthorityRefusal, match=code):
        schema.validate_time(payload, NOW, bounds, bounds)


def test_real_tui_render_labels_parent_and_invalidation():
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.tui.render import render_event

    tbs = sample()["tbs"]
    assert render_event(StreamEvent(StreamEventType.MESH_STATUS_CHANGED, data={
        "scope": "parent", "status": tbs, "delivery": "sent",
    })).plain == "parent mesh status: revision 1 · idle · sent"
    assert render_event(StreamEvent(StreamEventType.MESH_STATUS_INVALIDATED, data={
        "heads": [{"device_id": "receiver", "orchestrator_id": tbs["orchestrator_id"]}],
        "reason": "authority_changed", "authority_state_revision": 4,
    })).plain == "mesh status removed: 1 · authority_changed"


@pytest.mark.asyncio
@pytest.mark.platform
async def test_real_serve_socket_negotiates_status_and_removes_invalidated_view(pair, monkeypatch):
    import asyncio

    from tests.test_server import _connect, _event, _request, _socket_path, close_serve
    from zeta.server import ZetaServer

    trust, producer, receiver, _ = pair
    from functools import partial

    from zeta.server.handlers.resources import mesh_status as status_resource

    monkeypatch.setattr(status_resource, "MeshStatusReceiver", partial(MeshStatusReceiver, clock=trust.clock))
    server = ZetaServer(home=trust.home, socket_path=_socket_path(trust.home), provider="codex")
    reader, writer = await _connect(server)
    other_writer = None
    try:
        hello = (await _request(reader, writer, 1, "hello", {"protocol_version": "1.2",
                                                             "features": ["mesh_status_v1"]}))[-1]["result"]
        assert "mesh_status_verified_list" in hello["capabilities"]["requests"]
        assert "mesh_status_import" not in hello["capabilities"]["requests"]
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        local = (await _request(reader, writer, 3, "status", {}))[-1]["result"]["mesh_status"]
        assert local["scope"] == "local"
        assert local["state"] == "setup_required"
        other_reader, other_writer = await asyncio.wait_for(asyncio.open_unix_connection(str(server.socket_path)), hang_guard(10))
        await _request(other_reader, other_writer, 1, "hello", {"protocol_version": "1.2", "role": "observer",
                                                               "features": ["serve_observers"]})
        signed = await asyncio.to_thread(producer.publish, DECLARED, 0, facts=facts())
        assert await asyncio.to_thread(deliver, receiver, signed, trust.clock.now) == "verified"
        event = await _event(reader, "mesh_status_verified")
        assert event["data"] == signed["tbs"]
        assert (await _request(reader, writer, 4, "mesh_status_verified_list", {}))[-1]["result"] == {
            "statuses": [signed["tbs"]],
        }
        old_status_frames = await _request(other_reader, other_writer, 2, "status", {})
        assert "mesh_status" not in old_status_frames[-1]["result"]
        assert all(frame.get("params", {}).get("event") != "mesh_status_verified" for frame in old_status_frames)
        policy = sign("policy", trust.successor(grants=[], issued_at=w.ts(trust.clock.now)), trust.operator)
        await asyncio.to_thread(lambda: trust.policy.activate_policy(policy, trust.policy.inspect().state_revision))
        event = await _event(reader, "mesh_status_invalidated")
        assert event["data"]["reason"] == "authority_changed"
        assert (await _request(reader, writer, 5, "mesh_status_verified_get", {"device_id": "receiver"}))[-1]["result"] == {
            "status": None,
        }
    finally:
        if other_writer is not None:
            other_writer.close()
            await asyncio.wait_for(other_writer.wait_closed(), hang_guard(10))
        await close_serve(server, writer)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_loopback_relay_commits_before_ack_and_never_writes_inbox(tmp_path, monkeypatch):
    import asyncio

    from tests.test_project_inbox import _projects
    from tests.test_relay_bridge import _NOW, _enroll, _Harness
    from zeta.core.session import SessionManager
    from zeta.mesh_status import transport
    from zeta.project_registry import ProjectRegistry

    home = tmp_path / ".zeta"
    trust = await asyncio.to_thread(make_trust, home, epoch=26)
    _, registry, _, project = await asyncio.to_thread(_projects, tmp_path)
    # Release the registry's writer lease for offline, public-only setup.
    await asyncio.to_thread(registry._storage_lease.close)
    grant = {**GRANT, "projects": [project.project_id]}
    await asyncio.to_thread(trust.bootstrap, grants=[grant])
    certificate = await asyncio.to_thread(trust.install, trust.certificate(
        kind="device", principal="device", authority_ceiling=["trusted_agent"],
        capability_ceiling=["status.publish"], source_ceiling=["mesh_device"],
        target_ceiling={"device_ids": ["receiver"], "project_ids": [project.project_id]},
    ))
    registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", project_id=project.project_id)
    h = _Harness(home, registry, project.project_id)
    h.wire.time = int((NOW - _NOW).total_seconds())
    await h.bridge.aclose()
    h.bridge = h.make_bridge(home, session=opened.metadata.session_id)
    receiver = MeshStatusReceiver(home, 26, clock=trust.clock)
    monkeypatch.setattr(transport, "MeshStatusReceiver", lambda *_: receiver)
    try:
        await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, (h.address,))
        await _enroll(h, home)
        await asyncio.wait_for(h.join(), hang_guard(10))
        producer = MeshStatus(home, 26, opened.store.directory_fd, device_id="receiver", certificate_id=certificate,
                              signer=MemorySigner(trust.subject), clock=trust.clock)
        observed = facts() | {"project_id": project.project_id, "relay_address": h.address,
                              "session_id": opened.metadata.session_id}
        signed = await asyncio.to_thread(producer.publish, DECLARED, 0, facts=observed)
        watched = []

        async def check_commit(request):
            durable = await asyncio.to_thread((home / "mesh" / store.RECEIVERS).read_bytes)
            watched.append(w.decode(durable)["heads"][0]["digest"])
            return await h.wire.fake.handle(request)

        h.wire.faults["ack"].append(check_commit)
        await h.bridge.send_mesh_status(h.address, signed)
        assert await h.wire.next("ack") == {"cursor": 1}
        assert watched == [w.sha(w.canonical(signed))]
        assert await asyncio.to_thread(receiver.list_verified) == [signed["tbs"]]
        assert await h.records() == []
    finally:
        await h.bridge.aclose()
        await asyncio.to_thread(opened.store.close)
        await asyncio.to_thread(manager._storage_lease.close)
        await asyncio.to_thread(registry._storage_lease.close)


@pytest.mark.platform
def test_revocation_in_another_process_removes_only_the_local_projection(pair):
    import subprocess
    import sys

    trust, producer, receiver, _ = pair
    signed = producer.publish(DECLARED, 0, facts=facts())
    assert deliver(receiver, signed) == "verified"
    seen = []
    unsubscribe = subscribe(trust.home, lambda event, data: seen.append((event, data)))
    try:
        code = '''
import sys
from pathlib import Path
from zeta.authority import AuthorityPolicy, wire
home, now = sys.argv[1:]
authority = AuthorityPolicy(Path(home), clock=lambda: wire.timestamp(now))
authority.activate_policy(sys.stdin.buffer.read(), authority.inspect().state_revision)
'''
        policy = sign("policy", trust.successor(grants=[]), trust.operator)
        subprocess.run([sys.executable, "-c", code, str(trust.home), w.ts(NOW)], input=w.canonical(policy),
                       timeout=hang_guard(10), check=True)
        assert receiver.get_verified("receiver") is None
        assert receiver.list_verified() == []
        assert seen == [("mesh_status_invalidated", {
            "heads": [{"device_id": "receiver", "orchestrator_id": signed["tbs"]["orchestrator_id"]}],
            "reason": "authority_changed", "authority_state_revision": 3,
        })]
    finally:
        unsubscribe()
