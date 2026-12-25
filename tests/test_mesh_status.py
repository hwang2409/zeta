from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Event, current_thread

import pytest

from tests.support.owned import await_or_fail, hang_guard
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
OTHER_PROJECT = "p_" + "b" * 32
SENDER = f"sender/{PROJECT}/status"
DECLARED = {"lanes": [], "blockers": [], "recent_merges": []}
GRANT = {"capability": "status.publish", "projects": [PROJECT], "machines": ["receiver"], "conditions": []}


def facts():
    return {"session_id": "a" * 32, "project_id": PROJECT, "relay_address": SENDER, "wake_facts": {
        "tap_operation_ids": [], "tap_expiries": [], "terminal": None, "retry_pending": False, "recovery_pending": False,
        "budget": {"used": None, "limit": None, "exhausted": False, "metric": None, "scope": None}, "blockers": [],
    }, "observed": {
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
                    "declared": DECLARED, "wake_facts": source["wake_facts"]}, "signature": "A" * 86}


class MemorySigner:
    def __init__(self, key):
        self.key = key
        self.key_id = key_id(key)

    def healthy(self):
        return True

    def sign(self, message):
        return self.key.sign(message)


def status_certificate(trust, **updates):
    fields = {"kind": "device", "principal": "device", "authority_ceiling": ["trusted_agent"],
              "capability_ceiling": ["status.publish"], "source_ceiling": ["mesh_device"],
              "target_ceiling": {"device_ids": ["receiver"], "project_ids": [PROJECT]}}
    return trust.certificate(**(fields | updates))


@pytest.fixture(autouse=True)
def observation_clock(monkeypatch):
    from zeta.mesh_status import bootstrap

    class Clock:
        @staticmethod
        def now(_timezone):
            return NOW

    monkeypatch.setattr(bootstrap, "datetime", Clock)


@pytest.fixture
def pair(tmp_path, monkeypatch):
    from zeta.mesh_status import receiver as receiver_module

    trust = make_trust(tmp_path / "test-home", epoch=29)

    class ReceiverClock:
        @staticmethod
        def now(_timezone):
            return trust.clock()

    # test-contract: seam keep every MeshStatusReceiver in this test home on the fixture clock.
    monkeypatch.setattr(receiver_module, "datetime", ReceiverClock)
    trust.bootstrap(grants=[GRANT])
    certificate = trust.install(status_certificate(trust))
    directory = trust.home / "test-session"
    directory.mkdir(mode=0o700)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        producer = MeshStatus(trust.home, 29, fd, device_id="receiver", certificate_id=certificate,
                              signer=MemorySigner(trust.subject), clock=trust.clock)
        receiver = MeshStatusReceiver(trust.home, 29, clock=trust.clock)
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
@pytest.mark.parametrize(("policy_updates", "certificate_updates", "code"), [
    pytest.param({"grants": [], "defaults": dict.fromkeys(w.DEFAULTS, False) | {"new_sessions": True,
                                                                             "cross_project_requests": True}},
                 {}, "policy_denied", id="defaults-are-not-a-standing-grant"),
    pytest.param({"grants": [GRANT | {"capability": "peer.request"}]}, {}, "policy_denied", id="grant-capability"),
    pytest.param({"grants": [GRANT | {"machines": ["other"]}]}, {}, "policy_denied", id="grant-device"),
    pytest.param({"grants": [GRANT | {"projects": [OTHER_PROJECT]}]}, {}, "policy_denied", id="grant-project"),
    pytest.param({"grants": [GRANT], "require_tap": [{"capabilities": ["status.publish"], "projects": [PROJECT],
                                                   "machines": ["receiver"], "conditions": []}]},
                 {}, "policy_requires_tap", id="tap-overrides-grant"),
    pytest.param({}, {"kind": "trusted_agent", "principal": "trusted_agent", "source_ceiling": ["mesh_agent"]},
                 "certificate_ceiling", id="non-device-certificate"),
    pytest.param({}, {"capability_ceiling": ["peer.request"]}, "certificate_ceiling", id="certificate-capability"),
    pytest.param({}, {"target_ceiling": {"device_ids": ["other"], "project_ids": [PROJECT]}},
                 "certificate_ceiling", id="certificate-device"),
    pytest.param({}, {"target_ceiling": {"device_ids": ["receiver"], "project_ids": [OTHER_PROJECT]}},
                 "certificate_ceiling", id="certificate-project"),
])
def test_status_requires_standing_grant_and_device_certificate(pair, policy_updates, certificate_updates, code):
    trust, producer, receiver, directory = pair
    baseline = producer.publish(DECLARED, 0, facts=facts())
    tbs = baseline["tbs"]
    if policy_updates:
        policy = trust.successor(**policy_updates)
        trust.policy.activate_policy(sign("policy", policy, trust.operator), trust.policy.inspect().state_revision)
        tbs["observed"]["policy"].update(revision=policy["revision"], hash=w.object_digest("policy", policy))
    if certificate_updates:
        certificate = trust.install(status_certificate(trust, **certificate_updates))
        tbs["signer"]["certificate_id"] = certificate
        producer = MeshStatus(trust.home, 29, producer.directory_fd, device_id="receiver", certificate_id=certificate,
                              signer=MemorySigner(trust.subject), clock=trust.clock)
    local_file = directory / store.LOCAL
    receiver_file = trust.home / "mesh" / store.RECEIVERS
    before = local_file.read_bytes(), receiver_file.read_bytes()
    with pytest.raises(AuthorityRefusal, match=rf"^{code}$"):
        producer.publish(DECLARED, 1, facts=facts())
    with pytest.raises(AuthorityRefusal, match=rf"^{code}$"):
        deliver(receiver, sign("status", tbs, trust.subject))
    assert (local_file.read_bytes(), receiver_file.read_bytes()) == before
    assert receiver.list_verified() == []


@pytest.mark.platform
def test_same_revision_conflict_cannot_restore_current_wake(pair):
    trust, producer, receiver, _ = pair
    source = facts()
    source["wake_facts"]["terminal"] = {"state": "failed", "result_id": "failed-work",
                                        "request_source": None, "notify_on_complete": False}
    signed = producer.publish(DECLARED, 0, facts=source)
    assert deliver(receiver, signed) == "verified"
    trust.clock.now += timedelta(seconds=1)
    body = w.decode(signed)["tbs"]
    body["observed"]["runtime"]["state"] = "failed"
    assert deliver(receiver, sign("status", body, trust.subject), trust.clock.now) == "verification_conflict"
    [descriptor] = receiver.metadata()["identities"]
    unit = receiver.verified_unit({k: v for k, v in descriptor.items() if k != "identity_revision"},
                                  descriptor["identity_revision"])
    assert unit["head"] is None
    assert unit["shell"]["presentation_state"] == "security_invalidated"
    assert [episode["reason"] for episode in unit["current_episodes"]] == ["security_event"]
    fresh = producer.refresh("heartbeat", facts=source)
    with pytest.raises(AuthorityRefusal, match="^invalidated_status$"):
        deliver(receiver, fresh, trust.clock.now)


@pytest.mark.platform
def test_receiver_capacity_retains_shells_after_expiry(pair):
    trust, producer, receiver, _ = pair
    receiver_file = trust.home / "mesh" / store.RECEIVERS
    assert w.decode(receiver_file.read_bytes())["heads"] == []
    first = producer.publish(DECLARED, 0, facts=facts())
    assert deliver(receiver, first) == "verified"

    trust.clock.now += timedelta(seconds=1)

    def rotate(previous, number):
        tbs = previous["tbs"]
        return sign("status", tbs | {
            "orchestrator_id": f"{number:032x}", "observed_at": w.ts(trust.clock.now),
            "expires_at": w.ts(trust.clock.now + schema.LIFETIME),
            "rotation": {"kind": "controlled", "retires_orchestrator_id": tbs["orchestrator_id"],
                         "retired_revision": tbs["revision"], "retired_digest": w.sha(w.canonical(previous))},
        }, trust.subject)

    # Controlled rotations fill the cap with one live head and 255 tombstones.
    latest = first
    for number in range(1, 256):
        latest = rotate(latest, number)
        assert deliver(receiver, latest, trust.clock.now) == "verified"
    full = receiver_file.read_bytes()
    assert len(w.decode(full)["heads"]) == 256
    overflow = rotate(latest, 256)
    with pytest.raises(AuthorityRefusal, match="^receiver_identity_capacity$"):
        deliver(receiver, overflow, trust.clock.now)
    assert receiver_file.read_bytes() == full
    assert receiver.get_verified("receiver") == latest["tbs"]

    trust.clock.now = NOW + schema.LIFETIME + schema.SKEW
    assert receiver.get_verified("receiver") == latest["tbs"]
    state = w.decode(receiver_file.read_bytes())
    assert len(state["heads"]) == 255
    assert len(state["shells"]) == 256
    with pytest.raises(AuthorityRefusal, match="^receiver_identity_capacity$"):
        deliver(receiver, overflow, NOW + timedelta(seconds=1))



@pytest.mark.platform
@pytest.mark.parametrize("unsafe", ["mode", "symlink", "hardlink", "directory"])
def test_receiver_fails_closed_on_unsafe_file(pair, unsafe):
    trust, producer, receiver, _ = pair
    signed = producer.publish(DECLARED, 0, facts=facts())
    close = subscribe(trust.home, lambda *_: None)
    try:
        assert deliver(receiver, signed) == "verified"
        receiver_file = trust.home / "mesh" / store.RECEIVERS
        preserved = receiver_file.read_bytes()
        original = receiver_file.with_suffix(".original")
        if unsafe == "mode":
            receiver_file.chmod(0o644)
            original = receiver_file
        elif unsafe == "hardlink":
            original.hardlink_to(receiver_file)
        else:
            receiver_file.rename(original)
            if unsafe == "symlink":
                receiver_file.symlink_to(original)
            else:
                receiver_file.mkdir(mode=0o700)
        before = receiver_file.lstat()
        with pytest.raises(AuthorityRefusal, match="^receiver_corrupt$"):
            deliver(receiver, signed)
        assert receiver.list_verified() == []
        after = receiver_file.lstat()
        assert (after.st_mode, after.st_ino, after.st_nlink) == (before.st_mode, before.st_ino, before.st_nlink)
        assert original.read_bytes() == preserved
    finally:
        close()


@pytest.mark.platform
def test_exact_duplicate_reprojects_after_crash_without_new_verification(pair):
    trust, producer, _, _ = pair
    signed = producer.publish(DECLARED, 0, facts=facts())
    code = """
import os
import sys
from pathlib import Path
from zeta.authority import wire
from zeta.mesh_status.receiver import MeshStatusReceiver, authenticated_ingress, message_id, subscribe

home, stamp, sender = sys.argv[1:]
home, now = Path(home), wire.timestamp(stamp)
raw = sys.stdin.buffer.read()

def crash(event, body):
    if event == "mesh_status_verified":
        os._exit(42)  # Durable replay state exists, but import never returns to its caller.

subscribe(home, crash)
MeshStatusReceiver(home, 29, clock=lambda: now).import_relay(
    authenticated_ingress(sender, "a" * 32, message_id(raw), now), raw)
"""
    crashed = subprocess.run([sys.executable, "-c", code, str(trust.home), w.ts(NOW), SENDER],
                             input=w.canonical(signed), timeout=hang_guard(), check=False)
    assert crashed.returncode == 42
    receiver_file = trust.home / "mesh" / store.RECEIVERS
    before = receiver_file.stat().st_ino, receiver_file.read_bytes()
    restarted = MeshStatusReceiver(trust.home, 29, clock=trust.clock)
    assert restarted.list_verified() == []
    seen = []
    close = subscribe(trust.home, lambda event, body: seen.append(event))
    try:
        assert deliver(restarted, signed) == "duplicate"
        assert restarted.get_verified("receiver") == signed["tbs"]
        assert (receiver_file.stat().st_ino, receiver_file.read_bytes()) == before
        assert seen == []
    finally:
        close()


@pytest.mark.platform
def test_import_serializes_with_authority_write(pair, monkeypatch):
    trust, producer, _, _ = pair
    signed = producer.publish(DECLARED, 0, facts=facts())
    policy = sign("policy", trust.successor(grants=[]), trust.operator)
    revision = trust.policy.inspect().state_revision
    fence = (trust.home / "mesh" / store.FENCE).stat()
    importing, resume_import, writer_contended = Event(), Event(), Event()
    real_flock = fcntl.flock

    def import_clock():
        importing.set()
        assert resume_import.wait(hang_guard()), "import was not released"
        return NOW

    def observe_writer_flock(fd, operation):
        info = os.fstat(fd)
        same_fence = (info.st_dev, info.st_ino) == (fence.st_dev, fence.st_ino)
        if current_thread().name.startswith("status-writer") and same_fence:
            # Observe real contention, then let the production call block normally.
            with pytest.raises(BlockingIOError):
                real_flock(fd, operation | fcntl.LOCK_NB)
            writer_contended.set()
        return real_flock(fd, operation)

    receiver = MeshStatusReceiver(trust.home, 29, clock=import_clock)
    seen = []
    close = subscribe(trust.home, lambda event, body: seen.append((event, body)))
    monkeypatch.setattr(fcntl, "flock", observe_writer_flock)
    try:
        with (ThreadPoolExecutor(max_workers=1) as reader,
              ThreadPoolExecutor(max_workers=1, thread_name_prefix="status-writer") as writer):
            imported = reader.submit(deliver, receiver, signed)
            try:
                assert importing.wait(hang_guard()), "import did not reach the fenced clock"
                written = writer.submit(trust.policy.activate_policy, policy, revision)
                assert writer_contended.wait(hang_guard()), "authority write did not contend on the status fence"
            finally:
                resume_import.set()
            assert imported.result(timeout=hang_guard()) == "verified"
            assert written.result(timeout=hang_guard()).state_revision == revision + 1
        assert receiver.list_verified() == []
        assert seen[0][0] == "mesh_status_verified"
        assert seen[0][1]["orchestrator_id"] == signed["tbs"]["orchestrator_id"]
        assert seen[1:] == [("mesh_status_invalidated", {
            "heads": [{"device_id": "receiver", "orchestrator_id": signed["tbs"]["orchestrator_id"]}],
            "reason": "authority_changed", "authority_state_revision": revision + 1,
        })]
        with pytest.raises(AuthorityRefusal, match="^policy_denied$"):
            deliver(receiver, signed)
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
    advance(home, expected_epoch=0, target_epoch=27)
    assert not (home / "mesh" / store.FENCE).exists()
    with pytest.raises(AuthorityRefusal, match="feature_disabled"):
        MeshStatusReceiver(home, 27).list_verified()
    advance(home, expected_epoch=27, target_epoch=29)
    fence = home / "mesh" / store.FENCE
    initial = fence.stat().st_ino
    assert MeshStatusReceiver(home, 29).list_verified() == []
    assert fence.stat().st_ino == initial
    with pytest.raises(StorageFormatError):
        verify(home, capability=27)
    fence.chmod(0o644)
    with pytest.raises(AuthorityRefusal, match="invalid_status_fence"):
        MeshStatusReceiver(home, 29).list_verified()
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
    })).plain == "mesh status: 1 · security invalidated"


@pytest.mark.asyncio
@pytest.mark.platform
async def test_real_serve_socket_negotiates_status_and_removes_invalidated_view(pair):
    import asyncio

    from tests.test_server import _connect, _event, _request, _socket_path, close_serve
    from zeta.server import ZetaServer

    trust, producer, receiver, _ = pair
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
        source = facts()
        source["wake_facts"]["budget"] = {
            "used": 12, "limit": 12, "exhausted": True, "metric": "tokens", "scope": "lifetime",
        }
        signed = await asyncio.to_thread(producer.publish, DECLARED, 0, facts=source)
        assert await asyncio.to_thread(deliver, receiver, signed, trust.clock.now) == "verified"
        event = await _event(reader, "mesh_status_verified")
        from zeta.protocol.types import StreamEvent, StreamEventType
        from zeta.tui.render import render_event

        row = render_event(StreamEvent(StreamEventType.MESH_STATUS_VERIFIED, data=event["data"]))
        assert row.plain == "mesh status: receiver · active · revision 1 · budget exhausted"
        assert "observed" not in event["data"] and "declared" not in event["data"]
        metadata = (await _request(reader, writer, 4, "mesh_status_verified_list", {}))[-1]["result"]
        [descriptor] = metadata["identities"]
        expected = descriptor.pop("identity_revision")
        params = {"identity": descriptor, "expected_identity_revision": expected}
        current = (await _request(reader, writer, 14, "mesh_status_verified_get", params))[-1]["result"]
        assert [row["reason"] for row in current["current_episodes"]] == ["budget_exhausted"]
        assert current["shell"]["presentation_state"] == "active"
        old_status_frames = await _request(other_reader, other_writer, 2, "status", {})
        assert "mesh_status" not in old_status_frames[-1]["result"]
        assert all(frame.get("params", {}).get("event") != "mesh_status_verified" for frame in old_status_frames)
        owner = server.controllers.attached().runtime.loop.mesh_status_owner
        assert owner is not None
        # test-contract: seam exercise the session StatusOwner reconcile before the policy commit.
        await await_or_fail(owner._reconcile(), what="status owner reconcile")
        policy = sign("policy", trust.successor(grants=[], issued_at=w.ts(trust.clock.now)), trust.operator)
        await asyncio.to_thread(lambda: trust.policy.activate_policy(policy, trust.policy.inspect().state_revision))
        event = await _event(reader, "mesh_status_invalidated")
        assert event["data"]["reason"] == "authority_changed"
        stale = (await _request(reader, writer, 5, "mesh_status_verified_get", params))[-1]["error"]["data"]
        assert stale["code"] == "stale_identity_revision"
        params["expected_identity_revision"] = stale["current_identity_revision"]
        invalidated = (await _request(reader, writer, 6, "mesh_status_verified_get", params))[-1]["result"]
        assert invalidated["head"] is None
        assert invalidated["shell"]["presentation_state"] == "security_invalidated"
        assert [row["reason"] for row in invalidated["current_episodes"]] == ["security_event"]
        day = w.ts(trust.clock.now)[:10]
        history = (await _request(reader, writer, 7, "mesh_status_history_list", {"since_day": day}))[-1]["result"]
        assert [row["utc_day"] for row in history["days"]] == [day]
        body = (await _request(reader, writer, 8, "mesh_status_history_day_get", {"utc_day": day}))[-1]["result"]
        [entry] = body["identities"]
        assert {(cell["reason"], cell["source_outcome"]) for cell in entry["cells"]} == {
            ("budget_exhausted", "episode_opened"), ("budget_exhausted", "episode_closed"),
            ("security_event", "security_invalidated"),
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
    trust = await asyncio.to_thread(make_trust, home, epoch=29)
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
    receiver = MeshStatusReceiver(home, 29, clock=trust.clock)
    monkeypatch.setattr(transport, "MeshStatusReceiver", lambda *_: receiver)
    try:
        await asyncio.to_thread(manager.set_relay_assignment_senders, opened.metadata, (h.address,))
        await _enroll(h, home)
        await asyncio.wait_for(h.join(), hang_guard(10))
        producer = MeshStatus(home, 29, opened.store.directory_fd, device_id="receiver", certificate_id=certificate,
                              signer=MemorySigner(trust.subject), clock=trust.clock)
        observed = facts() | {"project_id": project.project_id, "relay_address": h.address,
                              "session_id": opened.metadata.session_id}
        signed = await asyncio.to_thread(producer.publish, DECLARED, 0, facts=observed)
        watched = []

        async def check_commit(request):
            durable = await asyncio.to_thread((home / "mesh" / store.RECEIVERS).read_bytes)
            watched.append(w.decode(durable)["heads"][0]["digest"])
            return await h.wire.fake.handle(request)

        legacy = w.decode(signed)
        del legacy["tbs"]["wake_facts"]
        raw = w.canonical(legacy)
        initial = (home / "mesh" / store.RECEIVERS).read_bytes()

        async def check_reject(request):
            assert (home / "mesh" / store.RECEIVERS).read_bytes() == initial
            return await h.wire.fake.handle(request)

        h.wire.faults["ack"].append(check_reject)
        await h.bridge._client.send(h.bridge._join, message_id(raw), h.address, "info", transport.TITLE, raw.decode())
        assert await h.wire.next("ack") == {"cursor": 1}
        original_write = store.write

        def unavailable(dfd, name, row, limit):
            if name == store.RECEIVERS:
                raise OSError("simulated receiver write failure")
            original_write(dfd, name, row, limit)

        monkeypatch.setattr(store, "write", unavailable)
        await h.bridge.send_mesh_status(h.address, signed)
        retry = await h.clock.pending(1)
        assert h.wire.calls["ack"] == 1
        assert (home / "mesh" / store.RECEIVERS).read_bytes() == initial
        monkeypatch.setattr(store, "write", original_write)
        h.wire.faults["ack"].append(check_commit)
        retry.set()
        assert await h.wire.next("ack") == {"cursor": 2}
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


@pytest.mark.parametrize("patch", [
    {"tap_operation_ids": ["b", "a"]},
    {"tap_operation_ids": ["a", "a"]},
    {"tap_operation_ids": [str(i).zfill(2) for i in range(33)]},
    {"retry_pending": True},
    {"budget": {"used": None, "limit": 1, "exhausted": False}},
    {"budget": {"used": True, "limit": 1, "exhausted": True}},
    {"budget": {"used": 1, "limit": 1, "exhausted": False}},
    {"terminal": {"result_id": "id", "state": "completed", "request_source": "invented", "notify_on_complete": False}},
    {"unknown": False},
])
def test_wake_facts_rejects_incoherent_or_open_values(patch):
    wrapper = sample()
    wrapper["tbs"]["wake_facts"].update(patch)
    with pytest.raises(AuthorityRefusal, match="^invalid_schema$"):
        schema.decode(w.canonical(wrapper))


@pytest.mark.platform
def test_wake_occurrence_commit_and_verified_continuity(pair):
    trust, producer, receiver, directory = pair
    first_facts = facts()
    first_facts["wake_facts"]["terminal"] = {
        "result_id": "finished-1", "state": "failed", "request_source": "imessage", "notify_on_complete": True,
    }
    declarations = DECLARED | {"blockers": [{"id": "operator", "class": "operator_decision",
                                            "public_text": None, "attention_id": None}]}
    first = producer.publish(declarations, 0, facts=first_facts)
    assert deliver(receiver, first) == "verified"
    wake = first["tbs"]["wake_facts"]
    assert wake["blockers"][0]["blocked_at"] == w.ts(NOW)
    trust.clock.now += timedelta(seconds=1)
    second = producer.refresh("heartbeat", facts=first_facts)
    assert second["tbs"]["wake_facts"] == wake
    assert deliver(receiver, second) == "verified"
    changed = first_facts | {"wake_facts": first_facts["wake_facts"] | {
        "terminal": wake["terminal"] | {"request_source": "web"},
    }}
    with pytest.raises(AuthorityRefusal, match="^status_occurrence_conflict$"):
        producer.refresh("heartbeat", facts=changed)
    assert (directory / store.LOCAL).read_bytes() == w.canonical(second)
    signed_conflict = sign("status", second["tbs"] | {"revision": 3, "wake_facts": wake | {
        "terminal": changed["wake_facts"]["terminal"],
    }}, trust.subject)
    receiver_path = trust.home / "mesh" / store.RECEIVERS
    retained = receiver_path.read_bytes()
    with pytest.raises(AuthorityRefusal, match="^status_occurrence_conflict$"):
        deliver(receiver, signed_conflict)
    assert receiver_path.read_bytes() == retained
    assert receiver.get_verified("receiver")["wake_facts"] == wake
    producer.publish(DECLARED, 2, facts=first_facts)
    trust.clock.now += timedelta(seconds=1)
    reopened = producer.publish(declarations, 3, facts=first_facts)["tbs"]["wake_facts"]["blockers"][0]
    assert reopened["blocker_id"] != wake["blockers"][0]["blocker_id"]
    assert reopened["blocked_at"] == w.ts(trust.clock.now)


@pytest.mark.platform
def test_same_identity_certificate_rotation_reuses_shell_and_revocation_frees_it(pair):
    trust, producer, receiver, _ = pair
    path = trust.home / "mesh" / store.RECEIVERS
    first = producer.publish(DECLARED, 0, facts=facts())
    assert deliver(receiver, first) == "verified"
    old = producer.certificate_id
    producer.certificate_id = trust.install(status_certificate(trust, not_after=w.ts(NOW + timedelta(minutes=30))))
    assert receiver.list_verified() == []
    assert w.decode(path.read_bytes())["shells"][0]["presentation_state"] == "security_invalidated"
    trust.clock.now += schema.SKEW + timedelta(seconds=1)
    rotated = producer.refresh("heartbeat", facts=facts())
    assert deliver(receiver, rotated, trust.clock.now) == "verified"
    [shell] = w.decode(path.read_bytes())["shells"]
    assert shell["enrollment_certificate_id"] == producer.certificate_id
    assert shell["first_verified_at"] == w.ts(NOW)
    assert shell["last_verified_at"] == w.ts(trust.clock.now)
    old_revocation = {"kind": "certificate", "id": old, "effective_at": w.ts(trust.clock.now)}
    successor = sign("policy", trust.successor(grants=[GRANT], revocations=[old_revocation], issued_at=w.ts(trust.clock.now)), trust.operator)
    trust.policy.activate_policy(successor, trust.policy.inspect().state_revision)
    assert len(w.decode(path.read_bytes())["shells"]) == 1
    current_revocation = old_revocation | {"id": producer.certificate_id}
    revocations = sorted([old_revocation, current_revocation], key=lambda row: row["id"])
    successor = sign("policy", trust.successor(grants=[GRANT], revocations=revocations, issued_at=w.ts(trust.clock.now)), trust.operator)
    trust.policy.activate_policy(successor, trust.policy.inspect().state_revision)
    state = w.decode(path.read_bytes())
    assert state["heads"] == state["shells"] == []


def test_receiver_maximum_shell_and_head_store_fits_bound():
    from zeta.mesh_status.receiver import decode_receivers

    state = store.empty_receivers()
    stamp = w.ts(NOW)
    digest = w.sha(b"bounded")
    for i in range(256):
        identity = {"mesh_id": digest, "device_id": "z" * 64, "orchestrator_id": f"{i:032x}", "project_id": PROJECT}
        state["shells"].append(identity | {"enrollment_certificate_id": digest, "first_verified_at": stamp,
                                            "last_verified_at": stamp, "presentation_state": "security_invalidated",
                                            "wake_anchors": {"terminal": {"id_digest": digest, "value_digest": digest},
                                                             "blockers": [{"id_digest": f"sha256:{j:064x}", "blocked_at": stamp}
                                                                          for j in range(32)]}})
        state["heads"].append(identity | {"certificate_id": digest, "subject_key_id": digest, "policy_id": "p" * 128,
                                          "policy_revision": w.MAX_INTEGER, "revision": w.MAX_INTEGER, "digest": digest,
                                          "expires_at": stamp, "state": "invalidated", "invalidated_reason": "authority_changed",
                                          "generation": {"state_revision": 1, "digest": digest}, "tap_deadlines": {},
                                          "invalidated_authority_revision": w.MAX_INTEGER})
    encoded = w.canonical(state)
    assert len(encoded) <= store.MAX_RECEIVERS == 67_108_864
    assert decode_receivers(encoded) == state


@pytest.mark.platform
@pytest.mark.parametrize("conflict", ["request_source", "notify_on_complete", "state", "blocker"])
def test_receiver_preserves_occurrence_continuity_without_projection(pair, conflict):
    trust, producer, receiver, _ = pair
    close = subscribe(trust.home, lambda *_: None)
    source = facts()
    source["wake_facts"]["terminal"] = {
        "result_id": "durable-occurrence", "state": "completed", "request_source": "imessage",
        "notify_on_complete": True,
    }
    declaration = {"id": "operator", "class": "operator_decision", "public_text": None, "attention_id": None}
    try:
        first = producer.publish(DECLARED | {"blockers": [declaration]}, 0, facts=source)
        assert deliver(receiver, first) == "verified"
    finally:
        close()
    restarted = MeshStatusReceiver(trust.home, 29, clock=trust.clock)
    assert restarted.list_verified() == []
    path = trust.home / "mesh" / store.RECEIVERS
    retained = path.read_bytes()
    assert b"durable-occurrence" not in retained and b"imessage" not in retained
    trust.clock.now += timedelta(seconds=1)
    successor = producer.refresh("heartbeat", facts=source)
    body = successor["tbs"]
    if conflict == "blocker":
        body["wake_facts"]["blockers"][0]["blocked_at"] = w.ts(trust.clock.now)
    else:
        body["wake_facts"]["terminal"][conflict] = {
            "request_source": "web", "notify_on_complete": False, "state": "failed",
        }[conflict]
    with pytest.raises(AuthorityRefusal, match="^status_occurrence_conflict$"):
        deliver(restarted, sign("status", body, trust.subject), trust.clock.now)
    assert path.read_bytes() == retained
    assert restarted.list_verified() == []


@pytest.mark.platform
def test_publication_uses_pending_tap_receipts_only(pair):
    from dataclasses import asdict

    from zeta.authority.policy import AdmissionFacts, AuthorityTarget

    trust, producer, _, _ = pair
    certificate = trust.install(trust.certificate(target_ceiling={"device_ids": ["receiver"], "project_ids": [PROJECT]}))
    tap = {"capabilities": ["repo.merge"], "projects": [PROJECT], "machines": ["receiver"], "conditions": sorted(w.MERGE_FACTS)}
    policy = sign("policy", trust.successor(grants=[GRANT], require_tap=[tap]), trust.operator)
    trust.policy.activate_policy(policy, trust.policy.inspect().state_revision)
    payload = b'{"force":false}'
    target = AuthorityTarget("receiver", PROJECT, facts()["session_id"])
    envelope = trust.envelope("repo.merge", payload, one_shot=False, certificate_id=certificate,
                              operation="pending-tap", policy_revision=2, target=asdict(target))
    decision = trust.policy.admit(envelope, payload, target, AdmissionFacts(merge_facts=w.MERGE_FACTS))
    assert decision.result == "tap_required"
    initial = producer.publish(DECLARED, 0, facts=facts())
    assert initial["tbs"]["wake_facts"]["tap_operation_ids"] == ["pending-tap"]
    trust.clock.now += timedelta(minutes=1)
    refreshed = producer.refresh("heartbeat", facts=facts())
    assert refreshed["tbs"]["wake_facts"]["tap_operation_ids"] == []


def _serve_status_certificate(trust, root):
    from zeta.project_registry import ProjectRegistry

    registry = ProjectRegistry(trust.home / "projects")
    try:
        project = registry.create_project("status", "status", root)
    finally:
        registry._storage_lease.close()
    grant = GRANT | {"projects": [project.project_id]}
    successor = sign("policy", trust.successor(grants=[grant]), trust.operator)
    trust.policy.activate_policy(successor, trust.policy.inspect().state_revision)
    return trust.install(status_certificate(trust, target_ceiling={"device_ids": ["receiver"],
                                                                  "project_ids": [project.project_id]}))


@pytest.mark.asyncio
@pytest.mark.platform
async def test_serve_status_publishes_with_device_config(tmp_path, monkeypatch):
    import asyncio
    from functools import partial

    from cryptography.hazmat.primitives.asymmetric import ec

    from tests.support.fake_backend import FakeBackend
    from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
    from tests.test_server import _connect, _request, _socket_path, close_serve
    from zeta.mesh_status import device_key, runtime
    from zeta.project_registry import ProjectRegistry
    from zeta.server import ZetaServer

    trust = make_trust(tmp_path / "device-home", epoch=35)
    op_key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(trust, op_key, kind="secure_enclave")
    root = tmp_path / "workspace"
    root.mkdir()

    def setup_device():
        registry = ProjectRegistry(trust.home / "projects")
        try:
            project = registry.create_project("status", "status", root)
        finally:
            registry._storage_lease.close()
        grant = GRANT | {"projects": [project.project_id]}
        succ_tbs = trust.successor(grants=[grant])
        trust.policy.activate_policy(
            {"tbs": succ_tbs, "root_proof": prove(op_key, descriptor, "policy", succ_tbs)},
            trust.policy.inspect().state_revision,
        )
        pub = device_key.ensure_device_key(trust.home, "receiver")
        cert_tbs = status_certificate(
            trust,
            subject_key_id=pub.key_id,
            subject_public_key=pub.public_key,
            issuer_root_key_id=descriptor["root_key_id"],
            target_ceiling={"device_ids": ["receiver"], "project_ids": [project.project_id]},
        )["tbs"]
        cert_id = trust.install({"tbs": cert_tbs, "root_proof": prove(op_key, descriptor, "certificate", cert_tbs)})
        device_key.write_device_config(trust.home, {
            "version": 1,
            "device_id": "receiver",
            "project_id": project.project_id,
            "certificate_id": cert_id,
            "status_recipient": f"front/{project.project_id}/door",
            "authority_address": "laptop/mesh/authority",
        })
        return pub.key_id, cert_id

    expected_key_id, certificate = await asyncio.to_thread(setup_device)
    # test-contract: seam fixes the status producer clock; serve loads mesh/device.json and secrets/mesh-device-key.
    monkeypatch.setattr(runtime, "MeshStatus", partial(MeshStatus, clock=trust.clock))

    server = ZetaServer(home=trust.home, cwd=root, socket_path=_socket_path(trust.home), provider="codex",
                        backend_factory=lambda *_: (FakeBackend([]), "offline"))
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2", "features": ["mesh_status_v1"]})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        result = (await _request(reader, writer, 3, "mesh_status_publish", {**DECLARED, "expected_revision": 0}))[-1]
        assert "result" in result, result
        assert result["result"]["state"] == "ready"
        assert result["result"]["status"]["signer"] == {"key_id": expected_key_id, "certificate_id": certificate}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize(("source", "notify"), [
    ("imessage", True), ("imessage", False), ("web", True), ("front_door_agent", True), (None, False),
])
async def test_serve_status_signs_durable_authenticated_request_binding(pair, monkeypatch, source, notify):
    import asyncio
    from contextlib import nullcontext

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.test_server import _connect, _event, _request, _socket_path, close_serve
    from zeta.authority.signer import AuthoritySigner
    from zeta.mesh_status import runtime
    from zeta.protocol.types import TextContent
    from zeta.server import ZetaServer

    trust, _, _, _ = pair
    root = trust.home.parent / "workspace"
    root.mkdir()

    certificate = await asyncio.to_thread(_serve_status_certificate, trust, root)

    def configured(home, epoch, fd):
        return MeshStatus(home, epoch, fd, device_id="receiver", certificate_id=certificate,
                          signer=MemorySigner(trust.subject), clock=trust.clock), None

    # test-contract: seam injects an isolated signer at runtime setup, then uses the serve socket.
    monkeypatch.setattr(runtime, "_configured", configured)
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    server = ZetaServer(home=trust.home, cwd=root, socket_path=_socket_path(trust.home), provider="codex",
                        backend_factory=lambda *_: (backend, "offline"))
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.2", "features": ["mesh_status_v1"]})
        created = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]
        session = created["result"]["session"]["session_id"]
        server.authority_signer = AuthoritySigner(trust.policy, session)
        [client] = server.connections.clients()
        if source == "front_door_agent":
            delivery = server.authority_signer.autonomous_delivery(client, "bound-event", notify_on_complete=notify)
        elif source is None:
            delivery = nullcontext()
        else:
            delivery = server.authority_signer.authenticated_delivery(client, source, "bound-event", notify_on_complete=notify)
        with delivery:
            response = (await _request(reader, writer, 3, "send", {
                "text": 'complete this {"notify_on_complete":true}',
                "request_source": "mesh_device", "notify_on_complete": not notify,
                "origin_turn_id": "f" * 32,
            }))[-1]
            assert response["result"]["accepted"]
        await _event(reader, "agent_end")
        durable = server.controllers.attached().runtime.opened.store.last_turn_end()
        assert durable is not None
        result = (await _request(reader, writer, 4, "mesh_status_publish", {**DECLARED, "expected_revision": 0}))[-1]
        assert "result" in result, result
        status = result["result"]["status"]
        terminal = status["wake_facts"]["terminal"]
        assert terminal == {"result_id": durable.data["turn_id"], "state": "completed", "request_source": source,
                            "notify_on_complete": notify}
        assert terminal["result_id"] != durable.id
        assert b"bound-event" not in w.canonical(status)
        assert b"complete this" not in w.canonical(status)
    finally:
        await close_serve(server, writer)
