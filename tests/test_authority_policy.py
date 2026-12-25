from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from zeta.authority import (
    AdmissionFacts,
    AuthorityPolicy,
    AuthorityRefusal,
    AuthorityTarget,
    JoinPins,
    TrustedRootPins,
    wire,
)
from zeta.storage_format import advance

NOW = datetime(2026, 12, 23, 12, tzinfo=UTC)
TARGET = AuthorityTarget("receiver", "example")


def b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def public(key):
    return key.public_key().public_bytes_raw()


def key_id(key):
    return wire.sha(public(key))


def sign(kind, tbs, key):
    return {"tbs": tbs, "signature": b64(key.sign(wire.signing_bytes(kind, tbs)))}


def recovery_bundle(trust, key=None):
    key = key or Ed25519PrivateKey.generate()
    return sign("recovery", {"version": 1, "operation_id": "replacement", "issued_at": wire.ts(NOW + timedelta(seconds=120)),
                             "expires_at": wire.ts(NOW + timedelta(minutes=3)), "current_root_key_id": key_id(trust.operator),
                             "replacement_root_public_key": b64(public(key)), "replacement_root_key_id": key_id(key),
                             "replacement_not_before": wire.ts(NOW + timedelta(seconds=120)),
                             "replacement_not_after": wire.ts(NOW + timedelta(hours=1)),
                             "action": "replace_operator_root"}, trust.recovery)


def policy_tbs(**updates):
    return {"version": 1, "policy_id": "local-policy", "revision": 1, "issued_at": wire.ts(NOW),
            "expires_at": None, "previous_policy_digest": None, "defaults": dict.fromkeys(wire.DEFAULTS, False),
            "budgets": {"max_daily_assignments": 3, "max_daily_observed_tokens": 20,
                        "max_tree_observed_tokens": 30, "max_usd_per_day": 0},
            "grants": [], "require_tap": [], "revocations": [], **updates}


def root(role, key):
    return {"role": role, "key_id": key_id(key), "public_key": b64(public(key)),
            "not_before": wire.ts(NOW - timedelta(days=1)), "not_after": None}


@dataclass
class Clock:
    now: datetime = NOW

    def __call__(self):
        return self.now


@dataclass
class Trust:
    home: object
    clock: Clock
    operator: Ed25519PrivateKey
    recovery: Ed25519PrivateKey
    subject: Ed25519PrivateKey
    policy: AuthorityPolicy

    @property
    def record(self):
        return self.home / "mesh" / "authority.json"

    def stored(self):
        return json.loads(self.record.read_bytes())

    def bootstrap(self, **updates):
        pins = TrustedRootPins(key_id(self.operator), key_id(self.recovery))
        bundle = {"version": 1, "operator_root": root("operator_root", self.operator),
                  "recovery_root": root("recovery_root", self.recovery),
                  "policy": sign("policy", policy_tbs(**updates), self.operator)}
        with self.policy._offline_setup(pins) as auth:
            return self.policy.bootstrap_inactive(json.dumps(bundle).encode(), pins, auth)

    def certificate(self, **updates):
        return sign("certificate", {
            "version": 1, "kind": "front_door", "principal": "front_door",
            "subject_key_id": key_id(self.subject), "subject_public_key": b64(public(self.subject)),
            "authority_ceiling": ["agent_delegated", "operator_originated"],
            "capability_ceiling": ["feature.first_port", "repo.merge", "session.create", "work.request"],
            "source_ceiling": ["front_door_agent", "imessage"],
            "target_ceiling": {"device_ids": ["receiver"], "project_ids": ["example"]},
            "not_before": wire.ts(NOW - timedelta(minutes=15)), "not_after": wire.ts(NOW + timedelta(hours=1)),
            "issuer_root_key_id": key_id(self.operator), **updates,
        }, self.operator)

    def install(self, cert=None):
        return self.policy.install_certificate(cert or self.certificate())

    def successor(self, **updates):
        head = self.stored()["policy_head"]
        return policy_tbs(revision=head["revision"] + 1, previous_policy_digest=head["policy_digest"], **updates)

    def envelope(self, cap, payload, *, one_shot=True, operation="operation", certificate_id=None, **updates):
        key = self.operator if one_shot else self.subject
        return sign("envelope", {"version": 1, "operation_id": operation,
                                 "issued_at": wire.ts(NOW), "expires_at": wire.ts(NOW + timedelta(minutes=1)),
                                 "issuer_key_id": key_id(key), "certificate_id": certificate_id,
                                 "principal": "operator" if one_shot else "front_door",
                                 "authority": "operator" if one_shot else "agent_delegated",
                                 "source": {"class": "root_one_shot" if one_shot else "front_door_agent", "event_id": "event"},
                                 "capability": cap, "target": asdict(TARGET), "policy_id": "local-policy",
                                 "policy_revision": 1, "payload_digest": wire.sha(payload), **updates}, key)


def make_trust(home, *, epoch=22, sessions=None):
    if sessions is None:
        advance(home, expected_epoch=0, target_epoch=epoch)
    clock = Clock()
    return Trust(home, clock, *(Ed25519PrivateKey.generate() for _ in range(3)),
                 AuthorityPolicy(home, clock=clock, sessions=sessions))


@pytest.mark.platform
def test_authority_transaction_refuses_replaced_session_manager_home(tmp_path):
    from zeta.core.session import SessionManager
    from zeta.runtime.project_registry_state import ProjectRegistryState

    home = tmp_path / "active"
    moved = tmp_path / "retired"
    advance(home, expected_epoch=0, target_epoch=30)
    sessions = SessionManager(home, project_registry_state=ProjectRegistryState(None))
    try:
        home.rename(moved)
        advance(home, expected_epoch=0, target_epoch=30)
        policy = AuthorityPolicy(home, sessions=sessions)
        # test-contract: seam enter the exact transaction shared by signed mutations.
        with pytest.raises(AuthorityRefusal, match="^state_unavailable$"), policy._transaction():
            pytest.fail("authority entered a replacement home with the old session manager")
    finally:
        sessions._storage_lease.close()


@pytest.mark.platform
@pytest.mark.parametrize("epoch", [20, 21, 22])
def test_inspect_does_not_advance_a_home(tmp_path, epoch, monkeypatch, capsys):
    from zeta.cli.main import main

    trust = make_trust(tmp_path, epoch=epoch)
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    manifest = tmp_path / "storage-format.json"
    raw = manifest.read_bytes()
    assert main(["mesh", "inspect"]) == (0 if epoch == 22 else 2)
    stream = capsys.readouterr()
    assert "setup_required" in stream.out if epoch == 22 else "feature_disabled" in stream.err
    assert manifest.read_bytes() == raw
    assert not trust.record.exists()


@pytest.mark.platform
def test_offline_pins_and_verifier_only_admission(tmp_path):
    trust = make_trust(tmp_path)
    pins = TrustedRootPins(key_id(trust.recovery), key_id(trust.operator))
    bundle = {"version": 1, "operator_root": root("operator_root", trust.operator),
              "recovery_root": root("recovery_root", trust.recovery),
              "policy": sign("policy", policy_tbs(), trust.operator)}
    with pytest.raises(AuthorityRefusal, match="^offline_required$"):
        trust.policy.bootstrap_inactive(bundle, pins, None)
    with trust.policy._offline_setup(pins) as auth, pytest.raises(AuthorityRefusal, match="^pin_mismatch$"):
        trust.policy.bootstrap_inactive(bundle, pins, auth)
    assert not trust.record.exists()
    assert trust.bootstrap().receiving == "setup_required"
    wrong = trust.certificate(issuer_root_key_id=key_id(trust.recovery))
    with pytest.raises(AuthorityRefusal, match="^untrusted_issuer$"):
        trust.install(wrong)
    cid = trust.install()
    projection = trust.policy.inspect()
    assert (projection.receiving, projection.signing) == ("ready", "not_applicable")
    payload = b'{"force":false}'
    merge = {"capability": "repo.merge", "projects": ["example"], "machines": ["receiver"],
             "conditions": sorted(wire.MERGE_FACTS)}
    next_policy = sign("policy", trust.successor(grants=[merge]), trust.operator)
    trust.policy.activate_policy(next_policy, projection.state_revision)
    signed = trust.envelope("repo.merge", payload, one_shot=False, certificate_id=cid, policy_revision=2)
    facts = AdmissionFacts(merge_facts=wire.MERGE_FACTS)
    admission = trust.policy.admit(signed, payload, TARGET, facts)
    assert (admission.result, admission.reason) == ("permit", "policy_grant")
    raw = trust.record.read_bytes()
    assert trust.policy.admit(signed, payload, TARGET, facts) == admission
    assert trust.record.read_bytes() == raw
    newer = trust.envelope("repo.merge", payload, one_shot=False, certificate_id=cid, policy_revision=1)
    with pytest.raises(AuthorityRefusal, match="^operation_conflict$"):
        trust.policy.admit(newer, payload, TARGET, facts)


@pytest.mark.platform
def test_revocation_and_recovery_preserve_the_head_and_retire_certificates(tmp_path):
    trust = make_trust(tmp_path)
    trust.bootstrap()
    first = trust.install()
    trust.install(trust.certificate(not_after=wire.ts(NOW + timedelta(minutes=2))))
    row = {"kind": "subject_key", "id": key_id(trust.subject), "effective_at": wire.ts(NOW)}
    successor = sign("policy", trust.successor(revocations=[row]), trust.operator)
    revision = trust.policy.inspect().state_revision
    trust.policy.activate_policy(successor, revision)
    state = trust.stored()
    assert {c["status"] for c in state["certificates"]} == {"revoked"}
    raw = trust.record.read_bytes()
    trust.policy.activate_policy(successor, revision)
    assert trust.record.read_bytes() == raw
    with pytest.raises(AuthorityRefusal, match="^certificate_revoked$"):
        trust.install(trust.certificate(not_after=wire.ts(NOW + timedelta(minutes=3))))
    for rows in ([], [dict(row, effective_at=wire.ts(NOW + timedelta(seconds=1)))]):
        with pytest.raises(AuthorityRefusal, match="^revocation_not_monotonic$"):
            trust.policy.activate_policy(sign("policy", trust.successor(revocations=rows), trust.operator),
                                         state["state_revision"])
    assert trust.record.read_bytes() == raw

    with pytest.raises(AuthorityRefusal, match="^role_key_conflict$"):
        trust.policy.recover(recovery_bundle(trust, trust.subject), state["state_revision"])
    replacement = Ed25519PrivateKey.generate()
    signed = recovery_bundle(trust, replacement)
    receipt = trust.policy.recover(signed, state["state_revision"])
    after = trust.stored()
    assert after["policy_head"] == state["policy_head"]
    assert after["active_policy"] is None
    assert {c["status"] for c in after["certificates"]} == {"retired"}
    assert {c["status_at"] for c in after["certificates"]} == {wire.ts(NOW)}
    assert receipt.effect == {"kind": "recovery", "id": key_id(replacement)}
    assert trust.policy.inspect().receiving == "policy_required"
    assert trust.policy.recover(signed, state["state_revision"]) == receipt
    pending = trust.envelope("feature.first_port", b"")
    with pytest.raises(AuthorityRefusal, match="^policy_required$"):
        trust.policy.admit(pending, b"", TARGET, AdmissionFacts())
    revised = sign("policy", trust.successor(revocations=[row]), replacement)
    result = trust.policy.activate_policy(revised, after["state_revision"])
    assert (result.policy_revision, result.receiving) == (3, "setup_required")
    assert first in {c["certificate_id"] for c in trust.stored()["certificates"]}


@pytest.mark.platform
@pytest.mark.parametrize("offset,accepted", [(-120_000_001, False), (-120_000_000, True),
                                               (179_999_999, True), (180_000_000, False)])
def test_envelope_has_inclusive_start_and_exclusive_end_at_skew_boundary(tmp_path, offset, accepted):
    trust = make_trust(tmp_path)
    trust.bootstrap()
    trust.clock.now = NOW + timedelta(microseconds=offset)
    signed = trust.envelope("feature.first_port", b"")
    if accepted:
        assert trust.policy.admit(signed, b"", TARGET, AdmissionFacts()).reason == "root_one_shot"
    else:
        before = trust.record.read_bytes()
        with pytest.raises(AuthorityRefusal, match="^outside_validity$"):
            trust.policy.admit(signed, b"", TARGET, AdmissionFacts())
        assert trust.record.read_bytes() == before


@pytest.mark.platform
def test_closed_signed_shapes_refuse_before_authority_mutates(tmp_path):
    trust = make_trust(tmp_path)
    trust.bootstrap()
    signed = trust.envelope('feature.first_port', b'')
    revision = trust.policy.inspect().state_revision
    raw = trust.record.read_bytes()
    cert = trust.certificate(target_ceiling={'device_ids': ['receiver'], 'project_ids': ['example'], 'extra': []})
    cases = (
        ('invalid_schema', lambda: trust.policy.admit(dict(signed, extra=0), b'', TARGET, AdmissionFacts())),
        ('invalid_schema', lambda: trust.policy.admit(trust.envelope('feature.first_port', b'', version=True),
                                                     b'', TARGET, AdmissionFacts())),
        ('object_too_large', lambda: trust.policy.admit(dict(signed, signature='A' * 8192), b'', TARGET, AdmissionFacts())),
        ('invalid_schema', lambda: trust.policy.activate_policy(sign('policy', trust.successor(unknown=0), trust.operator),
                                                               revision)),
        ('invalid_schema', lambda: trust.policy.recover(dict(recovery_bundle(trust), unknown=0), revision)),
        ('invalid_schema', lambda: trust.install(cert)),
    )
    for error, call in cases:
        with pytest.raises(AuthorityRefusal, match=f'^{error}$'):
            call()
    assert trust.record.read_bytes() == raw


@pytest.mark.platform
def test_policy_decision_precedence_and_force_push_binding(tmp_path):
    from tests.test_authority_session import provision_budget

    trust = make_trust(tmp_path)
    scope = {'projects': ['example'], 'machines': ['receiver']}
    trust.bootstrap(
        defaults=dict(dict.fromkeys(wire.DEFAULTS, False), new_sessions=True, cross_project_requests=True),
        budgets=dict(policy_tbs()['budgets'], max_daily_assignments=10),
        grants=[dict(scope, capability='repo.merge', conditions=sorted(wire.MERGE_FACTS)),
                dict(scope, capability='work.request', conditions=[])],
        require_tap=[dict(scope, capabilities=['work.request'], conditions=[])],
    )
    cid = trust.install(trust.certificate(capability_ceiling=[
        'feature.first_port', 'repo.force_push', 'repo.merge', 'session.create', 'work.request',
    ]))
    budget = provision_budget(tmp_path / "budget-home")
    facts = AdmissionFacts(merge_facts=wire.MERGE_FACTS, source_project='other', budget=budget)
    merge = b'{"force":false}'
    binding = ('refs/heads/branch', 'a' * 40, 'b' * 40)
    force = wire.canonical(dict(zip(('ref', 'expected_old', 'new'), binding, strict=True)))
    cases = (
        ('work.request', b'', False, facts, 'policy_requires_tap'),
        ('work.request', b'', True, facts, 'root_one_shot'),
        ('work.request', b'', True, AdmissionFacts(denied=True), 'policy_denied'),
        ('feature.first_port', b'', False, facts, 'one_way_root_required'),
        ('repo.merge', merge, False, facts, 'policy_grant'),
        ('repo.merge', merge, False, AdmissionFacts(), 'policy_denied'),
        ('repo.merge', b'{"force":true}', True, facts, None),
        ('repo.force_push', force, True, facts, None),
        ('repo.force_push', force, False, AdmissionFacts(resolved_force_push=binding), 'invalid_schema'),
        ('repo.force_push', force, True, AdmissionFacts(resolved_force_push=binding), 'root_one_shot'),
    )
    for i, (cap, payload, root_signed, local, reason) in enumerate(cases):
        env = trust.envelope(cap, payload, one_shot=root_signed, operation=f'case-{i}',
                             certificate_id=None if root_signed else cid)
        if reason is None or reason == 'invalid_schema':
            with pytest.raises(AuthorityRefusal, match=f'^{reason or "invalid_payload"}$'):
                trust.policy.admit(env, payload, TARGET, local)
        else:
            assert trust.policy.admit(env, payload, TARGET, local).reason == reason

    trust.policy.activate_policy(sign('policy', trust.successor(
        defaults=dict(dict.fromkeys(wire.DEFAULTS, False), new_sessions=True, cross_project_requests=True)), trust.operator), trust.policy.inspect().state_revision)
    for i, (local, reason) in enumerate(((facts, 'policy_grant'),
                                          (AdmissionFacts(source_project='example'), 'policy_denied'))):
        env = trust.envelope('work.request', b'', one_shot=False, operation=f'default-{i}',
                             certificate_id=cid, policy_revision=2)
        assert trust.policy.admit(env, b'', TARGET, local).reason == reason


@pytest.mark.platform
@pytest.mark.parametrize("case", ["complete", "manifest_cut", "mixed", "malformed", "reserved", "new_manifest_old_row"])
def test_feature_relay_effect_migration(tmp_path, monkeypatch, case):
    from zeta import storage_format as storage
    from zeta.authority import store

    trust = make_trust(tmp_path, epoch=24)
    trust.bootstrap()
    for operation in ("ordinary-a", "ordinary-b"):
        envelope = trust.envelope("work.request", b"", operation=operation)
        assert trust.policy.admit(envelope, b"", TARGET, AdmissionFacts()).result == "deny"
    manifest = tmp_path / "storage-format.json"
    state = trust.stored()
    assert all("effect_digest" not in row for row in state["replay"])
    if case == "mixed":
        state["replay"][0]["effect_digest"] = None
    elif case == "malformed":
        state["replay"][0]["effect_digest"] = "bogus"
    elif case == "reserved":
        row = state["replay"][0]
        receipt = next(r for r in state["receipts"] if r["receipt_id"] == row["receipt_id"])
        row["operation_id"] = "relay:" + "1" * 32
        receipt["operation_key_digest"] = store.operation_key(row)
    elif case == "new_manifest_old_row":
        manifest.write_text('{"writer_epoch":25}\n')
    trust.record.write_bytes(wire.canonical(state))
    before = (manifest.read_bytes(), trust.record.read_bytes())
    def migrate():
        advance(tmp_path, expected_epoch=24, target_epoch=25)
    if case not in {"complete", "manifest_cut"}:
        with pytest.raises(storage.StorageFormatError, match="cannot migrate relay authority effects"):
            migrate()
        assert (manifest.read_bytes(), trust.record.read_bytes()) == before
        return
    if case == "manifest_cut":
        def fail_manifest(_fd, _epoch):
            raise OSError("injected manifest publication cut")

        with monkeypatch.context() as patch:
            # test-contract: durability crash between authority and manifest publication
            patch.setattr(storage, "_publish_manifest", fail_manifest)
            # test-contract: durability interrupt the manifest after authority publication
            with pytest.raises(OSError, match="publication cut"):
                migrate()
        assert manifest.read_bytes() == before[0]
        intermediate = trust.record.stat().st_ino
        assert trust.policy.inspect().receiving == "invalid"
    migrate()
    expected = dict(state, replay=[dict(row, effect_digest=None) for row in state["replay"]])
    assert trust.stored() == expected
    if case == "manifest_cut":
        # test-contract: durability exact restart must not replace the authority inode
        assert trust.record.stat().st_ino == intermediate
    before = (manifest.read_bytes(), trust.record.read_bytes(), trust.record.stat().st_ino)
    migrate()
    assert (manifest.read_bytes(), trust.record.read_bytes(), trust.record.stat().st_ino) == before
    with pytest.raises(storage.StorageFormatError, match="newer than writer capability 24"):
        storage.verify(tmp_path, capability=24)


@pytest.mark.platform
def test_install_joined_pins_any_revision_and_idempotent(tmp_path):
    from cryptography.hazmat.primitives.asymmetric import ec

    from tests.test_mesh_authority_upgrade import _root, prove

    trust = make_trust(tmp_path / "device", epoch=32)
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = _root(key, "secure_enclave")
    recovery = root("recovery_root", trust.recovery)
    roots = {"operator_root": descriptor, "recovery_root": recovery}
    other_subject = wire.sha(b"revoked-other-device")
    rev3_tbs = policy_tbs(
        revision=3,
        previous_policy_digest=wire.sha(b"rev2"),
        revocations=[{"kind": "subject_key", "id": other_subject, "effective_at": wire.ts(NOW)}],
    )
    rev3 = {"tbs": rev3_tbs, "root_proof": prove(key, descriptor, "policy", rev3_tbs)}
    rev3_digest = wire.object_digest("policy", rev3_tbs)
    pins = JoinPins(
        operator_key_id=descriptor["root_key_id"],
        recovery_key_id=recovery["key_id"],
        policy_id=rev3_tbs["policy_id"],
        policy_revision=3,
        policy_digest=rev3_digest,
    )

    bad_root_pins = JoinPins(
        operator_key_id=wire.sha(b"other-operator"),
        recovery_key_id=recovery["key_id"],
        policy_id=rev3_tbs["policy_id"],
        policy_revision=3,
        policy_digest=rev3_digest,
    )
    with pytest.raises(AuthorityRefusal, match="^pin_mismatch$"):
        trust.policy.install_joined(roots, rev3, bad_root_pins)
    assert not trust.record.exists()

    bad_digest_pins = JoinPins(
        operator_key_id=descriptor["root_key_id"],
        recovery_key_id=recovery["key_id"],
        policy_id=rev3_tbs["policy_id"],
        policy_revision=3,
        policy_digest=wire.sha(b"wrong-policy-digest"),
    )
    with pytest.raises(AuthorityRefusal, match="^pin_mismatch$"):
        trust.policy.install_joined(roots, rev3, bad_digest_pins)
    assert not trust.record.exists()

    projection = trust.policy.install_joined(roots, rev3, pins)
    assert (projection.policy_revision, projection.operator_key_id, projection.recovery_key_id) == (
        3, descriptor["root_key_id"], recovery["key_id"],
    )
    raw = trust.record.read_bytes()
    assert trust.policy.install_joined(roots, rev3, pins) == projection
    assert trust.record.read_bytes() == raw

    other_key = ec.generate_private_key(ec.SECP256R1())
    other_desc = _root(other_key, "secure_enclave")
    other_policy = {"tbs": rev3_tbs, "root_proof": prove(other_key, other_desc, "policy", rev3_tbs)}
    other_pins = JoinPins(
        operator_key_id=other_desc["root_key_id"],
        recovery_key_id=recovery["key_id"],
        policy_id=rev3_tbs["policy_id"],
        policy_revision=3,
        policy_digest=rev3_digest,
    )
    with pytest.raises(AuthorityRefusal, match="^already_initialized$"):
        trust.policy.install_joined({"operator_root": other_desc, "recovery_root": recovery}, other_policy, other_pins)


@pytest.mark.platform
def test_adopt_policy_jump_revocations_and_online_cert_install(tmp_path, monkeypatch, capsys):
    from cryptography.hazmat.primitives.asymmetric import ec

    from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
    from zeta.cli.main import main

    trust = make_trust(tmp_path / "receiver", epoch=32)
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(trust, key, kind="secure_enclave")

    cert_tbs = trust.certificate(
        kind="device",
        principal="device",
        authority_ceiling=["trusted_agent"],
        source_ceiling=["mesh_device"],
        capability_ceiling=["status.publish"],
        issuer_root_key_id=descriptor["root_key_id"],
    )["tbs"]
    rooted_cert = {"tbs": cert_tbs, "root_proof": prove(key, descriptor, "certificate", cert_tbs)}
    cert_file = tmp_path / "device.cert.json"
    cert_file.write_bytes(wire.canonical(rooted_cert))
    monkeypatch.setenv("ZETA_HOME", str(trust.home))
    # test-contract: seam bind CLI clock to the fixture clock without touching live homes.
    monkeypatch.setattr("zeta.authority.policy.AuthorityPolicy._now", lambda _: trust.clock.now)
    assert main(["mesh", "certificate", "install", str(cert_file)]) == 0
    cid = json.loads(capsys.readouterr().out)["certificate_id"]
    raw_after_install = trust.record.read_bytes()
    assert trust.policy.install_certificate(rooted_cert) == cid
    assert trust.record.read_bytes() == raw_after_install

    # Equal-revision fork refused.
    fork_tbs = policy_tbs(revision=1, defaults={**dict.fromkeys(wire.DEFAULTS, False), "new_sessions": True})
    fork = {"tbs": fork_tbs, "root_proof": prove(key, descriptor, "policy", fork_tbs)}
    with pytest.raises(AuthorityRefusal, match="^policy_chain_conflict$"):
        trust.policy.adopt_policy(fork)

    # Jump rev 1 -> rev 4, carrying both a foreign revocation and a revocation of our installed key.
    foreign_key = wire.sha(b"foreign-revoked-device")
    rev_rows = sorted(
        [
            {"kind": "subject_key", "id": foreign_key, "effective_at": wire.ts(NOW - timedelta(seconds=10))},
            {"kind": "subject_key", "id": key_id(trust.subject), "effective_at": wire.ts(NOW)},
        ],
        key=lambda row: (row["kind"], row["id"]),
    )
    rev4_tbs = policy_tbs(
        revision=4,
        previous_policy_digest=wire.sha(b"rev3"),
        revocations=rev_rows,
    )
    rev4 = {"tbs": rev4_tbs, "root_proof": prove(key, descriptor, "policy", rev4_tbs)}
    adopted = trust.policy.adopt_policy(rev4)
    assert (adopted.policy_revision, adopted.active_certificates) == (4, 0)
    assert trust.stored()["certificates"][0]["status"] == "revoked"

    # Re-adopting equal digest is a no-op.
    raw_rev4 = trust.record.read_bytes()
    assert trust.policy.adopt_policy(rev4) == adopted
    assert trust.record.read_bytes() == raw_rev4

    # Online install_certificate refuses a revoked subject key.
    new_cert_tbs = {**cert_tbs, "not_after": wire.ts(NOW + timedelta(hours=2))}
    new_cert = {"tbs": new_cert_tbs, "root_proof": prove(key, descriptor, "certificate", new_cert_tbs)}
    with pytest.raises(AuthorityRefusal, match="^certificate_revoked$"):
        trust.policy.install_certificate(new_cert)

    # Rollback (rev 3 < rev 4) refused.
    rev3_tbs = policy_tbs(revision=3, previous_policy_digest=wire.sha(b"rev2"), revocations=rev_rows)
    rev3 = {"tbs": rev3_tbs, "root_proof": prove(key, descriptor, "policy", rev3_tbs)}
    with pytest.raises(AuthorityRefusal, match="^policy_chain_conflict$"):
        trust.policy.adopt_policy(rev3)

    # Non-monotone revocations (dropped row or altered effective_at) refused.
    for bad_rows in (
        [rev_rows[0]],
        [{**rev_rows[0], "effective_at": wire.ts(NOW + timedelta(seconds=1))}, rev_rows[1]],
    ):
        rev5_tbs = policy_tbs(revision=5, previous_policy_digest=wire.sha(b"rev4"), revocations=bad_rows)
        rev5 = {"tbs": rev5_tbs, "root_proof": prove(key, descriptor, "policy", rev5_tbs)}
        with pytest.raises(AuthorityRefusal, match="^revocation_not_monotonic$"):
            trust.policy.adopt_policy(rev5)
    assert trust.record.read_bytes() == raw_rev4
