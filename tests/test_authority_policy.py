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
        revision = self.policy.inspect().state_revision
        with self.policy._offline_setup() as auth:
            return self.policy.install_certificate(cert or self.certificate(), revision, auth)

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
    with pytest.raises(AuthorityRefusal, match="^revocation_not_monotonic$"):
        trust.policy.activate_policy(sign("policy", trust.successor(), trust.operator), state["state_revision"])

    def recovery(key):
        return sign("recovery", {"version": 1, "operation_id": "replacement", "issued_at": wire.ts(NOW + timedelta(seconds=120)),
                                 "expires_at": wire.ts(NOW + timedelta(minutes=3)), "current_root_key_id": key_id(trust.operator),
                                 "replacement_root_public_key": b64(public(key)), "replacement_root_key_id": key_id(key),
                                 "replacement_not_before": wire.ts(NOW + timedelta(seconds=120)),
                                 "replacement_not_after": wire.ts(NOW + timedelta(hours=1)),
                                 "action": "replace_operator_root"}, trust.recovery)

    with pytest.raises(AuthorityRefusal, match="^role_key_conflict$"):
        trust.policy.recover(recovery(trust.subject), state["state_revision"])
    replacement = Ed25519PrivateKey.generate()
    signed = recovery(replacement)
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
@pytest.mark.parametrize("seconds,accepted", [(119.999999, True), (120, False)])
def test_envelope_expiry_is_strict_at_negative_skew_edge(tmp_path, seconds, accepted):
    trust = make_trust(tmp_path)
    trust.bootstrap()
    deadline = NOW + timedelta(minutes=1)
    trust.clock.now = deadline + timedelta(seconds=seconds)
    signed = trust.envelope("feature.first_port", b"")
    if accepted:
        assert trust.policy.admit(signed, b"", TARGET, AdmissionFacts()).reason == "root_one_shot"
    else:
        before = trust.record.read_bytes()
        with pytest.raises(AuthorityRefusal, match="^outside_validity$"):
            trust.policy.admit(signed, b"", TARGET, AdmissionFacts())
        assert trust.record.read_bytes() == before
