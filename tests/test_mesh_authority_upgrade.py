"""Rooted authority bootstrap, certificates, policy and offline recovery with test keys."""

import hashlib
from datetime import timedelta

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from tests.test_authority_policy import NOW, make_trust, policy_tbs, root
from tests.test_mesh_root_proof import _assertion, _proof, _root
from zeta.authority import AuthorityPolicy, TrustedRootPins, store
from zeta.authority import root_authorization as r
from zeta.authority import wire as w


def prove(key, descriptor, kind, tbs, *, counter=0):
    expected = r.expectation(kind, tbs)
    proof, message = _proof(descriptor, expected), expected.message
    if descriptor["kind"] == "webauthn":
        options, _ = _assertion(descriptor, expected)
        auth = r.bounded_binary(options["authenticator_data"], 37, 37)[:33] + counter.to_bytes(4, "big")
        proof.update(options, authenticator_data=r.b64(auth))
        message = auth + hashlib.sha256(r.bounded_binary(options["client_data_json"], 1, 4096)).digest()
    return {**proof, "signature": r.b64(key.sign(message, ec.ECDSA(hashes.SHA256())))}


def recovery_input(trust, *, now, reason="rotation", key=None):
    state = trust.stored()
    key = key or ec.generate_private_key(ec.SECP256R1())
    descriptor = _root(key, "secure_enclave")
    tbs = {"version": 2, "recovery_id": "rotation-test", "issued_at": w.ts(now - timedelta(seconds=5)),
           "expires_at": w.ts(now + timedelta(minutes=4)), "reason": reason,
           "expected_state_revision": state["state_revision"],
           "expected_security_digest": store.security_head(state).digest,
           "replacement_operator_root": descriptor}
    signature = trust.recovery.sign(b"zeta.mesh.recovery.v2\0" + w.canonical(tbs))
    possession = prove(key, descriptor, "bootstrap_possession", r.replacement_possession(tbs))
    return {"tbs": tbs, "signature": r.b64(signature), "replacement_root_possession": possession}, key


def bootstrap_v2(trust, key, *, kind="webauthn", **policy_updates):
    descriptor = _root(key, kind)
    recovery = root("recovery_root", trust.recovery)
    tbs = policy_tbs(**policy_updates)
    possession = {"version": 2, "purpose": "initial_bootstrap", "operator_root_digest": descriptor["root_key_id"],
                  "recovery_root_key_id": recovery["key_id"], "initial_policy_digest": w.object_digest("policy", tbs),
                  "created_at": w.ts(NOW), "nonce": r.b64(b"a" * 32)}
    policy_proof = prove(key, descriptor, "policy", tbs, counter=2)
    bundle = {"version": 2, "operator_root": descriptor, "recovery_root": recovery,
              "bootstrap_possession": {"tbs": possession, "root_proof": prove(
                  key, descriptor, "bootstrap_possession", possession, counter=1)},
              "policy": {"tbs": tbs, "root_proof": policy_proof}}
    pins = TrustedRootPins(descriptor["root_key_id"], recovery["key_id"])
    with trust.policy._offline_setup(pins) as auth:
        projection = trust.policy.bootstrap_inactive(bundle, pins, auth)
    assert projection.active_certificates == 0
    assert policy_proof["signature"].encode() not in trust.record.read_bytes()
    return descriptor


@pytest.mark.platform
def test_bootstrap_policy_certificate_and_recovery_use_root_proofs(tmp_path):
    trust = make_trust(tmp_path / "authority")
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(trust, key)
    certificate = trust.certificate(issuer_root_key_id=descriptor["root_key_id"])["tbs"]
    stale = {"tbs": certificate, "root_proof": prove(key, descriptor, "certificate", certificate, counter=2)}
    with pytest.raises(w.AuthorityRefusal, match="^counter_replay$"):
        trust.policy.install_certificate(stale)
    valid = {"tbs": certificate, "root_proof": prove(key, descriptor, "certificate", certificate, counter=3)}
    trust.policy.install_certificate(valid)
    assert valid["root_proof"]["authenticator_data"].encode() not in trust.record.read_bytes()
    tbs = trust.successor()
    fresh = {"tbs": tbs, "root_proof": prove(key, descriptor, "policy", tbs, counter=0)}
    policy = AuthorityPolicy(trust.home, clock=trust.clock)
    revision = trust.stored()["state_revision"]
    policy.activate_policy(fresh, revision)
    assert trust.stored()["active_policy"]["proof_receipt"]["condition"] == "counter_unavailable"
    bundle, _ = recovery_input(trust, now=NOW, reason="loss")
    with policy._offline_setup() as auth:
        policy.recover_offline(bundle, auth)
    state = trust.stored()
    assert state["active_policy"] is None
    assert state["certificates"][0]["status"] == "retired"
    assert store.active_root(state, "operator_root")["descriptor"] == bundle["tbs"]["replacement_operator_root"]
