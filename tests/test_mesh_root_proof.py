"""Verify hostile root proof inputs without a credential service or live home."""

import hashlib
from datetime import UTC, datetime

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from zeta.authority import root_authorization as r
from zeta.authority import wire as w

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.mark.parametrize(('kind', 'canonical', 'digest', 'challenge'), [
    ('policy', b'{"revision":1,"version":1}',
     '5516dd72a3c621e1fd5ba01df98e67b11d3baee7946cd6519db910d4f0e2c647',
     'ZpXS_qiLQURnXMEXxbE8pq4vbUg_w-Kvv33qvYYvVWE'),
    ('certificate', b'{"certificate_id":"cert-1","version":1}',
     '482f3664d52f82377e0c18f8adbf30f8e6d4bdff472165628ad076a21ba66e7a',
     'CavTBKBpDVrHAiq8du_V6JE7U4ca_2-oEM496VZ3_iU'),
    ('bootstrap_possession', b'{"created_at":"2026-01-02T03:04:05.000000Z",'
     b'"initial_policy_digest":"sha256:' + b'1' * 64 + b'",'
     b'"nonce":"' + b'A' * 43 + b'","operator_root_digest":"sha256:' + b'2' * 64 + b'",'
     b'"purpose":"initial_bootstrap","recovery_root_key_id":"sha256:' + b'3' * 64 + b'","version":2}',
     '6b4303e8aca99ccb0b3895f31d7b3350dff40e78cb527ac10d3badd6b0a09408',
     'cA6O-GrF-vOWA-jMltTLtJkuqq7alIJ4MLLysAa2ep0'),
    ('root_authorization', b'{"challenge_id":"' + b'0' * 32 + b'","effect_digest":"sha256:'
     + b'4' * 64 + b'","version":1}',
     '23b69c6874da18ecb6ffa731dbbd2218b35d24896d44f750be55fe79737f916e',
     'CnP1gVslxxQlY_dIG54FSjs-kCyOF_lNcwZAnfUfS00'),
])
def test_fixed_root_proof_domains(kind, canonical, digest, challenge):
    tbs = w.decode(canonical)
    assert w.canonical(tbs) == canonical
    expected = r.expectation(kind, tbs)
    assert expected.digest == 'sha256:' + digest
    assert expected.challenge == challenge


def test_fixed_recovery_possession_derivation():
    root = {"kind": "webauthn", "version": 2, "root_key_id": "sha256:179c3cf6297356604c4e392e77047e0065bb3f72baa8d54b559af95a8953beeb"}
    recovery = {"version": 2, "recovery_id": "rec-1", "issued_at": w.ts(NOW),
                "expires_at": "2026-01-02T03:14:05.000000Z", "reason": "rotation",
                "expected_state_revision": 9, "expected_security_digest": "sha256:" + "5" * 64,
                "replacement_operator_root": root}
    tbs = r.replacement_possession(recovery)
    assert tbs["recovery_object_digest"] == "sha256:346669a912f214f6163d1e6f1a79d1d40641ce47ae3244b7b1ff5ea7deee7e7f"
    expected = r.expectation("bootstrap_possession", tbs)
    assert expected.digest == "sha256:1cd36e76ec6afd74f838e9c3eec91e055d0936093db7615a1024a49b22d70a5e"
    assert expected.challenge == "5u_e_gqbafgWO6iiUYEec0qBjCO2YxC_2WuMsqk4h10"


def _root(key, kind):
    point = key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    row = {"version": 2, "kind": kind, "algorithm": "ES256", "not_before": w.ts(NOW), "not_after": None}
    if kind == "webauthn":
        cose = bytes.fromhex("a5010203262001215820") + point[1:33] + bytes.fromhex("225820") + point[33:]
        row.update(credential_id=r.b64(b"throwaway"), cose_public_key=r.b64(cose), rp_id="auth.example.invalid",
                   origins=["https://auth.example.invalid"])
    else:
        tag = b"t" * 32
        row.update(credential_id=r.enclave_credential_id(point, tag), public_key_x963=r.b64(point),
                   keychain_application_tag=r.b64(tag), access_policy="private_key_usage+user_presence")
    return {**row, "root_key_id": r.descriptor_id(row)}


def _proof(root, expected):
    return {"version": 2, "domain_map_version": 1, "kind": root["kind"], "root_key_id": root["root_key_id"],
            "object_kind": expected.kind, "object_digest": expected.digest, "credential_id": root["credential_id"]}


def _assertion(root, expected, *, flags=5, client_update=None, rp=None, trailing=b""):
    client = {"type": "webauthn.get", "challenge": expected.challenge, "origin": root["origins"][0]}
    client.update(client_update or {})
    raw = w.canonical(client)
    auth = hashlib.sha256((rp or root["rp_id"]).encode()).digest() + bytes([flags]) + (13).to_bytes(4, "big") + trailing
    return {"client_data_json": r.b64(raw), "authenticator_data": r.b64(auth)}, auth + hashlib.sha256(raw).digest()


@pytest.mark.parametrize("kind", ["webauthn", "secure_enclave"])
def test_strict_der_accepts_both_valid_s_encodings(kind):
    key = ec.generate_private_key(ec.SECP256R1())
    root = _root(key, kind)
    tbs = {"revision": 1}
    expected = r.expectation("policy", tbs)
    proof, message = _proof(root, expected), expected.message
    if kind == "webauthn":
        assertion, message = _assertion(root, expected)
        proof.update(assertion)
    rr, ss = utils.decode_dss_signature(key.sign(message, ec.ECDSA(hashes.SHA256())))
    order = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
    low, high = sorted((ss, order - ss))
    assert low < order // 2 < high
    for scalar in (low, high):
        valid = {**proof, "signature": r.b64(utils.encode_dss_signature(rr, scalar))}
        presence = r.verify_root_proof(root, "policy", tbs, valid, NOW)
        assert (presence.verification_kind, presence.counter) == (kind, 13 if kind == "webauthn" else None)
        assert presence.proof_digest == w.sha(w.canonical(valid))
    invalid = (utils.encode_dss_signature(rr, 0), utils.encode_dss_signature(rr, order),
               b"\x30\x07\x02\x02\x00\x01\x02\x01\x01", b"\x30\x06\x02\x01\xff\x02\x01\x01",
               utils.encode_dss_signature(rr, low) + b"\x00")
    for sig in invalid:
        with pytest.raises(w.AuthorityRefusal, match="^invalid_signature$"):
            r.verify_root_proof(root, "policy", tbs, {**proof, "signature": r.b64(sig)}, NOW)


@pytest.mark.parametrize(('mutation', 'code'), [
    ({"flags": 1}, "user_verification_required"), ({"flags": 4}, "user_presence_required"),
    ({"flags": 0x85}, "invalid_root_proof"), ({"flags": 0x15}, "invalid_root_proof"),
    ({"rp": "fake.example.invalid"}, "wrong_rp_id"), ({"trailing": b"\x00"}, "invalid_root_proof"),
    ({"client_update": {"origin": "https://fake.example.invalid"}}, "wrong_origin"),
    ({"client_update": {"type": "webauthn.create"}}, "wrong_object_kind"),
    ({"client_update": {"crossOrigin": True}}, "cross_origin"),
    ({"client_update": {"crossOrigin": 0}}, "cross_origin"),
    ({"client_update": {"challenge": "copy"}}, "wrong_challenge"),
    ({"client_update": {"unrecognized": 1}}, "invalid_root_proof"),
])
def test_authenticator_signature_does_not_override_closed_assertion_semantics(mutation, code):
    key = ec.generate_private_key(ec.SECP256R1())
    root = _root(key, "webauthn")
    tbs = {"revision": 1}
    expected = r.expectation("policy", tbs)
    assertion, signed = _assertion(root, expected, **mutation)
    proof = {**_proof(root, expected), **assertion, "signature": r.b64(key.sign(signed, ec.ECDSA(hashes.SHA256())))}
    with pytest.raises(w.AuthorityRefusal, match=f"^{code}$"):
        r.verify_root_proof(root, "policy", tbs, proof, NOW)


@pytest.mark.parametrize("invalid", ["A", "AB", "AA=", "A+", "AA\n", "A" * 1370])
def test_variable_binary_decoding_rejects_noncanonical_or_oversize_input(invalid):
    with pytest.raises(w.AuthorityRefusal, match="^invalid_schema$"):
        r.bounded_binary(invalid, 1, 1024)


def test_enrollment_is_bound_to_the_one_offline_ceremony_and_es256_cose():
    root = _root(ec.generate_private_key(ec.SECP256R1()), "webauthn")
    adapter = r.WebAuthnBrowserAdapter(relying_party=root["rp_id"], origins=root["origins"], now=NOW)
    options = adapter.creation_options()
    assert options["authenticatorSelection"] == {"residentKey": "required", "userVerification": "required"}
    assert options["attestation"] == "none" and options["pubKeyCredParams"] == [{"type": "public-key", "alg": -7}]
    client = w.canonical({"type": "webauthn.create", "challenge": options["challenge"], "origin": root["origins"][0]})
    credential = b"throwaway"
    data = (hashlib.sha256(root["rp_id"].encode()).digest() + b"\x45" + b"\0" * 20
            + len(credential).to_bytes(2, "big") + credential + r.bounded_binary(root["cose_public_key"], 1, 1024))
    attestation = b"\xa3\x63fmt\x64none\x67attStmt\xa0\x68authData\x58" + bytes([len(data)]) + data
    response = {"credential_id": r.b64(credential), "client_data_json": r.b64(client),
                "attestation_object": r.b64(attestation)}
    assert adapter.finish_enrollment(response, now=NOW, not_after=None) == root
    with pytest.raises(w.AuthorityRefusal, match="^challenge_consumed$"):
        adapter.finish_enrollment(response, now=NOW, not_after=None)
    other = r.WebAuthnBrowserAdapter(relying_party=root["rp_id"], origins=root["origins"], now=NOW)
    with pytest.raises(w.AuthorityRefusal, match="^wrong_challenge$"):
        other.finish_enrollment(response, now=NOW, not_after=None)
