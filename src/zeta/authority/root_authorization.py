"""Closed ES256 operator-root descriptors and proof verification.

Only public material enters descriptors. Verification returns evidence, never an
assertion; the authority transaction owns the counter and commit decision.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import ipaddress
from dataclasses import dataclass
from datetime import datetime, timedelta
from hmac import compare_digest
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

from . import wire as w

ROOT_OBJECT_DOMAINS_V1 = {
    "policy": b"zeta.mesh.policy.v1\0",
    "certificate": b"zeta.mesh.certificate.v1\0",
    "bootstrap_possession": b"zeta.mesh.bootstrap-possession.v2\0",
    "root_authorization": b"zeta.mesh.root-authorization.v2\0",
}
_P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
# RFC 8949 deterministic order and RFC 9052 EC2 coordinates. No optional
# COSE labels, alternative encodings, algorithms, curves, or compressed keys.
_COSE_PREFIX = bytes.fromhex("a5010203262001215820")
_COSE_Y = bytes.fromhex("225820")
_COMMON = "version kind root_key_id credential_id algorithm not_before not_after"
_PROOF = "version domain_map_version kind root_key_id object_kind object_digest credential_id signature"


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def bounded_binary(value: object, minimum: int, maximum: int) -> bytes:
    w.require(type(value) is str and (minimum * 8 + 5) // 6 <= len(value) <= (maximum * 8 + 5) // 6)
    w.pattern(value, r"[A-Za-z0-9_-]+")
    try:
        raw = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error):
        raise w.AuthorityRefusal("invalid_schema") from None
    w.require(minimum <= len(raw) <= maximum and b64(raw) == value)
    return raw


def rp_id(value: object) -> str:
    w.require(type(value) is str and 3 <= len(value) <= 253)
    labels = value.split(".")
    w.require(len(labels) >= 2 and not labels[-1].isdigit())
    for label in labels:
        w.pattern(label, r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return value
    raise w.AuthorityRefusal("invalid_schema")


def _origin(value: object, rp: str) -> str:
    w.require(type(value) is str and len(value) <= 263 and value.isascii())
    try:
        parsed = urlsplit(value)
        host = rp_id(parsed.hostname)
        suffix = "" if parsed.port is None else f":{parsed.port}"
        w.require(parsed.port not in (0, 443) and value == f"https://{host}{suffix}")
        w.require(host == rp or host.endswith("." + rp))
    except ValueError:
        raise w.AuthorityRefusal("invalid_schema") from None
    return value


def _public(point: bytes) -> ec.EllipticCurvePublicKey:
    w.require(len(point) == 65 and point[0] == 4)
    try:
        return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), point)
    except ValueError:
        raise w.AuthorityRefusal("invalid_schema") from None


def _cose(raw: bytes) -> ec.EllipticCurvePublicKey:
    x = len(_COSE_PREFIX)
    y = x + 32 + len(_COSE_Y)
    w.require(len(raw) == y + 32 and raw.startswith(_COSE_PREFIX) and raw[x + 32:y] == _COSE_Y)
    return _public(b"\x04" + raw[x:x + 32] + raw[y:])


def descriptor_id(tbs: dict) -> str:
    return w.sha(b"zeta.mesh.operator-root.v2\0" + w.canonical(tbs))


def enclave_credential_id(point: bytes, tag: bytes) -> str:
    return w.sha(point + tag)


def descriptor(value: object) -> dict:
    """Decode a descriptor, with no network or platform access."""
    try:
        if type(value) is bytes:
            w.require(len(value) <= 4096)
            row = w.decode(value)
            w.require(w.canonical(row) == value)
        else:
            w.require(type(value) is dict)
            row = value
        kind = w.enum(row.get("kind"), {"webauthn", "secure_enclave"})
        if kind == "webauthn":
            w.exact(row, _COMMON + " cose_public_key rp_id origins")
            bounded_binary(row["credential_id"], 1, 1024)
            _cose(bounded_binary(row["cose_public_key"], 1, 1024))
            rp = rp_id(row["rp_id"])
            w.sequence(row["origins"], lambda value: _origin(value, rp), 4, minimum=1)
        else:
            w.exact(row, _COMMON + " public_key_x963 keychain_application_tag access_policy")
            point = w.binary(row["public_key_x963"], 65)
            _public(point)
            tag = w.binary(row["keychain_application_tag"], 32)
            w.require(row["access_policy"] == "private_key_usage+user_presence")
            w.require(row["credential_id"] == enclave_credential_id(point, tag))
        w.require(w.integer(row["version"]) == 2 and row["algorithm"] == "ES256")
        bounds = w.interval(row["not_before"], row["not_after"])
        if bounds[1] is not None:
            w.duration(bounds, timedelta(days=366))
        w.require(len(w.canonical(row)) <= (4096 if kind == "webauthn" else 2048))
        w.require(row["root_key_id"] == descriptor_id({k: v for k, v in row.items() if k != "root_key_id"}))
        return row
    except w.AuthorityRefusal:
        raise w.AuthorityRefusal("invalid_root_descriptor") from None


@dataclass(frozen=True, slots=True)
class RootProofExpectation:
    kind: str
    digest: str
    message: bytes

    @property
    def challenge(self) -> str:
        return b64(hashlib.sha256(self.message).digest())


def expectation(kind: str, tbs: dict) -> RootProofExpectation:
    w.require(type(kind) is str and kind in ROOT_OBJECT_DOMAINS_V1, "wrong_object_kind")
    prefix = kind.encode("ascii") + b"\0"
    digest = w.sha(b"zeta.mesh.root-object.v2\0" + prefix + ROOT_OBJECT_DOMAINS_V1[kind] + w.canonical(tbs))
    return RootProofExpectation(kind, digest, b"zeta.mesh.root-proof.v2\0" + prefix + digest.encode("ascii"))


def replacement_possession(tbs: dict) -> dict:
    replacement = tbs["replacement_operator_root"]
    root_id = descriptor_id({k: v for k, v in replacement.items() if k != "root_key_id"})
    w.require(root_id == replacement["root_key_id"], "wrong_root")
    return {
        "version": 2, "purpose": "recovery_replacement",
        "recovery_object_digest": w.sha(b"zeta.mesh.recovery.v2\0" + w.canonical(tbs)),
        "replacement_operator_root_digest": root_id,
    }


def _verify_es256(key: ec.EllipticCurvePublicKey, signature: bytes, data: bytes) -> None:
    # The library DER reader is strict; a canonical round trip additionally
    # pins minimal positive INTEGER encoding and forbids ignored bytes.
    try:
        r, s = utils.decode_dss_signature(signature)
        w.require(1 <= r < _P256_ORDER and 1 <= s < _P256_ORDER, "invalid_signature")
        w.require(utils.encode_dss_signature(r, s) == signature, "invalid_signature")
        key.verify(signature, data, ec.ECDSA(hashes.SHA256()))
    except (ValueError, InvalidSignature):
        raise w.AuthorityRefusal("invalid_signature") from None


def _client_data(root: dict, raw: bytes, ceremony: str, challenge: str) -> None:
    row = w.decode(raw)
    w.require(row.keys() in ({"type", "challenge", "origin"}, {"type", "challenge", "origin", "crossOrigin"}),
              "invalid_root_proof")
    w.require(row["type"] == ceremony, "wrong_object_kind")
    w.require(row["challenge"] == challenge, "wrong_challenge")
    w.require(row["origin"] in root["origins"], "wrong_origin")
    w.require(row.get("crossOrigin", False) is False, "cross_origin")


def _authenticator(root: dict, raw: bytes, *, attested: bool) -> int:
    w.require(len(raw) >= 37 and (attested or len(raw) == 37), "invalid_root_proof")
    w.require(compare_digest(raw[:32], hashlib.sha256(root["rp_id"].encode("ascii")).digest()), "wrong_rp_id")
    flags = raw[32]
    w.require(bool(flags & 1), "user_presence_required")
    w.require(bool(flags & 4), "user_verification_required")
    # Only UP, UV, BE, BS and (for creation) AT are allowed; no extensions.
    w.require(not flags & ~0x5D and bool(flags & 0x40) == attested
              and (not flags & 0x10 or flags & 0x08), "invalid_root_proof")
    return int.from_bytes(raw[33:37], "big")


@dataclass(frozen=True, slots=True)
class _VerifiedRootPresence:
    root_key_id: str
    object_kind: str
    object_digest: str
    credential_id: str
    verification_kind: str
    proof_digest: str
    counter: int | None
    user_present: bool = True
    user_verified: bool = True


class WebAuthnRootVerifier:
    @staticmethod
    def verify_object(root: dict, expected: RootProofExpectation, proof: dict, signature: bytes) -> int:
        client = bounded_binary(proof["client_data_json"], 1, 4096)
        auth = bounded_binary(proof["authenticator_data"], 37, 1024)
        _client_data(root, client, "webauthn.get", expected.challenge)
        counter = _authenticator(root, auth, attested=False)
        key = _cose(bounded_binary(root["cose_public_key"], 1, 1024))
        _verify_es256(key, signature, auth + hashlib.sha256(client).digest())
        return counter


def verify_root_proof(root: dict, kind: str, tbs: dict, proof: object, now: datetime) -> _VerifiedRootPresence:
    root = descriptor(root)
    lower, upper = w.interval(root["not_before"], root["not_after"])
    w.require(lower <= now and (upper is None or now < upper), "outside_validity")
    expected = expectation(kind, tbs)
    w.require(type(proof) is dict, "invalid_root_proof")
    w.require(type(proof.get("version")) is int and proof["version"] == 2
              and type(proof.get("domain_map_version")) is int and proof["domain_map_version"] == 1
              and proof.get("object_kind") == kind, "wrong_object_kind")
    verification_kind = root["kind"]
    w.require(proof.get("kind") == verification_kind and proof.get("root_key_id") == root["root_key_id"], "wrong_root")
    w.require(proof.get("object_digest") == expected.digest, "wrong_object_digest")
    w.require(proof.get("credential_id") == root["credential_id"], "wrong_credential")
    extra = " client_data_json authenticator_data" if verification_kind == "webauthn" else ""
    w.exact(proof, _PROOF + extra)
    signature = bounded_binary(proof["signature"], 1, 256)
    if verification_kind == "webauthn":
        counter = WebAuthnRootVerifier.verify_object(root, expected, proof, signature)
    else:
        point = w.binary(root["public_key_x963"], 65)
        _verify_es256(_public(point), signature, expected.message)
        counter = None
    return _VerifiedRootPresence(root["root_key_id"], kind, expected.digest, root["credential_id"],
                                 verification_kind, w.sha(w.canonical(proof)), counter)


def assertion_options(root: dict, expected: RootProofExpectation) -> dict:
    """Public browser options; the controller supplies no policy parameters."""
    w.require(root["kind"] == "webauthn", "wrong_root")
    return {
        "challenge": expected.challenge,
        "rpId": root["rp_id"],
        "allowCredentials": [{"type": "public-key", "id": root["credential_id"]}],
        "userVerification": "required",
    }


def _cbor_item(raw: bytes, offset: int, major: int) -> tuple[bytes, int]:
    """Read one deterministically encoded CBOR byte/text string."""
    w.require(offset < len(raw), "invalid_root_proof")
    first = raw[offset]
    count = first & 31
    offset += 1
    w.require(first >> 5 == major and count <= 25, "invalid_root_proof")
    if count >= 24:
        width = count - 23
        w.require(offset + width <= len(raw), "invalid_root_proof")
        count = int.from_bytes(raw[offset:offset + width], "big")
        w.require(count >= (24 if width == 1 else 256), "invalid_root_proof")
        offset += width
    end = offset + count
    w.require(end <= len(raw), "invalid_root_proof")
    return raw[offset:end], end


def _attestation_authenticator_data(raw: bytes) -> bytes:
    # The WebAuthn attestation object is a three-member CBOR map. Accept the
    # three fields in any map order (browser serialization is not signed);
    # duplicate fields and any attestation statement other than {} fail.
    w.require(raw.startswith(b"\xa3"), "invalid_root_proof")
    seen = set()
    auth = b""
    offset = 1
    for _ in range(3):
        key, offset = _cbor_item(raw, offset, 3)
        w.require(key not in seen, "invalid_root_proof")
        seen.add(key)
        if key == b"fmt":
            fmt, offset = _cbor_item(raw, offset, 3)
            w.require(fmt == b"none", "invalid_root_proof")
        elif key == b"authData":
            auth, offset = _cbor_item(raw, offset, 2)
            w.require(55 <= len(auth) <= 2048, "invalid_root_proof")
        elif key == b"attStmt":
            w.require(raw[offset:offset + 1] == b"\xa0", "invalid_root_proof")
            offset += 1
        else:
            raise w.AuthorityRefusal("invalid_root_proof")
    w.require(offset == len(raw), "invalid_root_proof")
    return auth


class WebAuthnBrowserAdapter:
    """One explicit offline enrollment ceremony; no browser is launched here."""

    def __init__(self, *, relying_party: str, origins: list[str], now: datetime):
        import secrets

        self._rp = rp_id(relying_party)
        w.sequence(origins, lambda value: _origin(value, self._rp), 4, minimum=1)
        self._origins = tuple(origins)
        self._challenge = b64(secrets.token_bytes(32))
        self._handle = b64(secrets.token_bytes(32))
        self._issued_at = now
        self._spent = False

    def creation_options(self) -> dict:
        w.require(not self._spent, "challenge_consumed")
        return {
            "challenge": self._challenge,
            "rp": {"id": self._rp, "name": "zeta"},
            "user": {"id": self._handle, "name": "zeta operator", "displayName": "zeta operator"},
            "pubKeyCredParams": [{"type": "public-key", "alg": -7}],
            "authenticatorSelection": {"residentKey": "required", "userVerification": "required"},
            "attestation": "none",
        }

    def finish_enrollment(self, response: dict, *, now: datetime, not_after: str | None) -> dict:
        w.require(not self._spent, "challenge_consumed")
        self._spent = True
        w.require(timedelta(0) <= now - self._issued_at < timedelta(minutes=5), "challenge_expired")
        w.exact(response, "credential_id client_data_json attestation_object")
        credential = bounded_binary(response["credential_id"], 1, 1024)
        client = bounded_binary(response["client_data_json"], 1, 4096)
        row = {"version": 2, "kind": "webauthn", "rp_id": self._rp, "origins": list(self._origins),
               "algorithm": "ES256", "not_before": w.ts(now), "not_after": not_after}
        _client_data(row, client, "webauthn.create", self._challenge)
        auth = _attestation_authenticator_data(bounded_binary(response["attestation_object"], 1, 4096))
        _authenticator(row, auth, attested=True)
        size = int.from_bytes(auth[53:55], "big")
        w.require(size == len(credential) and compare_digest(auth[55:55 + size], credential), "wrong_credential")
        cose = auth[55 + size:]
        _cose(cose)
        row.update(credential_id=b64(credential), cose_public_key=b64(cose))
        return descriptor({**row, "root_key_id": descriptor_id(row)})


def root_row(root: dict, stamp: str) -> dict:
    return {"role": "operator_root", "key_id": root["root_key_id"], "descriptor": root,
            "not_before": root["not_before"], "not_after": root["not_after"],
            "status": "active", "installed_at": stamp, "retired_at": None, "counter": None}


def accept_proof(root_row: dict, kind: str, tbs: dict, proof: object, now: datetime) -> dict:
    presence = verify_root_proof(root_row["descriptor"], kind, tbs, proof, now)
    return accept_verified(root_row, presence)


def accept_verified(root_row: dict, presence: _VerifiedRootPresence) -> dict:
    w.require(root_row["key_id"] == presence.root_key_id, "wrong_root")
    counter = presence.counter
    previous = root_row["counter"]
    condition = None
    if counter:
        w.require(previous is None or counter > previous, "counter_replay")
        root_row["counter"] = counter
    elif counter == 0 and previous:
        condition = "counter_unavailable"
    return {"root_key_id": presence.root_key_id, "proof_digest": presence.proof_digest,
            "object_digest": presence.object_digest, "verification_kind": presence.verification_kind,
            "counter": counter, "condition": condition}


def rooted_object(kind: str, value) -> dict:
    limit = w._CAPS[kind]
    if isinstance(value, bytes):
        w.require(len(value) <= limit, "object_too_large")
    row = w.exact(w.decode(value), "tbs root_proof")
    w.require(len(w.canonical(row)) <= limit, "object_too_large")
    validate_tbs(kind, row["tbs"])
    return row


def validate_tbs(kind: str, tbs: dict) -> None:
    w.require(type(tbs) is dict and w.integer(tbs.get("version")) == 1)
    w._VALIDATORS[kind](tbs)


def recovery_bundle(value, recovery: dict, now: datetime) -> tuple[dict, dict, dict]:
    limit = 32 << 10
    if isinstance(value, bytes):
        w.require(len(value) <= limit, "object_too_large")
    bundle = w.exact(w.decode(value), "tbs signature replacement_root_possession")
    w.require(len(w.canonical(bundle)) <= limit, "object_too_large")
    tbs = w.exact(bundle["tbs"], "version recovery_id issued_at expires_at expected_state_revision "
                  "expected_security_digest replacement_operator_root reason")
    w.require(w.integer(tbs["version"]) == 2)
    w.oid(tbs["recovery_id"])
    w.integer(tbs["expected_state_revision"], 1)
    w.digest(tbs["expected_security_digest"])
    w.enum(tbs["reason"], {"compromise", "loss", "rotation"})
    bounds = w.interval(tbs["issued_at"], tbs["expires_at"])
    w.duration(bounds, timedelta(minutes=10))
    recovery_bounds = w.interval(recovery["not_before"], recovery["not_after"])
    w.within(bounds, recovery_bounds)
    w.require(bounds[1] is not None and bounds[0] <= now < bounds[1], "object_expired")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        Ed25519PublicKey.from_public_bytes(w.binary(recovery["public_key"], 32)).verify(
            w.binary(bundle["signature"], 64), b"zeta.mesh.recovery.v2\0" + w.canonical(tbs))
    except (ValueError, InvalidSignature):
        raise w.AuthorityRefusal("invalid_signature") from None
    new = root_row(descriptor(tbs["replacement_operator_root"]), w.ts(now))
    proof = accept_proof(new, "bootstrap_possession", replacement_possession(tbs),
                         bundle["replacement_root_possession"], now)
    return tbs, new, proof
