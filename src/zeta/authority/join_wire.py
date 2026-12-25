"""Pure device-join wire: invite and message codecs, HMACs, pairing code, and deterministic ids."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import re

from ..relay.address import SLUG, valid_address
from ..relay.credential import CredentialError, validate_origin
from . import root_authorization as r
from . import wire as w
from .issuance import MAX_CERT_BYTES, MAX_POLICY_BYTES

INVITE_PREFIX = "zeta-invite-1."
MAX_INVITE_BYTES = 2048

TITLE_CSR = "zeta.mesh.join.csr.v1"
TITLE_POLICY = "zeta.mesh.join.policy.v1"
TITLE_CERTIFICATE = "zeta.mesh.join.certificate.v1"
TITLE_REFUSAL = "zeta.mesh.join.refusal.v1"

MAX_CSR_BYTES = 1024
MAX_POLICY_MSG_BYTES = 64 << 10
MAX_CERT_MSG_BYTES = 40 << 10
MAX_REFUSAL_BYTES = 512

REFUSAL_REASONS = frozenset({"operator_declined", "key_revoked", "rule_refused", "expired", "policy_changed"})
_INVITE_ID_RE = re.compile(r"[0-9a-f]{32}")
RELAY_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{43}")
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

_DOMAIN_CSR_MAC = b"zeta.mesh.join-csr.v1\0"
_DOMAIN_PAIRING = b"zeta.mesh.join-pairing.v1\0"
_DOMAIN_REPLY_MAC = b"zeta.mesh.join-reply.v1\0"
_DOMAIN_REFUSAL_MAC = b"zeta.mesh.join-refusal.v1\0"

_DOMAIN_DEVICE_SESSION = b"zeta.mesh.join-relay-session.v1\0"
_DOMAIN_AUTHORITY_SESSION = b"zeta.mesh.authority-relay-session.v1\0"
_DOMAIN_CSR_ID = b"zeta.mesh.join-csr-id.v1\0"
_DOMAIN_POLICY_ID = b"zeta.mesh.join-policy-id.v1\0"
_DOMAIN_CERT_ID = b"zeta.mesh.join-cert-id.v1\0"
_DOMAIN_REFUSAL_ID = b"zeta.mesh.join-refusal-id.v1\0"


def _hex32(domain: bytes, *parts: str) -> str:
    data = domain + b"".join(part.encode("ascii") for part in parts)
    return w.sha(data)[7:39]


def device_relay_session_id(key_id: str) -> str:
    w.digest(key_id)
    return _hex32(_DOMAIN_DEVICE_SESSION, key_id)


def authority_relay_session_id(operator_root_key_id: str) -> str:
    w.digest(operator_root_key_id)
    return _hex32(_DOMAIN_AUTHORITY_SESSION, operator_root_key_id)


def csr_message_id(invite_id: str, subject_key_id: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    w.digest(subject_key_id)
    return _hex32(_DOMAIN_CSR_ID, invite_id, subject_key_id)


def policy_message_id(invite_id: str, policy_digest: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    w.digest(policy_digest)
    return _hex32(_DOMAIN_POLICY_ID, invite_id, policy_digest)


def certificate_message_id(invite_id: str, certificate_id: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    w.digest(certificate_id)
    return _hex32(_DOMAIN_CERT_ID, invite_id, certificate_id)


def refusal_message_id(invite_id: str) -> str:
    w.require(type(invite_id) is str and _INVITE_ID_RE.fullmatch(invite_id) is not None)
    return _hex32(_DOMAIN_REFUSAL_ID, invite_id)


def _hmac_b64(secret_key: bytes, domain: bytes, obj: dict) -> str:
    digest = hmac.new(secret_key, domain + w.canonical(obj), hashlib.sha256).digest()
    return r.b64(digest)


def compute_csr_mac(
    secret_key: bytes,
    *,
    invite_id: str,
    device_id: str,
    project_id: str,
    device_public_key: str,
    sender_address: str,
    renew: bool,
) -> str:
    return _hmac_b64(
        secret_key,
        _DOMAIN_CSR_MAC,
        {
            "invite_id": invite_id,
            "device_id": device_id,
            "project_id": project_id,
            "device_public_key": device_public_key,
            "sender_address": sender_address,
            "renew": renew,
        },
    )


def compute_pairing_code(
    secret_key: bytes,
    *,
    invite_id: str,
    device_id: str,
    device_public_key: str,
    sender_address: str,
) -> str:
    digest = hmac.new(
        secret_key,
        _DOMAIN_PAIRING
        + w.canonical({
            "invite_id": invite_id,
            "device_id": device_id,
            "device_public_key": device_public_key,
            "sender_address": sender_address,
        }),
        hashlib.sha256,
    ).digest()
    # First 60 bits as 12 Crockford base32 characters, formatted XXXX-XXXX-XXXX.
    bits = int.from_bytes(digest[:8], "big") >> 4
    chars = "".join(_CROCKFORD[(bits >> (5 * i)) & 0x1F] for i in range(11, -1, -1))
    return f"{chars[0:4]}-{chars[4:8]}-{chars[8:12]}"


def compute_reply_mac(secret_key: bytes, body_without_mac: dict) -> str:
    return _hmac_b64(secret_key, _DOMAIN_REPLY_MAC, body_without_mac)


def compute_refusal_mac(secret_key: bytes, body_without_mac: dict) -> str:
    return _hmac_b64(secret_key, _DOMAIN_REFUSAL_MAC, body_without_mac)


def _validate_invite_payload(data: object) -> dict:
    row = w.exact(
        data,
        "v invite_id secret expires_at relay_origin relay_token device_id project_id "
        "authority_address operator_root_key_id recovery_root_key_id "
        "policy_id policy_revision policy_digest",
    )
    w.require(w.integer(row["v"]) == 1)
    w.require(type(row["invite_id"]) is str and _INVITE_ID_RE.fullmatch(row["invite_id"]) is not None)
    w.binary(row["secret"], 32)
    w.timestamp(row["expires_at"])
    try:
        validate_origin(row["relay_origin"])
    except CredentialError:
        raise w.AuthorityRefusal("invalid_schema") from None
    token = row["relay_token"]
    if token is not None:
        w.require(type(token) is str and RELAY_TOKEN_RE.fullmatch(token) is not None)
    w.require(type(row["device_id"]) is str and SLUG.fullmatch(row["device_id"]) is not None)
    w.device(row["device_id"])
    w.project(row["project_id"])
    w.require(type(row["authority_address"]) is str and valid_address(row["authority_address"]))
    op_id = w.digest(row["operator_root_key_id"])
    rec_id = w.digest(row["recovery_root_key_id"])
    w.require(op_id != rec_id)
    w.oid(row["policy_id"])
    w.integer(row["policy_revision"], 1)
    w.digest(row["policy_digest"])
    return row


def encode_invite(payload: dict) -> str:
    validated = _validate_invite_payload(w.decode(payload))
    encoded = INVITE_PREFIX + r.b64(w.canonical(validated))
    w.require(len(encoded.encode("ascii")) <= MAX_INVITE_BYTES, "invite_too_large")
    return encoded


def decode_invite(text: str) -> dict:
    w.require(type(text) is str)
    try:
        raw_ascii = text.encode("ascii")
    except UnicodeEncodeError:
        raise w.AuthorityRefusal("invalid_schema") from None
    w.require(len(raw_ascii) <= MAX_INVITE_BYTES, "invite_too_large")
    w.require(text.startswith(INVITE_PREFIX))
    b64_part = text[len(INVITE_PREFIX):]
    w.require(bool(b64_part) and re.fullmatch(r"[A-Za-z0-9_-]+", b64_part) is not None)
    try:
        raw_json = base64.b64decode(b64_part + "=" * (-len(b64_part) % 4), altchars=b"-_", validate=True)
    except binascii.Error:
        raise w.AuthorityRefusal("invalid_schema") from None
    w.require(r.b64(raw_json) == b64_part)
    data = w.decode(raw_json)
    w.require(w.canonical(data) == raw_json)
    return _validate_invite_payload(data)


def encode_csr(
    secret_key: bytes,
    *,
    invite_id: str,
    device_id: str,
    project_id: str,
    device_public_key: str,
    sender_address: str,
    renew: bool,
) -> str:
    w.require(type(renew) is bool)
    mac = compute_csr_mac(
        secret_key,
        invite_id=invite_id,
        device_id=device_id,
        project_id=project_id,
        device_public_key=device_public_key,
        sender_address=sender_address,
        renew=renew,
    )
    body = {
        "v": 1,
        "invite_id": invite_id,
        "device_id": device_id,
        "project_id": project_id,
        "device_public_key": device_public_key,
        "renew": renew,
        "mac": mac,
    }
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_CSR_BYTES, "object_too_large")
    return raw.decode("ascii")


def decode_csr(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_CSR_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id device_id project_id device_public_key renew mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    w.require(type(body["device_id"]) is str and SLUG.fullmatch(body["device_id"]) is not None)
    w.device(body["device_id"])
    w.project(body["project_id"])
    w.binary(body["device_public_key"], 32)
    w.require(type(body["renew"]) is bool)
    w.binary(body["mac"], 32)
    return body


def encode_policy_reply(secret_key: bytes, *, invite_id: str, rooted_policy: dict) -> str:
    policy_obj = r.rooted_object("policy", rooted_policy)
    w.require(len(w.canonical(policy_obj)) <= MAX_POLICY_BYTES, "policy_too_large_for_relay")
    without_mac = {"v": 1, "invite_id": invite_id, "policy": policy_obj}
    body = {**without_mac, "mac": compute_reply_mac(secret_key, without_mac)}
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_POLICY_MSG_BYTES, "object_too_large")
    return raw.decode("utf-8")


def decode_policy_reply(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_POLICY_MSG_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id policy mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    policy_obj = r.rooted_object("policy", body["policy"])
    w.require(len(w.canonical(policy_obj)) <= MAX_POLICY_BYTES, "object_too_large")
    w.binary(body["mac"], 32)
    return body


def encode_certificate_reply(
    secret_key: bytes,
    *,
    invite_id: str,
    operator_root: dict,
    recovery_root: dict,
    certificate: dict,
    status_recipient: str,
) -> str:
    op = r.descriptor(operator_root)
    w.root(recovery_root, "recovery_root")
    cert = r.rooted_object("certificate", certificate)
    w.require(len(w.canonical(cert)) <= MAX_CERT_BYTES, "object_too_large")
    w.require(type(status_recipient) is str and valid_address(status_recipient))
    without_mac = {
        "v": 1,
        "invite_id": invite_id,
        "operator_root": op,
        "recovery_root": recovery_root,
        "certificate": cert,
        "status_recipient": status_recipient,
    }
    body = {**without_mac, "mac": compute_reply_mac(secret_key, without_mac)}
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_CERT_MSG_BYTES, "object_too_large")
    return raw.decode("utf-8")


def decode_certificate_reply(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_CERT_MSG_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id operator_root recovery_root certificate status_recipient mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    r.descriptor(body["operator_root"])
    w.root(body["recovery_root"], "recovery_root")
    cert = r.rooted_object("certificate", body["certificate"])
    w.require(len(w.canonical(cert)) <= MAX_CERT_BYTES, "object_too_large")
    w.require(type(body["status_recipient"]) is str and valid_address(body["status_recipient"]))
    w.binary(body["mac"], 32)
    return body


def encode_refusal_reply(secret_key: bytes, *, invite_id: str, reason: str) -> str:
    w.enum(reason, REFUSAL_REASONS)
    without_mac = {"v": 1, "invite_id": invite_id, "reason": reason}
    body = {**without_mac, "mac": compute_refusal_mac(secret_key, without_mac)}
    raw = w.canonical(body)
    w.require(len(raw) <= MAX_REFUSAL_BYTES, "object_too_large")
    return raw.decode("ascii")


def decode_refusal_reply(raw_text: str) -> dict:
    raw = raw_text.encode("utf-8")
    w.require(len(raw) <= MAX_REFUSAL_BYTES, "object_too_large")
    body = w.exact(w.decode(raw), "v invite_id reason mac")
    w.require(w.canonical(body) == raw)
    w.require(w.integer(body["v"]) == 1)
    w.require(type(body["invite_id"]) is str and _INVITE_ID_RE.fullmatch(body["invite_id"]) is not None)
    w.enum(body["reason"], REFUSAL_REASONS)
    w.binary(body["mac"], 32)
    return body
