"""Web Push message encryption (RFC 8291 ``aes128gcm``) and VAPID (RFC 8292) with ``cryptography``.

```
ua_public, auth (from the browser)      as key pair + salt (new per message)
        \\                                  /
         ecdh(as_private, ua_public) -> HMAC(auth) -> IKM -> HMAC(salt) -> CEK, NONCE
                                                              |
  body = salt | rs=4096 | idlen=65 | as_public | AES-128-GCM(CEK, NONCE, plaintext | 0x02)
```
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import struct
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

RECORD_SIZE = 4096
# one record: header 86 + plaintext + delimiter 1 + tag 16 must fit the record size
MAX_PLAINTEXT = RECORD_SIZE - 86 - 17
JWT_LIFETIME = 12 * 3600  # RFC 8292: at most 24 hours
_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def unb64url(text: str) -> bytes:
    """Decode unpadded (or padded) base64url; ValueError for any other alphabet."""
    stripped = text.rstrip("=")
    if not stripped or any(c not in _ALPHABET for c in stripped) or len(stripped) % 4 == 1:
        raise ValueError("not base64url")
    return base64.urlsafe_b64decode(stripped + "=" * (-len(stripped) % 4))


def public_point(key: ec.EllipticCurvePrivateKey | ec.EllipticCurvePublicKey) -> bytes:
    public = key.public_key() if isinstance(key, ec.EllipticCurvePrivateKey) else key
    return public.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)


def load_point(raw: bytes) -> ec.EllipticCurvePublicKey:
    """A P-256 uncompressed point (65 bytes, 0x04 first); ValueError when it is not on the curve."""
    if len(raw) != 65 or raw[0] != 4:
        raise ValueError("not an uncompressed P-256 point")
    return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), raw)


def _hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def encrypt(
    plaintext: bytes, ua_public: bytes, auth_secret: bytes, *,
    as_private: ec.EllipticCurvePrivateKey | None = None, salt: bytes | None = None,
) -> bytes:
    """One ``aes128gcm`` body for one subscription. ``as_private`` and ``salt`` are fixed only by tests."""
    if len(plaintext) > MAX_PLAINTEXT:
        raise ValueError("push payload is too large")
    if len(auth_secret) != 16:
        raise ValueError("auth secret must be 16 bytes")
    as_private = as_private or ec.generate_private_key(ec.SECP256R1())
    salt = salt if salt is not None else os.urandom(16)
    as_public = public_point(as_private)
    ecdh_secret = as_private.exchange(ec.ECDH(), load_point(ua_public))
    prk_key = _hmac(auth_secret, ecdh_secret)
    ikm = _hmac(prk_key, b"WebPush: info\x00" + ua_public + as_public + b"\x01")
    prk = _hmac(salt, ikm)
    cek = _hmac(prk, b"Content-Encoding: aes128gcm\x00\x01")[:16]
    nonce = _hmac(prk, b"Content-Encoding: nonce\x00\x01")[:12]
    header = salt + struct.pack("!IB", RECORD_SIZE, len(as_public)) + as_public
    return header + AESGCM(cek).encrypt(nonce, plaintext + b"\x02", None)


def vapid_authorization(
    endpoint: str, private_key: ec.EllipticCurvePrivateKey, subject: str, now: int,
) -> str:
    """The ``Authorization`` header value: ``vapid t=<ES256 JWT>, k=<public key>``."""
    parts = urlsplit(endpoint)
    audience = f"{parts.scheme}://{parts.netloc}"
    header = b64url(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    claims = b64url(json.dumps(
        {"aud": audience, "exp": now + JWT_LIFETIME, "sub": subject}, separators=(",", ":"),
    ).encode())
    signing_input = f"{header}.{claims}".encode("ascii")
    r, s = decode_dss_signature(private_key.sign(signing_input, ec.ECDSA(SHA256())))
    signature = b64url(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
    return f"vapid t={header}.{claims}.{signature}, k={b64url(public_point(private_key))}"
