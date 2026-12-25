"""Opt-in Secure Enclave enroll and sign smoke test (operator GUI login only)."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta

import pytest

from zeta.authority import root_authorization as r
from zeta.authority import wire as w
from zeta.authority._mac_secure_enclave import MacSecureEnclaveRootAdapter

pytestmark = [
    pytest.mark.platform,
    pytest.mark.skipif(
        os.environ.get("ZETA_SE_SMOKE") != "1",
        reason="opt-in Secure Enclave smoke test; set ZETA_SE_SMOKE=1 at a Mac GUI login",
    ),
    pytest.mark.skipif(sys.platform != "darwin", reason="macOS Secure Enclave only"),
]


def test_mac_secure_enclave_enroll_sign_and_verify() -> None:
    now = datetime.now(UTC)
    adapter = MacSecureEnclaveRootAdapter()
    descriptor = adapter.enroll(not_before=w.ts(now), not_after=w.ts(now + timedelta(days=1)))
    tbs = {"version": 1, "smoke": "mac_secure_enclave"}
    expected = r.expectation("policy", tbs)
    proof = adapter.sign(descriptor, expected)
    presence = r.verify_root_proof(descriptor, "policy", tbs, proof, datetime.now(UTC))
    assert presence.root_key_id == descriptor["root_key_id"]
    assert presence.verification_kind == "secure_enclave"
    assert presence.object_digest == expected.digest
