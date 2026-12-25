"""Tests for secrets/mesh-device-key, mesh/device.json, and FileDeviceSigner (slice-7B PR 2)."""

from __future__ import annotations

import json
import os
import stat
from datetime import timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from tests.test_authority_policy import NOW, make_trust
from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
from tests.test_mesh_status import GRANT, PROJECT, status_certificate
from zeta.authority import AuthorityRefusal
from zeta.authority import wire as w
from zeta.mesh_status import device_key
from zeta.storage_format import advance

pytestmark = pytest.mark.platform


def _epoch33_home(tmp_path: Path, name: str = "device") -> Path:
    home = tmp_path / name
    advance(home, expected_epoch=0, target_epoch=35)
    return home


def test_device_key_created_0600_single_link_o_excl_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _epoch33_home(tmp_path)
    open_flags: list[int] = []
    real_open = os.open

    def spy_open(path, flags, *args, **kwargs):
        if path == device_key.DEVICE_KEY_FILENAME:
            open_flags.append(flags)
        return real_open(path, flags, *args, **kwargs)

    # test-contract: seam observes O_EXCL creation flag on secrets/mesh-device-key.
    monkeypatch.setattr(device_key.os, "open", spy_open)

    first = device_key.ensure_device_key(home, "mini")
    assert any((f & os.O_CREAT) and (f & os.O_EXCL) and (f & os.O_NOFOLLOW) for f in open_flags)

    path = device_key.device_key_path(home)
    info = path.lstat()
    assert stat.S_ISREG(info.st_mode)
    assert stat.S_IMODE(info.st_mode) == 0o600
    assert info.st_nlink == 1
    assert stat.S_IMODE(path.parent.lstat().st_mode) == 0o700

    # Rerun without renew reuses the exact same current key.
    second = device_key.ensure_device_key(home, "mini")
    assert second == first

    # Different device_id is refused.
    with pytest.raises(AuthorityRefusal, match="^device_key_mismatch$"):
        device_key.ensure_device_key(home, "other-device")


@pytest.mark.parametrize("case", ["mode_0644", "hardlink", "symlink", "dir_mode_0755", "corrupt_json"])
def test_unsafe_device_key_refused_and_never_repaired(tmp_path: Path, case: str) -> None:
    home = _epoch33_home(tmp_path)
    first = device_key.ensure_device_key(home, "mini")
    path = device_key.device_key_path(home)
    original_bytes = path.read_bytes()

    if case == "mode_0644":
        path.chmod(0o644)
    elif case == "hardlink":
        os.link(path, tmp_path / "hardlink-copy")
    elif case == "symlink":
        target = tmp_path / "target-key"
        target.write_bytes(original_bytes)
        target.chmod(0o600)
        path.unlink()
        path.symlink_to(target)
    elif case == "dir_mode_0755":
        path.parent.chmod(0o755)
    elif case == "corrupt_json":
        path.write_bytes(b"{not json")
        path.chmod(0o600)

    with pytest.raises(AuthorityRefusal, match="^device_key_unavailable$"):
        device_key.ensure_device_key(home, "mini")

    signer = device_key.FileDeviceSigner(home, device_id="mini", key_id=first.key_id)
    assert not signer.healthy()
    with pytest.raises(AuthorityRefusal, match="^device_key_unavailable$"):
        signer.sign(b"payload")

    # Unsafe file was never repaired.
    if case == "mode_0644":
        assert stat.S_IMODE(path.lstat().st_mode) == 0o644
    elif case == "hardlink":
        assert path.lstat().st_nlink == 2
    elif case == "symlink":
        assert path.is_symlink()
    elif case == "dir_mode_0755":
        assert stat.S_IMODE(path.parent.lstat().st_mode) == 0o755
    elif case == "corrupt_json":
        assert path.read_bytes() == b"{not json"


def test_renew_crash_between_cert_install_and_device_json_keeps_matching_key(tmp_path: Path) -> None:
    trust = make_trust(tmp_path / "device", epoch=35)
    op_key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(trust, op_key, kind="secure_enclave")
    grant = GRANT | {"machines": ["mini"]}
    succ_tbs = trust.successor(grants=[grant])
    trust.policy.activate_policy(
        {"tbs": succ_tbs, "root_proof": prove(op_key, descriptor, "policy", succ_tbs)},
        trust.policy.inspect().state_revision,
    )

    # Initial join: current key + cert1 + device.json pointing to cert1.
    key1 = device_key.ensure_device_key(trust.home, "mini", renew=False)
    cert1_tbs = status_certificate(
        trust,
        subject_key_id=key1.key_id,
        subject_public_key=key1.public_key,
        issuer_root_key_id=descriptor["root_key_id"],
        target_ceiling={"device_ids": ["mini"], "project_ids": [PROJECT]},
    )["tbs"]
    cert1_id = trust.install({"tbs": cert1_tbs, "root_proof": prove(op_key, descriptor, "certificate", cert1_tbs)})
    device_key.write_device_config(trust.home, {
        "version": 1,
        "device_id": "mini",
        "project_id": PROJECT,
        "certificate_id": cert1_id,
        "status_recipient": f"front/{PROJECT}/door",
        "authority_address": "laptop/mesh/authority",
    })

    # Renew creates a pending key (and reuses it on rerun).
    key2 = device_key.ensure_device_key(trust.home, "mini", renew=True)
    assert key2 != key1
    assert device_key.ensure_device_key(trust.home, "mini", renew=True) == key2

    # Install cert2, then simulate crash BEFORE updating mesh/device.json.
    cert2_tbs = status_certificate(
        trust,
        subject_key_id=key2.key_id,
        subject_public_key=key2.public_key,
        issuer_root_key_id=descriptor["root_key_id"],
        target_ceiling={"device_ids": ["mini"], "project_ids": [PROJECT]},
        not_after=w.ts(NOW + timedelta(days=10)),
    )["tbs"]
    cert2_id = trust.install({"tbs": cert2_tbs, "root_proof": prove(op_key, descriptor, "certificate", cert2_tbs)})

    # Crash window A: cert2 installed, device.json still points to cert1 -> signer picks current (key1).
    cfg_a, signer_a = device_key.configured_device_signer(trust.home, 35)
    assert cfg_a is not None and cfg_a["certificate_id"] == cert1_id
    assert signer_a is not None and signer_a.key_id == key1.key_id and signer_a.healthy()
    sig_a = signer_a.sign(b"status-a")
    w.verify_ed25519(w.binary(key1.public_key, 32), sig_a, b"status-a")

    # Crash window B: device.json updated to cert2, crash BEFORE commit_pending_key -> signer picks pending (key2).
    device_key.write_device_config(trust.home, {
        "version": 1,
        "device_id": "mini",
        "project_id": PROJECT,
        "certificate_id": cert2_id,
        "status_recipient": f"front/{PROJECT}/door",
        "authority_address": "laptop/mesh/authority",
    })
    cfg_b, signer_b = device_key.configured_device_signer(trust.home, 35)
    assert cfg_b is not None and cfg_b["certificate_id"] == cert2_id
    assert signer_b is not None and signer_b.key_id == key2.key_id and signer_b.healthy()
    sig_b = signer_b.sign(b"status-b")
    w.verify_ed25519(w.binary(key2.public_key, 32), sig_b, b"status-b")

    # Commit promotes pending -> current and drops the old seed.
    device_key.commit_pending_key(trust.home, "mini", key2.key_id)
    stored = json.loads(device_key.device_key_path(trust.home).read_bytes())
    assert stored["pending"] is None
    cfg_c, signer_c = device_key.configured_device_signer(trust.home, 35)
    assert cfg_c is not None and signer_c is not None and signer_c.key_id == key2.key_id
    w.verify_ed25519(w.binary(key2.public_key, 32), signer_c.sign(b"status-c"), b"status-c")

    # Key seed never appears in repr.
    assert stored["current"] not in repr(signer_c)


def test_device_config_epoch_gate_and_fail_safe(tmp_path: Path) -> None:
    home32 = tmp_path / "epoch32"
    advance(home32, expected_epoch=0, target_epoch=34)
    payload = {
        "version": 1,
        "device_id": "mini",
        "project_id": PROJECT,
        "certificate_id": w.sha(b"cert"),
        "status_recipient": f"front/{PROJECT}/door",
        "authority_address": "laptop/mesh/authority",
    }
    with pytest.raises(AuthorityRefusal, match="^feature_disabled$"):
        device_key.write_device_config(home32, payload)
    assert device_key.read_device_config(home32) is None

    home33 = _epoch33_home(tmp_path, "epoch33")
    assert device_key.read_device_config(home33) is None
    device_key.write_device_config(home33, payload)
    cfg_path = device_key.device_config_path(home33)
    assert stat.S_IMODE(cfg_path.lstat().st_mode) == 0o600
    assert device_key.read_device_config(home33) == payload

    # Unsafe mode or invalid JSON fails safe to None.
    cfg_path.chmod(0o644)
    assert device_key.read_device_config(home33) is None
    cfg_path.chmod(0o600)
    cfg_path.write_bytes(b'{"version":1,"extra":true}')
    assert device_key.read_device_config(home33) is None
