"""Tests for authority device certificate issuance, issuer cache, and setup-root (slice-7B PR 1)."""

from __future__ import annotations

import json
import os
from datetime import timedelta

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from tests.test_authority_policy import NOW, b64, key_id, make_trust, public
from tests.test_autonomy_source import SOURCE, write_source
from tests.test_mesh_authority_upgrade import prove
from tests.test_mesh_root_proof import _proof
from zeta.authority import (
    AuthorityPolicy,
    AuthorityRefusal,
    AutonomySource,
    issue_device_certificate,
    setup_root,
    store,
    wire,
)
from zeta.authority import issuance as iss
from zeta.authority import root_authorization as r
from zeta.cli import mesh as mesh_cli
from zeta.cli.main import main
from zeta.storage_format import advance

pytestmark = pytest.mark.platform

REV1_SOURCE = SOURCE.replace("revision = 2", "revision = 1")


class ThrowawaySEAdapter:
    def __init__(self, key: ec.EllipticCurvePrivateKey | None = None):
        self.key = key or ec.generate_private_key(ec.SECP256R1())
        self.enrolls = 0
        self.signs: list[str] = []

    def enroll(self, *, not_before: str, not_after: str) -> dict:
        assert not store.authority_held()
        self.enrolls += 1
        point = self.key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        tag = b"e" * 32
        row = {
            "version": 2,
            "kind": "secure_enclave",
            "algorithm": "ES256",
            "credential_id": r.enclave_credential_id(point, tag),
            "public_key_x963": r.b64(point),
            "keychain_application_tag": r.b64(tag),
            "access_policy": "private_key_usage+user_presence",
            "not_before": not_before,
            "not_after": not_after,
        }
        return r.descriptor({**row, "root_key_id": r.descriptor_id(row)})

    def sign(self, descriptor: dict, expected: r.RootProofExpectation) -> dict:
        assert not store.authority_held()
        self.signs.append(expected.kind)
        return {
            **_proof(descriptor, expected),
            "signature": r.b64(self.key.sign(expected.message, ec.ECDSA(hashes.SHA256()))),
        }


def _setup_authority(tmp_path, *, clock_now=NOW):
    home = tmp_path / "authority"
    advance(home, expected_epoch=0, target_epoch=32)
    write_source(home, REV1_SOURCE.encode())
    recovery = Ed25519PrivateKey.generate()
    rec_file = tmp_path / "recovery.pub"
    rec_file.write_text(b64(public(recovery)))
    clock = make_trust(tmp_path / "clock-donor", epoch=32).clock
    clock.now = clock_now
    policy = AuthorityPolicy(home, clock=clock)
    adapter = ThrowawaySEAdapter()
    projection = setup_root(policy, rec_file, adapter_factory=lambda: adapter)
    return home, clock, policy, adapter, projection


def _device_pub() -> tuple[Ed25519PrivateKey, str, str]:
    key = Ed25519PrivateKey.generate()
    pub = b64(public(key))
    return key, pub, wire.sha(wire.binary(pub, 32))


def test_setup_root_cli_and_autonomy_source_issuer_cache(tmp_path, monkeypatch, capsys):
    home = tmp_path / "authority"
    advance(home, expected_epoch=0, target_epoch=32)
    write_source(home, REV1_SOURCE.encode())
    recovery = Ed25519PrivateKey.generate()
    rec_file = tmp_path / "recovery.pub"
    rec_file.write_text(b64(public(recovery)))
    adapter = ThrowawaySEAdapter()
    monkeypatch.setenv("ZETA_HOME", str(home))
    # test-contract: seam inject throwaway SE adapter and fixed clock into CLI.
    monkeypatch.setattr("zeta.authority.policy.AuthorityPolicy._now", lambda _: NOW)
    monkeypatch.setattr(mesh_cli, "setup_root", lambda policy, path: setup_root(
        policy, path, adapter_factory=lambda: adapter,
    ))
    assert main(["mesh", "setup-root", "--recovery-public-key", str(rec_file)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["policy_revision"] == 1
    assert out["recovery_key_id"] == key_id(recovery)
    assert adapter.enrolls == 1
    assert adapter.signs == ["policy", "bootstrap_possession"]

    issuer = iss.read_issuer(home)
    stored = json.loads((home / "mesh" / "authority.json").read_bytes())
    head_digest = stored["policy_head"]["policy_digest"]
    assert list(issuer["policies"]) == [head_digest]
    assert issuer["policies"][head_digest]["tbs"]["revision"] == 1
    assert (home / "mesh" / "issuer.json").stat().st_mode & 0o777 == 0o600

    # AutonomySource.activate writes candidate before activate_policy and prunes to head after.
    write_source(home, SOURCE.encode())
    policy = AuthorityPolicy(home, clock=lambda: NOW)
    seen_before_commit: list[int] = []
    real_activate = policy.activate_policy

    def spy_activate(rooted, expected_rev):
        cached = iss.read_issuer(home)
        seen_before_commit.append(len(cached["policies"]))
        assert head_digest in cached["policies"]
        assert wire.object_digest("policy", rooted["tbs"]) in cached["policies"]
        return real_activate(rooted, expected_rev)

    # test-contract: seam observe issuer cache write-ahead state right before activate_policy commits.
    monkeypatch.setattr(policy, "activate_policy", spy_activate)
    res = AutonomySource(policy, clock=lambda: NOW, adapter_factory=lambda: adapter).activate(out["state_revision"])
    assert seen_before_commit == [2]
    new_digest = wire.object_digest("policy", res.policy["tbs"])
    after_issuer = iss.read_issuer(home)
    assert list(after_issuer["policies"]) == [new_digest]


def test_issue_builds_exact_tbs_clips_bounds_and_verifies(tmp_path):
    home, clock, policy, adapter, _ = _setup_authority(tmp_path)
    _, pub, subj_id = _device_pub()
    adapter.signs.clear()

    # Right after setup-root: now - 120s is before root not_before, so not_before clips to root not_before.
    issued = issue_device_certificate(
        policy,
        device_id="mini",
        project_id="zeta",
        subject_public_key=pub,
        status_recipient="front/zeta/door",
        adapter_factory=lambda: adapter,
    )
    assert not issued.resent
    assert adapter.signs == ["certificate"]
    tbs = issued.certificate["tbs"]
    stored = json.loads((home / "mesh" / "authority.json").read_bytes())
    op_root = next(row for row in stored["roots"] if row["role"] == "operator_root")
    assert tbs == {
        "version": 1,
        "kind": "device",
        "principal": "device",
        "subject_key_id": subj_id,
        "subject_public_key": pub,
        "authority_ceiling": ["trusted_agent"],
        "source_ceiling": ["mesh_device"],
        "capability_ceiling": ["status.publish"],
        "target_ceiling": {"device_ids": ["mini"], "project_ids": ["zeta"]},
        "not_before": op_root["not_before"],
        "not_after": wire.ts(NOW + timedelta(days=30)),
        "issuer_root_key_id": op_root["key_id"],
    }
    assert any(row["certificate_id"] == issued.certificate_id for row in stored["certificates"])
    assert iss.read_issuer(home)["status_recipient"] == "front/zeta/door"

    # Near root expiry: not_after clips to root's not_after.
    clock.now = NOW + timedelta(days=356)
    _, pub2, _ = _device_pub()
    near_end = issue_device_certificate(
        policy,
        device_id="laptop",
        project_id="zeta",
        subject_public_key=pub2,
        adapter_factory=lambda: adapter,
    )
    assert near_end.certificate["tbs"]["not_before"] == wire.ts(clock.now - timedelta(seconds=120))
    assert near_end.certificate["tbs"]["not_after"] == op_root["not_after"]


def test_write_ahead_crash_recovers_on_resend_without_tap(tmp_path, monkeypatch):
    home, _, policy, adapter, _ = _setup_authority(tmp_path)
    _, pub, _ = _device_pub()
    adapter.signs.clear()

    def crash(_cert):
        raise RuntimeError("simulated crash after issuer write-ahead")

    # test-contract: durability simulate crash between write-ahead issuer cache and install_certificate.
    with monkeypatch.context() as patch:
        patch.setattr(policy, "install_certificate", crash)
        with pytest.raises(RuntimeError, match="simulated crash"):
            issue_device_certificate(
                policy, device_id="mini", project_id="zeta", subject_public_key=pub,
                adapter_factory=lambda: adapter,
            )
    assert adapter.signs == ["certificate"]
    assert json.loads((home / "mesh" / "authority.json").read_bytes())["certificates"] == []
    assert len(iss.read_issuer(home)["issued"]) == 1

    # Next call installs the cache-only cert and resends with zero new SE taps.
    resent = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub,
        adapter_factory=lambda: adapter,
    )
    assert resent.resent
    assert adapter.signs == ["certificate"]
    stored = json.loads((home / "mesh" / "authority.json").read_bytes())
    assert [row["certificate_id"] for row in stored["certificates"]] == [resent.certificate_id]


def test_resend_conditions_1_through_6_and_renew_required(tmp_path):
    home, clock, policy, adapter, _ = _setup_authority(tmp_path)
    _, pub, _ = _device_pub()
    adapter.signs.clear()

    first = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub,
        adapter_factory=lambda: adapter,
    )
    assert len(adapter.signs) == 1

    # All 6 conditions true -> resend without tap.
    again = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub,
        adapter_factory=lambda: adapter,
    )
    assert again.resent and again.certificate_id == first.certificate_id
    assert len(adapter.signs) == 1

    # Condition 6 false (renew=True) -> new tap.
    clock.now += timedelta(minutes=5)
    renewed_same = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub,
        renew=True, adapter_factory=lambda: adapter,
    )
    assert not renewed_same.resent and renewed_same.certificate_id != first.certificate_id
    assert len(adapter.signs) == 2

    # Condition 5 false (different project_id) -> new tap.
    other_proj = issue_device_certificate(
        policy, device_id="mini", project_id="other-proj", subject_public_key=pub,
        adapter_factory=lambda: adapter,
    )
    assert not other_proj.resent
    assert len(adapter.signs) == 3

    # Condition 1 false (issuer.json lost) -> new tap, rewrites issuer.json.
    (home / "mesh" / "issuer.json").unlink()
    clock.now += timedelta(minutes=1)
    reissued = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub,
        adapter_factory=lambda: adapter,
    )
    assert not reissued.resent
    assert len(adapter.signs) == 4

    # Condition 4 false (not_after - now < 7 days) -> new tap for the same key.
    clock.now = wire.timestamp(reissued.certificate["tbs"]["not_after"]) - timedelta(days=6, hours=23)
    refreshed = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub,
        adapter_factory=lambda: adapter,
    )
    assert not refreshed.resent
    assert len(adapter.signs) == 5

    # Another key for the same device while a live cert exists -> renew_required when renew=False.
    _, pub_other, _ = _device_pub()
    with pytest.raises(AuthorityRefusal, match="^renew_required$"):
        issue_device_certificate(
            policy, device_id="mini", project_id="zeta", subject_public_key=pub_other,
            renew=False, adapter_factory=lambda: adapter,
        )
    assert len(adapter.signs) == 5
    # With renew=True -> succeeds with one tap.
    rotated = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub_other,
        renew=True, adapter_factory=lambda: adapter,
    )
    assert not rotated.resent
    assert len(adapter.signs) == 6

    # Condition 3 false (cert expired in authority.json and pruned) -> tap when expired.
    clock.now = wire.timestamp(rotated.certificate["tbs"]["not_after"]) + timedelta(days=1)
    after_expiry = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub_other,
        adapter_factory=lambda: adapter,
    )
    assert not after_expiry.resent
    assert len(adapter.signs) == 7


@pytest.mark.parametrize("revoke_kind", ["subject_key", "certificate"])
def test_any_revoked_row_refuses_key_revoked(tmp_path, revoke_kind):
    home, clock, policy, adapter, _ = _setup_authority(tmp_path)
    _, pub, subj_id = _device_pub()
    issued = issue_device_certificate(
        policy, device_id="mini", project_id="zeta", subject_public_key=pub,
        adapter_factory=lambda: adapter,
    )
    target_id = subj_id if revoke_kind == "subject_key" else issued.certificate_id
    rev_row = f'[{{kind = "{revoke_kind}", id = "{target_id}", effective_at = "{wire.ts(clock.now)}"}}]'
    write_source(home, SOURCE.replace("revocations = []", f"revocations = {rev_row}").encode())
    AutonomySource(policy, clock=clock, adapter_factory=lambda: adapter).activate(policy.inspect().state_revision)

    before_signs = len(adapter.signs)
    for renew in (False, True):
        with pytest.raises(AuthorityRefusal, match="^key_revoked$"):
            issue_device_certificate(
                policy, device_id="mini", project_id="zeta", subject_public_key=pub,
                renew=renew, adapter_factory=lambda: adapter,
            )
    assert len(adapter.signs) == before_signs


def test_issuer_cache_caps_prune_and_unsafe_mode_refused(tmp_path):
    home, clock, policy, adapter, _ = _setup_authority(tmp_path)
    stored = json.loads((home / "mesh" / "authority.json").read_bytes())
    op_root = next(row for row in stored["roots"] if row["role"] == "operator_root")
    desc = op_root["descriptor"]

    # Fill issuer.json with 128 unexpired device certs (1 expiring sooner, 127 later).
    entries = []
    for i in range(iss.MAX_ISSUED):
        _, pub, _ = _device_pub()
        not_after = NOW + (timedelta(days=5) if i == 0 else timedelta(days=30))
        tbs = iss.build_device_certificate_tbs(
            device_id=f"dev-{i}",
            project_id="zeta",
            subject_public_key=pub,
            operator_key_id=desc["root_key_id"],
            operator_bounds=(NOW, NOW + timedelta(days=366)),
            now=NOW,
            window=not_after - NOW,
        )
        cert = {"tbs": tbs, "root_proof": prove(adapter.key, desc, "certificate", tbs)}
        entries.append({"certificate": cert, "issued_at": wire.ts(NOW)})

    issuer_path = home / "mesh" / "issuer.json"
    base_issuer = iss.read_issuer(home)
    base_issuer["issued"] = entries
    issuer_path.write_bytes(wire.canonical(base_issuer))
    issuer_path.chmod(0o600)

    # At 128 unexpired certs, issuing a 129th refuses issuer_capacity before touching SE.
    before_signs = len(adapter.signs)
    _, extra_pub, _ = _device_pub()
    with pytest.raises(AuthorityRefusal, match="^issuer_capacity$"):
        issue_device_certificate(
            policy, device_id="dev-extra", project_id="zeta", subject_public_key=extra_pub,
            adapter_factory=lambda: adapter,
        )
    assert len(adapter.signs) == before_signs

    # Advance past entry 0's expiry: write prunes the expired entry so the new cert fits.
    clock.now = NOW + timedelta(days=6)
    issued = issue_device_certificate(
        policy, device_id="dev-extra", project_id="zeta", subject_public_key=extra_pub,
        adapter_factory=lambda: adapter,
    )
    assert not issued.resent
    assert len(iss.read_issuer(home)["issued"]) == iss.MAX_ISSUED

    # Policies > 2 refused by validator.
    bad_policies = {
        wire.sha(f"p{i}".encode()): {"tbs": {}, "root_proof": {}}
        for i in range(3)
    }
    with pytest.raises(AuthorityRefusal, match="^issuer_capacity$"):
        iss.validate_issuer({"version": 1, "status_recipient": None, "policies": bad_policies, "issued": []})

    # Unsafe mode (0644), hardlink, and symlink are refused on both read and write without repairing.
    issuer_path.chmod(0o644)
    with pytest.raises(AuthorityRefusal, match="^issuer_unavailable$"):
        iss.read_issuer(home)
    _, pub_u, _ = _device_pub()
    with pytest.raises(AuthorityRefusal, match="^issuer_unavailable$"):
        issue_device_certificate(
            policy, device_id="dev-u", project_id="zeta", subject_public_key=pub_u,
            adapter_factory=lambda: adapter,
        )
    assert issuer_path.stat().st_mode & 0o777 == 0o644

    issuer_path.chmod(0o600)
    hardlink = tmp_path / "issuer-hardlink.json"
    os.link(issuer_path, hardlink)
    with pytest.raises(AuthorityRefusal, match="^issuer_unavailable$"):
        iss.read_issuer(home)
    hardlink.unlink()

    target = tmp_path / "target.json"
    target.write_bytes(issuer_path.read_bytes())
    target.chmod(0o600)
    issuer_path.unlink()
    issuer_path.symlink_to(target)
    with pytest.raises(AuthorityRefusal, match="^issuer_unavailable$"):
        iss.read_issuer(home)


def test_prune_failure_after_activate_warns_not_errors(tmp_path, monkeypatch, caplog):
    home, clock, policy, adapter, _ = _setup_authority(tmp_path)
    write_source(home, SOURCE.encode())
    rev_before = policy.inspect().state_revision

    def fail_prune(*_args, **_kwargs):
        raise AuthorityRefusal("issuer_unavailable")

    # test-contract: seam injects post-commit issuer prune failure.
    monkeypatch.setattr(iss, "prune_policies_to_head", fail_prune)
    with caplog.at_level("WARNING"):
        res = AutonomySource(policy, clock=clock, adapter_factory=lambda: adapter).activate(rev_before)
    assert res.projection.policy_revision == 2
    assert policy.inspect().policy_revision == 2
    assert any("mesh_issuer_prune_failed" in rec.message for rec in caplog.records)


def test_setup_root_re_reads_now_before_possession_tbs(tmp_path):
    home = tmp_path / "authority"
    advance(home, expected_epoch=0, target_epoch=33)
    write_source(home, REV1_SOURCE.encode())
    recovery = Ed25519PrivateKey.generate()
    rec_file = tmp_path / "recovery.pub"
    rec_file.write_text(b64(public(recovery)))
    clock = make_trust(tmp_path / "clock-donor", epoch=33).clock
    clock.now = NOW
    policy = AuthorityPolicy(home, clock=clock)

    class AdvancingAdapter(ThrowawaySEAdapter):
        def sign(self, descriptor: dict, expected: r.RootProofExpectation) -> dict:
            if expected.kind == "policy":
                # Exceeds the 5-minute bootstrap possession window if setup_root reused the initial now.
                clock.now = NOW + timedelta(minutes=6)
            return super().sign(descriptor, expected)

    adapter = AdvancingAdapter()
    projection = setup_root(policy, rec_file, adapter_factory=lambda: adapter)
    assert projection.policy_revision == 1
    assert adapter.signs == ["policy", "bootstrap_possession"]
