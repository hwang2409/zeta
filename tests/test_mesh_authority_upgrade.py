"""Exercise the offline commit fence using real temp-home files and test keys."""

import hashlib
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from tests.test_authority_policy import NOW, make_trust, policy_tbs, root
from tests.test_mesh_root_proof import _assertion, _proof, _root
from zeta import storage_format as fmt
from zeta.authority import AuthorityPolicy, TrustedRootPins, store, upgrade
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


def recovery_input(trust, *, now, reason="rotation"):
    state = trust.stored()
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = _root(key, "secure_enclave")
    tbs = {"version": 2, "recovery_id": "rotation-test", "issued_at": w.ts(now - timedelta(seconds=5)),
           "expires_at": w.ts(now + timedelta(minutes=4)), "reason": reason,
           "expected_state_revision": state["state_revision"],
           "expected_security_digest": store.security_head(state).digest,
           "replacement_operator_root": descriptor}
    signature = trust.recovery.sign(b"zeta.mesh.recovery.v2\0" + w.canonical(tbs))
    possession = prove(key, descriptor, "bootstrap_possession", r.replacement_possession(tbs))
    return {"tbs": tbs, "signature": r.b64(signature), "replacement_root_possession": possession}, key


@pytest.mark.platform
@pytest.mark.parametrize("cut", ["before_fence", "after_fence", "after_target"])
def test_offline_upgrade_recovers_exact_durable_midpoint(tmp_path, monkeypatch, cut):
    trust = make_trust(tmp_path / "authority", epoch=27)
    trust.bootstrap()
    trust.install()
    source = trust.record.read_bytes()
    now = max(datetime.now(UTC), NOW + timedelta(seconds=10))

    class Clock:
        @staticmethod
        def now(_tz):
            return now

    monkeypatch.setattr(upgrade, "datetime", Clock)
    migration = tmp_path / "migration.json"
    bundle, _ = recovery_input(trust, now=now)
    migration.write_bytes(w.canonical(bundle))
    stage = trust.record.with_name(upgrade.STAGE)
    real_manifest, real_publish = fmt._publish_manifest, upgrade.atomic_publish_file

    def manifest(fd, epoch):
        assert stage.is_file()
        assert trust.record.read_bytes() == source
        if cut == "before_fence":
            raise OSError("cut before manifest publication")
        real_manifest(fd, epoch)
        if cut == "after_fence":
            raise OSError("cut after manifest publication")

    def publish(fd, name, raw):
        real_publish(fd, name, raw)
        if cut == "after_target" and name == "authority.json":
            raise OSError("cut after authority publication")

    with monkeypatch.context() as patch:
        # test-contract: durability observe refusal before any offline retry or mutation.
        patch.setattr(fmt, "_publish_manifest", manifest)
        patch.setattr(upgrade, "atomic_publish_file", publish)
        with pytest.raises(fmt.StorageFormatError, match="^root_migration_incomplete$"):
            fmt.advance(trust.home, expected_epoch=27, target_epoch=28, root_migration=migration)
    staged = w.decode(stage.read_bytes())
    assert stage.stat().st_mode & 0o777 == 0o600
    target = w.canonical(staged["target_authority"])
    assert bundle["signature"].encode() not in target
    assert bundle["replacement_root_possession"]["signature"].encode() not in target
    if cut == "before_fence":
        assert trust.record.read_bytes() == source
        with fmt.open_writer(trust.home, capability=27) as lease:
            assert lease.observed_epoch == 27
        fmt.advance(trust.home, expected_epoch=27, target_epoch=28, root_migration=migration)
    else:
        with pytest.raises(fmt.StorageFormatError, match="^root_migration_incomplete$"):
            fmt.open_writer(trust.home)
        with pytest.raises(fmt.StorageFormatError, match="newer than writer capability"):
            fmt.open_writer(trust.home, capability=27)
        migration.unlink()
        fmt.advance(trust.home, expected_epoch=27, target_epoch=28)
    assert not stage.exists()
    assert trust.record.read_bytes() == target
    with fmt.open_writer(trust.home) as lease:
        assert lease.observed_epoch == 28
    fmt.advance(trust.home, expected_epoch=27, target_epoch=28)
    assert trust.record.read_bytes() == target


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
def test_epoch28_bootstrap_policy_certificate_and_recovery_use_root_proofs(tmp_path):
    trust = make_trust(tmp_path / "authority", epoch=28)
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(trust, key)
    certificate = trust.certificate(issuer_root_key_id=descriptor["root_key_id"])["tbs"]
    current = trust.stored()["state_revision"]
    with trust.policy._offline_setup() as auth:
        stale = {"tbs": certificate, "root_proof": prove(key, descriptor, "certificate", certificate, counter=2)}
        with pytest.raises(w.AuthorityRefusal, match="^counter_replay$"):
            trust.policy.install_certificate(stale, current, auth)
        valid = {"tbs": certificate, "root_proof": prove(key, descriptor, "certificate", certificate, counter=3)}
        trust.policy.install_certificate(valid, current, auth)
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


@pytest.mark.platform
@pytest.mark.parametrize("damage", ["mode", "digest", "source", "unknown-field"])
def test_epoch28_refuses_damaged_stage_without_mutation(tmp_path, monkeypatch, damage):
    trust = make_trust(tmp_path / "authority", epoch=27)
    trust.bootstrap()
    now = max(datetime.now(UTC), NOW + timedelta(seconds=10))
    source_clock = type("FixedClock", (), {"now": staticmethod(lambda _tz: now)})
    monkeypatch.setattr(upgrade, "datetime", source_clock)
    bundle, _ = recovery_input(trust, now=now)
    migration = tmp_path / "migration.json"
    migration.write_bytes(w.canonical(bundle))
    real_manifest = fmt._publish_manifest

    def fenced(fd, epoch):
        real_manifest(fd, epoch)
        raise OSError("after fence")

    with monkeypatch.context() as patch:
        # test-contract: durability observe refusal before any offline retry or mutation.
        patch.setattr(fmt, "_publish_manifest", fenced)
        with pytest.raises(fmt.StorageFormatError, match="^root_migration_incomplete$"):
            fmt.advance(trust.home, expected_epoch=27, target_epoch=28, root_migration=migration)
    stage = trust.record.with_name(upgrade.STAGE)
    parsed = w.decode(stage.read_bytes())
    if damage == "mode":
        stage.chmod(0o644)
    elif damage == "digest":
        parsed["target_authority_digest"] = w.sha(b"different stage")
    elif damage == "source":
        parsed["source_authority_digest"] = w.sha(b"different source")
    else:
        parsed["unexpected"] = None
    stage.write_bytes(w.canonical(parsed))
    before = trust.record.read_bytes(), stage.read_bytes()
    with pytest.raises(fmt.StorageFormatError, match="^root_migration_incomplete$"):
        fmt.open_writer(trust.home)
    with pytest.raises(fmt.StorageFormatError, match="^root_migration_inconsistent$"):
        fmt.advance(trust.home, expected_epoch=27, target_epoch=28)
    assert (trust.record.read_bytes(), stage.read_bytes()) == before


@pytest.mark.platform
def test_compatibility_roundtrip_uses_throwaway_root_migration(tmp_path, monkeypatch):
    import sys

    from tests.compatibility.storage_roundtrip import main

    home = tmp_path / "home"
    fmt.advance(home, expected_epoch=0, target_epoch=27)
    migration = tmp_path / "temporary-proof.json"
    monkeypatch.setattr(sys, "argv", ["storage_roundtrip", "--home", str(home), "--stage", "candidate",
                                     "--advance-from", "27", "--exercise-root-migration", str(migration),
                                     "--skip", "session transcript and metadata", "--skip", "project memory and inbox",
                                     "--skip", "accounts metadata", "--skip", "mcp token store"])
    assert main() == 0
    assert fmt.verify(home).writer_epoch == fmt.writer_epoch()
    with fmt.open_writer(home) as lease:
        assert lease.observed_epoch == fmt.writer_epoch()
    state = w.decode((home / "mesh" / "authority.json").read_bytes())
    assert state["version"] == 2 and state["root_authorizations"] == []
    assert not migration.exists()
    with pytest.raises(fmt.StorageFormatError, match="newer than writer capability"):
        fmt.open_writer(home, capability=27)
