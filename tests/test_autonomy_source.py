"""Exercise local activation with private temp homes and in-memory proof keys."""

import os
from dataclasses import fields
from datetime import timedelta

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from tests.test_authority_policy import make_trust
from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
from tests.test_mesh_root_proof import _proof
from zeta.authority import (
    AuthorityPolicy,
    AuthorityRefusal,
    AutonomySource,
    store,
    wire,
)
from zeta.authority.root_authorization import b64

pytestmark = pytest.mark.platform
SOURCE = '''\
version = 1
policy_id = "local-policy"
revision = 2
revocations = []

[defaults]
new_sessions = true
cross_project_requests = false
production_writes = false
destructive_actions = false
stored_format_advance = false
force_push = false

[budgets]
max_daily_assignments = 3
max_daily_observed_tokens = 20
max_tree_observed_tokens = 30
max_usd_per_day = 0

[[grants]]
capability = "work.request"
projects = ["zulu", "example"]
machines = ["receiver"]
conditions = []

[[require_tap]]
capabilities = ["work.request", "deploy.production"]
projects = ["*"]
machines = ["*"]
conditions = []
'''


def write_source(home, data=None):
    return write_private_file(home / "mesh" / "autonomy.toml", data)


def write_private_file(path, data=None):
    path.parent.mkdir(mode=0o700, exist_ok=True)
    path.write_bytes(SOURCE.encode() if data is None else data)
    path.chmod(0o600)
    return path


class MemoryRootAdapter:
    def __init__(self, key, before_sign=None):
        self.key = key
        self.before_sign = before_sign

    def sign(self, descriptor, expected):
        assert not store.authority_held()
        assert expected.kind == "policy"
        if self.before_sign is not None:
            self.before_sign()
        return {**_proof(descriptor, expected),
                "signature": b64(self.key.sign(expected.message, ec.ECDSA(hashes.SHA256())))}


def install_certificate(trust, key, descriptor):
    tbs = trust.certificate(issuer_root_key_id=descriptor["root_key_id"])["tbs"]
    return trust.install({"tbs": tbs, "root_proof": prove(key, descriptor, "certificate", tbs)})


def unexpected():
    pytest.fail("must refuse before authority preparation or signer creation")


@pytest.mark.parametrize(("case", "code"), [
    ("missing", "autonomy_source_unavailable"), ("root_only", "autonomy_source_unavailable"),
    ("symlink", "autonomy_source_unavailable"), ("hardlink", "autonomy_source_unavailable"),
    ("fifo", "autonomy_source_unavailable"), ("directory", "autonomy_source_unavailable"),
    ("mesh_symlink", "autonomy_source_unavailable"), ("mesh_mode", "autonomy_source_unavailable"),
    ("home_mode", "autonomy_source_unavailable"), ("unsafe_ancestor", "autonomy_source_unavailable"),
    ("home_symlink", "autonomy_source_unavailable"), ("wrong_uid", "autonomy_source_unavailable"),
    ("0400", "autonomy_source_unavailable"), ("0640", "autonomy_source_unavailable"),
    ("4600", "autonomy_source_unavailable"), ("oversize", "input_too_large"),
])
def test_unsafe_file_refused_before_prepare(tmp_path, monkeypatch, case, code):
    tmp_path.chmod(0o700)
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    mesh = home / "mesh"
    mesh.mkdir(mode=0o700)
    path = mesh / "autonomy.toml"
    if case == "root_only":
        write_private_file(home / "autonomy.toml")
    elif case == "mesh_symlink":
        target = write_source(tmp_path).parent
        mesh.rmdir()
        mesh.symlink_to(target, target_is_directory=True)
    elif case == "symlink":
        path.symlink_to(write_source(tmp_path))
    elif case == "hardlink":
        os.link(write_source(tmp_path), path)
    elif case == "fifo":
        os.mkfifo(path, 0o600)
    elif case == "directory":
        path.mkdir(mode=0o700)
    elif case != "missing":
        write_source(home, b"x" * 65537 if case == "oversize" else SOURCE.encode())
        if case == "mesh_mode":
            mesh.chmod(0o755)
        elif case == "home_mode":
            home.chmod(0o755)
        elif case == "unsafe_ancestor":
            tmp_path.chmod(0o777)
        elif case == "home_symlink":
            alias = tmp_path / "alias"
            alias.symlink_to(home, target_is_directory=True)
            home = alias
        elif case == "wrong_uid":
            from zeta.authority import autonomy_source

            monkeypatch.setattr(autonomy_source, "os", type("WrongOwner", (), {"geteuid": lambda: path.stat().st_uid + 1}))
        elif case.isdecimal():
            path.chmod(int(case, 8))
    policy = AuthorityPolicy(home)
    monkeypatch.setattr(policy, "prepare_policy_activation", unexpected)
    with pytest.raises(AuthorityRefusal, match=f"^{code}$"):
        AutonomySource(policy, adapter_factory=unexpected).activate(1)


@pytest.mark.parametrize("data", [
    b"\xff", b"[", b"version = 1\n" + SOURCE.encode(),
    b"wake_me_for = true\n" + SOURCE.encode(),
    b'previous_policy_digest = "not-editable"\n' + SOURCE.encode(),
    SOURCE.replace('revision = 2', 'revision = true').encode(),
    SOURCE.replace('version = 1', 'version = 2').encode(),
    SOURCE.replace('max_usd_per_day = 0', 'max_usd_per_day = 0.0').encode(),
    SOURCE.replace('force_push = false', 'force_push = true').encode(),
    SOURCE.replace('capability = "work.request"', 'capability = "deploy.production"').encode(),
    SOURCE.replace('projects = ["zulu", "example"]', 'projects = ["example", "example"]').encode(),
    SOURCE.replace('[budgets]', '[budgets]\nunknown = 1').encode(),
    SOURCE.replace('revision = 2', 'revision = 2\nexpires_at = 2099-01-01').encode(),
    (SOURCE + '\n[unknown_table]\nthing = true\n').encode(),
    (SOURCE + "".join(
        f'\n[[grants]]\ncapability = "work.request"\nprojects = ["p{i}"]\nmachines = ["*"]\nconditions = []\n'
        for i in range(256)
    )).encode(),
])
def test_invalid_source_refused_before_prepare(tmp_path, monkeypatch, data):
    tmp_path.chmod(0o700)
    write_source(tmp_path, data)
    policy = AuthorityPolicy(tmp_path)
    monkeypatch.setattr(policy, "prepare_policy_activation", unexpected)
    with pytest.raises(AuthorityRefusal, match="^invalid_schema$"):
        AutonomySource(policy, adapter_factory=unexpected).activate(1)


@pytest.mark.parametrize(("kind", "case", "code"), [
    ("webauthn", "unsupported", "unsupported_root_kind"),
    ("secure_enclave", "stale", "state_revision_conflict"),
    ("secure_enclave", "wrong_id", "policy_chain_conflict"),
    ("secure_enclave", "wrong_revision", "policy_chain_conflict"),
])
def test_refusals_after_prepare_do_not_create_signer(tmp_path, kind, case, code):
    trust = make_trust(tmp_path / "home", epoch=28)
    bootstrap_v2(trust, ec.generate_private_key(ec.SECP256R1()), kind=kind)
    before = trust.policy.inspect()
    data = SOURCE
    if case == "wrong_id":
        data = data.replace("local-policy", "other-policy")
    elif case == "wrong_revision":
        data = data.replace("revision = 2", "revision = 3")
    write_source(trust.home, data.encode())
    with pytest.raises(AuthorityRefusal, match=f"^{code}$"):
        AutonomySource(trust.policy, clock=trust.clock, adapter_factory=unexpected).activate(
            before.state_revision + (case == "stale"))
    assert trust.policy.inspect() == before


def test_source_stamps_new_revocation_and_preserves_it_on_later_activation(tmp_path):
    trust = make_trust(tmp_path / "home", epoch=28)
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(trust, key, kind="secure_enclave")
    cert_id = install_certificate(trust, key, descriptor)
    activation = AutonomySource(trust.policy, clock=trust.clock,
                                adapter_factory=lambda: MemoryRootAdapter(key))

    def source(revision, effective_at):
        rows = f'[{{kind = "certificate", id = "{cert_id}", effective_at = "{effective_at}"}}]'
        write_source(trust.home, SOURCE.replace("revision = 2", f"revision = {revision}")
                     .replace("revocations = []", f"revocations = {rows}").encode())

    before = trust.policy.inspect()
    assert before.active_certificates == 1
    stamp = wire.ts(trust.clock())
    source(2, wire.ts(trust.clock() - timedelta(seconds=1)))
    try:
        first = activation.activate(before.state_revision)
    except AuthorityRefusal as error:
        pytest.fail(f"new source revocation must activate: {error}")
    expected = [{"kind": "certificate", "id": cert_id, "effective_at": stamp}]
    assert first.policy["tbs"]["revocations"] == expected
    assert first.policy["tbs"]["issued_at"] == stamp
    assert (first.projection.policy_revision, first.projection.active_certificates) == (2, 0)
    assert trust.policy.prepare_policy_activation().revocation_times == ((("certificate", cert_id), stamp),)

    trust.clock.now += timedelta(seconds=1)
    source(3, stamp)
    later = activation.activate(first.projection.state_revision)
    assert later.policy["tbs"]["revocations"] == expected
    assert later.policy["tbs"]["issued_at"] == wire.ts(trust.clock())
    assert later.policy["tbs"]["issued_at"] != stamp
    assert (later.projection.policy_revision, later.projection.active_certificates) == (3, 0)

    trust.clock.now += timedelta(seconds=1)
    source(4, wire.ts(trust.clock()))
    with pytest.raises(AuthorityRefusal, match="^revocation_not_monotonic$"):
        AutonomySource(trust.policy, clock=trust.clock, adapter_factory=unexpected).activate(
            later.projection.state_revision)
    assert trust.policy.inspect() == later.projection


@pytest.mark.parametrize("race", [False, True])
def test_public_snapshot_and_final_cas(tmp_path, race):
    trust = make_trust(tmp_path / "home", epoch=28)
    key = ec.generate_private_key(ec.SECP256R1())
    descriptor = bootstrap_v2(trust, key, kind="secure_enclave")
    source = write_source(trust.home)
    prep = trust.policy.prepare_policy_activation()
    assert not store.authority_held()
    assert {field.name for field in fields(prep)} == {
        "expected_state_revision", "policy_id", "policy_revision", "policy_digest", "operator_root", "revocation_times"}
    assert prep.revocation_times == ()
    assert prep.operator_root == descriptor
    prep.operator_root.clear()
    assert trust.policy.prepare_policy_activation().operator_root == descriptor

    def during_sign():
        # An edit or deletion after preparation cannot change this activation's input.
        source.unlink()
        if race:
            install_certificate(trust, key, descriptor)

    activation = AutonomySource(trust.policy, clock=trust.clock,
                                adapter_factory=lambda: MemoryRootAdapter(key, during_sign))
    if race:
        with pytest.raises(AuthorityRefusal, match="^state_revision_conflict$"):
            activation.activate(prep.expected_state_revision)
        after = trust.policy.inspect()
        assert (after.policy_revision, after.active_certificates) == (1, 1)
        assert after.state_revision == prep.expected_state_revision + 1
    else:
        result = activation.activate(prep.expected_state_revision)
        assert set(result.policy) == {"tbs", "root_proof"}
        tbs = result.policy["tbs"]
        assert tbs["previous_policy_digest"] == prep.policy_digest
        assert tbs["issued_at"] == wire.ts(trust.clock())
        assert tbs["expires_at"] is None
        assert tbs["grants"][0]["projects"] == ["example", "zulu"]
        assert tbs["require_tap"][0]["capabilities"] == ["deploy.production", "work.request"]
        assert result.projection == trust.policy.inspect()
        assert result.projection.policy_revision == 2
