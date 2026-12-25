"""Closed device-join capabilities, the target-digest seam, receipt snapshots, and the epoch-31 gate."""

import json
from datetime import timedelta
from pathlib import Path

import pytest

from tests.test_authority_policy import NOW, make_trust
from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
from tests.test_mesh_root_effects import (
    CAP,
    INTENT,
    KIND,
    TestDeployOperation,
    exact_binding,
    plain_digest,
    runtime,
)
from zeta.authority import AuthorityPolicy
from zeta.authority import join_facts as join
from zeta.authority import root_effects as effects
from zeta.authority import wire as w
from zeta.storage_format import StorageFormatError

pytest_plugins = ("tests.test_mesh_root_effects",)
VECTOR = json.loads((Path(__file__).parent / "fixtures" / "mesh_join" / "r21_receipt_vector.json").read_text())
J = VECTOR["join_authorization"]
TBS = VECTOR["presentation_challenge_tbs"]
# The vector's placeholder relay address is not a canonical relay address; facts use a canonical one.
PRESENT_FACTS = {**TBS["confirmation_facts"], "relay_address": "relay-example/project-1/device-1"}
DEVICE_TARGET = {"device_id": "device-1", "project_id": None, "session_id": None, "attention_id": None}


def join_intent(authorization):
    return {"operation_id": "device-join:" + authorization["join_id"], "effect_kind": "device_join_activation",
            "effect_id": authorization["join_authorization_id"], "target": DEVICE_TARGET,
            "target_source": authorization, "confirmation_facts": authorization["confirmation_facts"],
            "payload_digest": w.sha(b"zeta.mesh.join-authorization-payload.v1\0" + w.canonical(authorization))}


def timed_join(created, expires):
    facts = {**J["confirmation_facts"], "authorization_expires_at": w.ts(expires)}
    return {**J, "created_at": w.ts(created), "authorization_expires_at": w.ts(expires), "confirmation_facts": facts}


def join_runtime(trust, owner):
    return AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=effects.RootEffectRegistry({
        join.JOIN: effects.Registration("device_join_activation", lambda _home: owner, join.join_target_digest,
                                        plain_digest),
    }))._root_effects


@pytest.mark.parametrize(("capability", "facts"), [(join.JOIN, J["confirmation_facts"]), (join.PRESENT, PRESENT_FACTS)])
def test_closed_join_facts_accept_exact_objects_and_refuse_each_change(capability, facts):
    effects.confirmation_facts(capability, facts)
    for key in facts:
        missing = {name: value for name, value in facts.items() if name != key}
        with pytest.raises(w.AuthorityRefusal):
            effects.confirmation_facts(capability, missing)
        if key != "kind":
            with pytest.raises(w.AuthorityRefusal):
                effects.confirmation_facts(capability, {**facts, key: {"unexpected": True}})
    with pytest.raises(w.AuthorityRefusal):
        effects.confirmation_facts(capability, {**facts, "extra": 1})
    with pytest.raises(w.AuthorityRefusal):
        effects.confirmation_facts(capability, {**facts, "kind": join.ROTATE})


def test_presentation_facts_bind_generation_receipt_and_operation():
    for change in ({"presentation_generation": 4}, {"presentation_generation": 0},
                   {"presentation_id": "join-result:" + "0" * 64}, {"original_operation_id": "device-join:" + "0" * 32},
                   {"relay_address": TBS["confirmation_facts"]["relay_address"]}):
        with pytest.raises(w.AuthorityRefusal):
            effects.confirmation_facts(join.PRESENT, {**PRESENT_FACTS, **change})


@pytest.mark.parametrize("facts", [{"kind": join.ROTATE}, J["confirmation_facts"], {**PRESENT_FACTS, "kind": join.ROTATE}])
def test_rotation_facts_fail_closed_until_the_key_set_is_closed(facts):
    with pytest.raises(w.AuthorityRefusal, match="^rotation_facts_unavailable$"):
        effects.confirmation_facts(join.ROTATE, {**facts, "kind": join.ROTATE})


def test_unknown_capability_or_effect_kind_cannot_resolve(tmp_path):
    registry = effects.RootEffectRegistry({CAP: effects.Registration(KIND, lambda _home: None, effects.four_field_target,
                                                                     plain_digest)})
    for capability, kind in ((join.JOIN, "device_join_activation"), ("unknown.cap", KIND), (CAP, "device_join_activation"),
                             (CAP, "unknown_kind")):
        with pytest.raises(w.AuthorityRefusal, match="^root_effect_owner_unavailable$"):
            registry.resolve(capability, kind, home=tmp_path)
        with pytest.raises(w.AuthorityRefusal, match="^root_effect_owner_unavailable$"):
            registry.target_digest(capability, kind, INTENT)
    for capability in ("unknown.cap", "work.request"):
        with pytest.raises(w.AuthorityRefusal):
            effects.RootEffectRegistry({capability: effects.Registration(KIND, lambda _home: None,
                                                                         effects.four_field_target, plain_digest)})
    with pytest.raises(w.AuthorityRefusal):
        effects.confirmation_facts("unknown.cap", {"kind": "unknown.cap"})
    binding = {"capability": join.PRESENT, "operation_id": TBS["operation_id"], "effect_id": TBS["effect_id"],
               "target_digest": TBS["target_digest"], "payload_digest": TBS["payload_digest"],
               "confirmation_facts": PRESENT_FACTS}
    for kind in ("device_join_activation", "device_rotation_activation", "unknown_kind"):
        row = {**binding, "effect_kind": kind}
        with pytest.raises(w.AuthorityRefusal, match="^effect_mismatch$"):
            effects.validate_binding({**row, "effect_digest": effects.digest_effect(row)})


def test_target_digest_seam_matches_vectors_and_keeps_four_field_bytes():
    assert join.join_target_digest(join_intent(J)) == VECTOR["join_target_digest"]
    presentation = {"target": DEVICE_TARGET, "confirmation_facts": TBS["confirmation_facts"]}
    assert join.presentation_target_digest(presentation) == VECTOR["presentation_target_digest"] == TBS["target_digest"]
    tampered = {**J, "node_manifest_digest": w.sha(b"other manifest")}
    assert join.join_target_digest(join_intent(tampered)) != VECTOR["join_target_digest"]
    for digest, intent in (
            (join.join_target_digest, {**join_intent(J), "target": {**DEVICE_TARGET, "device_id": "device-2"}}),
            (join.join_target_digest, {**join_intent(J), "confirmation_facts": {**J["confirmation_facts"], "join_id": "0" * 32}}),
            (join.presentation_target_digest, {**presentation, "target_source": J}),
            (join.presentation_target_digest, {**presentation, "target": {**DEVICE_TARGET, "device_id": "device-2"}})):
        with pytest.raises(w.AuthorityRefusal):
            digest(intent)
    with pytest.raises(w.AuthorityRefusal, match="^effect_mismatch$"):
        effects.four_field_target({**INTENT, "target_source": J})
    four = w.sha(b"zeta.mesh.target.v1\0" + w.canonical(INTENT["target"]))
    assert effects.four_field_target(INTENT) == four


def test_receipt_snapshots_reproduce_the_r21_vector():
    immutable, consumed = VECTOR["immutable_presentation_receipt"], VECTOR["consumed_presentation_receipt"]
    row = {"challenge_tbs": TBS, "authorized_at": immutable["authorized_at"], "verification_kind": "webauthn",
           "authenticator_counter": 21, "root_proof_digest": immutable["root_proof_digest"]}
    assert w.canonical(effects.immutable_receipt(row)) == w.canonical(immutable)
    row.update(consumed_at=consumed["consumed_at"], effect_result_digest=consumed["owner_result_digest"])
    assert w.canonical(effects.consumed_receipt(row)) == w.canonical(consumed)
    assert effects.consumed_receipt_digest(consumed) == VECTOR["consumed_presentation_receipt_digest"]
    assert w.sha(w.canonical(immutable)) == "sha256:c4679a4ca75e2118d0b68647c9a023a8e431058b12e24e3024813fa405ab1cd6"


@pytest.mark.platform
@pytest.mark.parametrize("capability", sorted(w.DEVICE_JOIN - {join.JOIN}))
def test_production_join_capability_has_no_owner_and_writes_nothing(mesh, capability):
    trust, _, _, domain = mesh
    before = trust.record.read_bytes()
    with pytest.raises(w.AuthorityRefusal, match="^root_effect_owner_unavailable$"):
        trust.policy._root_effects.reserve(capability, join_intent(timed_join(NOW, NOW + timedelta(minutes=10))))
    assert trust.record.read_bytes() == before and not list(domain.iterdir())


@pytest.mark.platform
def test_five_minute_window_boundary_is_checked_before_reserve(mesh):
    trust, _, _, domain = mesh
    coordinator = join_runtime(trust, TestDeployOperation(domain))
    before = trust.record.read_bytes()
    for created, expires, code in ((NOW, NOW + timedelta(minutes=5, microseconds=-1), "authorization_expired"),
                                   (NOW - timedelta(minutes=6), NOW + timedelta(minutes=5), "outside_validity")):
        with pytest.raises(w.AuthorityRefusal, match=f"^{code}$"):
            coordinator.reserve(join.JOIN, join_intent(timed_join(created, expires)))
        assert trust.record.read_bytes() == before and not list(domain.iterdir())
    exact = join_intent(timed_join(NOW - timedelta(minutes=5), NOW + timedelta(minutes=5)))
    reserved = coordinator.reserve(join.JOIN, exact)
    tbs = trust.stored()["root_authorizations"][0]["challenge_tbs"]
    assert tbs["expires_at"] == exact["confirmation_facts"]["authorization_expires_at"]
    assert tbs["target_digest"] == join.join_target_digest(exact)
    assert reserved["device_id"] == "device-1" and reserved["project_id"] is None
    # A changed signed source in the owner row no longer derives the bound target digest.
    path = domain / (reserved["challenge_id"] + ".json")
    saved = w.decode(path.read_bytes())
    path.write_bytes(w.canonical({**saved, "target_source": {**saved["target_source"], "invite_id": "0" * 32}}))
    with pytest.raises(w.AuthorityRefusal, match="^effect_mismatch$"):
        coordinator.begin(reserved["challenge_id"], reserved["challenge_revision"])


@pytest.mark.platform
def test_transition_returns_stored_snapshots_and_tampered_snapshots_refuse(mesh):
    trust, key, root, domain = mesh
    coordinator = runtime(trust, TestDeployOperation(domain))
    projection = coordinator.reserve(CAP, INTENT)
    cid = projection["challenge_id"]
    assert trust.stored()["root_authorizations"][0]["challenge_tbs"]["target_digest"] == effects.four_field_target(INTENT)
    began = coordinator.begin(cid, projection["challenge_revision"])
    tbs = trust.stored()["root_authorizations"][0]["challenge_tbs"]
    coordinator.complete(cid, began["handoff_secret"], prove(key, root, "root_authorization", tbs, counter=3))
    authorized = trust.stored()["root_authorizations"][0]
    assert authorized["immutable_receipt"] == effects.immutable_receipt(authorized)
    assert authorized["immutable_receipt"]["consumed_at"] is None and authorized["consumed_receipt"] is None
    done = coordinator.transition(CAP, cid, exact_binding(tbs))
    row = trust.stored()["root_authorizations"][0]
    assert (done.immutable_receipt, done.consumed_receipt) == (row["immutable_receipt"], row["consumed_receipt"])
    assert done.immutable_receipt == authorized["immutable_receipt"]
    # The activation receipt is fixed in the consume commit, before the owner runs (r23-A).
    assert done.consumed_receipt == {**done.immutable_receipt, "consumed_at": row["consumed_at"],
                                     "owner_result_digest": None}
    assert row["effect_result_digest"] == plain_digest(done.result)
    state = trust.stored()
    state["root_authorizations"][0]["consumed_receipt"]["owner_result_digest"] = w.sha(b"forged")
    trust.record.write_bytes(w.canonical(state))
    # A forged snapshot makes the authority file unreadable: the rooted writer refuses the home.
    with pytest.raises(StorageFormatError, match="^root_migration_incomplete$"):
        coordinator.list()


@pytest.mark.platform
def test_epoch_30_home_refuses_reserve_before_mutation(tmp_path):
    from cryptography.hazmat.primitives.asymmetric import ec

    trust = make_trust(tmp_path / "home", epoch=30)
    bootstrap_v2(trust, ec.generate_private_key(ec.SECP256R1()))
    domain = tmp_path / "domain"
    domain.mkdir(mode=0o700)
    coordinator = runtime(trust, TestDeployOperation(domain))
    before = trust.record.read_bytes()
    with pytest.raises(w.AuthorityRefusal, match="^feature_disabled$"):
        coordinator.reserve(CAP, INTENT)
    assert trust.record.read_bytes() == before and not list(domain.iterdir())


def test_v2_rows_are_required_at_epoch_31_and_refused_below():
    with pytest.raises(w.AuthorityRefusal):
        effects.validate_rows([{key: None for key in effects._ROWS[1]}], set(), receipts=True)
    with pytest.raises(w.AuthorityRefusal):
        effects.validate_rows([{key: None for key in effects._ROWS[2]}], set(), receipts=False)
    effects.validate_rows([], set(), receipts=True)
