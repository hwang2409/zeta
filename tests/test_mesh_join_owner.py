"""The authority-role device-join owner: closed file, seam, certificate admission, and crash cuts.

Every key is generated per test. Owner files are built through the production validator and read back
through the production owner lock; nothing reaches a real home.
"""

from __future__ import annotations

import copy
import os
from datetime import timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tests.test_authority_policy import NOW, b64, make_trust, public
from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
from zeta import storage_format as fmt
from zeta.authority import AuthorityPolicy, store
from zeta.authority import join_facts as join
from zeta.authority import join_owner as owner_module
from zeta.authority import join_records as jr
from zeta.authority import root_effects as effects
from zeta.authority import wire as w
from zeta.authority.join_owner import DeviceJoinOwner
from zeta.core.session_files import atomic_publish_file

# Every test takes the authority lock and the join-owner flock in a temp home.
pytestmark = pytest.mark.platform
JOIN_ID = "00000000000000000000000000000001"
OPERATION = "device-join:" + JOIN_ID
WINDOW = timedelta(days=30)


class Mesh:
    """One epoch-31 authority home with a generated root and device key, a policy, and a join owner."""

    def __init__(self, tmp_path):
        self.trust = make_trust(tmp_path / "home", epoch=31)
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.root = bootstrap_v2(self.trust, self.key)
        self.device = Ed25519PrivateKey.generate()
        self.counter = 3
        self.reopen()

    def reopen(self):
        trust = self.trust
        self.owner = DeviceJoinOwner(trust.home, transaction=lambda: self.policy._transaction(), clock=trust.clock,
                                     certificate_window=WINDOW)
        self.policy = AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=effects.RootEffectRegistry({
            join.JOIN: effects.Registration(join.EFFECT_KINDS[join.JOIN], lambda _home: self.owner,
                                            join.join_target_digest, join.join_result_digest)}))
        self.coordinator = self.policy._root_effects
        return self

    @property
    def file(self):
        return self.trust.home / "mesh" / jr.FILE

    def owner_bytes(self):
        return self.file.read_bytes()

    def next_counter(self):
        self.counter += 1
        return self.counter

    def certificate_tbs(self, **updates):
        return {"version": 1, "kind": "device", "principal": "device", "subject_key_id": w.sha(public(self.device)),
                "subject_public_key": b64(public(self.device)), "authority_ceiling": ["trusted_agent"],
                "capability_ceiling": ["peer.request", "status.publish"], "source_ceiling": ["mesh_device"],
                "target_ceiling": {"device_ids": ["device-1"], "project_ids": ["project-1"]},
                "not_before": w.ts(NOW), "not_after": w.ts(NOW + WINDOW),
                "issuer_root_key_id": self.root["root_key_id"], **updates}

    def authorization(self, tbs=None, *, created=NOW, **updates):
        state = self.trust.stored()
        head = state["policy_head"]
        expires = w.ts(created + timedelta(minutes=10))
        subject = w.sha(public(self.device))
        facts = {"kind": join.JOIN, "join_id": JOIN_ID, "device_id": "device-1", "device_class": "restricted_workstation",
                 "device_subject_key_id": subject, "certificate_capabilities": ["peer.request", "status.publish"],
                 "policy_id": "local-policy", "policy_revision": head["revision"],
                 "manifest_project_ids": ["project-1"], "manifest_launcher_ids": ["launcher-1"],
                 "manifest_profile_ids": ["profile-1"], "relay_origin": "https://relay.example",
                 "relay_capabilities": ["relay_authority_envelope_v1", "relay_join_canary_v1"],
                 "pairing_transcript_digest": w.sha(b"transcript"), "authorization_expires_at": expires}
        value = {"version": 1, "join_id": JOIN_ID, "invite_id": "0" * 31 + "2", "csr_digest": w.sha(b"csr"),
                 "pairing_transcript_digest": facts["pairing_transcript_digest"],
                 "operator_root_key_id": self.root["root_key_id"], "recovery_generation": 1,
                 "authority_security_digest": store.security_head(state).digest, "authority_generation": 1,
                 "policy_id": "local-policy", "policy_revision": head["revision"], "policy_digest": head["policy_digest"],
                 "front_door_certificate_id": w.sha(b"front door"),
                 "device_certificate_tbs_digest": w.object_digest("certificate", tbs or self.certificate_tbs()),
                 "node_manifest_digest": w.sha(b"manifest"),
                 "relay_restrictions": {"server": "https://relay.example", "machine_slug": "device-1",
                                        "operation_id": OPERATION, "device_subject_key_id": subject,
                                        "capabilities": facts["relay_capabilities"], "max_credential_generations": 4,
                                        "not_after": expires},
                 "confirmation_facts": facts, "created_at": w.ts(created), "authorization_expires_at": expires,
                 **updates}
        value["join_authorization_id"] = "sha256:" + "0" * 64
        value["join_authorization_id"] = join.join_authorization_id(value)
        return value

    def keys_bound_file(self, authorization):
        """A `keys_bound` reservation and record, validated by the production file validator before it lands."""
        facts = authorization["confirmation_facts"]
        reservation = {"operation_id": OPERATION, "operator_root_key_id": self.root["root_key_id"],
                       "device_class": facts["device_class"], "join_profile_id": "profile-1",
                       "policy_id": authorization["policy_id"], "policy_revision": authorization["policy_revision"],
                       "policy_digest": authorization["policy_digest"], "policy_facts_digest": w.sha(b"policy facts"),
                       "reservation_revision": 1, "grant": None, "grant_digest": None, "state": "keys_bound",
                       "bound_key_ids": {"device_subject_key_id": facts["device_subject_key_id"],
                                         "pairing_device_key_id": w.sha(b"pairing key")},
                       "created_at": w.ts(NOW), "expires_at": w.ts(NOW + timedelta(minutes=10))}
        reservation["reservation_id"] = jr.reservation_id(reservation)
        reservation["grant_tbs"] = {"version": 1, "invite_id": authorization["invite_id"],
                                    "front_door_certificate_id": authorization["front_door_certificate_id"],
                                    "issued_at": reservation["created_at"], "expires_at": reservation["expires_at"],
                                    **{key: reservation[key] for key in jr._GRANT_COPIES.split()}}
        reservation["grant_tbs_digest"] = jr.grant_tbs_digest(reservation["grant_tbs"])
        record = dict.fromkeys(jr._RECORD.split())
        record.update(version=1, operation_kind="join", operation_id=OPERATION, join_id=JOIN_ID, device_id="device-1",
                      reservation_id=reservation["reservation_id"], revision=2, state="keys_bound",
                      staged_device_subject_key_id=facts["device_subject_key_id"],
                      staged_pairing_device_key_id=w.sha(b"pairing key"), staged_key_generation=1,
                      launcher_gate="absent", created_at=w.ts(NOW), updated_at=w.ts(NOW),
                      expires_at=w.ts(NOW + timedelta(minutes=10)))
        return {"version": 1, "role": "authority", "operator_root_key_id": self.root["root_key_id"],
                "registry_revision": 1, "updated_at": w.ts(NOW), "reservations": {OPERATION: reservation},
                "enrolled": {}, "joins": [record], "tombstones": []}

    def write(self, data):
        jr.validate(data, self.trust.clock())
        fd = os.open(self.trust.home / "mesh", os.O_RDONLY | os.O_DIRECTORY)
        try:
            atomic_publish_file(fd, jr.FILE, w.canonical(data))
        finally:
            os.close(fd)

    def owner_file(self):
        """Read back through the production owner lock (authority lock first)."""
        with self.policy._transaction(), self.owner._locked() as file:
            return copy.deepcopy(file.data)

    def bound(self, **updates):
        authorization = self.authorization(**updates)
        self.write(self.keys_bound_file(authorization))
        self.owner.bind_authorization(authorization, self.certificate_tbs())
        return authorization

    def intent(self, authorization):
        return {"operation_id": OPERATION, "effect_kind": join.EFFECT_KINDS[join.JOIN],
                "effect_id": authorization["join_authorization_id"],
                "target": {"device_id": "device-1", "project_id": None, "session_id": None, "attention_id": None},
                "target_source": authorization, "confirmation_facts": authorization["confirmation_facts"],
                "payload_digest": join.join_payload_digest(authorization)}

    def authorized(self, authorization):
        reserved = self.coordinator.reserve(join.JOIN, self.intent(authorization))
        cid = reserved["challenge_id"]
        began = self.coordinator.begin(cid, reserved["challenge_revision"])
        row = next(item for item in self.trust.stored()["root_authorizations"] if item["challenge_id"] == cid)
        assertion = prove(self.key, self.root, "root_authorization", row["challenge_tbs"], counter=self.next_counter())
        self.coordinator.complete(cid, began["handoff_secret"], assertion)
        return cid, {key: row["challenge_tbs"][key] for key in effects._BINDING.split()}

    def root_row(self, cid):
        return next(row for row in self.trust.stored()["root_authorizations"] if row["challenge_id"] == cid)

    def certificates(self):
        return [row for row in self.trust.stored()["certificates"] if store._effect_receipt(row) is not None]

    def head_change(self):
        """Install one front-door certificate under the root: the security head digest moves."""
        tbs = self.trust.certificate(issuer_root_key_id=self.root["root_key_id"])["tbs"]
        revision = self.trust.policy.inspect().state_revision
        with self.trust.policy._offline_setup() as auth:
            self.trust.policy.install_certificate(
                {"tbs": tbs, "root_proof": prove(self.key, self.root, "certificate", tbs, counter=self.next_counter())},
                revision, auth)


@pytest.fixture
def mesh(tmp_path):
    owner_module._QUARANTINED.clear()
    try:
        yield Mesh(tmp_path)
    finally:
        owner_module._QUARANTINED.clear()


def latch_repair(mesh, monkeypatch):
    # test-contract: seam stop the live repair worker so a fresh coordinator proves recovery at the cut.
    monkeypatch.setattr(mesh.coordinator, "_schedule_repair", lambda: setattr(mesh.coordinator, "_unavailable", True))


def test_first_join_activates_one_certificate_from_its_consumed_receipt(mesh):
    authorization = mesh.bound()
    cid, binding = mesh.authorized(authorization)
    authorized = mesh.root_row(cid)
    assert authorized["consumed_receipt"] is None and mesh.certificates() == []
    done = mesh.coordinator.transition(join.JOIN, cid, binding)
    row = mesh.root_row(cid)
    # r23-A: the activation receipt was fixed in the consume commit, with no owner result in it.
    assert row["consumed_receipt"] == {**row["immutable_receipt"], "consumed_at": row["consumed_at"],
                                       "owner_result_digest": None}
    assert done.result["outcome"] == "activated" and done.result["failure"] is None
    assert row["state"] == "complete" and row["effect_result_digest"] == join.join_result_digest(done.result)
    assert row["effect_result_digest"] != w.sha(w.canonical(done.result))
    [cert] = mesh.certificates()
    assert cert["certificate_id"] == authorization["device_certificate_tbs_digest"] == done.result["device_certificate_id"]
    assert cert["proof_receipt"] == {"kind": "root_effect", "challenge_id": cid, "receipt_id": row["receipt_id"],
                                     "consumed_receipt_digest": effects.consumed_receipt_digest(row["consumed_receipt"]),
                                     "capability": join.JOIN, "effect_kind": "device_join_activation",
                                     "effect_id": authorization["join_authorization_id"],
                                     "root_key_id": mesh.root["root_key_id"], "supersedes": None}
    assert done.result["certificate_recorded_at"] == cert["recorded_at"] and cert["status"] == "active"
    assert cert["certificate_id"] in store.security_head(mesh.trust.stored()).active_enrollments
    data = mesh.owner_file()
    [record] = data["joins"]
    assert record["state"] == "complete" and record["owner_result"] == done.result
    assert record["root_effect"]["result_digest"] == row["effect_result_digest"]
    assert data["reservations"] == {}
    entry = data["enrolled"]["device-1"]
    assert entry["certificate_id"] == cert["certificate_id"] and entry["state"] == "enrolled"
    assert (entry["relay_machine_id"], entry["relay_credential_generation"]) == (None, None)
    assert not jr.relay_ready(entry)
    before = (mesh.trust.record.read_bytes(), mesh.owner_bytes())
    assert mesh.coordinator.transition(join.JOIN, cid, binding) == done
    assert mesh.reopen().owner.recover(cid) == done.result
    assert (mesh.trust.record.read_bytes(), mesh.owner_bytes()) == before


def test_bind_is_idempotent_and_refuses_other_bytes_clock_and_shape(mesh):
    authorization = mesh.authorization()
    mesh.write(mesh.keys_bound_file(authorization))
    early = mesh.certificate_tbs(not_before=w.ts(NOW + timedelta(microseconds=1)))
    future = mesh.authorization(early, created=NOW + timedelta(microseconds=1))
    before = mesh.owner_bytes()
    with pytest.raises(w.AuthorityRefusal, match="^authorization_not_yet_valid$"):
        mesh.owner.bind_authorization(future, early)
    for bad in ({**authorization, "recovery_generation": 0}, {**authorization, "authority_generation": 0},
                {**authorization, "join_authorization_id": w.sha(b"other")}):
        with pytest.raises(w.AuthorityRefusal):
            mesh.owner.bind_authorization(bad, mesh.certificate_tbs())
    with pytest.raises(w.AuthorityRefusal, match="^effect_mismatch$"):
        wide = mesh.certificate_tbs(not_after=w.ts(NOW + WINDOW + timedelta(microseconds=1)))
        mesh.owner.bind_authorization(mesh.authorization(wide), wide)
    assert mesh.owner_bytes() == before
    mesh.owner.bind_authorization(authorization, mesh.certificate_tbs())
    bound = mesh.owner_bytes()
    mesh.owner.bind_authorization(authorization, mesh.certificate_tbs())
    assert mesh.owner_bytes() == bound
    other = mesh.authorization(node_manifest_digest=w.sha(b"other manifest"))
    with pytest.raises(w.AuthorityRefusal, match="^operation_conflict$"):
        mesh.owner.bind_authorization(other, mesh.certificate_tbs())
    assert mesh.owner_bytes() == bound
    [record] = mesh.owner_file()["joins"]
    assert record["device_certificate_tbs"] == mesh.certificate_tbs() and record["state"] == "keys_bound"


@pytest.mark.parametrize("damage", ["half_relay", "tbs_missing", "tbs_tampered", "unknown_key"])
def test_owner_file_that_breaks_the_closed_shape_refuses_on_read(mesh, damage):
    mesh.bound()
    data = mesh.owner_file()
    record = data["joins"][0]
    if damage == "half_relay":
        entry = dict.fromkeys(jr._ENTRY.split())
        entry.update(device_id="device-2", join_id="0" * 31 + "9", join_authorization_id=w.sha(b"a"),
                     subject_key_id=w.sha(b"b"), key_generation=1, certificate_id=w.sha(b"c"),
                     relay_machine_id="1" * 32, device_class="dedicated_node", join_profile_id="profile-1",
                     certificate_capabilities=["peer.request"], scope_digest=w.sha(b"d"), state="enrolled",
                     enrolled_at=w.ts(NOW), last_operation_id="device-join:" + "0" * 31 + "9")
        data["enrolled"]["device-2"] = entry
    elif damage == "tbs_missing":
        record["device_certificate_tbs"] = None
    elif damage == "tbs_tampered":
        record["device_certificate_tbs"]["not_after"] = w.ts(NOW + timedelta(days=1))
    else:
        record["extra"] = None
    with pytest.raises(w.AuthorityRefusal):
        jr.validate(data, NOW)
    fd = os.open(mesh.trust.home / "mesh", os.O_RDONLY | os.O_DIRECTORY)
    try:
        atomic_publish_file(fd, jr.FILE, w.canonical(data))
    finally:
        os.close(fd)
    with pytest.raises(w.AuthorityRefusal, match="^state_unavailable$"):
        mesh.owner_file()
    if damage == "half_relay":
        data["enrolled"]["device-2"]["relay_credential_generation"] = 1
        jr.validate(data, NOW)


def test_seam_refuses_changed_source_unlisted_cas_and_early_recover(mesh):
    authorization = mesh.bound()
    changed = {**authorization, "csr_digest": w.sha(b"other csr")}
    changed["join_authorization_id"] = join.join_authorization_id(changed)
    before = mesh.owner_bytes()
    with pytest.raises(w.AuthorityRefusal, match="^operation_conflict$"):
        mesh.coordinator.reserve(join.JOIN, mesh.intent(changed))
    assert mesh.owner_bytes() == before
    mesh.coordinator.list()  # reconcile removes the coordinator's `preparing` row
    assert mesh.trust.stored()["root_authorizations"] == []
    with pytest.raises(w.AuthorityRefusal):
        mesh.coordinator.reserve(join.JOIN, {**mesh.intent(authorization),
                                             "target": {"device_id": "device-1", "project_id": "project-1",
                                                        "session_id": None, "attention_id": None}})
    reserved = mesh.coordinator.reserve(join.JOIN, mesh.intent(authorization))
    cid = reserved["challenge_id"]
    created = mesh.owner_bytes()
    with mesh.policy._transaction(), mesh.owner.lock(cid) as handle:
        revision = handle.read()["owner_revision"]
        for changes in ({"state": "complete", "result_digest": w.sha(b"x")}, {"state": "consuming"},
                        {"state": "authorized", "receipt_id": w.sha(b"r"), "extra": 1}):
            with pytest.raises(w.AuthorityRefusal, match="^effect_mismatch$"):
                handle.cas(revision, **changes)
        with pytest.raises(w.AuthorityRefusal, match="^effect_mismatch$"):
            handle.cas(revision + 1, state="authorized", receipt_id=w.sha(b"r"))
    with pytest.raises(w.AuthorityRefusal, match="^effect_mismatch$"):
        mesh.owner.recover(cid)
    assert mesh.owner_bytes() == created and cid not in owner_module._QUARANTINED


def test_reserve_refuses_a_future_authorization_before_any_row(mesh):
    future = NOW + timedelta(microseconds=1)
    tbs = mesh.certificate_tbs(not_before=w.ts(future))
    authorization = mesh.authorization(tbs, created=future)
    mesh.write(mesh.keys_bound_file(authorization))
    before = (mesh.trust.record.read_bytes(), mesh.owner_bytes())
    with pytest.raises(w.AuthorityRefusal, match="^authorization_not_yet_valid$"):
        mesh.coordinator.reserve(join.JOIN, mesh.intent(authorization))
    assert (mesh.trust.record.read_bytes(), mesh.owner_bytes()) == before
    mesh.trust.clock.now = future
    mesh.owner.bind_authorization(authorization, tbs)
    assert mesh.coordinator.reserve(join.JOIN, mesh.intent(authorization))["state"] == "pending"


@pytest.mark.parametrize("cut", ["G1", "G2", "G3", "G4"])
def test_crash_cuts_restart_to_one_certificate_and_one_result_digest(mesh, monkeypatch, cut):
    authorization = mesh.bound()
    cid, binding = mesh.authorized(authorization)
    latch_repair(mesh, monkeypatch)
    real_publish, real_commit = store.atomic_publish_file, store.Transaction.commit
    real_owner_publish = owner_module.atomic_publish_file

    def authority_publish(fd, name, raw):
        if b'"kind":"root_effect"' in raw:
            raise OSError("cut G2")
        return real_publish(fd, name, raw)

    def owner_publish(fd, name, raw):
        if b'"outcome":' in raw:
            raise OSError("cut G3")
        return real_owner_publish(fd, name, raw)

    def authority_commit(tx, state, stamp):
        if any(row["state"] == "complete" for row in state["root_authorizations"]):
            raise OSError("cut G4")
        return real_commit(tx, state, stamp)

    with monkeypatch.context() as patch:
        if cut == "G1":
            # test-contract: seam the owner process stops after the consume commit and before recover.
            patch.setattr(mesh.owner, "recover", lambda _cid: (_ for _ in ()).throw(OSError("cut G1")))
        elif cut == "G2":
            patch.setattr(store, "atomic_publish_file", authority_publish)
        elif cut == "G3":
            patch.setattr(owner_module, "atomic_publish_file", owner_publish)
        else:
            patch.setattr(store.Transaction, "commit", authority_commit)
        with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
            mesh.coordinator.transition(join.JOIN, cid, binding)
    row = mesh.root_row(cid)
    assert row["state"] == "consumed" and row["consumed_receipt"] is not None
    assert len(mesh.certificates()) == (1 if cut in {"G3", "G4"} else 0)
    state = mesh.owner_file()["joins"][0]["root_effect"]["state"]
    assert state == ("complete" if cut == "G4" else "consuming")
    if cut == "G3":
        # r24-B: an existing admission is found first; a later head change does not refuse it.
        mesh.head_change()
    done = mesh.reopen().coordinator.transition(join.JOIN, cid, binding)
    assert done.result["outcome"] == "activated"
    assert len(mesh.certificates()) == 1
    assert mesh.root_row(cid)["effect_result_digest"] == join.join_result_digest(done.result)
    assert mesh.owner_file()["enrolled"]["device-1"]["certificate_id"] == done.result["device_certificate_id"]


def test_drift_between_consume_and_recover_is_a_refused_result_with_no_certificate(mesh, monkeypatch):
    authorization = mesh.bound()
    cid, binding = mesh.authorized(authorization)
    latch_repair(mesh, monkeypatch)
    with monkeypatch.context() as patch:
        # test-contract: seam the owner process stops after the consume commit and before recover.
        patch.setattr(mesh.owner, "recover", lambda _cid: (_ for _ in ()).throw(OSError("cut G6")))
        with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
            mesh.coordinator.transition(join.JOIN, cid, binding)
    mesh.head_change()
    done = mesh.reopen().coordinator.transition(join.JOIN, cid, binding)
    assert done.result == {**done.result, "outcome": "refused", "failure": "head_changed",
                           "certificate_recorded_at": None}
    assert mesh.certificates() == [] and mesh.root_row(cid)["state"] == "complete"
    data = mesh.owner_file()
    record = data["joins"][0]
    assert record["state"] == "invalidated" and record["failure"] == "head_changed" and data["enrolled"] == {}
    assert OPERATION in data["reservations"]  # the slot stays occupied until a proved release


def test_store_admits_one_certificate_per_receipt_and_refuses_forged_provenance(mesh):
    authorization = mesh.bound()
    cid, binding = mesh.authorized(authorization)
    mesh.coordinator.transition(join.JOIN, cid, binding)
    [cert] = mesh.certificates()
    other = mesh.certificate_tbs(not_after=w.ts(NOW + timedelta(days=1)),
                                 subject_key_id=w.sha(public(key := Ed25519PrivateKey.generate())),
                                 subject_public_key=b64(public(key)))
    with mesh.policy._transaction() as tx:
        state = tx.read()
        before = mesh.trust.record.read_bytes()
        with pytest.raises(w.AuthorityRefusal, match="^operation_conflict$"):
            store.admit_effect_certificate(tx, state, tbs=other, proof_receipt=cert["proof_receipt"], now=NOW,
                                           max_duration=WINDOW)
        assert store.admit_effect_certificate(tx, state, tbs=cert["tbs"], proof_receipt=cert["proof_receipt"],
                                              now=NOW, max_duration=WINDOW) == cert["certificate_id"]
        assert mesh.trust.record.read_bytes() == before
        # r23-C.2: a provenance row this transaction did not read needs its receipt still `consumed`.
        forged = {"certificate_id": w.object_digest("certificate", other), "tbs": other, "status": "active",
                  "recorded_at": w.ts(NOW), "status_at": w.ts(NOW),
                  "proof_receipt": {**cert["proof_receipt"], "challenge_id": "f" * 32, "receipt_id": w.sha(b"r"),
                                    "consumed_receipt_digest": w.sha(b"c"), "effect_id": w.sha(b"e")}}
        state["certificates"].append(forged)
        with pytest.raises(w.AuthorityRefusal, match="^certificate_receipt_mismatch$"):
            tx.commit(state, w.ts(NOW))
        assert mesh.trust.record.read_bytes() == before
    # A forged binding to an existing receipt makes the whole store unreadable.
    stored = mesh.trust.stored()
    stored["certificates"][-1]["proof_receipt"]["consumed_receipt_digest"] = w.sha(b"forged")
    with pytest.raises(w.AuthorityRefusal):
        store.validate(stored, witnessed=True, status_facts=True, rooted=True, control=True, device_join=True)
    # An epoch-30 reader never accepts the variant, and an epoch-30 writer cannot admit.
    with pytest.raises(w.AuthorityRefusal):
        store.validate(mesh.trust.stored(), witnessed=True, status_facts=True, rooted=True, control=True,
                       device_join=False)
    with mesh.policy._transaction() as tx:
        state = tx.read()
        tx.epoch = 30
        with pytest.raises(w.AuthorityRefusal, match="^feature_disabled$"):
            store.admit_effect_certificate(tx, state, tbs=cert["tbs"], proof_receipt=cert["proof_receipt"], now=NOW,
                                           max_duration=WINDOW)


def test_revocation_of_a_certificate_matches_its_whole_lineage(mesh):
    authorization = mesh.bound()
    cid, binding = mesh.authorized(authorization)
    mesh.coordinator.transition(join.JOIN, cid, binding)
    state = mesh.trust.stored()
    [cert] = mesh.certificates()
    index = store.certificate_index(state)
    assert store.lineage(index, cert) == [cert]
    successor = {**cert, "certificate_id": w.sha(b"successor"),
                 "proof_receipt": {**cert["proof_receipt"], "supersedes": cert["certificate_id"]}}
    index[successor["certificate_id"]] = successor
    assert store.lineage(index, successor) == [successor, cert]
    rows = {("certificate", cert["certificate_id"]): "2026-12-24T00:00:00.000000Z"}
    assert store.matched_revocations(successor, rows, index) == ["2026-12-24T00:00:00.000000Z"]
    loop = {**cert, "proof_receipt": {**cert["proof_receipt"], "supersedes": cert["certificate_id"]}}
    with pytest.raises(w.AuthorityRefusal, match="^invalid_store$"):
        store.lineage({cert["certificate_id"]: loop}, loop)


def test_epoch_30_reader_refuses_a_joined_authority_file_and_the_owner_is_disabled(mesh, tmp_path):
    authorization = mesh.bound()
    cid, binding = mesh.authorized(authorization)
    mesh.coordinator.transition(join.JOIN, cid, binding)
    joined = mesh.trust.stored()
    # The epoch-30 validator never accepts root-effect provenance as a root proof.
    with pytest.raises(w.AuthorityRefusal):
        store.validate(joined, witnessed=True, status_facts=True, rooted=True, control=True, device_join=False)
    store.validate(joined, witnessed=True, status_facts=True, rooted=True, control=True, device_join=True)
    old = make_trust(tmp_path / "old", epoch=30)
    bootstrap_v2(old, ec.generate_private_key(ec.SECP256R1()))
    before = old.record.read_bytes()
    owner = DeviceJoinOwner.production(old.home)
    for call in (lambda: owner.bind_authorization(authorization, mesh.certificate_tbs()), lambda: owner.recover(cid)):
        with pytest.raises(w.AuthorityRefusal, match="^feature_disabled$"):
            call()
    assert old.record.read_bytes() == before and not (old.home / "mesh" / jr.FILE).exists()


def test_production_registry_resolves_the_join_owner(tmp_path):
    registration = effects.PRODUCTION_OWNERS._entry(join.JOIN, "device_join_activation")
    assert isinstance(registration.reopen(tmp_path), DeviceJoinOwner)
    assert registration.target_digest is join.join_target_digest
    assert registration.result_digest is join.join_result_digest
    result = {"version": 1, "kind": "device_join_activation", "outcome": "refused", "operation_id": OPERATION,
              "effect_id": w.sha(b"e"), "device_id": "device-1", "device_certificate_id": w.sha(b"c"),
              "certificate_recorded_at": None, "failure": "head_changed"}
    assert join.join_result_digest(result) == w.sha(b"zeta.mesh.device-join-owner-result.v1\0" + w.canonical(result))
    for bad in ({**result, "failure": None}, {**result, "certificate_recorded_at": w.ts(NOW)}, {**result, "x": 1}):
        with pytest.raises(w.AuthorityRefusal):
            effects.PRODUCTION_OWNERS.result_digest(join.JOIN, "device_join_activation", bad)


def _v1_row(state):
    """One pending epoch-30 root row, as an older writer stored it."""
    from tests.test_mesh_root_effects import CAP, FACTS, KIND

    cid = "0" * 32
    tbs = {"version": 1, "challenge_id": cid, "challenge_nonce": b64(b"n" * 32), "created_at": w.ts(NOW),
           "expires_at": w.ts(NOW + effects.WINDOW), "root_key_id": store.active_root(state, "operator_root")["key_id"],
           "authority_security_digest": store.security_head(state).digest, "policy_id": "local-policy",
           "policy_revision": 1, "operation_id": "exact-operation", "target_digest": w.sha(b"target"),
           "payload_digest": w.sha(b"demo"), "effect_kind": KIND, "effect_id": "deploy-1", "confirmation_facts": FACTS,
           "capability": CAP}
    tbs["effect_digest"] = effects.digest_effect(tbs)
    row = dict.fromkeys(effects._ROWS[1])
    return {**row, "version": 1, "challenge_id": cid, "challenge_revision": 1, "challenge_tbs": tbs, "state": "pending"}


@pytest.mark.parametrize("present", [False, True])
def test_advance_to_31_refuses_while_root_rows_exist(tmp_path, present):
    trust = make_trust(tmp_path / "home", epoch=30)
    bootstrap_v2(trust, ec.generate_private_key(ec.SECP256R1()))
    state = trust.stored()
    rows = [_v1_row(state)] if present else []
    state["root_authorizations"] = rows
    fd = os.open(trust.home / "mesh", os.O_RDONLY | os.O_DIRECTORY)
    try:
        atomic_publish_file(fd, "authority.json", w.canonical(state))
    finally:
        os.close(fd)
    before = trust.record.read_bytes()
    if rows:
        with pytest.raises(fmt.StorageFormatError, match="^root_authorizations_present$"):
            fmt.advance(trust.home, expected_epoch=30, target_epoch=31)
        assert fmt.verify(trust.home).writer_epoch == 30 and trust.record.read_bytes() == before
    else:
        fmt.advance(trust.home, expected_epoch=30, target_epoch=31)
        assert fmt.verify(trust.home).writer_epoch == 31


@pytest.mark.parametrize("capability", sorted(w.DEVICE_JOIN))
def test_join_capabilities_take_only_the_device_target(capability):
    target = {"device_id": "device-1", "project_id": None, "session_id": None, "attention_id": None}
    w.target(target, capability)
    for key in ("project_id", "session_id", "attention_id"):
        with pytest.raises(w.AuthorityRefusal):
            w.target({**target, key: "project-1"}, capability)


def test_join_facts_take_one_to_32_manifest_projects(mesh):
    facts = mesh.authorization()["confirmation_facts"]
    for count, accepted in ((0, False), (1, True), (32, True), (33, False)):
        changed = {**facts, "manifest_project_ids": [f"project-{index:02d}" for index in range(count)]}
        if accepted:
            effects.confirmation_facts(join.JOIN, changed)
        else:
            with pytest.raises(w.AuthorityRefusal):
                effects.confirmation_facts(join.JOIN, changed)


@pytest.mark.parametrize("relay", [True, False])
def test_max_grammar_enrolled_entry_fits_the_entry_cap(relay):
    digest, device = "sha256:" + "f" * 64, "a" + "b" * 62 + "c"
    entry = {"device_id": device, "join_id": "f" * 32, "join_authorization_id": digest, "subject_key_id": digest,
             "key_generation": w.MAX_INTEGER, "certificate_id": digest,
             "relay_machine_id": "f" * 32 if relay else None, "relay_credential_generation": w.MAX_INTEGER if relay else None,
             "device_class": "development_workstation", "join_profile_id": "o" * 128,
             "certificate_capabilities": ["peer.request", "status.publish"], "scope_digest": digest,
             "state": "revocation_pending", "enrolled_at": w.ts(NOW), "rotated_at": None,
             "last_operation_id": "device-join:" + "f" * 32}
    data = {"version": 1, "role": "authority", "operator_root_key_id": digest, "registry_revision": 1,
            "updated_at": w.ts(NOW), "reservations": {}, "enrolled": {device: entry}, "joins": [], "tombstones": []}
    assert jr.validate(data, NOW)["enrolled"][device] == entry
    assert len(w.canonical(entry)) <= jr.ENTRY_BYTES == 1152
    # One byte past the grammar maximum (a 129-character profile id) refuses on read.
    with pytest.raises(w.AuthorityRefusal):
        jr.validate({**data, "enrolled": {device: {**entry, "join_profile_id": "o" * 129}}}, NOW)
