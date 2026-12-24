"""Only an injected durable owner can reach the root effect coordinator."""

import os
from contextlib import contextmanager
from threading import Lock

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from tests.test_authority_policy import make_trust
from tests.test_mesh_authority_upgrade import bootstrap_v2, prove
from zeta.authority import AuthorityPolicy, store
from zeta.authority import root_effects as effects
from zeta.authority import wire as w
from zeta.core.session_files import atomic_publish_file

CAP = "deploy.production"
KIND = "deploy_operation"
FACTS = {"kind": CAP, "environment": "production", "revision": "revision-1",
         "rollback": {"mode": "revision", "revision": "revision-0"}}
INTENT = {"operation_id": "exact-operation", "effect_id": "deploy-1", "effect_kind": KIND,
          "target": {"device_id": "receiver", "project_id": "example", "session_id": None, "attention_id": None},
          "payload_digest": w.sha(b"demo"), "confirmation_facts": FACTS}
TRUSTED = effects.ControllerAccess(True, "trusted_controller", True)


class TestDeployOperation:
    """Fake domain: the mutation is a durable result in its existing op file."""

    __test__ = False

    def __init__(self, directory, injector=None):
        self.directory = directory
        self.injector = injector or (lambda _changes: None)
        self.mutex = Lock()

    @contextmanager
    def lock(self, cid):
        with self.mutex:
            yield _Reservation(self, cid)

    def recover(self, cid):
        assert not store.authority_held()
        with self.lock(cid) as reservation:
            row = reservation.read()
            assert row["state"] in {"consuming", "complete"}
            if row["state"] == "complete":
                return row["result"]
            result = {"attempt": row["attempt_key"], "deployed": 1}
            reservation.cas(row["owner_revision"], state="complete", result=result,
                            result_digest=w.sha(w.canonical(result)))
            return result


class _Reservation:
    def __init__(self, owner, cid):
        self.owner = owner
        self.name = cid + ".json"

    def read(self):
        try:
            return w.decode((self.owner.directory / self.name).read_bytes())
        except FileNotFoundError:
            return None

    def create(self, data):
        assert self.read() is None
        self._write(data)

    def cas(self, revision, **changes):
        row = self.read()
        assert row["owner_revision"] == revision
        self.owner.injector(changes)
        self._write({**row, **changes, "owner_revision": revision + 1})

    def _write(self, data):
        fd = os.open(self.owner.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            atomic_publish_file(fd, self.name, w.canonical(data))
        finally:
            os.close(fd)


@pytest.fixture
def mesh(tmp_path):
    trust = make_trust(tmp_path / "home", epoch=28)
    key = ec.generate_private_key(ec.SECP256R1())
    root = bootstrap_v2(trust, key)
    domain = tmp_path / "domain"
    domain.mkdir(mode=0o700)
    return trust, key, root, domain


def runtime(trust, owner):
    return AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=effects.RootEffectRegistry({
        CAP: effects.Registration(KIND, lambda: owner),
    }))._root_effects


def authorize(runtime, trust, key, root):
    projection = runtime.reserve(CAP, INTENT)
    assert projection["confirmation_facts"] == FACTS
    cid = projection["challenge_id"]
    handoff = TRUSTED.begin(runtime, cid, projection["challenge_revision"])
    assert handoff["handoff_secret"].encode() not in trust.record.read_bytes()
    tbs = trust.stored()["root_authorizations"][0]["challenge_tbs"]
    assertion = prove(key, root, "root_authorization", tbs, counter=3)
    return tbs, handoff, assertion


def exact_binding(tbs):
    return {key: tbs[key] for key in effects._BINDING.split()}


@pytest.mark.platform
@pytest.mark.parametrize("capability", sorted(w.ROOT_ONLY))
def test_production_has_no_material_root_effect_owner(mesh, capability):
    trust, _, _, domain = mesh
    before = trust.record.read_bytes()
    with pytest.raises(w.AuthorityRefusal, match="^root_effect_owner_unavailable$"):
        trust.policy._root_effects.reserve(capability, {})
    assert not list(domain.iterdir())
    assert trust.record.read_bytes() == before


@pytest.mark.platform
@pytest.mark.parametrize("negotiated, classification, permitted", [
    (False, "trusted_controller", True), (True, "ordinary", True), (True, "trusted_controller", False),
])
def test_secret_bearing_controller_requires_all_three_checks(mesh, negotiated, classification, permitted):
    trust, _, _, domain = mesh
    policy = runtime(trust, TestDeployOperation(domain))
    pending = policy.reserve(CAP, INTENT)
    before = trust.record.read_bytes()
    with pytest.raises(w.AuthorityRefusal, match="^controller_required$"):
        effects.ControllerAccess(negotiated, classification, permitted).begin(
            policy, pending["challenge_id"], pending["challenge_revision"])
    assert trust.record.read_bytes() == before


@pytest.mark.platform
def test_reservation_one_receipt_cancel_and_no_raw_proof(mesh):
    trust, key, root, domain = mesh
    coordinator = runtime(trust, TestDeployOperation(domain))
    tbs, handoff, assertion = authorize(coordinator, trust, key, root)
    cid = tbs["challenge_id"]
    assert coordinator.reserve(CAP, INTENT)["challenge_id"] == cid
    with pytest.raises(w.AuthorityRefusal, match="^operation_conflict$"):
        coordinator.reserve(CAP, {**INTENT, "payload_digest": w.sha(b"different")})
    assert coordinator.list()["rows"][0]["confirmation_facts"] == FACTS
    auth = TRUSTED.complete(coordinator, cid, handoff["handoff_secret"], assertion)
    duplicate = TRUSTED.complete(coordinator, cid, handoff["handoff_secret"], assertion)
    assert duplicate == {**auth, "duplicate": True}
    assert auth["confirmation_facts"] == FACTS and auth["state"] == "authorized"
    assert assertion["signature"].encode() not in trust.record.read_bytes()
    cancel = TRUSTED.cancel(coordinator, cid, auth["challenge_revision"])
    assert cancel["state"] == "canceled_after_authorization"
    with pytest.raises(w.AuthorityRefusal, match="^authorization_canceled$"):
        coordinator.consume(CAP, cid, exact_binding(tbs), auth["receipt_id"])
    assert w.decode((domain / (cid + ".json")).read_bytes())["state"] == "canceled_after_authorization"


@pytest.mark.platform
@pytest.mark.parametrize("cut", ["A2", "C2"])
def test_restarted_owner_repairs_half_state_without_replaying_effect(mesh, monkeypatch, cut):
    trust, key, root, domain = mesh
    real_commit = store.Transaction.commit
    owner = TestDeployOperation(domain)
    coordinator = runtime(trust, owner)
    tbs, handoff, assertion = authorize(coordinator, trust, key, root)
    cid = tbs["challenge_id"]

    # Disable live retry in this test to exercise a restart at the exact cut.
    # The next coordinator and next domain adapter reopen the two persisted files.
    def latch():
        coordinator._unavailable = True

    # test-contract: seam stop the live repair worker to prove recovery in a fresh coordinator.
    monkeypatch.setattr(coordinator, "_schedule_repair", latch)
    if cut == "A2":
        def fail(changes):
            if changes["state"] == "authorized":
                raise OSError("cut before A2")

        owner.injector = fail
        with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
            TRUSTED.complete(coordinator, cid, handoff["handoff_secret"], assertion)
    else:
        auth = TRUSTED.complete(coordinator, cid, handoff["handoff_secret"], assertion)

        def fail(tx, state, stamp):
            if state["root_authorizations"][0]["state"] == "consumed":
                raise OSError("cut before C2")
            return real_commit(tx, state, stamp)

        with monkeypatch.context() as patch:
            patch.setattr(store.Transaction, "commit", fail)
            with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
                coordinator.consume(CAP, cid, exact_binding(tbs), auth["receipt_id"])
    assert coordinator.list() == {"availability": "unavailable", "code": "authority_unavailable"}
    # test-contract: durability only the durable domain record proves no effect at the cut.
    assert "result" not in w.decode((domain / (cid + ".json")).read_bytes())
    reopened = runtime(trust, TestDeployOperation(domain))
    if cut == "A2":
        auth = TRUSTED.complete(reopened, cid, handoff["handoff_secret"], assertion)
        assert auth["duplicate"] is True
    result = reopened.consume(CAP, cid, exact_binding(tbs), auth["receipt_id"])
    assert result["deployed"] == 1 and trust.stored()["root_authorizations"][0]["state"] == "complete"
    assert reopened.consume(CAP, cid, exact_binding(tbs), auth["receipt_id"]) == result
    with pytest.raises(w.AuthorityRefusal, match="^too_late$"):
        TRUSTED.cancel(reopened, cid, auth["challenge_revision"])
