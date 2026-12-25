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


def plain_digest(result):
    """This test registration's own result digest: the fake deploy result has no domain."""
    return w.sha(w.canonical(result))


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
    trust = make_trust(tmp_path / "home", epoch=31)
    key = ec.generate_private_key(ec.SECP256R1())
    root = bootstrap_v2(trust, key)
    domain = tmp_path / "domain"
    domain.mkdir(mode=0o700)
    return trust, key, root, domain


def runtime(trust, owner):
    return AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=effects.RootEffectRegistry({
        CAP: effects.Registration(KIND, lambda _home: owner, effects.four_field_target, plain_digest),
    }))._root_effects


def authorize(runtime, trust, key, root):
    projection = runtime.reserve(CAP, INTENT)
    assert projection["confirmation_facts"] == FACTS
    cid = projection["challenge_id"]
    handoff = runtime.begin(cid, projection["challenge_revision"])
    assert handoff["handoff_secret"].encode() not in trust.record.read_bytes()
    tbs = trust.stored()["root_authorizations"][0]["challenge_tbs"]
    assertion = prove(key, root, "root_authorization", tbs, counter=3)
    return tbs, handoff, assertion


def exact_binding(tbs):
    return {key: tbs[key] for key in effects._BINDING.split()}


@pytest.mark.platform
# The device-join owner is the one production registration (tests/test_mesh_join_owner.py).
@pytest.mark.parametrize("capability", sorted(w.ROOT_ONLY - {"device.join.authorize"}))
def test_production_has_no_material_root_effect_owner(mesh, capability):
    trust, _, _, domain = mesh
    before = trust.record.read_bytes()
    with pytest.raises(w.AuthorityRefusal, match="^root_effect_owner_unavailable$"):
        trust.policy._root_effects.reserve(capability, {})
    assert not list(domain.iterdir())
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
    auth = coordinator.complete(cid, handoff["handoff_secret"], assertion)
    duplicate = coordinator.complete(cid, handoff["handoff_secret"], assertion)
    assert duplicate == {**auth, "duplicate": True}
    assert auth["confirmation_facts"] == FACTS and auth["state"] == "authorized"
    assert assertion["signature"].encode() not in trust.record.read_bytes()
    cancel = coordinator.cancel(cid, auth["challenge_revision"])
    assert cancel["state"] == "canceled_after_authorization"
    with pytest.raises(w.AuthorityRefusal, match="^authorization_canceled$"):
        coordinator.transition(CAP, cid, exact_binding(tbs))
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
            coordinator.complete(cid, handoff["handoff_secret"], assertion)
    else:
        auth = coordinator.complete(cid, handoff["handoff_secret"], assertion)

        def fail(tx, state, stamp):
            if state["root_authorizations"][0]["state"] == "consumed":
                raise OSError("cut before C2")
            return real_commit(tx, state, stamp)

        with monkeypatch.context() as patch:
            patch.setattr(store.Transaction, "commit", fail)
            with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
                coordinator.transition(CAP, cid, exact_binding(tbs))
    assert coordinator.list() == {"availability": "unavailable", "code": "authority_unavailable"}
    # test-contract: durability only the durable domain record proves no effect at the cut.
    assert "result" not in w.decode((domain / (cid + ".json")).read_bytes())
    reopened = runtime(trust, TestDeployOperation(domain))
    if cut == "A2":
        auth = reopened.complete(cid, handoff["handoff_secret"], assertion)
        assert auth["duplicate"] is True
    done = reopened.transition(CAP, cid, exact_binding(tbs))
    assert done.result["deployed"] == 1 and trust.stored()["root_authorizations"][0]["state"] == "complete"
    assert reopened.transition(CAP, cid, exact_binding(tbs)) == done
    with pytest.raises(w.AuthorityRefusal, match="^too_late$"):
        reopened.cancel(cid, auth["challenge_revision"])


@pytest.mark.platform
def test_secure_enclave_completion_verifies_mocked_os_bytes_and_retries(mesh, monkeypatch):
    from types import SimpleNamespace

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import utils

    from zeta.authority import _mac_secure_enclave as mac
    from zeta.authority import root_authorization as r

    _, key, _, domain = mesh
    trust = make_trust(domain.parent / "enclave-home", epoch=31)
    root = bootstrap_v2(trust, key, kind="secure_enclave")
    coordinator = runtime(trust, TestDeployOperation(domain))
    challenge = coordinator.reserve(CAP, INTENT)
    cid = challenge["challenge_id"]
    began = coordinator.begin(cid, challenge["challenge_revision"])
    tbs = trust.stored()["root_authorizations"][0]["challenge_tbs"]
    expected = r.expectation("root_authorization", tbs)
    signature = None
    prompts = []

    class OS:
        def sign(self, tag, public_key, message):
            prompts.append(message)
            assert not store.authority_held()
            assert tag == w.binary(root["keychain_application_tag"], 32)
            assert public_key == w.binary(root["public_key_x963"], 65)
            assert message == expected.message
            return signature or utils.encode_dss_signature(1, 1)

    # test-contract: seam isolate Security.framework and LocalAuthentication from the machine.
    monkeypatch.setattr(mac, "_Security", OS)
    monkeypatch.setattr(effects, "sys", SimpleNamespace(platform="darwin"))
    secret = began["handoff_secret"]
    with pytest.raises(w.AuthorityRefusal, match="^invalid_signature$"):
        coordinator.complete(cid, secret, None, invoke_local=True)
    assert coordinator.list()["rows"][0]["state"] == "pending"
    r_value, s = utils.decode_dss_signature(key.sign(expected.message, ec.ECDSA(hashes.SHA256())))
    signature = utils.encode_dss_signature(r_value, max(s, r._P256_ORDER - s))
    receipt = coordinator.complete(cid, secret, None, invoke_local=True)
    assert receipt["state"] == "authorized"
    committed = trust.record.read_bytes()
    reopened = runtime(trust, TestDeployOperation(domain))
    assert reopened.complete(cid, secret, None, invoke_local=True) == {**receipt, "duplicate": True}
    with pytest.raises(w.AuthorityRefusal, match="^wrong_challenge$"):
        reopened.complete(cid, r.b64(bytes(32)), None, invoke_local=True)
    assert prompts == [expected.message, expected.message]  # invalid proof, then successful proof
    assert trust.record.read_bytes() == committed
    assert r.b64(signature).encode() not in committed
    assert "result" not in w.decode((domain / (cid + ".json")).read_bytes())


@pytest.mark.platform
def test_durable_root_events_reach_wire_and_real_tui_render(mesh):
    from tests.support.serve_contract import check_schema
    from zeta.authority.signer import inspect_authority
    from zeta.core.slash import _mesh_lines
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.server.event_contract import STREAM_EVENT_WIRE_EVENTS
    from zeta.tui.render import render_event

    trust, key, root, domain = mesh
    owner = TestDeployOperation(domain)
    policy = AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=effects.RootEffectRegistry({
        CAP: effects.Registration(KIND, lambda _home: owner, effects.four_field_target, plain_digest),
    }))
    coordinator = policy._root_effects
    events = []
    close = coordinator.subscribe(lambda kind, data: events.append((kind, data)))
    try:
        _, began, assertion = authorize(coordinator, trust, key, root)
        cid = began["challenge_id"]
        result = coordinator.complete(cid, began["handoff_secret"], assertion)
        child = inspect_authority(policy, session_id="child", parent_session_id="parent")
        assert child.root_authorization == {"availability": "available", "rows": []}
        assert child.parent_root_authorization == coordinator.list()
        lines = _mesh_lines(child)
        assert "root authorization: none" in lines
        assert "parent root authorization:" in lines
        assert lines.index("root authorization: none") < lines.index("parent root authorization:")
        coordinator.cancel(cid, result["challenge_revision"])
    finally:
        close()
    assert [kind for kind, _ in events] == ["root_authorization_required", "root_authorization_changed",
                                            "root_authorization_changed"]
    for kind, data in events:
        event = StreamEvent(StreamEventType(kind), data=data)
        descriptor = STREAM_EVENT_WIRE_EVENTS[event.type]
        check_schema({"event": descriptor.value, "data": data}, f"/events/{kind}/params")
        assert w.canonical(data["confirmation_facts"]) == w.canonical(FACTS)
        text = render_event(event).plain
        assert all(value in text for value in ("production", "revision-1", "revision-0", "receiver", "example"))
        assert began["handoff_secret"] not in text
        assert "credential_id" not in data and "payload_digest" not in data
        with pytest.raises(AssertionError):
            check_schema({"event": descriptor.value, "data": {**data, "confirmation_facts": {**FACTS, "extra": "no"}}},
                         f"/events/{kind}/params")


@pytest.mark.platform
def test_failed_owner_commit_latches_projection_until_repair(mesh):
    from threading import Event

    from tests.support.owned import hang_guard
    from zeta.authority.root_projection import render_view_lines

    trust, key, root, domain = mesh
    owner = TestDeployOperation(domain)
    coordinator = runtime(trust, owner)
    events, recovered = [], Event()

    def receive(kind, data):
        events.append((kind, data))
        if data.get("availability") == "available":
            recovered.set()

    def fail(changes):
        if changes.get("state") == "authorized":
            raise OSError("test A2 cut")

    close = coordinator.subscribe(receive)
    try:
        _, began, assertion = authorize(coordinator, trust, key, root)
        owner.injector = fail
        with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
            coordinator.complete(began["challenge_id"], began["handoff_secret"], assertion)
        unavailable = {"availability": "unavailable", "code": "authority_unavailable"}
        assert coordinator.list() == unavailable
        assert render_view_lines("root authorization", unavailable) == [
            "root authorization: unavailable (authority_unavailable)",
        ]
        assert [kind for kind, _ in events] == ["root_authorization_required", "root_authorization_availability_changed"]
        assert events[-1][1] == unavailable
    finally:
        owner.injector = lambda _changes: None
        assert recovered.wait(timeout=hang_guard(10))
        close()
    assert recovered.is_set()
    assert events[-1] == ("root_authorization_availability_changed", {"availability": "available", "code": None})
    assert coordinator.list()["rows"][0]["state"] == "authorized"


@pytest.mark.platform
@pytest.mark.asyncio
async def test_root_hints_render_once_in_running_tui_and_do_not_replay(mesh, tmp_path):
    import asyncio
    from io import StringIO

    from prompt_toolkit.input import create_pipe_input

    from tests.support.branch_reads import branch_entries
    from tests.support.owned import await_or_fail
    from tests.test_tui import _test_tui_app, app_session, wait_until
    from zeta.core.store import ConversationStore

    trust, key, root, domain = mesh
    owner = TestDeployOperation(domain)
    session_store = ConversationStore(tmp_path / "sessions")
    history = branch_entries(session_store)
    output = StringIO()
    app = _test_tui_app(session_store, output)
    # test-contract: seam inject the throwaway durable owner into the normal TUI subscription.
    app._authority_policy = AuthorityPolicy(trust.home, clock=trust.clock, _root_owners=effects.RootEffectRegistry({
        CAP: effects.Registration(KIND, lambda _home: owner, effects.four_field_target, plain_digest),
    }))
    coordinator = app._authority_policy._root_effects

    def fail_owner(changes):
        if changes.get("state") == "authorized":
            raise OSError("test A2 cut")

    with create_pipe_input() as pipe:
        task = asyncio.create_task(app.run(app_session(app, pipe)))
        try:
            await asyncio.sleep(0)
            await wait_until(lambda: not app._startup_replay_active)
            _, began, assertion = await asyncio.to_thread(authorize, coordinator, trust, key, root)
            cid = began["challenge_id"]
            owner.injector = fail_owner
            with pytest.raises(w.AuthorityRefusal, match="^authority_unavailable$"):
                await asyncio.to_thread(coordinator.complete, cid, began["handoff_secret"], assertion)
            await wait_until(lambda: "root authorization: unavailable" in output.getvalue())
            owner.injector = lambda _changes: None
            await wait_until(lambda: "root authorization: available" in output.getvalue())
            authorized = await asyncio.to_thread(coordinator.list)
            await asyncio.to_thread(coordinator.cancel, cid, authorized["rows"][0]["challenge_revision"])
            await wait_until(lambda: "root authorization changed" in output.getvalue())
            for label in ("required", "changed", ": unavailable", ": available"):
                text = "root authorization" + (label if label.startswith(":") else " " + label)
                assert output.getvalue().count(text) == 1
            assert began["handoff_secret"] not in output.getvalue()
        finally:
            owner.injector = lambda _changes: None
            pipe.send_text("\x04")
            try:
                await await_or_fail(task, what="close root hint TUI")
            finally:
                session_store.close()
    with ConversationStore(session_store.root_dir, session_id=session_store.session_id) as reopened:
        assert branch_entries(reopened) == history
