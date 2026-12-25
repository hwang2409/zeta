"""Epoch gating, exact custody and whole canonical-request secret screening."""
from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime

import pytest

from zeta.authority import AuthorityRefusal, AuthorityTarget, store, wire
from zeta.orchestrator_launcher import custody
from zeta.orchestrator_launcher.dispatch_request import body_digest, decode_control
from zeta.storage_format import StorageFormatError, advance, open_writer

pytestmark = pytest.mark.platform
SESSION = "1" * 32
PROJECT = "p_" + "2" * 32
MID = "3" * 32
NOW = wire.ts(datetime(2026, 1, 1, tzinfo=UTC))
SPAWN = {"version": 1, "action": "child.spawn", "operation_id": "op", "parent_session_id": SESSION,
         "agent_type": "worker", "task": "Check the result", "model": None,
         "worktree": {"name": "review", "base": "origin/main", "branch": "work/review"}}


@pytest.mark.parametrize("field", ["operation_id", "agent_type", "model", "task", "name", "base", "branch"])
def test_child_spawn_screens_complete_canonical_request(field):
    synthetic = "sk-test0123456789example"
    row = {**SPAWN, "worktree": dict(SPAWN["worktree"])}
    (row if field in row else row["worktree"])[field] = synthetic
    with pytest.raises(AuthorityRefusal, match="^secret_detected$"):
        decode_control(wire.canonical(row))


@pytest.mark.parametrize("extra", [{"operation_id": "op"}, {"expected_revision": 1}, {"reason": "other"}])
def test_child_cancel_does_not_invent_operation_or_revision(extra):
    row = {"action": "child.cancel", "version": 1, "parent_session_id": SESSION,
           "reason": "user_cancelled", "run_id": "run"} | extra
    with pytest.raises(AuthorityRefusal, match="^invalid_schema$"):
        decode_control(wire.canonical(row))


def test_custody_barrier_and_epoch_refusal(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=31)
    request = decode_control(wire.canonical(SPAWN))
    target = asdict(AuthorityTarget("receiver", PROJECT, SESSION))
    authority = {"capability": request.capability, "payload_digest": wire.sha(b"full carrier"),
                 "target_digest": wire.object_digest("target", target), "operation_id": "relay:" + MID,
                 "issuer_key_id": wire.sha(b"local throwaway identity")}
    body = body_digest(request.canonical)
    authority.update(receipt_id=store.operation_key(authority), accepted_at=NOW,
                     effect_digest=custody.digest(MID, request.action, request.capability, target, body),
                     effect={"kind": "control", "id": body})
    authority["state"] = "accepted"
    state = {"replay": [authority]}
    with (store.locked(tmp_path, 31) as transaction,
          pytest.raises(AuthorityRefusal, match="^feature_disabled$"),
          custody.ControlOwner(transaction).prepare(state, authority, target, request, accepted_at=NOW,
                                                    now=wire.timestamp(NOW))):
        pytest.fail("epoch 31 accepted custody")
    path = tmp_path / "mesh" / custody.FILE
    assert not path.exists()
    advance(tmp_path, expected_epoch=31, target_epoch=32)
    with store.locked(tmp_path, 32) as transaction:
        owner = custody.ControlOwner(transaction)
        with owner.prepare(state, authority, target, request, accepted_at=NOW, now=wire.timestamp(NOW)) as publish:
            assert not path.exists()
            publish()
        assert owner.prove([authority], sync=True) == []
        first = path.read_bytes()
        with owner.prepare(state, authority, target, request, accepted_at=NOW, now=wire.timestamp(NOW)) as publish:
            publish()
        assert path.read_bytes() == first
        wrong = dict(authority, payload_digest=wire.sha(b"different full carrier"))
        assert owner.prove([wrong])[0]["reason"] == "effect_digest_mismatch"
    with pytest.raises(StorageFormatError), open_writer(tmp_path, capability=31):
        pytest.fail("old writer opened dispatch home")


def test_launcher_storage_epoch_and_unsafe_lock(tmp_path):
    import os

    from zeta.orchestrator_launcher import storage

    advance(tmp_path, expected_epoch=0, target_epoch=31)
    with pytest.raises(AuthorityRefusal, match="^feature_disabled$"), storage.locked(tmp_path, "runner", create=True):
        pytest.fail("epoch 31 opened launcher storage")
    assert not (tmp_path / "mesh" / storage.LOCK).exists()
    advance(tmp_path, expected_epoch=31, target_epoch=32)
    with storage.locked(tmp_path, "runner", create=True) as (publish, active, retired):
        assert not active["records"] and not retired["entries"]
        publish(storage.ACTIVE, active)
        publish(storage.TOMBSTONES, retired)
    assert os.stat(tmp_path / "mesh" / storage.ACTIVE).st_mode & 0o777 == 0o600
    with storage.locked(tmp_path, "runner") as (_, active, retired):
        assert active == {"version": 1, "device_id": "runner", "records": {}, "controls": {}, "latest_status": {}}
        assert retired == {"version": 1, "device_id": "runner", "entries": {}}
    with pytest.raises(AuthorityRefusal), storage.locked(tmp_path, "other", create=True):
        pytest.fail("another device claimed existing launcher storage")
    (tmp_path / "mesh" / storage.LOCK).chmod(0o644)
    with pytest.raises(AuthorityRefusal, match="^invalid_store$"), storage.locked(tmp_path, "runner", create=True):
        pytest.fail("launcher opened an unsafe lock")
    with pytest.raises(StorageFormatError), open_writer(tmp_path, capability=31):
        pytest.fail("old writer opened launcher home")


def test_control_projection_checks_epoch_on_the_home_it_reads(tmp_path, monkeypatch):
    from zeta.orchestrator_launcher import projection

    home = tmp_path / "current"
    older = tmp_path / "older"
    advance(home, expected_epoch=0, target_epoch=32)
    advance(older, expected_epoch=0, target_epoch=31)
    private_dir = projection.private_dir

    def open_replaced_home(path, *, create):
        assert path == home
        home.rename(tmp_path / "previous")
        older.rename(home)
        return private_dir(path, create=create)

    # test-contract: seam replace the home immediately before opening the snapshot.
    monkeypatch.setattr(projection, "private_dir", open_replaced_home)
    assert projection.render_control(home, "a" * 32) == "mesh control: not enabled"


def test_launcher_read_does_not_initialize_storage(tmp_path):
    from zeta.orchestrator_launcher import storage

    home = tmp_path / "new-home"
    with pytest.raises((FileNotFoundError, StorageFormatError)), storage.locked(home, "runner"):
        pytest.fail("a launcher snapshot was available without existing storage")
    assert not home.exists()


@pytest.mark.parametrize("replaced", ("state", "lock"))
def test_launcher_read_refuses_replacement_during_snapshot(tmp_path, monkeypatch, replaced):
    from zeta.orchestrator_launcher import storage

    advance(tmp_path, expected_epoch=0, target_epoch=32)
    with storage.locked(tmp_path, "runner", create=True) as (publish, active, _):
        publish(storage.ACTIVE, active)
    decode = wire.decode

    def replace_after_read(raw):
        parsed = decode(raw)
        if parsed == active:
            path = tmp_path / "mesh" / (storage.ACTIVE if replaced == "state" else storage.LOCK)
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(raw if replaced == "state" else b"")
            replacement.chmod(0o600)
            replacement.replace(path)
        return parsed

    # test-contract: seam replace the exact owner file after its bytes are read.
    monkeypatch.setattr(wire, "decode", replace_after_read)
    with pytest.raises(AuthorityRefusal, match="^invalid_store$"), storage.locked(tmp_path, "runner"):
        pytest.fail("launcher accepted a replaced owner snapshot")


@pytest.mark.parametrize("replaced", (False, True))
def test_launcher_publish_requires_its_exact_live_owner_lock(tmp_path, replaced):
    from zeta.orchestrator_launcher import storage

    advance(tmp_path, expected_epoch=0, target_epoch=32)
    target = tmp_path / "mesh" / storage.ACTIVE
    with storage.locked(tmp_path, "runner", create=True) as (publish, active, _):
        if replaced:
            lock = target.with_name(storage.LOCK)
            replacement = lock.with_suffix(".replacement")
            replacement.touch(mode=0o600)
            replacement.replace(lock)
            with pytest.raises(AuthorityRefusal, match="^invalid_store$"):
                publish(storage.ACTIVE, active)
            assert not target.exists()
    with pytest.raises(AuthorityRefusal, match="^state_unavailable$"):
        publish(storage.ACTIVE, active)
    assert not target.exists()


def test_control_snapshot_refuses_replaced_lock(tmp_path, monkeypatch):
    advance(tmp_path, expected_epoch=0, target_epoch=32)
    read = store.read_mesh_json
    with store.locked(tmp_path, 32) as transaction:
        owner = custody.ControlOwner(transaction)
        with owner.locked(create=True):
            pass
        lock = tmp_path / "mesh" / custody.LOCK

        def replace_lock(*args):
            result = read(*args)
            replacement = lock.with_suffix(".replacement")
            replacement.touch(mode=0o600)
            replacement.replace(lock)
            return result

        # test-contract: seam replace the held lock name during an owner snapshot.
        monkeypatch.setattr(store, "read_mesh_json", replace_lock)
        with pytest.raises(AuthorityRefusal, match="^effect_unreadable$"), owner.locked():
            pytest.fail("control custody accepted a replaced owner lock")


def test_manual_relay_address_has_one_durable_session_owner(tmp_path):
    from contextlib import ExitStack

    from tests.test_project_inbox import _projects
    from zeta.core.session import SessionManager, read_session_metadata
    from zeta.core.session_files import SessionError

    home = tmp_path / ".zeta"
    advance(home, expected_epoch=0, target_epoch=32)
    with ExitStack() as stack:
        _, registry, project, _ = _projects(tmp_path)
        stack.callback(registry._storage_lease.close)
        manager = SessionManager(home)
        stack.callback(manager._storage_lease.close)
        sessions = []
        for _ in range(2):
            opened = manager.create(provider="codex", model="offline", cwd=tmp_path,
                                    project_id=project.project_id, auto_project=False)
            stack.callback(opened.store.close)
            sessions.append(opened.metadata)
        left, right = sessions
        address = f"runner/{project.project_id}/shared"
        manager.set_relay_address(left, address)
        with pytest.raises(SessionError, match="^relay_address_conflict$"):
            manager.set_relay_address(right, address)
        assert read_session_metadata(manager.sessions_dir, right.session_id).relay_address is None
        manager.set_relay_address(left, None)
        manager.set_relay_address(right, address)
        assert read_session_metadata(manager.sessions_dir, right.session_id).relay_address == address


@pytest.mark.parametrize(
    "action,path",
    [("spawn", (k,)) for k in ("operation_id", "launcher_id", "profile_id", "model")]
    + [("spawn", ("workspace", k)) for k in ("path", "name", "base", "branch")]
    + [("spawn", ("initial_work", k)) for k in ("title", "body")]
    + [(action, (k,)) for action in ("stop", "restart") for k in ("operation_id", "spawn_operation_id")]
    + [("child.cancel", ("run_id",))],
)
def test_remaining_control_actions_screen_every_free_form_field(action, path):
    if action == "spawn":
        row = {"version": 1, "action": action, "project_id": PROJECT, "operation_id": "launch",
               "launcher_id": "local", "profile_id": "restricted", "model": "example",
               "workspace": {"kind": "worktree", "name": "review", "base": "main", "branch": "review"},
               "initial_work": {"kind": "change_request", "title": "review", "body": "Review this change."},
               "notify_on_complete": False}
        if path == ("workspace", "path"):
            row["workspace"] = {"kind": "registered_subdir", "path": "code"}
    elif action == "child.cancel":
        row = {"version": 1, "action": action, "parent_session_id": SESSION,
               "reason": "user_cancelled", "run_id": "run"}
    else:
        row = {"version": 1, "action": action, "project_id": PROJECT, "operation_id": "control",
               "spawn_operation_id": "launch", "expected_revision": 1, "reason": "policy_requested"}
    target = row if len(path) == 1 else row[path[0]]
    assert decode_control(wire.canonical(row)).action == action
    target[path[-1]] = "sk-test0123456789example"
    with pytest.raises(AuthorityRefusal, match="^secret_detected$"):
        decode_control(wire.canonical(row))


@pytest.mark.parametrize("case", (
    "commit", "wrong_target", "duplicate", "expired", "missing", "second_receipt", "two_pending",
    "retained_body", "wrong_digest", "unknown_field", "noncanonical", "wrong_home",
    "interrupted_before_commit", "interrupted_after_commit", "expired_competing", "expired_retry_mismatch",
    "expired_wrong_identity", "expired_two_pending", "launcher_cas", "resident_handoff", "resident_stop", "resident_tmux", "resident_worktree",
    "resident_stop_mid_pass", "resident_dead_child", "resident_slow_start",
))
def test_initial_work_terminal_custody_requires_the_unique_exact_payload(tmp_path, monkeypatch, case):
    from dataclasses import replace
    from datetime import timedelta

    from tests.test_authority_policy import make_trust
    from tests.test_authority_session import PAYLOAD, bootstrap_signed, prepare
    from tests.test_project_inbox import _projects
    from zeta.authority import AdmissionFacts, AuthorityPolicy
    from zeta.authority.session import SessionPreparation
    from zeta.core.session import SessionManager
    from zeta.core.session_operation import OperationIdentity
    from zeta.core.session_tree_budget import SessionTreeBudget
    from zeta.orchestrator_launcher.initial_work import initial_work_id
    from zeta.project_inbox import ProjectInbox
    from zeta.project_registry import ProjectRegistry
    from zeta.relay.authority import _CONTROL_ADAPTER, _payload, _RelayControlEffect

    home = tmp_path / ".zeta"
    trust = make_trust(home, epoch=32)
    policy_updates = {}
    if case.startswith("resident_"):
        from datetime import UTC, datetime

        from tests import test_authority_policy, test_mesh_authority_upgrade

        # test-contract: generate policy and certificate fixture dates at subprocess wall time.
        trust.clock.now = datetime.now(UTC)
        monkeypatch.setattr(test_authority_policy, "NOW", trust.clock.now)
        monkeypatch.setattr(test_mesh_authority_upgrade, "NOW", trust.clock.now)
        policy_updates["budgets"] = test_authority_policy.policy_tbs()["budgets"] | {"max_daily_assignments": 4}
    if case.startswith("resident_"):
        registry = ProjectRegistry(home / "projects")
        root = tmp_path
        if case == "resident_worktree":
            from tests.test_worktree_recovery import _init_repo

            root, _ = _init_repo(tmp_path / "repository")
        project = registry.create_project("launcher", "launcher fixture", str(root))
    else:
        _, registry, project, _ = _projects(tmp_path)
    registry._storage_lease.close()
    bootstrap_signed(trust, device="receiver", project=project.project_id, **policy_updates)
    registry = ProjectRegistry(home / "projects")
    manager = SessionManager(home)
    trust.policy = AuthorityPolicy(home, sessions=manager, clock=trust.clock)
    try:
        creation_target = AuthorityTarget("receiver", project.project_id)
        creation = trust.envelope("session.create", PAYLOAD, operation="node", target=asdict(creation_target),
                                  one_shot=False, certificate_id=trust.session_certificate)
        facts = AdmissionFacts(session=SessionPreparation(lambda _: replace(prepare(home), project_id=project.project_id)))
        admitted = trust.policy.admit(creation, PAYLOAD, creation_target, facts)
        target = replace(creation_target, session_id=admitted.effect["id"])
        node_budget = SessionTreeBudget(home, target.session_id, "a" * 32)
        title, body = "test initial work", "check the worktree"
        command = decode_control(wire.canonical({
            "version": 1, "action": "spawn", "operation_id": "test-initial-work", "project_id": project.project_id,
            "launcher_id": "resident", "profile_id": "general", "model": None,
            "workspace": ({"kind": "worktree", "name": "launch", "base": "main", "branch": "launch"}
                          if case == "resident_worktree" else {"kind": "project_root"}),
            "notify_on_complete": False, "initial_work": None if case.startswith("resident_stop") else {"kind": "change_request", "title": title, "body": body},
        }))
        address = f"receiver/{project.project_id}/mesh-node"
        row = {"from": address, "from_session_id": target.session_id, "to": address,
               "to_session_id": target.session_id, "kind": "change_request", "title": "zeta orchestrator request v1",
               "body": command.canonical.decode(), "in_reply_to": None}
        payload = _payload(row, MID)
        signed = trust.envelope("work.request", payload, operation="relay:" + MID, target=asdict(target),
                                one_shot=False, certificate_id=trust.session_certificate)
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        if case.startswith("resident_"):
            from contextlib import ExitStack

            with ExitStack() as stack:
                tmux = stack.enter_context(_private_tmux()) if case == "resident_tmux" else None
                _assert_resident_handoff(trust, manager, command, target, inbox, row, signed, tmux=tmux,
                                         launch=case)
            return
        # test-contract: seam use the real signed effect owner without enabling launcher relay ingress.
        effect = _RelayControlEffect(_CONTROL_ADAPTER, {"id": MID}, command, target, payload, False)
        decision = trust.policy.admit(signed, payload, target, AdmissionFacts(source_project=project.project_id,
                                      budget=node_budget), effect=effect)
        assert decision.result == "permit"
        session = OperationIdentity.from_wire("test-initial-work", {}).session_id
        identity = command.request.identity
        message_id = initial_work_id(identity.operation_digest, session)
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        item = {"schema_version": 1, "id": message_id, "from": {"project": "zeta-orchestrator", "session": session},
                "to_project": project.project_id, "to_session": session if case != "wrong_target" else SESSION,
                "kind": "change_request", "title": title, "body": body, "in_reply_to": None,
                "created_at": wire.ts(trust.clock.now)}
        if case not in {"missing", "launcher_cas"}:
            with inbox._held_directories(project.project_id) as dirs:
                inbox._publish_record(dirs[0], message_id + ".json", item)
                if case == "duplicate":
                    inbox._publish_record(dirs[2], message_id + ".json", item)
        path = home / "mesh" / custody.FILE
        before = path.read_bytes()
        options = {"operation_digest": identity.operation_digest, "request_digest": identity.request_digest,
                   "session_id": session, "inbox": inbox}

        if case == "wrong_home":
            # Reject a different home before attempting any inbox lookup.
            other_home = tmp_path / "other"
            advance(other_home, expected_epoch=0, target_epoch=32)
            other_registry = ProjectRegistry(other_home / "projects")
            try:
                other_inbox = ProjectInbox(other_registry, sessions_root=other_home / "sessions")
                with (trust.policy._transaction() as transaction,
                      pytest.raises(AuthorityRefusal, match="^target_mismatch$")):
                    custody.ControlOwner(transaction).commit_initial_work(
                        decision.receipt_id, now=trust.clock.now, **dict(options, inbox=other_inbox),
                    )
                assert path.read_bytes() == before
            finally:
                other_registry._storage_lease.close()
            return

        def admit_second():
            other_mid = "4" * 32
            other_payload = _payload(row, other_mid)
            other_signed = trust.envelope("work.request", other_payload, operation="relay:" + other_mid,
                                          target=asdict(target), one_shot=False,
                                          certificate_id=trust.session_certificate)
            other_effect = _RelayControlEffect(_CONTROL_ADAPTER, {"id": other_mid}, command, target, other_payload, False)
            accepted = trust.policy.admit(other_signed, other_payload, target, AdmissionFacts(
                source_project=project.project_id, budget=node_budget,
            ), effect=other_effect)
            assert accepted.result == "permit" and accepted.receipt_id != decision.receipt_id
            return accepted.receipt_id

        if case in {"two_pending", "expired_two_pending"}:
            second = admit_second()
            now = trust.clock.now + (timedelta(days=7) if case == "expired_two_pending" else timedelta())
            reserved = path.read_bytes()
            for receipt_id in (decision.receipt_id, second):
                with (trust.policy._transaction() as transaction,
                      pytest.raises(AuthorityRefusal, match="^effect_ambiguous$")):
                    custody.ControlOwner(transaction).commit_initial_work(receipt_id, now=now, **options)
            assert path.read_bytes() == reserved
            return
        if case.startswith("expired"):
            deadline = trust.clock.now + timedelta(days=7)
            if case == "expired_wrong_identity":
                with (trust.policy._transaction() as transaction,
                      pytest.raises(AuthorityRefusal, match="^effect_conflict$")):
                    custody.ControlOwner(transaction).commit_initial_work(
                        decision.receipt_id, now=deadline, **dict(options, session_id=target.session_id),
                    )
                assert path.read_bytes() == before
                return
            with (trust.policy._transaction() as transaction, pytest.raises(AuthorityRefusal, match="^expired$")):
                custody.ControlOwner(transaction).commit_initial_work(decision.receipt_id, now=deadline, **options)
            expired = wire.decode(path.read_bytes())
            entry = expired["rows"][decision.receipt_id]
            assert entry["custody"] == "expired"
            assert "dispatch" not in entry and "published_committed" not in entry
            assert entry["terminal"] == {"spawn_operation_digest": identity.operation_digest,
                                         "spawn_request_digest": identity.request_digest,
                                         "expires_at": wire.ts(deadline), "session_id": session}
            facts = AdmissionFacts(source_project=project.project_id, budget=node_budget)
            if case == "expired":
                snapshot = path.read_bytes()
                replay = trust.policy.admit(signed, payload, target, facts, effect=effect)
                assert replay.receipt_id == decision.receipt_id and replay.result == "permit"
                assert path.read_bytes() == snapshot
            elif case == "expired_retry_mismatch":
                entry["terminal"]["session_id"] = SESSION
                path.write_bytes(wire.canonical(expired))
                snapshot = path.read_bytes()
                with pytest.raises(AuthorityRefusal, match="^effect_conflict$"):
                    trust.policy.admit(signed, payload, target, facts, effect=effect)
                assert path.read_bytes() == snapshot
            else:
                second = admit_second()
                snapshot = path.read_bytes()
                with (trust.policy._transaction() as transaction,
                      pytest.raises(AuthorityRefusal, match="^effect_ambiguous$")):
                    custody.ControlOwner(transaction).commit_initial_work(second, now=trust.clock.now, **options)
                with pytest.raises(AuthorityRefusal, match="^effect_ambiguous$"):
                    trust.policy.admit(signed, payload, target, facts, effect=effect)
                assert path.read_bytes() == snapshot
            return
        with trust.policy._transaction() as transaction:
            owner = custody.ControlOwner(transaction)
            if case in {"wrong_target", "duplicate", "missing"}:
                reason = {"wrong_target": "effect_digest_mismatch", "duplicate": "effect_ambiguous",
                          "missing": "effect_missing"}[case]
                with pytest.raises(AuthorityRefusal, match=f"^{reason}$"):
                    owner.commit_initial_work(decision.receipt_id, now=trust.clock.now, **options)
                assert path.read_bytes() == before
                return
        if case in {"interrupted_before_commit", "interrupted_after_commit"}:
            original = custody.atomic_publish_file

            def interrupt(*args, **kwargs):
                if case == "interrupted_after_commit":
                    original(*args, **kwargs)
                raise OSError("interrupted witness commit")

            # test-contract: seam interrupt the existing atomic owner publish before or after replacement.
            with monkeypatch.context() as fault:
                fault.setattr(custody, "atomic_publish_file", interrupt)
                with (trust.policy._transaction() as transaction,
                      pytest.raises(OSError, match="interrupted witness commit")):
                    custody.ControlOwner(transaction).commit_initial_work(
                        decision.receipt_id, now=trust.clock.now, **options,
                    )
            snapshot = path.read_bytes()
            assert (snapshot == before) == (case == "interrupted_before_commit")
            assert inbox.decorate(item)["authority"] == "information"
            with AuthorityPolicy(home)._transaction() as transaction:
                digest = custody.ControlOwner(transaction).commit_initial_work(
                    decision.receipt_id, now=trust.clock.now, **options,
                )
            if case == "interrupted_after_commit":
                assert path.read_bytes() == snapshot
        elif case == "launcher_cas":
            from tests.test_orchestrator_launcher import CONFIG
            from tests.test_orchestrator_launcher import PROJECT as CONFIG_PROJECT
            from zeta.orchestrator_launcher import storage
            from zeta.orchestrator_launcher.adapter import (
                StartTicket,
                TmuxProcessProof,
                live_birth,
            )
            from zeta.orchestrator_launcher.policy import parse_node_config
            from zeta.orchestrator_launcher.reservation import SpawnReservation
            from zeta.orchestrator_launcher.state import State

            config = parse_node_config(CONFIG.replace(b'device_id = "dev"', b'device_id = "receiver"')
                                       .replace(b'launchers.dev', b'launchers.resident')
                                       .replace(b'planner', b'general')
                                       .replace(CONFIG_PROJECT.encode(), project.project_id.encode()),
                                       device_id="receiver")
            join = custody.ReceiptJoin(**wire.decode(before)["rows"][decision.receipt_id]["join"])
            reservation = SpawnReservation.reserve(home, config, command.request, join,
                                                   slug="receiver", node_session=target.session_id)
            reservation.advance(1, State.SESSION_READY)
            start = reservation.advance(2, State.STARTING, max_active=config.max_active_launches)
            adoption = {"session_id": session, "project_id": project.project_id, "surface": "headless",
                        "generation": start.generation, "epoch": "a" * 32}
            with pytest.raises(AuthorityRefusal, match="^effect_conflict$"):
                reservation.prove_adoption(**adoption)
            pid = os.getpid()
            birth = live_birth(pid)
            assert birth is not None
            reservation.commit(StartTicket(identity.operation_digest, start.generation),
                               TmuxProcessProof(pid, birth, "a" * 32, start.generation, "@1"))
            for changed in ({"epoch": "b" * 32}, {"surface": "tui"}, {"generation": start.generation + 1}):
                with pytest.raises(AuthorityRefusal, match="^effect_conflict$"):
                    reservation.prove_adoption(**(adoption | changed))
            reservation.prove_adoption(**adoption)
            ready = reservation.advance(start.revision + 1, State.PROCESS_READY)
            with trust.policy._transaction() as transaction:
                revision, proposed = reservation.begin_publication(transaction, ready.revision, now=trust.clock.now)
            assert proposed["id"] == message_id

            def interrupt_launcher(*args, **kwargs):
                raise OSError("interrupted launcher CAS")

            # test-contract: seam interrupt after custody commit, before releasing delivery.
            with (monkeypatch.context() as fault, trust.policy._transaction() as transaction,
                  pytest.raises(OSError, match="interrupted launcher CAS")):
                fault.setattr(storage, "atomic_publish_file", interrupt_launcher)
                reservation.commit_publication(transaction, revision, inbox=inbox, now=trust.clock.now)
            assert reservation.snapshot()["lifecycle"]["publication"] == "publishing"
            assert b"canonical_request" not in path.read_bytes()
            assert inbox.decorate(item)["authority"] == "information"
            assert inbox.claim(project.project_id, message_id, session) is None
            assert message_id not in inbox.new_ids(project.project_id, session_id=session)
            assert not inbox.claim_wake(project.project_id, (message_id,))
            listed = inbox.list(project.project_id, session_id=session)
            assert [record["authority"] for record in listed["new"] if record["id"] == message_id] == ["information"]
            stored = inbox.message(project.project_id, message_id)
            assert stored is not None and inbox.decorate(stored[1])["authority"] == "information"
            reopened = SpawnReservation(home, config.device_id, identity.operation_digest)
            with AuthorityPolicy(home)._transaction() as transaction:
                committed = reopened.commit_publication(transaction, revision, inbox=inbox, now=trust.clock.now)
            assert committed.publication == "published_committed"
            digest = reopened.snapshot()["initial_work"]["witness_digest"]
            with trust.policy._transaction() as transaction:
                joined = reopened.prove_publication(transaction, inbox=inbox)
            assert joined == stored[1]
            assert inbox.read(project.project_id, project_authority=True)["new"][0]["authority"] == "trusted_assignment"
            assert inbox.state_rows(project.project_id, message_id=message_id)["message"]["trusted_assignment"]
            assert message_id in inbox.new_ids(project.project_id, session_id=session)
            with inbox._held_directories(project.project_id) as dirs:
                inbox._publish_record(dirs[2], message_id + ".json", joined)
            assert not inbox.state_rows(project.project_id, message_id=message_id)["message"]["trusted_assignment"]
            assert inbox.claim(project.project_id, message_id, session) is None
            with trust.policy._transaction() as transaction, pytest.raises(AuthorityRefusal, match="effect_ambiguous"):
                reopened.prove_publication(transaction, inbox=inbox)
            assert not inbox.claim_wake(project.project_id, (message_id,))
            with (
                trust.policy._transaction() as transaction,
                pytest.raises(AuthorityRefusal, match="effect_ambiguous"),
                reopened.publication_guard(transaction, inbox=inbox, exclusive=True),
            ):
                pytest.fail("ambiguous publication reached its action")
            with inbox._held_directories(project.project_id) as dirs:
                os.unlink(message_id + ".json", dir_fd=dirs[2])
                inbox._publish_record(dirs[0], message_id + ".json", dict(joined, body="changed work"))
            with trust.policy._transaction() as transaction, pytest.raises(AuthorityRefusal, match="effect_digest_mismatch"):
                reopened.prove_publication(transaction, inbox=inbox)
            with inbox._held_directories(project.project_id) as dirs:
                inbox._publish_record(dirs[0], message_id + ".json", joined)
        else:
            with trust.policy._transaction() as transaction:
                digest = custody.ControlOwner(transaction).commit_initial_work(
                    decision.receipt_id, now=trust.clock.now, **options,
                )
        raw = path.read_bytes()
        assert b"canonical_request" not in raw and body.encode() not in raw and title.encode() not in raw
        entry = wire.decode(raw)["rows"][decision.receipt_id]
        assert entry["custody"] == "handed_off"
        assert entry["published_committed"]["initial_work_id"] == message_id
        if case == "second_receipt":
            second = admit_second()
            reserved = path.read_bytes()
            with (trust.policy._transaction() as transaction,
                  pytest.raises(AuthorityRefusal, match="^effect_ambiguous$")):
                custody.ControlOwner(transaction).commit_initial_work(second, now=trust.clock.now, **options)
            with (trust.policy._transaction() as transaction,
                  pytest.raises(AuthorityRefusal, match="^effect_ambiguous$")):
                custody.ControlOwner(transaction).commit_initial_work(decision.receipt_id, now=trust.clock.now, **options)
            with pytest.raises(AuthorityRefusal, match="^effect_ambiguous$"):
                trust.policy.admit(signed, payload, target, AdmissionFacts(
                    source_project=project.project_id, budget=node_budget,
                ), effect=effect)
            assert path.read_bytes() == reserved
            return
        if case in {"retained_body", "wrong_digest", "unknown_field", "noncanonical"}:
            parsed = wire.decode(raw)
            stored = parsed["rows"][decision.receipt_id]
            witness = stored["published_committed"]
            if case == "retained_body":
                stored["dispatch"] = wire.decode(before)["rows"][decision.receipt_id]["dispatch"]
            elif case == "wrong_digest":
                witness["terminal_custody_digest"] = "sha256:" + "0" * 64
            elif case == "unknown_field":
                witness["extra"] = "unexpected"
            corrupt = wire.canonical(parsed) + (b"\n" if case == "noncanonical" else b"")
            path.write_bytes(corrupt)
            with AuthorityPolicy(home)._transaction() as transaction, pytest.raises(AuthorityRefusal):
                custody.ControlOwner(transaction).commit_initial_work(decision.receipt_id, now=trust.clock.now, **options)
            assert path.read_bytes() == corrupt
            return
        with AuthorityPolicy(home)._transaction() as transaction:
            recovered = custody.ControlOwner(transaction).commit_initial_work(
                decision.receipt_id, now=trust.clock.now + timedelta(days=7), **options,
            )
        assert recovered == digest and path.read_bytes() == raw
        # Recovery of the custody digest is not authority to expose the work.
        assert inbox.decorate(item)["authority"] == "information"
        with inbox._held_directories(project.project_id) as dirs:
            os.unlink(message_id + ".json", dir_fd=dirs[0])
        with (AuthorityPolicy(home)._transaction() as transaction,
              pytest.raises(AuthorityRefusal, match="^effect_missing$")):
            custody.ControlOwner(transaction).commit_initial_work(
                decision.receipt_id, now=trust.clock.now, **options,
            )
        with inbox._held_directories(project.project_id) as dirs, pytest.raises(FileNotFoundError):
            inbox._read_record(dirs[0], message_id + ".json", dirs[3])
        assert path.read_bytes() == raw
    finally:
        manager._storage_lease.close()
        if manager.project_registry is not None:
            manager.project_registry._storage_lease.close()
        registry._storage_lease.close()


@contextmanager
def _private_tmux():
    from pathlib import Path
    from shutil import which
    from subprocess import run
    from tempfile import TemporaryDirectory

    from tests.support.owned import hang_guard

    executable = which("tmux")
    if executable is None:
        pytest.skip("tmux is not installed")
    with TemporaryDirectory(prefix="zeta-test-tmux-", dir="/tmp") as directory:
        socket = Path(directory).resolve() / "server"
        cli = (executable, "-S", str(socket), "-f", "/dev/null")
        run((*cli, "new-session", "-d", "-s", "dev", "/bin/sleep", "60"), timeout=hang_guard(15), check=True)
        try:
            yield executable, socket
        finally:
            run((*cli, "kill-server"), timeout=hang_guard(15), check=False)


def _stderr_identity(pid):
    """Device and inode of another process's fd 2."""
    import subprocess
    import sys

    from tests.support.owned import hang_guard

    if sys.platform.startswith("linux"):
        target = os.stat(f"/proc/{pid}/fd/2")
        return target.st_dev, target.st_ino
    fields = subprocess.run(("lsof", "-a", "-p", str(pid), "-d", "2", "-F", "Di"), capture_output=True,
                            text=True, timeout=hang_guard(10), check=True).stdout.split()
    device = next(field[1:] for field in fields if field.startswith("D"))
    inode = next(field[1:] for field in fields if field.startswith("i"))
    return int(device, 16), int(inode)


def _assert_resident_handoff(trust, manager, command, node, inbox, relay_row, signed, *, tmux, launch):
    import asyncio
    import json
    import signal
    import subprocess
    import sys
    from dataclasses import replace
    from datetime import timedelta
    from pathlib import Path
    from tempfile import TemporaryFile
    from time import monotonic, sleep
    from types import SimpleNamespace

    from tests.support.owned import hang_guard
    from tests.test_orchestrator_launcher import CONFIG
    from tests.test_orchestrator_launcher import PROJECT as CONFIG_PROJECT
    from zeta.authority import AdmissionFacts
    from zeta.core.session_tree_budget import SessionTreeBudget
    from zeta.orchestrator_launcher import bootstrap, headless
    from zeta.orchestrator_launcher.adapter import (
        ProcessProof,
        TmuxProcessProof,
        live_birth,
    )
    from zeta.orchestrator_launcher.headless import start_resident
    from zeta.orchestrator_launcher.launch import dispatch
    from zeta.orchestrator_launcher.reservation import SpawnReservation
    from zeta.orchestrator_launcher.state import State, TransitionRefused
    from zeta.relay.authority import (
        _CONTROL_ADAPTER,
        _payload,
        _RelayControlEffect,
        receive,
    )

    executable = Path(sys.executable).with_name("zeta")
    if launch in {"resident_dead_child", "resident_slow_start"}:
        wrapper = trust.home.parent / "zeta-launch-wrapper"
        # test-contract: latency the child stays silent past the whole handshake clock before it starts.
        script = ('echo "resident start failed" >&2\nexit 7\n' if launch == "resident_dead_child"
                  else f'sleep {bootstrap._TIMEOUT + 1}\nexec "{executable}" "$@"\n')
        wrapper.write_text("#!/bin/sh\n" + script)
        wrapper.chmod(0o700)
        executable = wrapper
    barrier = trust.home.parent / "pass-barrier"
    if launch == "resident_stop_mid_pass":
        # test-contract: seam hold one resident poll pass until the next stop request reaches the endpoint.
        barrier.mkdir()
        (barrier / "sitecustomize.py").write_text(f"""\
import asyncio, threading
from pathlib import Path
from zeta.orchestrator_launcher import process_control
from zeta.resident._execution import ResidentExecutionOwner

barrier, connected = Path({str(barrier)!r}), threading.Event()
run_pass, peer_pid = ResidentExecutionOwner._run_pass, process_control._peer_pid

async def held_pass(self):
    if (barrier / "hold").exists():
        connected.clear()
        (barrier / "entered").touch()
        await asyncio.to_thread(connected.wait, 30)
        (barrier / "hold").unlink()
    return await run_pass(self)

def peer(sock):
    connected.set()
    return peer_pid(sock)

ResidentExecutionOwner._run_pass, process_control._peer_pid = held_pass, peer
""")
        wrapper = trust.home.parent / "zeta-launch-wrapper"
        wrapper.write_text(f'#!/bin/sh\nexec env PYTHONPATH="{barrier}" "{executable}" "$@"\n')
        wrapper.chmod(0o700)
        executable = wrapper
    cfg = CONFIG.replace(b'device_id = "dev"', b'device_id = "receiver"')
    cfg = (cfg.replace(b'launchers.dev', b'launchers.resident').replace(b'planner', b'general')
          .replace(CONFIG_PROJECT.encode(), node.project_id.encode())
          .replace(b'"codex"', b'"claude"').replace(b'"codec"', b'"claude-sonnet-4-6"')
          .replace(b'/usr/bin/zeta', str(executable).encode())
          .replace(b'kind = "tmux"', b'kind = "headless"'))
    config_file = trust.home / "mesh" / "node-launchers.toml"
    if tmux is None:
        cfg = b"\n".join(row for row in cfg.splitlines() if not row.startswith((b"executable", b"tmux_")))
    else:
        cfg = (cfg.replace(b'kind = "headless"', b'kind = "tmux"')
               .replace(b'/usr/bin/tmux', str(tmux[0]).encode())
               .replace(b'/var/tmp/slice5.sock', str(tmux[1]).encode()))
    config_file.write_bytes(cfg)
    config_file.chmod(0o600)
    from zeta.orchestrator_launcher.launch import _config

    config = _config(trust.home, "receiver")
    address = relay_row["to"]
    carrier = dict(relay_row, id=MID, created_at=wire.ts(trust.clock.now),
                   expires_at=wire.ts(trust.clock.now + timedelta(minutes=1)))
    assert not receive(inbox, carrier, wire.canonical(signed).decode(), address=address,
                       device="receiver", project=node.project_id, session=node.session_id, expired=False)
    custody_path = trust.home / "mesh" / custody.FILE
    entry, = wire.decode(custody_path.read_bytes())["rows"].values()
    assert entry["dispatch"]["canonical_request"] == command.canonical.decode()
    if launch == "resident_dead_child":
        failure = None
        try:
            asyncio.run(dispatch(manager, entry, command.request))
        except Exception as exc:  # noqa: BLE001 - the assertion below names the expected failure
            failure = exc
        assert getattr(failure, "exit_code", None) == 7, f"launcher did not report the child exit: {failure!r}"
        assert "resident start failed" in failure.stderr_tail
        reservation = SpawnReservation(trust.home, config.device_id, command.request.identity.operation_digest)
        assert reservation.snapshot()["process"] is None
        return
    child_stderr, children = TemporaryFile(), []  # noqa: SIM115 - closed in the launch finally below

    def keep_child(*args, **kwargs):
        children.append(subprocess.Popen(*args, **(kwargs | {"stderr": child_stderr})))
        return children[-1]

    try:
        with pytest.MonkeyPatch.context() as patch:
            # test-contract: seam keep the headless child's exit code and stderr for the failure report.
            patch.setattr(headless, "subprocess", SimpleNamespace(Popen=keep_child, DEVNULL=subprocess.DEVNULL,
                                                                  run=subprocess.run))
            assert asyncio.run(dispatch(manager, entry, command.request)) == (State.STARTING, False)
    except BaseException:
        child_stderr.close()
        raise
    reservation = SpawnReservation(trust.home, config.device_id, command.request.identity.operation_digest)
    launched = reservation.snapshot()
    session, address = launched["session_id"], launched["relay_address"]
    proof = (ProcessProof if tmux is None else TmuxProcessProof)(**launched["process"])
    expected = State.READY
    try:
        deadline = monotonic() + 10
        while monotonic() < deadline:
            if live_birth(proof.pid) != proof.birth_token:
                exit_code = children[-1].wait(hang_guard(10)) if children else None
                child_stderr.seek(0)
                pytest.fail(f"launcher-created resident exited before opening its lease: exit={exit_code} "
                            f"lifecycle={reservation.snapshot()['lifecycle']} "
                            f"stderr={child_stderr.read()[-2000:].decode(errors='replace')!r}")
            ready = reservation.snapshot()
            if ready["lifecycle"]["state"] == expected:
                break
            sleep(0.05)
        else:
            pytest.fail("launcher-created resident did not open its lease")
        assert ready["process"] == asdict(proof)
        if tmux is None:
            launcher_file = os.fstat(child_stderr.fileno())
            assert _stderr_identity(proof.pid) != (launcher_file.st_dev, launcher_file.st_ino), \
                "resident still writes stderr into the launcher's unlinked start-up file after the handoff"
        if command.request.initial_work is None:
            stop = decode_control(wire.canonical({
                "version": 1, "action": "stop", "operation_id": "stop-test", "project_id": node.project_id,
                "spawn_operation_id": command.request.operation_id,
                "expected_revision": reservation.snapshot()["lifecycle"]["revision"],
                "reason": "operator_requested",
            }))
            mid = "7" * 32
            payload = _payload(dict(relay_row, body=stop.canonical.decode()), mid)
            envelope = trust.envelope("work.request", payload, operation="relay:" + mid, target=asdict(node),
                                      one_shot=False, certificate_id=trust.session_certificate)
            effect = _RelayControlEffect(_CONTROL_ADAPTER, {"id": mid}, stop, node, payload, False)
            accepted = trust.policy.admit(envelope, payload, node, AdmissionFacts(
                source_project=node.project_id, budget=SessionTreeBudget(trust.home, node.session_id, "a" * 32),
            ), effect=effect)
            assert accepted.result == "permit", accepted.reason
            from zeta.orchestrator_launcher.process_control import (
                request_stop,
                stop_path,
            )

            endpoint = stop_path(trust.home, reservation.operation_digest, proof.execution_epoch)
            assert request_stop(endpoint, proof, "sha256:" + "0" * 64) != "signalled"
            assert reservation.snapshot()["lifecycle"]["state"] == State.READY
            if launch == "resident_stop_mid_pass":
                (barrier / "hold").touch()
                deadline = monotonic() + 10
                while not (barrier / "entered").exists():
                    if monotonic() > deadline:
                        pytest.fail("resident did not start a poll pass")
                    sleep(0.05)
            assert reservation.stop_resident(accepted.receipt_id).state in {State.STOPPING, State.STOPPED}
            deadline = monotonic() + 10
            while monotonic() < deadline:
                if reservation.observe_stop().state == State.STOPPED:
                    break
                sleep(0.05)
            else:
                pytest.fail("cooperative stop did not release the exact process and lease")
            return
        committed = reservation.snapshot()
        assert committed["lifecycle"]["publication"] == "published_committed"
        assert b"canonical_request" not in (trust.home / "mesh" / custody.FILE).read_bytes()
        with trust.policy._transaction() as transaction:
            initial = reservation.prove_publication(transaction, inbox=inbox)
        assert initial["title"] == command.request.initial_work.title
        mid = "5" * 32
        work = dict(relay_row, id=mid, to=address, to_session_id=session, title="relay work", body="check status",
                    created_at=wire.ts(trust.clock.now), expires_at=wire.ts(trust.clock.now + timedelta(minutes=1)))
        target = replace(node, session_id=session)
        payload = _payload(work, mid)
        envelope = trust.envelope("work.request", payload, operation="relay:" + mid, target=asdict(target),
                                  one_shot=False, certificate_id=trust.session_certificate)
        assert receive(inbox, work, json.dumps(envelope), address=address, device=node.device_id,
                       project=node.project_id, session=session, expired=False)
        found = inbox.message(node.project_id, mid)
        assert found is not None
        status, record = found
        assert inbox.decorate(record)["authority"] == "trusted_assignment", status
        ledger = SessionTreeBudget(trust.home, session, proof.execution_epoch)
        deadline = monotonic() + 10
        while monotonic() < deadline:
            reconciliation = asyncio.run(ledger.resident_reconciliation())
            if any(item.assignment_id == mid for item in reconciliation):
                break
            sleep(0.05)
        else:
            pytest.fail("launcher-created resident did not reserve verified work")
    finally:
        child_stderr.close()
        if live_birth(proof.pid) == proof.birth_token:
            os.kill(proof.pid, signal.SIGTERM)

    deadline = monotonic() + 10
    while monotonic() < deadline:
        crashed = reservation.observe_exit()
        if crashed.state == State.CRASHED:
            break
        sleep(0.05)
    else:
        pytest.fail("exited process still owns its lease")
    restart = decode_control(wire.canonical({
        "version": 1, "action": "restart", "operation_id": "restart-test", "project_id": node.project_id,
        "spawn_operation_id": command.request.operation_id, "expected_revision": crashed.revision,
        "reason": "operator_requested",
    }))
    restart_id = "6" * 32
    payload = _payload(dict(relay_row, body=restart.canonical.decode()), restart_id)
    envelope = trust.envelope("work.request", payload, operation="relay:" + restart_id, target=asdict(node),
                              one_shot=False, certificate_id=trust.session_certificate)
    effect = _RelayControlEffect(_CONTROL_ADAPTER, {"id": restart_id}, restart, node, payload, False)
    accepted = trust.policy.admit(envelope, payload, node, AdmissionFacts(
        source_project=node.project_id, budget=SessionTreeBudget(trust.home, node.session_id, "a" * 32),
    ), effect=effect)
    assert accepted.result == "permit", accepted.reason
    starting = reservation.reserve_restart(trust.policy, accepted.receipt_id, config)
    assert starting.generation == proof.generation + 1
    replacement = start_resident(reservation, config)
    try:
        assert replacement.execution_epoch != proof.execution_epoch
        deadline = monotonic() + 10
        while monotonic() < deadline:
            if reservation.snapshot()["lifecycle"]["state"] == State.READY:
                break
            sleep(0.05)
        else:
            pytest.fail("replacement resident did not adopt its generation")
        with pytest.raises(TransitionRefused):
            reservation.reserve_restart(trust.policy, accepted.receipt_id, config)
        assert reservation.snapshot()["process"] == asdict(replacement)
    finally:
        if live_birth(replacement.pid) == replacement.birth_token:
            os.kill(replacement.pid, signal.SIGTERM)

    deadline = monotonic() + 10
    while monotonic() < deadline:
        crashed = reservation.observe_exit()
        if crashed.state == State.CRASHED:
            break
        sleep(0.05)
    else:
        pytest.fail("replacement still owns execution")
    reservation.retire(crashed.revision, inbox=inbox)
    reservation.retire(crashed.revision, inbox=inbox)
    with pytest.raises(TransitionRefused, match="spawn_retired"):
        reservation.reserve(trust.home, config, command.request, custody.ReceiptJoin(**entry["join"]),
                            slug="receiver", node_session=node.session_id)
    assert inbox.state_rows(node.project_id, message_id=initial["id"])["message"]["trusted_assignment"]
