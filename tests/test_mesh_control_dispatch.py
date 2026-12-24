"""Epoch gating, exact custody and whole canonical-request secret screening."""
from __future__ import annotations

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
    advance(tmp_path, expected_epoch=0, target_epoch=29)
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
    with (store.locked(tmp_path, 29) as transaction,
          pytest.raises(AuthorityRefusal, match="^feature_disabled$"),
          custody.ControlOwner(transaction).prepare(state, authority, target, request, accepted_at=NOW,
                                                    now=wire.timestamp(NOW))):
        pytest.fail("epoch 29 accepted custody")
    path = tmp_path / "mesh" / custody.FILE
    assert not path.exists()
    advance(tmp_path, expected_epoch=29, target_epoch=30)
    with store.locked(tmp_path, 30) as transaction:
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
    with pytest.raises(StorageFormatError), open_writer(tmp_path, capability=29):
        pytest.fail("old writer opened dispatch home")


def test_launcher_storage_epoch_and_unsafe_lock(tmp_path):
    import os

    from zeta.orchestrator_launcher import storage

    advance(tmp_path, expected_epoch=0, target_epoch=29)
    with pytest.raises(AuthorityRefusal, match="^feature_disabled$"), storage.locked(tmp_path, "runner", create=True):
        pytest.fail("epoch 29 opened launcher storage")
    assert not (tmp_path / "mesh" / storage.LOCK).exists()
    advance(tmp_path, expected_epoch=29, target_epoch=30)
    with storage.locked(tmp_path, "runner", create=True) as (directory, active, retired):
        assert not active["records"] and not retired["entries"]
        storage.publish(directory, storage.ACTIVE, active)
        storage.publish(directory, storage.TOMBSTONES, retired)
    assert os.stat(tmp_path / "mesh" / storage.ACTIVE).st_mode & 0o777 == 0o600
    with storage.locked(tmp_path, "runner") as (_, active, retired):
        assert active == {"version": 1, "device_id": "runner", "records": {}, "controls": {}, "latest_status": {}}
        assert retired == {"version": 1, "device_id": "runner", "entries": {}}
    with pytest.raises(AuthorityRefusal), storage.locked(tmp_path, "other", create=True):
        pytest.fail("another device claimed existing launcher storage")
    (tmp_path / "mesh" / storage.LOCK).chmod(0o644)
    with pytest.raises(AuthorityRefusal, match="^invalid_store$"), storage.locked(tmp_path, "runner", create=True):
        pytest.fail("launcher opened an unsafe lock")
    with pytest.raises(StorageFormatError), open_writer(tmp_path, capability=29):
        pytest.fail("old writer opened launcher home")


def test_manual_relay_address_has_one_durable_session_owner(tmp_path):
    from contextlib import ExitStack

    from tests.test_project_inbox import _projects
    from zeta.core.session import SessionManager, read_session_metadata
    from zeta.core.session_files import SessionError

    home = tmp_path / ".zeta"
    advance(home, expected_epoch=0, target_epoch=30)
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
