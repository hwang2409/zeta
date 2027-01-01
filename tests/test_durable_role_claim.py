"""Fail-closed cases for the unwired role store, using only temporary homes."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import zeta.durable_roles as role_module
from tests.support.owned import hang_guard
from tests.support.processes import child_handshake
from zeta.attention_records import AttentionRecord
from zeta.core.child_spawn_operation import RepositoryIdentity, WorktreeReservation
from zeta.core.session_execution import OwnerHint, SessionExecutionLease
from zeta.core.session_files import (
    reservation_path,
    session_directory,
    unlink_session_file,
)
from zeta.core.session_metadata import SessionMetadata
from zeta.core.store import ConversationStore
from zeta.durable_roles import (
    LaneMutationAck,
    RoleBusy,
    RoleConflict,
    RoleError,
    RoleRecord,
    RoleRef,
    SwitchAck,
    claim_role,
    digest_publish,
    resolve_role,
)
from zeta.durable_roles._validation import role_name_id
from zeta.durable_roles.digest_publish import LaneDigestUnavailable, refresh_lane_digest
from zeta.durable_roles.lane_commands import (
    ConfirmLead,
    CreateLane,
    EditQueue,
    FinishLead,
    ReserveLead,
    SetLeadHold,
    TransferLane,
)
from zeta.durable_roles.lanes import (
    FinishReceipt,
    FinishReport,
    HoldReason,
    LaneState,
    LaneWorktree,
    SpawnBinding,
)
from zeta.durable_roles.records import MAX_LANES
from zeta.project_registry import ProjectRegistry
from zeta.storage_format import advance, open_writer

pytestmark = pytest.mark.platform

ROLE = "a" * 32
SOURCE = "1" * 32
TARGET = "2" * 32
THIRD = "3" * 32
ADOPT = "b" * 32
REPLACE = "c" * 32
ATTENTION = "d" * 32
STAMP = "2026-01-01T00:00:00+00:00"


def allow(_root, _ref):
    return True


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(json.dumps(value), encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.fixture
def authority(tmp_path):
    home = tmp_path / ".zeta"
    advance(home, expected_epoch=0)
    with open_writer(home) as writer:
        registry = ProjectRegistry(home / "projects", _storage_lease=writer)
        project = registry.create_project("role fixture", "checkpoint").project_id
        for root in (SOURCE, TARGET, THIRD):
            meta = SessionMetadata.new(
                session_id=root, provider="anthropic", model="test",
                cwd=str(tmp_path), retained_tail=4, compaction_budget=4096, project_id=project,
            )
            _write(home / "sessions" / root / "meta.json", meta.to_dict())
            with ConversationStore(home / "sessions", session_id=root, cwd=tmp_path, _storage_lease=writer):
                pass
        yield registry, project, home


def _adopt(claim, refs=()):
    return claim.switch(expected=None, switch_id=ADOPT, new_root=SOURCE, refs=refs, permit=allow)


def _switch_ack(record: RoleRecord) -> SwitchAck:
    return SwitchAck(
        role_id=record.role_id,
        current_root=record.current_root,
        generation=record.generation,
        revision=record.revision,
        handoff=record.handoff,
    )


def _attention(home, project, *, item_id=ATTENTION, root=SOURCE, **changes):
    record = AttentionRecord(
        id=item_id, created_at=STAMP, session_id=root, project_id=project,
        entry_id=None, entry_seq=None, lane="test", title="do not copy this title",
        why="do not copy this prompt", options=(), recommendation=None, status="open",
    )
    return _write(home / "sessions" / root / "attention" / f"{item_id}.json", {
        **record.to_dict(), **changes,
    })


def _child(home, **changes):
    return _write(home / "sessions" / SOURCE / "agents/1/agents/2/agent_lifecycle.json", {
        "handle": f"{SOURCE}:1:2", "depth": 2, "state": "running", "started_at": STAMP,
        "agent_type": "general", "current_step": "do not copy this draft", **changes,
    })


def test_independent_same_process_claimants_are_busy(authority):
    registry, project, home = authority
    with open_writer(home) as another_writer:
        contender = ProjectRegistry(registry.root, _storage_lease=another_writer)

        def acquire():
            with claim_role(contender, project, ROLE):
                pytest.fail("independent contender acquired the held role")

        with claim_role(registry, project, ROLE) as expired, ThreadPoolExecutor(1) as executor:
            with pytest.raises(RoleBusy, match="role_busy"):
                acquire()
            with pytest.raises(RoleBusy, match="role_busy"):
                executor.submit(acquire).result(timeout=hang_guard())
            with claim_role(contender, project, "e" * 32) as other:
                assert other.read() is None
        with claim_role(contender, project, ROLE) as successor:
            with pytest.raises(RoleConflict, match="stale"):
                expired.read()
            assert successor.read() is None


@pytest.mark.parametrize("commit", [False, True])
def test_process_death_releases_claim_without_losing_committed_pointer(authority, commit):
    registry, project, home = authority
    program = """
import os, signal, sys
from pathlib import Path
from zeta.durable_roles import claim_role
from zeta.project_registry import ProjectRegistry

home, project, role, root, op, commit = sys.argv[1:]
with claim_role(ProjectRegistry(Path(home) / 'projects'), project, role) as claim:
    if commit == 'True':
        claim.switch(expected=None, switch_id=op, new_root=root, refs=(), permit=lambda *_: True)
    os.write(int(os.environ['ZETA_TEST_READY_FD']), b'ZETA_TEST_READY\\n')
    signal.pause()
"""
    with child_handshake() as handshake:
        child = subprocess.Popen(
            [sys.executable, "-c", program, str(home), project, ROLE, SOURCE, ADOPT, str(commit)],
            env={**os.environ, **handshake.child_env(), "ZETA_HOME": str(home)},
            pass_fds=handshake.pass_fds,
        )
        try:
            handshake.wait_sync(process=child, timeout=hang_guard())
            with pytest.raises(RoleBusy, match="role_busy"), claim_role(registry, project, ROLE):
                pytest.fail("claimed while the other process was alive")
        finally:
            child.kill()
            child.wait(timeout=hang_guard())
    with claim_role(registry, project, ROLE) as claim:
        previous = claim.read()
        assert (previous is not None) is commit
        recovered = _adopt(claim)
        assert type(recovered) is SwitchAck
        assert recovered.generation == 1
        if commit:
            assert recovered == _switch_ack(previous)
            assert claim.read() == previous


def test_switch_refuses_resident_session_owner_and_releases_earlier_leases(authority):
    registry, project, home = authority
    with session_directory(home / "sessions", TARGET, lifetime=True) as (_, fd):
        owner = SessionExecutionLease.acquire(fd, session_id=TARGET, owner=OwnerHint("serve"), home=home)
        try:
            with claim_role(registry, project, ROLE) as claim:
                _adopt(claim)
                adopted = claim.read()
                with pytest.raises(RoleBusy, match="busy"):
                    claim.switch(expected=adopted, switch_id=REPLACE, new_root=TARGET, refs=(), permit=allow)
                assert claim.read() == adopted
                owner.assert_owned()
                with session_directory(home / "sessions", SOURCE, lifetime=True) as (_, source_fd):
                    source = SessionExecutionLease.acquire(
                        source_fd, session_id=SOURCE, owner=OwnerHint("serve"),
                        require_unowned=True, home=home,
                    )
                    source.close()
        finally:
            owner.close()


def test_switch_cas_and_latest_exact_retry(authority, monkeypatch):
    registry, project, home = authority
    _attention(home, project)
    _child(home)
    refs = (RoleRef("child", SOURCE, f"{SOURCE}:1:2"), RoleRef("attention", SOURCE, ATTENTION))
    document = registry.root / project / "durable_roles.json"
    publish = role_module.atomic_publish_file

    def interrupted(*_args, **_kwargs):
        raise OSError("before replace")

    def lost_reply(*args, **kwargs):
        publish(*args, **kwargs)
        raise OSError("after replace")

    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim, refs)
        adopted = claim.read()
        original = document.read_bytes()
        args = {"expected": adopted, "switch_id": REPLACE, "new_root": TARGET, "refs": refs, "permit": allow}
        with pytest.raises(RoleConflict, match="drop carried"):
            claim.switch(**{**args, "refs": ()})
        monkeypatch.setattr(role_module, "atomic_publish_file", interrupted)
        with pytest.raises(OSError, match="before replace"):
            claim.switch(**args)
        assert document.read_bytes() == original
        monkeypatch.setattr(role_module, "atomic_publish_file", lost_reply)
        with pytest.raises(OSError, match="after replace"):
            claim.switch(**args)
        replaced = claim.read()
        assert replaced.generation == 2
        assert replaced.handoff.previous_root == SOURCE
        assert replaced.handoff.refs == tuple(sorted(refs))
        with pytest.raises(RoleConflict, match="CAS conflict"):
            claim.switch(**{**args, "new_root": THIRD})
        with pytest.raises(RoleConflict, match="CAS conflict"):
            _adopt(claim, refs)
        monkeypatch.setattr(role_module, "atomic_publish_file", interrupted)
        assert claim.switch(**args) == _switch_ack(replaced)
        saved = json.loads(document.read_bytes())["roles"][ROLE]
        assert saved["handoff"]["switch_id"] == REPLACE
        assert ADOPT not in document.read_text()
        assert "do not copy" not in document.read_text()


def test_exact_retry_fsyncs_project_directory_under_lock_after_fsync_failure(authority, monkeypatch):
    registry, project, _ = authority
    project_stat = os.stat(registry.root / project)
    project_identity = (project_stat.st_dev, project_stat.st_ino)
    real_project_lock = registry._project_lock
    real_fsync = os.fsync
    held_locks: list[tuple[str, str, bool]] = []
    dir_fsyncs: list[tuple[tuple[str, str, bool], ...]] = []
    fail_remaining = 2

    @contextmanager
    def tracked_project_lock(project_id, domain, *, exclusive):
        entry = (project_id, domain, exclusive)
        with real_project_lock(project_id, domain, exclusive=exclusive) as fd:
            held_locks.append(entry)
            try:
                yield fd
            finally:
                held_locks.pop()

    def tracked_fsync(fd):
        nonlocal fail_remaining
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == project_identity:
            dir_fsyncs.append(tuple(held_locks))
            if fail_remaining > 0:
                fail_remaining -= 1
                raise OSError("directory fsync failed")
        return real_fsync(fd)

    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        adopted = claim.read()
        # test-contract: seam observe the real project-domain lock at directory fsync.
        monkeypatch.setattr(registry, "_project_lock", tracked_project_lock)
        monkeypatch.setattr(os, "fsync", tracked_fsync)
        args = {"expected": adopted, "switch_id": REPLACE, "new_root": TARGET, "refs": (), "permit": allow}
        with pytest.raises(OSError, match="directory fsync failed"):
            claim.switch(**args)
        committed = claim.read()
        assert committed is not None
        assert committed.current_root == TARGET
        assert committed.generation == 2
        with pytest.raises(OSError, match="directory fsync failed"):
            claim.switch(**args)
        assert claim.switch(**args) == _switch_ack(committed)
        assert len(dir_fsyncs) == 3
        assert all((project, "durable-roles", True) in locks for locks in dir_fsyncs)


def test_exact_committed_retry_succeeds_after_unreferenced_source_deleted(authority, monkeypatch):
    registry, project, home = authority
    publish = role_module.atomic_publish_file

    def lost_reply(*args, **kwargs):
        publish(*args, **kwargs)
        raise OSError("lost reply")

    def unexpected_publish(*_args, **_kwargs):
        raise AssertionError("exact committed retry must not republish")

    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        adopted = claim.read()
        args = {"expected": adopted, "switch_id": REPLACE, "new_root": TARGET, "refs": (), "permit": allow}
        monkeypatch.setattr(role_module, "atomic_publish_file", lost_reply)
        with pytest.raises(OSError, match="lost reply"):
            claim.switch(**args)
        committed = claim.read()
        assert committed is not None
        assert committed.current_root == TARGET
        assert committed.generation == 2
        shutil.rmtree(home / "sessions" / SOURCE)
        monkeypatch.setattr(role_module, "atomic_publish_file", unexpected_publish)
        with pytest.raises(RoleConflict, match="CAS conflict"):
            claim.switch(**{**args, "new_root": THIRD})
        with pytest.raises(RoleConflict, match="CAS conflict"):
            claim.switch(**{**args, "expected": None})
        with pytest.raises(RoleError, match="reference unavailable"):
            claim.switch(**{**args, "permit": lambda root, _ref: root != TARGET})
        with pytest.raises(RoleError, match="reference unavailable"):
            claim.switch(**{**args, "permit": lambda root, _ref: root != SOURCE})
        assert claim.switch(**args) == _switch_ack(committed)

        carried_ref = RoleRef("attention", TARGET, ATTENTION)
        att_path = _attention(home, project, root=TARGET)
        second_args = {
            "expected": committed, "switch_id": "e" * 32, "new_root": THIRD,
            "refs": (carried_ref,), "permit": allow,
        }
        monkeypatch.setattr(role_module, "atomic_publish_file", lost_reply)
        with pytest.raises(OSError, match="lost reply"):
            claim.switch(**second_args)
        committed_with_ref = claim.read()
        assert committed_with_ref is not None
        assert committed_with_ref.current_root == THIRD
        assert committed_with_ref.generation == 3
        att_path.unlink()
        monkeypatch.setattr(role_module, "atomic_publish_file", unexpected_publish)
        with pytest.raises(RoleError, match="reference unavailable"):
            claim.switch(**{**second_args, "permit": lambda _root, item: item != carried_ref})
        assert claim.switch(**second_args) == _switch_ack(committed_with_ref)


@pytest.mark.parametrize("change", ["unknown", "duplicate", "generation", "version", "root", "handoff", "oversize"])
def test_corrupt_document_is_never_treated_as_absent(authority, change):
    registry, project, _ = authority
    document = registry.root / project / "durable_roles.json"
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        adopted = claim.read()
        raw = document.read_bytes()
        match change:
            case "unknown":
                bad = raw.replace(b'"version":3', b'"unknown":null,"version":3')
            case "duplicate":
                bad = raw.replace(b'"version":3', b'"version":3,"version":3')
            case "generation":
                bad = raw.replace(b'"generation":1', b'"generation":true')
            case "version":
                bad = raw.replace(b'"version":3', b'"version":4')
            case "root":
                bad = raw.replace(SOURCE.encode(), b"../outside")
            case "handoff":
                bad = raw.replace(b'"previous_root":null', f'"previous_root":"{SOURCE}"'.encode())
            case "oversize":
                bad = raw + b" " * (256 * 1024)
        document.write_bytes(bad)
        with pytest.raises(RoleError):
            claim.read()
        with pytest.raises(RoleError):
            claim.switch(expected=adopted, switch_id=REPLACE, new_root=TARGET, refs=(), permit=allow)
        assert document.read_bytes() == bad


@pytest.mark.parametrize("failure", ["missing", "wrong-attention-owner", "wrong-child-handle", "reserved", "symlink"])
def test_switch_checks_original_ref_identity_without_publishing(authority, failure):
    registry, project, home = authority
    attention = RoleRef("attention", SOURCE, ATTENTION)
    child = RoleRef("child", SOURCE, f"{SOURCE}:1:2")
    path = _attention(home, project)
    _child(home)
    match failure:
        case "missing":
            path.unlink()
        case "wrong-attention-owner":
            _attention(home, project, session_id=TARGET)
        case "wrong-child-handle":
            _child(home, handle=f"{SOURCE}:1:3")
        case "reserved":
            _write(reservation_path(home, SOURCE), {})
        case "symlink":
            path.rename(path.with_suffix(".moved"))
            path.symlink_to(path.with_suffix(".moved"))
    with claim_role(registry, project, ROLE) as claim:
        with pytest.raises(RoleError, match="reference unavailable"):
            _adopt(claim, (child, attention))
        assert claim.read() is None


@pytest.mark.parametrize("handle", [f"{TARGET}:1", f"{SOURCE}:01", f"{SOURCE}:../1", f"{SOURCE}:"])
def test_noncanonical_child_handles_are_rejected(handle):
    with pytest.raises(ValueError, match="child run id"):
        RoleRef("child", SOURCE, handle)


def test_brief_is_bounded_stable_and_rechecks_current_permission(authority):
    registry, project, home = authority
    refs = tuple(RoleRef("attention", SOURCE, f"{i:032x}") for i in range(64))
    for ref in refs:
        _attention(home, project, item_id=ref.item_id)
    with claim_role(registry, project, ROLE) as claim:
        with pytest.raises(RoleError, match="reference unavailable"):
            claim.switch(expected=None, switch_id=ADOPT, new_root=SOURCE, refs=refs,
                         permit=lambda _root, ref: ref != refs[0])
        assert claim.read() is None
        _adopt(claim, tuple(reversed(refs)))
        with pytest.raises(RoleError, match="reference unavailable"):
            role_module.brief(registry, project, ROLE, lambda _root, ref: ref != refs[-1])
        brief = role_module.brief(registry, project, ROLE, allow)
        assert brief == role_module.brief(registry, project, ROLE, allow)
        assert len(brief.text.encode("utf-8")) <= 4096
        assert "attention open: 64" in brief.text
        assert "do not copy" not in brief.text
        assert tuple(fact.ref for fact in brief.facts) == refs
        shown = sum(line.startswith(f"attention {SOURCE} ") for line in brief.text.splitlines())
        assert 0 < shown < len(refs)
        assert brief.text.endswith(f"omitted: {len(refs) - shown}\n")


def test_legacy_epoch_cannot_create_role_lock(tmp_path: Path):
    home = tmp_path / ".zeta"
    advance(home, expected_epoch=0, target_epoch=1)
    with open_writer(home) as writer:
        registry = ProjectRegistry(home / "projects", _storage_lease=writer)
        project = registry.create_project("role fixture", "checkpoint").project_id
        with pytest.raises(RoleError, match="named project locks"), claim_role(registry, project, ROLE):
            pytest.fail("claimed without named project locks")
        assert not list((registry.root / project).glob("*durable*"))


LANE = "e" * 32
OTHER_ROLE = "f" * 32
FIRST, SECOND = "ZETA-629", "ZETA-630"


def _lane():
    return LaneState(
        LANE, "léad", (FIRST, SECOND), ROLE,
        LaneWorktree(
            RepositoryIdentity("/private/repo", "/private/repo/.git", 1, 2),
            WorktreeReservation("lead", "/private/repo/.worktrees/lead", "topic", "main", "4" * 40),
            "5" * 64,
        ),
        "profile-v1", "models:pool", "accounts:pool",
    )


def _permit_lane(_role, _lane_id, _command, _root, _ref):
    return True


def _mutation(record, command, *, nonce="1", permit=_permit_lane):
    return {
        "lane_id": LANE, "expected_revision": record.revision,
        "operation_id": f"{record.role_id}:{record.revision}:{nonce * 32}", "command": command, "permit": permit,
    }


def _canonical(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def test_v1_role_reads_without_rewrite_and_first_lane_command_upgrades(authority):
    registry, project, _ = authority
    document = registry.root / project / "durable_roles.json"
    legacy = _canonical({
        "version": 1, "project_id": project, "roles": {ROLE: {
            "role_id": ROLE, "current_root": SOURCE, "generation": 3,
            "handoff": {"source_root": TARGET, "previous_root": TARGET, "switch_id": REPLACE, "refs": []},
        }},
    })
    document.touch(mode=0o600)
    document.write_bytes(legacy)
    with claim_role(registry, project, ROLE) as claim:
        original = claim.read()
        assert original.revision == original.generation == 3
        assert original.lanes == ()
        assert document.read_bytes() == legacy
        ack = role_module.mutate_lane(registry, project, ROLE, **_mutation(original, CreateLane(_lane())))
        committed = claim.read()
        assert type(ack) is LaneMutationAck
        assert (ack.role_id, ack.lane_id, ack.revision) == (ROLE, LANE, original.revision + 1)
        assert committed.generation == original.generation
        assert committed.handoff == original.handoff
    assert json.loads(document.read_bytes())["version"] == 3
    with claim_role(registry, project, ROLE) as claim:
        assert claim.read() == committed


@pytest.mark.parametrize("change", ["owner", "lead", "worktree", "unknown", "receipt", "lane-limit", "revision"])
def test_malformed_lane_document_fails_closed(authority, change):
    registry, project, _ = authority
    document = registry.root / project / "durable_roles.json"
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), CreateLane(_lane())))
        created = claim.read()
        role_module.mutate_lane(registry, project, ROLE, **_mutation(created, ReserveLead()))
        doc = json.loads(document.read_bytes())
        role = doc["roles"][ROLE]
        lane = role["lanes"][0]
        match change:
            case "owner":
                lane["owner_role"] = OTHER_ROLE
            case "lead":
                lane["lead"]["reservation"]["ticket"] = SECOND
            case "worktree":
                lane["worktree"]["target"]["base_sha"] = "wrong"
            case "unknown":
                lane["lead"]["other"] = None
            case "receipt":
                role["lane_receipt"]["operation_id"] = f"{ROLE}:1:{'1' * 32}"
            case "lane-limit":
                role["lanes"] = [dict(lane, lane_id=f"{i:032x}", lead=None) for i in range(MAX_LANES + 1)]
            case "revision":
                role["revision"] = True
        bad = _canonical(doc)
        document.write_bytes(bad)
        with pytest.raises(RoleError, match="invalid durable role document"):
            claim.read()
        with pytest.raises(RoleError, match="invalid durable role document"):
            role_module.mutate_lane(registry, project, ROLE, **_mutation(created, EditQueue(())))
        assert document.read_bytes() == bad


def test_lane_replay_is_authorized_and_never_rewrites_or_rebases(authority, monkeypatch):
    registry, project, _ = authority
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        adopted = claim.read()
        create = _mutation(adopted, CreateLane(_lane()))
        created_ack = role_module.mutate_lane(registry, project, ROLE, **create)
        created = claim.read()
        assert type(created_ack) is LaneMutationAck
        assert created_ack.revision == created.revision == adopted.revision + 1
        assert (created.current_root, created.generation, created.handoff) == (
            adopted.current_root, adopted.generation, adopted.handoff,
        )
        with pytest.raises(RoleConflict, match="CAS conflict"):
            claim.switch(expected=adopted, switch_id=REPLACE, new_root=TARGET, refs=(), permit=allow)

    def unexpected_publish(*_args, **_kwargs):
        pytest.fail("only a fresh authorized operation may publish")

    with claim_role(registry, project, ROLE) as claim:
        with monkeypatch.context() as patch:
            patch.setattr(role_module, "atomic_publish_file", unexpected_publish)
            with pytest.raises(RoleError, match="mutation unavailable"):
                role_module.mutate_lane(registry, project, ROLE, **dict(create, permit=lambda *_: False))
            assert role_module.mutate_lane(registry, project, ROLE, **create) == created_ack
            with pytest.raises(RoleConflict, match="intent mismatch"):
                role_module.mutate_lane(registry, project, ROLE, **dict(create, command=ReserveLead()))
            with pytest.raises(RoleConflict, match="CAS conflict"):
                role_module.mutate_lane(registry, project, ROLE, **_mutation(adopted, ReserveLead(), nonce="2"))
            with pytest.raises(RoleConflict, match="ID must match"):
                role_module.mutate_lane(registry, project, ROLE, **dict(create, expected_revision=created.revision))
        edited_ack = role_module.mutate_lane(registry, project, ROLE, **_mutation(created, EditQueue((SECOND,))))
        edited = claim.read()
        assert edited_ack.revision == edited.revision
        with pytest.raises(RoleConflict, match="CAS conflict"):
            role_module.mutate_lane(registry, project, ROLE, **create)
        assert claim.read() == edited


def test_switch_preserves_lane_and_finish_replay_does_not_advance_twice(authority):
    registry, project, _ = authority
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), CreateLane(_lane())))
        created = claim.read()
        reserve = _mutation(created, ReserveLead())
        reserve_ack = role_module.mutate_lane(registry, project, ROLE, **reserve)
        pending = claim.read()
        assert reserve_ack.revision == pending.revision
        old = pending.lanes[0].pending_spawn
        assert old.source_root == SOURCE
        args = {"expected": pending, "switch_id": REPLACE, "new_root": TARGET, "refs": (), "permit": allow}
        switch_ack = claim.switch(**args)
        switched = claim.read()
        assert switch_ack == _switch_ack(switched)
        assert switched.generation == pending.generation + 1
        assert switched.revision == pending.revision + 1
        assert switched.lanes == pending.lanes
        assert claim.switch(**args) == switch_ack
        with pytest.raises(RoleConflict, match="CAS conflict"):
            role_module.mutate_lane(registry, project, ROLE, **reserve)
    with claim_role(registry, project, ROLE) as claim:
        assert claim.read() == switched
        role_module.mutate_lane(registry, project, ROLE, **_mutation(switched, SetLeadHold(old, HoldReason.MANUAL)))
        held = claim.read()
        assert held.lanes[0].lead.hold_reason is HoldReason.MANUAL
        assert held.lanes[0].pending_spawn is None
        role_module.mutate_lane(registry, project, ROLE, **_mutation(held, SetLeadHold(old, None)))
        released = claim.read()
        assert released.lanes[0].pending_spawn == old
        binding = SpawnBinding(old, old.operation_id, f"{SOURCE}:1")
        confirm = _mutation(released, ConfirmLead(binding))
        with pytest.raises(RoleError, match="mutation unavailable"):
            role_module.mutate_lane(registry, project, ROLE, **dict(confirm, permit=lambda _role, _lane, _intent, _root, ref: ref is None))
        confirm_ack = role_module.mutate_lane(registry, project, ROLE, **confirm)
        active = claim.read()
        assert role_module.mutate_lane(registry, project, ROLE, **confirm) == confirm_ack
        wrong_binding = SpawnBinding(old, old.operation_id, f"{SOURCE}:2")
        with pytest.raises(RoleConflict, match="intent mismatch"):
            role_module.mutate_lane(registry, project, ROLE, **dict(confirm, command=ConfirmLead(wrong_binding)))
        done = FinishLead(FinishReceipt(binding, stopped=True, report=FinishReport.DONE))
        finish = _mutation(active, done)
        finish_ack = role_module.mutate_lane(registry, project, ROLE, **finish)
        advanced = claim.read()
        assert role_module.mutate_lane(registry, project, ROLE, **finish) == finish_ack
        assert advanced.lanes[0].queue == (SECOND,)
        next_spawn = advanced.lanes[0].pending_spawn
        assert next_spawn.source_root == TARGET
        assert next_spawn.attempt == old.attempt + 1
        with pytest.raises(RoleConflict, match="intent mismatch"):
            role_module.mutate_lane(registry, project, ROLE, **dict(finish, command=FinishLead(replace(done.receipt, report=FinishReport.FAILED))))
        role_module.mutate_lane(registry, project, ROLE, **_mutation(advanced, done))
        unchanged = claim.read()
        assert unchanged.lanes == advanced.lanes
        with pytest.raises(RoleConflict, match="CAS conflict"):
            role_module.mutate_lane(registry, project, ROLE, **finish)
        assert claim.read() == unchanged


def test_vacant_lane_transfer_commits_both_roles(authority):
    registry, project, _ = authority
    with claim_role(registry, project, OTHER_ROLE) as other:
        other.switch(expected=None, switch_id=ADOPT, new_root=TARGET, refs=(), permit=allow)
        target = other.read()
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), CreateLane(_lane())))
        created = claim.read()
        transfer = _mutation(created, TransferLane(OTHER_ROLE, target.revision))
        with pytest.raises(RoleError, match="mutation unavailable"):
            role_module.mutate_lane(registry, project, ROLE, **dict(transfer, permit=lambda role, *_: role == ROLE))
        with pytest.raises(RoleConflict, match="CAS conflict"):
            role_module.mutate_lane(registry, project, ROLE, **dict(transfer, command=TransferLane(OTHER_ROLE, target.revision + 1)))
        assert claim.read() == created
        # The target's host keeps its claim: a lane transfer needs only the document lock.
        with claim_role(registry, project, OTHER_ROLE) as hosted:
            moved_ack = role_module.mutate_lane(registry, project, ROLE, **transfer)
            assert hosted.read().lanes == (_lane().change_owner(OTHER_ROLE),)
        moved = claim.read()
        assert moved.lanes == ()
        assert moved_ack.revision == moved.revision == created.revision + 1
        assert role_module.mutate_lane(registry, project, ROLE, **transfer) == moved_ack
    with claim_role(registry, project, OTHER_ROLE) as other:
        received = other.read()
        assert received.lanes == (_lane().change_owner(OTHER_ROLE),)
        assert received.revision == target.revision + 1
        assert received.generation == target.generation
        role_module.mutate_lane(registry, project, OTHER_ROLE, **_mutation(received, ReserveLead()))
        occupied = other.read()
        with pytest.raises(RoleConflict, match="cannot transfer an occupied lane"):
            role_module.mutate_lane(registry, project, OTHER_ROLE, **_mutation(occupied, TransferLane(ROLE, moved.revision)))
        assert other.read() == occupied


def test_operation_acks_exclude_unrelated_lanes_carried_refs_and_private_fields(authority):
    registry, project, home = authority
    _attention(home, project)
    _child(home)
    carried_refs = (RoleRef("child", SOURCE, f"{SOURCE}:1:2"), RoleRef("attention", SOURCE, ATTENTION))
    other_lane_id = "9" * 32
    lane_b = LaneState(
        other_lane_id, "secret-lane-b", ("ZETA-999",), ROLE,
        LaneWorktree(
            RepositoryIdentity("/private/repo-b", "/private/repo-b/.git", 3, 4),
            WorktreeReservation("lane-b", "/private/repo-b/.worktrees/lane-b", "topic-b", "main", "6" * 40),
            "7" * 64,
        ),
        "profile-b", "models:pool-b", "accounts:pool-b",
    )
    lane_a = _lane()
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim, carried_refs)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), CreateLane(lane_a)))
        role_module.mutate_lane(registry, project, ROLE, **{**_mutation(claim.read(), CreateLane(lane_b)), "lane_id": other_lane_id})
        role_module.mutate_lane(registry, project, ROLE, **{**_mutation(claim.read(), ReserveLead()), "lane_id": other_lane_id})
        b_res = next(lane for lane in claim.read().lanes if lane.lane_id == other_lane_id).pending_spawn
        b_binding = SpawnBinding(b_res, b_res.operation_id, f"{SOURCE}:7")
        role_module.mutate_lane(registry, project, ROLE, **{**_mutation(claim.read(), ConfirmLead(b_binding)), "lane_id": other_lane_id})
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), ReserveLead()))
        a_res = next(lane for lane in claim.read().lanes if lane.lane_id == LANE).pending_spawn
        a_binding = SpawnBinding(a_res, a_res.operation_id, f"{SOURCE}:8")
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), ConfirmLead(a_binding)))
        before_edit = claim.read()

        def permit_lane_a_only(role_id, lane_id, _command, root, ref):
            return role_id == ROLE and lane_id == LANE and root == SOURCE and ref is None

        edit = _mutation(before_edit, EditQueue((FIRST, "ZETA-631")), permit=permit_lane_a_only)
        ack = role_module.mutate_lane(registry, project, ROLE, **edit)
        replay_ack = role_module.mutate_lane(registry, project, ROLE, **edit)
        assert type(ack) is LaneMutationAck
        assert replay_ack == ack
        assert not isinstance(ack, RoleRecord)
        assert not hasattr(ack, "lanes")
        assert not hasattr(ack, "handoff")
        ack_payload = json.dumps(asdict(ack), sort_keys=True)
        for forbidden in (
            other_lane_id, "secret-lane-b", "ZETA-999",
            "/private/repo-b", "7" * 64, "profile-b", "models:pool-b", "accounts:pool-b", b_binding.run_id,
            ATTENTION, f"{SOURCE}:1:2",
            "/private/repo", "5" * 64, "profile-v1", "models:pool", "accounts:pool", a_binding.run_id,
        ):
            assert forbidden not in ack_payload

        before_switch = claim.read()
        switch_args = {
            "expected": before_switch, "switch_id": REPLACE,
            "new_root": TARGET, "refs": carried_refs, "permit": allow,
        }
        switch_ack = claim.switch(**switch_args)
        replay_switch_ack = claim.switch(**switch_args)
        assert type(switch_ack) is SwitchAck
        assert replay_switch_ack == switch_ack
        assert not isinstance(switch_ack, RoleRecord)
        assert not hasattr(switch_ack, "lanes")
        assert not hasattr(switch_ack, "lane_receipt")
        switch_payload = json.dumps(asdict(switch_ack), sort_keys=True)
        for forbidden in (
            LANE, other_lane_id, "secret-lane-b", "ZETA-999",
            "/private/repo", "/private/repo-b", "5" * 64, "7" * 64,
            "profile-v1", "profile-b", a_binding.run_id, b_binding.run_id,
        ):
            assert forbidden not in switch_payload
        assert claim.read().lanes == before_switch.lanes


@pytest.mark.parametrize("failure_mode", ["lost-reply", "fsync-failure"])
def test_lane_reserve_and_finish_retry_syncs_on_reopen_without_double_effect(authority, monkeypatch, failure_mode):
    registry, project, _ = authority
    project_stat = os.stat(registry.root / project)
    project_identity = (project_stat.st_dev, project_stat.st_ino)
    real_project_lock = registry._project_lock
    real_fsync = os.fsync
    real_publish = role_module.atomic_publish_file
    held_locks: list[tuple[str, str, bool]] = []
    dir_fsyncs: list[tuple[tuple[str, str, bool], ...]] = []
    fail_fsync = 0

    @contextmanager
    def tracked_project_lock(project_id, domain, *, exclusive):
        entry = (project_id, domain, exclusive)
        with real_project_lock(project_id, domain, exclusive=exclusive) as fd:
            held_locks.append(entry)
            try:
                yield fd
            finally:
                held_locks.pop()

    def tracked_fsync(fd):
        nonlocal fail_fsync
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == project_identity:
            dir_fsyncs.append(tuple(held_locks))
            if fail_fsync > 0:
                fail_fsync -= 1
                raise OSError("directory fsync failed")
        return real_fsync(fd)

    def lost_reply(*args, **kwargs):
        real_publish(*args, **kwargs)
        raise OSError("lost reply")

    def unexpected_publish(*_args, **_kwargs):
        pytest.fail("exact committed lane retry must not republish")

    queue = (FIRST, SECOND, "ZETA-631")
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), CreateLane(replace(_lane(), queue=queue))))
        created = claim.read()

    # test-contract: seam observe the real project-domain lock at directory fsync.
    monkeypatch.setattr(registry, "_project_lock", tracked_project_lock)
    monkeypatch.setattr(os, "fsync", tracked_fsync)

    reserve = _mutation(created, ReserveLead())
    dir_fsyncs.clear()
    with claim_role(registry, project, ROLE) as claim:
        if failure_mode == "lost-reply":
            monkeypatch.setattr(role_module, "atomic_publish_file", lost_reply)
            with pytest.raises(OSError, match="lost reply"):
                role_module.mutate_lane(registry, project, ROLE, **reserve)
        else:
            fail_fsync = 2
            with pytest.raises(OSError, match="directory fsync failed"):
                role_module.mutate_lane(registry, project, ROLE, **reserve)

    monkeypatch.setattr(role_module, "atomic_publish_file", unexpected_publish)
    with claim_role(registry, project, ROLE) as claim:
        fsyncs_before_deny = len(dir_fsyncs)
        with pytest.raises(RoleError, match="mutation unavailable"):
            role_module.mutate_lane(registry, project, ROLE, **dict(reserve, permit=lambda *_: False))
        assert len(dir_fsyncs) == fsyncs_before_deny
        if failure_mode == "fsync-failure":
            with pytest.raises(OSError, match="directory fsync failed"):
                role_module.mutate_lane(registry, project, ROLE, **reserve)
        reserve_ack = role_module.mutate_lane(registry, project, ROLE, **reserve)
        reserved = claim.read()
        assert type(reserve_ack) is LaneMutationAck
        assert reserve_ack.revision == reserved.revision == created.revision + 1
        assert reserved.lanes[0].last_attempt == 1
        assert reserved.lanes[0].queue == queue
        assert reserved.lanes[0].pending_spawn is not None
        assert reserved.lanes[0].pending_spawn.attempt == 1
        assert reserved.lanes[0].pending_spawn.ticket == FIRST
        expected_fsyncs = 2 if failure_mode == "lost-reply" else 3
        assert len(dir_fsyncs) == expected_fsyncs
        assert all((project, "durable-roles", True) in locks for locks in dir_fsyncs)

    monkeypatch.setattr(role_module, "atomic_publish_file", real_publish)
    with claim_role(registry, project, ROLE) as claim:
        pending = reserved.lanes[0].pending_spawn
        binding = SpawnBinding(pending, pending.operation_id, f"{SOURCE}:1")
        role_module.mutate_lane(registry, project, ROLE, **_mutation(reserved, ConfirmLead(binding)))
        active = claim.read()

    finish = _mutation(active, FinishLead(FinishReceipt(binding, stopped=True, report=FinishReport.DONE)))
    dir_fsyncs.clear()
    with claim_role(registry, project, ROLE) as claim:
        if failure_mode == "lost-reply":
            monkeypatch.setattr(role_module, "atomic_publish_file", lost_reply)
            with pytest.raises(OSError, match="lost reply"):
                role_module.mutate_lane(registry, project, ROLE, **finish)
        else:
            fail_fsync = 2
            with pytest.raises(OSError, match="directory fsync failed"):
                role_module.mutate_lane(registry, project, ROLE, **finish)

    monkeypatch.setattr(role_module, "atomic_publish_file", unexpected_publish)
    with claim_role(registry, project, ROLE) as claim:
        bound_child = RoleRef("child", SOURCE, binding.run_id)
        fsyncs_before_deny = len(dir_fsyncs)
        with pytest.raises(RoleError, match="mutation unavailable"):
            role_module.mutate_lane(registry, project, ROLE, **dict(finish, permit=lambda _role, _lane, _command, _root, ref: ref != bound_child))
        assert len(dir_fsyncs) == fsyncs_before_deny
        if failure_mode == "fsync-failure":
            with pytest.raises(OSError, match="directory fsync failed"):
                role_module.mutate_lane(registry, project, ROLE, **finish)
        finish_ack = role_module.mutate_lane(registry, project, ROLE, **finish)
        advanced = claim.read()
        assert type(finish_ack) is LaneMutationAck
        assert finish_ack.revision == advanced.revision == active.revision + 1
        assert advanced.lanes[0].last_attempt == 2
        assert advanced.lanes[0].queue == (SECOND, "ZETA-631")
        assert advanced.lanes[0].pending_spawn is not None
        assert advanced.lanes[0].pending_spawn.attempt == 2
        assert advanced.lanes[0].pending_spawn.ticket == SECOND
        expected_fsyncs = 2 if failure_mode == "lost-reply" else 3
        assert len(dir_fsyncs) == expected_fsyncs
        assert all((project, "durable-roles", True) in locks for locks in dir_fsyncs)


def test_revoked_switch_retry_refusal_is_identical_before_and_after_lane_mutation(authority, monkeypatch):
    registry, project, _ = authority
    project_stat = os.stat(registry.root / project)
    project_identity = (project_stat.st_dev, project_stat.st_ino)
    real_fsync = os.fsync
    real_publish = role_module.atomic_publish_file
    dir_fsyncs = 0

    def tracked_fsync(fd):
        nonlocal dir_fsyncs
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == project_identity:
            dir_fsyncs += 1
        return real_fsync(fd)

    def unexpected_publish(*_args, **_kwargs):
        pytest.fail("revoked switch retry must not publish")

    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        adopted = claim.read()
        switch_args = {
            "expected": adopted, "switch_id": REPLACE,
            "new_root": TARGET, "refs": (), "permit": allow,
        }
        switch_ack = claim.switch(**switch_args)
        switched = claim.read()
        assert switch_ack == _switch_ack(switched)

        revoked_args = {**switch_args, "permit": lambda root, _ref: root != TARGET}
        monkeypatch.setattr(os, "fsync", tracked_fsync)
        monkeypatch.setattr(role_module, "atomic_publish_file", unexpected_publish)

        with pytest.raises(RoleError) as before_exc:
            claim.switch(**revoked_args)
        assert type(before_exc.value) is RoleError
        assert dir_fsyncs == 0
        assert claim.switch(**switch_args) == switch_ack
        assert dir_fsyncs == 1

        monkeypatch.setattr(role_module, "atomic_publish_file", real_publish)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(switched, CreateLane(_lane())))
        mutated = claim.read()
        assert mutated.revision == switched.revision + 1
        assert mutated.handoff == switched.handoff

        dir_fsyncs = 0
        monkeypatch.setattr(role_module, "atomic_publish_file", unexpected_publish)
        with pytest.raises(RoleError) as after_exc:
            claim.switch(**revoked_args)
        assert type(after_exc.value) is type(before_exc.value) is RoleError
        assert str(after_exc.value) == str(before_exc.value)
        assert dir_fsyncs == 0

        with pytest.raises(RoleConflict, match="CAS conflict"):
            claim.switch(**switch_args)
        assert dir_fsyncs == 0
        assert claim.read() == mutated


@pytest.fixture
def digest_lane(authority):
    registry, project, home = authority
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), CreateLane(replace(_lane(), name="[lane](url)"))))
    return registry, project, home / "scratch" / "lanes" / "generated" / project / f"{LANE}.md"


def _digest_permit(project):
    return lambda project_id, lane_id, role_id, root: (project_id, lane_id, role_id, root) == (
        project, LANE, ROLE, SOURCE,
    )


def test_generated_digest_repairs_missing_and_edited_bytes_without_changing_state(digest_lane):
    registry, project, path = digest_lane
    document = registry.root / project / "durable_roles.json"
    committed = document.read_bytes()
    assert not path.exists()  # Commit and acknowledgement did not require publishing a file.
    permit = _digest_permit(project)
    digest = refresh_lane_digest(registry, project, LANE, permit=permit)
    rendered = path.read_bytes()
    assert rendered == digest.markdown().encode("utf-8")
    assert b"generated by zeta; read-only" in rendered
    assert b"&#91;lane&#93;&#40;url&#41;" in rendered
    assert not any(text in rendered for text in (b"/private/repo", b"models:pool", b"accounts:pool"))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    path.write_bytes(rendered.replace(b"ZETA-629", b"ZETA-999"))  # Leave the revision marker intact.
    edited = path.read_bytes()
    with pytest.raises(RoleError, match="access denied"):
        refresh_lane_digest(registry, project, LANE, permit=lambda *_: False)
    assert path.read_bytes() == edited
    with claim_role(registry, project, ROLE) as claim:
        assert claim.read().lanes[0].queue == (FIRST, SECOND)
    assert refresh_lane_digest(registry, project, LANE, permit=permit) == digest
    assert path.read_bytes() == rendered
    path.unlink()
    assert refresh_lane_digest(registry, project, LANE, permit=permit) == digest
    assert path.read_bytes() == rendered
    assert document.read_bytes() == committed


@pytest.mark.parametrize("boundary", ["before-replace", "after-replace"])
def test_digest_interrupted_publish_is_whole_and_repairs(digest_lane, monkeypatch, boundary):
    registry, project, path = digest_lane
    permit = _digest_permit(project)
    refresh_lane_digest(registry, project, LANE, permit=permit)
    before = path.read_bytes()
    with claim_role(registry, project, ROLE) as claim:
        ack = role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), EditQueue((SECOND,))))
    real_replace = os.replace
    real_fsync = os.fsync
    replaced = False

    def replace_digest(src, dst, **kwargs):
        nonlocal replaced
        if dst == path.name:
            assert path.read_bytes() == before
            if boundary == "before-replace":
                raise OSError("interrupted before digest replace")
            replaced = True
        return real_replace(src, dst, **kwargs)

    def sync_digest(fd):
        if replaced and stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("interrupted after digest replace")
        return real_fsync(fd)

    # test-contract: durability inject faults at the real replace and directory sync edges
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace_digest)
        patch.setattr(os, "fsync", sync_digest)
        with pytest.raises(LaneDigestUnavailable):
            refresh_lane_digest(registry, project, LANE, permit=permit)
    observed = path.read_bytes()
    with claim_role(registry, project, ROLE) as claim:
        assert claim.read().revision == ack.revision
        assert claim.read().lanes[0].queue == (SECOND,)
    repaired = refresh_lane_digest(registry, project, LANE, permit=permit)
    expected = repaired.markdown().encode("utf-8")
    assert observed == (before if boundary == "before-replace" else expected)
    assert path.read_bytes() == expected
    assert list(path.parent.iterdir()) == [path]


def test_staged_digest_cannot_replace_a_newer_committed_projection(digest_lane, monkeypatch):
    registry, project, path = digest_lane
    permit = _digest_permit(project)
    real_stage = digest_publish.stage_session_file
    newer = None

    @contextmanager
    def stage_then_publish_newer(*args):
        nonlocal newer
        with real_stage(*args) as publish:
            with claim_role(registry, project, ROLE) as claim:
                ack = role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), EditQueue((SECOND,))))
            monkeypatch.setattr(digest_publish, "stage_session_file", real_stage)
            newer = refresh_lane_digest(registry, project, LANE, permit=permit)
            assert newer.role_revision == ack.revision
            yield publish

    # test-contract: seam interleave a real commit and refresh after the older tempfile fsync
    monkeypatch.setattr(digest_publish, "stage_session_file", stage_then_publish_newer)
    with pytest.raises(RoleConflict, match="lane changed"):
        refresh_lane_digest(registry, project, LANE, permit=permit)
    assert newer.queue_preview == (SECOND,)
    assert path.read_bytes() == newer.markdown().encode("utf-8")
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("unsafe", ["project-link", "public-directory", "file-link", "hardlink"])
def test_digest_refuses_unsafe_paths(digest_lane, tmp_path, unsafe):
    registry, project, path = digest_lane
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    sentinel = outside / path.name
    sentinel.touch(mode=0o600)
    sentinel.write_bytes(b"untouched")
    for directory in reversed(path.parents[1:4]):
        directory.mkdir(mode=0o700)
    if unsafe == "project-link":
        path.parent.symlink_to(outside, target_is_directory=True)
    else:
        path.parent.mkdir(mode=0o700)
        if unsafe == "public-directory":
            path.parent.chmod(0o755)
        elif unsafe == "file-link":
            path.symlink_to(sentinel)
        else:
            os.link(sentinel, path)
    permit = _digest_permit(project)
    with pytest.raises(LaneDigestUnavailable):
        refresh_lane_digest(registry, project, LANE, permit=permit)
    with pytest.raises(ValueError, match="invalid project_id"):
        refresh_lane_digest(registry, "../outside", LANE, permit=permit)
    with pytest.raises(RoleError, match="invalid .*identity"):
        refresh_lane_digest(registry, project, "../outside", permit=permit)
    assert list(outside.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"untouched"


def test_authorized_absent_lane_retires_only_its_generated_entry(digest_lane):
    registry, project, path = digest_lane
    refresh_lane_digest(registry, project, LANE, permit=_digest_permit(project))
    absent_lane = "8" * 32
    retired = path.with_name(f"{absent_lane}.md")
    retired.touch(mode=0o600)
    retired.write_bytes(b"obsolete cache")
    with pytest.raises(RoleError, match="access denied"):
        refresh_lane_digest(registry, project, absent_lane, permit=_digest_permit(project))
    assert retired.read_bytes() == b"obsolete cache"

    def permit_retire(project_id, lane_id, role_id, root):
        return (project_id, lane_id, role_id, root) == (project, absent_lane, None, None)

    assert refresh_lane_digest(registry, project, absent_lane, permit=permit_retire) is None
    assert not retired.exists()
    assert path.exists()


def test_digest_refresh_syncs_role_directory_inside_final_fence_after_role_fsync_failure(digest_lane, monkeypatch):
    registry, project, path = digest_lane
    permit = _digest_permit(project)
    refresh_lane_digest(registry, project, LANE, permit=permit)
    before = path.read_bytes()
    role_dir = registry.root / project
    role_stat = os.stat(role_dir)
    role_identity = (role_stat.st_dev, role_stat.st_ino)
    real_project_lock = registry._project_lock
    real_fsync = os.fsync
    real_replace = os.replace
    held_locks: list[tuple[str, str, bool]] = []
    events: list[tuple[str, tuple[tuple[str, str, bool], ...]]] = []
    fail_role_fsync = 2

    @contextmanager
    def tracked_project_lock(project_id, domain, *, exclusive):
        entry = (project_id, domain, exclusive)
        with real_project_lock(project_id, domain, exclusive=exclusive) as fd:
            held_locks.append(entry)
            try:
                yield fd
            finally:
                held_locks.pop()

    def tracked_fsync(fd):
        nonlocal fail_role_fsync
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == role_identity:
            events.append(("role-fsync", tuple(held_locks)))
            if fail_role_fsync > 0:
                fail_role_fsync -= 1
                raise OSError("role directory fsync failed")
        return real_fsync(fd)

    def tracked_replace(src, dst, **kwargs):
        if dst == path.name:
            events.append(("digest-replace", tuple(held_locks)))
        return real_replace(src, dst, **kwargs)

    # test-contract: durability inject role-directory fsync faults across commit and digest refresh
    monkeypatch.setattr(registry, "_project_lock", tracked_project_lock)
    monkeypatch.setattr(os, "fsync", tracked_fsync)
    monkeypatch.setattr(os, "replace", tracked_replace)

    with (
        claim_role(registry, project, ROLE) as claim,
        pytest.raises(OSError, match="role directory fsync failed"),
    ):
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), EditQueue((SECOND,))))
    committed = (role_dir / "durable_roles.json").read_bytes()
    assert events == [("role-fsync", ((project, "durable-roles", True),))]
    events.clear()

    with pytest.raises(LaneDigestUnavailable):
        refresh_lane_digest(registry, project, LANE, permit=permit)
    assert events == [("role-fsync", ((project, "durable-roles", True),))]
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]
    events.clear()

    digest = refresh_lane_digest(registry, project, LANE, permit=permit)
    assert digest.queue_preview == (SECOND,)
    assert events == [
        ("role-fsync", ((project, "durable-roles", True),)),
        ("digest-replace", ((project, "durable-roles", True),)),
    ]
    assert path.read_bytes() == digest.markdown().encode("utf-8")
    assert (role_dir / "durable_roles.json").read_bytes() == committed


def test_digest_retirement_retry_syncs_directory_after_unlink_fsync_failure(digest_lane, monkeypatch):
    registry, project, path = digest_lane
    refresh_lane_digest(registry, project, LANE, permit=_digest_permit(project))
    absent_lane = "8" * 32
    retired = path.with_name(f"{absent_lane}.md")
    retired.touch(mode=0o600)
    retired.write_bytes(b"obsolete cache")
    role_stat = os.stat(registry.root / project)
    role_identity = (role_stat.st_dev, role_stat.st_ino)
    digest_stat = os.stat(path.parent)
    digest_identity = (digest_stat.st_dev, digest_stat.st_ino)
    real_project_lock = registry._project_lock
    real_fsync = os.fsync
    held_locks: list[tuple[str, str, bool]] = []
    role_fsyncs: list[tuple[tuple[str, str, bool], ...]] = []
    digest_fsyncs: list[tuple[tuple[str, str, bool], ...]] = []
    fail_digest_fsync = 2

    @contextmanager
    def tracked_project_lock(project_id, domain, *, exclusive):
        entry = (project_id, domain, exclusive)
        with real_project_lock(project_id, domain, exclusive=exclusive) as fd:
            held_locks.append(entry)
            try:
                yield fd
            finally:
                held_locks.pop()

    def tracked_fsync(fd):
        nonlocal fail_digest_fsync
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            ident = (info.st_dev, info.st_ino)
            if ident == role_identity:
                role_fsyncs.append(tuple(held_locks))
            elif ident == digest_identity:
                digest_fsyncs.append(tuple(held_locks))
                if fail_digest_fsync > 0:
                    fail_digest_fsync -= 1
                    raise OSError("digest directory fsync failed")
        return real_fsync(fd)

    def permit_retire(project_id, lane_id, role_id, root):
        return (project_id, lane_id, role_id, root) == (project, absent_lane, None, None)

    # test-contract: durability inject digest-directory fsync faults across unlink and ENOENT retry
    monkeypatch.setattr(registry, "_project_lock", tracked_project_lock)
    monkeypatch.setattr(os, "fsync", tracked_fsync)

    with pytest.raises(LaneDigestUnavailable):
        refresh_lane_digest(registry, project, absent_lane, permit=permit_retire)
    assert not retired.exists()
    assert len(digest_fsyncs) == 1

    with pytest.raises(LaneDigestUnavailable):
        refresh_lane_digest(registry, project, absent_lane, permit=permit_retire)
    assert len(digest_fsyncs) == 2

    assert refresh_lane_digest(registry, project, absent_lane, permit=permit_retire) is None
    assert len(digest_fsyncs) == 3
    assert len(role_fsyncs) == 3
    assert all((project, "durable-roles", True) in locks for locks in digest_fsyncs)
    assert all((project, "durable-roles", True) in locks for locks in role_fsyncs)
    assert path.exists()

    before_helper = len(digest_fsyncs)
    dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        unlink_session_file(dir_fd, "never-existed.md")
    finally:
        os.close(dir_fd)
    assert len(digest_fsyncs) == before_helper


@pytest.mark.parametrize("mode", ["publish", "retire"])
def test_digest_refresh_rechecks_permit_at_final_fence_before_side_effects(digest_lane, monkeypatch, mode):
    registry, project, path = digest_lane
    refresh_lane_digest(registry, project, LANE, permit=_digest_permit(project))
    before = path.read_bytes()
    absent_lane = "8" * 32
    retired = path.with_name(f"{absent_lane}.md")
    if mode == "publish":
        with claim_role(registry, project, ROLE) as claim:
            role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), EditQueue((SECOND,))))
        target_lane = LANE
        expected_args = (project, LANE, ROLE, SOURCE)
    else:
        retired.touch(mode=0o600)
        retired.write_bytes(b"obsolete cache")
        target_lane = absent_lane
        expected_args = (project, absent_lane, None, None)
    committed = (registry.root / project / "durable_roles.json").read_bytes()
    real_project_lock = registry._project_lock
    real_fsync = os.fsync
    real_replace = os.replace
    real_unlink = os.unlink
    held_locks: list[tuple[str, str, bool]] = []
    fence_effects: list[str] = []
    permit_calls: list[tuple[str, str, str | None, str | None]] = []

    @contextmanager
    def tracked_project_lock(project_id, domain, *, exclusive):
        entry = (project_id, domain, exclusive)
        with real_project_lock(project_id, domain, exclusive=exclusive) as fd:
            held_locks.append(entry)
            try:
                yield fd
            finally:
                held_locks.pop()

    def in_exclusive_fence() -> bool:
        return (project, "durable-roles", True) in held_locks

    def tracked_fsync(fd):
        if in_exclusive_fence():
            fence_effects.append("fsync")
        return real_fsync(fd)

    def tracked_replace(src, dst, **kwargs):
        if in_exclusive_fence():
            fence_effects.append("replace")
        return real_replace(src, dst, **kwargs)

    def tracked_unlink(target, **kwargs):
        if in_exclusive_fence():
            fence_effects.append("unlink")
        return real_unlink(target, **kwargs)

    def revoking_permit(project_id, lane_id, role_id, root):
        args = (project_id, lane_id, role_id, root)
        permit_calls.append(args)
        return len(permit_calls) == 1 and args == expected_args

    # test-contract: durability verify permit revocation before final-fence sync or filesystem mutation
    monkeypatch.setattr(registry, "_project_lock", tracked_project_lock)
    monkeypatch.setattr(os, "fsync", tracked_fsync)
    monkeypatch.setattr(os, "replace", tracked_replace)
    monkeypatch.setattr(os, "unlink", tracked_unlink)

    with pytest.raises(RoleError, match="access denied"):
        refresh_lane_digest(registry, project, target_lane, permit=revoking_permit)
    assert permit_calls == [expected_args, expected_args]
    assert fence_effects == []
    if mode == "publish":
        assert path.read_bytes() == before
        assert list(path.parent.iterdir()) == [path]
    else:
        assert retired.read_bytes() == b"obsolete cache"
        assert path.exists()
    assert (registry.root / project / "durable_roles.json").read_bytes() == committed


def _commit_lane(home, project, command_name):
    """Commit one lane intent from this process without any role claim (the subprocess side)."""
    with open_writer(Path(home)) as writer:
        registry = ProjectRegistry(Path(home) / "projects", _storage_lease=writer)
        record = role_module.read_roles(registry, project)[ROLE]
        command = CreateLane(_lane()) if command_name == "create" else ReserveLead()
        role_module.mutate_lane(registry, project, ROLE, **_mutation(record, command))


def _commit_elsewhere(home, project, command_name):
    program = "import sys; from tests.test_durable_role_claim import _commit_lane; _commit_lane(*sys.argv[1:])"
    subprocess.run(
        [sys.executable, "-c", program, str(home), project, command_name],
        check=True, timeout=hang_guard(), env={**os.environ, "ZETA_HOME": str(home)},
    )


def test_plain_open_binds_over_lane_commits_from_another_process(authority, monkeypatch):
    registry, project, home = authority
    document = registry.root / project / "durable_roles.json"
    real_resolve = role_module.resolve_refs
    raced = []

    def resolve_then_race(*args, **kwargs):
        facts = real_resolve(*args, **kwargs)
        if not raced:
            # After bind's read and before its final CAS.
            raced.append(True)
            _commit_elsewhere(home, project, "reserve")
        return facts

    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        stale = claim.read()
        # A lane commit lands between this open's read and its bind.
        _commit_elsewhere(home, project, "create")
        monkeypatch.setattr(role_module, "resolve_refs", resolve_then_race)
        with ExitStack() as lifetime:
            leases = claim.bind(lifetime, stale, allow, surface="tui")
            assert set(leases) == {SOURCE}
        committed = document.read_bytes()
        hosted = claim.read()
    assert raced
    assert role_module.hosting_key(hosted) == role_module.hosting_key(stale)
    assert hosted.revision == stale.revision + 2
    assert hosted.lanes[0].pending_spawn is not None
    # The plain open never republished the stale record.
    assert document.read_bytes() == committed


def test_switch_racing_a_lane_commit_retries_with_the_same_ids(authority, monkeypatch):
    registry, project, home = authority
    real_resolve = role_module.resolve_refs
    raced = []

    def resolve_then_race(*args, **kwargs):
        facts = real_resolve(*args, **kwargs)
        if not raced:
            raced.append(True)
            _commit_elsewhere(home, project, "create")
        return facts

    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        expected = claim.read()
        monkeypatch.setattr(role_module, "resolve_refs", resolve_then_race)
        with ExitStack() as lifetime:
            record, leases = claim.bind_successor(lifetime, (expected, REPLACE, ()), TARGET, allow, surface="tui")
            assert set(leases) == {SOURCE, TARGET}
        switched = claim.read()
    assert raced
    assert switched == record
    assert (switched.current_root, switched.handoff.switch_id, switched.generation) == (
        TARGET, REPLACE, expected.generation + 1,
    )
    assert switched.lanes == (_lane(),)
    assert switched.revision == expected.revision + 2


def test_edit_queue_conflict_returns_the_fresh_queue_and_is_not_retried(authority):
    registry, project, _ = authority
    with claim_role(registry, project, ROLE) as claim:
        _adopt(claim)
        role_module.mutate_lane(registry, project, ROLE, **_mutation(claim.read(), CreateLane(_lane())))
        before = claim.read()
        role_module.mutate_lane(registry, project, ROLE, **_mutation(before, EditQueue((SECOND,)), nonce="2"))
        current = claim.read()
        with pytest.raises(role_module.LaneConflict) as caught:
            role_module.mutate_lane(registry, project, ROLE, **_mutation(before, EditQueue((FIRST,)), nonce="3"))
        assert (caught.value.revision, caught.value.queue) == (current.revision, (SECOND,))
        assert claim.read() == current


_INVALID = object()


@pytest.mark.parametrize(("value", "name"), [
    (ROLE, None),
    ("A" * 32, _INVALID),
    ("orchestrator", "orchestrator"),
    ("a", "a"),
    ("a" * 31, "a" * 31),
    ("r" + "-" * 63, "r" + "-" * 63),
    ("r" + "-" * 64, _INVALID),
    ("Orchestrator", _INVALID),
    ("9lives", _INVALID),
    ("-x", _INVALID),
    ("a_b", _INVALID),
    ("", _INVALID),
    (None, _INVALID),
])
def test_resolve_role_takes_a_name_or_a_hex_id(value, name):
    if name is _INVALID:
        expected = r"invalid role: expected a name \(\[a-z\]\[a-z0-9-\]\*, up to 64 characters\) or a 32-hex role id"
        with pytest.raises(RoleError, match=expected):
            resolve_role(value)
        return
    role_id = hashlib.sha256(b"zeta-role\0" + name.encode()).hexdigest()[:32] if name else value
    assert resolve_role(value) == (role_id, name)
    if name:
        assert role_name_id(name) == role_id
    with pytest.raises(RoleError, match="invalid role name"):
        role_name_id("c" * 32)


def test_named_role_stores_its_name_and_a_mismatched_name_fails_closed(authority):
    registry, project, _ = authority
    document = registry.root / project / "durable_roles.json"
    named = role_name_id("orchestrator")
    with pytest.raises(RoleError, match="does not match"), claim_role(registry, project, ROLE, name="orchestrator"):
        pass
    with claim_role(registry, project, named, name="orchestrator") as claim:
        claim.switch(expected=None, switch_id=ADOPT, new_root=SOURCE, refs=(), permit=allow)
        record = claim.read()
    assert (record.name, record.label) == ("orchestrator", "orchestrator")
    # A later claim by id keeps the stored name across a replacement.
    with claim_role(registry, project, named) as claim:
        claim.switch(expected=record, switch_id=REPLACE, new_root=TARGET, refs=(), permit=allow)
        assert claim.read().name == "orchestrator"
    raw = document.read_bytes()
    assert json.loads(raw)["version"] == 3
    with claim_role(registry, project, named) as claim:
        for bad in (raw.replace(b'"name":"orchestrator"', b'"name":"other"'),
                    raw.replace(b'"version":3', b'"version":2')):
            document.write_bytes(bad)
            with pytest.raises(RoleError):
                claim.read()
