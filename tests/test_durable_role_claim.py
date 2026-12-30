"""Fail-closed cases for the unwired role store, using only temporary homes."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

import zeta.durable_roles as role_module
from tests.support.owned import hang_guard
from tests.support.processes import child_handshake
from zeta.attention_records import AttentionRecord
from zeta.core.session_execution import OwnerHint, SessionExecutionLease
from zeta.core.session_files import reservation_path, session_directory
from zeta.core.session_metadata import SessionMetadata
from zeta.core.store import ConversationStore
from zeta.durable_roles import RoleBusy, RoleConflict, RoleError, RoleRef, claim_role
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
        assert recovered.generation == 1
        if commit:
            assert recovered == previous


def test_switch_refuses_resident_session_owner_and_releases_earlier_leases(authority):
    registry, project, home = authority
    with session_directory(home / "sessions", TARGET, lifetime=True) as (_, fd):
        owner = SessionExecutionLease.acquire(fd, session_id=TARGET, owner=OwnerHint("serve"), home=home)
        try:
            with claim_role(registry, project, ROLE) as claim:
                adopted = _adopt(claim)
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
        adopted = _adopt(claim, refs)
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
        assert claim.switch(**args) == replaced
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
        adopted = _adopt(claim)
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
        assert claim.switch(**args) == committed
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
        adopted = _adopt(claim)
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
        assert claim.switch(**args) == committed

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
        assert claim.switch(**second_args) == committed_with_ref


@pytest.mark.parametrize("change", ["unknown", "duplicate", "generation", "version", "root", "handoff", "oversize"])
def test_corrupt_document_is_never_treated_as_absent(authority, change):
    registry, project, _ = authority
    document = registry.root / project / "durable_roles.json"
    with claim_role(registry, project, ROLE) as claim:
        adopted = _adopt(claim)
        raw = document.read_bytes()
        match change:
            case "unknown":
                bad = raw.replace(b'"version":1', b'"unknown":null,"version":1')
            case "duplicate":
                bad = raw.replace(b'"version":1', b'"version":1,"version":1')
            case "generation":
                bad = raw.replace(b'"generation":1', b'"generation":true')
            case "version":
                bad = raw.replace(b'"version":1', b'"version":2')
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
            claim.brief(lambda _root, ref: ref != refs[-1])
        brief = claim.brief(allow)
        assert brief == claim.brief(allow)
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
