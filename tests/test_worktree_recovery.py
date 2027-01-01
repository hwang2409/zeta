"""Focused worktree reserved-create, crash-recovery classifier, and adoption tests (ZETA-565 slice 1)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.core.child_spawn_operation import (
    ChildSpawnLockKind,
    ChildSpawnLockOrderError,
    ChildSpawnOperation,
    ChildSpawnOperationError,
    ChildSpawnOperationIdentity,
    ParentGeneration,
    track_child_spawn_lock,
)
from zeta.core.session import SessionManager
from zeta.worktrees import Refused, Repo, WorktreeRecoveryError
from zeta.worktrees import child as child_worktree
from zeta.worktrees.child import (
    ChildDirectory,
    WorktreeRequest,
    reserve_or_recover,
    reserve_or_recover_async,
    resolve_target,
    resolve_target_async,
)

pytestmark = pytest.mark.platform

GUARD = 30


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        check=True,
        timeout=GUARD,
        capture_output=True,
        text=True,
    ).stdout


def _init_repo(path: Path) -> tuple[Path, str]:
    _git(path.parent, "init", "-q", "-b", "main", str(path))
    (path / ".gitignore").write_text(".worktrees/\n")
    (path / "README").write_text("base\n")
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "base")
    sha = _git(path, "rev-parse", "HEAD").strip()
    return path.resolve(), sha


def _commit_file(repo: Path, filename: str, content: str) -> str:
    (repo / filename).write_text(content)
    _git(repo, "add", filename)
    _git(repo, "commit", "-qm", f"add {filename}")
    return _git(repo, "rev-parse", "HEAD").strip()


def test_repository_binding_ignores_mutable_cwd_and_symbolic_base_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_a, base_sha_a = _init_repo(tmp_path / "repo-a")
    repo_b, _ = _init_repo(tmp_path / "repo-b")

    req = WorktreeRequest(name="w1", base="main", branch="feat/w1")
    target = resolve_target(req, repo_a)
    assert target.repository.root == str(repo_a)
    assert target.repository.common_dir == str(repo_a / ".git")
    assert target.path == str(repo_a / ".worktrees/w1")
    assert target.branch == "feat/w1"
    assert target.base == "main"
    assert target.base_sha == base_sha_a
    # Target resolution must not create .worktrees or receipts.
    assert not (repo_a / ".worktrees").exists()
    assert not (repo_a / ".git/worktree-receipts").exists()

    # Mutate process cwd to repo_b and advance repo_a's symbolic `main` branch.
    monkeypatch.chdir(repo_b)
    newer_sha = _commit_file(repo_a, "later.txt", "later\n")
    assert newer_sha != base_sha_a

    # Creation uses only the persisted reservation (repo_a + resolved base_sha_a).
    reserved = reserve_or_recover(target, "parent:1")
    assert reserved.outcome == "created"
    assert reserved.record == {
        "name": "w1",
        "path": str(repo_a / ".worktrees/w1"),
        "branch": "feat/w1",
        "base": "main",
        "base_sha": base_sha_a,
    }
    assert not (repo_b / ".worktrees").exists()
    assert _git(Path(target.path), "rev-parse", "HEAD").strip() == base_sha_a
    receipt = json.loads((repo_a / ".git/worktree-receipts/w1.json").read_text())
    assert receipt["owner"] == "parent:1"
    assert receipt["base"] == base_sha_a
    assert receipt["branch"] == "feat/w1"


def test_replaced_or_symlinked_repository_becomes_unavailable_without_mutation(
    tmp_path: Path,
) -> None:
    repo_a, _ = _init_repo(tmp_path / "repo-a")
    target = resolve_target(WorktreeRequest("w1", "main", "feat/w1"), repo_a)

    # Case A: replace repo_a with a fresh checkout at the exact same path (different .git inode).
    moved = tmp_path / "repo-a-moved"
    repo_a.rename(moved)
    _init_repo(repo_a)
    with pytest.raises(WorktreeRecoveryError) as exc_info:
        reserve_or_recover(target, "parent:1")
    assert exc_info.value.reason_code == "repository_unavailable"
    assert not (repo_a / ".worktrees").exists()

    # Case B: replace .git with a symlink to moved/.git -> O_NOFOLLOW/realpath refuses.
    shutil.rmtree(repo_a / ".git")
    (repo_a / ".git").symlink_to(moved / ".git")
    with pytest.raises(WorktreeRecoveryError) as sym_exc:
        reserve_or_recover(target, "parent:1")
    assert sym_exc.value.reason_code == "repository_unavailable"
    assert (repo_a / ".git").is_symlink()


@pytest.mark.platform
def test_crash_between_git_worktree_add_and_receipt_recovers_and_adopts(
    tmp_path: Path,
) -> None:
    repo_a, base_sha = _init_repo(tmp_path / "repo-a")
    target = resolve_target(WorktreeRequest("w-crash", "main", "feat/crash"), repo_a)

    # Real subprocess dies with os._exit(73) right after `git worktree add`, before receipt write.
    crash_script = r"""
import os, sys
from pathlib import Path
from zeta.core.child_spawn_operation import RepositoryIdentity, WorktreeReservation, WorktreeTarget
from zeta.worktrees.child import reserve_or_recover

root, common, dev, ino, name, path, branch, base, base_sha, owner = sys.argv[1:]
target = WorktreeTarget(
    RepositoryIdentity(root=root, common_dir=common, device=int(dev), inode=int(ino)),
    WorktreeReservation(name=name, path=path, branch=branch, base=base, base_sha=base_sha),
)
reserve_or_recover(target, owner, after_worktree_add=lambda _p: os._exit(73))
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            crash_script,
            target.repository.root,
            target.repository.common_dir,
            str(target.repository.device),
            str(target.repository.inode),
            target.name,
            target.path,
            target.branch,
            target.base,
            target.base_sha,
            "parent:7",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=hang_guard(20),
    )
    assert proc.returncode == 73, proc.stderr

    # Exact post-crash evidence: registered worktree exists, NO receipt exists.
    assert Path(target.path).is_dir()
    receipt_path = repo_a / ".git/worktree-receipts/w-crash.json"
    assert not receipt_path.exists()
    assert Path(target.path) in Repo(repo_a).registered()
    marker = Path(target.path).parent / ".metadata_never_index"
    assert marker.is_file() == (sys.platform == "darwin"), "reserved creation did not mark its worktree root on Darwin"

    # Recovery classifies as matching registered worktree without receipt, publishes receipt, adopts.
    recovered = reserve_or_recover(target, "parent:7")
    assert recovered.outcome == "adopted_without_receipt"
    assert receipt_path.is_file()
    saved = json.loads(receipt_path.read_text())
    assert saved["owner"] == "parent:7"
    assert saved["base"] == base_sha
    assert saved["branch"] == "feat/crash"
    assert saved["path"] == target.path

    # Subsequent retry classifies as matching receipt (outcome 3).
    again = reserve_or_recover(target, "parent:7")
    assert again.outcome == "adopted_with_receipt"

    # Once child lifecycle exists (require_head_at_base=False), child commits still adopt cleanly.
    _commit_file(Path(target.path), "child.txt", "work\n")
    with pytest.raises(WorktreeRecoveryError) as pre_child_exc:
        reserve_or_recover(target, "parent:7", require_head_at_base=True)
    assert pre_child_exc.value.reason_code == "worktree_mismatch"
    assert Path(target.path).is_dir() and receipt_path.is_file()

    post_child = reserve_or_recover(target, "parent:7", require_head_at_base=False)
    assert post_child.outcome == "adopted_with_receipt"

    # ChildDirectory.adopt installs the exact record with base_sha.
    directory = ChildDirectory()
    adopted_record = directory.adopt(post_child)
    assert adopted_record == {
        "name": "w-crash",
        "path": target.path,
        "branch": "feat/crash",
        "base": "main",
        "base_sha": base_sha,
    }
    assert directory.cwd_override == target.path
    assert directory.record == adopted_record


@pytest.mark.parametrize(
    ("case", "expected_code"),
    [
        ("receipt-wrong-owner", "receipt_mismatch"),
        ("receipt-wrong-branch", "receipt_mismatch"),
        ("receipt-wrong-base", "receipt_mismatch"),
        ("receipt-wrong-path", "receipt_mismatch"),
        ("receipt-corrupt-json", "receipt_mismatch"),
        ("receipt-duplicate-key", "receipt_mismatch"),
        ("receipt-symlink", "receipt_mismatch"),
        ("unregistered-dir-no-receipt", "worktree_mismatch"),
        ("unregistered-file-no-receipt", "worktree_mismatch"),
        ("registered-wrong-branch-no-receipt", "worktree_mismatch"),
        ("registered-wrong-head-no-receipt", "worktree_mismatch"),
        ("registered-detached-no-receipt", "worktree_mismatch"),
        ("preexisting-branch-no-worktree", "worktree_mismatch"),
        ("worktrees-parent-symlink", "worktree_mismatch"),
    ],
)
def test_classifier_mismatches_fail_closed_and_never_delete(
    tmp_path: Path, case: str, expected_code: str
) -> None:
    repo_a, base_sha = _init_repo(tmp_path / "repo-a")
    target = resolve_target(WorktreeRequest("w-mis", "main", "feat/mis"), repo_a)
    wt_path = Path(target.path)
    receipt_path = repo_a / ".git/worktree-receipts/w-mis.json"
    sentinel_file: Path | None = None

    if case.startswith("receipt-"):
        reserve_or_recover(target, "parent:1")
        sentinel_file = wt_path / "keep.txt"
        sentinel_file.write_text("do not delete")
        data = json.loads(receipt_path.read_text())
        if case == "receipt-wrong-owner":
            receipt_path.write_text(json.dumps({**data, "owner": "parent:999"}))
        elif case == "receipt-wrong-branch":
            receipt_path.write_text(json.dumps({**data, "branch": "feat/other"}))
        elif case == "receipt-wrong-base":
            receipt_path.write_text(json.dumps({**data, "base": "0" * 40}))
        elif case == "receipt-wrong-path":
            receipt_path.write_text(json.dumps({**data, "path": str(repo_a / ".worktrees/other")}))
        elif case == "receipt-corrupt-json":
            receipt_path.write_text("{not-json")
        elif case == "receipt-duplicate-key":
            receipt_path.write_text(
                '{"owner":"parent:1","owner":"parent:2","path":"x","branch":"b"}'
            )
        elif case == "receipt-symlink":
            outside = tmp_path / "outside-receipt.json"
            receipt_path.rename(outside)
            receipt_path.symlink_to(outside)
    elif case == "unregistered-dir-no-receipt":
        wt_path.mkdir(parents=True)
        sentinel_file = wt_path / "keep.txt"
        sentinel_file.write_text("unregistered user dir")
    elif case == "unregistered-file-no-receipt":
        wt_path.parent.mkdir(parents=True)
        wt_path.write_text("regular file")
        sentinel_file = wt_path
    elif case == "registered-wrong-branch-no-receipt":
        _git(repo_a, "worktree", "add", "-q", "-b", "feat/other", str(wt_path), base_sha)
        sentinel_file = wt_path / "keep.txt"
        sentinel_file.write_text("other branch")
    elif case == "registered-wrong-head-no-receipt":
        _git(repo_a, "worktree", "add", "-q", "-b", "feat/mis", str(wt_path), base_sha)
        _commit_file(wt_path, "extra.txt", "extra\n")
        sentinel_file = wt_path / "extra.txt"
    elif case == "registered-detached-no-receipt":
        _git(repo_a, "worktree", "add", "-q", "--detach", str(wt_path), base_sha)
        sentinel_file = wt_path / "keep.txt"
        sentinel_file.write_text("detached")
    elif case == "preexisting-branch-no-worktree":
        _git(repo_a, "branch", "feat/mis", base_sha)
    elif case == "worktrees-parent-symlink":
        other = tmp_path / "other-wt-root"
        other.mkdir()
        (repo_a / ".worktrees").symlink_to(other)

    with pytest.raises(WorktreeRecoveryError) as exc_info:
        reserve_or_recover(target, "parent:1")
    assert exc_info.value.reason_code == expected_code

    # Evidence is preserved untouched — nothing was deleted.
    if sentinel_file is not None:
        assert sentinel_file.exists()
    if case.startswith("receipt-"):
        assert os.path.lexists(receipt_path)
    if case == "preexisting-branch-no-worktree":
        assert _git(repo_a, "branch", "--list", "feat/mis").strip()
        assert not wt_path.exists()
    if case == "worktrees-parent-symlink":
        assert (repo_a / ".worktrees").is_symlink()


@pytest.mark.asyncio
async def test_worktree_off_loop_guard_lock_order_and_full_primitive_transaction(
    tmp_path: Path,
) -> None:
    repo_a, base_sha = await asyncio.to_thread(_init_repo, tmp_path / "repo-a")
    req = WorktreeRequest("w-tx", "main", "feat/tx")

    # Sync worktree primitives refuse on the event loop.
    with pytest.raises(ChildSpawnOperationError, match="event-loop"):
        resolve_target(req, repo_a)

    target = await resolve_target_async(req, repo_a)
    with pytest.raises(ChildSpawnOperationError, match="event-loop"):
        reserve_or_recover(target, "parent:1")

    # Lock order: worktree-name lock cannot be acquired while holding aggregate or append locks.
    def check_forbidden_nesting() -> None:
        with (
            track_child_spawn_lock(ChildSpawnLockKind.AGGREGATE, enter_shape_rank=True),
            pytest.raises(ChildSpawnLockOrderError),
        ):
            reserve_or_recover(target, "parent:1")
        with (
            track_child_spawn_lock(ChildSpawnLockKind.PARENT_APPEND),
            pytest.raises(ChildSpawnLockOrderError),
        ):
            reserve_or_recover(target, "parent:1")

    await asyncio.to_thread(check_forbidden_nesting)

    # Full slice-1 primitive flow: admit -> resolve -> reserve index -> crash after git add ->
    # retry adopts without receipt -> worktree_ready -> ChildDirectory.adopt -> complete -> discard.
    manager = await asyncio.to_thread(SessionManager, tmp_path / "home")
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=repo_a
    )
    store = opened.store
    try:
        gen = ParentGeneration(
            sessions_dir=store.root_dir,
            session_id=store.session_id,
            directory_identity=ParentGeneration.from_store(store).directory_identity,
            observed_storage_epoch=21,
        )
        ident = ChildSpawnOperationIdentity.from_wire(
            "tx-op-1",
            {
                "session_id": store.session_id,
                "task": "sensitive task",
                "worktree": {"name": "w-tx", "base": "main", "branch": "feat/tx"},
            },
        )
        async with await ChildSpawnOperation.acquire_async(gen, ident.operation_digest) as op:
            admitted, created = await op.admit_or_read_async(ident)
            assert created and admitted.state == "admitted"
            reserved = await op.reserve_with_parent_store_async(
                store, parent_identity=store.session_id, target=target
            )
            assert reserved.state == "reserved" and reserved.child_index == 1

            # Simulate crash right after `git worktree add`, before receipt publication.
            with pytest.raises(RuntimeError, match="simulated crash"):
                await reserve_or_recover_async(
                    target,
                    reserved.run_id or "",
                    after_worktree_add=lambda _p: (_ for _ in ()).throw(
                        RuntimeError("simulated crash")
                    ),
                )

        # Retry re-acquires owner, recovers from persisted reservation, adopts, and completes.
        async with await ChildSpawnOperation.acquire_async(gen, ident.operation_digest) as op:
            rec, created = await op.admit_or_read_async(ident)
            assert not created and rec.state == "reserved" and rec.target == target
            recovered = await reserve_or_recover_async(rec.target, rec.run_id or "")
            assert recovered.outcome == "adopted_without_receipt"
            ready = await op.transition_async("reserved", "worktree_ready")
            assert ready.state == "worktree_ready"
            directory = ChildDirectory()
            record = directory.adopt(recovered)
            assert record["base"] == "main"
            assert record["base_sha"] == base_sha
            done = await op.transition_async("worktree_ready", "complete")
            assert done.state == "complete"

            # Clean discard through existing ChildDirectory removes worktree & receipt, keeps branch.
            await directory.discard()
            assert not Path(target.path).exists()
            assert not (repo_a / ".git/worktree-receipts/w-tx.json").exists()
            assert (await asyncio.to_thread(_git, repo_a, "branch", "--list", "feat/tx")).strip()
    finally:
        await asyncio.to_thread(store.close)
        await asyncio.to_thread(manager._storage_lease.close)


def test_per_name_flock_still_refuses_concurrent_holder(tmp_path: Path) -> None:
    repo_a, _ = _init_repo(tmp_path / "repo-a")
    target = resolve_target(WorktreeRequest("w-busy", "main", "feat/busy"), repo_a)
    with (
        Repo(repo_a).locked("w-busy"),
        pytest.raises(Refused, match="another prepare or cleanup of w-busy is running"),
    ):
        reserve_or_recover(target, "parent:1")
    # Legacy create_worktree still produces the existing epoch-20 record shape without base_sha.
    legacy = child_worktree.create_worktree(WorktreeRequest("w-legacy", "main", "w-legacy"), repo_a, "parent:2")
    assert legacy == {"name": "w-legacy", "path": str(repo_a / ".worktrees/w-legacy"), "branch": "w-legacy"}


def _git_config_get(cwd: Path, key: str) -> str | None:
    proc = subprocess.run(
        ["git", "config", "--get", key],
        cwd=cwd,
        check=False,
        timeout=GUARD,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def test_reserve_or_recover_sets_upstream_from_base_and_supports_plain_push(tmp_path: Path) -> None:
    repo_a, base_sha = _init_repo(tmp_path / "repo-a")

    # Repo with no remote: no upstream configured and no error.
    target_none = resolve_target(WorktreeRequest("w-none", "main", "feat/none"), repo_a)
    reserve_or_recover(target_none, "parent:1")
    assert _git_config_get(repo_a, "branch.feat/none.remote") is None
    assert _git_config_get(repo_a, "branch.feat/none.merge") is None

    # Repo with one remote and base given as a SHA: selects that sole remote.
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    _git(repo_a, "remote", "add", "origin", str(origin))
    _git(repo_a, "push", "-q", "origin", "main")
    target_sha = resolve_target(WorktreeRequest("w-sha", base_sha, "feat/sha"), repo_a)
    reserve_or_recover(target_sha, "parent:1")
    assert _git_config_get(repo_a, "branch.feat/sha.remote") == "origin"
    assert _git_config_get(repo_a, "branch.feat/sha.merge") == "refs/heads/feat/sha"

    # Repo with two remotes and base on upstream/main: selects upstream and plain git push reaches it.
    upstream = tmp_path / "upstream.git"
    _git(tmp_path, "init", "-q", "--bare", str(upstream))
    _git(repo_a, "remote", "add", "upstream", str(upstream))
    _git(repo_a, "push", "-q", "upstream", "main")
    _git(repo_a, "fetch", "-q", "upstream")
    target_up = resolve_target(WorktreeRequest("w-up", "upstream/main", "feat/up"), repo_a)
    reserve_or_recover(target_up, "parent:1")
    assert _git_config_get(repo_a, "branch.feat/up.remote") == "upstream"
    assert _git_config_get(repo_a, "branch.feat/up.merge") == "refs/heads/feat/up"

    wt_up = Path(target_up.path)
    pushed_sha = _commit_file(wt_up, "up.txt", "upstream\n")
    _git(wt_up, "-c", "push.autoSetupRemote=false", "push", "-q")
    assert _git(upstream, "rev-parse", "refs/heads/feat/up").strip() == pushed_sha

    # Recovery case 2 (registered worktree without receipt) sets missing upstream.
    target_adopt = resolve_target(WorktreeRequest("w-adopt", "upstream/main", "feat/adopt"), repo_a)
    _git(repo_a, "worktree", "add", "-q", "-b", "feat/adopt", str(target_adopt.path), base_sha)
    assert _git_config_get(repo_a, "branch.feat/adopt.remote") is None
    adopted = reserve_or_recover(target_adopt, "parent:1")
    assert adopted.outcome == "adopted_without_receipt"
    assert _git_config_get(repo_a, "branch.feat/adopt.remote") == "upstream"
    assert _git_config_get(repo_a, "branch.feat/adopt.merge") == "refs/heads/feat/adopt"


def test_reserve_or_recover_succeeds_without_upstream_when_config_lock_is_held(tmp_path: Path) -> None:
    repo_a, _ = _init_repo(tmp_path / "repo-a")
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    _git(repo_a, "remote", "add", "origin", str(origin))
    _git(repo_a, "push", "-q", "origin", "main")
    target = resolve_target(WorktreeRequest("w-locked", "main", "feat/locked"), repo_a)

    lock_file = repo_a / ".git" / "config.lock"
    lock_file.write_text("")
    try:
        reserved = reserve_or_recover(target, "parent:1")
    finally:
        lock_file.unlink(missing_ok=True)

    assert reserved.outcome == "created"
    assert Path(target.path).is_dir()
    assert (repo_a / ".git/worktree-receipts/w-locked.json").is_file()
    assert _git_config_get(repo_a, "branch.feat/locked.remote") is None
    assert _git_config_get(repo_a, "branch.feat/locked.merge") is None
