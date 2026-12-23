"""Focused durable primitive tests for ZETA-565 slice 1 (child spawn operation owner & aggregate)."""

from __future__ import annotations

import asyncio
import hashlib
import selectors
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.core import child_spawn_operation as op_mod
from zeta.core.child_spawn_operation import (
    AGGREGATE_ENTRY_BUDGET_BYTES,
    AGGREGATE_FIXED_FRAMING_BYTES,
    MAX_AGGREGATE_BYTES,
    MAX_OPERATION_RECORDS,
    MAX_RECORD_PAYLOAD_BYTES,
    OPERATION_LOCK_SHARDS,
    OPERATION_LOCKS_DIR,
    OPERATIONS_DIR,
    OPERATIONS_FILE,
    ChildSpawnLockKind,
    ChildSpawnLockOrderError,
    ChildSpawnOperation,
    ChildSpawnOperationBusyError,
    ChildSpawnOperationCapacityError,
    ChildSpawnOperationConflictError,
    ChildSpawnOperationEpochError,
    ChildSpawnOperationError,
    ChildSpawnOperationGenerationError,
    ChildSpawnOperationIdentity,
    ChildSpawnOperationInvalidError,
    ChildSpawnOperationRecord,
    OperationFailure,
    ParentGeneration,
    RepositoryIdentity,
    WorktreeReservation,
    WorktreeTarget,
    decode_aggregate_bytes,
    encode_aggregate,
    observe_child_spawn_locks,
    operation_lock_shard_index,
    read_aggregate,
    track_child_spawn_lock,
)
from zeta.core.session import SessionManager
from zeta.core.session_files import SessionInUseError
from zeta.core.store import ConversationStore
from zeta.storage_format import advance

pytestmark = pytest.mark.platform


def _make_parent_store(tmp_path: Path) -> tuple[SessionManager, ConversationStore, ParentGeneration]:
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    store = opened.store
    gen = ParentGeneration(
        sessions_dir=store.root_dir,
        session_id=store.session_id,
        directory_identity=ParentGeneration.from_store(store).directory_identity,
        observed_storage_epoch=21,
    )
    return manager, store, gen


def _sample_target(root: str = "/repo") -> WorktreeTarget:
    return WorktreeTarget(
        repository=RepositoryIdentity(
            root=root,
            common_dir=f"{root}/.git",
            device=7,
            inode=42,
        ),
        worktree=WorktreeReservation(
            name="zeta-565",
            path=f"{root}/.worktrees/zeta-565",
            branch="feat/zeta-565",
            base="origin/main",
            base_sha="a" * 40,
        ),
    )


def _maximal_worktree_record(index: int) -> ChildSpawnOperationRecord:
    op_digest = hashlib.sha256(f"max-op-{index}".encode()).hexdigest()
    req_digest = hashlib.sha256(f"max-req-{index}".encode()).hexdigest()
    # Worst-case ensure_ascii=True expansion: 1-byte control char -> 6 JSON bytes (\u0001).
    name = "w" + "a" * 254  # 255 bytes
    # root + "/.worktrees/" (12) + name (255) == 4096 bytes.
    root = "/" + "\x01" * (4096 - 1 - 12 - len(name))
    common_dir = f"{root}/.git"
    wt_path = f"{root}/.worktrees/{name}"
    branch = "b" + "\x01" * 1022 + "z"  # 1024 bytes
    run_id = "r" + "\x01" * 510 + "z"  # 512 bytes
    return ChildSpawnOperationRecord(
        operation_digest=op_digest,
        request_identity_digest=req_digest,
        variant="worktree",
        state="unavailable",
        run_id=run_id,
        child_index=(1 << 64) - 1,
        repository=RepositoryIdentity(
            root=root,
            common_dir=common_dir,
            device=(1 << 64) - 1,
            inode=(1 << 64) - 1,
        ),
        worktree=WorktreeReservation(
            name=name,
            path=wt_path,
            branch=branch,
            base=branch,
            base_sha="f" * 64,
        ),
        failure=OperationFailure("repository_unavailable"),
    )


def test_canonical_wire_identity_and_no_raw_secrets(tmp_path: Path) -> None:
    secret_task = "top-secret task payload that must never hit disk"
    secret_op_id = "opaque-client-operation-id-secret"
    params = {
        "session_id": "parent-1",
        "agent_type": "implementer",
        "task": secret_task,
        "worktree": {"name": "w1", "base": "origin/main"},
        "background": True,
        "model": "gpt-5",
    }
    ident = ChildSpawnOperationIdentity.from_wire(secret_op_id, params)
    assert ident.variant == "worktree"
    assert ident.operation_digest == hashlib.sha256(
        b"zeta.child_run_spawn.operation_id.v1\0" + secret_op_id.encode("utf-8")
    ).hexdigest()

    # Canonical worktree fills branch=name so omitted branch equals explicit branch=name.
    explicit_branch = ChildSpawnOperationIdentity.from_wire(
        secret_op_id,
        {**params, "worktree": {"name": "w1", "base": "origin/main", "branch": "w1"}},
    )
    assert explicit_branch == ident

    # Omission vs explicit None for model remains distinct.
    no_model = ChildSpawnOperationIdentity.from_wire(
        secret_op_id,
        {k: v for k, v in params.items() if k != "model"},
    )
    null_model = ChildSpawnOperationIdentity.from_wire(
        secret_op_id,
        {**params, "model": None},
    )
    assert no_model.request_identity_digest != null_model.request_identity_digest

    # Ordinary variant: explicit cwd or omitted directory.
    ord_cwd = ChildSpawnOperationIdentity.from_wire(
        "ord-1", {"session_id": "s", "task": secret_task, "cwd": "/tmp/a"}
    )
    ord_default = ChildSpawnOperationIdentity.from_wire(
        "ord-2", {"session_id": "s", "task": secret_task}
    )
    assert ord_cwd.variant == "ordinary"
    assert ord_default.variant == "ordinary"
    assert ord_cwd.request_identity_digest != ord_default.request_identity_digest

    # Mutual exclusion and invalid operation IDs.
    with pytest.raises(ValueError, match="mutually exclusive"):
        ChildSpawnOperationIdentity.from_wire(
            "bad", {"cwd": "/tmp/a", "worktree": {"name": "w1", "base": "main"}}
        )
    for bad_id in ("", "a" * 129, "\ud800"):
        with pytest.raises(ValueError, match="operation_id"):
            ChildSpawnOperationIdentity.from_wire(bad_id, {})

    # Durable aggregate never stores raw task text or opaque operation ID.
    manager, store, gen = _make_parent_store(tmp_path)
    try:
        with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
            op.admit_or_read(ident)
        raw = (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).read_bytes()
        assert secret_task.encode() not in raw
        assert secret_op_id.encode() not in raw
    finally:
        store.close()
        manager._storage_lease.close()


def test_closed_variants_schema_and_fail_closed_decoding(tmp_path: Path) -> None:
    op_digest = "a" * 64
    req_digest = "b" * 64
    target = _sample_target()

    # Ordinary: worktree_ready and non-null repo/worktree fail closed.
    with pytest.raises(ChildSpawnOperationInvalidError):
        ChildSpawnOperationRecord(
            op_digest, req_digest, "ordinary", "worktree_ready", run_id="s:1", child_index=1
        )
    with pytest.raises(ChildSpawnOperationInvalidError):
        ChildSpawnOperationRecord(
            op_digest,
            req_digest,
            "ordinary",
            "reserved",
            run_id="s:1",
            child_index=1,
            repository=target.repository,
        )
    with pytest.raises(ChildSpawnOperationInvalidError):
        ChildSpawnOperationRecord(
            op_digest,
            req_digest,
            "ordinary",
            "unavailable",
            run_id="s:1",
            child_index=1,
            failure=OperationFailure("repository_unavailable"),
        )

    # Worktree: null target after reservation fails closed; admitted forbids run_id/target.
    for state in ("reserved", "worktree_ready", "complete", "failed", "unavailable"):
        fail = (
            OperationFailure("setup_failed")
            if state == "failed"
            else OperationFailure("worktree_mismatch")
            if state == "unavailable"
            else None
        )
        with pytest.raises(ChildSpawnOperationInvalidError):
            ChildSpawnOperationRecord(
                op_digest, req_digest, "worktree", state, run_id="s:1", child_index=1, failure=fail
            )
    with pytest.raises(ChildSpawnOperationInvalidError):
        ChildSpawnOperationRecord(
            op_digest, req_digest, "worktree", "admitted", run_id="s:1", child_index=1
        )

    # Noncanonical paths, path/name mismatch, boolean ints fail closed.
    with pytest.raises(ChildSpawnOperationInvalidError):
        RepositoryIdentity(root="/repo/../repo", common_dir="/repo/.git", device=1, inode=1)
    with pytest.raises(ChildSpawnOperationInvalidError):
        RepositoryIdentity(root="/repo", common_dir="/other/.git", device=1, inode=1)
    with pytest.raises(ChildSpawnOperationInvalidError):
        RepositoryIdentity(root="/repo", common_dir="/repo/.git", device=True, inode=1)  # type: ignore[arg-type]
    with pytest.raises(ChildSpawnOperationInvalidError):
        WorktreeTarget(
            target.repository,
            WorktreeReservation("w1", "/repo/.worktrees/other", "b1", "origin/main", "a" * 40),
        )
    for bad_base in ("", "   ", " origin/main", "origin/main ", "origin\x00main", "b" * 1025):
        with pytest.raises(ChildSpawnOperationInvalidError):
            WorktreeReservation("w1", "/repo/.worktrees/w1", "b1", bad_base, "a" * 40)
    with pytest.raises(ChildSpawnOperationInvalidError):
        WorktreeReservation.from_mapping(
            {
                "name": "w1",
                "path": "/repo/.worktrees/w1",
                "branch": "b1",
                "base": "origin/main",
                "base_sha": "a" * 40,
                "extra": "nope",
            }
        )

    # Duplicate JSON keys, unknown keys, non-canonical formatting, wrong map key fail closed.
    dup_raw = b'{"records":{},"version":1,"version":1}\n'
    with pytest.raises(ChildSpawnOperationInvalidError, match="duplicate JSON key"):
        decode_aggregate_bytes(dup_raw)
    with pytest.raises(ChildSpawnOperationInvalidError):
        decode_aggregate_bytes(b'{"version":1,"records":{}}\n')  # unsorted keys
    with pytest.raises(ChildSpawnOperationInvalidError):
        decode_aggregate_bytes(b'{"records":{},"version":1}')  # missing trailing newline
    with pytest.raises(ChildSpawnOperationInvalidError):
        decode_aggregate_bytes(b'{"extra":1,"records":{},"version":1}\n')
    with pytest.raises(ChildSpawnOperationInvalidError):
        decode_aggregate_bytes(b" " * (MAX_AGGREGATE_BYTES + 1))

    # Unsafe file permissions and symlinks on disk fail closed.
    manager, store, gen = _make_parent_store(tmp_path)
    try:
        ident = ChildSpawnOperationIdentity.from_wire("unsafe-file", {"cwd": "/tmp"})
        with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
            op.admit_or_read(ident)
        agg_path = store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE
        assert agg_path.stat().st_mode & 0o777 == 0o600
        agg_path.chmod(0o644)
        with pytest.raises(ChildSpawnOperationInvalidError, match="unsafe"):
            read_aggregate(gen)
        agg_path.chmod(0o600)
        outside = tmp_path / "outside.json"
        agg_path.rename(outside)
        agg_path.symlink_to(outside)
        with pytest.raises(ChildSpawnOperationInvalidError, match="unsafe"):
            read_aggregate(gen)
    finally:
        store.close()
        manager._storage_lease.close()


def test_exact_capacity_equation_maximal_fixture_and_129th_refusal(tmp_path: Path) -> None:
    # Exact accounting constants and identity.
    assert AGGREGATE_FIXED_FRAMING_BYTES == 27
    assert MAX_RECORD_PAYLOAD_BYTES == 98_304
    assert AGGREGATE_ENTRY_BUDGET_BYTES == 98_372
    assert MAX_AGGREGATE_BYTES == 12_591_643
    assert MAX_OPERATION_RECORDS == 128
    assert encode_aggregate({}) == b'{"records":{},"version":1}\n'
    assert len(encode_aggregate({})) == AGGREGATE_FIXED_FRAMING_BYTES
    assert (
        AGGREGATE_FIXED_FRAMING_BYTES + MAX_OPERATION_RECORDS * AGGREGATE_ENTRY_BUDGET_BYTES
        == MAX_AGGREGATE_BYTES
    )
    # 128 full P-byte slots plus 128 quoted 64-byte keys, 128 colons, and 127 commas.
    worst_nonempty_exact = (
        AGGREGATE_FIXED_FRAMING_BYTES
        + MAX_OPERATION_RECORDS * (66 + 1 + MAX_RECORD_PAYLOAD_BYTES)
        + (MAX_OPERATION_RECORDS - 1)
    )
    assert worst_nonempty_exact == MAX_AGGREGATE_BYTES - 1 <= MAX_AGGREGATE_BYTES

    # Generated maximal legal terminal fixture fits within P, and 128 distinct ones fit within A.
    maximal_one = _maximal_worktree_record(0)
    assert len(maximal_one.encode_payload()) <= MAX_RECORD_PAYLOAD_BYTES
    assert maximal_one.validate_worst_case_terminal_budget() <= MAX_RECORD_PAYLOAD_BYTES
    full_maximal = {rec.operation_digest: rec for rec in (_maximal_worktree_record(i) for i in range(128))}
    encoded_full = encode_aggregate(full_maximal)
    assert len(encoded_full) <= MAX_AGGREGATE_BYTES
    decoded_full = decode_aggregate_bytes(encoded_full)
    assert len(decoded_full) == 128

    # Live aggregate: admit 128 distinct operations, reject 129th without mutation,
    # then transition every existing identity through every legal terminal form at full occupancy.
    manager, store, gen = _make_parent_store(tmp_path)
    try:
        identities: list[ChildSpawnOperationIdentity] = []
        for idx in range(MAX_OPERATION_RECORDS):
            if idx % 2 == 0:
                ident = ChildSpawnOperationIdentity.from_wire(
                    f"op-{idx}", {"session_id": store.session_id, "task": f"t-{idx}", "cwd": "/tmp"}
                )
            else:
                ident = ChildSpawnOperationIdentity.from_wire(
                    f"op-{idx}",
                    {
                        "session_id": store.session_id,
                        "task": f"t-{idx}",
                        "worktree": {"name": f"wt-{idx}", "base": "main"},
                    },
                )
            identities.append(ident)
            with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
                rec, created = op.admit_or_read(ident)
                assert created and rec.state == "admitted"

        agg_path = store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE
        before_bytes = agg_path.read_bytes()
        before_ino = agg_path.stat().st_ino

        # 129th new identity is refused without writing or allocating a child.
        extra = ChildSpawnOperationIdentity.from_wire("op-128", {"session_id": store.session_id})
        with ChildSpawnOperation.acquire(gen, extra.operation_digest) as op:
            with pytest.raises(ChildSpawnOperationCapacityError) as exc_info:
                op.admit_or_read(extra)
            assert exc_info.value.code == "child_run_spawn_operation_capacity"
        assert agg_path.read_bytes() == before_bytes
        assert agg_path.stat().st_ino == before_ino
        assert not (store.session_dir / "agents").exists()

        # Existing 128 identities still transition through every legal terminal form at full occupancy.
        target = _sample_target()
        for idx, ident in enumerate(identities):
            with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
                existing, created = op.admit_or_read(ident)
                assert not created and existing.state == "admitted"
                if ident.variant == "ordinary":
                    op.transition("admitted", "reserved", run_id=f"{store.session_id}:{idx + 1}", child_index=idx + 1)
                    terminal = ("complete", "failed", "unavailable")[idx % 3]
                    code = (
                        None
                        if terminal == "complete"
                        else "setup_failed"
                        if terminal == "failed"
                        else "child_state_mismatch"
                    )
                    done = op.transition("reserved", terminal, failure_code=code)
                    assert done.state == terminal
                else:
                    wt_target = WorktreeTarget(
                        target.repository,
                        WorktreeReservation(
                            name=f"wt-{idx}",
                            path=f"/repo/.worktrees/wt-{idx}",
                            branch=f"wt-{idx}",
                            base="origin/main",
                            base_sha="b" * 40,
                        ),
                    )
                    op.transition(
                        "admitted",
                        "reserved",
                        run_id=f"{store.session_id}:{idx + 1}",
                        child_index=idx + 1,
                        target=wt_target,
                    )
                    op.transition("reserved", "worktree_ready")
                    terminal = ("complete", "failed", "unavailable")[idx % 3]
                    code = (
                        None
                        if terminal == "complete"
                        else "request_canceled"
                        if terminal == "failed"
                        else "repository_unavailable"
                    )
                    done = op.transition("worktree_ready", terminal, failure_code=code)
                    assert done.state == terminal
                    # Terminal state is immutable.
                    with pytest.raises(ChildSpawnOperationInvalidError):
                        op.transition(terminal, "complete")

        final_records = read_aggregate(gen)
        assert len(final_records) == 128
        assert len(agg_path.read_bytes()) <= MAX_AGGREGATE_BYTES
    finally:
        store.close()
        manager._storage_lease.close()


def test_payload_exceeding_P_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _maximal_worktree_record(1)
    monkeypatch.setattr(op_mod, "MAX_RECORD_PAYLOAD_BYTES", 512)
    with pytest.raises(ChildSpawnOperationInvalidError, match="exceeds"):
        record.encode_payload()


def test_over_capacity_rejections_keep_lock_directory_bounded(tmp_path: Path) -> None:
    with pytest.raises(ChildSpawnOperationInvalidError, match="operation_digest"):
        operation_lock_shard_index("not-a-digest")

    manager, store, gen = _make_parent_store(tmp_path)
    try:
        admitted_identities: list[ChildSpawnOperationIdentity] = []
        for idx in range(MAX_OPERATION_RECORDS):
            ident = ChildSpawnOperationIdentity.from_wire(
                f"admitted-op-{idx}",
                {"session_id": store.session_id, "task": f"task-{idx}", "cwd": "/tmp"},
            )
            shard = operation_lock_shard_index(ident.operation_digest)
            assert 0 <= shard < OPERATION_LOCK_SHARDS
            assert operation_lock_shard_index(ident.operation_digest) == shard
            admitted_identities.append(ident)
            with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
                rec, created = op.admit_or_read(ident)
                assert created and rec.state == "admitted"

        agg_path = store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE
        before_bytes = agg_path.read_bytes()
        before_ino = agg_path.stat().st_ino

        # Send many distinct over-capacity operation IDs (> 4x shard count).
        overflow_count = OPERATION_LOCK_SHARDS * 4
        for idx in range(overflow_count):
            extra = ChildSpawnOperationIdentity.from_wire(
                f"overflow-secret-op-{idx}",
                {"session_id": store.session_id, "task": f"overflow-task-{idx}", "cwd": "/tmp"},
            )
            with ChildSpawnOperation.acquire(gen, extra.operation_digest) as op:
                with pytest.raises(ChildSpawnOperationCapacityError) as exc_info:
                    op.admit_or_read(extra)
                assert exc_info.value.code == "child_run_spawn_operation_capacity"

        assert agg_path.read_bytes() == before_bytes
        assert agg_path.stat().st_ino == before_ino

        locks_dir = store.session_dir / OPERATIONS_DIR / OPERATION_LOCKS_DIR
        lock_names = sorted(p.name for p in locks_dir.iterdir())
        assert 1 <= len(lock_names) <= OPERATION_LOCK_SHARDS
        valid_names = {f"shard-{i:03d}.lock" for i in range(OPERATION_LOCK_SHARDS)}
        assert set(lock_names) <= valid_names
        assert all("overflow" not in name for name in lock_names)

        # Existing admitted IDs still retry and transition cleanly at full occupancy.
        for idx in (0, MAX_OPERATION_RECORDS // 2, MAX_OPERATION_RECORDS - 1):
            ident = admitted_identities[idx]
            with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
                existing, created = op.admit_or_read(ident)
                assert not created and existing.state == "admitted"
                reserved = op.transition(
                    "admitted",
                    "reserved",
                    run_id=f"{store.session_id}:{idx + 1}",
                    child_index=idx + 1,
                )
                assert reserved.state == "reserved"
                done = op.transition("reserved", "complete")
                assert done.state == "complete"
            with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
                replayed, created = op.admit_or_read(ident)
                assert not created and replayed.state == "complete"
                assert replayed.run_id == f"{store.session_id}:{idx + 1}"

        # Lock directory remains bounded after retries as well.
        assert len(list(locks_dir.iterdir())) <= OPERATION_LOCK_SHARDS
    finally:
        store.close()
        manager._storage_lease.close()


@pytest.mark.parametrize("seam", ["after-admit", "before-mkdir"])
def test_two_process_ownership_busy_and_sigkill_recovery(tmp_path: Path, seam: str) -> None:
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    session_id = opened.metadata.session_id
    sessions_dir = opened.store.root_dir
    dir_identity = ParentGeneration.from_store(opened.store).directory_identity
    opened.store.close()
    manager._storage_lease.close()

    ident = ChildSpawnOperationIdentity.from_wire(
        "cross-proc-op", {"session_id": session_id, "task": "do work", "cwd": str(tmp_path)}
    )
    holder_code = r"""
import sys
from pathlib import Path
from zeta.core.child_spawn_operation import (
    ChildSpawnOperation,
    ChildSpawnOperationIdentity,
    ParentGeneration,
)
from zeta.core.store import ConversationStore

sessions_dir, session_id, seam = sys.argv[1:]
store = ConversationStore(Path(sessions_dir), session_id=session_id, _must_exist=True)
gen = ParentGeneration(
    sessions_dir=store.root_dir,
    session_id=store.session_id,
    directory_identity=ParentGeneration.from_store(store).directory_identity,
    observed_storage_epoch=21,
)
ident = ChildSpawnOperationIdentity.from_wire(
    "cross-proc-op", {"session_id": session_id, "task": "do work", "cwd": str(Path(sessions_dir).parents[1])}
)
op = ChildSpawnOperation.acquire(gen, ident.operation_digest)
op.admit_or_read(ident)
if seam == "before-mkdir":
    def hold_before_mkdir(rec):
        print(f"HELD:{rec.child_index}:{rec.run_id}", flush=True)
        sys.stdin.read()
    op.reserve_with_parent_store(store, parent_identity=session_id, before_mkdir=hold_before_mkdir)
else:
    print("HELD:0:none", flush=True)
    sys.stdin.read()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(sessions_dir), session_id, seam],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            ready = sel.select(hang_guard(20))
        assert ready, f"holder never signaled: {proc.stderr.read() if proc.stderr else ''}"
        line = proc.stdout.readline().strip()
        assert line.startswith("HELD:"), line

        gen = ParentGeneration(
            sessions_dir=sessions_dir,
            session_id=session_id,
            directory_identity=dir_identity,
            observed_storage_epoch=21,
        )
        # Matching live contender gets immediate operation_busy.
        with pytest.raises(ChildSpawnOperationBusyError) as busy_exc:
            ChildSpawnOperation.acquire(gen, ident.operation_digest)
        assert busy_exc.value.code == "operation_busy"

        # Hard process death (SIGKILL) releases the kernel flock immediately.
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=hang_guard(10))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=hang_guard(10))
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()

    # Recovery owner acquires, reconciles, and completes without duplicating child index.
    reopened = ConversationStore(sessions_dir, session_id=session_id, _must_exist=True)
    try:
        gen = ParentGeneration(
            sessions_dir=reopened.root_dir,
            session_id=reopened.session_id,
            directory_identity=ParentGeneration.from_store(reopened).directory_identity,
            observed_storage_epoch=21,
        )
        # Conflict check before mutation.
        changed = ChildSpawnOperationIdentity.from_wire(
            "cross-proc-op", {"session_id": session_id, "task": "DIFFERENT", "cwd": str(tmp_path)}
        )
        with ChildSpawnOperation.acquire(gen, ident.operation_digest) as op:
            with pytest.raises(ChildSpawnOperationConflictError) as conflict_exc:
                op.admit_or_read(changed)
            assert conflict_exc.value.code == "child_run_spawn_operation_conflict"

            rec, created = op.admit_or_read(ident)
            assert not created
            if seam == "after-admit":
                assert rec.state == "admitted"
                reserved = op.reserve_with_parent_store(reopened, parent_identity=session_id)
                assert reserved.child_index == 1 and reserved.run_id == f"{session_id}:1"
                assert (reopened.session_dir / "agents" / "1").is_dir()
            else:
                assert rec.state == "reserved" and rec.child_index == 1
                assert not (reopened.session_dir / "agents" / "1").exists()
                child_dir = op.ensure_reserved_child_directory(reopened, rec)
                assert child_dir == reopened.session_dir / "agents" / "1"
                assert child_dir.is_dir()
            done = op.transition("reserved", "complete")
            assert done.state == "complete" and done.child_index == 1
    finally:
        reopened.close()


def test_lock_order_instrumentation_and_forbidden_inversions(tmp_path: Path) -> None:
    manager, store, gen = _make_parent_store(tmp_path)
    try:
        ident = ChildSpawnOperationIdentity.from_wire("lock-order", {"cwd": "/tmp"})
        events: list[tuple[str, ChildSpawnLockKind]] = []
        with (
            observe_child_spawn_locks(lambda ev, kind: events.append((ev, kind))),
            ChildSpawnOperation.acquire(gen, ident.operation_digest) as op,
        ):
            op.admit_or_read(ident)
            events.clear()
            reserved = op.reserve_with_parent_store(store, parent_identity=store.session_id)
            assert reserved.state == "reserved" and reserved.child_index == 1

            # Prove exact nested order: EXECUTION_MUTATION -> PARENT_APPEND -> AGGREGATE.
            assert events == [
                ("enter", ChildSpawnLockKind.EXECUTION_MUTATION),
                ("enter", ChildSpawnLockKind.PARENT_APPEND),
                ("enter", ChildSpawnLockKind.AGGREGATE),
                ("exit", ChildSpawnLockKind.AGGREGATE),
                ("exit", ChildSpawnLockKind.PARENT_APPEND),
                ("exit", ChildSpawnLockKind.EXECUTION_MUTATION),
            ]

            # Forbidden: acquiring OPERATION while holding any nested lock or real _append_lock.
            for held in (
                ChildSpawnLockKind.EXECUTION_MUTATION,
                ChildSpawnLockKind.PARENT_APPEND,
                ChildSpawnLockKind.AGGREGATE,
                ChildSpawnLockKind.WORKTREE_NAME,
                ChildSpawnLockKind.METADATA,
                ChildSpawnLockKind.PUBLICATION,
            ):
                with track_child_spawn_lock(held), pytest.raises(ChildSpawnLockOrderError):
                    ChildSpawnOperation.acquire(gen, "c" * 64)

            with store._append_lock():
                with pytest.raises(ChildSpawnLockOrderError):
                    ChildSpawnOperation.acquire(gen, "c" * 64)
                with pytest.raises(ChildSpawnLockOrderError), track_child_spawn_lock(
                    ChildSpawnLockKind.WORKTREE_NAME
                ):
                    pass

            # Forbidden: holding AGGREGATE and taking PARENT_APPEND (both tracked and real _append_lock).
            with track_child_spawn_lock(ChildSpawnLockKind.AGGREGATE, enter_shape_rank=True):
                with pytest.raises(ChildSpawnLockOrderError), track_child_spawn_lock(
                    ChildSpawnLockKind.PARENT_APPEND
                ):
                    pass
                with pytest.raises(RuntimeError, match="lock order inversion"), store._append_lock():
                    pass
                with pytest.raises(ChildSpawnLockOrderError), track_child_spawn_lock(
                    ChildSpawnLockKind.WORKTREE_NAME
                ):
                    pass
                with pytest.raises(ChildSpawnLockOrderError), track_child_spawn_lock(
                    ChildSpawnLockKind.CHILD_STORE
                ):
                    pass

            # Forbidden: holding WORKTREE_NAME and taking EXECUTION_MUTATION, PARENT_APPEND, AGGREGATE.
            with track_child_spawn_lock(ChildSpawnLockKind.WORKTREE_NAME, enter_shape_rank=True):
                with pytest.raises(ChildSpawnLockOrderError), track_child_spawn_lock(
                    ChildSpawnLockKind.EXECUTION_MUTATION
                ):
                    pass
                with pytest.raises(ChildSpawnLockOrderError), track_child_spawn_lock(
                    ChildSpawnLockKind.PARENT_APPEND
                ):
                    pass
                with pytest.raises(RuntimeError, match="lock order inversion"), store._append_lock():
                    pass
                with pytest.raises(ChildSpawnLockOrderError), track_child_spawn_lock(
                    ChildSpawnLockKind.AGGREGATE
                ):
                    pass

            # Forbidden: allow_under_parent_append on non-reservation transition.
            with pytest.raises(ChildSpawnLockOrderError):
                op.transition("reserved", "complete", allow_under_parent_append=True)
    finally:
        store.close()
        manager._storage_lease.close()


@pytest.mark.asyncio
async def test_event_loop_blocking_guard_and_async_offload(tmp_path: Path) -> None:
    manager, store, gen = await asyncio.to_thread(_make_parent_store, tmp_path)
    try:
        ident = ChildSpawnOperationIdentity.from_wire("async-op", {"cwd": "/tmp"})
        # Sync blocking calls on the event loop must fail closed.
        with pytest.raises(ChildSpawnOperationError, match="event-loop"):
            ChildSpawnOperation.acquire(gen, ident.operation_digest)
        with pytest.raises(ChildSpawnOperationError, match="event-loop"):
            read_aggregate(gen)

        # Async joined-offload APIs run cleanly off-loop.
        async with await ChildSpawnOperation.acquire_async(gen, ident.operation_digest) as op:
            with pytest.raises(ChildSpawnOperationError, match="event-loop"):
                op.admit_or_read(ident)
            admitted, created = await op.admit_or_read_async(ident)
            assert created and admitted.state == "admitted"
            reserved = await op.reserve_with_parent_store_async(
                store, parent_identity=store.session_id
            )
            assert reserved.state == "reserved" and reserved.child_index == 1
            done = await op.transition_async("reserved", "complete")
            assert done.state == "complete"
    finally:
        await asyncio.to_thread(store.close)
        await asyncio.to_thread(manager._storage_lease.close)


def test_epoch_20_refuses_writes_and_parent_deletion_removes_aggregate(tmp_path: Path) -> None:
    from zeta.storage_format import advance

    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=20)
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    store = opened.store
    session_id = opened.metadata.session_id
    try:
        # A legacy epoch-20 home refuses before creating child-run-operations/.
        gen20 = ParentGeneration.from_store(store)
        assert gen20.observed_storage_epoch == 20
        ident = ChildSpawnOperationIdentity.from_wire("epoch-gate", {"cwd": "/tmp"})
        with pytest.raises(ChildSpawnOperationEpochError):
            ChildSpawnOperation.acquire(gen20, ident.operation_digest)
        assert not (store.session_dir / OPERATIONS_DIR).exists()

        # Epoch 21 enables writes; open operation owner blocks parent deletion.
        gen21 = ParentGeneration(
            sessions_dir=gen20.sessions_dir,
            session_id=gen20.session_id,
            directory_identity=gen20.directory_identity,
            observed_storage_epoch=21,
        )
        op = ChildSpawnOperation.acquire(gen21, ident.operation_digest)
        try:
            op.admit_or_read(ident)
            assert (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).is_file()
            store.close()
            # Parent generation is still pinned by active ChildSpawnOperation.
            with pytest.raises(SessionInUseError):
                manager.delete(session_id)
        finally:
            op.close()

        # After closing the operation owner, parent deletion removes the full aggregate.
        manager.delete(session_id)
        assert not (manager.sessions_dir / session_id).exists()

        # Attempting to re-acquire the deleted generation fails closed.
        with pytest.raises(ChildSpawnOperationGenerationError):
            ChildSpawnOperation.acquire(gen21, ident.operation_digest)
    finally:
        store.close()
        manager._storage_lease.close()
