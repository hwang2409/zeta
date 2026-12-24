"""Core operation acceptance; no serve negotiation or controller attachment."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
from dataclasses import replace

import pytest

from tests.support.owned import hang_guard
from zeta.core import session_operation as operation
from zeta.core.session import SessionManager
from zeta.core.session_operation import transaction
from zeta.core.session_tree_budget import SessionTreeBudget
from zeta.core.session_tree_budget.ledger import (
    BudgetLimits,
    BudgetWindowPolicy,
)
from zeta.storage_format import WRITER_EPOCH, advance

pytestmark = pytest.mark.platform


def settings(tmp_path, **changes):
    return replace(operation.InitialSessionSettings("claude", "haiku", str(tmp_path), "ask"), **changes)


def never_prepare():
    pytest.fail("durable classification consulted current defaults")


def test_canonical_wire_identity():
    identity = operation.OperationIdentity.from_wire(" id \N{SNOWMAN}", {"model": None, "cwd": "./repo"})
    assert identity.operation_digest == hashlib.sha256(b"zeta.new_session.operation_id.v1\0 id \xe2\x98\x83").hexdigest()
    expected = (
        b'{"approval_mode":{"present":false},"cwd":{"present":true,"value":"./repo"},'
        b'"model":{"present":true,"value":null},"provider":{"present":false},'
        b'"session_tree_budget":{"present":false},"version":1}'
    )
    assert identity.request_identity_digest == hashlib.sha256(b"zeta.new_session.request-identity.v1\0" + expected).hexdigest()
    for opid in ("", "💡" * 33, "\ud800"):
        with pytest.raises(ValueError, match="operation ID"):
            operation.OperationIdentity.from_wire(opid, {})


@pytest.mark.asyncio
async def test_exact_retry_ignores_attachment_fields_defaults_and_missing_cwd(tmp_path):
    cwd = tmp_path / "disappears"
    cwd.mkdir()
    manager = await asyncio.to_thread(SessionManager, tmp_path / "home")
    raw = {"cwd": "./disappears", "model": None}
    transient = {"mcp_bindings": "private header", "host_commands": "private command"}
    operation_id = "opaque private spelling"
    created = await manager.create_or_recover_operation(
        operation_id, raw | transient, prepare=lambda: transaction.PreparedInitialSession(settings(cwd)),
    )
    try:
        assert not created.duplicate
        artifact = manager.sessions_dir / created.generation.session_id / operation.OPERATION_FILE
        assert artifact.stat().st_mode & 0o777 == 0o600
        assert b'"initial_settings_state":"complete"' in artifact.read_bytes()
        for private in (operation_id, *transient.values(), *transient):
            assert private.encode() not in artifact.read_bytes()
        cwd.rmdir()
        for attachments in (transient, {"mcp_bindings": None, "host_commands": []}, {}):
            retry = await manager.create_or_recover_operation(
                operation_id, raw | attachments, prepare=never_prepare, resident=created.opened,
            )
            try:
                assert retry.duplicate and retry.generation == created.generation
                assert retry.opened.store is created.opened.store
            finally:
                retry.close()
            os.fstat(created.opened.store.directory_fd)
        for changed in ({"cwd": "./disappears"}, raw | {"cwd": "disappears"}, raw | {"provider": "claude"}):
            with pytest.raises(operation.SessionOperationConflictError):
                await manager.create_or_recover_operation(operation_id, changed, prepare=never_prepare)
    finally:
        await asyncio.to_thread(created.close)


@pytest.mark.parametrize("winner", ["matching", "conflict", "error-loser"])
@pytest.mark.asyncio
async def test_reclassifies_after_preparation_and_discards_loser(tmp_path, winner):
    manager = await asyncio.to_thread(SessionManager, tmp_path / "home")
    ready = threading.Event()
    release = threading.Event()

    def loser_prepare():
        ready.set()
        assert release.wait(hang_guard())
        if winner == "error-loser":
            raise ValueError("cwd disappeared")
        return transaction.PreparedInitialSession(settings(tmp_path, approval_mode="deny"))

    loser = asyncio.create_task(manager.create_or_recover_operation("race", {}, prepare=loser_prepare))
    try:
        assert await asyncio.to_thread(ready.wait, hang_guard())
        winner_params = {"model": "haiku"} if winner == "conflict" else {}
        first = await manager.create_or_recover_operation("race", winner_params, prepare=lambda: transaction.PreparedInitialSession(settings(tmp_path)))
        await asyncio.to_thread(first.close)
        release.set()
        if winner == "conflict":
            with pytest.raises(operation.SessionOperationConflictError):
                await asyncio.wait_for(loser, hang_guard())
        else:
            duplicate = await asyncio.wait_for(loser, hang_guard())
            try:
                assert duplicate.duplicate and duplicate.generation == first.generation
                assert duplicate.opened.metadata.approval_mode == "ask"
            finally:
                await asyncio.to_thread(duplicate.close)
    finally:
        release.set()
        if not loser.done():
            loser.cancel()
            await asyncio.wait_for(asyncio.gather(loser, return_exceptions=True), hang_guard())


def test_cap_pending_reader_and_complete_writer(tmp_path):
    manager = SessionManager(tmp_path / "home")
    ident = operation.OperationIdentity.from_wire("boundary", {})
    initial = settings(tmp_path, model="m")
    template = operation.OperationArtifact(ident, initial, "pending")
    longest_fixed = replace(template, settings=replace(
        initial, cwd="/" + "c" * 4095,
        session_tree_budget=BudgetLimits(*(3 * [2**63 - 1])),
    ))
    assert len(longest_fixed.encode()) < operation.NEW_SESSION_OPERATION_CANONICAL_OVERHEAD
    cap = operation.MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES
    pending = replace(template, settings=replace(initial, model="m" * (1 + cap - len(template.encode()))))
    path = manager.sessions_dir / ident.session_id
    for size in (cap - 1, cap, cap + 1):
        candidate = replace(pending.settings, model=pending.settings.model + "m" * (size - cap))
        if size == cap - 1:
            candidate = replace(candidate, model=candidate.model[:-1])
            created = asyncio.run(manager.create_or_recover_operation("boundary", {}, prepare=lambda candidate=candidate: transaction.PreparedInitialSession(candidate)))
            try:
                assert (path / operation.OPERATION_FILE).stat().st_size == cap
            finally:
                created.close()
            manager.delete(ident.session_id)
        else:
            with pytest.raises(operation.SessionOperationSettingsTooLargeError):
                asyncio.run(manager.create_or_recover_operation("boundary", {}, prepare=lambda candidate=candidate: transaction.PreparedInitialSession(candidate)))
            assert not path.exists()
    opened = manager.create(provider=initial.provider, model=pending.settings.model, cwd=tmp_path,
                            _session_id=ident.session_id)
    opened.store.close()
    artifact_path = path / operation.OPERATION_FILE
    artifact_path.write_bytes(pending.encode())
    artifact_path.chmod(0o600)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert operation.read_operation(ident.session_id, fd)[1] == pending
    finally:
        os.close(fd)
    before = {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}
    with pytest.raises(operation.SessionOperationSettingsTooLargeError):
        asyncio.run(manager.create_or_recover_operation("boundary", {}, prepare=never_prepare))
    assert before == {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}


def test_epoch_compatibility(tmp_path):
    old_epoch = 16
    advance(tmp_path, expected_epoch=0, target_epoch=old_epoch)
    proc = subprocess.run([sys.executable, "-c", """
import asyncio, sys
from zeta.core.session import SessionError, SessionManager
home, epoch = sys.argv[1:]
manager = SessionManager(home)
assert manager.observed_storage_epoch == int(epoch)
def fail(): raise AssertionError("old epoch invoked preparation")
try:
    asyncio.run(manager.create_or_recover_operation("epoch", {}, prepare=fail))
except SessionError as exc:
    assert "advanced storage epoch" in str(exc)
else:
    raise AssertionError("old epoch enabled operation creation")
legacy = manager.create(provider="claude", model="haiku", cwd=home)
legacy.store.close()
print(legacy.metadata.session_id)
""", str(tmp_path), str(old_epoch)], check=True, capture_output=True, text=True, timeout=hang_guard(20))
    legacy_id = proc.stdout.strip()
    advance(tmp_path, expected_epoch=old_epoch, target_epoch=WRITER_EPOCH)
    manager = SessionManager(tmp_path)
    with manager.open(legacy_id).store:
        pass
    result = asyncio.run(manager.create_or_recover_operation("epoch", {}, prepare=lambda: transaction.PreparedInitialSession(settings(tmp_path))))
    result.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["stage", "move-artifact", "move-meta", "approval", "budget", "complete", "complete-fsync"])
async def test_cancellation_at_publish_and_finalize_steps(tmp_path, monkeypatch, step):
    from zeta.core import session

    manager = await asyncio.to_thread(SessionManager, tmp_path / "home")
    ident = operation.OperationIdentity.from_wire("cancel", {}).session_id
    reached = threading.Event()
    release = threading.Event()
    limits = BudgetLimits(3, 500, 5)
    should_pause = True

    def pause():
        nonlocal should_pause
        if should_pause:
            should_pause = False
            reached.set()
            assert release.wait(hang_guard())

    if step == "stage":
        original = session.atomic_publish_file

        def publish(*args, **kwargs):
            pause()
            return original(*args, **kwargs)

        monkeypatch.setattr(session, "atomic_publish_file", publish)
    elif step in ("move-artifact", "move-meta"):
        original_replace = os.replace
        target = operation.OPERATION_FILE if step == "move-artifact" else "meta.json"

        def move(src, dst, **kwargs):
            if src == dst == target and "src_dir_fd" in kwargs:
                pause()
            return original_replace(src, dst, **kwargs)

        monkeypatch.setattr(os, "replace", move)
    elif step == "approval":
        original_write = manager._write_unlocked

        def approval(*args, **kwargs):
            pause()
            return original_write(*args, **kwargs)

        # test-contract: durability interrupt the pending transition at metadata publication.
        monkeypatch.setattr(manager, "_write_unlocked", approval)
    elif step == "budget":
        original_init = SessionTreeBudget._initialize

        def budget(*args, **kwargs):
            pause()
            return original_init(*args, **kwargs)

        # test-contract: durability interrupt between approval and budget publication.
        monkeypatch.setattr(SessionTreeBudget, "_initialize", budget)
    elif step == "complete-fsync":
        original_sync = os.fsync

        def sync(fd):
            path = manager.sessions_dir / ident / operation.OPERATION_FILE
            if path.is_file() and b'"complete"' in path.read_bytes() and os.path.samestat(
                os.fstat(fd), path.parent.stat(),
            ):
                pause()
            return original_sync(fd)

        monkeypatch.setattr(os, "fsync", sync)
    else:
        original_complete = transaction.atomic_publish_file

        def complete(*args, **kwargs):
            pause()
            return original_complete(*args, **kwargs)

        monkeypatch.setattr(transaction, "atomic_publish_file", complete)
    task = asyncio.create_task(manager.create_or_recover_operation(
        "cancel", {}, prepare=lambda: transaction.PreparedInitialSession(settings(tmp_path, session_tree_budget=limits)),
    ))
    try:
        assert await asyncio.to_thread(reached.wait, hang_guard())
        task.cancel()
        # Cancellation does not abandon the worker or acknowledge its result.
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, hang_guard())
    retry = await manager.create_or_recover_operation("cancel", {}, prepare=never_prepare)
    try:
        assert retry.duplicate and retry.opened.metadata.approval_mode == "ask"
        assert retry.generation.artifact[-1] == "complete"
    finally:
        await asyncio.to_thread(retry.close)
    # An untaken created store would keep a lifetime flock and block deletion.
    sidecar = manager.sessions_dir / ident / "session_tree_budget.json"
    assert sidecar.is_file()
    await manager.delete_async(ident[:8])
    assert not sidecar.exists()
    assert not (manager.sessions_dir / ident).exists()


@pytest.mark.parametrize("step", ["move-meta", "approval", "budget", "complete", "after-replace", "after-sync"])
@pytest.mark.parametrize("window", [False, True], ids=["cumulative", "utc-day"])
def test_restart_repairs_before_complete_and_never_resets_after(tmp_path, step, window):
    home = tmp_path / "zeta"
    code = r'''
import asyncio, os, sys
from zeta.core.session import SessionManager
from zeta.core.session_operation import InitialSessionSettings
from zeta.core.session_operation import transaction
from zeta.core.session_tree_budget import BudgetLimits, BudgetWindowPolicy, SessionTreeBudget
home, cwd, step, window = sys.argv[1:]
wire = {"session_tree_budget": {"request_limit": 3, "token_limit": 500, "provider_turn_limit": 5}}
policy = BudgetWindowPolicy((70, 90)) if window == "True" else None
if policy is not None: wire["session_tree_budget_window"] = policy.to_wire()
manager = SessionManager(home)
stop = lambda *a, **kw: os._exit(73)
if step == "move-meta":
    move = os.replace
    def replace(src, dst, **kw):
        if src == dst == "meta.json" and "src_dir_fd" in kw: stop()
        return move(src, dst, **kw)
    os.replace = replace
elif step == "approval": manager._write_unlocked = stop
elif step == "budget": SessionTreeBudget._initialize = stop
elif step == "complete": transaction.atomic_publish_file = stop
else:
    publish = transaction.atomic_publish_file
    def finish(fd, name, data):
        if step == "after-replace":
            publish(fd, name, data, sync_directory=False)
        else:
            publish(fd, name, data)
        stop()
    transaction.atomic_publish_file = finish
asyncio.run(manager.create_or_recover_operation("restart", wire, prepare=lambda: transaction.PreparedInitialSession(InitialSessionSettings(
    "claude", "haiku", cwd, "ask", BudgetLimits(3, 500, 5), policy,
))))
'''
    proc = subprocess.run([sys.executable, "-c", code, str(home), str(tmp_path), step, str(window)],
                          check=False, capture_output=True, text=True, timeout=hang_guard(20))
    assert proc.returncode == 73, proc.stderr
    manager = SessionManager(home)
    limits = BudgetLimits(3, 500, 5)
    policy = BudgetWindowPolicy((70, 90)) if window else None
    params = {"session_tree_budget": {"request_limit": 3, "token_limit": 500, "provider_turn_limit": 5}}
    if policy is not None:
        params["session_tree_budget_window"] = policy.to_wire()
    ident = operation.OperationIdentity.from_wire("restart", params).session_id
    if step == "move-meta":
        created = asyncio.run(manager.create_or_recover_operation(
            "restart", params, prepare=lambda: transaction.PreparedInitialSession(
                settings(tmp_path, session_tree_budget=limits, session_tree_budget_window=policy),
            ),
        ))
        try:
            assert not created.duplicate
        finally:
            created.close()
    else:
        # Ordinary mutable open recovers the same pending settings too.
        with manager.open(ident).store:
            pass
    with manager.open(ident).store as store:
        def deny(metadata):
            metadata.approval_mode = "deny"
            return metadata

        manager._mutate(ident, deny, execution_lease=store.execution_lease)
        ledger = SessionTreeBudget(home, ident, store.execution_lease.epoch)
        snapshot = asyncio.run(ledger.snapshot())
        assert BudgetLimits.from_counters(snapshot.limits) == limits
        if window:
            assert snapshot.warning_percents == (70, 90)
            assert json.loads((store.session_dir / operation.OPERATION_FILE).read_bytes())["version"] == 2
    ledger_before = snapshot
    completed = asyncio.run(manager.create_or_recover_operation("restart", params, prepare=never_prepare))
    try:
        assert completed.duplicate and completed.opened.metadata.approval_mode == "deny"
        assert completed.generation.artifact[-1] == "complete"
        ledger = SessionTreeBudget(home, ident, completed.opened.store.execution_lease.epoch)
        assert asyncio.run(ledger.snapshot()) == ledger_before
    finally:
        completed.close()


@pytest.mark.parametrize("change", ["unknown", "missing", "bad-state", "bool-budget", "public-mode", "symlink"])
def test_bad_occupied_artifact_fails_closed(tmp_path, change):
    manager = SessionManager(tmp_path / "home")
    result = asyncio.run(manager.create_or_recover_operation("corrupt", {}, prepare=lambda: transaction.PreparedInitialSession(settings(tmp_path))))
    try:
        path = manager.sessions_dir / result.generation.session_id / operation.OPERATION_FILE
    finally:
        result.close()
    if change == "symlink":
        target = tmp_path / "outside"
        path.rename(target)
        path.symlink_to(target)
    elif change == "public-mode":
        path.chmod(0o644)
    else:
        row = json.loads(path.read_bytes())
        if change == "unknown":
            row["unexpected"] = True
        elif change == "missing":
            row.pop("operation_digest")
        elif change == "bad-state":
            row["initial_settings_state"] = "unknown"
        else:
            row["initial_settings"]["session_tree_budget"] = {
                "request_limit": True, "provider_turn_limit": 1, "token_limit": 10,
            }
        path.write_bytes(operation._canonical(row))
    with pytest.raises(operation.SessionError, match="invalid or unsafe"):
        asyncio.run(manager.create_or_recover_operation("corrupt", {}, prepare=never_prepare))
    manager.delete(result.generation.session_id)


def test_delete_recreate_and_artifact_only_replacement(tmp_path, monkeypatch):
    from zeta.core import session

    manager = SessionManager(tmp_path / "home")
    first = asyncio.run(manager.create_or_recover_operation("delete-aba", {}, prepare=lambda: transaction.PreparedInitialSession(settings(tmp_path))))
    ident = first.generation.session_id
    try:
        with pytest.raises(operation.SessionInUseError):
            manager.delete(ident[:8])
    finally:
        first.close()
    marker = manager.sessions_dir / ident / operation.OPERATION_FILE
    original = session.owned_publication_attempt

    def replace_before_delete(*args, **kwargs):
        replacement = marker.with_name(".test-replacement")
        replacement.write_bytes(marker.read_bytes())
        replacement.chmod(0o600)
        replacement.replace(marker)
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(session, "owned_publication_attempt", replace_before_delete)
        with pytest.raises(operation.SessionGenerationChangedError):
            manager.delete(ident[:8])
    manager.delete(ident[:8])
    recreated = asyncio.run(manager.create_or_recover_operation(
        "delete-aba", {}, prepare=lambda: transaction.PreparedInitialSession(settings(tmp_path, approval_mode="allow")),
        resident=first.opened,
    ))
    try:
        assert not recreated.duplicate and recreated.generation.session_id == ident
        assert recreated.opened.metadata.approval_mode == "allow"
    finally:
        recreated.close()
