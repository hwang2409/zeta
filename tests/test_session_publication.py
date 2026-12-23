"""Regression tests for bounded, transferable whole-session authority."""

import asyncio
import os
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tests.support.owned import hang_guard
from zeta.core import session as sessions
from zeta.core import session_publication as publication
from zeta.core.session_files import SessionError, SessionReferenceGate
from zeta.remote_sync import ssh
from zeta.storage_format import GATED_HOME_PATHS, open_writer, verify

pytestmark = pytest.mark.platform


def _id(n):
    return f"{n:032x}"


def _peer(ident, *, same):
    return next(_id(n) for n in range(1, 2000) if _id(n) != ident and (
        publication.stripe_index(_id(n)) == publication.stripe_index(ident)
    ) == same)


def _stripe(home, ident):
    return home / publication.SESSION_PUBLICATION_ROOT / f"stripe-{publication.stripe_index(ident):03d}.lock"


def test_bounded_stripes_are_private_and_not_gated(tmp_path):
    assert publication.SESSION_PUBLICATION_ROOT not in GATED_HOME_PATHS
    # Bootstrap from a home that already has a coordination directory.
    root = tmp_path / publication.SESSION_PUBLICATION_ROOT
    root.mkdir(mode=0o700)
    with open_writer(tmp_path) as lease:
        for n in range(2500):
            with publication.owned_publication_attempt(tmp_path, lease, _id(n)):
                pass
        assert verify(tmp_path).writer_epoch == lease.observed_epoch
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert {p.name for p in root.iterdir()} == {f"stripe-{i:03d}.lock" for i in range(256)}
    for p in root.iterdir():
        info = p.lstat()
        assert (stat.S_IMODE(info.st_mode), info.st_nlink, info.st_uid, info.st_size) == (
            0o600, 1, os.geteuid(), 0,
        )


@pytest.mark.parametrize("shape", ["symlink", "hardlink", "mode", "fifo", "root-link", "root-file", "root-mode", "replaced", "owner"])
def test_unsafe_stripes_are_never_repaired(tmp_path, monkeypatch, shape):
    path = _stripe(tmp_path, _id(0))
    with open_writer(tmp_path) as lease:
        if shape == "root-file":
            path.parent.touch()
        elif shape == "root-link":
            outside = tmp_path / "outside"
            outside.mkdir(mode=0o700)
            path.parent.symlink_to(outside)
        else:
            path.parent.mkdir(mode=0o755 if shape == "root-mode" else 0o700)
            if shape == "symlink":
                path.symlink_to(tmp_path / "absent")
            elif shape == "fifo":
                os.mkfifo(path, mode=0o600)
            elif not shape.startswith("root-"):
                path.touch(mode=0o644 if shape == "mode" else 0o600)
                if shape == "hardlink":
                    os.link(path, tmp_path / "second")  # synthetic, empty stripe inode
                elif shape == "owner":
                    monkeypatch.setattr(publication.os, "geteuid", lambda: path.lstat().st_uid + 1)
                elif shape == "replaced":
                    original = publication.open_created

                    def replace_after_open(name, flags, mode, *, dir_fd):
                        fd = original(name, flags, mode, dir_fd=dir_fd)
                        path.rename(path.with_suffix(".out"))
                        path.touch(mode=0o600)
                        return fd

                    monkeypatch.setattr(publication, "open_created", replace_after_open)
        entry = path if not shape.startswith("root-") else path.parent
        before = entry.lstat()
        with pytest.raises(SessionError, match="publication authority is unsafe"):
            publication.owned_publication_attempt(tmp_path, lease, _id(0))
        if shape == "replaced":
            assert os.path.samestat(before, path.with_suffix(".out").lstat())
            assert not os.path.samestat(before, path.lstat())
        else:
            assert os.path.samestat(before, entry.lstat())


def test_generated_mapping_and_cross_process_nonblocking_exclusion(tmp_path):
    ident = _id(0)
    same = _peer(ident, same=True)
    different = _peer(ident, same=False)
    generated = ssh._SESSION_REFERENCE_GATE + ssh._REMOTE_PUBLICATION
    fixtures = [ident, "f" * 32, "0123456789abcdef" * 2, "corrupt", "old session", "音", *map(_id, range(1000))]
    mapping = subprocess.run(
        [sys.executable, "-c", generated + "\nfor ident in sys.argv[1:]: print(stripe_index(ident))", *fixtures],
        capture_output=True, timeout=hang_guard(10), check=True,
    )
    assert list(map(int, mapping.stdout.splitlines())) == [publication.stripe_index(item) for item in fixtures]
    script = generated + '''
with _publication(pathlib.Path(sys.argv[1]), sys.argv[2]):
    pass
'''
    with (
        open_writer(tmp_path) as lease,
        publication.owned_publication_attempt(tmp_path, lease, ident),
        ThreadPoolExecutor(max_workers=1) as threads,
    ):
        refusal = threads.submit(publication.try_owned_publication_attempt, tmp_path, lease, same)
        assert refusal.result(timeout=hang_guard(10)) is None
        granted = threads.submit(publication.owned_publication_attempt, tmp_path, lease, different)
        with granted.result(timeout=hang_guard(10)):
            pass  # acquired and closed on different threads
        for candidate, status in ((same, 56), (different, 0)):
            result = subprocess.run(
                [sys.executable, "-c", script, str(tmp_path), candidate],
                capture_output=True, timeout=hang_guard(10), check=False,
            )
            assert result.returncode == status, result.stderr
        path = _stripe(tmp_path, different)
        path.chmod(0o644)
        result = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), different], capture_output=True, timeout=hang_guard(10), check=False,
        )
        assert result.returncode == 46, result.stderr
        assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_reference_first_sorted_deduplicated_and_closed_on_contention(tmp_path, monkeypatch):
    first = _id(0)
    same = _peer(first, same=True)
    second = _peer(first, same=False)
    ids = sorted([first, second], key=publication.stripe_index)
    high = ids[1]
    with open_writer(tmp_path) as lease:
        with publication.owned_publication_attempt(tmp_path, lease, high):
            calls = []
            original = publication.fcntl.flock

            def flock(fd, op):
                if op != publication.fcntl.LOCK_UN:
                    calls.append((os.fstat(fd).st_ino, op))
                return original(fd, op)

            monkeypatch.setattr(publication.fcntl, "flock", flock)
            assert publication.try_owned_publication_attempt(
                tmp_path, lease, high, stripe_ids=(*ids, same),
            ) is None
            assert calls[0][1] == publication.fcntl.LOCK_SH | publication.fcntl.LOCK_NB
            assert calls[1:] == [(
                _stripe(tmp_path, ident).stat().st_ino, publication.fcntl.LOCK_EX | publication.fcntl.LOCK_NB,
            ) for ident in ids]
            with publication.owned_publication_attempt(tmp_path, lease, ids[0]):
                pass
        with SessionReferenceGate(tmp_path, lease).exclusive(timeout=0):
            pass


def test_random_busy_does_not_use_collision_budget_and_fixed_busy_preserves_id(tmp_path, monkeypatch):
    manager = sessions.SessionManager(tmp_path)
    occupied = _id(0)
    chosen = _peer(occupied, same=False)
    original = sessions.uuid.uuid4
    candidates = iter([occupied] * 9 + [chosen])

    def candidate():
        # The uuid module is shared with temporary-write owners; stub only the
        # ID choice in create, not their independent temp-file allocation.
        return next(candidates)

    monkeypatch.setattr(sessions, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=candidate())))
    with publication.owned_publication_attempt(tmp_path, manager._storage_lease, occupied):
        with pytest.raises(publication.SessionPublicationInProgressError):
            manager.create(provider="claude", model="sonnet", cwd=tmp_path, _session_id=occupied)
        assert not (manager.sessions_dir / occupied).exists()
        opened = manager.create(provider="claude", model="sonnet", cwd=tmp_path)
        try:
            assert opened.metadata.session_id == chosen
        finally:
            opened.store.close()
    monkeypatch.setattr(sessions, "uuid", SimpleNamespace(uuid4=original))
    opened = manager.create(provider="claude", model="sonnet", cwd=tmp_path, _session_id=occupied)
    try:
        assert opened.metadata.session_id == occupied
    finally:
        opened.store.close()


@pytest.mark.asyncio
async def test_contenders_yield_executor_and_timeout_without_leaking(tmp_path):
    manager = await asyncio.to_thread(sessions.SessionManager, tmp_path)
    ident = _id(0)
    acquire = publication.owned_publication_attempt
    with await asyncio.to_thread(acquire, tmp_path, manager._storage_lease, ident):
        contenders = [asyncio.create_task(publication.acquire_owned_publication_attempt(
            tmp_path, manager._storage_lease, ident, deadline=0.5,
        )) for _ in range(40)]
        try:
            assert await asyncio.wait_for(asyncio.to_thread(manager.list_sessions), hang_guard(10)) == []
            assert not all(task.done() for task in contenders)
            attempts = await asyncio.wait_for(asyncio.gather(*contenders, return_exceptions=True), hang_guard(10))
            assert all(isinstance(result, publication.SessionPublicationInProgressError) for result in attempts)
        finally:
            for task in contenders:
                task.cancel()
            await asyncio.wait_for(asyncio.gather(*contenders, return_exceptions=True), hang_guard(10))
    with await publication.acquire_owned_publication_attempt(tmp_path, manager._storage_lease, ident, deadline=hang_guard(10)):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["handoff", "transaction"])
async def test_cancellation_reaps_composite_owner(tmp_path, monkeypatch, stage):
    manager = await asyncio.to_thread(sessions.SessionManager, tmp_path)
    lease = manager._storage_lease
    ident = _id(0)
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    original_attempt = publication.try_owned_publication_attempt
    original_close = publication.OwnedPublicationAttempt.close

    def barrier():
        entered.set()
        assert release.wait(hang_guard(10))

    def attempt(*args, **kwargs):
        owner = original_attempt(*args, **kwargs)
        if stage == "handoff":
            barrier()
        return owner

    def close(self):
        original_close(self)
        closed.set()

    def body(_owner):
        assert stage == "transaction"
        barrier()

    monkeypatch.setattr(publication, "try_owned_publication_attempt", attempt)
    monkeypatch.setattr(publication.OwnedPublicationAttempt, "close", close)
    task = asyncio.create_task(publication.run_owned_publication_transaction(
        tmp_path, lease, ident, body=body,
    ))
    try:
        assert await asyncio.to_thread(entered.wait, hang_guard(10))
        task.cancel()
        assert not closed.is_set()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, hang_guard(10))
    assert await asyncio.to_thread(closed.wait, hang_guard(10))
    with await asyncio.to_thread(original_attempt, tmp_path, lease, ident):
        pass


def test_stripe_setup_syncs_root_file_and_parent_before_return(tmp_path, monkeypatch):
    with open_writer(tmp_path) as lease:
        original = os.fsync
        history = []

        def fsync(fd):
            original(fd)
            history.append(os.fstat(fd).st_ino)

        monkeypatch.setattr(publication.os, "fsync", fsync)
        with publication.owned_publication_attempt(tmp_path, lease, _id(0)):
            stripe = _stripe(tmp_path, _id(0))
            assert history == [tmp_path.stat().st_ino, stripe.stat().st_ino, stripe.parent.stat().st_ino]


@pytest.mark.parametrize("ident", ["1" * 32, "corrupt"])
def test_delete_refuses_a_generation_replaced_before_admission(tmp_path, monkeypatch, ident):
    manager = sessions.SessionManager(tmp_path)
    opened = manager.create(provider="claude", model="sonnet", cwd=tmp_path, _session_id=ident)
    opened.store.close()
    path = manager.sessions_dir / ident
    original = sessions.owned_publication_attempt

    def replace_before_admission(*args, **kwargs):
        path.rename(path.with_name(".older"))
        path.mkdir()
        return original(*args, **kwargs)

    monkeypatch.setattr(sessions, "owned_publication_attempt", replace_before_admission)
    with pytest.raises(sessions.SessionInUseError, match="generation changed"):
        manager.delete(ident[:8])
    assert path.is_dir()


def test_publisher_inventory_requires_policy_for_new_session_writes_and_copies():
    import ast
    from pathlib import Path

    package = Path(sessions.__file__).parents[1]
    # Direct filesystem sites and call seams are both inventoried, so moving a
    # copier into another function or adding a fixed-ID caller needs a decision.
    policies = {
        ("core/session.py", "_publish_staged_candidate", "mkdir"): "owned before claim",
        ("core/session.py", "_publish_created_session", "replace"): "moves files into owned claim",
        ("core/session.py", "create", "ConversationStore"): "private staging",
        ("core/session.py", "_delete_generation", "rmtree"): "owned delete and cleanup",
        ("core/store/_store.py", "__init__", "child_directory"): "private staging or nested agent store",
        ("core/checkpoints/workspace.py", "__init__", "child_directory"): "existing directory",
        ("core/session_operation/transaction.py", "transaction", "create"): "owned deterministic claim",
        ("authority/session.py", "_publish", "create"): "authority claim and owned deterministic publication",
        ("attention_forks.py", "_create_fork_session", "create"): "borrow fork and source owner",
        ("attention_replies.py", "_try_send_journal", "replace"): "attention record only",

        ("session_retention/transaction.py", "_move_to_trash", "rename"): "owned reservation revalidation",
        ("remote_sync/__init__.py", "_publish_session", "_atomic_replace_directory"): "owned remote replacement",
        ("remote_sync/__init__.py", "_pull_session", "_atomic_replace_directory"): "owned local replacement",
        ("remote_sync/__init__.py", "_publish_session", "copytree"): "validated transfer staging",
        ("remote_sync/__init__.py", "_stage_source", "_copy_tree"): "owned source export",
        ("remote_sync/__init__.py", "push_session", "_copy_tree"): "private transfer staging",
        ("remote_sync/ssh.py", "publish_session", "_copy_tree"): "private transfer staging",
    }
    primitives = {"mkdir", "rename", "replace", "rmtree", "copytree", "copy_session_tree", "add"}
    seams = {"_atomic_replace_directory", "_copy_tree", "_move_to_trash"}
    found = set()
    for path in package.rglob("*.py"):
        relative = path.relative_to(package)
        if "tests" in relative.parts:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        tree = ast.parse("\n".join(lines))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            owner = parents.get(node)
            while owner is not None and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = parents.get(owner)
            if owner is None:
                continue
            if name not in primitives | seams | {"create", "child_directory", "ConversationStore"}:
                continue
            if name == "replace" and isinstance(node.func, ast.Name):
                continue  # dataclass replacement, not a filesystem primitive
            context = "\n".join(lines[owner.lineno - 1:owner.end_lineno])
            call = ast.unparse(node)
            if (
                name in {"_atomic_replace_directory", "_copy_tree"}
                or any(kw.arg == "_session_id" for kw in node.keywords)
                or (name in primitives | seams and any(word in context for word in (
                    ' / "sessions"', " / 'sessions'", ".sessions_dir", "dir_fd=sessions_fd",
                )) and any(word in call for word in (
                    "session_id", "sessions_fd", "full_id", "session_dir", "destination", "copytree",
                )))
                or (name == "child_directory" and "create=True" in call and (
                    "self.session_id," in call or "self.session_dir.name," in call
                ))
                or (name == "ConversationStore" and "staged.sessions_dir" in call)
            ):
                found.add((relative.as_posix(), owner.name, name))
    assert found == policies.keys(), f"unregistered={sorted(found - policies.keys())} missing={sorted(policies.keys() - found)}"

    install = ssh._SESSION_INSTALL_SCRIPT
    assert (install.index("with _install_authority(home, ident, staging)")
            < install.index("_publication(home, ident, referenced) as mark_installed")
            < install.index("staging.rename(destination)"))
    fetch = ssh._SESSION_FETCH_SCRIPT
    assert fetch.index("with _publication(home, ident, exporting=True)") < fetch.index("archive.add(path")


@pytest.mark.asyncio
async def test_attempt_submission_is_bounded_and_cancelled_queue_does_not_acquire(tmp_path, monkeypatch):
    manager = await asyncio.to_thread(sessions.SessionManager, tmp_path)
    lease = manager._storage_lease
    stage = asyncio.Event()
    release = threading.Event()
    queued = 0
    acquired = []
    original = publication.run_owned_thread_call
    attempt = publication.try_owned_publication_attempt

    async def observe(*args, **kwargs):
        nonlocal queued
        queued += 1
        if queued == 16:
            stage.set()
        return await original(*args, **kwargs)

    def acquire(*args, **kwargs):
        acquired.append(args[2])
        return attempt(*args, **kwargs)

    monkeypatch.setattr(publication, "run_owned_thread_call", observe)
    monkeypatch.setattr(publication, "try_owned_publication_attempt", acquire)
    # Fill the executor with one test-owned blocking job. Publication offloads
    # queue behind it, so cancellation must skip the real reference/stripe work.
    with ThreadPoolExecutor(max_workers=1) as pool:
        loop = asyncio.get_running_loop()

        def occupy():
            assert release.wait(hang_guard(10))

        held = loop.run_in_executor(pool, occupy)
        # Route the production owned call through a single-worker executor
        # without changing how its Future is delivered to the real event loop.
        def from_pool(executor, fn, *args):
            return run_in_executor(pool if executor is None else executor, fn, *args)

        run_in_executor = loop.run_in_executor
        with monkeypatch.context() as patch:
            patch.setattr(loop, "run_in_executor", from_pool)
            tasks = [asyncio.create_task(publication.acquire_owned_publication_attempt(
                tmp_path, lease, _id(n), deadline=hang_guard(10),
            )) for n in range(40)]
            try:
                await asyncio.wait_for(stage.wait(), hang_guard(10))
                assert queued == 16
                assert not acquired
            finally:
                for task in tasks:
                    task.cancel()
                try:
                    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), hang_guard(10))
                finally:
                    release.set()
                    await asyncio.wait_for(held, hang_guard(10))
                await asyncio.wait_for(loop.run_in_executor(pool, lambda: None), hang_guard(10))
                assert not acquired
