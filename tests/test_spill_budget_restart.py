"""The root spill budget charges files that earlier processes left on disk."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from zeta.core.store import ConversationStore
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools import _spill as spill_module

MIN = spill_module.SPILL_MIN_ARTIFACT_CHARGE


@contextmanager
def _root_store(tmp_path: Path) -> Iterator[ConversationStore]:
    cwd = tmp_path / "cwd"
    cwd.mkdir(exist_ok=True)
    with ConversationStore(
        tmp_path / "sessions", session_id="root", cwd=cwd, bash_cwd=cwd
    ) as store:
        yield store


def _child_store(parent: ConversationStore, name: str) -> ConversationStore:
    return ConversationStore(
        parent.session_dir / "agents",
        session_id=name,
        cwd=parent.cwd,
        bash_cwd=parent.cwd,
    )


def _registry(store: ConversationStore) -> ToolRegistry:
    return ToolRegistry(
        store.cwd,
        session_store=store,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )


def _leftover(directory: Path, name: str, size: int, mtime: int) -> Path:
    """Write one spill file as an earlier process would have left it."""

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"x" * size)
    os.utime(path, ns=(mtime, mtime))
    return path


def _published(registry: ToolRegistry) -> set[str]:
    return {
        path.name
        for path in registry.spills.root.iterdir()
        if not path.name.startswith(".")
    }


@pytest.mark.asyncio
async def test_restart_reconstructs_root_tree_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spill_module, "SPILL_SESSION_MAX_BYTES", 3 * MIN)
    with _root_store(tmp_path) as store, _child_store(store, "child") as child_store:
        oldest = _leftover(child_store.session_dir / "spill", "old-a.txt", 10, 1_000)
        middle = _leftover(store.session_dir / "spill", "old-b.txt", 10, 2_000)
        newer = _leftover(child_store.session_dir / "spill", "old-c.txt", 10, 3_000)
        root = _registry(store)
        child = root.clone_for_session(child_store)
        try:
            written = await child.spills.awrite_parts("tool", "call", 0, [b"new"])

            assert written.read_bytes() == b"new"
            assert not oldest.exists(), "restart left the root tree over its cap"
            assert middle.exists() and newer.exists()
            assert root._spill_byte_budget._used_bytes == 3 * MIN
        finally:
            await child.close()
            await root.close()


@pytest.mark.asyncio
async def test_clones_share_one_reconstruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scans: list[Path] = []
    scan = spill_module._scan_session_tree

    def counting_scan(session_dir, directory_fd, seen, found):
        if not seen:
            scans.append(session_dir)
        scan(session_dir, directory_fd, seen, found)

    # test-contract: seam counts root-tree scans across clones
    monkeypatch.setattr(spill_module, "_scan_session_tree", counting_scan)
    with (
        _root_store(tmp_path) as store,
        _child_store(store, "first") as first_store,
        _child_store(store, "second") as second_store,
    ):
        _leftover(store.session_dir / "spill", "old.txt", 10, 1_000)
        root = _registry(store)
        root.bind_session_store(store)
        first = root.clone_for_session(first_store)
        second = root.clone_for_session(second_store)
        first.bind_session_store(first_store)
        try:
            await await_or_fail(
                asyncio.gather(
                    first.spills.awrite_parts("tool", "a", 0, [b"a"]),
                    second.spills.awrite_parts("tool", "b", 0, [b"b"]),
                    root.spills.awrite_parts("tool", "c", 0, [b"c"]),
                ),
                what="concurrent spill writes after restart",
            )

            budget = root._spill_byte_budget
            assert first._spill_byte_budget is budget
            assert second._spill_byte_budget is budget
            assert scans == [store.session_dir]
            assert budget._used_bytes == 4 * MIN
        finally:
            await second.close()
            await first.close()
            await root.close()


@pytest.mark.asyncio
async def test_cancelled_write_joins_reconstruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    scan = spill_module._scan_session_tree

    def gated_scan(session_dir, directory_fd, seen, found):
        if not seen:
            started.set()
            assert release.wait(10)
        scan(session_dir, directory_fd, seen, found)

    # test-contract: seam holds the scan to cancel the write mid-reconstruction
    monkeypatch.setattr(spill_module, "_scan_session_tree", gated_scan)
    with _root_store(tmp_path) as store:
        _leftover(store.session_dir / "spill", "old.txt", 10, 1_000)
        root = _registry(store)
        write = asyncio.create_task(root.spills.awrite_parts("tool", "a", 0, [b"a"]))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            write.cancel()
            await asyncio.sleep(0)
            assert not write.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(write, 10)

            budget = root._spill_byte_budget
            assert budget._used_bytes == 2 * MIN
            again = await root.spills.awrite_parts("tool", "b", 0, [b"b"])
            assert again.read_bytes() == b"b"
            assert budget._used_bytes == 3 * MIN
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(write, return_exceptions=True), 10)
            await root.close()


@pytest.mark.asyncio
async def test_reconstruction_rejects_links_and_special_files(
    tmp_path: Path,
) -> None:
    with _root_store(tmp_path) as store:
        spill = store.session_dir / "spill"
        regular = _leftover(spill, "regular.txt", 10, 1_000)
        outside = tmp_path / "outside"
        _leftover(outside / "spill", "big.txt", 10 * MIN, 1_000)
        os.symlink(outside / "spill" / "big.txt", spill / "symlink.txt")
        os.link(outside / "spill" / "big.txt", spill / "hardlink.txt")
        os.mkfifo(spill / "fifo.txt")
        agents = store.session_dir / "agents"
        agents.mkdir()
        os.symlink(outside, agents / "linked-child")
        root = _registry(store)
        try:
            root._spill_byte_budget.reconstruct()

            budget = root._spill_byte_budget
            assert budget._used_bytes == MIN
            assert [name for _directory, name in budget._retained] == [regular.name]
        finally:
            await root.close()


@pytest.mark.asyncio
async def test_repeated_reconstruction_charges_each_file_once(
    tmp_path: Path,
) -> None:
    with _root_store(tmp_path) as store, _child_store(store, "child") as child_store:
        _leftover(store.session_dir / "spill", "root.txt", 10, 1_000)
        _leftover(child_store.session_dir / "spill", "child.txt", 2 * MIN, 2_000)
        root = _registry(store)
        budget = root._spill_byte_budget
        try:
            threads = [threading.Thread(target=budget.reconstruct) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
            budget.reconstruct()
            child = root.clone_for_session(child_store)
            await child.spills.awrite_parts("tool", "a", 0, [b"a"])
            await child.close()

            assert budget._used_bytes == MIN + 2 * MIN + MIN
            assert len(budget._retained) == 3
        finally:
            await root.close()


@pytest.mark.asyncio
async def test_restart_eviction_keeps_newest_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spill_module, "SPILL_SESSION_MAX_BYTES", 3 * MIN)
    with _root_store(tmp_path) as store, _child_store(store, "child") as child_store:
        old_root = _leftover(store.session_dir / "spill", "old-a.txt", MIN, 1_000)
        old_child = _leftover(child_store.session_dir / "spill", "old-b.txt", MIN, 2_000)
        kept = _leftover(store.session_dir / "spill", "old-c.txt", MIN, 3_000)
        root = _registry(store)
        try:
            group = await root.spills.awrite_text_group(
                "tool", "call", {"head": "h", "tail": "t"}
            )

            assert all(artifact.path.exists() for artifact in group.values())
            assert not old_root.exists() and not old_child.exists()
            assert _published(root) == {kept.name} | {
                artifact.path.name for artifact in group.values()
            }
            assert root._spill_byte_budget._used_bytes == 3 * MIN
        finally:
            await root.close()
