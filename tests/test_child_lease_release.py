"""A finished child's leases are released when its store closes, not at root exit."""

from __future__ import annotations

import asyncio
import concurrent.futures.thread
import gc
import inspect
import os
import threading
import weakref
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.support.agent_lifecycle import wait_background_owner
from tests.support.fake_backend import OfflineBackend
from tests.support.owned import await_or_fail, hang_guard
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.core.context_parts import preparation
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolSchema,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry

_CHILDREN = 6
_DEFAULT_WORKERS = 8


class _ChildrenBackend(OfflineBackend):
    """The root starts background children; each child answers once."""

    def __init__(self, count: int) -> None:
        self.calls = [
            ToolCall(
                f"child-{index}",
                "agent",
                {"prompt": "child task", "description": f"child {index}", "background": True},
            )
            for index in range(count)
        ]
        self.child_started = asyncio.Event()
        self.release_children = asyncio.Event()
        self.release_children.set()

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tool_schemas: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        last_user = next(
            (
                block.text
                for message in reversed(messages)
                if message.role is MessageRole.USER
                for block in message.content
                if isinstance(block, TextContent)
            ),
            "",
        )
        if last_user == "start":
            blocks: list[TextContent | ToolUseContent] = [ToolUseContent(call) for call in self.calls]
        elif last_user == "child task":
            self.child_started.set()
            await await_or_fail(self.release_children.wait(), what="child release")
            blocks = [TextContent("child done")]
        else:
            blocks = [TextContent("parent continued")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, blocks))


def _record_children(owner: BackgroundAgentOwner) -> tuple[list[weakref.ref], list[ConversationStore]]:
    loops: list[weakref.ref] = []
    stores: list[ConversationStore] = []
    attach_loop, track_store = owner.attach_loop, owner.track_store

    def attach(loop: AgentLoop) -> None:
        loops.append(weakref.ref(loop))
        attach_loop(loop)

    def track(store: ConversationStore) -> None:
        stores.append(store)
        track_store(store)

    owner.attach_loop = attach  # type: ignore[method-assign]
    owner.track_store = track  # type: ignore[method-assign]
    return loops, stores


async def _start(loop: AgentLoop) -> None:
    async for _event in loop.run_turn("start", origin=MessageOrigin.USER):
        pass


def _keep_last_work_item(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep each executor worker's finished item until that worker runs again.

    The stdlib sets an item's result before its worker drops the item, so a
    callable bound to a child store or loop outlives the awaited call until
    that worker is scheduled again; on a loaded CI host that was after the drain.
    """
    run = concurrent.futures.thread._WorkItem.run
    last = threading.local()

    # py3.14 calls ``run(ctx)``, py3.12 calls ``run()``: a fixed signature
    # raises in every worker on the other version and strands each future.
    def keep(item: concurrent.futures.thread._WorkItem, *args: object) -> None:
        last.item = None
        run(item, *args)
        last.item = item

    # test-contract: seam widen the stdlib window between a result and the worker's drop of its item
    monkeypatch.setattr(concurrent.futures.thread._WorkItem, "run", keep)


async def _advance_workers(executor: ThreadPoolExecutor, workers: int) -> None:
    """Run one item on each worker, so every worker has dropped its previous item."""
    barrier = threading.Barrier(workers)
    running = asyncio.get_running_loop()
    await await_or_fail(
        asyncio.gather(*(running.run_in_executor(executor, barrier.wait, hang_guard()) for _ in range(workers))),
        what="executor workers advance",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cyclic_collection", [True, False], ids=["collected", "refcount"])
async def test_finished_children_are_released_before_root_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cyclic_collection: bool
) -> None:
    # refcount: with the cycle collector off, a finished child's runtime must
    # be freed by refcounting alone. The TUI freezes its heap, so a child that
    # dies as a reference cycle waits for a whole-heap rescan.
    # The conftest safety net keeps every loop and registry alive until
    # teardown; this test closes its own and measures reachability.
    # test-contract: seam untracked loops so the collector sees real reachability
    monkeypatch.setattr(AgentLoop, "__init__", inspect.unwrap(AgentLoop.__init__))
    # test-contract: seam untracked registries so the collector sees real reachability
    monkeypatch.setattr(ToolRegistry, "__init__", inspect.unwrap(ToolRegistry.__init__))
    _keep_last_work_item(monkeypatch)
    # Child store calls run on the loop's default executor and context
    # preparation on its own pool; own the first so the check can advance it.
    default_executor = ThreadPoolExecutor(max_workers=_DEFAULT_WORKERS)
    asyncio.get_running_loop().set_default_executor(default_executor)
    # test-contract: seam the preparation pool and its size have no public accessor
    context_executor = preparation._preparation_executor()
    backend = _ChildrenBackend(_CHILDREN)
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    loops, stores = _record_children(loop._background_owner)
    if not cyclic_collection:
        gc.collect()
        gc.disable()
    try:
        await _start(loop)
        await wait_background_owner(loop)
        assert len(loops) == len(stores) == _CHILDREN
        store_refs = [weakref.ref(child) for child in stores]
        stores.clear()
        # A worker still holding a finished call is not a product reference.
        await _advance_workers(default_executor, _DEFAULT_WORKERS)
        await _advance_workers(context_executor, context_executor._max_workers)
        if cyclic_collection:
            gc.collect()
        alive_loops = sum(ref() is not None for ref in loops)
        alive_stores = sum(ref() is not None for ref in store_refs)
        assert (alive_loops, alive_stores) == (0, 0), (
            f"{alive_loops} child loops and {alive_stores} child stores of "
            f"{_CHILDREN} finished children are still "
            f"{'reachable' if cyclic_collection else 'held by reference cycles'} before root exit"
        )
    finally:
        if not cyclic_collection:
            gc.enable()
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_shutdown_releases_running_children_leases_once(tmp_path: Path) -> None:
    backend = _ChildrenBackend(2)
    backend.release_children.clear()
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, max_turns=1, skill_catalog=SkillCatalog.empty())
    owner = loop._background_owner
    _loops, stores = _record_children(owner)
    released: list[str] = []
    try:
        await _start(loop)
        await await_or_fail(backend.child_started.wait(), what="child runs")
        assert len(stores) == 2
        for child in stores:
            owner.leases(child).callback(released.append, child.session_id)
    finally:
        await loop.close()
        store.close()
    assert sorted(released) == sorted(child.session_id for child in stores)
    for child in stores:
        with pytest.raises(OSError):
            os.fstat(child.directory_fd)
    owner.close_leases()
    assert len(released) == 2


@pytest.mark.asyncio
async def test_failed_close_keeps_lease_until_retry_succeeds(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "root")
    child = ConversationStore(tmp_path / "child")
    owner = BackgroundAgentOwner(root)
    original_close = child.close
    attempts = 0
    released: list[str] = []

    def flaky_close() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("close failed")
        original_close()

    child.close = flaky_close  # type: ignore[method-assign]
    try:
        owner.leases(child).callback(released.append, "child")
        owner.track_store(child)
        owner.finish_store(child)
        with pytest.raises(OSError, match="close failed"):
            await owner.wait_for_store_closes()
        assert released == []

        owner.release_unused_stores()
        await owner.wait_for_store_closes()
        assert released == ["child"]
        owner.close_leases()
        assert released == ["child"]
    finally:
        owner.close_leases()
        original_close()
        root.close()


@pytest.mark.asyncio
async def test_every_close_waiter_waits_for_the_lease_release(tmp_path: Path) -> None:
    # A child that finishes during shutdown releases its lease from its own
    # watcher; the root's later wait must still not return before that release.
    root = ConversationStore(tmp_path / "root")
    child = ConversationStore(tmp_path / "child")
    owner = BackgroundAgentOwner(root)
    started, unblock = threading.Event(), threading.Event()
    released: list[str] = []

    def slow_release() -> None:
        started.set()
        unblock.wait(hang_guard())
        released.append("child")

    owner.leases(child).callback(slow_release)
    owner.track_store(child)
    owner.finish_store(child)
    first = asyncio.create_task(owner.wait_for_store_closes())
    second: asyncio.Task[None] | None = None
    try:
        assert await asyncio.to_thread(started.wait, hang_guard()), "lease release never started"
        second = asyncio.create_task(owner.wait_for_store_closes())
        for _ in range(3):
            await asyncio.sleep(0)
        assert not second.done(), "a close waiter returned while a lease release was still running"
    finally:
        unblock.set()
        await await_or_fail(asyncio.gather(first, *filter(None, [second])), what="store close waiters")
        owner.close_leases()
        child.close()
        root.close()
    assert released == ["child"]


@pytest.mark.asyncio
async def test_adopted_descendant_keeps_parent_store_lease(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path / "root")
    parent = ConversationStore(tmp_path / "parent")
    owner = BackgroundAgentOwner(root)
    released: list[str] = []
    watcher = asyncio.create_task(asyncio.sleep(0))
    try:
        owner.leases(parent).callback(released.append, "parent")
        owner.track_store(parent)
        owner.register("grandchild", lambda: None, watcher, parent_store=parent)
        owner.finish_store(parent)
        await owner.wait_for_store_closes()
        assert released == []
        assert parent.directory_fd >= 0

        owner.unregister("grandchild")
        owner.release_unused_stores()
        await owner.wait_for_store_closes()
        assert released == ["parent"]
    finally:
        await await_or_fail(watcher, what="placeholder watcher")
        owner.close_leases()
        parent.close()
        root.close()
