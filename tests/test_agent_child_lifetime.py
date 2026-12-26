from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from zeta.accounts.registry import AccountError
from zeta.agent import child_context, child_run_owner, run_consumer, runner
from zeta.agent.child_run_owner import ChildRunTransitionOwner
from zeta.core.abort import AbortGenerationRegistry
from zeta.core.child_runs import LoadedAgentLifecycle, read_child_lifecycle
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

SETUP_POINTS = (
    "lineage", "append_child_run_started_async", "start_lifecycle",
    "build_child_loop", "base_system_prompt", "refresh_live_config", "step_delivery",
)
BEFORE_MARKER = (
    "resolve_cwd", "resolve_child_backend", "ensure_mcp", "open_child_store", "activate_runtime_lease",
    "child_snapshot",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "point"), [
    *(("cancel", point) for point in SETUP_POINTS),
    *(("close", point) for point in (*BEFORE_MARKER, *SETUP_POINTS, "serve_receipt", "cleanup_cancel")),
    *(("cancel", point) for point in ("cleanup_cancel", "cancel_read", "cancel_confirmation", "cancel_reread", "success")),
    *(("tool_close", point) for point in SETUP_POINTS),
    # The account snapshot precedes the marker, so it is also canceled and tool-closed before it.
    ("cancel", "child_snapshot"), ("tool_close", "child_snapshot"),
    ("tool_repeat_close", "build_child_loop"),
    ("repeat_close", "cleanup_cancel"),
])
async def test_child_owner_lifetime(tmp_path, monkeypatch, action, point):
    entered = asyncio.Event()
    release = asyncio.Event()
    running = asyncio.Event()
    finish_model = asyncio.Event()
    cleanup_entered = asyncio.Event()
    tasks = []
    closed = False
    tool_entry = action == "cancel" or action.startswith("tool_")
    shutdown = action != "cancel"
    repeat_close = action.endswith("repeat_close")
    gate_cleanup = point == "cleanup_cancel" or repeat_close
    opened = []

    async def pause(*args, **kwargs):
        entered.set()
        await await_or_fail(release.wait(), what=point)

    async def consume(*args, **kwargs):
        running.set()
        await await_or_fail(finish_model.wait(), what="child runs until canceled")

    # Keep the original cancellation matrix at the last pre-recovery epoch.
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":12}\n')
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        owner = loop._background_owner
        call = ToolCall("agent-1", "agent", {
            "prompt": "inspect the task", "description": "test child", "background": True,
        })
        read_count = 0
        original_offload = runner.await_joined_offload

        async def offload(fn, *args, **kwargs):
            nonlocal read_count
            if fn.__name__ == "state":
                read_count += 1
                if (point, read_count) in {("cancel_read", 1), ("cancel_reread", 2)}:
                    await pause()
            if (point, fn.__name__) in {
                ("lineage", "publish"), ("child_snapshot", "snapshot_child_accounts"),
                ("base_system_prompt", "_child_base_system_prompt"),
            }:
                await pause()
            result = await original_offload(fn, *args, **kwargs)
            return result

        # test-contract: seam pause at the real owner operation, not a timed race.
        monkeypatch.setattr(runner, "await_joined_offload", offload)
        monkeypatch.setattr(child_context, "await_joined_offload", offload)
        monkeypatch.setattr(child_run_owner, "await_joined_offload", offload)
        if point == "lineage":
            def publish(link):
                pass

            loop._child_lineage_publisher = SimpleNamespace(publish=publish)
        if point in {"child_snapshot", "resolve_child_backend"}:
            def child_snapshot(provider, model=None, *, spread=False):
                return None

            loop.account_context = SimpleNamespace(
                child_snapshot=child_snapshot, spawn_hold_refusal=lambda provider: None
            )
        if point == "append_child_run_started_async":
            monkeypatch.setattr(store, "append_child_run_started_async", pause)
        if point in {"build_child_loop", "cleanup_cancel"}:
            # test-contract: seam pause loop construction while setup owns the child store.
            monkeypatch.setattr(runner, "_build_child_loop", pause)
        if point == "start_lifecycle":
            original_start = ChildRunTransitionOwner.start

            async def start(self, initialize):
                await original_start(self, initialize)
                await pause()

            monkeypatch.setattr(ChildRunTransitionOwner, "start", start)
        if gate_cleanup:
            original_persist = ChildRunTransitionOwner.cancel

            async def persist(*args, **kwargs):
                cleanup_entered.set()
                await await_or_fail(release.wait(), what="release setup cancellation write")
                return await original_persist(*args, **kwargs)

            monkeypatch.setattr(ChildRunTransitionOwner, "cancel", persist)
        if point == "refresh_live_config":
            monkeypatch.setattr(AgentLoop, "refresh_live_config", pause)
        if point == "step_delivery":
            # test-contract: seam pause step delivery before setup releases ownership.
            monkeypatch.setattr(AgentLoop, "_ensure_step_delivery", pause)
        if point == "serve_receipt":
            # test-contract: seam hold the receipt write so shutdown must join it.
            monkeypatch.setattr(store, "_commit_address_async", pause)

        if point in {"resolve_cwd", "resolve_child_backend"}:
            original_thread = asyncio.to_thread

            async def to_thread(fn, *args, **kwargs):
                if fn.__name__ == point:
                    await pause()
                return await original_thread(fn, *args, **kwargs)

            monkeypatch.setattr(asyncio, "to_thread", to_thread)
        if point == "ensure_mcp":
            # test-contract: seam pause MCP setup before any child store is opened.
            monkeypatch.setattr(loop, "_ensure_mcp_servers", pause)
        if point in {"open_child_store", "activate_runtime_lease"}:
            original_store_offload = ConversationStore._to_thread_store

            async def store_offload(self, fn):
                result = await original_store_offload(self, fn)
                if fn.__name__ == "open_child_store":
                    opened.append(result)
                gate_name = "prepare_child_store" if point == "activate_runtime_lease" else point
                if fn.__name__ == gate_name:
                    await pause()
                return result

            # test-contract: seam cancel on the return edge of joined store work.
            monkeypatch.setattr(ConversationStore, "_to_thread_store", store_offload)

        async def spawn(*, via_tool=False):
            if via_tool:
                return await loop._run_agent_tool(
                    call, call.arguments, AbortGenerationRegistry().new_generation(), None,
                )
            return await runner.spawn_child(
                loop, agent_type="general", task="test child",
                cwd=str(tmp_path) if point == "resolve_cwd" else None,
            )

        try:
            if point.startswith("cancel_") or point == "success":
                monkeypatch.setattr(runner, "consume_child", consume)
                monkeypatch.setattr(run_consumer, "consume_run", consume)
                run_id = await asyncio.wait_for(spawn(), 10)
                await await_or_fail(running.wait(), what="child runs after spawn")
                assert owner.owns_running(run_id)
                child_store, = owner._stores
                if point == "cancel_confirmation":
                    original_confirm = ChildRunTransitionOwner.cancel

                    async def confirm(*args, **kwargs):
                        await pause()
                        return await original_confirm(*args, **kwargs)

                    monkeypatch.setattr(ChildRunTransitionOwner, "cancel", confirm)
                if point == "cancel_reread":
                    original_cancel = owner.cancel_and_wait

                    async def cancel_after_exit(run_id):
                        owner.cancel(run_id)
                        await await_or_fail(owner.wait(), what="child exits before confirmation")
                        return await original_cancel(run_id)

                    monkeypatch.setattr(owner, "cancel_and_wait", cancel_after_exit)
                if point == "success":
                    assert await asyncio.wait_for(child_run_owner.cancel_child_run(loop, run_id), 10) == "cancelling"
                else:
                    task = asyncio.create_task(child_run_owner.cancel_child_run(loop, run_id))
                    tasks.append(task)
                    await await_or_fail(entered.wait(), what=point)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 10)
                    if point == "cancel_confirmation":
                        # The confirmation is still owned after its request waiter exits.
                        release.set()
                await await_or_fail(owner.wait(), what="settle canceled child")
            else:
                task = asyncio.create_task(spawn(via_tool=tool_entry))
                tasks.append(task)
                await await_or_fail(entered.wait(), what=point)
                if point not in BEFORE_MARKER:
                    child_store, = owner._stores
                    run_id, = store.agent_children()
                    assert owner.owns_running(run_id)
                if shutdown:
                    closing = asyncio.create_task(loop.close())
                    tasks.append(closing)
                    if gate_cleanup:
                        await await_or_fail(cleanup_entered.wait(), what="close starts cancellation write")
                        assert not closing.done()
                        assert child_store.directory_fd != -1
                        release.set()
                    await await_or_fail(closing, what="close joins setup")
                    closed = True
                    if repeat_close:
                        await await_or_fail(loop.close(), what="repeat close")
                        with pytest.raises(asyncio.CancelledError):
                            await await_or_fail(spawn(via_tool=tool_entry), what="closed owner refuses setup")
                else:
                    task.cancel()
                    if point == "cleanup_cancel":
                        await await_or_fail(cleanup_entered.wait(), what="setup starts cancellation write")
                        task.cancel()
                        release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 10)

            if point in BEFORE_MARKER:
                assert not store.agent_children()
                assert not owner.active_instance_ids
                assert not owner._setup_tasks
                assert not owner._stores
                assert len(opened) == (point in {"open_child_store", "activate_runtime_lease"})
                assert all(child.directory_fd == -1 for child in opened)
                return

            lifecycle, ownership = read_child_lifecycle(store, child_store.session_dir.absolute())
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            assert lifecycle.value["state"] == "canceled"
            assert lifecycle.value["handle"] == run_id
            assert ownership is None
            assert not store.agent_children()
            assert not loop._agent_child_stores
            assert not loop._agent_child_turns
            assert not loop._agent_child_types
            assert not loop._background_child_cancellers
            assert not loop._background_child_watchers
            assert not owner.project_context_loops
            assert not owner.active_instance_ids
            assert not owner.conversation_channel._wakes
            assert set(owner.conversation_channel._delivery_targets) <= {None}
            assert not owner._setup_tasks
            assert not owner._stores
            assert not owner._store_close_tasks
            assert child_store.directory_fd == -1
            if not closed:
                for _ in range(2):
                    assert await asyncio.wait_for(child_run_owner.cancel_child_run(loop, run_id), 10) == "canceled"
        finally:
            finish_model.set()
            release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await await_or_fail(asyncio.gather(*tasks, return_exceptions=True), what="drain test tasks")
            if not closed:
                await await_or_fail(loop.close(), what="close root after test")


@pytest.mark.asyncio
async def test_account_snapshot_failure_fails_spawn_before_marker(tmp_path, monkeypatch):
    opened = []
    original_store_offload = ConversationStore._to_thread_store

    async def store_offload(self, fn):
        result = await original_store_offload(self, fn)
        if fn.__name__ == "open_child_store":
            opened.append(result)
        return result

    def child_snapshot(provider, model=None, *, spread=False):
        raise AccountError("no codex account")

    # test-contract: seam record the setup child store to prove the failed spawn releases it.
    monkeypatch.setattr(ConversationStore, "_to_thread_store", store_offload)
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        loop.account_context = SimpleNamespace(
            child_snapshot=child_snapshot, spawn_hold_refusal=lambda provider: None
        )
        owner = loop._background_owner
        try:
            with pytest.raises(AccountError, match="no codex account"):
                await asyncio.wait_for(
                    runner.spawn_child(loop, agent_type="general", task="test child", cwd=None), 10
                )
            assert not store.agent_children()
            assert not owner.active_instance_ids
            assert not owner._setup_tasks
            assert not owner._stores
            # The snapshot is taken before the backend build, so no child store opened.
            assert not opened
        finally:
            await await_or_fail(loop.close(), what="close root after test")



@pytest.mark.asyncio
@pytest.mark.parametrize(("entry", "point"), [
    ("tool", "append_child_run_started_async"), ("spawn", "append_child_run_started_async"),
    ("tool", "failed_state_write"), ("spawn", "build_child_loop"),
])
async def test_child_setup_failure_after_marker_records_failed_and_finishes_marker(
    tmp_path, monkeypatch, entry, point,
):
    marker_write = asyncio.Event()
    release = asyncio.Event()

    async def fail(*args, **kwargs):
        raise OSError("disk unavailable")

    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        owner = loop._background_owner
        if point == "build_child_loop":
            original_commit = store._commit_storage_command

            async def commit(command):
                if type(command).__name__ == "_FinishAgentChildCommand":
                    marker_write.set()
                    await await_or_fail(release.wait(), what="release marker finish")
                return await original_commit(command)

            # test-contract: seam fail loop construction after setup binds the child store.
            monkeypatch.setattr(runner, "_build_child_loop", fail)
            # test-contract: seam hold the marker finish so a cancel lands during it.
            monkeypatch.setattr(store, "_commit_storage_command", commit)
        else:
            monkeypatch.setattr(store, "append_child_run_started_async", fail)
        if point == "failed_state_write":
            async def fail_cleanup(*args, **kwargs):
                raise RuntimeError("cleanup write failed")

            monkeypatch.setattr(ChildRunTransitionOwner, "complete_foreground", fail_cleanup)
        try:
            if entry == "tool":
                call = ToolCall("agent-1", "agent", {
                    "prompt": "inspect the task", "description": "test child", "background": True,
                })
                with pytest.raises(OSError, match="disk unavailable"):
                    await asyncio.wait_for(loop._run_agent_tool(
                        call, call.arguments, AbortGenerationRegistry().new_generation(), None,
                    ), 10)
            elif point == "build_child_loop":
                task = asyncio.create_task(
                    runner.spawn_child(loop, agent_type="general", task="test child", cwd=None)
                )
                marker = asyncio.create_task(asyncio.wait_for(marker_write.wait(), 10))
                await asyncio.wait({marker, task}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
                marker.cancel()
                assert marker_write.is_set(), "failed spawn did not finish its marker"
                setup, = owner._setup_tasks
                setup.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 10)
            else:
                with pytest.raises(OSError, match="disk unavailable"):
                    await asyncio.wait_for(
                        runner.spawn_child(loop, agent_type="general", task="test child", cwd=None), 10
                    )
            assert not owner.active_instance_ids
            assert not owner._stores, "failed setup kept its child store"
            if point == "failed_state_write":
                return
            assert not store.agent_children(), "failed setup left its child marker"
            child_dir, = (store.session_dir / "agents").iterdir()
            lifecycle, _ = read_child_lifecycle(store, child_dir.absolute())
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            assert lifecycle.value["state"] == "failed"
        finally:
            release.set()
            await await_or_fail(loop.close(), what="close root after test")
