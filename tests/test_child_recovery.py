from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.processes import kill_group_if_present
from zeta.agent import run_consumer, runner, turn_limit
from zeta.agent.presets import AgentPreset
from zeta.agent.recovery_lease import activate_agent_children
from zeta.core import agent_progress, agent_state
from zeta.core.child_runs import LoadedAgentLifecycle, read_child_lifecycle
from zeta.core.store import ConversationStore
from zeta.protocol.types import StreamEvent, StreamEventType, TextContent, ToolCall
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools.agent import _read_agent_status
from zeta.tui.render import render_event


def _loop(store):
    backend = FakeBackend([])
    backend.model = "gpt-5.6-sol"
    backend.provider = "codex"
    return AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())


@pytest.mark.asyncio
async def test_shutdown_joins_marker_registration_before_suspending(tmp_path, monkeypatch):
    committing = asyncio.Event()
    closed_admission = asyncio.Event()
    release = asyncio.Event()
    from zeta.core.store._async_writes import _RegisterAgentChildCommand

    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        loop = _loop(store)
        commit = store._commit_storage_command
        close = loop._background_owner.close_children

        async def gated_commit(command):
            if isinstance(command, _RegisterAgentChildCommand):
                committing.set()
                await await_or_fail(release.wait(), what="release marker commit")
            return await commit(command)

        async def close_children():
            closed_admission.set()
            await close()

        # test-contract: seam gate the real durable registration.
        monkeypatch.setattr(store, "_commit_storage_command", gated_commit)
        monkeypatch.setattr(loop._background_owner, "close_children", close_children)
        spawn = asyncio.create_task(runner.spawn_child(loop, agent_type="general", task="work", cwd=None))
        shutting_down = None
        try:
            await await_or_fail(committing.wait(), what="registration reached durable commit")
            shutting_down = asyncio.create_task(loop.close())
            await await_or_fail(closed_admission.wait(), what="shutdown is waiting for registration")
            assert not shutting_down.done()
            assert not store.agent_children()
            release.set()
            await await_or_fail(shutting_down, what="shutdown joined suspension")
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(spawn, what="setup stopped before starting")
            (run_id, marker), = store.agent_children().items()
            lifecycle, _ = read_child_lifecycle(store, Path(marker["child_session_path"]))
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            assert lifecycle.value["state"] == "suspended"
            assert lifecycle.value["suspension_reason"] == "normal_exit"
            # The marker is born with its account pins; no later write selects them.
            assert (marker["resume"]["account_pins"], marker["resume"]["selected_accounts"]) == ("selected", {})
            assert not store.agent_completion_notifications_by_child().get(run_id)
            assert not loop.backend.calls
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(spawn, return_exceptions=True), 10)
            if shutting_down is not None:
                await asyncio.wait_for(asyncio.gather(shutting_down, return_exceptions=True), 10)
            else:
                await await_or_fail(loop.close(), what="close runtime")


# A stopped child settles well inside this; the child itself would wait 60 s.
_CLOSE_BOUND_SECONDS = 10


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["first-read", "every-command"])
async def test_failed_child_suspend_still_joins_the_child_before_its_store_closes(tmp_path, monkeypatch, failure):
    from zeta.core.session_files import SessionError
    from zeta.core.store._async_writes import _ExplicitFinishReportCommand

    running = asyncio.Event()
    release = asyncio.Event()

    async def consume(*args, **kwargs):
        running.set()
        # Only shutdown stops this child: it outlives the close bound.
        await await_or_fail(release.wait(), timeout=60, what="child runs until shutdown")

    monkeypatch.setattr(runner, "consume_child", consume)
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
        store.bind_owner_thread()
        loop = _loop(store)
        preset = AgentPreset(name="explicit-test", preamble="", selection_guidance="test only", tool_names=None,
                             accepts_follow_ups=True, explicit_finish=True)
        loop.tool_registry.agent_catalog = AgentCatalog((preset,))
        loop.explicit_finish = True
        watcher = None
        try:
            run_id = await await_or_fail(runner.spawn_child(loop, agent_type=preset.name, task="work", cwd=None), what="spawn child")
            await await_or_fail(running.wait(), what="child running")
            owner = loop._background_owner
            child_store = owner._runs[run_id]._store
            watcher = owner._watchers[run_id]
            commit = child_store._commit_storage_command
            failed = []

            async def fail_storage(command):
                if failure == "every-command" or isinstance(command, _ExplicitFinishReportCommand) and not failed:
                    failed.append(command)
                    raise SessionError("session file must be a regular, unshared file: conversation.jsonl")
                return await commit(command)

            with monkeypatch.context() as broken:
                # test-contract: seam the child store fails like the hard-linked incident session.
                broken.setattr(child_store, "_commit_storage_command", fail_storage)
                # Base closed the child store under the running child and timed out its delivery.
                with pytest.raises((SessionError, RuntimeError)) as closing:
                    await await_or_fail(loop.close(), timeout=_CLOSE_BOUND_SECONDS, what="close stops the child")
                joined = watcher.done()
                release.set()
                outcome, = await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
            assert "session store is closed" not in str(outcome), "child outcome ran after its store closed"
            assert joined, "close released the child store with the child still running"
            assert isinstance(closing.value, SessionError), closing.value
            assert failed, "suspension did not read the explicit finish state"
            # A failed suspension read stops the child in memory; it stays resumable.
            assert not store.agent_completion_notifications_by_child()
            if failure == "first-read":
                assert outcome is None
                lifecycle, _ = read_child_lifecycle(store, Path(store.agent_children()[run_id]["child_session_path"]))
                assert isinstance(lifecycle, LoadedAgentLifecycle)
                assert lifecycle.value["state"] == "suspended"
        finally:
            release.set()
            if watcher is not None:
                await asyncio.wait_for(asyncio.gather(watcher, return_exceptions=True), 10)
            await await_or_fail(loop.close(), what="retry close after the failed suspension")


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["before-notice", "after-notice"])
async def test_recovery_preserves_activated_episode_across_notice_interruption(tmp_path, monkeypatch, boundary):
    from zeta.core.store._async_writes import _AppendChildRecoveredCommand

    def backend(loop, model, **kwargs):
        assert model in (None, "gpt-5.6-sol")
        return loop.backend, None

    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", backend)
    running = asyncio.Event()
    keep_running = asyncio.Event()
    prompts = []

    async def consume(child, prompt, **kwargs):
        prompts.append(prompt)
        running.set()
        await await_or_fail(keep_running.wait(), what="active child waits for shutdown")

    monkeypatch.setattr(runner, "consume_child", consume)
    monkeypatch.setattr(
        run_consumer, "consume_run", lambda _consume, child, prompt, **kw: consume(child, prompt, **kw)
    )
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        loop = _loop(store)
        session_id = store.session_id
        try:
            run_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn child")
            await await_or_fail(running.wait(), what="original child executed")
        finally:
            await await_or_fail(loop.close(), what="suspend child")
        marker = store.agent_children()[run_id]
        assert marker["resume"]["account_pins"] == "selected"

    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        original = store._commit_storage_command

        async def interrupt_notice(command):
            if isinstance(command, _AppendChildRecoveredCommand):
                # test-contract: seam force interruption after runtime installation.
                assert loop._background_owner.owns_running(run_id)
                if boundary == "after-notice":
                    await original(command)
                raise InterruptedError("interrupted at recovery notice")
            return await original(command)

        try:
            with monkeypatch.context() as crash:
                # test-contract: seam interrupt the two durable notice boundaries.
                crash.setattr(store, "_commit_storage_command", interrupt_notice)
                with pytest.raises(InterruptedError, match="interrupted at recovery notice"):
                    await await_or_fail(activate_agent_children(loop), what="force crash boundary")
            assert prompts == ["work"]
            assert not store.agent_completion_notifications_by_child()
        finally:
            await await_or_fail(loop.close(), what="release failed reconstruction")

    running.clear()
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        try:
            await await_or_fail(activate_agent_children(loop), what="retry reconstruction")
            await await_or_fail(running.wait(), what="recovered child executed")
            assert len(prompts) == 2
            assert "suspended" in prompts[-1]
            assert store.agent_children()[run_id]["child_session_path"] == marker["child_session_path"]
            notices = [row for row in store.agent_notifications(pending_only=False) if row.data.get("kind") == "child_recovered"]
            assert [row.data["logical_id"] for row in notices] == [
                f"child-recovered:{run_id}:1", f"child-recovered:{run_id}:2",
            ]
            assert not store.agent_completion_notifications_by_child()
            status, = _read_agent_status(store, requested_handle=run_id)
            assert status["state"] == "running"
            for notice in notices:
                assert render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notice.data)) is None
                row, = _history_entry_rows(notice, {}, fidelity=True)
                assert row["notification"]["logical_id"] == notice.data["logical_id"]
                assert "recovered" in row["content"][0]["text"]
        finally:
            await await_or_fail(loop.close(), what="close recovered runtime")


@pytest.mark.asyncio
async def test_spawned_marker_is_born_with_account_pins_and_recovery_restores_them(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from zeta.core.store._async_writes import (
        _RegisterAgentChildCommand,
        _SelectChildAccountsCommand,
    )

    pins = {"codex": "codex:saved"}
    calls = []

    class Accounts:
        def child_snapshot(self, provider, model=None, *, spread=False):
            calls.append(("snapshot", provider))
            return SimpleNamespace(
                snapshot=lambda: dict(pins), backend_kwargs=lambda provider, model=None: {},
                spawn_hold_refusal=lambda provider: None,
            )

        def restore_child_snapshot(self, provider, saved):
            calls.append(("restore", provider, saved))
            return SimpleNamespace(snapshot=lambda: dict(saved), backend_kwargs=lambda provider, model=None: {})

    running = asyncio.Event()

    async def consume(*args, **kwargs):
        running.set()
        await await_or_fail(asyncio.Event().wait(), timeout=60, what="child runs until shutdown")

    monkeypatch.setattr(runner, "consume_child", consume)
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda loop, model, **kwargs: (loop.backend, None))
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        loop = _loop(store)
        loop.account_context = Accounts()
        session_id = store.session_id
        commit = store._commit_storage_command
        commands = []

        async def recording_commit(command):
            commands.append(type(command))
            if isinstance(command, _RegisterAgentChildCommand):
                # Pins are taken before the one marker write, not selected after it.
                assert calls == [("snapshot", "codex")]
            return await commit(command)

        # test-contract: seam record which marker writes the real spawn commits.
        monkeypatch.setattr(store, "_commit_storage_command", recording_commit)
        try:
            run_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="spawn child")
            await await_or_fail(running.wait(), what="original child executed")
        finally:
            await await_or_fail(loop.close(), what="suspend child")
        assert _RegisterAgentChildCommand in commands
        assert _SelectChildAccountsCommand not in commands
        descriptor = store.agent_children()[run_id]["resume"]
        assert (descriptor["account_pins"], descriptor["selected_accounts"]) == ("selected", pins)

    running.clear()
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        loop.account_context = Accounts()
        try:
            await await_or_fail(activate_agent_children(loop), what="recover born-selected child")
            await await_or_fail(running.wait(), what="recovered child executed")
            assert calls[1:] == [("restore", "codex", pins)]
            descriptor = store.agent_children()[run_id]["resume"]
            assert (descriptor["account_pins"], descriptor["selected_accounts"]) == ("selected", pins)
        finally:
            await await_or_fail(loop.close(), what="close recovered runtime")


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["pending", "selected", "unavailable", "busy", "auxiliary-missing", "active-missing"])
async def test_resume_reconstructs_saved_model_accounts_and_lifetime_budget(tmp_path, monkeypatch, phase):
    from types import SimpleNamespace

    from zeta.accounts import AccountCredentialLockTimeoutError
    from zeta.accounts.session import SessionAccountContext
    from zeta.accounts.store import AccountStore
    from zeta.agent.presets import GENERAL_PRESET
    from zeta.agent.resume_descriptor import preset_snapshot
    from zeta.core.session_metadata import SessionMetadata
    from zeta.protocol.types import ToolCall

    accounts = {"codex": "codex:saved"}
    restarts = []
    entered = asyncio.Event()
    release = asyncio.Event()
    provider = "ollama" if phase == "auxiliary-missing" else "codex"
    model = "qwen3:4b" if provider == "ollama" else "gpt-5.6-luna"

    class Accounts:
        def child_snapshot(self, provider):
            restarts.append(("select", provider))
            return SimpleNamespace(snapshot=lambda: accounts)

        def restore_child_snapshot(self, provider, pins):
            restarts.append(("restore", provider, pins))
            return SimpleNamespace(snapshot=lambda: pins, backend_kwargs=lambda provider, model=None: {})

    def resolve(loop, requested, *, pinned_context):
        assert requested == model
        assert pinned_context.snapshot() == ({} if phase == "auxiliary-missing" else accounts)
        if phase == "unavailable":
            return None, "model unavailable"
        return loop.backend, None

    async def consume(child, prompt, **kwargs):
        control = child.child_turn_control
        restarts.append(("execute", control.used, control.limit, prompt))
        entered.set()
        await await_or_fail(release.wait(), what="release resumed child")

    if phase == "busy":
        class LockedCredentials:
            def read(self):
                raise AccountCredentialLockTimeoutError()

        backend = _ObservedBackend([], lambda _: None)
        backend.model = model
        monkeypatch.setattr("zeta.agent.child_context.credential_store", lambda *a, **kw: LockedCredentials())
        monkeypatch.setattr("zeta.agent.child_context.build_backend", lambda *a, **kw: (backend, model))
    else:
        monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", resolve)
    monkeypatch.setattr(runner, "consume_child", consume)
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        session_id = store.session_id
        run_id = f"{session_id}:1"
        with ConversationStore(store.session_dir / "agents", session_id="1") as child:
            child.start_agent_lifecycle(model="offline", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1, agent_type="general", description="saved work")
            path = child.session_dir
        store.register_agent_child(
            ToolCall("saved-call", "agent", {"model": model, "max_turns": 4}),
            child_session_path=str(path), child_instance_id=run_id, description="saved work",
            background=True, agent_type="general", turns_used=3,
            resume={
                "preset": preset_snapshot(GENERAL_PRESET), "requested_model": model,
                "model": model, "provider": provider, "requested_max_turns": 4,
                "effective_max_turns": 4, "depth": 1, "cwd": str(tmp_path),
                "description": "saved work", "background": True, "follow_up": False,
                "explicit_finish": False, "account_pins": "pending" if phase == "pending" else "selected",
                "selected_accounts": {} if phase == "pending" else accounts,
            },
        )

    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        loop.backend.provider = provider
        date = "2026-11-08T00:00:00+00:00"
        metadata = SessionMetadata(1, session_id, date, date, provider, model, str(tmp_path), 8, 200_000)
        loop.account_context = (
            SessionAccountContext(tmp_path, AccountStore(tmp_path / "accounts-home"), None, metadata)
            if phase in {"auxiliary-missing", "active-missing"} else Accounts()
        )
        try:
            before, _ = read_child_lifecycle(store, path)
            assert isinstance(before, LoadedAgentLifecycle)
            assert before.value["state"] == "suspended"
            await await_or_fail(activate_agent_children(loop), what="resume saved descriptor")
            if phase not in {"auxiliary-missing", "active-missing"}:
                assert restarts.pop(0) == (("select", "codex") if phase == "pending" else ("restore", "codex", accounts))
            descriptor = store.agent_children()[run_id]["resume"]
            assert (descriptor["account_pins"], descriptor["selected_accounts"]) == ("selected", accounts)
            if phase in {"unavailable", "active-missing", "busy"}:
                blocked, _ = read_child_lifecycle(store, path)
                assert isinstance(blocked, LoadedAgentLifecycle)
                assert blocked.value["state"] == "suspended"
                expected = (
                    "credentials are busy; reopen the parent session to retry recovery"
                    if phase == "busy" else "saved model or account is unavailable"
                )
                assert blocked.value.get("recovery_blocked") == expected
                assert not entered.is_set()
                assert not store.agent_notifications(pending_only=False)
            else:
                resumed, _ = read_child_lifecycle(store, path)
                assert isinstance(resumed, LoadedAgentLifecycle)
                assert "recovery_blocked" not in resumed.value
                await await_or_fail(entered.wait(), what="resumed child executes")
                assert restarts[0][:3] == ("execute", 3, 4)
                assert "parent crashed" in restarts[0][3]
        finally:
            await await_or_fail(loop.close(), what="close reconstructed runtime")
            release.set()


class _ObservedBackend(FakeBackend):
    """Scripted backend that reports each provider call index before it streams."""

    def __init__(self, turns, on_call):
        super().__init__(turns)
        self.model, self.provider = "gpt-5.6-sol", "codex"
        self._on_call = on_call

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self._on_call(len(self.calls))
        async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event


@pytest.mark.asyncio
async def test_recovered_child_finishes_after_first_turn_goes_idle(tmp_path, monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def park_child(*args, **kwargs):
        entered.set()
        await await_or_fail(release.wait(), what="original child stays active until shutdown")

    preset = AgentPreset(name="explicit-test", preamble="", selection_guidance="test only", tool_names=None,
                         accepts_follow_ups=True, explicit_finish=True)
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store, monkeypatch.context() as initial:
        session_id = store.session_id
        loop = _loop(store)
        loop.tool_registry.agent_catalog = AgentCatalog((preset,))
        loop.explicit_finish = True
        initial.setattr(run_consumer, "consume_run", park_child)
        try:
            run_id = await await_or_fail(
                runner.spawn_child(loop, agent_type=preset.name, task="work", cwd=None), what="spawn child",
            )
            await await_or_fail(entered.wait(), what="original child is active")
        finally:
            try:
                await await_or_fail(loop.close(), what="suspend original child")
            finally:
                release.set()

    backend = _ObservedBackend([
        ScriptedTurn([TextContent("work is ready")]),
        ScriptedTurn(tool_calls=[ToolCall("finish-1", "finish", {"status": "done", "summary": "work complete"})]),
    ], lambda index: None)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (backend, None))
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        loop.explicit_finish = True
        try:
            await await_or_fail(activate_agent_children(loop), what="recover child")
            await await_or_fail(loop._background_owner.wait(), what="recovered child completes")
            first_messages = backend.calls[0][0]
            assert any(message.metadata.get("zeta_event") == "child_recovery" for message in first_messages)
            receipt = store.agent_completion_notifications_by_child()[run_id]
            assert receipt.data["status"] == "completed", receipt.data["text"]
            second_messages = backend.calls[1][0]
            assert any(message.metadata.get("zeta_event") == "agent_finish_reminder" for message in second_messages)
        finally:
            await await_or_fail(loop.close(), what="close resumed parent")


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_mode", ["normal-exit", "crash"])
async def test_recovered_child_stats_cover_every_episode(tmp_path, monkeypatch, exit_mode):
    clock, pid = [1000.0], [1]
    _fake_clock_and_pid(monkeypatch, clock, pid)
    (tmp_path / "note.txt").write_text("note\n")
    read = ScriptedTurn(tool_calls=[ToolCall("read-1", "read", {"path": str(tmp_path / "note.txt")})])
    blocked = asyncio.Event()
    first = _ObservedBackend([read, ScriptedTurn([TextContent("never")], delay=60)],
                             lambda index: (clock.__setitem__(0, clock[0] + (30.0, 20.0)[index]), index == 1 and blocked.set()))
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        session_id = store.session_id
        loop = AgentLoop(first, store, skill_catalog=SkillCatalog.empty())
        try:
            run_id = await await_or_fail(
                runner.spawn_child(loop, agent_type="general", task="work", cwd=None),
                what="spawn child",
            )
            await await_or_fail(blocked.wait(), what="first episode used a tool and is blocked")
            clock[0] += 50.0
            if exit_mode == "crash":
                # A copy taken mid-run is what a killed process leaves on disk.
                shutil.copytree(root, tmp_path / "crashed")
        finally:
            await await_or_fail(loop.close(), what="close first parent")
    if exit_mode == "crash":
        # Markers hold absolute child paths, so the crash image replaces the original tree.
        shutil.rmtree(root)
        shutil.move(tmp_path / "crashed", root)

    pid[0] = 2
    second = _ObservedBackend([
        ScriptedTurn(tool_calls=[ToolCall("read-2", "read", {"path": str(tmp_path / "note.txt")})]),
        ScriptedTurn([TextContent("done")]),
    ], lambda index: clock.__setitem__(0, clock[0] + 10.0))
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (second, None))
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        try:
            await await_or_fail(activate_agent_children(loop), what="recover child")
            await await_or_fail(loop._background_owner.wait(), what="recovered child completes")
            receipt = store.agent_completion_notifications_by_child()[run_id]
            lifecycle, _ = read_child_lifecycle(store, Path(receipt.data["child_session_path"]))
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            value = lifecycle.value
            # Episode 1 runs 30 s + 20 s before the restart, then 50 s more; episode 2 runs 20 s.
            # A crash keeps episode 1 up to its last durable progress (30 s) and loses the tail.
            seconds = 120.0 if exit_mode == "normal-exit" else 50.0
            stats = receipt.data["stats"]
            assert (value["state"], value["tool_calls"], value["turns_used"]) == ("completed", 2, 3), value
            assert (stats["tool_calls"], stats["turns_used"]) == (2, 3), receipt.data
            # test-contract: latency the reported child duration is the contract, read from an injected clock
            assert (value["elapsed"], stats["elapsed"]) == (seconds, seconds), "elapsed must cover every episode"
            assert f"3 turns · {seconds:.1f}s · 2 tool calls" in receipt.data["text"], receipt.data["text"]
        finally:
            await await_or_fail(loop.close(), what="close resumed parent")


@pytest.mark.asyncio
@pytest.mark.parametrize("epoch", [5, 12])
async def test_crashed_parent_below_recovery_epoch_cancels_running_child(tmp_path, monkeypatch, epoch):
    # Pin the home manifest before first open so the observed epoch is exact.
    (tmp_path / "storage-format.json").write_text(json.dumps({"writer_epoch": epoch}) + "\n")
    running = asyncio.Event()
    first = _ObservedBackend([ScriptedTurn([TextContent("never")], delay=60)], lambda index: running.set())
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        session_id = store.session_id
        assert (store._storage_lease.observed_epoch, store.child_recovery_enabled) == (epoch, False)
        loop = AgentLoop(first, store, skill_catalog=SkillCatalog.empty())
        try:
            run_id = await await_or_fail(
                runner.spawn_child(loop, agent_type="general", task="work", cwd=None),
                what="spawn child",
            )
            await await_or_fail(running.wait(), what="background child is mid-turn")
            assert not _progress_savers(), "below the recovery epoch a running child saves no progress"
            # A copy taken mid-run is what a killed process leaves on disk.
            shutil.copytree(root, tmp_path / "crashed")
        finally:
            await await_or_fail(loop.close(), what="close first parent")
    shutil.rmtree(root)
    shutil.move(tmp_path / "crashed", root)

    dispatched = []
    resolve = lambda *a, **kw: dispatched.append(a) or (FakeBackend([]), None)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", resolve)
    monkeypatch.setattr(runner, "resolve_child_backend", resolve)
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        try:
            await await_or_fail(loop.activate(), what="resume parent")
            await await_or_fail(loop._background_owner.wait(), what="no recovered child left running")
            assert dispatched == [], "a home below the recovery epoch must not re-dispatch the child"
            receipt = store.agent_completion_notifications_by_child()[run_id]
            lifecycle, _ = read_child_lifecycle(store, Path(receipt.data["child_session_path"]))
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            assert (receipt.data["status"], lifecycle.value["state"]) == ("canceled", "canceled"), receipt.data
            assert "session exited" in receipt.data["text"], receipt.data["text"]
            assert len(first.calls) == 1 and store.agent_children() == {}
        finally:
            await await_or_fail(loop.close(), what="close resumed parent")


def _fake_clock_and_pid(monkeypatch, clock, pid):
    class _Os:
        def __getattr__(self, name):
            return getattr(os, name)

        def getpid(self):
            return pid[0]

    # test-contract: seam a fake monotonic clock and a new owner pid per process.
    monkeypatch.setattr(agent_state, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(agent_state, "os", _Os())


def _fast_progress_saves(monkeypatch):
    """Run the progress saver every millisecond; return a waiter for more saver wakeups."""

    ticks = [0, 0, asyncio.Event()]
    live = agent_progress.live_agent_lifecycle

    def counted(path):
        ticks[0] += 1
        if ticks[0] >= ticks[1]:
            ticks[2].set()
        return live(path)

    # test-contract: seam inject the save interval and count saver wakeups (raising=False reaches base's behavior).
    monkeypatch.setattr(turn_limit, "_PROGRESS_SAVE_SECONDS", 0.001, raising=False)
    monkeypatch.setattr(turn_limit, "live_agent_lifecycle", counted, raising=False)

    async def more_ticks(count):
        ticks[1], ticks[2] = ticks[0] + count, asyncio.Event()
        await await_or_fail(ticks[2].wait(), what=f"{count} saver wakeups")

    return more_ticks


def _record_lifecycle_writes(monkeypatch):
    writes = []
    write = ConversationStore._write_agent_lifecycle

    def recorded(self):
        write(self)
        writes.append(self._agent_lifecycle["state"])

    # test-contract: durability count every durable lifecycle write.
    monkeypatch.setattr(ConversationStore, "_write_agent_lifecycle", recorded)
    return writes


def _progress_savers():
    return [task for task in asyncio.all_tasks() if "save_progress_while_running" in repr(task.get_coro())]


def _child_lifecycle_file(store):
    (marker,) = store.agent_children().values()
    return Path(marker["child_session_path"]) / "agent_lifecycle.json"


def _saved_lifecycle(path):
    return json.loads(path.read_text())


async def _saved_progress(path, expected):
    """Wait, best effort, until the running child saved ``(elapsed, tool_calls)`` to disk."""

    def saved():
        value = _saved_lifecycle(path)
        return value["elapsed"], value["tool_calls"]

    # The tool call is counted when the runner consumes its start event, which can trail the
    # bash process start; a save in between has the new elapsed and the old count.
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(10):
            while saved() != expected:
                await asyncio.sleep(0)
    return saved()


async def _wait_for_file(path):
    async with asyncio.timeout(10):
        while not await asyncio.to_thread(path.exists):
            await asyncio.sleep(0)


def _kill_bash(pid_file):
    if pid_file.exists() and pid_file.read_text().strip():
        kill_group_if_present(int(pid_file.read_text()))


@pytest.mark.asyncio
async def test_crash_during_long_tool_call_keeps_saved_progress(tmp_path, monkeypatch):
    clock, pid = [1000.0], [1]
    _fake_clock_and_pid(monkeypatch, clock, pid)
    _fast_progress_saves(monkeypatch)
    writes = _record_lifecycle_writes(monkeypatch)
    pid_file = tmp_path / "bash.pid"
    (tmp_path / "note.txt").write_text("note\n")
    bash = ToolCall("bash-1", "bash", {"command": f"echo $$ > {pid_file}; exec sleep 300", "timeout": 300})
    first = _ObservedBackend([ScriptedTurn(tool_calls=[bash])], lambda index: clock.__setitem__(0, clock[0] + 30.0))
    root = tmp_path / "sessions"
    try:
        with ConversationStore(root, cwd=tmp_path) as store:
            session_id = store.session_id
            loop = AgentLoop(first, store, skill_catalog=SkillCatalog.empty())
            try:
                run_id = await await_or_fail(
                    runner.spawn_child(loop, agent_type="general", task="work", cwd=None),
                    what="spawn child",
                )
                await _wait_for_file(pid_file)
                lifecycle_file = _child_lifecycle_file(store)
                clock[0] += 40.0
                # 30 s model call + 40 s inside the bash call, and the started call counts.
                # Asserted after recovery, so a run without saves reaches the recovered totals first.
                saved_mid_call = await _saved_progress(lifecycle_file, (70.0, 1))
                # A copy taken mid-run is what a killed process leaves on disk.
                shutil.copytree(root, tmp_path / "crashed")
            finally:
                await await_or_fail(loop.close(), what="close first parent")
            assert not _progress_savers(), "shutdown must join the progress saver"
            assert writes[-1] == "suspended", writes
            # test-contract: latency the saved child duration is the contract, read from an injected clock
            assert _saved_lifecycle(lifecycle_file)["elapsed"] == 70.0
    finally:
        _kill_bash(pid_file)
    shutil.rmtree(root)
    shutil.move(tmp_path / "crashed", root)

    pid[0] = 2
    second = _ObservedBackend([
        ScriptedTurn(tool_calls=[ToolCall("read-2", "read", {"path": str(tmp_path / "note.txt")})]),
        ScriptedTurn([TextContent("done")]),
    ], lambda index: clock.__setitem__(0, clock[0] + 10.0))
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (second, None))
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        try:
            await await_or_fail(loop.activate(), what="recover child")
            await await_or_fail(loop._background_owner.wait(), what="recovered child completes")
            receipt = store.agent_completion_notifications_by_child()[run_id]
            lifecycle, _ = read_child_lifecycle(store, Path(receipt.data["child_session_path"]))
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            stats = receipt.data["stats"]
            # Episode 1 saved 70 s and the bash call; episode 2 adds 20 s and the read call.
            # test-contract: latency the reported child duration is the contract, read from an injected clock
            assert (lifecycle.value["elapsed"], stats["elapsed"]) == (90.0, 90.0), "elapsed must keep the long step"
            assert (lifecycle.value["tool_calls"], stats["tool_calls"]) == (2, 2), receipt.data
            assert "90.0s · 2 tool calls" in receipt.data["text"], receipt.data["text"]
            assert saved_mid_call == (70.0, 1), "progress inside a long step must be saved"
        finally:
            await await_or_fail(loop.close(), what="close resumed parent")


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["completed", "idle"])
async def test_progress_saves_stop_when_the_long_step_ends(tmp_path, monkeypatch, ending):
    clock, pid = [1000.0], [1]
    _fake_clock_and_pid(monkeypatch, clock, pid)
    more_ticks = _fast_progress_saves(monkeypatch)
    writes = _record_lifecycle_writes(monkeypatch)
    pid_file, go = tmp_path / "bash.pid", tmp_path / "go"
    command = f"echo $$ > {pid_file}; while [ ! -e {go} ]; do sleep 0.01; done"
    backend = _ObservedBackend(
        [ScriptedTurn(tool_calls=[ToolCall("bash-1", "bash", {"command": command, "timeout": 300})]),
         *[ScriptedTurn([TextContent("done")])] * 2],
        lambda index: clock.__setitem__(0, clock[0] + {0: 30.0, 1: 10.0}.get(index, 0.0)),
    )
    explicit = AgentPreset(name="explicit-test", preamble="", selection_guidance="test only", tool_names=None,
                           accepts_follow_ups=True, explicit_finish=True)
    agent_type, catalog = ("explicit-test", AgentCatalog((explicit,))) if ending == "idle" else ("general", None)
    try:
        with ConversationStore(tmp_path / "sessions", cwd=tmp_path) as store:
            loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), agent_catalog=catalog)
            loop.explicit_finish = ending == "idle"
            try:
                await await_or_fail(
                    runner.spawn_child(loop, agent_type=agent_type, task="work", cwd=None), what="spawn child",
                )
                await _wait_for_file(pid_file)
                lifecycle_file = _child_lifecycle_file(store)
                clock[0] += 40.0
                assert await _saved_progress(lifecycle_file, (70.0, 1)) == (70.0, 1), "progress inside a long step must be saved"
                await asyncio.to_thread(go.touch)
                if ending == "completed":
                    await await_or_fail(loop._background_owner.wait(), what="child completes")
                    assert _saved_lifecycle(lifecycle_file)["state"] == "completed"
                    assert not _progress_savers(), "a finished run must join its progress saver"
                else:
                    # The finish gate nudges an idle explicit-finish child once (turn 3) before it rests.
                    async with asyncio.timeout(10):
                        while (writes[-1], len(backend.calls)) != ("idle", 3):
                            await asyncio.sleep(0)
                    assert len(_progress_savers()) == 1
                    # A save checked just before the child went idle may still land; the saver awaits it before its next tick.
                    await more_ticks(2)
                    saved = len(writes)
                    await more_ticks(20)
                    assert len(writes) == saved, f"an idle child must not write progress: {writes[saved:]}"
                    # test-contract: latency the saved child duration is the contract, read from an injected clock
                    assert _saved_lifecycle(lifecycle_file)["elapsed"] == 80.0
            finally:
                await await_or_fail(loop.close(), what="close parent")
    finally:
        _kill_bash(pid_file)


@pytest.mark.asyncio
async def test_tool_call_counted_while_progress_saves_is_kept(tmp_path, monkeypatch):
    more_ticks = _fast_progress_saves(monkeypatch)
    reached, release = threading.Event(), threading.Event()
    live = agent_state.live_agent_lifecycle

    def held(path):
        value = live(path)
        if threading.current_thread() is not threading.main_thread() and not release.is_set():
            reached.set()
            release.wait(10)
        return value

    # test-contract: seam hold the save's worker thread after it read live progress (the bad order).
    monkeypatch.setattr(agent_state, "live_agent_lifecycle", held)
    with ConversationStore(tmp_path / "child") as store:
        store.start_agent_lifecycle(
            model="offline", handle="child-1", started_at="2026-01-01T00:00:00+00:00", depth=1, agent_type="worker", description="work",
        )
        *_, save_progress = turn_limit.make_child_progress_callbacks(
            loop=None, child_store=store, child_marker_key="child-1", child_tool_call_id="call", recoverable=True,
        )
        saver = asyncio.create_task(save_progress())
        try:
            assert await await_or_fail(asyncio.to_thread(reached.wait, 10), what="a save reads live progress")
            store.update_agent_lifecycle(tool_calls=1)  # the runner counts a tool call while the save runs
            release.set()
            await more_ticks(5)
        finally:
            release.set()
            saver.cancel()
            await await_or_fail(asyncio.gather(saver, return_exceptions=True), what="join the progress saver")
        saved = json.loads(store.agent_lifecycle_path.read_text())
        assert (saved["state"], saved["tool_calls"]) == ("running", 1), "a save must not drop a tool call counted meanwhile"


@pytest.mark.asyncio
async def test_progress_save_queued_behind_a_rest_does_not_write(tmp_path, monkeypatch):
    from zeta.agent.run_consumer import _transition_idle
    from zeta.core.store._async_writes import _ChildActivityCommand

    _fast_progress_saves(monkeypatch)
    writes = _record_lifecycle_writes(monkeypatch)
    with ConversationStore(tmp_path / "child") as store:
        store.start_agent_lifecycle(
            model="offline", handle="child-1", started_at="2026-01-01T00:00:00+00:00", depth=1, agent_type="worker", description="work",
        )
        commit, queued, release, saved = store._commit_storage_command, asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def held(command):
            queued.set()
            await await_or_fail(release.wait(), what="release the held save")
            try:
                return await commit(command)
            finally:
                saved.set()

        # test-contract: seam hold the saver's first save after its running check (the bad order).
        monkeypatch.setattr(store, "_commit_storage_command", held)
        *_, save_progress = turn_limit.make_child_progress_callbacks(
            loop=None, child_store=store, child_marker_key="child-1", child_tool_call_id="call", recoverable=True,
        )
        saver = asyncio.create_task(save_progress())
        try:
            await await_or_fail(queued.wait(), what="the saver submits a save while running")
            # test-contract: seam later saves and the idle transition commit normally.
            monkeypatch.setattr(store, "_commit_storage_command", commit)
            del writes[:]
            _transition_idle(store)  # the child rests while the save waits
            release.set()
            await await_or_fail(saved.wait(), what="the held save lands")
            assert writes == [], f"a progress save queued behind a rest must not write: {writes}"
            # test-contract: seam commit the idle transition the way the run consumer does.
            await await_or_fail(store._commit_storage_command(_ChildActivityCommand(state="idle")), what="commit idle")
        finally:
            release.set()
            saver.cancel()
            await await_or_fail(asyncio.gather(saver, return_exceptions=True), what="join the progress saver")
        saved_lifecycle = json.loads(store.agent_lifecycle_path.read_text())
        assert writes == ["idle"] and saved_lifecycle["idle_since"], "the idle transition writes the rest with idle_since"


@pytest.mark.asyncio
async def test_canceled_progress_save_keeps_tool_call_counted_meanwhile(tmp_path, monkeypatch):
    _fast_progress_saves(monkeypatch)
    reached, release = threading.Event(), threading.Event()
    live = agent_state.live_agent_lifecycle

    def held(path):
        value = live(path)
        if threading.current_thread() is not threading.main_thread() and not release.is_set():
            reached.set()
            release.wait(10)
        return value

    # test-contract: seam hold the save's worker thread after it read live progress (the bad order).
    monkeypatch.setattr(agent_state, "live_agent_lifecycle", held)
    with ConversationStore(tmp_path / "child") as store:
        store.start_agent_lifecycle(
            model="offline", handle="child-1", started_at="2026-01-01T00:00:00+00:00", depth=1, agent_type="worker", description="work",
        )
        *_, save_progress = turn_limit.make_child_progress_callbacks(
            loop=None, child_store=store, child_marker_key="child-1", child_tool_call_id="call", recoverable=True,
        )
        saver = asyncio.create_task(save_progress())
        try:
            assert await await_or_fail(asyncio.to_thread(reached.wait, 10), what="a save reads live progress")
            store.update_agent_lifecycle(tool_calls=1)  # the runner counts a tool call while the save runs
            saver.cancel()  # the run ends while the save is in flight
            await asyncio.sleep(0)
            release.set()
            await await_or_fail(asyncio.gather(saver, return_exceptions=True), what="join the progress saver")
        finally:
            release.set()
            saver.cancel()
            await await_or_fail(asyncio.gather(saver, return_exceptions=True), what="join the progress saver")
        assert saver.cancelled()
        current = agent_progress.live_agent_lifecycle(store.agent_lifecycle_path)
        assert current["tool_calls"] == 1, "a canceled save must not leave its older snapshot published"


@pytest.mark.asyncio
async def test_failed_progress_save_logs_and_next_interval_saves(tmp_path, monkeypatch, caplog):
    _fast_progress_saves(monkeypatch)
    with ConversationStore(tmp_path / "child") as store:
        store.start_agent_lifecycle(
            model="offline", handle="child-1", started_at="2026-01-01T00:00:00+00:00", depth=1, agent_type="worker", description="work",
        )
        commit, saved = store._commit_storage_command, asyncio.Event()
        calls = []

        async def flaky(command):
            calls.append(command)
            if len(calls) == 1:
                raise OSError("disk full")
            result = await commit(command)
            saved.set()
            return result

        # test-contract: seam fail the first progress save, then save normally.
        monkeypatch.setattr(store, "_commit_storage_command", flaky)
        *_, save_progress = turn_limit.make_child_progress_callbacks(
            loop=None, child_store=store, child_marker_key="child-1", child_tool_call_id="call", recoverable=True,
        )
        saver = asyncio.create_task(save_progress())
        try:
            with caplog.at_level("WARNING", logger="zeta.agent.turn_limit"):
                await await_or_fail(saved.wait(), what="a later interval saves after a failed save")
        finally:
            saver.cancel()
            await await_or_fail(asyncio.gather(saver, return_exceptions=True), what="join the progress saver")
        (record,) = [r for r in caplog.records if r.name == "zeta.agent.turn_limit"]
        assert record.levelname == "WARNING" and "disk full" in str(record.exc_info[1]), record


@pytest.mark.asyncio
async def test_crash_after_index_reservation_leaves_an_empty_slot_nothing_lists(tmp_path, monkeypatch):
    from zeta.core.child_runs import (
        child_run_rows,
        read_agent_status,
        read_child_run_metadata,
    )
    from zeta.tui.cards.agent_sync import agent_child_paths

    running = asyncio.Event()

    async def consume(*args, **kwargs):
        running.set()
        await await_or_fail(asyncio.Event().wait(), timeout=60, what="child runs until shutdown")

    monkeypatch.setattr(runner, "consume_child", consume)
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda loop, model, **kwargs: (loop.backend, None))
    real_store = runner.ConversationStore

    def crash_once(*args, **kwargs):
        # The index is reserved; the process dies before the child store or marker exists.
        monkeypatch.setattr(runner, "ConversationStore", real_store)
        raise OSError("crashed after reserving the child index")

    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        loop = _loop(store)
        session_id = store.session_id
        monkeypatch.setattr(runner, "ConversationStore", crash_once)
        try:
            with pytest.raises(OSError, match="crashed after reserving"):
                await await_or_fail(runner.spawn_child(loop, agent_type="general", task="lost", cwd=None), what="crashed spawn")
            assert sorted(p.name for p in (store.session_dir / "agents").iterdir()) == ["1"]
            assert list((store.session_dir / "agents" / "1").iterdir()) == []
            run_id = await await_or_fail(runner.spawn_child(loop, agent_type="general", task="work", cwd=None), what="next spawn")
            assert run_id == f"{session_id}:2"
            await await_or_fail(running.wait(), what="child executed")
        finally:
            await await_or_fail(loop.close(), what="suspend child")

    running.clear()
    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        try:
            await await_or_fail(activate_agent_children(loop), what="recover with an empty slot")
            await await_or_fail(running.wait(), what="recovered child executed")
            assert list(store.agent_children()) == [run_id]
            assert [row["handle"] for row in read_agent_status(store)] == [run_id]
            assert [row["run_id"] for row in child_run_rows(store)] == [run_id]
            assert sorted(
                (item[0], item[1] is not None)
                for item in read_child_run_metadata(store.directory_fd, store.session_dir, session_id)
            ) == [(f"{session_id}:1", False), (run_id, True)]
            assert agent_child_paths(store.session_dir, None) == (store.session_dir / "agents" / "2",)
            assert list((store.session_dir / "agents" / "1").iterdir()) == []
            assert store.allocate_agent_index() == 3
        finally:
            await await_or_fail(loop.close(), what="close recovered runtime")


_TREE_KINDS = ("foreground", "background", "finished background")


def _crashed_child(parent, session_id, run_id, kind, depth, tmp_path):
    """Write the marker and lifecycle a crash leaves for one running child."""
    from zeta.agent.presets import GENERAL_PRESET
    from zeta.agent.resume_descriptor import preset_snapshot

    child = ConversationStore(parent.session_dir / "agents", session_id=session_id)
    child.start_agent_lifecycle(
        model="gpt-5.6-sol", handle=run_id, started_at="2026-12-08T00:00:00+00:00",
        depth=depth, agent_type="general", description=run_id,
    )
    if kind == "finished background":
        child.finish_agent_lifecycle("completed", final_result="finished before the crash")
    background = kind != "foreground"
    parent.register_agent_child(
        ToolCall(f"call-{run_id}", "agent", {"prompt": run_id}),
        child_session_path=str(child.session_dir), child_instance_id=run_id, description=run_id,
        background=background, agent_type="general",
        resume={
            "preset": preset_snapshot(GENERAL_PRESET), "requested_model": "gpt-5.6-sol",
            "model": "gpt-5.6-sol", "provider": "codex", "requested_max_turns": None,
            "effective_max_turns": None, "depth": depth, "cwd": str(tmp_path),
            "description": run_id, "background": True, "follow_up": False,
            "explicit_finish": False, "account_pins": "selected", "selected_accounts": {},
        } if background else None,
    )
    return child


@pytest.mark.asyncio
@pytest.mark.parametrize("child_kind", _TREE_KINDS)
@pytest.mark.parametrize("parent_kind", ("root", *_TREE_KINDS))
async def test_restart_decides_every_child_of_a_crashed_tree(tmp_path, monkeypatch, parent_kind, child_kind):
    """After a crash, every child in the tree resumes or ends, its parent is told, and no marker is lost."""
    resumed: dict[str, str] = {}
    expected: set[str] = set()
    entered = asyncio.Event()

    async def consume(child, prompt, **kwargs):
        resumed[child.agent_instance_id] = prompt
        if set(resumed) == expected:
            entered.set()
        await await_or_fail(asyncio.Event().wait(), timeout=60, what="resumed child runs until shutdown")

    monkeypatch.setattr(runner, "consume_child", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda loop, model, **kw: (loop.backend, None))
    root = tmp_path / "sessions"
    with ConversationStore(root, cwd=tmp_path) as store:
        session_id = store.session_id
        parent_id = f"{session_id}:1"
        parent = store
        if parent_kind != "root":
            parent = _crashed_child(store, "1", parent_id, parent_kind, 1, tmp_path)
        child_id = f"{parent_id}:1" if parent_kind != "root" else parent_id
        child = _crashed_child(parent, "1", child_id, child_kind, 2 if parent_kind != "root" else 1, tmp_path)
        child_path = child.session_dir
        child.close()
        if parent is not store:
            parent.close()

    with ConversationStore(root, session_id=session_id, cwd=tmp_path) as store:
        loop = _loop(store)
        nodes = {child_id: child_kind} if parent_kind == "root" else {parent_id: parent_kind, child_id: child_kind}
        expected.update(run_id for run_id, kind in nodes.items() if kind == "background")
        try:
            await await_or_fail(activate_agent_children(loop), what="restart recovery")
            # Every resumable node resumes with the crash prompt: under its parent
            # when the parent resumes too, else re-homed to the root.
            assert set(loop._background_owner.active_instance_ids) == expected
            if expected:
                await await_or_fail(entered.wait(), what="resumed children execute")
            assert set(resumed) == expected
            assert all("parent crashed" in prompt for prompt in resumed.values())
            parent_resumes = parent_kind == "background"
            child_rehomed = child_kind == "background" and parent_kind != "root" and not parent_resumes
            root_markers = {run_id for run_id in expected if run_id == parent_id or child_rehomed}
            # The resident root store shows only the live markers (no ghost after recovery).
            assert set(store.agent_children()) == root_markers
            lifecycle, _ = read_child_lifecycle(store, child_path)
            assert isinstance(lifecycle, LoadedAgentLifecycle)
            if child_kind == "background":
                assert lifecycle.value["finished_at"] is None
                if parent_resumes:
                    with ConversationStore(root.parent / root.name / session_id / "agents", session_id="1", _must_exist=True) as reread:
                        assert set(reread.agent_children()) == {child_id}
            else:
                # A child that cannot resume ends, and its parent gets the notice.
                assert lifecycle.value["finished_at"] is not None, lifecycle.value
                owner = store if parent_kind == "root" else ConversationStore(
                    root / session_id / "agents", session_id="1", _must_exist=True,
                )
                try:
                    assert child_id not in owner.agent_children()
                    if child_kind == "foreground":
                        assert owner.tool_result(f"call-{child_id}") is not None
                    else:
                        assert child_id in store.agent_completion_notifications_by_child() or (
                            child_id in owner.agent_completion_notifications_by_child()
                        )
                finally:
                    if owner is not store:
                        owner.close()
            running = loop._background_owner.active_instance_ids
            for row in _read_agent_status(store, running_handles=running):
                assert row["state"] != "lost", row
        finally:
            await await_or_fail(loop.close(), what="close recovered runtime")


def _turn_callbacks_store(tmp_path, *, max_turns=None, lifecycle=True):
    from tests.test_session_state_marker_writes import _resume

    root = tmp_path / "sessions"
    store = ConversationStore(root, cwd=tmp_path)
    run_id = f"{store.session_id}:1"
    child = ConversationStore(store.session_dir / "agents", session_id="1")
    if lifecycle:
        child.start_agent_lifecycle(
            model="offline", handle=run_id, started_at="2026-11-08T00:00:00+00:00", depth=1,
            agent_type="general", description="saved work",
        )
    store.register_agent_child(
        ToolCall("saved-call", "agent", {"max_turns": max_turns}),
        child_session_path=str(child.session_dir), child_instance_id=run_id, description="saved work",
        background=True, agent_type="general",
        resume={**_resume(str(tmp_path)), "requested_max_turns": max_turns, "effective_max_turns": max_turns},
    )
    # test-contract: seam the parent loop's three fields the turn callbacks read.
    loop = SimpleNamespace(
        _agent_child_turns={}, store=store,
        _background_owner=SimpleNamespace(parent_store=lambda key, default: default),
    )
    update_turns, *_ = turn_limit.make_child_progress_callbacks(
        loop=loop, child_store=child, child_marker_key=run_id, child_tool_call_id="saved-call", recoverable=True,
    )
    return store, child, run_id, update_turns


async def _five_turns(store, child, update_turns):
    state_path = store.session_dir / "session_state.json"
    before = (state_path.read_bytes(), state_path.stat().st_mtime_ns)
    for turns in range(1, 6):
        await await_or_fail(update_turns(turns), what=f"persist turn {turns}")
    assert (state_path.read_bytes(), state_path.stat().st_mtime_ns) == before, (
        "a recoverable child's turn must not rewrite the parent's session_state.json"
    )
    assert json.loads(child.agent_lifecycle_path.read_text())["turns_used"] == 5


@pytest.mark.asyncio
async def test_recoverable_child_turns_write_only_the_child_lifecycle(tmp_path):
    store, child, run_id, update_turns = _turn_callbacks_store(tmp_path)
    try:
        await _five_turns(store, child, update_turns)
        assert store.agent_children()[run_id]["turns_used"] == 5, "the parent marker holds the count in memory"
    finally:
        child.close()
        store.close()


@pytest.mark.asyncio
async def test_memory_child_turns_ride_the_next_parent_publish(tmp_path):
    store, child, run_id, update_turns = _turn_callbacks_store(tmp_path)
    try:
        await _five_turns(store, child, update_turns)
        store.register_agent_child(
            ToolCall("other-call", "agent", {}), child_session_path=str(store.session_dir / "agents" / "2"),
            description="other", child_instance_id=f"{store.session_id}:2",
        )
        with ConversationStore(tmp_path / "sessions", session_id=store.session_id, cwd=tmp_path) as reopened:
            assert reopened.agent_children()[run_id]["turns_used"] == 5
    finally:
        child.close()
        store.close()


@pytest.mark.asyncio
async def test_child_turn_writes_the_parent_marker_when_the_lifecycle_write_is_skipped(tmp_path):
    store, child, run_id, update_turns = _turn_callbacks_store(tmp_path, lifecycle=False)
    try:
        def stored_turns():
            state = json.loads((store.session_dir / "session_state.json").read_text())
            return state["agent_children"][run_id]["turns_used"]

        await await_or_fail(update_turns(3), what="persist turn 3")
        assert stored_turns() == 3, "with no lifecycle to hold it, the turn count goes to the parent file"
        await await_or_fail(update_turns(2), what="persist a lower count")
        assert stored_turns() == 3, "a lower count never lowers the stored marker"
    finally:
        child.close()
        store.close()


@pytest.mark.asyncio
async def test_crash_after_lifecycle_only_turns_keeps_the_turn_budget(tmp_path, monkeypatch):
    controls = []
    entered, release = asyncio.Event(), asyncio.Event()

    class Accounts:
        def restore_child_snapshot(self, provider, pins):
            return SimpleNamespace(snapshot=lambda: pins, backend_kwargs=lambda provider, model=None: {})

        def child_snapshot(self, provider):
            return SimpleNamespace(snapshot=dict)

    async def consume(child, prompt, **kwargs):
        controls.append(child.child_turn_control)
        entered.set()
        await await_or_fail(release.wait(), what="release resumed child")

    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda loop, requested, *, pinned_context: (loop.backend, None))
    monkeypatch.setattr(runner, "consume_child", consume)
    store, child, run_id, update_turns = _turn_callbacks_store(tmp_path, max_turns=6)
    session_id = store.session_id
    try:
        await _five_turns(store, child, update_turns)
    finally:
        # A crash: no finish and no further parent publish.
        child.close()
        store.close()
    with ConversationStore(tmp_path / "sessions", session_id=session_id, cwd=tmp_path) as reopened:
        assert reopened.agent_children()[run_id]["turns_used"] == 0, "the parent file kept the registration count"
        loop = _loop(reopened)
        loop.account_context = Accounts()
        try:
            await await_or_fail(activate_agent_children(loop), what="resume the crashed child")
            await await_or_fail(entered.wait(), what="resumed child executes")
            control = controls[0]
            assert (control.used, control.limit) == (5, 6), "recovery restores the lifecycle's turn count"
            control.begin_completion()
            assert control.finish_completion() is True, "one more completion exhausts the budget"
        finally:
            release.set()
            await await_or_fail(loop.close(), what="close recovered runtime")
