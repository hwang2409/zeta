"""Original child recovery through TUI activation and serve cold resume."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from contextlib import AsyncExitStack, ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts.session import SessionAccountContext
from zeta.accounts.store import AccountStore
from zeta.acp._child import _ExternalChild
from zeta.agent import run_consumer, runner
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.child_context import resolve_child_backend
from zeta.agent.child_run_owner import ChildControlError
from zeta.agent.pending_delivery import NotificationInput, StepDeliveryFlow
from zeta.agent.recovery_lease import activate_agent_children
from zeta.agent.source_recovery import SourceRecovery
from zeta.config.settings import ResolvedConfig
from zeta.core.project_context import ProjectContext
from zeta.core.session import SessionManager
from zeta.core.session_execution import SessionOwnedError, session_owner
from zeta.core.session_links import ChildLineagePublisher
from zeta.core.session_tree_budget import SessionTreeBudget
from zeta.core.store import ConversationStore
from zeta.durable_roles.records import RoleError
from zeta.durable_roles.source_execution import SourceExecution
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import ToolCall
from zeta.runtime import compose_runtime
from zeta.runtime.loop import AgentLoop
from zeta.runtime.prompt import RuntimePrompt
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog, discover_session_agents
from zeta.tools.registry import ToolRegistry
from zeta.tui.app import TUIApp
from zeta.tui.loop_errors import start_prompt_during_activation

pytest_plugins = ("tests.support.socket_fixtures",)
pytestmark = [pytest.mark.platform, pytest.mark.asyncio]


def _backend():
    backend = FakeBackend([])
    backend.model = "gpt-5.6-sol"
    backend.provider = "codex"
    return backend


def _create(manager, scope, project):
    return manager.create(provider="codex", model="gpt-5.6-sol", cwd=scope, project_id=project)


@pytest.mark.parametrize("surface", ["tui", "serve"])
async def test_original_sources_recover_same_leaf_once_on_frontend_activation(tmp_path, monkeypatch, surface):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    project_registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", "recovery", str(home))).project_id
    active = asyncio.Queue()
    held = asyncio.Event()

    async def consume(_consume, child, prompt, **kwargs):
        active.put_nowait((child, prompt))
        await await_or_fail(held.wait(), what="child waits for shutdown")

    # test-contract: seam use an offline backend and hold only child provider work.
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (_backend(), None))
    sources = []
    original = {}
    registries = []
    denied = None
    async with AsyncExitStack() as frontend:
        stores = frontend.enter_context(ExitStack())
        for index in range(2):
            opened = await asyncio.to_thread(_create, manager, home, project)
            with opened.store as store:
                loop = AgentLoop(_backend(), store, skill_catalog=SkillCatalog.empty())
                try:
                    run = await await_or_fail(
                        runner.spawn_child(loop, agent_type="general", task="same child name", cwd=None),
                        what="create original child",
                    )
                    await await_or_fail(active.get(), what="original child dispatched")
                    if index == 0:
                        denied = await await_or_fail(
                            runner.spawn_child(loop, agent_type="general", task="out of scope", cwd=None),
                            what="create another original child",
                        )
                        await await_or_fail(active.get(), what="uncovered child originally dispatched")
                finally:
                    await await_or_fail(loop.close(), what="suspend original tree")
                original[run] = store.agent_children()[run]["child_session_path"]
            root = opened.metadata.session_id
            store = stores.enter_context(await asyncio.to_thread(
                ConversationStore, home / "sessions", session_id=root,
                _must_exist=True, _child_source=True, _owner_surface="recovery",
            ))
            permit = lambda root_id, ref, *, anchor=root, allowed=run: (
                root_id == anchor and (ref is None or ref.item_id == allowed)
            )
            tree = BackgroundAgentOwner(store)
            budget = SessionTreeBudget(home, root, store.execution_lease.epoch)
            lineage = ChildLineagePublisher(project_registry, store.session_dir, store._storage_lease)
            source = await asyncio.to_thread(
                SourceExecution, home=home, project_id=project, root_id=root, store=store, owner=tree,
                account_context=None, tree_budget=budget, lineage_publisher=lineage, permit=permit,
            )
            registry = ToolRegistry(
                cwd=home, session_store=store, project_id=project, skill_catalog=SkillCatalog.empty(),
            )
            registries.append(registry)
            sources.append(SourceRecovery(
                source, registry, permit, token_budget=8192, retained_tail=8, max_agent_depth=2,
                stall_notice_minutes=0, child_prompt=RuntimePrompt("child-only policy", {}),
            ))
            with pytest.raises(SessionOwnedError), await asyncio.to_thread(
                ConversationStore, home / "sessions", session_id=root, _must_exist=True,
            ):
                pytest.fail("an ordinary writer joined a private source lease")
        successor = await asyncio.to_thread(_create, manager, home, project)
        root_id = successor.metadata.session_id
        successor.store.close()
        app = server = client = None
        composed = []

        def compose(**kwargs):
            pair = compose_runtime(**kwargs, child_recovery_sources=tuple(sources))
            composed.append(pair.loop)
            return pair

        try:
            if surface == "tui":
                opened = await asyncio.to_thread(manager.open, root_id)
                stores.enter_context(opened.store)
                pair = await asyncio.to_thread(
                    compose, home=home, cwd=home, manager=manager,
                    config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
                    provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
                    backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
                    opened=opened, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
                    agent_catalog=AgentCatalog.empty(),
                )
                app = TUIApp(pair.loop, provider="codex", model="gpt-5.6-sol", zeta_home=home)
                await frontend.enter_async_context(owned_app(app))
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="activate TUI composition")
            else:
                # test-contract: seam install the authorized contexts at real serve composition.
                monkeypatch.setattr("zeta.server.runtime.compose_runtime", compose)
                server = replay_server(home, "unix", lambda *a: (_backend(), "gpt-5.6-sol"))
                await server.start()
                client = await connect_replay(server, "unix")
                await negotiate(client)
                resumed = await client.request(2, "resume", {"session_id": root_id})
                assert "error" not in resumed, resumed
            parent, = composed
            children = [await await_or_fail(active.get(), what="recover original child") for _ in range(2)]
            assert {child.agent_instance_id for child, _ in children} == set(original)
            assert {Path(path).name for path in original.values()} == {"1"}
            for child, prompt in children:
                run = child.agent_instance_id
                assert str(child.store.session_dir) == original[run]
                assert "Execution was suspended" in prompt
                owned = next(ctx.source for ctx in sources if ctx.source.root_id == run.split(":")[0])
                assert child._background_owner is owned.owner
                assert await child.prepare_session_tree_budget() is owned.tree_budget
                assert child._child_lineage_publisher is owned.lineage_publisher
                assert session_owner(child.store.directory_fd)[0] == surface
                assert denied not in owned.owner.active_instance_ids
            await activate_agent_children(parent)
            assert active.empty()
            assert parent.store.agent_children() == {}
            assert parent.store.agent_notifications() == []
            for ctx in sources:
                assert ctx.source.owner.conversation_channel.has_delivery_flow(None)
                assert ctx._step_delivery is not None
                assert ctx._step_delivery.store is ctx.store
                assert ctx._step_delivery._wake_sink is None
                notices = [row for row in ctx.store.agent_notifications(pending_only=False)
                           if row.data.get("kind") == "child_recovered"]
                assert len(notices) == 1
                if denied in ctx.store.agent_children():
                    marker = ctx.store.agent_children()[denied]
                    assert Path(marker["child_session_path"]).name == "2"
        finally:
            if client is not None:
                await client.close()
            if server is not None:
                await server.close()
            if app is not None:
                await frontend.aclose()
            held.set()
            for registry in registries:
                await registry.close()
        assert all(not ctx.source.owner.running for ctx in sources)
        assert all(not ctx.source.owner.conversation_channel.has_delivery_flow(None) for ctx in sources)


def _acp_fixture() -> Path:
    return Path(__file__).parent / "fixtures" / "acp_agent.py"


def _write_acp_config(home: Path, command: str, args: list[str]) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "acp.json"
    path.write_text(json.dumps({"agents": {"agy": {"command": command, "args": args}}}), encoding="utf-8")
    return path


def _write_agy_profile(home: Path) -> None:
    profiles = home / "agents"
    profiles.mkdir(parents=True, exist_ok=True)
    (profiles / "agy-fixture.md").write_text(
        "---\nname: agy-fixture\ndescription: offline external profile\nharness: agy\n"
        "accepts_follow_ups: true\n---\nOffline fixture.\n",
        encoding="utf-8",
    )


async def _spawn_and_suspend_external_child(home: Path, manager: SessionManager, project: str):
    _write_agy_profile(home)
    _write_acp_config(home, sys.executable, [str(_acp_fixture()), "fixture-cycle"])
    catalog = await asyncio.to_thread(discover_session_agents, home=home, project_dir=home)
    opened = await asyncio.to_thread(_create, manager, home, project)
    with opened.store as store:
        loop = AgentLoop(
            _backend(), store, skill_catalog=SkillCatalog.empty(), agent_catalog=catalog,
            live_config_home=home, live_config_project_dir=home,
        )
        try:
            args = {
                "preset": "agy-fixture", "prompt": "offline start", "description": "offline start",
                "cwd": str(home), "background": True, "model": "gemini-4-neon-high",
            }
            call = ToolCall("agy-start", "agent", args)
            receipt = await await_or_fail(
                runner.run_agent_tool(
                    loop, call, args, runner.ToolAbortSignal(), None, runner.validated_tool_result, str,
                ),
                what="start original external child",
            )
            run_id = receipt.get("structuredContent", {}).get("child_instance_id")
            assert run_id
            folder = store.session_dir / "agents" / run_id.split(":")[-1]
            log = folder / "conversation.jsonl"
            async with asyncio.timeout(hang_guard(10)):
                while not log.exists() or len(log.read_bytes().splitlines()) < 3:
                    await asyncio.sleep(0.01)  # test-contract: latency poll the durable fake ACP turn
        finally:
            await await_or_fail(loop.close(), what="suspend original external tree")
    return opened.metadata, run_id


async def _open_source_recovery(
    stores: ExitStack, home: Path, project_registry: ProjectRegistry, project: str, root: str,
    *, allowed: set[str] | None = None, permit=None, account_context: SessionAccountContext | None = None,
    with_budget: bool = True,
) -> tuple[SourceRecovery, ToolRegistry]:
    store = stores.enter_context(await asyncio.to_thread(
        ConversationStore, home / "sessions", session_id=root,
        _must_exist=True, _child_source=True, _owner_surface="recovery",
    ))
    if permit is None:
        permit = lambda root_id, ref, *, anchor=root, ok=allowed: (
            root_id == anchor and (ref is None or ok is None or ref.item_id in ok)
        )
    tree = BackgroundAgentOwner(store)
    budget = SessionTreeBudget(home, root, store.execution_lease.epoch) if with_budget else None
    lineage = ChildLineagePublisher(project_registry, store.session_dir, store._storage_lease)
    source = await asyncio.to_thread(
        SourceExecution, home=home, project_id=project, root_id=root, store=store, owner=tree,
        account_context=account_context, tree_budget=budget, lineage_publisher=lineage, permit=permit,
    )
    registry = ToolRegistry(
        cwd=home, session_store=store, project_id=project, skill_catalog=SkillCatalog.empty(),
        account_context=account_context,
    )
    return SourceRecovery(
        source, registry, permit, token_budget=8192, retained_tail=8, max_agent_depth=2,
        stall_notice_minutes=0, child_prompt=RuntimePrompt("child-only policy", {}),
    ), registry


async def test_original_source_acp_recovery_uses_authorized_source_home_not_env_home(tmp_path, monkeypatch):
    source_home = tmp_path / "source-home"
    successor_env_home = tmp_path / "successor-env-home"
    monkeypatch.setenv("ZETA_HOME", str(source_home))
    initialize_storage_home(source_home)
    manager = await asyncio.to_thread(SessionManager, source_home)
    project_registry = await asyncio.to_thread(ProjectRegistry, source_home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", "acp", str(source_home))).project_id

    original_meta, run_id = await _spawn_and_suspend_external_child(source_home, manager, project)
    _write_acp_config(source_home, sys.executable, [str(_acp_fixture()), "recover-load"])
    _write_acp_config(successor_env_home, "/nonexistent/successor-acp", [])
    # Point process env home away from source_home; ACP recovery must use source_home.
    monkeypatch.setenv("ZETA_HOME", str(successor_env_home))

    async with AsyncExitStack() as stack:
        stores = stack.enter_context(ExitStack())
        account_context = SessionAccountContext(source_home, AccountStore(source_home), None, original_meta)
        source_ctx, registry = await _open_source_recovery(
            stores, source_home, project_registry, project, original_meta.session_id,
            allowed={run_id}, account_context=account_context, with_budget=False,
        )
        successor = await asyncio.to_thread(_create, manager, source_home, project)
        stores.enter_context(successor.store)
        pair = await asyncio.to_thread(
            compose_runtime, home=source_home, cwd=source_home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=(source_ctx,),
        )
        try:
            await await_or_fail(pair.loop.activate(), what="activate original ACP child recovery")
            assert run_id in source_ctx.source.owner.active_instance_ids
            recovered_child = source_ctx.source.owner.loop_for_run(run_id)
            assert recovered_child is not None
            # External children must never inherit zeta's SessionAccountContext across scope.
            assert recovered_child.account_context is None
            assert recovered_child.tool_registry.account_context is None
        finally:
            await await_or_fail(pair.loop.close(), what="close successor after ACP recovery")
            await registry.close()
        assert not source_ctx.source.owner.running


async def test_original_source_acp_recovery_refuses_env_fallback_and_revoked_permit(tmp_path, monkeypatch):
    source_home = tmp_path / "source-home"
    successor_env_home = tmp_path / "successor-env-home"
    monkeypatch.setenv("ZETA_HOME", str(source_home))
    initialize_storage_home(source_home)
    manager = await asyncio.to_thread(SessionManager, source_home)
    project_registry = await asyncio.to_thread(ProjectRegistry, source_home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", "acp-closed", str(source_home))).project_id

    meta_no_cfg, run_no_cfg = await _spawn_and_suspend_external_child(source_home, manager, project)
    meta_revoked, run_revoked = await _spawn_and_suspend_external_child(source_home, manager, project)
    # Remove source acp.json while ZETA_HOME has a working config: must fail closed without fallback.
    (source_home / "acp.json").unlink()
    _write_acp_config(successor_env_home, sys.executable, [str(_acp_fixture()), "recover-load"])
    monkeypatch.setenv("ZETA_HOME", str(successor_env_home))

    async with AsyncExitStack() as stack:
        stores = stack.enter_context(ExitStack())
        source_ctx, registry = await _open_source_recovery(
            stores, source_home, project_registry, project, meta_no_cfg.session_id,
            allowed={run_no_cfg}, with_budget=False,
        )
        successor = await asyncio.to_thread(_create, manager, source_home, project)
        stores.enter_context(successor.store)
        pair = await asyncio.to_thread(
            compose_runtime, home=source_home, cwd=source_home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=(source_ctx,),
        )
        try:
            with pytest.raises(ChildControlError) as exc_info:
                await _ExternalChild.select(source_ctx, "agy", background=True, selected_model=None)
            assert exc_info.value.code == "state_unavailable"
            assert "not enabled in home acp.json" in (exc_info.value.detail or "")
            await await_or_fail(pair.loop.activate(), what="activate without source acp.json")
            assert run_no_cfg not in source_ctx.source.owner.active_instance_ids
            assert run_no_cfg not in source_ctx.store.agent_children()
            channel = source_ctx.source.owner.conversation_channel
            assert channel.has_delivery_flow(None)
            assert source_ctx._step_delivery is not None
            assert source_ctx._step_delivery.store is source_ctx.store
            assert source_ctx._step_delivery._wake_sink is None
            assert successor.store.agent_notifications(pending_only=False) == []
            assert successor.store.agent_children() == {}
            notices = [
                row for row in source_ctx.store.agent_notifications(pending_only=False)
                if row.data.get("kind") == "agent_completion"
                and row.data.get("child_instance_id") == run_no_cfg
            ]
            assert len(notices) == 1
            assert "external_session_nonrecoverable" in str(notices[0].data.get("text", ""))
            # Durable dedup through the installed flow must not duplicate the terminal receipt.
            deduped = await channel.produce_to(
                None,
                NotificationInput("child_completion", dict(notices[0].data), dedupe_key=run_no_cfg),
            )
            assert deduped.changed is False
            await activate_agent_children(pair.loop)
            assert len([
                row for row in source_ctx.store.agent_notifications(pending_only=False)
                if row.data.get("kind") == "agent_completion"
                and row.data.get("child_instance_id") == run_no_cfg
            ]) == 1
        finally:
            await await_or_fail(pair.loop.close(), what="close no-config successor")
            await registry.close()
        assert not source_ctx.source.owner.conversation_channel.has_delivery_flow(None)
        assert source_ctx.store._durable_writer is None

        # Close and reopen from disk to confirm terminal refusal durability and duplicate-free replay.
        stores.close()
        reopen_stores = stack.enter_context(ExitStack())
        reopened_ctx, reopened_registry = await _open_source_recovery(
            reopen_stores, source_home, project_registry, project, meta_no_cfg.session_id,
            allowed={run_no_cfg}, with_budget=False,
        )
        reopened_successor = await asyncio.to_thread(_create, manager, source_home, project)
        reopen_stores.enter_context(reopened_successor.store)
        replay_pair = await asyncio.to_thread(
            compose_runtime, home=source_home, cwd=source_home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor-replay", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=reopened_successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=(reopened_ctx,),
        )
        try:
            assert run_no_cfg not in reopened_ctx.store.agent_children()
            await await_or_fail(replay_pair.loop.activate(), what="replay activation after durable refusal")
            assert run_no_cfg not in reopened_ctx.source.owner.active_instance_ids
            assert reopened_successor.store.agent_notifications(pending_only=False) == []
            replayed_notices = [
                row for row in reopened_ctx.store.agent_notifications(pending_only=False)
                if row.data.get("kind") == "agent_completion"
                and row.data.get("child_instance_id") == run_no_cfg
            ]
            assert len(replayed_notices) == 1
            assert "external_session_nonrecoverable" in str(replayed_notices[0].data.get("text", ""))
        finally:
            await await_or_fail(replay_pair.loop.close(), what="close replay successor")
            await reopened_registry.close()
        assert not reopened_ctx.source.owner.conversation_channel.has_delivery_flow(None)

        # Revoked permit must raise RoleError before reading acp.json and never terminate the child.
        _write_acp_config(source_home, sys.executable, [str(_acp_fixture()), "recover-load"])
        authorized = [True]

        def revocable_permit(root_id, ref):
            return authorized[0] and root_id == meta_revoked.session_id and (ref is None or ref.item_id == run_revoked)

        revoked_ctx, revoked_registry = await _open_source_recovery(
            reopen_stores, source_home, project_registry, project, meta_revoked.session_id,
            permit=revocable_permit, with_budget=False,
        )
        try:
            authorized[0] = False
            with pytest.raises(RoleError):
                await _ExternalChild.select(revoked_ctx, "agy", background=True, selected_model=None)
            assert run_revoked in revoked_ctx.store.agent_children()
        finally:
            await revoked_registry.close()


async def test_recovered_original_child_keeps_source_config_and_account_bounds(tmp_path, monkeypatch):
    source_home = tmp_path / "source-home"
    successor_env_home = tmp_path / "successor-env-home"
    monkeypatch.setenv("ZETA_HOME", str(source_home))
    initialize_storage_home(source_home)
    manager = await asyncio.to_thread(SessionManager, source_home)
    project_registry = await asyncio.to_thread(ProjectRegistry, source_home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", "nested", str(source_home))).project_id

    active = asyncio.Queue()
    held = asyncio.Event()

    async def consume(_consume, child, prompt, **kwargs):
        active.put_nowait(child)
        await await_or_fail(held.wait(), what="recovered native child waits")

    # test-contract: seam hold provider work and supply an offline backend only for initial native recovery.
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (_backend(), None))

    opened = await asyncio.to_thread(_create, manager, source_home, project)
    with opened.store as store:
        loop = AgentLoop(_backend(), store, skill_catalog=SkillCatalog.empty())
        try:
            run_id = await await_or_fail(
                runner.spawn_child(loop, agent_type="general", task="nested parent", cwd=None),
                what="spawn native original child",
            )
            await await_or_fail(active.get(), what="native child dispatched")
        finally:
            await await_or_fail(loop.close(), what="suspend native original child")

    _write_acp_config(source_home, "/source-only/agy", ["--source"])
    _write_acp_config(successor_env_home, "/env-only/agy", ["--env"])
    monkeypatch.setenv("ZETA_HOME", str(successor_env_home))

    async with AsyncExitStack() as stack:
        stores = stack.enter_context(ExitStack())
        authorized = [True]

        def revocable_permit(root_id, ref):
            return authorized[0] and root_id == opened.metadata.session_id and (ref is None or ref.item_id == run_id)

        source_ctx, registry = await _open_source_recovery(
            stores, source_home, project_registry, project, opened.metadata.session_id,
            permit=revocable_permit,
        )
        successor = await asyncio.to_thread(_create, manager, source_home, project)
        stores.enter_context(successor.store)
        pair = await asyncio.to_thread(
            compose_runtime, home=source_home, cwd=source_home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=(source_ctx,),
        )
        try:
            await await_or_fail(pair.loop.activate(), what="activate native child under source recovery")
            recovered_child = await await_or_fail(active.get(), what="get recovered native child")

            selected = await _ExternalChild.select(recovered_child, "agy", background=True, selected_model=None)
            assert selected.config.command == "/source-only/agy"
            assert selected.config.args == ("--source",)

            # Missing original account context must fail closed rather than falling back to env_home().
            backend, error = resolve_child_backend(recovered_child, "claude-sonnet-4-6")
            assert backend is None
            assert isinstance(error, str) and "original account authority required" in error

            # A foreign account context from another root/scope must be rejected.
            wrong_context = SessionAccountContext(
                source_home, AccountStore(source_home), None, successor.metadata,
            )
            with pytest.raises(RoleError):
                resolve_child_backend(recovered_child, "claude-sonnet-4-6", pinned_context=wrong_context)

            # Once authorization is revoked, neither ACP selection nor backend resolution may proceed.
            authorized[0] = False
            with pytest.raises(RoleError):
                await _ExternalChild.select(recovered_child, "agy", background=True, selected_model=None)
            with pytest.raises(RoleError):
                resolve_child_backend(recovered_child, "claude-sonnet-4-6")
        finally:
            held.set()
            await await_or_fail(pair.loop.close(), what="close successor after nested checks")
            await registry.close()


@pytest.mark.parametrize("stage", ["watches_error", "compaction_error", "watches_cancel", "compaction_cancel"])
async def test_early_close_failure_or_cancellation_still_joins_original_source_leases(tmp_path, monkeypatch, stage):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    project_registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", "close", str(home))).project_id

    active = asyncio.Queue()
    held = asyncio.Event()
    release = asyncio.Event()
    closing = None

    async def consume(_consume, child, prompt, **kwargs):
        active.put_nowait(child)
        await await_or_fail(held.wait(), what="child waits for shutdown")

    # test-contract: seam use an offline backend and hold only child provider work.
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (_backend(), None))

    opened = await asyncio.to_thread(_create, manager, home, project)
    with opened.store as store:
        loop = AgentLoop(_backend(), store, skill_catalog=SkillCatalog.empty())
        try:
            run_id = await await_or_fail(
                runner.spawn_child(loop, agent_type="general", task="lease holder", cwd=None),
                what="create original child",
            )
            await await_or_fail(active.get(), what="original child dispatched")
        finally:
            await await_or_fail(loop.close(), what="suspend original child")
        child_path = Path(store.agent_children()[run_id]["child_session_path"])

    async with AsyncExitStack() as stack:
        stores = stack.enter_context(ExitStack())
        source_ctx, registry = await _open_source_recovery(
            stores, home, project_registry, project, opened.metadata.session_id,
            allowed={run_id},
        )
        successor = await asyncio.to_thread(_create, manager, home, project)
        stores.enter_context(successor.store)
        pair = await asyncio.to_thread(
            compose_runtime, home=home, cwd=home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=(source_ctx,),
        )
        try:
            await await_or_fail(pair.loop.activate(), what="activate successor for close test")
            await await_or_fail(active.get(), what="original child recovered and running")
            assert source_ctx.source.owner.running
            # Prove the recovered child's store lease is actively held before close.
            with pytest.raises(SessionOwnedError), await asyncio.to_thread(
                ConversationStore, child_path.parent, session_id=child_path.name, _must_exist=True,
            ):
                pytest.fail("child store lease was not held before close")

            entered = asyncio.Event()

            async def fail_watch():
                raise RuntimeError("watch close boom")

            async def fail_compaction():
                raise RuntimeError("compaction close boom")

            async def block_close():
                entered.set()
                await await_or_fail(release.wait(), what="release gated shutdown")

            if stage == "watches_error":
                pair.loop._runtime_watches = SimpleNamespace(close=fail_watch)
                with pytest.raises(RuntimeError, match="watch close boom"):
                    await await_or_fail(pair.loop.close(), what="close with failing watches")
                assert pair.loop.idle_compaction._closed is True
            elif stage == "compaction_error":
                # test-contract: seam inject an early compaction close failure.
                monkeypatch.setattr(pair.loop.idle_compaction, "close", fail_compaction)
                with pytest.raises(RuntimeError, match="compaction close boom"):
                    await await_or_fail(pair.loop.close(), what="close with failing compaction")
            elif stage == "watches_cancel":
                pair.loop._runtime_watches = SimpleNamespace(close=block_close)
                closing = asyncio.create_task(pair.loop.close())
                await await_or_fail(entered.wait(), what="enter watches close")
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(closing, what="join cancelled watches close")
            else:
                # test-contract: seam pause compaction close to deliver cancellation before finally.
                monkeypatch.setattr(pair.loop.idle_compaction, "close", block_close)
                closing = asyncio.create_task(pair.loop.close())
                await await_or_fail(entered.wait(), what="enter compaction close")
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(closing, what="join cancelled compaction close")

            assert not source_ctx.source.owner.running
            assert not source_ctx.source.owner.conversation_channel.has_delivery_flow(None)
            assert source_ctx.store._durable_writer is None
            # The child store lease must be released so a subsequent open succeeds cleanly.
            with await asyncio.to_thread(
                ConversationStore, child_path.parent, session_id=child_path.name, _must_exist=True,
            ) as reopened:
                assert reopened.session_dir == child_path
        finally:
            held.set()
            release.set()
            if closing is not None:
                await await_or_fail(asyncio.gather(closing, return_exceptions=True), what="drain shutdown")
            pair.loop._runtime_watches = None
            monkeypatch.undo()
            await await_or_fail(pair.loop.close(), what="idempotent close for owner accounting")
            if source_ctx.source.owner.running:
                await source_ctx.close(pair.loop)
            await registry.close()


@pytest.mark.parametrize("case", [
    "foreign_flow", "flow_init_error", "flow_init_error_then_writer_release_failure",
    "claim_cancel", "claim_cancel_then_rollback_failure", "second_source_failure",
    "claim_cancel_before_warm_error", "claim_warm_error_before_cancel",
])
async def test_source_delivery_registration_cleans_up_on_early_failure_or_cancel(tmp_path, monkeypatch, case):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    project_registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", f"early-{case}", str(home))).project_id

    opened_a = await asyncio.to_thread(_create, manager, home, project)
    opened_a.store.close()
    opened_b = await asyncio.to_thread(_create, manager, home, project)
    opened_b.store.close()
    first_id, second_id = sorted((opened_a.metadata.session_id, opened_b.metadata.session_id))

    async with AsyncExitStack() as stack:
        stores = stack.enter_context(ExitStack())
        ctx_a, reg_a = await _open_source_recovery(
            stores, home, project_registry, project, first_id, with_budget=False,
        )
        registries = [reg_a]
        sources = [ctx_a]
        foreign_flow = None
        if case == "foreign_flow":
            foreign_flow = StepDeliveryFlow(
                ctx_a.store,
                causal_episodes=ctx_a.source.owner.causal_episodes,
                deferred_policies=ctx_a.source.owner.deferred_policies,
            )
            ctx_a.source.owner.conversation_channel.register_delivery_flow(None, foreign_flow)
        elif case == "second_source_failure":
            # Authorize the second root only while constructing SourceExecution, then revoke before claim.
            second_allowed = [True]
            ctx_b, reg_b = await _open_source_recovery(
                stores, home, project_registry, project, second_id,
                permit=lambda _root, _ref: second_allowed[0], with_budget=False,
            )
            second_allowed[0] = False
            registries.append(reg_b)
            sources.append(ctx_b)

        successor = await asyncio.to_thread(_create, manager, home, project)
        stores.enter_context(successor.store)
        pair = await asyncio.to_thread(
            compose_runtime, home=home, cwd=home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=tuple(sources),
        )
        try:
            if case == "foreign_flow":
                with pytest.raises(RoleError, match="already has a root delivery flow"):
                    await await_or_fail(pair.loop.activate(), what="refuse second root delivery owner")
                # Must refuse without overwriting or removing the pre-existing owner.
                assert ctx_a.source.owner.conversation_channel._delivery_targets[None].flow is foreign_flow
            elif case in {"flow_init_error", "flow_init_error_then_writer_release_failure"}:
                async def fail_warm():
                    raise OSError("writer warm boom")

                # test-contract: seam inject a durable writer warm failure before registration.
                monkeypatch.setattr(ctx_a.store, "warm_step_delivery_writer", fail_warm)
                if case == "flow_init_error_then_writer_release_failure":
                    real_release = ctx_a.store.release_durable_writer

                    def fail_release():
                        real_release()
                        raise RuntimeError("writer release boom")

                    # test-contract: seam fail the actual writer release after initialization fails.
                    monkeypatch.setattr(ctx_a.store, "release_durable_writer", fail_release)
                with pytest.raises(OSError, match="writer warm boom") as exc_info:
                    await await_or_fail(pair.loop.activate(), what="fail during delivery writer warm")
                if case == "flow_init_error_then_writer_release_failure":
                    assert any("writer release boom" in note for note in getattr(exc_info.value, "__notes__", ()))
                assert not ctx_a.source.owner.conversation_channel.has_delivery_flow(None)
                assert ctx_a.store._durable_writer is None
            elif case in {"claim_cancel_before_warm_error", "claim_warm_error_before_cancel"}:
                entered = asyncio.Event()
                release = asyncio.Event()
                error = OSError("writer warm boom")
                payload = "cancel source claim during warm failure"
                failure_first = case == "claim_warm_error_before_cancel"
                real_release = ctx_a.store.release_durable_writer

                async def fail_warm():
                    entered.set()
                    await asyncio.wait_for(release.wait(), hang_guard(10))
                    if failure_first:
                        # The nested failure is recorded inline, before this callback runs.
                        asyncio.get_running_loop().call_soon(activating.cancel, payload)
                    raise error

                def fail_release():
                    real_release()
                    raise RuntimeError("writer release boom")

                # test-contract: seam fail inside claim's nested installation cleanup.
                monkeypatch.setattr(ctx_a.store, "warm_step_delivery_writer", fail_warm)
                monkeypatch.setattr(ctx_a.store, "release_durable_writer", fail_release)
                activating = asyncio.create_task(pair.loop.activate())
                try:
                    await await_or_fail(entered.wait(), what="enter source claim warm")
                    # Wake the already-waiting worker before the cancelled waiter.
                    release.set()
                    if not failure_first:
                        assert activating.cancel(payload)
                    with pytest.raises((OSError, asyncio.CancelledError)) as exc_info:
                        await await_or_fail(activating, what="join source claim with warm failure and cancel")
                    primary = exc_info.value
                    if failure_first:
                        assert primary is error
                    else:
                        assert isinstance(primary, asyncio.CancelledError), "cancel request preceded nested warm failure"
                        assert primary.args == (payload,)
                    notes = "\n".join(primary.__notes__)
                    assert (payload if failure_first else "writer warm boom") in notes
                    assert "writer release boom" in notes
                finally:
                    release.set()
                    await await_or_fail(asyncio.gather(activating, return_exceptions=True), what="drain activation")
                    monkeypatch.setattr(ctx_a.store, "release_durable_writer", real_release)
                assert not ctx_a.source.owner.conversation_channel.has_delivery_flow(None)
                assert ctx_a.store._durable_writer is None
            elif case in {"claim_cancel", "claim_cancel_then_rollback_failure"}:
                entered = asyncio.Event()
                release = asyncio.Event()
                real_warm = ctx_a.store.warm_step_delivery_writer

                async def slow_warm():
                    entered.set()
                    await await_or_fail(release.wait(), what="release source writer warm")
                    await real_warm()

                # test-contract: seam pause writer warm to cancel activation during claim.
                monkeypatch.setattr(ctx_a.store, "warm_step_delivery_writer", slow_warm)
                if case == "claim_cancel_then_rollback_failure":
                    channel = ctx_a.source.owner.conversation_channel
                    real_unregister = channel.unregister_delivery_flow

                    async def fail_unregister(*args, **kwargs):
                        await real_unregister(*args, **kwargs)
                        raise RuntimeError("claim rollback boom")

                    # test-contract: seam fail flow unregister after doing the real rollback work.
                    monkeypatch.setattr(channel, "unregister_delivery_flow", fail_unregister)
                activating = asyncio.create_task(pair.loop.activate())
                try:
                    await await_or_fail(entered.wait(), what="enter source claim warm")
                    activating.cancel("cancel source claim")
                    release.set()
                    with pytest.raises(asyncio.CancelledError, match="cancel source claim") as exc_info:
                        await await_or_fail(activating, what="join cancelled activation")
                    if case == "claim_cancel_then_rollback_failure":
                        assert any("claim rollback boom" in note for note in getattr(exc_info.value, "__notes__", ()))
                finally:
                    release.set()
                    await await_or_fail(asyncio.gather(activating, return_exceptions=True), what="drain activation")
                assert not ctx_a.source.owner.conversation_channel.has_delivery_flow(None)
                assert ctx_a.store._durable_writer is None
            else:
                with pytest.raises(RoleError):
                    await await_or_fail(pair.loop.activate(), what="fail on second unauthorized source")
                assert ctx_a.is_claimed_by(pair.loop)
                assert ctx_a._closed
                assert not ctx_a.source.owner.conversation_channel.has_delivery_flow(None)
                assert ctx_a.store._durable_writer is None
                assert not sources[1].source.owner.conversation_channel.has_delivery_flow(None)
        finally:
            monkeypatch.undo()
            await await_or_fail(pair.loop.close(), what="close successor after early failure")
            if foreign_flow is not None:
                await ctx_a.source.owner.conversation_channel.unregister_delivery_flow(None, flow=foreign_flow)
            for registry in registries:
                await registry.close()


@pytest.mark.platform
@pytest.mark.parametrize("phase", ["checking_ownership", "admitted_to_produce"])
async def test_source_delivery_registration_cannot_outlive_source_lease(tmp_path, monkeypatch, phase):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    project_registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", "lease-end", str(home))).project_id

    opened = await asyncio.to_thread(_create, manager, home, project)
    opened.store.close()

    async with AsyncExitStack() as stack:
        stores = stack.enter_context(ExitStack())
        source_ctx, registry = await _open_source_recovery(
            stores, home, project_registry, project, opened.metadata.session_id, with_budget=False,
        )
        successor = await asyncio.to_thread(_create, manager, home, project)
        stores.enter_context(successor.store)
        pair = await asyncio.to_thread(
            compose_runtime, home=home, cwd=home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=(source_ctx,),
        )
        try:
            channel = source_ctx.source.owner.conversation_channel
            item = NotificationInput(
                "child_completion",
                ConversationStore._agent_notification_data(
                    f"{opened.metadata.session_id}:1",
                    child_session_path=str(source_ctx.store.session_dir / "agents" / "1"),
                    description="during source close",
                    status="error",
                    text="must not land",
                    stats=None,
                    killed_task_ids=None,
                    killed_task_count=None,
                    killed_task_ids_truncated=False,
                ),
                dedupe_key=f"{opened.metadata.session_id}:1",
            )
            frontend = asyncio.get_running_loop()
            frontend_thread = threading.get_ident()
            entered = asyncio.Event()
            release = threading.Event()
            fence_threads = []
            armed = False
            real_fence = SourceExecution.assert_owned

            def gated_fence(source):
                if armed and source is source_ctx.source:
                    fence_threads.append(threading.get_ident())
                    frontend.call_soon_threadsafe(entered.set)
                    # Do not deadlock even on the incorrect implementation.
                    if threading.get_ident() != frontend_thread:
                        assert release.wait(hang_guard(20)), "source fence release timed out"
                real_fence(source)

            produce_release = asyncio.Event()
            real_commit = source_ctx.store.commit_delivery_input

            async def gated_commit(*args, **kwargs):
                entered.set()
                await await_or_fail(produce_release.wait(), what="release source delivery commit")
                return await real_commit(*args, **kwargs)

            if phase == "checking_ownership":
                # test-contract: seam pause the real ownership check, not the delivery code.
                monkeypatch.setattr(SourceExecution, "assert_owned", gated_fence)
            else:
                # test-contract: seam hold a real admitted delivery before its durable commit.
                monkeypatch.setattr(source_ctx.store, "commit_delivery_input", gated_commit)
            await await_or_fail(pair.loop.activate(), what="activate source before lease close")
            assert channel.has_delivery_flow(None)
            armed = True
            delivering = asyncio.create_task(channel.produce_to(None, item))
            try:
                await await_or_fail(entered.wait(), what="start actual source fence")
                if phase == "checking_ownership":
                    assert frontend_thread not in fence_threads, "source fence ran on the frontend loop"
                assert not delivering.done()
                await await_or_fail(asyncio.to_thread(source_ctx.store.close), what="close source with fence paused")
                assert not channel.has_delivery_flow(None)
                if phase == "checking_ownership":
                    release.set()
                    with pytest.raises(RoleError):
                        await await_or_fail(delivering, what="join stale source delivery")
                else:
                    with pytest.raises(SessionOwnedError), await asyncio.to_thread(
                        ConversationStore, home / "sessions", session_id=opened.metadata.session_id, _must_exist=True,
                    ):
                        pytest.fail("source ownership escaped before the admitted delivery finished")
                    produce_release.set()
                    with pytest.raises(ValueError, match="session store is closed"):
                        await await_or_fail(delivering, what="join admitted delivery after source close")
                with pytest.raises(LookupError):
                    await await_or_fail(channel.produce_to(None, item), what="reject new delivery after source close")
            finally:
                release.set()
                produce_release.set()
                await await_or_fail(asyncio.gather(delivering, return_exceptions=True), what="drain source delivery")
            # The underlying source lease must be free to reopen cleanly.
            with await asyncio.to_thread(
                ConversationStore, home / "sessions", session_id=opened.metadata.session_id, _must_exist=True,
            ) as reopened:
                assert reopened.agent_notifications(pending_only=False) == []
        finally:
            await await_or_fail(pair.loop.close(), what="close successor after lease close")
            await registry.close()


@pytest.mark.parametrize(
    "case",
    [
        "watches_error_and_compaction_error",
        "watches_error_and_source_join_error",
        "watches_cancel_and_compaction_error",
        "cancel_during_source_join_then_join_failure",
        "source_join_failure_before_cancel",
        "compaction_cancel_and_source_join_error",
    ],
)
async def test_close_preserves_first_failure_or_cancel_when_cleanup_also_fails(tmp_path, monkeypatch, case):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    project_registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", f"close-both-{case}", str(home))).project_id

    active = asyncio.Queue()
    held = asyncio.Event()
    release = asyncio.Event()
    closing = None

    async def consume(_consume, child, prompt, **kwargs):
        active.put_nowait(child)
        await await_or_fail(held.wait(), what="child waits for shutdown")

    # test-contract: seam use an offline backend and hold only child provider work.
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (_backend(), None))

    opened = await asyncio.to_thread(_create, manager, home, project)
    with opened.store as store:
        loop = AgentLoop(_backend(), store, skill_catalog=SkillCatalog.empty())
        try:
            run_id = await await_or_fail(
                runner.spawn_child(loop, agent_type="general", task="concurrent close lease", cwd=None),
                what="create original child",
            )
            await await_or_fail(active.get(), what="original child dispatched")
        finally:
            await await_or_fail(loop.close(), what="suspend original child")
        child_path = Path(store.agent_children()[run_id]["child_session_path"])

    async with AsyncExitStack() as stack:
        stores = stack.enter_context(ExitStack())
        source_ctx, registry = await _open_source_recovery(
            stores, home, project_registry, project, opened.metadata.session_id,
            allowed={run_id},
        )
        successor = await asyncio.to_thread(_create, manager, home, project)
        stores.enter_context(successor.store)
        pair = await asyncio.to_thread(
            compose_runtime, home=home, cwd=home, manager=manager,
            config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
            provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("successor", ()),
            backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
            opened=successor, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(), child_recovery_sources=(source_ctx,),
        )
        try:
            await await_or_fail(pair.loop.activate(), what="activate successor for concurrent close failure test")
            await await_or_fail(active.get(), what="original child recovered and running")
            assert source_ctx.source.owner.running
            assert source_ctx.source.owner.conversation_channel.has_delivery_flow(None)

            entered = asyncio.Event()
            real_close_children = source_ctx.source.owner.close_children

            async def fail_watch():
                raise RuntimeError("watch close boom")

            async def fail_compaction():
                raise RuntimeError("compaction close boom")

            async def block_close():
                entered.set()
                await await_or_fail(release.wait(), what="release gated shutdown")

            async def close_children_then_fail():
                await real_close_children()
                raise RuntimeError("source join boom")

            if case == "watches_error_and_compaction_error":
                pair.loop._runtime_watches = SimpleNamespace(close=fail_watch)
                # test-contract: seam inject compaction failure alongside an earlier watch close error.
                monkeypatch.setattr(pair.loop.idle_compaction, "close", fail_compaction)
                with pytest.raises(RuntimeError, match="watch close boom") as exc_info:
                    await await_or_fail(pair.loop.close(), what="close with watch and compaction errors")
                assert any("compaction close boom" in note for note in getattr(exc_info.value, "__notes__", ()))
            elif case == "watches_error_and_source_join_error":
                pair.loop._runtime_watches = SimpleNamespace(close=fail_watch)
                # test-contract: seam inject source-join failure after real child close alongside watch error.
                monkeypatch.setattr(source_ctx.source.owner, "close_children", close_children_then_fail)
                with pytest.raises(RuntimeError, match="watch close boom") as exc_info:
                    await await_or_fail(pair.loop.close(), what="close with watch and source join errors")
                assert any("source join boom" in note for note in getattr(exc_info.value, "__notes__", ()))
            elif case == "watches_cancel_and_compaction_error":
                pair.loop._runtime_watches = SimpleNamespace(close=block_close)
                # test-contract: seam inject compaction failure after an earlier watch close cancellation.
                monkeypatch.setattr(pair.loop.idle_compaction, "close", fail_compaction)
                closing = asyncio.create_task(pair.loop.close())
                await await_or_fail(entered.wait(), what="enter watches close")
                closing.cancel()
                with pytest.raises(asyncio.CancelledError) as exc_info:
                    await await_or_fail(closing, what="join cancelled watches close with failing compaction")
                assert closing.cancelled()
                assert any("compaction close boom" in note for note in getattr(exc_info.value, "__notes__", ()))
            elif case in {"cancel_during_source_join_then_join_failure", "source_join_failure_before_cancel"}:
                error = RuntimeError("source join boom")
                payload = "cancel inherited source join"
                failure_first = case == "source_join_failure_before_cancel"

                async def gated_source_close():
                    await real_close_children()
                    entered.set()
                    await asyncio.wait_for(release.wait(), hang_guard(10))
                    if failure_first:
                        # The nested failure is recorded inline, before this callback runs.
                        asyncio.get_running_loop().call_soon(closing.cancel, payload)
                    raise error

                # test-contract: seam fail after real child close, inside the inherited source join.
                monkeypatch.setattr(source_ctx.source.owner, "close_children", gated_source_close)
                closing = asyncio.create_task(pair.loop.close())
                await await_or_fail(entered.wait(), what="enter inherited source join")
                # Wake the already-waiting worker before the cancelled waiter.
                release.set()
                if not failure_first:
                    assert closing.cancel(payload)
                with pytest.raises((RuntimeError, asyncio.CancelledError)) as exc_info:
                    await await_or_fail(closing, what="join shutdown with source close failure and cancel")
                primary = exc_info.value
                if failure_first:
                    assert primary is error
                else:
                    assert isinstance(primary, asyncio.CancelledError), "cancel request preceded nested source close failure"
                    assert primary.args == (payload,)
                assert any((payload if failure_first else "source join boom") in note for note in primary.__notes__)
            else:
                # test-contract: seam pause compaction close for cancel and inject failing source join cleanup.
                monkeypatch.setattr(pair.loop.idle_compaction, "close", block_close)
                monkeypatch.setattr(source_ctx.source.owner, "close_children", close_children_then_fail)
                closing = asyncio.create_task(pair.loop.close())
                await await_or_fail(entered.wait(), what="enter compaction close")
                closing.cancel()
                with pytest.raises(asyncio.CancelledError) as exc_info:
                    await await_or_fail(closing, what="join cancelled compaction close with failing source join")
                assert closing.cancelled()
                assert any("source join boom" in note for note in getattr(exc_info.value, "__notes__", ()))

            assert not source_ctx.source.owner.running
            assert not source_ctx.source.owner.conversation_channel.has_delivery_flow(None)
            assert source_ctx.store._durable_writer is None
            with await asyncio.to_thread(
                ConversationStore, child_path.parent, session_id=child_path.name, _must_exist=True,
            ) as reopened:
                assert reopened.session_dir == child_path
        finally:
            held.set()
            release.set()
            if closing is not None:
                await await_or_fail(asyncio.gather(closing, return_exceptions=True), what="drain shutdown")
            pair.loop._runtime_watches = None
            monkeypatch.undo()
            await await_or_fail(pair.loop.close(), what="idempotent close for owner accounting")
            if source_ctx.source.owner.running:
                await source_ctx.close(pair.loop)
            await registry.close()
