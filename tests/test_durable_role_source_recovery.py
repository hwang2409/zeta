"""Original child recovery through TUI activation and serve cold resume."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, owned_app
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.storage_homes import initialize_storage_home
from zeta.agent import run_consumer, runner
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.recovery_lease import activate_agent_children
from zeta.agent.source_recovery import SourceRecovery
from zeta.config.settings import ResolvedConfig
from zeta.core.project_context import ProjectContext
from zeta.core.session import SessionManager
from zeta.core.session_execution import SessionOwnedError, session_owner
from zeta.core.session_links import ChildLineagePublisher
from zeta.core.session_tree_budget import SessionTreeBudget
from zeta.core.store import ConversationStore
from zeta.durable_roles.source_execution import SourceExecution
from zeta.project_registry import ProjectRegistry
from zeta.runtime import compose_runtime
from zeta.runtime.loop import AgentLoop
from zeta.runtime.prompt import RuntimePrompt
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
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
