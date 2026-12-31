"""The one resume line a restarted root gets, through the TUI and serve render paths."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
from contextlib import AsyncExitStack, ExitStack
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.storage_homes import initialize_storage_home
from zeta.agent import run_consumer, runner
from zeta.agent.background_owner import BackgroundAgentOwner
from zeta.agent.source_recovery import SourceRecovery
from zeta.config.settings import ResolvedConfig
from zeta.core.project_context import ProjectContext
from zeta.core.session import SessionManager
from zeta.core.session_execution import (
    RESTARTED_SESSION_ENV,
    OwnerHint,
    SessionExecutionLease,
)
from zeta.core.session_links import ChildLineagePublisher
from zeta.core.session_tree_budget import SessionTreeBudget
from zeta.core.store import ConversationStore
from zeta.durable_roles.source_execution import SourceExecution
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEventType,
    TextContent,
)
from zeta.runtime import compose_runtime
from zeta.runtime.loop import AgentLoop
from zeta.runtime.prompt import RuntimePrompt
from zeta.server.event_contract import notification_wire_event
from zeta.session_incarnation import current_owner
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.storage_format import open_writer
from zeta.telemetry import health
from zeta.tools.registry import ToolRegistry
from zeta.tui.app import TUIApp
from zeta.tui.loop_errors import start_prompt_during_activation
from zeta.tui.render import render_event
from zeta.watch.ledger import new_operation_id
from zeta.watch.references import WatchOwner, pending_watches
from zeta.watch.service import WatchAccess, WatchService

pytest_plugins = ("tests.support.socket_fixtures",)
pytestmark = pytest.mark.asyncio
SHA = "0123456789abcdef0123456789abcdef01234567"


def _resume_lines(store) -> list[str]:
    return [
        message.content[0].text for message in branch_messages(store)
        if message.metadata.get("zeta_event") == "session_resumed"
    ]


def _rendered(event) -> str:
    output = StringIO()
    Console(file=output, width=200, color_system=None).print(render_event(event))
    return output.getvalue()


async def _root_with_history(home):
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="gpt-5.6-sol", cwd=home)
    with opened.store as store:
        store.append_message(Message(
            MessageRole.USER, [TextContent("before restart")],
            metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
        ))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("done")]))
    return manager, opened.metadata.session_id


async def _activate(manager, session_id):
    opened = await asyncio.to_thread(manager.open, session_id)
    events = []
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.set_background_event_sink(events.append)
    await await_or_fail(loop.activate(), what="activate resumed root")
    return opened, loop, [event for event in events if event.type is StreamEventType.AGENT_NOTIFICATION]


def _crash_while_owning(home, session_id):
    """Open the root's execution lease and die without closing it, like a killed process."""
    SessionManager(home).open(session_id)
    os._exit(0)


async def _crash_owner(home, session_id):
    proc = multiprocessing.get_context("spawn").Process(target=_crash_while_owning, args=(home, session_id))
    proc.start()
    try:
        await asyncio.to_thread(proc.join, hang_guard())
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
            await asyncio.to_thread(proc.join, hang_guard())
        proc.close()


async def test_quiet_root_reopened_after_a_clean_close_gets_no_resume_line(tmp_path):
    home = tmp_path / "home"
    initialize_storage_home(home)
    manager, session_id = await _root_with_history(home)
    for _ in range(2):
        opened, loop, events = await _activate(manager, session_id)
        try:
            assert events == [] and _resume_lines(opened.store) == []
        finally:
            await loop.close()
            opened.store.close()


@pytest.mark.parametrize(("sha", "label", "cause"), [
    (SHA, SHA[:7], "crash"), (None, "unknown", "crash"), (SHA, SHA[:7], "restart"),
])
async def test_resume_line_once_per_restarted_incarnation(tmp_path, monkeypatch, sha, label, cause):
    home = tmp_path / "home"
    initialize_storage_home(home)
    # test-contract: seam pin the build identity the line reports.
    monkeypatch.setattr(health, "build_identity", lambda: ("0.0", sha))
    manager, session_id = await _root_with_history(home)
    if cause == "crash":
        await _crash_owner(home, session_id)
        # A recovery opener between the crash and the resume hands the unclean end on.
        def recover():
            fd = os.open(home / "sessions" / session_id, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with SessionExecutionLease.recover(fd, session_id=session_id, owner=OwnerHint("recovery")) as lease:
                    assert lease is not None
            finally:
                os.close(fd)

        await asyncio.to_thread(recover)
    else:
        # The re-exec path names the root it resumes.
        monkeypatch.setenv(RESTARTED_SESSION_ENV, session_id)
    expected = f"[zeta] session: resumed on {label}, 0 children re-attached, 0 watches re-armed"

    first, loop, events = await _activate(manager, session_id)
    try:
        event, = events
        assert event.data["kind"] == "harness_notice" and event.data["text"] == expected
        assert notification_wire_event(event.data["kind"], "1.2").value == "sub_agent_receipt"
        assert expected in _rendered(event)
        assert RESTARTED_SESSION_ENV not in os.environ
        # A second runtime on the retained lease is the same incarnation.
        second, other, again = await _activate(manager, session_id)
        try:
            assert second.store.execution_lease.epoch == first.store.execution_lease.epoch
            assert again == []
        finally:
            await other.close()
            second.store.close()
        assert _resume_lines(first.store) == [expected]
    finally:
        await loop.close()
        first.store.close()

    # A clean close ends the restart: the next open of the quiet root is ordinary.
    reopened, loop, events = await _activate(manager, session_id)
    try:
        assert events == [] and _resume_lines(reopened.store) == [expected]
    finally:
        await loop.close()
        reopened.store.close()


async def test_tui_startup_shows_a_stored_resume_line_once(tmp_path, monkeypatch):
    home = tmp_path / "home"
    initialize_storage_home(home)
    # test-contract: seam pin the build identity the line reports.
    monkeypatch.setattr(health, "build_identity", lambda: ("0.0", SHA))
    manager, session_id = await _root_with_history(home)
    # The re-exec path names the root it resumes.
    monkeypatch.setenv(RESTARTED_SESSION_ENV, session_id)
    expected = f"[zeta] session: resumed on {SHA[:7]}, 0 children re-attached, 0 watches re-armed"
    opened = await asyncio.to_thread(manager.open, session_id)
    with opened.store as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        output = StringIO()
        app = TUIApp(
            loop, provider="codex", model="offline", zeta_home=home,
            console=Console(file=output, force_terminal=False, width=200),
        )
        async with owned_app(app):
            # The TUI start order: replay gate, activation, then the history rebuild
            # shows the stored row before the deferred live notice reaches the screen.
            app._begin_startup_replay()
            activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
            await await_or_fail(activation, what="activate restarted root")
            assert await await_or_fail(app._prepare_prompt(resume_ui=False), what="first paint")
            shown = Text.from_ansi(app._transcript.render(200)).plain + "\n" + output.getvalue()
            assert _resume_lines(store) == [expected]
            assert shown.count(expected) == 1, shown


async def test_new_session_gets_no_resume_line(tmp_path):
    home = tmp_path / "home"
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="gpt-5.6-sol", cwd=home)
    events = []
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    loop.set_background_event_sink(events.append)
    try:
        await await_or_fail(loop.activate(), what="activate new root")
        assert events == [] and _resume_lines(opened.store) == []
    finally:
        await loop.close()
        opened.store.close()


def _backend():
    backend = FakeBackend([])
    backend.model = "gpt-5.6-sol"
    backend.provider = "codex"
    return backend


def _create(manager, scope, project):
    return manager.create(provider="codex", model="gpt-5.6-sol", cwd=scope, project_id=project)


async def _source(home, manager, project_registry, project, active, stores, registries):
    """One original root whose parked child the successor root adopts as a source."""
    opened = await asyncio.to_thread(_create, manager, home, project)
    with opened.store as store:
        loop = AgentLoop(_backend(), store, skill_catalog=SkillCatalog.empty())
        try:
            run = await await_or_fail(
                runner.spawn_child(loop, agent_type="general", task="source child", cwd=None),
                what="create source child",
            )
            await await_or_fail(active.get(), what="source child dispatched")
        finally:
            await await_or_fail(loop.close(), what="suspend source tree")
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
    registry = ToolRegistry(cwd=home, session_store=store, project_id=project, skill_catalog=SkillCatalog.empty())
    registries.append(registry)
    return SourceRecovery(
        source, registry, permit, token_budget=8192, retained_tail=8, max_agent_depth=3,
        stall_notice_minutes=0, child_prompt=RuntimePrompt("child-only policy", {}),
    )


async def _suspended_root(home, manager, project, active):
    """A root with history, a background child with a nested child, and one pending child-run watch."""
    opened = await asyncio.to_thread(_create, manager, home, project)
    with opened.store as store:
        loop = AgentLoop(_backend(), store, skill_catalog=SkillCatalog.empty(), max_agent_depth=3)
        try:
            child_run = await await_or_fail(
                runner.spawn_child(loop, agent_type="general", task="lead", cwd=None), what="create child",
            )
            child, _ = await await_or_fail(active.get(), what="child dispatched")
            nested_run = await await_or_fail(
                runner.spawn_child(child, agent_type="general", task="nested", cwd=None), what="create nested",
            )
            await await_or_fail(active.get(), what="nested child dispatched")
            store.append_message(Message(
                MessageRole.USER, [TextContent("before restart")],
                metadata={MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value},
            ))
        finally:
            await await_or_fail(loop.close(), what="suspend root tree")
    root = opened.metadata.session_id

    def register_watch():
        with open_writer(home) as lease:
            owner = WatchOwner(current_owner(home, root), child_run)
            service = WatchService(lease, owner, WatchAccess("local", lambda source: source == nested_run))
            service.register(new_operation_id(), {"selector": "child", "handles": [nested_run]})
            assert sum(1 for _ in pending_watches(lease, root)) == 1

    await asyncio.to_thread(register_watch)
    return root


@pytest.mark.platform
@pytest.mark.parametrize("surface", ["tui", "serve"])
async def test_resume_line_counts_nested_and_source_children_and_child_tree_watches(tmp_path, monkeypatch, surface):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    initialize_storage_home(home)
    # test-contract: seam pin the build identity the line reports.
    monkeypatch.setattr(health, "build_identity", lambda: ("0.0", SHA))
    manager = await asyncio.to_thread(SessionManager, home)
    project_registry = await asyncio.to_thread(ProjectRegistry, home / "projects")
    project = (await asyncio.to_thread(project_registry.create_project, "role", "resume", str(home))).project_id
    active = asyncio.Queue()
    held = asyncio.Event()

    async def consume(_consume, child, prompt, **kwargs):
        active.put_nowait((child, prompt))
        await await_or_fail(held.wait(), what="child waits for shutdown")

    # test-contract: seam use an offline backend and hold only child provider work.
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (_backend(), None))
    expected = f"[zeta] session: resumed on {SHA[:7]}, 3 children re-attached, 1 watches re-armed"
    registries = []
    async with AsyncExitStack() as frontend:
        stores = frontend.enter_context(ExitStack())
        sources = (await _source(home, manager, project_registry, project, active, stores, registries),)
        root_id = await _suspended_root(home, manager, project, active)
        app = server = client = None

        def compose(**kwargs):
            return compose_runtime(**kwargs, child_recovery_sources=sources)

        try:
            if surface == "tui":
                opened = await asyncio.to_thread(manager.open, root_id)
                stores.enter_context(opened.store)
                pair = await asyncio.to_thread(
                    compose, home=home, cwd=home, manager=manager,
                    config=ResolvedConfig("codex", "gpt-5.6-sol", True, None, None, (), (), (), {}, memory_auto=False),
                    provider="codex", model="gpt-5.6-sol", project_context=ProjectContext("resumed", ()),
                    backend_builder=lambda *a, **kw: (_backend(), "gpt-5.6-sol"), backend=_backend(),
                    opened=opened, require_selected_account=False, skill_catalog=SkillCatalog.empty(),
                    agent_catalog=AgentCatalog.empty(),
                )
                console = StringIO()
                app = TUIApp(
                    pair.loop, provider="codex", model="gpt-5.6-sol", zeta_home=home,
                    console=Console(file=console, force_terminal=True, width=200),
                )
                await frontend.enter_async_context(owned_app(app))
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="activate TUI composition")
                store = opened.store
                assert expected in console.getvalue(), console.getvalue()
            else:
                # test-contract: seam install the authorized contexts at real serve composition.
                monkeypatch.setattr("zeta.server.runtime.compose_runtime", compose)
                server = replay_server(home, "unix", lambda *a: (_backend(), "gpt-5.6-sol"))
                await server.start()
                client = await connect_replay(server, "unix")
                await negotiate(client, protocol_version="1.2")
                resumed = await client.request(2, "resume", {"session_id": root_id})
                assert "error" not in resumed, resumed
                live = await client.event("sub_agent_receipt", {"data.kind": "harness_notice"})
                assert live["data"]["text"] == expected
                history = await client.request(3, "session_history", {"session_id": root_id})
                assert str(history).count(expected) == 1, history
                # A reconnect attaches to the same runtime and appends nothing.
                await client.close()
                client = await connect_replay(server, "unix")
                await negotiate(client, protocol_version="1.2")
                assert "error" not in await client.request(2, "resume", {"session_id": root_id})
                history = await client.request(3, "session_history", {"session_id": root_id})
                assert str(history).count(expected) == 1, history
                store = server.controllers.attached().runtime.opened.store
            for _ in range(3):
                await await_or_fail(active.get(), what="recovered child dispatched")
            assert _resume_lines(store) == [expected]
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
