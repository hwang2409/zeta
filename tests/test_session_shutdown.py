"""Every frontend must release storage without assistance from cyclic GC."""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput

from tests.support.fake_backend import FakeBackend
from zeta.cli.main import build_parser, main
from zeta.core.checkpoints.workspace import (
    WorkspaceSnapshotError,
    WorkspaceSnapshotStore,
)
from zeta.core.session import SessionInUseError, SessionManager
from zeta.core.store import ConversationStore
from zeta.runtime.headless import run_headless
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.server.runtime import ServerRuntime
from zeta.skills import SkillCatalog
from zeta.tui import paste_runtime
from zeta.tui.app import TUIApp, create_app


async def _create_app_released(args) -> TUIApp:
    """Build the app off the event loop in a private thread that is joined before return.

    asyncio.to_thread's shared pool worker can still hold the result for a moment
    after the await returns, which keeps a closed app alive in no-gc reference checks.
    """
    with ThreadPoolExecutor(max_workers=1) as executor:
        return await asyncio.get_running_loop().run_in_executor(executor, create_app, args)


@pytest.fixture
def no_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@pytest.mark.usefixtures("no_gc")
@pytest.mark.parametrize(
    ("failure", "entry"),
    [
        (failure, entry)
        for failure in [None, "activate", "startup", "close"]
        for entry in ["server", "tui", "tui-new", "headless"]
        if (failure, entry) != (None, "server")
    ],
)
def test_entrypoint_shutdown_releases_every_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str, failure: str | None
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    manager = SessionManager(home)
    # Keep all acquired stores/loops/apps alive, including failed startup frames.
    stores = []
    apps = []
    snapshots = []
    original_init = ConversationStore.__init__
    original_activate = AgentLoop.activate
    original_close = AgentLoop.close
    original_create = create_app
    original_delete = manager.delete

    def record_store(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        stores.append(self)

    def build_app(args, **kwargs):
        app = original_create(args, **kwargs)
        apps.append(app)
        snapshots.append(app._snapshots())
        return app

    async def activate(loop):
        await original_activate(loop)
        if failure == "activate" and (entry != "tui-new" or len(apps) == 2):
            raise RuntimeError("injected activate")

    def startup(*args):
        if failure == "startup" and (entry != "tui-new" or len(apps) == 2):
            raise RuntimeError("injected startup")

    async def startup_async(*args):
        startup(*args)

    async def close(loop):
        if entry == "tui-new" and len(apps) == 1:
            await original_close(loop)
            return
        raise RuntimeError("injected close")

    async def prompt(app, session):
        if entry == "tui-new" and len(apps) == 1:
            await app._slash_commands.dispatch(app, "/new")

    def delete_after_shutdown(session_id):
        assert all(app._closed for app in apps)
        original_delete(session_id)

    async def turn(*args, **kwargs):
        startup()
        return 0

    monkeypatch.setattr(ConversationStore, "__init__", record_store)
    monkeypatch.setattr(AgentLoop, "activate", activate)
    monkeypatch.setattr(manager, "delete", delete_after_shutdown)
    if failure == "close":
        monkeypatch.setattr(AgentLoop, "close", close)
    # test-contract: seam Patch the CLI TUI application lifecycle seam.
    monkeypatch.setattr("zeta.cli.main._create_tui_app", lambda args: build_app(args))
    monkeypatch.setattr("zeta.tui.app.create_app", build_app)
    monkeypatch.setattr(TUIApp, "_make_session", lambda self: PromptSession(
        input=DummyInput(), output=DummyOutput(),
    ))
    if entry == "tui-new":
        monkeypatch.setattr(TUIApp, "_read_prompt", prompt)
    monkeypatch.setattr(TUIApp, "_rebuild_transcript_async", startup_async)
    monkeypatch.setattr("zeta.runtime.headless.drive_turn", turn)
    args = build_parser().parse_args(["--provider", "codex"])

    async def server():
        server = ZetaServer(home=home, cwd=tmp_path, provider="codex", port=0)
        # test-contract: seam patches the attached pair's private hook
        monkeypatch.setattr(server.controllers.attached().runtime, "_bind_background_event_sink", startup)
        try:
            await server.start()
            await server.controllers.attached().runtime.create_session()
        finally:
            await server.close()

    # The TUI command logs a crash and exits 1 instead of raising.
    raises = failure is not None and entry != "tui-new"
    expected = pytest.raises(RuntimeError, match="injected") if raises else nullcontext()
    with expected:
        if entry == "server":
            asyncio.run(server())
        elif entry == "headless":
            assert run_headless(args, "hello") == 0
        elif entry == "tui-new":
            assert main(["--provider", "codex"]) == (0 if failure is None else 1)
        else:
            asyncio.run(build_app(args).run())

    assert stores
    assert all(not store._release_lease.alive for store in stores)
    for metadata in manager.list_sessions():
        manager.delete(metadata.session_id)
    assert list(manager.sessions_dir.iterdir()) == []
    for snapshot in snapshots:
        assert not snapshot._release_lease.alive
    for app in apps:
        assert app.loop._background_event_sink is None
        assert app.loop._mcp_notice_sink is None
        assert app.loop._mcp_prompt_refresh is None


@pytest.mark.usefixtures("no_gc")
@pytest.mark.asyncio
async def test_closing_app_cancels_pending_model_catalog_refresh(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    calls: list[str] = []

    def load_catalog(provider: str) -> frozenset[str] | None:
        calls.append(provider)
        started.set()
        assert release.wait(10)
        finished.set()
        return None

    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-sonnet-4-6",
        on_model_change=lambda model: None,
        model_catalog_loader=load_catalog,
    )
    refreshes = 0

    def refresh_model_picker() -> None:
        nonlocal refreshes
        refreshes += 1

    app.refresh_model_picker = refresh_model_picker
    app._start_model_catalog_load()
    await asyncio.to_thread(started.wait, 10)
    app._start_model_catalog_load()
    app_ref = weakref.ref(app)

    await app.close()
    assert app._model_catalog_task is None
    assert calls == ["claude"]
    assert refreshes == 0

    release.set()
    assert await asyncio.to_thread(finished.wait, 10)
    assert calls == ["claude"]
    assert refreshes == 0
    del app
    gc.collect()
    assert app_ref() is None


@pytest.mark.usefixtures("no_gc")
@pytest.mark.parametrize("opened_snapshots", [False, True])
@pytest.mark.asyncio
async def test_closed_app_rejects_snapshot_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opened_snapshots: bool,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    if opened_snapshots:
        app._snapshots()
    await app.close()
    with pytest.raises(WorkspaceSnapshotError, match="closed"):
        app._snapshots()
    await SessionManager(home).delete_async(app.loop.store.session_id)
    assert not app.loop.store.session_dir.exists()


@pytest.mark.usefixtures("no_gc")
@pytest.mark.parametrize("failure", [None, "client", "server", "wait_closed"])
async def test_server_cleanup_continues_after_close_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    server = ZetaServer(home=home, cwd=tmp_path, provider="codex", port=0)
    await server.start()
    await server.controllers.attached().runtime.create_session()
    loop = server.controllers.attached().runtime.loop
    assert loop is not None
    listener = server._server
    assert listener is not None
    client = AsyncMock()
    client._run_task = None
    monkeypatch.setattr(server.connections, "clients", lambda: (client,))
    original_close = listener.close
    original_wait_closed = listener.wait_closed

    def fail_close():
        original_close()
        raise RuntimeError("injected server cleanup")

    async def fail_wait_closed():
        await original_wait_closed()
        raise RuntimeError("injected wait_closed cleanup")

    if failure == "client":
        client.close.side_effect = RuntimeError("injected client cleanup")
    elif failure == "server":
        monkeypatch.setattr(listener, "close", fail_close)
    elif failure == "wait_closed":
        monkeypatch.setattr(listener, "wait_closed", fail_wait_closed)
    expected = pytest.raises(RuntimeError, match="injected") if failure else nullcontext()
    try:
        with expected:
            await server.close()
        assert not loop.store._release_lease.alive
        await SessionManager(home).delete_async(loop.store.session_id)
        assert not loop.store.session_dir.exists()
    finally:
        original_close()
        await original_wait_closed()
        await server.controllers.attached().runtime.close()


@pytest.mark.usefixtures("no_gc")
@pytest.mark.parametrize("entry", ["server", "tui", "headless"])
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("failure", ["loop", "composition", "frontend"])
def test_construction_failure_releases_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    entry: str, resume: bool, failure: str,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    manager = SessionManager(home)
    session_id = None
    if resume:
        opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
        session_id = opened.metadata.session_id
        opened.store.close()
    retained = []

    def fail(*args, **kwargs):
        retained.extend(args)
        raise RuntimeError("injected construction")

    if failure == "loop":
        monkeypatch.setattr("zeta.runtime.loop.agent.ContextAssembler", fail)
    elif failure == "composition":
        monkeypatch.setattr("zeta.runtime.composition.apply_external_tools", fail)
    elif entry == "server":
        monkeypatch.setattr(ServerRuntime, "_bind_background_event_sink", fail)
    else:
        monkeypatch.setattr("zeta.tui.bootstrap._validate_keybindings", fail)
    argv = ["--provider", "codex"] + (["--resume", session_id] if resume else [])

    async def server():
        runtime = ServerRuntime(home, cwd=tmp_path, provider="codex")
        if session_id:
            await runtime.resume_session(session_id)
        else:
            await runtime.create_session()

    with pytest.raises(RuntimeError, match="injected construction"):
        if entry == "server":
            asyncio.run(server())
        elif entry == "headless":
            run_headless(build_parser().parse_args(argv), "hello")
        else:
            create_app(build_parser().parse_args(argv))
    sessions = manager.list_sessions()
    assert len(sessions) == 1
    manager.delete(sessions[0].session_id)


@pytest.mark.usefixtures("no_gc")
def test_snapshot_close_releases_its_independent_lease(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    snapshots = WorkspaceSnapshotStore(opened.store.session_dir, opened.store.session_id)
    opened.store.close()
    with pytest.raises(SessionInUseError):
        manager.delete(opened.metadata.session_id)
    snapshots.close()
    manager.delete(opened.metadata.session_id)


@pytest.mark.usefixtures("no_gc")
@pytest.mark.parametrize("component", ["submissions", "draft", "registry", "snapshots"])
async def test_tui_cleanup_continues_after_close_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    snapshots = app._snapshots()
    registry = app.loop.tool_registry.background_tasks
    original_registry_close = registry.close
    original_snapshot_close = snapshots.close

    async def fail_async():
        if component == "registry":
            await original_registry_close()
        raise RuntimeError("injected cleanup")

    def fail_sync():
        if component == "snapshots":
            original_snapshot_close()
        raise RuntimeError("injected cleanup")

    if component == "submissions":
        monkeypatch.setattr(app._submissions, "close", fail_async)
    elif component == "draft":
        monkeypatch.setattr(app._draft, "flush", fail_sync)
    elif component == "registry":
        monkeypatch.setattr(registry, "close", fail_async)
    else:
        monkeypatch.setattr(snapshots, "close", fail_sync)
    with pytest.raises(RuntimeError, match="injected cleanup"):
        await app.close()
    with pytest.raises(WorkspaceSnapshotError, match="closed"):
        app._snapshots()
    await SessionManager(home).delete_async(app.loop.store.session_id)


@pytest.mark.usefixtures("no_gc")
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("startup_failure", [False, True])
async def test_shutdown_releases_child_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, background: bool,
    startup_failure: bool,
) -> None:
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.core.abort import AbortSignal
    from zeta.protocol.types import TextContent, ToolCall

    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    runtime = ServerRuntime(home, cwd=tmp_path, provider="codex")
    await runtime.create_session()
    loop = runtime.loop
    assert loop is not None
    loop.backend = FakeBackend([ScriptedTurn(content=[TextContent("child done")])])
    call = ToolCall("child", "agent", {
        "prompt": "hello", "description": "child", "background": background,
    })
    if startup_failure:
        def fail(*args, **kwargs):
            raise RuntimeError("injected child setup")
        monkeypatch.setattr("zeta.runtime.loop.agent.ContextAssembler", fail)
    result = await loop._run_agent_tool(call, call.arguments, AbortSignal(), None)
    assert result["isError"] is startup_failure
    children = list(loop._agent_child_stores.values())
    assert children
    session_id = runtime.session_id
    await runtime.close()
    assert all(not child._release_lease.alive for child in children)
    await SessionManager(home).delete_async(session_id)


@pytest.mark.usefixtures("no_gc")
def test_recovery_and_send_release_borrowed_child_stores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.support.fake_backend import FakeBackend
    from zeta.agent.background_lifecycle import recover_agent_children
    from zeta.agent.pending_delivery import (
        FollowUpQueued,
        StepDeliveryFlow,
        send_to_run,
    )
    from zeta.protocol.types import ToolCall
    from zeta.storage_format import WRITER_EPOCH

    manager = SessionManager(tmp_path / "home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
    call = ToolCall("child", "agent", {"prompt": "hello", "description": "child"})
    with ConversationStore(
        opened.store.session_dir / "agents", session_id="1"
    ) as child:
        with ConversationStore(child.session_dir / "agents", session_id="1") as nested:
            nested.mark_agent_parent("nested")
            child.register_agent_child(
                ToolCall("nested", "agent", {}),
                child_session_path=str(nested.session_dir),
                description="nested",
            )
        opened.store.register_agent_child(
            call,
            child_session_path=str(child.session_dir),
            description="child",
            agent_type="run",
            child_instance_id="child",
            background=True,
            accepts_follow_ups=True,
        )
        opened.store.append_task_notification(
            task_id="task-exited",
            command="echo done",
            exit_code=0,
        )
    resident_child = ConversationStore(
        opened.store.session_dir / "agents", session_id="1"
    )
    channel = loop._background_owner.conversation_channel
    retained = []
    original_init = ConversationStore.__init__

    def record(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        retained.append(self)

    async def exercise() -> None:
        flow = StepDeliveryFlow(resident_child)
        await flow.initialize()
        channel.register_delivery_flow("child", flow)
        # test-contract: seam placeholder task models a live child watcher
        watcher = asyncio.create_task(asyncio.Event().wait())
        loop._background_owner.register(
            "child", watcher.cancel, watcher, parent_store=opened.store
        )
        # test-contract: seam verifies replacement construction in this test
        monkeypatch.setattr(ConversationStore, "__init__", record)
        # test-contract: seam verifies send_to_run store replacement behavior
        assert isinstance(await send_to_run(
            opened.store,
            "child",
            "follow-up",
            owner=loop._background_owner,
            channel=channel,
        ), FollowUpQueued)
        resident_child.close()
        await asyncio.to_thread(recover_agent_children, loop, WRITER_EPOCH)
        await loop.close()

    asyncio.run(exercise())
    assert len(retained) == 2
    assert all(not store._release_lease.alive for store in retained)
    opened.store.close()
    manager.delete(opened.metadata.session_id)


@pytest.mark.usefixtures("no_gc")
@pytest.mark.parametrize("run", ["close", "full-screen"])
async def test_closed_tui_drops_callbacks_without_gc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: str,
) -> None:
    import weakref

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    app = await _create_app_released(build_parser().parse_args(["--provider", "codex"]))
    app._snapshots()
    loop = app.loop
    reference = weakref.ref(app)
    if run == "full-screen":
        from prompt_toolkit.application import create_app_session
        with create_app_session(input=DummyInput(), output=DummyOutput()):
            app._make_session()
    await app.close()
    del app
    assert reference() is None
    await SessionManager(tmp_path / "home").delete_async(loop.store.session_id)


@pytest.mark.usefixtures("no_gc")
async def test_closed_tui_freed_while_update_notice_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A closed TUI is freed even while its update-notice subscriber is published.

    ProcessUpdateMonitor._publish binds a strong local (`callback = reference()`)
    to each subscriber while it awaits it. If handle_update strong-captures the
    app, that local keeps a closed app alive past refcount cleanup. Pinning the
    subscriber the way _publish does reproduces the flake deterministically.
    """
    import weakref

    import zeta
    from zeta.runtime import update_notice

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    app = await _create_app_released(build_parser().parse_args(["--provider", "codex"]))
    app._snapshots()
    loop = app.loop
    monitor = update_notice.process_update_monitor(zeta.__file__ or "")
    pinned = next(
        reference()
        for reference in tuple(monitor._subscribers)
        if reference() is app._update_notice_callback
    )
    assert pinned is not None
    reference = weakref.ref(app)
    await app.close()
    del app
    assert reference() is None
    del pinned
    assert reference() is None
    await SessionManager(tmp_path / "home").delete_async(loop.store.session_id)


@pytest.mark.usefixtures("no_gc")
async def test_closed_tui_freed_while_update_notice_observer_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An update observer cannot keep a closed TUI alive while it waits."""
    import weakref

    import zeta
    from zeta.runtime import update_notice

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    app = await _create_app_released(build_parser().parse_args(["--provider", "codex"]))
    app._snapshots()
    loop = app.loop
    monitor = update_notice.process_update_monitor(zeta.__file__ or "")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def publish_update(old_revision: str, new_revision: str) -> None:
        del old_revision, new_revision
        entered.set()
        await asyncio.wait_for(release.wait(), 10)

    monkeypatch.setattr(app.observer_host, "publish_update", publish_update)
    publishing = asyncio.create_task(monitor._publish("old", "new"))
    reference = weakref.ref(app)
    try:
        await asyncio.wait_for(entered.wait(), 10)
        await app.close()
        del app
        assert reference() is None
    finally:
        release.set()
        await asyncio.wait_for(publishing, 10)
    await SessionManager(tmp_path / "home").delete_async(loop.store.session_id)


@pytest.mark.usefixtures("no_gc")
async def test_closed_tui_drops_pending_paste_callbacks_without_gc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    app = await _create_app_released(build_parser().parse_args(["--provider", "codex"]))
    loop = app.loop
    session = app._make_session()
    app._active_session = session
    entered = threading.Event()
    release = threading.Event()
    staged = loop.store.session_dir / "clipboard-closing.png"

    def stage(*args: object, **kwargs: object) -> Path:
        del args, kwargs
        entered.set()
        release.wait(10)
        staged.write_bytes(b"image")
        return staged

    monkeypatch.setattr(paste_runtime, "paste_image", stage)
    app._paste_from_keybinding(SimpleNamespace(current_buffer=session.default_buffer))
    async with asyncio.timeout(10):
        while not entered.is_set():
            await asyncio.sleep(0)
    pending = tuple(app._paste_runtime.tasks)
    closing = asyncio.create_task(app.close())
    await asyncio.sleep(0)
    waited = not closing.done()
    if waited:
        release.set()
        await asyncio.wait_for(closing, 10)
    reference = weakref.ref(app)
    del app

    try:
        assert waited
        assert reference() is None
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 10)
        await asyncio.wait_for(closing, 10)
    await SessionManager(tmp_path / "home").delete_async(loop.store.session_id)
