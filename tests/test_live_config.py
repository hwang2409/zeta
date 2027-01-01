from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import AsyncExitStack
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.agent_lifecycle import wait_background_owner
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, PerActorFakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from zeta.agent.pending_delivery import FollowUpQueued, send_to_run
from zeta.core.slash import create_slash_registry
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    assistant_text,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog, AgentPreset, discover_session_agents
from zeta.tools import ToolRegistry
from zeta.tui import theme
from zeta.tui.app import TUIApp
from zeta.tui.render import render_event


def _write_skill(path: Path, name: str, description: str = "focused") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\nskill body\n",
        encoding="utf-8",
    )


def _write_agent(
    path: Path, name: str, description: str, body: str = "profile body"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n{body}\n",
        encoding="utf-8",
    )


def _agent_enums(schemas: tuple[dict[str, object], ...]) -> tuple[list[str], list[str]]:
    agent = next(schema for schema in schemas if schema["name"] == "agent")
    properties = agent["parameters"]["properties"]
    return properties["agent_type"]["enum"], properties["preset"]["enum"]


def _loop(
    tmp_path: Path,
    backend: FakeBackend | PerActorFakeBackend | None = None,
    *,
    explicit_schemas: bool = False,
    max_agent_depth: int = 3,
) -> tuple[AgentLoop, Path, Path]:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir(parents=True)
    store = ConversationStore(tmp_path / "session", cwd=project)
    catalog = discover_session_agents(home=home, project_dir=project)
    registry = ToolRegistry(
        project,
        session_store=store,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
    )
    schemas = tuple(registry.schemas) if explicit_schemas else None
    live_scope = {"live_config_home": home, "live_config_project_dir": project}
    loop = AgentLoop(
        backend or FakeBackend([]),
        store,
        registry=registry,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog,
        tool_schemas=schemas,
        max_agent_depth=max_agent_depth,
        **live_scope,
    )
    return loop, home, project


async def _refresh(loop: AgentLoop) -> None:
    await loop.refresh_live_config()


@pytest.mark.asyncio
async def test_live_refresh_removes_pathless_injected_profile_for_new_spawn(
    tmp_path: Path,
) -> None:
    loop, _home, _project = _loop(tmp_path)
    try:
        injected = AgentPreset(
            name="injected",
            tool_names=None,
            preamble="child",
            selection_guidance="injected profile",
            source="injected",
        )
        catalog = AgentCatalog((injected,))
        loop.tool_registry.agent_catalog = catalog
        loop.agent_catalog = catalog

        await _refresh(loop)

        assert "injected" not in loop.tool_registry.agent_catalog.names()
    finally:
        loop.store.close()
        await loop.close()


def _definition(loop: AgentLoop):
    reference = getattr(loop.tool_registry, "definition_reference", None)
    return (
        reference("agent")
        if reference is not None
        else loop.tool_registry._tools.get("agent")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "explicit_schemas", [False, True], ids=["registry", "explicit"]
)
async def test_live_config_adds_profile_to_next_agent_schema_and_spawn(
    tmp_path: Path, explicit_schemas: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = ToolCall(
        "specialist-1",
        "agent",
        {
            "prompt": "inspect",
            "description": "specialist task",
            "agent_type": "specialist",
        },
    )
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("child done")])]
    )
    loop, home, _project = _loop(tmp_path, backend, explicit_schemas=explicit_schemas)
    _write_agent(
        home / "agents" / "specialist.md",
        "specialist",
        "focused specialist",
        "committed specialist body",
    )

    try:
        ensure_mcp_servers = loop.ensure_mcp_servers_for_dispatch
        before_mcp: list[list[tuple[MessageRole, str]]] = []

        async def observe_mcp_setup() -> None:
            before_mcp.append([
                (msg.role, assistant_text(msg)) for msg in branch_messages(loop.store)
            ])
            await ensure_mcp_servers()

        # test-contract: seam no public event exposes the transcript at MCP setup entry
        monkeypatch.setattr(loop, "ensure_mcp_servers_for_dispatch", observe_mcp_setup)
        await _refresh(loop)
        _ = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]

        assert before_mcp[0] == [
            (MessageRole.USER, "start"),
            (MessageRole.SYSTEM, "[zeta] skill refresh: agent profiles changed: added specialist"),
        ]
        assert "specialist" in _agent_enums(backend.calls[0][1])[0]
        assert "specialist" in _agent_enums(backend.calls[0][1])[1]
        assert len(backend.calls) >= 2, "live profile failed execution validation"
        child_prompt = backend.calls[1][0][0]
        assert any(
            isinstance(block, TextContent) and "committed specialist body" in block.text
            for block in child_prompt.content
        )
    finally:
        await loop.close()
        loop.store.close()


@pytest.mark.asyncio
async def test_live_added_profile_remains_hidden_and_blocked_at_depth_cap(
    tmp_path: Path,
) -> None:
    call = ToolCall(
        "blocked-specialist",
        "agent",
        {
            "prompt": "inspect",
            "description": "specialist task",
            "agent_type": "specialist",
        },
    )
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn([])])
    loop, home, _project = _loop(tmp_path, backend, max_agent_depth=0)
    _write_agent(
        home / "agents" / "specialist.md",
        "specialist",
        "focused specialist",
    )

    await _refresh(loop)
    _ = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]

    assert "specialist" in loop.tool_registry.agent_catalog.names()
    assert all(schema["name"] != "agent" for schema in backend.calls[0][1])
    result = next(
        message.tool_result
        for message in branch_messages(loop.store)
        if message.tool_result
        and message.tool_result.tool_call_id == "blocked-specialist"
    )
    assert result.is_error
    assert result.content.startswith("agent error: maximum agent nesting depth is 0")
    loop.store.close()
    await loop.close()


def _prefix(call) -> tuple[str, str]:
    messages, schemas = call
    assert messages[0].role is MessageRole.SYSTEM
    return json.dumps(messages[0].to_dict()), json.dumps(schemas)


def _skill_refresh_notices(messages) -> list[str]:
    return [
        assistant_text(message) for message in messages
        if message.role is MessageRole.SYSTEM
        and assistant_text(message).startswith("[zeta] skill refresh:")
    ]


@pytest.mark.asyncio
async def test_running_child_keeps_its_prefix_across_profile_edits(tmp_path: Path) -> None:
    spawn = ToolCall(
        "worker-1", "agent",
        {"prompt": "work", "description": "worker", "preset": "worker", "background": True},
    )
    backend = PerActorFakeBackend(
        [ScriptedTurn(tool_calls=[spawn]), ScriptedTurn([TextContent("started")])],
        {
            "work": [
                ScriptedTurn(tool_calls=[ToolCall("read-1", "read", {"path": "missing"})]),
                ScriptedTurn(tool_calls=[ToolCall("read-2", "read", {"path": "missing"})]),
                ScriptedTurn([TextContent("worker done")]),
            ],
        },
        parent_prompt="start",
        parent_waits_for_children=False,
        gated_child_prompts={"work"},
    )
    home = tmp_path / "home"
    header = "---\nname: worker\ndescription: worker\naccepts_follow_ups: true\n---\n"
    profile = home / "agents" / "worker.md"
    profile.parent.mkdir(parents=True)
    profile.write_text(header + "old profile body\n", encoding="utf-8")
    loop, home, _project = _loop(tmp_path, backend)

    async def start() -> None:
        _ = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]

    try:
        await await_or_fail(start(), what="worker spawn")
        await await_or_fail(backend.child_started["work"].wait(), what="first worker request")
        profile.write_text(header + "new profile body\n", encoding="utf-8")
        _write_agent(home / "agents" / "delegate.md", "delegate", "delegated specialist")
        _write_skill(home / "skills" / "fresh.md", "fresh")
        handle, = loop.store.agent_children()
        owner = loop._background_owner
        assert isinstance(await send_to_run(
            loop.store, handle, "also check the tests",
            owner=owner, channel=owner.conversation_channel,
        ), FollowUpQueued)
        backend.release_children.set()
        await wait_background_owner(loop)

        first, second, third = backend.children["work"].calls
        assert any(
            message.role is MessageRole.USER and assistant_text(message) == "also check the tests"
            for message in second[0]
        ), "follow-up did not reach the next model request"
        assert "old profile body" in assistant_text(first[0][0])
        assert _prefix(second) == _prefix(first), "a profile edit changed a running child's prefix"
        assert _prefix(third) == _prefix(first)
        assert "delegate" not in _agent_enums(third[1])[0]
        assert _skill_refresh_notices(third[0]) == []
    finally:
        backend.release_children.set()
        await loop.close()
        loop.store.close()


@pytest.mark.asyncio
async def test_child_spawned_after_an_edit_uses_the_parent_snapshot(tmp_path: Path) -> None:
    worker = ToolCall("worker-1", "agent", {"prompt": "work", "description": "worker", "preset": "worker"})
    plain = ToolCall("plain-1", "agent", {"prompt": "plain", "description": "plain task"})
    backend = PerActorFakeBackend(
        [
            ScriptedTurn([TextContent("first")]),
            ScriptedTurn(tool_calls=[worker]),
            ScriptedTurn(tool_calls=[plain]),
            ScriptedTurn([TextContent("done")]),
        ],
        {
            "work": [ScriptedTurn([TextContent("worker done")])],
            "plain": [ScriptedTurn([TextContent("plain done")])],
        },
        parent_prompt={"one", "two"},
        parent_waits_for_children=False,
        gated_child_prompts=set(),
    )
    home = tmp_path / "home"
    profile = home / "agents" / "worker.md"
    _write_agent(profile, "worker", "worker", "old profile body")
    loop, home, _project = _loop(tmp_path, backend)

    async def turn(text: str) -> None:
        _ = [event async for event in loop.run_turn(text, origin=MessageOrigin.USER)]

    try:
        await await_or_fail(turn("one"), what="first parent turn")
        _write_agent(profile, "worker", "worker", "new profile body")
        _write_agent(home / "agents" / "delegate.md", "delegate", "delegated specialist")
        await await_or_fail(turn("two"), what="spawning parent turn")

        (worker_call,) = backend.children["work"].calls
        worker_prompt = assistant_text(worker_call[0][0])
        assert "old profile body" in worker_prompt and "new profile body" not in worker_prompt
        assert "delegate" not in _agent_enums(worker_call[1])[0]
        assert "delegate" not in _agent_enums(backend.parent.calls[1][1])[0]
        (plain_call,) = backend.children["plain"].calls
        assert _skill_refresh_notices(worker_call[0]) == []
        assert _skill_refresh_notices(plain_call[0]) == [], "a child announced a pending change"
        assert len(_skill_refresh_notices(branch_messages(loop.store))) == 1
    finally:
        await loop.close()
        loop.store.close()


@pytest.mark.asyncio
async def test_live_config_invalid_profile_keeps_last_good_and_commits_independent_profile(
    tmp_path: Path,
) -> None:
    loop, home, _project = _loop(tmp_path)
    events: list[StreamEvent] = []
    loop.set_background_event_sink(events.append)
    profile = home / "agents" / "specialist.md"
    _write_agent(profile, "specialist", "focused specialist", "last good body")
    await _refresh(loop)
    assert "specialist" in loop.tool_registry.agent_catalog.names(), (
        "new profile was not adopted"
    )
    events.clear()

    profile.write_text("not a profile", encoding="utf-8")
    _write_agent(home / "agents" / "independent.md", "independent", "valid profile")
    await _refresh(loop)

    assert loop.tool_registry.agent_catalog.find("specialist").prompt_suffix == (
        "last good body"
    )
    assert "independent" in loop.tool_registry.agent_catalog.names()
    assert len(events) == 1
    assert events[0].type.value == "config_changed"
    assert events[0].data["diagnostics"], "profile failure was not visible"
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_agent_semantic_edit_emits_one_config_change(tmp_path: Path) -> None:
    loop, home, _project = _loop(tmp_path)
    events: list[StreamEvent] = []
    loop.set_background_event_sink(events.append)
    profile = home / "agents" / "specialist.md"
    _write_agent(profile, "specialist", "first description")
    await _refresh(loop)
    events.clear()

    _write_agent(profile, "specialist", "second description")
    await _refresh(loop)
    await _refresh(loop)

    assert len(events) == 1
    assert events[0].data["changes"]["agents"]["updated"] == ["specialist"]
    assert "second description" in next(
        schema["description"]
        for schema in loop.tool_registry.schemas
        if schema["name"] == "agent"
    )
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_profile_semantic_edit_then_touch_is_noop(tmp_path: Path) -> None:
    loop, home, _project = _loop(tmp_path, explicit_schemas=True)
    profile = home / "agents" / "specialist.md"
    _write_agent(profile, "specialist", "focused specialist")
    await _refresh(loop)
    assert "specialist" in loop.tool_registry.agent_catalog.names(), (
        "new profile was not adopted"
    )
    events: list[StreamEvent] = []
    loop.set_background_event_sink(events.append)
    initial_schema = json.dumps(loop.tool_schemas, sort_keys=True).encode()
    _write_agent(profile, "specialist", "updated specialist")
    await _refresh(loop)
    assert len(events) == 1
    assert json.dumps(loop.tool_schemas, sort_keys=True).encode() != initial_schema
    events.clear()
    refs = (
        loop.tool_registry.agent_catalog,
        loop.tool_registry.skill_catalog,
        _definition(loop),
        loop.tool_schemas,
        loop._runtime_prompt,
    )
    before = json.dumps(loop.tool_schemas, sort_keys=True).encode()

    stat = profile.stat()
    os.utime(profile, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    await _refresh(loop)

    assert refs == (
        loop.tool_registry.agent_catalog,
        loop.tool_registry.skill_catalog,
        _definition(loop),
        loop.tool_schemas,
        loop._runtime_prompt,
    )
    assert all(
        old is new
        for old, new in zip(
            refs,
            (
                loop.tool_registry.agent_catalog,
                loop.tool_registry.skill_catalog,
                _definition(loop),
                loop.tool_schemas,
                loop._runtime_prompt,
            ),
            strict=True,
        )
    )
    assert json.dumps(loop.tool_schemas, sort_keys=True).encode() == before
    assert events == []
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_live_config_rejects_candidate_when_prompt_changes_in_flight(
    tmp_path: Path,
) -> None:
    loop, home, _project = _loop(tmp_path, explicit_schemas=True)
    profile = home / "agents" / "specialist.md"
    _write_agent(profile, "specialist", "focused specialist")
    entered = threading.Event()
    release = threading.Event()
    watcher = loop._live_config_watcher
    assert watcher is not None
    original = watcher.prepare

    def paused(base):
        candidate = original(base)
        entered.set()
        assert release.wait(timeout=10)
        return candidate

    watcher.prepare = paused
    task = asyncio.create_task(_refresh(loop))
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 10), 11)
        before = (
            loop.tool_registry.agent_catalog,
            _definition(loop),
            loop.tool_schemas,
            loop._runtime_prompt,
        )
        loop._set_runtime_prompt(loop._runtime_prompt)
        release.set()
        await asyncio.wait_for(task, 10)

        assert before == (
            loop.tool_registry.agent_catalog,
            _definition(loop),
            loop.tool_schemas,
            loop._runtime_prompt,
        )
        with pytest.raises(ValueError, match="unknown agent preset"):
            loop.tool_registry.agent_catalog.find("specialist")
        await asyncio.wait_for(_refresh(loop), 10)
        assert "specialist" in loop.tool_registry.agent_catalog.names(), (
            "stale discard did not retry the complete live candidate"
        )
    finally:
        release.set()
        if not task.done():
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        finally:
            loop.store.close()
            await asyncio.wait_for(loop.close(), 10)


@pytest.mark.asyncio
async def test_equal_mcp_schema_refresh_keeps_prepared_live_candidate(
    tmp_path: Path,
) -> None:
    loop, home, _project = _loop(tmp_path, explicit_schemas=True)
    _write_agent(
        home / "agents" / "specialist.md",
        "specialist",
        "focused specialist",
    )
    entered = threading.Event()
    release = threading.Event()
    watcher = loop._live_config_watcher
    assert watcher is not None
    original = watcher.prepare

    def paused(base):
        candidate = original(base)
        entered.set()
        assert release.wait(timeout=10)
        return candidate

    watcher.prepare = paused
    task = asyncio.create_task(loop.refresh_live_config())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 10), 11)
        loop._refresh_mcp_tool_schemas(SimpleNamespace(configs={}))
        release.set()
        await asyncio.wait_for(task, 10)

        assert "specialist" in loop.tool_registry.agent_catalog.names(), (
            "an equal MCP schema refresh discarded the prepared live candidate"
        )
    finally:
        release.set()
        if not task.done():
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
        finally:
            loop.store.close()
            await asyncio.wait_for(loop.close(), 10)


@pytest.mark.asyncio
async def test_live_config_initial_manifest_is_not_read_during_loop_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zeta.config.live as live_module

    event_thread = threading.get_ident()
    observed: list[int] = []
    original = live_module._manifest

    def record_manifest(scope):
        observed.append(threading.get_ident())
        return original(scope)

    # test-contract: seam thread identity is observable only at the manifest seam
    monkeypatch.setattr(live_module, "_manifest", record_manifest)
    loop, _home, _project = _loop(tmp_path)

    assert observed == [], "loop construction read the live-config filesystem"
    await loop._announce_pending_live_config()
    assert observed and all(thread != event_thread for thread in observed)
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_live_slash_projection_is_prepared_off_loop(tmp_path: Path) -> None:
    loop, home, project = _loop(tmp_path)
    registry = create_slash_registry(
        zeta_home=home,
        project_dir=project,
        skill_catalog=SkillCatalog.empty(),
    )
    event_thread = threading.get_ident()
    prepared_on: list[int] = []
    committed_on: list[int] = []

    class SurfaceListener:
        def __call__(self, catalog, _agents) -> None:
            committed_on.append(threading.get_ident())
            registry.register_skills(catalog)

        def prepare_live_config(self, catalog, agents):
            prepared_on.append(threading.get_ident())
            return registry.prepare_live_config(catalog, agents)

        def commit_live_config(self, projection) -> None:
            committed_on.append(threading.get_ident())
            registry.commit_live_config(projection)

    loop.add_live_config_listener(SurfaceListener())
    _write_skill(home / "skills" / "new-skill.md", "new-skill")

    await loop.refresh_live_config()

    assert prepared_on and prepared_on[0] != event_thread
    assert committed_on == [event_thread]
    assert [skill.name for skill in registry.skill_entries] == ["new-skill"]
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_live_config_prepares_schema_and_prompt_off_loop(
    tmp_path: Path,
) -> None:
    loop, home, _project = _loop(tmp_path)
    _write_agent(home / "agents" / "specialist.md", "specialist", "focused")
    watcher = loop._live_config_watcher
    assert watcher is not None
    event_thread = threading.get_ident()
    prepare_threads: list[int] = []
    commit_threads: list[int] = []
    original_prepare = watcher.prepare
    original_commit = watcher.commit

    def prepare(base):
        prepare_threads.append(threading.get_ident())
        return original_prepare(base)

    def commit(candidate):
        commit_threads.append(threading.get_ident())
        return original_commit(candidate)

    watcher.prepare = prepare
    watcher.commit = commit
    await loop._announce_pending_live_config()

    assert len(prepare_threads) == 1 and prepare_threads[0] != event_thread
    assert commit_threads == [], "the pending check committed a candidate"
    assert "specialist" not in loop.tool_registry.agent_catalog.names()

    await _refresh(loop)

    assert len(prepare_threads) == 2 and event_thread not in prepare_threads
    assert commit_threads == [event_thread]
    assert "specialist" in loop.tool_registry.agent_catalog.names(), (
        "off-loop preparation omitted the agent catalog"
    )
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_config_changed_event_renders_through_real_render_event(
    tmp_path: Path,
) -> None:
    loop, home, _project = _loop(tmp_path)
    events: list[StreamEvent] = []
    loop.set_background_event_sink(events.append)
    _write_agent(home / "agents" / "specialist.md", "specialist", "focused")
    await _refresh(loop)
    assert len(events) == 1, "integrated refresh did not publish one event"

    rendered = render_event(events[0])
    console = Console(width=80, record=True)
    console.print(rendered)

    assert isinstance(rendered, Text)
    assert rendered.style == theme.NOTICE
    assert console.export_text().strip() == "agent profiles changed: added specialist"
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_config_changed_background_event_renders_immediately(
    tmp_path: Path,
) -> None:
    stack = AsyncExitStack()
    async with stack:
        store = ConversationStore(tmp_path / "session")
        stack.callback(store.close)
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        stack.push_async_callback(loop.close)
        output = StringIO()
        app = TUIApp(
            loop,
            provider="codex",
            model="offline",
            console=Console(file=output, force_terminal=False),
        )
        stack.push_async_callback(app.close)

        app._handle_background_event_now(
            StreamEvent(
                StreamEventType.CONFIG_CHANGED,
                data={"message": "agent profiles changed: added specialist"},
            )
        )

        assert output.getvalue().strip() == ("agent profiles changed: added specialist")


@pytest.mark.asyncio
async def test_many_live_changes_stay_bounded_on_tui_and_serve_paths(
    tmp_path: Path,
) -> None:
    from zeta.server.event_contract import config_changed_wire_fields
    from zeta.server.protocol import MAX_FRAME_BYTES, EventDescriptor, FrameCodec

    loop, home, _project = _loop(tmp_path)
    events: list[StreamEvent] = []
    loop.set_background_event_sink(events.append)
    for index in range(132):
        name = f"item-{index}-" + "x" * 8_000
        _write_skill(home / "skills" / f"skill-{index}.md", name)
        _write_agent(home / "agents" / f"agent-{index}.md", name, "focused")

    await loop.refresh_live_config()

    assert len(events) == 1
    payload = events[0].data
    skill_changes = payload["changes"]["skills"]
    agent_changes = payload["changes"]["agents"]
    assert len(skill_changes["added"]) == 26, "skill changes were not bounded"
    assert len(agent_changes["added"]) == 26, "agent changes were not bounded"
    assert skill_changes["added_count"] == 132
    assert agent_changes["added_count"] == 132
    assert skill_changes["added"][-1] == "and 107 more"
    assert agent_changes["added"][-1] == "and 107 more"

    rendered = render_event(events[0])
    assert isinstance(rendered, Text)
    assert rendered.plain == payload["message"]
    assert rendered.plain.count("and 107 more") == 2

    encoded = FrameCodec().notification(
        EventDescriptor.CONFIG_CHANGED,
        "session-1",
        **config_changed_wire_fields(events[0]),
    )
    frame = json.loads(encoded)
    assert len(encoded) < MAX_FRAME_BYTES
    assert frame["params"]["event"] == "config_changed"
    assert frame["params"]["data"] == payload
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_added_profile_is_detected_with_unchanged_parent_stat(
    tmp_path: Path,
) -> None:
    loop, home, _project = _loop(tmp_path)
    root = home / "agents"
    root.mkdir(parents=True)
    stat = root.stat()
    _write_agent(root / "specialist.md", "specialist", "focused specialist")
    os.utime(root, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    await _refresh(loop)

    assert "specialist" in _agent_enums(tuple(loop.tool_registry.schemas))[0]
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_config_changed_projection_is_byte_exact(tmp_path: Path) -> None:
    from zeta.server import event_contract
    from zeta.server.protocol import EventDescriptor, FrameCodec

    loop, home, _project = _loop(tmp_path)
    events: list[StreamEvent] = []
    loop.set_background_event_sink(events.append)
    _write_agent(home / "agents" / "specialist.md", "specialist", "focused")

    await _refresh(loop)

    assert len(events) == 1, "integrated refresh did not publish one event"
    projector = getattr(
        event_contract,
        "config_changed_wire_fields",
        lambda event: {"data": dict(event.data)},
    )
    encoded = FrameCodec().notification(
        EventDescriptor.CONFIG_CHANGED, "session-1", **projector(events[0])
    )
    expected = (
        '{"jsonrpc":"2.0","method":"event","params":'
        '{"event":"config_changed","session_id":"session-1","data":'
        + json.dumps(events[0].data, separators=(",", ":"))
        + "}}\n"
    ).encode()
    assert encoded == expected
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_live_refresh_installs_neon_profile_in_both_agent_schema_views(tmp_path):
    loop, home, _ = _loop(tmp_path)
    profile = home / 'agents' / 'neon-review.md'
    profile.parent.mkdir(parents=True, exist_ok=True)
    profile.write_text('---\nname: neon-review\ndescription: offline review\nharness: agy\n---\nReview.\n')
    try:
        await _refresh(loop)
        registered = loop.tool_registry.definitions_by_name['agent'].schema()['parameters']
        assert 'neon-review' in registered['properties']['preset']['enum']
        assert 'allOf' not in registered
        schema = next(tool for tool in loop._active_tool_schemas() if tool['name'] == 'agent')
        assert 'allOf' not in schema['parameters']
        assert 'neon-review' in schema['parameters']['properties']['preset']['enum']
        models = ['gemini-4-neon-low', 'gemini-4-neon-medium', 'gemini-4-neon-high', 'gemini-4-neon-xhigh']
        assert f"neon-review: model required, one of: {', '.join(models)}" in schema['description']
        policy = loop.child_model_policy()
        for model in models:
            assert policy.admit({'agent_type': 'neon-review', 'model': model}).effective_model == model
            assert policy.admit({'model': model}).error
        assert policy.admit({'preset': 'neon-review'}).error
    finally:
        await loop.close()
        loop.store.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_live_config_source_mirror(tmp_path, monkeypatch):
    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.receiver.reader import iter_operations
    from zeta.telemetry.redaction import canonicalize

    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')
        loop, home, _ = _loop(tmp_path)
        try:
            loop.capture_recorder = env.recorder
            _write_skill(home / 'skills' / 'added.md', 'added')
            _write_agent(home / 'agents' / 'specialist.md', 'specialist', 'local agent')
            await _refresh(loop)
            await _refresh(loop)  # No publication on the unchanged scan.
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            row, = [row for row in await asyncio.to_thread(iter_operations, env.home, env.owner)
                    if row['operation_kind'] == 'session']
            assert row['terminal_kind'] == 'success'
            actual = {record['scalar']['dimension']: record['scalar']['value']
                      for record in row['records'] if record['record_kind'] == 'version'}
            installed = {
                'agent_catalog': loop.agent_catalog.to_snapshot(),
                'skill_catalog': loop.tool_registry.skill_catalog.to_snapshot(),
                'tool_schema': loop.tool_schemas,
            }
            assert actual == {key: canonicalize(value).hash.removeprefix('v2:') for key, value in installed.items()}
            watcher = loop._live_config_watcher
            assert watcher is not None

            def fail_preparation(_base):
                raise OSError('candidate read failed')

            # test-contract: preparation I/O fails before the live commit cut.
            monkeypatch.setattr(watcher, 'prepare', fail_preparation)
            with pytest.raises(OSError, match='candidate read failed'):
                await _refresh(loop)
            assert loop.tool_schemas is installed['tool_schema']
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            committed, failed = [entry for entry in await asyncio.to_thread(iter_operations, env.home, env.owner)
                                 if entry['operation_kind'] == 'session']
            assert committed == row
            assert failed['terminal_kind'] == 'failed'
            assert {record['scalar']['dimension']: (record['scalar']['value'], record['scalar']['reason'])
                    for record in failed['records'] if record['record_kind'] == 'version'} == {
                        key: (None, 'unavailable') for key in installed
                    }
        finally:
            loop.store.close()
            await loop.close()
