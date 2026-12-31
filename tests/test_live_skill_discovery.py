from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import threading
from contextlib import aclosing
from functools import partial
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_messages
from tests.support.completion import completion_control
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.server_backend import ServerFakeBackend
from tests.support.server_client import read_until, send
from tests.test_server import (
    _connect,
    _request,
    _seed_slash_fixtures,
)
from zeta.config.settings import load_settings, resolve
from zeta.core.project_context import load_project_context
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    assistant_text,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.composition import compose_runtime
from zeta.runtime.loop import AgentLoop, RuntimePrompt
from zeta.runtime.project_registry_state import ProjectRegistryState
from zeta.runtime.prompt_resume import resume_prompt
from zeta.server.server import ZetaServer
from zeta.skills import SkillCatalog, discover_session_skills
from zeta.skills.agent_catalog import discover_session_agents
from zeta.tools import ToolRegistry
from zeta.tui.app import TUIApp

load_project_context = partial(
    load_project_context, registry=ProjectRegistryState(None)
)


def _owned_runtime_prompt(
    prompt: str,
    catalog: SkillCatalog,
    components: dict[str, dict[str, int | str]] | None = None,
) -> RuntimePrompt:
    index = catalog.index()
    offset = prompt.rindex(index)
    owned = {
        "skill_index": {
            "offset": offset,
            "length": len(index),
            "digest": hashlib.sha256(index.encode()).hexdigest(),
        },
        **(components or {}),
    }
    return RuntimePrompt(prompt, owned)


def _runtime_text(loop: AgentLoop) -> str:
    prompt = loop._runtime_prompt.system_prompt
    if isinstance(prompt, str):
        return prompt
    return "".join(
        block.text for block in prompt.content if isinstance(block, TextContent)
    )


def _live_skill_kwargs(home: Path, project: Path) -> dict[str, Path]:
    return {"live_config_home": home, "live_config_project_dir": project}


def _session_loop(
    tmp_path: Path, backend: FakeBackend | None = None
) -> tuple[AgentLoop, SessionManager, Path, Path]:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = discover_session_skills(home=home, project_dir=project)
    manager = SessionManager(home)
    runtime_prompt = _owned_runtime_prompt(f"identity\n\n{catalog.index()}", catalog)
    opened = manager.create(
        provider="codex",
        model="offline",
        cwd=project,
        system_prompt=runtime_prompt.system_prompt,
        prompt_recipe="custom",
        prompt_components=runtime_prompt.prompt_components,
        skill_catalog=catalog,
        auto_project=False,
    )
    loop = AgentLoop(
        backend or FakeBackend([]),
        opened.store,
        skill_catalog=catalog,
        runtime_prompt=runtime_prompt,
        live_config_home=home,
        live_config_project_dir=project,
    )
    loop.manager = manager
    loop.session_metadata = opened.metadata
    return loop, manager, home, project


def _hold_metadata_lock(manager: SessionManager, session_id: str, seconds: float = 2.0):
    ready = threading.Event()
    release = threading.Event()

    def hold() -> None:
        path = manager.sessions_dir / session_id / ".meta.lock"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            ready.set()
            release.wait(seconds)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert ready.wait(1)
    return release, thread


def _install_live_skill(
    home: Path, name: str = "live", description: str = "live description"
) -> None:
    skill = home / "skills" / f"{name}.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{name} body\n",
        encoding="utf-8",
    )


def _write_skill(path: Path, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: live prompt\n---\nlive body\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_live_live_config_ignores_user_skill_marker_and_replaces_owned_index(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    user_block = (
        "<zeta-skills>\nAvailable skills:\n- user: keep this text\n</zeta-skills>"
    )
    home.mkdir(mode=0o700)
    (home / "AGENTS.md").write_text(
        f"home identity before\n{user_block}\nhome identity after\n",
        encoding="utf-8",
    )
    catalog = discover_session_skills(home=home, project_dir=project)
    context = load_project_context(
        cwd=project,
        repo_root=project,
        zeta_home=home,
        catalog=catalog,
        inbox_enabled=False,
    )
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "sessions", cwd=project),
        skill_catalog=catalog,
        runtime_prompt=RuntimePrompt(context.system_prompt, context.prompt_components),
        live_config_home=home,
        live_config_project_dir=project,
    )
    _install_live_skill(home)

    try:
        await loop.refresh_live_config()
        updated = loop._runtime_prompt
        text = "".join(
            block.text
            for block in updated.system_prompt.content
            if isinstance(block, TextContent)
        )
    finally:
        loop.store.close()
        await loop.close()

    assert user_block in text
    assert "live description" in text
    assert text.index(user_block) < text.index("live description")
    for key in ("identity", "skill_index", "default_context"):
        component = updated.prompt_components[key]
        offset = int(component["offset"])
        length = int(component["length"])
        value = text[offset : offset + length]
        assert component["digest"] == hashlib.sha256(value.encode()).hexdigest()


@pytest.mark.asyncio
async def test_live_live_config_discards_stale_plan_prompt(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = discover_session_skills(home=home, project_dir=project)
    prompt = f"identity\n\n{catalog.index()}"
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "sessions", cwd=project),
        skill_catalog=catalog,
        runtime_prompt=_owned_runtime_prompt(prompt, catalog),
        live_config_home=home,
        live_config_project_dir=project,
    )
    _install_live_skill(home)
    scanned = threading.Event()
    release = threading.Event()
    original_prepare = loop._live_config_watcher.prepare

    def paused_prepare(base):
        result = original_prepare(base)
        scanned.set()
        assert release.wait(timeout=10)
        return result

    loop._live_config_watcher.prepare = paused_prepare
    refresh = asyncio.create_task(loop.refresh_live_config())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(scanned.wait, 10), 11)
        loop.set_plan_mode(True)
        release.set()
        await asyncio.wait_for(refresh, 10)

        assert loop.plan_mode is True
        assert "live description" not in _runtime_text(loop)
        assert not any(
            skill.name == "live" for skill in loop.tool_registry.skill_catalog.skills
        )

        await asyncio.wait_for(loop.refresh_live_config(), 10)
        assert loop.plan_mode is True
        assert "live description" in _runtime_text(loop)
    finally:
        release.set()
        if not refresh.done():
            refresh.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(refresh, return_exceptions=True), 10)
        finally:
            try:
                loop.store.close()
                await asyncio.wait_for(loop.close(), 10)
            finally:
                loop.store.close()


@pytest.mark.asyncio
async def test_live_live_config_discards_stale_memory_prompt(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = discover_session_skills(home=home, project_dir=project)
    memory = "memory before"
    prompt = f"identity\n\n{catalog.index()}\n\n{memory}"
    memory_offset = prompt.index(memory)
    runtime_prompt = _owned_runtime_prompt(
        prompt,
        catalog,
        {
            "project_memory": {
                "offset": memory_offset,
                "length": len(memory),
                "digest": hashlib.sha256(memory.encode()).hexdigest(),
            }
        },
    )
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "sessions", cwd=project),
        skill_catalog=catalog,
        runtime_prompt=runtime_prompt,
        live_config_home=home,
        live_config_project_dir=project,
    )
    _install_live_skill(home)
    scanned = threading.Event()
    release = threading.Event()
    original_prepare = loop._live_config_watcher.prepare

    def paused_prepare(base):
        result = original_prepare(base)
        scanned.set()
        assert release.wait(timeout=10)
        return result

    loop._live_config_watcher.prepare = paused_prepare
    refresh = asyncio.create_task(loop.refresh_live_config())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(scanned.wait, 10), 11)
        changed_memory = "memory changed while refresh prepared"
        changed_prompt = prompt.replace(memory, changed_memory)
        changed_offset = changed_prompt.index(changed_memory)
        loop._set_runtime_prompt(
            _owned_runtime_prompt(
                changed_prompt,
                catalog,
                {
                    "project_memory": {
                        "offset": changed_offset,
                        "length": len(changed_memory),
                        "digest": hashlib.sha256(changed_memory.encode()).hexdigest(),
                    }
                },
            )
        )
        release.set()
        await asyncio.wait_for(refresh, 10)

        assert changed_memory in _runtime_text(loop)
        assert "live description" not in _runtime_text(loop)
        assert not any(
            skill.name == "live" for skill in loop.tool_registry.skill_catalog.skills
        )

        await asyncio.wait_for(loop.refresh_live_config(), 10)
        assert changed_memory in _runtime_text(loop)
        assert "live description" in _runtime_text(loop)
    finally:
        release.set()
        if not refresh.done():
            refresh.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(refresh, return_exceptions=True), 10)
        finally:
            try:
                loop.store.close()
                await asyncio.wait_for(loop.close(), 10)
            finally:
                loop.store.close()


@pytest.mark.asyncio
async def test_new_skill_reaches_provider_prompt_after_refresh(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = discover_session_skills(home=home, project_dir=project)
    backend = FakeBackend([ScriptedTurn([TextContent("done")]) for _ in range(2)])
    store = ConversationStore(tmp_path / "sessions", cwd=project)
    loop = AgentLoop(
        backend,
        store,
        skill_catalog=catalog,
        runtime_prompt=_owned_runtime_prompt(f"identity\n\n{catalog.index()}", catalog),
        **_live_skill_kwargs(home, project),
    )
    _install_live_skill(home)

    def system_prompt(call: int) -> str:
        return assistant_text(backend.calls[call][0][0])

    try:
        _ = [event async for event in loop.run_turn("before", origin=MessageOrigin.USER)]
        assert "live description" not in system_prompt(0)
        assert await loop.refresh_live_config() == "skills changed: added live"
        _ = [event async for event in loop.run_turn("after", origin=MessageOrigin.USER)]
        assert "live description" in system_prompt(1)
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_tui_refresh_applies_new_skill_slash_and_refuses_while_busy(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = discover_session_skills(home=home, project_dir=project)
    started = asyncio.Event()
    release = asyncio.Event()

    class HeldBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            inner = FakeBackend.complete.__wrapped__(self, messages, tool_schemas)
            if not started.is_set():
                started.set()
                await await_or_fail(release.wait(), what="release the held turn")
            async for event in inner:
                yield event

    backend = HeldBackend([ScriptedTurn([TextContent("done")]) for _ in range(3)])
    loop = AgentLoop(
        backend,
        ConversationStore(tmp_path / "sessions", cwd=project),
        skill_catalog=catalog,
        runtime_prompt=_owned_runtime_prompt(f"identity\n\n{catalog.index()}", catalog),
        **_live_skill_kwargs(home, project),
    )
    output = StringIO()
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        zeta_home=home,
        project_dir=project,
        console=Console(file=output, force_terminal=False, width=200),
    )

    async def submit(text: str) -> None:
        await await_or_fail(app._handle_prompt_value(text), what=f"submit {text}")

    def user_text(call: int) -> str:
        return assistant_text(
            [m for m in backend.calls[call][0] if m.role is MessageRole.USER][-1]
        )

    try:
        _install_live_skill(home)
        await submit("held turn")
        await await_or_fail(started.wait(), what="held turn start")
        await submit("/refresh")
        assert "refresh unavailable while a turn is running" in output.getvalue()
        assert "live" not in {skill.name for skill in loop.tool_registry.skill_catalog.skills}
        release.set()
        if app._active_task is not None:
            await await_or_fail(app._active_task, what="held turn end")

        await submit("/live request")
        if app._active_task is not None:
            await await_or_fail(app._active_task, what="unrefreshed skill turn")
        assert user_text(1) == "/live request", "a skill outside the snapshot expanded"

        await submit("/refresh")
        assert "skills changed: added live" in output.getvalue()
        await submit("/live request")
        if app._active_task is not None:
            await await_or_fail(app._active_task, what="skill turn")
        assert "live body" in user_text(2)
        assert "request" in user_text(2)
    finally:
        release.set()
        await app.close()
        loop.store.close()
        await loop.close()


async def _hello_live_config(server: ZetaServer):
    reader, writer = await _connect(server)
    await _request(
        reader, writer, 1, "hello",
        {"protocol_version": "1.1", "features": ["live_config_changed"]},
    )
    session = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[
        -1
    ]["result"]["session"]
    return reader, writer, session["session_id"]


@pytest.mark.asyncio
async def test_serve_refresh_applies_new_skill_for_slash_list_then_run(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer, sid = await _hello_live_config(server)

    async def slash(request_id: str, method: str, text: str | None = None) -> list[dict]:
        params = {"session_id": sid} if text is None else {"session_id": sid, "text": text}
        return await _request(reader, writer, request_id, method, params)

    try:
        _install_live_skill(home)
        listed = (await slash("list-1", "slash_list"))[-1]["result"]
        assert "live" not in {command["name"] for command in listed["commands"]}
        unrefreshed = (await slash("run-1", "slash_run", "/live request"))[-1]["result"]
        assert unrefreshed["kind"] == "unknown"

        await send(reader, writer, "refresh", "slash_run", {"session_id": sid, "text": "/refresh"})
        # the event is published in the background; a later response orders after it
        await send(reader, writer, "probe", "status", {})
        frames = await read_until(
            reader, lambda frame: frame.get("id") == "probe", what="status after /refresh"
        )
        (refreshed,) = [frame for frame in frames if frame.get("id") == "refresh"]
        assert refreshed["result"]["text"] == "skills changed: added live"
        changed = [
            frame["params"]["data"] for frame in frames
            if frame.get("params", {}).get("event") == "config_changed"
        ]
        assert len(changed) == 1
        assert changed[0]["changes"]["skills"]["added"] == ["live"]

        listed = (await slash("list-2", "slash_list"))[-1]["result"]
        assert any(
            command["name"] == "live" and command["kind"] == "skill"
            for command in listed["commands"]
        )
        result = (await slash("run-2", "slash_run", "/live request"))[-1]["result"]
        assert result["kind"] == "model_input"
        assert "live body" in result["text"]
        assert "request" in result["text"]
        again = (await slash("refresh-2", "slash_run", "/refresh"))[-1]["result"]
        assert again["text"] == "refresh: no changes"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_refresh_is_refused_while_a_turn_runs(tmp_path: Path) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    started = asyncio.Event()
    release = asyncio.Event()

    class PausedBackend(ServerFakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            inner = super().complete(messages, tool_schemas, control=completion_control())
            async with aclosing(inner):
                async for event in inner:
                    yield event
                    if event.type == StreamEventType.MESSAGE_UPDATE:
                        started.set()
                        await await_or_fail(release.wait(), what="release the held turn")

    server = ZetaServer(
        home=home, cwd=project, port=0, provider="codex",
        backend_factory=lambda *_args: (PausedBackend(delay=0), "offline"),
    )
    reader, writer, sid = await _hello_live_config(server)
    try:
        _install_live_skill(home)
        await _request(reader, writer, 3, "send", {"text": "slow"})
        await await_or_fail(started.wait(), what="held turn start")
        refused = (
            await _request(
                reader, writer, "busy", "slash_run", {"session_id": sid, "text": "/refresh"}
            )
        )[-1]
        assert refused["error"]["code"] == -32004, refused
        loop = server.controllers.attached().runtime.loop
        assert "live" not in {skill.name for skill in loop.tool_registry.skill_catalog.skills}
    finally:
        release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_locked_metadata_does_not_block_skill_commit_or_next_turn(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    loop, manager, home, _ = await asyncio.to_thread(
        lambda: _session_loop(tmp_path, backend)
    )
    # test-contract: seam no public metadata-lock holder seam exists
    release, holder = _hold_metadata_lock(manager, loop.session_metadata.session_id)
    _install_live_skill(home)

    async def refresh_and_run_turn() -> None:
        await loop.refresh_live_config()
        _ = [event async for event in loop.run_turn("next", origin=MessageOrigin.USER)]

    try:
        await asyncio.wait_for(refresh_and_run_turn(), timeout=10)
        catalog = loop.tool_registry.skill_catalog
        assert "live" in {skill.name for skill in catalog.skills}
        assert catalog.find("live").description == "live description"
    finally:
        release.set()
        holder.join(1)
        loop.store.close()
        await loop.close()


@pytest.mark.asyncio
async def test_touch_adopts_metadata_without_reverting_live_prompt(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    loop, manager, home, _ = await asyncio.to_thread(
        lambda: _session_loop(tmp_path, backend)
    )
    original_prompt = loop.session_metadata.system_prompt
    original_catalog = loop.session_metadata.skill_catalog
    _install_live_skill(home)
    await loop.refresh_live_config()

    other = (await asyncio.to_thread(SessionManager(home).open, loop.session_metadata.session_id))
    try:
        await asyncio.to_thread(
            lambda: SessionManager(home).record_override(
                other.metadata, provider=None, model="new-model"
            )
        )
    finally:
        other.store.close()
    await asyncio.to_thread(lambda: manager.touch(loop.session_metadata))

    assert loop.session_metadata.model == "new-model"
    assert loop.session_metadata.system_prompt == original_prompt
    _ = [event async for event in loop.run_turn("next", origin=MessageOrigin.USER)]
    system_text = "\n".join(
        block.text
        for message in backend.calls[0][0]
        if message.role is MessageRole.SYSTEM
        for block in message.content
        if isinstance(block, TextContent)
    )
    assert "live description" in system_text
    saved = manager.read_metadata(loop.session_metadata.session_id)
    assert saved.system_prompt == original_prompt
    assert saved.skill_catalog == original_catalog
    loop.store.close()
    await loop.close()


@pytest.mark.asyncio
async def test_runtime_prompt_does_not_read_session_prompt_components(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = SkillCatalog.empty()
    prompt = f"identity\n\n{catalog.index()}"
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "sessions", cwd=project),
        skill_catalog=catalog,
        runtime_prompt=_owned_runtime_prompt(prompt, catalog),
        live_config_home=home,
        live_config_project_dir=project,
    )

    class StaleSessionMetadata:
        @property
        def prompt_components(self) -> object:
            raise AssertionError("live prompt read persisted prompt components")

    loop.session_metadata = StaleSessionMetadata()
    loop.set_plan_mode(True)
    _install_live_skill(home)
    try:
        await loop.refresh_live_config()
        loop.set_plan_mode(False)
    finally:
        loop.store.close()
        await loop.close()

    assert "live description" in loop.context_assembler.system_prompt.content[0].text


@pytest.mark.asyncio
async def test_concurrent_resume_keeps_live_prompt_components_with_live_config(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = SkillCatalog.empty()
    memory = "project memory"
    prompt = f"identity\n\n{catalog.index()}\n\n{memory}"
    memory_offset = prompt.index(memory)
    memory_digest = hashlib.sha256(memory.encode()).hexdigest()
    manager = SessionManager(home)
    first = await asyncio.to_thread(
        lambda: manager.create(
            provider="codex",
            model="offline",
            cwd=project,
            system_prompt=prompt,
            skill_catalog=catalog,
            project_memory_offset=memory_offset,
            project_memory_length=len(memory),
            project_memory_digest=memory_digest,
            prompt_recipe="custom",
            prompt_components=_owned_runtime_prompt(
                prompt,
                catalog,
                {
                    "project_memory": {
                        "offset": memory_offset,
                        "length": len(memory),
                        "digest": memory_digest,
                    }
                },
            ).prompt_components,
            auto_project=False,
        )
    )
    _install_live_skill(home, "first", "first description")
    second = (await asyncio.to_thread(manager.open, first.metadata.session_id))
    resumed = await asyncio.to_thread(
        lambda: resume_prompt(
            second.metadata,
            manager=manager,
            store=second.store,
            home=home,
            repo_root=project,
            inbox_enabled=False,
            context_loader=lambda **kwargs: (_ for _ in ()).throw(
                AssertionError(f"unexpected default rebuild: {kwargs}")
            ),
            registry=manager.project_registry_state,
        )
    )
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    config = resolve(
        load_settings(home=home).settings,
        cli_provider="codex",
        cli_model="offline",
        cli_yolo=None,
        cli_token_budget=None,
        cli_auto_memory=False,
    )
    runtime = await asyncio.to_thread(
        compose_runtime,
        home=home,
        cwd=project,
        manager=manager,
        config=config,
        provider="codex",
        model="offline",
        project_context=resumed.context,
        backend_builder=lambda *_args, **_kwargs: (backend, "offline"),
        opened=first,
        skill_catalog=resumed.skill_catalog,
        agent_catalog=resumed.agent_catalog,
        auto_project=False,
    )
    second.store.close()
    _install_live_skill(home, "second", "second description")
    try:
        assert await runtime.loop.refresh_live_config() == "skills changed: added second"
        _ = [
            event
            async for event in runtime.loop.run_turn(
                "use both", origin=MessageOrigin.USER
            )
        ]
        system_text = "\n".join(
            block.text
            for message in backend.calls[0][0]
            if message.role is MessageRole.SYSTEM
            for block in message.content
            if isinstance(block, TextContent)
        )
        component = runtime.loop._runtime_prompt.prompt_components["project_memory"]
        offset = int(component["offset"])
        length = int(component["length"])
        assert "first description" in system_text
        assert "second description" in system_text
        assert system_text[offset : offset + length] == memory
        assert component["digest"] == hashlib.sha256(memory.encode()).hexdigest()
    finally:
        runtime.loop.store.close()
        await runtime.loop.close()
        first.store.close()


@pytest.mark.asyncio
async def test_resume_replaces_live_skill_index_and_refreshes_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    catalog = SkillCatalog.empty()
    memory = "old memory"
    prompt = f"identity\n\n{catalog.index()}\n\n{memory}\n"
    memory_offset = prompt.index(memory)
    memory_digest = hashlib.sha256(memory.encode()).hexdigest()
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        lambda: manager.create(
            provider="codex",
            model="offline",
            cwd=project,
            system_prompt=prompt,
            skill_catalog=catalog,
            project_memory_offset=memory_offset,
            project_memory_length=len(memory),
            project_memory_digest=memory_digest,
            prompt_recipe="custom",
            prompt_components=_owned_runtime_prompt(
                prompt,
                catalog,
                {
                    "project_memory": {
                        "offset": memory_offset,
                        "length": len(memory),
                        "digest": memory_digest,
                    }
                },
            ).prompt_components,
            auto_project=False,
        )
    )
    loop = AgentLoop(
        FakeBackend([]),
        opened.store,
        skill_catalog=catalog,
        runtime_prompt=_owned_runtime_prompt(
            prompt,
            catalog,
            {
                "project_memory": {
                    "offset": memory_offset,
                    "length": len(memory),
                    "digest": memory_digest,
                }
            },
        ),
        live_config_home=home,
        live_config_project_dir=project,
    )
    loop.manager = manager
    loop.session_metadata = opened.metadata
    _install_live_skill(home)
    await loop.refresh_live_config()
    assert "live description" in loop.context_assembler.system_prompt.content[0].text
    assert manager.read_metadata(opened.metadata.session_id).system_prompt == prompt
    loop.store.close()
    await loop.close()
    opened.store.close()

    resumed = (await asyncio.to_thread(manager.open, opened.metadata.session_id))
    try:
        result = await asyncio.to_thread(
            lambda: resume_prompt(
                resumed.metadata,
                manager=manager,
                store=resumed.store,
                home=home,
                repo_root=project,
                inbox_enabled=False,
                context_loader=lambda **kwargs: (_ for _ in ()).throw(
                    AssertionError(f"unexpected default rebuild: {kwargs}")
                ),
                registry=manager.project_registry_state,
            )
        )
        component = result.context.prompt_components["project_memory"]
        offset = int(component["offset"])
        length = int(component["length"])
        assert "live description" in result.context.system_prompt
        assert (
            result.context.system_prompt[offset : offset + length] == memory
        )
        assert (
            component["digest"] == hashlib.sha256(memory.encode()).hexdigest()
        )
        saved = manager.read_metadata(opened.metadata.session_id)
        assert saved.system_prompt == result.context.system_prompt
        assert saved.project_memory_offset == offset
        assert saved.project_memory_length == length
        assert saved.project_memory_digest == component["digest"]
        assert saved.skill_catalog[0]["name"] == "live"
    finally:
        resumed.store.close()


def _request_prefix(call: tuple[list, list]) -> tuple[bytes, bytes]:
    messages, schemas = call
    assert messages[0].role is MessageRole.SYSTEM
    return (
        json.dumps(messages[0].to_dict(), ensure_ascii=False).encode(),
        json.dumps(schemas, ensure_ascii=False).encode(),
    )


def _skill_refresh_notices(store: ConversationStore) -> list[str]:
    return [
        block.text
        for message in branch_messages(store)
        if message.role is MessageRole.SYSTEM
        for block in message.content
        if isinstance(block, TextContent) and block.text.startswith("[zeta] skill refresh:")
    ]


@pytest.mark.asyncio
async def test_skill_and_profile_edits_keep_prefix_until_refresh(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    skill = home / "skills" / "alpha.md"
    _install_live_skill(home, "alpha", "old description")
    skills = discover_session_skills(home=home, project_dir=project)
    agents = discover_session_agents(home=home, project_dir=project)
    store = ConversationStore(tmp_path / "session", cwd=project)
    backend = FakeBackend([ScriptedTurn([TextContent(f"reply {n}")]) for n in range(5)])
    loop = AgentLoop(
        backend,
        store,
        registry=ToolRegistry(
            project, session_store=store, skill_catalog=skills, agent_catalog=agents
        ),
        skill_catalog=skills,
        agent_catalog=agents,
        runtime_prompt=_owned_runtime_prompt(f"identity\n\n{skills.index()}", skills),
        **_live_skill_kwargs(home, project),
    )
    events: list[StreamEvent] = []
    # each turn end also sends a live operator notification; this test reads the other rows
    loop.set_background_event_sink(
        lambda event: None if event.type is StreamEventType.OPERATOR_NOTIFICATION else events.append(event)
    )

    async def turn(text: str) -> None:
        async for _ in loop.run_turn(text, origin=MessageOrigin.USER):
            pass

    try:
        await turn("one")
        assert _skill_refresh_notices(store) == [], "turn 1 announced a change"
        stat = skill.stat()
        skill.write_bytes(skill.read_bytes())
        os.utime(skill, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        await turn("two")
        assert _skill_refresh_notices(store) == [], "a same-bytes touch announced a change"

        _install_live_skill(home, "alpha", "new description")
        profile = home / "agents" / "specialist.md"
        profile.parent.mkdir(parents=True)
        profile.write_text(
            "---\nname: specialist\ndescription: focused\n---\nspecialist body\n",
            encoding="utf-8",
        )
        await turn("three")
        await turn("four")

        first = _request_prefix(backend.calls[0])
        assert _request_prefix(backend.calls[1]) == first
        assert _request_prefix(backend.calls[2]) == first, (
            "a skill or profile edit changed the running session's prompt prefix"
        )
        assert _request_prefix(backend.calls[3]) == first
        assert _skill_refresh_notices(store) == [(
            "[zeta] skill refresh: pending: skills changed: updated alpha · "
            "agent profiles changed: added specialist · run /refresh to apply"
        )]
        assert [(event.type, event.data["text"]) for event in events] == [(
            StreamEventType.AGENT_NOTIFICATION, _skill_refresh_notices(store)[0]
        )], "the pending notice did not reach the live surfaces"

        assert await loop.refresh_live_config() == (
            "skills changed: updated alpha\nagent profiles changed: added specialist"
        )
        await turn("five")

        system, schemas = _request_prefix(backend.calls[4])
        assert system != first[0] and schemas != first[1]
        assert b"new description" in system and b"old description" not in system
        agent = next(schema for schema in backend.calls[4][1] if schema["name"] == "agent")
        assert "specialist" in agent["parameters"]["properties"]["agent_type"]["enum"]
        assert _skill_refresh_notices(store)[1:] == [(
            "[zeta] skill refresh: skills changed: updated alpha\n"
            "agent profiles changed: added specialist"
        )]
        # /refresh already showed the applied change live; its stored row adds no live line.
        assert [event.type for event in events] == [
            StreamEventType.AGENT_NOTIFICATION, StreamEventType.CONFIG_CHANGED
        ]
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_tui_shows_the_pending_refresh_notice_live_and_the_applied_change_once(
    tmp_path: Path,
) -> None:
    # mutation: the flush stores the row without the live publish -> no pending line on screen.
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _install_live_skill(home, "alpha", "old description")
    catalog = discover_session_skills(home=home, project_dir=project)
    loop = AgentLoop(
        FakeBackend([ScriptedTurn([TextContent(f"reply {n}")]) for n in range(3)]),
        ConversationStore(tmp_path / "sessions", cwd=project),
        skill_catalog=catalog,
        runtime_prompt=_owned_runtime_prompt(f"identity\n\n{catalog.index()}", catalog),
        **_live_skill_kwargs(home, project),
    )
    output = StringIO()
    app = TUIApp(
        loop, provider="codex", model="offline", zeta_home=home, project_dir=project,
        console=Console(file=output, force_terminal=False, width=200),
    )

    async def submit(text: str) -> None:
        await await_or_fail(app._handle_prompt_value(text), what=f"submit {text}")
        if app._active_task is not None:
            await await_or_fail(app._active_task, what=f"turn {text}")

    try:
        await submit("one")
        _install_live_skill(home, "alpha", "new description")
        await submit("two")
        shown = output.getvalue()
        pending = (
            "[zeta] skill refresh: pending: skills changed: updated alpha · run /refresh to apply"
        )
        assert shown.count(pending) == 1, shown
        assert shown.index("two") < shown.index(pending) < shown.index("reply 1"), shown

        await submit("/refresh")
        await submit("three")
        shown = output.getvalue()
        assert "skills changed: updated alpha" in shown.split(pending, 1)[1], shown
        assert "[zeta] skill refresh: skills changed" not in shown, (
            "the applied change showed a second time at the next turn"
        )
    finally:
        await app.close()
        loop.store.close()
        await loop.close()


@pytest.mark.asyncio
async def test_serve_client_sees_the_pending_refresh_notice_on_the_next_turn(
    tmp_path: Path,
) -> None:
    # mutation: the flush stores the row without the live publish -> the client sees no notice.
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    _install_live_skill(home, "alpha", "old description")
    server = ZetaServer(
        home=home, cwd=project, port=0, provider="codex",
        backend_factory=lambda *_args: (ServerFakeBackend(delay=0), "offline"),
    )
    reader, writer, _sid = await _hello_live_config(server)

    async def turn(request_id: str, text: str) -> list[dict]:
        await send(reader, writer, request_id, "send", {"text": text})
        return await read_until(
            reader,
            lambda frame: frame.get("params", {}).get("event") == "agent_end",
            what=f"turn {text}",
        )

    try:
        await turn("one", "one")
        _install_live_skill(home, "alpha", "new description")
        frames = await turn("two", "two")
        notices = [
            frame["params"]["data"] for frame in frames
            if frame.get("params", {}).get("event") == "sub_agent_receipt"
        ]
        assert [(notice["kind"], notice["text"]) for notice in notices] == [(
            "harness_notice",
            "[zeta] skill refresh: pending: skills changed: updated alpha · run /refresh to apply",
        )], frames
    finally:
        await close_serve(server, writer)
