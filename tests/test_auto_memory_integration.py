from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.credentials import named_account_credentials
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.codex import CodexLoginRequiredError
from zeta.config.settings import load_settings, resolve
from zeta.core.commands.slash_registry import SlashLock
from zeta.core.project_context import ProjectContext
from zeta.core.session import OpenedSession, SessionManager
from zeta.core.slash import create_slash_registry
from zeta.memory.profiles import memory_profile
from zeta.memory.reconciler import ReconciliationResponse
from zeta.oauth import OAuthTokens
from zeta.protocol.types import (
    CompletionBackend,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolSchema,
    with_message_origin,
)
from zeta.providers.completion import owned_completion
from zeta.providers.factory import build_backend
from zeta.runtime.composition import RuntimeComposition, compose_runtime
from zeta.server.connections import ConnectionRegistry
from zeta.server.control import ServeControl
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.server.session_controllers import SessionControllers
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.transcript_search.index import TranscriptIndex
from zeta.tui.app import TUIApp


class _MemoryScriptBackend(CompletionBackend):
    def __init__(self) -> None:
        self.prompts: list[str] = []

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del tools
        prompt = "".join(
            block.text
            for message in messages
            for block in message.content
            if isinstance(block, TextContent)
        )
        self.prompts.append(prompt)
        rows = json.loads(prompt.split("Completed transcript rows:", 1)[1].strip())
        start, end = rows[0]["seq"], rows[-1]["seq"]
        proposal = json.dumps(
            {
                "operations": [
                    {
                        "op": "add",
                        "kind": "decisions",
                        "text": f"Composed range {start}-{end} is recorded.",
                        "sources": [{"seq_start": start, "seq_end": end}],
                        "reason": "durable evidence",
                    }
                ]
            }
        )
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent(proposal)]),
            data={"usage": {"input_tokens": 10, "output_tokens": 5}},
        )


class _LoginRequiredBackend(CompletionBackend):
    def __init__(self) -> None:
        self.calls = 0

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tools
        self.calls += 1
        raise CodexLoginRequiredError("no Codex OAuth login found")
        yield  # pragma: no cover - keep this an async iterator


class _UnusedBackend(CompletionBackend):
    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del messages, tools
        if False:
            yield StreamEvent(StreamEventType.MESSAGE_END)


def _resolve(home: Path, *, cli_auto_memory: bool | None = None):
    settings = load_settings(home=home).settings
    return resolve(
        settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
        cli_auto_memory=cli_auto_memory,
    default_provider="codex",
    )


async def _login_required_composition(
    tmp_path: Path, *, memory_notice=None
) -> tuple[RuntimeComposition, _LoginRequiredBackend]:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    home.mkdir(mode=0o700)
    workspace.mkdir()
    (home / "settings.toml").write_text(
        '[memory]\nmodel = "gpt-5.6-luna"\n', encoding="utf-8"
    )
    config = _resolve(home)
    manager = SessionManager(home)
    project = await asyncio.to_thread(manager.project_registry.create_project, "demo", "scope", workspace)
    await asyncio.to_thread(manager.project_registry.initialize_memory, project.project_id)
    await asyncio.to_thread(
        manager.project_registry._create_entry_memory_for_test, project.project_id, memory_profile("zeta")
    )
    memory_backend = _LoginRequiredBackend()

    def backend_builder(provider: str, model: str | None, **kwargs: object):
        del provider, kwargs
        if model == config.memory_model:
            return memory_backend, model
        return _UnusedBackend(), model or "unused"

    composition = await asyncio.to_thread(
        compose_runtime,
        home=home,
        cwd=workspace,
        manager=manager,
        config=config,
        provider="codex",
        model="unused-main",
        project_context=ProjectContext("system", ()),
        backend_builder=backend_builder,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        auto_project=False,
        project_id=project.project_id,
        memory_notice=memory_notice,
    )
    return composition, memory_backend


def test_memory_settings_defaults_and_overrides(tmp_path: Path) -> None:
    defaults = _resolve(tmp_path)
    assert defaults.memory_auto is True
    assert defaults.memory_model == "gpt-5.6-luna"
    assert defaults.memory_token_threshold == 50_000
    assert defaults.memory_idle_minutes == 10

    (tmp_path / "settings.toml").write_text(
        """[memory]
auto = false
model = "gpt-5.6-terra"
token_threshold = 1234
idle_minutes = 2
""",
        encoding="utf-8",
    )
    configured = _resolve(tmp_path)
    assert configured.memory_auto is False
    assert configured.memory_model == "gpt-5.6-terra"
    assert configured.memory_token_threshold == 1234
    assert configured.memory_idle_minutes == 2
    assert _resolve(tmp_path, cli_auto_memory=True).memory_auto is True


def test_memory_slash_command_dispatches_log_and_undo() -> None:
    calls: list[str] = []
    session = SimpleNamespace(
        slash_memory=lambda args: calls.append(args) or f"memory:{args}",
        slash_lock=SlashLock(),
    )
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())

    assert registry.dispatch(session, "/memory log") == "memory:log"
    assert registry.dispatch(session, "/memory undo") == "memory:undo"
    assert calls == ["log", "undo"]


@pytest.mark.asyncio
async def test_memory_reconciliation_builds_backend_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home.mkdir(mode=0o700)
    named_account_credentials(home, "codex").save(
        OAuthTokens("access", "refresh", 9_999_999_999.0)
    )
    (home / "settings.toml").write_text(
        '[memory]\nmodel = "gpt-5.6-luna"\n', encoding="utf-8"
    )
    config = _resolve(home)
    manager = SessionManager(home)
    project = await asyncio.to_thread(manager.project_registry.create_project, "demo", "scope", workspace)
    await asyncio.to_thread(manager.project_registry.initialize_memory, project.project_id)
    await asyncio.to_thread(
        manager.project_registry._create_entry_memory_for_test, project.project_id, memory_profile("zeta")
    )

    async def no_network(*_args: object, **_kwargs: object) -> ReconciliationResponse:
        return ReconciliationResponse('{"operations": []}', {})

    monkeypatch.setattr(
        "zeta.runtime.composition.complete_reconciliation", no_network
    )
    composition = await asyncio.to_thread(
        compose_runtime,
        home=home,
        cwd=workspace,
        manager=manager,
        config=config,
        provider="codex",
        model="gpt-5.6-luna",
        project_context=ProjectContext("system", ()),
        backend_builder=build_backend,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        auto_project=False,
        project_id=project.project_id,
    )
    try:
        assert composition.memory_reconciler is not None
        await composition.memory_reconciler.invoke("prompt")
    finally:
        await composition.loop.close()


@pytest.mark.asyncio
async def test_composed_runtime_reconciles_real_persisted_trigger_and_notices(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(
        '[memory]\nmodel = "gpt-5.6-luna"\ntoken_threshold = 1\n',
        encoding="utf-8",
    )
    config = _resolve(home)
    manager = SessionManager(home)
    project = await asyncio.to_thread(manager.project_registry.create_project, "demo", "scope", workspace)
    await asyncio.to_thread(manager.project_registry.initialize_memory, project.project_id)
    await asyncio.to_thread(
        manager.project_registry._create_entry_memory_for_test, project.project_id, memory_profile("zeta")
    )
    memory_backend = _MemoryScriptBackend()
    notices: list[str] = []

    def backend_builder(provider: str, model: str | None, **kwargs: object):
        del provider, kwargs
        if model == config.memory_model:
            return memory_backend, model
        return _UnusedBackend(), model or "unused"

    composition = await asyncio.to_thread(
        compose_runtime,
        home=home,
        cwd=workspace,
        manager=manager,
        config=config,
        provider="codex",
        model="unused-main",
        project_context=ProjectContext("system", ()),
        backend_builder=backend_builder,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        auto_project=False,
        project_id=project.project_id,
        memory_notice=notices.append,
    )
    reconciler = composition.memory_reconciler
    assert reconciler is not None
    try:
        first = composition.opened.store.append_message(
            with_message_origin(Message(MessageRole.USER, [TextContent("durable decision one")]), MessageOrigin.USER)
        )
        await reconciler.drain()

        second = composition.opened.store.append_message(
            with_message_origin(Message(MessageRole.USER, [TextContent("durable decision two")]), MessageOrigin.USER)
        )
        assert composition.loop.context_assembler.on_before_eviction is not None
        composition.loop.context_assembler.on_before_eviction(second.seq, second.seq)
        await reconciler.drain()

        project_id = composition.opened.metadata.project_id
        assert project_id is not None
        state = await asyncio.to_thread(manager.project_registry._entry_memory_state, project_id)
        entries = sorted(state.state.entries.values(), key=lambda entry: entry.sources[0].seq_end)
        assert [(entry.text, entry.sources[0].seq_end) for entry in entries] == [
            (f"Composed range {first.seq}-{first.seq} is recorded.", first.seq),
            (f"Composed range {second.seq}-{second.seq} is recorded.", second.seq),
        ]
        assert len(memory_backend.prompts) == 2
        assert notices == []
    finally:
        await composition.loop.close()


@pytest.mark.asyncio
async def test_login_required_notice_renders_in_tui(tmp_path: Path) -> None:
    composition, memory_backend = await _login_required_composition(tmp_path)
    output = StringIO()
    app = TUIApp(
        composition.loop,
        provider="codex",
        model="unused-main",
        console=Console(file=output, force_terminal=False),
    )
    reconciler = composition.memory_reconciler
    assert reconciler is not None
    reconciler.notice = app._print_system
    try:
        message = composition.opened.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("durable fact")]),
                MessageOrigin.USER,
            )
        )
        reconciler.before_eviction(message.seq, message.seq)
        await reconciler.drain()

        rendered = " ".join(Text.from_ansi(output.getvalue()).plain.split())
        assert "automatic project-memory reconciliation paused" in rendered
        assert "model gpt-5.6-luna uses provider codex" in rendered
        assert "zeta accounts login codex <name>" in rendered
        assert "[memory] model" in rendered
        assert "[memory] auto = false" in rendered
        assert memory_backend.calls == 1
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_login_required_notice_is_delivered_to_serve_client(
    tmp_path: Path,
) -> None:
    composition, memory_backend = await _login_required_composition(tmp_path)
    control = object.__new__(ServeControl)
    control.runtime = SimpleNamespace(opened=None)
    controller = SimpleNamespace(features=frozenset({"memory_updated"}))
    control.server = SimpleNamespace(
        connections=SimpleNamespace(controller_metadata=lambda: controller),
        controllers=SessionControllers(control),
    )
    events: list[tuple[str, str | None, dict[str, object]]] = []
    published = asyncio.Event()

    async def notify(
        event: str, session_id: str | None = None, **fields: object
    ) -> None:
        events.append((event, session_id, fields))
        published.set()

    control._notify = notify
    reconciler = composition.memory_reconciler
    assert reconciler is not None
    reconciler.notice = lambda message: control._publish_memory_notice(
        composition.opened.metadata.session_id, message
    )
    try:
        message = composition.opened.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("durable fact")]),
                MessageOrigin.USER,
            )
        )
        reconciler.before_eviction(message.seq, message.seq)
        await reconciler.drain()
        await asyncio.wait_for(published.wait(), 10)

        assert memory_backend.calls == 1
        assert len(events) == 1
        event, session_id, fields = events[0]
        assert event == "memory_updated"
        assert session_id == composition.opened.metadata.session_id
        assert "model gpt-5.6-luna uses provider codex" in fields["message"]
        assert "zeta accounts login codex <name>" in fields["message"]
    finally:
        await composition.loop.close()
        composition.opened.store.close()


async def test_serve_memory_event_requires_negotiated_feature() -> None:
    """The one owner of the feature gate is the connection: _publish_memory_notice
    always routes through session publication, which drops memory_updated for a
    controller that did not negotiate the feature. Assert that on the wire."""

    class _Controller:
        def __init__(self) -> None:
            self.codec = FrameCodec()
            self.frames: list[bytes] = []
            self._write_lock = asyncio.Lock()
            self.server = SimpleNamespace(runtime=SimpleNamespace())

        async def _write_physical(self, frame: bytes) -> bool:
            async with self._write_lock:
                self.frames.append(frame)
                return True

        async def close(self) -> None:
            pass

    async def _memory_frames(features: frozenset[str]) -> list[dict[str, object]]:
        registry = ConnectionRegistry(asyncio.get_running_loop(), lambda *_: None)
        connection = _Controller()
        registry.register(connection)
        registry.negotiate_role(connection, "controller", "1.2", features)
        control = object.__new__(ServeControl)
        control.runtime = SimpleNamespace(opened=None)
        control.server = SimpleNamespace(
            connections=registry, controllers=SessionControllers(control)
        )
        published = asyncio.Event()

        async def notify(event, session_id=None, **fields):
            delivered = await registry.publish_session(
                connection, event, session_id, wait_for_write=True, **fields,
            ).delivered()
            published.set()
            return delivered

        control._notify = notify
        try:
            control._publish_memory_notice(
                "session", "memory update failed: validation error"
            )
            await asyncio.wait_for(published.wait(), 10)
            # flush the claimed-buffering queue to the wire with one plain frame
            hello = connection.codec.notification(
                EventDescriptor.ASSISTANT_DELTA, "session", delta="hello"
            )
            assert await registry.send(connection, hello)
            decoded = [json.loads(frame) for frame in connection.frames]
            return [
                frame["params"]
                for frame in decoded
                if frame.get("params", {}).get("event") == "memory_updated"
            ]
        finally:
            registry.release(connection)
            await registry.aclose()

    negotiated = await _memory_frames(frozenset({"memory_updated"}))
    assert len(negotiated) == 1
    assert negotiated[0]["message"] == "memory update failed: validation error"

    unnegotiated = await _memory_frames(frozenset())
    assert unnegotiated == []


@pytest.mark.asyncio
async def test_attention_fork_composition_cannot_write_project_memory(
    tmp_path: Path,
) -> None:
    from zeta.attention_forks import create_discussion_fork
    from zeta.attention_records import AttentionStore

    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    home.mkdir(mode=0o700)
    workspace.mkdir()
    config = _resolve(home)
    manager = SessionManager(home)
    project = await asyncio.to_thread(manager.project_registry.create_project, "demo", "scope", workspace)
    await asyncio.to_thread(manager.project_registry.initialize_memory, project.project_id)
    await asyncio.to_thread(
        manager.project_registry._create_entry_memory_for_test, project.project_id, memory_profile("zeta")
    )
    original = await asyncio.to_thread(lambda: manager.create(
        provider="codex",
        model="fake",
        cwd=workspace,
        project_id=project.project_id,
        auto_project=False,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    ))
    anchor = original.store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("Choose")])
    )
    record = AttentionStore(original.store.session_dir, writer_epoch=5).request(
        session_id=original.store.session_id,
        project_id=project.project_id,
        entry_id=anchor.id,
        entry_seq=anchor.seq,
        title="Choice",
        why="Choose a direction.",
    )
    fork_id = await asyncio.to_thread(lambda: create_discussion_fork(home, original.store.session_id, record.id))
    fork = (await asyncio.to_thread(manager.open, fork_id))

    def backend_builder(provider: str, model: str | None, **kwargs: object):
        del provider, kwargs
        return _UnusedBackend(), model or "fake"

    before = {
        path.relative_to(home / "projects"): path.read_bytes()
        for path in (home / "projects").rglob("*")
        if path.is_file()
    }
    composition = await asyncio.to_thread(
        compose_runtime,
        home=home,
        cwd=workspace,
        manager=manager,
        config=config,
        provider="codex",
        model="fake",
        project_context=ProjectContext("system", ()),
        backend_builder=backend_builder,
        opened=fork,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    )
    try:
        assert composition.memory_reconciler is None
        assert composition.opened.store.on_persisted_activity is None
        assert composition.loop.context_assembler.on_before_eviction is None
        assert "inbox" not in composition.loop.tool_registry.registered_names
        composition.opened.store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent("fork-only discussion")]),
                MessageOrigin.USER,
            )
        )
        await asyncio.sleep(0)
        after = {
            path.relative_to(home / "projects"): path.read_bytes()
            for path in (home / "projects").rglob("*")
            if path.is_file()
        }
        assert after == before
    finally:
        await composition.loop.close()
        fork.store.close()
        original.store.close()


@pytest.mark.asyncio
async def test_attention_fork_runtime_does_not_enter_project_transcript_index(
    tmp_path: Path,
) -> None:
    from zeta.attention_forks import create_discussion_fork
    from zeta.attention_records import AttentionStore

    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    home.mkdir(mode=0o700)
    workspace.mkdir()
    config = _resolve(home)
    manager = SessionManager(home)
    project = await asyncio.to_thread(manager.project_registry.create_project, "demo", "scope", workspace)
    original = await asyncio.to_thread(lambda: manager.create(
        provider="codex",
        model="fake",
        cwd=workspace,
        project_id=project.project_id,
        auto_project=False,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    ))
    anchor = original.store.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("Choose")])
    )
    record = AttentionStore(original.store.session_dir, writer_epoch=5).request(
        session_id=original.store.session_id,
        project_id=project.project_id,
        entry_id=anchor.id,
        entry_seq=anchor.seq,
        title="Choice",
        why="Choose a direction.",
    )
    fork_id = await asyncio.to_thread(lambda: create_discussion_fork(home, original.store.session_id, record.id))

    def composition_for(opened: OpenedSession, canary: str) -> RuntimeComposition:
        backend = FakeBackend([ScriptedTurn([TextContent(f"answered {canary}")])])

        def backend_builder(provider: str, model: str | None, **kwargs: object):
            del provider, kwargs
            return backend, model or "fake"

        return compose_runtime(
            home=home,
            cwd=workspace,
            manager=manager,
            config=config,
            provider="codex",
            model="fake",
            project_context=ProjectContext("system", ()),
            backend_builder=backend_builder,
            opened=opened,
            skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(),
        )

    normal = await asyncio.to_thread(
        composition_for, original, "normalindexcanary"
    )
    try:
        async for _ in normal.loop.run_turn(
            "normalindexcanary", origin=MessageOrigin.USER
        ):
            pass
        await asyncio.wait_for(
            asyncio.gather(*tuple(normal.loop._tracked_tasks)), 10
        )
    finally:
        await normal.loop.close()

    fork = (await asyncio.to_thread(manager.open, fork_id))
    discussion = await asyncio.to_thread(
        composition_for, fork, "forkonlyindexcanary"
    )
    try:
        async for _ in discussion.loop.run_turn(
            "forkonlyindexcanary", origin=MessageOrigin.USER
        ):
            pass
        await asyncio.wait_for(
            asyncio.gather(*tuple(discussion.loop._tracked_tasks)), 10
        )
    finally:
        await discussion.loop.close()

    index = TranscriptIndex(
        manager.project_registry.root / project.project_id, project.project_id
    )
    assert index.search("normalindexcanary")
    assert index.search("forkonlyindexcanary") == ()


class _HeadlessMemoryBackend(CompletionBackend):
    """Answer the main turn slowly; hold every memory extraction until the process closes it."""

    def __init__(self, memory_prompts: list[str]) -> None:
        self.memory_prompts = memory_prompts

    @owned_completion
    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSchema]
    ) -> AsyncIterator[StreamEvent]:
        del tools
        prompt = "".join(
            block.text
            for message in messages
            for block in message.content
            if isinstance(block, TextContent)
        )
        if "Completed transcript rows:" in prompt:
            self.memory_prompts.append(prompt)
            # test-contract: latency a real extraction request outlasts the close grace
            await asyncio.sleep(30)
        # test-contract: latency a real main turn outlives the memory worker's first step
        await asyncio.sleep(0.5)
        reply = Message(MessageRole.ASSISTANT, [TextContent("done")])
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=reply,
            data={"usage": {"input_tokens": 1, "output_tokens": 1}},
        )


def test_one_shot_resume_leaves_a_large_memory_backlog_to_next_long_lived_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import zeta.memory.auto as auto_module
    from zeta.cli.main import build_parser
    from zeta.core.session import env_home
    from zeta.runtime.headless import run_headless
    from zeta.tui import app as tui_app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    home = env_home()
    manager = SessionManager(home)
    project = manager.project_registry.create_project("demo", "scope", workspace)
    manager.project_registry.initialize_memory(project.project_id)
    manager.project_registry._create_entry_memory_for_test(project.project_id, memory_profile("zeta"))
    memory_prompts: list[str] = []
    monkeypatch.setattr(
        tui_app,
        "build_backend",
        lambda provider, model, **_kwargs: (_HeadlessMemoryBackend(memory_prompts), model or "gpt-5.6-luna"),
    )
    parser = build_parser()
    # the backlog: two turns written while automatic memory was off, so the cursor stays at 0
    for resume, text in (([], "durable decision one"), (["--continue"], "durable decision two")):
        args = parser.parse_args(["--provider", "codex", "--no-auto-memory", *resume, "-p", text])
        assert run_headless(args, args.prompt) == 0
    sessions = [item for item in manager.list_sessions() if item.cwd == str(workspace.resolve())]
    assert len(sessions) == 1
    session_id = sessions[0].session_id

    one_shot = parser.parse_args(["--provider", "codex", "--continue", "-p", "one more"])
    with monkeypatch.context() as patch:
        # test-contract: seam a backlog of more than one request; a one-shot extracts a smaller one
        patch.setattr(auto_module, "_MAX_TRANSCRIPT_CHUNK_BYTES", 64)
        assert run_headless(one_shot, one_shot.prompt) == 0
    capsys.readouterr()

    # a one-shot leaves the backlog alone: no extraction request, so close has nothing to wait on
    assert memory_prompts == []

    # the next long-lived owner still finds the whole backlog behind the cursor and extracts it
    asyncio.run(_long_lived_catch_up(home, workspace, session_id, project.project_id))


async def _long_lived_catch_up(home: Path, workspace: Path, session_id: str, project_id: str) -> None:
    config = _resolve(home)
    manager = SessionManager(home)
    memory_backend = _MemoryScriptBackend()

    def backend_builder(provider: str, model: str | None, **kwargs: object):
        del provider, kwargs
        return memory_backend, model or "unused"

    composition = await asyncio.to_thread(
        compose_runtime,
        home=home,
        cwd=workspace,
        manager=manager,
        config=config,
        provider="codex",
        model="unused-main",
        project_context=ProjectContext("system", ()),
        backend_builder=backend_builder,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        opened=await asyncio.to_thread(manager.open, session_id),
    )
    reconciler = composition.memory_reconciler
    assert reconciler is not None
    try:
        assert reconciler.last_reconciled_seq == 0
        await reconciler.drain()
        assert len(memory_backend.prompts) == 1
        extracted = json.loads(memory_backend.prompts[0].split("Completed transcript rows:", 1)[1].strip())
        texts = json.dumps(extracted)
        for text in ("durable decision one", "durable decision two", "one more"):
            assert text in texts
        assert reconciler.last_reconciled_seq == extracted[-1]["seq"]
    finally:
        await composition.loop.close()
        await asyncio.to_thread(composition.opened.store.close)
