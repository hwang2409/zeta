from tests.support.branch_reads import branch_entries, branch_messages
from zeta.providers.completion import owned_completion
from zeta.skills import SkillCatalog

import asyncio
import json
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from zeta.core.approval import ApprovalPolicy
from zeta.context_accounting import message_token_count
from zeta.core.context import ContextAssembler
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.model_input import ModelInputEnvelope
from zeta.core.slash import (
    SlashStatusSnapshot,
    MODEL_CONTEXT_WINDOWS,
    MODEL_PRICES,
    CompactionSummary,
    SlashStatus,
    UNPRICED_MODEL_IDS,
    UsageTracker,
    UsageSnapshot,
    _format_status,
    compaction_history,
    context_fill_percent,
    create_slash_registry,
    render_context_gauge,
    budget_for_model,
    resolve_session_budget,
)
from zeta.core.commands.slash_registry import SlashLock
from zeta.context_eviction.token_estimates import estimated_tokens
from zeta.core.store import ConversationStore
from zeta.core.store._rows import TranscriptRows
from zeta.runtime.loop import AgentLoop
from zeta.providers import PROVIDER_MODELS
from zeta.protocol.usage import normalize_usage
from zeta.skills import discover_session_skills
from zeta.tui import layout
from zeta.tui.app import TUIApp
from zeta.tui.composer import build_key_bindings
from zeta.tui.composer import ComposerCompleter, DollarSkillCompleter, SlashCompleter
from zeta.tui.user import displayed_user_text
from zeta.memory.user_authorization import MemoryMutationAuthorization
from zeta.project_memory_commands import run_memory_command
from tests.test_auto_memory import _proposal, _runner, _write_transcript
from zeta.protocol.types import (
    with_message_origin,
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolUseContent,
)


@dataclass(frozen=True, slots=True)
class FakeSlashSession:
    status: SlashStatus
    slash_lock: SlashLock = field(default_factory=SlashLock)

    def slash_status_input(self, args: str) -> tuple[bool, SlashStatusSnapshot]:
        del args
        return False, SlashStatusSnapshot(self.status, (), estimated_tokens)

    def slash_status(self) -> SlashStatus:
        return self.status


def session() -> FakeSlashSession:
    return FakeSlashSession(
        SlashStatus(
            session_id="session-1",
            provider="codex",
            model="offline",
            retained_tail=8,
            tokens_used_this_session=123,
            tokens_in_current_context=45,
            compaction_marker_count=2,
            pending_approvals=("approval-1 (write)",),
            cache_read_input_tokens=50,
            cache_creation_input_tokens=25,
            uncached_input_tokens=25,
            output_tokens_this_session=4,
        )
    )


def _write_skill(path: Path, name: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: {name} description\n---\n\n{body}\n",
        encoding="utf-8",
    )


def test_ollama_context_budgets_are_known_and_capped() -> None:
    assert budget_for_model("ollama", "qwen3:4b") == 40_960
    assert budget_for_model("ollama", "qwen3:4b-instruct") == 32_768
    assert resolve_session_budget(0, False, "ollama", "qwen3:4b", None) == (
        40_960,
        False,
    )
    assert resolve_session_budget(0, False, "ollama", "qwen3:4b", 8_192) == (
        8_192,
        True,
    )
    assert resolve_session_budget(0, False, "ollama", "qwen3:4b", 100_000) == (
        40_960,
        True,
    )
    assert resolve_session_budget(100_000, True, "ollama", "qwen3:4b", None) == (
        40_960,
        True,
    )
    assert resolve_session_budget(100_000, True, "ollama", "qwen3:4b-instruct", None) == (
        32_768,
        True,
    )
    assert resolve_session_budget(16_000, True, "ollama", "qwen3:4b-instruct", None) == (
        16_000,
        True,
    )
    assert resolve_session_budget(
        100_000, True, "ollama", "locally-created-model", None
    ) == (100_000, True)


def test_skill_slash_commands_follow_collision_precedence(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write_skill(home / "skills" / "review.md", "review", "home review")
    _write_skill(home / "skills" / "custom.md", "custom", "home custom")
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "project review")
    _write_skill(project / ".zeta" / "skills" / "status.md", "status", "shadowed")
    _write_skill(project / ".zeta" / "skills" / "unique.md", "unique", "unique body")
    command_dir = home / "commands"
    command_dir.mkdir(parents=True)
    (command_dir / "custom.md").write_text("custom command", encoding="utf-8")

    registry = create_slash_registry(
        zeta_home=home,
        project_dir=project,
        skill_catalog=discover_session_skills(home=home, project_dir=project),
    )

    result = registry.dispatch(session(), "/unique")
    assert isinstance(result, ModelInputEnvelope)
    assert result.text == "unique body"
    assert registry.dispatch(session(), "/status") is not None
    assert registry.input_for_model("/custom").text == "custom command"
    assert "ignored skill" in "\n".join(registry.notices)
    assert any("shadows built-in /status" in notice for notice in registry.notices)
    assert any(
        "shadows custom command /custom" in notice for notice in registry.notices
    )


def test_skill_commands_appear_in_completer_with_source_badge(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "unique.md", "unique", "unique body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )

    completions = list(
        SlashCompleter(registry).get_completions(
            Document("/uni"), CompleteEvent(completion_requested=True)
        )
    )

    assert len(completions) == 1
    assert completions[0].text == "unique"
    assert "[project] unique description" in str(completions[0].display_meta)


def test_dollar_skill_at_start_matches_slash_skill(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )

    dollar = registry.dispatch(session(), "$review this branch")
    slash = registry.dispatch(session(), "/review this branch")

    assert dollar.text == slash.text
    assert dollar.origin is slash.origin
    assert dollar.display_text == "$review this branch"
    assert slash.display_text == "/review this branch"
    assert dollar.text == "review body\n\nUser request:\nthis branch"
    assert isinstance(dollar, ModelInputEnvelope)
    assert dollar.display_text == "$review this branch"
    assert isinstance(slash, ModelInputEnvelope)
    assert slash.display_text == "/review this branch"


def test_skill_invocation_keeps_trailing_request_text(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )

    for value in ("/review PR 123\nfocus on tests", "$review PR 123\nfocus on tests"):
        result = registry.dispatch(session(), value)
        assert isinstance(result, ModelInputEnvelope)
        assert result.text == "review body\n\nUser request:\nPR 123\nfocus on tests"

    for value in ("/review", "$review", "/review   ", "$review\n"):
        result = registry.dispatch(session(), value)
        assert isinstance(result, ModelInputEnvelope)
        assert result.text == "review body"


def test_inline_dollar_skills_load_in_mention_order_and_dedupe(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    _write_skill(project / ".zeta" / "skills" / "test.md", "test", "test body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )

    result = registry.dispatch(
        session(), "please $review then $test and $review this branch"
    )

    assert isinstance(result, ModelInputEnvelope)
    assert result.text == (
        "review body\n\ntest body\n\n"
        "User request:\nplease $review then $test and $review this branch"
    )


@pytest.mark.parametrize(
    "value",
    [
        "$5",
        "$HOME",
        "$(cmd)",
        "${VAR}",
        "a$review",
        "$unknown-skill",
        "please `$review` this",
        "please ```\n$review\n``` this",
        "! echo $review",
        "!! echo $review",
    ],
)
def test_non_skill_dollar_tokens_stay_literal(tmp_path: Path, value: str) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )

    assert registry.dispatch(session(), value) is None
    assert registry.input_for_model(value).text == value


def test_dollar_completion_lists_only_skills_and_filters_mid_message(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    _write_skill(project / ".zeta" / "skills" / "research.md", "research", "research body")
    command_dir = project / ".zeta" / "commands"
    command_dir.mkdir(parents=True)
    (command_dir / "report.md").write_text("report command", encoding="utf-8")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )
    registry.set_mcp_prompts(
        [("remote", "remote prompt", object())]  # type: ignore[list-item]
    )

    completions = list(
        ComposerCompleter(registry).get_completions(
            Document("please $rev"), CompleteEvent(completion_requested=True)
        )
    )

    assert [
        (item.text, item.display[0][1], item.display_meta[0][1])
        for item in completions
    ] == [("review ", "$review", "[project] review description")]
    all_names = {
        item.text.strip()
        for item in DollarSkillCompleter(registry).get_completions(
            Document("$"), CompleteEvent(completion_requested=True)
        )
    }
    assert all_names == {"review", "research"}
    assert {"status", "report", "remote"}.isdisjoint(all_names)


def test_dollar_completion_acceptance_adds_space_and_shell_mode_is_excluded(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )
    completer = ComposerCompleter(registry)
    buffer = Buffer(completer=completer, document=Document("please $rev"))
    completion = next(
        completer.get_completions(
            buffer.document, CompleteEvent(completion_requested=True)
        )
    )

    buffer.apply_completion(completion)

    assert buffer.text == "please $review "
    assert list(
        completer.get_completions(
            Document("! echo $rev"), CompleteEvent(completion_requested=True)
        )
    ) == []


def test_slash_completion_is_unchanged_when_dollar_skills_are_enabled(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )

    completions = list(
        ComposerCompleter(registry).get_completions(
            Document("/sta"), CompleteEvent(completion_requested=True)
        )
    )

    assert [(item.text, item.display[0][1]) for item in completions] == [
        ("status", "/status")
    ]


@pytest.mark.asyncio
async def test_inline_dollar_skill_request_is_sent_and_persisted(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    catalog = discover_session_skills(project_dir=project)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=project)
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=catalog),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        console=Console(file=StringIO(), force_terminal=False),
    )

    await app._handle_prompt_value("please $review this branch")
    assert app._active_task is not None
    await asyncio.wait_for(app._active_task, 10)

    expected = "review body\n\nUser request:\nplease $review this branch"
    sent = next(
        message for message in backend.calls[0][0] if message.role is MessageRole.USER
    )
    persisted = next(
        message for message in branch_messages(store) if message.role is MessageRole.USER
    )
    assert sent.content[0].text == expected
    assert persisted.content[0].text == expected
    assert displayed_user_text(persisted) == "please $review this branch"
    assert (
        persisted.metadata[MESSAGE_ORIGIN_METADATA]
        == MessageOrigin.SKILL_EXPANSION
    )
    await app.close()


@pytest.mark.asyncio
async def test_failed_skill_slash_settle_cancels_its_entry_and_close_cancels_switch_wait(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    store = ConversationStore(tmp_path / "sessions", cwd=project)
    app = TUIApp(
        AgentLoop(
            backend, store, skill_catalog=discover_session_skills(project_dir=project)
        ),
        provider="codex",
        model="offline",
        zeta_home=tmp_path / "home",
        console=Console(file=StringIO(), force_terminal=False),
    )
    prepare = app._prepare_user_message

    async def fail_prepare(*args: object, **kwargs: object) -> object:
        raise OSError("staged attachment unlink failed")

    try:
        app._prepare_user_message = fail_prepare
        failed = asyncio.create_task(app._submissions.submit_text("/review this"))
        done, _ = await asyncio.wait({failed}, timeout=10)
        assert failed in done, "a failed skill settle left its submission unacknowledged"
        app._prepare_user_message = prepare
        await asyncio.wait_for(app._submissions.submit_text("next prompt"), 10)
        assert app._active_task is not None
        await asyncio.wait_for(app._active_task, 10)
        assert len(backend.calls) == 1

        app._account_switch_pending = True
        app._account_switch_finished.clear()
        await asyncio.wait_for(app._submissions.submit_text("after switch"), 10)
        waiter = app._submissions._account_switch_waiter
        assert waiter is not None
    finally:
        await asyncio.wait_for(app.close(), 10)
    assert waiter.done()


def test_help_documents_both_skill_invocation_forms(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_skill(project / ".zeta" / "skills" / "review.md", "review", "review body")
    registry = create_slash_registry(
        project_dir=project,
        skill_catalog=discover_session_skills(project_dir=project),
    )

    assert "skills (use /name or $name; $name also works inline):" in registry.help_text()
    assert "/review" in registry.help_text()


def test_directory_skill_slash_load_reports_resource_directory(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "bundle"
    _write_skill(skill_dir / "SKILL.md", "bundle", "bundle body")
    catalog = discover_session_skills(home=tmp_path)
    registry = create_slash_registry(skill_catalog=catalog)

    result = registry.dispatch(session(), "/bundle")

    assert isinstance(result, ModelInputEnvelope)
    assert result.text == (
        "bundle body\n\nSkill resources directory: "
        f"{skill_dir.resolve()}"
    )


@pytest.mark.asyncio
async def test_status_returns_live_required_fields(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions", session_id="test-xyz-123")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("old")]), MessageOrigin.USER))
    store.append_compaction_marker("summary", 1, 1)
    store.append_compaction_marker("summary 2", 1, 1)
    backend = FakeBackend([])
    policy = ApprovalPolicy(store=store)
    loop = AgentLoop(
        backend,
        store,
        approval_policy=policy,
        retained_tail=17,
skill_catalog=SkillCatalog.empty(),
    )
    await loop.context_assembler.assemble()
    loop.explicit_finish = True
    loop.context_assembler.record_usage(
        {
            "total_tokens": 321,
            "cache_read_input_tokens": 50,
            "cache_creation_input_tokens": 25,
            "input_tokens": 25,
            "output_tokens": 4,
        }
    )
    calls = [
        ToolCall("approval-live-1", "write", {}),
        ToolCall("approval-live-2", "write", {}),
    ]
    store.append_message_with_approval_requests(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(call) for call in calls],
        ),
        [(call.id, call) for call in calls],
    )
    app = TUIApp(
        loop,
        provider="provider-live",
        model="model-live",
        approval_policy=policy,
    )
    output = await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(app, "/status")

    assert output is not None
    assert f"session_id: {store.session_id}" in output
    assert f"provider: {app.provider}" in output
    assert f"model: {app.model}" in output
    assert "vim_mode: on" in output
    assert "explicit_finish: on" in output
    assert "max_agent_depth: 3" in output
    assert f"retained_tail: {loop.context_assembler.retained_tail}" in output
    assert (
        f"tokens_used_this_session: {loop.context_assembler.tokens_used_this_session}"
    ) in output
    assert (
        f"tokens_in_current_context: {loop.context_assembler.display_context_tokens}"
    ) in output
    assert f"compaction_marker_count: {store.compaction_marker_count()}" in output
    assert "compaction_marker_count: 2" in output
    assert "live_pending_approvals: 2" in output
    assert "  cache_read_tokens: 50" in output
    assert "  cache_write_tokens: 25" in output
    assert "  input_tokens: 25" in output
    assert "  cache_hit_rate: 50.0%" in output
    assert "  output_tokens: 4" in output
    assert "prompt_cache_" not in output
    assert "child_" not in output



def _compaction_token_count(message: Message) -> int:
    # Module level: /status passes the counter to its worker thread.
    if message.role is MessageRole.COMPACTION or message.metadata.get(
        "compaction_summary"
    ):
        return 1
    return 40

@pytest.mark.asyncio
async def test_status_counts_compaction_usage(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(
                [TextContent("first")],
                usage={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            ),
            ScriptedTurn(
                [TextContent("summary")],
                usage={"input_tokens": 30, "output_tokens": 3, "total_tokens": 33},
            ),
            ScriptedTurn(
                [TextContent("second")],
                usage={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
            ),
        ]
    )
    store = ConversationStore(tmp_path / "sessions")
    assembler = ContextAssembler(
        store,
        backend=backend,
        token_budget=164,
        retained_tail=1,
        token_counter=_compaction_token_count,
    )
    loop = AgentLoop(backend, store, context_assembler=assembler, skill_catalog=SkillCatalog.empty())
    app = TUIApp(loop, provider="claude", model="claude-sonnet-4-6")

    await app._consume_turn("first")
    await app._consume_turn("second")

    output = await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(app, "/status")

    assert output is not None
    assert "tokens_used_this_session: 70" in output
    assert [
        (snapshot.turn, snapshot.input_tokens, snapshot.output_tokens)
        for snapshot in app.slash_status().usage_history
    ] == [(1, 10, 2), (2, 20, 5)]
    pricing = MODEL_PRICES["claude"]["claude-sonnet-4-6"]
    assert pricing is not None
    expected_cost = (
        sum(
            snapshot.input_tokens * pricing.input
            + snapshot.cache_read_input_tokens * pricing.cache_read
            + snapshot.cache_creation_input_tokens * (pricing.cache_write or 0)
            + snapshot.output_tokens * pricing.output
            for snapshot in app.slash_status().usage_cost_by_model
        )
        / 1_000_000
    )
    assert f"estimated_cost_usd: ${expected_cost:.6f}" in output


@pytest.mark.asyncio
async def test_manual_compact_avoids_summarization_cost(tmp_path: Path) -> None:
    def token_count(message: Message) -> int:
        if (
            message.role is MessageRole.COMPACTION
            or message.metadata.get("compaction_summary")
            or message.metadata.get("context_evicted")
        ):
            return 1
        return 40

    backend = FakeBackend(
        [
            ScriptedTurn(
                [TextContent("first")],
                usage={"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
            ),
            ScriptedTurn(
                [TextContent("summary")],
                usage={"input_tokens": 40, "output_tokens": 2, "total_tokens": 42},
            ),
        ]
    )
    store = ConversationStore(tmp_path / "sessions")
    assembler = ContextAssembler(
        store,
        backend=backend,
        token_budget=1_000_000,
        retained_tail=1,
        token_counter=token_count,
    )
    loop = AgentLoop(backend, store, context_assembler=assembler, skill_catalog=SkillCatalog.empty())
    app = TUIApp(loop, provider="claude", model="claude-sonnet-4-6")

    await app._consume_turn("first")
    baseline_input = assembler.uncached_input_tokens_this_session
    baseline_output = assembler.output_tokens_this_session
    assert await app.slash_compact() != "compact: nothing to compact"

    per_model = {
        snapshot.model: snapshot for snapshot in app.slash_status().usage_cost_by_model
    }
    snapshot = per_model["claude-sonnet-4-6"]
    assert snapshot.input_tokens == baseline_input
    assert snapshot.output_tokens == baseline_output
    assert len(backend.calls) == 1


@pytest.mark.asyncio
async def test_resumed_status_shows_stored_request_estimate_until_compact(
    tmp_path: Path,
) -> None:
    from tests.support.owned import await_or_fail

    def assembler(store: ConversationStore, backend: FakeBackend) -> ContextAssembler:
        return ContextAssembler(
            store,
            backend=backend,
            token_budget=1_000_000,
            retained_tail=1,
            token_counter=_compaction_token_count,
        )

    def toolbar(app: TUIApp) -> str:
        return "".join(text for _style, text in layout.status_toolbar(app, 160))

    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())
    root = tmp_path / "sessions"
    backend = FakeBackend(
        [ScriptedTurn([TextContent("one")]), ScriptedTurn([TextContent("two")])]
    )
    store = ConversationStore(root)
    loop = AgentLoop(
        backend, store, context_assembler=assembler(store, backend),
        skill_catalog=SkillCatalog.empty(),
    )
    app = TUIApp(loop, provider="claude", model="claude-haiku-4-5")
    try:
        await app._consume_turn("first")
        await app._consume_turn("second")
        stored = branch_messages(store)[-1].metadata["context_estimate_tokens"]
        live = await registry.dispatch(app, "/status")
    finally:
        await asyncio.wait_for(app.close(), 10)
        store.close()
    assert isinstance(stored, int)
    assert f"tokens_in_current_context: {stored}\n" in live

    resumed_backend = FakeBackend([ScriptedTurn([TextContent("summary")])])
    resumed_store = ConversationStore(root, session_id=store.session_id)
    resumed_assembler = assembler(resumed_store, resumed_backend)
    resumed = TUIApp(
        AgentLoop(
            resumed_backend, resumed_store, context_assembler=resumed_assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-haiku-4-5",
    )
    try:
        status = await registry.dispatch(resumed, "/status")
        assert f"tokens_in_current_context: {stored}\n" in status
        assert f" {stored} (0%) " in toolbar(resumed)

        # a /compact after the stored request is newer, so its count wins
        assert await resumed.slash_compact() != "compact: nothing to compact"
        compacted = resumed_assembler.last_context
        assert compacted is not None and compacted.token_count < stored
        assert resumed_store.latest_compaction_marker().data.get("kind", "summary") == "summary"
        status = await registry.dispatch(resumed, "/status")
        assert f"tokens_in_current_context: {compacted.token_count}\n" in status
        assert f" {compacted.token_count} (0%) " in toolbar(resumed)
    finally:
        await asyncio.wait_for(resumed.close(), 10)
        resumed_store.close()

    # a summary marker stores no accounting: the next resume shows the same count
    again_store = ConversationStore(root, session_id=store.session_id)
    again = TUIApp(
        AgentLoop(
            FakeBackend([]), again_store,
            context_assembler=assembler(again_store, FakeBackend([])),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-haiku-4-5",
    )
    try:
        status = await registry.dispatch(again, "/status")
        assert f"tokens_in_current_context: {compacted.token_count}\n" in status, (
            "resume after a summary /compact lost the context count"
        )
        assert f" {compacted.token_count} (0%) " in toolbar(again)
    finally:
        await await_or_fail(again.close(), what="second resumed app close")
        again_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["no-op assembly", "resume after compact", "summary request"]
)
async def test_status_context_keeps_the_request_estimate_until_a_compaction(
    tmp_path: Path, case: str
) -> None:
    from tests.support.owned import await_or_fail

    def assembler(store: ConversationStore, backend: FakeBackend) -> ContextAssembler:
        return ContextAssembler(
            store,
            backend=backend,
            token_budget=1_000_000,
            retained_tail=1,
            token_counter=_compaction_token_count,
        )

    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())
    root = tmp_path / "sessions"
    backend = FakeBackend(
        [
            ScriptedTurn([TextContent("one")]),
            ScriptedTurn([TextContent("two")]),
            ScriptedTurn([TextContent("summary")]),
        ]
    )
    store = ConversationStore(root)
    live = assembler(store, backend)
    app = TUIApp(
        AgentLoop(
            backend, store, context_assembler=live, skill_catalog=SkillCatalog.empty()
        ),
        provider="claude",
        model="claude-haiku-4-5",
    )
    shown_during_summary: list[int | None] = []
    complete = backend.complete

    def observed_complete(messages, tool_schemas, **kwargs):
        shown_during_summary.append(live.display_context_tokens)
        return complete(messages, tool_schemas, **kwargs)

    try:
        await app._consume_turn("first")
        await app._consume_turn("second")
        stored = branch_messages(store)[-1].metadata["context_estimate_tokens"]
        assert isinstance(stored, int)
        if case == "no-op assembly":
            # a non-dispatching assembly that compacts nothing replaces no request
            store.append_message(Message(MessageRole.ASSISTANT, [TextContent("note")]))
            context = await live.assemble_context()
            assert context.token_count != stored
            status = await registry.dispatch(app, "/status")
            assert f"tokens_in_current_context: {stored}\n" in status
        elif case == "summary request":
            backend.complete = observed_complete
            assert await app.slash_compact() != "compact: nothing to compact"
            # the bar never shows the summary prompt size during compaction
            assert shown_during_summary == [stored]
        else:
            assert await app.slash_compact() != "compact: nothing to compact"
    finally:
        await await_or_fail(app.close(), what="live app close")
        store.close()
    if case != "resume after compact":
        return

    resumed_backend = FakeBackend([])
    resumed_store = ConversationStore(root, session_id=store.session_id)
    resumed_assembler = assembler(resumed_store, resumed_backend)
    resumed = TUIApp(
        AgentLoop(
            resumed_backend, resumed_store, context_assembler=resumed_assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="claude",
        model="claude-haiku-4-5",
    )
    try:
        # the stored estimate predates the newer compaction marker
        status = await registry.dispatch(resumed, "/status")
        assert f"tokens_in_current_context: {stored}\n" not in status
        context = await resumed_assembler.assemble_context()
        status = await registry.dispatch(resumed, "/status")
        assert f"tokens_in_current_context: {context.token_count}\n" in status
    finally:
        await await_or_fail(resumed.close(), what="resumed app close")
        resumed_store.close()


@pytest.mark.asyncio
async def test_errored_turn_usage_does_not_leak_to_next_model(tmp_path: Path) -> None:
    class _ErrorBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            self.calls.append((list(messages), list(tool_schemas)))
            yield StreamEvent(
                StreamEventType.MESSAGE_END,
                message=Message(
                    role=MessageRole.ASSISTANT, content=[TextContent("boom")]
                ),
                data={
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 5,
                        "total_tokens": 105,
                    }
                },
            )
            raise RuntimeError("backend exploded after usage")

    store = ConversationStore(tmp_path / "sessions")
    error_backend = _ErrorBackend([])
    loop = AgentLoop(error_backend, store, skill_catalog=SkillCatalog.empty())
    app = TUIApp(loop, provider="claude", model="claude-sonnet-4-6")

    await app._consume_turn("first")

    app.model = "claude-opus-4-6"
    per_model = {
        snapshot.model: snapshot for snapshot in app.slash_status().usage_cost_by_model
    }
    assert "claude-sonnet-4-6" in per_model
    assert "claude-opus-4-6" not in per_model
    assert per_model["claude-sonnet-4-6"].input_tokens == 100


def test_usage_cost_keeps_all_turns_outside_bounded_trend() -> None:
    class Counters:
        uncached_input_tokens_this_session = 0
        output_tokens_this_session = 0
        cache_read_input_tokens_this_session = 0
        cache_creation_input_tokens_this_session = 0

    counters = Counters()
    tracker = UsageTracker(counters)
    for _ in range(9):
        counters.uncached_input_tokens_this_session += 1_000_000
        tracker.record(StreamEventType.TURN_END, "claude-sonnet-4-6")

    status = replace(
        session().status,
        provider="claude",
        model="claude-sonnet-4-6",
        usage_history=tracker.history,
        usage_cost_by_model=tracker.cost_by_model,
    )
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(FakeSlashSession(status), "/status")

    assert output is not None
    assert len(tracker.history) == 8
    assert "estimated_cost_usd: $27.000000" in output


@pytest.mark.asyncio
async def test_memory_retry_refused_while_scanner_blocked(tmp_path: Path) -> None:
    calls = 0

    async def invoke(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return _proposal(prompt)

    runner, registry, project_id, _notices = await asyncio.to_thread(
        _runner,
        tmp_path,
        invoke,
        transcript_count=1,
        minimum_interval=0,
        retry_backoff_seconds=0,
    )
    runner.state.record_failure(
        seq_start=1, seq_end=1, validation_summary="terminal failure", reason="test",
        usage={}, retry_backoff_seconds=0, now=0,
        occurred_at="2026-10-07T00:00:00+00:00", terminal=True,
    )
    receipt = runner.terminal_receipts()[0]
    runner.session_dir.joinpath("conversation.jsonl").write_bytes(
        b'{"seq": 1, "id": "m1", "parent_id": null, "type": "message", "data": {}}\n'
        b"{not json}\n"
    )
    runner.activity(1)
    await runner.drain()
    before = runner.position_path.read_bytes()

    refused = await asyncio.to_thread(
        run_memory_command,
        registry,
        project_id,
        f"retry {receipt.key}",
        runner,
        MemoryMutationAuthorization.direct_slash(),
    )
    assert "memory retry refused" in refused
    assert "malformed conversation row" in refused
    assert "seq 2" in refused
    assert runner.position_path.read_bytes() == before

    path = runner.session_dir / "conversation.jsonl"
    path.unlink()
    _write_transcript(runner.session_dir, 1)
    runner.activity(1)
    await runner.drain()
    queued = await asyncio.to_thread(
        run_memory_command,
        registry,
        project_id,
        f"retry {receipt.key}",
        runner,
        MemoryMutationAuthorization.direct_slash(),
    )
    assert queued == f"memory retry queued: {receipt.key}"
    await runner.drain()
    assert calls == 1


@pytest.mark.asyncio
async def test_retention_pin_shared_dispatch_renders_real_tui_output(tmp_path: Path) -> None:
    from tests.support.owned import owned_app
    from zeta.core.session import SessionManager

    manager = SessionManager(tmp_path)
    current = await asyncio.to_thread(
        manager.create, provider="codex", model="offline", cwd=tmp_path
    )
    loop = AgentLoop(FakeBackend([]), current.store, skill_catalog=SkillCatalog.empty())
    rendered = StringIO()
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        zeta_home=tmp_path,
        console=Console(file=rendered, force_terminal=False, width=200),
    )
    async with owned_app(app):
        for command, expected in (("/pin", "session pinned"), ("/unpin", "session unpinned")):
            output = await app._slash_commands.dispatch(app, command)
            assert output == expected
            app._handle_slash_output(output)
    assert "system · session pinned" in rendered.getvalue()
    assert "system · session unpinned" in rendered.getvalue()


@pytest.mark.asyncio
async def test_memory_recovery_and_guarded_undo_use_real_tui_and_serve_slash_paths() -> None:
    class Registry:
        memory_transactions = SimpleNamespace(
            read=lambda project_id: SimpleNamespace(format=1)
        )

        def undo_memory(
            self, project_id: str, *, expected_current: str | None = None
        ) -> list[tuple[str, str]]:
            assert project_id == "project"
            if expected_current != "v1":
                return [("state.md", "erased later content")]
            raise ProjectRegistryError(
                "memory changed since this suggestion; review /memory log"
            )

        def memory_log(self, project_id: str, *, limit: int = 100) -> list[dict[str, object]]:
            return []

        def ensure_memory_supported(self, project_id: str) -> None:
            pass

        def accept_memory(self, project_id: str, name: str) -> list[tuple[str, str]]:
            return []

    class Reconciler:
        def __init__(self) -> None:
            self.resumed: list[tuple[str, str]] = []

        async def resume_recovery(self, root: str, quarantine: str) -> str:
            self.resumed.append((root, quarantine))
            return "memory recovery resumed"

    from zeta.project_errors import ProjectRegistryError
    from zeta.server.slash_commands import ServerSlashSession
    from zeta.tui.slash_handlers import SlashHandlerMixin

    reconciler = Reconciler()
    registry = Registry()
    tui = SimpleNamespace(
        loop=SimpleNamespace(
            project_registry=registry,
            session_metadata=SimpleNamespace(project_id="project"),
            memory_reconciler=reconciler,
        )
    )
    runtime = SimpleNamespace(
        metadata=SimpleNamespace(project_id="project"),
        manager=SimpleNamespace(project_registry=registry),
        loop=SimpleNamespace(memory_reconciler=reconciler),
    )

    tui_resume = await SlashHandlerMixin.slash_memory(
        tui, "recovery root quarantine resume"
    )
    serve_resume = await ServerSlashSession(runtime).slash_memory(
        "recovery root quarantine resume"
    )
    assert tui_resume == serve_resume == "memory recovery resumed"
    assert reconciler.resumed == [("root", "quarantine"), ("root", "quarantine")]

    tui_undo = await SlashHandlerMixin.slash_memory(tui, "undo v1")
    serve_undo = await ServerSlashSession(runtime).slash_memory("undo v1")
    assert tui_undo == serve_undo == (
        "memory: memory changed since this suggestion; review /memory log"
    )


@pytest.mark.parametrize("bad_row", [b'{"broken":\n', b'{"broken":'])
@pytest.mark.asyncio
async def test_epoch_two_tui_repair_command_returns_upgrade_message(
    tmp_path: Path,
    bad_row: bytes,
) -> None:
    from tests.support.owned import await_or_fail, owned_app
    from tests.support.submissions import await_submission_pipeline
    from zeta.core.session import SessionManager

    (tmp_path / "storage-format.json").write_text('{"writer_epoch":2}\n')
    manager = SessionManager(tmp_path)
    current = await await_or_fail(
        asyncio.to_thread(
            manager.create,
            provider="codex",
            model="offline",
            cwd=tmp_path,
            auto_project=False,
        ),
        what="create current session",
    )
    transcript = current.store.path
    transcript.write_bytes(transcript.read_bytes() + bad_row)
    loop = AgentLoop(FakeBackend([]), current.store, skill_catalog=SkillCatalog.empty())
    loop.manager = manager
    rendered = StringIO()
    app = TUIApp(
        loop,
        provider="codex",
        model="offline",
        zeta_home=tmp_path,
        console=Console(file=rendered, force_terminal=False, width=200),
    )
    unchanged = {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file() and not path.name.startswith(".storage-format")
    }
    async with owned_app(app):
        app._input_loop_active = True
        await app._handle_prompt_value(
            f"/repair-transcript {current.metadata.session_id} confirm"
        )
        await await_submission_pipeline(app)
        output = rendered.getvalue().strip()
        assert output == (
            "system · transcript repair needs the stored-format upgrade "
            "(home epoch 2, needs 4)"
        )
        assert {
            str(path.relative_to(tmp_path)): path.read_bytes()
            for path in tmp_path.rglob("*")
            if path.is_file() and not path.name.startswith(".storage-format")
        } == unchanged


@pytest.mark.asyncio
async def test_tui_current_session_repair_updates_live_memory_owner(
    tmp_path: Path,
) -> None:
    from tests.support.owned import await_or_fail
    from zeta.core.session import SessionManager
    from zeta.memory.auto import AutoMemoryConfig, AutoMemoryReconciler
    from zeta.project_registry import ProjectRegistry
    from zeta.tui.slash_handlers import SlashHandlerMixin

    registry = ProjectRegistry(tmp_path / "projects")
    project = await asyncio.to_thread(registry.create_project, "recovery", "test")
    manager = SessionManager(tmp_path)
    current = await await_or_fail(
        asyncio.to_thread(
            manager.create,
            provider="codex",
            model="offline",
            cwd=tmp_path,
            project_id=project.project_id,
            auto_project=False,
        ),
        what="create current session",
    )
    current.store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("retained")]),
            MessageOrigin.USER,
        )
    )
    automatic = await asyncio.to_thread(
        lambda: registry.compare_and_swap_memory(
            project.project_id,
            expected_digest=registry.memory_digest(project.project_id),
            updates={"state.md": "automatic\n"},
            provenance={
                "session_id": current.metadata.session_id,
                "seq_start": 1,
                "seq_end": 2,
                "model": "offline",
            },
        )
    )
    transcript = current.store.path
    transcript.write_bytes(transcript.read_bytes() + b"{not json}\n")

    async def unused_invoke(_prompt: str) -> str:
        raise AssertionError("recovery must not invoke the memory model")

    reconciler = AutoMemoryReconciler(
        registry=registry,
        project_id=project.project_id,
        session_id=current.metadata.session_id,
        session_dir=current.store.session_dir,
        invoke=unused_invoke,
        config=AutoMemoryConfig(enabled=False),
    )
    tui = SimpleNamespace(
        loop=SimpleNamespace(
            manager=manager,
            store=current.store,
            memory_reconciler=reconciler,
        )
    )
    try:
        output = await SlashHandlerMixin.slash_repair_transcript(
            tui, f"{current.metadata.session_id} confirm"
        )
        assert "repaired transcript" in output

        await await_or_fail(
            asyncio.to_thread(
                reconciler.state.record_scanner_failure,
                seq=2,
                cause="delayed live publication",
                occurred_at="2026-01-01T00:00:00Z",
            ),
            what="publish delayed live memory failure",
        )
        memory_state = json.loads(
            (transcript.parent / "memory-reconcile.json").read_text(encoding="utf-8")
        )
        quarantine_id = reconciler.state.recovery_quarantine_id
        assert quarantine_id is not None
        assert reconciler.state.generation == memory_state["generation"] == 1
        assert (
            reconciler.state.recovery_quarantine_id
            == memory_state["recovery_quarantine_id"]
            == quarantine_id
        )
        assert reconciler.state.recovery_cutoff == memory_state["recovery_cutoff"] == 1
        assert reconciler.state.paused_for_recovery is True
        assert memory_state["recovery_paused"] is True
        assert memory_state["seq"] == 1
        assert memory_state["transcript_bytes"] == 0

        recovery_files = list(transcript.parent.glob("conversation.recovery.*.json"))
        assert len(recovery_files) == 1
        recovery = json.loads(recovery_files[0].read_text(encoding="utf-8"))
        assert recovery["memory_step"] == "review_pending"
        assert await asyncio.to_thread(
            registry.overlapping_automatic_versions,
            project.project_id,
            session_id=current.metadata.session_id,
            retained_last_sequence=1,
        ) == (automatic.version,)
    finally:
        await reconciler.close()
        current.store.close()


@pytest.mark.asyncio
async def test_memory_recovery_pause_resume_uses_shared_command_path() -> None:
    class Registry:
        memory_transactions = SimpleNamespace(
            read=lambda project_id: SimpleNamespace(format=1)
        )

        def memory_log(self, project_id: str, *, limit: int = 100) -> list[dict[str, object]]:
            return []

        def ensure_memory_supported(self, project_id: str) -> None:
            pass

        def undo_memory(self, project_id: str) -> list[tuple[str, str]]:
            return []

        def accept_memory(self, project_id: str, name: str) -> list[tuple[str, str]]:
            return []

    class Reconciler:
        paused = True

        async def resume_recovery(self, root: str, quarantine: str) -> str:
            assert self.paused
            self.paused = False
            return "memory recovery resumed"

    from zeta.tui.slash_handlers import SlashHandlerMixin

    reconciler = Reconciler()
    tui = SimpleNamespace(
        loop=SimpleNamespace(
            project_registry=Registry(),
            session_metadata=SimpleNamespace(project_id="project"),
            memory_reconciler=reconciler,
        )
    )
    result = await SlashHandlerMixin.slash_memory(
        tui, "recovery root quarantine resume"
    )
    assert result == "memory recovery resumed"
    assert reconciler.paused is False


def test_status_shows_automatic_memory_status() -> None:
    failed_session = FakeSlashSession(
        replace(
            session().status,
            automatic_memory=(
                "2026-10-07T17:00:00+00:00 source range is not in the transcript "
                "(seq 1281-1281; skipped)"
            ),
        )
    )

    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        failed_session, "/status"
    )

    assert output is not None
    assert "automatic_memory: 2026-10-07T17:00:00+00:00" in output
    assert "source range is not in the transcript (seq 1281-1281; skipped)" in output


def test_status_renders_cache_hit_rate_as_na_without_usage() -> None:
    empty_session = FakeSlashSession(
        replace(
            session().status,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            uncached_input_tokens=0,
        )
    )
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(empty_session, "/status")

    assert output is not None
    assert "  cache_hit_rate: n/a" in output


def test_status_includes_child_usage_without_misattributing_cost() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        FakeSlashSession(
            replace(
                session().status,
                child_cache_read_input_tokens=70,
                child_cache_creation_input_tokens=10,
                child_uncached_input_tokens=30,
                child_output_tokens_this_session=3,
            )
        ),
        "/status",
    )

    assert output is not None
    assert "  cache_read_tokens: 120" in output
    assert "  cache_write_tokens: 35" in output
    assert "  input_tokens: 55" in output
    assert "  cache_hit_rate: 57.1%" in output
    assert "tokens_used_this_session: 236" in output
    assert "  output_tokens: 7" in output
    assert "child_output_tokens: 3" in output
    assert "child_cache_hit_rate: 63.6%" in output
    assert "cache_hit_trend: none (parent turns only)" in output
    assert "estimated_cost_usd: unavailable (unknown model: offline) (parent only)" in output


def test_status_renders_usage_trend_cost_and_context_gauge() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        FakeSlashSession(
            replace(
                session().status,
                provider="claude",
                model="claude-sonnet-4-6",
                uncached_input_tokens=100,
                output_tokens_this_session=50,
                cache_read_input_tokens=50,
                cache_creation_input_tokens=25,
                tokens_in_current_context=50,
                model_window=100,
                usage_history=(
                    UsageSnapshot(
                        1,
                        input_tokens=100,
                        cache_creation_input_tokens=25,
                        model="claude-sonnet-4-6",
                    ),
                    UsageSnapshot(
                        2,
                        input_tokens=100,
                        cache_read_input_tokens=50,
                        model="claude-sonnet-4-6",
                    ),
                ),
            )
        ),
        "/status",
    )

    assert output is not None
    assert "cache_hit_trend: 1:0% 2:33%" in output
    assert "estimated_cost_usd: $0.000765" in output
    assert "window: 50 / 100" in output
    assert "fill: [##########----------] 50%" in output


def test_status_marks_unknown_model_cost_and_window() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        FakeSlashSession(
            replace(
                session().status,
                provider="claude",
                model="claude-future",
                tokens_in_current_context=50,
            )
        ),
        "/status",
    )

    assert output is not None
    assert "estimated_cost_usd: unavailable (unknown model: claude-future)" in output
    assert "fill: [????????????????????] unknown" in output


@pytest.mark.parametrize(
    ("tokens", "window", "expected"),
    [(0, 100, 0), (100, 100, 100), (200, 100, 100), (-1, 100, 0), (50, 0, None)],
)
def test_context_fill_percent_boundaries(
    tokens: int, window: int, expected: int | None
) -> None:
    assert context_fill_percent(tokens, window) == expected


def test_context_gauge_unknown_window_is_bounded() -> None:
    assert render_context_gauge(10, None, width=8) == "[????????] unknown"


def test_status_renders_compaction_history_and_empty_state() -> None:
    empty = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(session(), "/status")
    assert empty is not None
    assert "compaction_history:\n  none" in empty

    status = replace(
        session().status,
        compaction_history=(CompactionSummary(3, 4, 120),),
    )
    output = _format_status(status)
    assert "compaction_history:\n  turn 3: 4 entries, 120 tokens saved" in output


def test_price_table_covers_current_provider_models() -> None:
    # retired models keep their prices and windows, so old sessions still show a cost
    for provider, models in PROVIDER_MODELS.items():
        assert models <= MODEL_PRICES[provider].keys()
        assert MODEL_PRICES[provider].keys() == MODEL_CONTEXT_WINDOWS[provider].keys()
        for model in models:
            pricing = MODEL_PRICES[provider][model]
            window = MODEL_CONTEXT_WINDOWS[provider][model]
            if model in UNPRICED_MODEL_IDS[provider]:
                assert pricing is None
                if (provider, model) not in {
                    ("ollama", "qwen3:4b"),
                    ("ollama", "qwen3:4b-instruct"),
                }:
                    assert window is None
            else:
                assert pricing is not None
                assert window is not None


def test_codex_cache_writes_use_existing_usage_categories() -> None:
    assert normalize_usage(
        {
            "input_tokens": 100,
            "output_tokens": 4,
            "output_tokens_details": {"reasoning_tokens": 3},
            "input_tokens_details": {
                "cached_tokens": 20,
                "cache_write_tokens": 70,
            },
        }
    ) == {
        "input_tokens": 10,
        "output_tokens": 4,
        "output_tokens_details": {"reasoning_tokens": 3},
        "reasoning_output_tokens": 3,
        "input_tokens_details": {
            "cached_tokens": 20,
            "cache_write_tokens": 70,
        },
        "cache_read_input_tokens": 20,
        "cache_creation_input_tokens": 70,
    }


def test_cost_uses_the_model_for_each_turn() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        FakeSlashSession(
            replace(
                session().status,
                provider="claude",
                model="claude-opus-4-6",
                usage_history=(
                    UsageSnapshot(
                        1,
                        input_tokens=1_000_000,
                        model="claude-sonnet-4-6",
                    ),
                    UsageSnapshot(
                        2,
                        input_tokens=1_000_000,
                        model="claude-opus-4-6",
                    ),
                ),
            )
        ),
        "/status",
    )

    assert output is not None
    assert "estimated_cost_usd: $8.000000" in output


def test_gpt_5_5_long_context_applies_published_multiplier() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        FakeSlashSession(
            replace(
                session().status,
                provider="codex",
                model="gpt-5.5",
                usage_history=(
                    UsageSnapshot(
                        1,
                        input_tokens=1_000_000,
                        output_tokens=1_000_000,
                        model="gpt-5.5",
                    ),
                ),
            )
        ),
        "/status",
    )

    assert output is not None
    assert "estimated_cost_usd: $55.000000" in output


def test_gpt_5_5_below_long_context_threshold_uses_base_rates() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        FakeSlashSession(
            replace(
                session().status,
                provider="codex",
                model="gpt-5.5",
                usage_history=(
                    UsageSnapshot(
                        1,
                        input_tokens=100_000,
                        output_tokens=100_000,
                        model="gpt-5.5",
                    ),
                ),
            )
        ),
        "/status",
    )

    assert output is not None
    assert "estimated_cost_usd: $3.500000" in output


def test_gpt_5_5_window_matches_published_value() -> None:
    assert MODEL_CONTEXT_WINDOWS["codex"]["gpt-5.5"] == 1_050_000


def test_codex_cache_write_is_free() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        FakeSlashSession(
            replace(
                session().status,
                provider="codex",
                model="gpt-5.6-sol",
                usage_history=(
                    UsageSnapshot(
                        1,
                        input_tokens=100,
                        cache_creation_input_tokens=1_000_000,
                        model="gpt-5.6-sol",
                    ),
                ),
            )
        ),
        "/status",
    )

    assert output is not None
    assert "estimated_cost_usd: $0.000800" in output


def test_compaction_history_counts_folded_messages_only(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    for index in range(2):
        store.append_message(
            with_message_origin(Message(MessageRole.USER, [TextContent(f"message {index}")]), MessageOrigin.USER)
        )
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"reply {index}")])
        )
    store.append_checkpoint("before warning")
    store._append_row("warning", {"message": "ignored"})
    store.append_compaction_marker("summary", 1, 6)

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )

    history = app.slash_status().compaction_history
    assert len(history) == 1
    assert history[0].entries_folded == 4


def test_status_uses_warm_index_without_transcript_payload_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("source")]),
            MessageOrigin.USER,
        )
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("reply")]))
    first_marker = store.append_compaction_marker("summary", 1, 2)
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("new reply")]))
    store.append_compaction_marker(
        "new summary", 3, 4, replaces=[first_marker.id]
    )
    expected = compaction_history(branch_entries(store), message_token_count)
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    payload_reads = 0
    original_read = TranscriptRows.read

    def counted_read(rows: TranscriptRows):
        nonlocal payload_reads
        payload_reads += 1
        return original_read(rows)

    monkeypatch.setattr(TranscriptRows, "read", counted_read)
    try:
        status = app.slash_status()
        assert status.compaction_history == expected
        assert payload_reads == 0, "warm /status read transcript payloads"
    finally:
        asyncio.run(app.close())


def test_status_projection_tracks_foreign_compaction(tmp_path: Path) -> None:
    resident = ConversationStore(tmp_path / "sessions")
    resident.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("source")]),
            MessageOrigin.USER,
        )
    )
    resident.append_message(Message(MessageRole.ASSISTANT, [TextContent("reply")]))
    checkpoint = resident.append_checkpoint("before foreign compaction")
    foreign = ConversationStore(
        tmp_path / "sessions", session_id=resident.session_id
    )
    foreign.append_compaction_marker("summary", 1, 2)
    resident.append_message(Message(MessageRole.ASSISTANT, [TextContent("after")]))
    expected = compaction_history(branch_entries(resident), message_token_count)
    app = TUIApp(
        AgentLoop(FakeBackend([]), resident, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )

    try:
        assert app.slash_status().compaction_history == expected
        resident.append_fork(str(checkpoint.seq))
        assert app.slash_status().compaction_history == compaction_history(
            branch_entries(resident), message_token_count
        )
    finally:
        asyncio.run(app.close())
        foreign.close()


def test_compaction_history_subtracts_both_replacements(tmp_path: Path) -> None:
    def token_count(message: Message) -> int:
        if message.role is MessageRole.COMPACTION:
            return 3
        if message.metadata.get("compaction_summary"):
            return 1
        return 9

    store = ConversationStore(tmp_path / "sessions")
    source = [
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("source")]), MessageOrigin.USER)),
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("reply")])),
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("source 2")]), MessageOrigin.USER)),
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("reply 2")])),
    ]
    store.append_compaction_marker(
        "summary",
        source[0].seq,
        source[-1].seq,
    )

    history = compaction_history(branch_entries(store), token_count)

    assert history == (CompactionSummary(2, 4, 32),)


def test_repeated_compaction_counts_only_new_source_entries(tmp_path: Path) -> None:
    def token_count(message: Message) -> int:
        if message.role is MessageRole.COMPACTION:
            return 3
        if message.metadata.get("compaction_summary"):
            return 1
        return 9

    store = ConversationStore(tmp_path / "sessions")
    first_source = [
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("source")]), MessageOrigin.USER)),
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("reply")])),
    ]
    first_marker = store.append_compaction_marker(
        "first summary",
        first_source[0].seq,
        first_source[-1].seq,
    )
    second_source = [
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("new source")]), MessageOrigin.USER)),
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent("new reply")])
        ),
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("new source 2")]), MessageOrigin.USER)),
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent("new reply 2")])
        ),
    ]
    store.append_compaction_marker(
        "second summary",
        first_source[0].seq,
        second_source[-1].seq,
        replaces=[first_marker.id],
    )

    history = compaction_history(branch_entries(store), token_count)

    assert history[0] == CompactionSummary(1, 2, 14)
    assert history[1] == CompactionSummary(3, 4, 36)


def _evictable_store(root: Path) -> ConversationStore:
    """Three answered turns that a forced eviction folds one item at a time."""
    store = ConversationStore(root)
    rows = "\n".join(f"{k}. row {k}: {k} cubed is {k**3}" for k in range(120))
    for index in range(3):
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(f"request {index} " + "word " * 300)]),
                MessageOrigin.USER,
            )
        )
        store.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"answer {index}\n{rows}")])
        )
    store.append_message(
        with_message_origin(
            Message(MessageRole.USER, [TextContent("latest request")]), MessageOrigin.USER
        )
    )
    return store


def test_repeated_evictions_report_each_marker_accounting(tmp_path: Path) -> None:
    store = _evictable_store(tmp_path / "sessions")
    assembler = ContextAssembler(store, token_budget=200_000, retained_tail=8)

    async def compact_three_times() -> None:
        for _ in range(3):
            context = await assembler.assemble_context(
                force=True, bypass_eviction_hysteresis=True
            )
            assert context.compacted

    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )
    try:
        asyncio.run(compact_three_times())
        markers = [entry for entry in branch_entries(store) if entry.type == "compaction"]
        expected = tuple(
            CompactionSummary(
                4,
                marker.data["telemetry"]["items_evicted"],
                marker.data["telemetry"]["tokens_before"]
                - marker.data["telemetry"]["tokens_after"],
            )
            for marker in markers
        )
        assert len(expected) == 3 and all(item.tokens_saved > 0 for item in expected)
        assert app.slash_status().compaction_history == expected, (
            "/status history disagrees with the eviction markers"
        )
    finally:
        asyncio.run(app.close())


def test_resume_after_eviction_shows_the_evicted_context_count(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    store = _evictable_store(root)
    assembler = ContextAssembler(store, token_budget=200_000, retained_tail=8)
    try:
        context = asyncio.run(
            assembler.assemble_context(force=True, bypass_eviction_hysteresis=True)
        )
        assert context.compacted
        shown = assembler.display_context_tokens
        assert shown == context.token_count
    finally:
        store.close()
    resumed_store = ConversationStore(root, session_id=store.session_id)
    try:
        resumed = ContextAssembler(resumed_store, token_budget=200_000, retained_tail=8)
        assert resumed.display_context_tokens == shown, (
            "resume lost the context count the live session showed"
        )
    finally:
        resumed_store.close()


def test_resume_shows_an_eviction_newer_than_an_old_summary(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    store = _evictable_store(root)
    # an old model summary without its own accounting, older than the eviction
    store.append_compaction_marker("earlier turns summarized", 1, 2)
    assembler = ContextAssembler(store, token_budget=200_000, retained_tail=8)
    try:
        context = asyncio.run(
            assembler.assemble_context(force=True, bypass_eviction_hysteresis=True)
        )
        assert context.compacted
        shown = assembler.display_context_tokens
        assert shown == context.token_count
    finally:
        store.close()
    resumed_store = ConversationStore(root, session_id=store.session_id)
    try:
        resumed = ContextAssembler(resumed_store, token_budget=200_000, retained_tail=8)
        assert resumed.display_context_tokens == shown, (
            "an older summary marker hid the newer eviction's context count"
        )
    finally:
        resumed_store.close()


@pytest.mark.asyncio
async def test_compact_shows_the_request_estimate_minus_what_it_saved(
    tmp_path: Path,
) -> None:
    from tests.support.owned import await_or_fail

    root = tmp_path / "sessions"
    store = _evictable_store(root)
    backend = FakeBackend([ScriptedTurn([TextContent("done")])])
    loop = AgentLoop(
        backend,
        store,
        context_assembler=ContextAssembler(
            store, backend=backend, token_budget=200_000, retained_tail=8
        ),
        skill_catalog=SkillCatalog.empty(),
    )
    app = TUIApp(loop, provider="codex", model="offline")
    try:
        await app._consume_turn("next request")
        stored = branch_messages(store)[-1].metadata["context_estimate_tokens"]
        assert backend.calls[-1][1], "the request carried no tool schemas"
        assert app.loop.context_assembler.display_context_tokens == stored
        row = await app.slash_compact()
        saved = app.slash_status().compaction_history[-1].tokens_saved
        assert saved > 0
        shown = app.loop.context_assembler.display_context_tokens
        assert shown == stored - saved, (
            f"/compact shows {shown}, not the request estimate {stored} minus "
            f"the {saved} tokens it saved"
        )
        assert row.endswith(f" · {saved} tokens saved")
    finally:
        await await_or_fail(app.close(), what="app close")
        store.close()
    resumed_store = ConversationStore(root, session_id=store.session_id)
    try:
        resumed = ContextAssembler(resumed_store, token_budget=200_000, retained_tail=8)
        assert resumed.display_context_tokens == shown
    finally:
        resumed_store.close()


def test_compaction_history_uses_the_active_fork_branch(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("original")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("reply")]))
    checkpoint = store.append_checkpoint("saved")
    store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("abandoned")]), MessageOrigin.USER))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("later")]))
    store.append_compaction_marker("abandoned summary", 1, 5)
    store.append_fork(str(checkpoint.seq))
    app = TUIApp(
        AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
    )

    assert app.slash_status().compaction_history == ()


def test_unknown_slash_command_returns_error_with_close_match() -> None:
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())

    result = registry.dispatch(session(), "/statu")

    assert result == (
        "unknown command /statu. type // to send it as text. did you mean /status?"
    )


def test_non_slash_safe_and_escaped_slash_input_still_reaches_model() -> None:
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())

    for value, expected in (("/Users/henry/x", "/Users/henry/x"), ("//quit", "/quit")):
        assert registry.dispatch(session(), value) is None
        envelope = registry.input_for_model(value)
        assert envelope.text == expected
        assert envelope.display_text == value
        assert envelope.origin is MessageOrigin.USER


def test_double_slash_escapes_registered_command() -> None:
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())

    assert registry.dispatch(session(), "//status") is None
    envelope = registry.input_for_model("//status")
    assert envelope.text == "/status"
    assert envelope.display_text == "//status"
    assert envelope.origin is MessageOrigin.USER


def test_multiline_known_command_consumes_the_whole_message() -> None:
    output = create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch(
        session(), "/status\nmodel must not see this"
    )

    assert output is not None
    assert "model must not see this" not in output


def test_empty_message_does_nothing() -> None:
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())

    assert registry.dispatch(session(), "") is None
    assert registry.input_for_model("").text == ""
    assert registry.exec_command_for("/") is None


def test_model_command_shows_and_changes_the_model() -> None:
    class ModelSession:
        slash_lock = SlashLock()

        def __init__(self) -> None:
            self.model = "offline"

        def slash_status(self) -> SlashStatus:
            return session().status

        def slash_model(self, args: str) -> str:
            if args:
                self.model = args
            return f"model: {self.model}"

        async def slash_compact(self) -> str:
            return "compact: nothing to compact"

    model_session = ModelSession()
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())

    assert registry.dispatch(model_session, "/model") == "model: offline"
    assert registry.dispatch(model_session, "/model faster") == "model: faster"


@pytest.mark.asyncio
async def test_compact_command_uses_async_dispatch() -> None:
    class CompactSession:
        slash_lock = SlashLock()

        def slash_status(self) -> SlashStatus:
            return session().status

        def slash_model(self, args: str) -> str:
            del args
            return "model: offline"

        async def slash_compact(self) -> str:
            return "compacted entries 1–2; tokens after: 3"

    output = await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(CompactSession(), "/compact")

    assert output == "compacted entries 1–2; tokens after: 3"


@pytest.mark.asyncio
async def test_mcp_command_dispatches_status_and_reconnect() -> None:
    class MCPTestSession:
        slash_lock = SlashLock()

        async def slash_mcp(self, args: str) -> str:
            return f"mcp args: {args}"

    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())
    session_value = MCPTestSession()

    assert await registry.dispatch_async(session_value, "/mcp") == "mcp args: "
    assert (
        await registry.dispatch_async(session_value, "/mcp reconnect server")
        == "mcp args: reconnect server"
    )


@pytest.mark.asyncio
async def test_tui_renders_status_and_dispatches_permissions_off_loop(tmp_path: Path, monkeypatch) -> None:
    import threading

    from tests.support.owned import await_or_fail
    from zeta.config import home_settings
    from zeta.core.commands import permissions

    calls = []
    loop_thread = threading.get_ident()

    def record(name, call):
        def checked(*args):
            calls.append((name, threading.get_ident()))
            return call(*args)
        return checked

    monkeypatch.setattr(home_settings, "get", record("get", home_settings.get))
    monkeypatch.setattr(home_settings, "update", record("update", home_settings.update))
    monkeypatch.setattr(permissions, "resolve_approval_default", record("resolve", permissions.resolve_approval_default))
    backend = FakeBackend([])
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="offline",
        zeta_home=tmp_path,
        cli_yolo=True,
        console=Console(file=output, force_terminal=False),
    )
    (tmp_path / "settings.toml").write_text("yolo = true\n")
    with create_pipe_input() as pipe:
        prompt = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=app.abort_active,
                on_exit=app.request_exit,
            ),
            multiline=True,
        )
        run_task = asyncio.create_task(app.run(prompt))
        pipe.send_text("/status\r")
        for _ in range(100):
            if "session_id:" in output.getvalue():
                break
            await asyncio.sleep(0.01)
        for command in ("/permissions", "/permissions default ask"):
            reply = await app._slash_commands.dispatch(app, command)
            app._handle_slash_output(reply)
        pipe.send_text("\x04")
        await await_or_fail(run_task, what="status and permissions TUI exit")

    assert "session_id:" in output.getvalue()
    assert "provider: codex" in output.getvalue()
    assert backend.calls == []
    assert [name for name, _ in calls] == ["get", "resolve", "get", "update", "resolve"]
    assert all(thread != loop_thread for _, thread in calls)
    assert "Home approval default changed to ask." in output.getvalue()
    assert "Effective default for new sessions in this process: allow" in output.getvalue()
