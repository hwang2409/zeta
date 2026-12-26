"""Tests for unified Ollama and OpenAI unknown-window guidance (ZETA-16)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.serve_close import close_serve
from tests.support.server_client import event as serve_event
from tests.support.server_client import open_serve_tcp
from tests.support.server_client import request as serve_request
from zeta.compaction import CompactionPolicy
from zeta.core.context import BudgetExceeded, ContextAssembler
from zeta.core.store import ConversationStore
from zeta.models.catalog import OpenAIModelMetadata
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)
from zeta.providers.ollama import OllamaBackend
from zeta.providers.openai_compat import OpenAICompatBackend
from zeta.runtime.loop.agent import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

UNKNOWN_MODEL = "openai:router/vendor/unknown"
KNOWN_MODEL = "openai:router/vendor/known"
BASE_URL = "https://router.example/v1"
EXPECTED_HINT = '[openai.endpoints.router.models."vendor/unknown"] context_window = <tokens>'
OLLAMA_10_GUIDANCE = (
    "Ollama model 'local-model' has a context window (10 tokens); "
    "increase num_ctx for this model in Ollama (up to its architecture "
    "limit), or use a model with a larger context window"
)
OLLAMA_200_GUIDANCE = (
    "Ollama model 'local-model' has a context window (200 tokens); "
    "increase num_ctx for this model in Ollama (up to its architecture "
    "limit), or use a model with a larger context window"
)


def _char_count(message: Message) -> int:
    return 1 + sum(
        len(block.text)
        for block in message.content
        if isinstance(block, TextContent)
    )


def _user(text: str) -> Message:
    return with_message_origin(
        Message(MessageRole.USER, [TextContent(text)]),
        MessageOrigin.USER,
    )


def _openai_backend(
    model: str = UNKNOWN_MODEL,
    *,
    context_window: int | None = None,
) -> OpenAICompatBackend:
    return OpenAICompatBackend(
        model=model,
        base_url=BASE_URL,
        capabilities=OpenAIModelMetadata(context_window=context_window),
    )


@pytest.mark.asyncio
async def test_openai_unknown_window_turn_refusals_carry_hint(
    tmp_path: Path,
) -> None:
    backend = _openai_backend(UNKNOWN_MODEL, context_window=None)
    try:
        with ConversationStore(tmp_path / "turn") as store:
            store.append_message(_user("current prompt"))
            assembler = ContextAssembler(
                store,
                token_budget=8_192,
                retained_tail=1,
                system_prompt="s" * 10_000,
                token_counter=_char_count,
                backend=backend,
            )

            # Turn refusal via direct admission.
            with pytest.raises(BudgetExceeded) as turn_error:
                await assembler.admit_request([_user("x" * 10_000)], [])
            turn_message = str(turn_error.value)
            assert "provider request exceeds the current context window" in turn_message
            assert EXPECTED_HINT in turn_message

            # Turn refusal remains guided after calibration lowers estimator_token_budget.
            assembler.begin_provider_attempt([_user("small")], estimated_tokens=1_000)
            assembler.record_usage({"input_tokens": 1_250})
            assert assembler.token_budget == 8_192
            assert assembler.estimator_token_budget == 6_553
            with pytest.raises(BudgetExceeded) as calibrated_error:
                await assembler.admit_request([_user("x" * 7_000)], [])
            assert EXPECTED_HINT in str(calibrated_error.value)

            # Committed-tail refusal (_raise_over_budget).
            with pytest.raises(BudgetExceeded) as tail_error:
                await assembler.assemble()
            tail_message = str(tail_error.value)
            assert "system prompt and retained tail" in tail_message
            assert "exceed the model limit" in tail_message
            assert EXPECTED_HINT in tail_message
            assert "--token-budget" not in tail_message
    finally:
        await backend.aclose()


@pytest.mark.asyncio
async def test_openai_unknown_window_compaction_summary_refusal_carries_hint(
    tmp_path: Path,
) -> None:
    backend = _openai_backend(UNKNOWN_MODEL, context_window=None)
    try:
        with ConversationStore(tmp_path / "summary") as store:
            store.append_message(_user("older history " * 100))
            store.append_message(_user("latest question"))
            assembler = ContextAssembler(
                store,
                token_budget=8_192,
                retained_tail=1,
                system_prompt="short system prompt",
                token_counter=_char_count,
                backend=backend,
                compaction_policy=CompactionPolicy(backend, summary_prompt="s" * 10_000),
            )
            with pytest.raises(BudgetExceeded) as summary_error:
                await assembler.assemble(force=True)
            summary_message = str(summary_error.value)
            assert "provider request exceeds the current context window" in summary_message
            assert EXPECTED_HINT in summary_message
    finally:
        await backend.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("known_window", [8_192, 32_768])
async def test_known_window_openai_refusals_unchanged(
    tmp_path: Path, known_window: int
) -> None:
    backend = _openai_backend(KNOWN_MODEL, context_window=known_window)
    try:
        with ConversationStore(tmp_path / f"known-{known_window}") as store:
            store.append_message(_user("older context"))
            store.append_message(_user("current prompt"))
            assembler = ContextAssembler(
                store,
                token_budget=known_window,
                retained_tail=1,
                system_prompt="s" * (known_window + 500),
                token_counter=_char_count,
                backend=backend,
            )

            with pytest.raises(BudgetExceeded) as turn_error:
                await assembler.admit_request([_user("x" * (known_window + 500))], [])
            assert "[openai.endpoints." not in str(turn_error.value)

            with pytest.raises(BudgetExceeded) as tail_error:
                await assembler.assemble()
            tail_message = str(tail_error.value)
            assert "--token-budget" in tail_message
            assert "[openai.endpoints." not in tail_message

        with ConversationStore(tmp_path / f"known-summary-{known_window}") as summary_store:
            summary_store.append_message(_user("older history"))
            summary_store.append_message(_user("latest question"))
            summary_assembler = ContextAssembler(
                summary_store,
                token_budget=known_window,
                retained_tail=1,
                system_prompt="short system",
                token_counter=_char_count,
                backend=backend,
                compaction_policy=CompactionPolicy(
                    backend, summary_prompt="s" * (known_window + 500)
                ),
            )
            with pytest.raises(BudgetExceeded) as summary_error:
                await summary_assembler.assemble(force=True)
            assert "[openai.endpoints." not in str(summary_error.value)
    finally:
        await backend.aclose()


@pytest.mark.asyncio
async def test_unknown_window_openai_with_smaller_explicit_budget_unchanged(
    tmp_path: Path,
) -> None:
    backend = _openai_backend(UNKNOWN_MODEL, context_window=None)
    try:
        with ConversationStore(tmp_path) as store:
            store.append_message(_user("current prompt"))
            assembler = ContextAssembler(
                store,
                token_budget=4_096,
                retained_tail=1,
                system_prompt="s" * 5_000,
                token_counter=_char_count,
                backend=backend,
            )

            with pytest.raises(BudgetExceeded) as turn_error:
                await assembler.admit_request([_user("x" * 5_000)], [])
            assert "[openai.endpoints." not in str(turn_error.value)

            with pytest.raises(BudgetExceeded) as tail_error:
                await assembler.assemble()
            assert "--token-budget" in str(tail_error.value)
            assert "[openai.endpoints." not in str(tail_error.value)
    finally:
        await backend.aclose()


@pytest.mark.asyncio
async def test_ollama_window_guidance_unchanged_and_covers_summary_refusal(
    tmp_path: Path,
) -> None:
    small_backend = OllamaBackend(
        model="local-model",
        model_context_window=10,
        token_budget=10,
    )
    with ConversationStore(tmp_path / "ollama") as store:
        store.append_message(_user("request"))
        assembler = ContextAssembler(
            store,
            token_budget=10,
            retained_tail=1,
            system_prompt="system prompt is much too large",
            token_counter=_char_count,
            backend=small_backend,
        )

        with pytest.raises(BudgetExceeded) as turn_error:
            await assembler.admit_request([_user("too large for ten tokens")], [])
        assert str(turn_error.value) == (
            "provider request exceeds the current context window "
            f"(25 of 10 tokens); {OLLAMA_10_GUIDANCE}"
        )

        with pytest.raises(BudgetExceeded) as tail_error:
            await assembler.assemble()
        assert OLLAMA_10_GUIDANCE in str(tail_error.value)
        assert "--token-budget" not in str(tail_error.value)

    summary_backend = OllamaBackend(
        model="local-model",
        model_context_window=200,
        token_budget=200,
    )
    with ConversationStore(tmp_path / "ollama-summary") as summary_store:
        summary_store.append_message(_user("old"))
        summary_store.append_message(_user("now"))
        summary_assembler = ContextAssembler(
            summary_store,
            token_budget=200,
            retained_tail=1,
            system_prompt="s",
            token_counter=_char_count,
            backend=summary_backend,
            compaction_policy=CompactionPolicy(summary_backend, summary_prompt="s" * 300),
        )
        with pytest.raises(BudgetExceeded) as summary_error:
            await summary_assembler.assemble(force=True)
        assert OLLAMA_200_GUIDANCE in str(summary_error.value)


@pytest.mark.asyncio
async def test_openai_unknown_window_hint_renders_in_tui(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "sessions")
    backend = _openai_backend(UNKNOWN_MODEL, context_window=None)
    assembler = ContextAssembler(
        store,
        token_budget=8_192,
        retained_tail=1,
        system_prompt="s" * 10_000,
        token_counter=_char_count,
        backend=backend,
    )
    app = TUIApp(
        AgentLoop(
            backend,
            store,
            context_assembler=assembler,
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="openai",
        model=UNKNOWN_MODEL,
        console=Console(file=StringIO(), force_terminal=False),
    )
    try:
        await app._consume_turn("prompt")
        rendered = Text.from_ansi(app.console.file.getvalue()).plain
        unwrapped = " ".join(
            part for line in rendered.splitlines() if (part := line.strip(" │"))
        )
        assert EXPECTED_HINT in unwrapped, rendered
        assert "--token-budget" not in unwrapped
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_openai_unknown_window_hint_reaches_serve(tmp_path: Path) -> None:
    backend = _openai_backend(UNKNOWN_MODEL, context_window=None)
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        port=0,
        backend_factory=lambda _provider, model, _home: (
            backend,
            model or UNKNOWN_MODEL,
        ),
    )
    await server.start()
    reader, writer = await open_serve_tcp(server)
    try:
        await serve_request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await serve_request(reader, writer, 2, "new_session", {})
        assembler = server.controllers.attached().runtime.loop.context_assembler
        assembler.update_token_budget(8_192)
        assembler.token_counter = _char_count
        assembler.system_prompt = Message(
            MessageRole.SYSTEM,
            [TextContent("s" * 10_000)],
        )
        await serve_request(reader, writer, 3, "send", {"text": "prompt"})

        error = await serve_event(reader, "error")

        assert error["error"]["code"] == "context_length_exceeded"
        message = error["error"]["message"]
        assert EXPECTED_HINT in message
        assert "--token-budget" not in message
    finally:
        await close_serve(server, writer)
