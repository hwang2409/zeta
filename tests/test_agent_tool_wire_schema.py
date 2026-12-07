"""The agent tool schema each provider receives stays inside every provider's schema subset."""

from pathlib import Path

import pytest

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
)
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.providers.codex_payload import build_responses_payload
from zeta.providers.ollama import _tools as ollama_tools
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import discover_session_agents

_COMBINATORS = {"allOf", "anyOf", "oneOf"}


def _root_loop(tmp_path: Path, backend: FakeBackend) -> AgentLoop:
    agents = tmp_path / "home" / "agents"
    agents.mkdir(parents=True)
    (agents / "worker.md").write_text("---\nname: worker\ndescription: code changes\nmodel: gpt-5.4\n---\nWork.\n")
    (agents / "neon-review.md").write_text("---\nname: neon-review\ndescription: offline review\nharness: agy\n---\nReview.\n")
    catalog = discover_session_agents(home=tmp_path / "home", project_dir=tmp_path / "project")
    backend.provider, backend.model = "claude", "claude-opus-5-5"
    store = ConversationStore(tmp_path / "session")
    return AgentLoop(
        backend, store, max_turns=1, skill_catalog=SkillCatalog.empty(),
        agent_catalog=catalog, freeze_live_config=True,
    )


@pytest.mark.asyncio
async def test_agent_tool_wire_schema_has_no_top_level_combinator(tmp_path: Path) -> None:
    loop = _root_loop(tmp_path, FakeBackend([]))
    try:
        schemas = loop._active_tool_schemas()
        messages = [Message(MessageRole.USER, [TextContent("hi")])]
        anthropic = build_messages_payload(
            messages, schemas, model="claude-opus-5-5", max_tokens=128000, thinking_budget=64000,
        )["tools"]
        wire = {
            "anthropic": {tool["name"]: (tool["input_schema"], tool["description"]) for tool in anthropic},
            "codex": {
                tool["name"]: (tool["parameters"], tool["description"])
                for tool in build_responses_payload(messages, schemas, model="gpt-5.4")["tools"]
            },
            "ollama": {
                tool["function"]["name"]: (tool["function"]["parameters"], tool["function"]["description"])
                for tool in ollama_tools(schemas)
            },
        }
        for provider, tools in wire.items():
            assert "agent" in tools, provider
            bad = {name: sorted(_COMBINATORS & set(schema)) for name, (schema, _) in tools.items() if _COMBINATORS & set(schema)}
            assert bad == {}, f"{provider} tools with a top-level combinator: {bad}"
            description = tools["agent"][1]
            assert "Pass only one of preset and agent_type." in description, provider
            assert "neon-review: model required, one of: gemini-4-neon-low" in description, provider
            assert "worker: model optional (default gpt-5.4)" in description, provider
    finally:
        await loop.close()
        loop.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        pytest.param({"preset": "worker", "agent_type": "worker"}, "pass only one of preset and agent_type", id="preset-and-agent-type"),
        pytest.param({"agent_type": "neon-review"}, "agy requires an explicit Neon model", id="agy-without-model"),
        pytest.param({"agent_type": "worker", "model": "gemini-4-neon-high"}, "Neon models require an agy preset", id="neon-on-native"),
    ],
)
async def test_agent_tool_rejects_model_policy_violation_locally(tmp_path: Path, arguments: dict, error: str) -> None:
    call = ToolCall("agent-1", "agent", {"prompt": "inspect", "description": "task", **arguments})
    loop = _root_loop(tmp_path, FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]))
    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
        result = next(message.tool_result for message in branch_messages(loop.store) if message.tool_result)
        assert result.is_error
        assert result.content.startswith(f"agent error: {error} · "), result.content
    finally:
        await loop.close()
        loop.store.close()
