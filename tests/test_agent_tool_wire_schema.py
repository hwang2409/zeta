"""The agent tool schema each provider receives stays inside every provider's schema subset."""

from dataclasses import replace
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
from zeta.skills.agent_catalog import AgentCatalog, discover_session_agents

_COMBINATORS = {"allOf", "anyOf", "oneOf"}


def _root_loop(tmp_path: Path, backend: FakeBackend) -> AgentLoop:
    agents = tmp_path / "home" / "agents"
    agents.mkdir(parents=True)
    (agents / "worker.md").write_text("---\nname: worker\ndescription: code changes\nmodel: gpt-5.4\n---\nWork.\n")
    (agents / "neon-review.md").write_text("---\nname: neon-review\ndescription: offline review\nharness: agy\n---\nReview.\n")
    catalog = discover_session_agents(home=tmp_path / "home", project_dir=tmp_path / "project")
    # Profile discovery currently supports only agy externally. Exercise the
    # selector-free harness rule with a preset mounted directly in the catalog.
    external = replace(catalog.find("neon-review"), name="external", harness="external")
    catalog = AgentCatalog((*catalog.agents, external))
    backend.provider, backend.model = "codex", "gpt-5.6-sol"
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
            assert "external: do not pass model" in description, provider
    finally:
        await loop.close()
        loop.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "error_prefix", "parent_model"),
    [
        pytest.param({"preset": "worker", "agent_type": "worker"}, "pass only one of preset and agent_type · ", None, id="preset-and-agent-type"),
        pytest.param({"agent_type": "neon-review"}, "agy requires an explicit Neon model · ", None, id="agy-without-model"),
        pytest.param({"agent_type": "worker", "model": "gemini-4-neon-high"}, "Neon models require an agy preset · ", None, id="neon-on-native"),
        pytest.param({"agent_type": "neon-review", "model": "gpt-5.4"}, "agy requires an explicit Neon model · ", None, id="native-on-agy"),
        pytest.param({"agent_type": "neon-review", "model": "gemini-4-neon-ultra"}, "agy requires an explicit Neon model · ", None, id="unknown-neon"),
        pytest.param({"agent_type": "external", "model": "gpt-5.4"}, "this harness does not accept a model selector · ", None, id="model-on-external"),
        pytest.param({"agent_type": "worker", "model": "not-a-model"}, "unknown model 'not-a-model'; choose one of: ", None, id="unknown-model"),
        pytest.param({"agent_type": "worker", "model": "not-a-model"}, "unknown model 'not-a-model'; choose one of: ", "not-a-model", id="unknown-parent-model"),
    ],
)
async def test_agent_tool_rejects_model_policy_violation_locally(
    tmp_path: Path, arguments: dict, error_prefix: str, parent_model: str | None,
) -> None:
    call = ToolCall("agent-1", "agent", {"prompt": "inspect", "description": "task", **arguments})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])])
    loop = _root_loop(tmp_path, backend)
    if parent_model is not None:
        backend.model = parent_model
    try:
        async for _ in loop.run_turn("start", origin=MessageOrigin.USER):
            pass
        result = next(message.tool_result for message in branch_messages(loop.store) if message.tool_result)
        assert result.is_error
        assert result.content.startswith(f"agent error: {error_prefix}"), result.content
    finally:
        await loop.close()
        loop.store.close()
