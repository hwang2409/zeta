"""Tool-selection runtime guidance, schema accuracy, and TUI/serve composition."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, owned_app
from tests.support.serve_close import close_serve
from tests.support.sockets import short_socket_path
from tests.test_server import _connect, _frames_until_event, _named_events, _request
from zeta.cli.main import build_parser
from zeta.core.delivery_tool_policy import (
    CausalToolPolicyOwner,
    PolicyOverlay,
    PolicyRevision,
)
from zeta.core.project_context import load_project_context
from zeta.core.store import ConversationStore
from zeta.models.catalog import OpenAIModelMetadata
from zeta.prompts import load_runtime_guidance
from zeta.protocol.types import MessageOrigin, MessageRole, TextContent
from zeta.providers import ollama as ollama_provider
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.providers.codex_payload import build_responses_payload
from zeta.providers.openai_payload import chat_payload
from zeta.runtime.loop.agent import AgentLoop
from zeta.runtime.project_registry_state import ProjectRegistryState
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tui import app as tui_app_module
from zeta.tui.bootstrap import create_app

_WORKSPACE_TOOLS = ("read", "search", "edit", "write", "bash")
_FORBIDDEN_TOP_LEVEL = ("allOf", "anyOf", "oneOf", "enum", "not")


@asynccontextmanager
async def _registry_at(path: Path, **kwargs: Any):
    registry = ToolRegistry(path, skill_catalog=SkillCatalog.empty(), **kwargs)
    try:
        yield registry
    finally:
        await registry.close()


def _system_text(messages: list[Any]) -> str:
    return "\n\n".join(
        block.text
        for message in messages
        if message.role is MessageRole.SYSTEM
        for block in message.content
        if isinstance(block, TextContent)
    )


def _assert_guidance_present(text: str) -> None:
    assert "Prefer built-in tools when available" in text
    assert "`read` for known paths and line ranges" in text
    assert "`search` for workspace content when available" in text
    assert "`edit` for atomic targeted replacements" in text
    assert "`write` for creating files" in text
    assert "Use `bash` for commands, Git, tests" in text


def _assert_provider_tool_mapping(messages: list[Any], schemas: list[dict[str, Any]]) -> None:
    by_name = {schema["name"]: schema for schema in schemas}
    for name in _WORKSPACE_TOOLS:
        assert name in by_name
        assert not any(key in by_name[name]["parameters"] for key in _FORBIDDEN_TOP_LEVEL)

    codex = build_responses_payload(messages, schemas, model="gpt-5.4")
    _assert_guidance_present(codex["instructions"])
    codex_tools = {tool["name"]: tool for tool in codex["tools"]}
    for name in _WORKSPACE_TOOLS:
        assert codex_tools[name]["description"] == by_name[name]["description"]
        assert codex_tools[name]["parameters"]["type"] == "object"

    anthropic = build_messages_payload(
        messages, schemas, model="claude-sonnet-4-6", max_tokens=2048, thinking_budget=0,
    )
    anthropic_system = "\n".join(block["text"] for block in anthropic["system"] if block["type"] == "text")
    _assert_guidance_present(anthropic_system)
    anthropic_tools = {tool["name"]: tool for tool in anthropic["tools"]}
    for name in _WORKSPACE_TOOLS:
        assert anthropic_tools[name]["description"] == by_name[name]["description"]
        assert anthropic_tools[name]["input_schema"]["type"] == "object"

    openai = chat_payload(
        messages,
        schemas,
        model="local/qwen",
        capabilities=OpenAIModelMetadata(tools=True, supported_parameters=("tool_choice", "parallel_tool_calls")),
        scope="local/qwen",
    )
    openai_system = "\n".join(row["content"] for row in openai["messages"] if row["role"] == "system")
    _assert_guidance_present(openai_system)
    openai_tools = {tool["function"]["name"]: tool["function"] for tool in openai["tools"]}
    for name in _WORKSPACE_TOOLS:
        assert openai_tools[name]["description"] == by_name[name]["description"]

    ollama_tools = {tool["function"]["name"]: tool["function"] for tool in ollama_provider._tools(schemas)}
    for name in _WORKSPACE_TOOLS:
        assert ollama_tools[name]["description"] == by_name[name]["description"]


@pytest.mark.asyncio
async def test_runtime_guidance_and_workspace_tool_schemas(tmp_path: Path) -> None:
    guidance = load_runtime_guidance()
    assert "Old tool output can be evicted or summarized" in guidance
    _assert_guidance_present(guidance)

    home = tmp_path / "home"
    home.mkdir()
    (home / "AGENTS.md").write_text("Custom home identity.", encoding="utf-8")
    default_ctx = load_project_context(
        cwd=tmp_path,
        repo_root=tmp_path,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        registry=ProjectRegistryState(None),
    )
    assert "Custom home identity." in default_ctx.system_prompt
    _assert_guidance_present(default_ctx.system_prompt)

    (home / "SYSTEM.md").write_text("Custom system override.", encoding="utf-8")
    override_ctx = load_project_context(
        cwd=tmp_path,
        repo_root=tmp_path,
        zeta_home=home,
        catalog=SkillCatalog.empty(),
        registry=ProjectRegistryState(None),
    )
    assert "Custom system override." in override_ctx.system_prompt
    _assert_guidance_present(override_ctx.system_prompt)

    async with _registry_at(tmp_path) as registry:
        schemas = {schema["name"]: schema for schema in registry.schemas}

    read_props = schemas["read"]["parameters"]["properties"]
    assert "1-based inclusive" in read_props["files"]["items"]["properties"]["ranges"]["description"]
    assert "[[1, 40]]" in read_props["files"]["items"]["properties"]["ranges"]["description"]
    assert "files mode only" in read_props["numbered"]["description"]
    assert "0-based" in read_props["offset"]["description"]
    assert "lines" in read_props["limit"]["description"]

    search_props = schemas["search"]["parameters"]["properties"]
    assert "Ripgrep" in search_props["pattern"]["description"]
    assert "session cwd" in search_props["paths"]["description"]
    assert "default 0" in search_props["context"]["description"]
    assert "default 200" in search_props["max"]["description"]

    edit_props = schemas["edit"]["parameters"]["properties"]
    assert "cannot combine with files" in edit_props["path"]["description"]
    assert "cannot combine with edits or files" in edit_props["old_string"]["description"]
    assert "cannot combine with path" in edit_props["files"]["description"]

    write_props = schemas["write"]["parameters"]["properties"]
    assert "default false" in write_props["create_parents"]["description"]


@pytest.mark.asyncio
async def test_bash_description_names_only_available_native_tools(tmp_path: Path) -> None:
    async with _registry_at(tmp_path) as full_registry:
        full_schemas = full_registry.schemas
        full_bash = {s["name"]: s for s in full_schemas}["bash"]["description"]
        assert "read for known files/ranges" in full_bash
        assert "search for workspace content" in full_bash
        assert "edit for targeted replacements" in full_bash
        assert "write for file creates/overwrites" in full_bash
        assert "run_background" in full_bash
        assert "background tasks or child agents" in full_bash

        # Mid-turn delivery policy narrowing drops unavailable options in both schemas and allowed_schemas.
        owner = CausalToolPolicyOwner(PolicyRevision(
            causal_policy_id="cause-1",
            root_session_id="root-1",
            revision=1,
            previous_revision=0,
            overlay=PolicyOverlay(frozenset({("bash", None), ("read", None)}), "allow"),
            policy_request_digest="a" * 64,
        ))
        with full_registry.delivery_turn(owner):
            narrowed_live = {s["name"]: s for s in full_registry.schemas}["bash"]["description"]
            narrowed_snapshot = {s["name"]: s for s in full_registry.allowed_schemas(full_schemas)}["bash"]["description"]
        for desc in (narrowed_live, narrowed_snapshot):
            assert "read for known files/ranges" in desc
            for absent in ("search", "edit", "write", "run_background", "child agents"):
                assert absent not in desc

    async with _registry_at(tmp_path, tool_deny=("search",)) as no_search:
        desc = {s["name"]: s for s in no_search.schemas}["bash"]["description"]
        assert "search" not in desc
        assert "read for known files/ranges" in desc
        assert "edit for targeted replacements" in desc
        assert "write for file creates/overwrites" in desc
        assert "run_background" in desc

    async with _registry_at(tmp_path, tool_allow=("bash",)) as bash_only:
        desc = {s["name"]: s for s in bash_only.schemas}["bash"]["description"]
        assert "Timeouts are in seconds" in desc
        for absent in ("read", "search", "edit", "write", "run_background", "background tasks", "child agents"):
            assert absent not in desc

    # Agent depth cap hides agent without claiming child agents in bash's description.
    store = ConversationStore(tmp_path / "depth-session", cwd=tmp_path)
    backend = FakeBackend([ScriptedTurn([TextContent("ok")])])
    loop = AgentLoop(
        backend,
        store,
        max_agent_depth=0,
        skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True,
    )
    try:
        async for _ in loop.run_turn("check depth", origin=MessageOrigin.USER):
            pass
        sent_schemas = {s["name"]: s for s in backend.calls[0][1]}
        assert "agent" not in sent_schemas
        bash_desc = sent_schemas["bash"]["description"]
        assert "run_background" in bash_desc
        assert "background tasks" in bash_desc
        assert "child agents" not in bash_desc
    finally:
        try:
            await loop.close()
        finally:
            store.close()

    # Non-packaged custom bash registration keeps its own description untouched.
    async with _registry_at(tmp_path, register_builtin=False) as custom:
        custom.register("bash", lambda _args: "ok", description="custom shell")
        assert custom.schemas[0]["description"] == "custom shell"


@pytest.mark.asyncio
async def test_shipped_tui_prompt_composition_and_provider_tool_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "tui-home"
    home.mkdir(mode=0o700)
    os.chmod(home, 0o700)
    (home / "AGENTS.md").write_text("TUI home identity.", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    backend = FakeBackend([ScriptedTurn([TextContent("ok")])])

    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(
        tui_app_module,
        "build_backend",
        lambda provider, model, **_kwargs: (backend, model or "offline"),
    )

    app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    async with owned_app(app):
        async def run_turn() -> None:
            async for _ in app.loop.run_turn("check prompt", origin=MessageOrigin.USER):
                pass

        await await_or_fail(run_turn(), what="TUI prompt composition turn")

    assert len(backend.calls) == 1
    messages, schemas = backend.calls[0]
    system_prompt = _system_text(messages)
    assert "TUI home identity." in system_prompt
    _assert_guidance_present(system_prompt)
    _assert_provider_tool_mapping(messages, schemas)


@pytest.mark.asyncio
async def test_shipped_serve_prompt_composition_and_tool_mapping(tmp_path: Path) -> None:
    home = tmp_path / "serve-home"
    home.mkdir(mode=0o700)
    os.chmod(home, 0o700)
    (home / "AGENTS.md").write_text("Serve home identity.", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    backend = FakeBackend([ScriptedTurn([TextContent("ok")])])

    server = ZetaServer(
        home=home,
        cwd=workspace,
        provider="codex",
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, _home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        hello = {"protocol_version": "1.2", "client_version": "1.1", "features": []}
        assert "result" in (await _request(reader, writer, 1, "hello", hello))[-1]
        created = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]
        assert "result" in created, created
        frames = await _request(reader, writer, 3, "send", {"text": "check serve prompt"})
        if not _named_events(frames, "agent_end"):
            frames += await _frames_until_event(reader, "agent_end")
    finally:
        await close_serve(server, writer)

    assert len(backend.calls) == 1
    messages, schemas = backend.calls[0]
    system_prompt = _system_text(messages)
    assert "Serve home identity." in system_prompt
    _assert_guidance_present(system_prompt)
    _assert_provider_tool_mapping(messages, schemas)
