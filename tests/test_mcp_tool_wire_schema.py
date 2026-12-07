"""An MCP tool schema with a top-level combinator must not reach any provider wire."""

import importlib
import json
from pathlib import Path

import pytest

from zeta.core.abort import AbortSignal
from zeta.mcp import MCPConfig, MCPServerConfig, mount_mcp_servers
from zeta.mcp.client import tools_from_result
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.providers.anthropic_payload import build_messages_payload
from zeta.providers.google import _prepare as google_request
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry

mount_module = importlib.import_module("zeta.mcp.mount")
_FORBIDDEN = {"allOf", "anyOf", "oneOf", "enum", "not"}


class _SchemaServer:
    """Fake MCP server whose tools/list result carries the given input schemas."""

    def __init__(self, tools: list[dict[str, object]]) -> None:
        self.protocol_version = "2025-06-18"
        self.capabilities = {"tools": {}}
        self._tools = tools

    def set_failure_sink(self, sink) -> None:
        del sink

    def set_notification_sink(self, sink) -> None:
        del sink

    async def connect(self) -> None:
        return None

    async def list_tools(self):
        return tools_from_result({"tools": self._tools})

    async def call_tool(self, name: str, arguments: dict[str, object], abort_signal: AbortSignal):
        del name, arguments, abort_signal
        return {"content": [], "isError": False, "structuredContent": None}

    async def close(self) -> None:
        return None


_BRANCHES = [
    {"properties": {"id": {"type": "string"}, "verbose": {"type": "boolean"}}, "required": ["id", "verbose"]},
    {"properties": {"slug": {"type": "string"}, "verbose": {"type": "boolean"}}, "required": ["slug", "verbose"]},
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lookup", "required"),
    [
        pytest.param({"type": "object", "anyOf": _BRANCHES}, ["verbose"], id="anyOf"),
        pytest.param({"type": "object", "oneOf": _BRANCHES}, ["verbose"], id="oneOf"),
        pytest.param({"type": "object", "allOf": _BRANCHES}, ["id", "slug", "verbose"], id="allOf"),
        pytest.param({"type": "object", "anyOf": _BRANCHES, "required": [{}]}, None, id="malformed-required"),
        pytest.param(
            {"type": "object", "properties": {"meta": True, "id": {"type": "string"}}, "required": ["id"]},
            "unchanged",
            id="boolean-property",
        ),
    ],
)
async def test_mcp_top_level_combinator_is_lifted_off_every_provider_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lookup: dict[str, object], required: list[str] | str | None
) -> None:
    server = _SchemaServer([
        {"name": "lookup", "description": "find a page", "inputSchema": lookup},
        {"name": "scalar", "inputSchema": {"type": "string"}},
        {"name": "ping", "inputSchema": {"type": "object"}},
    ])
    # test-contract: seam the mount client factory is the fake MCP server boundary
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: server)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    notices: list[str] = []
    config = MCPServerConfig("wiki", "stdio", "unused")
    mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / "mcp.json", {"wiki": config}), notice_sink=notices.append)
    try:
        messages = [Message(MessageRole.USER, [TextContent("hi")])]
        anthropic = {
            tool["name"]: tool["input_schema"]
            for tool in build_messages_payload(messages, registry.schemas, model="claude-opus-5-5", max_tokens=4096, thinking_budget=0)["tools"]
        }
        google = {
            tool["name"]: tool["parameters"]
            for tool in json.loads(google_request(messages, registry.schemas))["tools"][0]["functionDeclarations"]
        }
        for provider, wire in {"anthropic": anthropic, "google": google}.items():
            assert "wiki__ping" in wire, provider
            assert "wiki__scalar" not in wire, provider
            if required is None:
                assert "wiki__lookup" not in wire, provider
                continue
            schema = wire["wiki__lookup"]
            if required == "unchanged":
                assert json.dumps(schema) == json.dumps(lookup), provider
                continue
            assert not _FORBIDDEN & set(schema), f"{provider}: {schema}"
            assert schema["type"] == "object", provider
            assert set(schema["properties"]) == {"id", "slug", "verbose"}, provider
            assert schema["required"] == required, provider
            assert next(iter(set(lookup) & _FORBIDDEN)) in schema["description"], provider
        assert any("mcp · wiki dropped tool scalar" in notice for notice in notices), notices
        assert (required is None) == any("mcp · wiki dropped tool lookup" in notice for notice in notices), notices
    finally:
        await mount.close()
        await registry.close()
