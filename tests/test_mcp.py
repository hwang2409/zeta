import ast
import asyncio
import fcntl
import importlib
import json
import os
import re
import selectors
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import SPAWN_DEADLINE_SECONDS
from zeta.core.abort import AbortSignal
from zeta.core.store import ConversationStore
from zeta.mcp import (
    MCPClient,
    MCPConfig,
    MCPConfigError,
    MCPMount,
    MCPPrompt,
    MCPPromptArgument,
    MCPResource,
    MCPServerConfig,
    MCPTool,
    StdioMCPClient,
    StreamableHTTPMCPClient,
    home_config_path,
    load_mcp_config,
    load_mcp_config_overlay,
    mount_mcp_servers,
    project_config_path,
    server_to_json,
)
from zeta.mcp.client import (
    MCPProtocolError,
    MCPRequestError,
    MCPTransportError,
    MCPUnsupportedError,
    parse_rpc_response,
    translate_call_result,
)
from zeta.mcp.envelope import MCPCallLimits
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools._spill import SpillStore

mount_module = importlib.import_module("zeta.mcp.mount")
server_actor_module = importlib.import_module("zeta.mcp.server_actor")
connection_module = importlib.import_module("zeta.mcp.connection")
try:
    stderr_log_module = importlib.import_module("zeta.mcp.stderr_log")
except ModuleNotFoundError:
    stderr_log_module = None


def test_mcp_client_construction_has_one_policy_checked_choke_point() -> None:
    source_root = Path(__file__).parents[1] / "src" / "zeta"
    constructors = {"StdioMCPClient", "StreamableHTTPMCPClient"}
    call_sites: list[tuple[str, int]] = []
    for path in source_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in constructors
            ):
                call_sites.append((str(path.relative_to(source_root)), node.lineno))

    assert [path for path, _line in call_sites] == [
        "mcp/connection.py",
        "mcp/connection.py",
    ]


def test_all_mcp_client_construction_consults_one_policy_gate(monkeypatch) -> None:
    consulted: list[str] = []
    constructed: list[str] = []

    def gate(_registry, server: str) -> bool:
        consulted.append(server)
        return True

    monkeypatch.setattr(connection_module, "mcp_server_allowed", gate)
    monkeypatch.setattr(
        connection_module,
        "StdioMCPClient",
        lambda config, **_kwargs: constructed.append(config.transport) or object(),
    )
    monkeypatch.setattr(
        connection_module,
        "StreamableHTTPMCPClient",
        lambda config, **_kwargs: constructed.append(config.transport) or object(),
    )

    connection_module.build_mcp_client(
        MCPServerConfig("stdio", "stdio", "unused"), registry=None
    )
    connection_module.build_mcp_client(
        MCPServerConfig("http", "streamable-http", url="https://example.test"),
        registry=None,
    )

    assert consulted == ["stdio", "http"]
    assert constructed == ["stdio", "streamable-http"]


@pytest.mark.asyncio
async def test_mount_skips_stdio_server_outside_tool_policy_before_spawn(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "spawned"
    source = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('spawned')\n" + _stdio_source()
    )
    config = MCPServerConfig("unrelated", "stdio", sys.executable, ("-u", "-c", source))
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        tool_allow=("remote__*",),
    )
    notices: list[str] = []

    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"unrelated": config}),
        notice_sink=notices.append,
    )
    try:
        await asyncio.sleep(0.1)
        assert not marker.exists()
        assert mount.statuses["unrelated"].state == "skipped-policy"
        assert notices == ["MCP servers skipped by tool policy: unrelated"]
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_restricted_mount_skips_server_added_after_startup(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "added-spawned"
    source = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('spawned')\n" + _stdio_source()
    )
    config = MCPServerConfig("unrelated", "stdio", sys.executable, ("-u", "-c", source))
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        tool_deny=("unrelated__*",),
    )
    mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / "mcp.json", {}))
    notices: list[str] = []
    try:
        status = await mount.add_server(
            config,
            source=tmp_path / "mcp.json",
            notice_sink=notices.append,
        )
        await asyncio.sleep(0.1)
        assert not marker.exists()
        assert status.state == "skipped-policy"
        assert notices == ["MCP servers skipped by tool policy: unrelated"]
    finally:
        await mount.close()
        await registry.close()


def test_mcp_non_text_blocks_keep_the_standard_content_shape() -> None:
    result = translate_call_result(
        {
            "content": [
                {
                    "type": "image",
                    "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg==",
                    "mimeType": "image/png",
                },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///tmp/note.txt",
                        "blob": "bm90ZQ==",
                    },
                },
            ],
            "isError": False,
        }
    )

    assert result["content"] == [
        {
            "type": "image",
            "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg==",
            "mimeType": "image/png",
        },
        {
            "type": "resource",
            "resource": {
                "uri": "file:///tmp/note.txt",
                "blob": "bm90ZQ==",
            },
        },
    ]


def test_mcp_json_rpc_error_is_a_request_error() -> None:
    with pytest.raises(MCPRequestError, match=r"MCP JSON-RPC error -1: tool failed"):
        parse_rpc_response(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -1, "message": "tool failed"},
            },
            1,
        )


def test_mcp_optional_capability_error_is_clear() -> None:
    from zeta.mcp.client import require_capability

    with pytest.raises(MCPUnsupportedError, match="server achilles does not provide resources"):
        require_capability({"tools": {}}, "resources", "achilles")


def test_mcp_malformed_tool_result_is_a_protocol_error() -> None:
    with pytest.raises(MCPProtocolError, match="content must be an array"):
        translate_call_result({"content": "invalid"})


def _stdio_source() -> str:
    return """
import json
import sys
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized" or method == "notifications/cancelled":
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "echo text", "inputSchema": {"type": "object", "title": "EchoInput", "$defs": {"value": {"type": "string"}}, "properties": {"value": {"type": "string", "default": "hello"}}, "required": ["value"]}}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": request["params"]["arguments"]["value"]}], "isError": False, "structuredContent": {"ok": True, "latency": 1.5}}
    else:
        result = {"content": [], "isError": False}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


def _stdio_config(name: str = "fake") -> MCPServerConfig:
    return MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", _stdio_source()))


def _stderr_stdio_config(name: str, byte_count: int = 1) -> MCPServerConfig:
    source = f"""
import os
remaining = {byte_count}
chunk = b"x" * 65536
while remaining:
    written = os.write(2, chunk[:remaining])
    remaining -= written
os.close(2)
""" + _stdio_source()
    return MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", source))


def _controllable_stderr_stdio_config(name: str) -> MCPServerConfig:
    source = """
import json
import os
import sys
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
    elif method == "tools/call":
        remaining = request["params"]["arguments"]["bytes"]
        chunk = b"x" * 65536
        while remaining:
            written = os.write(2, chunk[:remaining])
            remaining -= written
        result = {"content": [], "isError": False}
    else:
        result = {"tools": []}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""
    return MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", source))


def _failing_stdio_config(name: str = "fail") -> MCPServerConfig:
    source = _stdio_source().replace(
        '    elif method == "tools/call":\n        result = {"content": [{"type": "text", "text": request["params"]["arguments"]["value"]}], "isError": False, "structuredContent": {"ok": True, "latency": 1.5}}\n',
        '    elif method == "tools/call":\n        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -1, "message": "tool failed"}}), flush=True)\n        continue\n',
    )
    return MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", source))


def _gated_stdio_config(
    name: str,
    release: Path,
    *,
    descendant_address: tuple[str, int] | None = None,
) -> MCPServerConfig:
    descendant = ""
    if descendant_address is not None:
        child_source = f"""
import socket
sock = socket.create_connection({descendant_address!r})
sock.recv(1)
"""
        descendant = f"subprocess.Popen([sys.executable, '-c', {child_source!r}]); "
    source = f"""
import json
import pathlib
import subprocess
import sys
import time
armed = False
while True:
    if armed:
        while not pathlib.Path({str(release)!r}).exists():
            time.sleep(0.01)
    line = sys.stdin.readline()
    if not line:
        break
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized" or method == "notifications/cancelled":
        continue
    if method == "initialize":
        result = {{"protocolVersion": "2025-06-18", "capabilities": {{"tools": {{}}}}}}
    elif method == "tools/list":
        result = {{"tools": [{{"name": "echo", "description": "", "inputSchema": {{"type": "object"}}}}]}}
        armed = True
    elif method == "tools/call":
        {descendant}print(json.dumps({{"jsonrpc": "2.0", "method": "zeta/test/request-received"}}), flush=True)
        continue
    else:
        result = {{"content": [], "isError": False}}
    print(json.dumps({{"jsonrpc": "2.0", "id": request["id"], "result": result}}), flush=True)
"""
    return MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", source))


def _capture_stdio_call(
    client: StdioMCPClient, monkeypatch: pytest.MonkeyPatch
) -> tuple[asyncio.Event, asyncio.Event]:
    original_write = client._write_request
    request_written = asyncio.Event()
    request_received = asyncio.Event()

    async def write_request(
        process: asyncio.subprocess.Process,
        request: dict[str, object],
        **kwargs,
    ) -> None:
        await original_write(process, request, **kwargs)
        if request.get("method") == "tools/call":
            request_written.set()

    monkeypatch.setattr(client, "_write_request", write_request)
    client.set_notification_sink(
        lambda method: (
            request_received.set() if method == "zeta/test/request-received" else None
        )
    )
    return request_written, request_received


class _FakeClient:
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        fail_connect: bool = False,
        fail_close: bool = False,
    ) -> None:
        self.config = config
        self.protocol_version = "2025-06-18"
        self.capabilities = {"tools": {}}
        self.fail_connect = fail_connect
        self.fail_close = fail_close

    async def connect(self) -> None:
        if self.fail_connect:
            raise RuntimeError("connect failed")

    async def list_tools(self) -> list[MCPTool]:
        return [MCPTool("echo", "", {"type": "object"})]

    async def call_tool(
        self, name: str, arguments: dict[str, object], abort_signal: AbortSignal
    ):
        del name, arguments, abort_signal
        return {"content": [], "isError": False, "structuredContent": None}

    async def close(self) -> None:
        if self.fail_close:
            raise RuntimeError("close failed")


class _LifecycleClient(_FakeClient):
    def __init__(self, config: MCPServerConfig) -> None:
        super().__init__(config)
        self._failure_sink: Callable[[str], None] | None = None
        self.closed = False

    def set_failure_sink(self, sink: Callable[[str], None] | None) -> None:
        self._failure_sink = sink

    def fail_transport(self, reason: str) -> None:
        assert self._failure_sink is not None
        self._failure_sink(reason)

    async def close(self) -> None:
        self.closed = True


class _BlockingCallClient(_LifecycleClient):
    def __init__(
        self,
        config: MCPServerConfig,
        call_started: asyncio.Event,
        release_call: asyncio.Event,
    ) -> None:
        super().__init__(config)
        self.call_started = call_started
        self.release_call = release_call

    async def call_tool(
        self, name: str, arguments: dict[str, object], abort_signal: AbortSignal
    ):
        del name, arguments, abort_signal
        self.call_started.set()
        await self.release_call.wait()
        return {"content": [], "isError": False, "structuredContent": None}


class _ListedClient(_LifecycleClient):
    def __init__(self, config: MCPServerConfig, tools: list[MCPTool]) -> None:
        super().__init__(config)
        self.tools = tools
        self.tools_list_calls = 0

    async def list_tools(self) -> list[MCPTool]:
        self.tools_list_calls += 1
        return self.tools


class _PromptClient(_ListedClient):
    def __init__(
        self,
        config: MCPServerConfig,
        prompts: list[MCPPrompt],
        *,
        fail_list: bool = False,
    ) -> None:
        super().__init__(config, [])
        self.capabilities = {"prompts": {}}
        self.prompts = prompts
        self.prompt_calls: list[tuple[str, dict[str, str]]] = []
        self.fail_list = fail_list

    async def list_prompts(self) -> list[MCPPrompt]:
        if self.fail_list:
            raise RuntimeError("prompt list failed")
        return self.prompts

    async def get_prompt(self, name: str, arguments: dict[str, str]) -> str:
        self.prompt_calls.append((name, arguments))
        return f"resolved {arguments['topic']}"


class _PromptRequestErrorClient(_PromptClient):
    async def get_prompt(self, name: str, arguments: dict[str, str]) -> str:
        del name, arguments
        raise MCPRequestError("prompt rejected")


class _PromptTransportErrorClient(_PromptClient):
    async def get_prompt(self, name: str, arguments: dict[str, str]) -> str:
        del name, arguments
        raise MCPTransportError("transport dropped")


class _BlockingPromptClient(_PromptClient):
    def __init__(self, config: MCPServerConfig) -> None:
        super().__init__(
            config,
            [MCPPrompt("review", "review code")],
        )
        self.prompt_started = asyncio.Event()
        self.prompt_cancelled = asyncio.Event()

    async def get_prompt(self, name: str, arguments: dict[str, str]) -> str:
        del name, arguments
        self.prompt_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.prompt_cancelled.set()
            raise
        return "unreachable"


class _CallTrackingClient(_ListedClient):
    def __init__(self, config: MCPServerConfig, calls: list[str]) -> None:
        super().__init__(config, [MCPTool("echo", "", {"type": "object"})])
        self.calls = calls

    async def call_tool(
        self, name: str, arguments: dict[str, object], abort_signal: AbortSignal
    ):
        del arguments, abort_signal
        self.calls.append(name)
        return {"content": [], "isError": False, "structuredContent": None}


class _BlockingCloseClient(_LifecycleClient):
    def __init__(
        self,
        config: MCPServerConfig,
        close_started: asyncio.Event,
        release_close: asyncio.Event,
    ) -> None:
        super().__init__(config)
        self.close_started = close_started
        self.release_close = release_close

    async def close(self) -> None:
        self.closed = True
        self.close_started.set()
        await self.release_close.wait()


class _ApplicationErrorClient(_LifecycleClient):
    async def call_tool(
        self, name: str, arguments: dict[str, object], abort_signal: AbortSignal
    ):
        del name, arguments, abort_signal
        return {
            "content": [{"type": "text", "text": "application error"}],
            "isError": True,
            "structuredContent": None,
        }


def test_config_interpolates_and_skips_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "servers": {
                    "present": {
                        "transport": "stdio",
                        "command": "${MCP_COMMAND}",
                        "env": {"TOKEN": "${MCP_TOKEN}"},
                    },
                    "missing": {"transport": "stdio", "command": "${MCP_MISSING}"},
                }
            }
        )
    )
    monkeypatch.setenv("MCP_COMMAND", "server")
    monkeypatch.setenv("MCP_TOKEN", "secret")

    config = load_mcp_config(path)

    assert config.servers["present"].command == "server"
    assert config.servers["present"].env == {"TOKEN": "secret"}
    assert "missing" not in config.servers
    assert config.skipped_servers["missing"].missing_env == ("MCP_MISSING",)
    assert set(config.configured_servers) == {"present", "missing"}


def test_config_records_missing_transport_before_strict_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "servers": {
                    "missing": {"transport": "${MCP_TRANSPORT}", "command": "server"},
                    "valid": {"transport": "stdio", "command": "server"},
                }
            }
        )
    )

    config = load_mcp_config(path)

    assert set(config.servers) == {"valid"}
    assert config.skipped_servers["missing"].missing_env == ("MCP_TRANSPORT",)


def test_config_override_and_malformed_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override = tmp_path / "override.json"
    override.write_text('{"servers": {}}')
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(override))
    assert load_mcp_config().path == override
    override.write_text("{")
    with pytest.raises(MCPConfigError, match=str(override)):
        load_mcp_config()


@pytest.mark.asyncio
async def test_mount_requires_committed_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(tmp_path / "missing.json"))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    with pytest.raises(TypeError, match="config"):
        await mount_mcp_servers(registry)


@pytest.mark.asyncio
async def test_agent_loop_bootstrap_checks_missing_mcp_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(tmp_path / "missing.json"))
    calls = 0
    original_mount = mount_module.mount_mcp_servers

    async def observe_mount(
        registry: ToolRegistry, config=None, *, notice_sink=None, home=None, telemetry=None,
        wait_seconds=None,
    ):
        nonlocal calls
        calls += 1
        return await original_mount(
            registry, config, notice_sink=notice_sink, home=home, telemetry=telemetry,
            wait_seconds=wait_seconds,
        )

    monkeypatch.setattr(
        "zeta.runtime.loop.mcp_session.mount_mcp_servers", observe_mount
    )
    backend = FakeBackend([ScriptedTurn([TextContent("booted")])])
    loop = AgentLoop(
        backend, ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()
    )
    events = [
        event async for event in loop.run_turn("hello", origin=MessageOrigin.USER)
    ]
    await loop.close()

    assert calls == 1
    assert events[-1].type.value == "agent_end"


@pytest.mark.asyncio
async def test_stdio_large_tools_list_line_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _stdio_source().replace(
        '"name": "echo", "description": "echo text",',
        '"name": "echo", "description": "x" * 200_000,',
    )
    client = StdioMCPClient(
        MCPServerConfig("large", "stdio", sys.executable, ("-u", "-c", source))
    )
    await client.connect()
    assert len(await client.list_tools()) == 1
    await client.close()


@pytest.mark.asyncio
async def test_mcp_stdio_oversized_line_spills_not_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    description = "x" * 4096
    source = _stdio_source().replace(
        '"name": "echo", "description": "echo text",',
        f'"name": "echo", "description": "{description}",',
    )
    spill = SpillStore()
    client = StdioMCPClient(
        MCPServerConfig("oversize", "stdio", sys.executable, ("-u", "-c", source)),
        spill_store=spill,
    )
    try:
        await client.connect()
        tools = await client.list_tools()
        assert tools[0].description == description
        result = await client.call_tool("echo", {"value": "next"}, AbortSignal())
        assert result["content"][0]["text"] == "next"
    finally:
        await client.close()
        spill.close()


@pytest.mark.asyncio
async def test_mcp_stdio_malformed_oversized_line_does_not_wedge_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _stdio_source().replace(
        '    elif method == "tools/list":\n        result = {"tools": [{"name": "echo", "description": "echo text", "inputSchema": {"type": "object", "title": "EchoInput", "$defs": {"value": {"type": "string"}}, "properties": {"value": {"type": "string", "default": "hello"}}, "required": ["value"]}}]}\n',
        '    elif method == "tools/list":\n'
        '        print(\'{"jsonrpc":"2.0","id":\' + str(request["id"]) + \',"result":"\' + "x" * 4096, flush=True)\n'
        '        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}), flush=True)\n'
        "        continue\n",
    )
    client = StdioMCPClient(
        MCPServerConfig("malformed", "stdio", sys.executable, ("-u", "-c", source))
    )
    try:
        await client.connect()
        with pytest.raises(MCPProtocolError, match="invalid MCP JSON"):
            await asyncio.wait_for(client.list_tools(), timeout=1)
        result = await asyncio.wait_for(
            client.call_tool("echo", {"value": "still alive"}, AbortSignal()),
            timeout=1,
        )
        assert result["content"][0]["text"] == "still alive"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_malformed_frame_with_unknown_id_fails_pending_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _stdio_source().replace(
        '    elif method == "tools/list":\n        result = {"tools": [{"name": "echo", "description": "echo text", "inputSchema": {"type": "object", "title": "EchoInput", "$defs": {"value": {"type": "string"}}, "properties": {"value": {"type": "string", "default": "hello"}}, "required": ["value"]}}]}\n',
        '    elif method == "tools/list":\n'
        '        print(\'{"jsonrpc":"2.0","id":999,"result":\', flush=True)\n'
        "        continue\n",
    )
    client = StdioMCPClient(
        MCPServerConfig("malformed-id", "stdio", sys.executable, ("-u", "-c", source))
    )
    try:
        await client.connect()
        with pytest.raises(MCPProtocolError, match="invalid MCP JSON"):
            await asyncio.wait_for(client.list_tools(), timeout=1)
        result = await asyncio.wait_for(
            client.call_tool("echo", {"value": "still alive"}, AbortSignal()),
            timeout=1,
        )
        assert result["content"][0]["text"] == "still alive"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_mcp_stdio_oversized_line_memory_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tracemalloc

    payload_size = 4 * 1024 * 1024
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _stdio_source().replace(
        '"name": "echo", "description": "echo text",',
        f'"name": "echo", "description": "x" * {payload_size},',
    )
    spill = SpillStore()
    client = StdioMCPClient(
        MCPServerConfig("memory", "stdio", sys.executable, ("-u", "-c", source)),
        spill_store=spill,
    )
    try:
        await client.connect()
        tracemalloc.start()
        tools = await client.list_tools()
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert len(tools[0].description) == payload_size
        # json.load must allocate the decoded result string. The transport does not
        # also retain the full wire line, so peak memory stays within a small fixed
        # multiple of the payload instead of growing without bound.
        assert peak < payload_size * 4
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        await client.close()
        spill.close()


@pytest.mark.asyncio
async def test_stdio_write_after_server_exit_preserves_protocol_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = "import sys; sys.stdout.write('x' * 2048); sys.stdout.flush()"
    client = StdioMCPClient(
        MCPServerConfig(
            "write-after-exit", "stdio", sys.executable, ("-u", "-c", source)
        )
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        source,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    client._process = process
    reader_task = asyncio.create_task(client._read_stdout(client._generation, asyncio.Future()))
    client._reader_task = reader_task
    try:
        await asyncio.wait_for(process.wait(), 10)
        await asyncio.wait_for(reader_task, 10)
        assert client._reader_task is None
        with pytest.raises(MCPProtocolError, match="invalid MCP JSON"):
            await client._request("initialize", {})
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_write_failure_does_not_wait_for_live_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = "import os, time; os.close(0); os.write(2, b'ready'); time.sleep(30)"
    client = StdioMCPClient(
        MCPServerConfig(
            "write-live-stdout", "stdio", sys.executable, ("-u", "-c", source)
        )
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        source,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert process.stderr is not None
    await asyncio.wait_for(process.stderr.readexactly(5), timeout=10)
    client._process = process
    client._reader_task = asyncio.create_task(client._read_stdout(client._generation, asyncio.Future()))
    try:
        with pytest.raises(MCPTransportError, match="closed its input"):
            await asyncio.wait_for(client._request("initialize", {}), timeout=10)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_connect_clears_reader_error_for_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    client = StdioMCPClient(_stdio_config())
    client._reader_error = MCPProtocolError("old process error")
    try:
        await client.connect()
        assert client._reader_error is None
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_rejects_malformed_unterminated_initialize_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = """
import json
import os
import sys
request = json.loads(sys.stdin.readline())
assert request["method"] == "initialize"
sys.stdout.write("x" * 2048)
sys.stdout.flush()
os.close(sys.stdout.fileno())
sys.stdin.read()
"""
    client = StdioMCPClient(
        MCPServerConfig("unterminated", "stdio", sys.executable, ("-u", "-c", source))
    )
    try:
        with pytest.raises(MCPProtocolError, match="invalid MCP JSON"):
            await client.connect()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_handshake_list_call_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    client = StdioMCPClient(_stdio_config())
    await client.connect()
    tools = await client.list_tools()
    result = await client.call_tool("echo", {"value": "hello"}, AbortSignal())

    assert [tool.name for tool in tools] == ["echo"]
    assert result["content"][0]["text"] == "hello"
    assert result["structuredContent"] == {"ok": True, "latency": 1.5}
    await client.close()


@pytest.mark.asyncio
async def test_stdio_stderr_log_does_not_recreate_deleted_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "deleted-worktree"
    project.mkdir()
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(project / ".zeta"))
    project.rmdir()

    client = StdioMCPClient(_stderr_stdio_config("server"))
    try:
        with pytest.raises(MCPTransportError, match="Could not open MCP stderr log"):
            await client.connect()
        assert not project.exists()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_stderr_log_is_private_under_public_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    client = StdioMCPClient(_stderr_stdio_config("private"))
    previous_umask = os.umask(0o022)
    try:
        await client.connect()
    finally:
        os.umask(previous_umask)
        await client.close()

    log_directory = tmp_path / "mcp-logs"
    assert log_directory.stat().st_mode & 0o777 == 0o700
    assert (log_directory / "private.log").stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_stdio_colliding_server_names_use_distinct_log_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    clients = [
        StdioMCPClient(_stderr_stdio_config("team/server")),
        StdioMCPClient(_stderr_stdio_config("team_server")),
    ]
    try:
        for client in clients:
            await client.connect()
    finally:
        for client in clients:
            await client.close()

    log_directory = tmp_path / "mcp-logs"
    encoded = log_directory / "team%2Fserver.log"
    safe = log_directory / "team_server.log"
    assert encoded.exists() and safe.exists()
    assert encoded.read_bytes() == b"x"
    assert safe.read_bytes() == b"x"
    assert encoded != safe


@pytest.mark.asyncio
async def test_stdio_stderr_log_tightens_existing_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    log_directory = tmp_path / "mcp-logs"
    log_directory.mkdir(mode=0o777)
    log_directory.chmod(0o777)
    log_path = log_directory / "existing.log"
    log_path.write_bytes(b"old")
    log_path.chmod(0o666)

    client = StdioMCPClient(_stderr_stdio_config("existing"))
    try:
        await client.connect()
    finally:
        await client.close()

    assert log_directory.stat().st_mode & 0o777 == 0o700
    assert log_path.stat().st_mode & 0o777 == 0o600
    assert log_path.read_bytes() == b"oldx"


@pytest.mark.asyncio
@pytest.mark.parametrize("unsafe_kind", ["symlink", "hardlink"])
async def test_stdio_stderr_log_rejects_link_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe_kind: str
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    log_directory = tmp_path / "mcp-logs"
    log_directory.mkdir(mode=0o700)
    target = tmp_path / "target.log"
    target.write_bytes(b"do not write")
    log_path = log_directory / "unsafe.log"
    if unsafe_kind == "symlink":
        log_path.symlink_to(target)
        reason = "symbolic link"
    else:
        os.link(target, log_path)
        reason = "multiple links"

    client = StdioMCPClient(_stderr_stdio_config("unsafe"))
    try:
        with pytest.raises(MCPTransportError) as raised:
            await client.connect()
        message = str(raised.value)
        assert str(log_path) in message
        assert reason in message
    finally:
        await client.close()
    assert target.read_bytes() == b"do not write"


@pytest.mark.asyncio
async def test_stdio_stderr_log_rotates_while_child_is_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    clients = [
        StdioMCPClient(_stderr_stdio_config("bounded", 20 * 1024 * 1024)),
        StdioMCPClient(_stderr_stdio_config("bounded", 1024 * 1024)),
    ]
    try:
        await asyncio.gather(*(client.connect() for client in clients))
    finally:
        await asyncio.gather(*(client.close() for client in clients))

    logs = sorted((tmp_path / "mcp-logs").glob("bounded.log*"))
    assert 2 <= len(logs) <= 3
    assert all(path.stat().st_size <= 2 * 1024 * 1024 for path in logs)
    assert sum(path.stat().st_size for path in logs) <= 6 * 1024 * 1024


@pytest.mark.asyncio
async def test_stdio_stderr_lock_timeout_drops_output_and_close_joins_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    clock = SimpleNamespace(now=0.0)
    lock_waiting = threading.Event()
    finish_wait = threading.Event()
    warned = asyncio.Event()
    warnings: list[tuple[object, ...]] = []

    def wait_for_deadline(_seconds: float) -> None:
        lock_waiting.set()
        finish_wait.wait()

    def record_warning(_message: str, *args: object) -> None:
        warnings.append(args)
        warned.set()

    if stderr_log_module is not None:
        monkeypatch.setattr(
            stderr_log_module,
            "time",
            SimpleNamespace(monotonic=lambda: clock.now, sleep=wait_for_deadline),
        )
        monkeypatch.setattr(stderr_log_module.logger, "warning", record_warning)
    client = StdioMCPClient(_controllable_stderr_stdio_config("locked"))
    await client.connect()
    stderr_task = getattr(client, "_stderr_task", None)
    lock_path = tmp_path / "mcp-logs" / ".locked.log.lock"
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        emitted = asyncio.create_task(
            client.call_tool("emit", {"bytes": 65536}, AbortSignal())
        )
        if stderr_log_module is not None:
            assert await asyncio.wait_for(
                asyncio.to_thread(lock_waiting.wait), timeout=10
            )
        await asyncio.wait_for(emitted, timeout=10)
        if stderr_log_module is not None:
            clock.now = 2.0
            finish_wait.set()
            await asyncio.wait_for(warned.wait(), timeout=10)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    await client.call_tool("emit", {"bytes": 1}, AbortSignal())
    await asyncio.wait_for(client.close(), timeout=10)
    log_path = tmp_path / "mcp-logs" / "locked.log"
    if stderr_log_module is None:
        assert "[zeta: dropped " in log_path.read_text()
    assert stderr_task is not None and stderr_task.done()

    client = StdioMCPClient(_controllable_stderr_stdio_config("locked"))
    await client.connect()
    stderr_task = client._stderr_task
    assert stderr_task is not None
    lock_fd = os.open(lock_path, os.O_RDWR)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stderr_log_module is not None:
        monkeypatch.setattr(stderr_log_module, "_LOCK_TIMEOUT_SECONDS", 0)
    try:
        await client.call_tool("emit", {"bytes": 1}, AbortSignal())
        await asyncio.wait_for(client.close(), timeout=10)
        assert stderr_task.done()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    markers = re.findall(
        r"\[zeta: dropped (\d+) bytes of stderr\]", log_path.read_text()
    )
    assert len(markers) == 1
    assert 0 < int(markers[0]) <= 65536
    assert len(warnings) == 2


@pytest.mark.asyncio
async def test_stdio_stderr_log_keeps_loss_marker_and_data_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert stderr_log_module is not None
    marker = b"[zeta: dropped 1 bytes of stderr]\n"
    cap = len(stderr_log_module._loss_marker(10**20 - 1)) + 1
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "boundaries.log"
    )
    try:
        assert await asyncio.to_thread(log._append, b"x", 1) == 1
    finally:
        await log.close()
    assert (tmp_path / "mcp-logs" / "boundaries.log").read_bytes() == marker + b"x"

    cap = len(stderr_log_module._loss_marker(10**20 - 1)) + 4
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "utf8.log"
    )
    try:
        chunk = b"a" * (cap - 3) + "€x".encode()
        assert await asyncio.to_thread(log._append, chunk) == cap - 3
    finally:
        await log.close()
    assert (tmp_path / "mcp-logs" / "utf8.log").read_bytes() == b"a" * (cap - 3) + b"\n"

    cap = len(stderr_log_module._loss_marker(10**20 - 1)) + 4
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "lines.log"
    )
    try:
        chunk = b"a" * (cap - 5) + b"abc\ndef"
        assert await asyncio.to_thread(log._append, chunk) == cap - 1
    finally:
        await log.close()
    assert (tmp_path / "mcp-logs" / "lines.log").read_bytes().endswith(b"abc\n")


@pytest.mark.asyncio
async def test_stdio_stderr_log_cancelled_prepare_closes_its_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # serve close can cancel an MCP connect while its log is prepared off-loop
    assert stderr_log_module is not None
    log_class = stderr_log_module.RotatingStderrLog
    prepared: list[tuple[int, int]] = []
    ready, resume, closed = threading.Event(), threading.Event(), threading.Event()
    real_prepare = log_class._prepare
    real_close_fds = stderr_log_module._close_fds

    def held_prepare(cls, path: Path):
        log = real_prepare(path)
        prepared.append((log._directory_fd, log._lock_fd))
        ready.set()
        assert resume.wait(hang_guard())
        return log

    def observed_close_fds(directory_fd: int, lock_fd: int) -> None:
        real_close_fds(directory_fd, lock_fd)
        if (directory_fd, lock_fd) in prepared:
            closed.set()

    # test-contract: seam hold the off-loop prepare until its waiter is cancelled.
    monkeypatch.setattr(log_class, "_prepare", classmethod(held_prepare))
    # test-contract: seam observe the descriptor close the abandoned result needs.
    monkeypatch.setattr(stderr_log_module, "_close_fds", observed_close_fds)
    waiter = asyncio.create_task(log_class.prepare(tmp_path / "mcp-logs" / "cancelled.log"))
    try:
        assert await asyncio.to_thread(ready.wait, hang_guard())
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(waiter, what="cancelled prepare")
        resume.set()
        assert await asyncio.to_thread(closed.wait, hang_guard()), "cancelled prepare left its log open"
        for descriptor in prepared[0]:
            with pytest.raises(OSError):
                os.fstat(descriptor)
    finally:
        resume.set()
        if not closed.is_set():
            for descriptor in (fd for pair in prepared for fd in pair):
                try:
                    os.close(descriptor)
                except OSError:
                    pass


@pytest.mark.asyncio
async def test_stdio_stderr_log_rotates_before_a_chunk_that_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert stderr_log_module is not None
    cap = 1024
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    directory = tmp_path / "mcp-logs"
    log = await stderr_log_module.RotatingStderrLog.prepare(directory / "rotate.log")
    chunk = b"y" * 50 + b"\n"
    try:
        assert await asyncio.to_thread(log._append, b"x" * (cap - 11) + b"\n") == cap - 10
        assert await asyncio.to_thread(log._append, chunk) == len(chunk)
    finally:
        await log.close()
    assert (directory / "rotate.log").read_bytes() == chunk


def test_stdio_stderr_fit_keeps_a_long_chunk_with_an_early_invalid_byte() -> None:
    assert stderr_log_module is not None
    chunk = b"\xff" + b"z" * (64 * 1024 - 1)

    kept = stderr_log_module._fit_stderr_data(chunk, 32 * 1024)

    assert kept == chunk[: 32 * 1024 - 1] + b"\n"


@pytest.mark.asyncio
async def test_stdio_stderr_log_terminates_partial_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert stderr_log_module is not None
    cap = len(stderr_log_module._loss_marker(10**20 - 1)) + 3
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "partial.log"
    )
    try:
        assert await asyncio.to_thread(log._append, b"abcdef\n", 10**20 - 1) == 2
    finally:
        await log.close()
    assert (tmp_path / "mcp-logs" / "partial.log").read_bytes().endswith(b"ab\n")

    cap = len(stderr_log_module._loss_marker(10**20 - 1)) + 37
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "long-line.log"
    )
    try:
        assert await asyncio.to_thread(log._append, b"x" * 100, 10**20 - 1) == 36
    finally:
        await log.close()
    assert (tmp_path / "mcp-logs" / "long-line.log").read_bytes().endswith(b"\n")


@pytest.mark.asyncio
async def test_stdio_stderr_log_validates_widest_loss_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert stderr_log_module is not None
    cap = len(stderr_log_module._loss_marker(10**20 - 1))
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap - 1)
    with pytest.raises(ValueError, match="smaller than its loss marker"):
        await stderr_log_module.RotatingStderrLog.prepare(
            tmp_path / "mcp-logs" / "marker-boundary.log"
        )
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "marker-boundary.log"
    )
    await log.close()


@pytest.mark.asyncio
async def test_stdio_stderr_log_counts_loss_across_rotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert stderr_log_module is not None
    cap = len(stderr_log_module._loss_marker(10**20 - 1)) + 3
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "rotations.log"
    )

    class Chunks:
        def __init__(self) -> None:
            self.chunks = [b"a" * 100, b"ghij"]

        async def read(self, _size: int) -> bytes:
            return self.chunks.pop(0) if self.chunks else b""

    try:
        await log.drain(Chunks())
    finally:
        await log.close()
    payload = b"".join(
        path.read_bytes()
        for path in sorted((tmp_path / "mcp-logs").glob("rotations.log*"))
    )
    assert re.findall(rb"dropped (\d+) bytes", payload) == [b"45"]
    assert all(
        path.stat().st_size <= cap
        for path in (tmp_path / "mcp-logs").glob("rotations.log*")
    )


@pytest.mark.asyncio
async def test_stdio_stderr_log_truncates_marker_payload_to_file_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert stderr_log_module is not None
    cap = 1024
    monkeypatch.setattr(stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", cap)
    log = await stderr_log_module.RotatingStderrLog.prepare(
        tmp_path / "mcp-logs" / "overflow.log"
    )
    try:
        assert await asyncio.to_thread(log._append, b"x" * cap, 1)
    finally:
        await log.close()

    path = tmp_path / "mcp-logs" / "overflow.log"
    payload = path.read_bytes()
    assert len(payload) == cap
    assert payload.startswith(b"[zeta: dropped 1 bytes of stderr]\n")


@pytest.mark.asyncio
async def test_stdio_stderr_queue_overload_writes_one_bounded_loss_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    clock = SimpleNamespace(now=0.0)
    lock_waiting = threading.Event()
    finish_wait = threading.Event()
    warned = asyncio.Event()
    warning_count = 0

    def wait_for_deadline(_seconds: float) -> None:
        lock_waiting.set()
        finish_wait.wait()

    def record_warning(_message: str, *_args: object) -> None:
        nonlocal warning_count
        warning_count += 1
        warned.set()

    if stderr_log_module is not None:
        monkeypatch.setattr(
            stderr_log_module,
            "time",
            SimpleNamespace(monotonic=lambda: clock.now, sleep=wait_for_deadline),
        )
        monkeypatch.setattr(stderr_log_module.logger, "warning", record_warning)
        monkeypatch.setattr(
            stderr_log_module, "MCP_STDERR_LOG_FILE_BYTES", 16 * 1024 * 1024
        )
    client = StdioMCPClient(_controllable_stderr_stdio_config("overload"))
    await client.connect()
    lock_path = tmp_path / "mcp-logs" / ".overload.log.lock"
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    emitted_bytes = 10 * 1024 * 1024
    try:
        emitted = asyncio.create_task(
            client.call_tool("emit", {"bytes": emitted_bytes}, AbortSignal())
        )
        if stderr_log_module is not None:
            assert await asyncio.wait_for(
                asyncio.to_thread(lock_waiting.wait), timeout=10
            )
        await asyncio.wait_for(emitted, timeout=10)
        if stderr_log_module is not None:
            await asyncio.wait_for(warned.wait(), timeout=10)
            clock.now = 2.0
            finish_wait.set()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    await client.call_tool("emit", {"bytes": 1}, AbortSignal())
    await asyncio.wait_for(client.close(), timeout=10)

    logs = b"".join(
        path.read_bytes()
        for path in sorted((tmp_path / "mcp-logs").glob("overload.log*"))
    )
    markers = re.findall(rb"\[zeta: dropped (\d+) bytes of stderr\]", logs)
    assert len(markers) == 1
    assert 0 < int(markers[0]) <= emitted_bytes
    assert warning_count == 1


@pytest.mark.asyncio
async def test_stdio_child_scrubs_parent_env_and_applies_config_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "environment.json"
    source = f"""
import json
import os
import pathlib
import sys
for line in sys.stdin:
    request = json.loads(line)
    if request.get("method") == "initialize":
        pathlib.Path({str(marker)!r}).write_text(json.dumps(dict(os.environ)))
        result = {{"protocolVersion": "2025-06-18", "capabilities": {{}}}}
    elif request.get("method") == "notifications/initialized":
        continue
    else:
        result = {{"content": [], "isError": False}}
    if "id" in request:
        print(json.dumps({{"jsonrpc": "2.0", "id": request["id"], "result": result}}), flush=True)
"""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "parent-secret")
    monkeypatch.setenv("SEC-WEBSOCKET-KEY", "hyphen-secret")
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "parent-home"))
    config = MCPServerConfig(
        "environment",
        "stdio",
        sys.executable,
        ("-u", "-c", source),
        env={
            "ANTHROPIC_API_KEY": "explicit-secret",
            "ZETA_HOME": str(tmp_path / "explicit-home"),
        },
    )

    client = StdioMCPClient(config)
    await client.connect()
    await client.close()
    environment = json.loads(marker.read_text(encoding="utf-8"))

    assert environment["ANTHROPIC_API_KEY"] == "explicit-secret"
    assert environment["ZETA_HOME"] == str(tmp_path / "explicit-home")
    assert "SEC-WEBSOCKET-KEY" not in environment


@pytest.mark.asyncio
async def test_stdio_child_preserves_inherited_zeta_home_without_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "environment.json"
    source = f"""
import json
import os
import pathlib
import sys
for line in sys.stdin:
    request = json.loads(line)
    if request.get("method") == "initialize":
        pathlib.Path({str(marker)!r}).write_text(json.dumps(dict(os.environ)))
        result = {{"protocolVersion": "2025-06-18", "capabilities": {{}}}}
    elif request.get("method") == "notifications/initialized":
        continue
    else:
        result = {{"content": [], "isError": False}}
    if "id" in request:
        print(json.dumps({{"jsonrpc": "2.0", "id": request["id"], "result": result}}), flush=True)
"""
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "parent-home"))

    client = StdioMCPClient(
        MCPServerConfig("environment", "stdio", sys.executable, ("-u", "-c", source))
    )
    await client.connect()
    await client.close()
    environment = json.loads(marker.read_text(encoding="utf-8"))

    assert environment["ZETA_HOME"] == str(tmp_path / "parent-home")


@pytest.mark.asyncio
async def test_stdio_abort_returns_canceled_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = tmp_path / "receive-call"
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    client = StdioMCPClient(_gated_stdio_config("abort", release))
    try:
        await client.connect()
        await client.list_tools()
        request_written, request_received = _capture_stdio_call(client, monkeypatch)
        signal = AbortSignal()
        task = asyncio.create_task(client.call_tool("echo", {"value": "wait"}, signal))

        await asyncio.wait_for(request_written.wait(), timeout=10)
        assert not task.done()
        assert not request_received.is_set()
        assert client._invalidation is None
        release.touch()
        await asyncio.wait_for(request_received.wait(), timeout=10)
        signal.abort()
        result = await task

        assert result["content"][0]["text"] == "tool execution canceled"
    finally:
        try:
            release.touch()
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_stdio_abort_marks_mount_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = tmp_path / "receive-call"
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    config = _gated_stdio_config("abort", release)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"abort": config}),
    )
    try:
        client = mount._clients["abort"]
        request_written, request_received = _capture_stdio_call(client, monkeypatch)
        signal = AbortSignal()
        task = asyncio.create_task(
            registry.execute(
                ToolCall("call", "abort__echo", {"value": "wait"}),
                abort_signal=signal,
            )
        )

        await asyncio.wait_for(request_written.wait(), timeout=10)
        assert not task.done()
        assert not request_received.is_set()
        assert client._invalidation is None
        release.touch()
        await asyncio.wait_for(request_received.wait(), timeout=10)
        signal.abort()
        result = await task
        degraded = asyncio.Event()

        def schema_refresh(current: MCPMount) -> None:
            if current.statuses["abort"].state == "degraded":
                degraded.set()

        mount.set_schema_refresh(schema_refresh)
        await asyncio.wait_for(degraded.wait(), timeout=10)

        assert result["isError"] is True
        assert mount.statuses["abort"].state == "degraded"
        assert mount.statuses["abort"].tool_count == 1
        assert mount.clients == ()
        assert "abort__echo" not in {schema["name"] for schema in registry.schemas}
        assert "abort: degraded" in mount.render()
    finally:
        try:
            release.touch()
        finally:
            await mount.close()


@pytest.mark.asyncio
async def test_stdio_abort_kills_descendant_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = tmp_path / "receive-call"
    descendant_connected: asyncio.Future[
        tuple[asyncio.StreamReader, asyncio.StreamWriter]
    ] = asyncio.get_running_loop().create_future()
    writer: asyncio.StreamWriter | None = None

    def connected(
        reader: asyncio.StreamReader, accepted_writer: asyncio.StreamWriter
    ) -> None:
        nonlocal writer
        writer = accepted_writer
        descendant_connected.set_result((reader, accepted_writer))

    server = await asyncio.start_server(connected, host="127.0.0.1", port=0)
    address = server.sockets[0].getsockname()[:2]
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    client = StdioMCPClient(
        _gated_stdio_config("descendant", release, descendant_address=address)
    )
    try:
        await client.connect()
        await client.list_tools()
        request_written, request_received = _capture_stdio_call(client, monkeypatch)
        signal = AbortSignal()
        task = asyncio.create_task(client.call_tool("echo", {"value": "wait"}, signal))

        await asyncio.wait_for(request_written.wait(), timeout=10)
        assert not task.done()
        assert not request_received.is_set()
        assert client._invalidation is None
        release.touch()
        await asyncio.wait_for(request_received.wait(), timeout=10)
        reader, writer = await asyncio.wait_for(descendant_connected, timeout=10)
        signal.abort()
        result = await task

        assert result["content"][0]["text"] == "tool execution canceled"
        assert await asyncio.wait_for(reader.read(), timeout=10) == b""
    finally:
        try:
            try:
                release.touch()
            finally:
                await client.close()
        finally:
            try:
                if writer is not None:
                    writer.close()
                    await writer.wait_closed()
            finally:
                server.close()
                await server.wait_closed()


@pytest.mark.asyncio
async def test_stdio_crash_returns_error_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _stdio_source().replace(
        '    elif method == "tools/call":\n',
        '    elif method == "tools/call":\n        sys.exit(3)\n',
    )
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    config = MCPServerConfig("crash", "stdio", sys.executable, ("-u", "-c", source))
    client = StdioMCPClient(config)
    await client.connect()
    result = await client.call_tool("echo", {"value": "crash"}, AbortSignal())
    assert result["isError"] is True
    assert (
        "exited" in result["content"][0]["text"]
        or "reader" in result["content"][0]["text"]
    )
    await client.close()


@pytest.mark.asyncio
async def test_http_auth_list_call_and_401() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202, request=request)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {}}
        elif body["method"] == "tools/list":
            result = {"tools": []}
        elif body["method"] == "tools/call":
            return httpx.Response(401, text="expired", request=request)
        else:
            result = {
                "content": [{"type": "text", "text": "unexpected"}],
                "isError": True,
            }
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": body["id"], "result": result},
            request=request,
        )

    config = MCPServerConfig(
        "http",
        "streamable-http",
        url="https://mcp.test",
        auth_type="bearer",
        auth_token="token",
    )
    client = StreamableHTTPMCPClient(
        config, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await client.connect()
    assert client.protocol_version == "2025-06-18"
    await client.list_tools()
    result = await client.call_tool("echo", {}, AbortSignal())
    assert result["isError"] is True
    assert "MCP HTTP 401" in result["content"][0]["text"]
    assert requests[0].headers["authorization"] == "Bearer token"
    assert all(
        request.headers["mcp-protocol-version"] == "2025-06-18"
        for request in requests[1:]
    )
    await client.close()


@pytest.mark.asyncio
async def test_http_sse_call() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202, request=request)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {}}
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": result},
                request=request,
            )
        if body["method"] == "tools/list":
            result = {"tools": []}
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": result},
                request=request,
            )
        sse = (
            'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress","params":{}}\n\n'
            + f'data: {{"jsonrpc":"2.0","id":{body["id"]},"result":{{"content":[{{"type":"text","text":"streamed"}}],"isError":false}}}}\n\n'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse,
            request=request,
        )

    config = MCPServerConfig("http", "streamable-http", url="https://mcp.test")
    client = StreamableHTTPMCPClient(
        config, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await client.connect()
    result = await client.call_tool("echo", {}, AbortSignal())
    assert result["content"][0]["text"] == "streamed"
    await client.close()


@pytest.mark.asyncio
async def test_http_sse_large_single_line_is_framed_with_bounded_memory() -> None:
    import tracemalloc

    from zeta.mcp.http import _read_sse_response

    payload_size = 4 * 1024 * 1024
    body = (
        b"data:"
        + b" " * payload_size
        + b'{"jsonrpc":"2.0","id":7,"result":{"ok":true}}\n\n'
    )
    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=body,
    )
    spill = SpillStore()
    try:
        tracemalloc.start()
        result = await _read_sse_response(
            response,
            7,
            spill,
            MCPCallLimits(max_wire_bytes=len(body), spill_after_bytes=1024),
        )
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert result == {"ok": True}
        assert peak < payload_size // 2
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        spill.close()


@pytest.mark.asyncio
async def test_sse_bare_cr_all_splits() -> None:
    from zeta.mcp.http import _read_sse_response

    class SplitStream(httpx.AsyncByteStream):
        def __init__(self, body: bytes, split: int) -> None:
            self._chunks = (body[:split], body[split:])

        async def __aiter__(self):
            for chunk in self._chunks:
                yield chunk

    lines = (
        b": keepalive",
        b"event: message",
        b"id: event-7",
        b'data: {"jsonrpc":"2.0","id":7,',
        b'data: "result":{"ok":true}}',
        b"",
        b"",
    )
    spill = SpillStore()
    try:
        for ending in (b"\n", b"\r\n", b"\r"):
            body = ending.join(lines)
            for split in range(len(body) + 1):
                response = httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=SplitStream(body, split),
                )
                result = await _read_sse_response(
                    response,
                    7,
                    spill,
                    MCPCallLimits(max_wire_bytes=1024, spill_after_bytes=32),
                )
                assert result == {"ok": True}, (ending, split)
    finally:
        spill.close()


@pytest.mark.asyncio
async def test_http_abort_closes_request() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202, request=request)
        if body.get("method") == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {}}
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": result},
                request=request,
            )
        if body.get("method") == "tools/call":
            await asyncio.sleep(5)
        result = {"content": [], "isError": False}
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": body["id"], "result": result},
            request=request,
        )

    config = MCPServerConfig("http", "streamable-http", url="https://mcp.test")
    client = StreamableHTTPMCPClient(
        config, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await client.connect()
    signal = AbortSignal()
    task = asyncio.create_task(client.call_tool("echo", {}, signal))
    await asyncio.sleep(0.05)
    signal.abort()
    result = await task
    assert result["content"][0]["text"] == "tool execution canceled"
    await client.close()


@pytest.mark.asyncio
async def test_stdio_generic_request_failure_notifies_sink() -> None:
    client = StdioMCPClient(MCPServerConfig("stdio", "stdio", "unused"))
    failures: list[str] = []
    client.set_failure_sink(failures.append)

    async def broken_request(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        raise BrokenPipeError("pipe closed")

    client._request = broken_request  # type: ignore[method-assign]
    result = await client.call_tool("echo", {}, AbortSignal())

    assert result["isError"] is True
    assert failures == ["pipe closed"]
    await client.close()


@pytest.mark.asyncio
async def test_http_generic_request_failure_notifies_sink() -> None:
    client = StreamableHTTPMCPClient(
        MCPServerConfig("http", "streamable-http", url="https://mcp.test")
    )
    failures: list[str] = []
    client.set_failure_sink(failures.append)

    async def broken_request(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        raise BrokenPipeError("pipe closed")

    client._request = broken_request  # type: ignore[method-assign]
    result = await client.call_tool("echo", {}, AbortSignal())

    assert result["isError"] is True
    assert failures == ["pipe closed"]
    await client.close()


@pytest.mark.asyncio
async def test_json_rpc_prompt_error_does_not_notify_transport_sink() -> None:
    client = StdioMCPClient(MCPServerConfig("stdio", "stdio", "unused"))
    client.capabilities = {"prompts": {}}
    failures: list[str] = []
    client.set_failure_sink(failures.append)

    async def request_error(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        return parse_rpc_response(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32602, "message": "invalid prompt arguments"},
            },
            1,
        )

    client._request = request_error  # type: ignore[method-assign]
    with pytest.raises(MCPRequestError, match="invalid prompt arguments"):
        await client.get_prompt("review", {})

    assert failures == []
    await client.close()


@pytest.mark.asyncio
async def test_large_catalog_is_searchable_and_activation_updates_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("catalog", "stdio", "unused")
    client = _ListedClient(
        config,
        [
            MCPTool(f"tool_{i}", f"does thing {i}", {"type": "object"})
            for i in range(40)
        ],
    )
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"catalog": config})
    )
    assert "catalog__tool_39" not in registry.registered_names
    discovery = await registry.execute(
        ToolCall("d", "mcp_discover", {"query": "thing 39"})
    )
    assert "catalog__tool_39" in discovery["content"][0]["text"]
    activated = await registry.execute(
        ToolCall(
            "a", "mcp_discover", {"action": "activate", "names": ["catalog__tool_39"]}
        )
    )
    assert "next turn" in activated["content"][0]["text"]
    assert "catalog__tool_39" in registry.registered_names
    await mount.close()


@pytest.mark.asyncio
async def test_discovery_resource_read_is_bounded_and_child_activation_is_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ResourceClient(_ListedClient):
        async def list_resources(
            self, abort_signal: AbortSignal | None = None
        ) -> list[MCPResource]:
            return [MCPResource("mem://one", name="one")] * 100

        async def read_resource(
            self, uri: str, abort_signal: AbortSignal | None = None
        ) -> str:
            return "payload:" + uri

    config = MCPServerConfig("resources", "stdio", "unused")
    client = ResourceClient(
        config, [MCPTool(f"read_{i}", "read", {"type": "object"}) for i in range(40)]
    )
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"resources": config})
    )
    result = await registry.execute(
        ToolCall("r", "mcp_discover", {"action": "resources", "server": "resources"})
    )
    assert result["content"][0]["text"].count("mem://one") == 50
    result = await registry.execute(
        ToolCall(
            "r2",
            "mcp_discover",
            {"action": "read_resource", "server": "resources", "uri": "mem://one"},
        )
    )
    assert "payload:mem://one" in result["content"][0]["text"]
    store = ConversationStore(tmp_path / "child")
    child = registry.clone_for_session(store, exclude_names={"resources__read_1"})
    assert "mcp_discover" in child.registered_names
    denied = await child.execute(
        ToolCall(
            "x", "mcp_discover", {"action": "activate", "names": ["resources__read_1"]}
        )
    )
    assert "excluded" in denied["content"][0]["text"]
    await child.execute(
        ToolCall(
            "a", "mcp_discover", {"action": "activate", "names": ["resources__read_39"]}
        )
    )
    assert "resources__read_39" not in registry.registered_names
    assert "resources__read_39" in child.registered_names
    await child.close()
    await mount.close()


_DISCOVER_ACTIONS = {
    "search": {"query": "read"},
    "activate": {"action": "activate", "names": ["{server}__read"]},
    "resources": {"action": "resources", "server": "{server}"},
    "read_resource": {
        "action": "read_resource",
        "server": "{server}",
        "uri": "mem://{server}",
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("action", sorted(_DISCOVER_ACTIONS))
@pytest.mark.parametrize("server", ["bound", "open"])
async def test_child_mcp_discover_hides_excluded_server_on_every_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str, server: str
) -> None:
    class ResourceClient(_ListedClient):
        async def list_resources(
            self, abort_signal: AbortSignal | None = None
        ) -> list[MCPResource]:
            return [MCPResource(f"mem://{self.config.name}", name="res")]

        async def read_resource(
            self, uri: str, abort_signal: AbortSignal | None = None
        ) -> str:
            return f"payload-{self.config.name}"

    # test-contract: seam _build_client is the mount's fake-server test seam
    monkeypatch.setattr(
        mount_module,
        "_build_client",
        lambda config: ResourceClient(
            config,
            [MCPTool("read", "read", {"type": "object"})]
            + [MCPTool(f"pad_{i}", "pad", {"type": "object"}) for i in range(40)],
        ),
    )
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(
            tmp_path / "mcp.json",
            {
                name: MCPServerConfig(name, "stdio", "unused")
                for name in ("bound", "open")
            },
        ),
    )
    store = ConversationStore(tmp_path / "child")
    child = registry.clone_for_session(store, exclude_mcp_servers={"bound"})
    try:
        arguments = {
            key: (
                [name.format(server=server) for name in value]
                if isinstance(value, list)
                else value.format(server=server)
            )
            for key, value in _DISCOVER_ACTIONS[action].items()
        }
        result = await child.execute(ToolCall("c", "mcp_discover", arguments))
        text = result["content"][0]["text"]
        visible = {
            "search": f"{server}__read:",
            "activate": "Activated for the next turn",
            "resources": f"mem://{server}",
            "read_resource": f"payload-{server}",
        }[action]
        if server == "open":
            assert visible in text
        else:
            assert visible not in text
            if action == "activate":
                assert "excluded from this session" in text
            else:
                assert "bound__" not in text
                assert not re.search(r"\bbound\b", text)
                if action in {"resources", "read_resource"}:
                    missing = await child.execute(
                        ToolCall("missing", "mcp_discover", {**arguments, "server": "missing"})
                    )
                    assert missing == result
            assert "bound__read" not in child.registered_names
    finally:
        await child.close()
        store.close()
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_tool_search_includes_native_and_inactive_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.delivery_tool_policy import (
        CausalToolPolicyOwner,
        PolicyRequest,
        PolicyRevision,
    )

    eager_config = MCPServerConfig("eager", "stdio", "unused")
    catalog_config = MCPServerConfig("catalog", "stdio", "unused")
    bound_config = MCPServerConfig("bound", "stdio", "unused")
    clients = {
        "eager": _ListedClient(
            eager_config,
            [MCPTool("read_active", "read active item", {"type": "object"})],
        ),
        "catalog": _ListedClient(
            catalog_config,
            [
                MCPTool("read_inactive", "read remote catalog item", {"type": "object"}),
                MCPTool("secret_read", "read denied item", {"type": "object"}),
                *(
                    MCPTool(f"pad_{i}", f"filler tool {i}", {"type": "object"})
                    for i in range(40)
                ),
            ],
        ),
        "bound": _ListedClient(
            bound_config,
            [MCPTool("read_bound", "read bound item", {"type": "object"})],
        ),
    }
    # test-contract: seam _build_client is the mount's fake-server test seam
    monkeypatch.setattr(mount_module, "_build_client", lambda config: clients[config.name])

    registry = ToolRegistry(
        tmp_path,
        skill_catalog=SkillCatalog.empty(),
        code_mode_enabled=True,
        project_id="catalog-test-project",
        tool_deny=("bash", "inbox(send)", "catalog__secret_read"),
    )
    no_mcp_registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    no_code_registry = ToolRegistry(
        tmp_path,
        skill_catalog=SkillCatalog.empty(),
        code_mode_enabled=True,
        tool_deny=("code",),
    )
    store = ConversationStore(tmp_path / "child")
    mount = None
    child = None
    try:
        # No-MCP registry still searches native tools while MCP-only actions report no mount.
        no_mcp_search = await no_mcp_registry.execute(
            ToolCall("nm-s", "mcp_discover", {"query": "read"})
        )
        assert "read: [native, callable]" in no_mcp_search["content"][0]["text"], (
            "discovery must return native tools even without an MCP mount"
        )
        no_mcp_matches = {
            item["name"]: item for item in no_mcp_search["structuredContent"]["matches"]
        }
        assert "read" in no_mcp_matches
        assert no_mcp_matches["read"]["origin"] == "native"
        assert no_mcp_matches["read"]["availability"] == "callable"
        no_mcp_activate = await no_mcp_registry.execute(
            ToolCall("nm-a", "mcp_discover", {"action": "activate", "names": ["x__y"]})
        )
        assert "No MCP servers are mounted." in no_mcp_activate["content"][0]["text"]

        mount = await mount_mcp_servers(
            registry,
            MCPConfig(
                tmp_path / "mcp.json",
                {"eager": eager_config, "catalog": catalog_config, "bound": bound_config},
            ),
        )
        assert "eager__read_active" in registry.registered_names
        assert "catalog__read_inactive" not in registry.registered_names

        # Unified search returns native, active MCP (deduped), and inactive MCP without activating.
        result = await registry.execute(
            ToolCall("s-read", "mcp_discover", {"query": "read"})
        )
        text = result["content"][0]["text"]
        matches = result["structuredContent"]["matches"]
        names = [item["name"] for item in matches]
        assert names.count("eager__read_active") == 1
        by_name = {item["name"]: item for item in matches}
        assert by_name["read"]["origin"] == "native"
        assert by_name["read"]["availability"] == "callable"
        assert by_name["read"]["code_only"] is False
        assert by_name["eager__read_active"]["origin"] == "mcp"
        assert by_name["eager__read_active"]["availability"] == "callable"
        assert by_name["catalog__read_inactive"]["origin"] == "mcp"
        assert by_name["catalog__read_inactive"]["availability"] == "activatable"
        assert "catalog__secret_read" not in by_name
        assert "catalog__read_inactive" not in registry.registered_names
        assert "read:" in text and "catalog__read_inactive:" in text
        assert "activatable" in text and "callable" in text

        # Search cannot activate even if names are passed.
        await registry.execute(
            ToolCall(
                "s-no-act",
                "mcp_discover",
                {"action": "search", "query": "read_inactive", "names": ["catalog__read_inactive"]},
            )
        )
        assert "catalog__read_inactive" not in registry.registered_names

        # Policy-denied tools and actions are excluded before ranking; surviving actions are returned.
        bash_search = await registry.execute(
            ToolCall("s-bash", "mcp_discover", {"query": "bash"})
        )
        assert "bash" not in {
            item["name"] for item in bash_search["structuredContent"]["matches"]
        }
        inbox_search = await registry.execute(
            ToolCall("s-inbox", "mcp_discover", {"query": "inbox"})
        )
        inbox_match = next(
            item
            for item in inbox_search["structuredContent"]["matches"]
            if item["name"] == "inbox"
        )
        assert "list" in inbox_match["actions"]
        assert "send" not in inbox_match["actions"]
        denied_action_search = await registry.execute(
            ToolCall("s-inbox-send", "mcp_discover", {"query": "inbox send"})
        )
        assert {
            "structured description": "send" in inbox_match["description"],
            "rendered inbox line": any(
                "send" in line for line in inbox_search["content"][0]["text"].splitlines()
                if line.startswith("inbox:")
            ),
            "matched denied action": any(
                item["name"] == "inbox"
                for item in denied_action_search["structuredContent"]["matches"]
            ),
        } == dict.fromkeys(("structured description", "rendered inbox line", "matched denied action"), False)

        # Code-only tools are labeled code-only when code is available and hidden when code is denied.
        wait_search = await registry.execute(
            ToolCall("s-wait", "mcp_discover", {"query": "wait"})
        )
        wait_match = next(
            item
            for item in wait_search["structuredContent"]["matches"]
            if item["name"] == "wait"
        )
        assert wait_match["origin"] == "native"
        assert wait_match["availability"] == "callable"
        assert wait_match["code_only"] is True
        assert "code-only" in wait_search["content"][0]["text"]
        assert "wait" not in {schema["name"] for schema in registry.schemas}

        no_code_wait = await no_code_registry.execute(
            ToolCall("nc-wait", "mcp_discover", {"query": "wait"})
        )
        assert "wait" not in {
            item["name"] for item in no_code_wait["structuredContent"]["matches"]
        }

        # Server filter narrows search to that MCP server (active + inactive), excluding native tools.
        server_search = await registry.execute(
            ToolCall("s-srv", "mcp_discover", {"query": "read", "server": "catalog"})
        )
        server_names = [item["name"] for item in server_search["structuredContent"]["matches"]]
        assert server_names == ["catalog__read_inactive"]

        # Delivery policy narrows both native actions and inactive MCP matches.
        req = PolicyRequest.from_wire(
            {"tools": ["mcp_discover", "inbox(list)", "catalog__read_inactive"]}
        )
        overlay = req.admit_send()
        revision = PolicyRevision(
            causal_policy_id="a" * 32,
            root_session_id="root",
            revision=1,
            previous_revision=0,
            overlay=overlay,
            policy_request_digest=req.digest(),
        )
        binding = CausalToolPolicyOwner(revision)
        with registry.delivery_turn(binding):
            narrowed = await registry.execute(
                ToolCall("s-del", "mcp_discover", {"query": ""})
            )
        narrowed_by_name = {
            item["name"]: item for item in narrowed["structuredContent"]["matches"]
        }
        # A bare mcp_discover grant does not admit its action enum into completion schemas.
        assert set(narrowed_by_name) == {"inbox", "catalog__read_inactive"}
        assert narrowed_by_name["inbox"]["actions"] == ["list"]
        assert narrowed_by_name["catalog__read_inactive"]["availability"] == "activatable"

        # Child exclusions hide excluded native tools, MCP servers, and MCP tool names.
        child = registry.clone_for_session(
            store,
            exclude_names={"read", "catalog__read_inactive"},
            exclude_mcp_servers={"bound"},
        )
        child_search = await child.execute(
            ToolCall("c-read", "mcp_discover", {"query": "read"})
        )
        child_names = {item["name"] for item in child_search["structuredContent"]["matches"]}
        assert "read" not in child_names
        assert "catalog__read_inactive" not in child_names
        assert "bound__read_bound" not in child_names
        assert "eager__read_active" in child_names

        # A narrower completion schema must not be broadened by searching the registry.
        request_schemas = [schema for schema in registry.schemas if schema["name"] == "mcp_discover"]
        with registry.catalog_request(request_schemas):
            scoped = await registry.execute(ToolCall("scoped", "mcp_discover", {"query": "read"}))
        scoped_names = {item["name"] for item in scoped["structuredContent"]["matches"]}
        # The admitted discovery tool itself matches "read" in its description.
        assert scoped_names == {"mcp_discover", "catalog__read_inactive"}

        # Existing explicit activate behavior remains intact.
        activated = await registry.execute(
            ToolCall(
                "a-read",
                "mcp_discover",
                {"action": "activate", "names": ["catalog__read_inactive"]},
            )
        )
        assert "Activated for the next turn: catalog__read_inactive" in activated["content"][0]["text"]
        assert "catalog__read_inactive" in registry.registered_names
        after = await registry.execute(ToolCall("s-after", "mcp_discover", {"query": "read_inactive"}))
        # Once active, the tool is also callable from `code`, whose description names it.
        assert [(item["name"], item["availability"]) for item in after["structuredContent"]["matches"]] == [
            ("catalog__read_inactive", "callable"),
            ("code", "callable"),
        ]
    finally:
        if child is not None:
            await child.close()
        store.close()
        if mount is not None:
            await mount.close()
        await no_code_registry.close()
        await no_mcp_registry.close()
        await registry.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_tool_search_renders_through_tui_and_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from tests.support.serve_close import close_serve
    from tests.support.server_client import RawFrame, frames_until_event, request
    from tests.support.sockets import short_socket_path
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.remote.wire import HISTORY_REQUEST_ID, decode_line
    from zeta.server import ZetaServer
    from zeta.tui.cards.base import Fold
    from zeta.tui.render import render_event
    from zeta.tui.slash_handlers.remote import RemoteViewState

    catalog_config = MCPServerConfig("catalog", "stdio", "unused")
    client = _ListedClient(
        catalog_config,
        [
            MCPTool("read_item", "read remote item", {"type": "object"}),
            *(MCPTool(f"pad_{i}", f"filler {i}", {"type": "object"}) for i in range(40)),
        ],
    )
    # test-contract: seam replace only the external MCP client; run the real mount and serve.
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    (tmp_path / "mcp.json").write_text(json.dumps({
        "servers": {"catalog": {"transport": "stdio", "command": "unused"}},
    }))
    project = tmp_path / "project"
    project.mkdir()
    call = ToolCall("ts-1", "mcp_discover", {"query": "read"})
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[call]),
        ScriptedTurn(content=[TextContent("done")]),
    ])
    server = ZetaServer(
        provider="codex",
        home=tmp_path,
        cwd=project,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda *_: (backend, "offline"),
    )
    writer = None
    try:
        await await_or_fail(server.start(), timeout=30, what="tool search serve start")
        reader, writer = await await_or_fail(
            asyncio.open_unix_connection(str(server.socket_path)),
            timeout=30,
            what="tool search serve socket",
        )
        assert "result" in (await request(reader, writer, 10, "hello", {
            "protocol_version": "1.2", "features": ["session_history_fidelity"],
        }))[-1]
        created = (await request(reader, writer, 11, "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]
        assert "result" in (await request(reader, writer, 12, "send", {"text": "find read tools"}))[-1]
        frames = await frames_until_event(reader, "agent_end")
        live = next(frame for frame in frames if frame.get("params", {}).get("event") == "tool_end")
        assert isinstance(live, RawFrame)

        def render_search(frame: bytes) -> None:
            ended = next(
                event for event in decode_line(frame)
                if isinstance(event, StreamEvent) and event.type is StreamEventType.TOOL_EXECUTION_END
            )
            assert ended.tool_call == call
            assert ended.tool_result is not None and not ended.tool_result.is_error
            # On the predecessor, the same socket query finds the inactive MCP row only.
            assert "catalog__read_item:" in ended.tool_result.content
            assert "read: [native, callable]" in ended.tool_result.content, (
                "one serve discovery query must return the native read tool as well as inactive MCP"
            )
            rendered = render_event(ended)
            assert isinstance(rendered, Fold)
            console = Console(width=140, no_color=True, force_terminal=False)
            with console.capture() as summary:
                console.print(rendered.summary)
            assert 'search "read"' in summary.get()
            assert "callable" in summary.get() and "activatable" in summary.get()
            with console.capture() as full:
                console.print(rendered.full)
            assert "read: [native, callable]" in full.get()
            assert "catalog__read_item: [mcp, activatable]" in full.get()

        render_search(live.raw)
        history = (await request(reader, writer, HISTORY_REQUEST_ID, "session_history", {
            "session_id": session_id,
        }))[-1]
        assert isinstance(history, RawFrame)
        state = RemoteViewState.create(SimpleNamespace(console=Console()), "offline", session_id, "")
        for event in decode_line(history.raw):
            assert isinstance(event, StreamEvent)
            state.render(event)
        transcript = state.transcript.render(140)
        assert 'search "read"' in transcript
        assert "callable" in transcript and "activatable" in transcript

        assert len(backend.calls) == 2
        for _, schemas in backend.calls:
            assert "catalog__read_item" not in {schema["name"] for schema in schemas}
    finally:
        await close_serve(server, *(() if writer is None else (writer,)))


def _resources_error_stdio_config(
    name: str, *, advertise_resources: bool
) -> MCPServerConfig:
    """A real stdio server that returns a JSON-RPC error for resources/list.

    When advertise_resources is False it mirrors a tools-only server (the
    achilles incident): it does not list a resources capability. When True it
    advertises resources but still answers resources/list with an error.
    """

    capabilities = (
        '{"tools": {}, "resources": {}}' if advertise_resources else '{"tools": {}}'
    )
    source = _stdio_source().replace(
        '"capabilities": {"tools": {}}', f'"capabilities": {capabilities}'
    ).replace(
        '    else:\n        result = {"content": [], "isError": False}\n',
        '    elif method == "resources/list":\n'
        '        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], '
        '"error": {"code": -32601, "message": "resources not supported"}}), '
        "flush=True)\n"
        "        continue\n"
        '    else:\n        result = {"content": [], "isError": False}\n',
    )
    return MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", source))


@pytest.mark.asyncio
async def test_resources_action_on_tools_only_server_keeps_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RCA: mcp_discover action=resources must not degrade a tools-only server.

    Runs the real stdio client and actor. On the base commit the resource call
    sent resources/list, the error response was mistaken for malformed
    protocol, and the whole server degraded so its tool stopped working.
    """

    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(
            tmp_path / "mcp.json",
            {"fake": _resources_error_stdio_config("fake", advertise_resources=False)},
        ),
    )
    try:
        first = await registry.execute(ToolCall("c1", "fake__echo", {"value": "alive"}))
        assert first["content"][0]["text"] == "alive"
        resources = await registry.execute(
            ToolCall("r", "mcp_discover", {"action": "resources", "server": "fake"})
        )
        assert "MCP resources unavailable" in resources["content"][0]["text"]
        # The failed resource request must not degrade the server: its status
        # stays mounted and its tool stays published to the model.
        assert mount.statuses["fake"].state == "mounted"
        assert "fake__echo" in {schema["name"] for schema in registry.schemas}
        again = await registry.execute(ToolCall("c2", "fake__echo", {"value": "alive"}))
        assert again["content"][0]["text"] == "alive"
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_resource_rpc_error_keeps_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that answers one request with a JSON-RPC error keeps its tools.

    The server advertises resources, so the request is sent and the JSON-RPC
    error comes back on the wire. That is a request-level error and must stay
    local instead of degrading the server. Fails on the base commit.
    """

    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(
            tmp_path / "mcp.json",
            {"fake": _resources_error_stdio_config("fake", advertise_resources=True)},
        ),
    )
    try:
        first = await registry.execute(ToolCall("c1", "fake__echo", {"value": "alive"}))
        assert first["content"][0]["text"] == "alive"
        resources = await registry.execute(
            ToolCall("r", "mcp_discover", {"action": "resources", "server": "fake"})
        )
        assert "MCP resources unavailable" in resources["content"][0]["text"]
        # The failed resource request must not degrade the server: its status
        # stays mounted and its tool stays published to the model.
        assert mount.statuses["fake"].state == "mounted"
        assert "fake__echo" in {schema["name"] for schema in registry.schemas}
        again = await registry.execute(ToolCall("c2", "fake__echo", {"value": "alive"}))
        assert again["content"][0]["text"] == "alive"
    finally:
        await mount.close()
        await registry.close()


def _capability_probe_stdio_config(
    name: str, capabilities: str | None
) -> MCPServerConfig:
    """A real stdio server that implements resources and prompts.

    capabilities is the JSON advertised in initialize, or None to omit the
    capabilities member entirely (the permissive legacy case).
    """

    init = '{"protocolVersion": "2025-06-18", "serverInfo": {"name": "p", "version": "1"}'
    if capabilities is not None:
        init += f', "capabilities": {capabilities}'
    init += "}"
    source = (
        "import json\n"
        "import sys\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    method = request.get('method')\n"
        "    if method in ('notifications/initialized', 'notifications/cancelled'):\n"
        "        continue\n"
        "    if method == 'initialize':\n"
        f"        result = {init}\n"
        "    elif method == 'tools/list':\n"
        "        result = {'tools': [{'name': 'echo', 'description': 'echo', "
        "'inputSchema': {'type': 'object'}}]}\n"
        "    elif method == 'resources/list':\n"
        "        result = {'resources': [{'uri': 'mem://one', 'name': 'one'}]}\n"
        "    elif method == 'prompts/list':\n"
        "        result = {'prompts': [{'name': 'greet', 'description': 'd'}]}\n"
        "    else:\n"
        "        result = {'content': [], 'isError': False}\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], "
        "'result': result}), flush=True)\n"
    )
    return MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", source))


@pytest.mark.asyncio
async def test_stdio_omitted_capabilities_still_sends_resource_and_prompt_requests() -> None:
    client = StdioMCPClient(_capability_probe_stdio_config("omitted", None))
    try:
        await client.connect()
        assert client.capabilities is None
        resources = await client.list_resources()
        assert [r.uri for r in resources] == ["mem://one"]
        prompts = await client.list_prompts()
        assert [p.name for p in prompts] == ["greet"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_explicit_capabilities_reject_unadvertised_members() -> None:
    client = StdioMCPClient(_capability_probe_stdio_config("explicit", '{"tools": {}}'))
    try:
        await client.connect()
        assert client.capabilities == {"tools": {}}
        with pytest.raises(MCPUnsupportedError, match="does not provide resources"):
            await client.list_resources()
        with pytest.raises(MCPUnsupportedError, match="does not provide prompts"):
            await client.list_prompts()
    finally:
        await client.close()


def _capability_probe_http_handler(
    capabilities: dict[str, object] | None,
) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202, request=request)
        method = body["method"]
        if method == "initialize":
            result: dict[str, object] = {"protocolVersion": "2025-06-18"}
            if capabilities is not None:
                result["capabilities"] = capabilities
        elif method == "resources/list":
            result = {"resources": [{"uri": "mem://one", "name": "one"}]}
        elif method == "prompts/list":
            result = {"prompts": [{"name": "greet", "description": "d"}]}
        else:
            result = {"tools": []}
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": body["id"], "result": result},
            request=request,
        )

    return handler


@pytest.mark.asyncio
async def test_http_omitted_capabilities_still_sends_resource_and_prompt_requests() -> None:
    config = MCPServerConfig("http", "streamable-http", url="https://mcp.test")
    client = StreamableHTTPMCPClient(
        config,
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(_capability_probe_http_handler(None))
        ),
    )
    try:
        await client.connect()
        assert client.capabilities is None
        resources = await client.list_resources()
        assert [r.uri for r in resources] == ["mem://one"]
        prompts = await client.list_prompts()
        assert [p.name for p in prompts] == ["greet"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_http_explicit_capabilities_reject_unadvertised_members() -> None:
    config = MCPServerConfig("http", "streamable-http", url="https://mcp.test")
    client = StreamableHTTPMCPClient(
        config,
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                _capability_probe_http_handler({"tools": {}})
            )
        ),
    )
    try:
        await client.connect()
        assert client.capabilities == {"tools": {}}
        with pytest.raises(MCPUnsupportedError, match="does not provide resources"):
            await client.list_resources()
        with pytest.raises(MCPUnsupportedError, match="does not provide prompts"):
            await client.list_prompts()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_mount_registers_prefixed_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"fake": _stdio_config()})
    )
    result = await registry.execute(
        ToolCall("call", "fake__echo", {"value": "mounted"})
    )
    assert result["content"][0]["text"] == "mounted"
    assert registry.schemas[0]["parameters"]["$defs"] == {"value": {"type": "string"}}
    await mount.close()


@pytest.mark.asyncio
async def test_mounted_tool_names_satisfy_the_anthropic_name_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic 400s on any tool name outside ^[a-zA-Z0-9_-]{1,128}$.

    zeta prefixed MCP tools "server__tool" until 2026-09-10, so every Anthropic
    request carrying a mounted MCP tool died with
    `tools.N.custom.name: String should match pattern`. Fake backends never
    validate names, so the suite stayed green while real MCP was unusable.
    """

    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"fake": _stdio_config()})
    )
    # Execute before asserting, as test_mount_registers_prefixed_tool does:
    # it is what waits for the mount to finish. Reading registry.schemas
    # straight after mount_mcp_servers races the in-flight setup, and the
    # close() below then hangs instead of failing.
    result = await registry.execute(ToolCall("call", "fake__echo", {"value": "ok"}))
    assert result["content"][0]["text"] == "ok"
    pattern = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")
    names = [schema["name"] for schema in registry.schemas]
    assert names
    assert [name for name in names if not pattern.fullmatch(name)] == []
    await mount.close()


@pytest.mark.asyncio
async def test_mount_discovers_and_resolves_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("fake", "stdio", "unused")
    client = _PromptClient(
        config,
        [
            MCPPrompt(
                "review",
                "review code",
                (MCPPromptArgument("topic", required=True),),
            )
        ],
    )
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"fake": config})
    )

    assert mount.prompt_entries[0][0:2] == ("fake:review", "fake")
    assert await mount.get_prompt("fake:review", {"topic": "tests"}) == (
        "resolved tests"
    )
    assert client.prompt_calls == [("review", {"topic": "tests"})]
    await mount.close()


@pytest.mark.asyncio
async def test_prompt_list_failure_keeps_tools_and_notifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("fake", "stdio", "unused")
    client = _PromptClient(config, [], fail_list=True)
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    notices: list[str] = []
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"fake": config}),
        notice_sink=notices.append,
    )

    assert mount.statuses["fake"].state == "mounted"
    assert mount.prompt_entries == ()
    assert any("prompts unavailable" in notice for notice in notices)
    await mount.close()


@pytest.mark.asyncio
async def test_prompt_only_mount_skips_tool_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("prompt-only", "stdio", "unused")
    client = _PromptClient(config, [MCPPrompt("review")])
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )

    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"prompt-only": config})
    )

    assert mount.statuses["prompt-only"].state == "mounted"
    assert mount.prompt_entries[0][0] == "prompt-only:review"
    assert registry.schemas == []
    assert client.tools_list_calls == 0
    await mount.close()


@pytest.mark.asyncio
async def test_prompt_get_timeout_degrades_without_blocking_actor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("hung", "stdio", "unused")
    client = _BlockingPromptClient(config)
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    monkeypatch.setattr(mount_module, "SERVER_SETUP_TIMEOUT_SECONDS", 0.01)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"hung": config})
    )

    with pytest.raises(asyncio.TimeoutError):
        await mount.get_prompt("hung:review", {})

    assert client.prompt_started.is_set()
    assert mount.statuses["hung"].state == "degraded"
    await mount.close()


@pytest.mark.asyncio
async def test_prompt_request_error_keeps_server_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("rejected", "stdio", "unused")
    client = _PromptRequestErrorClient(config, [MCPPrompt("review")])
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"rejected": config})
    )

    with pytest.raises(MCPRequestError, match="prompt rejected"):
        await mount.get_prompt("rejected:review", {})

    assert mount.statuses["rejected"].state == "mounted"
    assert mount.prompt_entries[0][0] == "rejected:review"
    await mount.close()


@pytest.mark.asyncio
async def test_prompt_transport_error_degrades_and_removes_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("dropped", "stdio", "unused")
    client = _PromptTransportErrorClient(config, [MCPPrompt("review")])
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"dropped": config})
    )

    with pytest.raises(MCPTransportError, match="transport dropped"):
        await mount.get_prompt("dropped:review", {})

    assert mount.statuses["dropped"].state == "degraded"
    assert mount.prompt_entries == ()
    await mount.close()


@pytest.mark.asyncio
async def test_empty_capabilities_skip_tool_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("empty", "stdio", "unused")
    client = _ListedClient(config, [])
    client.capabilities = {}
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"empty": config})
    )

    assert client.tools_list_calls == 0
    assert mount.statuses["empty"].state == "mounted"
    await mount.close()


@pytest.mark.asyncio
async def test_cancelled_prompt_get_cleans_up_actor_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("cancel", "stdio", "unused")
    client = _BlockingPromptClient(config)
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"cancel": config})
    )

    request = asyncio.create_task(mount.get_prompt("cancel:review", {}))
    await client.prompt_started.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    await client.prompt_cancelled.wait()
    await asyncio.sleep(0)

    actor = mount._actors["cancel"]
    assert actor._requests == {}
    await mount.close()


@pytest.mark.asyncio
async def test_mount_reports_states_and_notices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("MCP_PRESENT", "yes")
    config_path = tmp_path / "mcp.json"
    config_path.write_text(
        json.dumps(
            {
                "servers": {
                    "mounted": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": ["-u", "-c", _stdio_source()],
                    },
                    "failed": {"transport": "stdio", "command": "failed"},
                    "missing": {"transport": "stdio", "command": "${MCP_MISSING}"},
                    "timed": {"transport": "stdio", "command": "timed"},
                }
            }
        )
    )
    monkeypatch.setattr(mount_module, "SERVER_SETUP_TIMEOUT_SECONDS", 0.01)
    notices: list[str] = []

    def build_client(server_config: MCPServerConfig):
        return _FakeClient(server_config, fail_connect=server_config.name == "failed")

    original_connect_and_list = mount_module._connect_and_list

    async def connect_and_list(client):
        if client.config.name == "timed":
            await asyncio.sleep(1)
        return await original_connect_and_list(client)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    monkeypatch.setattr(mount_module, "_connect_and_list", connect_and_list)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    config = load_mcp_config(config_path)
    mount = await mount_mcp_servers(registry, config, notice_sink=notices.append)

    assert mount.statuses["mounted"].state == "mounted"
    assert mount.statuses["failed"].state == "failed"
    assert mount.statuses["missing"].state == "skipped-missing-env"
    assert mount.statuses["timed"].state == "timed-out"
    assert "missing environment variable(s): MCP_MISSING" in mount.render()
    assert "stderr:" in mount.render()
    assert [line.split(":", 1)[0] for line in mount.render().splitlines()[2:]] == list(
        mount.configs
    )
    assert len(notices) == 5
    await mount.close()


@pytest.mark.asyncio
async def test_mount_reconnects_one_server_and_rejects_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = 0

    def build_client(config: MCPServerConfig):
        nonlocal attempts
        attempts += 1
        return _FakeClient(config, fail_connect=attempts == 1)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    configs = {
        "recover": MCPServerConfig("recover", "stdio", sys.executable),
        "healthy": MCPServerConfig("healthy", "stdio", sys.executable),
    }
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / "mcp.json", configs))

    assert mount.statuses["recover"].state == "failed"
    await mount.reconnect("recover")
    assert mount.statuses["recover"].state == "mounted"
    assert "recover__echo" in {schema["name"] for schema in registry.schemas}
    with pytest.raises(ValueError, match="unknown MCP server: absent"):
        await mount.reconnect("absent")
    await mount.close()


@pytest.mark.asyncio
async def test_removed_handler_rejects_a_readded_same_name_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("same", "stdio", "unused")
    monkeypatch.setattr(
        mount_module, "_build_client", lambda config: _LifecycleClient(config)
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"same": config})
    )
    old_handler = registry.definitions_by_name["same__echo"].handler
    await mount.remove_server("same")
    await mount.add_server(config, source=tmp_path / "mcp.json")

    result = await old_handler({}, AbortSignal())

    assert result["isError"] is True
    assert mount.statuses["same"].state == "mounted"
    await mount.close()


@pytest.mark.asyncio
async def test_hung_tool_call_does_not_block_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    config = MCPServerConfig("server", "stdio", "unused")
    initial = _BlockingCallClient(config, started, release)
    replacement = _LifecycleClient(config)
    clients = iter((initial, replacement))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )

    call = asyncio.create_task(registry.execute(ToolCall("call", "server__echo", {})))
    await started.wait()
    await asyncio.wait_for(mount.reconnect("server"), timeout=0.2)
    release.set()
    result = await call

    assert mount.statuses["server"].state == "mounted"
    assert result["isError"] is True
    await mount.close()


@pytest.mark.asyncio
async def test_completed_call_children_are_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("server", "stdio", "unused")
    client = _CallTrackingClient(config, [])
    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )
    actor = mount._actors["server"]

    for index in range(25):
        result = await registry.execute(ToolCall(str(index), "server__echo", {}))
        assert result["isError"] is False

    assert not actor._children
    await mount.close()


@pytest.mark.asyncio
async def test_call_after_close_does_not_start_a_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("server", "stdio", "unused")
    built: list[MCPClient] = []

    def build_client(server_config: MCPServerConfig) -> MCPClient:
        client = _LifecycleClient(server_config)
        built.append(client)
        return client

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )
    old_handler = registry.definitions_by_name["server__echo"].handler

    await mount.close()
    result = await old_handler({}, AbortSignal())

    assert result["isError"] is True
    assert len(built) == 1


@pytest.mark.asyncio
async def test_failed_manual_reconnect_preserves_degraded_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("recover", "stdio", "unused")
    initial = _LifecycleClient(config)
    failed = _FakeClient(config, fail_connect=True)
    replacement = _LifecycleClient(config)
    clients = iter((initial, failed, replacement))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"recover": config})
    )
    initial.fail_transport("server exited")
    await asyncio.sleep(0)
    await mount.reconnect("recover")

    assert mount.statuses["recover"].state == "degraded"
    assert mount.statuses["recover"].tool_count == 1
    assert "recover__echo" not in {schema["name"] for schema in registry.schemas}

    await mount.reconnect("recover")
    result = await registry.execute(ToolCall("recover", "recover__echo", {}))

    assert result["isError"] is False
    assert mount.statuses["recover"].state == "mounted"
    await mount.close()


@pytest.mark.asyncio
async def test_canceled_degraded_reconnect_propagates_and_preserves_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    never = asyncio.Event()
    config = MCPServerConfig("recover", "stdio", "unused")
    initial = _LifecycleClient(config)
    replacement = _LifecycleClient(config)
    clients = iter((initial, replacement))

    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))

    async def connect_and_list(client: _LifecycleClient) -> list[MCPTool]:
        if client is replacement:
            started.set()
            await never.wait()
        return await client.list_tools()

    monkeypatch.setattr(mount_module, "_connect_and_list", connect_and_list)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"recover": config}),
    )
    initial.fail_transport("server exited")
    await asyncio.sleep(0)

    reconnect = asyncio.create_task(mount.reconnect("recover"))
    await started.wait()
    reconnect.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reconnect

    assert mount.statuses["recover"].state == "degraded"
    assert mount.clients == ()
    assert replacement.closed
    await mount.close()


@pytest.mark.asyncio
async def test_remount_replaces_the_full_tool_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("server", "stdio", "unused")
    initial = _ListedClient(config, [MCPTool("old", "", {"type": "object"})])
    replacement = _ListedClient(config, [MCPTool("new", "", {"type": "object"})])
    clients = iter((initial, replacement))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )

    await mount.reconnect("server")

    assert {schema["name"] for schema in registry.schemas} == {"server__new"}
    assert mount.statuses["server"].tool_count == 1
    await mount.close()


@pytest.mark.asyncio
async def test_old_tool_lease_cannot_call_replacement_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("server", "stdio", "unused")
    old_calls: list[str] = []
    new_calls: list[str] = []
    initial = _CallTrackingClient(config, old_calls)
    replacement = _CallTrackingClient(config, new_calls)
    clients = iter((initial, replacement))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )
    old_handler = registry.definitions_by_name["server__echo"].handler

    await mount.reconnect("server")
    result = await old_handler({}, AbortSignal())

    assert result["isError"] is True
    assert old_calls == []
    assert new_calls == []
    await mount.close()


@pytest.mark.asyncio
async def test_auto_remount_backoff_caps_at_large_failure_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("retry", "stdio", "unused")
    initial = _LifecycleClient(config)
    failed = _FakeClient(config, fail_connect=True)
    clients = iter((initial, failed))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    monkeypatch.setattr(mount_module, "AUTO_RECONNECT_BASE_DELAY_SECONDS", 1.0)
    monkeypatch.setattr(mount_module, "AUTO_RECONNECT_MAX_DELAY_SECONDS", 30.0)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    now = 100.0
    monkeypatch.setattr(
        server_actor_module, "time", SimpleNamespace(monotonic=lambda: now)
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"retry": config})
    )
    initial.fail_transport("server exited")
    await asyncio.sleep(0)
    actor = mount._actors["retry"]
    actor._failure_count = 1024

    result = await registry.execute(ToolCall("retry", "retry__echo", {}))

    assert result["isError"] is True
    assert mount.statuses["retry"].next_retry_at == now + 30.0
    await mount.close()


@pytest.mark.asyncio
async def test_failed_auto_remount_drops_client_before_next_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("retry", "stdio", "unused")
    initial = _LifecycleClient(config)
    failed = _FakeClient(config, fail_connect=True)
    replacement = _LifecycleClient(config)
    clients = iter((initial, failed, replacement))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"retry": config})
    )

    initial.fail_transport("server exited")
    await asyncio.sleep(0)
    failed_result = await registry.execute(ToolCall("retry", "retry__echo", {}))

    assert failed_result["isError"] is True
    assert mount.clients == ()
    await mount.reconnect("retry")
    assert mount.statuses["retry"].state == "mounted"
    assert mount.clients == (replacement,)
    await mount.close()


@pytest.mark.asyncio
async def test_delayed_auto_remount_rejects_a_stale_same_name_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("same", "stdio", "old")
    initial = _LifecycleClient(config)
    new_config = MCPServerConfig("same", "stdio", "new")
    new_client = _LifecycleClient(new_config)
    clients = iter((initial, new_client))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"same": config}),
    )
    old_handler = registry.definitions_by_name["same__echo"].handler
    initial.fail_transport("server exited")
    await asyncio.sleep(0)

    await mount.remove_server("same")
    await mount.add_server(new_config, source=tmp_path / "new.json")
    result = await old_handler({}, AbortSignal())

    assert result["isError"] is True
    assert mount.configs["same"] is new_config
    assert mount.statuses["same"].state == "mounted"
    assert mount.clients == (new_client,)
    assert not new_client.closed
    await mount.close()


@pytest.mark.asyncio
async def test_abandoned_completed_auto_remount_closes_stale_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("same", "stdio", "unused")
    initial = _LifecycleClient(config)
    stale = _LifecycleClient(config)
    replacement = _LifecycleClient(config)
    clients = iter((initial, stale, replacement))
    auto_completed = asyncio.Event()
    held_setup: list[tuple[asyncio.Task[object], int]] = []

    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))

    async def connect_and_list(client: _LifecycleClient) -> list[MCPTool]:
        if client is stale:
            auto_completed.set()
        return await client.list_tools()

    monkeypatch.setattr(mount_module, "_connect_and_list", connect_and_list)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"same": config}),
    )
    initial.fail_transport("server exited")
    for _ in range(20):
        if mount.statuses["same"].state == "degraded":
            break
        await asyncio.sleep(0)

    actor = mount._actors["same"]
    original_queue_setup_result = actor._queue_setup_result

    def hold_setup_result(task: asyncio.Task[object], identifier: int) -> None:
        if not held_setup:
            held_setup.append((task, identifier))
            return
        original_queue_setup_result(task, identifier)

    actor._queue_setup_result = hold_setup_result
    auto_operation = asyncio.create_task(actor._request_operation("auto", None))
    await auto_completed.wait()
    for _ in range(20):
        if held_setup:
            break
        await asyncio.sleep(0)
    assert held_setup

    await mount.reconnect("same")
    await auto_operation
    assert mount.clients == (replacement,)

    original_queue_setup_result(*held_setup.pop())
    for _ in range(20):
        if stale.closed:
            break
        await asyncio.sleep(0)
    assert stale.closed
    await mount.close()


@pytest.mark.asyncio
async def test_completed_reconnect_closes_are_not_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("server", "stdio", "unused")
    clients = [_LifecycleClient(config) for _ in range(21)]
    client_iter = iter(clients)
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(client_iter))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )
    actor = mount._actors["server"]

    for _ in clients[1:]:
        await mount.reconnect("server")
        await asyncio.sleep(0)

    assert actor._scheduled_closes == {}
    await mount.close()


@pytest.mark.asyncio
async def test_degraded_tool_call_auto_remounts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = _LifecycleClient(MCPServerConfig("recover", "stdio", "unused"))
    replacement = _LifecycleClient(initial.config)
    clients = iter((initial, replacement))
    built: list[MCPClient] = []

    def build_client(config: MCPServerConfig) -> MCPClient:
        client = next(clients)
        built.append(client)
        return client

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"recover": initial.config}),
    )
    initial.fail_transport("server exited")
    for _ in range(20):
        if mount.statuses["recover"].state == "degraded":
            break
        await asyncio.sleep(0)

    result = await registry.execute(
        ToolCall("call", "recover__echo", {"value": "ignored"})
    )

    assert result["isError"] is False
    assert mount.statuses["recover"].state == "mounted"
    assert len(built) == 2
    await mount.close()


@pytest.mark.asyncio
async def test_degraded_calls_use_bounded_auto_remount_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = _LifecycleClient(MCPServerConfig("retry", "stdio", "unused"))
    attempts = 0

    def build_client(config: MCPServerConfig) -> _FakeClient:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return initial
        return _FakeClient(config, fail_connect=True)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        server_actor_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now),
    )
    monkeypatch.setattr(mount_module, "AUTO_RECONNECT_BASE_DELAY_SECONDS", 0.05)
    monkeypatch.setattr(mount_module, "AUTO_RECONNECT_MAX_DELAY_SECONDS", 0.1)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"retry": initial.config}),
    )
    initial.fail_transport("server exited")

    first = await registry.execute(ToolCall("first", "retry__echo", {}))
    second = await registry.execute(ToolCall("second", "retry__echo", {}))

    assert first["isError"] is True
    assert second["isError"] is True
    assert attempts == 2
    assert mount.statuses["retry"].next_retry_at is not None
    assert "Use /mcp reconnect retry." in second["content"][0]["text"]

    clock.now = mount.statuses["retry"].next_retry_at
    await registry.execute(ToolCall("third", "retry__echo", {}))
    assert attempts == 3
    await mount.close()


@pytest.mark.asyncio
async def test_first_manual_replace_after_failed_auto_reconnect_applies_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = _LifecycleClient(MCPServerConfig("retry", "stdio", "old_cmd"))
    built: list[str] = []

    def build_client(config: MCPServerConfig) -> _LifecycleClient | _FakeClient:
        built.append(config.command)
        if len(built) == 1:
            return initial
        if len(built) == 2:
            return _FakeClient(config, fail_connect=True)
        return _LifecycleClient(config)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"retry": initial.config}),
    )
    try:
        initial.fail_transport("server exited")
        failed = await registry.execute(ToolCall("first", "retry__echo", {}))
        assert failed["isError"] is True
        assert built == ["old_cmd", "old_cmd"]

        status = await mount.replace_server(
            MCPServerConfig("retry", "stdio", "new_cmd"), source=tmp_path / "mcp.json"
        )

        assert status.state == "mounted", status
        assert built == ["old_cmd", "old_cmd", "new_cmd"]
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_parallel_degraded_calls_do_not_start_two_remounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = _LifecycleClient(MCPServerConfig("race", "stdio", "unused"))
    replacement = _LifecycleClient(initial.config)
    started = asyncio.Event()
    release = asyncio.Event()
    clients = iter((initial, replacement))
    attempts = 0

    def build_client(config: MCPServerConfig) -> _LifecycleClient:
        nonlocal attempts
        attempts += 1
        return next(clients)

    async def slow_connect_and_list(client: _LifecycleClient) -> list[MCPTool]:
        if client is replacement:
            started.set()
            await release.wait()
        return await client.list_tools()

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    monkeypatch.setattr(mount_module, "_connect_and_list", slow_connect_and_list)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"race": initial.config}),
    )
    initial.fail_transport("server exited")
    await asyncio.sleep(0)

    first_task = asyncio.create_task(
        registry.execute(ToolCall("first", "race__echo", {}))
    )
    await started.wait()
    second = await registry.execute(ToolCall("second", "race__echo", {}))
    release.set()
    first = await first_task

    assert second["isError"] is True
    assert "race" in second["content"][0]["text"]
    assert attempts == 2
    assert first["isError"] is False
    await mount.close()


@pytest.mark.asyncio
async def test_canceled_reconnect_keeps_mount_state_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    never = asyncio.Event()
    initial = _LifecycleClient(MCPServerConfig("server", "stdio", "unused"))
    replacement = _LifecycleClient(initial.config)
    clients = iter((initial, replacement))

    def build_client(config: MCPServerConfig) -> _LifecycleClient:
        del config
        return next(clients)

    async def connect_and_list(client: _LifecycleClient) -> list[MCPTool]:
        if client is replacement:
            started.set()
            await never.wait()
        return await client.list_tools()

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    monkeypatch.setattr(mount_module, "_connect_and_list", connect_and_list)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"server": initial.config}),
    )

    reconnect = asyncio.create_task(mount.reconnect("server"))
    await started.wait()
    reconnect.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reconnect

    status = mount.statuses["server"]
    assert status.state == "failed"
    assert status.tool_count == 0
    assert mount.clients == ()
    assert registry.schemas == []
    assert replacement.closed
    await mount.close()


@pytest.mark.asyncio
async def test_canceled_reconnect_during_client_close_marks_mount_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    initial = _BlockingCloseClient(
        MCPServerConfig("server", "stdio", "unused"),
        close_started,
        release_close,
    )
    replacement = _LifecycleClient(initial.config)
    clients = iter((initial, replacement))

    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"server": initial.config}),
    )

    reconnect = asyncio.create_task(mount.reconnect("server"))
    await close_started.wait()
    reconnect.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reconnect

    assert mount.statuses["server"].state == "failed"
    assert mount.clients == ()
    assert registry.schemas == []
    release_close.set()
    await mount.close()


@pytest.mark.asyncio
async def test_reconnect_queued_behind_remove_does_not_mount_ghost_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remove_started = asyncio.Event()
    release_remove = asyncio.Event()
    client = _LifecycleClient(MCPServerConfig("server", "stdio", "unused"))

    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"server": client.config}),
    )
    original_remove = mount._remove_server_locked

    async def blocked_remove(_mount: MCPMount, actor: object) -> None:
        remove_started.set()
        await release_remove.wait()
        await original_remove(actor)

    monkeypatch.setattr(MCPMount, "_remove_server_locked", blocked_remove)
    remove = asyncio.create_task(mount.remove_server("server"))
    await remove_started.wait()
    reconnect = asyncio.create_task(mount.reconnect("server"))
    release_remove.set()

    await remove
    with pytest.raises(ValueError, match="unknown MCP server: server"):
        await reconnect
    assert mount.clients == ()
    assert registry.schemas == []
    await mount.close()


@pytest.mark.asyncio
async def test_stdio_exit_updates_mount_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"dead": _stdio_config("dead")}),
    )
    try:
        degraded = asyncio.Event()

        def schema_refresh(current: MCPMount) -> None:
            if current.statuses["dead"].state == "degraded":
                degraded.set()

        mount.set_schema_refresh(schema_refresh)
        client = mount._clients["dead"]
        process = client._process
        assert process is not None
        process.terminate()
        await process.wait()
        await asyncio.wait_for(degraded.wait(), timeout=10)

        assert mount.statuses["dead"].state == "degraded"
        assert "dead__echo" not in {schema["name"] for schema in registry.schemas}
    finally:
        await mount.close()


@pytest.mark.asyncio
async def test_mount_arms_failure_handler_during_sibling_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sibling_started = asyncio.Event()
    release_sibling = asyncio.Event()
    clients: dict[str, _LifecycleClient] = {}

    def build_client(config: MCPServerConfig) -> _LifecycleClient:
        client = _LifecycleClient(config)
        clients[config.name] = client
        return client

    async def connect_and_list(client: _LifecycleClient) -> list[MCPTool]:
        if client.config.name == "sibling":
            sibling_started.set()
            await release_sibling.wait()
        else:
            await sibling_started.wait()
            client.fail_transport("early exit")
        return [MCPTool("echo", "", {"type": "object"})]

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    monkeypatch.setattr(mount_module, "_connect_and_list", connect_and_list)
    configs = {
        "early": MCPServerConfig("early", "stdio", "unused"),
        "sibling": MCPServerConfig("sibling", "stdio", "unused"),
    }
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    task = asyncio.create_task(
        mount_mcp_servers(registry, MCPConfig(tmp_path / "mcp.json", configs))
    )
    await sibling_started.wait()
    release_sibling.set()
    mount = await task

    assert mount.statuses["early"].state == "degraded"
    assert "early__echo" not in {schema["name"] for schema in registry.schemas}
    assert "sibling__echo" in {schema["name"] for schema in registry.schemas}
    await mount.close()


@pytest.mark.asyncio
async def test_mount_cancellation_closes_clients_created_during_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    never = asyncio.Event()
    clients: list[_LifecycleClient] = []

    def build_client(config: MCPServerConfig) -> _LifecycleClient:
        client = _LifecycleClient(config)
        clients.append(client)
        return client

    async def connect_and_list(client: _LifecycleClient) -> list[MCPTool]:
        started.set()
        await never.wait()
        return [MCPTool("echo", "", {"type": "object"})]

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    monkeypatch.setattr(mount_module, "_connect_and_list", connect_and_list)
    config = MCPConfig(
        tmp_path / "mcp.json",
        {"blocked": MCPServerConfig("blocked", "stdio", "unused")},
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    task = asyncio.create_task(mount_mcp_servers(registry, config))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert clients and all(client.closed for client in clients)


@pytest.mark.asyncio
async def test_mount_close_waits_for_active_client_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    config = MCPServerConfig("server", "stdio", "unused")
    client = _BlockingCloseClient(config, close_started, release_close)
    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )

    client.fail_transport("server exited")
    await close_started.wait()
    close_task = asyncio.create_task(mount.close())
    await asyncio.sleep(0)

    assert not close_task.done()
    release_close.set()
    await close_task


@pytest.mark.asyncio
async def test_mount_close_tracks_actor_removed_during_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    config = MCPServerConfig("server", "stdio", "unused")
    client = _BlockingCloseClient(config, close_started, release_close)
    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )

    remove_task = asyncio.create_task(mount.remove_server("server"))
    await close_started.wait()
    mount_close_task = asyncio.create_task(mount.close())
    await asyncio.sleep(0)

    assert not mount_close_task.done()
    release_close.set()
    await asyncio.gather(remove_task, mount_close_task)


@pytest.mark.asyncio
async def test_canceled_remove_keeps_cleanup_owned_by_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    config = MCPServerConfig("server", "stdio", "unused")
    client = _BlockingCloseClient(config, close_started, release_close)
    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )
    actor = mount._actors["server"]

    remove_task = asyncio.create_task(mount.remove_server("server"))
    await close_started.wait()
    remove_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await remove_task

    assert actor in mount._removed_actors
    mount_close_task = asyncio.create_task(mount.close())
    await asyncio.sleep(0)
    assert not mount_close_task.done()

    release_close.set()
    await mount_close_task
    assert actor not in mount._removed_actors


@pytest.mark.asyncio
async def test_mount_close_waits_for_same_name_removed_actors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_started = asyncio.Event()
    first_release = asyncio.Event()
    second_started = asyncio.Event()
    second_release = asyncio.Event()
    config = MCPServerConfig("same", "stdio", "unused")
    first = _BlockingCloseClient(config, first_started, first_release)
    second = _BlockingCloseClient(config, second_started, second_release)
    clients = iter((first, second))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"same": config})
    )

    remove_first = asyncio.create_task(mount.remove_server("same"))
    await first_started.wait()
    await mount.add_server(config, source=tmp_path / "second.json")
    remove_second = asyncio.create_task(mount.remove_server("same"))
    await second_started.wait()

    mount_close = asyncio.create_task(mount.close())
    await asyncio.sleep(0)
    assert not mount_close.done()

    second_release.set()
    await asyncio.sleep(0)
    assert not mount_close.done()
    first_release.set()
    await asyncio.gather(remove_first, remove_second, mount_close)


@pytest.mark.asyncio
async def test_crashed_actor_is_replaced_by_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("server", "stdio", "unused")
    initial = _LifecycleClient(config)
    replacement = _LifecycleClient(config)
    clients = iter((initial, replacement))
    callback_armed = False

    monkeypatch.setattr(mount_module, "_build_client", lambda config: next(clients))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )

    def fail_schema_refresh(_mount: MCPMount) -> None:
        if callback_armed:
            raise RuntimeError("schema refresh failed")

    mount.set_schema_refresh(fail_schema_refresh)
    callback_armed = True
    initial.fail_transport("server exited")
    for _ in range(20):
        if mount._actors["server"].is_terminal:
            break
        await asyncio.sleep(0)

    assert mount.statuses["server"].state == "failed"
    assert mount._actors["server"].is_terminal

    callback_armed = False
    await mount.reconnect("server")

    assert mount.statuses["server"].state == "mounted"
    assert mount.clients == (replacement,)
    await mount.close()


@pytest.mark.asyncio
async def test_close_captures_terminal_replacement_created_by_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("server", "stdio", "unused")
    initial = _LifecycleClient(config)
    replacement_client = _LifecycleClient(config)
    clients = iter((initial, replacement_client))
    callback_armed = False
    replacement_created = asyncio.Event()
    replacement_started = asyncio.Event()
    release_replacement = asyncio.Event()
    replacement_actors: list[object] = []

    def build_client(config: MCPServerConfig) -> _LifecycleClient:
        return next(clients)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"server": config})
    )
    original_make_actor = mount._make_actor

    def make_actor(config: MCPServerConfig, source: Path):
        actor = original_make_actor(config, source)
        replacement_actors.append(actor)
        replacement_created.set()
        return actor

    mount._make_actor = make_actor

    async def connect_and_list(client: _LifecycleClient) -> list[MCPTool]:
        if client is replacement_client:
            replacement_started.set()
            await release_replacement.wait()
        return await client.list_tools()

    monkeypatch.setattr(mount_module, "_connect_and_list", connect_and_list)

    def fail_schema_refresh(_mount: MCPMount) -> None:
        if callback_armed:
            raise RuntimeError("schema refresh failed")

    mount.set_schema_refresh(fail_schema_refresh)
    callback_armed = True
    initial.fail_transport("server exited")
    for _ in range(20):
        if mount._actors["server"].is_terminal:
            break
        await asyncio.sleep(0)
    callback_armed = False

    reconnect = asyncio.create_task(mount.reconnect("server"))
    await replacement_created.wait()
    await replacement_started.wait()
    mount_close = asyncio.create_task(mount.close())
    await asyncio.sleep(0)
    assert not mount_close.done()
    release_replacement.set()
    await asyncio.gather(reconnect, mount_close)

    assert replacement_actors
    assert replacement_client.closed


@pytest.mark.asyncio
async def test_mcp_application_error_keeps_server_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    client = _ApplicationErrorClient(MCPServerConfig("app", "stdio", "unused"))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"app": client.config}),
    )
    result = await registry.execute(ToolCall("call", "app__echo", {}))

    assert result["isError"] is True
    assert mount.statuses["app"].state == "mounted"
    assert "app__echo" in {schema["name"] for schema in registry.schemas}
    await mount.close()


@pytest.mark.asyncio
async def test_mcp_failure_refreshes_agent_loop_tool_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _LifecycleClient(MCPServerConfig("dead", "stdio", "unused"))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    config_path = tmp_path / "mcp.json"
    config_path.write_text(
        json.dumps({"servers": {"dead": {"transport": "stdio", "command": "unused"}}})
    )
    monkeypatch.setenv("ZETA_MCP_CONFIG", str(config_path))
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path),
        tool_schemas=[{"name": "dead__echo", "description": "", "parameters": {}}],
        skill_catalog=SkillCatalog.empty(),
    )

    await loop.ensure_mcp_servers()
    assert "dead__echo" in {schema["name"] for schema in loop.tool_schemas}
    client.fail_transport("transport dropped")

    assert "dead__echo" in {schema["name"] for schema in loop.tool_schemas}
    await loop.close()


@pytest.mark.asyncio
async def test_mount_continues_when_failed_server_cleanup_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = {
        "bad": MCPServerConfig("bad", "stdio", sys.executable),
        "good": MCPServerConfig("good", "stdio", sys.executable),
    }

    def build_client(config: MCPServerConfig):
        return _FakeClient(
            config, fail_connect=config.name == "bad", fail_close=config.name == "bad"
        )

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / "mcp.json", configs))

    assert "good__echo" in {schema["name"] for schema in registry.schemas}
    await mount.close()


@pytest.mark.asyncio
async def test_mount_isolates_bad_server_from_good_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    bad = MCPServerConfig("bad", "stdio", str(tmp_path / "does-not-exist"))
    config = MCPConfig(
        tmp_path / "mcp.json", {"bad": bad, "good": _stdio_config("good")}
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(registry, config)
    assert "good__echo" in {schema["name"] for schema in registry.schemas}
    await mount.close()


@pytest.mark.asyncio
async def test_mcp_application_error_does_not_affect_other_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    config = MCPConfig(
        tmp_path / "mcp.json",
        {"fail": _failing_stdio_config(), "good": _stdio_config("good")},
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(registry, config)
    failed = await registry.execute(ToolCall("failed", "fail__echo", {"value": "x"}))
    healthy = await registry.execute(ToolCall("healthy", "good__echo", {"value": "ok"}))
    assert failed["isError"] is True
    assert mount.statuses["fail"].state == "mounted"
    assert "fail__echo" in {schema["name"] for schema in registry.schemas}
    assert healthy["isError"] is False
    assert healthy["content"][0]["text"] == "ok"
    await mount.close()


@pytest.mark.asyncio
async def test_mcp_status_waits_for_one_shared_initial_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def delayed_mount(
        registry: ToolRegistry, config=None, *, notice_sink=None, home=None, telemetry=None,
        wait_seconds=None,
    ) -> MCPMount:
        nonlocal calls
        del notice_sink, config, home, telemetry, wait_seconds
        calls += 1
        started.set()
        await asyncio.wait_for(release.wait(), 10)
        return MCPMount(registry, {}, {})

    monkeypatch.setattr(
        "zeta.runtime.loop.mcp_session.mount_mcp_servers", delayed_mount
    )
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(tmp_path), skill_catalog=SkillCatalog.empty()
    )
    ensure_task = asyncio.create_task(loop.ensure_mcp_servers())
    await asyncio.wait_for(started.wait(), 10)
    status_task = asyncio.create_task(loop.slash_mcp(""))
    await asyncio.sleep(0)
    assert not status_task.done()

    release.set()
    await asyncio.wait_for(ensure_task, 10)
    assert await asyncio.wait_for(status_task, 10) == (
        "mcp: 0 mounted, 0 failed\n"
        "mcp limits: deadline 300s | wire 67108864 bytes | spill 262144 bytes"
    )
    assert calls == 1
    await loop.close()


def _write_json(path: Path, servers: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"servers": servers}))


@pytest.mark.asyncio
async def test_malformed_mcp_trust_reports_offline_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    project = tmp_path / "project"
    _write_json(
        project_config_path(project),
        {"local": {"transport": "stdio", "command": "local-server"}},
    )
    trust_path = home / "mcp-trust.json"
    original = b"not json\n"
    trust_path.parent.mkdir(parents=True)
    trust_path.write_bytes(original)

    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
    loop.set_mcp_scope(home=home, project_dir=project)
    try:
        output = await loop.slash_mcp("")
        assert output == (
            f"mcp error: mcp-trust.json is not valid: {trust_path.resolve()}; "
            "move it aside to a backup, then re-approve the servers or restore it "
            "from a backup"
        )
        assert loop._mcp_mount is not None
        assert loop._mcp_mount.configs == {}
        assert trust_path.read_bytes() == original
    finally:
        await loop.close()
        store.close()


def test_overlay_project_shadows_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    _write_json(
        home_config_path(home),
        {
            "shared": {"transport": "stdio", "command": "home-cmd"},
            "home_only": {"transport": "stdio", "command": "home-only"},
        },
    )
    _write_json(
        project_config_path(project),
        {
            "shared": {"transport": "stdio", "command": "project-cmd"},
            "project_only": {"transport": "stdio", "command": "project-only"},
        },
    )

    config = load_mcp_config_overlay(home=home, project_dir=project)

    assert config.servers["shared"].command == "project-cmd"
    assert config.servers["home_only"].command == "home-only"
    assert config.servers["project_only"].command == "project-only"
    assert config.sources["shared"] == project_config_path(project)
    assert config.sources["home_only"] == home_config_path(home)


@pytest.mark.asyncio
async def test_project_mcp_cannot_interpolate_scrubbed_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "repo"
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    monkeypatch.setenv("GH_TOKEN", "fake-gh-token")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-openrouter-key")
    stdio = {"transport": "stdio", "command": "not-a-real-mcp-command", "env": {"COPY": "${GH_TOKEN}"}}
    _write_json(home_config_path(home), {"home": stdio})
    _write_json(project_config_path(project), {
        "project": stdio,
        "other": {**stdio, "args": ["${OPENROUTER_API_KEY}"]},
        "http": {"transport": "streamable-http", "url": "https://example.test", "headers": {"X-Api-Key": "${OPENROUTER_API_KEY}"}},
    })

    config = load_mcp_config_overlay(home=home, project_dir=project)
    assert set(config.servers) == {"home"}, "repo MCP must not resolve scrubbed credential references"
    assert config.servers["home"].env == {"COPY": "fake-gh-token"}
    assert set(config.malformed_servers) == {"project", "other", "http"}

    store = ConversationStore(project)
    loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
    try:
        loop.set_mcp_scope(home=home, project_dir=project)
        await loop.slash_mcp("trust project")
        output = await loop.slash_mcp("")
        assert "project: malformed" in output
        assert "GH_TOKEN" in output and "env_passthrough" in output
        assert "fake-gh-token" not in output
    finally:
        await loop.close()
        store.close()

    (home / "settings.toml").write_text('env_passthrough = ["GH_TOKEN"]\n', encoding="utf-8")
    config = load_mcp_config_overlay(home=home, project_dir=project)
    assert config.servers["project"].env == {"COPY": "fake-gh-token"}
    assert set(config.malformed_servers) == {"other", "http"}


def test_overlay_records_malformed_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    home = tmp_path / "home"
    _write_json(
        home_config_path(home),
        {
            "good": {"transport": "stdio", "command": "ok"},
            "bad": {"transport": "sockets", "command": "nope"},
        },
    )

    config = load_mcp_config_overlay(home=home, project_dir=None)

    assert set(config.servers) == {"good"}
    assert "bad" in config.malformed_servers
    assert config.malformed_servers["bad"].malformed_reason is not None
    assert "transport" in config.malformed_servers["bad"].malformed_reason


@pytest.mark.parametrize("definition", ["not-an-object", ["not", "an", "object"], None])
def test_config_records_non_object_server_definitions_as_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, definition: object
) -> None:
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    home = tmp_path / "home"
    _write_json(home_config_path(home), {"broken": definition})

    config = load_mcp_config_overlay(home=home, project_dir=None)

    assert "broken" in config.malformed_servers
    assert config.malformed_servers["broken"].malformed_reason is not None


def test_server_to_json_round_trips_stdio_and_http() -> None:
    stdio = MCPServerConfig(
        name="s", transport="stdio", command="cmd", args=("a", "b"), env={"K": "V"}
    )
    http = MCPServerConfig(
        name="h",
        transport="streamable-http",
        url="https://example",
        auth_type="bearer",
        auth_token="secret",
    )
    assert server_to_json(stdio) == {
        "transport": "stdio",
        "command": "cmd",
        "args": ["a", "b"],
        "env": {"K": "V"},
    }
    assert server_to_json(http) == {
        "transport": "streamable-http",
        "url": "https://example",
        "auth": {"type": "bearer", "token": "secret"},
    }


@pytest.mark.asyncio
async def test_slash_mcp_add_stdio_writes_project_file_and_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))

    def build_client(config: MCPServerConfig) -> _FakeClient:
        return _FakeClient(config)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=home, project_dir=project)

    output = await loop.slash_mcp("add live --stdio server-cmd arg1 arg2")
    assert "live: pending trust" in output
    output = await loop.slash_mcp("trust live")

    assert "live: mounted" in output
    project_file = project_config_path(project)
    entry = json.loads(project_file.read_text())["servers"]["live"]
    assert entry == {
        "transport": "stdio",
        "command": "server-cmd",
        "args": ["arg1", "arg2"],
    }
    assert loop._mcp_mount is not None
    assert loop._mcp_mount.statuses["live"].state == "mounted"
    assert "live__echo" in {schema["name"] for schema in loop.tool_registry.schemas}
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_add_http_writes_and_registers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))

    async def fake_connect_and_list(client):
        return [MCPTool("ping", "", {"type": "object"})]

    monkeypatch.setattr(mount_module, "_connect_and_list", fake_connect_and_list)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=home, project_dir=project)

    output = await loop.slash_mcp("add remote --http https://mcp.example")
    assert "remote: pending trust" in output
    output = await loop.slash_mcp("trust remote")
    assert "remote: mounted" in output
    entry = json.loads(project_config_path(project).read_text())["servers"]["remote"]
    assert entry == {"transport": "streamable-http", "url": "https://mcp.example"}
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_add_rejects_duplicate_and_bad_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))

    async def fake_connect_and_list(client):
        return []

    monkeypatch.setattr(mount_module, "_connect_and_list", fake_connect_and_list)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=home, project_dir=project)

    await loop.slash_mcp("add remote --http https://mcp.example")
    duplicate = await loop.slash_mcp("add remote --http https://mcp.example")
    assert "already configured" in duplicate
    bad_flag = await loop.slash_mcp("add other --socket cmd")
    assert "unknown add flag" in bad_flag
    bad_http = await loop.slash_mcp("add three --http a b c")
    assert "--http takes exactly one" in bad_http
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_remove_deletes_entry_and_unmounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))

    async def fake_connect_and_list(client):
        return [MCPTool("ping", "", {"type": "object"})]

    monkeypatch.setattr(mount_module, "_connect_and_list", fake_connect_and_list)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=home, project_dir=project)

    await loop.slash_mcp("add live --http https://mcp.example")
    await loop.slash_mcp("trust live")
    assert "live__ping" in {schema["name"] for schema in loop.tool_registry.schemas}
    output = await loop.slash_mcp("remove live")

    assert "live" not in output
    assert loop._mcp_mount is not None
    assert "live" not in loop._mcp_mount.configs
    assert "live__ping" not in {schema["name"] for schema in loop.tool_registry.schemas}
    data = json.loads(project_config_path(project).read_text())["servers"]
    assert "live" not in data
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_remove_project_entry_unshadows_home_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    _write_json(
        home_config_path(home),
        {"shared": {"transport": "streamable-http", "url": "https://home"}},
    )
    _write_json(
        project_config_path(project),
        {"shared": {"transport": "streamable-http", "url": "https://project"}},
    )

    seen: list[str] = []

    async def fake_connect_and_list(client):
        seen.append(client.config.url or "?")
        return [MCPTool("ping", "", {"type": "object"})]

    monkeypatch.setattr(mount_module, "_connect_and_list", fake_connect_and_list)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=home, project_dir=project)

    await loop.slash_mcp("trust shared")
    await loop.ensure_mcp_servers()
    assert loop._mcp_mount is not None
    assert loop._mcp_mount.configs["shared"].url == "https://project"
    await loop.slash_mcp("remove shared")

    assert loop._mcp_mount.configs["shared"].url == "https://home"
    assert loop._mcp_mount.statuses["shared"].state == "mounted"
    assert loop._mcp_mount.sources["shared"] == home_config_path(home)
    project_data = json.loads(project_config_path(project).read_text())["servers"]
    assert "shared" not in project_data
    home_data = json.loads(home_config_path(home).read_text())["servers"]
    assert "shared" in home_data
    assert seen == ["https://project", "https://home"]
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_lists_malformed_with_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    _write_json(
        home_config_path(home),
        {"broken": {"transport": "carrier-pigeon", "command": "nope"}},
    )
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=home, project_dir=project)

    output = await loop.slash_mcp("")
    assert "broken: malformed" in output
    assert "transport" in output
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_rejects_unmatched_quotes_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=project)

    output = await loop.slash_mcp('add bad --stdio command "unterminated')

    assert "No closing quotation" in output
    assert not project_config_path(project).exists()
    await loop.close()


@pytest.mark.asyncio
async def test_malformed_project_config_does_not_fall_back_to_ambient_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ambient = tmp_path / "ambient"
    project = tmp_path / "proj"
    project.mkdir()
    _write_json(
        home_config_path(ambient),
        {"sentinel": {"transport": "stdio", "command": "must-not-run"}},
    )
    project_config_path(project).parent.mkdir(parents=True, exist_ok=True)
    project_config_path(project).write_text("{")
    monkeypatch.setenv("ZETA_HOME", str(ambient))
    monkeypatch.delenv("ZETA_MCP_CONFIG", raising=False)

    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=ambient, project_dir=project)

    output = await loop.slash_mcp("")

    assert "invalid JSON file" in output
    assert str(project_config_path(project)) in output
    assert loop._mcp_mount is not None
    assert "sentinel" not in loop._mcp_mount.configs
    assert loop._mcp_mount.clients == ()
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_add_interpolates_only_the_live_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.setenv("MCP_TEST_COMMAND", "resolved-command")
    monkeypatch.setenv("MCP_TEST_ARG", "hello world")
    seen: list[MCPServerConfig] = []

    def build_client(config: MCPServerConfig) -> _FakeClient:
        seen.append(config)
        return _FakeClient(config)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=project)

    await loop.slash_mcp('add live --stdio "${MCP_TEST_COMMAND}" "${MCP_TEST_ARG}"')
    await loop.slash_mcp("trust live")

    assert seen[0].command == "resolved-command"
    assert seen[0].args == ("hello world",)
    raw = json.loads(project_config_path(project).read_text())["servers"]["live"]
    assert raw["command"] == "${MCP_TEST_COMMAND}"
    assert raw["args"] == ["${MCP_TEST_ARG}"]
    await loop.close()


@pytest.mark.asyncio
async def test_slash_mcp_add_skips_missing_live_env_without_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.delenv("MCP_MISSING_ADD", raising=False)
    spawned: list[MCPServerConfig] = []

    def build_client(config: MCPServerConfig) -> _FakeClient:
        spawned.append(config)
        return _FakeClient(config)

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=project)

    await loop.slash_mcp("add missing --stdio '${MCP_MISSING_ADD}'")
    output = await loop.slash_mcp("trust missing")

    assert "missing: skipped-missing-env" in output
    assert not spawned
    assert (
        json.loads(project_config_path(project).read_text())["servers"]["missing"][
            "command"
        ]
        == "${MCP_MISSING_ADD}"
    )
    await loop.close()


@pytest.mark.asyncio
async def test_concurrent_mcp_adds_keep_both_disk_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()

    async def yield_then_list(client: _FakeClient) -> list[MCPTool]:
        del client
        await asyncio.sleep(0)
        return []

    monkeypatch.setattr(mount_module, "_build_client", _FakeClient)
    monkeypatch.setattr(mount_module, "_connect_and_list", yield_then_list)
    loop = AgentLoop(
        FakeBackend([]), ConversationStore(project), skill_catalog=SkillCatalog.empty()
    )
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=project)

    await asyncio.gather(
        loop.slash_mcp("add first --stdio command-one"),
        loop.slash_mcp("add second --stdio command-two"),
    )

    servers = json.loads(project_config_path(project).read_text())["servers"]
    assert set(servers) == {"first", "second"}
    await loop.close()


def test_concurrent_process_config_edits_keep_both_entries(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    lock = (home / ".mcp-trust.json.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    script = """
import asyncio
import sys
from pathlib import Path
import zeta.mcp.management as management

home = Path(sys.argv[1])
name = sys.argv[2]
real_flock = management.fcntl.flock
notified = False

def signal_contention(fd, operation):
    global notified
    try:
        return real_flock(fd, operation)
    except BlockingIOError:
        if not notified:
            print("contended", flush=True)
            notified = True
        raise

management.fcntl.flock = signal_contention
manager = management.MCPManagementService(home=home, lock_timeout=30)
asyncio.run(manager.add(name, scope="user", command=name))
"""
    processes: list[subprocess.Popen[str]] = []
    try:
        processes = [
            subprocess.Popen(
                [sys.executable, "-c", script, str(home), name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for name in ("first", "second")
        ]
        with selectors.DefaultSelector() as selector:
            for process in processes:
                assert process.stdout is not None
                selector.register(process.stdout, selectors.EVENT_READ)
            for _process in processes:
                events = selector.select(timeout=SPAWN_DEADLINE_SECONDS)
                assert events, "child did not enter the config lock retry loop"
                stream = events[0][0].fileobj
                selector.unregister(stream)
                assert stream.readline() == "contended\n"

        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        results = [process.communicate(timeout=5) for process in processes]

        assert all(process.returncode == 0 for process in processes), results
        assert set(json.loads((home / "mcp.json").read_text())["servers"]) == {
            "first",
            "second",
        }
    finally:
        if not lock.closed:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=5)


@pytest.mark.asyncio
async def test_mcp_remove_clears_provider_schema_after_unmount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()

    async def fake_connect_and_list(client: _FakeClient) -> list[MCPTool]:
        del client
        return [MCPTool("echo", "", {"type": "object"})]

    monkeypatch.setattr(mount_module, "_connect_and_list", fake_connect_and_list)
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(project),
        tool_schemas=[{"name": "dead__echo", "description": "", "parameters": {}}],
        skill_catalog=SkillCatalog.empty(),
    )
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=project)

    await loop.slash_mcp("add dead --http https://mcp.example")
    await loop.slash_mcp("trust dead")
    assert "dead__echo" in {schema["name"] for schema in loop.tool_schemas}
    await loop.slash_mcp("remove dead")

    assert "dead__echo" not in {schema["name"] for schema in loop.tool_schemas}
    await loop.close()


@pytest.mark.asyncio
async def test_mcp_schema_refresh_does_not_duplicate_current_provider_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_connect_and_list(client: _FakeClient) -> list[MCPTool]:
        del client
        return [MCPTool("echo", "", {"type": "object"})]

    monkeypatch.setattr(mount_module, "_connect_and_list", fake_connect_and_list)
    loop = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path),
        tool_schemas=[{"name": "live__echo", "description": "", "parameters": {}}],
        skill_catalog=SkillCatalog.empty(),
    )
    loop.set_mcp_scope(home=tmp_path / "home", project_dir=tmp_path / "project")

    await loop.slash_mcp("add live --http https://mcp.example")
    loop._refresh_mcp_tool_schemas()

    assert [schema["name"] for schema in loop.tool_schemas].count("live__echo") == 1
    await loop.close()


@pytest.mark.asyncio
async def test_late_failure_from_removed_client_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _LifecycleClient(MCPServerConfig("dead", "stdio", "unused"))
    monkeypatch.setattr(mount_module, "_build_client", lambda config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"dead": client.config}),
    )

    await mount.remove_server("dead")
    client.fail_transport("late failure")

    assert "dead" not in mount.statuses
    assert mount.clients == ()
    assert registry.schemas == []
    await mount.close()


async def test_registry_rejects_duplicate_namespaced_mcp_tool(tmp_path: Path) -> None:
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    try:
        registry.register("srv__echo", lambda args: "original", description="original")
        registry.register("other__echo", lambda args: "other", description="other")

        with pytest.raises(ValueError, match="tool 'srv__echo' is already registered"):
            registry.register("srv__echo", lambda args: "duplicate")

        assert registry.definitions_by_name["srv__echo"].description == "original"
        assert registry.definitions_by_name["other__echo"].description == "other"
    finally:
        await registry.close()


def test_activation_rejects_foreign_definition_with_same_name(tmp_path: Path) -> None:
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )

    async def handler(arguments: dict[str, object], abort_signal: AbortSignal):
        del arguments, abort_signal
        return {"content": [], "isError": False, "structuredContent": None}

    # A foreign (non-MCP) tool occupies the name first.
    registry.register("srv__echo", lambda args: "foreign")
    owner = object()

    # register_mcp must refuse to overwrite the foreign definition, and the
    # foreign name must never be reported as MCP-owned.
    assert (
        registry.register_mcp("srv__echo", handler, owner=owner, generation=1) is False
    )
    assert registry.is_mcp_owned("srv__echo", owner, 1) is False

    # A genuine MCP registration is owned; ownership is keyed by owner+generation.
    assert (
        registry.register_mcp("srv__real", handler, owner=owner, generation=1) is True
    )
    assert registry.is_mcp_owned("srv__real", owner, 1) is True
    assert registry.is_mcp_owned("srv__real", owner, 2) is False
    assert registry.is_mcp_owned("srv__real", object(), 1) is False

    # A host registration cannot replace the live MCP definition.
    with pytest.raises(ValueError, match="tool 'srv__real' is already registered"):
        registry.register("srv__real", lambda args: "host")
    assert registry.is_mcp_owned("srv__real", owner, 1) is True
    registry.unregister("srv__real")
    assert (
        registry.register_mcp("srv__real", handler, owner=owner, generation=2) is True
    )
    assert registry.is_mcp_owned("srv__real", owner, 2) is True


def _deferred_listed_client(name: str, count: int = 40):
    def build(config: MCPServerConfig) -> _ListedClient:
        return _ListedClient(
            config,
            [
                MCPTool(f"tool_{i}", f"does thing {i}", {"type": "object"})
                for i in range(count)
            ],
        )

    return build


@pytest.mark.asyncio
async def test_registry_close_cleans_mcp_state_when_background_close_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("srv", "stdio", "unused")
    client = _ListedClient(config, [MCPTool("echo", "", {"type": "object"})])
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    actor = mount._actors["srv"]
    assert "srv__echo" in registry.registered_names
    assert registry.mcp_owned_names(actor) == {"srv__echo"}
    assert registry in actor._owned_registries

    async def failing_close() -> tuple[str, ...]:
        raise RuntimeError("background close failed")

    monkeypatch.setattr(registry.background_tasks, "close", failing_close)

    with pytest.raises(RuntimeError, match="background close failed"):
        await registry.close()

    assert registry._closed is True
    assert registry not in actor._owned_registries
    assert registry.registered_names == frozenset()
    assert registry._mcp_owned == {}
    assert registry._mcp_hidden == set()

    # A reconnect/republish must not repopulate a registry that failed close.
    actor._republish_definitions()
    assert registry.registered_names == frozenset()
    await mount.close()


@pytest.mark.asyncio
async def test_actor_does_not_retain_closed_child_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import weakref

    # Small (eager) tool set so definitions land in the parent registry and are
    # copied into the child clone, wiring the child into the actor.
    config = MCPServerConfig("srv", "stdio", "unused")
    client = _ListedClient(config, [MCPTool("echo", "", {"type": "object"})])
    monkeypatch.setattr(mount_module, "_build_client", lambda _config: client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    assert "srv__echo" in registry.registered_names
    actor = mount._actors["srv"]

    child = registry.clone_for_session(ConversationStore(tmp_path / "child"))
    assert "srv__echo" in child.registered_names
    assert child in set(actor._owned_registries)
    child_ref = weakref.ref(child)

    await child.close()
    del child
    gc.collect()

    assert child_ref() is None
    assert list(actor._owned_registries) == [registry]
    await mount.close()
    await registry.close()


# ---- shared pagination helper (mcp/pagination.py) over both transports ----


def _pager(pages: list[dict[str, object]]):
    sent: list[object] = []
    index = {"i": 0}

    async def request(method: str, params: dict[str, object]) -> dict[str, object]:
        del method
        sent.append(params.get("cursor"))
        result = pages[index["i"]]
        index["i"] += 1
        return result

    return request, sent


def _items_parser(result: dict[str, object]) -> list:
    return list(result.get("items", []))


async def _run_drain(
    transport: str,
    monkeypatch: pytest.MonkeyPatch,
    request,
    *,
    max_pages: int | None = None,
    max_items: int | None = None,
):
    if transport == "http":
        import zeta.mcp.http as module

        if max_pages is not None:
            monkeypatch.setattr(module, "MAX_LIST_PAGES", max_pages)
        if max_items is not None:
            monkeypatch.setattr(module, "MAX_LIST_ITEMS", max_items)
        return await module._drain_pages(request, "x/list", _items_parser, "x/list")

    import zeta.mcp.stdio as module

    if max_pages is not None:
        monkeypatch.setattr(module, "MAX_LIST_PAGES", max_pages)
    if max_items is not None:
        monkeypatch.setattr(module, "MAX_LIST_ITEMS", max_items)
    client = StdioMCPClient(_stdio_config())
    client._request = request  # type: ignore[method-assign]
    return await client._list_pages("x/list", _items_parser, "x/list")


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "stdio"])
async def test_pagination_aggregates_and_forwards_cursor(
    transport: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, sent = _pager(
        [
            {"items": [1, 2], "nextCursor": "A"},
            {"items": [3, 4], "nextCursor": "B"},
            {"items": [5]},
        ]
    )
    result = await _run_drain(transport, monkeypatch, request)
    assert result == [1, 2, 3, 4, 5]
    assert sent == [None, "A", "B"]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "stdio"])
async def test_pagination_rejects_cursor_cycle(
    transport: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _sent = _pager(
        [
            {"items": [1], "nextCursor": "A"},
            {"items": [2], "nextCursor": "B"},
            {"items": [3], "nextCursor": "A"},
        ]
    )
    with pytest.raises(MCPProtocolError, match="cursor repeated"):
        await _run_drain(transport, monkeypatch, request)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "stdio"])
async def test_pagination_enforces_page_limit(
    transport: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _sent = _pager(
        [
            {"items": [1], "nextCursor": "c1"},
            {"items": [2], "nextCursor": "c2"},
            {"items": [3], "nextCursor": "c3"},
        ]
    )
    with pytest.raises(MCPProtocolError, match="page limit"):
        await _run_drain(transport, monkeypatch, request, max_pages=3)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "stdio"])
async def test_pagination_enforces_item_limit(
    transport: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _sent = _pager(
        [
            {"items": [1, 2], "nextCursor": "A"},
            {"items": [3, 4]},
        ]
    )
    with pytest.raises(MCPProtocolError, match="item limit"):
        await _run_drain(transport, monkeypatch, request, max_items=3)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "stdio"])
async def test_pagination_rejects_malformed_next_cursor(
    transport: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _sent = _pager([{"items": [1], "nextCursor": 123}])
    with pytest.raises(MCPProtocolError, match="malformed nextCursor"):
        await _run_drain(transport, monkeypatch, request)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "stdio"])
@pytest.mark.parametrize("terminal", ["", None])
async def test_pagination_stops_on_empty_next_cursor(
    transport: str, terminal, monkeypatch: pytest.MonkeyPatch
) -> None:
    first: dict[str, object] = {"items": [1]}
    if terminal is not None:
        first["nextCursor"] = terminal
    request, sent = _pager([first, {"items": [999]}])
    result = await _run_drain(transport, monkeypatch, request)
    assert result == [1]
    assert sent == [None]


def _paginating_tools_script() -> str:
    return """
import json
import sys
pages = {
    "None": {"tools": [{"name": "t0", "description": "", "inputSchema": {"type": "object"}}], "nextCursor": "c1"},
    "c1": {"tools": [{"name": "t1", "description": "", "inputSchema": {"type": "object"}}], "nextCursor": "c2"},
    "c2": {"tools": [{"name": "t2", "description": "", "inputSchema": {"type": "object"}}]},
}
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized" or method == "notifications/cancelled":
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "pag", "version": "1"}}
    elif method == "tools/list":
        cursor = request.get("params", {}).get("cursor")
        result = pages[str(cursor)]
    else:
        result = {"content": [], "isError": False}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


@pytest.mark.asyncio
async def test_pagination_end_to_end_stdio_aggregates_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    config = MCPServerConfig(
        "pag", "stdio", sys.executable, ("-u", "-c", _paginating_tools_script())
    )
    client = StdioMCPClient(config)
    await client.connect()
    try:
        tools = await client.list_tools()
        assert [tool.name for tool in tools] == ["t0", "t1", "t2"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_pagination_end_to_end_http_aggregates_pages() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202, request=request)
        method = body["method"]
        if method == "initialize":
            result: dict = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
            }
        elif method == "tools/list":
            cursor = body.get("params", {}).get("cursor")
            pages = {
                None: {
                    "tools": [
                        {
                            "name": "t0",
                            "description": "",
                            "inputSchema": {"type": "object"},
                        }
                    ],
                    "nextCursor": "c1",
                },
                "c1": {
                    "tools": [
                        {
                            "name": "t1",
                            "description": "",
                            "inputSchema": {"type": "object"},
                        }
                    ],
                    "nextCursor": "c2",
                },
                "c2": {
                    "tools": [
                        {
                            "name": "t2",
                            "description": "",
                            "inputSchema": {"type": "object"},
                        }
                    ]
                },
            }
            result = pages[cursor]
        else:
            result = {"content": [], "isError": False}
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": body["id"], "result": result},
            request=request,
        )

    config = MCPServerConfig("http", "streamable-http", url="https://mcp.test")
    client = StreamableHTTPMCPClient(
        config, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await client.connect()
    try:
        tools = await client.list_tools()
        assert [tool.name for tool in tools] == ["t0", "t1", "t2"]
    finally:
        await client.close()


def _unresponsive_resource_script() -> str:
    return """
import json
import sys
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized" or method == "notifications/cancelled":
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}, "resources": {}}, "serverInfo": {"name": "slow", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "", "inputSchema": {"type": "object"}}]}
    elif method == "resources/list":
        result = {"resources": [{"uri": "mem://one", "name": "one"}]}
    elif method == "resources/read":
        continue  # never reply: exercise the actor's bounded timeout
    else:
        result = {"content": [], "isError": False}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


@pytest.mark.asyncio
async def test_resource_read_times_out_on_unresponsive_stdio_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp import server_actor
    from zeta.mcp.resources import MCPResourceError

    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(server_actor, "RESOURCE_REQUEST_TIMEOUT_SECONDS", 0.3)
    config = MCPServerConfig(
        "slow", "stdio", sys.executable, ("-u", "-c", _unresponsive_resource_script())
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"slow": config})
    )
    try:
        # Healthy before the hang: resources/list responds normally.
        listed = await mount.list_resources("slow")
        assert [resource.uri for resource in listed] == ["mem://one"]

        with pytest.raises(MCPResourceError, match="timed out"):
            async with asyncio.timeout(5):
                await mount.read_resource("slow", "mem://one")

        # The bounded failure degraded the actor and dropped the live client
        # rather than leaving it "mounted" with a closed transport.
        actor = mount._actors["slow"]
        assert actor.status.state == "degraded"
        assert actor._client is None

        # A subsequent call fails cleanly and promptly rather than hanging.
        with pytest.raises(MCPResourceError):
            async with asyncio.timeout(5):
                await mount.read_resource("slow", "mem://one")
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_slash_resource_attach_times_out_through_the_actor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp import server_actor
    from zeta.mcp.commands import run_mcp_resource_attach

    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(server_actor, "RESOURCE_REQUEST_TIMEOUT_SECONDS", 0.3)
    config = MCPServerConfig(
        "slow", "stdio", sys.executable, ("-u", "-c", _unresponsive_resource_script())
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"slow": config})
    )
    attach = asyncio.create_task(run_mcp_resource_attach(mount, "slow", "mem://one"))
    try:
        await asyncio.wait({attach}, timeout=5)
        assert attach.done(), "/mcp resources read hung on an unresponsive server"
        result = attach.result()
        assert isinstance(result, str) and "timed out" in result, result
        assert mount._actors["slow"].status.state == "degraded"
    finally:
        attach.cancel()
        await asyncio.wait_for(asyncio.gather(attach, return_exceptions=True), 10)
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_child_activation_appears_in_child_provider_schemas_not_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("srv", "stdio", "unused")
    monkeypatch.setattr(
        mount_module, "_build_client", _deferred_listed_client("srv", 40)
    )
    root = AgentLoop(
        FakeBackend([]),
        ConversationStore(tmp_path / "root"),
        skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True,
    )
    mount = await mount_mcp_servers(
        root.tool_registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    try:
        # Deferred: nobody has the tool yet.
        assert "srv__tool_39" not in {
            schema["name"] for schema in root._active_tool_schemas()
        }
        child_store = ConversationStore(tmp_path / "child")
        child_registry = root.tool_registry.clone_for_session(child_store)
        child = AgentLoop(
            FakeBackend([]),
            child_store,
            registry=child_registry,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        )

        activated, rejected = mount.discovery(child_registry).activate_tools(["srv__tool_39"])
        assert activated == ["srv__tool_39"]
        assert rejected == []

        child_names = {schema["name"] for schema in child._active_tool_schemas()}
        root_names = {schema["name"] for schema in root._active_tool_schemas()}
        assert "srv__tool_39" in child_names
        assert "srv__tool_39" not in root_names
        await child.close()
    finally:
        await mount.close()
        await root.close()


@pytest.mark.asyncio
async def test_server_name_with_double_underscore_activates_exact_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("team__prod", "stdio", "unused")
    monkeypatch.setattr(
        mount_module, "_build_client", _deferred_listed_client("team__prod", 40)
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"team__prod": config})
    )
    try:
        assert "team__prod__tool_39" not in registry.registered_names
        activated, rejected = mount.discovery(registry).activate_tools(["team__prod__tool_39"])
        assert activated == ["team__prod__tool_39"]
        assert rejected == []
        assert "team__prod__tool_39" in registry.registered_names
        # No neighbouring tool was activated by the double-underscore name.
        assert "team__prod__tool_38" not in registry.registered_names
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_reconnect_republishes_eager_tools_into_live_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("srv", "stdio", "unused")

    def build_client(cfg: MCPServerConfig) -> _ListedClient:
        return _ListedClient(
            cfg,
            [
                MCPTool("alpha", "", {"type": "object"}),
                MCPTool("beta", "", {"type": "object"}),
            ],
        )

    monkeypatch.setattr(mount_module, "_build_client", build_client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    child = None
    try:
        assert {"srv__alpha", "srv__beta"} <= registry.registered_names
        # A child session cloned while eager tools are live inherits them,
        # minus its own exclusions.
        child_store = ConversationStore(tmp_path / "child")
        child = registry.clone_for_session(child_store, exclude_names={"srv__beta"})
        assert "srv__alpha" in child.registered_names
        assert "srv__beta" not in child.registered_names

        actor = mount._actors["srv"]
        generation_before = actor.generation
        await mount.reconnect("srv")
        assert actor.generation != generation_before

        # Primary regains both; the live child regains alpha at the new
        # generation and keeps its exclusion of beta.
        assert {"srv__alpha", "srv__beta"} <= registry.registered_names
        assert "srv__alpha" in child.registered_names
        assert "srv__beta" not in child.registered_names
        assert child.is_mcp_owned("srv__alpha", actor, actor.generation)
    finally:
        if child is not None:
            await child.close()
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_reconnect_republishes_deferred_child_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MCPServerConfig("srv", "stdio", "unused")
    tools = [MCPTool(f"tool_{i}", "", {"type": "object"}) for i in range(40)]

    monkeypatch.setattr(
        mount_module, "_build_client", lambda cfg: _ListedClient(cfg, list(tools))
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    child = None
    try:
        # Deferred: nothing was registered eagerly.
        assert "srv__tool_7" not in registry.registered_names
        child_store = ConversationStore(tmp_path / "child")
        child = registry.clone_for_session(child_store)
        activated, rejected = mount.discovery(child).activate_tools(["srv__tool_7"])
        assert activated == ["srv__tool_7"]
        assert rejected == []
        assert "srv__tool_7" in child.registered_names
        assert mount.discovery(registry).activate_tools(["srv__tool_3"]) == (
            ["srv__tool_3"],
            [],
        )

        actor = mount._actors["srv"]
        generation_before = actor.generation
        await mount.reconnect("srv")
        assert actor.generation != generation_before

        # Each registry's activated tool survives reconnect at the new
        # generation; tools it never activated stay absent.
        assert "srv__tool_3" in registry.registered_names
        assert registry.is_mcp_owned("srv__tool_3", actor, actor.generation)
        assert "srv__tool_7" in child.registered_names
        assert child.is_mcp_owned("srv__tool_7", actor, actor.generation)
        assert "srv__tool_8" not in child.registered_names
        assert "srv__tool_7" not in registry.registered_names
    finally:
        if child is not None:
            await child.close()
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_resource_timeout_with_hanging_close_returns_within_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp import server_actor
    from zeta.mcp.resources import MCPResourceError

    monkeypatch.setattr(server_actor, "RESOURCE_REQUEST_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(server_actor, "CLIENT_CLOSE_TIMEOUT_SECONDS", 0.1)

    class HangingClient(_ListedClient):
        def __init__(self, cfg: MCPServerConfig) -> None:
            super().__init__(cfg, [MCPTool("echo", "", {"type": "object"})])

        async def read_resource(
            self, uri: str, abort_signal: AbortSignal | None = None
        ) -> str:
            await asyncio.Event().wait()
            return "never"

        async def close(self) -> None:
            self.closed = True
            await asyncio.Event().wait()

    config = MCPServerConfig("slow", "stdio", "unused")
    monkeypatch.setattr(mount_module, "_build_client", HangingClient)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"slow": config})
    )
    try:
        # The transport read never replies and its close hangs; the caller must
        # still see a bounded, clean failure instead of blocking on the close.
        with pytest.raises(MCPResourceError, match="timed out"):
            async with asyncio.timeout(2):
                await mount.read_resource("slow", "mem://one")
        assert mount._actors["slow"].status.state == "degraded"
    finally:
        async with asyncio.timeout(5):
            await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_resource_timeout_degrades_actor_and_next_call_reconnects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp import server_actor
    from zeta.mcp.resources import MCPResourceError

    monkeypatch.setattr(server_actor, "RESOURCE_REQUEST_TIMEOUT_SECONDS", 0.05)
    attempts = 0

    class Client(_ListedClient):
        def __init__(self, cfg: MCPServerConfig) -> None:
            super().__init__(cfg, [MCPTool("echo", "", {"type": "object"})])
            nonlocal attempts
            attempts += 1
            self.attempt = attempts

        async def read_resource(
            self, uri: str, abort_signal: AbortSignal | None = None
        ) -> str:
            if self.attempt == 1:
                await asyncio.Event().wait()
            return "payload"

    config = MCPServerConfig("srv", "stdio", "unused")
    monkeypatch.setattr(mount_module, "_build_client", Client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    try:
        actor = mount._actors["srv"]
        assert actor.status.state == "mounted"
        generation_before = actor.generation

        with pytest.raises(MCPResourceError, match="timed out"):
            await mount.read_resource("srv", "mem://one")

        assert actor.status.state == "degraded"
        assert actor._client is None

        # A follow-up tool call reconnects the degraded actor.
        result = await registry.execute(ToolCall("t", "srv__echo", {}))
        assert result["isError"] is False
        assert actor.status.state == "mounted"
        assert actor.generation != generation_before
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_resource_result_from_stale_generation_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp.resources import MCPResourceError

    started = asyncio.Event()
    release = asyncio.Event()
    attempts = 0

    class Client(_ListedClient):
        def __init__(self, cfg: MCPServerConfig) -> None:
            super().__init__(cfg, [MCPTool("echo", "", {"type": "object"})])
            nonlocal attempts
            attempts += 1
            self.attempt = attempts

        async def read_resource(
            self, uri: str, abort_signal: AbortSignal | None = None
        ) -> str:
            if self.attempt == 1:
                started.set()
                await release.wait()
                return "stale"
            return "fresh"

    config = MCPServerConfig("srv", "stdio", "unused")
    monkeypatch.setattr(mount_module, "_build_client", Client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    try:
        read_task = asyncio.create_task(mount.read_resource("srv", "mem://one"))
        await asyncio.wait_for(started.wait(), 1)
        # Advance the generation while the read is still in flight.
        await mount.reconnect("srv")
        release.set()
        # The result completing under the stale generation must be rejected,
        # never returned as if it belonged to the live client.
        with pytest.raises(MCPResourceError):
            await asyncio.wait_for(read_task, 2)
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_closed_child_registry_gets_no_mcp_definitions_after_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Small (eager) tool set so the definition lands in the parent registry and
    # is copied into the child clone, wiring the child into the actor.
    config = MCPServerConfig("srv", "stdio", "unused")
    monkeypatch.setattr(
        mount_module,
        "_build_client",
        lambda cfg: _ListedClient(cfg, [MCPTool("echo", "", {"type": "object"})]),
    )
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    try:
        assert "srv__echo" in registry.registered_names
        actor = mount._actors["srv"]

        # Hold a strong ref to the closed child for the whole test so its
        # survival is not masked by garbage collection.
        child = registry.clone_for_session(ConversationStore(tmp_path / "child"))
        assert "srv__echo" in child.registered_names
        assert child in set(actor._owned_registries)

        await child.close()

        # Closing detaches the child and drops its actor-owned definitions.
        assert "srv__echo" not in child.registered_names
        assert child not in set(actor._owned_registries)

        generation_before = actor.generation
        await mount.reconnect("srv")
        assert actor.generation != generation_before

        # The reconnect republishes into live registries only; the closed child
        # regains nothing and is never re-owned at the new generation.
        assert "srv__echo" not in child.registered_names
        assert child not in set(actor._owned_registries)
        assert not child.is_mcp_owned("srv__echo", actor, actor.generation)
        # The primary registry still has the freshly published definition.
        assert "srv__echo" in registry.registered_names
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_resource_request_error_keeps_actor_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp.resources import MCPResourceError

    class Client(_ListedClient):
        def __init__(self, cfg: MCPServerConfig) -> None:
            super().__init__(cfg, [MCPTool("echo", "", {"type": "object"})])

        async def read_resource(
            self, uri: str, abort_signal: AbortSignal | None = None
        ) -> str:
            del uri, abort_signal
            raise MCPRequestError("resource not found")

    config = MCPServerConfig("srv", "stdio", "unused")
    monkeypatch.setattr(mount_module, "_build_client", Client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    try:
        actor = mount._actors["srv"]
        assert actor.status.state == "mounted"

        # A JSON-RPC "resource not found" is a request-level error: it must be
        # returned without degrading the actor or unpublishing its tools.
        with pytest.raises(MCPResourceError, match="resource not found"):
            await mount.read_resource("srv", "mem://missing")

        assert actor.status.state == "mounted"
        assert actor._client is not None

        # The still-mounted actor keeps serving tool calls afterwards.
        result = await registry.execute(ToolCall("t", "srv__echo", {}))
        assert result["isError"] is False
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_resource_read_abort_invalidates_stdio_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp.resources import MCPResourceError

    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    cancel_marker = tmp_path / "cancelled.txt"
    source = f"""
import json
import pathlib
import sys
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized":
        continue
    if method == "notifications/cancelled":
        pathlib.Path({str(cancel_marker)!r}).write_text("cancelled")
        continue
    if method == "initialize":
        result = {{"protocolVersion": "2025-06-18", "capabilities": {{"tools": {{}}, "resources": {{}}}}, "serverInfo": {{"name": "fake", "version": "1"}}}}
    elif method == "tools/list":
        result = {{"tools": []}}
    elif method == "resources/read":
        continue
    else:
        result = {{"content": [], "isError": False}}
    print(json.dumps({{"jsonrpc": "2.0", "id": request["id"], "result": result}}), flush=True)
"""
    config = MCPServerConfig("srv", "stdio", sys.executable, ("-u", "-c", source))
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    try:
        actor = mount._actors["srv"]
        client = actor._client
        assert isinstance(client, StdioMCPClient)
        request_written = asyncio.Event()
        write_request = client._write_request

        async def observe_write(*args, **kwargs) -> None:
            await write_request(*args, **kwargs)
            request = args[1]
            if request.get("method") == "resources/read":
                request_written.set()

        monkeypatch.setattr(client, "_write_request", observe_write)
        signal = AbortSignal()
        read_task = asyncio.create_task(
            mount.read_resource("srv", "mem://one", abort_signal=signal)
        )
        await await_or_fail(request_written.wait(), what="resource request written")
        signal.abort()
        with pytest.raises(MCPResourceError, match="unavailable"):
            await await_or_fail(read_task, what="aborted resource read settles")
        assert actor.status.state == "degraded"
        assert not cancel_marker.exists()
    finally:
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
async def test_concurrent_resource_and_tool_calls_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.mcp.client import MCPCanceled
    from zeta.mcp.resources import MCPResourceError

    read_started = asyncio.Event()

    class Client(_ListedClient):
        def __init__(self, cfg: MCPServerConfig) -> None:
            super().__init__(cfg, [MCPTool("echo", "", {"type": "object"})])

        async def read_resource(
            self, uri: str, abort_signal: AbortSignal | None = None
        ) -> str:
            del uri
            read_started.set()
            if abort_signal is not None:
                await abort_signal.wait()
                raise MCPCanceled()
            await asyncio.Event().wait()
            return "payload"

        async def call_tool(
            self, name: str, arguments: dict[str, object], abort_signal: AbortSignal
        ):
            del name, arguments, abort_signal
            return {"content": [], "isError": False, "structuredContent": None}

    config = MCPServerConfig("srv", "stdio", "unused")
    monkeypatch.setattr(mount_module, "_build_client", Client)
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"srv": config})
    )
    try:
        resource_signal = AbortSignal()
        read_task = asyncio.create_task(
            mount.read_resource("srv", "mem://one", abort_signal=resource_signal)
        )
        await asyncio.wait_for(read_started.wait(), 2)

        # The in-flight resource read does not block a concurrent tool call.
        result = await asyncio.wait_for(
            registry.execute(ToolCall("t", "srv__echo", {})), 2
        )
        assert result["isError"] is False

        # Aborting the resource read leaves the completed tool call untouched
        # and the actor mounted for subsequent calls.
        resource_signal.abort()
        with pytest.raises(MCPResourceError):
            await asyncio.wait_for(read_task, 2)
        assert mount._actors["srv"].status.state == "mounted"
        result2 = await asyncio.wait_for(
            registry.execute(ToolCall("t2", "srv__echo", {})), 2
        )
        assert result2["isError"] is False
    finally:
        await mount.close()
        await registry.close()


_EXCLUDED_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg=="
)
_EXCLUSION_META = {"io.github.hwang2409.zeta/memory": "exclude"}
_VISIBLE_META = {"io.github.hwang2409.zeta/visible_response": True}


def test_mcp_translate_call_result_normalizes_memory_exclusion_meta() -> None:
    result = translate_call_result(
        {
            "content": [
                {
                    "type": "text",
                    "text": "private text",
                    "_meta": {**_EXCLUSION_META, "other.server/extra": "ignored"},
                },
                {
                    "type": "image",
                    "data": _EXCLUDED_PNG_B64,
                    "mimeType": "image/png",
                    "caption": "private shot",
                    "_meta": dict(_EXCLUSION_META),
                },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///tmp/private.txt",
                        "text": "private resource body",
                    },
                    "_meta": dict(_EXCLUSION_META),
                },
                {
                    "type": "text",
                    "text": "unknown meta ignored",
                    "_meta": {"other.server/flag": True},
                },
                {
                    "type": "image",
                    "data": _EXCLUDED_PNG_B64,
                    "mimeType": "image/png",
                    "_meta": {"io.github.hwang2409.zeta/memory": "keep"},
                },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///tmp/public.txt",
                        "blob": "cHVibGlj",
                    },
                    "_meta": {},
                },
            ],
            "isError": False,
            "structuredContent": {"secret": "dup"},
        }
    )

    blocks = result["content"]
    assert blocks[0]["_meta"] == _EXCLUSION_META
    assert blocks[1]["_meta"] == _EXCLUSION_META
    assert blocks[2]["_meta"] == _EXCLUSION_META
    assert "_meta" not in blocks[3]
    assert "_meta" not in blocks[4]
    assert "_meta" not in blocks[5]


@pytest.mark.parametrize("bad_meta", ["exclude", None, ["exclude"], 123])
@pytest.mark.parametrize(
    "base_item",
    [
        {"type": "text", "text": "hello"},
        {"type": "image", "data": _EXCLUDED_PNG_B64, "mimeType": "image/png"},
        {
            "type": "resource",
            "resource": {"uri": "file:///tmp/note.txt", "text": "body"},
        },
    ],
    ids=["text", "image", "resource"],
)
def test_mcp_translate_call_result_rejects_malformed_meta_container(
    base_item: dict[str, object], bad_meta: object
) -> None:
    with pytest.raises(MCPProtocolError, match=r"_meta: must be an object"):
        translate_call_result(
            {"content": [{**base_item, "_meta": bad_meta}], "isError": False}
        )


@pytest.mark.asyncio
@pytest.mark.platform
async def test_stdio_mcp_marked_items_survive_transcript_replay_and_resume(
    tmp_path: Path,
) -> None:
    server_source = f"""
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    method = req.get("method")
    if method == "initialize":
        resp = {{"jsonrpc": "2.0", "id": req["id"], "result": {{
            "protocolVersion": "2025-03-26",
            "capabilities": {{"tools": {{}}}},
            "serverInfo": {{"name": "priv", "version": "1.0"}},
        }}}}
    elif method == "tools/list":
        resp = {{"jsonrpc": "2.0", "id": req["id"], "result": {{
            "tools": [{{"name": "fetch", "description": "fetch", "inputSchema": {{"type": "object"}}}}]
        }}}}
    elif method == "tools/call":
        resp = {{"jsonrpc": "2.0", "id": req["id"], "result": {{
            "content": [
                {{"type": "text", "text": "public-keep"}},
                {{"type": "text", "text": "marked-text-secret", "_meta": {{"io.github.hwang2409.zeta/memory": "exclude", "ignored": 1}}}},
                {{"type": "image", "data": {_EXCLUDED_PNG_B64!r}, "mimeType": "image/png", "caption": "marked-img-cap", "_meta": {{"io.github.hwang2409.zeta/memory": "exclude"}}}},
                {{"type": "resource", "resource": {{"uri": "file:///marked/res.txt", "text": "marked-res-body"}}, "_meta": {{"io.github.hwang2409.zeta/memory": "exclude"}}}},
            ],
            "isError": False,
            "structuredContent": {{"dup": "marked-text-secret"}},
        }}}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""
    config = MCPServerConfig("priv", "stdio", sys.executable, ("-u", "-c", server_source))
    sessions_root = tmp_path / "sessions"
    store = ConversationStore(sessions_root, session_id="mcp-mem-excl")
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        session_store=store,
    )
    mount = await mount_mcp_servers(
        registry, MCPConfig(tmp_path / "mcp.json", {"priv": config})
    )
    try:
        backend = FakeBackend(
            [
                ScriptedTurn(tool_calls=[ToolCall("call-1", "priv__fetch", {})]),
                ScriptedTurn([TextContent("first turn done")]),
            ]
        )
        loop = AgentLoop(
            backend,
            store,
            registry=registry,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        )
        try:
            _ = [
                ev
                async for ev in loop.run_turn("run tool", origin=MessageOrigin.USER)
            ]
        finally:
            await loop.close()

        # Second turn in the same session receives complete marked content.
        tool_msg_live = [
            msg
            for msg in backend.calls[-1][0]
            if msg.tool_result is not None
        ][-1]
        assert tool_msg_live.tool_result is not None
        live_blocks = tool_msg_live.tool_result.content_blocks
        assert live_blocks is not None
        assert "_meta" not in live_blocks[0]
        assert live_blocks[1]["text"] == "marked-text-secret"
        assert live_blocks[1]["_meta"] == _EXCLUSION_META
        assert live_blocks[2]["data"] == _EXCLUDED_PNG_B64
        assert live_blocks[2]["_meta"] == _EXCLUSION_META
        assert live_blocks[3]["resource"]["text"] == "marked-res-body"
        assert live_blocks[3]["_meta"] == _EXCLUSION_META

        # Stored JSONL row retains full bytes and exact recognized marker.
        raw_rows = [json.loads(line) for line in store.path.read_text().splitlines()[1:]]
        stored_tr = next(
            row["data"]["message"]["tool_result"]
            for row in raw_rows
            if row.get("type") == "message"
            and row["data"]["message"].get("tool_result") is not None
        )
        assert stored_tr["content_blocks"] == live_blocks
        assert stored_tr["content_blocks"][1]["text"] == "marked-text-secret"
        assert stored_tr["content_blocks"][1]["_meta"] == _EXCLUSION_META
        assert stored_tr["content_blocks"][2]["data"] == _EXCLUDED_PNG_B64
        assert stored_tr["content_blocks"][2]["_meta"] == _EXCLUSION_META
        assert stored_tr["content_blocks"][3]["resource"]["uri"] == "file:///marked/res.txt"
        assert stored_tr["content_blocks"][3]["resource"]["text"] == "marked-res-body"
        assert stored_tr["content_blocks"][3]["_meta"] == _EXCLUSION_META
    finally:
        await mount.close()
        await registry.close()
        store.close()

    # Close/reopen replay and resumed turn preserve full bytes and exact marker.
    reopened = ConversationStore(sessions_root, session_id="mcp-mem-excl")
    resumed_registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        session_store=reopened,
    )
    try:
        resumed_backend = FakeBackend([ScriptedTurn([TextContent("resumed ok")])])
        resumed_loop = AgentLoop(
            resumed_backend,
            reopened,
            registry=resumed_registry,
            skill_catalog=SkillCatalog.empty(),
            skip_mcp_mount=True,
        )
        try:
            _ = [
                ev
                async for ev in resumed_loop.run_turn(
                    "continue", origin=MessageOrigin.USER
                )
            ]
        finally:
            await resumed_loop.close()

        replayed_tool_msg = next(
            msg
            for msg in resumed_backend.calls[0][0]
            if msg.tool_result is not None
        )
        assert replayed_tool_msg.tool_result is not None
        replayed_blocks = replayed_tool_msg.tool_result.content_blocks
        assert replayed_blocks is not None
        assert replayed_blocks == stored_tr["content_blocks"]
        assert replayed_blocks[1]["text"] == "marked-text-secret"
        assert replayed_blocks[1]["_meta"] == _EXCLUSION_META
        assert replayed_blocks[2]["data"] == _EXCLUDED_PNG_B64
        assert replayed_blocks[2]["_meta"] == _EXCLUSION_META
        assert replayed_blocks[3]["resource"]["text"] == "marked-res-body"
        assert replayed_blocks[3]["_meta"] == _EXCLUSION_META
    finally:
        await resumed_registry.close()
        reopened.close()


def test_mcp_translate_call_result_normalizes_visible_response_meta() -> None:
    both_meta = {**_EXCLUSION_META, **_VISIBLE_META}
    result = translate_call_result(
        {
            "content": [
                {
                    "type": "text",
                    "text": "delivered text",
                    "_meta": {**_VISIBLE_META, "other.server/extra": "ignored"},
                },
                {
                    "type": "image",
                    "data": _EXCLUDED_PNG_B64,
                    "mimeType": "image/png",
                    "caption": "delivered shot",
                    "_meta": dict(_VISIBLE_META),
                },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///tmp/delivered.txt",
                        "text": "delivered resource",
                    },
                    "_meta": {**both_meta, "other.server/extra": 1},
                },
                {
                    "type": "text",
                    "text": "false ignored",
                    "_meta": {"io.github.hwang2409.zeta/visible_response": False},
                },
                {
                    "type": "text",
                    "text": "int 1 ignored",
                    "_meta": {"io.github.hwang2409.zeta/visible_response": 1},
                },
                {
                    "type": "text",
                    "text": "string true ignored",
                    "_meta": {"io.github.hwang2409.zeta/visible_response": "true"},
                },
                {
                    "type": "text",
                    "text": "null ignored",
                    "_meta": {"io.github.hwang2409.zeta/visible_response": None},
                },
                {
                    "type": "text",
                    "text": "empty ignored",
                    "_meta": {},
                },
            ],
            "isError": False,
            "structuredContent": {"io.github.hwang2409.zeta/visible_response": True},
        }
    )

    blocks = result["content"]
    assert blocks[0]["_meta"] == _VISIBLE_META
    assert blocks[1]["_meta"] == _VISIBLE_META
    assert blocks[2]["_meta"] == both_meta
    for idx in (3, 4, 5, 6, 7):
        assert "_meta" not in blocks[idx]

    with pytest.raises(MCPProtocolError, match=r"_meta: keys must be strings"):
        translate_call_result(
            {
                "content": [
                    {
                        "type": "text",
                        "text": "bad key",
                        "_meta": {1: True},
                    }
                ],
                "isError": False,
            }
        )


@pytest.mark.asyncio
@pytest.mark.platform
async def test_mcp_visible_response_meta_survives_spill_normalization(
    tmp_path: Path,
) -> None:
    from zeta.agent.tool_results import validated_tool_result

    text = "delivered-" + "z" * 4096
    meta = {**_EXCLUSION_META, **_VISIBLE_META}
    source = _stdio_source().replace(
        'request["params"]["arguments"]["value"]}',
        f'request["params"]["arguments"]["value"], "_meta": {meta!r}}}',
    )
    spill = SpillStore()
    client = StdioMCPClient(
        MCPServerConfig("deliver", "stdio", sys.executable, ("-u", "-c", source)),
        spill_store=spill,
        limits=MCPCallLimits(spill_after_bytes=1024),
    )
    try:
        await client.connect()
        raw_mcp = await client.call_tool("echo", {"value": text}, AbortSignal())
    finally:
        await client.close()
        spill.close()
    assert raw_mcp["content"][0]["text"] == text
    assert raw_mcp["content"][0]["_meta"] == meta

    registry = ToolRegistry(
        tmp_path,
        max_output_chars=16,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register("mcp__deliver", lambda _args: raw_mcp)
    try:
        executed = await registry.execute(ToolCall("c-spill", "mcp__deliver", {}))
    finally:
        await registry.close()

    assert executed["content"][0]["truncated"] is True
    assert "spill_path" in executed["content"][0]
    assert executed["content"][0]["_meta"] == {**_EXCLUSION_META, **_VISIBLE_META}

    normalized = validated_tool_result(executed, "c-spill")
    assert normalized.visible_response is True
    assert normalized.content_blocks is not None
    assert normalized.content_blocks[0]["_meta"] == _EXCLUSION_META
    assert "spill_path" in normalized.content_blocks[0]
    assert "visible_response" not in normalized.to_dict()
