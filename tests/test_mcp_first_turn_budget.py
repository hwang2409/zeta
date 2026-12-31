"""A slow or hung MCP server must not hold the first request of a session."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall
from zeta.runtime.loop import AgentLoop, mcp_session
from zeta.skills import SkillCatalog

# Answers initialize only after the gate file exists, so "hung" means hung
# until the test releases it; writes its pid first so the test can check reaping.
_SERVER = """import json,os,sys,time
pid_file,gate=sys.argv[1],sys.argv[2]
open(pid_file,'w').write(str(os.getpid()))
for line in sys.stdin:
 r=json.loads(line); m=r.get('method')
 if m=='initialize':
  while gate and not os.path.exists(gate): time.sleep(0.02)
  out={'protocolVersion':'2025-06-18','capabilities':{'tools':{}},'serverInfo':{}}
 elif m=='tools/list': out={'tools':[{'name':'echo','description':'echo','inputSchema':{'type':'object'}}]}
 else: continue
 print(json.dumps({'jsonrpc':'2.0','id':r.get('id'),'result':out}),flush=True)
"""


def _home(tmp_path: Path, servers: dict[str, Path | None]) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text(
        json.dumps(
            {
                "servers": {
                    name: {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [
                            "-c",
                            _SERVER,
                            str(tmp_path / f"{name}.pid"),
                            "" if gate is None else str(gate),
                        ],
                    }
                    for name, gate in servers.items()
                }
            }
        )
    )
    return home


@asynccontextmanager
async def _loop(
    tmp_path: Path, home: Path, turns: int | list[ScriptedTurn]
) -> AsyncIterator[tuple[AgentLoop, FakeBackend]]:
    backend = FakeBackend(
        turns
        if isinstance(turns, list)
        else [ScriptedTurn([TextContent(f"done {index}")]) for index in range(turns)]
    )
    store = ConversationStore(tmp_path / "sessions")
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    loop.set_mcp_scope(home=home)
    try:
        yield loop, backend
    finally:
        await loop.close()
        store.close()


async def _turn(loop: AgentLoop, prompt: str) -> None:
    events = [
        event async for event in loop.run_turn(prompt, origin=MessageOrigin.USER)
    ]
    assert events[-1].type.value == "agent_end"


def _mcp_names(schemas) -> list[str]:
    return [schema["name"] for schema in schemas if "__" in schema["name"]]


@pytest.fixture
def budget(monkeypatch: pytest.MonkeyPatch) -> None:
    # Room for loaded CI to start the fast stubs; still far below the 10 s setup timeout.
    monkeypatch.setattr(
        mcp_session, "MCP_FIRST_TURN_MOUNT_WAIT_SECONDS", 3.0, raising=False
    )


@pytest.mark.asyncio
async def test_hung_server_does_not_hold_first_request_and_joins_later(
    tmp_path: Path, budget: None
) -> None:
    gate = tmp_path / "release-slow"
    home = _home(tmp_path, {"fast": None, "other": None, "slow": gate})
    async with _loop(tmp_path, home, turns=2) as (loop, backend):
        await await_or_fail(_turn(loop, "hello"), what="first turn", timeout=30)
        mount = loop._mcp_mount
        assert mount is not None
        assert mount.statuses.get("slow") is None, (
            "the first request waited for the hung MCP server to settle"
        )
        first = _mcp_names(backend.calls[0][1])
        assert sorted(first) == ["fast__echo", "other__echo"]

        published = asyncio.Event()
        refresh = mount._schema_refresh
        assert refresh is not None

        def observe(refreshed) -> None:
            refresh(refreshed)
            if "slow__echo" in _mcp_names(loop.tool_schemas):
                published.set()

        mount._schema_refresh = observe
        gate.write_text("go")
        await await_or_fail(published.wait(), what="late server tools")
        assert mount.statuses["slow"].state == "mounted"
        await await_or_fail(_turn(loop, "again"), what="second turn")
        assert sorted(_mcp_names(backend.calls[1][1])) == [
            "fast__echo",
            "other__echo",
            "slow__echo",
        ]


@pytest.mark.asyncio
async def test_all_fast_servers_are_on_the_first_request(
    tmp_path: Path, budget: None
) -> None:
    home = _home(tmp_path, {"fast": None, "other": None})
    async with _loop(tmp_path, home, turns=2) as (loop, backend):
        await await_or_fail(_turn(loop, "hello"), what="first turn", timeout=30)
        assert {status.state for status in loop._mcp_mount.statuses.values()} == {
            "mounted"
        }
        await await_or_fail(_turn(loop, "again"), what="second turn")
        assert sorted(_mcp_names(backend.calls[0][1])) == ["fast__echo", "other__echo"]
        # The first request carries the settled catalog: the tool list never changes.
        assert backend.calls[0][1] == backend.calls[1][1]


@pytest.mark.asyncio
async def test_close_during_pending_mount_stops_the_server(
    tmp_path: Path, budget: None
) -> None:
    gate = tmp_path / "never"
    home = _home(tmp_path, {"fast": None, "slow": gate})
    async with _loop(tmp_path, home, turns=1) as (loop, _):
        before = asyncio.all_tasks()
        await await_or_fail(_turn(loop, "hello"), what="first turn", timeout=30)
        mount = loop._mcp_mount
        assert mount is not None
        assert mount.statuses.get("slow") is None
        actors = tuple(mount._actors.values())
        pid = int((tmp_path / "slow.pid").read_text())
        await loop.close()

        assert all(actor._task is not None and actor._task.done() for actor in actors)
        leftover = asyncio.all_tasks() - before - {asyncio.current_task()}
        assert not [task for task in leftover if not task.done()], leftover
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.asyncio
async def test_require_tools_waits_for_a_server_slower_than_the_turn_budget(
    tmp_path: Path,
) -> None:
    gate = tmp_path / "release-slow"
    home = _home(tmp_path, {"slow": gate})
    async with _loop(tmp_path, home, turns=0) as (loop, _):
        loop.tool_registry._required_tool_names = ("slow__echo",)
        asyncio.get_running_loop().call_later(
            2 * mcp_session.MCP_FIRST_TURN_MOUNT_WAIT_SECONDS, gate.write_text, "go"
        )
        await await_or_fail(loop.ensure_mcp_servers(), what="MCP setup", timeout=30)
        loop.require_allowed_tools()
        assert loop._mcp_mount.statuses["slow"].state == "mounted"


@pytest.mark.asyncio
async def test_child_spawned_while_a_server_starts_gets_its_tools(
    tmp_path: Path,
) -> None:
    gate = tmp_path / "release-slow"
    home = _home(tmp_path, {"fast": None, "slow": gate})
    agent_call = ToolCall(
        "agent-1", "agent", {"prompt": "inspect the task", "description": "task research"}
    )
    turns = [
        ScriptedTurn(tool_calls=[agent_call]),
        ScriptedTurn([TextContent("child done")]),
        ScriptedTurn([TextContent("parent done")]),
    ]
    async with _loop(tmp_path, home, turns) as (loop, backend):
        complete = backend.complete

        def release_after_first_request(*args, **kwargs):
            # Late enough that a child built without waiting is already built.
            asyncio.get_running_loop().call_later(1.0, gate.write_text, "go")
            return complete(*args, **kwargs)

        backend.complete = release_after_first_request
        await await_or_fail(_turn(loop, "hello"), what="parent turn", timeout=30)
        assert "slow__echo" not in _mcp_names(backend.calls[0][1])
        child_request = next(
            schemas
            for messages, schemas in backend.calls[1:]
            if messages[-1].metadata.get("zeta.origin") == "agent_prompt"
        )
        assert "slow__echo" in _mcp_names(child_request), (
            "a child spawned while an MCP server was starting never got its tools"
        )
