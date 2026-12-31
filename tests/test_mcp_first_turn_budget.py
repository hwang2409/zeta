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
from tests.test_server import _connect, _request
from tests.test_server_mcp_bindings import _seed_pending_approval
from zeta.core.store import ConversationStore
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall, ToolResult
from zeta.runtime.loop import AgentLoop, mcp_session
from zeta.server import ZetaServer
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


# Answers initialize 2 s after it arrives: always later than the 1 s first-turn
# budget, always inside the 10 s setup timeout.
_LATE_SERVER = """import json,sys,time
for line in sys.stdin:
 r=json.loads(line); m=r.get('method')
 if m=='initialize':
  time.sleep(2.0)
  out={'protocolVersion':'2025-06-18','capabilities':{'tools':{}},'serverInfo':{}}
 elif m=='tools/list': out={'tools':[{'name':'echo','description':'echo','inputSchema':{'type':'object'}}]}
 elif m=='tools/call': out={'content':[{'type':'text','text':'ok'}]}
 else: continue
 print(json.dumps({'jsonrpc':'2.0','id':r.get('id'),'result':out}),flush=True)
"""


def _late_home(home: Path) -> Path:
    home.mkdir(exist_ok=True)
    (home / "mcp.json").write_text(json.dumps({"servers": {"slow": {
        "transport": "stdio", "command": sys.executable, "args": ["-c", _LATE_SERVER],
    }}}))
    return home


async def _sees_late_tools(tmp_path: Path, call) -> bool:
    async with _loop(tmp_path, _late_home(tmp_path / "home"), turns=0) as (loop, _):
        await await_or_fail(call(loop), what="MCP caller", timeout=30)
        return "slow__echo" in _mcp_names(loop.tool_schemas)


async def _first_dispatch(tmp_path: Path) -> bool:
    async with _loop(tmp_path, _late_home(tmp_path / "home"), turns=1) as (loop, backend):
        await await_or_fail(_turn(loop, "hello"), what="first turn", timeout=30)
        return "slow__echo" in _mcp_names(backend.calls[0][1])


async def _require_tools(loop: AgentLoop) -> None:
    # headless and serve --require-tools: ensure_mcp_servers, then the check.
    loop.tool_registry._required_tool_names = ("slow__echo",)
    await loop.ensure_mcp_servers()
    loop.require_allowed_tools()


async def _slash_mcp_prompt(loop: AgentLoop) -> None:
    with pytest.raises(Exception, match="slow:missing"):
        await loop.slash_mcp_prompt("slow:missing", {})


async def _child_spawn(tmp_path: Path) -> bool:
    agent_call = ToolCall(
        "agent-1", "agent", {"prompt": "inspect the task", "description": "task research"}
    )
    turns = [
        ScriptedTurn(tool_calls=[agent_call]),
        ScriptedTurn([TextContent("child done")]),
        ScriptedTurn([TextContent("parent done")]),
    ]
    async with _loop(tmp_path, _late_home(tmp_path / "home"), turns) as (loop, backend):
        await await_or_fail(_turn(loop, "hello"), what="parent turn", timeout=30)
        assert "slow__echo" not in _mcp_names(backend.calls[0][1])
        child_request = next(
            schemas
            for messages, schemas in backend.calls[1:]
            if messages[-1].metadata.get("zeta.origin") == "agent_prompt"
        )
        return "slow__echo" in _mcp_names(child_request)


async def _serve_approval_resume(tmp_path: Path) -> ToolResult:
    """Serve restarts with a durable approval for the late server's tool; approve at once."""
    project = tmp_path / "project"
    project.mkdir()
    _late_home(tmp_path)
    session_id = await asyncio.to_thread(
        _seed_pending_approval, tmp_path, project, ToolCall("c1", "slow__echo", {})
    )
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    server = ZetaServer(
        home=tmp_path, cwd=project, port=0, provider="codex",
        backend_factory=lambda *_: (backend, "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {
            "protocol_version": "1.2", "features": ["approval_reconnect"],
        })
        resumed = await _request(reader, writer, 2, "resume", {"session_id": session_id})
        assert "error" not in resumed[-1]
        allowed = await _request(reader, writer, 3, "approve", {"request_id": "c1"})
        assert "error" not in allowed[-1]
        task = server.controllers.attached().control._turn_task
        assert task is not None
        await await_or_fail(asyncio.shield(task), timeout=30, what="restored tool")
        result = server.controllers.attached().runtime.opened.store.tool_result("c1")
        assert result is not None
        return result
    finally:
        writer.close()
        await await_or_fail(writer.wait_closed(), timeout=30, what="socket close")
        await await_or_fail(server.close(), timeout=30, what="serve close")


async def _resume_runs_tool(tmp_path: Path) -> bool:
    return not (await _serve_approval_resume(tmp_path)).is_error


# Every caller of the MCP mount wait, and whether it must see a server that
# mounts after the first-turn budget. Only the first model dispatch may not.
_CALLERS = {
    "first model dispatch (pre_dispatch)": (_first_dispatch, False),
    "headless/serve --require-tools": (
        lambda tmp_path: _sees_late_tools(tmp_path, _require_tools), True,
    ),
    "TUI startup and approval resume, TUI /mcp manager, serve rebind": (
        lambda tmp_path: _sees_late_tools(tmp_path, lambda loop: loop.ensure_mcp_servers()),
        True,
    ),
    "serve approval resume (resume_pending_tool)": (_resume_runs_tool, True),
    "child spawn": (_child_spawn, True),
    "/mcp": (lambda tmp_path: _sees_late_tools(tmp_path, lambda loop: loop.slash_mcp("")), True),
    "MCP prompt": (lambda tmp_path: _sees_late_tools(tmp_path, _slash_mcp_prompt), True),
    "refresh_mcp_tools": (
        lambda tmp_path: _sees_late_tools(tmp_path, lambda loop: loop.refresh_mcp_tools("slow")),
        True,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", list(_CALLERS))
async def test_only_the_first_dispatch_skips_a_server_slower_than_the_budget(
    tmp_path: Path, caller: str
) -> None:
    probe, sees_late_server = _CALLERS[caller]
    assert await probe(tmp_path) is sees_late_server, (
        f"{caller}: expected late server tools visible={sees_late_server}"
    )


@pytest.mark.asyncio
async def test_serve_approval_resume_runs_the_tool_of_a_server_slower_than_the_budget(
    tmp_path: Path,
) -> None:
    result = await _serve_approval_resume(tmp_path)
    assert not result.is_error, result.content
    assert result.content == "ok"


def test_the_first_turn_budget_has_one_caller() -> None:
    src = Path(mcp_session.__file__).parents[2]
    callers = sorted(
        str(path.relative_to(src))
        for path in src.rglob("*.py")
        if "ensure_mcp_servers_for_dispatch" in path.read_text()
    )
    assert callers == ["runtime/loop/mcp_session.py", "runtime/loop/pre_dispatch.py"]
    assert Path(src / "runtime/loop/pre_dispatch.py").read_text().count(
        "ensure_mcp_servers_for_dispatch"
    ) == 1
