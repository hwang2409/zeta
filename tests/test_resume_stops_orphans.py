"""Every resume path stops a tool process left by a killed zeta before the session runs again."""

from __future__ import annotations

import ast
import asyncio
import json
import multiprocessing
import os
import shlex
import signal
import sys
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.processes import (
    kill_group_if_present,
    owned_child_process,
    read_pid_file,
    wait_pid_exited,
)
from tests.support.serve_close import close_serve
from tests.support.sockets import short_socket_path
from tests.test_child_recovery_orphan_tool import (
    _alive,
    _crash_with_running_bash,
    _owned_groups,
    _records,
    _resume,
)
from tests.test_server import _connect, _request
from zeta.cli.main import build_parser
from zeta.cli.retention import create_tui_app
from zeta.core.session import SessionManager, env_home
from zeta.protocol.types import MessageOrigin, TextContent, ToolCall
from zeta.providers.completion import owned_completion
from zeta.runtime.headless import run_headless
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog

ROOT = Path(__file__).resolve().parents[1]
CALL_ID = "root-orphan-call"
OPERATION_BUSY = -32004


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "home"))


def _root_with_running_bash(cwd: str, command: str, pipe) -> None:
    """Run in a spawned process: a root session whose own bash call never returns."""

    opened = SessionManager(env_home()).create(provider="codex", model="offline", cwd=Path(cwd))
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall(CALL_ID, "bash", {"command": command, "timeout": 300})]),
        ScriptedTurn([TextContent("never")], delay=300),
    ])
    backend.model, backend.provider = "offline", "codex"

    async def main() -> None:
        loop = AgentLoop(backend, opened.store, skill_catalog=SkillCatalog.empty())
        pipe.send(opened.store.session_id)
        async for _ in loop.run_turn("go", origin=MessageOrigin.USER):
            pass

    # The test kills this process with SIGKILL; the deadline only ends a forgotten helper.
    asyncio.run(asyncio.wait_for(main(), 300))


async def _crash_root(tmp_path: Path, body: str, pid_files: tuple[str, ...] = ("pid",)) -> tuple[str, list[int]]:
    """Kill a real root session with SIGKILL while its bash call runs; return session id and pids."""

    command = f"echo $$ > {shlex.quote(str(tmp_path / 'pid'))}; {body}"
    parent_pipe, child_pipe = multiprocessing.get_context("spawn").Pipe()
    process = multiprocessing.get_context("spawn").Process(
        target=_root_with_running_bash, args=(str(tmp_path), command, child_pipe),
    )
    async with owned_child_process(process, endpoints=(parent_pipe, child_pipe)):
        process.start()
        child_pipe.close()
        if not await asyncio.to_thread(parent_pipe.poll, 30):
            pytest.fail("crashing root session did not start within 30 seconds")
        session_id = parent_pipe.recv()
        pids = [await read_pid_file(tmp_path / name, timeout=30) for name in pid_files]
        os.kill(process.pid, signal.SIGKILL)
        await asyncio.to_thread(process.join, 10)
        assert process.exitcode == -signal.SIGKILL
    return session_id, pids


class _Watching(FakeBackend):
    """Record which watched pids were alive when the resumed session first called the model."""

    def __init__(self, pids: list[int]) -> None:
        super().__init__([ScriptedTurn([TextContent("resumed")])])
        self.model, self.provider = "offline", "codex"
        self.pids = pids
        self.alive_at_first_call: list[int] | None = None

    @owned_completion
    async def complete(self, messages, tool_schemas):
        if self.alive_at_first_call is None:
            self.alive_at_first_call = [pid for pid in self.pids if _alive(pid)]
        async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
            yield event


def _watch(monkeypatch, pids: list[int]) -> _Watching:
    backend = _Watching(pids)
    monkeypatch.setattr("zeta.tui.app.build_backend", lambda provider, model, **kw: (backend, model or "offline"))
    return backend


async def _resume_tui(tmp_path, monkeypatch, session_id) -> tuple[bool, str]:
    """Open the session the way `zeta --resume <id>` builds its app; return whether it opened and what it printed."""
    printed = []
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "--resume", session_id])
    app = await asyncio.to_thread(create_tui_app, args, printed.append, lambda exc: False)
    if app is not None:
        await await_or_fail(app.close(), what="close resumed tui app")
    return app is not None, "\n".join(printed)


async def _resume_headless(tmp_path, monkeypatch, capsys, session_id) -> tuple[bool, str]:
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["--provider", "codex", "--resume", session_id, "-p", "next"])
    code = await asyncio.to_thread(run_headless, args, args.prompt)
    return code == 0, capsys.readouterr().err


async def _resume_serve(tmp_path, session_id, backend) -> tuple[bool, str]:
    server = ZetaServer(
        home=env_home(), provider="codex", socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        reply = (await _request(reader, writer, 2, "resume", {"session_id": session_id}))[-1]
    finally:
        await close_serve(server, writer)
    if "error" in reply:
        assert reply["error"]["code"] == OPERATION_BUSY, reply
        assert reply["error"]["data"] == {"session_id": session_id, "reason": "orphaned_tool_process"}, reply
        return False, reply["error"]["message"]
    return True, ""


async def _resume_root(path: str, tmp_path, monkeypatch, capsys, session_id, pids) -> tuple[bool, str, _Watching]:
    backend = _watch(monkeypatch, pids)
    if path == "tui":
        opened, text = await _resume_tui(tmp_path, monkeypatch, session_id)
    elif path == "headless":
        opened, text = await _resume_headless(tmp_path, monkeypatch, capsys, session_id)
    else:
        opened, text = await _resume_serve(tmp_path, session_id, backend)
    return opened, text, backend


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["child", "tui", "headless", "serve"])
async def test_running_orphan_is_stopped_before_the_session_runs_again(path, tmp_path, monkeypatch, capsys):
    if path == "child":
        session_id, pids = await _crash_with_running_bash(tmp_path, "exec sleep 120", pid_files=("pid",))
        with _owned_groups(pids):
            recovered, _ = await _resume(tmp_path, monkeypatch, session_id, pids)
            assert recovered.alive_at_first_call == [], "the orphan still ran when the child resumed"
            assert not _records(), "recovery left a record behind"
        return
    session_id, pids = await _crash_root(tmp_path, "exec sleep 120")
    with _owned_groups(pids):
        assert _alive(pids[0]), "the orphan must outlive the killed root session"
        opened, text, backend = await _resume_root(path, tmp_path, monkeypatch, capsys, session_id, pids)
        assert opened, text
        assert not _alive(pids[0]), f"{path} resume left the root session's orphan running"
        if path == "headless":
            assert backend.alive_at_first_call == [], "the orphan still ran when the resumed turn called the model"
        assert not _records(), "resume left a record behind"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["tui", "headless", "serve"])
async def test_unstoppable_holder_refuses_resume(path, tmp_path, monkeypatch, capsys):
    # The helper leaves the tool's session, so its lock fd is held by a process recovery may not signal.
    daemon = shlex.quote(
        f"import os, time; os.setsid(); open({str(tmp_path / 'daemon')!r}, 'w').write(str(os.getpid())); time.sleep(120)"
    )
    secret = "SECRET" + "x" * 250  # the holder's argv carries a long secret the message must not repeat
    session_id, (leader, held) = await _crash_root(
        tmp_path, f"{shlex.quote(sys.executable)} -c {daemon} --token={secret} >/dev/null 2>&1 & exec sleep 120",
        pid_files=("pid", "daemon"),
    )
    try:
        os.killpg(os.getpgid(leader), signal.SIGKILL)
        await wait_pid_exited(leader)
        opened, text, backend = await _resume_root(path, tmp_path, monkeypatch, capsys, session_id, [held])
        assert not opened, f"{path} resume ran although a holder could not be stopped"
        assert "could not be stopped" in text and f"pid {held}" in text and f"kill -9 {held}" in text, text
        assert "SECRET" not in text and len(text) < 400 + len(str(tmp_path)), text
        assert backend.calls == [], "the refused session called its model"
        assert _alive(held), "a process outside the tool tree was signalled"
        assert _records(), "the record must stay so the next resume tries again"
    finally:
        kill_group_if_present(held)
        kill_group_if_present(leader)


@pytest.mark.asyncio
@pytest.mark.parametrize("pgid", ["recorded", "reused"])
async def test_ended_orphan_lets_resume_run_and_never_signals_its_old_pid(pgid, tmp_path, monkeypatch, capsys):
    session_id, (pid,) = await _crash_root(tmp_path, "sleep 2")
    await wait_pid_exited(pid)
    unrelated = await asyncio.create_subprocess_exec("sleep", "120", start_new_session=True)
    try:
        if pgid == "reused":
            # The recorded group id now names an unrelated program; only the lock and its holders count.
            (record,) = _records()
            record.write_text(json.dumps({"call_id": CALL_ID, "pgid": unrelated.pid, "stopping": False}))
        opened, text, backend = await _resume_root("headless", tmp_path, monkeypatch, capsys, session_id, [])
        assert opened, text
        assert backend.calls, "the resumed turn did not run"
        assert _alive(unrelated.pid), "an unrelated process was signalled"
        assert not _records(), "resume did not sweep the ended call's record"
    finally:
        kill_group_if_present(unrelated.pid)
        await await_or_fail(unrelated.wait(), what="reap unrelated process")


def test_orphans_are_stopped_by_one_owner():
    """`_stop_orphan` runs only inside the owner, and the owner runs only from child repair and resume composition."""
    calls: dict[str, list[str]] = {"_stop_orphan": [], "stop_orphaned_tool_processes": []}
    for path in sorted((ROOT / "src" / "zeta").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for node in ast.walk(function):
                name = getattr(node, "attr", None) or getattr(node, "id", None)
                if name in calls and isinstance(node, ast.Attribute | ast.Name):
                    calls[name].append(f"{path.relative_to(ROOT / 'src' / 'zeta')}:{function.name}")
    assert sorted(set(calls["_stop_orphan"])) == ["tools/_shared/tool_process_record.py:stop_orphaned_tool_processes"]
    assert sorted(set(calls["stop_orphaned_tool_processes"])) == [
        "agent/resume_child.py:repair_interrupted_child", "runtime/composition.py:compose_runtime",
    ]
