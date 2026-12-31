from __future__ import annotations

from zeta.skills import SkillCatalog

import asyncio
import hashlib
import json
import os
import shlex
import sys
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion_once
from tests.support.owned import await_or_fail
from tests.support.processes import wait_pid_exited
from zeta.core.hooks import (
    HOOK_EVENT_PAYLOAD_LIMIT,
    HOOK_EVENT_STRING_LIMIT,
    Hook,
    HookConfigError,
    HookManager,
    _bound_event,
    load_hooks,
)
from zeta.cli.main import build_parser
from zeta.core.store import ConversationStore
from zeta.runtime.loop import AgentLoop
from zeta.tui.app import TUIApp, create_app
from zeta.tools import ToolRegistry
from zeta.protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)


def _python_command(source: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(source)}"


def _write_config(home: Path, entries: str) -> None:
    home.mkdir(mode=0o700, exist_ok=True)
    (home / "hooks.toml").write_text(entries, encoding="utf-8")


def test_missing_hooks_are_silent(tmp_path: Path) -> None:
    assert load_hooks(tmp_path).hooks == ()


def test_malformed_hooks_fail_loudly(tmp_path: Path) -> None:
    (tmp_path / "hooks.toml").write_text("[[hook]\nevent =", encoding="utf-8")

    with pytest.raises(HookConfigError, match="invalid hook config"):
        load_hooks(tmp_path)


def test_invalid_on_error_is_rejected(tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        '[[hook]]\nevent = "pre_tool"\ncommand = "true"\non_error = "stop"\n',
    )

    with pytest.raises(HookConfigError, match='on_error must be "allow" or "deny"'):
        load_hooks(tmp_path)


def test_on_error_is_rejected_for_nonblocking_hooks(tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        '[[hook]]\nevent = "stop"\ncommand = "true"\non_error = "deny"\n',
    )

    with pytest.raises(HookConfigError, match="on_error only applies to pre_tool"):
        load_hooks(tmp_path)


def test_hook_on_error_defaults_to_allow_and_is_in_status(tmp_path: Path) -> None:
    _write_config(tmp_path, '[[hook]]\nevent = "pre_tool"\ncommand = "true"\n')

    manager = load_hooks(tmp_path)

    assert manager.hooks[0].on_error == "allow"
    assert manager.status_entries == ('pre_tool: true (on_error = "allow")',)


def test_empty_tools_filter_is_rejected_for_non_tool_events(tmp_path: Path) -> None:
    hook = _python_command("pass")
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "stop"\ncommand = {json.dumps(hook)}\ntools = []\n',
    )

    with pytest.raises(HookConfigError, match="tools only applies to tool events"):
        load_hooks(tmp_path)


def test_hook_event_mapping_keys_are_bounded_with_metadata() -> None:
    key = "k" * (HOOK_EVENT_STRING_LIMIT + 1)

    event = _bound_event({"args": {key: "value"}})

    bounded_key = next(iter(event["args"]))
    assert len(bounded_key) == HOOK_EVENT_STRING_LIMIT
    assert event["_truncated"] is True
    assert event["_truncations"][0]["path"] == "$.args[key 0]"


@pytest.mark.asyncio
async def test_pre_hook_allow_deny_and_error(tmp_path: Path) -> None:
    deny = "printf 'not safe\\n' >&2; exit 2"
    error = "exit 1"
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(deny)}\n'
        "timeout_seconds = 60\n\n"
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(error)}\n'
        "timeout_seconds = 60\n",
    )
    notices: list[str] = []
    manager = load_hooks(tmp_path)
    manager.bind_session("session-1")
    manager.notice_sink = notices.append

    denied = await manager.pre_tool("bash", {"command": "rm"})

    assert denied == "not safe"
    assert notices == ["hook denied pre_tool: not safe"]

    manager = HookManager(
        load_hooks(tmp_path).hooks[1:],
        session_id="session-1",
        notice_sink=lambda _: notices.clear(),
    )
    assert await manager.pre_tool("bash", {}) is True
    assert notices == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("exit 1", "exit 1"),
        ("command-that-does-not-exist", "exit 127"),
    ],
)
async def test_pre_hook_on_error_deny_blocks_failures(
    tmp_path: Path, command: str, expected: str
) -> None:
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(command)}\n'
        'on_error = "deny"\n',
    )
    notices: list[str] = []
    manager = load_hooks(tmp_path)
    manager.notice_sink = notices.append

    result = await manager.pre_tool("bash", {})

    assert result == f'hook pre_tool failed with {expected}; on_error = "deny"'
    assert notices == [result]


@pytest.mark.asyncio
async def test_pre_hook_on_error_deny_blocks_timeout(tmp_path: Path) -> None:
    fifo = tmp_path / "hook-input"
    os.mkfifo(fifo)
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(f"cat < {fifo}")}\n'
        'timeout_seconds = 0.05\non_error = "deny"\n',
    )
    notices: list[str] = []
    manager = load_hooks(tmp_path)
    manager.notice_sink = notices.append

    result = await manager.pre_tool("bash", {})

    assert result == 'hook pre_tool timed out; on_error = "deny"'
    assert notices == [result]


@pytest.mark.asyncio
async def test_deny_reason_never_contains_the_hook_command(tmp_path: Path) -> None:
    # Hook commands can carry secrets; the reason reaches the model and transcript.
    command = "exit 1 # API_TOKEN=example-secret"
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(command)}\n'
        'on_error = "deny"\n',
    )
    notices: list[str] = []
    manager = load_hooks(tmp_path)
    manager.notice_sink = notices.append

    result = await manager.pre_tool("bash", {})

    assert isinstance(result, str)
    assert "example-secret" not in result
    assert not any("example-secret" in notice for notice in notices)


@pytest.mark.asyncio
async def test_pre_hook_on_error_allow_keeps_fail_open(tmp_path: Path) -> None:
    _write_config(
        tmp_path,
        '[[hook]]\nevent = "pre_tool"\ncommand = "exit 1"\non_error = "allow"\n',
    )
    notices: list[str] = []
    manager = load_hooks(tmp_path)
    manager.notice_sink = notices.append

    assert await manager.pre_tool("bash", {}) is True
    assert notices == ["hook pre_tool failed with exit 1"]


@pytest.mark.asyncio
async def test_fast_exiting_deny_hook_still_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A deny hook can exit and be reaped before its process group is looked up.
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps("echo no >&2; exit 2")}\n'
        'on_error = "deny"\n',
    )

    def reaped(_pid: int) -> int:
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(os, "getpgid", reaped)
    manager = load_hooks(tmp_path)
    manager.bind_session("session-1")

    assert await manager.pre_tool("bash", {"command": "rm"}) == "no"


@pytest.mark.asyncio
async def test_deny_hook_that_exits_before_reading_stdin_still_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Writing the payload to a hook that already exited raises BrokenPipeError.
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps("echo no >&2; exit 2")}\n',
    )

    async def broken_pipe(_self: asyncio.StreamWriter) -> None:
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(asyncio.StreamWriter, "drain", broken_pipe)
    manager = load_hooks(tmp_path)
    manager.bind_session("session-1")

    assert await manager.pre_tool("bash", {"command": "rm"}) == "no"


@pytest.mark.asyncio
async def test_pre_hook_deny_reason_reaches_tool_result(tmp_path: Path) -> None:
    deny = _python_command("import sys; sys.stderr.write('blocked by policy'); sys.exit(2)")
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(deny)}\n'
        "timeout_seconds = 60\n",
    )
    manager = load_hooks(tmp_path)
    manager.bind_session("session-1")
    registry = ToolRegistry(tmp_path, pre_execute_hook=manager.pre_tool, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("bash", lambda arguments: "ran")

    result = await registry.execute(ToolCall("call-1", "bash", {}))

    assert result["isError"] is True
    assert result["content"][0]["text"] == "blocked by policy"


@pytest.mark.asyncio
async def test_hook_output_is_bounded_and_sanitized(tmp_path: Path) -> None:
    command = _python_command(
        "import sys; sys.stdout.write('ignored' * 10000); "
        "sys.stderr.write('\\x1b[31m' + 'x' * 3000 + '\\x1b[0m\\x00'); sys.exit(2)"
    )
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(command)}\n'
        "timeout_seconds = 60\n",
    )
    notices: list[str] = []
    manager = load_hooks(tmp_path)
    manager.notice_sink = notices.append

    reason = await manager.pre_tool("bash", {})

    assert isinstance(reason, str)
    assert len(reason) <= 2048
    assert reason.endswith("...[truncated]")
    assert chr(27) not in reason
    assert chr(0) not in reason
    assert notices[0].startswith("hook denied pre_tool: ")


@pytest.mark.asyncio
async def test_hook_event_payload_is_bounded_with_metadata(tmp_path: Path) -> None:
    marker = tmp_path / "event.json"
    command = _python_command(
        f"import pathlib,sys; pathlib.Path({str(marker)!r}).write_text(sys.stdin.read())"
    )
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(command)}\n'
        "timeout_seconds = 60\n",
    )
    manager = load_hooks(tmp_path)

    assert await manager.pre_tool(
        "bash", {"command": "x" * 5000, "items": list(range(100))}
    ) is True

    event = json.loads(marker.read_text(encoding="utf-8"))
    assert len(event["args"]["command"]) == 4096
    assert event["args"]["items"] == list(range(64))
    assert event["_truncated"] is True
    assert {entry["path"] for entry in event["_truncations"]} == {
        "$.args.command",
        "$.args.items",
    }


@pytest.mark.asyncio
async def test_oversized_hook_payload_is_bounded_with_metadata(tmp_path: Path) -> None:
    marker = tmp_path / "event.json"
    command = _python_command(
        f"import pathlib,sys; pathlib.Path({str(marker)!r}).write_bytes(sys.stdin.buffer.read())"
    )
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(command)}\n'
        "timeout_seconds = 60\n",
    )
    manager = load_hooks(tmp_path)
    args = {
        f"{index:02d}-{'k' * (HOOK_EVENT_STRING_LIMIT + 1)}": "v"
        * (HOOK_EVENT_STRING_LIMIT + 1)
        for index in range(64)
    }

    assert await manager.pre_tool("bash", args) is True

    payload = marker.read_bytes()
    event = json.loads(payload)
    assert len(payload) <= HOOK_EVENT_PAYLOAD_LIMIT
    assert event["_truncated"] is True
    assert {entry["kind"] for entry in event["_truncations"]} == {"payload"}


@pytest.mark.asyncio
async def test_close_releases_finished_hook_tasks_before_callback_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = HookManager((), session_id="session-1")
    task = asyncio.create_task(asyncio.sleep(0))
    await task
    manager._tasks.add(task)
    gather_calls = 0

    async def gather_once(*tasks: object, **kwargs: object) -> tuple[()]:
        nonlocal gather_calls
        del kwargs
        gather_calls += 1
        if gather_calls > 1:
            raise RuntimeError("completed hook task was gathered twice")
        assert tasks == (task,)
        return ()

    monkeypatch.setattr(asyncio, "gather", gather_once)

    await manager.close()

    assert gather_calls == 1
    assert manager._tasks == set()


@pytest.mark.asyncio
async def test_nonblocking_hook_does_not_delay_turn(tmp_path: Path) -> None:
    ready = tmp_path / "ready"
    release = tmp_path / "release"
    marker = tmp_path / "marker"
    command = _python_command(
        f"""
import pathlib
import time

ready = pathlib.Path({str(ready)!r})
release = pathlib.Path({str(release)!r})
ready.write_text("ready")
deadline = time.monotonic() + 30
while not release.exists():
    if time.monotonic() >= deadline:
        raise TimeoutError("hook release was not signaled")
    time.sleep(0.01)
pathlib.Path({str(marker)!r}).write_text("done")
""".strip()
    )
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "session_start"\ncommand = {json.dumps(command)}\n'
        "timeout_seconds = 60\n",
    )
    manager = load_hooks(tmp_path)
    manager.bind_session("session-1")

    manager.session_start()

    try:
        async with asyncio.timeout(10):
            while not ready.exists():
                await asyncio.sleep(0.01)
        assert not marker.exists()
    finally:
        release.write_text("release", encoding="utf-8")
        await manager.close()
    assert marker.read_text(encoding="utf-8") == "done"


@pytest.mark.asyncio
async def test_hook_subprocess_scrubs_credentials_and_keeps_session_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "parent-secret")
    monkeypatch.setenv("SEC-WEBSOCKET-KEY", "hyphen-secret")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "private-home"))
    command = _python_command(
        "import json,os,sys; sys.stderr.write(json.dumps({"
        "'anthropic': os.environ.get('ANTHROPIC_API_KEY'),"
        "'websocket': os.environ.get('SEC-WEBSOCKET-KEY'),"
        "'zeta_home': os.environ.get('ZETA_HOME'),"
        "'tokenizers': os.environ.get('TOKENIZERS_PARALLELISM'),"
        "'session': os.environ.get('ZETA_SESSION_ID'),"
        "'active': os.environ.get('ZETA_HOOK_ACTIVE'),"
        "'stdout_discarded': os.path.samestat(os.fstat(1), os.stat(os.devnull))}))"
    )

    result = await HookManager((), session_id="session-1")._run(
        Hook("user_prompt_submit", command, timeout_seconds=60), {}
    )
    environment = json.loads(result.stderr)

    assert environment["anthropic"] is None
    assert environment["websocket"] is None
    assert environment["zeta_home"] == str(tmp_path / "private-home")
    assert environment["tokenizers"] == "true"
    assert environment["session"] == "session-1"
    assert environment["active"] == "1"
    assert environment["stdout_discarded"] is True


@pytest.mark.asyncio
async def test_tool_filter_and_event_payload(tmp_path: Path) -> None:
    marker = tmp_path / "events.jsonl"
    command = _python_command(
        f"import pathlib,sys; pathlib.Path({str(marker)!r}).open('a').write(sys.stdin.read())"
    )
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "pre_tool"\ncommand = {json.dumps(command)}\n'
        'timeout_seconds = 60\ntools = ["bash"]\n',
    )
    manager = load_hooks(tmp_path)
    manager.bind_session("session-1")

    assert await manager.pre_tool("read", {}) is True
    assert await manager.pre_tool("bash", {"command": "pwd"}) is True

    event = json.loads(marker.read_text(encoding="utf-8"))
    assert event == {
        "event": "pre_tool",
        "session_id": "session-1",
        "tool": "bash",
        "args": {"command": "pwd"},
    }


@pytest.fixture
async def hook_process_group() -> AsyncIterator[tuple[str, asyncio.Future[asyncio.StreamReader]]]:
    connected: asyncio.Future[asyncio.StreamReader] = asyncio.get_running_loop().create_future()
    writers: list[asyncio.StreamWriter] = []

    def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        connected.set_result(reader)

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    # The child holds its socket open until killed. EOF proves termination;
    # an absent delayed marker could pass before a surviving child ran.
    child = (
        "import signal,socket; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"s = socket.create_connection(('127.0.0.1', {port}), timeout=30); "
        "s.recv(1)"
    )
    parent = (
        "import subprocess,sys; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}], "
        "stderr=subprocess.DEVNULL).wait()"
    )
    try:
        yield "exec " + _python_command(parent), connected
    finally:
        for writer in writers:
            writer.close()
        server.close()
        for writer in writers:
            await asyncio.wait_for(writer.wait_closed(), timeout=10)
        await asyncio.wait_for(server.wait_closed(), timeout=10)


@pytest.mark.asyncio
async def test_timeout_kills_hook_process_group(
    hook_process_group: tuple[str, asyncio.Future[asyncio.StreamReader]],
    hook_deadline: asyncio.Future[asyncio.Timeout],
) -> None:
    command, connected = hook_process_group
    manager = HookManager((), session_id="session-1")
    task = asyncio.create_task(manager._run(Hook("session_start", command, timeout_seconds=60), {}))
    try:
        reader = await asyncio.wait_for(asyncio.shield(connected), timeout=10)
        deadline = await asyncio.wait_for(hook_deadline, timeout=10)
        deadline.reschedule(asyncio.get_running_loop().time())
        result = await asyncio.wait_for(task, timeout=10)
        assert result.timed_out is True
        assert await asyncio.wait_for(reader.read(), timeout=10) == b""
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=10)


@pytest.mark.asyncio
async def test_cancellation_kills_hook_process_group(
    hook_process_group: tuple[str, asyncio.Future[asyncio.StreamReader]],
) -> None:
    command, connected = hook_process_group
    manager = HookManager((), session_id="session-1")
    task = asyncio.create_task(
        manager._run(Hook("session_start", command), {})
    )
    try:
        reader = await asyncio.wait_for(asyncio.shield(connected), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
        assert await asyncio.wait_for(reader.read(), timeout=10) == b""
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=10)


@pytest.fixture
async def hook_deadline(monkeypatch: pytest.MonkeyPatch) -> asyncio.Future[asyncio.Timeout]:
    entered = asyncio.get_running_loop().create_future()
    timeout = asyncio.timeout

    def capture(delay: float | None) -> asyncio.Timeout:
        deadline = timeout(delay)
        if delay == 60:
            entered.set_result(deadline)
        return deadline

    monkeypatch.setattr(asyncio, "timeout", capture)
    return entered


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["timeout", "cancel"])
async def test_hook_never_signals_after_reap_with_detached_stderr(
    cancel: bool,
    hook_deadline: asyncio.Future[asyncio.Timeout],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connected: asyncio.Future[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = (
        asyncio.get_running_loop().create_future()
    )
    server = await asyncio.start_server(
        lambda reader, writer: connected.set_result((reader, writer)), "127.0.0.1", 0
    )
    port = server.sockets[0].getsockname()[1]
    # The socket proves the descendant is alive and lets the test release it
    # even when the runner hangs. The socket timeout is a backup watchdog.
    child = (
        "import socket,sys; "
        f"s = socket.create_connection(('127.0.0.1', {port}), timeout=30); "
        "s.sendall(sys.argv[1].encode() + b'\\n'); s.recv(1)"
    )
    parent = (
        "import os,subprocess,sys; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}, str(os.getpid())], "
        "start_new_session=True)"
    )
    hook = Hook(
        "pre_tool", "exec " + _python_command(parent), timeout_seconds=60, on_error="deny",
    )
    pid = None
    loop = asyncio.get_running_loop()
    exited: asyncio.Queue[int] = asyncio.Queue()
    post_reap_signals: list[tuple[int, int]] = []
    reaped: list[int] = []
    waitid, waitpid = getattr(os, "waitid", None), os.waitpid

    def observe_waitpid(target: int, options: int) -> tuple[int, int]:
        result = waitpid(target, options)
        if result[0] > 0:
            reaped.append(result[0])
            loop.call_soon_threadsafe(exited.put_nowait, result[0])
        return result

    def observe_waitid(idtype: int, target: int, options: int):
        assert waitid is not None
        result = waitid(idtype, target, options)
        if result is not None and result.si_code != os.CLD_STOPPED:
            loop.call_soon_threadsafe(exited.put_nowait, result.si_pid)
        return result

    def guard_signal(send):
        def observe(target: int, signum: int) -> None:
            if target == pid:
                # The leader exited and the descendant detached. Only a signal 0 group probe may follow the reap.
                if target in reaped:
                    post_reap_signals.append((target, signum))
                    if signum == 0:
                        return send(target, signum)
                return
            send(target, signum)

        return observe

    # test-contract: gate on asyncio's actual reap or the owner's non-reaping observation.
    monkeypatch.setattr(os, "waitpid", observe_waitpid)
    if waitid is not None:
        monkeypatch.setattr(os, "waitid", observe_waitid)
    monkeypatch.setattr(os, "killpg", guard_signal(os.killpg))
    monkeypatch.setattr(os, "kill", guard_signal(os.kill))
    manager = HookManager((hook,), session_id="session-1")
    task = asyncio.create_task(manager.pre_tool("bash", {}))
    try:
        reader, _ = await asyncio.wait_for(asyncio.shield(connected), timeout=10)
        # test-contract: transport fixture socket carries a PID, not serve JSON-RPC.
        pid = int(await asyncio.wait_for(reader.readline(), timeout=10))
        deadline = await asyncio.wait_for(hook_deadline, timeout=10)
        if waitid is None:
            await wait_pid_exited(pid)
        else:
            while await asyncio.wait_for(exited.get(), 10) != pid:
                pass
        assert not reader.at_eof()
        if cancel:
            task.cancel()
        else:
            deadline.reschedule(loop.time())
        done, _ = await asyncio.wait({task}, timeout=10)
        assert task in done, "hook did not settle while detached stderr was open"
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                task.result()
        else:
            assert task.result() == 'hook pre_tool timed out; on_error = "deny"'
        assert reaped.count(pid) == 1
        assert not reader.at_eof()
        assert [signum for _, signum in post_reap_signals if signum != 0] == [], (
            "hook attempted a delivering signal after reaping its leader"
        )
    finally:
        server.close()
        try:
            if connected.done():
                reader, writer = connected.result()
                try:
                    writer.write_eof()
                    assert await asyncio.wait_for(reader.read(), timeout=10) == b""
                finally:
                    writer.close()
                    await asyncio.wait_for(writer.wait_closed(), timeout=10)
        finally:
            await asyncio.wait_for(server.wait_closed(), timeout=10)
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=10)


@pytest.mark.asyncio
async def test_hook_subprocess_disables_nested_hook_loading(tmp_path: Path) -> None:
    marker = tmp_path / "nested-hooks"
    command = _python_command(
        "import pathlib; "
        "from zeta.core.hooks import load_hooks; "
        f"pathlib.Path({str(marker)!r}).write_text(str(len(load_hooks({str(tmp_path)!r}).hooks)))"
    )
    _write_config(
        tmp_path,
        f'[[hook]]\nevent = "session_start"\ncommand = {json.dumps(command)}\n'
        "timeout_seconds = 60\n",
    )
    manager = load_hooks(tmp_path)

    manager.session_start()
    await manager.close()

    assert marker.read_text(encoding="utf-8") == "0"


def test_status_lists_hooks_and_fake_default_is_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "zeta-home"
    hook = _python_command("pass")
    _write_config(home, f'[[hook]]\nevent = "stop"\ncommand = {json.dumps(hook)}\n')
    monkeypatch.setenv("ZETA_HOME", str(home))
    app = create_app(build_parser().parse_args(["--provider", "codex"]))
    assert "stop:" in "\n".join(app.slash_status().hooks)

    monkeypatch.setenv("ZETA_HOME", str(tmp_path / "plain-home"))
    plain_app = create_app(build_parser().parse_args(["--provider", "codex"]))
    assert plain_app.slash_status().hooks == ()


def _block(reason: str) -> str:
    return json.dumps({"decision": "block", "reason": reason})


def _printing_hook(event: str, stdout: str, *, exit_code: int = 0, extra: str = "") -> str:
    """Print ``stdout``; a value starting with ``=`` is a Python expression run in the hook."""
    value = stdout[1:] if stdout.startswith("=") else repr(stdout)
    command = _python_command(f"import json, sys; sys.stdout.write({value}); sys.exit({exit_code})")
    return f'[[hook]]\nevent = "{event}"\ncommand = {json.dumps(command)}\n{extra}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stdout", "exit_code", "expected", "notice"),
    [
        (_block("lint failed"), 0, [("edit", "lint failed")], None),
        ("ordinary output", 0, [], None),
        ('{"decision": "approve", "reason": "x"}', 0, [], "output ignored"),
        ('{"decision": "block", "reason": "x", "continue": false}', 0, [], "output ignored"),
        ('{"decision": "block", "reason": "   "}', 0, [], "output ignored"),
        ("=json.dumps({'decision': 'block', 'reason': 'x' * 1024 * 1024})", 0, [], "over 16384 bytes"),
        (_block("lint failed"), 1, [], "failed with exit 1"),
        ("='{\"a\": ' + '[' * 7000 + ']' * 7000 + '}'", 0, [], None),
    ],
    ids=["block", "ordinary", "other-decision", "extra-key", "blank", "oversized", "exit-1", "deep-nesting"],
)
async def test_post_tool_feedback_accepts_only_exact_bounded_json(
    tmp_path: Path, stdout: str, exit_code: int, expected: list[tuple[str, str]], notice: str | None
) -> None:
    _write_config(tmp_path, _printing_hook("post_tool", stdout, exit_code=exit_code))
    notices: list[str] = []
    manager = load_hooks(tmp_path)
    manager.notice_sink = notices.append
    try:
        manager.post_tool("edit", "ok")
        feedback = await await_or_fail(manager.take_post_tool_feedback(), what="post_tool feedback")
    finally:
        await manager.close()

    assert list(feedback) == expected
    assert (notice is None and notices == []) or (notice is not None and notice in notices[0]), notices


@pytest.mark.asyncio
async def test_feedback_text_is_bounded_and_sanitized(tmp_path: Path) -> None:
    reason = "\x1b[31m" + "r" * 3000 + "\x00"
    context = "c" * 9000
    _write_config(
        tmp_path,
        _printing_hook("stop", _block(reason))
        + _printing_hook("session_start", json.dumps({"additional_context": context})),
    )
    manager = load_hooks(tmp_path)
    try:
        manager.session_start()
        stop_reason = await await_or_fail(manager.stop(retried=False), what="stop")
        contexts = await await_or_fail(manager.begin_turn(), what="session context")
        again = await await_or_fail(manager.begin_turn(), what="session context again")
    finally:
        await manager.close()

    assert stop_reason is not None and len(stop_reason) == 2048
    assert stop_reason.endswith("...[truncated]") and chr(27) not in stop_reason
    assert [(source, len(text)) for source, text in contexts] == [("global hooks.toml", 8192)]
    assert again == ()


def _pin(home: Path, root: Path, content: bytes) -> None:
    (home / "project-hooks.toml").write_text(
        f'[[project]]\nroot = "{root}"\nsha256 = "{hashlib.sha256(content).hexdigest()}"\n',
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_project_hooks_run_only_for_the_pinned_root_and_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    root = (tmp_path / "repo").resolve()
    (root / ".zeta").mkdir(parents=True)
    marker = tmp_path / "seen.json"
    command = _python_command(
        "import json, os, pathlib; "
        f"pathlib.Path({str(marker)!r}).write_text(json.dumps("
        "[os.getcwd(), os.environ.get('OPENAI_API_KEY'), os.environ.get('ZETA_SESSION_ID')]))"
    )
    content = f'[[hook]]\nevent = "stop"\ncommand = {json.dumps(command)}\n'.encode()
    hooks_file = root / ".zeta" / "hooks.toml"
    hooks_file.write_bytes(content)
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    monkeypatch.setattr("zeta.core.hooks.subprocess_env", lambda overrides: {**os.environ, **overrides})

    untrusted = load_hooks(home, project_root=root)
    assert untrusted.hooks == ()
    digest = hashlib.sha256(content).hexdigest()
    assert untrusted.status_entries == ((
        f"project {hooks_file}: untrusted, not run; to run it, pin root = \"{root}\" and "
        f"sha256 = \"{digest}\" in {home / 'project-hooks.toml'}"
    ),)

    _pin(home, root / "other", content)
    assert load_hooks(home, project_root=root).hooks == ()

    _pin(home, root, content)
    manager = load_hooks(home, project_root=root)
    manager.bind_session("session-1")
    assert manager.status_entries == (f"project stop: {command} (on_error = \"allow\")",)
    try:
        await await_or_fail(manager.stop(retried=False), what="project stop hook")
    finally:
        await manager.close()
    assert json.loads(marker.read_text(encoding="utf-8")) == [str(root), None, "session-1"]

    hooks_file.write_bytes(content + b"\n")
    assert load_hooks(home, project_root=root).hooks == ()

    hooks_file.unlink()
    (tmp_path / "elsewhere.toml").write_bytes(content)
    hooks_file.symlink_to(tmp_path / "elsewhere.toml")
    refused = load_hooks(home, project_root=root)
    assert refused.hooks == ()
    assert refused.status_entries == (f"project {hooks_file}: not run (hooks.toml is not a plain file)",)


def test_project_hook_trust_file_fails_loudly_when_malformed(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    root = (tmp_path / "repo").resolve()
    (root / ".zeta").mkdir(parents=True)
    (root / ".zeta" / "hooks.toml").write_text("", encoding="utf-8")
    (home / "project-hooks.toml").write_text(
        f'[[project]]\nroot = "{root}"\nsha256 = "ABC"\n', encoding="utf-8"
    )

    with pytest.raises(HookConfigError, match="lowercase hex sha256"):
        load_hooks(home, project_root=root)


def _stop_hook_loop(tmp_path: Path, turns: list[ScriptedTurn], hooks: str, **kwargs: object) -> AgentLoop:
    _write_config(tmp_path / "home", hooks)
    return AgentLoop(
        FakeBackend(turns),
        ConversationStore(tmp_path / "session"),
        hooks=load_hooks(tmp_path / "home"),
        skill_catalog=SkillCatalog.empty(),
        **kwargs,
    )


def _hook_notices(loop: AgentLoop) -> list[str]:
    return [
        message.content[0].text
        for message in branch_messages(loop.store)
        if message.role is MessageRole.SYSTEM
        and message.metadata.get(MESSAGE_ORIGIN_METADATA) == MessageOrigin.HARNESS_NUDGE.value
        and str(message.metadata.get("zeta_event", "")).startswith("hook_")
    ]


@pytest.mark.asyncio
async def test_deep_hook_feedback_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 16 KiB of nesting parses on CPython 3.12-3.14 main threads, but the parser's depth
    # limit depends on the stack; inject the RecursionError it raises past that limit.
    import zeta.core.hooks as hooks_module

    def too_deep(_text: object) -> object:
        raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")

    # replace only this module's json name: session storage keeps the real parser
    monkeypatch.setattr(hooks_module, "json", SimpleNamespace(loads=too_deep, dumps=json.dumps))
    loop = _stop_hook_loop(
        tmp_path,
        [ScriptedTurn([TextContent("reply")])],
        _printing_hook("stop", '{"decision": [[[["block"]]]]}'),
    )
    try:
        events = await await_or_fail(
            _collect(loop.run_turn("go", origin=MessageOrigin.USER)), what="turn"
        )
    finally:
        await loop.close()
        loop.store.close()

    assert events[-1].type is StreamEventType.AGENT_END
    assert not [event for event in events if event.type is StreamEventType.ERROR]
    assert _hook_notices(loop) == []
    assert isinstance(loop.backend, FakeBackend) and len(loop.backend.calls) == 1


@pytest.mark.asyncio
async def test_stop_block_continues_once_per_logical_turn(tmp_path: Path) -> None:
    log = tmp_path / "stop.log"
    stop = _python_command(
        "import json, sys; event = json.load(sys.stdin); "
        f"open({str(log)!r}, 'a').write(json.dumps(event['retried']) + '\\n'); "
        f"print({_block('tests fail')!r})"
    )
    loop = _stop_hook_loop(
        tmp_path,
        [ScriptedTurn([TextContent(f"reply {n}")]) for n in range(4)],
        f'[[hook]]\nevent = "stop"\ncommand = {json.dumps(stop)}\n',
    )
    live: list[StreamEvent] = []
    loop.set_background_event_sink(live.append)
    try:
        for prompt in ("one", "two"):
            await await_or_fail(
                _drain(loop.run_turn(prompt, origin=MessageOrigin.USER)), what=f"turn {prompt}"
            )
    finally:
        await loop.close()
        loop.store.close()

    backend = loop.backend
    assert isinstance(backend, FakeBackend)
    assert len(backend.calls) == 4, "each prompt gets exactly one stop retry"
    notice = "[zeta] stop hook: a stop hook asks you to continue before you end this turn: tests fail"
    retry_request = backend.calls[1][0]
    assert retry_request[-1].role is MessageRole.SYSTEM
    assert retry_request[-1].content[0].text == notice
    assert _hook_notices(loop) == [notice, notice]
    assert log.read_text(encoding="utf-8").split() == ["false", "true", "false", "true"]
    repeat = "stop hook blocked again; this turn already used its one stop-hook retry"
    assert [event.data["text"] for event in live if event.data.get("kind") == "hook_notice"] == [repeat] * 2
    assert all(
        "blocked again" not in json.dumps([message.to_dict() for message in request])
        for request, _tools in backend.calls
    ), "a hook diagnostic must never reach the provider"


@pytest.mark.asyncio
async def test_input_that_arrives_while_a_stop_hook_runs_joins_the_turn(tmp_path: Path) -> None:
    count, ready, release = tmp_path / "count", tmp_path / "ready", tmp_path / "release"
    stop = _python_command(
        "import pathlib, sys, time; "
        f"count = pathlib.Path({str(count)!r}); "
        "n = int(count.read_text()) + 1 if count.exists() else 1; count.write_text(str(n)); "
        "deadline = time.monotonic() + 30\n"
        "if n == 1:\n"
        f"    open({str(ready)!r}, 'w').write('r')\n"
        f"    while not pathlib.Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.01)\n"
        f"print({_block('tests fail')!r})"
    )
    loop = _stop_hook_loop(
        tmp_path,
        [ScriptedTurn([TextContent(f"reply {n}")]) for n in range(3)],
        f'[[hook]]\nevent = "stop"\ncommand = {json.dumps(stop)}\ntimeout_seconds = 60\n',
    )
    os.mkfifo(ready)

    def read_ready() -> str:
        with open(ready, encoding="utf-8") as fifo:
            return fifo.read()

    turn = asyncio.create_task(_drain(loop.run_turn("go", origin=MessageOrigin.USER)))
    try:
        # the hook opens the fifo only once it runs, so this read is the readiness signal
        assert await await_or_fail(asyncio.to_thread(read_ready), what="stop hook ready") == "r"
        # a durable child completion arms the delivery edge while the hook still runs
        seed_completion_once(
            loop.store, "child-1", child_session_path=str(tmp_path / "child"),
            description="worker", status="completed", text="child finished",
        )
        loop.notify_background_persisted()
        release.write_text("release", encoding="utf-8")
        await await_or_fail(turn, what="turn with in-flight input")
    finally:
        release.write_text("release", encoding="utf-8")
        turn.cancel()
        await await_or_fail(asyncio.gather(turn, return_exceptions=True), what="turn cleanup")
        await loop.close()
        loop.store.close()

    backend = loop.backend
    assert isinstance(backend, FakeBackend)
    assert len(backend.calls) == 3, "the input joins this turn and the one stop retry stays available"
    assert "child finished" in json.dumps([message.to_dict() for message in backend.calls[1][0]])
    assert "[zeta] stop hook" not in json.dumps([message.to_dict() for message in backend.calls[1][0]])
    assert backend.calls[2][0][-1].content[0].text.startswith("[zeta] stop hook: ")
    assert count.read_text(encoding="utf-8") == "3"


@pytest.mark.asyncio
async def test_post_tool_block_reaches_the_next_model_call_without_undoing_the_tool(
    tmp_path: Path,
) -> None:
    ran: list[str] = []

    async def echo(arguments: dict[str, str]) -> str:
        ran.append(arguments["value"])
        return arguments["value"]

    loop = _stop_hook_loop(
        tmp_path,
        [
            ScriptedTurn(tool_calls=[ToolCall("call-1", "echo", {"value": "edited"})]),
            ScriptedTurn([TextContent("fixed")]),
        ],
        _printing_hook("post_tool", _block("lint failed"), extra='tools = ["echo"]\n'),
        tools={"echo": echo},
    )
    try:
        await await_or_fail(
            _drain(loop.run_turn("edit it", origin=MessageOrigin.USER)), what="tool turn"
        )
    finally:
        await loop.close()
        loop.store.close()

    backend = loop.backend
    assert isinstance(backend, FakeBackend)
    assert ran == ["edited"]
    follow_up = backend.calls[1][0]
    assert [message.role for message in follow_up[-2:]] == [MessageRole.TOOL_RESULT, MessageRole.SYSTEM]
    assert follow_up[-2].tool_result is not None and follow_up[-2].tool_result.content == "edited"
    assert follow_up[-1].content[0].text == (
        "[zeta] post_tool hook: `echo` already ran and its result stands; this feedback does "
        "not undo it. The hook reports: lint failed"
    )


@pytest.mark.asyncio
async def test_session_start_context_enters_the_first_turn_once_as_zeta_text(tmp_path: Path) -> None:
    loop = _stop_hook_loop(
        tmp_path,
        [ScriptedTurn([TextContent("a")]), ScriptedTurn([TextContent("b")])],
        _printing_hook("session_start", json.dumps({"additional_context": "branch main is red"})),
    )
    try:
        loop.session_start()
        for prompt in ("one", "two"):
            await await_or_fail(
                _drain(loop.run_turn(prompt, origin=MessageOrigin.USER)), what=f"turn {prompt}"
            )
    finally:
        await loop.close()
        loop.store.close()

    backend = loop.backend
    assert isinstance(backend, FakeBackend)
    first = backend.calls[0][0]
    assert [message.role for message in first[-2:]] == [MessageRole.USER, MessageRole.SYSTEM]
    context = "[zeta] session_start hook context from global hooks.toml: branch main is red"
    assert first[-1].content[0].text == context
    assert _hook_notices(loop) == [context]


@pytest.mark.asyncio
async def test_tui_shows_the_stop_hook_block_and_the_repeat_warning(tmp_path: Path) -> None:
    loop = _stop_hook_loop(
        tmp_path,
        [ScriptedTurn([TextContent("first reply")]), ScriptedTurn([TextContent("second reply")])],
        _printing_hook("stop", _block("tests fail")),
    )
    output = StringIO()
    app = TUIApp(
        loop, provider="codex", model="offline", zeta_home=tmp_path / "home",
        project_dir=tmp_path, console=Console(file=output, force_terminal=False, width=200),
    )
    try:
        await await_or_fail(app._handle_prompt_value("go"), what="submit")
        if app._active_task is not None:
            await await_or_fail(app._active_task, what="turn")
        shown = output.getvalue()
        notice = "[zeta] stop hook: a stop hook asks you to continue before you end this turn: tests fail"
        repeat = "[zeta] stop hook blocked again; this turn already used its one stop-hook retry"
        assert shown.count(notice) == 1 and shown.count(repeat) == 1, shown
        assert shown.index("first reply") < shown.index(notice) < shown.index("second reply"), shown
        assert shown.index("second reply") < shown.index(repeat), shown
        assert isinstance(loop.backend, FakeBackend) and len(loop.backend.calls) == 2
    finally:
        await app.close()
        loop.store.close()
        await loop.close()


@pytest.mark.asyncio
async def test_serve_client_sees_the_stop_hook_block_and_the_repeat_warning(tmp_path: Path) -> None:
    from tests.support.serve_close import close_serve
    from tests.support.server_backend import ServerFakeBackend
    from tests.support.server_client import read_until, send
    from tests.test_server import _connect, _request
    from zeta.server.server import ZetaServer

    home = tmp_path / "home"
    _write_config(home, _printing_hook("stop", _block("tests fail")))
    project = tmp_path / "project"
    project.mkdir()
    backend = ServerFakeBackend(delay=0)
    server = ZetaServer(
        home=home, cwd=project, port=0, provider="codex", allow_hooks=True,
        backend_factory=lambda *_args: (backend, "offline"),
    )
    reader, writer = await _connect(server)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        await send(reader, writer, "go", "send", {"text": "go"})
        frames = await read_until(
            reader,
            lambda frame: frame.get("params", {}).get("event") == "agent_end",
            what="stop-hook turn",
        )
        notices = [
            frame["params"]["data"] for frame in frames
            if frame.get("params", {}).get("event") == "sub_agent_receipt"
        ]
        assert [notice["kind"] for notice in notices] == ["harness_notice", "hook_notice"], frames
        assert notices[0]["text"] == (
            "[zeta] stop hook: a stop hook asks you to continue before you end this turn: tests fail"
        )
        assert notices[1]["text"] == "stop hook blocked again; this turn already used its one stop-hook retry"
        turns = [frame for frame in frames if frame.get("params", {}).get("event") == "turn_start"]
        assert len(turns) == 2, "the repeat block must not start a third model request"
    finally:
        await close_serve(server, writer)


async def _collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


async def _drain(events: AsyncIterator[StreamEvent]) -> None:
    async for _event in events:
        pass
