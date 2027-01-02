import asyncio
import contextlib
import errno
import fcntl
import hashlib
import math
import os
import pty
import shlex
import shutil
import signal
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

import zeta.core.process.shell as tool_spawn_module
import zeta.tools._shared.sandbox as sandbox_module
import zeta.tools.bash as bash_module
import zeta.tools.read as read_module
import zeta.tools.write as write_module
from tests.support.branch_reads import branch_messages
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.processes import read_pid_file, wait_pid_exited
from zeta.agent.receipt import build_agent_receipt, receipt_message_size
from zeta.core.process_env import (
    CREDENTIAL_ENV_NAMES,
    subprocess_env,
)
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    MessageRole,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools import ToolAbortSignal, ToolRegistry
from zeta.tools._shared import background_spawn
from zeta.tools._shared.shell import run_shell_macro


def _python_command(source: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(source)}"


def _expected_child_niceness(parent: int, increment: int) -> int:
    # The launcher sets min(19, parent + increment). A parent already above 19
    # (macOS allows 20) cannot lower its nice value without root, so it stays put.
    return max(parent, min(19, parent + increment))


def _niceness_command() -> str:
    return _python_command("import os; print(os.getpriority(os.PRIO_PROCESS, 0))")


def _descendant_command(
    child_pid: Path | None = None, release_path: Path | None = None
) -> str:
    child = "import os,signal,pathlib,time\n"
    if child_pid:
        child += f"pathlib.Path({str(child_pid)!r}).write_text(str(os.getpid()))\n"
    if release_path:
        child += "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        child += (
            "while not pathlib.Path("
            f"{str(release_path)!r}"
            ").exists(): time.sleep(0.01)\n"
        )
    else:
        child += "signal.pause()"
    parent = (
        "import pathlib,subprocess,sys,time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        + (
            f"while not pathlib.Path({str(release_path)!r}).exists(): time.sleep(0.01)"
            if release_path
            else "time.sleep(5)"
        )
    )
    return _python_command(parent)


@asynccontextmanager
async def _owned_descendant(
    pid_file: Path, release_path: Path | None = None
):
    try:
        yield
    finally:
        if release_path is not None:
            release_path.touch()
        if pid_file.exists():
            pid = int(pid_file.read_text())
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            await wait_pid_exited(pid)


async def _collect_loop(loop: AgentLoop) -> list[object]:
    return [event async for event in loop.run_turn("go", origin=MessageOrigin.USER)]


@pytest.mark.asyncio
async def test_clone_for_session_close_releases_cwd_descriptor(tmp_path: Path) -> None:
    parent = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    store = ConversationStore(tmp_path / "session")
    clones = [
        parent.clone_for_session(store),
        parent.clone_for_session(store, cwd=tmp_path),
    ]

    clone_fds = [clone._cwd_fd for clone in clones]
    assert all(fd is not None and os.fstat(fd) for fd in clone_fds)
    for clone, fd in zip(clones, clone_fds):
        await clone.close()
        assert fd is not None
        with pytest.raises(OSError) as error:
            os.fstat(fd)
        assert error.value.errno == errno.EBADF

    await parent.close()
    await parent.close()
    with pytest.raises(RuntimeError, match="closed tool registry"):
        parent.clone_for_session(store)
    store.close()


@pytest.mark.asyncio
async def test_nonpersisted_calls_do_not_retain_approval_origins(tmp_path: Path) -> None:
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    registry.register("fast", lambda arguments: "done")

    try:
        for index in range(100):
            await registry.execute(
                ToolCall(f"call-{index}", "fast", {}),
                _persist_approval=False,
            )

        assert registry._approval_origins == {}
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_lifecycle_payload_capability_does_not_depend_on_parameter_name(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    registry.register("fast", lambda arguments: "done")
    events: list[tuple[str, dict[str, object] | None]] = []

    def lifecycle(kind: str, payload: dict[str, object] | None = None) -> None:
        events.append((kind, payload))

    try:
        await registry.execute(
            ToolCall("call-1", "fast", {}),
            _lifecycle_sink=lifecycle,
            _lifecycle_payload_sink=lifecycle,
        )

        assert ("execution_start", {"approval_origin": "automatic"}) in events
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_registry_validates_arguments_before_running_handler(tmp_path: Path) -> None:
    called = False

    def handler(arguments: dict[str, object]) -> str:
        nonlocal called
        called = True
        return "ran"

    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register(
        "typed",
        handler,
        parameters={
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
            "additionalProperties": False,
        },
    )

    result = await registry.execute(ToolCall("call-1", "typed", {"count": "one"}))

    assert result["isError"] is True
    assert "invalid arguments" in result["content"][0]["text"]
    assert not called


@pytest.mark.asyncio
async def test_registry_size_errors_state_the_limit_and_the_real_size(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    registry.register(
        "sized",
        lambda arguments: "ran",
        parameters={
            "type": "object",
            "properties": {
                "summary": {"type": "string", "minLength": 2, "maxLength": 5},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 2,
                },
            },
            "additionalProperties": False,
        },
    )
    try:
        cases = {
            "long": (
                {"summary": "x" * 9},
                "arguments.summary is too long (9 > 5 characters)",
            ),
            "short": (
                {"summary": "x"},
                "arguments.summary is too short (1 < 2 characters)",
            ),
            "items": (
                {"options": ["a", "b", "c"]},
                "arguments.options has too many items (3 > 2)",
            ),
        }
        for call_id, (arguments, message) in cases.items():
            result = await registry.execute(ToolCall(call_id, "sized", arguments))
            assert result["isError"] is True
            assert result["content"][0]["text"] == f"invalid arguments: {message}"
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_registry_rejects_a_copied_context_placeholder_before_schema_checks(
    tmp_path: Path,
) -> None:
    called = False

    def handler(arguments: dict[str, object]) -> str:
        nonlocal called
        called = True
        return "ran"

    registry = ToolRegistry(
        tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty()
    )
    # an open schema: without the early check the placeholder would reach the handler
    registry.register(
        "open", handler, parameters={"type": "object"}, requires_approval=False
    )
    try:
        result = await registry.execute(
            ToolCall("copied", "open", {"eviction_receipt": {"source_seq": 649}})
        )
        text = result["content"][0]["text"]
        assert 'recall_history {"seq_start": 649, "seq_end": 649}' in text
        assert "not verified" in text
        assert result["isError"] is True
        assert result["structuredContent"]["error"]["kind"] == "invalid_arguments"
        assert not called

        # Objects with additional fields alongside `eviction_receipt` are not placeholders.
        passthrough = await registry.execute(
            ToolCall(
                "extra-field",
                "open",
                {"eviction_receipt": {"source_seq": 649}, "note": "real payload"},
            )
        )
        assert passthrough["isError"] is False
        assert called
    finally:
        await registry.close()


def test_registry_rejects_unsupported_schema_constructs(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())

    with pytest.raises(ValueError, match="unsupported schema type"):
        registry.register(
            "union",
            lambda arguments: "ran",
            parameters={"type": ["string", "null"]},
        )
    with pytest.raises(ValueError, match="unsupported schema keywords"):
        registry.register(
            "alternative",
            lambda arguments: "ran",
            parameters={
                "type": "string",
                "anyOf": [{"minLength": 2}],
            },
        )
    with pytest.raises(ValueError, match="schema must contain JSON data"):
        registry.register(
            "non-json",
            lambda arguments: "ran",
            parameters={"type": "object", "const": object()},
        )
    with pytest.raises(ValueError, match="schema must contain JSON data"):
        registry.register(
            "tuple",
            lambda arguments: "ran",
            parameters={"type": "object", "properties": {"value": {"enum": [("x",)]}}},
        )


@pytest.mark.asyncio
async def test_paths_outside_session_cwd_are_allowed(tmp_path: Path) -> None:
    outside = tmp_path.parent / "zeta-outside.txt"
    outside.write_text("outside", encoding="utf-8")
    outside_dir = tmp_path.parent / "zeta-outside-dir"
    outside_dir.mkdir()
    (outside_dir / "nested.txt").write_text("nested", encoding="utf-8")
    link = tmp_path / "outside-link"
    link.symlink_to(outside)
    dir_link = tmp_path / "outside-dir-link"
    dir_link.symlink_to(outside_dir, target_is_directory=True)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    absolute_result = await registry.execute(
        ToolCall("read-1", "read", {"path": str(outside)})
    )
    symlink_result = await registry.execute(
        ToolCall("read-2", "read", {"path": "outside-link"})
    )

    assert absolute_result["isError"] is False
    assert absolute_result["content"][0]["text"] == "outside"
    assert symlink_result["isError"] is False
    assert symlink_result["content"][0]["text"] == "outside"


@pytest.mark.asyncio
async def test_builtin_tools_read_and_exec_use_session_cwd(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "note.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    read_result = await registry.execute(
        ToolCall("read-1", "read", {"path": "nested/note.txt", "offset": 1, "limit": 1})
    )
    exec_result = await registry.execute(
        ToolCall("bash-1", "bash", {"command": "pwd"})
    )

    assert read_result["isError"] is False
    assert read_result["content"][0]["text"] == "two"
    assert exec_result["isError"] is False
    assert str(tmp_path) in exec_result["content"][0]["text"]
    assert "Timeouts are in seconds" in registry.definitions_by_name["bash"].description


@pytest.mark.asyncio
async def test_bash_captures_stdout_stderr_and_exit_code(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "bash-output",
            "bash",
            {"cmd": "printf out; printf err >&2; exit 7"},
        )
    )

    assert result["isError"] is True
    structured = result["structuredContent"]
    assert structured["stdout"] == "out"
    assert structured["stderr"] == "err"
    assert structured["exit_code"] == 7
    assert structured["cwd_after"] == str(tmp_path)
    assert structured["error"]["tool"] == "bash"
    assert structured["error"]["kind"] == "exit_nonzero"
    assert structured["error"]["hint"]
    assert "stdout:\nout\nstderr:\nerr" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_bash_stdin_is_devnull_when_parent_stdin_is_a_tty(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    saved_stdin = os.dup(0)
    master_fd, slave_fd = pty.openpty()
    try:
        os.dup2(slave_fd, 0)
        result = await registry.execute(
            ToolCall(
                "stdin",
                "bash",
                {
                    "command": (
                        "test ! -t 0 && echo not-tty; "
                        "cat >/dev/null && echo eof; "
                        "printf 'git-prompt=%s\\n' \"$GIT_TERMINAL_PROMPT\"; "
                        "if : </dev/tty 2>/dev/null; then echo tty-open; "
                        "else echo no-controlling-tty; fi"
                    ),
                    "timeout": 1,
                },
            )
        )
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)
        os.close(master_fd)
        os.close(slave_fd)
        await registry.close()

    assert result["isError"] is False
    assert result["structuredContent"]["stdout"] == (
        "not-tty\neof\ngit-prompt=0\nno-controlling-tty\n"
    )


@pytest.mark.asyncio
async def test_bash_lowers_child_priority_without_changing_parent(tmp_path: Path) -> None:
    parent_niceness = os.getpriority(os.PRIO_PROCESS, 0)
    registry = ToolRegistry(
        tmp_path, command_niceness=10, skill_catalog=SkillCatalog.empty()
    )

    result = await registry.execute(
        ToolCall("bash-niceness", "bash", {"command": _niceness_command()})
    )

    assert int(result["structuredContent"]["stdout"]) == _expected_child_niceness(parent_niceness, 10)
    assert os.getpriority(os.PRIO_PROCESS, 0) == parent_niceness


@pytest.mark.asyncio
async def test_bash_command_niceness_zero_leaves_priority_unchanged(
    tmp_path: Path,
) -> None:
    parent_niceness = os.getpriority(os.PRIO_PROCESS, 0)
    registry = ToolRegistry(
        tmp_path, command_niceness=0, skill_catalog=SkillCatalog.empty()
    )

    result = await registry.execute(
        ToolCall("bash-niceness-zero", "bash", {"command": _niceness_command()})
    )

    assert int(result["structuredContent"]["stdout"]) == parent_niceness
    assert os.getpriority(os.PRIO_PROCESS, 0) == parent_niceness


@pytest.mark.asyncio
async def test_bash_persists_cwd_across_calls(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    changed = await registry.execute(
        ToolCall("bash-cd", "bash", {"cmd": "cd /tmp"})
    )
    current = await registry.execute(ToolCall("bash-pwd", "bash", {"cmd": "pwd"}))

    assert changed["structuredContent"]["cwd_after"] == "/tmp"
    assert current["structuredContent"]["stdout"].strip() == "/tmp"
    assert registry.bash_cwd == "/tmp"


@pytest.mark.asyncio
async def test_bash_persistent_cwd_isolated_between_sessions(tmp_path: Path) -> None:
    first_store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    first_store.bind_owner_thread()
    second_store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    second_store.bind_owner_thread()
    first = ToolRegistry(tmp_path, session_store=first_store, skill_catalog=SkillCatalog.empty())
    second = ToolRegistry(tmp_path, session_store=second_store, skill_catalog=SkillCatalog.empty())
    try:
        await first.execute(ToolCall("first-cd", "bash", {"cmd": "cd /tmp"}))
        result = await second.execute(ToolCall("second-pwd", "bash", {"cmd": "pwd"}))

        assert result["structuredContent"]["stdout"].strip() == str(tmp_path)
    finally:
        await first.close()
        await second.close()
        first_store.close()
        second_store.close()


@pytest.mark.asyncio
async def test_bash_cwd_channel_rejects_user_forgery(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "bash-channel-attack",
            "bash",
            {"cmd": 'printf "/tmp\\n" > "$3"; trap - EXIT; exit 0'},
        )
    )

    assert result["isError"] or result["structuredContent"]["cwd_after"] == str(tmp_path)


@pytest.mark.asyncio
async def test_bash_failed_persistence_keeps_registry_state_on_replace_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    registry = ToolRegistry(tmp_path, session_store=store, skill_catalog=SkillCatalog.empty())
    before_state = store.state_path.read_bytes()

    def fail_replace(source: object, destination: object) -> None:
        del source, destination
        raise OSError("injected state replace failure")

    monkeypatch.setattr("zeta.core.store._store.os.replace", fail_replace)
    result = await registry.execute(
        ToolCall("bash-state-failure", "bash", {"cmd": "cd /tmp"})
    )

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["tool"] == "bash"
    assert registry.bash_cwd == str(tmp_path)
    assert store.bash_cwd == str(tmp_path)
    assert store.state_path.read_bytes() == before_state

    monkeypatch.undo()
    current = await registry.execute(ToolCall("bash-state-old", "bash", {"cmd": "pwd"}))
    assert current["structuredContent"]["stdout"].strip() == str(tmp_path)


@pytest.mark.asyncio
async def test_bash_accepts_per_call_cwd_outside_sandbox(tmp_path: Path) -> None:
    outside = tmp_path.parent
    marker = outside / f"zeta-bash-outside-{tmp_path.name}"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    try:
        result = await registry.execute(
            ToolCall(
                "bash-outside-cwd",
                "bash",
                {"cmd": f"touch {shlex.quote(str(marker))}", "cwd": str(outside)},
            )
        )

        assert result["isError"] is False
        assert result["structuredContent"]["cwd_after"] == str(outside)
        assert marker.exists()
    finally:
        if marker.exists():
            marker.unlink()


@pytest.mark.asyncio
async def test_bash_persists_cwd_after_failed_command(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    failed = await registry.execute(
        ToolCall("bash-failed-cd", "bash", {"cmd": "cd /tmp; exit 3"})
    )
    current = await registry.execute(ToolCall("bash-failed-pwd", "bash", {"cmd": "pwd"}))

    assert failed["isError"] is True
    failed_structured = failed["structuredContent"]
    assert failed_structured["stdout"] == ""
    assert failed_structured["stderr"] == ""
    assert failed_structured["exit_code"] == 3
    assert failed_structured["cwd_after"] == "/tmp"
    assert failed_structured["error"]["tool"] == "bash"
    assert failed_structured["error"]["kind"] == "exit_nonzero"
    assert current["structuredContent"]["stdout"].strip() == "/tmp"


@pytest.mark.asyncio
async def test_bash_persists_explicit_cd_from_override(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("bash-explicit-cd", "bash", {"cmd": "cd /tmp", "cwd": str(nested)})
    )
    current = await registry.execute(ToolCall("bash-explicit-pwd", "bash", {"cmd": "pwd"}))

    assert result["structuredContent"]["cwd_after"] == "/tmp"
    assert current["structuredContent"]["stdout"].strip() == "/tmp"


@pytest.mark.asyncio
async def test_bash_abort_kills_process_group_and_reaps_descendants(tmp_path: Path) -> None:
    child_pid = tmp_path / "child.pid"
    abort_signal = ToolAbortSignal()
    registry = ToolRegistry(tmp_path, abort_signal=abort_signal, skill_catalog=SkillCatalog.empty())
    async with _owned_descendant(child_pid):
        task = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "bash-abort",
                    "bash",
                    {"cmd": _descendant_command(child_pid=child_pid)},
                )
            )
        )

        child_pid_value = await read_pid_file(child_pid)
        abort_signal.abort()
        result = await asyncio.wait_for(task, 10)
        await wait_pid_exited(child_pid_value)

        assert result["isError"] is True
        assert result["content"][0]["text"] == "tool execution canceled"


@pytest.mark.asyncio
async def test_bash_task_cancellation_kills_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_pid = tmp_path / "cancel-child.pid"
    spawned = asyncio.Event()
    release_spawn = asyncio.Event()
    spawned_process: tool_spawn_module.ToolProcess | None = None
    create_subprocess_shell = bash_module.create_tool_subprocess_shell

    async def hold_spawn(*args, **kwargs):
        nonlocal spawned_process
        process = await create_subprocess_shell(*args, **kwargs)
        spawned_process = process
        spawned.set()
        await asyncio.wait_for(release_spawn.wait(), 10)
        return process

    monkeypatch.setattr(bash_module, "create_tool_subprocess_shell", hold_spawn)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    async with _owned_descendant(child_pid):
        task = asyncio.create_task(
            registry.execute(
                ToolCall("bash-cancel", "bash", {"cmd": _descendant_command(child_pid)})
            )
        )

        await asyncio.wait_for(spawned.wait(), timeout=2)
        await read_pid_file(child_pid)
        task.cancel()
        release_spawn.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)

        assert spawned_process is not None
        assert spawned_process.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.killpg(spawned_process.pid, 0)


@pytest.mark.asyncio
async def test_terminate_unregistered_drains_stdout_and_stderr() -> None:
    process = await tool_spawn_module.create_tool_subprocess_shell(
        "exec " + _python_command(
            "import os,time; os.write(1, b'ready\\n'); os.write(2, b'ready\\n'); "
            "os.write(2, b'x' * 262144); os.write(1, b'x' * 262144); time.sleep(30)"
        )
    )
    try:
        assert process.stdout is not None and process.stderr is not None
        assert await await_or_fail(process.stdout.readexactly(6), what="stdout ready") == b"ready\n"
        assert await await_or_fail(process.stderr.readexactly(6), what="stderr ready") == b"ready\n"
        await asyncio.wait_for(
            background_spawn._terminate_unregistered(process, 0.01, 2), timeout=10
        )
        assert process.returncode is not None
        assert await await_or_fail(process.stdout.read(), what="stdout drained") == b""
        assert await await_or_fail(process.stderr.read(), what="stderr drained") == b""
    finally:
        await await_or_fail(process.stop(0), what="reap the test process")


@pytest.mark.asyncio
async def test_bash_removed_start_cwd_falls_back_and_persists(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    registry.bash_cwd = str(missing)

    result = await registry.execute(ToolCall("bash-missing-cwd", "bash", {"cmd": "pwd"}))

    assert result["isError"] is False
    assert result["structuredContent"]["cwd_after"] == str(tmp_path)
    assert registry.bash_cwd == str(tmp_path)


@pytest.mark.asyncio
async def test_bash_restart_recovers_persisted_removed_cwd(tmp_path: Path) -> None:
    session_cwd = tmp_path / "session-cwd"
    persisted_cwd = tmp_path / "persisted-cwd"
    session_cwd.mkdir()
    persisted_cwd.mkdir()
    root = tmp_path / "sessions"
    store = ConversationStore(root, cwd=session_cwd)
    store.bind_owner_thread()  # production stores are bound to the loop thread
    registry = ToolRegistry(
        session_cwd, session_store=store, skill_catalog=SkillCatalog.empty()
    )
    try:
        changed = await registry.execute(
            ToolCall(
                "persist-cwd",
                "bash",
                {"command": f"cd {shlex.quote(str(persisted_cwd))}"},
            )
        )
        assert changed["isError"] is False
        session_id = store.session_id
    finally:
        await registry.close()
        store.close()

    persisted_cwd.rmdir()
    reopened = ConversationStore(root, session_id=session_id)
    reopened.bind_owner_thread()
    restarted = ToolRegistry(
        session_cwd,
        session_store=reopened,
        skill_catalog=SkillCatalog.empty(),
    )
    try:
        result = await restarted.execute(
            ToolCall("recover-persisted-cwd", "bash", {"command": "pwd"})
        )

        assert result["isError"] is False
        assert result["structuredContent"]["stdout"].strip() == str(tmp_path)
        assert restarted.bash_cwd == str(tmp_path)
        assert reopened.bash_cwd == str(tmp_path)
    finally:
        await restarted.close()
        reopened.close()


@pytest.mark.asyncio
async def test_bash_recovers_when_session_cwd_is_removed_during_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_cwd = tmp_path / "session-cwd"
    session_cwd.mkdir()
    registry = ToolRegistry(session_cwd, skill_catalog=SkillCatalog.empty())
    registry.verify_cwd_identity()
    original_open = registry._open_cwd

    def remove_then_open() -> int:
        session_cwd.rmdir()
        return original_open()

    # test-contract: seam force removal after identity verification but before fd open.
    monkeypatch.setattr(registry, "_open_cwd", remove_then_open)
    try:
        result = await registry.execute(
            ToolCall("remove-during-bind", "bash", {"command": "pwd"})
        )

        assert result["isError"] is False, result
        assert result["structuredContent"]["stdout"].strip() == str(tmp_path)
        assert registry.bash_cwd == str(tmp_path)
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_bash_cwd_override_does_not_persist_without_cd(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("bash-override", "bash", {"cmd": "pwd", "cwd": str(nested)})
    )
    current = await registry.execute(ToolCall("bash-default", "bash", {"cmd": "pwd"}))

    assert result["structuredContent"]["cwd_after"] == str(nested)
    assert current["structuredContent"]["stdout"].strip() == str(tmp_path)
    assert registry.bash_cwd == str(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"cmd": ""},
        {"cmd": 1},
        {"cmd": "pwd", "cwd": 1},
        {"cmd": "pwd", "extra": True},
    ],
)
async def test_bash_rejects_malformed_arguments(
    tmp_path: Path,
    arguments: dict[str, object],
) -> None:
    result = await ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty()).execute(
        ToolCall("bash-invalid", "bash", arguments)
    )

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["tool"] == "bash"
    assert result["structuredContent"]["error"]["kind"] in {
        "invalid_arguments",
        "error",
    }


def test_list_is_not_registered(tmp_path: Path) -> None:
    assert "list" not in ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty()).definitions_by_name


@pytest.mark.asyncio
async def test_write_creates_file_with_structured_result(tmp_path: Path) -> None:
    content = "héllo\n"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("write-new", "write", {"path": "note.txt", "content": content})
    )

    file_path = tmp_path / "note.txt"
    assert result["isError"] is False
    assert result["content"][0]["text"] == f"wrote 7 bytes to {file_path}"
    assert result["structuredContent"] == {
        "path": str(file_path),
        "bytes_written": 7,
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "was_created": True,
        "was_overwritten": False,
    }
    assert file_path.read_bytes() == content.encode("utf-8")


@pytest.mark.asyncio
async def test_write_reports_overwrite(tmp_path: Path) -> None:
    file_path = tmp_path / "note.txt"
    file_path.write_text("old", encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("write-overwrite", "write", {"path": "note.txt", "content": "new"})
    )

    assert result["isError"] is False
    assert result["structuredContent"] == {
        "path": str(file_path),
        "bytes_written": 3,
        "sha256": hashlib.sha256(b"new").hexdigest(),
        "was_created": False,
        "was_overwritten": True,
    }
    assert file_path.read_text(encoding="utf-8") == "new"


@pytest.mark.asyncio
async def test_edit_replaces_unique_string_with_structured_result(tmp_path: Path) -> None:
    file_path = tmp_path / "note.txt"
    file_path.write_text("head\nbefore: old\n", encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "edit-unique",
            "edit",
            {"path": "note.txt", "old_string": "old", "new_string": "new"},
        )
    )

    updated = b"head\nbefore: new\n"
    assert result["isError"] is False
    assert result["content"][0]["text"] == (
        f"edited {file_path}: 17 bytes → 17 bytes"
    )
    assert result["structuredContent"] == {
        "path": str(file_path),
        "bytes_before": 17,
        "bytes_after": 17,
        "sha256_after": hashlib.sha256(updated).hexdigest(),
        "start_line": 2,
    }
    assert file_path.read_bytes() == updated


@pytest.mark.asyncio
async def test_edit_batches_disjoint_matches_from_original_file(tmp_path: Path) -> None:
    file_path = tmp_path / "note.txt"
    file_path.write_text("first middle last\n", encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "edit-batch",
            "edit",
            {
                "path": "note.txt",
                "edits": [
                    {"old_string": "first", "new_string": "last"},
                    {"old_string": "last", "new_string": "end"},
                ],
            },
        )
    )

    updated = b"last middle end\n"
    assert result["isError"] is False
    assert result["content"][0]["text"] == (
        f"edited {file_path}: 18 bytes → 16 bytes (2 replacements)"
    )
    assert result["structuredContent"] == {
        "path": str(file_path),
        "bytes_before": 18,
        "bytes_after": 16,
        "sha256_after": hashlib.sha256(updated).hexdigest(),
    }
    assert file_path.read_bytes() == updated


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "edits", "message"),
    [
        (
            "alpha beta gamma",
            [
                {"old_string": "alpha", "new_string": "changed"},
                {"old_string": "missing", "new_string": "unused"},
            ],
            "edits 2: old_string not found in note.txt",
        ),
        (
            "alpha beta gamma",
            [
                {"old_string": "alpha beta", "new_string": "changed"},
                {"old_string": "beta", "new_string": "unused"},
            ],
            "edits 1 and 2 overlap in note.txt",
        ),
        (
            "alpha beta gamma",
            [
                {"old_string": "alpha", "new_string": "changed"},
                {"old_string": "alpha", "new_string": "again"},
            ],
            "edits 1 and 2 overlap in note.txt",
        ),
    ],
)
async def test_edit_batch_validates_before_writing(
    tmp_path: Path,
    content: str,
    edits: list[dict[str, str]],
    message: str,
) -> None:
    file_path = tmp_path / "note.txt"
    file_path.write_text(content, encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("edit-batch-invalid", "edit", {"path": "note.txt", "edits": edits})
    )

    assert result["isError"] is True
    assert result["content"][0]["text"].split("\n", 1)[0] == message
    assert file_path.read_text(encoding="utf-8") == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "old_string", "message"),
    [
        ("one", "missing", "old_string not found in note.txt"),
        (
            "old and old",
            "old",
            "old_string found 2 times in note.txt; must be unique",
        ),
    ],
)
async def test_edit_requires_one_match(
    tmp_path: Path,
    content: str,
    old_string: str,
    message: str,
) -> None:
    file_path = tmp_path / "note.txt"
    file_path.write_text(content, encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "edit-match-count",
            "edit",
            {"path": "note.txt", "old_string": old_string, "new_string": "new"},
        )
    )

    assert result["isError"] is True
    assert result["content"][0]["text"].split("\n", 1)[0] == message
    assert result["structuredContent"]["error"]["tool"] == "edit"
    assert file_path.read_text(encoding="utf-8") == content


@pytest.mark.asyncio
async def test_edit_rejects_overlapping_matches(tmp_path: Path) -> None:
    file_path = tmp_path / "note.txt"
    file_path.write_text("aaa", encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "edit-overlap",
            "edit",
            {"path": "note.txt", "old_string": "aa", "new_string": "X"},
        )
    )

    assert result["isError"] is True
    assert result["content"][0]["text"] == (
        "old_string found 2 times in note.txt; must be unique"
    )
    assert file_path.read_text(encoding="utf-8") == "aaa"


@pytest.mark.asyncio
async def test_edit_preserves_utf8_and_reports_byte_lengths(tmp_path: Path) -> None:
    file_path = tmp_path / "unicode.txt"
    file_path.write_text("café: 世界\n", encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "edit-unicode",
            "edit",
            {"path": "unicode.txt", "old_string": "世界", "new_string": "мир"},
        )
    )

    updated = "café: мир\n".encode()
    assert result["isError"] is False
    assert result["structuredContent"] == {
        "path": str(file_path),
        "bytes_before": len("café: 世界\n".encode()),
        "bytes_after": len(updated),
        "sha256_after": hashlib.sha256(updated).hexdigest(),
        "start_line": 1,
    }
    assert file_path.read_bytes() == updated


@pytest.mark.asyncio
async def test_edit_allows_path_outside_session_cwd(tmp_path: Path) -> None:
    session_cwd = tmp_path / "session"
    session_cwd.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("old", encoding="utf-8")
    registry = ToolRegistry(session_cwd, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "edit-outside",
            "edit",
            {"path": str(outside), "old_string": "old", "new_string": "new"},
        )
    )

    assert result["isError"] is False
    assert outside.read_text(encoding="utf-8") == "new"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "note.txt", "old_string": "old"},
        {"path": "note.txt", "new_string": "new"},
        {"path": "note.txt"},
        {"path": "note.txt", "edits": []},
        {"path": "note.txt", "edits": [{"old_string": "old"}]},
        {"path": "note.txt", "edits": [{"old_string": "", "new_string": "new"}]},
        {
            "path": "note.txt",
            "old_string": "old",
            "new_string": "new",
            "edits": [{"old_string": "old", "new_string": "new"}],
        },
        {
            "path": "note.txt",
            "old_string": "old",
            "new_string": "new",
            "extra": True,
        },
        {"path": "note.txt", "old_string": 1, "new_string": "new"},
    ],
)
async def test_registry_rejects_malformed_edit_arguments(
    tmp_path: Path,
    arguments: dict[str, object],
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(ToolCall("edit-invalid", "edit", arguments))

    assert result["isError"] is True
    assert "invalid arguments" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_write_getpath_failure_does_not_truncate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "getpath-failure.txt"
    target.write_text("original", encoding="utf-8")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    def fail_getpath(file_descriptor: int) -> str:
        raise OSError("injected F_GETPATH failure")

    monkeypatch.setattr(write_module, "_path_from_fd", fail_getpath)
    result = await registry.execute(
        ToolCall("write-getpath-failure", "write", {"path": target.name, "content": "new"})
    )

    assert result["isError"] is True
    assert target.read_text(encoding="utf-8") == "original"


@pytest.mark.asyncio
async def test_write_fdopen_failure_closes_raw_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "fdopen-failure.txt"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    raw_fds: list[int] = []

    def fail_fdopen(file_descriptor: int, mode: str, *, closefd: bool = True) -> object:
        assert closefd is False
        raw_fds.append(file_descriptor)
        raise OSError("injected fdopen failure")

    monkeypatch.setattr(write_module.os, "fdopen", fail_fdopen)
    result = await registry.execute(
        ToolCall("write-fdopen-failure", "write", {"path": target.name, "content": "x"})
    )

    assert result["isError"] is True
    assert len(raw_fds) == 1
    with pytest.raises(OSError) as error:
        fcntl.fcntl(raw_fds[0], fcntl.F_GETFD)
    assert error.value.errno == errno.EBADF


@pytest.mark.asyncio
async def test_write_rejects_missing_parent_by_default(tmp_path: Path) -> None:
    target = tmp_path / "missing" / "note.txt"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("write-missing-parent", "write", {"path": str(target), "content": "x"})
    )

    assert result["isError"] is True
    assert str(target.parent) in result["content"][0]["text"]
    assert not target.parent.exists()
    assert not target.exists()


@pytest.mark.asyncio
async def test_write_can_create_missing_parents(tmp_path: Path) -> None:
    target = tmp_path / "missing" / "note.txt"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "write-create-parent",
            "write",
            {"path": str(target), "content": "x", "create_parents": True},
        )
    )

    assert result["isError"] is False
    assert result["structuredContent"] == {
        "path": str(target),
        "bytes_written": 1,
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "was_created": True,
        "was_overwritten": False,
    }
    assert target.read_text(encoding="utf-8") == "x"
    assert target.parent.is_dir()


@pytest.mark.asyncio
async def test_write_race_reports_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "raced.txt"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    original_link = write_module.os.link

    def racing_link(
        source: object,
        destination: object,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        if destination == "raced.txt" and dst_dir_fd is not None:
            creator = threading.Thread(
                target=lambda: target.write_bytes(b"concurrent")
            )
            creator.start()
            creator.join()
        original_link(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    monkeypatch.setattr(write_module.os, "link", racing_link)
    result = await registry.execute(
        ToolCall("write-race", "write", {"path": "raced.txt", "content": "x"})
    )

    assert result["isError"] is False
    assert result["structuredContent"] == {
        "path": str(target),
        "bytes_written": 1,
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "was_created": False,
        "was_overwritten": True,
    }
    assert target.read_bytes() == b"x"


@pytest.mark.asyncio
async def test_write_overwrite_symlink_race_stays_in_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "target"
    target.write_bytes(b"inside")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    stop = threading.Event()

    def swap_target() -> None:
        while not stop.is_set():
            try:
                target.unlink()
            except (FileNotFoundError, IsADirectoryError, PermissionError):
                pass
            try:
                target.symlink_to(outside)
            except FileExistsError:
                pass

    swapper = threading.Thread(target=swap_target)
    swapper.start()
    try:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        for index in range(50):
            result = await registry.execute(
                ToolCall(
                    f"write-overwrite-race-{index}",
                    "write",
                    {"path": "sandbox/target", "content": "x"},
                )
            )
            if not result["isError"]:
                assert result["structuredContent"]["path"] == str(target)
            assert outside.read_bytes() == b"outside"
    finally:
        stop.set()
        swapper.join()
        if target.is_symlink():
            target.unlink()
        if not target.exists():
            target.write_bytes(b"inside")


def test_deleted_marker_stripped_only_for_unlinked_descriptors() -> None:
    """procfs marks unlinked fds; a real file may still be named that way."""

    assert (
        sandbox_module._without_deleted_marker("/s/target (deleted)", unlinked=True)
        == "/s/target"
    )
    assert (
        sandbox_module._without_deleted_marker("/s/target", unlinked=True)
        == "/s/target"
    )
    # A file genuinely named "report (deleted)" keeps its name while linked.
    assert (
        sandbox_module._without_deleted_marker("/s/report (deleted)", unlinked=False)
        == "/s/report (deleted)"
    )
    assert (
        sandbox_module._without_deleted_marker("/s/report", unlinked=False)
        == "/s/report"
    )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the procfs (deleted) marker is Linux-only",
)
def test_path_from_fd_reports_bare_path_for_unlinked_file(tmp_path: Path) -> None:
    """Linux procfs must report the same bare path macOS F_GETPATH reports."""

    target = tmp_path / "target"
    target.write_bytes(b"inside")
    file_descriptor = os.open(target, os.O_RDONLY)
    try:
        assert sandbox_module._path_from_fd(file_descriptor) == str(target)
        target.unlink()
        assert os.fstat(file_descriptor).st_nlink == 0
        assert sandbox_module._path_from_fd(file_descriptor) == str(target)
    finally:
        os.close(file_descriptor)


@pytest.mark.asyncio
async def test_write_create_parents_symlink_race_stays_in_sandbox(
    tmp_path: Path,
) -> None:
    sandbox = tmp_path / "sandbox"
    intermediate = sandbox / "a" / "b"
    intermediate.mkdir(parents=True)
    outside = tmp_path / "outside"
    (outside / "c").mkdir(parents=True)
    outside_target = outside / "c" / "target"
    outside_target.write_bytes(b"outside")
    stop = threading.Event()

    def swap_intermediate() -> None:
        while not stop.is_set():
            shutil.rmtree(intermediate, ignore_errors=True)
            try:
                intermediate.symlink_to(outside, target_is_directory=True)
            except FileExistsError:
                pass
            try:
                intermediate.unlink()
            except (FileNotFoundError, IsADirectoryError, PermissionError):
                pass
            try:
                intermediate.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    swapper = threading.Thread(target=swap_intermediate)
    swapper.start()
    try:
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        for index in range(50):
            result = await registry.execute(
                ToolCall(
                    f"write-create-parents-race-{index}",
                    "write",
                    {
                        "path": "sandbox/a/b/c/target",
                        "content": "x",
                        "create_parents": True,
                    },
                )
            )
            if not result["isError"]:
                assert Path(result["structuredContent"]["path"]).is_relative_to(
                    sandbox
                )
            assert outside_target.read_bytes() == b"outside"
    finally:
        stop.set()
        swapper.join()


@pytest.mark.asyncio
async def test_file_tools_leave_target_descriptor_owned_by_open_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_fdopen = os.fdopen
    observed: list[str] = []

    def tracked_fdopen(fd: int, mode: str = "r", *args: object, **kwargs: object):
        if mode in {"wb", "rb", "r+b"}:
            assert kwargs.get("closefd") is False
            observed.append(mode)
        return original_fdopen(fd, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", tracked_fdopen)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    try:
        for call in (
            ToolCall("write", "write", {"path": "note.txt", "content": "before"}),
            ToolCall("read", "read", {"path": "note.txt"}),
            ToolCall(
                "edit",
                "edit",
                {"path": "note.txt", "old_string": "before", "new_string": "after"},
            ),
        ):
            result = await registry.execute(call)
            assert not result["isError"], result
        assert observed == ["wb", "rb", "rb", "wb", "rb"]
        assert (tmp_path / "note.txt").read_text() == "after"
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_write_allows_path_outside_session_cwd(tmp_path: Path) -> None:
    session_cwd = tmp_path / "session"
    session_cwd.mkdir()
    outside = tmp_path / "outside.txt"
    registry = ToolRegistry(session_cwd, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("write-outside", "write", {"path": str(outside), "content": "x"})
    )

    assert result["isError"] is False
    assert outside.read_text(encoding="utf-8") == "x"


@pytest.mark.asyncio
async def test_write_rejects_replaced_session_cwd(tmp_path: Path) -> None:
    session_cwd = tmp_path / "session"
    session_cwd.mkdir()
    attack = tmp_path / "attack"
    attack.mkdir()
    registry = ToolRegistry(session_cwd, skill_catalog=SkillCatalog.empty())

    os.rename(session_cwd, tmp_path / "session-original")
    session_cwd.symlink_to(attack, target_is_directory=True)
    result = await registry.execute(
        ToolCall(
            "write-replaced-cwd",
            "write",
            {
                "path": "sandbox/file.txt",
                "content": "x",
                "create_parents": True,
            },
        )
    )

    assert result["isError"] is True
    assert "session cwd was replaced" in result["content"][0]["text"]
    assert not (attack / "sandbox" / "file.txt").exists()


@pytest.mark.asyncio
async def test_write_rejects_replaced_session_cwd_identity(tmp_path: Path) -> None:
    session_cwd = tmp_path / "session"
    session_cwd.mkdir()
    registry = ToolRegistry(session_cwd, skill_catalog=SkillCatalog.empty())

    os.rename(session_cwd, tmp_path / "session-original")
    session_cwd.mkdir()
    result = await registry.execute(
        ToolCall(
            "write-replaced-cwd-identity",
            "write",
            {
                "path": "sandbox/file.txt",
                "content": "x",
                "create_parents": True,
            },
        )
    )

    assert result["isError"] is True
    assert "session cwd was replaced" in result["content"][0]["text"]
    assert not (session_cwd / "sandbox" / "file.txt").exists()


@pytest.mark.asyncio
async def test_write_rejects_invalid_utf8_content_before_writing(
    tmp_path: Path,
) -> None:
    target = tmp_path / "invalid.txt"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall(
            "write-invalid-utf8", "write", {"path": str(target), "content": "\ud800"}
        )
    )

    assert result["isError"] is True
    assert "valid UTF-8" in result["content"][0]["text"]
    assert not target.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "note.txt"},
        {"path": "note.txt", "content": "x", "create_parents": "yes"},
        {"path": "note.txt", "content": "x", "extra": True},
    ],
)
async def test_registry_rejects_malformed_write_arguments(
    tmp_path: Path,
    arguments: dict[str, object],
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(ToolCall("write-invalid", "write", arguments))

    assert result["isError"] is True
    assert "invalid arguments" in result["content"][0]["text"]


BASH_MAX_OUTPUT_BYTES = 1_048_576


@pytest.mark.asyncio
async def test_bash_accepts_host_cap_without_preallocating_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures = []
    real_capture = bash_module._OutputCapture

    class TrackingCapture(real_capture):
        def __init__(self, limit: int, save_limit: int) -> None:
            super().__init__(limit, save_limit)
            captures.append(self)

    monkeypatch.setattr(bash_module, "_OutputCapture", TrackingCapture)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall(
            "bash-at-host-cap",
            "bash",
            {"command": "printf x", "max_output": BASH_MAX_OUTPUT_BYTES},
        )
    )

    assert result["isError"] is False
    assert result["structuredContent"]["stdout"] == "x"
    assert [capture.limit for capture in captures] == [
        BASH_MAX_OUTPUT_BYTES,
        BASH_MAX_OUTPUT_BYTES,
    ]
    assert [len(capture.data) for capture in captures] == [1, 0]
    schema = registry.definitions_by_name["bash"].parameters
    assert schema["properties"]["max_output"].get("maximum") == BASH_MAX_OUTPUT_BYTES


@pytest.mark.asyncio
async def test_bash_rejects_max_output_above_host_cap_before_spawn_or_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "spawned"
    captures = []
    real_capture = bash_module._OutputCapture

    class TrackingCapture(real_capture):
        def __init__(self, limit: int, save_limit: int) -> None:
            super().__init__(limit, save_limit)
            captures.append(self)

    monkeypatch.setattr(bash_module, "_OutputCapture", TrackingCapture)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall(
            "bash-above-host-cap",
            "bash",
            {
                "command": _python_command(
                    f"from pathlib import Path; Path({str(marker)!r}).touch()"
                ),
                "max_output": BASH_MAX_OUTPUT_BYTES + 1,
            },
        )
    )

    assert result["isError"] is True
    assert result["content"][0]["text"] == (
        "invalid arguments: arguments.max_output is above the maximum"
    )
    with pytest.raises(
        ValueError,
        match=f"max_output must be an integer from 1 to {BASH_MAX_OUTPUT_BYTES}",
    ):
        await bash_module._bash(
            registry,
            {
                "command": _python_command(
                    f"from pathlib import Path; Path({str(marker)!r}).touch()"
                ),
                "max_output": BASH_MAX_OUTPUT_BYTES + 1,
            },
            registry.abort_signal,
        )
    assert captures == []


@pytest.mark.asyncio
async def test_repeated_rejected_bash_output_limits_retain_no_captures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "spawned"
    captures = []
    real_capture = bash_module._OutputCapture

    class TrackingCapture(real_capture):
        def __init__(self, limit: int, save_limit: int) -> None:
            super().__init__(limit, save_limit)
            captures.append(self)

    monkeypatch.setattr(bash_module, "_OutputCapture", TrackingCapture)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    for call_number in range(20):
        result = await registry.execute(
            ToolCall(
                f"bash-above-host-cap-{call_number}",
                "bash",
                {
                    "command": _python_command(
                        f"from pathlib import Path; Path({str(marker)!r}).touch()"
                    ),
                    "max_output": BASH_MAX_OUTPUT_BYTES + 1,
                },
            )
        )
        assert result["isError"] is True

    assert captures == []


def test_bash_schema_advertises_max_output_host_cap(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    schema = registry.definitions_by_name["bash"].parameters

    assert schema["properties"]["max_output"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": BASH_MAX_OUTPUT_BYTES,
        "description": "Maximum retained output per stream in bytes, up to 1 MiB.",
    }


@pytest.mark.asyncio
async def test_bash_retains_only_bounded_output_from_large_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures = []
    real_capture = bash_module._OutputCapture

    class TrackingCapture(real_capture):
        def __init__(self, limit: int, save_limit: int) -> None:
            super().__init__(limit, save_limit)
            captures.append(self)

    monkeypatch.setattr(bash_module, "_OutputCapture", TrackingCapture)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall(
            "bash-large",
            "bash",
            {
                "command": _python_command(
                    "import sys; sys.stdout.write('x' * 2000000)"
                ),
                "max_output": 64,
            },
        )
    )

    assert result["isError"] is False
    assert len(result["structuredContent"]["stdout"].encode()) == 64
    assert result["content"][0]["text"].startswith("stdout:\n")
    assert len(result["content"][0]["text"].encode()) == 64
    assert result["content"][0]["truncated"] is True
    assert len(captures) == 2
    assert all(len(capture.data) <= 64 for capture in captures)
    assert sum(len(capture.data) for capture in captures) <= 128


@pytest.mark.asyncio
async def test_bash_full_size_is_stable_for_capped_utf8_output(tmp_path: Path) -> None:
    command = _python_command("import sys; sys.stdout.write('é')")
    uncapped = await ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty()).execute(
        ToolCall("bash-utf8-full", "bash", {"command": command})
    )
    capped = await ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty()).execute(
        ToolCall(
            "bash-utf8-capped",
            "bash",
            {"command": command, "max_output": 1},
        )
    )

    uncapped_block = uncapped["content"][0]
    capped_block = capped["content"][0]
    assert uncapped_block["full_size"] == capped_block["full_size"]
    assert uncapped_block["full_size"] == len(uncapped_block["text"].encode("utf-8"))


@pytest.mark.asyncio
async def test_registry_preserves_terminal_agent_receipt_floor(tmp_path: Path) -> None:
    receipt = build_agent_receipt(
        "completed",
        "x" * 5_000,
        {
            "turns_used": 1,
            "elapsed": 0.5,
            "tool_calls": 0,
            "error": False,
            "canceled": False,
        },
        structured_content={"turns_used": 1, "child_session_path": "/child"},
        tool_call_id="agent-small-limit",
        max_bytes=64,
    )
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        max_output_chars=64,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register(
        "agent",
        lambda arguments: receipt,
        requires_approval=False,
    )

    result = await registry.execute(ToolCall("agent-small-limit", "agent", {}))

    text = result["content"][0]["text"]
    assert text.endswith(
        "1 turn · 0.5s · 0 tool calls · error=false · canceled=false"
    )
    assert receipt_message_size(result, "agent-small-limit") <= 1_000


@pytest.mark.asyncio
async def test_registry_keeps_small_limit_for_non_agent_tool(tmp_path: Path) -> None:
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        max_output_chars=64,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register(
        "ordinary",
        lambda arguments: "x" * 1_000,
        requires_approval=False,
    )

    result = await registry.execute(ToolCall("ordinary-small-limit", "ordinary", {}))

    assert len(result["content"][0]["text"]) == 64
    assert result["content"][0]["truncated"] is True


@pytest.mark.asyncio
async def test_read_retains_only_bounded_output_from_large_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures = []
    real_capture = read_module._BoundedText

    class TrackingCapture(real_capture):
        def __init__(self, limit: int) -> None:
            super().__init__(limit)
            captures.append(self)

    monkeypatch.setattr(read_module, "_BoundedText", TrackingCapture)
    (tmp_path / "large.txt").write_text("x\n" * 1_000_000, encoding="utf-8")
    real_fdopen = read_module.os.fdopen
    open_count = 0

    def tracking_fdopen(
        file_descriptor: int,
        mode: str,
        *args: object,
        **kwargs: object,
    ) -> object:
        nonlocal open_count
        open_count += 1
        return real_fdopen(file_descriptor, mode, *args, **kwargs)

    monkeypatch.setattr(read_module.os, "fdopen", tracking_fdopen)
    registry = ToolRegistry(tmp_path, max_output_chars=64, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("read-large", "read", {"path": "large.txt"})
    )

    assert result["isError"] is False
    assert len(result["content"][0]["text"]) == 64
    assert result["content"][0]["truncated"] is True
    assert len(captures) == 1
    assert captures[0].retained_chars <= 64
    assert open_count == 1


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_read_abort_returns_canceled_result_during_scan(tmp_path: Path) -> None:
    (tmp_path / "large.txt").write_text("x\n" * 1_000_000, encoding="utf-8")
    abort_signal = ToolAbortSignal()
    registry = ToolRegistry(
        tmp_path,
        abort_signal=abort_signal,
        max_output_chars=3_000_000,
skill_catalog=SkillCatalog.empty(),
    )

    async def abort_soon() -> None:
        await asyncio.sleep(0)
        abort_signal.abort()

    abort_task = asyncio.create_task(abort_soon())
    result = await registry.execute(ToolCall("read-abort", "read", {"path": "large.txt"}))
    await await_or_fail(abort_task, what="read abort task")

    assert result["isError"] is True
    assert result["content"][0]["text"] == "tool execution canceled"


@pytest.mark.asyncio
async def test_bash_timeout_kills_and_reaps_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_pid = tmp_path / "timeout-child.pid"
    release_path = tmp_path / "timeout-release"
    timeout_ready = asyncio.Event()
    timeout_fired = asyncio.Event()
    real_sleep = asyncio.sleep

    async def wait_for_readiness(delay: float) -> None:
        if delay == 0.5:
            await asyncio.wait_for(timeout_ready.wait(), 10)
            timeout_fired.set()
            return
        await real_sleep(delay)

    monkeypatch.setattr(bash_module.asyncio, "sleep", wait_for_readiness)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    async with _owned_descendant(child_pid, release_path):
        execution = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "bash-timeout",
                    "bash",
                    {
                        "command": _descendant_command(
                            child_pid=child_pid, release_path=release_path
                        ),
                        "timeout": 0.5,
                    },
                )
            )
        )
        child_pid_value = await read_pid_file(child_pid)
        timeout_ready.set()
        await await_or_fail(timeout_fired.wait(), what="bash timeout awaitable")
        done, _ = await asyncio.wait({execution}, timeout=10)
        if not done:
            release_path.touch()
            result = await await_or_fail(
                execution, what="bash execution after timeout fallback release"
            )
        else:
            result = execution.result()

        assert result["isError"] is True, (
            "bash did not return a timeout result after its timeout fired"
        )
        try:
            await wait_pid_exited(child_pid_value)
        except AssertionError as error:
            raise AssertionError(
                "bash timeout did not terminate the descendant process"
            ) from error

        assert "timed out after" in result["content"][0]["text"]
        assert result["structuredContent"]["timed_out"] is True
        assert result["structuredContent"]["error"]["tool"] == "bash"
        assert result["structuredContent"]["error"]["kind"] == "timeout"



@pytest.mark.asyncio
async def test_bash_timeout_starts_after_launcher_is_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher_ready = tmp_path / "launcher-ready"
    real_release = tool_spawn_module._release

    async def mark_release(*, process) -> None:
        launcher_ready.touch()
        await real_release(process=process)

    # test-contract: seam the command's release is recorded by this test
    monkeypatch.setattr(tool_spawn_module, "_release", mark_release)
    timeout_started = asyncio.Event()
    release_timeout = asyncio.Event()
    timeout_started_early = False
    real_sleep = asyncio.sleep

    async def controlled_sleep(delay: float) -> None:
        nonlocal timeout_started_early
        if delay == 0.5:
            timeout_started_early = not launcher_ready.exists()
            timeout_started.set()
            await asyncio.wait_for(release_timeout.wait(), 10)
            return
        await real_sleep(delay)

    monkeypatch.setattr(bash_module.asyncio, "sleep", controlled_sleep)
    command = _python_command("import time; time.sleep(30)")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    execution = asyncio.create_task(
        registry.execute(
            ToolCall(
                "bash-launcher-timeout",
                "bash",
                {"command": command, "timeout": 0.5},
            )
        )
    )

    await asyncio.wait_for(timeout_started.wait(), 10)
    assert launcher_ready.exists()
    # test-contract: seam injected timeout awaitable records ordering
    assert not timeout_started_early
    release_timeout.set()
    result = await asyncio.wait_for(execution, 10)

    assert result["isError"] is True
    assert result["structuredContent"]["timed_out"] is True


@pytest.mark.asyncio
async def test_bash_timeout_stops_for_grandchild_holding_stdout_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "timeout-grandchild.pid"
    child = (
        "import os,pathlib,time; "
        f"pathlib.Path({str(pid_file)!r}).write_text("
        "f'{os.getpid()} {os.getpgid(0)}'); time.sleep(30)"
    )
    parent = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(30)"
    )
    original_spawn = bash_module.create_tool_subprocess_shell

    async def spawn_after_grandchild_started(*args, **kwargs):
        process = await original_spawn(*args, **kwargs)
        await read_pid_file(pid_file)
        return process

    monkeypatch.setattr(
        bash_module, "create_tool_subprocess_shell", spawn_after_grandchild_started
    )
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await asyncio.wait_for(
        registry.execute(
            ToolCall(
                "bash-grandchild-timeout",
                "bash",
                {"command": _python_command(parent), "timeout": 0.2},
            )
        ),
        timeout=10,
    )

    assert result["isError"] is True
    assert "[timed out after 0.2s; process group killed]" in result["content"][0]["text"]
    assert result["structuredContent"]["timed_out"] is True
    child_pid, _ = (int(value) for value in pid_file.read_text().split())
    await asyncio.wait_for(wait_pid_exited(child_pid), 10)


@pytest.mark.asyncio
async def test_bash_timeout_returns_partial_stream_output(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall(
            "bash-partial-timeout",
            "bash",
            {
                "command": "printf 'before\\n'; exec sleep 30",
                "timeout": 2.0,
            },
        )
    )

    assert result["isError"] is True
    assert result["structuredContent"]["stdout"] == "before\n"
    assert "before\n" in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_bash_combined_output_cap_applies_to_both_streams(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall(
            "bash-combined-cap",
            "bash",
            {
                "command": _python_command(
                    "import sys; sys.stdout.write('out'); sys.stderr.write('err')"
                ),
                "max_output": 5,
            },
        )
    )

    content = result["content"][0]
    assert result["isError"] is False
    assert len(content["text"].encode()) <= 5
    assert content["truncated"] is True
    assert content["full_size"] == len(b"stdout:\nout\nstderr:\nerr")


@pytest.mark.asyncio
@pytest.mark.parametrize("max_output", [1, 8, 40])
async def test_bash_timeout_marker_is_not_output_capped(
    tmp_path: Path,
    max_output: int,
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall(
            "bash-timeout-marker",
            "bash",
            {
                "command": _python_command(
                    "import sys,time; "
                    "print('before', flush=True); "
                    "print('error', file=sys.stderr, flush=True); "
                    "time.sleep(30)"
                ),
                "timeout": 0.05,
                "max_output": max_output,
            },
        )
    )

    marker = "[timed out after 0.05s; process group killed]"
    text = result["content"][0]["text"]
    assert result["isError"] is True
    assert text.startswith(marker + "\n")
    # the hint line (F066) follows the capped output and is not counted
    hint = "\nhint: pass a larger `timeout` (max 3600) or use run_background"
    assert text.endswith(hint)
    capped = text.removesuffix(hint)
    assert len(capped.encode()) <= len(marker.encode()) + 1 + max_output
    assert result["structuredContent"]["timed_out"] is True


@pytest.mark.asyncio
async def test_bash_fast_command_is_not_marked_timed_out(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall("bash-fast", "bash", {"command": "printf fast", "timeout": 1.0})
    )

    assert result["isError"] is False
    assert result["structuredContent"]["stdout"] == "fast"
    assert "timed out" not in result["content"][0]["text"]


@pytest.mark.asyncio
async def test_bash_cancellation_kills_and_reaps_descendants(tmp_path: Path) -> None:
    child_pid = tmp_path / "cancel-child.pid"
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    async with _owned_descendant(child_pid):
        task = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "bash-cancel",
                    "bash",
                    {"command": _descendant_command(child_pid=child_pid), "timeout": 5},
                )
            )
        )
        # The pid file is written by the descendant itself, so this is real process readiness.
        await read_pid_file(child_pid)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        child_pid_value = await read_pid_file(child_pid)
        await wait_pid_exited(child_pid_value)



@pytest.mark.asyncio
async def test_bash_abort_kills_process_group_and_returns_canceled_result(
    tmp_path: Path,
) -> None:
    child_pid = tmp_path / "abort-child.pid"
    abort_signal = ToolAbortSignal()
    registry = ToolRegistry(tmp_path, abort_signal=abort_signal, skill_catalog=SkillCatalog.empty())
    async with _owned_descendant(child_pid):
        task = asyncio.create_task(
            registry.execute(
                ToolCall(
                    "bash-abort",
                    "bash",
                    {"command": _descendant_command(child_pid=child_pid), "timeout": 5},
                )
            )
        )
        await read_pid_file(child_pid)
        abort_signal.abort()

        result = await asyncio.wait_for(task, timeout=10)
        child_pid_value = await read_pid_file(child_pid)
        await wait_pid_exited(child_pid_value)

        assert result["isError"] is True
        assert result["content"][0]["text"] == "tool execution canceled"


@pytest.mark.asyncio
async def test_bash_output_cap_includes_final_content_boundary(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("bash-cap", "bash", {"command": "printf 1234567890", "max_output": 5})
    )

    assert result["isError"] is False
    assert result["structuredContent"]["stdout"] == "12345"
    assert len(result["content"][0]["text"].encode()) == 5
    assert result["content"][0]["truncated"] is True


@pytest.mark.asyncio
async def test_exec_abort_wins_when_completion_and_abort_are_ready_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    abort_signal = ToolAbortSignal()
    registry = ToolRegistry(tmp_path, abort_signal=abort_signal, skill_catalog=SkillCatalog.empty())
    real_wait = bash_module.asyncio.wait

    async def forced_tie(tasks, *, return_when, **kwargs):
        # bash_module.asyncio is the shared module: the handler owner's own wait
        # (it passes timeout=, bash does not) must stay real.
        if kwargs:
            return await real_wait(tasks, return_when=return_when, **kwargs)
        await asyncio.sleep(0.1)
        abort_signal.abort()
        await asyncio.sleep(0)
        task_set = set(tasks)
        done = {task for task in task_set if task.done()}
        if len(done) < 2:
            return await real_wait(task_set, return_when=return_when)
        return done, task_set - done

    monkeypatch.setattr(bash_module.asyncio, "wait", forced_tie)
    result = await registry.execute(
        ToolCall(
            "bash-race",
            "bash",
            {"command": _python_command("import time; time.sleep(0.01)")},
        )
    )

    assert result["isError"] is True
    assert result["content"][0]["text"] == "tool execution canceled"


@pytest.mark.asyncio
async def test_argument_finiteness_covers_undeclared_and_default_fields(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register(
        "permissive",
        lambda arguments: "ran",
        parameters={"type": "object"},
    )
    registry.register("default", lambda arguments: "ran")

    undeclared = await registry.execute(
        ToolCall("undeclared", "permissive", {"extra": math.nan})
    )
    default = await registry.execute(
        ToolCall("default", "default", {"extra": math.inf})
    )

    assert undeclared["isError"] is True
    assert default["isError"] is True


@pytest.mark.asyncio
async def test_registered_schema_copies_cannot_disable_validation(tmp_path: Path) -> None:
    called = False

    def handler(arguments: dict[str, object]) -> str:
        nonlocal called
        called = True
        return "ran"

    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    definition = registry.register(
        "typed",
        handler,
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )
    definition.parameters.clear()
    registry.definitions_by_name["typed"].parameters["properties"].clear()
    registry.schemas[0]["parameters"]["properties"].clear()

    result = await registry.execute(ToolCall("typed", "typed", {}))

    assert result["isError"] is True
    assert "required" in result["content"][0]["text"]
    assert not called


@pytest.mark.asyncio
async def test_numeric_validation_rejects_nonfinite_and_bool_enum_values(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register(
        "number",
        lambda arguments: "number",
        parameters={
            "type": "object",
            "properties": {
                "value": {"type": "number", "minimum": 0, "maximum": 10}
            },
        },
    )
    registry.register(
        "enum",
        lambda arguments: "enum",
        parameters={
            "type": "object",
            "properties": {"value": {"enum": [0, 1]}},
        },
    )

    nan_result = await registry.execute(
        ToolCall("nan", "number", {"value": math.nan})
    )
    bool_result = await registry.execute(
        ToolCall("bool", "enum", {"value": True})
    )
    int_result = await registry.execute(
        ToolCall("int", "enum", {"value": 1})
    )
    assert nan_result["isError"] is True
    assert bool_result["isError"] is True
    assert int_result["content"][0]["text"] == "enum"




@pytest.mark.asyncio
async def test_abort_signal_stays_set_for_an_active_handler(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    started = asyncio.Event()
    observed: list[bool] = []

    async def handler(
        arguments: dict[str, object],
        abort_signal: ToolAbortSignal,
    ) -> str:
        del arguments
        started.set()
        await abort_signal.wait()
        observed.append(abort_signal.is_set())
        await asyncio.sleep(0)
        observed.append(abort_signal.is_set())
        return "canceled"

    registry.register("wait", handler)
    task = asyncio.create_task(registry.execute(ToolCall("active", "wait", {})))
    await asyncio.wait_for(started.wait(), timeout=1)

    registry.abort()

    assert await asyncio.wait_for(task, timeout=1) == {
        "content": [
            {
                "type": "text",
                "text": "canceled",
                "truncated": False,
                "full_size": 8,
            }
        ],
        "isError": False,
        "structuredContent": None,
    }
    assert observed == [True, True]








@pytest.mark.asyncio
async def test_pre_execution_hook_can_allow_and_deny(tmp_path: Path) -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def hook(name: str, arguments: dict[str, object]) -> bool:
        seen.append((name, arguments))
        return arguments.get("allow") is True

    registry = ToolRegistry(tmp_path, pre_execute_hook=hook, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register(
        "gated",
        lambda arguments: "allowed",
        parameters={
            "type": "object",
            "properties": {"allow": {"type": "boolean"}},
            "required": ["allow"],
        },
    )

    allowed = await registry.execute(ToolCall("call-1", "gated", {"allow": True}))
    denied = await registry.execute(ToolCall("call-2", "gated", {"allow": False}))

    assert allowed["isError"] is False
    assert allowed["content"][0]["text"] == "allowed"
    assert denied["isError"] is True
    assert denied["content"][0]["text"] == "tool execution denied by hook"
    assert seen == [("gated", {"allow": True}), ("gated", {"allow": False})]


@pytest.mark.asyncio
async def test_agent_loop_executes_tool_calls_through_registry(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("from registry", encoding="utf-8")
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("call-1", "read", {"path": "note.txt"})]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    events = [
        event
        async for event in AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty()).run_turn("read it", origin=MessageOrigin.USER)
    ]

    result_message = branch_messages(store)[2]
    assert result_message.role is MessageRole.TOOL_RESULT
    assert result_message.tool_result is not None
    assert result_message.tool_result.content == "from registry"
    assert events[-1].type.value == "agent_end"
    assert any(schema["name"] == "read" for schema in backend.calls[0][1])


@pytest.mark.asyncio
async def test_agent_loop_mapping_tools_still_validate_through_registry(
    tmp_path: Path,
) -> None:
    called = False

    def typed(arguments: dict[str, object]) -> str:
        nonlocal called
        called = True
        return "ran"

    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("call-1", "typed", {"count": "bad"})]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    schema = {
        "name": "typed",
        "parameters": {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        },
    }

    [
        event
        async for event in AgentLoop(
            backend,
            store,
            tools={"typed": typed},
            tool_schemas=[schema],
skill_catalog=SkillCatalog.empty(),
        ).run_turn("go", origin=MessageOrigin.USER)
    ]

    result = branch_messages(store)[2].tool_result
    assert result is not None and result.is_error
    assert "invalid arguments" in result.content
    assert not called


@pytest.mark.asyncio
async def test_agent_loop_mapping_tools_do_not_expose_builtins(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall("call-1", "bash", {"command": "printf unsafe"})
                ]
            ),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)

    await _collect_loop(
        AgentLoop(
            backend,
            store,
            tools={"safe_only": lambda arguments: "safe"},
            tool_schemas=[{"name": "safe_only"}],
skill_catalog=SkillCatalog.empty(),
        )
    )

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result.content == "unknown tool: bash"
    assert result.is_error


@pytest.mark.asyncio
async def test_agent_loop_keeps_boundary_abort_for_pending_tools(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(tool_calls=[ToolCall("call-1", "step", {})]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty())
    registry.register("step", lambda arguments: "ran")
    aborted = False

    async for event in AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty()).run_turn("go", origin=MessageOrigin.USER):
        if event.type is StreamEventType.MESSAGE_END and not aborted:
            registry.abort()
            aborted = True

    result = branch_messages(store)[2].tool_result
    assert result is not None
    assert result == ToolResult("call-1", "tool execution canceled", True)


@pytest.mark.asyncio
async def test_agent_loop_refreshes_abort_signal_each_turn(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall("call-1", "step", {"value": "abort"}),
                    ToolCall("call-2", "step", {"value": "canceled"}),
                ]
            ),
            ScriptedTurn(tool_calls=[ToolCall("call-3", "step", {"value": "next"})]),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)

    async def step(
        arguments: dict[str, str],
        abort_signal: ToolAbortSignal,
    ) -> str:
        if arguments["value"] == "abort":
            abort_signal.abort()
        return arguments["value"]

    await _collect_loop(
        AgentLoop(backend, store, tools={"step": step}, skill_catalog=SkillCatalog.empty())
    )

    results = [message.tool_result for message in branch_messages(store) if message.tool_result]
    assert [result.content for result in results] == [
        "abort",
        "tool execution canceled",
        "next",
    ]


@pytest.mark.asyncio
async def test_registry_abort_cancels_loop_batch_and_next_tool(tmp_path: Path) -> None:
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall("call-1", "bash", {"command": "sleep 5"}),
                    ToolCall("call-2", "read", {"path": "missing.txt"}),
                ]
            ),
            ScriptedTurn(content=[TextContent("done")]),
        ]
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    started = asyncio.Event()

    def hook(name: str, arguments: dict[str, object]) -> bool:
        if name == "bash":
            started.set()
        return True

    registry = ToolRegistry(tmp_path, pre_execute_hook=hook, skill_catalog=SkillCatalog.empty())
    task = asyncio.create_task(_collect_loop(AgentLoop(backend, store, registry=registry, skill_catalog=SkillCatalog.empty())))
    await asyncio.wait_for(started.wait(), 10)
    await asyncio.sleep(0.05)
    registry.abort()
    await asyncio.wait_for(task, 10)

    results = [message.tool_result for message in branch_messages(store) if message.tool_result]
    assert [result.content for result in results] == [
        "tool execution canceled",
        "tool execution canceled",
    ]


_CREDENTIAL_ENV_FIXTURES: dict[str, str] = {
    name: f"{name.lower()}-should-not-leak"
    for name in (
        *CREDENTIAL_ENV_NAMES, "GH_TOKEN", "NPM_TOKEN", "OPENROUTER_API_KEY", "FOO_SECRET", "Mixed_Secret"
    )
}
_UNRELATED_ENV_FIXTURES: dict[str, str] = {
    "ZETA_CANARY_UNRELATED": "survives",
    "HOSTNAME_HINT": "kept",
    "TOKENIZERS_PARALLELISM": "true",
    "SECRETARY_MODE": "briefing",
    "COOKIECUTTER_REPLAY": "enabled",
}


def _seed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in _CREDENTIAL_ENV_FIXTURES.items():
        monkeypatch.setenv(name, value)
    for name, value in _UNRELATED_ENV_FIXTURES.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ZETA_HOME", "/tmp/zeta-private-home")
    # A large unrelated variable (CI's PLATFORM_INCLUDE held 419 paths) must
    # not push the variables under test out of bounded tool output.
    monkeypatch.setenv("ZETA_TEST_LARGE_ENV", "/opt/large/env/path:" * 3_000)


_PROBED_ENV_NAMES = (
    *_CREDENTIAL_ENV_FIXTURES, *_UNRELATED_ENV_FIXTURES, "PATH", "HOME", "ZETA_HOME"
)
# Print only the names under test that the child sees, so the output stays
# small whatever else the environment holds.
_ENV_PROBE_COMMAND = (
    f"for n in {' '.join(_PROBED_ENV_NAMES)}; do "
    'if printenv "$n" >/dev/null; then echo "present:$n"; fi; done'
)


def _assert_env_probe_is_scrubbed(output: str) -> None:
    names = {
        line.removeprefix("present:")
        for line in output.splitlines()
        if line.startswith("present:")
    }
    for credential in _CREDENTIAL_ENV_FIXTURES:
        assert credential not in names, (
            f"{credential} leaked into tool subprocess env"
        )
    for keeper in _UNRELATED_ENV_FIXTURES:
        assert keeper in names, f"{keeper} was stripped by the credential filter"
    assert "PATH" in names, "PATH must survive so shell commands still resolve"
    assert "HOME" in names, "HOME must survive for ordinary child behavior"
    assert "ZETA_HOME" in names, "ZETA_HOME is passed through to nested zeta runs"


def test_tool_subprocess_env_blocks_credentials_and_preserves_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.tools._shared.process import tool_subprocess_env

    _seed_env(monkeypatch)
    for name in ("GIT_TERMINAL_PROMPT", "DEBIAN_FRONTEND", "PAGER", "GIT_PAGER"):
        monkeypatch.delenv(name, raising=False)

    env = tool_subprocess_env()

    leaked_names = sorted(env.keys() & _CREDENTIAL_ENV_FIXTURES.keys())
    assert not leaked_names, "credentials leaked into subprocess_env"
    for keeper, expected in _UNRELATED_ENV_FIXTURES.items():
        assert env[keeper] == expected
    assert env["PATH"] == os.environ["PATH"]
    assert env["HOME"] == os.environ["HOME"]
    assert env["ZETA_HOME"] == "/tmp/zeta-private-home"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["DEBIAN_FRONTEND"] == "noninteractive"
    assert env["PAGER"] == "cat"
    assert env["GIT_PAGER"] == "cat"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GIT_TERMINAL_PROMPT", "1"),
        ("DEBIAN_FRONTEND", "dialog"),
        ("PAGER", "less"),
        ("GIT_PAGER", "delta"),
    ],
)
def test_tool_subprocess_env_preserves_user_noninteractive_settings(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    assert subprocess_env()[name] == value


def test_subprocess_env_applies_explicit_overrides_after_scrubbing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "parent-secret")
    monkeypatch.setenv("ZETA_HOME", "/tmp/parent-zeta-home")

    env = subprocess_env(
        {
            "ANTHROPIC_API_KEY": "explicit-secret",
            "ZETA_HOME": "/tmp/explicit-zeta-home",
        }
    )

    assert env["ANTHROPIC_API_KEY"] == "explicit-secret"
    assert env["ZETA_HOME"] == "/tmp/explicit-zeta-home"


def test_subprocess_env_preserves_zeta_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ZETA_HOME is passed through so a nested zeta run inside an isolated-home
    # session keeps using that home; credentials/tokens are still scrubbed.
    monkeypatch.setenv("ZETA_HOME", "/tmp/isolated-zeta-home")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "parent-secret")

    env = subprocess_env()

    assert env["ZETA_HOME"] == "/tmp/isolated-zeta-home"
    assert "ANTHROPIC_API_KEY" not in env


def test_subprocess_env_uses_exact_normalized_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SEC-WEBSOCKET-KEY", "hyphen-secret")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.setenv("SECRETARY_MODE", "briefing")
    monkeypatch.setenv("COOKIECUTTER_REPLAY", "enabled")

    env = subprocess_env()

    assert "SEC-WEBSOCKET-KEY" not in env
    assert env["TOKENIZERS_PARALLELISM"] == "true"
    assert env["SECRETARY_MODE"] == "briefing"
    assert env["COOKIECUTTER_REPLAY"] == "enabled"


@pytest.mark.asyncio
async def test_bash_tool_subprocess_sets_tool_marker(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    result = await registry.execute(
        ToolCall("marker", "bash", {"cmd": "/usr/bin/env | grep '^ZETA_TOOL_SUBPROCESS='"})
    )
    assert result["isError"] is False
    assert "ZETA_TOOL_SUBPROCESS=1" in result["structuredContent"]["stdout"]

    started = await registry.execute(
        ToolCall("bg-marker", "run_background", {"command": "/usr/bin/env | grep '^ZETA_TOOL_SUBPROCESS='"})
    )
    task_id = started["structuredContent"]["task_id"]
    await asyncio.wait_for(registry.background_tasks.wait(task_id), timeout=15)
    output = await registry.execute(
        ToolCall("bg-marker-read", "task_output", {"task_id": task_id})
    )
    assert "ZETA_TOOL_SUBPROCESS=1" in output["structuredContent"]["output"]
    await registry.close()


@pytest.mark.asyncio
async def test_bash_tool_isolates_tmux_env_from_host_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zeta_home = tmp_path / "zeta-home"
    monkeypatch.setenv("ZETA_HOME", str(zeta_home))
    monkeypatch.delenv("TMUX_TMPDIR")
    monkeypatch.setenv("TMUX", "/private/tmp/tmux-501/default,123,0")
    monkeypatch.setenv("TMUX_PANE", "%1")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    try:
        result = await registry.execute(
            ToolCall(
                "tmux-env",
                "bash",
                {"cmd": "/usr/bin/env | grep -E '^TMUX(_PANE|_TMPDIR)?=' || true"},
            )
        )
    finally:
        await registry.close()
    lines = result["structuredContent"]["stdout"].splitlines()
    assert not any(line.startswith("TMUX=") for line in lines)
    assert not any(line.startswith("TMUX_PANE=") for line in lines)
    assert f"TMUX_TMPDIR={zeta_home / 'run' / 'tmux'}" in lines


async def _run_tmux(
    *args: str, env: dict[str, str] | None = None
) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        "tmux", *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )
    out, _ = await proc.communicate()
    return proc.returncode, out.decode().strip()


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
@pytest.mark.asyncio
async def test_bash_tool_tmux_kill_server_spares_host_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A host tmux server standing in for the user's server, on its own -L
    # socket so the test never touches the default server.
    host_socket = f"zeta-tmuxguard-{os.getpid()}"
    host_session = f"host-{os.getpid()}"
    code, _ = await _run_tmux(
        "-L", host_socket, "new-session", "-d", "-s", host_session, "sleep", "600"
    )
    assert code == 0
    # A short home keeps the agent's private socket path under tmux's 104-byte
    # sun_path limit, so its own `tmux new-session` really starts a server.
    short_home = tempfile.mkdtemp(prefix="zt", dir="/tmp")
    try:
        _, socket_path = await _run_tmux(
            "-L", host_socket, "display-message", "-p", "#{socket_path}"
        )
        _, server_pid = await _run_tmux(
            "-L", host_socket, "display-message", "-p", "#{pid}"
        )
        # Reproduce the crash: the tool shell inherits $TMUX pointing at the
        # host server, so a bare `tmux kill-server` would kill it.
        monkeypatch.setenv("ZETA_HOME", short_home)
        monkeypatch.setenv("TMUX", f"{socket_path},{server_pid},0")
        monkeypatch.setenv("TMUX_PANE", "%0")
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        try:
            result = await registry.execute(
                ToolCall(
                    "tmux-kill",
                    "bash",
                    {"cmd": "tmux new-session -d -s agent; tmux kill-server; echo done"},
                )
            )
        finally:
            await registry.close()
        assert "done" in result["structuredContent"]["stdout"]
        alive, _ = await _run_tmux(
            "-L", host_socket, "has-session", "-t", host_session
        )
        assert alive == 0, "host tmux server was killed by the agent tool"
    finally:
        await _run_tmux("-L", host_socket, "kill-server")
        shutil.rmtree(short_home, ignore_errors=True)


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
@pytest.mark.asyncio
async def test_bash_tool_tmux_kill_server_spares_canary_in_another_tmpdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A live server on its own socket, standing in for the real agent server at
    # ~/.zeta/run/tmux. The agent's private TMUX_TMPDIR is a different dir, so a
    # bare `tmux kill-server` must not reach the canary (the reviewer's repro).
    canary_dir = tempfile.mkdtemp(prefix="ztc", dir="/tmp")
    canary_sock = os.path.join(canary_dir, "sock")
    canary_session = f"canary-{os.getpid()}"
    code, _ = await _run_tmux(
        "-S", canary_sock, "new-session", "-d", "-s", canary_session, "sleep", "600"
    )
    assert code == 0
    short_home = tempfile.mkdtemp(prefix="zt", dir="/tmp")
    try:
        monkeypatch.setenv("ZETA_HOME", short_home)
        registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
        try:
            result = await registry.execute(
                ToolCall(
                    "tmux-kill",
                    "bash",
                    {"cmd": "tmux new-session -d -s agent; tmux kill-server; echo done"},
                )
            )
        finally:
            await registry.close()
        assert "done" in result["structuredContent"]["stdout"]
        alive, _ = await _run_tmux(
            "-S", canary_sock, "has-session", "-t", canary_session
        )
        assert alive == 0, "canary tmux server was killed by the agent tool"
    finally:
        await _run_tmux("-S", canary_sock, "kill-server")
        shutil.rmtree(canary_dir, ignore_errors=True)
        shutil.rmtree(short_home, ignore_errors=True)


def test_tmux_tmpdir_falls_back_when_home_dir_cannot_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A file where the home dir should be makes mkdir raise; subprocess_env must
    # still drop TMUX/TMUX_PANE and hand out a usable private TMUX_TMPDIR.
    blocker = tmp_path / "home-is-a-file"
    blocker.write_text("")
    monkeypatch.delenv("TMUX_TMPDIR")
    monkeypatch.setenv("ZETA_HOME", str(blocker))
    monkeypatch.setenv("TMUX", "/private/tmp/tmux-501/default,1,0")
    monkeypatch.setenv("TMUX_PANE", "%1")

    env = subprocess_env()

    assert "TMUX" not in env
    assert "TMUX_PANE" not in env
    assert os.path.isdir(env["TMUX_TMPDIR"])


def test_tmux_tmpdir_refuses_a_symlinked_home_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "elsewhere"; target.mkdir()
    home = tmp_path / "home"; (home / "run").mkdir(parents=True)
    (home / "run" / "tmux").symlink_to(target)
    monkeypatch.delenv("TMUX_TMPDIR")
    monkeypatch.setenv("ZETA_HOME", str(home))

    env = subprocess_env()

    assert env["TMUX_TMPDIR"] != str(home / "run" / "tmux"), "a planted symlink must not pick the tmux socket dir"
    assert os.path.isdir(env["TMUX_TMPDIR"])


@pytest.mark.asyncio
async def test_user_shell_macro_keeps_tmux_but_model_tool_isolates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The user typed `!tmux ...` inside their own tmux, so a user-authored shell
    # macro keeps $TMUX; a model-driven bash call gets the isolated env.
    monkeypatch.setenv("TMUX", "/private/tmp/tmux-501/default,7,0")
    monkeypatch.setenv("TMUX_PANE", "%4")
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    probe = {"cmd": "/usr/bin/env | grep -E '^TMUX=' || true"}
    try:
        model = await registry.execute(ToolCall("model", "bash", probe))
        assert "TMUX=" not in model["structuredContent"]["stdout"]

        call = ToolCall(
            "user",
            "bash",
            {"command": "/usr/bin/env | grep -E '^TMUX=' || true", "timeout": 10},
        )
        macro = await run_shell_macro(
            registry,
            call,
            tmp_path / "macro.log",
            stream_sink=lambda event: None,
            lifecycle_sink=lambda kind: None,
        )
    finally:
        await registry.close()
    assert "TMUX=/private/tmp/tmux-501/default,7,0" in macro.structured_content["stdout"]


@pytest.mark.parametrize("escaped", [False, True], ids=["same-group", "escaped"])
@pytest.mark.asyncio
async def test_task_kill_after_leader_exit_targets_only_owned_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, escaped: bool,
) -> None:
    observed = asyncio.Event()
    observe_exit = tool_spawn_module._SpawnedProcess._observed_exit

    def observe(process):
        observe_exit(process)
        observed.set()

    # test-contract: seam wait for the owner's direct-child exit observation before task_kill.
    monkeypatch.setattr(tool_spawn_module._SpawnedProcess, "_observed_exit", observe)
    pid_file = tmp_path / "child.pid"
    release = tmp_path / "release"
    released = tmp_path / "released"
    child = (
        "import os,pathlib,time; "
        + ("os.setsid(); " if escaped else "")
        + f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        + "deadline = time.monotonic() + 30\n"
        + f"while not pathlib.Path({str(release)!r}).exists():\n"
        + "    if time.monotonic() >= deadline: raise SystemExit(1)\n"
        + "    time.sleep(0.01)\n"
        + f"pathlib.Path({str(released)!r}).touch()"
    )
    command = "exec " + _python_command(
        f"import subprocess,sys; subprocess.Popen([sys.executable, '-c', {child!r}])"
    )
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    pid = None
    try:
        started = await registry.execute(
            ToolCall("bg-orphan", "run_background", {"command": command})
        )
        task_id = started["structuredContent"]["task_id"]
        pid = await read_pid_file(pid_file)
        await await_or_fail(observed.wait(), what="observe the leader exit")

        result = await await_or_fail(
            registry.execute(ToolCall("kill-orphan", "task_kill", {"task_id": task_id})),
            what="settle task kill with inherited output still open",
        )
        status = result["structuredContent"]
        assert status["running"] is False
        assert status["exit_code"] == 0
        if escaped:
            assert "background output was cut off" in status["note"]
            release.touch()
        await wait_pid_exited(pid)
        assert released.exists() is escaped
    finally:
        release.touch()
        try:
            await registry.close()
        finally:
            if pid is not None:
                await wait_pid_exited(pid)


@pytest.mark.asyncio
async def test_background_shutdown_bounds_output_pipe_drain(tmp_path: Path) -> None:
    holder_pid = tmp_path / "holder.pid"
    child = (
        "import os,pathlib,time; os.setsid(); "
        f"pathlib.Path({str(holder_pid)!r}).write_text(str(os.getpid())); time.sleep(30)"
    )
    helper = (
        "import subprocess,sys,os; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); os._exit(0)"
    )
    command = _python_command(
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable, '-c', {helper!r}]); time.sleep(30)"
    )
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    started = await registry.execute(
        ToolCall("bg-shutdown", "run_background", {"command": command})
    )
    task_id = started["structuredContent"]["task_id"]
    escaped = await read_pid_file(holder_pid)

    await asyncio.wait_for(registry.close(), timeout=3)
    status = await registry.background_tasks.output(task_id)
    assert status["running"] is False
    assert "background output was cut off" in status["note"]
    os.kill(escaped, signal.SIGKILL)
    await registry.close()


@pytest.mark.asyncio
async def test_run_background_lowers_child_priority_without_changing_parent(
    tmp_path: Path,
) -> None:
    parent_niceness = os.getpriority(os.PRIO_PROCESS, 0)
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    registry = ToolRegistry(
        tmp_path,
        session_store=store,
        command_niceness=10,
        skill_catalog=SkillCatalog.empty(),
    )

    started = await registry.execute(
        ToolCall("bg-niceness", "run_background", {"command": _niceness_command()})
    )
    task_id = started["structuredContent"]["task_id"]
    await asyncio.wait_for(registry.background_tasks.wait(task_id), timeout=15)
    output = await registry.execute(
        ToolCall("bg-niceness-output", "task_output", {"task_id": task_id})
    )

    assert int(output["structuredContent"]["output"]) == _expected_child_niceness(parent_niceness, 10)
    assert os.getpriority(os.PRIO_PROCESS, 0) == parent_niceness
    await registry.close()


@pytest.mark.asyncio
async def test_bash_scrubs_credentials_from_child_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_env(monkeypatch)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("bash-env-probe", "bash", {"cmd": _ENV_PROBE_COMMAND})
    )

    assert result["isError"] is False
    _assert_env_probe_is_scrubbed(result["structuredContent"]["stdout"])


@pytest.mark.asyncio
async def test_bash_content_scrubs_credentials_from_child_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_env(monkeypatch)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    result = await registry.execute(
        ToolCall("bash-env-probe", "bash", {"command": _ENV_PROBE_COMMAND})
    )

    assert result["isError"] is False
    _assert_env_probe_is_scrubbed(result["content"][0]["text"])


@pytest.mark.asyncio
async def test_run_background_scrubs_credentials_from_child_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_env(monkeypatch)
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())

    started = await registry.execute(
        ToolCall(
            "bg-env-probe",
            "run_background",
            {"command": _ENV_PROBE_COMMAND},
        )
    )
    task_id = started["structuredContent"]["task_id"]
    await asyncio.wait_for(registry.background_tasks.wait(task_id), timeout=15)
    output = await registry.execute(
        ToolCall("bg-env-read", "task_output", {"task_id": task_id})
    )

    _assert_env_probe_is_scrubbed(output["structuredContent"]["output"])
    await registry.close()


@pytest.mark.asyncio
async def test_session_host_commands_reach_foreground_bash_spawn(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    try:
        result = await registry.execute(
            ToolCall("host-env", "bash", {"command": 'printf %s "$GAMMA_SENTINEL"'}),
            _host_environment={"GAMMA_SENTINEL": "ordinary-pass"},
        )
        assert result["structuredContent"]["stdout"] == "ordinary-pass"
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_session_host_commands_reach_approved_cwd_bash_spawn(
    tmp_path: Path,
) -> None:
    from zeta.core.approval import ApprovedCwdExecution
    from zeta.tools.registry import ToolExecutionContext

    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    identity = os.stat(tmp_path)
    context = ToolExecutionContext(
        ToolCall("host-env-approved", "bash", {}),
        None,
        None,
        ApprovedCwdExecution(str(tmp_path), (identity.st_dev, identity.st_ino)),
        {"GAMMA_SENTINEL": "approved-pass"},
    )
    try:
        result = await bash_module._bash(
            registry,
            {"command": 'printf %s "$GAMMA_SENTINEL"'},
            ToolAbortSignal(),
            execution_context=context,
        )
        assert result["structuredContent"]["stdout"] == "approved-pass"
    finally:
        await registry.close()


def test_external_environment_does_not_read_denied_names(monkeypatch):
    from zeta.core import process_env

    denied = {"LC_SECRET", "LC_API_TOKEN", "LC_SIGNING_KEY", "SSH_AUTH_SOCK", "ZETA_HOME"}

    class Sentinel(dict):
        def __getitem__(self, name):
            assert name not in denied, f"read denied value: {name}"
            return super().__getitem__(name)

    keep = {"PATH": "/usr/bin:/bin", "LC_CTYPE": "C", "HOME": "/users/fake"}
    environ = Sentinel(keep | dict.fromkeys(denied | {"LC_NONSTANDARD", "UNRELATED"}, "sentinel"))
    monkeypatch.setattr(process_env, "os", type("Env", (), {"environ": environ}))
    # test-contract: seam simulate an accidentally widened allowlist
    monkeypatch.setattr(process_env, "_EXTERNAL_ENV_NAMES", process_env._EXTERNAL_ENV_NAMES | denied)
    assert process_env.external_subprocess_env() == keep


def test_subprocess_env_passthrough_matches_exact_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    monkeypatch.setenv("GH_TOKEN", "approved-fake-token")
    monkeypatch.setenv("gh_token", "other-fake-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private-fake-key")
    (tmp_path / "settings.toml").write_text('env_passthrough = ["GH_TOKEN"]\n', encoding="utf-8")

    env = subprocess_env()

    names = set(env)
    assert "gh_token" not in names, "pass-through must match the exact case"
    assert env["GH_TOKEN"] == "approved-fake-token"
    assert "ANTHROPIC_API_KEY" not in names


def test_subprocess_env_scrubs_password_names_unless_passed_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    for name in ("DB_PASSWORD", "LDAP_PASSWD", "FOO_APIKEY", "MYSQL_PWD", "PGPASSWORD"):
        monkeypatch.setenv(name, "fake-secret")
    (tmp_path / "settings.toml").write_text('env_passthrough = ["PGPASSWORD"]\n', encoding="utf-8")

    env = subprocess_env()

    leaked = {"DB_PASSWORD", "LDAP_PASSWD", "FOO_APIKEY", "MYSQL_PWD"} & set(env)
    assert not leaked, f"password-style names reached the tool env: {sorted(leaked)}"
    assert env["PGPASSWORD"] == "fake-secret", "env_passthrough still lets a named password through"


@pytest.mark.asyncio
async def test_top_level_wait_reports_code_only_before_schema(tmp_path: Path) -> None:
    import io

    from rich.console import Console

    from zeta.agent.tool_results import validated_tool_result
    from zeta.core.approval import ApprovalPolicy
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.server.event_contract import tool_end
    from zeta.tui.transcript.transcript import TranscriptWidget
    from zeta.tui.transcript.transcript_presenter import TranscriptPresenter

    registry = ToolRegistry(
        tmp_path,
        skill_catalog=SkillCatalog.empty(),
        approval_policy=ApprovalPolicy(),
        enforce_approvals=True,
        code_mode_enabled=True,
    )
    try:
        invalid_args = {"timeout": "bad", "extra": True}
        valid_args = {"task_ids": ["t1"]}
        top_call = ToolCall("top-wait-invalid", "wait", invalid_args)
        valid_call = ToolCall("top-wait-valid", "wait", valid_args)
        assert await registry.prepare_approval(valid_call) is None

        for call in (top_call, valid_call):
            top_result = await registry.execute(call)
            assert top_result["isError"] is True
            error = top_result["structuredContent"]["error"]
            assert error["tool"] == "wait"
            assert error["kind"] == "code_only_tool"
            assert error["message"] == "wait runs only inside code"
            assert error["hint"]
            assert top_result["content"][0]["text"] == "wait runs only inside code"
        top_result = await registry.execute(top_call)

        # Nested calls inside `code` still run schema validation as before.
        nested_result = await registry.execute(
            ToolCall("nested-wait-invalid", "wait", invalid_args),
            _code_frame=True,
        )
        assert nested_result["isError"] is True
        assert nested_result["structuredContent"]["error"]["kind"] == "invalid_arguments"
    finally:
        await registry.close()

    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=top_call,
        tool_result=validated_tool_result(top_result, top_call.id),
    )

    # Real TUI render path.
    console = Console(file=io.StringIO(), width=120, no_color=True, force_terminal=False)
    presenter = TranscriptPresenter(TranscriptWidget(), console, lambda: False, console.print)
    presenter.handle_tool_event(event, aborted=False)
    presenter.commit_tool_region()
    rendered = console.file.getvalue()
    assert "wait" in rendered and "· error" in rendered and "wait runs only inside code" in rendered, rendered

    # Real `zeta serve` event projection.
    projected = tool_end(event, fidelity=True)
    assert projected["tool_call"]["name"] == "wait"
    projected_result = projected["tool_result"]
    assert projected_result["is_error"] is True
    assert projected_result["content"] == "wait runs only inside code"
    assert projected_result["structured_content"]["error"]["kind"] == "code_only_tool"
    assert projected_result["structured_content"]["error"]["tool"] == "wait"
    assert projected_result["structured_content"]["error"]["message"] == "wait runs only inside code"
    assert projected_result["structured_content"]["error"]["hint"]


@pytest.mark.asyncio
async def test_eviction_placeholder_preflight_blocks_preparer_action_and_renders_surfaces(
    tmp_path: Path,
) -> None:
    import io

    from rich.console import Console

    from zeta.agent.tool_results import validated_tool_result
    from zeta.context_eviction.receipt_constructors import _tool_call_receipt
    from zeta.core.approval import ApprovalPolicy
    from zeta.protocol.types import (
        Message,
        MessageRole,
        StreamEvent,
        StreamEventType,
        ToolUseContent,
    )
    from zeta.server.event_contract import tool_end
    from zeta.tools.registry import ToolAction
    from zeta.tui.transcript.transcript import TranscriptWidget
    from zeta.tui.transcript.transcript_presenter import TranscriptPresenter

    preparer_called = False
    handler_called = False

    async def preparer(tool_call: ToolCall) -> ToolCall:
        nonlocal preparer_called
        preparer_called = True
        return tool_call

    def handler(arguments: dict[str, object]) -> str:
        nonlocal handler_called
        handler_called = True
        return "ran"

    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        approval_policy=ApprovalPolicy(),
        enforce_approvals=True,
    )
    registry.register(
        "acted",
        handler,
        actions={
            "ping": ToolAction(
                required_fields=frozenset(),
                allowed_fields=frozenset({"action"}),
                requires_approval=True,
                capability_class="write",
            )
        },
        parameters={
            "type": "object",
            "properties": {"action": {"type": "string", "enum": ["ping"]}},
            "required": ["action"],
            "additionalProperties": False,
        },
        requires_approval=True,
        call_preparer=preparer,
    )
    try:
        compacted = _tool_call_receipt(
            Message(
                MessageRole.ASSISTANT,
                [ToolUseContent(ToolCall("orig-1", "acted", {"action": "ping"}))],
            ),
            seq=649,
        )
        placeholder_call = compacted.content[0].tool_call
        assert await registry.prepare_tool_call(placeholder_call) == placeholder_call
        assert await registry.prepare_approval(placeholder_call) is None

        valid_result = await registry.execute(placeholder_call)
        assert valid_result["isError"] is True
        error = valid_result["structuredContent"]["error"]
        assert error["tool"] == "acted"
        assert error["kind"] == "invalid_arguments"
        assert 'recall_history {"seq_start": 649, "seq_end": 649}' in error["message"]
        assert "not verified" in error["message"]
        assert 'recall_history {"seq_start": 649, "seq_end": 649}' in error["hint"]
        assert not preparer_called
        assert not handler_called

        malformed_payloads = [
            {"eviction_receipt": "SECRET_RAW_PAYLOAD"},
            {"eviction_receipt": {"source_seq": 0}},
            {"eviction_receipt": {"source_seq": -5}},
            {"eviction_receipt": {"source_seq": True}},
            {"eviction_receipt": {"source_seq": "649"}},
            {"eviction_receipt": {"source_seq": 649, "extra": "SECRET_EXTRA"}},
            {"eviction_receipt": None},
        ]
        for idx, payload in enumerate(malformed_payloads):
            call = ToolCall(f"malformed-{idx}", "acted", payload)
            assert await registry.prepare_approval(call) is None
            malformed_result = await registry.execute(call)
            assert malformed_result["isError"] is True
            m_err = malformed_result["structuredContent"]["error"]
            assert m_err["kind"] == "invalid_arguments"
            assert "recall_history" in m_err["message"]
            assert "seq_start" not in m_err["message"]
            assert "SECRET_RAW_PAYLOAD" not in m_err["message"]
            assert "SECRET_EXTRA" not in m_err["message"]
            assert "SECRET_RAW_PAYLOAD" not in m_err["hint"]
            assert "SECRET_EXTRA" not in m_err["hint"]
        assert not preparer_called
        assert not handler_called
    finally:
        await registry.close()

    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=placeholder_call,
        tool_result=validated_tool_result(valid_result, placeholder_call.id),
    )

    # Real TUI render path.
    console = Console(file=io.StringIO(), width=120, no_color=True, force_terminal=False)
    presenter = TranscriptPresenter(TranscriptWidget(), console, lambda: False, console.print)
    presenter.handle_tool_event(event, aborted=False)
    presenter.commit_tool_region()
    rendered = console.file.getvalue()
    assert "acted" in rendered and "· error" in rendered, rendered
    assert 'recall_history {"seq_start": 649, "seq_end": 649}' in rendered, rendered

    # Real `zeta serve` event projection.
    projected = tool_end(event, fidelity=True)
    assert projected["tool_call"]["name"] == "acted"
    projected_result = projected["tool_result"]
    assert projected_result["is_error"] is True
    assert 'recall_history {"seq_start": 649, "seq_end": 649}' in projected_result["content"]
    assert projected_result["structured_content"]["error"]["kind"] == "invalid_arguments"
    assert projected_result["structured_content"]["error"]["tool"] == "acted"
    assert 'recall_history {"seq_start": 649, "seq_end": 649}' in projected_result["structured_content"]["error"]["hint"]
