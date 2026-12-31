"""Every zeta exit freezes the heap before finalization and still leaves complete output."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.branch_reads import branch_messages
from tests.support.owned import hang_guard
from tests.support.server_client import event, request
from tests.support.sockets import short_socket_path
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol.types import TextContent

pytest_plugins = ("tests.support.socket_fixtures",)

REPO = Path(__file__).parents[1]
CLI_RUN_TIMEOUT = 60
# Registered at interpreter start, before zeta's handlers, so atexit (LIFO) runs it
# last: it sees the freeze state that interpreter finalization will see.
FREEZE_PROBE = """\
import atexit, gc, os

def _report():
    with open(os.environ["ZETA_TEST_EXIT_FREEZE_REPORT"], "w") as report:
        report.write(str(gc.get_freeze_count()))

atexit.register(_report)
"""


def _probe_env(tmp_path: Path, home: Path) -> tuple[dict[str, str], Path]:
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(FREEZE_PROBE, encoding="utf-8")
    report = tmp_path / "frozen.txt"
    environment = os.environ.copy()
    environment["ZETA_HOME"] = str(home)
    environment["ZETA_TEST_EXIT_FREEZE_REPORT"] = str(report)
    environment["PYTHONPATH"] = os.pathsep.join([str(probe), str(REPO), str(REPO / "src")])
    return environment, report


def _reply(prompt: str) -> str:
    return (
        f"you said: {prompt}\n\n"
        "the scripted test backend is streaming this response offline.\n"
        "try queueing another message while this turn runs."
    )


def _texts(sessions_dir: Path, session_id: str, role: str) -> list[str]:
    store = ConversationStore(sessions_dir, session_id=session_id)
    try:
        return [
            "".join(block.text for block in message.content if isinstance(block, TextContent))
            for message in branch_messages(store)
            if message.role.value == role
        ]
    finally:
        store.close()


def _print_run(environment: dict[str, str], cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tests.support.scripted_cli", "--provider", "codex", *args],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=CLI_RUN_TIMEOUT,
        check=False,
    )


def test_print_exit_freezes_heap_and_keeps_piped_output_and_session(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    environment, report = _probe_env(tmp_path, home)
    # Large enough that the echoed answer spans many pipe buffers.
    prompt = "exit freeze " + "x" * 100_000

    first = _print_run(environment, tmp_path, "-p", prompt)

    assert first.returncode == 0, first.stderr
    assert first.stdout == _reply(prompt) + "\n", "piped --print output is incomplete"
    assert int(report.read_text(encoding="utf-8")) > 0, "--print exit did not freeze the heap"

    manager = SessionManager(home)
    [session] = [item for item in manager.list_sessions() if item.cwd == str(tmp_path.resolve())]
    assert _texts(manager.sessions_dir, session.session_id, "user") == [prompt]
    assert _texts(manager.sessions_dir, session.session_id, "assistant") == [_reply(prompt)]

    # A second process resumes the session the frozen exit left behind.
    second = _print_run(environment, tmp_path, "--resume", session.session_id, "-p", "again")
    assert second.returncode == 0, second.stderr
    assert second.stdout == _reply("again") + "\n"
    assert _texts(manager.sessions_dir, session.session_id, "user") == [prompt, "again"]


def _entrypoint() -> Path:
    path = Path(sys.executable).with_name("zeta")
    assert path.is_file(), f"installed zeta entrypoint not found beside {sys.executable}"
    return path


@pytest.mark.asyncio
async def test_serve_sigterm_exit_freezes_heap_and_keeps_session(tmp_path: Path) -> None:
    token = hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]
    home = Path("/tmp").resolve() / f"zeta-exit-freeze-{token}-home"
    socket_path = short_socket_path(tmp_path)
    environment, report = _probe_env(tmp_path, home)
    environment["ZETA_TEST_SCRIPTED_PROVIDER"] = "1"
    process = await asyncio.create_subprocess_exec(
        _entrypoint(), "serve", "--socket", str(socket_path), "--provider", "codex",
        "--cwd", str(tmp_path), "--no-auto-memory",
        env=environment, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    writer: asyncio.StreamWriter | None = None
    try:
        async with asyncio.timeout(hang_guard(60)):
            while True:
                assert process.returncode is None, "zeta serve exited before it listened"
                try:
                    reader, writer = await asyncio.open_unix_connection(str(socket_path))
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    await asyncio.sleep(0)
            await request(reader, writer, "hello", "hello", {"protocol_version": "1.2", "features": []})
            created = (await request(reader, writer, "new", "new_session", {}))[-1]
            session_id = created["result"]["session"]["session_id"]
            sent = (await request(reader, writer, "send", "send", {"text": "before stop"}))[-1]
            assert sent["result"]["accepted"] is True
            await event(reader, "agent_end")

            process.send_signal(signal.SIGTERM)
            stdout, stderr = await process.communicate()
        assert process.returncode == 0, (stdout + stderr).decode(errors="replace")
        assert int(report.read_text(encoding="utf-8")) > 0, "serve exit did not freeze the heap"
        assert _texts(home / "sessions", session_id, "user") == ["before stop"]
        assert _texts(home / "sessions", session_id, "assistant") == ["you said: before stop"]
    finally:
        if writer is not None:
            writer.close()
            await writer.wait_closed()
        if process.returncode is None:
            process.kill()
            await process.communicate()
        socket_path.unlink(missing_ok=True)
        Path(f"{socket_path}.lock").unlink(missing_ok=True)
        shutil.rmtree(home, ignore_errors=True)
