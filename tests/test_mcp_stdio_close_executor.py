"""Stdio close never waits on the shared default executor (lifecycle slice 7b)."""

from __future__ import annotations

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

import zeta.mcp.stderr_log as stderr_log_module
import zeta.mcp.stdio as stdio_module
from tests.support.owned import await_or_fail
from tests.test_mcp_stdio_held_spill import FRAME_TEXT, LIMITS, _Gate, _install_gate
from zeta.core.abort import AbortSignal
from zeta.mcp import MCPServerConfig, StdioMCPClient
from zeta.mcp.client import MCPTransportError
from zeta.mcp.stderr_log import RotatingStderrLog

# tools/call per mode: quiet never replies; the others write one spilled reply.
SERVER = r"""
import json, os, subprocess, sys
mode = sys.argv[1]
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}) + "\n")
        sys.stdout.flush()
        continue
    # every call appends to the stderr log, so retirement joins a stderr append
    sys.stderr.write("tools/call\n")
    sys.stderr.flush()
    if mode == "quiet":
        continue
    frame = json.dumps({"jsonrpc": "2.0", "id": request["id"],
                        "result": {"content": [{"type": "text", "text": "x" * 100_000}]}})
    if mode == "reply_exit":
        frame += "\n"
    elif mode == "escaped":
        # a setsid grandchild keeps stdout open; it exits when the test closes its socket
        holder = "import socket, sys; socket.create_connection((sys.argv[1], int(sys.argv[2]))).recv(1)"
        subprocess.Popen([sys.executable, "-c", holder, *sys.argv[2:4]], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=sys.stdout)
        frame = frame[:-10]
    sys.stdout.write(frame)
    sys.stdout.flush()
    if mode == "tail":
        # a complete reply with no newline, then stdout EOF: the reader parses the EOF tail
        os.close(1)
        sys.stdin.read()
    os._exit(0)
"""

# path -> (server mode, held spill job). Each is a state close can meet.
PATHS = {
    "idle": ("quiet", None),
    "spawning": ("quiet", None),
    "spawning_locked": ("quiet", None),
    "pending_call": ("quiet", None),
    "eligible_final_reply": ("reply_exit", "append"),
    "spilled_tail": ("tail", "parse"),
}


class _HeldExecutor(ThreadPoolExecutor):
    """One worker; after hold() it is busy until release, so every later job waits."""

    def __init__(self) -> None:
        super().__init__(max_workers=1)
        self.release = threading.Event()
        self.held = False
        self.queued = asyncio.Event()

    def hold(self) -> None:
        if not self.held:
            self.held = True
            super().submit(self.release.wait, 10)

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)
        if self.held:
            self.queued.set()
        return future


class _HoldOnAcquire(asyncio.Lock):
    """The client's spawn lock: holds the executor once connect is under it."""

    def __init__(self, executor: _HeldExecutor) -> None:
        super().__init__()
        self._executor = executor

    async def acquire(self) -> bool:
        await super().acquire()
        self._executor.hold()
        return True


@asynccontextmanager
async def _held_default_executor(monkeypatch: pytest.MonkeyPatch):
    executor = _HeldExecutor()
    try:
        with monkeypatch.context() as patch:
            # test-contract: seam starve the loop's default executor, as a busy process would.
            patch.setattr(asyncio.get_running_loop(), "_default_executor", executor)
            yield executor
    finally:
        executor.release.set()
        executor.shutdown(wait=True)


def _client(mode: str, *args: str) -> StdioMCPClient:
    config = MCPServerConfig("close-executor", "stdio", sys.executable, ("-u", "-c", SERVER, mode, *args))
    return StdioMCPClient(config, limits=LIMITS, capture_stderr=True)


def _track_stderr_logs(monkeypatch: pytest.MonkeyPatch) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Record the fds of every prepared stderr log and of every fd close."""
    prepared: list[tuple[int, int]] = []
    closed: list[tuple[int, int]] = []
    real_prepare, real_close_fds = RotatingStderrLog._prepare, stderr_log_module._close_fds

    def prepare(cls, path: Path) -> RotatingStderrLog:
        log = real_prepare(path)
        prepared.append((log._directory_fd, log._lock_fd))
        return log

    def close_fds(directory_fd: int, lock_fd: int) -> None:
        closed.append((directory_fd, lock_fd))
        real_close_fds(directory_fd, lock_fd)

    # test-contract: seam the stderr log fds are the resource a discarded connect must not leak.
    monkeypatch.setattr(RotatingStderrLog, "_prepare", classmethod(prepare))
    # test-contract: seam count each fd close, so a double close or a leak both fail.
    monkeypatch.setattr(stderr_log_module, "_close_fds", close_fds)
    return prepared, closed


def _track_spawns(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    spawned: list[object] = []
    real_create = stdio_module._create_process

    async def create(*args, **kwargs):
        process, exited = await real_create(*args, **kwargs)
        spawned.append(process)
        return process, exited

    # test-contract: seam count children; a closed client must not spawn one.
    monkeypatch.setattr(stdio_module, "_create_process", create)
    return spawned


def _hold_spawn(entered: asyncio.Event, release: asyncio.Event, monkeypatch: pytest.MonkeyPatch) -> None:
    """Park the spawn, which runs under the spawn lock, until release is set."""
    create = stdio_module._create_process

    async def held(*args, **kwargs):
        entered.set()
        await await_or_fail(release.wait(), what="test releases the spawn")
        return await create(*args, **kwargs)

    # test-contract: seam keep connect under the spawn lock while close starts.
    monkeypatch.setattr(stdio_module, "_create_process", held)


async def _until(condition, what: str) -> None:
    async with asyncio.timeout(10):
        # test-contract: seam wait for client state that has no public signal.
        while not condition():
            await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", list(PATHS))
async def test_close_never_waits_on_default_executor(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    mode, job = PATHS[path]
    client = _client(mode)
    gate = _Gate(asyncio.get_running_loop())
    if job is not None:
        _install_gate(job, gate, client, monkeypatch)
    prepared, closed = _track_stderr_logs(monkeypatch)
    spawned = _track_spawns(monkeypatch)
    spawn_entered, spawn_release = asyncio.Event(), asyncio.Event()
    connecting = calling = None
    try:
        async with _held_default_executor(monkeypatch) as executor:
            if path == "spawning":
                executor.hold()
                connecting = asyncio.create_task(client.connect())
                await await_or_fail(executor.queued.wait(), what="connect waits on the executor")
            elif path == "spawning_locked":
                _hold_spawn(spawn_entered, spawn_release, monkeypatch)
                # test-contract: seam hold the executor from the moment connect takes the spawn lock.
                monkeypatch.setattr(client, "_spawn_lock", _HoldOnAcquire(executor))
                connecting = asyncio.create_task(client.connect())
                await _until(lambda: spawn_entered.is_set() or executor.queued.is_set(), "connect is under the lock")
            else:
                await await_or_fail(client.connect(), what="initialize stdio client")
                executor.hold()  # before the call: a job queued before close must not delay it
            if path in {"pending_call", "eligible_final_reply", "spilled_tail"}:
                gate.armed = job is not None
                calling = asyncio.create_task(client.call_tool("echo", {}, AbortSignal()))
                if job is None:
                    await _until(lambda: client._pending, "call is pending")
                else:
                    # a job queued on the held executor instead also stops the reader: close must not wait on it
                    await _until(lambda: gate.entered.is_set() or executor.queued.is_set(), f"{job} job is held")
                    # exit or EOF mid-frame retired the child: its caller stays eligible for the reply
                    await _until(lambda: client._invalidation is not None, "retirement")
                    assert client._invalidation.final_ids
            closing = asyncio.ensure_future(client.close())
            gate.release.set()  # close may join a must-complete spill job, never the executor
            spawn_release.set()  # close may wait for a spawn under the lock, never the executor
            done, _ = await asyncio.wait([closing], timeout=5)
            assert closing in done, "close waited on the default executor"
            closing.result()

        if connecting is not None:
            with pytest.raises(MCPTransportError, match="closed"):
                await await_or_fail(connecting, what="connect after close")
        if path == "spawning":
            assert spawned == [], "a closed client spawned a child"
        else:
            assert [process.returncode is not None for process in spawned] == [True]
        if calling is not None:
            result = await await_or_fail(calling, what="caller settles")
            if path == "pending_call":
                assert result["isError"] is True
            else:
                assert result["content"][0]["text"] == FRAME_TEXT
        assert len(prepared) == 1
        assert closed == prepared, "the stderr log fds were not closed exactly once"
    finally:
        gate.release.set()
        spawn_release.set()
        await await_or_fail(client.close(), what="retire test client")
        for task in (connecting, calling):
            if task is not None:
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_close_racing_spawn_discards_prepared_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S2: with a free executor, a connect that close overtakes spawns nothing and closes its log."""
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    client = _client("quiet")
    prepared, closed = _track_stderr_logs(monkeypatch)
    spawned = _track_spawns(monkeypatch)
    connecting = asyncio.create_task(client.connect())
    try:
        await await_or_fail(client.close(), what="close racing connect")
        with pytest.raises(MCPTransportError, match="closed"):
            await await_or_fail(connecting, what="connect after close")
        assert spawned == []
        assert len(prepared) == 1
        assert closed == prepared
    finally:
        await await_or_fail(client.close(), what="retire test client")
        await asyncio.wait_for(asyncio.gather(connecting, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_close_returns_while_escaped_descendant_holds_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3: the child exits mid-frame during a held append; a setsid grandchild keeps stdout open.

    The caller has no deadline, so only close can end the eligible reader: it must close stdout.
    """
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    loop = asyncio.get_running_loop()
    connected = loop.create_future()

    def accept(_reader, writer: asyncio.StreamWriter) -> None:
        if not connected.done():
            connected.set_result(writer)

    async with await asyncio.start_server(accept, "127.0.0.1", 0) as listener:
        host, port = listener.sockets[0].getsockname()[:2]
        client = _client("escaped", host, str(port))
        gate = _Gate(loop)
        _install_gate("append", gate, client, monkeypatch)
        calling = None
        try:
            await await_or_fail(client.connect(), what="initialize stdio client")
            child = client._process
            assert child is not None
            gate.armed = True
            calling = asyncio.create_task(client._request("tools/call", {"name": "echo", "arguments": {}}))
            await await_or_fail(gate.entered.wait(), what="append job is held")
            await await_or_fail(asyncio.shield(connected), what="grandchild holds stdout")
            await _until(lambda: client._invalidation is not None, "exit retirement")
            assert client._invalidation.final_ids
            gate.release.set()
            closing = asyncio.ensure_future(client.close())
            done, _ = await asyncio.wait([closing], timeout=5)
            assert closing in done, "close waited for stdout EOF that the grandchild holds"
            closing.result()
            assert child.returncode is not None
            with pytest.raises(MCPTransportError, match="exited with code"):
                await await_or_fail(calling, what="caller settles after close")
        finally:
            gate.release.set()
            if connected.done():
                writer = connected.result()
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), 10)
            await await_or_fail(client.close(), what="retire test client")
            if calling is not None:
                await asyncio.wait_for(asyncio.gather(calling, return_exceptions=True), 10)
