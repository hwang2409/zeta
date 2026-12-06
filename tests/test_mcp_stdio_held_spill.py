"""Terminal stdio conditions while the reader is held on spill work (#1703)."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

import zeta.mcp.envelope as envelope_module
import zeta.mcp.stdio as stdio_module
from tests.support.owned import await_or_fail
from zeta.core.abort import AbortSignal
from zeta.mcp import MCPServerConfig, StdioMCPClient
from zeta.mcp.envelope import MCPCallLimits

LIMITS = MCPCallLimits(max_wire_bytes=4 * 1024 * 1024, spill_after_bytes=1024)
FRAME_TEXT = "x" * 100_000  # larger than one 64 KiB read, so append holds a partial frame
EXIT_ERROR = "MCP stdio server exited with code"

# tools/call behaviour per terminal: the first call gets a spilled frame, later calls an echo.
SERVER = r"""
import json, os, sys, threading
terminal = sys.argv[1]
text = "x" * 100_000
first = True

def send(value):
    sys.stdout.write(json.dumps(value) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "exit":
        os._exit(0)
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": request["id"],
              "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}})
        continue
    if not first:
        send({"jsonrpc": "2.0", "id": request["id"],
              "result": {"content": [{"type": "text", "text": "echo"}]}})
        continue
    first = False
    if terminal == "reply_exit":
        send({"jsonrpc": "2.0", "id": request["id"],
              "result": {"content": [{"type": "text", "text": text}]}})
        os._exit(0)
    if terminal == "malformed":
        sys.stdout.write('{"jsonrpc": "2.0", "params": "' + text + "\n")
        sys.stdout.flush()
        continue
    send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"data": text}})
    if terminal == "exit":
        os._exit(0)
    # eof_paused: keep writing until the parent pauses reading; the test then asks for exit.
    threading.Thread(target=lambda: [send({"jsonrpc": "2.0", "method": "n", "params": "y" * 1024})
                                     for _ in range(1024)], daemon=True).start()
"""


class _Gate:
    """One-shot thread gate: the first armed call blocks until released."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.armed = False
        self.entered = asyncio.Event()
        self.entries = 0
        self.release = threading.Event()

    def hold(self) -> None:
        if not self.armed:
            return
        self.armed = False
        self.entries += 1
        self._loop.call_soon_threadsafe(self.entered.set)
        assert self.release.wait(10), "test did not release the held spill job"


def _install_gate(job: str, gate: _Gate, client: StdioMCPClient, monkeypatch) -> None:
    store = client._spill_store
    if job == "append":
        reserve = store.reserve_transient
        monkeypatch.setattr(store, "reserve_transient", lambda n: (gate.hold(), reserve(n))[1])
    elif job == "release":
        release = store.release_transient
        monkeypatch.setattr(store, "release_transient", lambda n: (gate.hold(), release(n))[1])
    elif job == "parse":
        shim = types.SimpleNamespace(
            loads=json.loads, load=lambda handle: (gate.hold(), json.load(handle))[1]
        )
        monkeypatch.setattr(envelope_module, "json", shim)
    else:
        temporary_file = store.temporary_file

        @contextmanager
        def held_exit():
            with temporary_file() as handle:
                yield handle
                gate.hold()

        monkeypatch.setattr(store, "temporary_file", held_exit)


def _text(result) -> str:
    return result["content"][0]["text"]


def _rows():
    for terminal in ("exit", "eof_paused", "reply_exit", "malformed"):
        for job in ("append", "parse", "disposal", "release"):
            # a frame is known to be malformed only after its parse
            if terminal == "malformed" and job in {"append", "parse"}:
                continue
            for caller in ("deadline", "no_deadline"):
                yield pytest.param(terminal, job, caller, id=f"{terminal}-{job}-{caller}")


@pytest.mark.asyncio
@pytest.mark.parametrize(("terminal", "job", "caller"), list(_rows()))
async def test_terminal_condition_behind_held_spill_job(
    terminal: str, job: str, caller: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    config = MCPServerConfig("held", "stdio", sys.executable, ("-u", "-c", SERVER, terminal))
    client = StdioMCPClient(config, limits=LIMITS, capture_stderr=False)
    store = client._spill_store
    gate = _Gate(loop)
    _install_gate(job, gate, client, monkeypatch)
    store_closes = []
    real_store_close = store.close
    monkeypatch.setattr(store, "close", lambda: (store_closes.append(1), real_store_close())[1])
    deadline = asyncio.timeout(None)
    # Record which callers the retirement left pending when it settled the rest.
    settled = asyncio.Event()
    settled_done: list[list[bool]] = []
    real_settle_calls = client._settle_calls

    def observed_settle_calls(retired, keep=()):
        real_settle_calls(retired, keep=keep)
        settled_done.append([call.future.done() for call in retired.pending.values()])
        settled.set()

    # test-contract: seam the retirement settle step has no public completion event
    monkeypatch.setattr(client, "_settle_calls", observed_settle_calls)

    async def first_call():
        if caller == "deadline":
            async with deadline:
                return await client.call_tool("echo", {}, AbortSignal())
        return await client.call_tool("echo", {}, AbortSignal())

    calling = None
    try:
        await await_or_fail(client.connect(), what="initialize stdio client")
        child = client._process
        assert child is not None
        gate.armed = True
        calling = asyncio.create_task(first_call())
        await await_or_fail(gate.entered.wait(), what=f"{job} job is held")
        if terminal == "eof_paused":
            async with asyncio.timeout(10):
                # test-contract: seam wait until asyncio pauses stdout above its high-water mark.
                while not child.stdout._paused:
                    await asyncio.sleep(0)
            # reading resumes only once the held reader drains below the limit
            assert len(child.stdout._buffer) > 64 * 1024
            child.stdin.write(b'{"method": "exit"}\n')

        # The frame in progress keeps the caller it is charged to; it may still complete.
        eligible = job in {"append", "parse"} and terminal != "malformed"
        if eligible:
            # The retirement has settled every caller it will settle before the job ends.
            await await_or_fail(settled.wait(), what="retirement settles its callers")
            assert settled_done[0] == [False], (
                "the frame in progress lost its caller before its job finished"
            )
            if caller == "deadline":
                deadline.reschedule(loop.time())
        if not (eligible and caller == "no_deadline"):
            done, _ = await asyncio.wait([calling], timeout=5)
            assert calling in done, "pending caller did not settle while the spill job was held"
            if eligible:
                with pytest.raises(TimeoutError):
                    calling.result()
            elif terminal == "malformed":
                assert "invalid MCP JSON" in _text(calling.result())
            elif terminal == "reply_exit":
                assert _text(calling.result()) == FRAME_TEXT
            else:
                assert EXIT_ERROR in _text(calling.result())

        # A new request never queues behind the held job.
        follow_up = asyncio.create_task(client.call_tool("echo", {}, AbortSignal()))
        done, _ = await asyncio.wait([follow_up], timeout=5)
        assert follow_up in done, "a new request queued behind the held spill job"
        if terminal == "malformed":
            assert _text(follow_up.result()) == "echo"
        else:
            assert follow_up.result()["isError"] is True
            reaping = asyncio.ensure_future(asyncio.wait_for(child.wait(), 10))
            done, _ = await asyncio.wait([reaping], timeout=5)
            assert reaping in done, "the exited child was not reaped while the job was held"

        if eligible and caller == "no_deadline":
            assert not calling.done(), "the eligible caller settled before its job finished"
        gate.release.set()
        if eligible and caller == "no_deadline":
            result = await await_or_fail(calling, what="eligible caller after release")
            if terminal == "reply_exit":
                assert _text(result) == FRAME_TEXT
            else:
                assert EXIT_ERROR in _text(result)
        await await_or_fail(client.close(), what="close after the held job")
        assert gate.entries == 1
        assert store_closes == [1]
        assert store._transient_bytes == 0
    finally:
        gate.release.set()
        await await_or_fail(client.close(), what="retire test client")
        if calling is not None:
            await asyncio.wait_for(asyncio.gather(calling, return_exceptions=True), 10)


# tools/call writes one reply (or a partial frame), then exits when the parent sends a line.
EXIT_AFTER_REPLY_SERVER = r"""
import json, os, sys, threading
size, mode = int(sys.argv[1]), sys.argv[2]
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
    frame = json.dumps({"jsonrpc": "2.0", "id": request["id"],
                        "result": {"content": [{"type": "text", "text": "q" * size}]}}) + "\n"
    if mode == "partial":
        threading.Thread(target=lambda: (sys.stdout.write(frame[:-10]), sys.stdout.flush()),
                         daemon=True).start()
        sys.stdin.readline()
        os._exit(0)
    sys.stdout.write(frame[:-TAIL])
    sys.stdout.flush()
    sys.stdin.readline()
    sys.stdout.write(frame[-TAIL:])
    sys.stdout.flush()
    os._exit(0)
"""
TAIL = 4096  # fits any pipe buffer, so the child always finishes writing and exits


def _frame_head_bytes(size: int) -> int:
    frame = json.dumps({"jsonrpc": "2.0", "id": 2,
                        "result": {"content": [{"type": "text", "text": "q" * size}]}}) + "\n"
    return len(frame) - TAIL


def _exit_after_reply_client(size: int, mode: str, monkeypatch) -> tuple[StdioMCPClient, dict]:
    source = EXIT_AFTER_REPLY_SERVER.replace("TAIL", str(TAIL))
    config = MCPServerConfig("exit", "stdio", sys.executable, ("-u", "-c", source, str(size), mode))
    seen: dict = {"reaped": asyncio.Event()}
    real_create, real_kill = stdio_module._create_process, stdio_module._kill_and_reap

    async def create(*args, **kwargs):
        seen["process"], seen["exited"] = await real_create(*args, **kwargs)
        return seen["process"], seen["exited"]

    async def kill(process):
        await real_kill(process)
        seen["reaped"].set()

    # test-contract: seam the exit signal and the reap are the moments the race needs.
    monkeypatch.setattr(stdio_module, "_create_process", create)
    # test-contract: seam the reap is where retirement closes pipes.
    monkeypatch.setattr(stdio_module, "_kill_and_reap", kill)
    return StdioMCPClient(config, capture_stderr=False), seen


def _on_reserve(client: StdioMCPClient, monkeypatch, when, then) -> None:
    """Run coroutine then() on the loop from inside the spill job, once when(reserved) holds."""
    loop = asyncio.get_running_loop()
    store = client._spill_store
    reserve = store.reserve_transient
    state = {"reserved": 0, "fired": False}

    def held_reserve(n: int) -> None:
        state["reserved"] += n
        if not state["fired"] and when(state["reserved"]):
            state["fired"] = True
            asyncio.run_coroutine_threadsafe(then(), loop).result(10)
        reserve(n)

    monkeypatch.setattr(store, "reserve_transient", held_reserve)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [1 << 20, 4 << 20], ids=["1MiB", "4MiB"])
async def test_reply_tail_still_in_pipe_at_exit_is_delivered(size: int, monkeypatch) -> None:
    """The reader lags the pipe when the child exits: the tail it wrote must still arrive."""
    client, seen = _exit_after_reply_client(size, "tail", monkeypatch)

    async def lag_then_exit() -> None:
        stdout = seen["process"]._transport.get_pipe_transport(1)
        # the reader lags: the tail stays in the kernel pipe, as when the stream is paused
        stdout.pause_reading()
        seen["process"].stdin.write(b"go\n")
        await await_or_fail(seen["exited"], what="child exit")
        await await_or_fail(seen["reaped"].wait(), what="retirement reaped the child")
        if not stdout.is_closing():
            stdout.resume_reading()

    _on_reserve(client, monkeypatch, lambda reserved: reserved >= _frame_head_bytes(size), lag_then_exit)
    try:
        await await_or_fail(client.connect(), what="initialize stdio client")
        result = await await_or_fail(client.call_tool("echo", {}, AbortSignal()), what="reply")
        assert _text(result) == "q" * size, _text(result)[:200]
    finally:
        await await_or_fail(client.close(), what="close")


@pytest.mark.asyncio
async def test_close_joins_exit_eligible_append_without_default_executor(monkeypatch) -> None:
    """Close joins the eligible reader's spill writes; they must not need the default executor."""
    loop = asyncio.get_running_loop()
    client, seen = _exit_after_reply_client(1 << 20, "partial", monkeypatch)
    # test-contract: seam every append flushes, so the first append needs the flush pool.
    monkeypatch.setattr(envelope_module, "_SPILL_WRITE_SIZE", 1)
    release = threading.Event()

    async def exit_child() -> None:
        seen["process"].stdin.write(b"go\n")
        await await_or_fail(seen["exited"], what="child exit")

    _on_reserve(client, monkeypatch, lambda _reserved: True, exit_child)
    calling = None
    default_executor = loop._default_executor
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            await await_or_fail(client.connect(), what="initialize stdio client")
            loop._default_executor = executor
            executor.submit(release.wait, 10)
            calling = asyncio.create_task(client.call_tool("echo", {}, AbortSignal()))
            await await_or_fail(seen["reaped"].wait(), what="exit retirement")
            assert client._invalidation is not None and client._invalidation.final_ids
            closing = asyncio.ensure_future(client.close())
            done, _ = await asyncio.wait([closing], timeout=5)
            assert closing in done, "close waited on the default executor"
            assert EXIT_ERROR in _text(await await_or_fail(calling, what="caller"))
        finally:
            release.set()
            loop._default_executor = default_executor
            await await_or_fail(client.close(), what="close")
            if calling is not None:
                await asyncio.wait_for(asyncio.gather(calling, return_exceptions=True), 10)
