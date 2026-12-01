"""Terminal stdio conditions while the reader is held on spill work (#1703)."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
from contextlib import contextmanager

import pytest

import zeta.mcp.envelope as envelope_module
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
            done, _ = await asyncio.wait([calling], timeout=0.5)
            assert not done, "the frame in progress lost its caller before its job finished"
            if caller == "deadline":
                deadline.reschedule(loop.time())
        done, _ = await asyncio.wait([calling], timeout=5)
        if eligible and caller == "no_deadline":
            assert not done
        else:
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
