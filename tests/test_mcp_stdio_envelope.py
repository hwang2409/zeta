from __future__ import annotations

import asyncio
import gc
import inspect
import io
import json
import sys
import threading
from pathlib import Path

import pytest

import zeta.mcp.envelope as envelope_module
import zeta.mcp.server_actor as server_actor_module
import zeta.mcp.stdio as stdio_module
from tests.support.owned import await_or_fail, hang_guard
from zeta.core.abort import AbortSignal
from zeta.mcp import MCPConfig, MCPServerConfig, StdioMCPClient
from zeta.mcp.client import canceled_result, make_error_result
from zeta.mcp.connection import build_mcp_client
from zeta.mcp.envelope import MCPCallEnvelope, MCPCallLimits
from zeta.mcp.mount import mount_mcp_servers
from zeta.skills import SkillCatalog
from zeta.tools._spill import SpillStore
from zeta.tools.registry import ToolRegistry

LIMIT = 512
LIMITS = MCPCallLimits(max_wire_bytes=LIMIT, spill_after_bytes=64)


def _client(
    name: str, source: str, *, spill_store: SpillStore | None = None
) -> StdioMCPClient:
    config = MCPServerConfig(name, "stdio", sys.executable, ("-u", "-c", source))
    kwargs: dict[str, object] = {"spill_store": spill_store}
    if "limits" in inspect.signature(StdioMCPClient).parameters:
        kwargs["limits"] = LIMITS
    client = StdioMCPClient(config, **kwargs)
    if not hasattr(client, "_limits"):
        client._limits = LIMITS
    return client


def _server_source(body: str) -> str:
    return f"""
import json
import sys
calls = []
first_batch = True
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        result = {{"protocolVersion": "2025-06-18", "capabilities": {{"tools": {{}}}}}}
    elif method == "tools/list":
        result = {{"tools": [{{"name": "echo", "description": "", "inputSchema": {{"type": "object"}}}}]}}
    elif method == "tools/call":
        calls.append(request)
{body}
        continue
    else:
        result = {{}}
    print(json.dumps({{"jsonrpc": "2.0", "id": request["id"], "result": result}}, separators=(",", ":")), flush=True)
"""


@pytest.mark.asyncio
async def test_constructed_stdio_client_uses_resolved_wire_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    one_mib = 1024 * 1024
    limits = MCPCallLimits(max_wire_bytes=one_mib, spill_after_bytes=64 * 1024)
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        mcp_limits=limits,
    )
    source = _server_source(
        f"""        value = {{"jsonrpc": "2.0", "id": request["id"], "result": {{"content": [{{"type": "text", "text": "x" * {one_mib}}}]}}}}
        print(json.dumps(value, separators=(",", ":")), flush=True)"""
    )
    client = build_mcp_client(
        MCPServerConfig("configured", "stdio", sys.executable, ("-u", "-c", source)),
        registry=registry,
    )
    try:
        await client.connect()
        result = await client.call_tool("echo", {}, AbortSignal())
        assert result == make_error_result(
            "MCP tool configured__echo exceeded the 1 MiB response limit"
        )
    finally:
        await client.close()
        await registry.close()


def _sized_frame_server_source(frame_size: int, *, terminated: bool) -> str:
    return _server_source(
        f"""        value = {{"jsonrpc": "2.0", "id": request["id"], "result": {{"content": [{{"type": "text", "text": ""}}]}}}}
        encoded = json.dumps(value, separators=(",", ":")).encode()
        padding = {frame_size} - len(encoded) - {int(terminated)}
        assert padding >= 0
        value["result"]["content"][0]["text"] = "x" * padding
        encoded = json.dumps(value, separators=(",", ":")).encode()
        assert len(encoded) + {int(terminated)} == {frame_size}
        sys.stdout.buffer.write(encoded + (b"\\n" if {terminated!r} else b""))
        sys.stdout.buffer.flush()"""
    )


@pytest.mark.asyncio
async def test_concurrent_stdio_deadlines_share_invalidation_and_reconnect_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    launches = tmp_path / "launches"
    source = f"""
import json
import pathlib
import sys
path = pathlib.Path({str(launches)!r})
launch = int(path.read_text()) + 1 if path.exists() else 1
path.write_text(str(launch))
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        result = {{"protocolVersion": "2025-06-18", "capabilities": {{"tools": {{}}}}}}
    elif method == "tools/list":
        result = {{"tools": [{{"name": "echo", "description": "", "inputSchema": {{"type": "object"}}}}]}}
    elif method == "tools/call" and launch == 1:
        note = {{"jsonrpc": "2.0", "method": "notifications/progress", "params": {{}}}}
        while True:
            print(json.dumps(note, separators=(",", ":")), flush=True)
    elif method == "tools/call":
        result = {{"content": [{{"type": "text", "text": "ok"}}]}}
    else:
        result = {{}}
    print(json.dumps({{"jsonrpc": "2.0", "id": request["id"], "result": result}}, separators=(",", ":")), flush=True)
"""
    limits = MCPCallLimits(
        deadline_seconds=300.0,
        max_wire_bytes=64 * 1024 * 1024,
        spill_after_bytes=64 * 1024,
    )
    registry = ToolRegistry(
        tmp_path,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
        tool_allow=("deadline__echo",),
        mcp_limits=limits,
    )
    config = MCPServerConfig("deadline", "stdio", sys.executable, ("-u", "-c", source))
    kill_calls = 0
    real_kill = stdio_module._kill_and_reap

    async def counted_kill(process) -> None:
        nonlocal kill_calls
        kill_calls += 1
        await real_kill(process)

    monkeypatch.setattr(stdio_module, "_kill_and_reap", counted_kill)
    notification_seen = asyncio.Event()
    abort_on_base: asyncio.Task[None] | None = None
    signals = (AbortSignal(), AbortSignal())
    deadline_type = getattr(server_actor_module, "MCPCallDeadline", None)
    clock_offset = 0.0
    loop = asyncio.get_running_loop()

    def clock() -> float:
        return loop.time() + clock_offset

    if deadline_type is not None:
        real_wait = deadline_type.wait
        deadline_waits = 0

        async def wait_for_notification_deadline(deadline) -> None:
            nonlocal deadline_waits, clock_offset
            deadline_waits += 1
            if deadline_waits <= 2:
                await asyncio.wait_for(notification_seen.wait(), 10)
                clock_offset = 301.0
                return
            await real_wait(deadline)

        monkeypatch.setattr(deadline_type, "wait", wait_for_notification_deadline)
    else:

        async def abort_calls_on_base() -> None:
            await asyncio.wait_for(notification_seen.wait(), 10)
            for signal in signals:
                signal.abort()

        abort_on_base = asyncio.create_task(abort_calls_on_base())
    mount = await mount_mcp_servers(
        registry,
        MCPConfig(tmp_path / "mcp.json", {"deadline": config}),
    )
    expected = make_error_result("MCP tool deadline__echo exceeded the 300s deadline")
    if deadline_type is not None:
        mount._actors["deadline"]._deadline_clock = clock
    client = mount._clients["deadline"]
    try:
        client.set_notification_sink(lambda _method: notification_seen.set())
        results = await asyncio.wait_for(
            asyncio.gather(
                mount.call_tool("deadline", "echo", {"call": 1}, signals[0]),
                mount.call_tool("deadline", "echo", {"call": 2}, signals[1]),
            ),
            10,
        )
        assert results == [expected, expected]
        assert client._invalidation is not None
        await asyncio.wait_for(asyncio.shield(client._invalidation.task), 10)
        clock_offset = 0.0
        follow_up = await mount.call_tool("deadline", "echo", {})
        assert follow_up["content"][0]["text"] == "ok"
        assert mount.statuses["deadline"].state == "mounted"
        assert launches.read_text() == "2"
        assert kill_calls == 1
    finally:
        if abort_on_base is not None:
            await asyncio.wait_for(abort_on_base, 10)
        await mount.close()
        await registry.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame_size", "terminated", "over_limit"),
    [
        pytest.param(LIMIT, True, False, id="exact-limit"),
        pytest.param(LIMIT + 1, True, True, id="terminated-over-limit"),
        pytest.param(LIMIT + 1, False, True, id="unterminated-over-limit"),
    ],
)
async def test_stdio_prebuffer_frame_cap_is_hard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame_size: int,
    terminated: bool,
    over_limit: bool,
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    spill = SpillStore()
    client = _client(
        "frame-cap",
        _sized_frame_server_source(frame_size, terminated=terminated),
        spill_store=spill,
    )
    retained: list[tuple[int, int]] = []
    real_append = MCPCallEnvelope.append

    async def observe_append(envelope: MCPCallEnvelope, chunk: bytes) -> None:
        try:
            await real_append(envelope, chunk)
        finally:
            retained.append((envelope.total, spill._transient_bytes))

    monkeypatch.setattr(MCPCallEnvelope, "append", observe_append)
    try:
        await client.connect()
        result = await client.call_tool("echo", {}, AbortSignal())
        if over_limit:
            assert result == make_error_result(
                f"MCP tool frame-cap__echo exceeded the {LIMIT} bytes response limit"
            )
        else:
            assert result["isError"] is False
            assert result["content"][0]["text"]
        assert retained
        assert max(total for total, _ in retained) <= LIMIT
        assert max(transient for _, transient in retained) <= LIMIT
    finally:
        await client.close()
        spill.close()


@pytest.mark.asyncio
async def test_stdio_valid_frames_charge_only_the_matching_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _server_source(
        """        if len(calls) < 2:
            continue
        note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"padding": "x" * 100}}
        print(json.dumps(note, separators=(",", ":")), flush=True)
        first, second = calls
        value = {"jsonrpc": "2.0", "id": first["id"], "result": {"content": [{"type": "text", "text": "x" * 300}]}}
        print(json.dumps(value, separators=(",", ":")), flush=True)
        value = {"jsonrpc": "2.0", "id": second["id"], "result": {"content": [{"type": "text", "text": "ok"}]}}
        print(json.dumps(value, separators=(",", ":")), flush=True)"""
    )
    client = _client("owned", source)
    try:
        await client.connect()
        results = await asyncio.gather(
            client.call_tool("echo", {"n": 1}, AbortSignal()),
            client.call_tool("echo", {"n": 2}, AbortSignal()),
        )
        assert results == [
            make_error_result(
                f"MCP tool owned__echo exceeded the {LIMIT} bytes response limit"
            ),
            make_error_result(
                "MCP stdio server owned restarted after a call limit; retry the tool"
            ),
        ]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_unowned_notification_flood_charges_every_pending_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _server_source(
        """        if len(calls) < 2:
            continue
        note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"padding": "x" * 120}}
        for _ in range(4):
            print(json.dumps(note, separators=(",", ":")), flush=True)
        for saved in calls:
            value = {"jsonrpc": "2.0", "id": saved["id"], "result": {"content": [{"type": "text", "text": "unbounded"}]}}
            print(json.dumps(value, separators=(",", ":")), flush=True)"""
    )
    client = _client("notifications", source)
    try:
        await client.connect()
        results = await asyncio.gather(
            client.call_tool("echo", {"n": 1}, AbortSignal()),
            client.call_tool("echo", {"n": 2}, AbortSignal()),
        )
        expected = make_error_result(
            f"MCP tool notifications__echo exceeded the {LIMIT} bytes response limit"
        )
        assert results == [expected, expected]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stdio_abort_records_initiating_and_displaced_results_synchronously(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _server_source(
        """        if len(calls) < 3:
            continue"""
    ).replace(
        '    if method == "notifications/initialized":\n        continue',
        '    if method == "notifications/initialized":\n        continue\n'
        '    if method == "notifications/cancelled":\n        sys.exit(0)',
    )
    client = _client("abort", source)
    writes_complete = asyncio.Event()
    write_count = 0
    write_request = client._write_request

    async def observe_write(*args, **kwargs) -> None:
        nonlocal write_count
        await write_request(*args, **kwargs)
        request = args[1]
        if request.get("method") == "tools/call":
            write_count += 1
            if write_count == 3:
                writes_complete.set()

    monkeypatch.setattr(client, "_write_request", observe_write)
    first_signal = AbortSignal()
    second_signal = AbortSignal()
    try:
        await client.connect()
        first = asyncio.create_task(client.call_tool("echo", {"n": 1}, first_signal))
        second = asyncio.create_task(client.call_tool("echo", {"n": 2}, second_signal))
        displaced = asyncio.create_task(
            client.call_tool("echo", {"n": 3}, AbortSignal())
        )
        await await_or_fail(writes_complete.wait(), what="all three tool requests written")
        first_signal.abort()
        second_signal.abort()
        results = await await_or_fail(asyncio.gather(first, second, displaced), what="tool requests settle after abort")
        assert results[:2] == [canceled_result(), canceled_result()]
        assert results[2] == make_error_result(
            "MCP stdio server abort restarted after a call limit; retry the tool"
        )
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_simultaneous_stdio_overflows_invalidate_once_and_detach_before_await(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    source = _server_source(
        """        if len(calls) < 2:
            continue
        note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"padding": "x" * 120}}
        for _ in range(4):
            print(json.dumps(note, separators=(",", ":")), flush=True)
        for saved in calls:
            value = {"jsonrpc": "2.0", "id": saved["id"], "result": {"content": [{"type": "text", "text": "unbounded"}]}}
            print(json.dumps(value, separators=(",", ":")), flush=True)"""
    )
    spill = SpillStore()
    client = _client("single", source, spill_store=spill)
    failures: list[str] = []
    client.set_failure_sink(failures.append)
    real_kill = stdio_module._kill_and_reap
    kill_calls = 0
    detached_before_cleanup: list[bool] = []

    async def checked_kill(process) -> None:
        nonlocal kill_calls
        kill_calls += 1
        detached_before_cleanup.append(
            client._process is None
            and client._reader_task is None
            and client._stderr_task is None
            and getattr(client, "_active_accumulator", None) is None
        )
        await real_kill(process)

    monkeypatch.setattr(stdio_module, "_kill_and_reap", checked_kill)
    # Hold the retired frame's disposal: callers settle first, quota frees after.
    dispose_release = asyncio.Event()
    real_close = MCPCallEnvelope.close

    async def held_close(envelope: MCPCallEnvelope) -> None:
        if envelope._reserved and client._invalidation is not None:
            await asyncio.wait_for(dispose_release.wait(), 10)
        await real_close(envelope)

    monkeypatch.setattr(MCPCallEnvelope, "close", held_close)
    try:
        await client.connect()
        results = await asyncio.wait_for(
            asyncio.gather(
                client.call_tool("echo", {"n": 1}, AbortSignal()),
                client.call_tool("echo", {"n": 2}, AbortSignal()),
            ),
            10,
        )
        expected = make_error_result(
            f"MCP tool single__echo exceeded the {LIMIT} bytes response limit"
        )
        assert results == [expected, expected]
        assert kill_calls == 1
        assert detached_before_cleanup == [True]
        assert len(failures) == 1
        assert client._pending == {}
        dispose_release.set()
        assert client._invalidation is not None
        await asyncio.wait_for(asyncio.shield(client._invalidation.task), 10)
        assert spill._transient_bytes == 0
    finally:
        dispose_release.set()
        await client.close()
        spill.close()


@pytest.mark.asyncio
async def test_valid_large_stdio_frame_parse_allows_event_loop_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spill = SpillStore()
    client = _client("parse", "unused", spill_store=spill)
    stream = asyncio.StreamReader()
    frame = (
        json.dumps(
            {"jsonrpc": "2.0", "id": 1, "result": {"padding": "x" * 200}}
        ).encode()
        + b"\n"
    )
    stream.feed_data(frame)
    stream.feed_eof()
    loop = asyncio.get_running_loop()
    heartbeat = threading.Event()
    parse_threads: list[int] = []
    main_thread = threading.get_ident()
    real_load = envelope_module._load_json

    def observed_load(data):
        parse_threads.append(threading.get_ident())
        if threading.get_ident() != main_thread:
            loop.call_soon_threadsafe(heartbeat.set)
            heartbeat.wait(10)
        return real_load(data)

    # test-contract: seam observe the off-thread JSON parse of a spilled frame
    monkeypatch.setattr(envelope_module, "_load_json", observed_load)
    try:
        frames = [item async for item in client._read_messages(stream, 0, asyncio.Future())]
        assert len(frames) == 1
        assert heartbeat.is_set()
        assert parse_threads != [main_thread]
    finally:
        await client.close()
        spill.close()


class _OneByteReader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._offset = 0

    async def read(self, _size: int) -> bytes:
        if self._offset == len(self._data):
            return b""
        chunk = self._data[self._offset : self._offset + 1]
        self._offset += 1
        return chunk


class _CountingHandle(io.BytesIO):
    def __init__(self) -> None:
        super().__init__()
        self.write_count = 0

    def write(self, value: bytes) -> int:
        self.write_count += 1
        return super().write(value)


class _CountingTemporary:
    def __init__(self) -> None:
        self.handle = _CountingHandle()

    def __enter__(self) -> _CountingHandle:
        return self.handle

    def __exit__(self, *_args) -> None:
        pass


@pytest.mark.asyncio
async def test_tiny_stdio_reads_keep_spill_writes_and_frame_accounting_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spill = SpillStore()
    temporary = _CountingTemporary()
    monkeypatch.setattr(spill, "temporary_file", lambda: temporary)
    client = _client("tiny-reads", "unused", spill_store=spill)
    data = (
        json.dumps(
            {"jsonrpc": "2.0", "method": "notifications/progress", "padding": "x" * 200}
        ).encode()
        + b"\n"
    )

    try:
        frames = [frame async for frame in client._read_messages(_OneByteReader(data), 0, asyncio.Future())]
        assert temporary.handle.write_count == 1
        assert len(frames) == 1
        assert frames[0].total_bytes == len(data)
        assert frames[0].bytes_by_pending_id == {}
    finally:
        await client.close()
        spill.close()


@pytest.mark.asyncio
async def test_cancel_during_stdio_invalidation_observes_pending_future_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, object]] = []
    old_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    async def cancel_during_cleanup() -> None:
        client = _client(
            "cancel-cleanup",
            _server_source("""        continue"""),
        )
        request_written = asyncio.Event()
        cleanup_entered = asyncio.Event()
        allow_cleanup = asyncio.Event()
        write_request = client._write_request
        real_kill = stdio_module._kill_and_reap

        async def observe_write(*args, **kwargs) -> None:
            await write_request(*args, **kwargs)
            if args[1].get("method") == "tools/call":
                request_written.set()

        async def blocked_cleanup(process) -> None:
            cleanup_entered.set()
            await asyncio.wait_for(allow_cleanup.wait(), 10)
            await real_kill(process)

        client._write_request = observe_write
        stdio_module._kill_and_reap = blocked_cleanup
        try:
            await client.connect()
            signal = AbortSignal()
            call = asyncio.create_task(client.call_tool("echo", {}, signal))
            await asyncio.wait_for(request_written.wait(), 10)
            signal.abort()
            await asyncio.wait_for(cleanup_entered.wait(), 10)
            call.cancel()
            allow_cleanup.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(call, 10)
        finally:
            allow_cleanup.set()
            await client.close()
            stdio_module._kill_and_reap = real_kill
            del client._write_request

    try:
        await cancel_during_cleanup()
        callbacks_drained = loop.create_future()
        loop.call_soon(callbacks_drained.set_result, None)
        await asyncio.wait_for(callbacks_drained, 10)
        gc.collect()
        assert unhandled == []
    finally:
        loop.set_exception_handler(old_handler)


class _PipelessProcess:
    """A fake child whose pipes the test owns; retirement finds none to close."""

    class _transport:  # mirrors asyncio.subprocess.Process._transport
        @staticmethod
        def get_pipe_transport(_fd: int) -> None:
            return None


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["kill", "reap"])
async def test_stdio_cleanup_cancellation_releases_transient_quota(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spill = SpillStore()
    client = _client("cancel-cleanup", "unused", spill_store=spill)
    envelope = MCPCallEnvelope(LIMITS, spill)
    await envelope.append(b"x" * 100)
    client._active_accumulator = envelope
    client._process = _PipelessProcess()
    kill_entered = asyncio.Event()
    allow_kill = asyncio.Event()
    reap_entered = asyncio.Event()
    allow_reap = asyncio.Event()

    async def blocked_cleanup(_process) -> None:
        kill_entered.set()
        await asyncio.wait_for(allow_kill.wait(), 10)
        reap_entered.set()
        await asyncio.wait_for(allow_reap.wait(), 10)

    monkeypatch.setattr(stdio_module, "_kill_and_reap", blocked_cleanup)
    close_task = asyncio.create_task(client.close())
    await asyncio.wait_for(kill_entered.wait(), 10)
    if stage == "reap":
        allow_kill.set()
        await asyncio.wait_for(reap_entered.wait(), 10)
    invalidation = getattr(client, "_invalidation", None)
    cleanup_task = invalidation.task if invalidation is not None else None

    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(close_task, 10)
    allow_kill.set()
    allow_reap.set()
    if cleanup_task is not None:
        await asyncio.wait_for(cleanup_task, 10)
    assert spill._transient_bytes == 0
    spill.close()


@pytest.mark.asyncio
async def test_late_old_generation_frame_cannot_resolve_new_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stdin:
        def __init__(self) -> None:
            self.drained = asyncio.Event()

        def write(self, _value: bytes) -> None:
            pass

        async def drain(self) -> None:
            self.drained.set()

    class Process(_PipelessProcess):
        def __init__(self, stdout: asyncio.StreamReader) -> None:
            self.stdin = Stdin()
            self.stdout = stdout
            self.returncode = None

        async def wait(self) -> None:
            pass

    async def cleanup(_process) -> None:
        pass

    monkeypatch.setattr(stdio_module, "_kill_and_reap", cleanup)
    client = _client("generation", "unused")
    old_stream = asyncio.StreamReader()
    client._process = Process(old_stream)
    reader_started = asyncio.Event()
    read_messages = client._read_messages

    async def observe_reader(*args):
        reader_started.set()
        async for frame in read_messages(*args):
            yield frame

    monkeypatch.setattr(client, "_read_messages", observe_reader)
    old_reader = asyncio.create_task(client._read_stdout(client._generation, asyncio.Future()))
    await asyncio.wait_for(reader_started.wait(), 10)
    client._generation += 1

    new_stream = asyncio.StreamReader()
    new_process = Process(new_stream)
    client._process = new_process
    request = asyncio.create_task(client._request("tools/call", {"name": "echo"}))
    await asyncio.wait_for(new_process.stdin.drained.wait(), 10)
    old_stream.feed_data(
        json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}}).encode() + b"\n"
    )
    old_stream.feed_eof()
    await asyncio.wait_for(old_reader, 10)
    assert not request.done()

    await asyncio.wait_for(client.close(), 10)
    with pytest.raises(stdio_module.MCPTransportError):
        await asyncio.wait_for(request, 10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["success", "deadline", "cancel", "eof", "close", "close_tail"]
)
@pytest.mark.parametrize("spill", [False, True], ids=["inline", "spilled"])
@pytest.mark.parametrize("waiter", ["normal", "cancelled", "repeated"])
async def test_stdio_retirement(
    outcome: str, spill: bool, waiter: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from tests.support.owned import await_or_fail

    text = "x" * 128
    source = _server_source(
        f'''        import os
        value = {{"jsonrpc": "2.0", "id": request["id"] + {int(outcome == 'eof')},
                 "result": {{"content": [{{"type": "text", "text": {text!r}}}]}}}}
        sys.stdout.write(json.dumps(value) + {chr(10) if outcome == 'close' else ''!r})
        sys.stdout.flush()
        os.close(1)
        sys.stdin.read()'''
    )
    config = MCPServerConfig("retirement", "stdio", sys.executable, ("-u", "-c", source))
    limits = MCPCallLimits(max_wire_bytes=LIMIT, spill_after_bytes=64 if spill else LIMIT)
    client = StdioMCPClient(config, limits=limits, capture_stderr=False)
    # test-contract: seam observe parser entry, process reap, and physical store disposal.
    store = client._spill_store
    parse_entered = asyncio.Event()
    parse_release = asyncio.Event()
    real_parse = MCPCallEnvelope.finish_json
    armed = False

    async def hold_parse(envelope: MCPCallEnvelope, *args: object) -> object:
        if armed:
            parse_entered.set()
            await asyncio.wait_for(parse_release.wait(), 10)
        return await real_parse(envelope, *args)

    loop = asyncio.get_running_loop()
    disposed = asyncio.Event()
    dispose_release = threading.Event()
    loop_thread = threading.get_ident()
    dispose_threads = []
    real_close = store.close

    def hold_disposal() -> None:
        dispose_threads.append(threading.get_ident())
        if threading.get_ident() != loop_thread:
            loop.call_soon_threadsafe(disposed.set)
            assert dispose_release.wait(10), "test did not release spill disposal"
        real_close()
        if threading.get_ident() == loop_thread:
            disposed.set()

    monkeypatch.setattr(MCPCallEnvelope, "finish_json", hold_parse)
    monkeypatch.setattr(store, "close", hold_disposal)
    abort = AbortSignal()
    deadline = asyncio.timeout(None)
    tasks = []
    executor_release = threading.Event()

    async def call():
        async with deadline:
            return await client.call_tool("echo", {}, abort)

    try:
        await await_or_fail(client.connect(), what="initialize stdio client")
        child = client._process
        assert child is not None
        armed = True
        calling = asyncio.create_task(call())
        tasks.append(calling)
        await await_or_fail(parse_entered.wait(), what="final frame reaches parser")
        assert bool(store._transient_bytes) is spill
        first = None
        if outcome == "close":
            first = asyncio.create_task(client.close())
            tasks.append(first)
        reaping = asyncio.create_task(await_or_fail(child.wait(), what="reap stdio child"))
        tasks.append(reaping)
        done, _ = await asyncio.wait([reaping], timeout=3)
        assert reaping in done, "direct child was not reaped while final parse was held"
        if outcome == "deadline":
            deadline.reschedule(loop.time())
            done, _ = await asyncio.wait([calling], timeout=3)
            assert calling in done, "call did not settle at its own deadline"
            with pytest.raises(TimeoutError):
                calling.result()
        elif outcome == "close_tail":
            assert not calling.done(), "final reply settled before close"
        else:
            if outcome in {"success", "eof"}:
                parse_release.set()
            if outcome == "cancel":
                abort.abort()
            result = await await_or_fail(calling, what="settle original call")
            if outcome == "success":
                assert result["content"][0]["text"] == text
            elif outcome == "cancel":
                assert result == canceled_result()
            else:
                assert result["isError"] is True

        with ThreadPoolExecutor(max_workers=1) as executor, monkeypatch.context() as patch:
            # test-contract: seam starve the default executor without other tests' workers.
            patch.setattr(loop, "_default_executor", executor)
            worker_entered = asyncio.Event()

            def occupy_worker() -> None:
                loop.call_soon_threadsafe(worker_entered.set)
                assert executor_release.wait(10), "test did not release default executor"

            worker = loop.run_in_executor(None, occupy_worker)
            try:
                await await_or_fail(worker_entered.wait(), what="default executor is blocked")
                if first is None:
                    first = asyncio.create_task(client.close())
                    tasks.append(first)
                if outcome == "close_tail":
                    # Close joins the eligible tail first, then its parse runs.
                    async with asyncio.timeout(10):
                        while client._close_task is None:
                            await asyncio.sleep(0)
                    parse_release.set()
                await await_or_fail(disposed.wait(), what="disposal starts off default executor")
                assert len(dispose_threads) == 1
                assert dispose_threads[0] != loop_thread, "spill disposal ran on the event loop"
                assert not first.done(), "close returned before spill disposal completed"
                assert store._transient_bytes == 0
                if waiter != "normal":
                    if waiter == "cancelled":
                        first.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.wait_for(first, 10)
                    joining = asyncio.Event()

                    async def join_close() -> None:
                        joining.set()
                        await client.close()

                    other = asyncio.create_task(join_close())
                    tasks.append(other)
                    await await_or_fail(joining.wait(), what="second waiter joins disposal")
                    assert not other.done(), "second close did not join disposal"
                dispose_release.set()
                await await_or_fail(client.close(), what="close with default executor blocked")
                assert not executor_release.is_set()
                assert len(dispose_threads) == 1
                assert store._closed
                if outcome == "close_tail":
                    result = await await_or_fail(calling, what="final reply after close")
                    assert result["content"][0]["text"] == text
            finally:
                executor_release.set()
                await asyncio.wait_for(worker, 10)
    finally:
        parse_release.set()
        dispose_release.set()
        executor_release.set()
        await await_or_fail(client.close(), what="retire test client")
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_stdio_close_reaps_with_escaped_stderr_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.owned import await_or_fail

    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    loop = asyncio.get_running_loop()
    connected = loop.create_future()

    def accept(_reader, writer: asyncio.StreamWriter) -> None:
        connected.set_result(writer)

    async with await asyncio.start_server(accept, "127.0.0.1", 0) as listener:
        address = listener.sockets[0].getsockname()
        descendant = f"import socket; socket.create_connection({address!r}).recv(1)"
        source = _server_source(
            f'''        import subprocess
        subprocess.Popen([sys.executable, "-c", {descendant!r}], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        sys.stdin.read()'''
        )
        client = _client("escaped-stderr", source)
        calling = None
        try:
            await await_or_fail(client.connect(), what="initialize stdio server")
            calling = asyncio.create_task(client.call_tool("echo", {}, AbortSignal()))
            await asyncio.wait_for(asyncio.shield(connected), 10)
            # test-contract: seam verify the direct child has been reaped, not the holder.
            child = client._process
            assert child is not None
            await await_or_fail(client.close(), what="close while descendant holds stderr")
            assert child.returncode is not None
            result = await await_or_fail(calling, what="settle call on close")
            assert result["isError"] is True
        finally:
            if connected.done():
                writer = connected.result()
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), 10)
            await await_or_fail(client.close(), what="retire escaped-stderr test server")
            if calling is not None:
                await asyncio.wait_for(asyncio.gather(calling, return_exceptions=True), 10)


@pytest.mark.asyncio
async def test_stdio_queued_request_does_not_make_sent_form_owner_ambiguous(monkeypatch) -> None:
    config = MCPServerConfig("queued", "stdio", sys.executable, ("-u", "-c", _server_source("")))
    client = StdioMCPClient(config, form_enabled=True)
    entered: asyncio.Queue[int] = asyncio.Queue()
    written: asyncio.Queue[int] = asyncio.Queue()
    write = client._write_request
    calls = []

    async def observe_write(process, request, **kwargs):
        if request.get("method") == "tools/call":
            entered.put_nowait(request["id"])
        await write(process, request, **kwargs)
        if request.get("method") == "tools/call":
            written.put_nowait(request["id"])

    # test-contract: seam observe entry and completion of the real locked writer.
    monkeypatch.setattr(client, "_write_request", observe_write)
    try:
        await client.connect()
        calls.append(asyncio.create_task(client.call_tool("echo", {}, AbortSignal())))
        first = await await_or_fail(written.get(), what="first request written to peer")
        assert entered.get_nowait() == first
        async with client._write_lock:
            calls.append(asyncio.create_task(client.call_tool("echo", {}, AbortSignal())))
            second = await await_or_fail(entered.get(), what="second request queued at write lock")
            assert second != first and written.empty()
            assert client._forms.stdio_owner() == first, "queued request made the sent owner ambiguous"
        assert await await_or_fail(written.get(), what="second request written to peer") == second
        assert client._forms.stdio_owner() is None, "two sent requests must be ambiguous"
    finally:
        for call in calls:
            call.cancel()
        await await_or_fail(asyncio.gather(*calls, return_exceptions=True), what="stdio call cleanup")
        await client.close()


@pytest.mark.parametrize("join_spill", [True, False], ids=["stdio", "http"])
@pytest.mark.asyncio
async def test_cold_spill_seal_does_not_block_independent_loop_work(monkeypatch, join_spill: bool) -> None:
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    seal = envelope_module._FrameSeal

    def cold_seal():
        loop.call_soon_threadsafe(entered.set)
        # Do not deadlock the fail-first revision, which calls this on the loop.
        if threading.get_ident() != loop_thread:
            assert release.wait(hang_guard()), "independent work did not release the seal constructor"
        return seal()

    # test-contract: seam hold the real lazy AEAD construction at worker entry.
    monkeypatch.setattr(envelope_module, "_FrameSeal", cold_seal)
    store = SpillStore()
    store.configure_transient_limit(LIMIT)
    envelope = MCPCallEnvelope(LIMITS, store, join_spill=join_spill)
    spill = asyncio.create_task(envelope.append(b"x" * (LIMITS.spill_after_bytes + 1)))
    try:
        await await_or_fail(entered.wait(), what="independent coroutine runs while seal construction is held")
        assert not spill.done(), "spill seal construction ran on the event loop"
    finally:
        release.set()
        try:
            await await_or_fail(spill, what="spill finishes after seal construction is released")
        finally:
            await envelope.close()
            store.close()
