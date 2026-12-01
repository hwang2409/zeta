from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import json
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

import zeta.mcp.server_actor as server_actor_module
import zeta.mcp.stdio as stdio_module
import zeta.tools._spill as spill_module
from zeta.core.abort import AbortSignal
from zeta.core.store import ConversationStore
from zeta.mcp import MCPConfig, MCPServerConfig, StdioMCPClient
from zeta.mcp.client import MCPTransportError, canceled_result, make_error_result
from zeta.mcp.config import mcp_log_path
from zeta.mcp.connection import build_mcp_client
from zeta.mcp.envelope import MCPCallEnvelope, MCPCallLimits
from zeta.mcp.mount import mount_mcp_servers
from zeta.mcp.stderr_log import RotatingStderrLog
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


# B rows reproduce a base regression. The G groups retain a specific oracle
# for resource hand-back, isolated cancellation, or independent cleanup.
_LIFECYCLE = {
    "B": (
        "close-after-term close-after-kill abort-reconnect abort-lock abort-drain abort-response "
        "spill-limit spill-quota spill-eof-close spill-read-error duplicate-start "
        "duplicate-start-ready close-during-prepare close-during-spawn "
        "cancel-connect-prepare cancel-call-lock cancel-call-drain cancel-close-term "
        "cancel-close-kill cancel-close-stderr-grace cancel-close-reader-spill "
        "cancel-close-log-write cancel-close-spill-dispose fail-start-initialized-write log-writer-held"
    ),
    # Normal drain and transient reservation behavior must survive the ownership move.
    "normal drain": "success-log-spill",
    # The now-uncancelled setup must neither publish late nor strand resources.
    "startup hand-back": (
        "close-during-initialize close-during-initialized-drain cancel-connect-spawn "
        "cancel-connect-initialize cancel-connect-initialized-drain fail-start-prepare "
        "fail-start-spawn fail-start-missing-stdin fail-start-missing-stdout "
        "fail-start-missing-stderr fail-start-initialize"
    ),
    # A canceled waiter must not cancel shared work or leak its response exception.
    "waiter isolation": (
        "cancel-joiner cancel-call-response cancel-call-abort-join cancel-call-failure-join "
        "cancel-reconnect-old-join cancel-close-owned-store-close"
    ),
    # A secondary error cannot mask the pending outcome or skip independent steps.
    "cleanup faults": (
        "fail-stop-term fail-stop-kill fail-stop-stdin-abort fail-stop-pipe-close "
        "fail-stop-log fail-stop-spill-release fail-stop-owned-store-close fail-stop-failure-sink"
    ),
    # A live worker must retain its descriptors and cannot publish into a new epoch.
    "late owners": (
        "spill-worker-held-restart-append spill-worker-held-restart-parse "
        "spill-worker-held-restart-disposal late-slot-full"
    ),
    # Registry close takes the aggregate reservation exactly once.
    # Bound loop shutdown while spill acquisition owns the filesystem lock.
    "registry spill lock": "borrowed-ledger-acquire-lock",
    # Known EOF must settle unanswered calls even while a valid tail is disposed.
    "valid EOF disposal": "spill-eof-unmatched",
    # A terminal parse cannot prevent stop; a known protocol error cannot wait on disposal.
    "terminal frame settlement": "spill-eof-parse-held spill-malformed-disposal-held",
    # Actor replacement cannot take the reservation lock while a worker reclaims storage.
    "replacement during reclaim": "borrowed-ledger-reclaim-reconnect",
    "borrowed ledger": "borrowed-ledger-close-reserve borrowed-ledger-close-release",
}
_INHERITED = {
    "close-after-term", "close-after-kill", "abort-reconnect", "abort-response",
    "cancel-call-lock", "cancel-call-drain", "fail-stop-pipe-close",
}


class _Gate:
    def __init__(self, loop):
        self.loop = loop
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.thread_release = threading.Event()

    async def hold(self):
        self.entered.set()
        await asyncio.wait_for(self.release.wait(), 10)

    def hold_worker(self):
        self.loop.call_soon_threadsafe(self.entered.set)
        assert self.thread_release.wait(10), "worker gate not released"

    def open(self):
        self.release.set()
        self.thread_release.set()


async def _done(task, seconds=3):
    done, _ = await asyncio.wait({task}, timeout=seconds)
    assert task in done, f"{task.get_name()} still blocked at {seconds}s"
    return task.result()


async def _until(predicate, reason, seconds=4):
    now = asyncio.get_running_loop().time
    deadline = now() + seconds
    while not predicate() and now() < deadline:
        # test-contract: latency observe real fd/reap completion with a bounded check.
        await asyncio.sleep(0.001)
    assert predicate(), reason


def _lifecycle_source(case, pid_path):
    source = ""
    if case in _INHERITED:
        escaped = f"""
import os, signal
from pathlib import Path
pid_path = Path({str(pid_path)!r})
tmp = pid_path.with_suffix('.tmp')
tmp.write_text(str(os.getpid()))
tmp.replace(pid_path)
os.setsid()
print('ready', flush=True)
signal.pause()
"""
        source = f"""
import subprocess, sys
from pathlib import Path
if not Path({str(pid_path)!r}).exists():
    child = subprocess.Popen([sys.executable, '-c', {escaped!r}],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    with child.stdout:
        assert child.stdout.readline() == b'ready\\n'
"""
    source += f"""
import os, signal, sys
if {case in {'close-after-kill', 'cancel-close-kill'}!r}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
elif {case in {'success-log-spill', 'log-writer-held', 'cancel-close-log-write', 'fail-stop-log'}!r}:
    def on_term(*_):
        os.write(2, b'final partial')
        raise SystemExit
    signal.signal(signal.SIGTERM, on_term)
"""
    rpc = _server_source('''        mode = request["params"]["arguments"].get("mode", "echo")
        if mode in ("wait", "peer") and not any(c["params"]["arguments"].get("mode") == "partial" for c in calls):
            print(json.dumps({"jsonrpc": "2.0", "method": "seen/" + mode}), flush=True)
        value = {"jsonrpc": "2.0", "id": request["id"], "result": {"content": [{"type": "text", "text": "ok"}]}}
        if mode in ("big", "partial", "eof", "unmatched", "matched", "matched-line", "malformed"):
            value["result"]["content"][0]["text"] = "x" * 192
        if mode == "log":
            os.write(2, b'before exit\\n')
        if mode in ("partial", "eof"):
            sys.stdout.write(json.dumps(value)[:155])
            sys.stdout.flush()
            if mode == "eof":
                raise SystemExit
        elif mode == "malformed":
            print(json.dumps(value)[:155], flush=True)
        elif mode == "matched-line":
            print(json.dumps(value), flush=True)
            raise SystemExit
        elif mode in ("unmatched", "matched"):
            if mode == "unmatched":
                value["id"] += 1000
            sys.stdout.write(json.dumps(value))
            sys.stdout.flush()
            raise SystemExit
        elif mode in ("limit", "quota"):
            sys.stdout.write("x" * (480 if mode == "limit" else 100) + "\\n")
            sys.stdout.flush()
        elif mode not in ("wait", "peer"):
            print(json.dumps(value), flush=True)''')
    if case == "fail-start-initialize":
        rpc = rpc.replace('"protocolVersion": "2025-06-18"', '"protocolVersion": None')
    return source + rpc


class _Lifecycle:
    def __init__(self, case, tmp_path, patch):
        self.case, self.patch = case, patch
        self.loop = asyncio.get_running_loop()
        self.children = []
        self.tasks = []
        self.gates = []
        self.pending_notes = {}
        self.handles = []
        self.logs = []
        self.prepared = []
        self.failures = []
        self.registry = self.session = None
        self.pid_path = tmp_path / "escaped.pid"
        self.store = SpillStore()
        if case.startswith("borrowed-ledger-"):
            if case == "borrowed-ledger-acquire-lock":
                self.session = ConversationStore(tmp_path / "sessions", session_id="spill", cwd=tmp_path, bash_cwd=tmp_path)
            self.registry = ToolRegistry(tmp_path, register_builtin=False, skill_catalog=SkillCatalog.empty(),
                                         session_store=self.session,
                                         mcp_limits=MCPCallLimits(max_wire_bytes=LIMIT, spill_after_bytes=200)
                                         if case == "borrowed-ledger-reclaim-reconnect" else None)
            self.store.close()
            self.store = self.registry.spills
        borrowed = None if case.endswith("owned-store-close") else self.store
        config = MCPServerConfig("lifecycle", "stdio", sys.executable, ("-u", "-c", _lifecycle_source(case, self.pid_path)))
        self.client = StdioMCPClient(config, spill_store=borrowed,
                                     limits=MCPCallLimits(max_wire_bytes=LIMIT, spill_after_bytes=128))
        self.client.set_notification_sink(lambda method: self.note(method).set())
        self.client.set_failure_sink(self.failures.append)
        self.last_write = {}
        self.stderr_eof_gate = None
        self.spawn = self.loop.subprocess_exec
        self.write = asyncio.StreamWriter.write
        self.drain = asyncio.StreamWriter.drain
        self.patch.setattr(self.loop, "subprocess_exec", self.capture)
        self.patch.setattr(asyncio.StreamWriter, "write", lambda writer, data: self.write_at(writer, data))

    def note(self, method):
        return self.pending_notes.setdefault(method, asyncio.Event())

    def gate(self):
        gate = _Gate(self.loop)
        self.gates.append(gate)
        return gate

    def task(self, coro, name):
        task = asyncio.create_task(coro, name=name)
        self.tasks.append(task)
        return task

    def call(self, mode, signal=None):
        return self.task(self.client.call_tool("echo", {"mode": mode}, signal or AbortSignal()), mode)

    async def seen(self, mode):
        await asyncio.wait_for(self.note("seen/" + mode).wait(), 10)

    def write_at(self, writer, data):
        rpc = json.loads(data)
        method = rpc["method"]
        self.last_write[writer] = rpc
        self.note("write/" + method).set()
        if self.case == "fail-start-initialized-write" and method == "notifications/initialized":
            raise BrokenPipeError("initialized write fixture")
        self.write(writer, data)

    async def capture(self, *args, **kwargs):
        transport, protocol = await self.spawn(*args, **kwargs)
        pipes = [transport.get_pipe_transport(fd).get_extra_info("pipe") for fd in range(3)]
        self.children.append((transport, pipes))
        if self.stderr_eof_gate is not None and len(self.children) == 1:
            gate = self.stderr_eof_gate
            read = protocol.stderr.read

            async def read_to_eof(size):
                data = await read(size)
                if not data:
                    await gate.hold()
                return data

            self.patch.setattr(protocol.stderr, "read", read_to_eof)
        return transport, protocol

    def stopped(self, index=0):
        transport, pipes = self.children[index]
        return transport.get_returncode() is not None and all(pipe.closed for pipe in pipes)

    async def setup_gate(self, stage):
        gate = self.gate()
        if stage == "prepare":
            real = RotatingStderrLog._prepare

            def prepare(cls, path):
                log = real(path)
                self.logs.append((log._directory_fd, log._lock_fd))
                self.prepared.append(log)
                gate.hold_worker()
                return log

            # test-contract: seam hold real log descriptors at worker hand-back.
            self.patch.setattr(RotatingStderrLog, "_prepare", classmethod(prepare))
        elif stage in {"spawn", "initialize"}:
            async def spawn(*args, **kwargs):
                transport, protocol = await self.capture(*args, **kwargs)
                if not gate.entered.is_set():
                    if stage == "spawn":
                        await gate.hold()
                    else:
                        read = protocol.stdout.read

                        async def held_read(size):
                            data = await read(size)
                            if not gate.entered.is_set():
                                await gate.hold()
                            return data

                        self.patch.setattr(protocol.stdout, "read", held_read)
                return transport, protocol

            self.patch.setattr(self.loop, "subprocess_exec", spawn)
        elif stage == "initialized-drain":
            self.hold_write(gate, "notifications/initialized")
        return gate

    def hold_write(self, gate, method, mode=None):
        async def drain(writer):
            rpc = self.last_write.get(writer, {})
            if rpc.get("method") == method and (mode is None or rpc["params"]["arguments"]["mode"] == mode):
                await gate.hold()
            await self.drain(writer)

        self.patch.setattr(asyncio.StreamWriter, "drain", drain)

    def gate_spill(self, stage, *, fail=False, all_files=False, hold_release=False):
        gate = self.gate()
        temporary = self.store.temporary_file
        original_reserve = self.store.reserve_transient
        original_release = self.store.release_transient
        if stage == "reserve":
            def reserve(count):
                gate.hold_worker()
                return original_reserve(count)

            self.patch.setattr(self.store, "reserve_transient", reserve)
            return gate

        def release(count):
            if stage == "release" and hold_release and self.handles:
                gate.hold_worker()
            original_release(count)
            if stage == "release" and self.handles and not hold_release:
                raise OSError("release fixture")

        if stage == "release":
            self.patch.setattr(self.store, "release_transient", release)

        @contextlib.contextmanager
        def tracked():
            with temporary() as file:
                # The initialize reply also spills; it is not the tested response.
                if not self.note("write/notifications/initialized").is_set():
                    yield file
                    return
                self.handles.append(file)
                armed = all_files or len(self.handles) == 1
                if stage == "append" and armed:
                    real_write = file.write

                    def write(data):
                        gate.hold_worker()
                        return real_write(data)

                    file.write = write
                if stage == "parse" and armed:
                    real_read = file.read

                    def read(*args):
                        if fail:
                            raise OSError("parse fixture")
                        gate.hold_worker()
                        return real_read(*args)

                    file.read = read
                try:
                    yield file
                finally:
                    if stage == "disposal" and armed:
                        gate.hold_worker()

        self.patch.setattr(self.store, "temporary_file", tracked)
        return gate

    async def cleanup(self):
        for gate in self.gates:
            gate.open()
        if await asyncio.to_thread(self.pid_path.exists):
            pid = int(await asyncio.to_thread(self.pid_path.read_text))
            with contextlib.suppress(ProcessLookupError):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    os.kill(pid, signal.SIGKILL)  # published, but not yet escaped
        try:
            await asyncio.wait_for(self.client.close(), 10)
            if self.tasks:
                await asyncio.wait_for(asyncio.gather(*self.tasks, return_exceptions=True), 10)
        finally:
            for transport, _ in self.children:
                if transport.get_returncode() is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(transport.get_pid(), signal.SIGKILL)
                transport.close()
            await _until(lambda: all(self.stopped(i) for i in range(len(self.children))), "fixture forced cleanup")
            if self.registry is not None:
                try:
                    await asyncio.wait_for(self.registry.close(), 10)
                finally:
                    if self.session is not None:
                        await asyncio.to_thread(self.session.close)
            else:
                self.store.close()
            # On the base, canceled prepare can lose the opened log before spawn.
            if not self.children:
                for log in self.prepared:
                    await asyncio.wait_for(log.close(), 10)


def _fd_open(fd):
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [case for group in _LIFECYCLE.values() for case in group.split()])
async def test_stdio_generation_lifecycle(case, tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    with monkeypatch.context() as patch:
        f = _Lifecycle(case, tmp_path, patch)
        unhandled = []
        previous = f.loop.get_exception_handler()
        f.loop.set_exception_handler(lambda _, context: unhandled.append(context))
        try:
            if case.startswith(("duplicate-", "close-during-", "cancel-connect-", "cancel-joiner", "fail-start-")):
                await _startup_case(f)
            elif case.startswith(("cancel-close-", "fail-stop-", "log-writer-held")):
                await _stop_case(f)
            elif case.startswith(("spill-", "borrowed-ledger-", "late-slot-", "success-")):
                await _spill_case(f)
            else:
                await _call_case(f)
        finally:
            try:
                await f.cleanup()
            finally:
                f.loop.set_exception_handler(previous)
        assert not unhandled


_TERMINAL_FAULTS = [
    *((stage, "complete-eof") for stage in ("append", "parse", "disposal", "release")),
    *((stage, "malformed-retry") for stage in ("disposal", "release")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("stage", "trigger"), _TERMINAL_FAULTS)
async def test_stdio_terminal_settlement_ignores_held_worker(
    stage, trigger, tmp_path, monkeypatch
):
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    case = f"terminal-{stage}-{trigger}"
    with monkeypatch.context() as patch:
        f = _Lifecycle(case, tmp_path, patch)
        try:
            await _done(f.task(f.client.connect(), "connect"))
            gate = f.gate_spill(stage, hold_release=True)
            call = f.call("matched-line" if trigger == "complete-eof" else "malformed")
            await asyncio.wait_for(gate.entered.wait(), 10)

            if trigger == "complete-eof":
                await _until(
                    lambda: f.client.protocol_version is None,
                    "stdout EOF did not close admission",
                    3,
                )
                gate.open()
            else:
                result = await _done(call)
                assert "invalid MCP JSON" in result["content"][0]["text"]
                call = f.call("echo")

            result = await _done(call)
            if trigger == "complete-eof":
                assert result["content"][0]["text"] == "x" * 192
            else:
                assert result["isError"]
            assert f.client.protocol_version is None, "terminal generation still admitted calls"
            if trigger == "malformed-retry":
                await _done(f.task(f.client.connect(), "reconnect after malformed frame"))
                assert (await _done(f.call("echo")))["content"][0]["text"] == "ok"
        finally:
            await f.cleanup()


async def _startup_case(f):
    case = f.case
    client = f.client
    if case.startswith("fail-start-"):
        stage = case.removeprefix("fail-start-")
        if stage == "prepare":
            async def no_log(*_):
                raise OSError("prepare fixture")

            f.patch.setattr(RotatingStderrLog, "prepare", no_log)
        elif stage == "spawn":
            async def no_spawn(*_, **__):
                raise OSError("spawn fixture")

            f.patch.setattr(f.loop, "subprocess_exec", no_spawn)
        elif stage.startswith("missing-"):
            async def incomplete(*args, **kwargs):
                transport, proto = await f.capture(*args, **kwargs)
                setattr(proto, stage.removeprefix("missing-"), None)
                return transport, proto

            f.patch.setattr(f.loop, "subprocess_exec", incomplete)
        startup = f.task(client.connect(), case)
        await asyncio.wait({startup}, timeout=10)
        assert startup.done() and startup.exception() is not None, "failed startup published ready"
        assert client.protocol_version is None
        if stage in {"initialize", "initialized-write"}:
            with pytest.raises(MCPTransportError, match="closed"):
                await _done(f.task(client.connect(), "terminal reconnect"))
        await _until(lambda: all(f.stopped(i) for i in range(len(f.children))), "failed startup leaked pipes")
        return

    offset = len(f.children)
    stage = case.rsplit("-during-", 1)[-1] if case.startswith("close-during-") else case.removeprefix("cancel-connect-")
    if case.startswith("duplicate-") or case == "cancel-joiner":
        stage = "initialize" if case == "duplicate-start-ready" else "spawn"
    gate = await f.setup_gate(stage)
    first = f.task(client.connect(), "first connect")
    await asyncio.wait_for(gate.entered.wait(), 10)
    if case.startswith("duplicate-") or case == "cancel-joiner":
        second = f.task(client.connect(), "second connect")
        if case == "cancel-joiner":
            await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await _done(first)
        else:
            done, _ = await asyncio.wait({second}, timeout=0.01)
            assert not done, "duplicate connect returned before initialize completed"
        gate.open()
        await _done(second)
        if case != "cancel-joiner":
            await _done(first)
        assert len(f.children) == offset + 1, "duplicate connect launched another child"
        assert (await _done(f.task(client.list_tools(), "list after join")))[0].name == "echo"
    else:
        if case.startswith("close-during-"):
            close = f.task(client.close(), "close during startup")
            duplicate = f.task(client.close(), "duplicate close during startup")
            await _done(close)
            await _done(duplicate)
        else:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await _done(first)
        gate.open()
        if case.startswith("close-during-"):
            await asyncio.wait({first}, timeout=10)
            assert first.done() and first.exception() is not None, "closed startup published ready"
        await _until(lambda: all(not _fd_open(fd) for pair in f.logs for fd in pair), "prepared log not closed")
        await _until(lambda: all(f.stopped(i) for i in range(len(f.children))), "startup child not disposed")
        assert client.protocol_version is None
        if stage != "initialized-drain":
            assert not f.note("write/notifications/initialized").is_set()


async def _call_case(f):
    case = f.case
    if case == "cancel-reconnect-old-join":
        f.stderr_eof_gate = f.gate()
    await _done(f.task(f.client.connect(), "connect"))
    if case.startswith("close-after-"):
        await _done(f.task(f.client.close(), case))
    elif case == "cancel-reconnect-old-join":
        gate = f.stderr_eof_gate
        abort = AbortSignal()
        call = f.call("wait", abort)
        await f.seen("wait")
        abort.abort()
        await asyncio.wait_for(gate.entered.wait(), 10)
        rejoin = f.task(f.client.connect(), "cancel reconnect join")
        assert not (await asyncio.wait({rejoin}, timeout=0.01))[0]
        rejoin.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _done(rejoin)
        gate.open()
        assert await _done(call) == canceled_result()
        await _done(f.task(f.client.connect(), "replacement"))
        assert len(f.children) == 2
        assert f.stopped()
    else:
        stage = case.rsplit("-", 1)[-1]
        abort = AbortSignal()
        peer = None
        if stage in {"lock", "drain"}:
            gate = f.gate()
            f.hold_write(gate, "tools/call", "peer" if stage == "lock" else "wait")
            if stage == "lock":
                peer = f.call("peer")
                await asyncio.wait_for(gate.entered.wait(), 10)
            lock_waiting = asyncio.Event()
            if stage == "lock":
                acquire = asyncio.Lock.acquire

                async def observe_lock(lock):
                    if lock.locked():
                        lock_waiting.set()
                    return await acquire(lock)

                f.patch.setattr(asyncio.Lock, "acquire", observe_lock)
            call = f.call("wait", abort)
            if stage == "drain":
                await asyncio.wait_for(gate.entered.wait(), 10)
            else:
                await asyncio.wait_for(lock_waiting.wait(), 10)
        elif case == "cancel-call-failure-join":
            gate = f.gate_spill("disposal")
            call = f.call("eof", abort)
            await asyncio.wait_for(gate.entered.wait(), 10)
        elif case == "cancel-call-abort-join":
            gate = f.gate_spill("parse")
            call = f.call("big", abort)
            await asyncio.wait_for(gate.entered.wait(), 10)
            abort.abort()
            await _until(lambda: bool(f.failures), "abort did not start")
        else:
            if case == "abort-response":
                peer = f.call("peer")
                await f.seen("peer")
            call = f.call("wait", abort)
            await f.seen("wait")
        if case.startswith("cancel-call-"):
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await _done(call, 0.3)
            if case == "cancel-call-response":
                assert (await _done(f.call("echo")))["content"][0]["text"] == "ok"
                assert not f.failures
            return
        abort.abort()
        assert await _done(call) == canceled_result()
        if peer is not None:
            assert "restarted" in (await _done(peer))["content"][0]["text"]
        assert f.stopped()
        await _done(f.task(f.client.connect(), "reconnect"))
        assert len(f.children) == 2
        assert (await _done(f.call("echo")))["content"][0]["text"] == "ok"
    assert f.stopped()
    if case in _INHERITED:
        os.kill(int(f.pid_path.read_text()), 0)


async def _registry_lock_case(f):
    gate = f.gate()
    child_directory = spill_module.child_directory
    parent_fds = []
    pinned = []

    @contextlib.contextmanager
    def hold_directory(parent_fd, name, **kwargs):
        parent_fds.append(parent_fd)
        original = os.fstat(parent_fd)
        gate.hold_worker()
        actual = os.fstat(parent_fd)
        pinned.append((actual.st_dev, actual.st_ino) == (original.st_dev, original.st_ino))
        with child_directory(parent_fd, name, **kwargs) as fd:
            yield fd

    # test-contract: seam lazy open uses the borrowed directory under the real spill lock.
    f.patch.setattr(spill_module, "child_directory", hold_directory)
    await _done(f.task(f.client.connect(), "connect"))
    f.call("big")
    await asyncio.wait_for(gate.entered.wait(), 10)
    await _done(f.task(f.client.close(), "detach spill acquisition"))
    probe = _client("independent", _lifecycle_source(f.case, f.pid_path))
    # Off-loop watchdog: the bad implementation can reach the assertion.
    watchdog = threading.Timer(5, gate.thread_release.set)
    try:
        await _done(f.task(probe.connect(), "independent connection"))
        watchdog.start()
        closing = f.task(f.registry.close(), "close registry during spill acquisition")
        probe_result = await _done(f.task(probe.call_tool("echo", {}, AbortSignal()), "independent echo"), 6)
        assert probe_result["content"][0]["text"] == "ok"
        await _done(closing, 6)
        assert not gate.thread_release.is_set(), "registry close waited for the spill filesystem lock"
        assert parent_fds != [f.session.directory_fd]
        await asyncio.to_thread(f.session.close)
    finally:
        watchdog.cancel()
        gate.open()
        await _done(f.task(probe.close(), "close independent client"))
    await _done(f.task(f.registry.close(), "settle detached registry spill"))
    assert pinned == [True], "in-flight filesystem work lost its directory after session close"
    assert not f.store._transient_bytes


async def _reclaim_reconnect_case(f):
    gate = f.gate()
    config = f.client.config
    mount = await asyncio.wait_for(mount_mcp_servers(
        f.registry, MCPConfig(f.pid_path.with_suffix(".json"), {config.name: config}),
    ), 10)
    watchdog = threading.Timer(6, gate.thread_release.set)
    try:
        assert mount.statuses[config.name].state == "mounted"
        await asyncio.to_thread(f.store.write_bytes, "fixture", "retained", 0, b"x" * 200)
        budget = f.store._byte_budget
        budget.max_bytes = 350
        reclaim = budget._reclaim

        def held_reclaim(*args, **kwargs):
            gate.hold_worker()
            return reclaim(*args, **kwargs)

        # test-contract: seam hold real reclamation inside the reservation lock.
        f.patch.setattr(budget, "_reclaim", held_reclaim)
        f.task(mount.call_tool(config.name, "echo", {"mode": "big"}, AbortSignal()), "spilled actor call")
        await asyncio.wait_for(gate.entered.wait(), 10)
        watchdog.start()
        reconnecting = f.task(mount.reconnect(config.name), "actor replacement")
        progressed = asyncio.Event()
        f.loop.call_soon(progressed.set)
        await asyncio.wait_for(progressed.wait(), 10)
        status = await _done(reconnecting, 8)
        assert not gate.thread_release.is_set(), "actor replacement waited on the reservation lock"
        assert status.state == "mounted"
    finally:
        watchdog.cancel()
        gate.open()
        await asyncio.wait_for(mount.close(), 10)


async def _spill_case(f):
    case = f.case
    if case == "borrowed-ledger-acquire-lock":
        await _registry_lock_case(f)
        return
    if case == "borrowed-ledger-reclaim-reconnect":
        await _reclaim_reconnect_case(f)
        return
    await _done(f.task(f.client.connect(), "connect"))
    if case in {"spill-eof-parse-held", "spill-malformed-disposal-held"}:
        eof = case == "spill-eof-parse-held"
        gate = f.gate_spill("parse" if eof else "disposal")
        peer = f.call("peer")
        await asyncio.wait_for(f.note("seen/peer").wait(), 10)
        call = f.call("matched" if eof else "malformed")
        await asyncio.wait_for(gate.entered.wait(), 10)
        for pending in (peer, call):
            result = await _done(pending)
            assert result["isError"]
            assert ("exited" if eof else "invalid MCP JSON") in result["content"][0]["text"]
        assert not f.handles[-1].closed
        if eof:
            assert f.stopped(), "terminal parse delayed transport teardown"
        gate.open()
        if not eof:
            await _done(f.task(f.client.connect(), "reconnect after malformed frame"))
            assert (await _done(f.call("echo")))["content"][0]["text"] == "ok"
        return
    if case == "spill-eof-unmatched":
        for mode in ("unmatched", "matched"):
            gate = f.gate_spill("disposal", all_files=True)
            call = f.call(mode)
            await asyncio.wait_for(gate.entered.wait(), 10)
            result = await _done(call)
            if mode == "unmatched":
                assert result["isError"] and "exited" in result["content"][0]["text"]
                assert f.stopped()
            else:
                assert result["content"][0]["text"] == "x" * 192
            file = f.handles[-1]
            assert not file.closed
            gate.open()
            await _until(lambda file=file: file.closed, "dispose final EOF spill")
            if mode == "unmatched":
                await _done(f.task(f.client.connect(), "reconnect after EOF"))
        return
    if case == "success-log-spill":
        f.gate_spill("observe")
        assert (await _done(f.call("log")))["isError"] is False
        assert (await _done(f.call("big")))["content"][0]["text"] == "x" * 192
        assert f.handles and all(file.closed for file in f.handles)
        assert not f.store._transient_bytes
        await _done(f.task(f.client.close(), "normal close"))
        assert f.stopped()
        assert await asyncio.to_thread(mcp_log_path("lifecycle").read_bytes) == b"before exit\nfinal partial"
        with pytest.raises(MCPTransportError, match="closed"):
            await _done(f.task(f.client.connect(), "terminal reconnect"))
        return
    if case in {"spill-limit", "spill-quota", "spill-eof-close", "spill-read-error"}:
        gate = f.gate_spill("disposal")
        if case == "spill-read-error":
            def read_failure(_):
                raise OSError("spill read fixture")

            f.patch.setattr(json, "load", read_failure)
            call = f.call("big")
        elif case == "spill-eof-close":
            call = f.call("eof")
        else:
            mode = case.removeprefix("spill-")
            if mode == "quota":
                f.store.configure_transient_limit(200)
            call = f.call("partial")
            await _until(lambda: bool(f.handles), "partial frame never spilled")
            # Hold the overflow append before admitting the unaffected peer.
            appended = f.gate()
            append = MCPCallEnvelope.append

            async def hold(envelope, data):
                if data.startswith(b"x" * 20):
                    await appended.hold()
                return await append(envelope, data)

            f.patch.setattr(MCPCallEnvelope, "append", hold)
            overflow = f.call(mode)
            await asyncio.wait_for(appended.entered.wait(), 10)
            peer = f.call("peer")
            await asyncio.sleep(0)
            appended.open()
        await asyncio.wait_for(gate.entered.wait(), 10)
        result = await _done(call)
        text = result["content"][0]["text"]
        expected = {"spill-limit": "response limit", "spill-quota": "spill budget",
                    "spill-eof-close": "invalid MCP JSON", "spill-read-error": "reader failed"}
        assert expected[case] in text
        if case in {"spill-limit", "spill-quota"}:
            assert expected[case] in (await _done(overflow))["content"][0]["text"]
            assert "restarted" in (await _done(peer))["content"][0]["text"]
        await _done(f.task(f.client.close(), "close with held spill"))
        assert f.store._transient_bytes > 0 and not f.handles[0].closed
    elif case.startswith("borrowed-ledger-"):
        reserve = case.endswith("reserve")
        gate = f.gate_spill("reserve" if reserve else "disposal")
        call = f.call("big")
        await asyncio.wait_for(gate.entered.wait(), 10)
        before = f.store._byte_budget._used_bytes
        assert before > 0 if not reserve else before == 0
        await _done(f.task(f.client.close(), "close borrowed client"))
        await _done(f.task(f.registry.close(), "close real registry"))
        assert f.store._byte_budget._used_bytes == 0
        gate.open()
        await _done(call)
        with pytest.raises(RuntimeError, match="closed"):
            f.store.reserve_transient(1)
        f.store.release_transient(1)
        assert f.store._byte_budget._used_bytes == 0
    else:
        full = case == "late-slot-full"
        if full:
            f.store.configure_transient_limit(1024)
        gate = f.gate_spill("disposal" if full else case.rsplit("-", 1)[-1])
        abort = AbortSignal()
        call = f.call("big", abort)
        await asyncio.wait_for(gate.entered.wait(), 10)
        abort.abort()
        assert await _done(call) == canceled_result()
        assert f.stopped()
        assert f.store._transient_bytes > 0 and not f.handles[0].closed
        # The same limits apply, but the new generation does not use the old file.
        await _done(f.task(f.client.connect(), "replacement while old spill held"))
        assert (await _done(f.call("echo")))["content"][0]["text"] == "ok"
        if full:
            second = f.gate_spill("disposal", all_files=True)
            abort = AbortSignal()
            call = f.call("big", abort)
            await asyncio.wait_for(second.entered.wait(), 10)
            abort.abort()
            assert await _done(call) == canceled_result()
            assert f.stopped(1)
            with pytest.raises(MCPTransportError, match="cleanup"):
                await _done(f.task(f.client.connect(), "late slot full"))
            assert len(f.children) == 2
            gate.open()
            # The old worker owns its charge until disposal ends.
            await _until(lambda: f.handles[0].closed, "first late handle")
            await _until(lambda: f.store._transient_bytes < 500, "first late reservation")
            await _done(f.task(f.client.connect(), "retry after late slot freed"))
            assert len(f.children) == 3 and not f.handles[-1].closed
            second.open()
            await _until(lambda: not f.store._transient_bytes, "both late reservations")
        else:
            gate.open()
            await _until(lambda: not f.store._transient_bytes, "late file reservation")
            assert f.handles[0].closed and len(f.failures) == 1
    gate.open()
    await _until(lambda: not f.store._transient_bytes, "transient reservation returned")
    assert all(file.closed for file in f.handles)


async def _stop_case(f):
    case = f.case
    stage = case.removeprefix("cancel-close-").removeprefix("fail-stop-")
    gate = f.gate()
    close_store = SpillStore.close
    if stage == "owned-store-close":
        def store_close(store):
            if store is not f.store:
                if case.startswith("fail-"):
                    f.loop.call_soon_threadsafe(gate.entered.set)
                    close_store(store)
                    raise OSError("store close fixture")
                gate.hold_worker()
            close_store(store)

        f.patch.setattr(SpillStore, "close", store_close)
    if stage == "stderr-grace":
        f.stderr_eof_gate = gate
    await _done(f.task(f.client.connect(), "connect"))
    child, _ = f.children[0]
    protocol = child.get_protocol()
    if stage in {"term", "kill"} and case.startswith("cancel-close-"):
        real_exit = protocol.process_exited

        async def exit_later():
            await gate.hold()
            real_exit()

        f.patch.setattr(protocol, "process_exited", lambda: f.task(exit_later(), "watcher exit"))
    if stage in {"log-write", "log-writer-held", "log"}:
        write = RotatingStderrLog._append

        def append(log, data, dropped):
            f.logs.append((log._directory_fd, log._lock_fd))
            if case.startswith("fail-"):
                f.loop.call_soon_threadsafe(gate.entered.set)
                raise OSError("log writer fixture")
            if not gate.thread_release.is_set():
                gate.hold_worker()
            return write(log, data, dropped)

        # test-contract: seam hold or fault a real stderr writer with fds open.
        f.patch.setattr(RotatingStderrLog, "_append", append)
        call = f.call("log")
        await asyncio.wait_for(gate.entered.wait(), 10)
        assert await _done(call) is not None
    elif stage in {"reader-spill", "spill-dispose", "spill-release"}:
        gate = f.gate_spill({"reader-spill": "parse", "spill-dispose": "disposal",
                             "spill-release": "release"}[stage])
        call = f.call("big")
        if stage != "spill-release":
            await asyncio.wait_for(gate.entered.wait(), 10)
        else:
            assert (await _done(call))["isError"] is True
    if case.startswith("fail-stop-"):
        abort = AbortSignal()
        call = f.call("wait", abort)
        if stage not in {"log", "spill-release"}:
            await f.seen("wait")
        state = []

        def fail_once(real):
            def fail(*args):
                if not state:
                    state.append(True)
                    raise OSError("stop fixture")
                return real(*args)
            return fail

        if stage in {"term", "kill"}:
            send = os.killpg
            signum = signal.SIGTERM if stage == "term" else signal.SIGKILL
            inject = fail_once(send)
            f.patch.setattr(os, "killpg", lambda pid, sig: inject(pid, sig) if sig == signum else send(pid, sig))
        elif stage == "stdin-abort":
            pipe = child.get_pipe_transport(0)
            f.patch.setattr(pipe, "abort", fail_once(pipe.abort))
        elif stage == "pipe-close":
            f.patch.setattr(child, "close", fail_once(child.close))
        elif stage == "failure-sink":
            f.client.set_failure_sink(fail_once(f.failures.append))
        abort.abort()
        result = await _done(call)
        assert result["isError"]
        if stage not in {"log", "spill-release"}:
            assert result == canceled_result()
        await _done(f.task(f.client.close(), case))
        assert f.stopped()
        if stage in {"term", "kill", "stdin-abort", "pipe-close", "failure-sink"}:
            assert state, "fault was not exercised"
        return
    closing = asyncio.Event()

    async def begin_close():
        closing.set()
        await f.client.close()

    close = f.task(begin_close(), case)
    await asyncio.wait_for(closing.wait(), 10)
    await asyncio.wait_for(gate.entered.wait(), 10)
    if case == "log-writer-held":
        await _done(close)
        await _done(f.task(f.client.close(), "expired duplicate close"), 0.3)
        assert f.stopped()
        assert all(_fd_open(fd) for fd in f.logs[0]), "close revoked fds from a live writer"
    else:
        close.cancel()
        if not close.done():
            with pytest.raises(asyncio.CancelledError):
                await _done(close)
        duplicate = f.task(f.client.close(), "duplicate close")
        assert not (await asyncio.wait({duplicate}, timeout=0.01))[0], "duplicate close returned before the active stop finished"
    gate.open()
    if case != "log-writer-held":
        await _done(duplicate)
    if f.logs:
        await _until(lambda: all(not _fd_open(fd) for pair in f.logs for fd in pair), "worker log still open")
        assert await asyncio.to_thread(mcp_log_path("lifecycle").read_bytes) == b"before exit\nfinal partial"
    await _until(f.stopped, "stop did not dispose pipes")
    await _until(lambda: not f.store._transient_bytes, "cleanup did not release spill")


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
    mount = None
    try:
        mount = await asyncio.wait_for(mount_mcp_servers(
            registry,
            MCPConfig(tmp_path / "mcp.json", {"deadline": config}),
        ), 10)
        expected = make_error_result("MCP tool deadline__echo exceeded the 300s deadline")
        if deadline_type is not None:
            mount._actors["deadline"]._deadline_clock = clock
        mount._clients["deadline"].set_notification_sink(
            lambda _method: notification_seen.set()
        )
        results = await asyncio.wait_for(asyncio.gather(
            mount.call_tool("deadline", "echo", {"call": 1}, signals[0]),
            mount.call_tool("deadline", "echo", {"call": 2}, signals[1]),
        ), 10)
        assert results == [expected, expected]
        clock_offset = 0.0
        follow_up = await asyncio.wait_for(mount.call_tool("deadline", "echo", {}), 10)
        assert follow_up["content"][0]["text"] == "ok"
        assert mount.statuses["deadline"].state == "mounted"
        assert launches.read_text() == "2"
    finally:
        try:
            if abort_on_base is not None:
                abort_on_base.cancel()
                await asyncio.wait_for(asyncio.gather(abort_on_base, return_exceptions=True), 10)
            if mount is not None:
                await asyncio.wait_for(mount.close(), 10)
        finally:
            await asyncio.wait_for(registry.close(), 10)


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
        results = await asyncio.wait_for(asyncio.gather(
            client.call_tool("echo", {"n": 1}, AbortSignal()),
            client.call_tool("echo", {"n": 2}, AbortSignal()),
        ), 10)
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
        results = await asyncio.wait_for(asyncio.gather(
            client.call_tool("echo", {"n": 1}, AbortSignal()),
            client.call_tool("echo", {"n": 2}, AbortSignal()),
        ), 10)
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
    write_request = asyncio.StreamWriter.write

    def observe_write(writer, data):
        nonlocal write_count
        write_request(writer, data)
        if b'"method":"tools/call"' in data:
            write_count += 1
            if write_count == 3:
                writes_complete.set()

    monkeypatch.setattr(asyncio.StreamWriter, "write", observe_write)
    first_signal = AbortSignal()
    second_signal = AbortSignal()
    try:
        await client.connect()
        first = asyncio.create_task(client.call_tool("echo", {"n": 1}, first_signal))
        second = asyncio.create_task(client.call_tool("echo", {"n": 2}, second_signal))
        displaced = asyncio.create_task(
            client.call_tool("echo", {"n": 3}, AbortSignal())
        )
        await asyncio.wait_for(writes_complete.wait(), 10)
        first_signal.abort()
        second_signal.abort()
        results = await asyncio.wait_for(asyncio.gather(first, second, displaced), 10)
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
    try:
        await client.connect()
        results = await asyncio.wait_for(asyncio.gather(
            client.call_tool("echo", {"n": 1}, AbortSignal()),
            client.call_tool("echo", {"n": 2}, AbortSignal()),
        ), 10)
        expected = make_error_result(
            f"MCP tool single__echo exceeded the {LIMIT} bytes response limit"
        )
        assert results == [expected, expected]
        assert client.protocol_version is None
        assert len(failures) == 1
        assert spill._transient_bytes == 0
    finally:
        await client.close()
        spill.close()


@pytest.mark.asyncio
async def test_valid_large_stdio_frame_parse_allows_event_loop_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spill = SpillStore()
    client = _client("parse", _server_source("        continue"), spill_store=spill)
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
    real_load = json.load

    def observed_load(handle):
        parse_threads.append(threading.get_ident())
        if threading.get_ident() != main_thread:
            loop.call_soon_threadsafe(heartbeat.set)
            assert heartbeat.wait(3)
        return real_load(handle)

    monkeypatch.setattr(stdio_module.json, "load", observed_load)
    try:
        await asyncio.wait_for(client.connect(), 10)
        async with contextlib.aclosing(client._read_messages(stream, client._current)) as frames:
            assert (await asyncio.wait_for(anext(frames), 10)).value == json.loads(frame)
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
        self.handle.close()


@pytest.mark.asyncio
async def test_tiny_stdio_reads_keep_spill_writes_and_frame_accounting_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spill = SpillStore()
    temporary = _CountingTemporary()
    client = _client("tiny-reads", _server_source("        continue"), spill_store=spill)
    data = (
        json.dumps(
            {"jsonrpc": "2.0", "method": "notifications/progress", "padding": "x" * 200}
        ).encode()
        + b"\n"
    )

    try:
        await asyncio.wait_for(client.connect(), 10)
        monkeypatch.setattr(spill, "temporary_file", lambda: temporary)
        async with contextlib.aclosing(client._read_messages(_OneByteReader(data), client._current)) as frames:
            frame = await asyncio.wait_for(anext(frames), 10)
            assert temporary.handle.write_count == 1
            assert frame.total_bytes == len(data)
            assert frame.bytes_by_pending_id == {}
    finally:
        await client.close()
        spill.close()
