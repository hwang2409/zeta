"""Run the pinned Javy guest. No default WASI or process file descriptors."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import struct
import threading
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import Future
from functools import lru_cache
from importlib import import_module, metadata, resources
from importlib.util import find_spec
from typing import Any

from ...core.context_parts.code_audit import MAX_NESTED_CALLS

VERSION = "50.0.1"
SHA256 = "35a481386b3bc7e6725b00e06dddeda4ea4e9e5c86330cd1f666a1d0bc0fde8b"
WASI = "wasi_snapshot_preview1"
IMPORTS = {
    "random_get": "ii", "environ_get": "ii", "environ_sizes_get": "ii",
    "clock_time_get": "iIi", "fd_close": "i", "fd_fdstat_get": "ii",
    "fd_read": "iiii", "fd_seek": "iIii", "fd_write": "iiii", "proc_exit": "i",
}
FRAME = 64 * 1024
OUTPUT_INPUT_LIMIT = 1024 * 1024
NESTED_TOOL_ERROR_LIMIT = 1024
_TRUNCATED_SUFFIX = "… [truncated]"
# UTF-8 bytes of the call requests the bridge sends in one batch; it splits larger batches.
REQUEST_LIMIT = 1024 * 1024
MEMORY = 32 * 1024**2
FUEL = 60 * 10**9
GuestCall = tuple[str, dict[str, Any], int]
ERROR_NAMES = frozenset({
    "Error", "TypeError", "ReferenceError", "SyntaxError", "RangeError", "URIError", "EvalError",
    "InternalError", "AggregateError", "ToolError", "ToolDenied", "AbortError",
})
_POSITION = re.compile(r"function\.mjs:(\d+):(\d+)")
_QUOTED = re.compile(r"'([^']{3,})'|\"([^\"]{3,})\"")
ApprovalWait = Callable[[bool], None]
WallLeft = Callable[[], float]
Dispatch = Callable[[str, dict[str, Any], int, ApprovalWait, WallLeft], Awaitable[dict[str, object]]]


class GuestError(ValueError):
    def __init__(self, message: str, *, call_index: int | None = None) -> None:
        super().__init__(message)
        self.call_index = call_index


RUNTIME_MISSING = (
    "the code tool is off: this zeta install lacks its wasmtime dependency. "
    "Run `uv tool upgrade --reinstall zeta` (it keeps your extras), then restart zeta."
)


@lru_cache(maxsize=1)
def missing_runtime_notice() -> str | None:
    """Check once per process, without importing, that the guest runtime is installed.

    wasmtime is a base dependency, but an editable tool install does not re-sync
    when pyproject.toml changes, so an older install can lack it.
    """
    return None if find_spec("wasmtime") is not None else RUNTIME_MISSING


def _config(wasm: Any) -> Any:
    config = wasm.Config()
    config.epoch_interruption = True
    config.consume_fuel = True
    return config


@lru_cache(maxsize=1)
def load_guest() -> tuple[Any, bytes, str]:
    """Compile the Javy artifact once per process, off the owning event loop.

    A Cranelift compile costs about 200 ms and a burst of native memory, so each
    call deserializes this in-memory compiled code into its own Engine instead.
    The compiled code holds no instance state; every call still gets a fresh
    Engine (epoch interrupts stay per call), Store, memory and instance.
    """
    try:
        wasm = import_module("wasmtime")
        version = metadata.version("wasmtime")
    except ImportError as exc:
        raise GuestError(RUNTIME_MISSING) from exc
    if version != VERSION:
        raise GuestError(f"code mode requires wasmtime=={VERSION}")
    files = resources.files(__package__)
    artifact = files.joinpath("javy-plugin-v9.1.0.wasm").read_bytes()
    if hashlib.sha256(artifact).hexdigest() != SHA256:
        raise GuestError("Javy artifact hash mismatch")
    with wasm.Engine(_config(wasm)) as engine, wasm.Module(engine, artifact) as module:
        _check_imports(module)
        compiled = module.serialize()
    return wasm, compiled, files.joinpath("bridge.js").read_text(encoding="utf-8")


def _check_imports(module: Any) -> None:
    actual = [
        (imp.module, imp.name, tuple(map(str, imp.type.params)), tuple(map(str, imp.type.results)))
        for imp in module.imports
    ]
    expected = [
        (WASI, name, tuple("i32" if c == "i" else "i64" for c in params),
         () if name == "proc_exit" else ("i32",))
        for name, params in IMPORTS.items()
    ]
    if actual != expected:
        raise GuestError("Javy import ABI mismatch")


def _json_loads(data: str | bytes) -> Any:
    value = json.loads(data)
    remaining = 32768
    stack = [(0, value)]
    while stack:
        depth, item = stack.pop()
        remaining -= 1
        if depth > 64 or remaining < 0:
            raise GuestError("JSON exceeds depth or node limit")
        if isinstance(item, float) and not math.isfinite(item):
            raise GuestError("JSON numbers must be finite")
        if isinstance(item, (dict, list)):
            children = item.values() if isinstance(item, dict) else item
            stack.extend((depth + 1, child) for child in children)
    return value


def _script_position(text: str, header: int, *, column: bool = True) -> str:
    """Map the first script frame of a Javy stack or compile error to script coordinates.

    The script starts on line 1 after the loader header; Javy counts line 1 columns from 0.
    Compile errors carry a column of the enclosing function, so they report only the line.
    """
    for match in _POSITION.finditer(text):
        line, col = int(match[1]), int(match[2])
        if not column:
            return f" (line {line})"
        if line > 1:
            return f" (line {line}:{col})"
        if col >= header:
            return f" (line 1:{col - header + 1})"
    return ""


def _strings(value: object) -> list[str]:
    stack, found = [value], []
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, dict):
            found.extend(item)
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def _holds_tool_text(message: str, replies: list[bytes]) -> bool:
    """True when the message repeats nested result text: a script may copy it there."""
    texts = []
    for reply in replies:
        texts.extend(_strings(json.loads(reply[4:])))
    text = "\0".join(texts)
    # 24 chars: shorter runs match ordinary words in read source files and hide plain engine messages.
    parts = [message[i:i + 24] for i in range(max(1, len(message) - 23))] if len(message) >= 3 else []
    parts += [a or b for a, b in _QUOTED.findall(message)]
    return any(part in text for part in parts)


def _bound_utf8(text: str, limit: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text
    suffix = _TRUNCATED_SUFFIX.encode("utf-8")
    return encoded[:max(0, limit - len(suffix))].decode("utf-8", errors="ignore") + _TRUNCATED_SUFFIX


def _uncaught(report: dict[str, Any], header: int, replies: list[bytes]) -> GuestError:
    """One bounded report for an uncaught script error; unselected tool text never leaks."""
    name = report["name"] if report["name"] in ERROR_NAMES else "Error" if report["name"] else "value"
    where = _script_position(report["stack"], header)
    if report["tool"]:
        index = report["tool"]
        reply = json.loads(replies[index - 1][4:]) if 1 <= index <= len(replies) else {}
        error = reply.get("error")
        diagnostic = reply.get("diagnostic")
        if isinstance(error, dict) and error.get("name") in ERROR_NAMES:
            name = error["name"]
            bounded = _bound_utf8(diagnostic, NESTED_TOOL_ERROR_LIMIT).rstrip("\n") if isinstance(diagnostic, str) else ""
            text = f"uncaught {name}{where}"
            return GuestError(f"{text}: {bounded}" if bounded else text, call_index=index)
        return GuestError(f"uncaught {name}{where}")
    message = report["message"][:256]
    if name == "InternalError" and message == "out of memory":
        return GuestError(f"code mode ran out of memory (limit {MEMORY // 1024**2} MiB){where}")
    if _holds_tool_text(message, replies):
        return GuestError(f"uncaught {name}{where}; its message repeats tool output and is not shown")
    return GuestError(f"uncaught {name}{where}: {message}")


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode(errors="backslashreplace")


def _framed(value: object) -> bytes:
    data = _json_bytes(value)
    return struct.pack("<I", len(data)) + data


def _nested_call(text: str) -> tuple[str, dict[str, Any]] | str:
    """One parsed call request, or the rejection only this call gets."""
    try:
        call = _json_loads(text)
    except (ValueError, RecursionError):  # GuestError is a ValueError
        return "invalid nested call"
    if (not isinstance(call, dict) or set(call) != {"tool", "args"}
            or not isinstance(call["tool"], str) or len(call["tool"]) > 128
            or not isinstance(call["args"], dict)):
        return "invalid nested call"
    return call["tool"], call["args"]


class _Bridge:
    def __init__(self, request: Callable[[list[GuestCall]], list[bytes]], header: int) -> None:
        self.request = request
        self.header = header
        self.replies: list[bytes] = []
        self.calls = 0
        self.request_text: list[str] = []
        self.request_bytes = 0
        # Parsed calls of the batch being sent; a string is that call's rejection.
        self.batch: list[tuple[str, dict[str, Any]] | str] = []
        self.incoming = memoryview(b'{"event-loop":true,"simd-json-builtins":false}')
        self.frames = bytearray()
        self.output = b""
        self.pending_output = bytearray()
        self.stderr = bytearray()
        self.emitted = False
        self.running = False
        self.error: Exception | None = None

    def frame(self, payload: bytes) -> None:
        message = _json_loads(payload)
        if not isinstance(message, dict):
            raise GuestError("invalid bridge message")
        op = message.get("op")
        if op == "output" and set(message) == {"op", "text", "end"}:
            self._output(message["text"], message["end"])
            return
        if op == "error":
            if (set(message) != {"op", "name", "message", "stack", "tool"} or type(message["tool"]) is not int
                    or not all(isinstance(message[key], str) for key in ("name", "message", "stack"))):
                raise GuestError("invalid error report")
            raise _uncaught(message, self.header, self.replies)
        if self.incoming:
            raise GuestError("invalid call frame")
        if op == "call" and set(message) == {"op", "text", "end"}:
            self._call_part(message["text"], message["end"])
            return
        if message != {"op": "run"} or not self.batch or self.request_text:
            raise GuestError("invalid call frame")
        self._run()

    def _output(self, text: object, end: object) -> None:
        if not isinstance(text, str) or type(end) is not bool:
            raise GuestError("invalid output message")
        self.pending_output.extend(text.encode())
        if len(self.pending_output) > OUTPUT_INPUT_LIMIT:
            raise GuestError("output exceeds 1 MiB")
        if end:
            self.output = bytes(self.pending_output)
            self.pending_output.clear()
            self.emitted = True

    def _call_part(self, text: object, end: object) -> None:
        if not isinstance(text, str) or type(end) is not bool:
            raise GuestError("invalid call frame")
        self.request_bytes += len(text.encode(errors="surrogatepass"))
        if self.request_bytes > REQUEST_LIMIT:
            raise GuestError("tool requests exceed 1 MiB in one batch")
        self.request_text.append(text)
        if end:
            self.batch.append(_nested_call("".join(self.request_text)))
            self.request_text.clear()

    def _run(self) -> None:
        batch, self.batch, self.request_bytes = self.batch, [], 0
        calls: list[GuestCall] = []
        rejections: list[str | None] = []
        for call in batch:
            if isinstance(call, str):
                rejections.append(call)
            elif self.calls >= MAX_NESTED_CALLS:
                rejections.append(f"code mode allows at most {MAX_NESTED_CALLS} tool calls")
            else:
                self.calls += 1
                calls.append((*call, self.calls))
                rejections.append(None)
        results = self.request(calls) if calls else []
        # Rejections are host text, so only tool replies count as tool output.
        self.replies.extend(results)
        dispatched = iter(results)
        self.incoming = memoryview(b"".join(
            next(dispatched) if rejection is None else _framed({"ok": False, "rejected": rejection})
            for rejection in rejections
        ))

    def empty_environment(self, caller: Any, count: int, size: int) -> int:
        # Rust checks the environment before it prints a Javy exception to stderr.
        try:
            mem = caller.get("memory")
            length = mem.data_len(caller)
            if not (0 <= count <= length - 4 and 0 <= size <= length - 4):
                return 21  # EFAULT
            mem.write(caller, b"\0" * 4, count)
            mem.write(caller, b"\0" * 4, size)
        except Exception as exc:  # noqa: BLE001 - do not leak through Wasmtime's global trampoline
            self.error = exc
            return 29
        return 0

    def io(self, caller: Any, fd: int, table: int, num: int, out: int, *, reading: bool) -> int:
        if (reading and fd != 0) or (not reading and (fd not in (1, 2) or not self.running)):
            return 8  # EBADF
        if self.error is not None:
            return 29  # EIO
        mem = caller.get("memory")
        length = mem.data_len(caller)

        def span(ptr: int, size: int) -> None:
            if not 0 <= ptr <= ptr + size <= length:
                raise GuestError("bad guest memory range")

        try:
            if not 0 <= num <= 8:
                raise GuestError("too many iovecs")
            span(table, num * 8)
            span(out, 4)
            count = 0
            for ptr, size in struct.iter_unpack("<II", mem.read(caller, table, table + num * 8)):
                span(ptr, size)
                if reading:
                    size = min(size, len(self.incoming))
                    if size:
                        mem.write(caller, self.incoming[:size], ptr)
                        self.incoming = self.incoming[size:]
                elif fd == 2:
                    # Keep the start of Javy's exception report, never a host descriptor.
                    keep = min(size, 1024 - len(self.stderr))
                    if keep:
                        self.stderr.extend(mem.read(caller, ptr, ptr + keep))
                else:
                    if size > FRAME - len(self.frames):
                        raise GuestError("request frame too large")
                    self.frames.extend(mem.read(caller, ptr, ptr + size))
                count += size
            if not reading and fd == 1 and b"\n" in self.frames:
                if self.frames.count(b"\n") != 1 or self.frames[-1] != 10:
                    raise GuestError("invalid frame boundary")
                self.frame(self.frames[:-1])
                self.frames.clear()
            mem.write(caller, struct.pack("<I", count), out)
        except Exception as exc:  # noqa: BLE001 - never leak Python exceptions through Wasmtime's global trampoline
            self.error = exc
            return 29
        return 0


def _invoke(wasm: Any, engine: Any, module: Any, source: bytes, bridge: _Bridge, stop: threading.Event) -> bytes:
    with wasm.Store(engine) as store, wasm.Linker(engine) as linker:
        store.set_epoch_deadline(1)
        if stop.is_set():
            raise GuestError("code mode stopped")
        store.set_fuel(FUEL)
        store.set_limits(memory_size=MEMORY, memories=1, instances=2)
        # A native Wasm trap avoids wasmtime-py's process-global callback exception slot.
        with wasm.Module(engine, '(module (func (export "exit") (param i32) unreachable))') as trap:
            exit_function = wasm.Instance(store, trap, []).exports(store)["exit"]
            linker.define(store, WASI, "proc_exit", exit_function)
        for imp in module.imports:
            if imp.name == "proc_exit":
                continue
            if imp.name in ("fd_read", "fd_write"):
                def callback(caller, fd, table, num, out, reading=imp.name == "fd_read"):
                    return bridge.io(caller, fd, table, num, out, reading=reading)
                linker.define_func(WASI, imp.name, imp.type, callback, access_caller=True)
            elif imp.name == "environ_sizes_get":
                linker.define_func(WASI, imp.name, imp.type, bridge.empty_environment, access_caller=True)
            else:
                linker.define_func(WASI, imp.name, imp.type, lambda *_: 76)  # ENOTCAPABLE
        api = linker.instantiate(store, module).exports(store)
        mem = api["memory"]
        api["initialize-runtime"](store)
        if bridge.incoming:
            raise GuestError("Javy did not read its configuration")
        ptr = api["cabi_realloc"](store, 0, 0, 1, len(source))
        mem.write(store, source, ptr)
        ret = api["compile-src"](store, ptr, len(source))
        tag, ptr, length = struct.unpack("<III", mem.read(store, ret, ret + 12))
        if tag:
            text = mem.read(store, ptr, ptr + min(length, 4096)).decode(errors="replace")
            raise GuestError(text.partition("\n")[0].rstrip() + _script_position(text, bridge.header, column=False))
        bridge.running = True
        try:
            api["invoke"](store, ptr, length, 0, 0, 0)
        except wasm.Trap as exc:
            # After a tool call, guest stderr may contain private tool output.
            diagnostic = "" if bridge.calls else bridge.stderr.decode(errors="replace").partition("\n")[0].rstrip()
            reason = exc.trap_code
            if reason is not None and reason.name == "OUT_OF_FUEL":
                diagnostic = "code mode used up its CPU budget for JavaScript; do heavy work in a tool such as bash"
            if not diagnostic:
                diagnostic = "script execution stopped" if reason is None else f"script execution stopped: {reason.name}"
            raise GuestError(diagnostic) from exc
        finally:
            if isinstance(bridge.error, GuestError):
                raise bridge.error
            if bridge.error is not None:
                raise GuestError(str(bridge.error)) from bridge.error
        if bridge.frames or bridge.incoming or bridge.pending_output or not bridge.emitted:
            raise GuestError(
                "script must finish with output(value) and no pending frame.\n"
                "Use direct calls for one tool or when the shell already filters results.\n"
                "No filesystem, network, clocks, timers or persistent state in the sandbox.\n"
                "Nested approvals still apply; catch ToolDenied or ToolError.\n"
                "Use Promise.all for independent calls; only read-only tools such as read and fetch run in parallel."
            )
        _json_loads(bridge.output)
        return bridge.output


async def run_guest(
    script: str, names: Sequence[str], dispatch: Dispatch, *, wall: float = 600, active: float = 60,
) -> bytes:
    """Own the invocation, including worker join and draining the current call batch."""
    source = script.encode()
    if len(source) > FRAME:
        raise GuestError("script exceeds 64 KiB")
    loop = asyncio.get_running_loop()
    done = loop.create_future()
    stop = threading.Event()
    engine = None
    engine_lock = threading.Lock()
    task = None
    pending = None
    timer = None
    started = loop.time()
    deadline: asyncio.Timeout | None = None
    waiting = 0
    wall_left = wall
    active_timeout = f"code mode exceeded {active:g} seconds of active JavaScript"

    def interrupt(message: str) -> None:
        if stop.is_set():
            return
        stop.set()
        with engine_lock:
            if engine is not None:
                engine.increment_epoch()
        if pending is not None:
            pending.cancel()
        if task is not None and not task.done():
            task.cancel()
        if not done.done():
            timeout_reason[0] = message

    timeout_reason = [""]

    def resume_timer() -> None:
        nonlocal started, timer
        started = loop.time()
        timer = loop.call_later(active, interrupt, active_timeout)

    def approval_wait(begins: bool) -> None:
        # The wall stops while at least one nested call waits for approval.
        nonlocal waiting, wall_left
        waiting += 1 if begins else -1
        if deadline is None or deadline.expired():
            return
        if begins and waiting == 1:
            wall_left = deadline.when() - loop.time()
            deadline.reschedule(None)
        elif waiting == 0:
            deadline.reschedule(loop.time() + wall_left)

    def remaining_wall() -> float:
        when = None if deadline is None else deadline.when()
        return wall_left if when is None else max(0.0, when - loop.time())

    async def run_batch(batch: list[GuestCall]) -> list[bytes]:
        tasks = [loop.create_task(dispatch(*call, approval_wait, remaining_wall)) for call in batch]
        replies = asyncio.gather(*tasks)
        try:
            results = await asyncio.shield(replies)
        except BaseException:
            for child in tasks:
                child.cancel()
            await asyncio.gather(replies, *tasks, return_exceptions=True)
            raise

        frames = []
        for (name, _, index), result in zip(batch, results, strict=True):
            try:
                data = _json_bytes(result)
            except (ValueError, TypeError, RecursionError):
                data = b""
            if not data or len(data) > FRAME:
                error = (
                    f"inner result is {len(data)} bytes; the code bridge limit is {FRAME} bytes per result"
                    if data else "inner result is not JSON-compatible"
                )
                data = _json_bytes({"ok": False, "error": {"name": "ToolError", "tool": name,
                                   "callId": index, "content": error,
                                   "structuredContent": None, "canceled": False}})
            frames.append(struct.pack("<I", len(data)) + data)
        return frames

    def start_batch(batch: list[GuestCall], reply: Future[list[bytes]]) -> None:
        nonlocal task, pending, active
        if stop.is_set():
            reply.cancel()
            return
        pending = reply
        if timer is not None:
            timer.cancel()
        active -= loop.time() - started
        if active <= 0:
            interrupt(active_timeout)
            return
        task = loop.create_task(run_batch(batch))

        def transfer(completed: asyncio.Task[list[bytes]]) -> None:
            if completed.cancelled():
                reply.cancel()
                return
            error = completed.exception()
            if not reply.done():
                resume_timer()
                if error is None:
                    reply.set_result(completed.result())
                else:
                    reply.set_exception(error)

        task.add_done_callback(transfer)

    def request(batch: list[GuestCall]) -> list[bytes]:
        if stop.is_set():
            raise GuestError("code mode stopped")
        reply: Future[list[bytes]] = Future()
        loop.call_soon_threadsafe(start_batch, batch, reply)
        return reply.result()

    def worker() -> None:
        nonlocal engine
        try:
            wasm, compiled, bootstrap = load_guest()
            with wasm.Engine(_config(wasm)) as owned_engine, wasm.Module.deserialize(owned_engine, compiled) as module:
                with engine_lock:
                    engine = owned_engine
                try:
                    if stop.is_set():
                        raise GuestError("code mode stopped")
                    # The script starts on line 1 so engine line numbers are script line numbers.
                    header = f"((()=>{{}}).constructor)({json.dumps('return (' + bootstrap + ')')})()({json.dumps(names)})(async()=>{{"
                    bridge = _Bridge(request, len(header))
                    value = _invoke(wasm, owned_engine, module, header.encode() + source + b"\n});", bridge, stop)
                finally:
                    with engine_lock:
                        engine = None
        except Exception as exc:  # noqa: BLE001 - hand errors to the loop after all native state has closed
            loop.call_soon_threadsafe(done.set_result, (None, exc))
        else:
            loop.call_soon_threadsafe(done.set_result, (value, None))

    thread = threading.Thread(target=worker, name="zeta-code-guest")
    resume_timer()
    thread.start()
    try:
        try:
            async with asyncio.timeout(wall) as deadline:
                value, error = await asyncio.shield(done)
        finally:
            deadline = None
        if timeout_reason[0]:
            raise GuestError(timeout_reason[0]) from error
        if isinstance(error, GuestError):
            raise error
        if error is not None:
            raise GuestError(str(error)) from error
        return value
    except (asyncio.CancelledError, TimeoutError):
        interrupt("code mode wall deadline exceeded")
        raise
    finally:
        if timer is not None:
            timer.cancel()
        async def drain_worker() -> None:
            await asyncio.gather(done, *([task] if task is not None else []), return_exceptions=True)
            # done is posted after native resources close, just before exit.
            await asyncio.to_thread(thread.join)

        cleanup = asyncio.create_task(drain_worker())
        canceled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                canceled = True
                interrupt("code mode stopped")
        cleanup.result()
        if canceled:
            raise asyncio.CancelledError
