"""off-loop ssh transport for remote observer streams."""
from __future__ import annotations

import asyncio
import os
import queue
import shlex
import signal
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass

from ..core.process.child_exit import observe_child_exit
from ..core.process_env import subprocess_env
from ..runtime.cleanup import CloseOnce, DeferredCancellation
from .wire import RemoteWireError

MAX_QUEUE = 256


def remote_bridge_command(mode: str, session_id: str | None = None, remote_home: str = "~/.zeta") -> str:
    if mode not in {"list", "attach"}:
        raise ValueError("invalid bridge mode")
    args = ["__remote_bridge", mode]
    if session_id is not None:
        if session_id != session_id.strip() or any(c in session_id for c in ":/;'\"\n\x00"):
            raise ValueError("invalid session id")
        args.append(session_id)
    bridge_args = " ".join(shlex.quote(arg) for arg in args)
    home = shlex.quote(remote_home)
    if remote_home == "~" or remote_home.startswith("~/"):
        # quoting "~" stops the remote shell from expanding it, so spell it as "$HOME".
        home = '"$HOME"' + shlex.quote(remote_home[1:])
    return (f'if command -v zeta >/dev/null 2>&1; then ZETA_HOME={home} exec zeta {bridge_args}; '
            f'elif [ -x "$HOME/.local/bin/zeta" ]; then ZETA_HOME={home} exec "$HOME/.local/bin/zeta" {bridge_args}; '
            "else exit 127; fi")


@dataclass(frozen=True, slots=True)
class TransportItem:
    stream: str
    data: bytes


class RemoteTransport:
    """run ssh and bridge io in a private thread and loop."""

    def __init__(self, host: str, *, ssh: str = "ssh", port: int | None = None, max_queue: int = MAX_QUEUE,
                 callback: Callable[[TransportItem], None] | None = None) -> None:
        from .discovery import validate_host
        validate_host(host)
        self.host, self.ssh, self.port = host, ssh, port
        self._input: queue.Queue[bytes] = queue.Queue(maxsize=max_queue)
        self._wake_lock = threading.Lock()
        self._wakes: tuple[asyncio.AbstractEventLoop, asyncio.Event, asyncio.Event] | None = None
        self._stop_requested = False
        self._thread: threading.Thread | None = None
        self._close: CloseOnce | None = None
        self._callback = callback

    def start(self, command: str) -> None:
        if self._thread is not None:
            raise RuntimeError("transport already started")
        self._thread = threading.Thread(target=self._run, args=(command,), daemon=True)
        self._thread.start()

    def send(self, data: bytes) -> None:
        self._input.put_nowait(data)
        with self._wake_lock:
            if self._wakes is not None:
                loop, input_ready, _ = self._wakes
                loop.call_soon_threadsafe(input_ready.set)

    async def close_async(self) -> None:
        self._callback = None
        with self._wake_lock:
            self._stop_requested = True
            if self._wakes is not None:
                loop, _, stop = self._wakes
                loop.call_soon_threadsafe(stop.set)
        if self._thread is None:
            return
        if self._close is None:
            loop = asyncio.get_running_loop()
            self._close = CloseOnce(
                asyncio.to_thread(self._thread.join),
                lambda error: loop.call_exception_handler({
                    "message": "remote transport join failed", "exception": error,
                }),
            )
        await self._close.wait(finish_before_cancel=True)

    def _publish(self, item: TransportItem) -> None:
        if (callback := self._callback) is not None:
            callback(item)

    def _run(self, command: str) -> None:
        try:
            status = asyncio.run(self._main(command))
        except RemoteWireError as error:
            self._publish(TransportItem("error", str(error).encode()))
        else:
            self._publish(TransportItem("exit", str(status).encode()))

    async def _main(self, command: str) -> int:
        loop = asyncio.get_running_loop()
        input_ready, stop = asyncio.Event(), asyncio.Event()
        with self._wake_lock:
            if self._stop_requested:
                return 255
            self._wakes = loop, input_ready, stop
        try:
            return await self._run_ssh(command, input_ready, stop)
        finally:
            with self._wake_lock:
                self._wakes = None

    async def _run_ssh(self, command: str, input_ready: asyncio.Event, stop: asyncio.Event) -> int:
        # BatchMode: never prompt inside the TUI; ConnectTimeout: a sleeping host fails fast.
        args = [self.ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                *(["-p", str(self.port)] if self.port else []), "--", self.host, command]
        cancellation = DeferredCancellation()
        try:
            # Popen is kept by this owner and never registered with asyncio's child watcher.
            process = await cancellation.finish(asyncio.to_thread(
                subprocess.Popen, args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, env=subprocess_env(), start_new_session=True,
            ))
        except OSError as exc:
            self._publish(TransportItem("stderr", str(exc).encode()))
            return 255
        stdin, stdout, stderr = process.stdin, process.stdout, process.stderr
        assert stdin is not None and stdout is not None and stderr is not None

        loop = asyncio.get_running_loop()
        sources: list[asyncio.ReadTransport] = []
        sink: asyncio.WriteTransport | None = None
        readers: list[asyncio.Task[None]] = []
        tasks: list[asyncio.Task[None | bool]] = []
        exited = asyncio.create_task(asyncio.to_thread(observe_child_exit, process.pid))

        async def read(name: str, stream: asyncio.StreamReader) -> None:
            while chunk := await stream.read(65536):
                self._publish(TransportItem(name, chunk))

        async def write() -> None:
            while not stop.is_set():
                try:
                    data = self._input.get_nowait()
                except queue.Empty:
                    await input_ready.wait()
                    input_ready.clear()
                else:
                    writer.write(data)
                    await writer.drain()

        def needs_termination() -> bool:
            if not exited.done():
                return True
            error = exited.exception()
            # A failed observer does not mean the child exited. ECHILD is the
            # exception: it means we no longer own a child to signal.
            return error is not None and not isinstance(error, ChildProcessError)

        def signal_group(sig: signal.Signals) -> None:
            # The leader is still ours until the final waitpid. Darwin may report
            # EPERM instead of ESRCH if the group exited before the signal.
            try:
                os.killpg(process.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

        try:
            if cancellation.cancelled:
                raise asyncio.CancelledError
            for name, pipe in (("stdout", stdout), ("stderr", stderr)):
                stream = asyncio.StreamReader()
                protocol = asyncio.StreamReaderProtocol(stream)
                transport, _ = await loop.connect_read_pipe(lambda protocol=protocol: protocol, pipe)
                sources.append(transport)
                readers.append(asyncio.create_task(read(name, stream)))
            sink, protocol = await loop.connect_write_pipe(asyncio.streams.FlowControlMixin, stdin)
            writer = asyncio.StreamWriter(sink, protocol, None, loop)
            tasks.extend((asyncio.create_task(write()), asyncio.create_task(stop.wait())))
            # Pipe EOF alone does not mean SSH exited, and the reverse is also true.
            await asyncio.wait([exited, *tasks], return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            try:
                if needs_termination():
                    signal_group(signal.SIGTERM)
                    deadline = loop.time() + 1
                    await asyncio.wait((exited,), timeout=1)
                    if needs_termination():
                        # An observer error can end the wait early, not the TERM grace period.
                        if (remaining := deadline - loop.time()) > 0:
                            await asyncio.sleep(remaining)
                        signal_group(signal.SIGKILL)
                if readers:
                    await asyncio.wait(readers, timeout=1)
            finally:
                # Inherited pipes need not reach EOF. Unregister and close our
                # ends before releasing the process identity.
                try:
                    if sink is not None and not sink.is_closing():
                        sink.abort()
                    for source in sources:
                        source.close()
                    for task in readers:
                        task.cancel()
                    await asyncio.wait([*tasks, *readers, exited])
                    # Pipe relays can fail when we close their ends; exit observation cannot.
                    for task in (*tasks, *readers):
                        if not task.cancelled():
                            task.exception()
                finally:
                    stdin.close()
                    stdout.close()
                    stderr.close()
                    status = await asyncio.to_thread(process.wait)
            if (error := exited.exception()) is not None:
                raise RemoteWireError(f"ssh exit observation failed: {error}") from error
        return status
