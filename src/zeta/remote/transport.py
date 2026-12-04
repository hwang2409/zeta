"""off-loop ssh transport for remote observer streams."""
from __future__ import annotations

import asyncio
import contextlib
import os
import queue
import shlex
import signal
import threading
from collections.abc import Callable
from dataclasses import dataclass

from ..core.process_env import subprocess_env
from ..runtime.cleanup import CloseOnce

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
        status = asyncio.run(self._main(command))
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
        try:
            # BatchMode: never prompt inside the TUI; ConnectTimeout: a sleeping host fails fast.
            process = await asyncio.create_subprocess_exec(
                self.ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                *(["-p", str(self.port)] if self.port else []), "--", self.host, command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                env=subprocess_env(),
                start_new_session=True,
            )
        except OSError as exc:
            self._publish(TransportItem("stderr", str(exc).encode()))
            return 255
        stdin, stdout, stderr = process.stdin, process.stdout, process.stderr
        assert stdin is not None and stdout is not None and stderr is not None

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
                    stdin.write(data)
                    await stdin.drain()

        readers = [asyncio.create_task(read("stdout", stdout)), asyncio.create_task(read("stderr", stderr))]
        writer = asyncio.create_task(write())
        waiter = asyncio.create_task(process.wait())
        stop_waiter = asyncio.create_task(stop.wait())
        tasks = [*readers, writer, waiter, stop_waiter]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            writer.cancel()
            stop_waiter.cancel()
            try:
                if process.returncode is None:
                    # Darwin can answer EPERM for an exited group before the child watcher reaps it.
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGTERM)
                    done, _ = await asyncio.wait((waiter,), timeout=1)
                    if not done:
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.killpg(process.pid, signal.SIGKILL)
                await asyncio.wait(readers, timeout=1)
            finally:
                # An inherited pipe can outlive SSH and keep the process waiter pending.
                process._transport.close()
                for task in readers:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        return waiter.result()
