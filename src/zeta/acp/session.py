"""A live ACP session backed by one registered external process."""

from __future__ import annotations

import asyncio
import subprocess
import unicodedata
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import cast

import acp
from acp.schema import (
    AgentMessageChunk,
    ClientCapabilities,
    DeniedOutcome,
    Implementation,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallStart,
)

from ..core.process_env import external_subprocess_env
from ..runtime.offload import await_joined_offload
from ..tools._shared.background_spawn import _DeferredCancellation
from ..tools._shared.tool_process_record import (
    ExternalLaunch,
    ExternalProcessRecord,
    stop_external_process,
)
from . import client
from .client import ACPError, BoundedACPTransport
from .config import ACPAgentConfig


class ACPSession:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.record: ExternalProcessRecord | None = None
        self.process: subprocess.Popen | None = None
        self.pipes: list[asyncio.BaseTransport] = []
        self.connection: acp.ClientSideConnection | None = None
        self.text: list[str] = []
        self.remaining = 10_000
        self.tools: set[str] = set()
        self.tasks: list[asyncio.Task] = []

    async def start(
        self, config: ACPAgentConfig, cwd: str, run_id: str, harness: str,
        commit: Callable[[ExternalProcessRecord], Awaitable[None]],
    ) -> None:
        try:
            async with asyncio.timeout(client.STARTUP_SECONDS):
                await self._spawn(config, cwd, run_id, harness, commit)
                assert self.process is not None
                stdout = await self._reader(self.process.stdout)
                stderr = await self._reader(self.process.stderr)
                loop = asyncio.get_running_loop()
                pipe, protocol = await loop.connect_write_pipe(asyncio.streams.FlowControlMixin, self.process.stdin)
                self.pipes.append(pipe)
                self.transport = BoundedACPTransport(stdout, asyncio.StreamWriter(pipe, protocol, None, loop))
                self.tasks = [asyncio.create_task(self._drain_stderr(stderr)),
                              asyncio.create_task(self._watch_exit(self.process))]
                self.connection = acp.connect_to_agent(cast(acp.Client, self), self.transport)
                await self._exchange(self._start(cwd))
        except TimeoutError:
            raise ACPError("acp_timeout") from None
        except acp.RequestError:
            raise ACPError("acp_protocol", "session setup failed") from None

    async def _spawn(
        self, config: ACPAgentConfig, cwd: str, run_id: str, harness: str,
        commit: Callable[[ExternalProcessRecord], Awaitable[None]],
    ) -> None:
        env = external_subprocess_env()
        pipe = subprocess.PIPE
        launch = ExternalLaunch(self.directory, run_id, harness)
        cancellation = _DeferredCancellation()
        # Join acquisition without losing the resource when the caller cancels.
        await cancellation.finish(await_joined_offload(launch.__enter__))
        try:
            if cancellation.cancelled:
                raise asyncio.CancelledError
            # asyncio subprocess transports may kill their Popen on close/GC.
            # Only the process record owner may signal this process.
            self.process = await cancellation.finish(await_joined_offload(
                subprocess.Popen, launch.command((config.command, *config.args)), cwd=cwd,
                env=env, stdin=pipe, stdout=pipe, stderr=pipe, pass_fds=launch.pass_fds,
            ))
            if cancellation.cancelled:
                raise asyncio.CancelledError
            record = await await_joined_offload(launch.verify, self.process.pid, client.STARTUP_SECONDS / 2)
            await commit(record)
            launch.allow_exec()
            self.record = record
        finally:
            await await_joined_offload(launch.__exit__, None, None, None)

    async def prompt(self, text: str) -> tuple[str, int]:
        assert self.connection is not None
        if not 1 <= len(text) <= 100_000:
            raise ACPError("acp_limit", "invalid prompt size")
        self.text.clear()
        self.remaining = 10_000
        self.tools.clear()
        self.transport.prompt_settled.clear()
        self.transport.prompting = True
        try:
            async with asyncio.timeout(client.PROMPT_SECONDS):
                response = await self._exchange(self.connection.prompt(
                    session_id=self.transport.session_id, prompt=[TextContentBlock(type="text", text=text)],
                ))
                if response.stop_reason in {"cancelled", "refusal"}:
                    raise ACPError("acp_canceled" if response.stop_reason == "cancelled" else "acp_protocol")
        except TimeoutError:
            raise ACPError("acp_timeout") from None
        except acp.RequestError as exc:
            kind = {-32000: "acp_auth_required", -32800: "acp_canceled"}.get(exc.code, "acp_protocol")
            raise ACPError(kind) from None
        finally:
            self.transport.prompting = False
        return "".join(self.text), len(self.tools)

    async def _reader(self, file) -> asyncio.StreamReader:
        reader = asyncio.StreamReader(limit=client.FRAME_BYTES + 1)
        pipe, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), file,
        )
        self.pipes.append(pipe)
        return reader

    async def _watch_exit(self, process: subprocess.Popen) -> None:
        while process.poll() is None:
            await asyncio.sleep(0.1)
        self.transport.disconnected()

    async def _drain_stderr(self, reader: asyncio.StreamReader) -> None:
        with suppress(OSError):
            while await reader.read(client.STDERR_CHUNK):
                pass

    async def _exchange[T](self, operation: Awaitable[T]) -> T:
        work = asyncio.ensure_future(operation)
        failure = asyncio.create_task(self.transport.failed.wait(), name="acp.wire-failure")
        try:
            await asyncio.wait((work, failure), return_when=asyncio.FIRST_COMPLETED)
        finally:
            work.cancel()
            failure.cancel()
            await asyncio.gather(work, failure, return_exceptions=True)
        if self.transport.failure:
            raise self.transport.failure
        return work.result()

    async def _start(self, cwd: str) -> None:
        assert self.connection is not None
        hello = await self.connection.initialize(
            protocol_version=1, client_capabilities=ClientCapabilities(fs=None, auth=None),
            client_info=Implementation(name="zeta", version="1"),
        )
        if hello.protocol_version != 1:
            raise ACPError("acp_protocol", "unsupported protocol version")
        await self.connection.new_session(cwd=cwd, mcp_servers=[])

    async def session_update(self, session_id: str, update: object, **_: object) -> None:
        if not self.transport.prompting or self.transport.failure:
            return
        if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock):
            text = _safe_text(update.content.text)[:self.remaining]
            if text:
                self.text.append(text)
                self.remaining -= len(text)
        elif isinstance(update, ToolCallStart):
            self.tools.add(update.tool_call_id)

    async def request_permission(self, **_: object) -> RequestPermissionResponse:
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    async def create_terminal(self, **_: object) -> None:
        # SDK treats omitted terminal callbacks as optional successful no-ops.
        raise acp.RequestError(-32601, "Method not found")

    terminal_output = release_terminal = wait_for_terminal_exit = kill_terminal = create_terminal

    async def close(self) -> None:
        process = self.process
        if process is None:
            return
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        stopped = False
        try:
            if self.record is not None:
                await await_joined_offload(
                    stop_external_process, self.directory, self.record,
                    exited=process.poll() is not None,
                )
            stopped = True
        finally:
            try:
                if self.connection is not None:
                    await self.connection.close()
            finally:
                for pipe in self.pipes:
                    pipe.close()
                if stopped:
                    with suppress(subprocess.TimeoutExpired):
                        await await_joined_offload(process.wait, 1)
                # Pipe transports own attached files, but setup may have failed before attaching all three.
                attached = {pipe.get_extra_info("pipe") for pipe in self.pipes}
                for file in (process.stdin, process.stdout, process.stderr):
                    if file is not None and file not in attached:
                        file.close()


def _safe_text(text: str) -> str:
    return "".join(c for c in text if c in "\n\t" or not unicodedata.category(c).startswith("C"))
