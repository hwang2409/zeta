"""Public-wire client for running one serve contract across real transports."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any, Literal

from websockets.asyncio.client import ClientConnection, connect

from tests.support.owned import await_or_fail
from tests.support.sockets import short_socket_path

Transport = Literal["unix", "websocket"]
Role = Literal["controller", "observer"]
CleanupStep = tuple[str, Callable[[], object | Awaitable[object]]]


async def _run_cleanup(
    steps: Iterable[CleanupStep], primary: BaseException | None = None
) -> None:
    errors: list[tuple[str, BaseException]] = []
    for name, step in steps:
        try:
            result = step()
            if inspect.isawaitable(result):
                await result
        except BaseException as error:  # noqa: BLE001
            errors.append((name, error))

    if primary is not None:
        for name, error in errors:
            primary.add_note(f"{name} failed during cleanup: {error!r}")
        return
    if errors:
        (_name, error), *additional_errors = errors
        for name, additional_error in additional_errors:
            error.add_note(f"{name} also failed during cleanup: {additional_error!r}")
        raise error


class ServeClient:
    def __init__(
        self,
        reader: asyncio.StreamReader | None = None,
        writer: asyncio.StreamWriter | None = None,
        websocket: ClientConnection | None = None,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._websocket = websocket
        self._events: deque[dict[str, Any]] = deque()

    async def request(
        self,
        request_id: str,
        method: str,
        params: dict[str, object] | None = None,
    ) -> dict[str, Any]:
        return json.loads(await self.request_raw(request_id, method, params))

    async def request_raw(
        self,
        request_id: str,
        method: str,
        params: dict[str, object] | None = None,
    ) -> str:
        frame = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params or {},
        }
        await self._send(frame)
        while True:
            raw = await self._receive_raw()
            reply = json.loads(raw)
            if reply.get("id") == request_id:
                return raw
            self._events.append(reply)

    async def event(self, name: str, *, collect: bool = False) -> dict[str, Any]:
        events = []
        while True:
            frame = self._events.popleft() if self._events else await self._receive()
            params = frame.get("params", {})
            if collect:
                events.append(params)
            if params.get("event") == name:
                return {"events": events} if collect else params

    async def close(self) -> None:
        if self._websocket is not None:
            await await_or_fail(self._websocket.close(), what="WebSocket close")
        if self._writer is not None:
            self._writer.close()
            await await_or_fail(self._writer.wait_closed(), what="Unix writer close")

    async def _send(self, frame: dict[str, object]) -> None:
        payload = json.dumps(frame, separators=(",", ":"))
        if self._websocket is not None:
            await await_or_fail(self._websocket.send(payload), what="WebSocket send")
            return
        assert self._writer is not None
        self._writer.write((payload + "\n").encode())
        await await_or_fail(self._writer.drain(), what="Unix writer drain")

    async def _receive(self) -> dict[str, Any]:
        frame = json.loads(await self._receive_raw())
        assert isinstance(frame, dict)
        return frame

    async def _receive_raw(self) -> str:
        if self._websocket is not None:
            payload = await await_or_fail(
                self._websocket.recv(), what="WebSocket receive"
            )
            assert isinstance(payload, str), "serve sent a binary WebSocket frame"
            return payload
        assert self._reader is not None
        line = await await_or_fail(self._reader.readline(), what="Unix socket read")
        assert line, "serve closed the Unix socket"
        return line.decode()


class ServeContract:
    def __init__(
        self,
        process: asyncio.subprocess.Process,
        home: Path,
        socket_path: Path,
        transport: Transport,
    ) -> None:
        self._process = process
        self._home = home
        self._socket_path = socket_path
        self._transport = transport
        self._clients: list[ServeClient] = []

    @classmethod
    async def start(
        cls, root: Path, transport: Transport, *, provider: str = "codex",
        model: str | None = None, settings: str | None = None,
    ) -> ServeContract:
        socket_path = short_socket_path(root)
        home = root / "home"
        environment = os.environ.copy()
        environment["ZETA_HOME"] = str(home)
        if provider == "codex":
            environment["ZETA_TEST_SCRIPTED_PROVIDER"] = "1"
        else:
            environment.pop("ZETA_TEST_SCRIPTED_PROVIDER", None)
        if settings is not None:
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            (home / "settings.toml").write_text(settings)
        entrypoint = Path(sys.executable).with_name("zeta")
        assert entrypoint.is_file(), (
            f"zeta entrypoint not found beside {sys.executable}"
        )
        process = await asyncio.create_subprocess_exec(
            entrypoint,
            "serve",
            "--socket",
            str(socket_path),
            "--ws",
            "0",
            "--provider",
            provider,
            *(["--model", model] if model is not None else []),
            "--cwd",
            str(root),
            "--no-auto-memory",
            env=environment,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            assert process.stderr is not None
            output = bytearray()
            while True:
                line = await await_or_fail(
                    process.stderr.readline(), what="serve readiness read"
                )
                output.extend(line)
                assert line, (
                    "zeta serve exited before readiness: "
                    f"{output.decode(errors='replace')}"
                )
                if line.startswith(b"zeta serve: websocket ready:"):
                    break
        except BaseException as error:

            def kill() -> None:
                if process.returncode is None:
                    process.kill()

            async def reap_start() -> None:
                await await_or_fail(process.communicate(), what="serve startup reap")

            await _run_cleanup(
                (
                    ("process kill", kill),
                    ("process reap", reap_start),
                    ("socket removal", lambda: socket_path.unlink(missing_ok=True)),
                ),
                error,
            )
            raise
        return cls(process, home, socket_path, transport)

    async def connect(self, role: Role = "controller") -> ServeClient:
        if self._transport == "unix":
            reader, writer = await await_or_fail(
                asyncio.open_unix_connection(str(self._socket_path)),
                what="Unix socket connect",
            )
            client = ServeClient(reader=reader, writer=writer)
        else:
            discovery = json.loads((self._home / "run" / "serve.ws.json").read_text())
            token = discovery[f"{role}_token"]
            websocket = await await_or_fail(
                connect(
                    f"ws://127.0.0.1:{discovery['port']}/",
                    subprotocols=["zeta.v1", f"zeta.bearer.{token}"],
                ),
                what="WebSocket connect",
            )
            client = ServeClient(websocket=websocket)
        self._clients.append(client)
        return client

    async def close(self) -> None:
        stdout = stderr = b""

        def terminate() -> None:
            if self._process.returncode is None:
                self._process.terminate()

        async def reap() -> None:
            nonlocal stdout, stderr
            try:
                stdout, stderr = await await_or_fail(
                    self._process.communicate(), what="serve process reap"
                )
            except BaseException:
                if self._process.returncode is None:
                    self._process.kill()
                stdout, stderr = await await_or_fail(
                    self._process.communicate(), what="serve process kill and reap"
                )
                raise

        def validate_shutdown() -> None:
            assert self._process.returncode == 0, (stdout + stderr).decode(
                errors="replace"
            )
            assert not self._socket_path.exists(), "serve left its Unix socket behind"

        await _run_cleanup(
            (
                *(("client close", client.close) for client in reversed(self._clients)),
                ("process termination", terminate),
                ("process reap", reap),
                ("server shutdown validation", validate_shutdown),
            )
        )
