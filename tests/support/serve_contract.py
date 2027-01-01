"""Public-wire client for running one serve contract across real transports."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import os
import signal
import sys
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from referencing import Registry
from referencing.jsonschema import DRAFT202012
from websockets.asyncio.client import ClientConnection, connect

from tests.support.owned import await_or_fail
from tests.support.sockets import short_socket_path

# readiness is import-bound (~0.3 s warm, ~1.4 s cold under load on a dev Mac; macOS CI runners
# run 2-5x slower and stall at times), so one deadline covers the whole phase; a hang still fails
_READY_TIMEOUT = 30

Transport = Literal["unix", "websocket"]
Role = Literal["controller", "observer"]
CleanupStep = tuple[str, Callable[[], object | Awaitable[object]]]

SCHEMA_BUNDLE = json.loads(
    (Path(__file__).parents[2] / "docs" / "serve-protocol.schema.json").read_text(encoding="utf-8")
)
_BUNDLE_URI = "urn:zeta:serve-protocol"
_SCHEMAS = Registry().with_resource(_BUNDLE_URI, DRAFT202012.create_resource(SCHEMA_BUNDLE))


@functools.cache
def _validator(*pointers: str) -> Draft202012Validator:
    refs = [{"$ref": f"{_BUNDLE_URI}#{pointer}"} for pointer in pointers]
    return Draft202012Validator(refs[0] if len(refs) == 1 else {"anyOf": refs}, registry=_SCHEMAS)


def check_schema(value: object, *pointers: str) -> None:
    error = best_match(_validator(*pointers).iter_errors(value))
    assert error is None, (
        f"serve frame breaks docs/serve-protocol.schema.json {' or '.join(pointers)}: "
        f"{error.message} at {list(error.absolute_path)} in {value!r}"[:2000]
    )


# error variants by (code, data.code); a frame whose data.code no variant declares matches the code's uncoded variants
_ERROR_VARIANTS: dict[tuple[int, str | None], list[str]] = {}
for _name, _item in SCHEMA_BUNDLE["errors"].items():
    _ERROR_VARIANTS.setdefault((_item["code"], _item["data_code"]), []).append(_name)


def validate_frame(frame: dict[str, Any]) -> None:
    """Check one received event or error frame against the committed schema bundle."""
    if frame.get("method") == "event":
        name = frame["params"].get("event")
        assert name in SCHEMA_BUNDLE["events"], f"serve sent an undeclared event: {name!r}"
        check_schema(frame["params"], f"/events/{name}/params")
        return
    error = frame.get("error")
    if error is None:
        return
    assert type(error.get("code")) is int and type(error.get("message")) is str, error
    data = error.get("data")
    coded = data.get("code") if isinstance(data, dict) else None
    matching = _ERROR_VARIANTS.get((error["code"], coded)) or _ERROR_VARIANTS.get((error["code"], None))
    assert matching, f"serve sent an undeclared error: {error!r}"
    if data is not None:
        check_schema(data, *(f"/errors/{name}/data" for name in matching))


def validate_reply(method: str, params: dict[str, object], reply: dict[str, Any]) -> None:
    """Check the params of an accepted request and its result against the committed schema bundle."""
    if "result" not in reply:
        return
    if method == "hello":
        check_schema(params, "/hello/params")
        check_schema(reply["result"], "/hello/result")
        assert reply["result"]["protocol_version"] in SCHEMA_BUNDLE["protocol_versions"]
        return
    assert method in SCHEMA_BUNDLE["methods"], f"serve answered an undeclared method: {method!r}"
    check_schema(params, f"/methods/{method}/params")
    check_schema(reply["result"], f"/methods/{method}/result")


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
                validate_reply(method, frame["params"], reply)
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
            return self._validated(payload)
        assert self._reader is not None
        line = await await_or_fail(self._reader.readline(), what="Unix socket read")
        assert line, "serve closed the Unix socket"
        return self._validated(line.decode())

    @staticmethod
    def _validated(raw: str) -> str:
        validate_frame(json.loads(raw))
        return raw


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
        self.output = b""

    @classmethod
    async def start(
        cls, root: Path, transport: Transport, *flags: str, scripted_provider: bool = True,
        provider: str | None = "codex", env_home_override: str | None = None,
        model: str | None = None, settings: str | None = None,
        serve_flags: Iterable[str] = (),
    ) -> ServeContract:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        socket_path = short_socket_path(root)
        home = root / "home" if env_home_override is None else root / Path(env_home_override).expanduser()
        environment = os.environ.copy()
        environment["ZETA_HOME"] = env_home_override if env_home_override is not None else str(home)
        if scripted_provider:
            environment["ZETA_TEST_SCRIPTED_PROVIDER"] = "1"
        else:
            environment.pop("ZETA_TEST_SCRIPTED_PROVIDER", None)
        # a readiness abort (SIGABRT) then dumps where serve was stuck to its stderr
        environment["PYTHONFAULTHANDLER"] = "1"
        if settings is not None:
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            (home / "settings.toml").write_text(settings)
        entrypoint = Path(sys.executable).with_name("zeta")
        assert entrypoint.is_file(), (
            f"zeta entrypoint not found beside {sys.executable}"
        )
        started = asyncio.get_running_loop().time()
        process = await asyncio.create_subprocess_exec(
            entrypoint,
            *flags,

            "serve",
            "--socket",
            str(socket_path),
            "--ws",
            "0",
            *(["--provider", provider] if provider else []),
            *(["--model", model] if model is not None else []),
            "--cwd",
            str(root),
            "--no-auto-memory",
            *serve_flags,
            env=environment,
            cwd=root if env_home_override is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        seen: list[str] = []

        async def read_until_ready() -> None:
            assert process.stderr is not None
            while True:
                line = await process.stderr.readline()
                elapsed = asyncio.get_running_loop().time() - started
                seen.append(f"+{elapsed:.2f}s {line.decode(errors='replace').rstrip()}")
                assert line, "zeta serve exited before readiness:\n" + "\n".join(seen)
                if line.startswith(b"zeta serve: websocket ready:"):
                    return

        try:
            await await_or_fail(
                read_until_ready(),
                timeout=_READY_TIMEOUT,
                what=lambda: "serve readiness after spawn (stderr so far: "
                + ("; ".join(seen) or "none")
                + ")",
            )
        except BaseException as error:
            failure = error

            aborted = False

            def abort() -> None:
                nonlocal aborted
                if process.returncode is None:
                    aborted = True
                    process.send_signal(signal.SIGABRT)

            async def reap_start() -> None:
                _, stderr = await await_or_fail(
                    process.communicate(), what="serve startup reap"
                )
                if stderr:
                    label = "serve stderr after abort" if aborted else "serve stderr"
                    dump = stderr.decode(errors="replace")
                    print(f"{label}:\n{dump}", file=sys.__stderr__, flush=True)
                    failure.add_note(f"{label}:\n{dump}")

            # an ignored abort (or a crash reporter holding the exit) must not leak serve
            def kill() -> None:
                if process.returncode is None:
                    process.kill()

            async def reap_killed() -> None:
                if process.returncode is None:
                    await await_or_fail(process.communicate(), what="serve kill reap")

            await _run_cleanup(
                (
                    ("process abort", abort),
                    ("process reap", reap_start),
                    ("process kill", kill),
                    ("process kill reap", reap_killed),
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
            self.output = stdout + stderr  # what serve printed, for redaction checks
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
