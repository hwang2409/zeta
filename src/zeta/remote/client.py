"""deep client for remote observer discovery and replay attachment."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from ..protocol.types import StreamEvent
from .discovery import (
    RemoteSession,
    RemoteTarget,
    configured_hosts,
    dedupe_rows,
    split_target,
    validate_host,
)
from .transport import RemoteTransport, TransportItem, remote_bridge_command
from .wire import HISTORY_REQUEST_ID, BoundedLineDecoder, RemoteWireError, decode_line

COMPATIBILITY_MESSAGE = "remote zeta is missing or too old. update ~/me/fun/zeta on HOST, then run: cd ~/me/fun/zeta && uv tool install --editable ."
_OLD_ZETA_MARKERS = (b"command not found", b"invalid choice: '__remote_bridge'", b"unknown bridge_version")
MAX_DIAGNOSTIC_BYTES = 64 * 1024
MAX_LIST_BYTES = 1024 * 1024
MAX_ROW_BYTES = 8192
MAX_ERROR_CHARS = 200
_ROW_FIELDS = ("session_id", "name", "state")
_EVENT_BACKLOG = 256
_OVERFLOW = TransportItem("overflow", b"")


def _check_compatible(status: bytes, diagnostics: bytes, display: str) -> None:
    if status == b"127" or any(marker in diagnostics for marker in _OLD_ZETA_MARKERS):
        raise RemoteWireError(COMPATIBILITY_MESSAGE.replace("HOST", display))


def _ssh_failure(status: bytes, diagnostics: bytes, display: str) -> RemoteWireError:
    lines = [line.strip() for line in diagnostics.decode("utf-8", "replace").splitlines() if line.strip()]
    reason = lines[-1][:MAX_ERROR_CHARS] if lines else f"exit status {status.decode('ascii', 'replace')}"
    return RemoteWireError(f"ssh to {display} failed: {reason}")


def _list_row(line: bytes) -> dict[str, object] | None:
    if len(line) > MAX_ROW_BYTES:
        raise RemoteWireError("remote session row is too large")
    try:
        value = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _session_row(value: dict[str, object], display: str, machine_id: str) -> RemoteSession | None:
    session_id, name, state = (value.get(key) for key in _ROW_FIELDS)
    try:
        return RemoteSession(
            display, validate_host(str(session_id)), str(name or ""),
            state if isinstance(state, str) else None, machine_id,
        )
    except ValueError:
        return None


def _session_rows(output: bytes, display: str) -> tuple[RemoteSession, ...]:
    """Session rows of one bridge listing, stamped with its host line's machine id."""
    values = [value for line in output.splitlines() if (value := _list_row(line)) is not None]
    machine_id = next((str(value.get("machine_id") or "") for value in values if value.get("kind") == "host"), "")
    rows = (_session_row(value, display, machine_id) for value in values if value.get("kind") == "session")
    return tuple(row for row in rows if row is not None)


class RemoteSessionClient:
    def __init__(self, home: Path, *, ssh: str = "ssh", transport_factory: Callable[..., RemoteTransport] = RemoteTransport) -> None:
        self.home, self.ssh, self._transport_factory = home, ssh, transport_factory
        self._queue: asyncio.Queue[TransportItem | None] | None = None
        self._events: asyncio.Queue[StreamEvent | str] | None = None
        self._event_task: asyncio.Task[None] | None = None
        self._targets: dict[str, RemoteTarget] = {}

    async def discover(
        self, hosts: tuple[str | RemoteTarget, ...] | None = None
    ) -> tuple[tuple[RemoteSession, ...], tuple[str, ...]]:
        """Return the sessions found and one error line per host that failed."""
        targets = hosts or configured_hosts(self.home)
        results = await asyncio.gather(*(self._list(target) for target in targets), return_exceptions=True)
        rows = [row for result in results if not isinstance(result, BaseException) for row in result]
        errors = tuple(
            str(result) if isinstance(result, RemoteWireError) else "remote discovery failed"
            for result in results if isinstance(result, BaseException)
        )
        if not rows and errors:
            raise RemoteWireError("\n".join(errors))
        return dedupe_rows(rows), errors

    def _target(self, value: str | RemoteTarget) -> RemoteTarget:
        if isinstance(value, RemoteTarget):
            self._targets[value.name] = value
            return value
        return self._targets.get(value) or RemoteTarget(value, validate_host(value))

    def _transport(self, target: RemoteTarget, callback: Callable[[TransportItem], None]) -> RemoteTransport:
        return self._transport_factory(target.host, ssh=self.ssh, port=target.port, callback=callback)

    async def _list(self, value: str | RemoteTarget) -> tuple[RemoteSession, ...]:
        if isinstance(value, str) and split_target(value)[1] is not None:
            raise ValueError("discovery target cannot include a session prefix")
        target = self._target(value)
        loop = asyncio.get_running_loop()
        done: asyncio.Future[bytes] = loop.create_future()
        stdout, stderr = bytearray(), bytearray()
        def admit(item: TransportItem) -> None:
            if done.done(): return
            if item.stream == "exit": done.set_result(item.data)
            elif item.stream == "error":
                reason = item.data.decode("utf-8", "replace")
                done.set_exception(RemoteWireError(f"ssh to {target.name} failed: {reason}"))
            elif item.stream == "stderr": stderr.extend(item.data[:MAX_DIAGNOSTIC_BYTES - len(stderr)])
            elif len(stdout) + len(item.data) > MAX_LIST_BYTES: done.set_exception(RemoteWireError("remote discovery is too large"))
            else: stdout.extend(item.data)
        transport = self._transport(target, lambda item: loop.call_soon_threadsafe(admit, item))
        transport.start(remote_bridge_command("list", remote_home=target.remote_home))
        try: status = await done
        finally: await transport.close_async()
        _check_compatible(status, bytes(stderr), target.name)
        rows = _session_rows(bytes(stdout), target.name)
        if status != b"0" and not rows:
            raise _ssh_failure(status, bytes(stderr), target.name)
        return rows

    async def attach(self, host: str, session: RemoteSession | str) -> None:
        name, prefix = split_target(host)
        target = self._target(name)
        session_id = validate_host(session.session_id if isinstance(session, RemoteSession) else session)
        if prefix is not None and session_id != prefix: raise ValueError("attach requires a selected session")
        await self.detach()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[TransportItem | None] = asyncio.Queue(maxsize=256)
        # Reserve one slot so the terminal result never waits behind render events.
        events: asyncio.Queue[StreamEvent | str] = asyncio.Queue(maxsize=_EVENT_BACKLOG + 1)
        transport = self._transport(target, lambda item: loop.call_soon_threadsafe(self._admit, queue, item))
        transport.start(remote_bridge_command("attach", session_id, target.remote_home))
        for request in (
            {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"protocol_version": "1.1", "role": "observer", "features": ["session_replay_seq", "serve_observers", "assistant_reset"]}},
            {"jsonrpc": "2.0", "id": HISTORY_REQUEST_ID, "method": "session_history_and_subscribe", "params": {"session_id": session_id}},
        ):
            transport.send((json.dumps(request, separators=(",", ":")) + "\n").encode())
        self._queue, self._events = queue, events
        self._event_task = asyncio.create_task(self._consume(transport, queue, events, target.name))

    def _admit(self, queue: asyncio.Queue[TransportItem | None], item: TransportItem | None) -> None:
        if self._queue is not queue: return
        if item is not None and not queue.full():
            queue.put_nowait(item)
            return
        # Detach or ingress overflow abandons the pending chunks.
        self._queue = None
        while not queue.empty(): queue.get_nowait()
        queue.put_nowait(None if item is None else _OVERFLOW)

    async def _consume(
        self, transport: RemoteTransport, queue: asyncio.Queue[TransportItem | None],
        events: asyncio.Queue[StreamEvent | str], display: str,
    ) -> None:
        decoder = BoundedLineDecoder()
        diagnostics = bytearray()
        ending = "disconnected"
        try:
            while True:
                item = await queue.get()
                if item is None: return
                if item is _OVERFLOW: raise RemoteWireError("remote stream overflow")
                if item.stream == "error":
                    reason = item.data.decode("utf-8", "replace")
                    raise RemoteWireError(f"ssh to {display} failed: {reason}")
                if item.stream == "exit":
                    _check_compatible(item.data, bytes(diagnostics), display)
                    if item.data != b"0": raise _ssh_failure(item.data, bytes(diagnostics), display)
                    break
                if item.stream == "stderr": diagnostics.extend(item.data[:MAX_DIAGNOSTIC_BYTES - len(diagnostics)])
                else:
                    for line in decoder.feed(item.data):
                        for event in decode_line(line):
                            if isinstance(event, str):
                                ending = event
                                continue
                            if events.qsize() == _EVENT_BACKLOG:
                                # One history frame can fill the backlog before a ready view runs.
                                await asyncio.sleep(0)
                                if events.qsize() == _EVENT_BACKLOG:
                                    raise RemoteWireError("remote stream overflow")
                            events.put_nowait(event)
        except Exception as exc:  # noqa: BLE001 - every failure must end the view with a visible reason
            events.put_nowait("fatal: " + (str(exc) or type(exc).__name__))
        else:
            events.put_nowait(ending)
        finally:
            if self._queue is queue: self._queue = None
            await transport.close_async()

    async def next_event(self) -> StreamEvent | str:
        if self._events is None: raise RuntimeError("no remote attachment")
        return await self._events.get()

    async def detach(self) -> None:
        if self._queue is not None: self._admit(self._queue, None)
        task = self._event_task
        self._event_task = self._events = None
        # The consumer may not have started yet; let it reach its transport close.
        if task is not None: await asyncio.shield(task)
