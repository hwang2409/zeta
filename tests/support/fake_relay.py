"""In-memory runner routes for client and bridge tests. Never makes network calls."""
from __future__ import annotations

import asyncio
import json
import re
import secrets
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx

ORIGIN = "https://relay.example.test"
_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
_ID = re.compile(r"[0-9a-f]{32}")
_SLUG = re.compile(r"(?=.{1,32}$)[a-z0-9]+(?:-[a-z0-9]+)*")
_PROJECT = re.compile(r"(?!\.{1,2}$)[a-zA-Z0-9_.-]{1,128}")
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,32}")
REPLY_CAUSE = "relay_reply_cause_v1"


def _timestamp(seconds: float) -> str:
    return (_EPOCH + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def _error(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"code": code})


def _matches(value: object, pattern: re.Pattern[str]) -> bool:
    return isinstance(value, str) and bool(pattern.fullmatch(value))


@dataclass(repr=False)
class _Machine:
    id: str
    slug: str
    bearer: str
    revoked: bool = False


@dataclass(repr=False)
class _Join:
    id: str
    machine: _Machine
    address: str
    session_id: str
    bearer: str
    lease: float
    issued: int = 0
    stream: _Stream | None = None
    capabilities: frozenset[str] = frozenset()

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.machine.id, self.address, self.session_id)


@dataclass(repr=False)
class _Message:
    cursor: int
    recipient: tuple[str, str, str]
    sender: tuple[str, str]
    request: dict
    data: dict
    expires: float


@dataclass(eq=False)
class _Stream(httpx.AsyncByteStream):
    source: AsyncIterator[bytes] = field(init=False, repr=False)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    injected: list[bytes] = field(default_factory=list)
    closed: bool = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self.source

    def close(self) -> None:
        self.closed = True
        self.wake.set()

    async def aclose(self) -> None:
        self.close()
        await self.source.aclose()


class FakeRelay:
    """Use `transport` with RelayClient; `handle` can sit behind a faulting transport.

    `clock` returns seconds on a test clock (default 0); call `tick()` after moving
    it to wake streams. `pause_streams` holds message delivery; `resume_streams`
    wakes it. `stream_opened` is an Event (clear before observing a reconnect).
    `inject_frame` queues raw bytes on active streams for protocol tests; use
    `heartbeat` or `close_stream` for a keepalive or EOF. Pass `address=` to
    target one recipient, or omit it to affect all streams. `revoke` takes a
    machine ID; `issue_token` returns a fresh five-minute enrollment token.
    `capabilities` is what joins may negotiate (an empty set models an older
    relay that echoes none). Like the relay service, `reply_cause` is stored
    for every recipient, is part of a message's identity, needs the sender's
    join to hold the capability for a new id, and streams only to joins that
    hold it.
    """

    def __init__(
        self, clock: Callable[[], float] = lambda: 0, *, capabilities: frozenset[str] = frozenset({REPLY_CAUSE}),
    ) -> None:
        self.clock = clock
        self.capabilities = capabilities
        self.transport = httpx.MockTransport(self.handle)
        self.stream_opened = asyncio.Event()
        self._paused = False
        self._tokens: dict[str, float] = {}
        self._machines: dict[str, _Machine] = {}
        self._joins: dict[str, _Join] = {}
        self._messages: dict[str, _Message] = {}
        self._acked: dict[tuple[str, str, str], int] = {}
        self._cursor = 0

    def issue_token(self) -> str:
        token = secrets.token_urlsafe(32)
        self._tokens[token] = self.clock() + 300
        return token

    def revoke(self, machine_id: str) -> None:
        machine = self._machines[machine_id]
        machine.revoked = True
        self.tick()

    def _active_streams(self, address: str | None = None) -> list[_Stream]:
        return [j.stream for j in self._joins.values() if j.stream and (address is None or address == j.address)]

    def tick(self) -> None:
        for stream in self._active_streams():
            stream.wake.set()

    def pause_streams(self) -> None:
        self._paused = True

    def resume_streams(self) -> None:
        self._paused = False
        self.tick()

    def close_stream(self, *, address: str | None = None) -> None:
        for stream in self._active_streams(address):
            stream.close()

    def inject_frame(self, frame: bytes, *, address: str | None = None) -> None:
        for stream in self._active_streams(address):
            stream.injected.append(frame)
            stream.wake.set()

    def heartbeat(self, *, address: str | None = None) -> None:
        self.inject_frame(b": heartbeat\n\n", address=address)

    def _live(self, join: _Join) -> bool:
        return not join.machine.revoked and self.clock() < join.lease

    def _enroll(self, data: dict) -> httpx.Response:
        slug, token = data.get("slug"), data.get("token")
        if not _matches(slug, _SLUG) or not isinstance(token, str):
            return _error(422, "invalid_request")
        if self._tokens.get(token, -1) <= self.clock():
            return _error(401, "unauthorized")
        if any(m.slug == slug and not m.revoked for m in self._machines.values()):
            return _error(409, "machine_slug_in_use")
        del self._tokens[token]
        machine = _Machine(secrets.token_hex(16), slug, secrets.token_urlsafe(32))
        self._machines[machine.id] = machine
        return httpx.Response(201, json={"machine_id": machine.id, "slug": machine.slug, "bearer": machine.bearer})

    def _join(self, machine: _Machine, data: dict) -> httpx.Response:
        project, session, name = data.get("project_id"), data.get("session_id"), data.get("name")
        if not (_matches(project, _PROJECT) and _matches(session, _ID) and _matches(name, _NAME)):
            return _error(422, "invalid_request")
        address = f"{machine.slug}/{project}/{name}"
        live = [j for j in self._joins.values() if self._live(j) and j.machine is machine]
        old = next((j for j in live if j.address == address), None)
        if old is not None:
            if old.session_id != session:
                return _error(409, "address_in_use")
            self._end_join(old)
        elif len(live) >= 20:
            return _error(409, "join_limit")
        offered = data.get("capabilities", [])
        if not isinstance(offered, list) or offered != sorted(set(offered)) or not all(isinstance(c, str) for c in offered):
            return _error(422, "invalid_request")
        accepted = self.capabilities & frozenset(offered)
        join = _Join(
            secrets.token_hex(16), machine, address, session, secrets.token_urlsafe(32), self.clock() + 90,
            capabilities=accepted,
        )
        self._joins[join.bearer] = join
        response = {
            "join_id": join.id, "address": address, "bearer": join.bearer, "lease_expires_at": _timestamp(join.lease),
        }
        if self.capabilities:
            response["capabilities"] = sorted(accepted)
        return httpx.Response(201, json=response)

    def _end_join(self, join: _Join) -> None:
        join.lease = self.clock()
        if join.stream:
            join.stream.close()
        del self._joins[join.bearer]

    def _addresses(self, params: httpx.QueryParams) -> httpx.Response:
        try:
            limit = int(params.get("limit", "50"))
        except ValueError:
            return _error(422, "invalid_request")
        cursor = params.get("cursor", "page:")
        if not 1 <= limit <= 200 or not cursor.startswith("page:"):
            return _error(422, "invalid_request")
        addresses = sorted(j.address for j in self._joins.values() if self._live(j) and j.address > cursor[5:])
        page = addresses[:limit]
        next_cursor = f"page:{page[-1]}" if len(addresses) > limit else None
        return httpx.Response(200, json={"items": [{"address": a} for a in page], "next_cursor": next_cursor})

    def _send(self, join: _Join, data: dict) -> httpx.Response:
        if not _matches(data.get("id"), _ID) or not all(isinstance(data.get(k), str) for k in ("to", "kind", "title", "body")):
            return _error(422, "invalid_request")
        request = {field: data.get(field) for field in ("id", "to", "kind", "title", "body", "in_reply_to")}
        cause = data.get("reply_cause")
        if "reply_cause" in data and REPLY_CAUSE in self.capabilities:
            if not isinstance(cause, dict) or request["kind"] != "reply" or request["in_reply_to"] is None:
                return _error(422, "invalid_request")
            request["reply_cause"] = cause
        message_id = request["id"]
        now = self.clock()
        sender = (join.address, join.session_id)
        old = self._messages.get(message_id)
        # Retries compare stored identity before any capability check.
        if old is not None and now < old.expires:
            if old.sender != sender or old.request != request:
                return _error(409, "id_conflict")
            return httpx.Response(200, json={"id": message_id, "expires_at": _timestamp(old.expires)})
        if "reply_cause" in request and REPLY_CAUSE not in join.capabilities:
            return _error(409, "capability_unavailable")
        recipient = next((j for j in self._joins.values() if j.address == request["to"] and self._live(j)), None)
        if recipient is None:
            return _error(409, "recipient_not_joined")
        expires = now + 86400
        payload = {
            **request, "from": join.address, "from_session_id": join.session_id, "to_session_id": recipient.session_id,
            "created_at": _timestamp(now), "expires_at": _timestamp(expires),
        }
        self._cursor += 1
        self._messages[message_id] = _Message(self._cursor, recipient.key, sender, request, payload, expires)
        if recipient.stream:
            recipient.stream.wake.set()
        return httpx.Response(201, json={"id": message_id, "expires_at": payload["expires_at"]})

    def _ack(self, join: _Join, cursor: object) -> httpx.Response:
        if type(cursor) is not int or not 0 <= cursor < 2**63:
            return _error(422, "invalid_request")
        acked = self._acked.get(join.key, 0)
        if cursor > max(join.issued, acked):
            return _error(409, "cursor_not_issued")
        self._acked[join.key] = max(acked, cursor)
        return httpx.Response(200, json={"acked_cursor": self._acked[join.key]})

    def _stream(self, join: _Join) -> httpx.Response:
        if join.stream:
            join.stream.close()
        stream = join.stream = _Stream()
        stream.source = self._stream_bytes(join, stream)
        self.stream_opened.set()
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)

    async def _stream_bytes(self, join: _Join, stream: _Stream) -> AsyncIterator[bytes]:
        cursor = self._acked.get(join.key, 0)
        try:
            while self._live(join) and not stream.closed:
                stream.wake.clear()
                if stream.injected:
                    yield stream.injected.pop(0)
                    continue
                message = None if self._paused else self._next_message(join, cursor)
                if message is None:
                    # test-contract: seam models a server connection that can idle indefinitely
                    await stream.wake.wait()
                else:
                    cursor = message.cursor
                    join.issued = max(join.issued, cursor)
                    payload = message.data
                    if REPLY_CAUSE not in join.capabilities:
                        payload = {k: v for k, v in payload.items() if k != "reply_cause"}
                    data = json.dumps(payload, ensure_ascii=False)
                    yield f"id: {cursor}\nevent: message\ndata: {data}\n\n".encode()
        finally:
            if join.stream is stream:
                join.stream = None

    def _next_message(self, join: _Join, cursor: int) -> _Message | None:
        floor = max(cursor, self._acked.get(join.key, 0))
        return min(
            (m for m in self._messages.values() if m.recipient == join.key and m.cursor > floor and self.clock() < m.expires),
            key=lambda m: m.cursor, default=None,
        )

    async def handle(self, request: httpx.Request) -> httpx.Response:
        route = (request.method, request.url.path)
        if route == ("GET", "/relay/healthz"):
            return httpx.Response(200, json={"status": "ok"})
        if len(request.content) > 70 * 1024:
            return _error(413, "request_too_large")
        try:
            data = json.loads(request.content) if request.content else {}
        except ValueError:
            return _error(422, "invalid_request")
        if not isinstance(data, dict):
            return _error(422, "invalid_request")
        if route == ("POST", "/relay/api/enroll"):
            return self._enroll(data)
        auth = request.headers.get_list("Authorization")
        bearer = auth[0].removeprefix("Bearer ") if len(auth) == 1 and auth[0].startswith("Bearer ") else ""
        if route == ("POST", "/relay/api/join"):
            machine = next((m for m in self._machines.values() if m.bearer == bearer and not m.revoked), None)
            return self._join(machine, data) if machine else _error(401, "unauthorized")
        join = self._joins.get(bearer)
        if join is None or not self._live(join):
            return _error(401, "unauthorized")
        return self._joined_route(route, join, request, data)

    def _joined_route(self, route: tuple[str, str], join: _Join, request: httpx.Request, data: dict) -> httpx.Response:
        match route:
            case "POST", "/relay/api/renew":
                join.lease = self.clock() + 90
                return httpx.Response(200, json={"lease_expires_at": _timestamp(join.lease)})
            case "POST", "/relay/api/leave":
                self._end_join(join)
                return httpx.Response(200, json={"ok": True})
            case "GET", "/relay/api/addresses":
                return self._addresses(request.url.params)
            case "POST", "/relay/api/send":
                return self._send(join, data)
            case "GET", "/relay/api/stream":
                assert "last-event-id" not in request.headers and "after" not in request.url.params
                return self._stream(join)
            case "POST", "/relay/api/ack":
                return self._ack(join, data.get("cursor"))
        return httpx.Response(404)
