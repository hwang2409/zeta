"""Wire-level tests for the completion owner's optional framing read."""

import asyncio
import socket
import struct
from contextlib import asynccontextmanager, suppress

import httpx
import pytest

from tests.support.owned import hang_guard
from zeta.protocol.types import StreamEventType
from zeta.providers import transport
from zeta.providers.completion import (
    CompletionControl,
    CompletionRetryBudget,
    ResetPolicy,
)
from zeta.providers.ollama import OllamaBackend, OllamaError

_BODY = (
    b'{"message":{"content":"ok"},"done":false}\n'
    b'{"message":{"content":""},"done":true,"prompt_eval_count":12,"eval_count":3}\n'
)
_END = b"0\r\n\r\n"
_HANDLE_LOOPBACK = httpx.AsyncHTTPTransport.handle_async_request


@pytest.fixture
def allow_fixture_http(monkeypatch):
    def allow(url):
        async def handle(self, request):
            assert request.url.scheme == "http" and request.url.host == "127.0.0.1"
            assert request.url.port == httpx.URL(url).port
            return await _HANDLE_LOOPBACK(self, request)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)

    return allow


def _chunk(data):
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


class _Endpoint:
    def __init__(self, fault):
        self.fault = fault
        self.posts = []
        self.writers = set()
        self.tasks = set()
        self.connections = 0
        self.close_first = asyncio.Event()
        self.first_closed = asyncio.Event()

    async def handle(self, reader, writer):
        self.connections += 1
        connection = self.connections
        task = asyncio.current_task()
        self.tasks.add(task)
        self.writers.add(writer)
        try:
            while True:
                header_bytes = await reader.readuntil(b"\r\n\r\n")
                headers = dict(line.split(b":", 1) for line in header_bytes.lower().split(b"\r\n")[1:-2])
                body = await reader.readexactly(int(headers[b"content-length"]))
                self.posts.append((connection, body))
                first = len(self.posts) == 1
                if self.fault == "rst-after-post" and connection == 1 and not first:
                    self.reset(writer)
                    return
                writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                if first and self.fault == "buffered-tail":
                    writer.write(_chunk(_BODY + b"invalid tail") + _END)
                else:
                    writer.write(_chunk(_BODY))
                    if first and self.fault in {"hang", "rst-tail"}:
                        await writer.drain()
                        if self.fault == "rst-tail":
                            await asyncio.wait_for(self.close_first.wait(), hang_guard(10))
                            self.reset(writer)
                        else:
                            await reader.read(1)
                        return
                    if first and self.fault == "tail":
                        writer.write(_chunk(b"invalid tail"))
                    writer.write(_END)
                await writer.drain()
                if first and self.fault == "idle-fin":
                    await asyncio.wait_for(self.close_first.wait(), hang_guard(10))
                    writer.write_eof()
                    return
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self.writers.discard(writer)
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()
            self.tasks.discard(task)
            if connection == 1:
                self.first_closed.set()

    @staticmethod
    def reset(writer):
        writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        writer.transport.abort()


@asynccontextmanager
async def _backend(fault, allow_fixture_http, *, reuse, trace=None):
    fixture = _Endpoint(fault)
    server = await asyncio.start_server(fixture.handle, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    allow_fixture_http(url)
    async with server, httpx.AsyncClient(trust_env=False) as control_client:
        # Borrowed clients keep the base close-at-sentinel path.
        backend = OllamaBackend(base_url=url, client=None if reuse else control_client)
        if trace:
            async def attach(request):
                request.extensions["trace"] = trace(fixture)

            backend._lease.client.event_hooks["request"].append(attach)
        try:
            yield backend, fixture
        finally:
            fixture.close_first.set()
            await backend.aclose()
            for writer in tuple(fixture.writers):
                writer.close()
            if fixture.tasks:
                await asyncio.wait_for(asyncio.gather(*fixture.tasks), hang_guard(10))


def _run(backend, attempts=1):
    budget = CompletionRetryBudget(max_attempts=attempts)
    return backend.complete([], [], control=CompletionControl(None, ResetPolicy.NO_RESET, budget, None)), budget


async def _take(backend, attempts=1, *, before_close=None):
    run, budget = _run(backend, attempts)
    events = []
    error = None
    try:
        async for event in run:
            events.append(event)
            if event.type is StreamEventType.MESSAGE_END and before_close is not None:
                before_close.set()
    except OllamaError as exc:
        error = type(exc), exc.retryable
    finally:
        await run.aclose()
    return events, error, budget.attempts


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["normal", "tail", "buffered-tail", "hang", "rst-tail", "idle-fin"])
async def test_framing_close_matches_base_events_usage_and_errors(fault, allow_fixture_http):
    outcomes = []
    for reuse in (False, True):
        async with _backend(fault, allow_fixture_http, reuse=reuse) as (backend, endpoint):
            first = await _take(backend, before_close=endpoint.close_first if fault == "rst-tail" else None)
            if fault == "idle-fin":
                endpoint.close_first.set()
                await asyncio.wait_for(endpoint.first_closed.wait(), hang_guard(10))
            second = await _take(backend)
            assert first[0][-1].data["usage"]["input_tokens"] == 12
            assert first[0][-1].data["usage"]["output_tokens"] == 3
            assert [connection for connection, _ in endpoint.posts] == [1, 1 if reuse and fault == "normal" else 2]
            outcomes.append((first, second))
    assert outcomes[0] == outcomes[1]
    assert all(error is None and attempts == 1 for _, error, attempts in outcomes[1])


@pytest.mark.platform
@pytest.mark.asyncio
async def test_terminal_is_delivered_before_hanging_framing_drain(monkeypatch, allow_fixture_http):
    draining = asyncio.Event()
    release = asyncio.Event()
    original = transport.CompletionBody._drain_framing

    async def gated_drain(body):
        draining.set()
        await asyncio.wait_for(release.wait(), hang_guard(10))
        await original(body)

    # test-contract: seam hold the framing read independently of terminal delivery
    monkeypatch.setattr(transport.CompletionBody, "_drain_framing", gated_drain)
    async with _backend("hang", allow_fixture_http, reuse=True) as (backend, _):
        run, _ = _run(backend)
        try:
            event = await asyncio.wait_for(anext(run), hang_guard(10))
            while event.type is not StreamEventType.MESSAGE_END:
                event = await asyncio.wait_for(anext(run), hang_guard(10))
            assert not draining.is_set()
            close = asyncio.create_task(run.aclose())
            try:
                await asyncio.wait_for(draining.wait(), hang_guard(10))
                assert not close.done()
            finally:
                release.set()
                await asyncio.wait_for(close, hang_guard(10))
        finally:
            release.set()
            await run.aclose()


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["checkout-fin", "rst-after-post"])
@pytest.mark.parametrize("attempts", [1, 2])
async def test_stale_connection_uses_only_existing_retry(fault, attempts, allow_fixture_http):
    injected = False

    def trace(endpoint):
        async def inject(name, _):
            nonlocal injected
            if (
                not injected and fault == "checkout-fin"
                and name == "http11.send_request_headers.started" and len(endpoint.posts) == 1
            ):
                injected = True
                for writer in tuple(endpoint.writers):
                    writer.write_eof()
                    writer.transport.abort()
                await asyncio.wait_for(endpoint.first_closed.wait(), hang_guard(10))
        return inject

    async with _backend(fault, allow_fixture_http, reuse=True, trace=trace) as (backend, endpoint):
        _, error, _ = await _take(backend)
        assert error is None
        events, error, used = await _take(backend, attempts)
        assert used == attempts
        assert (error is not None) == (attempts == 1)
        assert [event.type for event in events].count(StreamEventType.RETRY) == attempts - 1
        expected_connections = [1, 1] if fault == "rst-after-post" else [1]
        if attempts == 2:
            expected_connections.append(2)
        assert [connection for connection, _ in endpoint.posts] == expected_connections
        # A reset after request delivery permits the owner's existing full-POST retry.
        assert len({body for _, body in endpoint.posts}) == 1
