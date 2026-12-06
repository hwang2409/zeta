"""Own the foreground subscription listener, admitted work and account homes."""

import asyncio
import json
import os
import secrets
import signal
import stat
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from http import HTTPStatus
from ipaddress import ip_address
from pathlib import Path
from threading import Thread
from uuid import uuid4

from .._unix_permissions import prepare_socket_directory
from ..accounts.home import AccountHomes, RefreshStopSnapshot
from ..accounts.publication import atomic_publish
from ..accounts.registry import AccountId
from ..core.http_privacy import private_http_io, response_from_error
from ..core.session import account_home, env_home
from ..protocol.types import (
    OwnedCompletionBackend,
    StreamEventType,
    is_owned_completion_backend,
)
from ..providers.completion import CompletionControl, CompletionRetryBudget, ResetPolicy
from ..providers.factory import build_backend, load_anthropic_oauth_compat
from ..providers.google import GoogleBackend, GoogleCredentialDriver
from ..providers.google_unavailable import GoogleIntegrationUnavailable
from ..runtime.offload import await_joined_offload
from . import anthropic, chat, gemini, request, routing
from .codex_child import CodexStartupError
from .codex_wire import CodexWire, send_error
from .errors import (
    Fault,
    Reason,
    Rejected,
    classify,
    record_failure,
    request_diagnostics,
    stream_rejected,
)
from .errors import status as _status
from .responses import MODEL, InvalidResponses, ResponsesLimit, rewrite_request
from .status import NS, ProcessStatusSnapshot

SOCKETS = 16
ACTIVE = 4
COMPLETION_SECONDS = 30 * 60
DRAIN_SECONDS = 2
SETTLE_SECONDS = 5
SHUTDOWN_SECONDS = 10


def _cancel(task: asyncio.Task) -> None:
    if not task.done() and not task.cancelling():
        task.cancel()


class _Connection(asyncio.StreamReaderProtocol):
    def __init__(self, runtime: "ProxyRuntime") -> None:
        self.reader = asyncio.StreamReader(limit=request.HEADER_LINE)
        self.active: asyncio.Task | None = None
        self.gone = False
        super().__init__(self.reader, lambda _, writer: runtime._accept(self, writer))

    def _disconnect(self) -> None:
        self.gone = True
        if self.active is not None:
            _cancel(self.active)

    def eof_received(self) -> bool | None:
        self._disconnect()
        return super().eof_received()

    def connection_lost(self, exc: Exception | None) -> None:
        self._disconnect()
        super().connection_lost(exc)


class _SSEStream:
    def __init__(self, writer, projection) -> None:
        self._writer = writer
        self._projection = projection
        self.started = False

    async def _write(self, frame: bytes) -> None:
        try:
            self._writer.write(frame)
            async with asyncio.timeout(request.IDLE_SECONDS):
                await self._writer.drain()
        except (OSError, TimeoutError):
            self._writer.transport.abort()
            raise

    async def send(self, run, event) -> None:
        with _projecting(event):
            frame = self._projection.delta(event)
        if frame is None:
            return
        if not self.started:
            run.commit()
            self.started = True
            headers = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            if isinstance(self._projection, chat.Response):
                headers += self._projection.chunk({"role": "assistant"})
            frame = headers + frame
        await self._write(frame)

    async def finish(self, event) -> None:
        if not self.started:
            raise Rejected(Fault.UPSTREAM, upstream_response=event.upstream_response, reason=Reason.TERMINAL)
        with _projecting(event):
            if isinstance(self._projection, anthropic.Stream):
                frame = self._projection.finish(event)
            else:
                frame = self._projection.chunk({}, event.data["stop_reason"]) + b"data: [DONE]\n\n"
        await self._write(frame)

    async def failure(self, fault: Fault) -> None:
        if isinstance(self._projection, anthropic.Stream) and not self._writer.is_closing():
            with suppress(OSError, TimeoutError):
                await self._write(self._projection.failure(fault))


async def _terminal(run, output):
    terminal = None
    async for event in run:
        if event.type is StreamEventType.ASSISTANT_RESET:
            terminal = None
        elif event.type is StreamEventType.ERROR:
            raise Rejected(classify(event.error) if event.error else Fault.UPSTREAM,
                           upstream_response=event.upstream_response)
        elif event.type is StreamEventType.RETRY and event.data.get("kind") == "provider_rate_limit_hold":
            limited = event.data.get("limit") == "subscription" or event.data.get("status_code") == 429
            raise Rejected(Fault.LIMITED if limited else Fault.UPSTREAM, upstream_response=event.upstream_response)
        elif terminal is not None:
            raise Rejected(Fault.UPSTREAM, upstream_response=terminal.upstream_response, reason=Reason.TERMINAL)
        elif event.type is StreamEventType.MESSAGE_END:
            terminal = event
        elif output is not None:
            await output.send(run, event)
    if terminal is None:
        raise Rejected(Fault.UPSTREAM, reason=Reason.TERMINAL)
    return terminal


@contextmanager
def _projecting(event, *invalid: type[Exception]) -> Iterator[None]:
    try:
        yield
    except (Rejected, *invalid) as exc:
        fault = exc.fault if isinstance(exc, Rejected) else Fault.UPSTREAM
        raise Rejected(fault, upstream_response=event.upstream_response, reason=Reason.PROJECTION) from None


def _failure_reason(error: Exception, fault: Fault, response, *, started: bool) -> Reason | None:
    """Return the local stage of a completion failure, or None when the provider failed."""
    if isinstance(error, Rejected) and error.reason is not None:
        return error.reason
    if stream_rejected(error):
        return Reason.STREAM_PARSE
    if started and fault in (Fault.UPSTREAM, Fault.LIMITED):
        return None
    if response is not None and not 200 <= response.status < 300:
        return None
    return Reason.INTERNAL if started else Reason.BACKEND


class ProxyRuntime:
    """Enter to publish the private descriptor; exit to drain and close everything."""

    def __init__(
        self, home: Path, port: int = 0, *, factory=None,
        _google_driver: GoogleCredentialDriver | None = None,
        _codex_account: AccountId | None = None, _codex_client=None,
    ) -> None:
        self._home = home.absolute()
        self._port = port
        self._factory = factory
        self._google_driver = _google_driver
        self._codex_account = _codex_account
        self._codex_client = _codex_client
        self._wire: CodexWire | None = None
        self._homes = AccountHomes()
        self._server: asyncio.Server | None = None
        self._dir_fd: int | None = None
        self._closing = False
        self._descriptor = self._home / "run" / f"subscription-proxy.{os.getpid()}.json"
        self._bearer = secrets.token_urlsafe(32).encode("ascii")
        self._host = b""
        self._connections: dict[asyncio.Task, tuple[_Connection, asyncio.StreamWriter]] = {}
        self._admitted: set[asyncio.Task] = set()
        self._invalid_auth: deque[float] = deque()

    async def __aenter__(self) -> Path:
        try:
            if not 0 <= self._port <= 65535:
                raise ValueError("invalid port")
            await self._open_account()
            port = await self._bind()
            # Join even on cancellation so rollback owns any published descriptor.
            await await_joined_offload(self._publish_descriptor, port)
            await self._server.start_serving()
        except BaseException as exc:
            await self.__aexit__(None, None, None)
            if not isinstance(exc, Exception):
                raise
            raise RuntimeError("Subscription proxy could not start.") from None
        _status("subscription proxy ready")
        return self._descriptor

    async def _open_account(self) -> None:
        self._account = await asyncio.to_thread(
            self._homes.open, account_home(self._home), _google_driver=self._google_driver,
        )

    async def _bind(self) -> int:
        self._server = await asyncio.get_running_loop().create_server(
            lambda: _Connection(self), "127.0.0.1", self._port, start_serving=False,
        )
        port = self._server.sockets[0].getsockname()[1]
        self._host = f"127.0.0.1:{port}".encode("ascii")
        return port

    async def bind_codex(self) -> tuple[int, str]:
        account = self._codex_account
        assert account is not None
        try:
            await self._open_account()
            if not await asyncio.to_thread(self._account.store.is_registered, account):
                raise ValueError
        except (OSError, RuntimeError, ValueError) as exc:
            raise CodexStartupError("codex_account_unavailable") from exc
        try:
            port = await self._bind()
            self._wire = CodexWire(self._account.credentials("codex", account), _client=self._codex_client)
        except (OSError, RuntimeError, ValueError) as exc:
            raise CodexStartupError("codex_bind_failed") from exc
        return port, self._bearer.decode("ascii")

    async def admit_codex(self) -> None:
        assert self._server is not None and self._wire is not None
        await self._server.start_serving()

    async def _serve_codex(self, connection: _Connection, writer: asyncio.StreamWriter) -> None:
        reader = connection.reader
        account, wire = self._codex_account, self._wire
        assert account is not None and wire is not None
        try:
            async with asyncio.timeout(request.HEADER_SECONDS):
                first = await reader.read(1)
                if not first:
                    return
                target = await request.target(reader, first, codex=True)
                length, _ = await request.envelope(reader, target.kind, self._host, self._bearer, self._invalid_auth)
            if len(self._admitted) >= ACTIVE:
                raise Rejected(Fault.BUSY)
            body = await request.body(reader, length, raw=True)
            payload = rewrite_request(body, f"{account}/{MODEL}")
            if self._closing or connection.gone:
                return
            if len(self._admitted) >= ACTIVE:
                raise Rejected(Fault.BUSY)
        except Rejected as exc:
            code = {Fault.AUTH: "local_auth", Fault.LARGE: "request_too_large", Fault.BUSY: "busy"}.get(exc.fault, "invalid_request")
        except ResponsesLimit:
            code = "request_too_large"
        except (TimeoutError, InvalidResponses):
            code = "invalid_request"
        else:
            active = asyncio.current_task()
            assert active is not None
            self._admitted.add(active)
            connection.active = active
            try:
                writer.transport.set_write_buffer_limits(high=128 * 1024, low=64 * 1024)
                if not await asyncio.to_thread(self._account.store.is_registered, account):
                    record_failure(reason=Reason.BACKEND)
                    await send_error(writer, "account_not_found")
                    return
                if self._closing or connection.gone:
                    return
                with private_http_io("zeta.accounts.", "zeta.codex"):
                    await wire.exchange(payload, writer, lambda: self._closing or connection.gone)
            finally:
                self._admitted.discard(active)
                connection.active = None
            return
        record_failure(reason=Reason.REQUEST)
        if not connection.gone and not self._closing:
            await send_error(writer, code)

    def _publish_descriptor(self, port: int) -> None:
        parent = self._descriptor.parent
        prepare_socket_directory(parent)
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise ValueError("unsafe run directory")
        except BaseException:
            os.close(fd)
            raise
        try:
            atomic_publish(fd, self._descriptor.name, json.dumps({
                "version": 1, "base_url": f"http://127.0.0.1:{port}",
                "bearer": self._bearer.decode("ascii"), "pid": os.getpid(),
            }).encode())
        except BaseException:
            self._remove_descriptor(fd)
            raise
        self._dir_fd = fd

    def _remove_descriptor(self, fd: int) -> None:
        try:
            try:
                os.unlink(self._descriptor.name, dir_fd=fd)
            finally:
                os.close(fd)
        except OSError:
            _status("subscription proxy descriptor removal failed")

    def _start_descriptor_removal(self, fd: int) -> asyncio.Future[None]:
        done: Future[None] = Future()

        def remove() -> None:
            try:
                self._remove_descriptor(fd)
            finally:
                done.set_result(None)

        # asyncio.run joins its default executor after the runtime deadline.
        Thread(target=remove, name="zeta-proxy-descriptor", daemon=True).start()
        return asyncio.wrap_future(done)

    def _accept(self, connection: _Connection, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        if self._closing or not peer or not ip_address(peer[0]).is_loopback or len(self._connections) >= SOCKETS:
            writer.close()
            return
        task = asyncio.create_task(self._serve(connection, writer))
        self._connections[task] = connection, writer
        task.add_done_callback(self._connections.pop)

    async def _serve(self, connection: _Connection, writer: asyncio.StreamWriter) -> None:
        reader = connection.reader
        try:
            if self._codex_account is not None:
                with request_diagnostics():
                    try:
                        await self._serve_codex(connection, writer)
                    except Exception:  # noqa: BLE001 - no exception text at the proxy boundary
                        record_failure(reason=Reason.INTERNAL)
                return
            while not (self._closing or connection.gone):
                async with asyncio.timeout(request.IDLE_SECONDS):
                    first = await reader.read(1)
                if not first:
                    return
                with request_diagnostics():
                    try:
                        if await self._serve_request(connection, writer, first):
                            return
                    except Exception:  # noqa: BLE001 - no exception text at the proxy boundary
                        record_failure(reason=Reason.INTERNAL)
                        return
        except (OSError, TimeoutError, asyncio.CancelledError):
            return
        finally:
            writer.close()

    async def _serve_request(self, connection: _Connection, writer: asyncio.StreamWriter, first: bytes) -> bool:
        reader = connection.reader
        request_id = f"req_{uuid4().hex}"
        close = False
        retry = False
        kind = None
        try:
            async with asyncio.timeout(request.HEADER_SECONDS):
                target = await request.target(reader, first)
                kind = target.kind
                if kind is request.Kind.GEMINI and target.model is None:
                    raise Rejected()
                length, close = await request.envelope(
                    reader, kind, self._host, self._bearer, self._invalid_auth,
                )
            if self._closing or connection.gone:
                return True
            if len(self._admitted) >= ACTIVE:
                raise Rejected(Fault.BUSY)
            body = await request.body(reader, length)
            if target.model is not None:
                item = gemini.parse(body, target.model)
            else:
                parser = chat.parse if kind is request.Kind.CHAT else anthropic.parse
                item = parser(body)
            if self._closing or connection.gone:
                return True
            if len(self._admitted) >= ACTIVE:
                raise Rejected(Fault.BUSY)
            result = await self._admit(connection, writer, item)
            if result is None:
                return True
            status, data = self._project_result(kind, request_id, result)
        except Rejected as exc:
            record_failure(reason=Reason.REQUEST)
            status, data = self._project_result(kind, request_id, exc.fault)
            close = True
            retry = exc.fault is Fault.BUSY
        except TimeoutError:
            record_failure(reason=Reason.REQUEST)
            status, data = self._project_result(kind, request_id, Fault.INVALID)
            close = True
        if connection.gone or writer.is_closing():
            return True
        close = close or self._closing
        content = json.dumps(data, allow_nan=False, separators=(",", ":")).encode("ascii")
        writer.write(
            f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(content)}\r\n"
            f"Connection: {'close' if close else 'keep-alive'}\r\n".encode("ascii")
            + (b"Retry-After: 1\r\n" if retry else b"") + b"\r\n" + content
        )
        async with asyncio.timeout(request.IDLE_SECONDS):
            await writer.drain()
        return close

    @staticmethod
    def _project_result(kind, request_id, result):
        if isinstance(result, Fault):
            if kind is request.Kind.GEMINI:
                return gemini.error(result)
            return chat.error(result) if kind is request.Kind.CHAT else result.response(request_id)
        return 200, result

    async def _admit(self, connection: _Connection, writer: asyncio.StreamWriter, item):
        task = asyncio.create_task(self._complete(item, writer))
        self._admitted.add(task)
        connection.active = task
        _status(f"subscription proxy active: {len(self._admitted)}")
        try:
            return await asyncio.shield(task)
        finally:
            connection.active = None
            self._admitted.discard(task)
            _status(f"subscription proxy active: {len(self._admitted)}")

    async def _backend(self, item) -> OwnedCompletionBackend:
        google = isinstance(item, (chat.ChatRequest, gemini.GeminiRequest))
        if google and self._google_driver is None:
            raise GoogleIntegrationUnavailable
        options = {} if google else {"max_tokens": item.max_tokens}
        account, model = await asyncio.to_thread(
            routing.route, item.model, self._account.store, google=google, **options,
        )
        if google and self._factory is None:
            backend = GoogleBackend(self._account.credentials("google", account), self._google_driver, model)
        else:
            options = {} if google else {
                "max_output_tokens": item.max_tokens, "thinking_budget": 0, "registered_account_only": True,
                "oauth_compat_setting": await asyncio.to_thread(load_anthropic_oauth_compat, self._home),
            }
            backend, _ = (self._factory or build_backend)(
                "google" if google else "claude", model, home=self._home, account=account,
                account_runtime=self._account, **options,
            )
        if not is_owned_completion_backend(backend):
            raise Rejected(Fault.INTERNAL)
        return backend

    async def _complete(self, item, writer):
        backend: OwnedCompletionBackend | None = None
        run = None
        terminal = None
        stream = isinstance(item, (chat.ChatRequest, anthropic.MessagesRequest)) and item.stream
        projection = chat.Response(item.model) if isinstance(item, chat.ChatRequest) else None
        output = _SSEStream(writer, projection or anthropic.Stream(item.model)) if stream else None
        with private_http_io("zeta.providers.", "zeta.oauth", "zeta.accounts."):
            try:
                async with asyncio.timeout(COMPLETION_SECONDS):
                    backend = await self._backend(item)
                    control = CompletionControl(
                        None, ResetPolicy.NO_RESET if stream else ResetPolicy.ALLOW_ASSISTANT_RESET,
                        CompletionRetryBudget(), None,
                    )
                    if isinstance(backend, GoogleBackend):
                        run = backend.complete(item.messages, item.tools, control=control, stream=stream)
                    else:
                        run = backend.complete(item.messages, item.tools, control=control)
                    terminal = await _terminal(run, output)
                    if output is not None:
                        await output.finish(terminal)
                        return None
                    with _projecting(terminal, ValueError, TypeError, AttributeError, RecursionError):
                        if isinstance(item, gemini.GeminiRequest):
                            payload = gemini.project(terminal)
                        else:
                            payload = projection.project(terminal) if projection else anthropic.project(terminal, item.model)
                    try:
                        json.dumps(payload, allow_nan=False)
                    except (ValueError, TypeError, RecursionError):
                        raise Rejected(Fault.UPSTREAM, upstream_response=terminal.upstream_response,
                                       reason=Reason.SERIALIZATION) from None
                    return payload
            except Exception as exc:  # noqa: BLE001 - project errors without exception text
                fault = classify(exc)
                response = response_from_error(exc) or (terminal.upstream_response if terminal is not None else None)
                record_failure(response, reason=_failure_reason(exc, fault, response, started=run is not None))
                if output is not None and output.started:
                    await output.failure(fault)
                    return None
                return fault
            finally:
                try:
                    if run is not None:
                        await run.aclose()
                except Exception:  # noqa: BLE001 - never expose an exception at the proxy boundary
                    _status("subscription proxy completion close failed")
                finally:
                    if backend is not None:
                        try:
                            await backend.aclose(report_failure=lambda *_: _status("subscription proxy backend close failed"))
                        except Exception:  # noqa: BLE001 - never expose an exception at the proxy boundary
                            _status("subscription proxy backend close failed")

    def _close_request_admission(self) -> None:
        self._closing = True

    async def close_codex(self, child, owner, private) -> bool:
        snapshot = self._homes.begin_stop(close_request_admission=self._close_request_admission)
        end = snapshot.stop_started + SHUTDOWN_SECONDS
        if self._server is not None:
            self._server.close()
        cleanup = asyncio.create_task(self._close_codex_runtime(child, private, snapshot, end))
        try:
            saved = await self._close_codex_refresh(snapshot, end, owner)
            clean = cleanup.done() and cleanup.result()
            if not clean and not cleanup.done():
                done, _ = await asyncio.wait((cleanup,), timeout=max(0, end - time.monotonic()))
                clean = bool(done) and cleanup.result()
            if not clean:
                _status("codex_cleanup_failed")
            return clean and saved
        finally:
            if not cleanup.done():
                _cancel(cleanup)
            owner.deactivate()

    async def _close_codex_runtime(self, child, private, snapshot: RefreshStopSnapshot, end: float) -> bool:
        for connection, writer in self._connections.values():
            if connection.active is None:
                writer.transport.abort()
        pending = set(self._admitted)
        if pending:
            _, pending = await asyncio.wait(pending, timeout=max(0, min(DRAIN_SECONDS, end - time.monotonic())))
        for task in pending:
            _cancel(task)
        for _, writer in self._connections.values():
            writer.transport.abort()
        try:
            await await_joined_offload(child.settle)
            await self._cleanup_codex_home(private, end)
            async with asyncio.timeout(max(0, end - time.monotonic())):
                if self._server is not None:
                    await self._server.wait_closed()
                if self._connections:
                    await asyncio.wait(tuple(self._connections))
                if self._wire is not None:
                    while any(a.phase in {"admitted", "network"} for a in self._homes.refresh_publication_state(snapshot).attempts):
                        await asyncio.sleep(0.02)
                    await self._wire.close_after_network()
            return True
        except (OSError, RuntimeError, ValueError):
            return False

    async def _cleanup_codex_home(self, private, end: float) -> None:
        done = Future()

        def remove() -> None:
            try:
                private.cleanup()
            except OSError as exc:
                done.set_exception(exc)
            else:
                done.set_result(None)

        Thread(target=remove, daemon=True).start()
        async with asyncio.timeout(max(0, end - time.monotonic())):
            await asyncio.shield(asyncio.wrap_future(done))

    async def _close_codex_refresh(self, snapshot, end: float, owner) -> bool:
        status = None
        while True:
            current = self._homes.refresh_publication_state(snapshot)
            remaining = end - time.monotonic()
            if not current.pending_count or remaining <= 0:
                break
            saving = [attempt for attempt in current.attempts if attempt.phase == "saving"]
            if status is None and len(saving) == 1 and saving[0].deadline > end:
                attempt = saving[0]
                receipt = owner.prepare_saving(visible_after_ns=int(end * NS), deadline_ns=int(attempt.deadline * NS))
                status = (attempt.attempt_id, receipt)
            await asyncio.sleep(max(0, min(0.05, end - time.monotonic())))
        if current.pending_count and status is not None and owner.snapshot_receipt(status[1]) == "published":
            saving = [attempt for attempt in current.attempts if attempt.phase == "saving"]
            if len(saving) == 1 and saving[0].attempt_id == status[0] and not await self._wait_codex_save(snapshot, saving[0]):
                _status("Codex token save failed or result unknown; re-login required")
                return False
            current = self._homes.refresh_publication_state(snapshot)
        if current.pending_count or any(a.phase in {"failed", "deadline_unknown"} for a in current.attempts):
            _status("Codex token save failed or result unknown; re-login required")
            return False
        if self._wire is not None and time.monotonic() < end:
            try:
                async with asyncio.timeout(end - time.monotonic()):
                    await self._homes.close()
            except (OSError, TimeoutError):
                return False
        return True

    async def _wait_codex_save(self, snapshot, attempt) -> bool:
        status = ProcessStatusSnapshot(os.getpid(), "", int(attempt.deadline * NS))
        last = None
        while True:
            now = time.monotonic_ns()
            current = self._homes.refresh_publication_state(snapshot)
            phase = next(a.phase for a in current.attempts if a.attempt_id == attempt.attempt_id)
            if phase != "saving":
                return phase == "published"
            if now >= status.deadline_ns:
                # The publisher observes its immutable deadline under the same lock.
                return False
            n = status.remaining(now)
            if n != last:
                _status(f"subscription proxy: {status.text(now)}")
                last = n
            next_tick = status.deadline_ns - (n - 1) * NS
            await self._homes.close_until(snapshot, next_tick / NS)

    async def __aexit__(self, *_exc: object) -> None:
        if self._closing:
            return
        snapshot = self._homes.begin_stop(close_request_admission=self._close_request_admission)
        end = snapshot.stop_started + SHUTDOWN_SECONDS
        if self._server is not None:
            self._server.close()
        fd, self._dir_fd = self._dir_fd, None
        # Transfer the FD to the worker before draining. The deadline stops
        # waiting, not descriptor cleanup, and does not spend the refresh budget.
        removal = self._start_descriptor_removal(fd) if fd is not None else None
        for connection, writer in self._connections.values():
            if connection.active is None:
                writer.transport.abort()
        pending = set(self._admitted)
        if pending:
            _, pending = await asyncio.wait(pending, timeout=max(0.0, min(DRAIN_SECONDS, end - time.monotonic())))
        for task in pending:
            _cancel(task)
        if pending:
            _, pending = await asyncio.wait(pending, timeout=max(0.0, min(SETTLE_SECONDS, end - time.monotonic())))
        if pending:
            _status("subscription proxy cancellation settlement timed out")
        for _, writer in self._connections.values():
            writer.transport.abort()
        try:
            async with asyncio.timeout(max(0.0, end - time.monotonic())):
                with private_http_io("zeta.accounts."):
                    await self._homes.close()
                if self._server is not None:
                    await self._server.wait_closed()
                if self._connections:
                    await asyncio.wait(tuple(self._connections))
                if removal is not None:
                    await asyncio.shield(removal)
        except Exception:  # noqa: BLE001 - never expose an exception at the proxy boundary
            _status("subscription proxy shutdown did not complete cleanly")
        _status("subscription proxy stopped")


async def run_foreground(port: int) -> int:
    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopped.set)
    try:
        async with ProxyRuntime(env_home(), port) as descriptor:
            print(descriptor, flush=True)
            await stopped.wait()
        return 0
    except Exception:  # noqa: BLE001 - never expose an exception at the proxy boundary
        _status("subscription proxy failed")
        return 2
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)
