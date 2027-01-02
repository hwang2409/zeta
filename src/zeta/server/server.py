from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import secrets
import socket
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from functools import partial
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, Literal

from .._unix_permissions import prepare_socket_directory
from ..accounts.home import keep_request_admission
from ..accounts.remote_login import LoginBroker
from ..config import home_settings
from ..config.settings import load_settings
from ..core.session import SessionError, env_home
from ..core.session_execution import clear_serve_control, publish_serve_control
from ..locking._lease_release import (
    drain_releases,
    pending_releases,
)
from ..runtime.cleanup import CloseOnce
from ..runtime.foreground_events import (
    ForegroundEventPublisher,
    ServeEvent,
    SessionEventSource,
)
from ..session_retention.activation import make_retention_owner
from ..storage_format import (
    StorageFeature,
    feature_enabled,
)
from ..telemetry import Telemetry, TelemetryError
from ..upgrade.hooks import serve_request_admission, serve_startup
from ..upgrade.serve_host import reopen_root, watch_upgrades
from ..web_devices import WebDevices
from ..web_push import WebPush
from . import (
    accounts,
    login,
)
from . import control as control_module
from .accounts import AccountOperations
from .approval_settlement import RequestSettlement, request_settlement
from .approval_settlement.owner import ExcInfo, queue_traceback
from .attention_forms import (
    bind_attention_forms,
    detach_attention_forms,
    stage_attention_forms,
)
from .connections import Admission, ConnectionRegistry
from .control import ServeControl
from .diagnostics import capture_peer_identity, log_stuck_holder
from .handlers.hello import HelloNegotiation, hello_reply, negotiate_hello
from .handlers.projects import ProjectRequests
from .handlers.registry import dispatch as _dispatch_request
from .handlers.request_errors import request_error_frame
from .handlers.resources._home_approval import HomeApproval
from .handlers.resources._mcp_auth import MCPAuth, MCPAuthConnection
from .parking import ParkedPairs
from .protocol import (
    FRAME_CANCEL_GRACE,
    MAX_FRAME_BYTES,
    ErrorDescriptor,
    EventDescriptor,
    FrameCodec,
    FrameWriteOwner,
    MethodDescriptor,
    ProtocolError,
    _Frame,
    resource_error,
    settles_admitted_work,
)
from .role_hosting import ServeRoleHosting
from .runtime import BackendFactory, ServerRuntime
from .session_controllers import (
    HelloAdmission,
    ResidentReleasePolicy,
    SessionController,
    SessionControllers,
    SessionUse,
)
from .session_replay import ReplayScopeId
from .session_visibility import ReadScope, read_scope
from .transport import TcpDiscovery, WebSocketServer, _UnixSocketListener
from .web import configure_web
from .web.access import WebIdentity

logger = logging.getLogger(__name__)


def _report_close_failure(error: BaseException) -> None:
    queue_traceback(logger, "serve close failed", exc_info=(type(error), error, error.__traceback__))


def _redacted(error: Exception, traceback: TracebackType | None) -> ExcInfo:
    """Request logs keep the stack and type, not messages, chains, or payloads."""
    return (Exception, Exception(type(error).__name__), traceback)


# A GC finalizer only queues a lease release; an idle serve must still run it,
# or another process stays refused the session until serve's next lease call.
IDLE_DRAIN_INTERVAL = 1.0


async def _drain_released_leases() -> None:
    while True:
        await asyncio.sleep(IDLE_DRAIN_INTERVAL)
        if not pending_releases():
            continue
        try:
            # a release may wait on a registry lock another thread holds
            await asyncio.to_thread(drain_releases)
        except Exception:  # a failed drain must not stop serve
            logger.exception("draining released leases failed")


class ZetaServer:
    """Serve one controller and negotiated observers over local transports."""

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        cwd: str | Path | None = None,
        socket_path: str | Path | None = None,
        port: int | None = None,
        ws_port: int | None = None,
        ws_discovery: str | Path | None = None,
        ws_origins: tuple[str, ...] = (),
        web: bool = False,
        web_origin: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        tools: str | None = None,
        disallowed_tools: str | None = None,
        require_tools: bool = False,
        allow_hooks: bool | None = None,
        auto_memory: bool | None = None,
        cli_yolo: bool | None = None,
        max_turns: int | None = None,
        approval_reconnect_grace: int = 90,
        backend_factory: BackendFactory | None = None,
        runtime: ServerRuntime | None = None,
        foreground_event_publisher: ForegroundEventPublisher | None = None,
        max_role: str = "controller",
        prebound_socket: socket.socket | None = None,
        telemetry: Telemetry | None = None,
        read_scope: Literal["launch", "home"] = "launch",
    ) -> None:
        # Unix-socket-only serve: no TCP or WebSocket port.
        unix_only = port is None and ws_port is None and (prebound_socket is None or prebound_socket.family == socket.AF_UNIX)
        if socket_path is not None and port is not None:
            raise ValueError("choose socket_path or port, not both")
        if port is not None and not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        self.home = Path(home).expanduser() if home is not None else env_home()
        ws_port, web_app = configure_web(ws_port, web, web_origin, self.home)
        if ws_port is None and ws_origins:
            raise ValueError("ws_origins requires ws_port")
        if ws_port is None and ws_discovery is not None:
            raise ValueError("ws_discovery requires ws_port")
        if ws_discovery is not None:
            ws_discovery = Path(ws_discovery).expanduser()
            if not ws_discovery.is_absolute():
                raise ValueError("ws_discovery must be an absolute path")
        # set by a signal or an upgrade drain; `run_server` then takes the ordinary close
        self.stop_requested = asyncio.Event()
        self.socket_path = (
            Path(socket_path).expanduser().resolve()
            if socket_path is not None
            else self.home / "run" / "serve.sock"
        )
        self.port = port
        # in memory only: a client that sees another id talks to a different server start
        self.instance_id = secrets.token_hex(16)
        self._tcp_discovery: TcpDiscovery | None = None
        self.hello_timeout = 10.0
        # a client that finished hello but never attached is a leaked tab or reconnect bug once idle this long
        self.unattached_idle_timeout = 300.0
        self._connection_warnings: dict[str, tuple[float, int]] = {}
        self.approval_reconnect_grace = approval_reconnect_grace
        # deadlines for a controller connection lost mid-request (tests override).
        # drain this long once another controller contends, then cancel the holder.
        self.lost_request_contended_drain = 5.0
        # after the cancel, log the stuck-holder task dump at this interval.
        self.lost_request_cancel_bound = 1.0
        self._borrowed = runtime is not None
        # a borrowed server shows its host's telemetry; an owning server configures its own in start()
        self.telemetry = telemetry or Telemetry.disabled()
        runtime = runtime or ServerRuntime(
            self.home,
            cwd=cwd,
            provider=provider,
            model=model,
            tools=tools,
            disallowed_tools=disallowed_tools,
            require_tools=require_tools,
            allow_hooks=allow_hooks,
            auto_memory=auto_memory,
            cli_yolo=cli_yolo,
            max_turns=max_turns,
            backend_factory=backend_factory,
            unix_listener_only=unix_only,
            read_scope=read_scope,
        )
        self._enforce_approvals = runtime.enforce_approvals
        self._home_approval = HomeApproval(runtime.cli_yolo, runtime.enforce_approvals)
        self._mcp_auth = MCPAuth()
        self._max_role = max_role
        self._foreground_event_publisher = foreground_event_publisher
        self._foreground_subscription = None
        self._foreground_task: asyncio.Task[None] | None = None
        self._server: asyncio.AbstractServer | None = None
        discovery_path = (
            Path(ws_discovery)
            if ws_discovery is not None
            else self.home / "run" / "serve.ws.json"
        )
        discovery_lock_path = (
            discovery_path.with_name(discovery_path.name + ".lock")
            if ws_discovery is not None
            else self.home / "run" / "serve.ws.lock"
        )
        if ws_port is not None and ws_discovery is not None:
            resolved_discovery = discovery_path.resolve()
            if (
                resolved_discovery.parent == self.home / "run"
                and resolved_discovery.name.startswith("serve.tcp.")
            ):
                raise ValueError("WebSocket discovery must not use a reserved TCP discovery path")
        # None below WEB_DEVICES' epoch: the device_* methods then report web_devices_unavailable
        self.web_devices = (
            WebDevices(self.home)
            if feature_enabled(runtime.manager._storage_lease.observed_epoch, StorageFeature.WEB_DEVICES)
            else None
        )
        # web_push_v1: only a serve that hosts the web app sends push, and only at WEB_DEVICES' epoch
        self.web_push = (
            WebPush(
                self.home, devices=self.web_devices, title_for=self._session_title,
                subject=web_app.proxy_origin or "mailto:zeta@localhost",
            )
            if web_app is not None and self.web_devices is not None
            else None
        )
        self._websocket = (
            WebSocketServer(
                port=ws_port,
                origins=ws_origins,
                web=web_app,
                path=discovery_path,
                lock_path=discovery_lock_path,
                secure_parent=ws_discovery is None,
                accept=self._accept,
                instance_id=self.instance_id,
            )
            if ws_port is not None
            else None
        )
        self.connections: ConnectionRegistry | None = None
        self._retention_owner = (
            make_retention_owner(
                self.home,
                runtime.manager._storage_lease,
                lambda: (
                    0
                    if not self.controllers.has_open_session()
                    else load_settings(home=self.home).settings.retention_days
                ),
                session_available=False,
            )
            if (
                not self._borrowed
                and feature_enabled(
                    runtime.manager._storage_lease.observed_epoch,
                    StorageFeature.SESSION_RETENTION_ACTIVATION,
                )
            )
            else None
        )
        self._account_warnings: tuple[str, ...] = ()
        self._read_scope: ReadScope | None = None  # set in start; None also when unresolved
        self._unix_listener: _UnixSocketListener | None = None
        self._prebound_socket = prebound_socket
        self._frame_writes = FrameWriteOwner()
        self._idle_drain: asyncio.Task[None] | None = None
        self._upgrade_watch: asyncio.Task[None] | None = None
        self._close_task: CloseOnce | None = None
        self.foreground_event_publisher = foreground_event_publisher or ForegroundEventPublisher()
        self._account_homes = None if self._borrowed else runtime.account_homes
        self._watch_notice = runtime.watch_notice
        control = ServeControl(self, runtime, self.foreground_event_publisher)
        # every pair shares this manager; sessionless reads use it with no record
        self.manager = runtime.manager
        self.projects: ProjectRequests | None = None
        self.controllers = SessionControllers(
            control, owns_runtime=not self._borrowed, retention_owner=self._retention_owner, drain_events=self._drain_record_events,
        )
        self.role_hosting = ServeRoleHosting(self, runtime)
        self.account_operations = AccountOperations(
            self.controllers.records,
            lambda: self.controllers.controller_mode == "multi",
            self.controls,
            self.controllers.is_closing,
        )
        # every login this serve starts, for every connection: attempts outlive their connection only when remote
        self.login_broker = LoginBroker(
            self.home, publication_owner=partial(self.account_operations.run, "login_publication", None),
        )
        self._borrowed_source = (control.event_source(runtime.session_id if runtime.opened is not None else None)
                                 if foreground_event_publisher is not None else None)
        self._bind_pair(control)
        self.parking = ParkedPairs(lambda: self.connections, self.controllers)

    def controls(self) -> Iterator[ServeControl]:
        """The attached pair, then every parked pair."""
        yield self.controllers.attached().control
        yield from self.parking.pairs()

    def new_pair(
        self, owner: SessionUse | SessionController | None = None, *, connection: object | None = None
    ) -> SessionUse:
        """Create a pair beside the owner's record, sharing its manager."""
        if self.controllers.controller_mode != "multi":
            self.controllers.require_legacy_parked_room()
        source = owner.record if isinstance(owner, SessionUse) else owner
        if source is None:
            assert self.controllers.controller_mode != "multi"
            source = self.controllers.attached()

        return self.controllers.register(lambda: self._make_sibling_control(source.runtime), connection=connection)

    def _make_sibling_control(self, runtime: ServerRuntime) -> ServeControl:
        control = ServeControl(self, runtime.sibling(), self.foreground_event_publisher)
        self._bind_pair(control)
        return control

    def attach(self, incoming: SessionController, connection: _Client) -> SessionController:
        """Make ``incoming`` the attached pair in one step (no await): park the
        outgoing pair while it holds work, else start its close."""
        previous = self.controllers.attached()
        outgoing = previous.control
        self.controllers.unpark(incoming)
        self.controllers.attach(incoming)
        assert self.connections is not None
        self.connections.replay_session_replaced()
        if outgoing.runtime.opened is not None:
            self.parking.leave(previous, connection)
        return incoming

    def read_scope(self) -> ReadScope:
        """Serve's launch scope, captured once in ``start``; every pair holds the same."""
        if self._read_scope is None:
            raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE)
        return self._read_scope

    def session_statuses(self) -> Mapping[str, str]:
        """Snapshot resident status before a sessionless metadata read goes off-loop."""
        statuses = {}
        for record in self.controllers.records():
            active = record.runtime.state
            if active is None:
                continue
            status = active.status
            if record.control.has_pending_approvals():
                status = "approval"
            elif record.control.turn_busy() or status == "tool":
                status = "running"
            statuses[active.metadata.session_id] = status
        return MappingProxyType(statuses)

    def _bind_pair(self, control: ServeControl) -> None:
        """Point the runtime's sinks at its control; a borrowed runtime keeps its owner's."""
        if not self._borrowed:
            runtime = control.runtime
            # every pair's sessions trace through this server's process telemetry
            runtime.set_telemetry_source(lambda: self.telemetry)
            runtime.set_approval_control_binder(control.bind_policy)
            runtime.set_background_event_sink(control._publish_background_event)
            runtime.set_memory_notice_sink(control._publish_memory_notice)
            runtime.set_run_work_event_sink(control._publish_run_work_event)
            runtime.set_background_wake_sink(control._schedule_background_wake)
            runtime.set_work_changed_sink(
                lambda: self.parking.changed_from_any_thread(control)
            )
            if self._retention_owner is not None:
                async def publish_retention(projection: dict[str, object]) -> None:
                    if projection.get("mode") == "none" and not projection.get("errors"):
                        return
                    if runtime.opened is not None:
                        await control._notify(
                            EventDescriptor.SESSION_RETENTION, runtime.session_id, data=projection,
                        )

                runtime.retention_event_sink = publish_retention
                runtime.retention_wake = self._retention_owner.wake

    async def route_serve_event(self, envelope: ServeEvent, *, turn_id: str | None = None) -> None:
        record = self.controllers.event_record(envelope.source)
        if record is not None:
            await record.control._event(
                envelope.event, session_id=envelope.source.session_id, turn_id=turn_id,
            )

    def _session_title(self, session_id: str) -> str | None:
        """The session's name for a push title (thread); None when it has none."""
        return self.manager.read_metadata(session_id).name or None

    def publish_operator_notice(self, data: dict[str, object], source: SessionEventSource | None = None) -> None:
        """The operator notice sideband (ReplayOutput.publish_notice); a TUI's observer passes no source."""
        source = source or self._borrowed_source
        if self.web_push is not None and source is not None and source.session_id is not None:
            self.web_push.notice(source.session_id, str(data["kind"]))
        if self.connections is not None and source is not None and source.session_id is not None:
            self.connections.publish_notice(self.controllers.event_owner(source), source.session_id, data)

    def publish_session_event(
        self, source: SessionEventSource, event: EventDescriptor, **fields: Any,
    ) -> Admission:
        if self.connections is None:
            return Admission("no_controller")
        return self.connections.publish_session(
            self.controllers.event_owner(source), event, source.session_id,
            legacy_observers=self.controllers.legacy_observers_of(source), **fields,
        )

    def _publish_child_event(
        self, event: EventDescriptor, scope: ReplayScopeId, session_id: str,
        fields: dict[str, object], covers: int | None,
    ) -> None:
        if self.connections is None:
            return
        owner = None
        # Assistant output is exclusive to the selected child replay scope.
        if self.controllers.controller_mode == "multi" and event in {
            EventDescriptor.CHILD_STARTED,
            EventDescriptor.CHILD_PROGRESS,
            EventDescriptor.CHILD_ENDED,
        }:
            record = self.controllers.resident(session_id)
            if record is not None:
                owner = self.controllers.event_owner(record.control.event_source(session_id))
        self.connections.publish_session(
            owner, event, session_id, replay_scope=scope, covers=covers, **fields,
        )

    async def _publish_foreground_events(self) -> None:
        assert self._foreground_subscription is not None and self._borrowed_source is not None
        async for event in self._foreground_subscription:
            await self.route_serve_event(ServeEvent(self._borrowed_source, event))

    async def _drain_record_events(self, record: SessionController) -> None:
        if self.connections is not None:
            await self.connections.drain_record_events(record)

    async def _close_foreground_events(self) -> None:
        # a borrowed publisher belongs to the TUI and outlives this server
        if self._foreground_event_publisher is None:
            self.foreground_event_publisher.close()
            return
        subscription, self._foreground_subscription = self._foreground_subscription, None
        if subscription is not None:
            self._foreground_event_publisher.unsubscribe(subscription)
        task, self._foreground_task = self._foreground_task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def publish_update(self, old_revision: str, new_revision: str) -> None:
        if self.connections is not None:
            await self.connections.publish_global(
                EventDescriptor.ZETA_UPDATED, required_feature="zeta_updated",
                data={"old_revision": old_revision, "new_revision": new_revision},
            )

    @property
    def address(self) -> str:
        if self.port is not None:
            return f"127.0.0.1:{self.port}"
        return str(self.socket_path)

    async def commit_home_settings(self, call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        assert self.connections is not None
        return await self._home_approval.commit(self.connections, call)

    async def refresh_home_settings(
        self, *, include_model: bool = False, include_rules: bool = False,
    ) -> dict[str, Any]:
        return await self.commit_home_settings(
            lambda: home_settings.get(
                self.home, include_model=include_model, include_rules=include_rules,
            )
        )

    async def start(self) -> None:
        if self.port is None and self._prebound_socket is None:
            # Prove the socket directory before starting any serve owners.
            await asyncio.to_thread(prepare_socket_directory, self.socket_path.parent)
        if not self._borrowed and not self.telemetry.enabled():
            try:
                self.telemetry = await asyncio.to_thread(
                    lambda: Telemetry.configure(load_settings(home=self.home).settings, self.home)
                )
            except TelemetryError as exc:
                raise SessionError(str(exc)) from None
        if not self._borrowed:
            await self.controllers.attached().runtime.initialize_project_registry()
            self._account_warnings = await accounts.migrate(self.home)
        registry = self.manager.project_registry
        if registry is not None:
            self.projects = ProjectRequests(home=self.home, manager=self.manager, registry=registry)
        launch = self.controllers.attached().runtime
        await launch.capture_launch_scope()
        try:
            self._read_scope = read_scope(launch)
        except ProtocolError:
            self._read_scope = None  # unresolved: by-id reads fail closed
        self.connections = ConnectionRegistry(
            asyncio.get_running_loop(), self._publish_child_event
        )
        if (await self.refresh_home_settings())["settings_malformed"]:
            raise SessionError("settings.toml is malformed")
        if not self._borrowed:  # a TUI's observer: the TUI host owns this process's upgrade part
            await serve_startup(self.home, lambda session_id: reopen_root(self, session_id))
        if self.port is None:
            if self._prebound_socket is not None:
                self._server = await asyncio.start_unix_server(
                    self._accept, sock=self._prebound_socket, limit=MAX_FRAME_BYTES + 1
                )
            else:
                self._unix_listener = await _UnixSocketListener.start(
                    self.socket_path, self._accept
                )
                self._server = self._unix_listener.server
                # Role leases this serve takes name this socket, so a takeover reaches this serve.
                publish_serve_control(
                    self.socket_path, home_epoch=self.manager._storage_lease.observed_epoch
                )
        else:
            try:
                self._server = await asyncio.start_server(
                    partial(self._accept, tcp=True),
                    "127.0.0.1", self.port, limit=MAX_FRAME_BYTES + 1, start_serving=False,
                )
                self.port = int(self._server.sockets[0].getsockname()[1])
                self._tcp_discovery = TcpDiscovery(self.home, self.port, self.instance_id, self._warn_connection)
                await self._tcp_discovery.start(self._server)
            except BaseException:
                await self.close()
                raise
        if self._websocket is not None:
            try:
                await self._websocket.start()
            except BaseException:
                await self.close()
                raise
        if self.web_push is not None:
            self.web_push.start()
        self._idle_drain = asyncio.create_task(_drain_released_leases())
        if not self._borrowed:
            try:
                self._upgrade_watch = await watch_upgrades(self)
            except BaseException:
                await self.close()
                raise
        if self._foreground_event_publisher is not None:
            self._foreground_subscription = self._foreground_event_publisher.subscribe()
            self._foreground_task = asyncio.create_task(self._publish_foreground_events())
        self.controllers.bind_retention_planner()
        self.role_hosting.start()

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self, *, approval_settlement_timeout: float | None = None) -> None:
        if self._close_task is None:
            self._close_task = CloseOnce(
                self._close_all(approval_settlement_timeout), _report_close_failure
            )
        elif self._close_task.done():
            return
        # Waiting must not cancel the one coordinator, even on repeated cancels.
        await self._close_task.wait(finish_before_cancel=True)

    async def _close_all(self, approval_settlement_timeout: float | None) -> None:
        first: BaseException | None = None

        async def attempt(operation: Awaitable[object]) -> None:
            nonlocal first
            try:
                await operation
            except BaseException as exc:  # noqa: BLE001
                if first is None:
                    first = exc

        # Freeze every admission owner before taking either generation snapshot.
        registry = self.connections
        if registry is not None:
            # queued before admission freezes; the bounded flush below sends it, no extra wait
            for client in registry.clients():
                registry.publish_connection(
                    client, EventDescriptor.SERVER_CLOSING, None,
                    data={"reason": "shutdown", "instance_id": self.instance_id},
                )
            registry.stop_admission()
        if self._tcp_discovery is not None:
            self._tcp_discovery.stop_admission()
        await attempt(self.role_hosting.close())
        self.controllers.freeze()
        self.account_operations.freeze()
        if self._account_homes is not None:
            self._account_homes.begin_stop(close_request_admission=keep_request_admission)
        clients = () if registry is None else registry.clients()
        records = self.controllers.records()
        if registry is not None:
            await attempt(registry.stop_producers())
        await attempt(self._close_foreground_events())
        if self._retention_owner is not None:
            await attempt(self._retention_owner.stop())
        for task in (self._idle_drain, self._upgrade_watch):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._idle_drain = self._upgrade_watch = None
        if self.web_push is not None:
            await attempt(self.web_push.close())

        async def drain(tasks: tuple[asyncio.Task[None], ...]) -> None:
            await asyncio.gather(*tasks, return_exceptions=True)
            for task in tasks:
                if not task.cancelled():
                    await attempt(task)

        handlers = tuple(task for client in clients for task in (client._run_task, *client._control) if task)
        releases = tuple(asyncio.create_task(client.release_controller()) for client in clients)
        logins = tuple(asyncio.create_task(client.logins.close()) for client in clients)
        await drain(logins)
        await attempt(self.login_broker.close())
        if registry is not None:
            await attempt(registry.stop_reads())
        for handler in handlers:
            handler.cancel()
        await drain(handlers)
        await drain(releases)
        await attempt(self.account_operations.drain())
        if registry is not None:
            await attempt(registry.end_replay(self.controllers.interaction_connections()))

        # The record owner waits for setup and transferred read completions.
        await attempt(self.controllers.close(records, approval_settlement_timeout))
        if self._account_homes is not None:
            await attempt(self._account_homes.close())
        if registry is not None:
            await attempt(registry.flush_all(clients))
            await attempt(registry.stop_workers(clients))
        for client in clients:
            await attempt(client.close())
        await attempt(self._mcp_auth.aclose())
        await attempt(self._frame_writes.aclose())
        try:
            if self._websocket is not None:
                await attempt(self._websocket.close())
            if self._unix_listener is not None:
                clear_serve_control(self.socket_path)
                await attempt(self._unix_listener.close())
            elif self._server is not None:
                self._server.close()
                await attempt(self._server.wait_closed())
        finally:
            if self._tcp_discovery is not None:
                await attempt(self._tcp_discovery.close())
                self._tcp_discovery = None
            self.connections = None
            self._server = None
            self._unix_listener = None
            if not self._borrowed:
                # Keep telemetry available through all other shutdown steps.
                await attempt(asyncio.to_thread(self.telemetry.shutdown))
        if first is not None:
            raise first

    def _warn_connection(self, message: str, *args: object) -> None:
        suppressed = self._take_log_window(message)
        if suppressed is not None:
            logger.warning(message + " (suppressed %d since last warning)", *args, suppressed)

    def _take_log_window(self, message: str) -> int | None:
        now = time.monotonic()
        next_warning, suppressed = self._connection_warnings.get(message, (now, 0))
        if now < next_warning:
            self._connection_warnings[message] = (next_warning, suppressed + 1)
            return None
        self._connection_warnings[message] = (now + 60.0, 0)
        return suppressed

    async def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *, tcp: bool = False
    ) -> None:
        registry = self.connections
        if registry is None:
            writer.close()
            return
        client = _Client(self, reader, writer)
        discovery = self._tcp_discovery if tcp else None  # the registry admits TCP only after its token hello
        hello = None if discovery is None else await discovery.handshake(client, self.hello_timeout)
        if discovery is not None and hello is None:
            return
        try:
            registry.register(client)
        except ProtocolError as exc:
            self._warn_connection("refusing serve connection: %s", exc)
            request_id = None if hello is None else hello["id"]
            await client.refuse(ProtocolError(exc.descriptor, exc.message, request_id=request_id))
            return
        except RuntimeError as exc:
            self._warn_connection("refusing serve connection: %s", exc)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            return
        await client.run(hello)


class _Client:
    def __init__(
        self,
        server: ZetaServer,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self.server = server
        self.reader = reader
        self.writer = writer
        if server.connections is None:
            server.connections = ConnectionRegistry(
                asyncio.get_running_loop(), server._publish_child_event
            )
            server.connections.register(self)
        self.connections = server.connections
        self.logins = login.Logins(server.login_broker)
        self._mcp_auth_connection = MCPAuthConnection()
        self._attention_forms = None
        self._staged_attention_forms = None
        self.handshaken = False
        # sticky: a legacy hello, the controller role, or a subscription exempts it from the unattached idle deadline
        self._attached = False
        self.role: str | None = None
        self.max_role = getattr(reader, "max_role", server._max_role)
        # web_identity_v1: how the hosted web app's socket was admitted; None on other transports
        self.web_identity: WebIdentity | None = getattr(reader, "web_identity", None)
        self.protocol_version = "1.0"
        self.features: frozenset[str] = frozenset()
        self._write_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._closed = False
        self._local_close = False
        self._controller_release: asyncio.Future[object] | None = None
        self._transport_failed = False  # the peer or a write failed: close skips the flush
        self._read_buffer = bytearray()
        # the request this connection runs now (method, id, monotonic start), its
        # handler task, and the one pending socket read; used to detect loss
        # while a handler runs and to dump a stuck holder. A contended-slot
        # refusal log also reads these plus the peer facts captured once at
        # accept and the connect/last-frame clocks to name and age both the
        # holder and the refused connection (no behavior change).
        self._request: tuple[str, str | int, float] | None = None
        self._run_task: asyncio.Task[object] | None = None
        self._resume_wake: ServeControl | None = None
        self._resume_scope = contextlib.ExitStack()
        self._chunk_read: asyncio.Task[bytes] | None = None
        # read while an ordinary request runs: running control-lane tasks, and the rest in wire order
        self._control: set[asyncio.Task[bool]] = set()
        self._pending: collections.deque[tuple[dict[str, Any] | ProtocolError, int]] = collections.deque()
        self._peer = capture_peer_identity(reader, writer)
        self._connected_at = time.monotonic()
        self._last_frame_at = self._connected_at
        self._client_version: str | None = None
        self._hello_admission = None
        self._hello_claim_attempted = False
        self._hello_claim_result: bool | None = None
        self.codec = FrameCodec()

    @property
    def mcp_auth_owner(self) -> MCPAuthConnection | None:
        if self.server.controllers.controller_mode == "multi":
            return self._mcp_auth_connection
        return None

    async def run(self, hello: dict[str, Any] | None = None) -> None:
        try:
            while True:  # _next_request ends the loop once the connection stops accepting
                request = hello if hello is not None else await self._next_request()
                hello = None
                if request is None:
                    break
                self._request = (request["method"], request["id"], time.monotonic())
                handling = asyncio.create_task(self._handle(request))
                self._run_task = handling
                if await self._run_request(handling):
                    await self._handle_loss(handling)
                    self._transport_failed = True
                    break
                self._run_task = self._request = None
                if not self.handshaken and not handling.result():
                    break
        finally:
            # a cancel of the connection task (server teardown) must also stop an
            # in-flight handler; the EOF-loss path already awaited it to done.
            handler = self._run_task
            for task in (handler, *self._control) if not self.connections.frozen else ():
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
            self._cancel_pending_read()
            if not self.connections.frozen:
                await self.close(graceful=not self._transport_failed)

    async def _next_request(self) -> dict[str, Any] | None:
        """Read and parse the next request; None ends the connection."""
        while not self.connections.frozen and not (self._local_close and "multi_controller" in self.features):
            if self._pending:
                request = self._pending.popleft()[0]
                if isinstance(request, dict):
                    return request
                await self._write(self.codec.error_response(request.request_id, request.descriptor, request.message, request.data))
                continue
            line = await self._read_line()
            if self.connections.frozen or line is None:
                return None
            if not line:
                self._release_dead_connection()
                self._transport_failed = True
                return None
            self._last_frame_at = time.monotonic()
            try:
                return self.codec.parse_request(line)
            except ProtocolError as exc:
                await self._write(self.codec.error_response(exc.request_id, exc.descriptor, exc.message, exc.data))
                if not self.handshaken:
                    return None
        return None

    async def _read_line(self) -> bytes | None:
        """The next frame, b"" at EOF; None when the hello or unattached idle deadline ends the connection."""
        if not self.handshaken:
            line = await self.read_frame_before(self.server.hello_timeout, "hello")
            if line is None:
                self._transport_failed = True
            return line
        if not self._attached:
            self._attached = self._claims_attachment()
        if self._attached:
            return await self._read_frame() or b""
        line = await self.read_frame_before(self.server.unattached_idle_timeout, "unattached idle")
        if line is None and not self.connections.frozen:
            await self._write(self.codec.error_response(
                None, ErrorDescriptor.UNATTACHED_IDLE_TIMEOUT, "unattached connection idle deadline expired"
            ))
        return line

    async def _run_request(self, handling: asyncio.Task[bool]) -> bool:
        """Run one ordinary request, and the control requests read meanwhile, to
        completion while reading the socket ahead.

        Ordinary requests stay serial in wire order and never overtake an
        earlier control request; a control-lane request read meanwhile starts at
        once (``_take_ahead``). A peer that closes mid request is seen at once.
        Return ``True`` if the peer closed (EOF).
        """
        while not handling.done() or self._control:
            self._take_ahead()
            running = set(self._control) if handling.done() else {handling, *self._control}
            if len(self._read_buffer) + sum(size for _, size in self._pending) > MAX_FRAME_BYTES:
                # read-ahead bound reached (one max frame); wait for the handlers.
                await asyncio.wait(running)
                break
            chunk = self._ensure_chunk_read()
            await asyncio.wait({*running, chunk}, return_when=asyncio.FIRST_COMPLETED)
            if chunk.done():
                self._chunk_read = None
                data = chunk.result()
                if not data:
                    return True
                self._read_buffer.extend(data)
        await handling
        return False

    def _take_ahead(self) -> None:
        """Start each control-lane request read while an ordinary one (not hello) runs;
        queue the rest in wire order. An oversized line is left to the serial reader."""
        stopped = self.connections.frozen or self._local_close  # shutdown owns the tasks started before
        if stopped or not self.handshaken or self._request is None or self._request[0] == "hello":
            return
        while 0 < (end := self._read_buffer.find(b"\n") + 1) <= MAX_FRAME_BYTES:
            line = bytes(self._read_buffer[:end])
            del self._read_buffer[:end]
            self._last_frame_at = time.monotonic()
            try:
                request: dict[str, Any] | ProtocolError = self.codec.parse_request(line)
            except ProtocolError as exc:
                request = exc
            descriptor = MethodDescriptor.for_wire(request["method"]) if isinstance(request, dict) else None
            decisions_read = (
                isinstance(request, dict) and request["method"] == "slash_run"
                and request["params"].get("text") in ("/decisions", "/decisions action")
            )
            if descriptor is not None and (descriptor.control_lane or decisions_read):
                task = asyncio.create_task(self._handle(request))
                self._control.add(task)
                task.add_done_callback(self._control.discard)
            else:
                self._pending.append((request, end))

    async def _handle_loss(self, handling: asyncio.Task[bool]) -> None:
        """Peer EOF while a request runs: start no new request, hold the slot
        until the handler and the control requests sent before EOF end, and
        cancel them only once another controller contends for the slot."""
        detach_attention_forms(self)
        if self.connections.frozen:
            return
        if self._local_close:
            # a local server close cancels the handler at once and releases via
            # close(); no remote hello waits on it.
            handling.cancel()
            with contextlib.suppress(BaseException):
                await handling
            return
        if "multi_controller" in self.features:
            # Discovery can be pending before start returns its launch URL.
            await self.server._mcp_auth.close_connection(self._mcp_auth_connection)
        contended = self.connections.mark_lost(self)
        # a control request sent before EOF keeps its effect; none starts after EOF
        held = asyncio.gather(handling, *self._control, return_exceptions=True)
        if contended is None:
            with contextlib.suppress(BaseException):
                await held
            return
        contended_wait = asyncio.create_task(contended.wait())
        try:
            await asyncio.wait(
                {held, contended_wait}, return_when=asyncio.FIRST_COMPLETED
            )
            if not held.done():
                # a controller hello is waiting: drain briefly so a handler that
                # is about to finish keeps its side effects, then cancel.
                await asyncio.wait(
                    {held}, timeout=self.server.lost_request_contended_drain
                )
                if not self.connections.frozen and not held.done():
                    held.cancel()
                    await self._await_handler_held(held)
        finally:
            contended_wait.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await contended_wait
        with contextlib.suppress(BaseException):
            await held
        self._release_dead_connection()

    async def _await_handler_held(self, handling: asyncio.Future[Any]) -> None:
        """Hold the slot until the cancelled handler ends; dump the stuck holder
        at each cancel-bound interval so a swallowed cancel stays visible."""
        while True:
            done, _ = await asyncio.wait(
                {handling}, timeout=self.server.lost_request_cancel_bound
            )
            if done:
                return
            log_stuck_holder(
                self,
                self.connections.output_state(self),
                reason="controller slot held; lost holder's request did not end after cancel",
            )

    async def _handle(self, request: dict[str, Any]) -> bool:
        """Return whether a rejected hello may be retried on this socket."""
        with request_settlement() as settlement:
            if request["method"] != "resume":
                return await self._handle_request(request, settlement)
            with self._resume_scope:
                try:
                    return await self._handle_request(request, settlement)
                finally:
                    self._resume_wake = None

    def hold_resume_wake(self, control: ServeControl) -> None:
        self._resume_scope.enter_context(control.hold_wake_attach(self))
        self._resume_wake = control

    async def _handle_request(
        self, request: dict[str, Any], settlement: RequestSettlement,
    ) -> bool:
        retry_hello = False
        request_id = request["id"]
        await self.connections.wait_until_settled(self)
        try:
            await serve_request_admission(self, settles=settles_admitted_work(request["method"], self.features))
            with self._traced(request):
                result = await self._dispatch(
                    request_id, request["method"], request["params"]
                )
        except ProtocolError as exc:
            frame = self.codec.error_response(
                exc.request_id if exc.request_id is not None else request_id,
                exc.descriptor, exc.message, exc.data,
            )
            if not self.handshaken and exc.descriptor is ErrorDescriptor.SESSION_CONTROLLED:
                # Don't promote the output queue to ready on a refused hello.
                retry_hello = await self._write_physical(frame)
            else:
                await self._reply_error(request, settlement, frame)
                if not self.handshaken:
                    self.connections.release(self)
        except Exception as exc:  # noqa: BLE001 - keep the socket alive
            frame, unexpected = request_error_frame(self.codec, request_id, exc)
            await self._reply_error(request, settlement, frame, internal=exc if unexpected else None)
        else:
            if request["method"] in {"session_history_and_subscribe", "session_interaction_join", "child_run_events"}:
                def baseline_builder(result):
                    return self.connections._shape_history_for_features(
                        self, self.connections.child_runs.with_baseline(result)
                    )
                written = await self.connections.admit_join_response(
                    self, request_id, result, baseline_builder
                )
            else:
                written = await self._write(self.codec.response(request_id, result))
            if (
                written and request["method"] == "resume" and self._resume_wake is not None
                and isinstance(result, dict) and result.get("attached") == "live_turn"
            ):
                self._resume_wake.replay_wake_start(self)
            if (
                written
                and request["method"] == "hello"
                and self.role == "controller"
                and "approval_reconnect" in self.features
            ):
                if self.server.controllers.controller_mode == "multi":
                    record = self.server.controllers.controller_for(self)
                    if record is None:
                        raise RuntimeError("multi controller has no session owner")
                    await record.control.controller_ready(reconnect=True)
                else:
                    for control in self.server.controls():
                        await control.controller_ready(reconnect=True)
        return retry_hello

    async def _reply_error(
        self, request: dict[str, Any], settlement: RequestSettlement, frame: _Frame,
        *, internal: Exception | None = None,
    ) -> None:
        if not await self._write(frame):
            return
        method, request_id = request["method"], request["id"]
        message = "serve request failed: %s id=%r"
        if (failure := settlement.failure) is not None:
            assert failure.request_disposition is not None
            # Filtering is not logging: a filtered request logger leaves the owner to report.
            emits = logger.isEnabledFor(logging.ERROR)
            failure.request_disposition.set_result(emits)
            if emits:
                queue_traceback(logger, message, method, request_id,
                                exc_info=_redacted(failure.error, failure.traceback))
        elif internal is not None and logger.isEnabledFor(logging.ERROR):
            suppressed = self.server._take_log_window(message)
            if suppressed is not None:
                queue_traceback(logger, message + " (suppressed %d since last error)",
                                method, request_id, suppressed,
                                exc_info=_redacted(internal, internal.__traceback__))

    @contextlib.contextmanager
    def _traced(self, request: dict[str, Any]) -> Iterator[None]:
        """Serve span for one request, under the client's W3C parent once it negotiated `otel`.

        Tasks the handler starts (a send's turn) copy this context. A malformed
        carrier is ignored whole and leaves only a value-free event on the span.
        """
        telemetry = self.server.telemetry
        # hello itself is never parented: features are still empty while it runs
        received = request["trace_context"] if "otel" in self.features else {}
        carrier = {key: value for key, value in received.items() if type(value) is str}
        accepted = telemetry.extract(carrier)
        malformed = any(key not in accepted for key in received)
        with (
            telemetry.use_trace_context({} if malformed else accepted),
            telemetry.serve_span(request["method"]) as span,
        ):
            if malformed:
                span.invalid_propagation()
            yield

    async def _read_frame(self) -> bytes | None:
        """Read one line while retaining a bounded prefix of oversized input."""
        while True:
            newline = self._read_buffer.find(b"\n")
            if newline >= 0:
                end = newline + 1
                if end <= MAX_FRAME_BYTES:
                    line = bytes(self._read_buffer[:end])
                    del self._read_buffer[:end]
                    return line
                prefix = bytes(self._read_buffer[:MAX_FRAME_BYTES])
                del self._read_buffer[:end]
                return prefix + b"\n"
            if len(self._read_buffer) > MAX_FRAME_BYTES:
                prefix = bytes(self._read_buffer[:MAX_FRAME_BYTES])
                self._read_buffer.clear()
                return await self._discard_oversized_frame(prefix)
            chunk = await self._read_chunk()
            if not chunk:
                if not self._read_buffer:
                    return None
                line = bytes(self._read_buffer)
                self._read_buffer.clear()
                return line
            self._read_buffer.extend(chunk)

    async def read_frame_before(self, timeout: float, deadline: str) -> bytes | None:
        """Read a frame before ``deadline`` expires: b"" at EOF, None when it expires."""
        try:
            async with asyncio.timeout(timeout):
                line = await self._read_frame() or b""
        except TimeoutError:
            self.server._warn_connection(f"closing serve connection: {deadline} deadline expired")
            return None
        if line:
            self._last_frame_at = time.monotonic()
        return line

    async def refuse(self, error: ProtocolError | None) -> None:
        """Close a connection that never entered the registry, sending ``error`` first when given."""
        with contextlib.suppress(OSError):
            if error is not None:
                await self._write_physical(self.codec.error_response(error.request_id, error.descriptor, error.message))
        self._cancel_pending_read()
        if error is not None and getattr(self.writer, "can_write_eof", lambda: False)():
            await self._linger_after_refusal()
        self.writer.close()
        with contextlib.suppress(OSError):
            await self.writer.wait_closed()

    async def _linger_after_refusal(self) -> None:
        """Half-close, then drain the peer until its EOF (at most FRAME_CANCEL_GRACE).

        A stream socket closed with the peer's unread hello resets it, and a peer whose
        hello arrives after the close gets EPIPE; either way it loses the refusal it
        has not read yet. The write finishes in the same loop turn, so this is common.
        """
        with contextlib.suppress(OSError, TimeoutError):
            self.writer.write_eof()
            async with asyncio.timeout(FRAME_CANCEL_GRACE):
                while await self._read_raw():
                    pass

    def _claims_attachment(self) -> bool:
        """A legacy hello binds the server's one session; in multi mode the controller role or a subscription is a claim."""
        return (
            self.server.controllers.controller_mode != "multi"
            or self.role in {"controller", "fleet_controller"}
            or self.connections.replay.scope_for(self) is not None
        )

    def _ensure_chunk_read(self) -> asyncio.Task[bytes]:
        """One pending socket read, shared by the run loop and read-ahead so a
        single reader never has two concurrent reads."""
        if self._chunk_read is None:
            self._chunk_read = asyncio.create_task(self._read_raw())
        return self._chunk_read

    async def _read_raw(self) -> bytes:
        try:
            return await self.reader.read(65_536)
        except ConnectionError:
            # A failed write to a gone peer stores its error in the reader; that is EOF.
            return b""

    async def _read_chunk(self) -> bytes:
        chunk = self._ensure_chunk_read()
        data = await chunk
        if self._chunk_read is chunk:
            self._chunk_read = None
        return data

    def _cancel_pending_read(self) -> None:
        if self._chunk_read is not None:
            self._chunk_read.cancel()
            self._chunk_read = None

    def peer_closed(self) -> bool:
        """Best-effort: has this connection's peer gone away (EOF / transport lost)?

        A heuristic for diagnostics; a buffered unread frame can hide EOF on a
        unix socket, which is acceptable here.
        """
        reader_peer_closed = getattr(self.reader, "peer_closed", None)
        if reader_peer_closed is not None:  # WebSocketConnection adapter
            return bool(reader_peer_closed())
        return self.reader.at_eof() or self.writer.is_closing()

    async def _discard_oversized_frame(self, prefix: bytes) -> bytes:
        """Discard an oversized line and preserve any complete later frames."""
        while True:
            chunk = await self._read_chunk()
            if not chunk:
                return prefix + b"\n"
            newline = chunk.find(b"\n")
            if newline < 0:
                continue
            self._read_buffer.extend(chunk[newline + 1 :])
            return prefix + b"\n"

    @property
    def resident_release_policy(self) -> ResidentReleasePolicy:
        return ResidentReleasePolicy(
            reconnect="approval_reconnect" in self.features,
            keep_turn="turn_reconnect" in self.features,
        )

    def _begin_controller_release(self) -> asyncio.Future[object] | None:
        detach_attention_forms(self)
        if self._controller_release is not None:
            return self._controller_release
        if (
            self.role == "controller"
            and self._hello_admission is not None
            and self.connections.is_controller(self)
        ):
            if self.server.controllers.controller_mode == "multi":
                self._controller_release = self.server.controllers.begin_controller_release(self)
            else:
                reconnect = "approval_reconnect" in self.features and not self.connections.frozen
                keep_turn = "turn_reconnect" in self.features
                self._controller_release = asyncio.gather(*(
                    control.begin_controller_release(
                        reconnect=reconnect, keep_turn=keep_turn
                    )
                    for control in self.server.controls()
                ))
        return self._controller_release

    async def release_controller(self) -> None:
        release = self._begin_controller_release()
        if release is not None:
            await asyncio.shield(release)

    async def wait_for_lost_holder(self, session_id: str, deadline: float) -> None:
        """A multi controller lost while its request runs still holds its
        sessions until that request ends; an acquisition of one of them waits
        for the release, as a legacy controller hello waits for the slot."""
        holder = self.server.controllers.holder_of(session_id)
        if holder is not None and holder is not self:
            await self.connections.wait_for_lost_controller(deadline, holder)

    def _release_dead_connection(self) -> None:
        if self._local_close or self.connections.frozen:
            return
        self._begin_controller_release()
        self.server.controllers.release_connection(self)
        self.connections.release(self)

    def stop_transport(self) -> None:
        self._local_close = True
        with contextlib.suppress(BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.writer.close()

    async def close(self, *, graceful: bool = False) -> None:
        async with self._close_lock:
            if self._closed:
                return
            first: BaseException | None = None

            async def attempt(operation: Awaitable[object]) -> None:
                nonlocal first
                try:
                    await operation
                except BaseException as exc:  # noqa: BLE001
                    if first is None:
                        first = exc

            had_physical_controller = self.connections.is_controller(self)
            if not self.connections.frozen:
                if "multi_controller" in self.features:
                    await attempt(self.server._mcp_auth.close_connection(self._mcp_auth_connection))
                await attempt(self.release_controller())
                await attempt(self.logins.close())
            if graceful:
                await attempt(self.connections.flush(self))
            self._local_close = True
            close = getattr(self.writer, "close", None)
            if close is not None:
                try:
                    close()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # The peer already closed the transport.
                except BaseException as exc:  # noqa: BLE001
                    if first is None:
                        first = exc
            wait_closed = getattr(self.writer, "wait_closed", None)
            if wait_closed is not None:
                try:
                    await wait_closed()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # asyncio can report the same peer loss on wait_closed().
                except BaseException as exc:  # noqa: BLE001
                    if first is None:
                        first = exc
            if had_physical_controller or self.server.controllers.is_controller(self):
                try:
                    self.server.controllers.release_connection(self)
                except BaseException as exc:  # noqa: BLE001
                    if first is None:
                        first = exc
            try:
                self.connections.release(self)
            except BaseException as exc:  # noqa: BLE001
                if first is None:
                    first = exc
            try:
                self.connections.unregister(self)
            except BaseException as exc:  # noqa: BLE001
                if first is None:
                    first = exc
            self._closed = True
            if first is not None:
                raise first

    async def _route_hello(self, params: dict[str, Any]) -> tuple[bool, object]:
        hello = negotiate_hello(self, params)
        deadline = control_module.CONTROLLER_HANDOFF_DEADLINE_SECONDS
        if hello.role == "controller":
            start = time.monotonic()
            await self.connections.wait_for_lost_controller(deadline)
            requested_id = params.get("session_id")
            if "multi_controller" in hello.features and isinstance(requested_id, str):
                await self.wait_for_lost_holder(requested_id, max(0.0, deadline - (time.monotonic() - start)))
            deadline = max(0.0, deadline - (time.monotonic() - start))
        self.protocol_version = hello.protocol_version
        self._client_version = hello.client_version
        self.features = frozenset(hello.features)
        admission = None
        acquisition = None
        try:
            with contextlib.ExitStack() as setup:
                admission = self._admit_controller_hello(hello)
                multi = admission is not None and admission.mode == "multi"
                # Multi must refuse a conflicting hello before claiming its output queue.
                role = "controller" if multi else self._claim_hello_role(hello)
                result = hello_reply(self, hello, role)
                if role == "controller":
                    requested_id = params.get("session_id")
                    session_id = requested_id if multi and isinstance(requested_id, str) else None
                    with self.server.controllers.owned(self, session_id) as controller:
                        acquisition = controller.acquisition
                        if multi:
                            self._claim_hello_role(hello)
                        with controller.control.hold_wake_start():
                            await self._setup_controller_hello(params, deadline, controller, setup)
                elif role == "fleet_controller" and ("session_id" in params or "mcp_bindings" in params):
                    raise ProtocolError(
                        ErrorDescriptor.INVALID_PARAMS,
                        "fleet_controller does not accept session_id or mcp_bindings",
                    )
                elif "mcp_bindings" in params:
                    raise ProtocolError(
                        ErrorDescriptor.INVALID_PARAMS,
                        "mcp_bindings require a controller connection",
                    )
                if admission is not None:
                    self.server.controllers.commit_hello(admission)
                if acquisition is not None:
                    with self.server.controllers.commit_session(
                        acquisition, self.resident_release_policy
                    ) as committed:
                        bind_attention_forms(self, committed, commit=True)
                elif role == "controller":
                    bind_attention_forms(self, controller, commit=True)
                self.handshaken = True
        except BaseException:
            try:
                if acquisition is not None:
                    released = self.server.controllers.abort_session(acquisition)
                    if released is not None:
                        await asyncio.shield(released)
            finally:
                await self._rollback_hello(admission)
            raise
        return True, result

    def _admit_controller_hello(self, hello: HelloNegotiation) -> HelloAdmission | None:
        if hello.role != "controller":
            return None
        try:
            admission = self.server.controllers.admit_hello(
                self,
                negotiated_multi="multi_controller" in self.features,
            )
        except ProtocolError as exc:
            if exc.code == ErrorDescriptor.CONNECTION_CAPACITY.code:
                self.connections.log_controller_refusal(self)
            raise
        self._hello_admission = admission
        return admission

    def _claim_hello_role(self, hello: HelloNegotiation) -> str:
        return self.connections.negotiate_role(
            self,
            hello.role,
            self.protocol_version,
            self.features,
            multi_mode=self.server.controllers.controller_mode == "multi",
        )

    async def _rollback_hello(self, admission: HelloAdmission | None) -> None:
        release = (
            self._begin_controller_release()
            if self._hello_claim_attempted and self._hello_claim_result is not False
            else None
        )
        if release is not None:
            with contextlib.suppress(BaseException):
                await asyncio.shield(release)
        if admission is not None:
            self.server.controllers.abort_hello(admission)
            self._hello_admission = None

    async def _setup_controller_hello(
        self,
        params: dict[str, Any],
        deadline: float,
        controller: SessionUse,
        setup: contextlib.ExitStack,
    ) -> None:
        reconnect_bindings = None
        if "mcp_bindings" in params:
            from .handlers.lifecycle import reconnect_mcp_bindings

            reconnect_bindings = await reconnect_mcp_bindings(
                self, params, controller
            )
        reconnect = "approval_reconnect" in self.features
        require_host_binding = "session_host_commands" in self.features
        self._hello_claim_attempted = True
        claim_task = asyncio.create_task(
            controller.control.controller_claimed(
                reconnect=reconnect,
                require_host_binding=require_host_binding,
                deadline=deadline,
            )
        )
        try:
            claimed = await asyncio.shield(claim_task)
            self._hello_claim_result = claimed
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await claim_task
            if claim_task.done() and not claim_task.cancelled():
                self._hello_claim_result = claim_task.result()
            raise
        if not claimed:
            raise ProtocolError(
                ErrorDescriptor.CONNECTION_CAPACITY,
                "another client is already connected",
            )
        if self.server.controllers.controller_mode == "legacy":
            await self.server.parking.claim(
                "session_park" in self.features,
                reconnect=reconnect,
                require_host_binding=require_host_binding,
            )
        if reconnect_bindings is not None:
            setup.enter_context(stage_attention_forms(self, controller.control, existing=True))
            await controller.control.reattach_mcp_bindings(*reconnect_bindings)
        self.connections.activate_controller(self)
        if not reconnect:
            if self.server.controllers.controller_mode == "multi":
                await controller.control.controller_ready()
            else:
                for control in self.server.controls():
                    await control.controller_ready()


    async def _route_request(
        self, request_id: str | int, method: str, params: dict[str, Any]
    ) -> tuple[bool, object]:
        if method == "hello":
            return await self._route_hello(params)
        if not self.handshaken:
            raise ProtocolError(
                ErrorDescriptor.PROTOCOL_MISMATCH, "hello must be the first request"
            )
        return False, None

    _dispatch = _dispatch_request

    async def _write(self, payload: _Frame) -> bool:
        try:
            written = await self.connections.send(self, payload)
        except OSError:
            written = False
        if not written:
            self._transport_failed = True
        return written

    async def _write_physical(self, payload: _Frame) -> bool:
        return await self.server._frame_writes.write(
            self.codec, self.writer, payload, self._write_lock
        )


__all__ = ["ZetaServer"]
