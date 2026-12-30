"""Discover MCP tools and wire one lifecycle actor per server."""

from __future__ import annotations

import asyncio
import logging
import time  # noqa: F401 - kept as the monkey-patch seam for tests
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

from ..core.abort import AbortSignal
from ..protocol.types import StructuredToolResult
from ..runtime.cleanup import CloseOnce
from ..telemetry import Telemetry
from ..tools.registry import ToolRegistry
from . import connection as mcp_connection
from .client import (
    MCPClient,
    MCPPrompt,
    MCPResource,
    MCPResourceContent,
    MCPTool,
    MCPToolRefreshError,
)
from .config import (
    MCPConfig,
    MCPServerConfig,
    tool_prefix,
)
from .envelope import MCPCallLimits
from .resources import ResourceAttachment, fetch_resource
from .resources import list_resources as fetch_resources
from .server_actor import (
    AUTO_RECONNECT_BASE_DELAY_SECONDS,
    AUTO_RECONNECT_MAX_DELAY_SECONDS,
    SERVER_SETUP_TIMEOUT_SECONDS,
    MCPServerActor,
    MCPServerState,
    MCPServerStatus,
    NoticeSink,
    _retry_text,
)

logger = logging.getLogger(__name__)


def _report_close_failure(error: BaseException) -> None:
    logger.error("MCP mount close failed", exc_info=(type(error), error, error.__traceback__))


class _ActorResourceClient:
    def __init__(
        self, actor: MCPServerActor, abort_signal: AbortSignal | None = None
    ) -> None:
        self._actor = actor
        self._abort_signal = abort_signal

    async def list_resources(self) -> list[MCPResource]:
        return await self._actor.list_resources(
            generation=self._actor.generation, abort_signal=self._abort_signal
        )

    async def read_resource(self, uri: str) -> str | tuple[MCPResourceContent, ...]:
        return await self._actor.read_resource(
            uri, generation=self._actor.generation, abort_signal=self._abort_signal
        )


_CLIENT_CONTEXT: ContextVar[tuple[str | None, ToolRegistry | None]] = ContextVar(
    "mcp_client_context", default=(None, None)
)


def _build_client(config: MCPServerConfig) -> MCPClient:
    """Test seam around the policy-checked production client factory."""

    home, registry = _CLIENT_CONTEXT.get()
    return mcp_connection.build_mcp_client(config, registry=registry, home=home)


def _make_build_client(
    home: str | None,
    registry: ToolRegistry | None,
) -> Callable[[MCPServerConfig], MCPClient]:
    def build(config: MCPServerConfig) -> MCPClient:
        token = _CLIENT_CONTEXT.set((home, registry))
        try:
            return _build_client(config)
        finally:
            _CLIENT_CONTEXT.reset(token)

    return build


async def _connect_and_list(client: MCPClient) -> list[MCPTool]:
    await client.connect()
    capabilities = getattr(client, "capabilities", None)
    if type(capabilities) is dict and "tools" not in capabilities:
        return []
    return await client.list_tools()


class MCPMount:
    """Published MCP snapshots and one actor handle for each server."""

    def __init__(
        self,
        registry: ToolRegistry | tuple[MCPClient, ...],
        configs: dict[str, MCPServerConfig] | None = None,
        statuses: dict[str, MCPServerStatus] | None = None,
        *,
        sources: dict[str, Path] | None = None,
        home: str | None = None,
        telemetry: Telemetry | None = None,
    ) -> None:
        # the process owner's telemetry; every actor this mount makes traces with it
        self.telemetry = telemetry or Telemetry.disabled()
        if isinstance(registry, ToolRegistry):
            self.registry: ToolRegistry | None = registry
            server_configs = dict(configs or {})
            clients: dict[str, MCPClient] = {}
        else:
            self.registry = None
            clients = {client.config.name: client for client in registry}
            server_configs = {client.config.name: client.config for client in registry}
        self.configs = server_configs
        self.statuses = dict(statuses or {})
        self.limits = (
            registry.mcp_limits
            if isinstance(registry, ToolRegistry) and registry.mcp_limits is not None
            else MCPCallLimits()
        )
        if isinstance(registry, ToolRegistry) and registry.mcp_limits is None:
            registry.mcp_limits = self.limits
            registry.spills.configure_transient_limit(self.limits.max_wire_bytes)
        if self.registry is not None:
            # The session clone copies this pointer; activation still writes only
            # to the registry performing the discovery call.
            self.registry._mcp_mount = self
            # MCP discovery is a mount capability, not an optional catalog tool;
            # this also keeps minimal/test registries usable.
            from ..tools.mcp_discovery import register as register_discovery

            if self.registry._register_builtin:
                register_discovery(self.registry)
        self.sources = dict(sources or {})
        self.home = home
        # A pinned mount was selected explicitly for its session; management
        # sync never reconciles it with the MCP configuration files.
        self.pinned = False
        self._clients = clients
        self._actors: dict[str, MCPServerActor] = {}
        self._catalog: dict[str, tuple[MCPServerActor, MCPTool]] = {}
        self._removed_actors: set[MCPServerActor] = set()
        self._removal_tasks: set[asyncio.Task[None]] = set()
        self._config_lock = asyncio.Lock()
        self._schema_refresh: Callable[[MCPMount], None] | None = None
        self._prompt_refresh: Callable[[MCPMount], None] | None = None
        self._closed = False
        self._close_task: CloseOnce | None = None

    async def call_tool(
        self,
        server: str,
        tool: str,
        arguments: dict[str, object],
        abort_signal: AbortSignal | None = None,
    ) -> StructuredToolResult:
        """Call a mounted tool through its actor's policy and lifecycle."""

        actor = self._actors.get(server)
        if actor is None:
            raise ValueError(f"MCP server {server} is not connected")
        return await actor.call_tool(
            tool,
            arguments,
            abort_signal or AbortSignal(),
            generation=actor.generation,
        )

    @property
    def clients(self) -> tuple[MCPClient, ...]:
        """Return connected-client snapshots in configured order."""

        return tuple(
            self._clients[name] for name in self.configs if name in self._clients
        )

    @property
    def prompt_entries(self) -> tuple[tuple[str, str, MCPPrompt], ...]:
        """Return live prompt commands in configured server order."""

        entries: list[tuple[str, str, MCPPrompt]] = []
        for name in self.configs:
            actor = self._actors.get(name)
            if actor is None:
                continue
            for prompt in actor.prompts:
                entries.append((f"{name}:{prompt.name}", name, prompt))
        return tuple(entries)

    async def get_prompt(self, name: str, arguments: dict[str, str]) -> str:
        server, separator, prompt_name = name.partition(":")
        if not separator or not server or not prompt_name:
            raise ValueError(f"unknown MCP prompt: {name}")
        actor = self._actors.get(server)
        if actor is None:
            raise ValueError(f"unknown MCP prompt: {name}")
        prompt = next(
            (candidate for candidate in actor.prompts if candidate.name == prompt_name),
            None,
        )
        if prompt is None:
            raise ValueError(f"unknown MCP prompt: {name}")
        return await actor.get_prompt(
            prompt.name,
            arguments,
            generation=actor.generation,
        )

    def discovery(self, registry: ToolRegistry) -> MCPDiscovery:
        """Return the catalog and resources as seen by one session registry."""

        return MCPDiscovery(self, registry)

    async def list_resources(
        self,
        server: str,
        *,
        limit: int | None = 50,
        abort_signal: AbortSignal | None = None,
    ) -> list[MCPResource]:
        """List resources; ``limit=None`` keeps every one (the user's slash view)."""
        actor = self._actors.get(server)
        if actor is None:
            raise ValueError(f"{server} is not connected")
        resources = await fetch_resources(
            _ActorResourceClient(actor, abort_signal), server=server
        )
        return resources if limit is None else resources[: max(1, min(limit, 50))]

    async def read_resource(
        self, server: str, uri: str, *, abort_signal: AbortSignal | None = None
    ) -> ResourceAttachment:
        actor = self._actors.get(server)
        if actor is None:
            raise ValueError(f"{server} is not connected")
        return await fetch_resource(
            _ActorResourceClient(actor, abort_signal),
            server=server,
            uri=uri,
            spill_store=self.registry.spills if self.registry is not None else None,
        )

    @property
    def summary(self) -> str:
        mounted = sum(status.state == "mounted" for status in self.statuses.values())
        failed = sum(
            status.state in {"degraded", "failed", "timed-out", "malformed"}
            for status in self.statuses.values()
        )
        return f"mcp: {mounted} mounted, {failed} failed"

    def render(self) -> str:
        limits = self.limits
        limit_summary = (
            f"mcp limits: deadline {limits.deadline_seconds:g}s | "
            f"wire {limits.max_wire_bytes} bytes | spill {limits.spill_after_bytes} bytes"
        )
        lines = [self.summary, limit_summary]
        for name in self.configs:
            status = self.statuses.get(name)
            if status is None:
                continue
            line = (
                f"{status.name}: {status.state} | transport: {status.transport} | "
                f"tools: {status.tool_count} | stderr: {status.stderr_log_path}"
            )
            if status.reason:
                line += f" | reason: {status.reason}"
            if status.state == "degraded":
                line += f" | next retry: {_retry_text(status.next_retry_at)}"
            lines.append(line)
        return "\n".join(lines)

    async def reconnect(
        self,
        name: str,
        *,
        notice_sink: NoticeSink | None = None,
    ) -> MCPServerStatus:
        old_actor: MCPServerActor | None = None
        async with self._config_lock:
            actor = self._actors.get(name)
            if actor is None:
                config = self.configs.get(name)
                if config is None:
                    raise ValueError(f"unknown MCP server: {name}")
                if not self._server_allowed(name):
                    status = self._skipped_status(config)
                    self.statuses[name] = status
                    self._notice_skipped((name,), notice_sink)
                    return status
                actor = self._make_actor(config, self.sources[name])
                self._actors[name] = actor
                actor.start()
            if self._closed:
                return actor.status
            if actor.is_terminal:
                old_actor = actor
                replacement = self._make_actor(
                    self.configs[name],
                    self.sources[name],
                )
                self._actors[name] = replacement
                replacement.start()
                actor = replacement
        if old_actor is not None:
            await old_actor.close()
        return await actor.reconnect(notice_sink=notice_sink)

    @property
    def tool_refresh_pending(self) -> bool:
        return any(actor._tool_refresh.pending for actor in self._actors.values())

    async def wait_for_tool_refreshes(self) -> None:
        waits = [
            actor._tool_refresh.wait()
            for actor in self._actors.values()
            if actor._tool_refresh.pending
        ]
        if waits:
            await asyncio.gather(*waits)

    async def refresh_tools(self, name: str | None = None) -> tuple[str, ...]:
        if name is not None:
            actor = self._actors.get(name)
            if actor is None:
                raise ValueError(f"unknown MCP server: {name}")
            actors = (actor,)
        else:
            actors = tuple(
                actor
                for actor in self._actors.values()
                if actor.status.state == "mounted"
            )
        outcomes = await asyncio.gather(
            *(actor.refresh_tools() for actor in actors), return_exceptions=True
        )
        for actor, outcome in zip(actors, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                raise MCPToolRefreshError(f"{actor.name}: {outcome}") from outcome
        return tuple(actor.name for actor in actors)

    def set_primary_registry_only(self, name: str, enabled: bool) -> None:
        actor = self._actors.get(name)
        if actor is None or self._closed:
            raise ValueError(f"unknown MCP server: {name}")
        actor.set_primary_registry_only(enabled)

    async def suspend_server(
        self,
        server_config: MCPServerConfig,
        *,
        source: Path,
        hold: asyncio.Future[None] | None = None,
    ) -> None:
        """Suspend one connection while keeping its actor available for replacement.

        Calls wait for the next binding until ``hold`` is done (see the actor).
        """
        async with self._config_lock:
            actor = self._actors.get(server_config.name)
            if actor is None or self._closed:
                raise ValueError(f"unknown MCP server: {server_config.name}")
            self.configs[server_config.name] = server_config
            self.sources[server_config.name] = source
        await actor.suspend(server_config, source, hold=hold)

    async def replace_server(
        self,
        server_config: MCPServerConfig,
        *,
        source: Path,
        notice_sink: NoticeSink | None = None,
    ) -> MCPServerStatus:
        """Replace one connection while preserving its actor and tool handlers."""
        async with self._config_lock:
            actor = self._actors.get(server_config.name)
            if actor is None or self._closed:
                raise ValueError(f"unknown MCP server: {server_config.name}")
            self.configs[server_config.name] = server_config
            self.sources[server_config.name] = source
        return await actor.replace(server_config, source, notice_sink=notice_sink)

    async def add_server(
        self,
        server_config: MCPServerConfig,
        *,
        source: Path,
        notice_sink: NoticeSink | None = None,
    ) -> MCPServerStatus:
        """Start the lifecycle actor for an already committed config entry."""

        name = server_config.name
        async with self._config_lock:
            if self._closed:
                raise ValueError("MCP mount is closed")
            if name in self.configs:
                raise ValueError(f"MCP server already configured: {name}")
            self.configs[name] = server_config
            self.sources[name] = source
            if not self._server_allowed(name):
                status = self._skipped_status(server_config)
                self.statuses[name] = status
                self._notice_skipped((name,), notice_sink)
                return status
            actor = self._make_actor(
                server_config,
                source,
            )
            self._actors[name] = actor
            actor.start()
        try:
            return await actor.wait_started(notice_sink)
        except BaseException:
            async with self._config_lock:
                if self._actors.get(name) is actor:
                    self._discard_server(name)
            await actor.close()
            raise

    async def remove_server(self, name: str) -> None:
        """Remove one configured server and await its actor cleanup."""

        async with self._config_lock:
            if name not in self.configs:
                raise ValueError(f"unknown MCP server: {name}")
            actor = self._discard_server(name)
            if actor is not None:
                self._removed_actors.add(actor)
        if actor is None:
            return
        removal_task = asyncio.create_task(self._remove_server_locked(actor))
        self._removal_tasks.add(removal_task)
        removal_task.add_done_callback(
            lambda task, removed_actor=actor: self._removal_finished(
                removed_actor, task
            )
        )
        await asyncio.shield(removal_task)

    async def _remove_server_locked(self, actor: MCPServerActor) -> None:
        await actor.remove()

    def _removal_finished(
        self,
        actor: MCPServerActor,
        task: asyncio.Task[None],
    ) -> None:
        self._removal_tasks.discard(task)
        self._removed_actors.discard(actor)

    async def close(self) -> None:
        async with self._config_lock:
            if self._close_task is None:
                self._closed = True
                actors = tuple(self._actors.values())
                actors += tuple(self._removed_actors)
                removal_tasks = tuple(self._removal_tasks)
                self._close_task = CloseOnce(
                    _close_actors(actors, removal_tasks), _report_close_failure
                )
            close_task = self._close_task
        await close_task.wait(finish_before_cancel=False)

    def set_schema_refresh(self, callback: Callable[[MCPMount], None]) -> None:
        """Bind the owner of provider tool schemas after initial setup."""

        self._schema_refresh = callback
        callback(self)

    def set_prompt_refresh(self, callback: Callable[[MCPMount], None]) -> None:
        """Bind the owner of slash prompt commands after initial setup."""

        self._prompt_refresh = callback
        callback(self)

    def _make_actor(
        self,
        config: MCPServerConfig,
        source: Path,
    ) -> MCPServerActor:
        return MCPServerActor(
            config,
            source=source,
            registry=self.registry,
            publish=self._publish,
            build_client=_make_build_client(self.home, self.registry),
            connect_and_list=_connect_and_list,
            setup_timeout=SERVER_SETUP_TIMEOUT_SECONDS,
            limits=self.limits,
            auto_base_delay=AUTO_RECONNECT_BASE_DELAY_SECONDS,
            auto_max_delay=AUTO_RECONNECT_MAX_DELAY_SECONDS,
            telemetry=self.telemetry,
        )

    def _discard_server(self, name: str) -> MCPServerActor | None:
        actor = self._actors.pop(name, None)
        self.configs.pop(name, None)
        self.statuses.pop(name, None)
        self.sources.pop(name, None)
        self._clients.pop(name, None)
        self._rebuild_catalog()
        self._refresh_schemas()
        return actor

    def _publish(
        self,
        actor: MCPServerActor,
        status: MCPServerStatus,
        client: MCPClient | None,
    ) -> None:
        if self._actors.get(actor.name) is not actor:
            return
        self.configs[actor.name] = actor.config
        self.sources[actor.name] = actor.source
        self.statuses[actor.name] = status
        if client is None:
            self._clients.pop(actor.name, None)
        else:
            self._clients[actor.name] = client
        self._rebuild_catalog()
        self._refresh_schemas()

    def _server_allowed(self, name: str) -> bool:
        return mcp_connection.mcp_server_allowed(self.registry, name)

    @staticmethod
    def _skipped_status(config: MCPServerConfig) -> MCPServerStatus:
        return MCPServerStatus(
            name=config.name,
            transport=config.transport,
            state="skipped-policy",
            reason="server namespace cannot provide an allowed tool",
        )

    @staticmethod
    def _notice_skipped(names: tuple[str, ...], notice_sink: NoticeSink | None) -> None:
        if notice_sink is not None and names:
            notice_sink("MCP servers skipped by tool policy: " + ", ".join(names))

    def _rebuild_catalog(self) -> None:
        self._catalog = {
            f"{tool_prefix(name)}{tool.name}": (actor, tool)
            for name, actor in self._actors.items()
            for tool in actor._tools
        }

    def _refresh_schemas(self) -> None:
        if self._schema_refresh is not None:
            self._schema_refresh(self)
        if self._prompt_refresh is not None:
            self._prompt_refresh(self)


class MCPDiscovery:
    """One session's view of the mount: servers it excludes do not exist here.

    Every model-facing catalog or resource action goes through this view, so a
    child excluded from a credential-bound server cannot search, activate, list,
    or read anything from it.
    """

    def __init__(self, mount: MCPMount, registry: ToolRegistry) -> None:
        self._mount = mount
        self._registry = registry

    def _excluded(self, server: str, qualified: str | None = None) -> bool:
        """The one exclusion rule for every action of this view."""
        return (
            server in self._registry._mcp_excluded_servers
            or qualified in self._registry._mcp_excluded_names
        )

    def _check_server(self, server: str) -> None:
        if self._excluded(server):
            raise ValueError(f"{server} is excluded from this session")

    def search_tools(
        self,
        query: str,
        *,
        server: str | None = None,
        limit: int | None = 20,
        include_active: bool = True,
    ) -> tuple[tuple[str, str, bool], ...]:
        """Search advertised names/descriptions for this session without activating."""
        mount = self._mount
        registry = self._registry
        terms = tuple(part.casefold() for part in query.split() if part)
        cap = None if limit is None else max(1, min(limit, 20))
        results: list[tuple[str, str, bool]] = []
        for name in mount.configs:
            if server is not None and name != server:
                continue
            if self._excluded(name):
                continue
            actor = mount._actors.get(name)
            if actor is None or actor._client is None:
                continue
            if actor._primary_registry_only and registry is not actor._registry:
                continue
            for tool in actor._tools:
                if not actor.config.allows_tool(tool.name):
                    continue
                qualified = f"{tool_prefix(name)}{tool.name}"
                if self._excluded(name, qualified) or not registry.tool_is_allowed(
                    qualified
                ):
                    continue
                active = (
                    registry.is_mcp_owned(qualified, actor, actor.generation)
                    and qualified not in registry._mcp_hidden
                )
                if not active and qualified in registry._tools:
                    continue
                if active and not include_active:
                    continue
                haystack = f"{qualified} {tool.description}".casefold()
                if terms and not all(term in haystack for term in terms):
                    continue
                results.append((qualified, tool.description, active))
                if cap is not None and len(results) >= cap:
                    return tuple(results)
        return tuple(results)

    def activate_tools(self, names: list[str]) -> tuple[list[str], list[str]]:
        mount = self._mount
        registry = self._registry
        activated: list[str] = []
        rejected: list[str] = []
        for name in dict.fromkeys(names):
            entry = mount._catalog.get(name)
            actor, tool = entry if entry is not None else (None, None)
            if self._excluded(actor.config.name if actor else "", name):
                rejected.append(f"{name}: excluded from this session")
                continue
            if actor is None or tool is None:
                rejected.append(f"{name}: unavailable")
            elif actor.register_tool_for(registry, tool) or registry.is_mcp_owned(
                name, actor, actor.generation
            ):
                activated.append(name)
            else:
                rejected.append(f"{name}: name collision or invalid schema")
        if activated:
            # Provider owners replace their schema snapshot synchronously; the
            # next completion therefore sees a deterministic activated set.
            mount._refresh_schemas()
        return activated, rejected

    async def list_resources(
        self, server: str, *, limit: int = 50, abort_signal: AbortSignal | None = None
    ) -> list[MCPResource]:
        self._check_server(server)
        return await self._mount.list_resources(
            server, limit=limit, abort_signal=abort_signal
        )

    async def read_resource(
        self, server: str, uri: str, *, abort_signal: AbortSignal | None = None
    ) -> ResourceAttachment:
        self._check_server(server)
        return await self._mount.read_resource(
            server, uri, abort_signal=abort_signal
        )


async def mount_mcp_servers(
    registry: ToolRegistry,
    config: MCPConfig,
    *,
    notice_sink: NoticeSink | None = None,
    home: str | None = None,
    bindings: dict[str, dict[str, str]] | None = None,
    binding_configs: dict[str, MCPServerConfig] | None = None,
    telemetry: Telemetry | None = None,
) -> MCPMount:
    """Connect configured servers and register each discovered tool."""

    enabled_configs = {
        name: (
            replace(
                (binding_configs or {}).get(name, server_config),
                headers={
                    **(binding_configs or {}).get(name, server_config).headers,
                    **bindings[name],
                },
            )
            if bindings and name in bindings
            else server_config
        )
        for name, server_config in config.configured_servers.items()
        if server_config.enabled
    }
    mount = MCPMount(
        registry,
        enabled_configs,
        {},
        sources={
            name: config.sources[name]
            for name in enabled_configs
            if name in config.sources
        },
        home=home,
        telemetry=telemetry,
    )
    actors: list[MCPServerActor] = []
    skipped: list[str] = []
    for server_config in enabled_configs.values():
        if not mount._server_allowed(server_config.name):
            mount.statuses[server_config.name] = mount._skipped_status(server_config)
            skipped.append(server_config.name)
            continue
        actor = mount._make_actor(
            server_config,
            config.sources.get(server_config.name, config.path),
        )
        mount._actors[server_config.name] = actor
        if bindings and server_config.name in bindings:
            actor.set_primary_registry_only(True)
        actor.start()
        actors.append(actor)
    mount._notice_skipped(tuple(skipped), notice_sink)
    try:
        await asyncio.gather(*(actor.wait_started(notice_sink) for actor in actors))
    except BaseException:
        await mount.close()
        raise
    return mount


async def _close_actors(
    actors: tuple[MCPServerActor, ...],
    removal_tasks: tuple[asyncio.Task[None], ...] = (),
) -> None:
    unique = tuple(dict.fromkeys(actors))
    await asyncio.gather(
        *(actor.close() for actor in unique),
        *removal_tasks,
    )


__all__ = ["MCPMount", "MCPServerState", "MCPServerStatus", "mount_mcp_servers"]
