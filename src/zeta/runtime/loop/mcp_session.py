"""MCP session lifecycle operations for AgentLoop."""

import asyncio
import logging
import shlex
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Self

from ...mcp import (
    MCPConfigError,
    MCPManagementError,
    MCPManagementService,
    MCPMount,
    mount_mcp_servers,
    tool_prefix,
)
from ...mcp.call_deadline import MCPCallDeadline
from ...mcp.commands import (
    MCP_USAGE,
    MCPCommandError,
    parse_add_command,
    render_mcp_status,
    run_mcp_resource_attach,
    run_mcp_resources_list,
)
from ...mcp.config import MCPServerConfig
from ...mcp.oauth import MCPOAuthError
from ...mcp.oauth_store import (
    MCPCredentialStoreError,
    PublicCredentialStoreError,
    public_credential_store_error,
)
from ...model_input import ModelInputEnvelope

logger = logging.getLogger(__name__)

MCP_REFRESH_TURN_WAIT_SECONDS = 1.0
# How long the first request of a session waits for MCP servers to start,
# counted from the mount start. Healthy stdio and HTTP servers mount in tens
# of milliseconds and warm npx/uvx launchers in under a second, so they make
# the first request as before; a slow or hung server (setup timeout 10 s)
# keeps starting in the background and adds its tools when it mounts.
MCP_FIRST_TURN_MOUNT_WAIT_SECONDS = 1.0


class MCPCommandOutput(str):
    """Slash output with an optional typed credential-store error."""

    credential_store_error: PublicCredentialStoreError | None

    def __new__(
        cls,
        text: str,
        credential_store_error: PublicCredentialStoreError | None = None,
    ) -> Self:
        value = super().__new__(cls, text)
        value.credential_store_error = credential_store_error
        return value


class MCPSession:
    @property
    def active_home(self) -> str | None:
        """Return the home override active for this MCP/session scope."""

        return self._mcp_home_hint

    async def ensure_mcp_servers(self) -> None:
        """Connect MCP servers and wait until every initial start settled.

        The default for every caller: each start is bounded by its setup
        timeout. Only the turn's model dispatch uses the first-turn budget
        (``ensure_mcp_servers_for_dispatch``).
        """

        await self._mount_mcp_once()
        if self._mcp_mount is not None:
            await self._mcp_mount.wait_for_starts()
        await self._wait_for_pending_mcp_refreshes()

    async def ensure_mcp_servers_for_dispatch(self) -> None:
        """Connect MCP servers within the first-turn budget, for a model dispatch only.

        A server still starting after ``MCP_FIRST_TURN_MOUNT_WAIT_SECONDS``
        adds its tools to a later request; nothing else may use this entry.
        """

        await self._mount_mcp_once()
        await self._wait_for_pending_mcp_refreshes()

    async def _mount_mcp_once(self) -> None:
        if not self._mcp_mount_attempted:
            if (
                self._mcp_management.project_dir == self.tool_registry.cwd
                and not await asyncio.to_thread(self.tool_registry.cwd.is_dir)
            ):
                self._mcp_management.project_dir = None
            if self._mcp_mount_task is None:
                self._mcp_mount_task = asyncio.create_task(self._mount_mcp_servers())
            await asyncio.shield(self._mcp_mount_task)
        if self._mcp_rebind is not None:
            await asyncio.shield(self._mcp_rebind)

    async def _wait_for_pending_mcp_refreshes(
        self, *, deadline: MCPCallDeadline | None = None
    ) -> None:
        mount = self._mcp_mount
        if mount is None or not mount.tool_refresh_pending:
            return
        deadline = deadline or MCPCallDeadline.start(MCP_REFRESH_TURN_WAIT_SECONDS)
        if deadline.expired:
            logger.warning("MCP tool refresh was late; using the current tool catalog")
            return
        try:
            async with asyncio.timeout_at(deadline.expires_at):
                await mount.wait_for_tool_refreshes()
        except TimeoutError:
            logger.warning("MCP tool refresh was late; using the current tool catalog")

    async def _mount_mcp_servers(self) -> None:
        try:
            service = self._mcp_management
            config = await service.runtime_config()
            self._mcp_mount = await mount_mcp_servers(
                self.tool_registry, config, notice_sink=self._mcp_notice_sink,
                home=self._mcp_home_hint,
                telemetry=self.telemetry,
                wait_seconds=MCP_FIRST_TURN_MOUNT_WAIT_SECONDS,
                **(
                    {
                        "bindings": self._mcp_bindings,
                        "binding_configs": self._mcp_binding_configs,
                    }
                    if self._mcp_bindings
                    else {}
                ),
            )
            service.mount = self._mcp_mount
        except (MCPConfigError, MCPManagementError) as exc:
            self._mcp_config_error = str(exc)
            self._mcp_mount = MCPMount(
                self.tool_registry, {}, {}, home=self._mcp_home_hint,
                telemetry=self.telemetry,
            )
        self._mcp_mount.set_schema_refresh(self._refresh_mcp_tool_schemas)
        if self._mcp_prompt_refresh is not None:
            self._mcp_mount.set_prompt_refresh(self._mcp_prompt_refresh)
        self._mcp_mount_attempted = True

    def attach_mcp_mount(self, mount: MCPMount) -> None:
        """Adopt an explicitly selected mount without loading project configuration."""

        if self._mcp_mount is not None:
            raise ValueError("MCP mount already attached")
        self._mcp_mount = mount
        self._mcp_mount_attempted = True
        mount.set_schema_refresh(self._refresh_mcp_tool_schemas)

    async def rebind_mcp(
        self,
        bindings: dict[str, dict[str, str]],
        configs: dict[str, MCPServerConfig],
    ) -> None:
        """Re-bind released headers for a returning client. Unlike
        ``set_mcp_bindings`` it lets a running first mount finish, and a turn
        in MCP setup waits for it, so its first request has the bound tools."""
        done = asyncio.get_running_loop().create_future()
        self._mcp_rebind = done
        try:
            if self._mcp_mount_task is not None and not self._mcp_mount_task.done():
                await asyncio.wait({self._mcp_mount_task})
            await self.set_mcp_bindings(bindings, configs)
        finally:
            done.set_result(None)
            if self._mcp_rebind is done:
                self._mcp_rebind = None

    async def set_mcp_bindings(
        self,
        bindings: dict[str, dict[str, str]],
        configs: dict[str, MCPServerConfig] | None = None,
    ) -> None:
        """Set transient per-attachment headers without replacing tool handlers."""
        await self.clear_mcp_bindings()
        self._mcp_bindings = {name: dict(headers) for name, headers in bindings.items()}
        self._mcp_binding_configs = dict(configs or {})
        if self._mcp_mount is not None:
            await self._replace_mcp_binding_configs()

    async def clear_mcp_bindings(
        self, *, hold: asyncio.Future[None] | None = None
    ) -> None:
        """Suspend the bound servers; until ``hold`` is done, their calls wait
        for ``set_mcp_bindings`` instead of failing as detached."""
        if self._mcp_mount_task is not None and not self._mcp_mount_task.done():
            self._mcp_mount_task.cancel()
            await asyncio.gather(self._mcp_mount_task, return_exceptions=True)
            self._mcp_mount_task = None
            self._mcp_mount_attempted = self._mcp_mount is not None
        try:
            if self._mcp_mount is not None:
                names = self._mounted_binding_names()
                await asyncio.gather(*(
                    self._mcp_mount.suspend_server(
                        self._mcp_binding_configs[name],
                        source=self._mcp_mount.sources[name],
                        hold=hold,
                    )
                    for name in names
                ))
                for name in names:
                    self._mcp_mount.set_primary_registry_only(name, False)
        finally:
            self._mcp_bindings = {}
            self._mcp_binding_configs = {}

    def _mounted_binding_names(self) -> tuple[str, ...]:
        # The mount can lack a bound server: its config failed or changed after the attach resolved it.
        mount = self._mcp_mount
        assert mount is not None
        return tuple(
            name for name in self._mcp_bindings
            if name in mount.sources and name in self._mcp_binding_configs
        )

    async def _replace_mcp_binding_configs(self) -> None:
        mount = self._mcp_mount
        assert mount is not None
        names = self._mounted_binding_names()
        skipped = [name for name in self._mcp_bindings if name not in names]
        if skipped and self._mcp_notice_sink is not None:
            self._mcp_notice_sink("MCP bindings skipped for unmounted servers: " + ", ".join(skipped))
        for name in names:
            mount.set_primary_registry_only(name, True)
        for name in names:
            config = self._mcp_binding_configs[name]
            await mount.replace_server(
                replace(config, headers={**config.headers, **self._mcp_bindings[name]}),
                source=mount.sources[name],
            )

    def set_mcp_scope(
        self,
        *,
        home: str | Path | None = None,
        project_dir: str | Path | None = None,
    ) -> None:
        """Set the home + project scope this loop uses for MCP config files."""

        self._mcp_home_hint = None if home is None else str(home)
        self._mcp_project_dir_value = None if project_dir is None else Path(project_dir)
        self._mcp_management = MCPManagementService(
            home=self._mcp_home_hint,
            project_dir=self._mcp_project_dir_value,
            mount=self._mcp_mount,
        )

    def _refresh_mcp_tool_schemas(self, mount: MCPMount | None = None) -> None:
        mount = mount or self._mcp_mount
        if mount is None:
            return
        mcp_prefixes = tuple(tool_prefix(name) for name in mount.configs)
        with self.tool_registry.delivery_turn(None):
            registry_schemas = self.tool_registry.schemas
        current_mcp = [
            schema
            for schema in registry_schemas
            if isinstance(schema.get("name"), str)
            and schema["name"].startswith(mcp_prefixes)
        ]
        current_names = {
            schema["name"]
            for schema in current_mcp
            if isinstance(schema.get("name"), str)
        }
        if not self._provided_tool_schemas:
            schemas = tuple(registry_schemas)
        else:
            names_to_replace = self._mcp_schema_names | current_names
            schemas = tuple(
                schema
                for schema in self.tool_schemas
                if not (
                    isinstance(schema.get("name"), str)
                    and schema["name"] in names_to_replace
                )
            ) + tuple(current_mcp)
        if schemas != self.tool_schemas:
            self.tool_schemas = schemas
        self._mcp_schema_names = current_names

    async def refresh_mcp_tools(self, server: str | None = None) -> tuple[str, ...]:
        await self.ensure_mcp_servers()
        if self._mcp_config_error is not None:
            raise MCPManagementError(self._mcp_config_error)
        mount = self._mcp_mount
        if mount is None:
            return ()
        return await mount.refresh_tools(server)

    async def close_mcp_management(self) -> None:
        """Join the management transaction owned by this MCP session."""

        await self._mcp_management.aclose()

    def require_allowed_tools(self) -> None:
        """Raise when an exact allowlisted tool was not registered at startup."""

        missing = self.tool_registry.missing_required_tools
        if missing:
            raise ValueError("required tools are unavailable: " + ", ".join(missing))

    def set_mcp_notice_sink(self, sink: Callable[[str], None] | None) -> None:
        """Set the sink for MCP mount notices."""
        self._mcp_notice_sink = sink

    def set_mcp_prompt_refresh(
        self, callback: Callable[[MCPMount], None] | None
    ) -> None:
        """Set the owner callback for live MCP prompt commands."""
        self._mcp_prompt_refresh = callback
        if callback is not None and self._mcp_mount is not None:
            callback(self._mcp_mount)

    @property
    def mcp_summary(self) -> str:
        if self._mcp_mount is None:
            return "mcp: 0 mounted, 0 failed"
        return self._mcp_mount.summary

    async def slash_mcp(self, args: str) -> str | ModelInputEnvelope:
        """Show MCP state, reconnect, add, remove, authorize, or attach."""
        await self.ensure_mcp_servers()
        mount = self._mcp_mount
        try:
            parts = shlex.split(args)
        except ValueError as exc:
            return f"mcp error: {exc}"
        if self._mcp_config_error is not None:
            return f"mcp error: {self._mcp_config_error}"
        if mount is None:
            return "mcp: no configured servers"
        service = self._mcp_management
        service.mount = mount
        if not parts:
            return await self._render_mcp_status(mount, service)
        verb = parts[0]
        try:
            if verb == "status" and len(parts) == 1:
                return await self._render_mcp_status(mount, service)
            if verb == "reconnect":
                if len(parts) != 2:
                    return MCP_USAGE
                await service.sync_runtime()
                if parts[1] not in mount.configs:
                    # Not mounted: name the trust step when the definition is pending.
                    await service.connectable_target(parts[1], scope="effective")
                await mount.reconnect(parts[1], notice_sink=self._mcp_notice_sink)
                return await self._render_mcp_status(mount, service)
            if verb == "add":
                parsed = parse_add_command(parts[1:])
                scope = "project" if self._mcp_project_dir_value is not None else "user"
                await service.add(
                    parsed.name,
                    scope=scope,
                    command=parsed.command,
                    args=parsed.args,
                    url=parsed.url,
                    oauth=parsed.auth_type == "oauth",
                )
                return await self._render_mcp_status(mount, service)
            if verb in {"remove", "enable", "disable"}:
                if len(parts) != 2:
                    return MCP_USAGE
                item = await service.resolve(parts[1])
                if verb == "remove":
                    await service.remove(item.name, scope=item.scope)
                else:
                    await service.set_enabled(
                        item.name, scope=item.scope, enabled=verb == "enable"
                    )
                return await self._render_mcp_status(mount, service)
            if verb in {"trust", "untrust"}:
                if len(parts) != 2:
                    return MCP_USAGE
                await service.set_trusted(parts[1], trusted=verb == "trust")
                return await self._render_mcp_status(mount, service)
            if verb == "auth":
                if len(parts) != 2:
                    return MCP_USAGE
                await service.login(parts[1])
                await mount.reconnect(parts[1], notice_sink=self._mcp_notice_sink)
                return await self._render_mcp_status(mount, service)
            if verb == "logout":
                if len(parts) != 2:
                    return MCP_USAGE
                await service.logout(parts[1])
                return f"logged out {parts[1]}."
            if verb == "resources":
                if len(parts) == 2:
                    return await run_mcp_resources_list(mount, parts[1])
                if len(parts) == 3:
                    return await run_mcp_resource_attach(mount, parts[1], parts[2])
                return MCP_USAGE
        except MCPCredentialStoreError as exc:
            error = public_credential_store_error(exc)
            return MCPCommandOutput(error["text"], error)
        except (
            MCPCommandError,
            MCPManagementError,
            MCPOAuthError,
            ValueError,
        ) as exc:
            return f"mcp error: {exc}"
        return MCP_USAGE

    async def _render_mcp_status(
        self, mount: MCPMount, service: MCPManagementService
    ) -> str:
        view = await service.refresh_credentials()
        statuses = {entry.name: entry.auth for entry in view.entries}
        return render_mcp_status(
            mount,
            credential_status=statuses,
            configured_entries=view.entries,
        )

    async def slash_mcp_prompt(self, name: str, arguments: dict[str, str]) -> str:
        """Resolve one mounted MCP prompt for the next model turn."""
        await self.ensure_mcp_servers()
        if self._mcp_mount is None:
            raise RuntimeError("MCP mount is unavailable")
        return await self._mcp_mount.get_prompt(name, arguments)
