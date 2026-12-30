"""Model-facing catalog search, MCP tool activation, and MCP resource access."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..config.tool_policy import MCP_TOOL_SEPARATOR
from ..core.abort import AbortSignal
from ..mcp.resources import MCPResourceError
from ..protocol.types import StructuredToolResult
from .registry import ToolOrigin, ToolRegistry, _success_result, text_block

MAX_DISCOVERY_RESULTS = 20
MAX_RESOURCE_RESULTS = 50


@dataclass(frozen=True, slots=True)
class _CatalogMatch:
    name: str
    origin: str
    availability: str
    code_only: bool
    actions: tuple[str, ...]
    description: str
    server: str | None = None
    bare_name: str = ""


def _text(value: str) -> StructuredToolResult:
    return _success_result(text_block(value))


_ORIGIN_LABELS = {
    ToolOrigin.MCP: "mcp",
    ToolOrigin.USER: "user",
    ToolOrigin.PACKAGED_BUILTIN: "native",
    ToolOrigin.DYNAMIC: "dynamic",
}


def _schema_actions(parameters: object) -> tuple[str, ...]:
    properties = parameters.get("properties") if isinstance(parameters, Mapping) else None
    action = properties.get("action") if isinstance(properties, Mapping) else None
    enum = action.get("enum") if isinstance(action, Mapping) else None
    if isinstance(enum, list) and all(isinstance(item, str) for item in enum):
        return tuple(enum)
    return ()


def _mcp_server_name(registry: ToolRegistry, name: str) -> tuple[str | None, str]:
    owned = registry._mcp_owned.get(name)
    if owned is not None:
        server = getattr(getattr(owned[0], "config", None), "name", None)
        if isinstance(server, str) and server:
            return server, name.removeprefix(f"{server}{MCP_TOOL_SEPARATOR}")
    mount = registry._mcp_mount
    if mount is not None and (entry := mount._catalog.get(name)) is not None:
        actor, tool = entry
        return actor.name, tool.name
    if MCP_TOOL_SEPARATOR in name:
        server, _, bare = name.partition(MCP_TOOL_SEPARATOR)
        return server, bare
    return None, name


def _rank_key(
    entry: _CatalogMatch, query_cf: str, terms: tuple[str, ...]
) -> tuple[int, int, int, int, str]:
    name_cf = entry.name.casefold()
    bare_cf = entry.bare_name.casefold()
    actions_cf = tuple(action.casefold() for action in entry.actions)
    if not terms or query_cf in {name_cf, bare_cf}:
        tier = 0
    elif (
        name_cf.startswith(query_cf)
        or bare_cf.startswith(query_cf)
        or all(term in name_cf for term in terms)
    ):
        tier = 1
    elif any(action == query_cf for action in actions_cf) or (
        actions_cf
        and all(term in f"{name_cf} {' '.join(actions_cf)}" for term in terms)
    ):
        tier = 2
    else:
        tier = 3
    return (
        tier,
        0 if entry.availability == "callable" else 1,
        1 if entry.code_only else 0,
        0 if entry.origin != "mcp" else 1,
        name_cf,
    )


def _search_catalog(
    registry: ToolRegistry,
    query: str,
    *,
    server: str | None = None,
) -> StructuredToolResult:
    query_cf = query.strip().casefold()
    terms = tuple(part.casefold() for part in query.split() if part)
    by_name: dict[str, _CatalogMatch] = {}

    # Reuse the registry's policy/delivery/profile projection for callable tools.
    for definition, schema in registry.catalog_schemas():
        name = schema["name"]
        origin = _ORIGIN_LABELS[definition.origin]
        tool_server, bare_name = (
            _mcp_server_name(registry, name) if origin == "mcp" else (None, name)
        )
        if server is not None and (origin != "mcp" or tool_server != server):
            continue
        raw_description = schema.get("description")
        description = raw_description if isinstance(raw_description, str) else ""
        actions = _schema_actions(schema.get("parameters"))
        if set(_schema_actions(definition.parameters)).difference(actions):
            # Free-form descriptions can enumerate actions that policy removed.
            description = "Actions: " + ", ".join(actions) if actions else ""
        by_name[name] = _CatalogMatch(
            name=name,
            origin=origin,
            availability="callable",
            code_only=definition.code_only,
            actions=actions,
            description=" ".join(description.split()),
            server=tool_server,
            bare_name=bare_name,
        )

    # Reuse the mount's advertised MCP search without activating tools.
    if registry._mcp_mount is not None:
        mount = registry._mcp_mount.discovery(registry)
        for qualified, tool_server, tool in mount.inactive_tools(server=server):
            by_name[qualified] = _CatalogMatch(
                name=qualified,
                origin="mcp",
                availability="activatable",
                code_only=False,
                actions=(),
                description=" ".join(tool.description.split()),
                server=tool_server,
                bare_name=tool.name,
            )

    def matches(entry: _CatalogMatch) -> bool:
        haystack = f"{entry.name} {' '.join(entry.actions)} {entry.description}".casefold()
        return all(term in haystack for term in terms)

    ranked = sorted(
        filter(matches, by_name.values()), key=lambda entry: _rank_key(entry, query_cf, terms)
    )
    visible = ranked[:MAX_DISCOVERY_RESULTS]
    structured: dict[str, Any] = {
        "action": "search",
        "query": query,
        "matches": [
            {
                "name": entry.name,
                "origin": entry.origin,
                "availability": entry.availability,
                "code_only": entry.code_only,
                "actions": list(entry.actions),
                "description": entry.description,
                **({"server": entry.server} if entry.server is not None else {}),
            }
            for entry in visible
        ],
        "total": len(ranked),
    }
    if server is not None:
        structured["server"] = server
    if not visible:
        return _success_result(text_block("No matching tools."), structured_content=structured)
    lines: list[str] = []
    for entry in visible:
        tags = [entry.origin, entry.availability]
        if entry.code_only:
            tags.append("code-only")
        if entry.actions:
            tags.append("actions=" + ", ".join(entry.actions))
        lines.append(
            f"{entry.name}: [{', '.join(tags)}] {entry.description or '(no description)'}"
        )
    text = "\n".join(lines)
    if any(entry.availability == "activatable" for entry in visible):
        text += "\nUse action=activate with activatable MCP tool names from this list."
    return _success_result(text_block(text), structured_content=structured)


async def _discover(
    registry: ToolRegistry,
    arguments: dict[str, object],
    abort: AbortSignal,
) -> StructuredToolResult:
    action = arguments.get("action", "search")
    if type(action) is not str:
        return _text("action must be search, activate, resources, or read_resource")
    if action == "search":
        query = arguments.get("query", "")
        if type(query) is not str:
            return _text("query must be a string")
        server = arguments.get("server")
        if server is not None and type(server) is not str:
            return _text("server must be a string")
        return _search_catalog(registry, query, server=server)
    if action not in {"activate", "resources", "read_resource"}:
        return _text("action must be search, activate, resources, or read_resource")
    if registry._mcp_mount is None:
        return _text("No MCP servers are mounted.")
    # Every MCP action uses this session view, which hides excluded servers.
    mount = registry._mcp_mount.discovery(registry)
    if action == "activate":
        names = arguments.get("names")
        if type(names) is not list or not names or len(names) > MAX_DISCOVERY_RESULTS:
            return _text(f"names must contain 1-{MAX_DISCOVERY_RESULTS} tool names")
        if any(type(name) is not str for name in names):
            return _text("names must contain strings")
        activated, rejected = mount.activate_tools(names)
        message = []
        if activated:
            message.append("Activated for the next turn: " + ", ".join(activated))
        if rejected:
            message.append("Not activated: " + "; ".join(rejected))
        return _text("\n".join(message) or "No tools activated.")
    server = arguments.get("server")
    if type(server) is not str or not server:
        return _text("server is required for resource actions")
    # Do not project lookup or upstream error details into tool results.
    if action == "resources":
        try:
            resources = await mount.list_resources(
                server, limit=MAX_RESOURCE_RESULTS, abort_signal=abort
            )
        except (MCPResourceError, ValueError):
            return _text("MCP resources unavailable.")
        if not resources:
            return _text(f"{server}: no resources")
        return _text(
            "\n".join(
                f"{r.uri}: {r.name or r.description or '(resource)'}" for r in resources
            )
        )
    uri = arguments.get("uri")
    if type(uri) is not str or not uri:
        return _text("uri is required")
    try:
        attachment = await mount.read_resource(server, uri, abort_signal=abort)
    except (MCPResourceError, ValueError):
        return _text("MCP resource unavailable.")
    return _text(attachment.labeled_text)


def register(registry: ToolRegistry) -> None:
    # A user/custom tool must never be overwritten by a built-in.
    if "mcp_discover" in registry.registered_names:
        return
    registry.register_session_tool(
        "mcp_discover",
        _discover,
        binding="shared",
        description=(
            "Search available native and mounted MCP tools without activating "
            "inactive MCP tools (returns origin, actions, availability, and "
            "code-only status), activate selected MCP tools for the next turn, "
            "or list/read bounded MCP resources."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["search", "activate", "resources", "read_resource"],
                },
                "query": {
                    "type": "string",
                    "description": "Text to match in tool names, action names, and descriptions.",
                },
                "server": {"type": "string"},
                "names": {"type": "array", "items": {"type": "string"}},
                "uri": {"type": "string"},
            },
            "additionalProperties": False,
        },
        requires_approval=False,
        validate_arguments=True,
    )
