"""Shared MCP protocol types and result translation."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import math
import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol

from ..core.abort import AbortSignal
from ..protocol.types import (
    MEMORY_EXCLUSION_META_KEY,
    MEMORY_EXCLUSION_VALUE,
    VISIBLE_RESPONSE_META_KEY,
    StructuredToolResult,
    ToolContentBlock,
    ToolContentMeta,
    _validate_json_value,
    validate_tool_content_block,
)
from ..telemetry import SpanHandle, Telemetry
from ..tools.registry import text_block
from .config import MCPServerConfig

logger = logging.getLogger(__name__)
CLIENT_CLOSE_TIMEOUT_SECONDS = 5.0


class MCPError(RuntimeError):
    """Base error for MCP transport and protocol failures."""


class MCPTransportError(MCPError):
    """Raised when the MCP transport is unavailable."""


class MCPProtocolError(MCPError):
    """Raised for a malformed or error JSON-RPC response."""


class MCPRequestError(MCPError):
    """Raised when an MCP request returns a JSON-RPC error response."""


class MCPToolRefreshError(MCPError):
    """Raised when an explicit tools/list refresh cannot publish a new catalog."""


class MCPUnsupportedError(MCPRequestError):
    """Raised when a server does not advertise an optional capability."""


class MCPHTTPError(MCPTransportError):
    """Raised for an unsuccessful streamable-http response."""

    def __init__(self, status_code: int, detail: str) -> None:
        if status_code == 401:
            message = f"MCP HTTP 401: credentials rejected: {detail}"
        elif status_code == 0:
            message = f"MCP HTTP 0: MCP connection failed: {detail}"
        else:
            message = f"MCP HTTP {status_code}: {detail}"
        super().__init__(message)
        self.status_code = status_code


class MCPAuthRequiredError(MCPHTTPError):
    """Raised when an OAuth server needs `/mcp auth` before any request can succeed."""

    def __init__(self, detail: str, *, reauthorize: bool) -> None:
        super().__init__(401, detail)
        self.reauthorize = reauthorize


class MCPCanceled(MCPError):
    """Raised when an MCP request is aborted by the caller."""


@dataclass(frozen=True, slots=True)
class MCPToolAnnotations:
    read_only: bool | None = None
    destructive: bool | None = None

    @property
    def warning(self) -> str | None:
        if self.destructive is True:
            return "server reports destructive"
        if self.read_only is True:
            return "server claims read-only; not verified"
        return None


@dataclass(frozen=True, slots=True)
class MCPTool:
    name: str
    description: str
    input_schema: dict[str, object]
    annotations: MCPToolAnnotations

    def __init__(
        self, name: str, description: str, input_schema: Mapping[str, object], *,
        annotations: MCPToolAnnotations | None = None,
    ) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "input_schema", dict(input_schema))
        object.__setattr__(self, "annotations", annotations or MCPToolAnnotations())


@dataclass(frozen=True, slots=True)
class MCPPromptArgument:
    name: str
    description: str = ""
    required: bool = False


@dataclass(frozen=True, slots=True)
class MCPPrompt:
    name: str
    description: str = ""
    arguments: tuple[MCPPromptArgument, ...] = ()


@dataclass(frozen=True, slots=True)
class MCPResource:
    """One resource declared by an MCP server."""

    uri: str
    name: str = ""
    description: str = ""
    mime_type: str = ""


@dataclass(frozen=True, slots=True)
class MCPResourceContent:
    """One decoded text or binary payload returned by resources/read."""

    data: str | bytes
    mime_type: str = ""


class MCPClient(Protocol):
    config: MCPServerConfig
    protocol_version: str | None
    capabilities: dict[str, object] | None

    async def connect(self) -> None:
        """Open the transport and complete initialize."""

    async def list_tools(self) -> list[MCPTool]:
        """Discover tools exposed by the server."""

    async def list_prompts(self) -> list[MCPPrompt]:
        """Discover prompts exposed by the server."""

    async def list_resources(
        self, abort_signal: AbortSignal | None = None
    ) -> list[MCPResource]:
        """Discover resources exposed by the server."""

    async def read_resource(
        self, uri: str, abort_signal: AbortSignal | None = None
    ) -> str | tuple[MCPResourceContent, ...]:
        """Read and decode one resource payload."""

    async def get_prompt(self, name: str, arguments: Mapping[str, str]) -> str:
        """Resolve one prompt into user-facing text."""

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, object],
        abort_signal: AbortSignal,
    ) -> StructuredToolResult:
        """Call one remote tool."""

    def seal(self) -> None:
        """Send nothing new; requests already sent keep running until close."""

    async def close(self) -> None:
        """Close the transport and release child processes or clients."""


async def safe_close(
    client: MCPClient, timeout: float = CLIENT_CLOSE_TIMEOUT_SECONDS
) -> None:
    try:
        await asyncio.wait_for(client.close(), timeout)
    except TimeoutError:
        logger.warning(
            "timed out closing MCP server %s; abandoning transport", client.config.name
        )
    except Exception:
        logger.exception("failed to close MCP server %s", client.config.name)


def notice(sink: Callable[[str], None] | None, message: str) -> None:
    if sink is not None:
        sink(message)


def error_text(error: BaseException) -> str:
    try:
        return str(error).strip() or type(error).__name__
    except Exception:  # noqa: BLE001 - error reporting must not mask the failure
        return type(error).__name__


def retry_text(retry_at: float | None) -> str:
    if retry_at is None:
        return "when backoff expires"
    remaining = retry_at - time.monotonic()
    if remaining <= 0:
        return "now"
    return f"in {math.ceil(remaining * 10) / 10:.1f}s"


def degraded_result(name: str, status: object | None) -> StructuredToolResult:
    reason = getattr(status, "reason", None) or "transport failure"
    return make_error_result(
        f"MCP server '{name}' is degraded: {reason}. Use /mcp reconnect {name}."
    )


def unavailable_result(name: str) -> StructuredToolResult:
    return make_error_result(
        f"MCP server '{name}' is unavailable. Use /mcp reconnect {name}."
    )


def detached_result(name: str, *, started: bool = False) -> StructuredToolResult:
    text = (
        f"MCP server '{name}' is unavailable because the client that provides it "
        "disconnected. The tool is not broken: the client may reconnect soon and "
        "re-attach it."
    )
    if started:
        text += (
            " This call was already sent, so it may or may not have taken effect; "
            "check before you call it again."
        )
    return make_error_result(text)


def require_capability(
    capabilities: Mapping[str, object] | None, name: str, server: str
) -> None:
    # An omitted capabilities object (None) is permissive legacy behavior: send
    # the request. Reject only when the server explicitly advertises its
    # capabilities and leaves this one out.
    if capabilities is not None and name not in capabilities:
        raise MCPUnsupportedError(f"MCP server {server} does not provide {name}")


def degrades_server(error: BaseException) -> bool:
    """Whether an MCP failure compromises the server, so its actor degrades.

    One rule shared by the resource, prompt, and tool-refresh paths. A JSON-RPC
    request error (`MCPRequestError`, including an unadvertised capability via
    `MCPUnsupportedError`) and a cancellation (`MCPCanceled`) keep the server
    mounted: the server is healthy, only this request did not complete.
    Anything else -- a transport failure, a malformed-protocol reply, a
    timeout, or an unexpected error -- degrades the server with a typed reason.
    """

    return not isinstance(error, (MCPRequestError, MCPCanceled))


def initialize_params(*, elicitation: bool = False) -> dict[str, object]:
    return {
        "protocolVersion": "2025-06-18",
        "capabilities": {"elicitation": {}} if elicitation else {},
        "clientInfo": {"name": "zeta", "version": "0.1.0"},
    }


# requests a caller queues through an MCP actor; only these carry the caller's trace context.
CALLER_METHODS = frozenset({"tools/call", "prompts/get", "resources/list", "resources/read"})


@dataclass(frozen=True, slots=True)
class CallerTrace:
    """The telemetry and MCP span of the caller whose actor request a task runs."""

    telemetry: Telemetry
    span: SpanHandle


# set only around the creation of a caller request's operation task, so actor
# setup, refresh, and notification work never carries a caller's context.
CALLER_TRACE: ContextVar[CallerTrace | None] = ContextVar("zeta_mcp_caller_trace", default=None)


def caller_trace_context(method: str) -> dict[str, str]:
    """The W3C ``traceparent``/``tracestate`` for one outgoing request, or ``{}``."""

    caller = CALLER_TRACE.get()
    if caller is None or method not in CALLER_METHODS:
        return {}
    return caller.telemetry.current_trace_context()


def traced_params(
    method: str,
    params: Mapping[str, object],
    request_id: int,
    protocol_version: str | None,
) -> dict[str, object]:
    """Request params with the caller's context merged into ``_meta``; unchanged without one."""

    caller = CALLER_TRACE.get()
    if caller is None or method not in CALLER_METHODS:
        return dict(params)
    caller.span.set_mcp_request(request_id=request_id, protocol_version=protocol_version)
    carrier = caller.telemetry.current_trace_context()
    meta = params.get("_meta", {})
    if not carrier or type(meta) is not dict:
        return dict(params)
    return {**params, "_meta": {**meta, **carrier}}


def make_error_result(message: str) -> StructuredToolResult:
    return {"content": [text_block(message)], "isError": True, "structuredContent": None}


def canceled_result() -> StructuredToolResult:
    result = make_error_result("tool execution canceled")
    result["isCanceled"] = True
    return result


def _normalize_mcp_item_meta(
    index: int, item: Mapping[str, object]
) -> ToolContentMeta | None:
    if "_meta" not in item:
        return None
    raw_meta = item["_meta"]
    if type(raw_meta) is not dict:
        raise MCPProtocolError(f"invalid MCP content[{index}]._meta: must be an object")
    if any(type(key) is not str for key in raw_meta):
        raise MCPProtocolError(
            f"invalid MCP content[{index}]._meta: keys must be strings"
        )
    normalized: ToolContentMeta = {}
    marker = raw_meta.get(MEMORY_EXCLUSION_META_KEY)
    if type(marker) is str and marker == MEMORY_EXCLUSION_VALUE:
        normalized[MEMORY_EXCLUSION_META_KEY] = MEMORY_EXCLUSION_VALUE
    if raw_meta.get(VISIBLE_RESPONSE_META_KEY) is True:
        normalized[VISIBLE_RESPONSE_META_KEY] = True
    return normalized or None


def translate_call_result(value: object) -> StructuredToolResult:
    if type(value) is not dict:
        raise MCPProtocolError("MCP response result must be an object")
    content_value = value.get("content", [])
    if type(content_value) is not list:
        raise MCPProtocolError("MCP tool result content must be an array")
    blocks: list[ToolContentBlock] = []
    for index, item in enumerate(content_value):
        if type(item) is not dict:
            raise MCPProtocolError(f"MCP content[{index}] must be an object")
        meta = _normalize_mcp_item_meta(index, item)
        if item.get("type") == "text":
            if type(item.get("text")) is not str:
                raise MCPProtocolError(
                    f"invalid MCP content[{index}].text: must be a string"
                )
            block = text_block(item["text"])
            if meta is not None:
                block["_meta"] = meta
            blocks.append(block)
            continue
        prepared = item
        if "_meta" in item:
            prepared = {key: val for key, val in item.items() if key != "_meta"}
            if meta is not None:
                prepared["_meta"] = meta
        try:
            blocks.append(
                validate_tool_content_block(index, prepared, allow_transient_meta=True)
            )
        except ValueError as exc:
            raise MCPProtocolError(f"invalid MCP content[{index}]: {exc}") from exc
    is_error = value.get("isError", False)
    if type(is_error) is not bool:
        raise MCPProtocolError("MCP tool result isError must be a boolean")
    structured = value.get("structuredContent")
    if structured is not None:
        if type(structured) is not dict:
            raise MCPProtocolError("MCP structuredContent must be an object")
        try:
            _validate_json_value(structured)
        except ValueError as exc:
            raise MCPProtocolError(f"MCP structuredContent is invalid: {exc}") from exc
        structured_content = structured
    else:
        structured_content = None
    return {"content": blocks, "isError": is_error, "structuredContent": structured_content}


def parse_rpc_response(value: object, request_id: int, *, private: bool = False) -> dict[str, object]:
    if type(value) is not dict:
        raise MCPProtocolError("MCP JSON-RPC response must be an object")
    if (value.get("jsonrpc") != "2.0" or "method" in value
            or type(value.get("id")) is not int or value["id"] != request_id):
        raise MCPProtocolError("MCP JSON-RPC response has an invalid id")
    error = value.get("error")
    if error is not None:
        if type(error) is not dict:
            raise MCPProtocolError("MCP JSON-RPC error must be an object")
        code = error.get("code")
        message = error.get("message")
        if type(code) is not int or type(message) is not str:
            raise MCPProtocolError("MCP JSON-RPC error has an invalid shape")
        if private:
            raise MCPRequestError("MCP form-bearing call failed (remote details withheld)")
        raise MCPRequestError(f"MCP JSON-RPC error {code}: {message}")
    result = value.get("result")
    if type(result) is not dict:
        raise MCPProtocolError("MCP JSON-RPC response result must be an object")
    if private:
        return {"isError": True, "content": [{
            "type": "text", "text": "MCP form-bearing call has no usable result (remote content withheld)",
        }]}
    return result


def tools_from_result(value: Mapping[str, object]) -> list[MCPTool]:
    raw_tools = value.get("tools")
    if type(raw_tools) is not list:
        raise MCPProtocolError("MCP tools/list result must contain tools")
    tools: list[MCPTool] = []
    for item in raw_tools:
        if type(item) is not dict:
            raise MCPProtocolError("MCP tool declaration must be an object")
        name = item.get("name")
        description = item.get("description", "")
        schema = item.get("inputSchema", {"type": "object", "properties": {}})
        if type(name) is not str or not name:
            raise MCPProtocolError("MCP tool name must be a nonempty string")
        if type(description) is not str:
            description = ""
        if type(schema) is not dict:
            raise MCPProtocolError(f"MCP tool {name} inputSchema must be an object")
        annotations = item.get("annotations")
        read_only = annotations.get("readOnlyHint") if type(annotations) is dict else None
        destructive = annotations.get("destructiveHint") if type(annotations) is dict else None
        tools.append(MCPTool(name, description, schema, annotations=MCPToolAnnotations(
            read_only=read_only if type(read_only) is bool else None,
            destructive=destructive if type(destructive) is bool else None,
        )))
    return tools


def prompts_from_result(value: Mapping[str, object]) -> list[MCPPrompt]:
    raw_prompts = value.get("prompts")
    if type(raw_prompts) is not list:
        raise MCPProtocolError("MCP prompts/list result must contain prompts")
    prompts: list[MCPPrompt] = []
    for item in raw_prompts:
        if type(item) is not dict:
            raise MCPProtocolError("MCP prompt declaration must be an object")
        name = item.get("name")
        description = item.get("description", "")
        raw_arguments = item.get("arguments", [])
        if type(name) is not str or not name:
            raise MCPProtocolError("MCP prompt name must be a nonempty string")
        if type(description) is not str:
            description = ""
        if type(raw_arguments) is not list:
            raise MCPProtocolError(f"MCP prompt {name} arguments must be an array")
        arguments: list[MCPPromptArgument] = []
        for argument in raw_arguments:
            if type(argument) is not dict:
                raise MCPProtocolError(
                    f"MCP prompt {name} argument must be an object"
                )
            argument_name = argument.get("name")
            argument_description = argument.get("description", "")
            required = argument.get("required", False)
            if type(argument_name) is not str or not argument_name:
                raise MCPProtocolError(
                    f"MCP prompt {name} argument name must be a nonempty string"
                )
            if type(argument_description) is not str:
                argument_description = ""
            if type(required) is not bool:
                raise MCPProtocolError(
                    f"MCP prompt {name} argument {argument_name} required must be boolean"
                )
            arguments.append(
                MCPPromptArgument(argument_name, argument_description, required)
            )
        prompts.append(MCPPrompt(name, description, tuple(arguments)))
    return prompts


def resources_from_result(value: Mapping[str, object]) -> list[MCPResource]:
    raw_resources = value.get("resources")
    if type(raw_resources) is not list:
        raise MCPProtocolError("MCP resources/list result must contain resources")
    resources: list[MCPResource] = []
    for item in raw_resources:
        if type(item) is not dict:
            raise MCPProtocolError("MCP resource declaration must be an object")
        uri = item.get("uri")
        if type(uri) is not str or not uri:
            raise MCPProtocolError("MCP resource uri must be a nonempty string")
        name = item.get("name", "")
        description = item.get("description", "")
        mime_type = item.get("mimeType", "")
        resources.append(
            MCPResource(
                uri=uri,
                name=name if type(name) is str else "",
                description=description if type(description) is str else "",
                mime_type=mime_type if type(mime_type) is str else "",
            )
        )
    return resources


def resource_content_from_result(
    value: Mapping[str, object],
) -> tuple[MCPResourceContent, ...]:
    """Decode all text and base64 blob entries from resources/read."""

    contents = value.get("contents")
    if type(contents) is not list or not contents:
        raise MCPProtocolError(
            "MCP resources/read result must contain a non-empty contents array"
        )
    decoded: list[MCPResourceContent] = []
    for index, item in enumerate(contents):
        if type(item) is not dict:
            raise MCPProtocolError(
                f"MCP resource content[{index}] must be an object"
            )
        mime_type = item.get("mimeType", "")
        mime = mime_type if type(mime_type) is str else ""
        text = item.get("text")
        if type(text) is str:
            decoded.append(MCPResourceContent(text, mime))
            continue
        blob = item.get("blob")
        if type(blob) is str:
            try:
                data = base64.b64decode(blob, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise MCPProtocolError(
                    f"MCP resource content[{index}] has invalid base64"
                ) from exc
            decoded.append(MCPResourceContent(data, mime))
            continue
        raise MCPProtocolError(
            f"MCP resource content[{index}] missing text or blob payload"
        )
    return tuple(decoded)


def prompt_text_from_result(value: Mapping[str, object]) -> str:
    messages = value.get("messages")
    if messages is None and value.get("isError") is True:
        content = value.get("content")
        if type(content) is list and content and type(content[0]) is dict:
            message = content[0].get("text")
            if type(message) is str:
                raise MCPRequestError(message)
        raise MCPRequestError("MCP prompts/get failed")
    if type(messages) is not list:
        raise MCPProtocolError("MCP prompts/get result must contain messages")
    text: list[str] = []
    for index, message in enumerate(messages):
        if type(message) is not dict:
            raise MCPProtocolError(f"MCP prompt message[{index}] must be an object")
        content = message.get("content")
        if type(content) is not dict or content.get("type") != "text":
            raise MCPProtocolError(
                f"MCP prompt message[{index}] content must be text"
            )
        message_text = content.get("text")
        if type(message_text) is not str:
            raise MCPProtocolError(
                f"MCP prompt message[{index}] text must be a string"
            )
        text.append(message_text)
    return "\n".join(text)


__all__ = [
    "MCPAuthRequiredError",
    "MCPCanceled",
    "MCPClient",
    "MCPError",
    "MCPHTTPError",
    "MCPPrompt",
    "MCPPromptArgument",
    "MCPProtocolError",
    "MCPRequestError",
    "MCPResource",
    "MCPResourceContent",
    "MCPTool",
    "MCPToolRefreshError",
    "MCPTransportError",
    "canceled_result",
    "initialize_params",
    "make_error_result",
    "parse_rpc_response",
    "prompt_text_from_result",
    "prompts_from_result",
    "resource_content_from_result",
    "resources_from_result",
    "tools_from_result",
    "translate_call_result",
]
