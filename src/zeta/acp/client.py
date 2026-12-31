"""Bounded stdio transport below the official ACP SDK's message dispatcher."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from typing import Any, get_args

from acp.schema import SessionNotification
from pydantic import ValidationError

from ..agent.resume_descriptor import valid_external_session_id
from ..telemetry.attempt_output import AttemptOutput, observe_record
from .config import _unique_object

STARTUP_SECONDS = 30
PROMPT_SECONDS = 2 * 60 * 60
PROMPT_IDLE_SECONDS = 30 * 60
REPLAY_SECONDS = 10
FRAME_BYTES = 1 << 20
WIRE_BYTES = 16 << 20
REPLAY_BYTES = 256 << 10
REPLAY_FRAMES = 256
PROGRESS_BYTES = 256 << 10
_TRUNCATED_TITLE_CHARS = 256
STDERR_BYTES = 256 << 10
STDERR_CHUNK = 8192
_MAX_ACTIVE_REQUESTS = 32

_UPDATE_TYPES = {
    get_args(model.model_fields["session_update"].annotation)[0]
    for model in get_args(SessionNotification.model_fields["update"].annotation)
}
_UNOFFERED_UPDATES = {
    "compaction_update", "compaction_summary_chunk", "cursor_update", "notice",
    "plan_update", "plan_removed", "prompt_suggestions_update", "subagent_update",
    "session_message", "session_message_chunk",
}
_UNOFFERED_NOTIFICATIONS = {"auth/status_update", "elicitation/complete", "mcp/message"}
_ERROR_MESSAGES = {
    -32700: "Parse error", -32600: "Invalid Request", -32601: "Method not found",
    -32602: "Invalid params", -32603: "Internal error", -32800: "Request cancelled",
}


def _truncated_progress(update: dict[str, Any], size: int) -> dict[str, Any]:
    """Keep a large progress update's identity and status; replace its display content with a marker."""
    marker = f"[progress update truncated: {size} bytes]"
    if update["sessionUpdate"] == "agent_thought_chunk":
        return {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": marker}}
    kept = {key: update[key] for key in ("sessionUpdate", "toolCallId", "status", "kind") if key in update}
    title = update.get("title")
    short = isinstance(title, str) and len(title) <= _TRUNCATED_TITLE_CHARS
    return {**kept, "title": f"{title} {marker}" if short and title else marker}


class ACPError(RuntimeError):
    """A bounded failure. Peer text reaches a field only through `session._offered` or `session._error_text`."""

    def __init__(self, kind: str, reason: str = "") -> None:
        self.kind = kind
        self.reason = reason
        self.partial_report = ""
        super().__init__(f'{kind}: {reason}' if reason else kind)


def _invalid_constant(_: str) -> None:
    raise ValueError("non-JSON number")


def _valid_envelope(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return False
    if "id" in message:
        request_id = message["id"]
        if type(request_id) not in (int, str):
            return False
        if isinstance(request_id, str):
            try:
                request_id.encode()
            except UnicodeError:
                return False
    if "method" in message:
        return (
            isinstance(message["method"], str) and bool(message["method"])
            and not message.keys() - {"jsonrpc", "id", "method", "params"}
            and ("params" not in message or isinstance(message["params"], (dict, list)))
        )
    if "id" not in message or ("result" in message) == ("error" in message):
        return False
    if message.keys() - {"jsonrpc", "id", "result", "error"}:
        return False
    if "error" not in message:
        return True
    error = message["error"]
    return (
        isinstance(error, dict) and type(error.get("code")) is int
        and isinstance(error.get("message"), str) and not error.keys() - {"code", "message", "data"}
    )


def _config_shape(result: object) -> tuple[tuple[int, ...], ...]:
    """Retain counts so SDK-skipped entries cannot look like complete configuration."""
    options = result.get("configOptions") if isinstance(result, dict) else None
    if not isinstance(options, list):
        raise TypeError("invalid config options")
    shape = []
    for option in options:
        if not isinstance(option, dict):
            raise TypeError("invalid config option")
        if option.get("type") == "boolean":
            shape.append(())
            continue
        values = option.get("options")
        if option.get("type") != "select" or not isinstance(values, list):
            raise ValueError("invalid config option")
        groups = []
        for value in values:
            if not isinstance(value, dict):
                raise TypeError("invalid config value")
            nested = value.get("options")
            groups.append(len(nested) if isinstance(nested, list) else -1)
        shape.append(tuple(groups))
    return tuple(shape)


class BoundedACPTransport:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *, select_model: bool = False) -> None:
        self.reader = reader
        self.writer = writer
        self.select_model = select_model
        self.config_shape: tuple[tuple[int, ...], ...] = ()
        self.failure: ACPError | None = None
        self.failed = asyncio.Event()
        self.closing = False
        self.closed = False
        self.wire_bytes = 0
        self.unknown_session_update = 0
        self.unknown_notification = 0
        self.session_id: str | None = None
        # Only a confirmed ID may be used for prompt, cancel, or close.
        self._pending_session_id: str | None = None
        self.restoring: str | None = None
        self.replay_bytes = 0
        self.replay_frames = 0
        self.activity: AttemptOutput | None = None
        self.prompting = False
        self.prompt_settled = asyncio.Event()
        self.incoming: dict[int | str, str] = {}
        self.incoming_idle = asyncio.Event()
        self.incoming_idle.set()
        # Keep retired outgoing IDs for the lifetime of this one-shot connection.
        self.outgoing: dict[int | str, str | None] = {}

    def fail(self, kind: str, reason: str = "") -> None:
        if self.failure is None:
            self.failure = ACPError(kind, reason)
            self.failed.set()

    def disconnected(self) -> None:
        # Pipe loss can reach the SDK before the process-exit callback.
        if not self.closing and not self.closed:
            self.fail("acp_protocol", "agent exited")
        self.prompt_settled.set()

    async def send(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        method = message.get("method")
        permission_reply = method is None and self.incoming.get(request_id) == "session/request_permission"
        if self.closed or (self.failure and not permission_reply):
            return
        if permission_reply and message.get("error", {}).get("code") == -32800:
            message = {"jsonrpc": "2.0", "id": request_id, "result": {"outcome": {"outcome": "cancelled"}}}
        if method is not None and request_id is not None:
            if request_id in self.outgoing:
                self.fail("acp_protocol", "duplicate outgoing request")
                return
            self.outgoing[request_id] = method
        elif "error" in message:
            # SDK validation errors include offending input; method-not-found echoes the method.
            code = message["error"]["code"]
            if code not in _ERROR_MESSAGES:
                code = -32603
            message = {**message, "error": {"code": code, "message": _ERROR_MESSAGES[code]}}
        try:
            data = json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
            if len(data) > FRAME_BYTES:
                self.fail("acp_limit", "outbound frame")
                return
            self.writer.write(data)
            params = message.get("params")
            if self.activity is not None and method == "session/prompt" and isinstance(params, dict):
                self.activity.observe("prompt", params.get("prompt"))
            elif permission_reply:
                observe_record(self.activity, "permission_decision", {
                    "request_id": request_id, "result": message.get("result"), "error": message.get("error"),
                })
            if method is None and request_id in self.incoming:
                del self.incoming[request_id]
                if not self.incoming:
                    self.incoming_idle.set()
            await self.writer.drain()
        except (OSError, RuntimeError):
            self.disconnected()
            if self.closing and not self.closed:
                raise ConnectionError("agent exited") from None
        except (ValueError, RecursionError):
            self.fail("acp_protocol", "invalid outbound message")
        if "error" in message and message["error"]["code"] in {-32602, -32603}:
            self.fail("acp_protocol", "invalid agent request")

    async def receive(self) -> dict[str, Any] | None:
        while not self.failure and not self.closed:
            # Let the SDK dispatch each frame before reading the next buffered one.
            await asyncio.sleep(0)
            if self.failure or self.closed:
                return None
            try:
                raw = await self.reader.readuntil(b"\n")
            except asyncio.IncompleteReadError as exc:
                if exc.partial:
                    self.fail("acp_protocol", "incomplete frame")
                else:
                    self.disconnected()
                return None
            except asyncio.LimitOverrunError:
                self.fail("acp_limit", "inbound frame")
                return None
            except OSError:
                self.disconnected()
                return None
            if len(raw) > FRAME_BYTES:
                self.fail("acp_limit", "inbound frame")
                return None
            if len(raw) > WIRE_BYTES - self.wire_bytes:
                self.fail("acp_limit", "aggregate stdout")
                return None
            self.wire_bytes += len(raw)
            try:
                message = json.loads(raw.decode("utf-8"), parse_constant=_invalid_constant, object_pairs_hook=_unique_object)
            except (ValueError, RecursionError):
                self._reject(-32700)
                return None
            if not _valid_envelope(message):
                self._reject(-32600)
                return None
            self._observe_prompt_update(message, len(raw))
            if self._dispatchable(message, len(raw)):
                self._observe_permission(message)
                return message
        return None

    def _prompt_params(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not self.prompting or self.prompt_settled.is_set():
            return None
        params = message.get("params")
        return params if isinstance(params, dict) and params.get("sessionId") == self.session_id else None

    def _observe_prompt_update(self, message: dict[str, Any], size: int) -> None:
        activity = self.activity
        if activity is None or message.get("method") != "session/update" or "id" in message:
            return
        params = self._prompt_params(message)
        if params is None:
            return
        update = params.get("update")
        tag = update.get("sessionUpdate") if isinstance(update, dict) else None
        if tag == "agent_message_chunk":
            # Session observes this channel after validating the text block.
            return
        if tag in ("tool_call", "tool_call_update", "agent_thought_chunk"):
            if size > PROGRESS_BYTES:
                activity.observe(tag, None, incomplete="acp_progress_limit")
            elif tag == "agent_thought_chunk":
                content = update.get("content")
                text = content.get("text") if isinstance(content, dict) and content.get("type") == "text" else None
                if isinstance(text, str):
                    activity.scalar_delta((tag,), text)
                else:
                    activity.observe(tag, None, incomplete="unsupported_content_block")
            else:
                activity.observe(tag, update)
            return
        disposition = "unknown_update" if isinstance(tag, str) and tag not in _UPDATE_TYPES else "unsupported_update"
        activity.observe(disposition, update, incomplete="unsupported_update_shape" if not isinstance(tag, str) else None)

    def _observe_permission(self, message: dict[str, Any]) -> None:
        if (self.activity is not None and message.get("method") == "session/request_permission"
                and (params := self._prompt_params(message)) is not None):
            self.activity.observe("permission_request", {
                "request_id": message["id"], "tool_call": params.get("toolCall"),
                "options": params.get("options"),
            })

    def _reject(self, code: int) -> None:
        # Fixed payload only, synchronously queued before waking the close owner.
        with suppress(OSError, RuntimeError):
            self.writer.write(json.dumps({
                "jsonrpc": "2.0", "id": None, "error": {"code": code, "message": _ERROR_MESSAGES[code]},
            }).encode() + b"\n")
        self.fail("acp_protocol", "invalid JSON" if code == -32700 else "invalid envelope")

    def _dispatchable(self, message: dict[str, Any], size: int) -> bool:
        method = message.get("method")
        if method is None:
            return self._accept_response(message)
        if self.restoring is not None:
            # Do not admit vendor callbacks while loading history, even if the peer asks.
            if "id" in message:
                self.fail("acp_protocol", "agent request during restoration")
                return False
            if self.replay_frames == REPLAY_FRAMES:
                self.fail("acp_limit", "replay frames")
                return False
            if size > REPLAY_BYTES - self.replay_bytes:
                self.fail("acp_limit", "replay bytes")
                return False
            self.replay_frames += 1
            self.replay_bytes += size
        elif size > PROGRESS_BYTES and method == "session/request_permission":
            # Never ask for approval of an operation whose details were cut.
            self.fail("acp_limit", "permission frame")
            return False
        elif size > PROGRESS_BYTES and (update := self._progress_update(method, message)) is not None:
            message["params"]["update"] = _truncated_progress(update, size)
        if "id" in message:
            return self._accept_request(method, message)
        return self._accept_notification(method, message)

    @staticmethod
    def _progress_update(method: str, message: dict[str, Any]) -> dict[str, Any] | None:
        params = message.get("params")
        update = params.get("update") if isinstance(params, dict) else None
        if method == "session/update" and isinstance(update, dict) and update.get("sessionUpdate") in (
            "agent_thought_chunk", "tool_call", "tool_call_update",
        ):
            return update
        return None

    def _accept_response(self, message: dict[str, Any]) -> bool:
        request_id = message["id"]
        if request_id not in self.outgoing:
            self.fail("acp_protocol", "unexpected response")
            return False
        if (request_method := self.outgoing[request_id]) is None:
            self.fail("acp_protocol", "duplicate response")
            return False
        self.outgoing[request_id] = None
        if request_method == "session/prompt":
            self.prompt_settled.set()
            if "session/request_permission" in self.incoming.values():
                self.fail("acp_protocol", "prompt ended with pending permission")
        if request_method == self.restoring:
            self.restoring = None
            if "result" in message and not isinstance(message["result"], dict):
                self.fail("acp_protocol", "invalid recovery response")
        if "result" in message:
            result = message["result"]
            if self.select_model and request_method in {
                "session/new", "session/load", "session/resume", "session/set_config_option",
            }:
                try:
                    self.config_shape = _config_shape(result)
                except (TypeError, ValueError):
                    self.fail("acp_protocol", "invalid model configuration")
                    return False
            if request_method == "initialize":
                if not isinstance(result, dict) or type(result.get("protocolVersion")) is not int:
                    self.fail("acp_protocol", "invalid protocol version")
            elif request_method == "session/new":
                session_id = result.get("sessionId") if isinstance(result, dict) else None
                known_id = self.session_id or self._pending_session_id
                if not valid_external_session_id(session_id) or known_id not in (None, session_id):
                    self.fail("acp_protocol", "invalid session id")
                    return False
                self.session_id = session_id
                self._pending_session_id = None
        return self.failure is None

    def _accept_request(self, method: str, message: dict[str, Any]) -> bool:
        request_id = message["id"]
        if request_id in self.incoming:
            self.fail("acp_protocol", "duplicate active request")
            return False
        if len(self.incoming) == _MAX_ACTIVE_REQUESTS:
            self.fail("acp_limit", "active agent requests")
            return False
        if method == "session/request_permission" and isinstance(message.get("params"), dict):
            # The SDK expands top-level metadata into callback keyword arguments.
            message["params"].pop("_meta", None)
        self.incoming[request_id] = method
        self.incoming_idle.clear()
        return True

    def _accept_notification(self, method: str, message: dict[str, Any]) -> bool:
        if method == "$/cancel_request":
            return True
        if method in _UNOFFERED_NOTIFICATIONS:
            self.fail("acp_protocol", "unoffered notification")
            return False
        if method != "session/update":
            self.unknown_notification += 1  # Bounded by accepted raw wire bytes.
            return False
        params = message.get("params")
        session_id = params.get("sessionId") if isinstance(params, dict) else None
        known_id = self.session_id or self._pending_session_id
        if (not valid_external_session_id(session_id) or known_id not in (None, session_id)
                or (self.session_id is None and sum(m == "session/new" for m in self.outgoing.values()) != 1)):
            self.fail("acp_protocol", "invalid update session")
            return False
        update = params.get("update")
        tag = update.get("sessionUpdate") if isinstance(update, dict) else None
        if self.restoring is None and isinstance(tag, str) and tag not in _UPDATE_TYPES:
            self.unknown_session_update += 1
            return False
        if isinstance(tag, str) and tag in _UNOFFERED_UPDATES:
            self.fail("acp_protocol", "unoffered update")
            return False
        params.pop("_meta", None)  # Not part of the update or its session identity.
        # SDK notification errors would log ValidationError with the raw input.
        try:
            SessionNotification.model_validate(params)
        except (ValidationError, RecursionError):
            self.fail("acp_protocol", "invalid update")
            return False
        if self.restoring is not None:
            if self.restoring == "session/resume" and tag in {
                "user_message_chunk", "agent_message_chunk", "agent_thought_chunk", "tool_call", "tool_call_update",
            }:
                self.fail("acp_protocol", "unexpected resume replay")
            return False
        if known_id is None:
            self._pending_session_id = session_id
        return True

    async def close(self) -> None:
        self.closed = True
        self.writer.close()
