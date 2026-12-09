"""Tolerant decoding of observer serve frames into existing stream events.

Only size and frame-shape errors are fatal. Unknown event names, unknown keys,
and payloads this client cannot read are skipped, so a newer remote zeta never
breaks an older viewer.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache

from ..protocol import MAX_FRAME_BYTES
from ..protocol.host_context import HOST_CONTEXT_METADATA
from ..protocol.types import Message, StreamEvent, StreamEventType

MAX_HISTORY_ROWS = 4096
HISTORY_REQUEST_ID = 2
# the link-ended reason a server_closing frame sets; EOF follows it
SERVER_CLOSED = "the remote zeta closed the connection"
_EVENT_KEYS = ("message", "delta", "tool_call", "tool_result", "error", "data")


class RemoteWireError(ValueError):
    pass


class BoundedLineDecoder:
    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buffer.extend(chunk)
        lines: list[bytes] = []
        while b"\n" in self._buffer:
            line, _, rest = self._buffer.partition(b"\n")
            self._buffer[:] = rest
            if len(line) > MAX_FRAME_BYTES:
                raise RemoteWireError("remote frame is too large")
            if line:
                lines.append(bytes(line))
        if len(self._buffer) > MAX_FRAME_BYTES:
            raise RemoteWireError("remote frame is too large")
        return lines


@cache
def _renderable_events() -> dict[str, StreamEventType]:
    # lazy: importing zeta.server adds ~100 ms to every TUI start.
    from ..server.event_contract import STREAM_EVENT_WIRE_EVENTS

    return {wire.value: kind for kind, wire in STREAM_EVENT_WIRE_EVENTS.items()}


def decode_line(raw: bytes) -> tuple[StreamEvent | str, ...]:
    """Return the renderable events in one serve frame; raise only on a bad frame.

    A ``server_closing`` frame returns ``SERVER_CLOSED``, the reason the link will end.
    """
    if len(raw) > MAX_FRAME_BYTES:
        raise RemoteWireError("remote frame is too large")
    try:
        frame = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise RemoteWireError("invalid remote frame") from exc
    if not isinstance(frame, dict):
        raise RemoteWireError("invalid remote frame")
    if frame.get("id") == HISTORY_REQUEST_ID and isinstance(frame.get("result"), dict):
        return history_events(frame["result"])
    params = frame.get("params")
    if frame.get("method") != "event" or not isinstance(params, dict):
        return ()
    if params.get("event") == "server_closing":
        return (SERVER_CLOSED,)
    event = _event(params)
    return () if event is None else (event,)


def _event(params: Mapping[str, object]) -> StreamEvent | None:
    kind = _renderable_events().get(str(params.get("event")))
    if kind is None:
        return None
    if kind is StreamEventType.MESSAGE_UPDATE and params.get("kind", "assistant") != "assistant":
        return None
    value: dict[str, object] = {key: params[key] for key in _EVENT_KEYS if key in params}
    if kind is StreamEventType.TOOL_EXECUTION_UPDATE and "output" in params:
        value["delta"] = params["output"]
    if not isinstance(value.get("data", {}), dict):
        return None
    if kind is StreamEventType.TOOL_APPROVAL_START:
        # approval_request names its owning child beside data, not inside it
        owner = {key: params[key] for key in ("agent_instance_id", "harness") if isinstance(params.get(key), str)}
        value["data"] = {**value.get("data", {}), **owner}
    try:
        return StreamEvent.from_dict({**value, "type": kind.value})
    except (KeyError, TypeError, ValueError):
        return None


def _history_message(row: dict) -> Message | None:
    try:
        # the server sends "tool_result": null on every non-tool row; Message rejects a null.
        fields = {key: row[key] for key in ("role", "content", "tool_result", "metadata") if row.get(key) is not None}
        if isinstance(fields.get("content"), list):
            # a stored image arrives as an attachment row, which Message cannot hold;
            # the viewer shows a user row's text, as the local transcript does.
            fields["content"] = [
                block for block in fields["content"]
                if not (isinstance(block, dict) and block.get("type") == "attachment")
            ]
        context = row.get("host_context")
        if fields.get("role") == "user" and isinstance(context, dict):
            # the row adds the size; the viewer recomputes it from the stored value.
            fields["metadata"] = {
                **(fields.get("metadata") or {}),
                HOST_CONTEXT_METADATA: {
                    key: context[key] for key in ("label", "data") if key in context
                },
            }
        return Message.from_dict(fields)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def history_events(result: Mapping[str, object]) -> tuple[StreamEvent, ...]:
    messages = result.get("messages")
    if not isinstance(messages, list) or len(messages) > MAX_HISTORY_ROWS:
        raise RemoteWireError("invalid remote history")
    events: list[StreamEvent] = []
    for row in messages:
        if not isinstance(row, dict):
            continue
        notification = row.get("notification")
        if isinstance(notification, dict):
            # a stored notification replays as the same card its live event shows.
            events.append(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notification))
        elif (message := _history_message(row)) is not None:
            events.append(StreamEvent(StreamEventType.MESSAGE_END, message=message, data={"remote_history": True}))
    return tuple(events)
