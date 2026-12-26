"""Connection-local recovery and raw admission gate for the capture listener."""

from __future__ import annotations

import socket
from collections.abc import Callable

from ..capture_client import FrameType, decode_json_payload, recv_frame, send_json_frame
from ..capture_control import (
    CONTROL_SEQUENCE_MAX,
    Batch,
    ControlRefused,
    fields,
    identity,
    integer,
)
from .control import Request

# First frames that need no control recovery; the caller serves them.
_STANDALONE = (FrameType.OUTPUT_BATCH, FrameType.OUTPUT_LINK, FrameType.OUTPUT_RECEIPT, FrameType.FACT_BATCH, FrameType.RETIRE)


def recover(conn: socket.socket, generation: str, write: Callable[[Request], dict], fault=None) -> tuple[FrameType, bytes]:
    """Return the raw HELLO bytes only after this stream drains its committed watermark."""
    incarnation: str | None = None
    drained: int | None = None
    conn.settimeout(1)
    while True:
        kind, payload = recv_frame(conn)
        if kind in _STANDALONE and incarnation is None:
            return kind, payload
        if kind == FrameType.HELLO:
            if incarnation is None or drained is None:
                raise ControlRefused("control_drain_required")
            write(Request("raw", incarnation, seq=drained))
            return kind, payload
        body = decode_json_payload(payload)
        if kind == FrameType.INIT_LEASE_REQUEST:
            fields(body)
            response = write(Request("lease", fault=fault))
            reply = FrameType.INIT_LEASE
        elif kind == FrameType.CLIENT_HELLO and incarnation is None:
            mode = body.get("history_mode")
            if mode not in ("new", "resume"):
                raise ControlRefused("control_invalid")
            fields(body, "incarnation", "observed_generation", "history_mode", *(["token"] if mode == "new" else []))
            incarnation = identity(body["incarnation"])
            if body["observed_generation"] is not None:
                identity(body["observed_generation"])
            token = identity(body["token"]) if mode == "new" else None
            response = write(Request(mode, incarnation, token=token, fault=fault))
            response["generation"] = generation
            reply = FrameType.CLIENT_STATE
        elif incarnation is None:
            raise ControlRefused("control_hello_required")
        elif kind == FrameType.CONTROL_BATCH:
            drained = None
            batch = Batch.parse(body)
            response = write(Request("batch", incarnation, seq=batch.seq, batch=batch, fault=fault))
            reply = FrameType.CONTROL_ACK
        elif kind in (FrameType.CONTROL_DRAIN, FrameType.CLIENT_CLOSE):
            key = "watermark" if kind == FrameType.CONTROL_DRAIN else "last_seq"
            seq = integer(fields(body, key)[key], CONTROL_SEQUENCE_MAX)
            action = "drain" if kind == FrameType.CONTROL_DRAIN else "close"
            response = write(Request(action, incarnation, seq=seq, fault=fault))
            if action == "drain":
                drained = seq
            reply = FrameType.CONTROL_DRAIN_ACK if action == "drain" else FrameType.CLIENT_CLOSE_ACK
        else:
            raise ControlRefused("control_invalid")
        if fault:
            fault("before_control_reply", {"frame": reply.name})
        send_json_frame(conn, reply, response)
        if fault:
            fault("after_control_reply", {"frame": reply.name})
