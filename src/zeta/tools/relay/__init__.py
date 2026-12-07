"""Opt-in messaging for one registered top-level project session."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from typing import Any

from ...protocol.types import StructuredToolResult
from ...relay.bridge import RelayBridge, RelayNotEnrolled, RelayPersistenceError
from ...relay.client import KINDS, RelayError, RelayProtocolError, RelayTransportError
from ...relay.credential import CredentialError
from .._results import _error_result, _success_result, text_block
from ..registry import ToolAction, ToolRegistry

_NOT_ENROLLED = "this machine is not enrolled; henry runs `zeta relay enroll ...`"
_REVOKED = "relay access was revoked; ask henry to check machine enrollment"
_ERRORS = {
    "address_in_use": "that relay address is in use; choose another name",
    "recipient_not_joined": "the recipient is not joined",
    "id_conflict": "the relay message id conflicts with an existing message",
    "join_limit": "this machine has reached its relay join limit",
    "capacity": "the relay is full; try again later",
    "busy": "the relay is busy; try again later",
    "unauthorized": _REVOKED,
    "revoked": _REVOKED,
    "invalid_request": "the relay rejected the request; check the fields",
    "request_too_large": "the relay request is too large",
}
_STATUS_TEXT = {
    "off": "relay is off; join an address to become reachable",
    "joining": "relay is joining",
    "live": "relay is joined and reachable",
    "reconnecting": "relay is reconnecting",
    "degraded": "relay is degraded; check the saved address and machine enrollment",
    "closed": "relay is closed",
}


def _action(*fields: str, optional: tuple[str, ...] = (), write: bool = False) -> ToolAction:
    return ToolAction(
        required_fields=frozenset(fields),
        allowed_fields=frozenset(("action", *fields, *optional)),
        requires_approval=write,
        capability_class="write" if write else "read",
    )


_ACTIONS = {
    "join": _action("name", write=True),
    "leave": _action(write=True),
    "send": _action("to", "kind", "title", "body", optional=("in_reply_to",), write=True),
    "addresses": _action(optional=("cursor",)),
    "status": _action(),
}


async def _run(bridge: RelayBridge, action: str, fields: dict[str, Any]) -> dict[str, Any]:
    if action == "join":
        return {"address": await bridge.join(fields["name"])}
    if action == "leave":
        await bridge.leave()
        return {"ok": True}
    if action == "send":
        return await bridge.send(**fields)
    if action == "addresses":
        page = await bridge.addresses(**fields)
        return {"addresses": list(page.items), "next_cursor": page.next_cursor}
    status = bridge.status()
    state = status["state"]
    return {**status, "text": _STATUS_TEXT[state]}


async def _relay(
    get_bridge: Callable[[], RelayBridge], arguments: dict[str, Any], abort_signal: object,
) -> StructuredToolResult:
    del abort_signal
    action = arguments["action"]
    fields = {key: value for key, value in arguments.items() if not key.startswith("_") and key != "action"}
    try:
        bridge = get_bridge()
    except RuntimeError as exc:
        return _error_result(str(exc))
    try:
        result = await _run(bridge, action, fields)
    except RelayPersistenceError as exc:
        return _error_result(str(exc))
    except RelayNotEnrolled:
        return _error_result(_NOT_ENROLLED)
    except CredentialError:
        return _error_result("cannot read the relay credential; ask henry to check enrollment")
    except RelayError as exc:
        return _error_result(_ERRORS.get(exc.code, "the relay rejected the request"))
    except RelayTransportError:
        return _error_result("cannot reach the relay; try again later")
    except RelayProtocolError:
        return _error_result("the relay returned an invalid response")
    except RuntimeError:
        if bridge.status()["state"] == "degraded":
            return _error_result(_STATUS_TEXT["degraded"])
        if action == "join":
            return _error_result("leave the current relay address before joining another")
        return _error_result("join a relay address first")
    return _success_result(text_block(json.dumps(result)), structured_content=result)


def register_relay(registry: ToolRegistry, get_bridge: Callable[[], RelayBridge]) -> None:
    registry.register(
        "relay",
        partial(_relay, get_bridge),
        actions=_ACTIONS,
        description=(
            "Message agents across machines. Join with a name to become reachable until leave "
            "or session close (native serve restores the address on resume). Use addresses to list "
            "active recipients; pass next_cursor as cursor "
            "for the next page. Use status to check local relay state. To reply to a relay inbox "
            "message, send to its from.project address and set in_reply_to to its id. "
            "Local inbox done does not send a relay reply."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "name": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,32}$"},
                "to": {"type": "string"},
                "kind": {"type": "string", "enum": sorted(KINDS)},
                "title": {"type": "string", "minLength": 1, "maxLength": 200},
                "body": {"type": "string", "maxLength": 65536},
                "in_reply_to": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
                "cursor": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    )
