"""Negotiate connection capabilities before a listener admits a role."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..handlers.registry import state_read_available
from ..protocol import (
    ErrorDescriptor,
    FeatureDescriptor,
    ProtocolError,
    negotiate_protocol_version,
    negotiated_features,
    storage_gated_off,
)

if TYPE_CHECKING:
    from ..server import _Client


@dataclass(frozen=True)
class HelloNegotiation:
    protocol_version: str
    client_version: str | None
    features: tuple[str, ...]
    role: object
    extended: bool
    requested_features: bool


async def negotiate_hello(client: _Client, params: dict[str, Any]) -> HelloNegotiation:
    if client.handshaken:
        raise ProtocolError(
            ErrorDescriptor.INVALID_REQUEST, "hello may only be sent once"
        )
    version = params.get("protocol_version")
    raw_client_version = params.get("client_version")
    client_version = raw_client_version if isinstance(raw_client_version, str) else None
    protocol_version = negotiate_protocol_version(version, client_version)
    requested = params.get("features")
    if requested is not None and (
        not isinstance(requested, list)
        or not all(isinstance(item, str) for item in requested)
    ):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "features must be an array of strings"
        )
    extended = protocol_version != "1.0"
    offered = set(requested or ()) if extended else set()
    # features this server cannot serve; the registry then drops their dependents
    if "state_read_v1" in offered and not state_read_available():
        offered.discard("state_read_v1")
    if client.server.projects is None:
        offered = {item for item in offered if not item.startswith("projects")}
    if client.server._borrowed:
        offered.discard("session_park")
    offered.difference_update(storage_gated_off(client.server.manager.observed_storage_epoch))
    auth = FeatureDescriptor.SERVE_CONTROLLER_AUTH_V1
    if auth in offered and not await client.connections.controller_auth.available(client.server.home):
        offered.discard(auth)
    if protocol_version == "1.1":
        offered.discard(FeatureDescriptor.NOTIFICATION_CONTEXT_V1)
    if protocol_version != "1.2":
        offered.discard(FeatureDescriptor.SESSION_TREE_BUDGET_WINDOWS_V1)
        offered.discard(FeatureDescriptor.SESSION_TREE_BUDGET_SET_V1)
        offered.discard(FeatureDescriptor.RESIDENT_HEALTH_V1)
    accepted = negotiated_features(offered)
    role = params.get("role", "controller")
    if role == "controller" and client.max_role == "observer":
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "credential permits observer role only"
        )
    return HelloNegotiation(
        protocol_version,
        client_version,
        tuple(accepted),
        role,
        extended,
        requested is not None,
    )
