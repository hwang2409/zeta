"""Hello negotiation for one serve connection: protocol version, features, and the reply."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...storage_format import storage_upgrade
from ...tools.code._guest import missing_runtime_notice
from ..protocol import (
    ErrorDescriptor,
    FeatureDescriptor,
    MethodDescriptor,
    ProtocolError,
    hello_result,
    negotiate_protocol_version,
    negotiated_features,
    storage_gated_off,
    storage_upgrade_signal,
)
from ..session_visibility import list_scope
from .devices import PAIR_COMPLETE
from .registry import state_read_available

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


def negotiate_hello(client: _Client, params: dict[str, Any]) -> HelloNegotiation:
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
        offered.discard("session_close_v1")
    offered.difference_update(storage_gated_off(client.server.manager.observed_storage_epoch))
    if protocol_version == "1.1":
        offered.discard(FeatureDescriptor.NOTIFICATION_CONTEXT_V1)
    if protocol_version != "1.2":
        offered.discard(FeatureDescriptor.SESSION_TREE_BUDGET_WINDOWS_V1)
        offered.discard(FeatureDescriptor.SESSION_TREE_BUDGET_SET_V1)
        offered.discard(FeatureDescriptor.RESIDENT_HEALTH_V1)
        offered.discard(FeatureDescriptor.RESIDENT_BUDGET_CEILING_V1)
    accepted = negotiated_features(offered)
    role = params.get("role", "controller")
    if role in ("controller", "fleet_controller") and client.max_role == "observer":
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

def hello_reply(
    client: _Client, hello: HelloNegotiation, role: str
) -> dict[str, object]:
    requests = MethodDescriptor.advertised(
        hello.protocol_version, client.features, role
    )
    if role != "pairing":  # only a zeta.pair. connection may complete a pairing
        requests = [method for method in requests if method != PAIR_COMPLETE]
    capabilities: dict[str, object] = {
        "requests": requests,
        "notifications": ["event"],
    }
    if hello.extended and hello.requested_features:
        capabilities["features"] = list(hello.features)
    if FeatureDescriptor.HOME_READ_SCOPE_V1 in hello.features:
        scope = list_scope(client.server)
        # home mode always resolves a scope; only launch mode can be unresolved (unreadable registry)
        capabilities["read_scope"] = scope.mode if scope is not None else "launch"
    unavailable = client.server.manager.project_registry_unavailable
    result = hello_result(
        hello.protocol_version,
        capabilities,
        unavailable.warning if unavailable is not None else None,
    )
    snapshot = client.server._home_approval.snapshot
    result.update(
        instance_id=client.server.instance_id,
        enforce_approvals=client.server._enforce_approvals,
        default_approval_mode=snapshot.effective_default,
        persistent_approval_grants_allowed=not client.server._enforce_approvals,
    )
    startup_notices = [
        *client.server._account_warnings,
        *filter(None, (missing_runtime_notice(), client.server._watch_notice)),
        *client.server.role_hosting.notices(),
    ]
    upgrade = storage_upgrade(client.server.manager.observed_storage_epoch)
    if client.web_identity is not None and FeatureDescriptor.WEB_IDENTITY_V1 in client.features:
        result["web_identity"] = client.web_identity.wire()
    if upgrade is not None:
        result["storage_upgrade"] = storage_upgrade_signal(upgrade)
        startup_notices.append(upgrade.notice())
    if startup_notices:
        notices = result.setdefault("notices", [])
        assert isinstance(notices, list)
        notices.extend(startup_notices)
    return result
