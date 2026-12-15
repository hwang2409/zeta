"""Serve session-grant request validation and wire projection."""

from typing import Any

from ....core.approval import (
    ApprovalPolicy,
    PermissionSnapshot,
    SessionGrantChange,
    SessionGrantNotFound,
)
from ....core.permission_grants import permission_snapshot, revoke_session_grants
from ...protocol import ErrorDescriptor, ProtocolError

FEATURE = "session_grants"
READ = "session_grants"
REVOKE = "revoke_session_grants"


def require_feature(features: frozenset[str]) -> None:
    if FEATURE not in features:
        raise ProtocolError(
            ErrorDescriptor.METHOD_NOT_FOUND,
            "session grants require the negotiated session_grants feature",
        )


def read(
    policy: ApprovalPolicy | None, session_id: str | None, params: dict[str, Any]
) -> dict[str, object]:
    if params:
        raise ProtocolError(
            ErrorDescriptor.INVALID_SESSION_GRANTS_PARAMS,
            "session_grants takes no params",
        )
    if policy is None or session_id is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
    return snapshot_result(permission_snapshot(policy), session_id)


def revoke(
    policy: ApprovalPolicy | None,
    session_id: str | None,
    params: dict[str, Any],
) -> tuple[dict[str, object], SessionGrantChange]:
    if policy is None or session_id is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
    valid_grant = (
        set(params) == {"grant"}
        and isinstance(params.get("grant"), str)
        and bool(params["grant"])
    )
    valid_clear = set(params) == {"clear"} and params.get("clear") is True
    if not (valid_grant or valid_clear):
        raise ProtocolError(
            ErrorDescriptor.INVALID_SESSION_GRANTS_REVOKE,
            "invalid revoke_session_grants params",
        )
    try:
        change = (
            revoke_session_grants(policy, exact=params["grant"])
            if valid_grant
            else revoke_session_grants(policy, clear=True)
        )
    except SessionGrantNotFound as exc:
        raise ProtocolError(
            ErrorDescriptor.SESSION_GRANT_NOT_FOUND,
            "session grant not found",
            {"grant": exc.grant},
        ) from exc
    return {
        "removed": list(change.changed),
        "grants": snapshot_result(change.snapshot, session_id),
    }, change


def event_data(change: SessionGrantChange, session_id: str) -> dict[str, object]:
    return {
        "change": change.change,
        "changed": list(change.changed),
        "grants": snapshot_result(change.snapshot, session_id),
    }


def snapshot_result(snapshot: PermissionSnapshot, session_id: str) -> dict[str, object]:
    return {
        "session_id": session_id,
        "default": snapshot.default.value,
        "precedence": list(snapshot.precedence),
        "rules": {
            "deny": list(snapshot.deny),
            "ask": list(snapshot.ask),
            "allow": list(snapshot.allow),
        },
        "session_grants": list(snapshot.session_grants),
    }
