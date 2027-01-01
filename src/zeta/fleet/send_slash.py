"""Explicit local TUI ``/fleet send`` adapter over the shared fleet spool domain API."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from ..core.session import validate_session_id
from ..core.session_files import SessionError
from ..storage_format import StorageFeature, feature_enabled, storage_upgrade
from .presence import FleetPresenceError, fleet_root_lock, read_verified_presence_locked
from .provenance import FleetIngress, FleetSendRequest, InvalidFleetSend
from .spool import (
    FleetOperationConflict,
    FleetSpoolError,
    FleetSpoolFull,
    FleetTargetOffline,
    accept_fleet_send,
)

FLEET_SEND_USAGE = "usage: /fleet send <session-id>[@<activation-id>] <text>"
_HEX_32 = re.compile(r"[0-9a-f]{32}")


def run_fleet_send_slash(
    home: Path,
    rest: str,
    *,
    home_epoch: int | None = None,
) -> str:
    """Accept one local TUI fleet send into the target root's durable spool."""
    if home_epoch is not None and not feature_enabled(home_epoch, StorageFeature.FLEET_DELIVERY):
        upgrade = storage_upgrade(home_epoch)
        if upgrade is not None:
            return upgrade.notice()
        return "fleet send unavailable: home storage epoch is too old"

    target_token, sep, raw_text = rest.lstrip().partition(" ")
    text = raw_text.strip()
    if not target_token or not sep or not text:
        return FLEET_SEND_USAGE

    if "@" in target_token:
        session_id, _, activation_id = target_token.partition("@")
        if not activation_id or _HEX_32.fullmatch(activation_id) is None:
            return f"fleet send failed: invalid activation id; {FLEET_SEND_USAGE}"
    else:
        session_id, activation_id = target_token, None

    try:
        validate_session_id(session_id)
    except SessionError:
        return f"fleet send failed: invalid session id; {FLEET_SEND_USAGE}"

    try:
        with fleet_root_lock(home, session_id) as lock:
            root = read_verified_presence_locked(
                lock,
                expected_activation_id=activation_id,
            )
    except FleetPresenceError as exc:
        return f"fleet unavailable: {exc}"

    if root is None:
        return f"fleet send failed: target {session_id} is offline or activation does not match"

    try:
        request = FleetSendRequest(
            root.address,
            f"tui-{uuid.uuid4().hex}",
            text,
        )
    except InvalidFleetSend as exc:
        return f"fleet send failed: {exc}"

    try:
        receipt = accept_fleet_send(home, request, ingress=FleetIngress.LOCAL_TUI)
    except FleetTargetOffline:
        return f"fleet send failed: target {session_id} is offline or activation does not match"
    except FleetOperationConflict as exc:
        return f"fleet send failed: {exc}"
    except FleetSpoolFull:
        return "fleet send failed: fleet spool capacity reached"
    except FleetSpoolError as exc:
        return f"fleet unavailable: {exc}"

    return (
        f"fleet: accepted send to {receipt.target.session_id} "
        f"activation={receipt.target.activation_id[:12]} event={receipt.event_id}"
    )


__all__ = ["FLEET_SEND_USAGE", "run_fleet_send_slash"]
