"""Closed request and external-message shapes shared by fleet send adapters."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Literal

from ..core.session import validate_session_id
from ..core.session_files import SessionError
from ..storage_format import ACCEPTED_KEY_SETS
from .presence import FleetAddress

FLEET_NOTIFICATION_KIND = "fleet_message"

MAX_TEXT_BYTES = 8192
MAX_CLAIM_BYTES = 192
_HEX_ID = re.compile(r"[0-9a-f]{32}")
_OPERATION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


class InvalidFleetSend(ValueError):
    code = "invalid_fleet_send"


class FleetIngress(StrEnum):
    """Set by an admitted server controller or explicit local TUI action, never by request JSON."""

    FLEET_CONTROLLER = "fleet_controller"
    LOCAL_TUI = "local_tui"


def _bounded_text(value: object, limit: int, field: str) -> None:
    if type(value) is str and len(value) <= limit and value.strip() and "\x00" not in value:
        try:
            if len(value.encode("utf-8")) <= limit:
                return
        except UnicodeEncodeError:
            pass
    raise InvalidFleetSend(f"invalid {field}")


def _claim(value: object) -> FleetAttributionClaim | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != ACCEPTED_KEY_SETS["fleet_attribution_claim"]:
        raise InvalidFleetSend("invalid on_behalf_of claim")
    return FleetAttributionClaim(value["label"])


_ADDRESS_FIELDS = frozenset({"machine_id", "session_id", "activation_id", "execution_epoch"})


def _validate_address(target: object) -> None:
    """A fleet address names one top-level root activation; child run ids contain ``:``."""
    if type(target) is not FleetAddress or any(
        type(value) is not str or _HEX_ID.fullmatch(value) is None
        for value in (target.machine_id, target.activation_id, target.execution_epoch)
    ):
        raise InvalidFleetSend("invalid fleet target")
    _bounded_text(target.session_id, 240, "session id")
    if ":" in target.session_id:
        raise InvalidFleetSend("invalid session id")
    try:
        validate_session_id(target.session_id)
    except SessionError:
        raise InvalidFleetSend("invalid session id") from None


def address_from_wire(value: object) -> FleetAddress:
    """The one decoder of the closed ``address`` object that ``fleet.list`` returns."""
    if not isinstance(value, Mapping) or set(value) != _ADDRESS_FIELDS:
        raise InvalidFleetSend("invalid fleet target fields")
    address = FleetAddress(**value)
    _validate_address(address)
    return address


@dataclass(frozen=True, slots=True)
class FleetAttributionClaim:
    """Self-reported attribution. It grants neither identity nor delegation."""

    label: str

    def __post_init__(self) -> None:
        _bounded_text(self.label, MAX_CLAIM_BYTES, "claim label")
        if not self.label.isprintable():
            raise InvalidFleetSend("invalid claim label")

    def to_wire(self) -> dict[str, str]:
        return {"label": self.label}


@dataclass(frozen=True, slots=True)
class FleetSendRequest:
    target: FleetAddress
    operation_id: str
    text: str
    on_behalf_of: FleetAttributionClaim | None = None

    def __post_init__(self) -> None:
        _validate_address(self.target)
        if type(self.operation_id) is not str or _OPERATION_ID.fullmatch(self.operation_id) is None:
            raise InvalidFleetSend("invalid operation id")
        _bounded_text(self.text, MAX_TEXT_BYTES, "text")
        if self.on_behalf_of is not None and type(self.on_behalf_of) is not FleetAttributionClaim:
            raise InvalidFleetSend("invalid on_behalf_of claim")

    @classmethod
    def from_wire(cls, value: object) -> FleetSendRequest:
        required = {"target", "operation_id", "text"}
        if not isinstance(value, Mapping) or not required <= value.keys() <= required | {"on_behalf_of"}:
            raise InvalidFleetSend("invalid fleet send fields")
        return cls(address_from_wire(value["target"]), value["operation_id"], value["text"], _claim(value.get("on_behalf_of")))


@dataclass(frozen=True, slots=True)
class FleetExternalMessage:
    """Fleet content always has external, information-only authority, including on replay."""

    ingress: FleetIngress
    text: str
    on_behalf_of: FleetAttributionClaim | None = None

    origin: ClassVar[Literal["fleet"]] = "fleet"
    author: ClassVar[Literal["external"]] = "external"
    authority: ClassVar[Literal["information"]] = "information"

    def __post_init__(self) -> None:
        if type(self.ingress) is not FleetIngress:
            raise InvalidFleetSend("invalid fleet ingress")
        _bounded_text(self.text, MAX_TEXT_BYTES, "text")
        if self.on_behalf_of is not None and type(self.on_behalf_of) is not FleetAttributionClaim:
            raise InvalidFleetSend("invalid on_behalf_of claim")

    def to_wire(self) -> dict[str, str | dict[str, str]]:
        value: dict[str, str | dict[str, str]] = {
            "origin": self.origin,
            "author": self.author,
            "authority": self.authority,
            "from": self.ingress.value,
            "text": self.text,
        }
        if self.on_behalf_of is not None:
            value["on_behalf_of"] = self.on_behalf_of.to_wire()
        return value

    @classmethod
    def from_wire(cls, value: object) -> FleetExternalMessage:
        """Decode a stored fleet envelope, not an ingress request. Never grant another authority."""
        accepted = ACCEPTED_KEY_SETS["fleet_message_envelope"]
        if not isinstance(value, Mapping) or not accepted - {"on_behalf_of"} <= value.keys() <= accepted:
            raise InvalidFleetSend("invalid fleet envelope fields")
        if (value["origin"], value["author"], value["authority"]) != (cls.origin, cls.author, cls.authority):
            raise InvalidFleetSend("invalid fleet envelope authority")
        try:
            ingress = FleetIngress(value["from"])
        except (TypeError, ValueError):
            raise InvalidFleetSend("invalid fleet ingress") from None
        return cls(ingress, value["text"], _claim(value.get("on_behalf_of")))


def fleet_notification_data(
    event_id: str, operation_id: str, message: FleetExternalMessage,
) -> dict[str, object]:
    return {
        "kind": FLEET_NOTIFICATION_KIND,
        "origin": "notification",
        "event_id": event_id,
        "operation_id": operation_id,
        "fleet": message.to_wire(),
    }


def validate_fleet_notification(data: Mapping[str, object]) -> None:
    if set(data) != ACCEPTED_KEY_SETS["fleet_notification"] or (
        data["kind"] != FLEET_NOTIFICATION_KIND or data["origin"] != "notification"
    ):
        raise InvalidFleetSend("invalid fleet notification fields")
    event = data["event_id"]
    operation = data["operation_id"]
    if type(event) is not str or not event.startswith("fleet:") or not _HEX_ID.fullmatch(event[6:]):
        raise InvalidFleetSend("invalid fleet event ID")
    if type(operation) is not str or not _OPERATION_ID.fullmatch(operation):
        raise InvalidFleetSend("invalid fleet operation ID")
    FleetExternalMessage.from_wire(data["fleet"])


def fleet_notification_fingerprint(data: Mapping[str, object]) -> bytes:
    encoded = json.dumps(dict(data), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).digest()
