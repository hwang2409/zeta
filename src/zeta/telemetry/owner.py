"""Closed typed ownership union and unified liveness for telemetry content capture."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..session_incarnation import SessionOwner

OWNER_SCOPES = frozenset({"session", "project", "proxy", "probe"})
_HEX32 = re.compile(r"[0-9a-f]{32}")
_REQUEST_ID = re.compile(r"[a-zA-Z0-9_-]{1,100}")


def _check_hex32(value: object, label: str) -> str:
    if not isinstance(value, str) or _HEX32.fullmatch(value) is None:
        raise ValueError(f"invalid {label}")
    return value


@dataclass(frozen=True, slots=True)
class ProjectOwner:
    """Stable pseudonymous project owner for automatic memory work without a session."""

    project_id: str
    incarnation_id: str

    def __post_init__(self) -> None:
        _check_hex32(self.project_id, "project_id")
        _check_hex32(self.incarnation_id, "incarnation_id")

    @classmethod
    def for_project(cls, raw_project_id: str) -> ProjectOwner:
        if not isinstance(raw_project_id, str) or not raw_project_id:
            raise ValueError("project id must be a non-empty string")
        digest = hashlib.sha256(f"zeta.project.v1:{raw_project_id}".encode()).hexdigest()
        return cls(digest[:32], digest[32:64])


@dataclass(frozen=True, slots=True)
class ProxyOwner:
    """Process-generation plus request-id owner for subscription proxy calls."""

    process_generation: str
    request_id: str

    def __post_init__(self) -> None:
        _check_hex32(self.process_generation, "process_generation")
        if not isinstance(self.request_id, str) or _REQUEST_ID.fullmatch(self.request_id) is None:
            raise ValueError("invalid proxy request_id")


@dataclass(frozen=True, slots=True)
class ProbeOwner:
    """Pseudonymous provider/account id plus process generation for readiness probes."""

    account_id: str
    process_generation: str

    def __post_init__(self) -> None:
        _check_hex32(self.account_id, "account_id")
        _check_hex32(self.process_generation, "process_generation")

    @classmethod
    def for_account(cls, provider: str, account_key: str, process_generation: str) -> ProbeOwner:
        if not isinstance(provider, str) or not provider or not isinstance(account_key, str) or not account_key:
            raise ValueError("probe provider and account key must be non-empty strings")
        digest = hashlib.sha256(f"zeta.probe.v1:{provider}:{account_key}".encode()).hexdigest()
        return cls(digest[:32], process_generation)


@dataclass(frozen=True, slots=True)
class HomeOwner:
    """Durable receiver home identity; legal only on the facts lane."""

    home_id: str

    def __post_init__(self) -> None:
        _check_hex32(self.home_id, "home_id")


type CaptureOwner = SessionOwner | ProjectOwner | ProxyOwner | ProbeOwner


def owner_scope(owner: CaptureOwner | HomeOwner) -> str:
    """Return the closed scope name for one typed capture owner."""
    if isinstance(owner, HomeOwner):
        return "home"
    if isinstance(owner, SessionOwner):
        return "session"
    if isinstance(owner, ProjectOwner):
        return "project"
    if isinstance(owner, ProxyOwner):
        return "proxy"
    if isinstance(owner, ProbeOwner):
        return "probe"
    raise TypeError(f"unsupported capture owner: {type(owner).__name__}")


def owner_storage_key(owner: CaptureOwner | HomeOwner) -> tuple[str, str]:
    """Return the collision-free storage/tag pair for ``owner``.

    ``SessionOwner.source_session_id`` forbids ``/``, so ``<scope>/<id>`` keys
    for non-session scopes can never collide with any session owner.
    """
    if isinstance(owner, HomeOwner):
        return (f"home/{owner.home_id}", owner.home_id)
    if isinstance(owner, SessionOwner):
        return (owner.source_session_id, owner.source_incarnation_id)
    if isinstance(owner, ProjectOwner):
        return (f"project/{owner.project_id}", owner.incarnation_id)
    if isinstance(owner, ProxyOwner):
        return (f"proxy/{owner.request_id}", owner.process_generation)
    if isinstance(owner, ProbeOwner):
        return (f"probe/{owner.account_id}", owner.process_generation)
    raise TypeError(f"unsupported capture owner: {type(owner).__name__}")


def owner_from_storage_key(id_key: str, incarnation_key: str) -> CaptureOwner:
    """Parse a stored ``(source_session_id, source_incarnation_id)`` pair into the closed union."""
    if not isinstance(id_key, str) or not isinstance(incarnation_key, str):
        raise TypeError("invalid owner storage key")
    if "/" not in id_key:
        return SessionOwner(id_key, incarnation_key)
    scope, ident = id_key.split("/", 1)
    if "/" in ident or not ident:
        raise ValueError("invalid scoped owner storage key")
    if scope == "project":
        return ProjectOwner(ident, incarnation_key)
    if scope == "proxy":
        return ProxyOwner(incarnation_key, ident)
    if scope == "probe":
        return ProbeOwner(ident, incarnation_key)
    raise ValueError(f"unsupported owner scope: {scope!r}")


def owner_to_wire(owner: CaptureOwner | HomeOwner) -> dict[str, str]:
    id_key, incarnation_key = owner_storage_key(owner)
    return {
        "owner_scope": owner_scope(owner),
        "source_session_id": id_key,
        "source_incarnation_id": incarnation_key,
    }


def owner_from_wire(raw: Mapping[str, object], *, allow_home: bool = False) -> CaptureOwner | HomeOwner:
    """Parse and strictly cross-check the wire owner fields in a capture HELLO frame."""
    scope = raw.get("owner_scope")
    id_key = raw.get("source_session_id")
    incarnation_key = raw.get("source_incarnation_id")
    if allow_home and scope == "home" and isinstance(incarnation_key, str) and id_key == f"home/{incarnation_key}":
        return HomeOwner(incarnation_key)
    if scope not in OWNER_SCOPES or not isinstance(id_key, str) or not isinstance(incarnation_key, str):
        raise ValueError("invalid wire capture owner")
    owner = owner_from_storage_key(id_key, incarnation_key)
    if owner_scope(owner) != scope:
        raise ValueError("wire owner_scope mismatch")
    return owner


def owner_liveness(owner: CaptureOwner, home: Path) -> str:
    """Unified owner liveness.

    Session incarnation/path liveness and deletion apply only to ``SessionOwner``.
    Non-session owners (``project``, ``proxy``, ``probe``) are live without a
    session directory and are bounded by the adaptive raw window and cap.
    """
    if isinstance(owner, SessionOwner):
        return owner.liveness(home)
    if isinstance(owner, (ProjectOwner, ProxyOwner, ProbeOwner)):
        return "live"
    raise TypeError(f"unsupported capture owner: {type(owner).__name__}")


__all__ = [
    "OWNER_SCOPES",
    "CaptureOwner",
    "HomeOwner",
    "ProbeOwner",
    "ProjectOwner",
    "ProxyOwner",
    "SessionOwner",
    "owner_from_storage_key",
    "owner_from_wire",
    "owner_liveness",
    "owner_scope",
    "owner_storage_key",
    "owner_to_wire",
]
