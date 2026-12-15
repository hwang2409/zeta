"""Approval decisions and permission snapshots shared by runtime surfaces."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

ApprovalOrigin = Literal["automatic", "user"]


class ApprovalDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass(frozen=True, slots=True)
class PermissionSnapshot:
    default: ApprovalDecision
    precedence: tuple[str, ...]
    deny: tuple[str, ...]
    ask: tuple[str, ...]
    allow: tuple[str, ...]
    session_grants: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionGrantChange:
    change: Literal["grant", "revoke", "clear", "reset"]
    changed: tuple[str, ...]
    snapshot: PermissionSnapshot

class SessionGrantNotFound(ValueError):
    """The exact displayed session grant is no longer active."""

    def __init__(self, grant: str) -> None:
        super().__init__(grant)
        self.grant = grant
