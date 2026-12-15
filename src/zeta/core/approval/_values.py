"""Approval decisions and permission snapshots shared by runtime surfaces."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from ...protocol.types import ToolResult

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


def _stricter_than_ask(decision: ApprovalDecision) -> ApprovalDecision:
    return ApprovalDecision.DENY if decision is ApprovalDecision.DENY else ApprovalDecision.ASK


def _decision(value: ApprovalDecision | str) -> ApprovalDecision:
    try:
        return ApprovalDecision(value)
    except ValueError as exc:
        raise ValueError(f"invalid approval decision: {value}") from exc


def _resolved_decision(value: str | None) -> ApprovalDecision | None:
    if value == ApprovalDecision.ALLOW.value:
        return ApprovalDecision.ALLOW
    if value == ApprovalDecision.DENY.value:
        return ApprovalDecision.DENY
    return None


def canceled_result(tool_call_id: str, text: str | None = None) -> ToolResult:
    return ToolResult(tool_call_id, text or "tool execution canceled", True, is_canceled=True)
