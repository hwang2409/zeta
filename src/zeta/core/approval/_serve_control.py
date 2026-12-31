"""Serve-side controls that an approval policy calls once serve binds them."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..store import ConversationStore
    from . import ApprovalRequest


class ServeApprovalControl(Protocol):
    def request_approval_abort_gate(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[dict[str, str] | None]: ...

    def register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        child_instance_id: str,
    ) -> None: ...

    def cleanup_delegated(
        self, child_instance_id: str
    ) -> Awaitable[object] | None: ...

    def request_rule_allow(self, request_id: str) -> Awaitable[dict[str, str] | None]: ...
