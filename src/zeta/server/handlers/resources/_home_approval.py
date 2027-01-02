"""Serialize serve home-settings I/O through the approval snapshot commit."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ....config.settings import resolve_approval_default

if TYPE_CHECKING:
    from ...connections import ConnectionRegistry


@dataclass(frozen=True)
class _ApprovalSnapshot:
    revision: str
    home_yolo: bool | None
    default: str
    effective_default: str


class HomeApproval:
    """One coordinator per server; initialize its snapshot before listening."""

    def __init__(self, cli_yolo: bool | None, enforce_approvals: bool) -> None:
        self._cli_yolo = cli_yolo
        self._enforce_approvals = enforce_approvals
        self._lock = asyncio.Lock()
        self.snapshot: _ApprovalSnapshot

    async def commit(
        self, connections: ConnectionRegistry, call: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Serialize owner work through the on-loop approval commit, even when canceled."""
        async with self._lock:
            async def commit() -> dict[str, Any]:
                result = await connections.run_blocking(call)
                if result.get("settings_malformed"):
                    result["settings"]["approval"]["effective_default"] = "unknown"
                    return result
                home_yolo = result["home_yolo"]
                snapshot = _ApprovalSnapshot(
                    revision=result["revision"], home_yolo=home_yolo,
                    default=result["settings"]["approval"]["default"],
                    effective_default=resolve_approval_default(home_yolo, self._cli_yolo, self._enforce_approvals),
                )
                self.snapshot = snapshot
                approval: dict[str, Any] = {
                    "default": snapshot.default, "effective_default": snapshot.effective_default,
                }
                if "rules" in result["settings"]["approval"]:
                    approval["rules"] = result["settings"]["approval"]["rules"]
                result["settings"]["approval"] = approval
                return result

            work = asyncio.create_task(commit())
            canceled = None
            while not work.done():
                try:
                    await asyncio.shield(work)
                except asyncio.CancelledError as exc:
                    if canceled is None:
                        canceled = exc
                except Exception:  # noqa: BLE001 - re-raised by work.result() unless canceled
                    break  # Retrieve the exception even if cancellation takes precedence.
            if canceled is not None:
                if not work.cancelled():
                    work.exception()
                raise canceled
            return work.result()
