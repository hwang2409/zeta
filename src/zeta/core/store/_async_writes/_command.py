"""Shared mutation command and reconciliation facts."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ...checkpoints.mutation import MutationCancellationPolicy

if TYPE_CHECKING:
    from .._store import ConversationStore


_PATCH_FIELDS = (
    "cwd",
    "bash_cwd",
    "_todo_items",
    "_todo_dismissed",
    "_delivery_fold",
    "_task_notification_ids",
    "_sent_message_receipts",
    "_client_deliveries",
    "_client_delivery_outcomes",
    "_agent_counter",
    "_agent_parent",
    "_agent_canceled",
    "_agent_lifecycle",
)


def _snapshot_patch_fields(
    store: ConversationStore, fields: tuple[str, ...]
) -> dict[str, object]:
    return {field: copy.copy(getattr(store, field)) for field in fields}


@dataclass(frozen=True, slots=True, kw_only=True)
class _StoreMutationCommand:
    """Shared reconciliation facts; each subclass fixes one storage operation."""

    baseline_count: int | None = None
    baseline_digest: bytes | None = None
    baseline_patch: Mapping[str, object] | None = None
    cancellation_policy: ClassVar[MutationCancellationPolicy] = (
        MutationCancellationPolicy.FINALIZE_ONCE_SUBMITTED
    )
    patch_fields: ClassVar[tuple[str, ...]] = _PATCH_FIELDS
    accept_external_generation: bool = False
    # The caller delivers a deferred cancel itself, after its committed follow-up.
    return_committed_on_cancel: bool = False

    def apply(self, store: Any) -> Any:
        raise NotImplementedError

    def after_persisted(self, result: object) -> None:
        pass
