"""One durable session_tree_budget_set transaction, run under the root budget lock."""

from __future__ import annotations

from typing import Any

from ..session_files import SessionError
from ._legacy import _WindowLedger
from ._receipts import (
    MAX_SESSION_TREE_BUDGET_OPERATIONS,
    BudgetOperationIdentity,
    complete_receipt,
    count_and_validate_operations,
    pending_receipt,
    publish_and_verify_receipt,
    read_receipt_if_present,
)
from ._v4 import _V4Ledger, validate_committed_result

_RECEIPT_ERRORS = (OSError, SessionError, ValueError, RecursionError)


def apply_set_config(
    owner: Any, epoch: int, fd: int, box: Any, identity: BudgetOperationIdentity, request: Any,
) -> tuple[Any, tuple[dict[str, Any], ...]]:
    """Apply or resume one set; return its result and the published outbox.

    A v1/v2 ledger becomes version 4 only here, including the exact retry
    that resumes a pending receipt. Leases issued before that keep settling
    through the migrated generation (see ``_V4Ledger.settle``).
    """
    from . import (
        _MAX_BYTES,
        BudgetConflict,
        BudgetError,
        BudgetLedgerFullConflict,
        BudgetLimits,
        BudgetMutationResult,
        BudgetNotConfiguredError,
        BudgetOperationConflictError,
        BudgetOperationLimitError,
        _is_resident,
        resident_config_allowed,
    )

    root = owner.root_session_id
    owner._require_mutation(epoch)
    if box.ledger is None:
        raise BudgetNotConfiguredError("session tree budget is not configured")
    resident_body = request is not None and request.assignment_limit is not None
    ledger: Any
    if _is_resident(box.ledger):
        # A resident root changes ceilings in place and never leaves version 3.
        if not resident_body:
            raise BudgetConflict(BudgetLimits.from_counters(box.ledger.snapshot().limits))
        if not resident_config_allowed(request.limits, request.window, request.assignment_limit):
            raise BudgetError("invalid resident session tree budget configuration")
        owner._require_resident_ceilings(epoch)
        ledger = box.ledger
    elif resident_body:
        # Only the idle-guarded create path makes a root resident.
        snap = owner._snapshot_for(box.ledger)
        raise BudgetConflict(
            None if snap is None else BudgetLimits.from_counters(snap.limits), window_conflict=True,
        )
    else:
        ledger = box.ledger if isinstance(box.ledger, _V4Ledger) else _V4Ledger.from_legacy(box.ledger, owner._utc_now())
    try:
        existing = read_receipt_if_present(fd, identity.operation_digest, root, validate_committed_result)
    except _RECEIPT_ERRORS as exc:
        raise BudgetError("invalid session tree budget operation receipt") from exc

    resumed = existing is not None
    if existing is not None:
        receipt, _raw = existing
        if receipt["request_identity_digest"] != identity.request_identity_digest:
            raise BudgetOperationConflictError("session tree budget operation request differs")
        if receipt["state"] == "complete":
            return BudgetMutationResult.from_committed(receipt["committed"], duplicate=True, committed=False), ()
        if ledger.last_mutation is not None and ledger.last_mutation["operation_digest"] == identity.operation_digest:
            raise BudgetError("pending receipt conflicts with committed ledger marker")
    else:
        try:
            count = count_and_validate_operations(fd, root, validate_committed_result)
        except _RECEIPT_ERRORS as exc:
            raise BudgetError("invalid session tree budget operations directory") from exc
        if count >= MAX_SESSION_TREE_BUDGET_OPERATIONS:
            raise BudgetOperationLimitError("session tree budget operation limit reached")

    if isinstance(ledger, _WindowLedger):
        prior = BudgetLimits.from_counters(ledger.snapshot().limits)
        committed = ledger.apply_resident_config(
            request, identity.operation_digest, identity.request_identity_digest, owner._utc_now(),
        )
        # a version-3 root keeps its reservations; refuse before writing any receipt or ledger
        raw, projected = ledger.encode_checked()
        if max(len(raw), projected) > _MAX_BYTES:
            raise BudgetLedgerFullConflict(prior)
    else:
        committed = ledger.apply_config(
            request, identity.operation_digest, identity.request_identity_digest, owner._utc_now(),
        )
        ledger.encode()  # enforce 1 MiB cap before writing any receipt or ledger
    if not resumed:
        try:
            publish_and_verify_receipt(fd, pending_receipt(identity), root, validate_committed_result, create_dir=True)
        except _RECEIPT_ERRORS as exc:
            raise BudgetError("failed to publish session tree budget pending receipt") from exc
        owner._after_pending_receipt_published()
    owner._publish(fd, ledger)
    ledger.dirty = False
    box.ledger = ledger
    outbox = owner._outbox_for(ledger)
    owner._after_ledger_published()
    try:
        publish_and_verify_receipt(
            fd,
            complete_receipt(identity.operation_digest, identity.request_identity_digest, committed),
            root,
            validate_committed_result,
            create_dir=False,
        )
    except _RECEIPT_ERRORS as exc:
        raise BudgetError("failed to finalize session tree budget operation receipt") from exc
    return BudgetMutationResult.from_committed(committed, duplicate=resumed, committed=True), outbox
