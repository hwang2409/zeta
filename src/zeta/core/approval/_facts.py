"""Observe only the branch selected by the approval owner."""

from ...telemetry.facts import (
    ApprovalBinding,
    ApprovalScope,
    Decision,
    DecisionFact,
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    Result,
)


def approval_fact(policy, trigger: str, value, call_id: str | None, *,
                  binding: str = 'none', scoped: bool = False):
    recorder = policy.capture_recorder
    if recorder is not None:
        result = {'ask': Result.ASK_REQUIRED, 'allow': Result.AUTHORIZED,
                  'deny': Result.REFUSED, None: Result.CANCELLED}[value.value if value is not None else None]
        try:
            binding_kind = ApprovalBinding(binding)
        except ValueError:
            binding_kind = ApprovalBinding.OTHER
        op = recorder.begin_operation(Operation(Kind.APPROVAL))
        if call_id is not None:
            op.link(LinkFact('tool', call_id))
        op.decision(DecisionFact(Decision(trigger), binding=binding_kind,
                                 scope=ApprovalScope.SCOPED if scoped else ApprovalScope.UNSCOPED))
        op.finish(OperationOutcome(Kind.APPROVAL, result))
    return value
