"""Observe only the branch selected by the approval owner."""

from ...telemetry.fact_versions import decision
from ...telemetry.facts import Decision, Kind, LinkFact, Result


def approval_fact(policy, trigger: str, value, call_id: str | None):
    recorder = policy.capture_recorder
    if recorder is not None:
        result = {'ask': Result.ASK_REQUIRED, 'allow': Result.AUTHORIZED, 'deny': Result.REFUSED}[value.value]
        link = LinkFact('tool', call_id) if call_id is not None else None
        decision(recorder, Kind.APPROVAL, Decision(trigger), link=link, result=result)
    return value
