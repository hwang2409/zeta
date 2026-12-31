"""Explicit completion for opted-in background children."""

from __future__ import annotations

from typing import Any

from ...agent.explicit_finish import owned_work_descriptions
from ..registry import AbortSignal, ToolExecutionContext, ToolRegistry, text_block

_STATUSES = {"done", "blocked", "failed"}
_VERDICTS = {"pass", "fail", "inconclusive"}
_MAX_SUMMARY_CHARS = 8_000
_SUMMARY_TRUNCATION_PREFIX = "[summary truncated]\n\n"
# Refusals that end the run; no retry follows, so no draft is kept.
_ENDING_REFUSALS = {"child is canceled", "child is finishing"}


def register(registry: ToolRegistry, *, child_loop: Any = None) -> None:
    """Register the finish tool on one eligible child loop."""
    if child_loop is None:
        return

    bind_finish_checks(child_loop)
    registry.set_execution_guard(
        lambda _name: (
            "child is finishing"
            if child_loop._explicit_finish_report is not None
            else None
        )
    )

    # The last refused report, so a retry after reading the notice can omit it.
    draft: dict[str, object] = {}

    async def finish(
        bound_registry: ToolRegistry,
        arguments: dict[str, Any],
        _abort_signal: AbortSignal,
        _stream_publisher: object = None,
        execution_context: ToolExecutionContext | None = None,
    ) -> dict[str, object]:
        # The stored result is what the model sees for this id; accepting a
        # finish behind it would end the run under a result that says otherwise.
        if (
            execution_context is not None
            and bound_registry.session_store.tool_result(execution_context.tool_call.id) is not None
        ):
            return _error("finish refused; this tool call id already has a result")
        report = validated_report(arguments.get("status"), _report_fields(arguments, draft))
        if isinstance(report, str):
            return _error(report)
        if child_loop._explicit_finish_report is not None:
            return _error("child is finishing")
        owner = child_loop._child_run_owner
        refusal = await owner.accept_finish(report, return_unread_follow_ups=True)
        flow = child_loop.step_delivery
        if refusal is not None:
            if refusal in _ENDING_REFUSALS:
                return _error("finish refused; " + refusal)
            draft.clear()
            draft.update(report)
            if (
                "must be read" in refusal
                and flow is not None
                and (preview := flow.pending_preview())
            ):
                refusal += ":\n" + preview
            return _error(
                "finish refused; "
                + refusal
                + "\nyour report is kept; after this, call finish with an empty "
                "summary to send it unchanged"
            )
        accepted = owner.recovered_report()
        assert accepted is not None
        child_loop._explicit_finish_report = accepted
        if flow is not None:
            flow.finish_admitted()
        return {
            "content": [text_block("finish accepted; no more work or prose is needed")],
            "isError": False,
            "structuredContent": accepted,
        }

    registry.register_session_tool(
        "finish",
        finish,
        binding="loop",
        description=(
            "Call finish to end this run and report the contract result with status "
            "and summary; include verdict and head_sha when they apply. Summaries over "
            f"{_MAX_SUMMARY_CHARS} characters are trimmed. After a refused finish, "
            "an empty summary resends the refused report."
        ),
        parameters={
            "type": "object",
            "properties": {
                "status": {"enum": sorted(_STATUSES)},
                "summary": {"type": "string"},
                "head_sha": {"type": "string", "pattern": "^[0-9a-f]{7,64}$"},
                "verdict": {"enum": sorted(_VERDICTS)},
            },
            "required": ["status", "summary"],
            "additionalProperties": False,
        },
        requires_approval=False,
        parallel_safe=False,
    )


def bind_finish_checks(child_loop: Any) -> None:
    """Give the child's run owner the checks a finish report must pass."""
    child_loop._child_run_owner.bind_finish_checks(
        notification_pending=lambda: bool(
            child_loop.step_delivery
            and child_loop.step_delivery.has_pending_edge
        ),
        persisted_notification_ids=lambda: (
            child_loop.step_delivery.active_notification_ids
            if child_loop.step_delivery
            else frozenset()
        ),
        owned_work=lambda: owned_work_descriptions(child_loop),
        delivering_prompt_id=lambda: getattr(child_loop, "_delivering_prompt_id", None),
    )


def validated_report(status: object, fields: dict[str, Any]) -> dict[str, object] | str:
    """Return one finish report built from its fields, or the reason it is invalid."""
    if status not in _STATUSES:
        return "status must be done, blocked, or failed"
    summary = fields.get("summary")
    if type(summary) is not str:
        return "summary must be a nonempty string"
    summary = summary.strip()
    if not summary:
        return "summary must be a nonempty string"
    if len(summary) > _MAX_SUMMARY_CHARS:
        # Keep the notice visible even when a card or receipt previews the report.
        end = _MAX_SUMMARY_CHARS - len(_SUMMARY_TRUNCATION_PREFIX)
        summary = _SUMMARY_TRUNCATION_PREFIX + summary[:end].rstrip()
    head_sha = fields.get("head_sha")
    if head_sha is not None and (
        type(head_sha) is not str
        or not 7 <= len(head_sha) <= 64
        or any(char not in "0123456789abcdef" for char in head_sha)
    ):
        return "head_sha must be 7 to 64 lowercase hexadecimal characters"
    verdict = fields.get("verdict")
    if verdict is not None and verdict not in _VERDICTS:
        return "verdict must be pass, fail, or inconclusive"
    report: dict[str, object] = {"status": status, "summary": summary}
    if head_sha is not None:
        report["head_sha"] = head_sha
    if verdict is not None:
        report["verdict"] = verdict
    return report


async def submit_report(child_loop: Any, report: dict[str, object]) -> str | None:
    """Accept one report as the child's durable finish, or return why it was refused."""
    owner = child_loop._child_run_owner
    refusal = owner.owned_work_refusal()
    flow = child_loop.step_delivery
    if (
        refusal is None
        and flow is not None
        and (await flow.admit_terminal("finish")).pending
    ):
        refusal = "pending notification must be read first"
    if refusal is None:
        refusal = await owner.accept_finish(report)
    if refusal is None:
        child_loop._explicit_finish_report = report
    return refusal


def _report_fields(
    arguments: dict[str, Any], draft: dict[str, object]
) -> dict[str, object]:
    """Return the call's report fields, or the whole draft for an empty-summary resend."""
    if draft and arguments.get("summary") in (None, ""):
        return {
            **draft,
            **{k: arguments[k] for k in ("head_sha", "verdict") if k in arguments},
        }
    return arguments


def _error(message: str) -> dict[str, object]:
    return {
        "content": [text_block("finish error: " + message)],
        "isError": True,
        "structuredContent": None,
    }
