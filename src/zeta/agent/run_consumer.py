"""Follow-up and idle lifecycle for one background child run."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from ..core.checkpoints import ConversationEntry, _now
from ..core.store import (
    ConversationStore,
)
from ..core.store._async_writes import _ChildActivityCommand
from ..core.store._rows import MessageFacts
from ..protocol.types import (
    MessageOrigin,
    StreamEvent,
    StreamEventType,
    harness_notice,
)
from ..tools.agent import agent_stats
from ..watch.ledger import WATCH_RETRY_HINTS
from .conversation_channel import child_stalled_prefix
from .explicit_finish import (
    IdleNudgeLifecycle,
    _wait_for_idle_wake,
    kill_tasks_after_deadline,
    owned_work_descriptions,
)
from .finish_gate import FinishGateState, hold_back_pending
from .receipt import (
    MAX_AGENT_RESULT_BYTES,
    TerminalState,
    _without_agent_receipt_suffix,
    build_agent_receipt,
)

if TYPE_CHECKING:
    from ..runtime.loop import AgentLoop
    from .pending_delivery import StepDeliveryFlow

_LOGGER = logging.getLogger(__name__)


_IMMEDIATE_FINISH_REMINDER = (
    "you ended your turn without calling `finish`. call `finish` now with your report, "
    "or continue the work. if your contract says to wait for your parent, hand in your "
    "current result or question with `ask_parent` and end your turn."
)
_IDLE_NUDGE_PROMPT = (
    "you have been idle for 10 minutes. call `finish` if the contract is complete, "
    "or continue the work."
)
# An external child has no zeta tools; it reports with a closing zeta-report block.
_EXTERNAL_FINISH_REMINDER = (
    "you ended your turn without a valid `zeta-report` block. if the task is done, end your "
    "reply with the report block from your instructions; otherwise continue the work, or ask "
    "your parent with a `QUESTION:` reply."
)
_EXTERNAL_IDLE_NUDGE_PROMPT = (
    "you have been idle for 10 minutes. end your reply with the `zeta-report` block if the "
    "task is complete, or continue the work."
)


class _NoTurnBackoff:
    """Bound a consumer that keeps starting runs that make no child turn.

    Two passes in a row may run without a new turn; after that each redelivery
    first waits, starting at 1 s and doubling up to 60 s. A new turn resets it.
    """

    IMMEDIATE_PASSES = 2
    FIRST_DELAY = 1.0
    MAX_DELAY = 60.0

    def __init__(
        self,
        turns: Callable[[], int],
        wait: Callable[[float], Awaitable[object]] | None = None,
    ) -> None:
        self._turns = turns
        self._wait = wait
        self._streak = 0
        self._delay = self.FIRST_DELAY

    async def consume(
        self, consume_child: Callable[..., Awaitable[dict[str, object]]], *args: Any, **kwargs: Any
    ) -> dict[str, object]:
        before = self._turns()
        result = await consume_child(*args, **kwargs)
        if self._turns() > before:
            self._streak = 0
            self._delay = self.FIRST_DELAY
        else:
            self._streak += 1
            if self._streak == self.IMMEDIATE_PASSES:
                _LOGGER.warning(
                    "child consumer ran %d passes without a new turn; redelivery now backs off",
                    self._streak,
                )
        return result

    async def before_redelivery(self) -> None:
        if self._streak < self.IMMEDIATE_PASSES:
            return
        await (self._wait or asyncio.sleep)(self._delay)
        self._delay = min(self._delay * 2, self.MAX_DELAY)


def _turn_limit_not_delivered(limit: int) -> str:
    return (
        f"child turn limit reached ({limit} model completions); input not delivered: "
        "the child ended without reading it."
    )


async def _transition_running(child_loop: AgentLoop, child_store: ConversationStore) -> None:
    if (getattr(getattr(child_loop, "_child_run_owner", None), "recoverable", False)
        or (child_store.agent_lifecycle() or {}).get("state") == "parked"):
        await child_store._commit_storage_command(_ChildActivityCommand(state="running"))
    elif getattr(child_loop, "explicit_finish", False):
        child_store.update_agent_lifecycle(
            state="running",
            current_step="running follow-up",
        )


def _turn_called_ask_parent(child_store: ConversationStore) -> bool:
    """Whether the child's messages since its last user message include an ask_parent call."""
    # shortcut: a notification delivered after the call (a user message) hides it; the child then gets one reminder.
    for ref in reversed(child_store.branch_refs()):
        if ref.type != "message" or not isinstance(ref.facts, MessageFacts):
            continue
        if ref.facts.is_user:
            return False
        message = child_store.entry(ref).data["message"]
        if any(
            block.get("type") == "tool_use"
            and (block.get("tool_call") or {}).get("name") == "ask_parent"
            for block in message.get("content", ())
        ):
            return True
    return False


def _transition_idle(child_store: ConversationStore) -> None:
    child_store.update_agent_lifecycle(
        state="idle",
        current_step="idle, waiting for follow-up",
        idle_since=_now(),
    )


def _fold_text(folded: tuple[ConversationEntry, ...]) -> tuple[str, str]:
    """Build the fold head and the tail trailer for folded completion reports.

    The head carries each report; the trailer names where the full text lives.
    The caller puts the head at the start of the first receipt component and the
    trailer at the end of the child's own text, so receipt tail-truncation cuts
    the folded reports before any byte of the child's own report (see receipt.py).
    """

    head = "sub-agent reports received after this agent finished:\n" + "\n\n".join(
        f"[{entry.data['description']}]\n{entry.data['text']}" for entry in folded
    )
    paths = [entry.data["child_session_path"] for entry in folded]
    extra = len(paths) - 3
    trailer = (
        f"\n[{len(folded)} sub-agent report(s) folded above; "
        f"full text: {', '.join(paths[:3])}"
        + (f" (+{extra} more)" if extra > 0 else "")
        + "]"
    )
    return head, trailer


def _finalize_result(
    result: dict[str, object],
    *,
    segment_reports: list[str],
    receipt_components: dict[str, str] | None,
    delivered_follow_up: bool,
    child_store: ConversationStore,
    child_turns: object,
    tool_call_id: str,
    max_receipt_bytes: int,
    folded: tuple[ConversationEntry, ...] = (),
) -> dict[str, object]:
    if isinstance(result.get("explicitFinishReport"), dict):
        return result
    failed = bool(result.get("isError"))
    if not failed and segment_reports and receipt_components is not None:
        receipt_components["report"] = segment_reports[
            -2 if len(segment_reports) > 1 else -1
        ]
        if len(segment_reports) > 1:
            receipt_components["reply"] = segment_reports[-1]
    state: TerminalState = "failed" if failed else "completed"
    raw_text = ""
    content = result.get("content")
    if isinstance(content, list) and content and isinstance(content[0], dict):
        raw_text = str(content[0].get("text", ""))
    if not failed and not segment_reports and raw_text:
        segment_reports.append(_without_agent_receipt_suffix(raw_text))
    report = (
        segment_reports[-2 if len(segment_reports) > 1 else -1]
        if not failed
        and receipt_components is not None
        and segment_reports
        and (len(segment_reports) > 1 or delivered_follow_up)
        else ""
    )
    reply = (
        segment_reports[-1]
        if not failed and len(segment_reports) > 1
        else raw_text
    )
    # Failed runs show the terminal text, not earlier reports or folded notices.
    if folded and not failed:
        head, trailer = _fold_text(folded)
        reply = f"{reply}{trailer}" if reply else trailer
        if report:
            report = f"{head}\n\n{report}"
        else:
            reply = f"{head}\n\n{reply}"
    return build_agent_receipt(
        state,
        reply,
        agent_stats(
            child_store.agent_lifecycle(),
            status=state,
            turns_used=child_turns() if callable(child_turns) else 0,
        ),
        structured_content=(
            dict(result["structuredContent"])
            if isinstance(result.get("structuredContent"), dict)
            else None
        ),
        tool_call_id=tool_call_id,
        max_bytes=max_receipt_bytes,
        report=report,
        reply=reply,
    )


async def consume_run(
    consume_child: Callable[..., Awaitable[dict[str, object]]],
    child_loop: AgentLoop,
    prompt: str,
    *,
    child_store: ConversationStore,
    tool_call_id: str = "",
    resumed_idle: bool = False,
    max_receipt_bytes: int = MAX_AGENT_RESULT_BYTES,
    receipt_components: dict[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, object]:
    """Consume a run until it has nothing left to do and nothing queued.

    The resident delivery flow inserts a running child's follow-up after its
    current tool call and before its next model call. An idle child receives the
    follow-up when this consumer starts its next turn.
    """

    finish_lifecycle = kwargs.get("finish_lifecycle")
    child_turns = kwargs.get("child_turns")
    final_finish_lifecycle = finish_lifecycle
    first_turn_notice = kwargs.pop("harness_notice_message", None)
    idle_clock = kwargs.pop("idle_clock", None) or asyncio.get_running_loop().time
    idle_wait = kwargs.pop("idle_wait", None) or _wait_for_idle_wake
    idle_lifecycle = IdleNudgeLifecycle(
        clock=idle_clock,
        wait=idle_wait,
        nudge_seconds=kwargs.pop("idle_nudge_seconds", None),
    )
    no_turn_wait = kwargs.pop("no_turn_wait", None)
    backoff = (
        _NoTurnBackoff(child_turns, no_turn_wait) if callable(child_turns) else None
    )
    if backoff is not None:
        consume_child = partial(backoff.consume, consume_child)

    def keep_lifecycle_running(state: str, text: str) -> dict[str, object]:
        if not callable(child_turns):
            return {}
        idle = state == "idle"
        if idle:
            _transition_idle(child_store)
        return agent_stats(
            child_store.agent_lifecycle(),
            status="idle" if idle else "running",
            turns_used=child_turns(),
        )

    external = kwargs.get("_external_turn") is not None
    finish_reminder = _EXTERNAL_FINISH_REMINDER if external else _IMMEDIATE_FINISH_REMINDER
    idle_nudge = _EXTERNAL_IDLE_NUDGE_PROMPT if external else _IDLE_NUDGE_PROMPT
    if callable(finish_lifecycle):
        kwargs["finish_lifecycle"] = keep_lifecycle_running
    result: dict[str, object] | None = None
    terminal_result: dict[str, object] | None = None
    delivered_follow_up = False
    segment_reports: list[str] = []
    folded: tuple[ConversationEntry, ...] = ()
    ordinary_idle_presented = False
    kwargs["record_report"] = segment_reports.append
    kwargs["child_store"] = child_store
    kwargs.setdefault("background", True)
    kwargs.setdefault("finish_gate_state", FinishGateState())

    safety_task: asyncio.Task[None] | None = None
    owner = getattr(child_loop, "_child_run_owner", None)
    control = getattr(child_loop, "child_turn_control", None)

    def held_at_limit() -> bool:
        return bool(control is not None and control.exhausted and owner is not None and owner.settlement_due())

    def start_task_deadline() -> None:
        nonlocal safety_task
        if safety_task is None or safety_task.done():
            safety_task = asyncio.create_task(kill_tasks_after_deadline(
                child_loop.tool_registry.background_tasks,
                child_loop._background_owner.finish_gate_task_timeout,
            ))

    async def park_until_input(flow: StepDeliveryFlow) -> None:
        # The channel has been registered since activation. Its event is latched;
        # never clear it between the source snapshot and the durable park commit.
        # Park lasts only while owned work runs: once the last source is gone
        # without input, return so the ordinary no-work idle path runs.
        channel = child_loop._background_owner.conversation_channel
        instance_id = child_loop.agent_instance_id
        while not flow.has_pending_edge:
            count = len(owned_work_descriptions(child_loop, wake_sources_only=True))
            state = child_store.agent_lifecycle() or {}
            if not count:
                if state.get("state") == "parked":
                    await child_store._commit_storage_command(_ChildActivityCommand(state="idle"))
                return
            if state.get("state") != "parked" or state.get("parked_count") != count:
                await child_store._commit_storage_command(
                    _ChildActivityCommand(state="parked", parked_count=count)
                )
            if any(task.running for task in child_loop.tool_registry.background_tasks.snapshot()):
                start_task_deadline()
            if not flow.has_pending_edge:
                await idle_wait(lambda: channel.wait(instance_id), None)

    async def wait_for_answers(*, settlement: bool = False):
        assert owner is not None
        text = "waiting for parent's answer"
        await child_store._commit_storage_command(_ChildActivityCommand(state="idle", current_step=text))
        channel = child_loop._background_owner.conversation_channel

        def show_idle() -> None:
            child_loop._publish_background_event(StreamEvent(
                StreamEventType.AGENT_NOTIFICATION,
                data=owner.lifecycle_notice({
                    "origin": "notification", "kind": "child_idle", "status": "child_idle",
                    "child_instance_id": owner.run_id, "child_session_path": str(child_store.session_dir),
                    "description": child_loop._background_owner.description(owner.run_id),
                    "text": text, "display_only": True,
                }),
            ))

        flow = await child_loop._ensure_step_delivery()
        show_idle()
        while channel.has_pending_question(owner.run_id) and (
            settlement or external or not flow.has_pending_edge
        ):
            action = await idle_lifecycle.wait_for_idle_action(
                lambda: channel.wait(owner.run_id), owner, display_only=True,
            )
            if action == "nudge" and channel.has_pending_question(owner.run_id):
                show_idle()
        owner.finish_waits_for_answer = False
        if not settlement:
            await _transition_running(child_loop, child_store)
            return await consume_child(
                child_loop, "", origin=MessageOrigin.NOTIFICATION, notification_turn=True, **kwargs,
            )
        assert control is not None
        if not await owner.reserve_question_settlement(control.used + 1):
            # Suspension or cancellation won before admission. The owner will settle the run.
            raise asyncio.CancelledError
        control.admit_settlement()
        flow.question_settlement = True
        try:
            await _transition_running(child_loop, child_store)
            return await consume_child(
                child_loop, "", origin=MessageOrigin.HARNESS_NUDGE,
                harness_notice_message=harness_notice(
                    "parent answer", "Use the parent answer to settle the existing work and call finish. Do not start new work.",
                    event="child_question_settlement",
                ), **kwargs,
            )
        finally:
            flow.question_settlement = False
            owner.question_settlement = False

    try:
        if held_at_limit():
            result = await wait_for_answers(settlement=True)
        elif resumed_idle and owner is not None and owner.pending_questions():
            result = await wait_for_answers()
        elif resumed_idle:
            flow = await child_loop._ensure_step_delivery()
            if (child_store.agent_lifecycle() or {}).get("state") == "parked":
                await park_until_input(flow)
            while not flow.has_pending_edge:
                await child_loop._background_owner.conversation_channel.wait(child_loop.agent_instance_id)
            await _transition_running(child_loop, child_store)
            result = await consume_child(
                child_loop, "", origin=MessageOrigin.NOTIFICATION, notification_turn=True, **kwargs,
            )
        else:
            result = await consume_child(
                child_loop, prompt, origin=MessageOrigin.AGENT_PROMPT,
                harness_notice_message=first_turn_notice, **kwargs,
            )
        while not result.get("isError"):
            if held_at_limit():
                result = await wait_for_answers(settlement=True)
                continue
            # Without a settlement (handled above), an answer needs a normal turn.
            # At the limit, keep the runner's turn-limit result instead of waiting.
            if (
                owner is not None
                and owner.finish_waits_for_answer
                and (control is None or not control.exhausted)
            ):
                result = await wait_for_answers()
                continue
            structured = result.get("structuredContent")
            recoverable_error = (
                structured.get("recoverable_error")
                if isinstance(structured, dict)
                else None
            )
            idle = (
                getattr(child_loop, "explicit_finish", False)
                and isinstance(structured, dict)
                and structured.get("status") == "running"
            )
            flow = await child_loop._ensure_step_delivery()
            running_tasks = any(
                task.running
                for task in child_loop.tool_registry.background_tasks.snapshot()
            )
            finish_gate_state = kwargs["finish_gate_state"]
            settled = (
                await flow.settle_terminal()
                if isinstance(finish_gate_state, FinishGateState)
                and finish_gate_state.terminal_admitted
                else None
            )
            # A terminal run delivers only a non-suppressed prompt; every other
            # staged input was classified, acked or kept by settle_terminal. A
            # non-terminal run delivers any pending edge as before.
            deliver = (
                settled.prompt_pending if settled is not None else flow.has_pending_edge
            )
            if control is not None and control.exhausted:
                # Not held for a parent answer (checked above), so no completion
                # is left: pending input can never be delivered. Say so and end.
                if deliver:
                    await hold_back_pending(
                        child_loop,
                        flow,
                        flow.pending_ids(),
                        _turn_limit_not_delivered(control.limit),
                    )
                if settled is None and (await flow.admit_terminal("segment_end")).pending:
                    continue
                folded = settled.folded if settled is not None else ()
                break
            if deliver:
                if backoff is not None:
                    await backoff.before_redelivery()
                delivered_follow_up = delivered_follow_up or flow.has_prompt_edge
                flow.reset_stalled_episode()
                ordinary_idle_presented = False
                idle_lifecycle.reset_idle_period()
                await _transition_running(child_loop, child_store)
                result = await consume_child(
                    child_loop,
                    "",
                    origin=MessageOrigin.NOTIFICATION,
                    notification_turn=True,
                    **kwargs,
                )
                continue
            recovery_code = recoverable_error.get("code") if isinstance(recoverable_error, dict) else None
            if settled is None and (recovery_code in WATCH_RETRY_HINTS or recovery_code in {
                "watch_delivery_interrupted", "watch_access_refused",
            }):
                await child_store._commit_storage_command(_ChildActivityCommand(state="idle"))
                channel = child_loop._background_owner.conversation_channel
                if running_tasks:
                    start_task_deadline()
                while not flow.has_pending_edge:
                    await idle_wait(partial(channel.wait, child_loop.agent_instance_id), None)
                continue
            if (
                idle and settled is None and child_store.child_park_enabled
                and owner is not None and owned_work_descriptions(child_loop, wake_sources_only=True)
                and not owner.quiescing and not owner.pending_questions()
            ):
                await park_until_input(flow)
                continue
            if idle:
                content = result.get("content")
                ended_with_text = (
                    isinstance(content, list)
                    and bool(content)
                    and isinstance(content[0], dict)
                    and bool(str(content[0].get("text", "")).strip())
                )
                # The reminder turn runs before the idle notice, so the parent
                # is told only once the child is really idle, with its last text.
                # A child that just handed in through ask_parent is waiting on its
                # parent, so it is not reminded.
                if (
                    ended_with_text
                    and not isinstance(recoverable_error, dict)
                    and not _turn_called_ask_parent(child_store)
                    and await idle_lifecycle.reserve_immediate_reminder(
                        child_loop._child_run_owner
                    )
                ):
                    await _transition_running(child_loop, child_store)
                    result = await consume_child(
                        child_loop,
                        finish_reminder,
                        origin=MessageOrigin.HARNESS_NUDGE,
                        harness_notice_message=harness_notice(
                            "finish reminder",
                            finish_reminder,
                            event="agent_finish_reminder",
                        ),
                        **kwargs,
                    )
                    continue
                if getattr(getattr(child_loop, "_child_run_owner", None), "recoverable", False):
                    await child_store._commit_storage_command(_ChildActivityCommand(state="idle"))
                else:
                    _transition_idle(child_store)
                text = "child is idle"
                if (
                    isinstance(content, list)
                    and content
                    and isinstance(content[0], dict)
                    and isinstance(content[0].get("text"), str)
                ):
                    text = content[0]["text"] or text
                metadata = kwargs.get("explicit_finish_metadata")
                child_path = kwargs.get("child_path")
                finish_gate_state = kwargs["finish_gate_state"]
                if (
                    isinstance(metadata, dict)
                    and isinstance(child_path, str)
                    and isinstance(finish_gate_state, FinishGateState)
                ):

                    stalled_id = str(metadata["child_instance_id"])

                    def can_wake_again(finish_gate_state=finish_gate_state):
                        return finish_gate_state.can_wake_again(child_loop)

                    def mark_stalled(stalled_id=stalled_id, can_wake_again=can_wake_again):
                        # marked before the notice commits: the parent may run on it at once
                        child_loop._background_owner.mark_stalled(stalled_id, can_wake_again)

                    async def publish_stalled(
                        metadata=metadata, child_path=child_path, text=text,
                        stalled_id=stalled_id, mark_stalled=mark_stalled,
                    ):
                        mark_stalled()
                        return await child_loop._background_owner.conversation_channel.publish_idle(
                            child_instance_id=stalled_id,
                            child_session_path=child_path,
                            description=str(metadata["description"]),
                            text=text,
                            prefix=child_stalled_prefix(stalled_id),
                            category="scheduler_stall",
                        )

                    stalled_result = await flow.publish_stalled(
                        can_wake_again, publish_stalled,
                    )
                    if stalled_result == "already_published":
                        mark_stalled()
                    if stalled_result == "suppressed" and not ordinary_idle_presented:
                        await child_loop._background_owner.conversation_channel.publish_idle(
                            child_instance_id=stalled_id,
                            child_session_path=child_path,
                            description=str(metadata["description"]),
                            text=text,
                            category="idle",
                            priority=False,
                        )
                        ordinary_idle_presented = True
                if running_tasks:
                    start_task_deadline()
                try:
                    action = await idle_lifecycle.wait_for_idle_action(
                        lambda: child_loop._background_owner.conversation_channel.wait(
                            child_loop.agent_instance_id
                        ),
                        child_loop._child_run_owner,
                    )
                finally:
                    child_loop._background_owner.clear_stalled(
                        str(child_loop.agent_instance_id)
                    )
                if action == "external_input":
                    continue
                if (await flow.admit_terminal("nudge")).pending:
                    continue
                await _transition_running(child_loop, child_store)
                result = await consume_child(
                    child_loop,
                    idle_nudge,
                    origin=MessageOrigin.HARNESS_NUDGE,
                    harness_notice_message=harness_notice(
                        "idle reminder",
                        idle_nudge,
                        event="agent_idle_reminder",
                    ),
                    **kwargs,
                )
                continue
            if settled is None and (await flow.admit_terminal("segment_end")).pending:
                # A non-terminal pass still has pending input (a late prompt or
                # notification): loop so it is delivered next pass. A terminal
                # pass already settled everything, so it falls through to finalize.
                continue
            folded = settled.folded if settled is not None else ()
            break
        terminal_result = _finalize_result(
            result,
            segment_reports=segment_reports,
            receipt_components=receipt_components,
            delivered_follow_up=delivered_follow_up,
            child_store=child_store,
            child_turns=child_turns,
            tool_call_id=tool_call_id,
            max_receipt_bytes=max_receipt_bytes,
            folded=folded,
        )
        return terminal_result
    finally:
        child_store.pending_prompt_queue.end_run()
        if safety_task is not None and not safety_task.done():
            safety_task.cancel()
        if safety_task is not None:
            await asyncio.gather(safety_task, return_exceptions=True)
        if terminal_result is not None and callable(final_finish_lifecycle):
            content = terminal_result.get("content")
            text = (
                content[0].get("text")
                if (
                    isinstance(content, list)
                    and content
                    and isinstance(content[0], dict)
                    and isinstance(content[0].get("text"), str)
                )
                else "agent run ended without a final response"
            )
            final_finish_lifecycle(
                "failed" if terminal_result.get("isError") else "completed",
                text
                if receipt_components is not None
                else _without_agent_receipt_suffix(text),
            )
