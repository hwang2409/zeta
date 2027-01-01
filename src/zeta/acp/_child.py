"""Run ACP turns inside the existing durable child lifecycle."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING

from ..agent.background_lifecycle import _complete_despite_cancellation
from ..agent.child_run_owner import ChildControlError, ChildRunTransitionOwner
from ..core.store._async_writes import _CheckpointExternalChildCommand
from ..protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from ..providers.rate_limit_hold import subscription_limit_wait
from ..runtime.offload import await_joined_offload
from ..tools.finish import submit_report, validated_report
from .config import ACPAgentConfig, ACPConfigError, load_acp_config
from .quota import QuotaHold, quota_reset

if TYPE_CHECKING:
    from ..agent.source_recovery import SourceRecovery
    from ..core.store import ConversationStore
    from ..runtime.loop import AgentLoop
    from ..telemetry.recorder import ObservationRecorder
    from ..tools._shared.tool_process_record import ExternalProcessRecord
    from ..tools.agent.approval import ChildApprovalPolicy
    from .output import PromptReply
    from .session import ACPSession

type _IdleWake = Callable[[Callable[[], Awaitable[None]], float | None], Awaitable[bool]]
type _ExternalTurn = Callable[
    [AgentLoop, str, MessageOrigin, Callable[[str, str], None], Callable[[StreamEvent], None]],
    AsyncIterator[StreamEvent],
]


@dataclass(frozen=True)
class _ExternalChild:
    harness: str
    config: ACPAgentConfig
    selected_model: str | None
    session_id: str | None = None
    prompt_seq: int = 0
    ready: asyncio.Future[None] | None = None
    recorder: ObservationRecorder | None = None

    @classmethod
    async def select(
        cls, loop: AgentLoop | SourceRecovery, harness: str, *, background: bool, selected_model: str | None,
        source: SourceRecovery | None = None,
    ) -> _ExternalChild:
        if not background or loop.plan_mode:
            raise ChildControlError(
                "invalid_params", detail="agent error: external profiles require background execution outside plan mode",
            )
        if not loop.store.external_child_process_enabled:
            raise ChildControlError(
                "state_unavailable", detail="agent error: external children require the current home storage format",
            )
        from ..agent.source_recovery import recovery_source_of
        from ..durable_roles.records import RoleError

        attached = recovery_source_of(loop)
        if source is not None and attached is not None and source is not attached:
            raise RoleError("role source recovery unavailable")
        effective_source = source if source is not None else attached

        def read_configs() -> Mapping[str, ACPAgentConfig]:
            if effective_source is not None:
                effective_source.assert_authorized()
                return load_acp_config(effective_source.source.home)
            scope = getattr(loop, "_live_config_scope", None)
            return load_acp_config(scope.home if scope else None)

        try:
            configs = await await_joined_offload(read_configs)
        except ACPConfigError as exc:
            raise ChildControlError("state_unavailable", detail=str(exc)) from exc
        config = configs.get(harness)
        if config is None:
            raise ChildControlError(
                "state_unavailable", detail=f"agent error: {harness} is not enabled in home acp.json",
            )
        return cls(harness, config, selected_model, recorder=loop.capture_recorder)

    def resume_descriptor(self, cwd: str, description: str, depth: int, max_turns: int | None) -> dict[str, object]:
        return {"harness": self.harness, "process": None, "cwd": cwd, "description": description, "depth": depth,
                "session_id": None, "prompt_seq": 0, "prompt_state": None, "effective_max_turns": max_turns}

    @asynccontextmanager
    async def open_turns(
        self, parent_store: ConversationStore, child_store: ConversationStore,
        owner: ChildRunTransitionOwner, approval_policy: ChildApprovalPolicy | None,
        publish: Callable[[str, ToolCall], None],
    ) -> AsyncIterator[tuple[_ExternalTurn, dict[str, _IdleWake]]]:
        try:
            from .client import ACPError
            from .session import ACPSession
        except ModuleNotFoundError as exc:
            from .missing_dependency import missing_dependency_error

            raise missing_dependency_error(exc) from exc

        async def checkpoint(**fields: object) -> None:
            # The marker follows adoption; ``parent_store`` is only the spawning default.
            marker_store = owner._tree.parent_store(owner.run_id, parent_store)
            await marker_store._commit_storage_command(_CheckpointExternalChildCommand(
                run_id=owner.run_id, checkpoint=fields,
            ))

        async def commit_process(record: ExternalProcessRecord) -> None:
            await checkpoint(process=asdict(record))

        request_approval = (
            partial(approval_policy._request_external_approval, owner=owner, publish=publish)
            if approval_policy is not None else None
        )
        session = ACPSession(child_store.session_dir, request_approval, recorder=self.recorder)

        async def close() -> None:
            try:
                await owner._withdraw_external_questions()
            finally:
                await session.close()
                if session.record is not None:
                    await checkpoint(process=None)

        try:
            try:
                await session.start(
                    self.config, str(child_store.cwd), owner.run_id, self.harness, commit_process,
                    session_id=self.session_id, selected_model=self.selected_model,
                )
            except (OSError, ValueError, ACPError) as exc:
                if self.ready is not None and not (isinstance(exc, ACPError) and exc.kind in {"acp_limit", "acp_timeout"}):
                    raise ACPError("state_unavailable", "external_session_nonrecoverable") from exc
                raise
            if self.session_id is None:
                await checkpoint(session_id=session.transport.session_id)
            sequence = self.prompt_seq

            async def prompt(text: str, on_tool: Callable[[str], None], on_text: Callable[[str], None]) -> PromptReply:
                nonlocal sequence
                sequence += 1
                await checkpoint(prompt_seq=sequence, prompt_state="pending")
                try:
                    return await session.prompt(text, on_tool, on_text, sequence=sequence)
                except Exception as exc:
                    await checkpoint(prompt_state="failed")
                    if isinstance(exc, ACPError) and exc.kind == "acp_agent_error" and self.harness == "agy":
                        until = await await_joined_offload(
                            quota_reset, self.config, str(child_store.cwd), self.selected_model,
                        )
                        if until is not None:
                            raise QuotaHold(self.harness, until, exc.reason) from exc
                    if isinstance(exc, ACPError):
                        # Route the incomplete handoff through the owner's ordinary failed receipt.
                        # Do not submit a finish report or persist an assistant reply for this turn.
                        detail = (
                            f"{exc.reason}\n" if exc.reason else ""
                        ) + f"Prompt incomplete. Inspect work in {child_store.cwd} before retrying."
                        if exc.partial_report:
                            detail += f"\nPartial report (unconfirmed): {exc.partial_report}"
                        raise ACPError(exc.kind, detail) from None
                    raise

            if self.ready is not None and not self.ready.done():
                self.ready.set_result(None)
            yield partial(_turn, session, owner, prompt, checkpoint), {"idle_wait": session.wait_for_idle_wake}
        finally:
            cleanup = asyncio.create_task(close())
            if await _complete_despite_cancellation(cleanup):
                raise asyncio.CancelledError


async def _turn(
    session: ACPSession, owner: ChildRunTransitionOwner,
    send_prompt: Callable[[str, Callable[[str], None], Callable[[str], None]], Awaitable[PromptReply]],
    checkpoint: Callable[..., Awaitable[None]],
    child: AgentLoop, prompt: str, origin: MessageOrigin,
    tool_step: Callable[[str, str], None], observe: Callable[[StreamEvent], None],
) -> AsyncIterator[StreamEvent]:
    flow = await child._ensure_step_delivery()
    if prompt:
        await child.store.append_message_async(Message(
            MessageRole.USER, [TextContent(prompt)], metadata={MESSAGE_ORIGIN_METADATA: origin.value},
        ))
    request = await flow.prepare_request("idle_start", (), prefer_question_answer=session.question is not None)
    if request.overflow_message is not None:
        raise ValueError("external child input exceeds the delivery budget")
    suffix = [block.text for msg in request.messages for block in msg.content if isinstance(block, TextContent)]
    text = "\n\n".join(part for part in (prompt, *suffix) if part)
    if not text:
        return
    control = child.child_turn_control
    if control is not None:
        control.begin_completion()
    yield StreamEvent(StreamEventType.TURN_START)
    # Cards follow the native rule: a card a failed turn already showed does not show again.
    publications = flow.accepted_publications()
    # Delivery already admitted to the vendor must never re-enter the request queue after a crash.
    await child._acknowledge_step_delivery(flow, set())
    for event in child._delivery_publication_events(publications):
        child._publish_background_event(event)
    # Vendor text reaches the live child stream as it arrives; the stored reply is the whole message once.
    while True:
        try:
            result = await send_prompt(
                text, partial(tool_step, "external_operation"),
                lambda delta: observe(StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=delta)),
            )
            break
        except QuotaHold as exc:
            hold = exc
        # The native subscription-limit hold: the parent gets one child_hold, then the
        # same turn runs again in the same vendor session after the reset.
        wait = subscription_limit_wait(hold.until, time.time())
        yield StreamEvent(StreamEventType.RETRY, data={
            "kind": "provider_rate_limit_hold", "limit": "subscription", "provider": hold.harness,
            "until": hold.until, "retry_after": wait, "delay": wait, "reason": hold.reason,
            "text": f"{hold.harness} quota exhausted ({hold.reason}); retrying this turn after the reset",
        })
        await asyncio.sleep(wait)
    reply = Message(MessageRole.ASSISTANT, [TextContent(result.text)])
    await child.store.append_message_async(reply)
    await checkpoint(prompt_state="complete")
    if control is not None:
        control.finish_completion()
    # A one-shot child cannot take the answer, so its final question line is its result.
    if session.question is not None and child.store.accepts_follow_ups:
        await owner._ask_external_parent(session.question)
    yield StreamEvent(StreamEventType.MESSAGE_END, message=reply)
    note = None
    report = final_report(result.report_text) if session.question is None else None
    if isinstance(report, str):
        note = f"zeta-report block invalid: {report}"
    elif report is not None and not child.explicit_finish:
        # A one-shot child ends with this turn anyway; its block only fills the report fields.
        child._explicit_finish_report = report
    elif report is not None and (refusal := await submit_report(child, report)) is not None:
        note = f"zeta-report refused: {refusal}"
    # The parent sees why a block did not end the run; the stored reply stays the vendor's text.
    shown = reply if note is None else Message(MessageRole.ASSISTANT, [TextContent(f"{result.text}\n\n[{note}]")])
    yield StreamEvent(StreamEventType.TURN_END, message=shown, data={"tool_calls": 0})


_REPORT_KEYS = ("status", "head_sha", "verdict")


def final_report(text: str) -> dict[str, object] | str | None:
    """Parse a closing ``zeta-report`` fenced block.

    Returns the finish report, the reason the block is invalid, or ``None`` when
    the reply does not end with a ``zeta-report`` block.
    """
    lines = text.rstrip().replace("\r\n", "\n").split("\n")
    if len(lines) < 2 or lines[-1].strip() != "```":
        return None
    start = next((i for i in range(len(lines) - 2, -1, -1) if lines[i].lstrip().startswith("```")), None)
    if start is None or lines[start].strip() != "```zeta-report":
        return None
    fields: dict[str, str] = {}
    body = lines[start + 1:-1]
    for index, line in enumerate(body):
        if not line.strip():
            continue
        key, colon, value = line.partition(":")
        key = key.strip()
        if not colon:
            return "each line before summary must be key: value"
        if key == "summary":
            fields["summary"] = "\n".join([value, *body[index + 1:]]).strip()
            break
        if key not in _REPORT_KEYS:
            return f"unknown key {key[:40]!r}"
        if key in fields:
            return f"duplicate key {key!r}"
        fields[key] = value.strip()
    return validated_report(fields.pop("status", None), fields)
