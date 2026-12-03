"""Run ACP turns inside the existing durable child lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING

from ..agent.background_lifecycle import _complete_despite_cancellation
from ..agent.child_run_owner import ChildControlError, ChildRunTransitionOwner
from ..core.store._async_writes import _CommitExternalProcessCommand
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
from ..runtime.offload import await_joined_offload
from .config import ACPAgentConfig, ACPConfigError, load_acp_config

if TYPE_CHECKING:
    from ..core.store import ConversationStore
    from ..runtime.loop import AgentLoop
    from ..tools._shared.tool_process_record import ExternalProcessRecord
    from ..tools.agent.approval import ChildApprovalPolicy
    from .session import ACPSession

type _ExternalTurn = Callable[
    [AgentLoop, str, MessageOrigin, Callable[[], None]], AsyncIterator[StreamEvent]
]


@dataclass(frozen=True)
class _ExternalChild:
    harness: str
    config: ACPAgentConfig

    @classmethod
    async def select(
        cls, loop: AgentLoop, harness: str, *, background: bool,
    ) -> _ExternalChild:
        if not background or loop.plan_mode:
            raise ChildControlError(
                "invalid_params", detail="agent error: external profiles require background execution outside plan mode",
            )
        if not loop.store.external_child_process_enabled:
            raise ChildControlError(
                "state_unavailable", detail="agent error: external children require the current home storage format",
            )
        scope = getattr(loop, "_live_config_scope", None)
        try:
            configs = await await_joined_offload(load_acp_config, scope.home if scope else None)
        except ACPConfigError as exc:
            raise ChildControlError("state_unavailable", detail=str(exc)) from exc
        config = configs.get(harness)
        if config is None:
            raise ChildControlError(
                "state_unavailable", detail=f"agent error: {harness} is not enabled in home acp.json",
            )
        return cls(harness, config)

    def resume_descriptor(self, cwd: str, description: str, depth: int) -> dict[str, object]:
        return {"harness": self.harness, "process": None, "cwd": cwd, "description": description, "depth": depth}

    @asynccontextmanager
    async def open_turns(
        self, parent_store: ConversationStore, child_store: ConversationStore,
        owner: ChildRunTransitionOwner, approval_policy: ChildApprovalPolicy | None,
        publish: Callable[[str, ToolCall], None],
    ) -> AsyncIterator[_ExternalTurn]:
        from .session import ACPSession

        async def commit_process(record: ExternalProcessRecord) -> None:
            await parent_store._commit_storage_command(_CommitExternalProcessCommand(
                run_id=owner.run_id, process=asdict(record),
            ))

        request_approval = (
            partial(approval_policy._request_external_approval, publish=publish)
            if approval_policy is not None else None
        )
        session = ACPSession(child_store.session_dir, request_approval)

        async def close() -> None:
            try:
                await owner._withdraw_external_questions()
            finally:
                await session.close()

        try:
            await session.start(self.config, str(child_store.cwd), owner.run_id, self.harness, commit_process)
            yield partial(_turn, session, owner)
        finally:
            cleanup = asyncio.create_task(close())
            if await _complete_despite_cancellation(cleanup):
                raise asyncio.CancelledError


async def _turn(
    session: ACPSession, owner: ChildRunTransitionOwner, child: AgentLoop, prompt: str, origin: MessageOrigin,
    record_tool_call: Callable[[], None],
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
    result, called = await session.prompt(text)
    for _ in range(called):
        record_tool_call()
    reply = Message(MessageRole.ASSISTANT, [TextContent(result)])
    await child.store.append_message_async(reply)
    publications = await child._acknowledge_step_delivery()
    for event in child._delivery_publication_events(publications):
        child._publish_background_event(event)
    if control is not None:
        control.finish_completion()
    if session.question is not None:
        await owner._ask_external_parent(session.question)
    yield StreamEvent(StreamEventType.TURN_END, message=reply, data={"tool_calls": 0})
