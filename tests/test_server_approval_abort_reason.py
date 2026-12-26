"""Every lifecycle abort persists a stored-format reason, never a disposition name.

One row per site that aborts a record from its disposition or a close: before the
fix each wrote "abort", "grace", or "session_closed", the store refused it with
ValueError, and the approval stayed unresolved with a logged traceback.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.owned import await_or_fail
from zeta.core.approval import ApprovalPolicy, ApprovalRequest
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    ToolCall,
    ToolUseContent,
)
from zeta.server.approval_lifecycle import (
    ApprovalLifecycle,
    BeginGrace,
    Close,
    Decide,
    Start,
)
from zeta.server.connections import Admission
from zeta.server.protocol import ApprovalDecision, EventDescriptor
from zeta.storage_format import APPROVAL_RESOLUTION_REASONS

CALL = ToolCall("call-1", "read", {"path": "input"})
CHILD = "session:1"
SETTLEMENT_LOGGER = "zeta.server.approval_settlement.owner"


class _Case(SimpleNamespace):
    closing: bool
    store: ConversationStore
    approvals: ApprovalLifecycle
    policy: ApprovalPolicy


def _case(tmp_path: Path, *, history_fails: bool = False) -> _Case:
    case = _Case(closing=False)

    async def offload(job: Callable[[], object]) -> object:
        return job()

    async def broken_history(_payload: object) -> None:
        raise OSError("history disk full")

    case.store = ConversationStore(tmp_path / "store")
    case.store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(CALL)]), [(CALL.id, CALL)]
    )
    case.policy = ApprovalPolicy(store=case.store)
    history = SimpleNamespace(append_approval_history_async=broken_history)
    case.approvals = ApprovalLifecycle(
        admit=lambda *_args, **_kwargs: Admission("admitted"),
        request_turn_failure=lambda: None,
        policy=lambda: case.policy,
        session_id=lambda: "session",
        parent_store=lambda: history if history_fails else None,
        offload=offload,
        is_closing=lambda: case.closing,
    )
    return case


def _start(child: str | None = None) -> Start:
    data = {} if child is None else {"agent_instance_id": child}
    event = StreamEvent(StreamEventType.TOOL_APPROVAL_START, tool_call=CALL, data=data)
    return Start(event, "session", EventDescriptor.APPROVAL_REQUEST)


async def _decide_recovered_while_closing(case: _Case) -> Awaitable[object] | None:
    # approval_lifecycle _record_for_decision: a recovered record built after close began
    case.closing = True
    return case.approvals.transition(
        Decide(ApprovalDecision.APPROVE, CALL.id, "once", lambda _settlement: None)
    )


async def _start_after_close_began(case: _Case) -> Awaitable[object] | None:
    # _complete_approval_start: the record was created with the close disposition
    case.closing = True
    return case.approvals.transition(_start())


async def _failed_start_in_grace(case: _Case) -> Awaitable[object] | None:
    # _end_start: the history write fails after the controller went into grace
    async def enter_grace(_call: ToolCall) -> None:
        case.approvals.transition(BeginGrace())

    case.policy.bind_label_resolver(enter_grace)
    case.approvals.register_delegated(ApprovalRequest(CALL.id, CALL), case.store, CHILD)
    return case.approvals.transition(_start(CHILD))


async def _close_with_pending(case: _Case) -> Awaitable[object] | None:
    # transition(Close()): a published approval is aborted by the close
    await await_or_fail(case.approvals.transition(_start()), what="approval start")
    assert case.store.approval_resolution_now(CALL.id) is None
    return case.approvals.transition(Close())


async def _register_while_closing(case: _Case) -> Awaitable[object] | None:
    # _register_delegated: a child approval registered after close began
    case.closing = True
    case.approvals.register_delegated(ApprovalRequest(CALL.id, CALL), case.store, CHILD)
    return None


def _settlement_errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        message for name, level, message in caplog.record_tuples
        if name == SETTLEMENT_LOGGER and level >= logging.ERROR
    ]


def test_settlement_errors_ignore_unrelated_serve_errors(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)
    logging.getLogger("zeta.server.server").error("unrelated serve error")
    assert _settlement_errors(caplog) == []

    logging.getLogger(SETTLEMENT_LOGGER).error("owned settlement error")
    assert _settlement_errors(caplog) == ["owned settlement error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drive", "history_fails"),
    [
        (_decide_recovered_while_closing, False),
        (_start_after_close_began, False),
        (_failed_start_in_grace, True),
        (_close_with_pending, False),
        (_register_while_closing, False),
    ],
    ids=["decide-recovered", "start-after-close", "failed-start", "close", "register"],
)
async def test_close_and_abort_persist_a_valid_reason(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    drive: Callable[[_Case], Awaitable[Awaitable[object] | None]],
    history_fails: bool,
) -> None:
    case = _case(tmp_path, history_fails=history_fails)
    caplog.set_level(logging.ERROR)
    try:
        operation = await drive(case)
        if operation is not None:
            # a refused Decide raises approval_unavailable; only the stored row matters here
            await await_or_fail(
                asyncio.gather(operation, return_exceptions=True), what="approval operation"
            )
        await case.approvals.wait_for_approval_settlement()

        resolution = case.store.approval_resolution_now(CALL.id)
        assert resolution is not None, "the aborted approval was never persisted"
        assert resolution["decision"] == "abort"
        assert resolution["reason"] == "controller_disconnected", resolution
        assert resolution["reason"] in APPROVAL_RESOLUTION_REASONS
        assert _settlement_errors(caplog) == []
    finally:
        await case.approvals.wait_for_approval_settlement()
        case.store.close()
