"""An abort's approval gate is released exactly once on every way its record ends.

The gate is the future a core abort waits on. Before the gate had one owner, an
abort reserved while the approval start was still running ended on an
unpublished record, and no publish branch released its gate: the waiter hung.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.sockets import short_socket_path as _socket_path
from tests.test_approval_settlement_awaiters import (  # noqa: F401
    _flush,
    gate_failures_are_retrieved,
)
from tests.test_server import _event, _ready, _request
from zeta.core.approval import ApprovalPolicy, ApprovalRequest
from zeta.core.store import ConversationIntegrityError, ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    ToolCall,
    ToolUseContent,
)
from zeta.server import ZetaServer
from zeta.server.approval_lifecycle import (
    ApprovalLifecycle,
    Close,
    Decide,
    ExternalEnd,
    Replace,
    Start,
    Terminate,
)
from zeta.server.connections import Admission
from zeta.server.protocol import ApprovalDecision, EventDescriptor, ProtocolError

CALL = ToolCall("call-1", "read", {"path": "input"})
CHILD = "session:1"

# how the record exists when the abort arrives: published and pending, still in
# its start (the start awaits the label), gone after a restart, or in a start
# whose caller (the turn's event consumer) is then cancelled
_BRANCHES = (
    "live", "live_starting", "delegated", "delegated_starting", "recovered", "cancelled_start",
)
# how the abort's settlement ends
_OUTCOMES = ("settles", "oserror", "error", "publish", "cancelled_finish", "close", "replace")
_ROWS = [
    (branch, outcome, cancel_task)
    for branch in _BRANCHES
    for outcome in _OUTCOMES
    for cancel_task in (False, True)
]


def _start(child: str | None) -> Start:
    data = {} if child is None else {"agent_instance_id": child}
    event = StreamEvent(StreamEventType.TOOL_APPROVAL_START, tool_call=CALL, data=data)
    return Start(event, "session", EventDescriptor.APPROVAL_REQUEST)


@pytest.mark.asyncio
@pytest.mark.parametrize(("branch", "outcome", "cancel_task"), _ROWS)
async def test_abort_gate_is_released_once_on_every_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    branch: str,
    outcome: str,
    cancel_task: bool,
) -> None:
    error = ConversationIntegrityError("private-release-error")
    child = CHILD if branch.startswith("delegated") else None
    # a held start resumes when the label is released; a cancelled one never does
    start_runs = branch.endswith("_starting")
    starting = start_runs or branch == "cancelled_start"
    published = not starting
    loop = asyncio.get_running_loop()
    flushed = asyncio.Event()

    def observe(record: logging.LogRecord) -> bool:
        if record.name == "tests.awaiters_flush":
            loop.call_soon_threadsafe(flushed.set)
        return True

    caplog.set_level(logging.ERROR)
    caplog.handler.addFilter(observe)
    store = ConversationStore(tmp_path / "store")
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(CALL)]), [(CALL.id, CALL)]
    )
    policy = ApprovalPolicy(store=store)
    retries: list[Awaitable[object]] = []

    async def offload(job: Callable[[], object]) -> object:
        return job()

    def admit(event: EventDescriptor, *_args: object, **_kwargs: object) -> Admission:
        if outcome == "publish" and event is EventDescriptor.APPROVAL_END:
            raise error
        return Admission("admitted")

    def turn_failure() -> None:
        # the core answers a failed turn by aborting its open approval again
        loop.call_soon(lambda: retries.append(asyncio.ensure_future(
            approvals.request_approval_abort(CALL.id, child_instance_id=child))))

    approvals = ApprovalLifecycle(
        admit=admit,
        request_turn_failure=turn_failure,
        policy=lambda: policy,
        session_id=lambda: "session",
        parent_store=lambda: None,
        offload=offload,
        is_closing=lambda: False,
    )
    key = CALL.id if child is None else (child, CALL.id)
    label_entered, label_release, write_entered, write_release = (
        asyncio.Event(), asyncio.Event(), asyncio.Event(), asyncio.Event(),
    )
    resolve = ConversationStore.resolve_approval_async

    async def write(target, request_id, decision, **kwargs):
        if outcome in {"close", "replace"}:
            write_entered.set()
            await await_or_fail(write_release.wait(), what="release the held write")
        if outcome in {"oserror", "cancelled_finish"}:
            raise OSError("store down")
        if outcome == "error":
            raise error
        return await resolve(target, request_id, decision, **kwargs)

    async def held_label(_call: ToolCall) -> None:
        label_entered.set()
        await await_or_fail(label_release.wait(), what="release the held start")

    start_settlement = approvals._start_settlement

    def cancel_finish(record, operation, *args, **kwargs):
        task = start_settlement(record, operation, *args, **kwargs)
        if getattr(operation, "__name__", "") == "_finish_record":
            task.cancel()
        return task

    start = waiter = None
    try:
        if child is not None:
            approvals.register_delegated(ApprovalRequest(CALL.id, CALL), store, child)
        if starting:
            policy.bind_label_resolver(held_label)
            start = asyncio.ensure_future(approvals.transition(_start(child)))
            await await_or_fail(label_entered.wait(), what="enter the approval start")
        elif branch != "recovered":
            await await_or_fail(approvals.transition(_start(child)), what="publish the request")
            assert approvals.state.records[key].phase == "pending"
        # test-contract: durability fail, hold, or pass the abort's durable write.
        monkeypatch.setattr(ConversationStore, "resolve_approval_async", write)
        if outcome == "cancelled_finish":
            # test-contract: seam cancel the write-failed finish before it runs.
            monkeypatch.setattr(approvals, "_start_settlement", cancel_finish)

        abort = approvals.request_approval_abort(CALL.id, child_instance_id=child)
        gate = asyncio.ensure_future(abort)
        # the core awaits the abort directly; a root abort may cancel that turn
        waiter = asyncio.ensure_future(abort)
        await asyncio.sleep(0)
        if cancel_task:
            waiter.cancel()
        if branch == "cancelled_start":
            start.cancel()
            await await_or_fail(asyncio.wait((start,)), what="cancel the approval start")
        closing = None
        if outcome in {"close", "replace"}:
            if not start_runs:
                await await_or_fail(write_entered.wait(), what="hold the abort's write")
            closing = asyncio.ensure_future(
                approvals.transition(Close() if outcome == "close" else Replace())
            )
            await asyncio.sleep(0)
        label_release.set()
        write_release.set()
        await await_or_fail(asyncio.wait((gate,)), what="release the abort gate")
        if closing is not None:
            await await_or_fail(closing, what="close")
        if start_runs:
            await await_or_fail(start, what="finish the approval start")
        await await_or_fail(approvals.wait_for_approval_settlement(), what="settle")
        for retry in retries:
            await await_or_fail(retry, what="the core's retry")
        await await_or_fail(approvals.wait_for_approval_settlement(), what="settle retries")

        fails = outcome == "error" or (outcome == "publish" and published)
        if fails and branch != "recovered":
            # the core learns only that it failed; the owner's report keeps the store text
            failure = gate.exception()
            assert isinstance(failure, ProtocolError) and failure.__cause__ is error, failure
            assert str(failure) == "approval persistence failed"
        elif fails:
            # the restart path's waiter falls back to the durable state
            assert gate.result() is None
        elif outcome == "replace":
            # the replaced session's waiter gets no decision and reads the durable state
            assert gate.result() is None
        else:
            resolution = gate.result()
            assert resolution is not None and resolution["decision"] == "abort", resolution
            assert resolution["reason"] == "turn_canceled", resolution
        if cancel_task:
            assert waiter.cancelled()
        else:
            await await_or_fail(asyncio.wait((waiter,)), what="the core's waiter")
            if fails and branch != "recovered":
                assert waiter.exception().__cause__ is error
            else:
                assert waiter.result() == gate.result()

        if outcome in {"error", "cancelled_finish"}:
            # the record stays settling behind its released gate: an unexpected store
            # error, or a write-failed end that never ran
            assert approvals.state.records[key].admitted.done()
        else:
            assert key not in approvals.state.records, "the ended record stayed"
        assert not approvals._settlement_tasks, "a settlement outlived its record"
        state = store.approval_state_now(CALL.id)
        written = outcome in {"settles", "publish", "close"} or (
            outcome == "replace" and not start_runs
        )
        assert state is not None and state[1] == ("abort" if written else None), state

        await _flush(loop, flushed)
        logged = [
            record.getMessage() for record in caplog.records
            if record.exc_info and record.exc_info[1] is error
        ]
        assert len(logged) == fails, f"one report per failed settlement: {logged}"
    finally:
        label_release.set()
        write_release.set()
        caplog.handler.removeFilter(observe)
        if start is not None:
            await await_or_fail(asyncio.gather(start, return_exceptions=True), what="end the start")
        await await_or_fail(approvals.wait_for_approval_settlement(), what="clean up")
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_task", [False, True])
async def test_an_abort_during_an_external_end_gets_the_durable_decision(
    tmp_path: Path, cancel_task: bool,
) -> None:
    """An abort that finds an external end in flight waits on that end's release."""
    store = ConversationStore(tmp_path / "store")
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(CALL)]), [(CALL.id, CALL)]
    )
    policy = ApprovalPolicy(store=store)

    async def offload(job: Callable[[], object]) -> object:
        return job()

    approvals = ApprovalLifecycle(
        admit=lambda *_args, **_kwargs: Admission("admitted"),
        request_turn_failure=lambda: None,
        policy=lambda: policy,
        session_id=lambda: "session",
        parent_store=lambda: None,
        offload=offload,
        is_closing=lambda: False,
    )
    try:
        await await_or_fail(approvals.transition(_start(None)), what="publish the request")
        store.resolve_approval(CALL.id, "deny")
        end = asyncio.ensure_future(
            approvals.transition(ExternalEnd(CALL.id, "session", {}, False))
        )
        await asyncio.sleep(0)
        # the record is settling under the external end: the abort starts no settlement
        abort = approvals.request_approval_abort(CALL.id)
        waiter = asyncio.ensure_future(abort)
        other = asyncio.ensure_future(abort)
        await asyncio.sleep(0)
        if cancel_task:
            waiter.cancel()
        await await_or_fail(end, what="the external end")
        resolution = await await_or_fail(other, what="release the abort gate")
        assert resolution is not None and resolution["decision"] == "deny", resolution
        assert CALL.id not in approvals.state.records, "the ended record stayed"
    finally:
        await await_or_fail(approvals.wait_for_approval_settlement(), what="clean up")
        store.close()


@pytest.mark.asyncio
async def test_a_failed_gate_reaches_the_client_without_store_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gate failed by an unexpected store error reaches the client without its text."""
    error = ConversationIntegrityError("private-store-text")
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn()]),
            model or "offline",
        ),
    )
    reader, writer = await _ready(server)

    async def broken(*_args: object, **_kwargs: object) -> None:
        raise error

    try:
        await _request(reader, writer, 3, "send", {"text": "read it"})
        await _event(reader, "approval_request")
        # test-contract: durability every approval write fails unexpectedly.
        monkeypatch.setattr(ConversationStore, "resolve_approval_async", broken)
        aborted = (await _request(reader, writer, 4, "abort", {}))[-1]
        assert aborted["error"]["data"] == {"code": "approval_persistence_failed"}, aborted
        # the core's approval fails with the gate; the tool result names no store text
        ended = await _event(reader, "tool_end")
        assert ended["tool_result"]["content"] == "approval failed: approval persistence failed", ended
    finally:
        await close_serve(server, writer)


# every record builder x every await it can be cancelled at: (builder, where the
# builder is held when cancelled, what reserved the record first, the durable end)
_BUILDER_ROWS = [
    ("start", "label", None, None),
    ("start", "label", "abort", ("abort", "turn_canceled")),
    ("start", "write", "abort", ("abort", "turn_canceled")),
    ("delegated_start", "label", None, ("abort", "turn_canceled")),
    ("delegated_start", "history", None, ("abort", "turn_canceled")),
    ("delegated_start", "history", "cleanup", ("abort", "child_cleanup")),
    # the external end is publishing: it ends the record, and no abort writes
    ("delegated_start", "publishing", "external", ("deny", None)),
    ("decide", "label", None, None),
    ("decide", "label", "abort", ("abort", "turn_canceled")),
    ("decide", "write", "abort", ("abort", "turn_canceled")),
    # a recovered abort runs in an owned task: a settlement drain cancels it
    ("recovered_abort", "label", None, None),
    ("recovered_abort", "label", "terminate", ("abort", "turn_canceled")),
    ("recovered_abort", "write", None, ("abort", "turn_canceled")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("builder", "held", "reserve", "durable"), _BUILDER_ROWS)
async def test_a_cancelled_record_builder_ends_its_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: str,
    held: str,
    reserve: str | None,
    durable: tuple[str, str | None] | None,
) -> None:
    """A builder cancelled before it hands its starting record off still ends it.

    An active root record ends with its durable request still pending, so a
    later decision rebuilds it; any other record ends through an owned abort.
    Either way the gate opens, and the next abort does not hang.
    """
    store = ConversationStore(tmp_path / "store")
    store.append_message_with_approval_requests(
        Message(MessageRole.ASSISTANT, [ToolUseContent(CALL)]), [(CALL.id, CALL)]
    )
    parent = ConversationStore(tmp_path / "parent")
    policy = ApprovalPolicy(store=store)
    child = CHILD if builder == "delegated_start" else None
    key = CALL.id if child is None else (child, CALL.id)
    # a reserve or external end arrives while the builder is in its label; a row
    # held later then releases the label and holds the history or durable write
    label_entered, label_release = asyncio.Event(), asyncio.Event()
    entered, release = asyncio.Event(), asyncio.Event()
    holds_label = reserve not in {None, "cleanup"} or held == "label"
    writes: list[str] = []
    resolve = ConversationStore.resolve_approval_async
    append = parent.append_approval_history_async

    async def label(_call: ToolCall) -> str:
        if holds_label:
            label_entered.set()
            await await_or_fail(label_release.wait(), what="release the held label")
        return "label"

    async def hold() -> None:
        entered.set()
        await await_or_fail(release.wait(), what="release the held builder")

    async def history(payload: dict[str, object]) -> None:
        if (held, payload["event"]) in {
            ("history", "approval_request"), ("publishing", "approval_end"),
        }:
            await hold()
        await append(payload)

    async def write(target, request_id, decision, **kwargs):
        writes.append(decision)
        if held == "write":
            await hold()
        return await resolve(target, request_id, decision, **kwargs)

    async def offload(job: Callable[[], object]) -> object:
        return job()

    policy.bind_label_resolver(label)
    # test-contract: durability hold the parent's delegated history writes.
    monkeypatch.setattr(parent, "append_approval_history_async", history)
    approvals = ApprovalLifecycle(
        admit=lambda *_args, **_kwargs: Admission("admitted"),
        request_turn_failure=lambda: None,
        policy=lambda: policy,
        session_id=lambda: "session",
        parent_store=lambda: parent,
        offload=offload,
        is_closing=lambda: False,
    )
    built = waiter = cleanup = None
    try:
        if child is not None:
            approvals.register_delegated(ApprovalRequest(CALL.id, CALL), store, child)
        if builder in {"start", "delegated_start"}:
            built = asyncio.ensure_future(approvals.transition(_start(child)))
        elif builder == "decide":
            built = asyncio.ensure_future(approvals.transition(
                Decide(ApprovalDecision.APPROVE, CALL.id, "once", lambda _future: None)
            ))
        else:
            built = asyncio.ensure_future(approvals.request_approval_abort(CALL.id))
        if holds_label:
            await await_or_fail(label_entered.wait(), what="hold the label")
        if reserve == "external":
            store.resolve_approval(CALL.id, "deny")
            await await_or_fail(
                approvals.transition(ExternalEnd(key, "session", {}, False)),
                what="the external end",
            )
        # test-contract: durability count and hold the durable writes.
        monkeypatch.setattr(ConversationStore, "resolve_approval_async", write)
        if reserve == "abort":
            waiter = asyncio.ensure_future(approvals.request_approval_abort(
                CALL.id, child_instance_id=child))
        elif reserve == "cleanup":
            await await_or_fail(entered.wait(), what="hold the history write")
            cleanup = asyncio.ensure_future(approvals.cleanup_delegated(CHILD))
        if held != "label":
            label_release.set()
            await await_or_fail(entered.wait(), what="hold the builder")
        await asyncio.sleep(0)
        if reserve == "terminate":
            # the turn abort's settlement drain cancels the held recovered abort
            drain = approvals.wait_for_approval_settlement
            # test-contract: seam shorten the terminate drain timeout for the held builder.
            monkeypatch.setattr(
                approvals,
                "wait_for_approval_settlement",
                lambda timeout=0.01: drain(min(timeout, 0.01)),
            )
            await await_or_fail(
                approvals.transition(Terminate(False, True, "turn_canceled")),
                what="terminate",
            )
            monkeypatch.setattr(approvals, "wait_for_approval_settlement", drain)
        elif builder == "recovered_abort":
            await approvals.wait_for_approval_settlement(0.01)
        else:
            built.cancel()
        await await_or_fail(asyncio.wait((built,)), what="end the builder")
        if cleanup is not None:
            await await_or_fail(cleanup, what="the child cleanup")
            # cleanup returns after the abort its cancelled start handed off wrote
            assert store.approval_state_now(CALL.id)[1] == "abort"
        label_release.set()
        release.set()
        if waiter is not None:
            resolution = await await_or_fail(waiter, what="the reserved abort")
            assert resolution is not None and resolution["decision"] == "abort", resolution
        await await_or_fail(approvals.wait_for_approval_settlement(), what="settle")

        assert key not in approvals.state.records, "the builder left its record"
        resolution = store.approval_resolution_now(CALL.id)
        ended = None if resolution is None else (
            resolution["decision"], resolution.get("reason"))
        assert ended == durable, ended
        if reserve == "external":
            assert writes == [], "an abort wrote under the publishing external end"
        # the next abort finds no stranded starting record
        await await_or_fail(
            approvals.request_approval_abort(CALL.id, child_instance_id=child),
            what="the next abort",
        )
        await await_or_fail(approvals.wait_for_approval_settlement(), what="settle again")
        assert not approvals._settlement_tasks, "a settlement outlived its record"
    finally:
        label_release.set()
        release.set()
        if built is not None:
            await await_or_fail(asyncio.gather(built, return_exceptions=True), what="end")
        await await_or_fail(approvals.wait_for_approval_settlement(), what="clean up")
        store.close()
        parent.close()
