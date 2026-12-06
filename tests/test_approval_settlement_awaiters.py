"""Every awaiter of an owned approval settlement leaves its failure to one report."""

from __future__ import annotations

import ast
import asyncio
import logging
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.sockets import short_socket_path as _socket_path
from tests.test_server import _event, _ready, _request
from zeta.core.store import ConversationIntegrityError, ConversationStore
from zeta.protocol.types import ToolCall
from zeta.server import ZetaServer
from zeta.server.approval_lifecycle import ApprovalLifecycle, ExternalEnd
from zeta.server.approval_settlement.owner import TaskOwner, queue_traceback
from zeta.server.protocol import EventDescriptor

_LOGGERS = (
    "zeta.server.approval_settlement.owner",
    "zeta.server.server",
    "zeta.server.session_controllers",
)

_ROWS = [
    (awaiter, settlement, loggers, False)
    for awaiter in (
        "decide", "publisher", "end", "recovered_decide", "abort_gate", "write_failed", "terminate",
    )
    for settlement in ("settles", "fails")
    for loggers in ("enabled", "filtered")
] + [("end", settlement, "enabled", True) for settlement in ("settles", "fails")]


@pytest.fixture(autouse=True)
def gate_failures_are_retrieved(monkeypatch):
    """A failed gate nobody retrieved is a second traceback, which asyncio writes at GC.

    GC runs after the count (the test frame keeps the gate alive), so check the
    flag asyncio logs from, as conftest does for settlement tasks.
    """
    gates: list[asyncio.Future[object]] = []
    new_record = ApprovalLifecycle._new_record

    def track(lifecycle, target):
        record = new_record(lifecycle, target)
        gates.append(record.admitted)
        return record

    # test-contract: seam observe every gate the lifecycle creates.
    monkeypatch.setattr(ApprovalLifecycle, "_new_record", track)
    yield
    unretrieved = [gate for gate in gates if gate._log_traceback]
    assert not unretrieved, f"failed gates nobody retrieved: {unretrieved!r}"


async def _flush(loop: asyncio.AbstractEventLoop, flushed: asyncio.Event) -> None:
    # every traceback queued before this record is written before it
    queue_traceback(logging.getLogger("tests.awaiters_flush"), "flush",
                    exc_info=(Exception, Exception("flush"), None))
    await await_or_fail(flushed.wait(), what="flush the traceback writer")


@pytest.mark.asyncio
@pytest.mark.parametrize(("awaiter", "settlement", "loggers", "cancel_awaiter"), _ROWS)
async def test_settlement_awaiters_report_once(
    tmp_path, monkeypatch, caplog, awaiter, settlement, loggers, cancel_awaiter,
) -> None:
    error = ConversationIntegrityError("private-awaiter-error")
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn(tool_calls=[call])]), model or "offline",
        ),
    )
    reader, writer = await _ready(server)
    for name in _LOGGERS:
        caplog.set_level(logging.ERROR if loggers == "enabled" else logging.CRITICAL, logger=name)
    caplog.set_level(logging.ERROR, logger="tests.awaiters_flush")
    loop = asyncio.get_running_loop()
    flushed = asyncio.Event()

    def observe(record: logging.LogRecord) -> bool:
        if record.name == "tests.awaiters_flush":
            loop.call_soon_threadsafe(flushed.set)
        return True

    entered, release = asyncio.Event(), asyncio.Event()
    resolve = ConversationStore.resolve_approval_async

    async def settle(store, request_id, decision, **kwargs):
        entered.set()
        if awaiter == "end":
            await await_or_fail(release.wait(), what="release the held settlement")
        if awaiter == "write_failed":
            # the store is down: the abort publishes a live-only (write-failed) end
            raise OSError("store down")
        if settlement == "fails":
            raise error
        return await resolve(store, request_id, decision, **kwargs)

    caplog.handler.addFilter(observe)
    lifecycle = server.controllers.attached().control._approvals
    end = None
    try:
        if awaiter == "publisher":
            # test-contract: seam the approval is born while close began, so its publisher aborts it.
            monkeypatch.setattr(lifecycle, "_is_closing", lambda: True)
            # test-contract: durability fail or pass the abort the publisher waits for.
            monkeypatch.setattr(ConversationStore, "resolve_approval_async", settle)
            await _request(reader, writer, 3, "send", {"text": "read it"})
            await await_or_fail(entered.wait(), what="start the publisher's abort")
            await await_or_fail(lifecycle.wait_for_approval_settlement(), what="settle the abort")
            request_id = call.id
        else:
            await _request(reader, writer, 3, "send", {"text": "read it"})
            request_id = (await _event(reader, "approval_request"))["request_id"]
            if awaiter in {"recovered_decide", "abort_gate"}:
                # restart recovery: the durable request is pending, the live record is gone,
                # and the record built for the decision is born aborting.
                # test-contract: seam drop the live record as a restart does.
                lifecycle._remove(lifecycle.core_key(request_id))
                # test-contract: seam the record built for the decision is born while close began.
                monkeypatch.setattr(lifecycle, "_is_closing", lambda: True)
            # test-contract: durability fail or pass the settlement's durable write.
            monkeypatch.setattr(ConversationStore, "resolve_approval_async", settle)
            params = {"request_id": request_id}
            if awaiter == "write_failed":
                if settlement == "fails":
                    admit = lifecycle._admit

                    def fail_end(event, *args, **kwargs):
                        if event is EventDescriptor.APPROVAL_END:
                            raise error
                        return admit(event, *args, **kwargs)

                    # test-contract: seam fail the publisher of the write-failed end.
                    monkeypatch.setattr(lifecycle, "_admit", fail_end)
                abort_outcome = lifecycle._abort_outcome

                async def held_turn(gate):
                    await await_or_fail(asyncio.wait((gate,)), what="end the approval")
                    # close cancels the turn here: its cleanup asks serve to abort the
                    # approval again after the write-failed end already removed it
                    await await_or_fail(asyncio.Event().wait(), what="close cancels the held turn")
                    return await abort_outcome(gate)

                # test-contract: seam hold the turn on its ended abort gate until close.
                monkeypatch.setattr(lifecycle, "_abort_outcome", held_turn)
                # the failed deny makes the session unhealthy and cancels the turn; the
                # turn's abort then finishes the approval with a write-failed end
                reply = (await _request(reader, writer, 4, "deny", params))[-1]
                assert reply["error"]["message"].startswith("approval persistence failed"), reply
                await await_or_fail(lifecycle.wait_for_approval_settlement(), what="finish the abort")
            elif awaiter == "terminate":
                terminate_reply = (await _request(reader, writer, 4, "abort", {}))[-1]
            elif awaiter == "decide":
                reply = (await _request(reader, writer, 4, "deny", params))[-1]
                assert reply.get("error") == (
                    {"code": -32000, "message": "private-awaiter-error"} if settlement == "fails" else None
                ), reply
            elif awaiter == "recovered_decide":
                recovered_reply = (await _request(reader, writer, 4, "deny", params))[-1]
            elif awaiter == "abort_gate":
                gate = asyncio.ensure_future(lifecycle.request_approval_abort(request_id))
                await await_or_fail(asyncio.wait((gate,)), what="the runtime abort gate")
            else:
                admitted = lifecycle.request_approval_abort(request_id)
                await await_or_fail(entered.wait(), what="hold the abort settlement")
                key = lifecycle.core_key(request_id)
                end = asyncio.create_task(lifecycle.transition(ExternalEnd(key, None, {})))
                await asyncio.sleep(0)
                assert not end.done(), "the end returned before its settlement"
                if cancel_awaiter:
                    end.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await await_or_fail(end, what="cancel the end awaiter")
                release.set()
                if settlement == "settles":
                    assert (await await_or_fail(admitted, what="admit the abort"))["decision"] == "abort"
                if not cancel_awaiter:
                    await await_or_fail(end, what="the end awaiter")
        store = lifecycle._policy().store
        await await_or_fail(server.close(), what="serve close")
        assert not lifecycle._settlement_tasks, "a settlement outlived close"
        await _flush(loop, flushed)
        logged = [
            (record.name, record.getMessage()) for record in caplog.records
            if record.exc_info and (record.exc_info[1] is error or (
                # the request logger writes a redacted copy: Exception(type name)
                record.name == "zeta.server.server" and str(record.exc_info[1]) == type(error).__name__
            ))
        ]
        expected = 1 if settlement == "fails" and loggers == "enabled" else 0
        assert len(logged) == expected, f"one report per failed settlement: {logged}"
        if awaiter == "terminate":
            # the caller learns the abort failed; the settlement's owner reported why
            assert terminate_reply.get("error") == ({
                "code": -32000, "message": "approval persistence failed",
                "data": {"code": "approval_persistence_failed"},
            } if settlement == "fails" else None), terminate_reply
        if awaiter == "abort_gate":
            # the core gate falls back to the durable state; the error is not raised into it
            assert gate.result() is None
        if awaiter == "recovered_decide":
            # the decision lost to the server's abort, whether or not the abort's write failed
            assert recovered_reply["error"]["code"] == -32006, recovered_reply
        assert not any(name.startswith("_zeta") for name in vars(error)), "marker on the error"
        if settlement == "settles" and awaiter != "write_failed":
            state = store.approval_state_now(request_id)
            assert state is not None and state[1] in {"deny", "abort"}, state
    finally:
        release.set()
        caplog.handler.removeFilter(observe)
        if end is not None and not end.done():
            end.cancel()
        await close_serve(server, writer)



async def _approval_session(tmp_path, call: ToolCall):
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([ScriptedTurn(tool_calls=[call])]), model or "offline",
        ),
    )
    reader, writer = await _ready(server)
    await _request(reader, writer, 3, "send", {"text": "read it"})
    request_id = (await _event(reader, "approval_request"))["request_id"]
    return server, writer, server.controllers.attached().control._approvals, request_id


# a record born while close began never published its request, so it has no end to publish
_GATE_ROWS = [
    (branch, outcome)
    for branch in ("live", "recovered", "closing")
    for outcome in ("settles", "durable", "publish")
    if (branch, outcome) != ("closing", "publish")
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("branch", "outcome"), _GATE_ROWS)
async def test_abort_gate_is_released_once(tmp_path, monkeypatch, caplog, branch, outcome) -> None:
    """Every runtime abort gate settles, and its failure has exactly one report."""
    error = ConversationIntegrityError("private-gate-error")
    server, writer, lifecycle, request_id = await _approval_session(
        tmp_path, ToolCall("call-1", "read", {"path": str(tmp_path / "input")}),
    )
    for name in _LOGGERS:
        caplog.set_level(logging.ERROR, logger=name)
    caplog.set_level(logging.ERROR, logger="tests.awaiters_flush")
    loop = asyncio.get_running_loop()
    flushed = asyncio.Event()

    def observe(record: logging.LogRecord) -> bool:
        if record.name == "tests.awaiters_flush":
            loop.call_soon_threadsafe(flushed.set)
        return True

    caplog.handler.addFilter(observe)
    resolve = ConversationStore.resolve_approval_async

    async def settle(store, request_id, decision, **kwargs):
        if outcome == "durable":
            raise error
        return await resolve(store, request_id, decision, **kwargs)

    admit = lifecycle._admit

    def fail_end(event, *args, **kwargs):
        if outcome == "publish" and event is EventDescriptor.APPROVAL_END:
            raise error
        return admit(event, *args, **kwargs)

    try:
        if branch != "live":
            # test-contract: seam drop the live record as a restart does.
            lifecycle._remove(lifecycle.core_key(request_id))
        if branch == "closing":
            # test-contract: seam the record built for the abort is born while close began.
            monkeypatch.setattr(lifecycle, "_is_closing", lambda: True)
        # test-contract: durability fail or pass the abort's durable write.
        monkeypatch.setattr(ConversationStore, "resolve_approval_async", settle)
        # test-contract: seam fail or pass the abort's approval_end publication.
        monkeypatch.setattr(lifecycle, "_admit", fail_end)
        gate = asyncio.ensure_future(lifecycle.request_approval_abort(request_id))
        await await_or_fail(asyncio.wait((gate,)), what="release the abort gate")
        if branch == "closing":
            # the decision path joins the abort and the outer waiter reads the durable state
            assert gate.result() is None
        elif outcome == "settles":
            assert gate.result()["decision"] == "abort"
        elif branch == "live":
            # a live gate fails the core without the store text and without a traceback
            assert gate.exception().__cause__ is error
            assert str(gate.exception()) == "approval persistence failed"
        else:
            # the outer waiter falls back to the durable state; it is not a second report
            assert gate.result() is None
        store = lifecycle._policy().store
        await await_or_fail(server.close(), what="serve close")
        assert not lifecycle._settlement_tasks, "a settlement outlived close"
        await _flush(loop, flushed)
        logged = [
            (record.name, record.getMessage()) for record in caplog.records
            if record.exc_info and record.exc_info[1] is error
        ]
        assert len(logged) == (outcome != "settles"), f"one report per failed settlement: {logged}"
        if outcome != "durable":
            state = store.approval_state_now(request_id)
            assert state is not None and state[1] == "abort", state
    finally:
        caplog.handler.removeFilter(observe)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cancelled_write_failed_finish_releases_the_gate(tmp_path, monkeypatch) -> None:
    """A write-failed finish cancelled before it ran still releases the gate."""
    server, writer, lifecycle, request_id = await _approval_session(
        tmp_path, ToolCall("call-1", "read", {"path": str(tmp_path / "input")}),
    )

    async def store_down(store, request_id, decision, **kwargs):
        raise OSError("store down")

    start = lifecycle._start_settlement

    def cancel_finish(record, operation, *args, **kwargs):
        task = start(record, operation, *args, **kwargs)
        if getattr(operation, "__name__", "") == "_finish_record":
            task.cancel()
        return task

    try:
        # test-contract: durability the store is down, so the abort finishes write-failed.
        monkeypatch.setattr(ConversationStore, "resolve_approval_async", store_down)
        # test-contract: seam cancel the write-failed finish before it runs.
        monkeypatch.setattr(lifecycle, "_start_settlement", cancel_finish)
        gate = lifecycle.request_approval_abort(request_id)
        resolution = await await_or_fail(gate, what="release the abort gate")
        assert resolution == {"request_id": request_id, "decision": "abort", "reason": "turn_canceled"}
    finally:
        await close_serve(server, writer)

@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["settles", "fails"])
async def test_cancelled_join_keeps_the_owned_task(caplog, outcome) -> None:
    owner = TaskOwner()
    release = asyncio.Event()
    error = ConversationIntegrityError("private-join-error")

    async def operation() -> str:
        await await_or_fail(release.wait(), what="release the owned task")
        if outcome == "fails":
            raise error
        return "done"

    task = owner.start("key", operation(), "settlement")
    waiter = asyncio.create_task(owner.join(task))
    try:
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(waiter, what="cancel the joiner")
        assert not task.done(), "a cancelled joiner cancelled the owned task"
        release.set()
        await await_or_fail(owner.drain(10), what="drain the owner")
        assert task.done() and not task.cancelled()
    finally:
        release.set()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="clean up the task")


_LIFECYCLE = Path(__file__).parents[1] / "src" / "zeta" / "server" / "approval_lifecycle.py"
# gate futures a settlement resolves for the core; they are not TaskOwner tasks
_GATE_FUTURES = {"admitted"}
_TASK_STARTS = {"_start_settlement", "_install_abort", "_settlement_for_end"}


def test_owned_settlements_are_awaited_only_through_join() -> None:
    """Scope: approval_lifecycle.py. approval_grants.py shields an owned task too,
    but it hands the report to the request through ``disposition`` (the decide pattern).
    """
    found = []
    for node in ast.walk(ast.parse(_LIFECYCLE.read_text())):
        if isinstance(node, ast.Await):
            value = node.value
            if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)) or (
                isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr in _TASK_STARTS
            ):
                found.append((node.lineno, ast.unparse(node)))
        elif (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "asyncio"
        ):
            first = node.args[0] if node.args else None
            if node.func.attr in {"wait", "gather", "as_completed"} or (
                node.func.attr in {"shield", "wait_for", "ensure_future", "create_task"}
                and first is not None and (
                    (isinstance(first, ast.Call) and isinstance(first.func, ast.Attribute)
                     and first.func.attr in _TASK_STARTS)
                    or (not isinstance(first, ast.Call) and ast.unparse(first) not in _GATE_FUTURES)
                )
            ):
                found.append((node.lineno, ast.unparse(node)))
    assert not found, (
        "await an owned approval settlement only through TaskOwner.join, so its owner "
        f"stays the one report of its failure: {found}"
    )
