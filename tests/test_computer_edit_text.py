"""Exact-text mutation through the public computer tool and real render paths."""

import asyncio
import json
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from evals.computer_macos.reset import Desktop
from tests.support.owned import await_or_fail
from tests.test_computer_helper_client import FAKE
from tests.test_computer_tool import _computer_registry
from tests.test_serve_projection import _wire
from zeta.agent.tool_results import validated_tool_result
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.tools.computer.backend import ComputerError
from zeta.tools.computer.mac import MacBackend
from zeta.tui.render import render_event

EDIT_RECEIPT = {"changed_operations": 1, "final_chars": 6, "final_lines": 2, "revision": "a" * 64}
ELEMENT = "00000000-0000-0000-0000-000000000000:1"


def _edit_call(text="private-edit"):
    return ToolCall("edit", "computer", {"action": "edit_text", "element_id": ELEMENT, "edits": [{"append": text}]})


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "message"), [
    ("success", None),
    ("stale", "stale element id"),
    ("unverified", "outcome unverified"),
    ("malformed_utf8", "outcome unverified"),
    ("oversize", "edits exceed"),
])
async def test_edit_text_transaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case, message) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    monkeypatch.setenv("FAKE_COMPUTER_EDIT_REPLY", case)
    backend = Desktop([sys.executable, str(FAKE)])
    call = _edit_call("🙂" * 4_097 if case == "oversize" else "private-edit")
    async with _computer_registry(tmp_path) as registry:
        registry.computer_backend = backend
        result = await registry.execute(call)
    assert result["isError"] is (message is not None), result["content"]
    assert ops.read_text().splitlines() == ["hello", "state", *([] if case == "oversize" else ["ax_action"])]
    assert backend.unsafe is None
    assert "private-" not in json.dumps(result)
    if message:
        assert message in result["content"][0]["text"].lower()
    if message is None or message == "outcome unverified":
        expected = {"edit_receipt": EDIT_RECEIPT} if message is None else {"outcome_unverified": True}
        event = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call,
                            tool_result=validated_tool_result(result, call.id))
        wire = _wire(event, start=False)
        assert wire["tool_call"]["arguments"] == {"action": "edit_text", "element_id": ELEMENT}
        assert expected.items() <= wire["computer"].items()
        assert "private-" not in json.dumps(wire)
        entry = SimpleNamespace(id="entry", type="message", data={"message": {
            "role": "tool", "content": [{"type": "tool_use", "tool_call": call.to_dict()}],
            "tool_result": event.tool_result.to_dict(),
        }})
        history = _history_entry_rows(entry, {}, {}, include_delivery_id=False, fidelity=True,
                                      content_read=False, approval_origin=False)
        assert expected.items() <= history[0]["tool_result"]["structured_content"]["computer"].items()
        assert "private-" not in json.dumps(history)
        rendered = render_event(event)
        assert rendered is not None
        assert (message or "1 changed · 6 chars · 2 lines · rev aaaaaaaaaaaa") in rendered.plain
        assert "private-" not in rendered.plain


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["state", "preflight"])
async def test_cancel_before_edit_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    backend = MacBackend([sys.executable, str(FAKE)])
    entered = asyncio.Event()
    preflight = backend._preflight
    state_checked = False

    async def hold():
        entered.set()
        await asyncio.wait_for(asyncio.Event().wait(), 10)

    async def edit_preflight():
        if state_checked:
            await hold()
        return await preflight()

    state = backend.state

    async def checked_state():
        nonlocal state_checked
        result = await state()
        if phase == "state":
            await hold()
        state_checked = True
        return result

    # test-contract: seam hold actual state or helper preflight before dispatch
    monkeypatch.setattr(backend, "_preflight", edit_preflight)
    monkeypatch.setattr(backend, "state", checked_state)
    async with _computer_registry(tmp_path) as registry:
        registry.computer_backend = backend
        task = asyncio.create_task(registry.execute(_edit_call()))
        try:
            await await_or_fail(entered.wait(), what="pre-dispatch gate reached")
            registry.abort()
            result = await await_or_fail(task, what="edit cancelled before dispatch")
            assert result["isError"] and "cancel" in result["content"][0]["text"].lower()
            assert ops.read_text().splitlines() == ["hello", "state"]
        finally:
            task.cancel()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="cancelled tool drained")


@pytest.mark.asyncio
async def test_cancel_after_edit_dispatch_does_not_stop_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = MacBackend([sys.executable, str(FAKE)])
    entered = asyncio.Event()
    send = Event()
    loop = asyncio.get_running_loop()
    request = backend._client.request
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))

    def queued(op, **args):
        if op == "ax_action":
            loop.call_soon_threadsafe(entered.set)
            assert send.wait(10)
        return request(op, **args)

    # test-contract: seam hold the worker before its real pipe write
    monkeypatch.setattr(backend._client, "request", queued)
    task = asyncio.create_task(backend.edit_text("id", "dev.zeta.fake", [{"append": "x"}]))
    try:
        await await_or_fail(entered.wait(), what="edit queued before helper input")
        task.cancel()
        await asyncio.sleep(0)  # Deliver cancellation while the worker is still gated.
        send.set()
        result = await await_or_fail(asyncio.gather(task, return_exceptions=True), what="queued edit settled")
        assert result == [EDIT_RECEIPT]
        assert ops.read_text().splitlines() == ["hello", "ax_action"]
    finally:
        send.set()
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="worker drained")
        await asyncio.to_thread(backend.close)


@pytest.mark.asyncio
async def test_lost_edit_request_stops_and_drains_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    monkeypatch.setenv("FAKE_COMPUTER_EDIT_REPLY", "block")
    backend = MacBackend([sys.executable, str(FAKE)])
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    submit = loop.run_in_executor
    future = None

    def observe_submit(executor, work, *args):
        nonlocal future
        submitted = submit(executor, work, *args)
        if future is None:
            future = submitted
        return submitted

    read_line = backend._client._read_line

    def awaiting_reply(deadline):
        loop.call_soon_threadsafe(entered.set)
        return read_line(deadline)

    try:
        await await_or_fail(backend.state(), what="helper ready")
        # test-contract: seam lose the settlement future, not the edit's caller
        monkeypatch.setattr(loop, "run_in_executor", observe_submit)
        # test-contract: seam observe that real framing reached the blocking read
        monkeypatch.setattr(backend._client, "_read_line", awaiting_reply)
        task = asyncio.create_task(backend.edit_text(ELEMENT, "dev.zeta.fake", [{"append": "x"}]))
        try:
            await await_or_fail(entered.wait(), what="request written and waiting for reply")
            assert future is not None
            future.cancel()
            with pytest.raises(ComputerError, match="outcome_unverified"):
                await await_or_fail(task, what="lost settlement consumed")
            assert ops.read_text().splitlines() == ["hello", "state", "ax_action"]
            monkeypatch.delenv("FAKE_COMPUTER_EDIT_REPLY")
            await await_or_fail(backend.state(), what="clean helper can restart")
            assert ops.read_text().splitlines()[-2:] == ["hello", "state"]
        finally:
            task.cancel()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="edit drained")
    finally:
        await asyncio.to_thread(backend.close)
