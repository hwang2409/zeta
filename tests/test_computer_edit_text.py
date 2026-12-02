"""Exact-text transactions through the public computer tool and real render paths."""

import asyncio
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from tests.support.owned import await_or_fail
from tests.test_computer_tool import _computer_registry
from tests.test_serve_projection import _wire
from zeta.agent.tool_results import validated_tool_result
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.tools.computer.helper_client import HelperError
from zeta.tools.computer.mac import MacBackend
from zeta.tui.render import render_event


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "message", "writes", "readbacks"), [
    ("success", None, 1, 1),
    ("ambiguous", "text occurs 2 times", 0, 0),
    ("occurrence", None, 1, 1),
    ("missing", "text not found", 0, 0),
    ("overlap", "edit ranges overlap", 0, 0),
    ("stale generation", "stale element id", 0, 0),
    ("stale window", "stale element id", 0, 0),
    ("secure role", "stale element id", 0, 0),
    ("duplicate input", "duplicate edit operation", 0, 0),
    ("oversize input", "edits exceed", 0, 0),
    ("oversize output", "result must fit", 0, 0),
    ("wrong suffix", "required suffix does not match", 0, 0),
    ("write error", "outcome unverified", 1, 0),
    ("readback mismatch", "outcome unverified", 1, 1),
    ("cancel state", "cancel", 0, 0),
    ("cancel preflight", "cancel", 0, 0),
    ("cancel precommit", "kill switch", 0, 0),
    ("cancel write", "outcome unverified", 1, 0),
    ("cancel readback", None, 1, 1),
])
async def test_edit_text_transaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case, message, writes, readbacks) -> None:
    original = "private-anchor\r\nprivate-end\r\n"
    element_id = "00000000-0000-0000-0000-000000000000:1"
    edits = [{"old": "private-anchor", "new": "private-replacement"}]
    if case == "occurrence":
        edits[0]["occurrence"] = 2
    if case == "duplicate input":
        edits *= 2
    if case == "oversize input":
        edits[0]["new"] = "🙂" * 4_097
    receipt = {"changed_operations": 1, "final_chars": 32, "final_lines": 2, "revision": "a" * 64}
    events = []
    committed = original
    entered = asyncio.Event()
    stop = Event()
    loop = asyncio.get_running_loop()
    backend = MacBackend(["unused-test-helper"], preserve_on_cancel=case == "cancel readback")

    async def preflight():
        if case == "cancel preflight" and events:
            entered.set()
            await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
        return {}

    def request(op, **args):
        nonlocal committed
        if op == "state":
            return {"frontmost_bundle_id": "com.example.app", "locked": False, "secure_input": False}
        assert op == "ax_action"
        assert args == {"action": "edit_text", "element_id": element_id,
                        "frontmost_bundle_id": "com.example.app", "edits": edits}
        if case == "cancel precommit":
            loop.call_soon_threadsafe(entered.set)
            assert stop.wait(10)
            raise HelperError("killed", "kill switch")
        if case in {"stale generation", "stale window", "secure role"}:
            raise HelperError("stale_element", "stale element id")
        if not writes:
            raise HelperError("action_refused", message)
        events.append("write")
        committed = original.replace("private-anchor", "private-replacement")
        if case in {"cancel write", "cancel readback"}:
            loop.call_soon_threadsafe(entered.set)
            assert stop.wait(10)
        if case in {"write error", "cancel write"}:
            raise HelperError("outcome_unverified", "AX outcome unknown")
        events.append("readback")
        if case == "readback mismatch":
            raise HelperError("outcome_unverified", "AX outcome unknown")
        return receipt

    original_state = backend.state

    async def state():
        if case == "cancel state":
            entered.set()
            await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
        current = await original_state()
        events.append("state")
        return current

    monkeypatch.setattr(backend, "state", state)
    # test-contract: seam hold helper startup to cancel before any edit request is sent
    monkeypatch.setattr(backend, "_preflight", preflight)
    monkeypatch.setattr(backend._client, "request", request)
    monkeypatch.setattr(backend._client, "signal", lambda _: stop.set())
    call = ToolCall("edit", "computer", {"action": "edit_text", "element_id": element_id, "edits": edits})
    async with _computer_registry(tmp_path) as registry:
        registry.computer_backend = backend
        if case.startswith("cancel"):
            task = asyncio.create_task(registry.execute(call))
            try:
                await await_or_fail(entered.wait(), what="edit reached cancellation checkpoint")
                registry.abort()
                result = await await_or_fail(task, what="edit cancellation settled")
            finally:
                stop.set()
                if not task.done():
                    task.cancel()
                    await await_or_fail(asyncio.gather(task, return_exceptions=True), what="edit task drained")
        else:
            result = await registry.execute(call)

    assert result["isError"] is (message is not None), result["content"]
    assert events.count("write") == writes and events.count("readback") == readbacks
    if not writes:
        assert committed == original
    assert "private-" not in json.dumps(result)
    if message:
        assert message in result["content"][0]["text"].lower()
    if message is None or message == "outcome unverified":
        expected = {"edit_receipt": receipt} if message is None else {"outcome_unverified": True}
        event = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call,
                            tool_result=validated_tool_result(result, call.id))
        wire = _wire(event, start=False)
        assert wire["tool_call"]["arguments"] == {"action": "edit_text", "element_id": element_id}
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
        assert (message or "1 changed · 32 chars · 2 lines · rev aaaaaaaaaaaa") in rendered.plain
        assert "private-" not in rendered.plain
