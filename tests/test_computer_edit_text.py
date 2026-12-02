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
from tests.test_computer_mac_backend import _compose
from tests.test_computer_tool import _computer_registry
from tests.test_serve_projection import _wire
from zeta.agent.tool_results import validated_tool_result
from zeta.config.settings import ComputerUseConfig
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.runtime import execution
from zeta.runtime.cleanup import close_session
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.tools.computer import mac as mac_module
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
    released = asyncio.Event()

    async def hold():
        entered.set()
        await asyncio.wait_for(released.wait(), 10)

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
            released.set()
            result = await await_or_fail(task, what="edit cancelled before dispatch")
            assert ops.read_text().splitlines() == ["hello", "state"]
            assert result["isCanceled"] is True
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
@pytest.mark.parametrize("mode", ["success", "unverified"])
async def test_registry_abort_delivers_committed_edit_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode) -> None:
    backend = MacBackend([sys.executable, str(FAKE)])
    entered = asyncio.Event()
    send = Event()
    loop = asyncio.get_running_loop()
    request = backend._client.request
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    monkeypatch.setenv("FAKE_COMPUTER_EDIT_REPLY", mode)
    monkeypatch.setattr(execution, "HANDLER_CANCEL_DRAIN_SECONDS", 0.01)

    def queued(op, **args):
        if op == "ax_action":
            loop.call_soon_threadsafe(entered.set)
            assert send.wait(10)
        return request(op, **args)

    # test-contract: seam hold the real worker before it writes to the pipe
    monkeypatch.setattr(backend._client, "request", queued)
    async with _computer_registry(tmp_path) as registry:
        registry.computer_backend = backend
        task = asyncio.create_task(registry.execute(_edit_call()))
        try:
            await await_or_fail(entered.wait(), what="edit committed before pipe write")
            registry.abort()
            done, _ = await asyncio.wait({task}, timeout=0.2)
            assert not done, f"registry returned before committed edit settled: {task.result()}"
            send.set()
            result = await await_or_fail(task, what="terminal edit receipt delivered")
            computer = result["structuredContent"]["computer"]
            if mode == "success":
                assert not result["isError"]
                assert EDIT_RECEIPT.items() <= computer.items()
            else:
                assert result["isError"] and computer["outcome_unverified"] is True
            assert ops.read_text().splitlines() == ["hello", "state", "ax_action"]
        finally:
            send.set()
            await await_or_fail(asyncio.gather(task, return_exceptions=True), what="registry execution drained")
            await asyncio.to_thread(backend.close)


@pytest.mark.asyncio
async def test_confined_edit_transport_loss_requires_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    monkeypatch.setenv("FAKE_COMPUTER_EDIT_REPLY", "malformed_utf8")
    backend = Desktop([sys.executable, str(FAKE)])
    async with _computer_registry(tmp_path) as registry:
        registry.computer_backend = backend
        try:
            edit = await registry.execute(_edit_call())
            assert edit["isError"] and edit["structuredContent"]["computer"]["outcome_unverified"] is True
            observe = await registry.execute(ToolCall("observe", "computer", {"action": "observe"}))
            assert observe["isError"] and "restart the confined eval trial/session" in observe["content"][0]["text"]
            assert ops.read_text().splitlines() == ["hello", "state", "ax_action"]
        finally:
            await asyncio.to_thread(backend.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["block", "malformed_utf8"])
async def test_edit_transport_loss_restarts_for_next_observation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    monkeypatch.setenv("FAKE_COMPUTER_EDIT_REPLY", mode)
    backend = MacBackend([sys.executable, str(FAKE)])
    try:
        await await_or_fail(backend.state(), what="helper ready")
        # test-contract: seam shorten the real transport deadline, still exercise pipe/selector timeout
        monkeypatch.setattr(backend._client, "_timeout", 0.3)
        with pytest.raises(ComputerError, match="outcome_unverified"):
            await await_or_fail(backend.edit_text(ELEMENT, "dev.zeta.fake", [{"append": "x"}]), what="edit transport lost")
        await await_or_fail(backend.state(), what="observation restarts the helper")
        assert ops.read_text().splitlines() == ["hello", "state", "ax_action", "hello", "state"]
    finally:
        await asyncio.to_thread(backend.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct close", "session close", "lost wrapper"])
async def test_close_drains_edit_before_replacing_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode) -> None:
    ops = tmp_path / "ops"
    monkeypatch.setenv("FAKE_COMPUTER_OPS", str(ops))
    backend = MacBackend([sys.executable, str(FAKE)])
    loop = asyncio.get_running_loop()
    entered, closing = asyncio.Event(), asyncio.Event()
    send = Event()
    request, close = backend._client.request, backend.close

    def held(op, **args):
        if op == "ax_action":
            loop.call_soon_threadsafe(entered.set)
            assert send.wait(10)
        return request(op, **args)

    wrap_future = asyncio.wrap_future
    wrapped = []

    def observe_wrapper(worker):
        request_wrapper = wrap_future(worker)
        wrapped.append(request_wrapper)
        return request_wrapper

    def close_backend():
        loop.call_soon_threadsafe(closing.set)
        close()

    # test-contract: seam hold the edit before the real client lock and witness close entry
    monkeypatch.setattr(backend._client, "request", held)
    monkeypatch.setattr(backend, "close", close_backend)
    if mode == "lost wrapper":
        # test-contract: seam cancel the asyncio wrapper while its actual worker is still held
        monkeypatch.setattr(asyncio, "wrap_future", observe_wrapper)
    monkeypatch.setattr(mac_module, "make_mac_backend", lambda _config=None: backend)
    runtime = await asyncio.to_thread(
        _compose, tmp_path, ComputerUseConfig(enabled=True, default_app_access="allow")
    ) if mode == "session close" else None
    await await_or_fail(backend.state(), what="original helper ready")
    edit = asyncio.create_task(backend.edit_text(ELEMENT, "dev.zeta.fake", [{"append": "x"}]))
    shutdown = None
    try:
        await await_or_fail(entered.wait(), what="submitted edit held before client lock")
        if mode == "lost wrapper":
            wrapped[0].cancel()
            draining = edit
        else:
            shutdown = asyncio.create_task(close_session(runtime.loop) if runtime else asyncio.to_thread(backend.close))
            await await_or_fail(closing.wait(), what="backend close entered")
            draining = shutdown
        done, _ = await asyncio.wait({draining}, timeout=0.25)
        assert not done, "helper close returned while its submitted edit was still held"
        send.set()
        if mode == "lost wrapper":
            with pytest.raises(ComputerError, match="outcome_unverified"):
                await await_or_fail(edit, what="lost wrapper drains actual worker")
        else:
            assert await await_or_fail(edit, what="edit settles on original helper") == EDIT_RECEIPT
            await await_or_fail(shutdown, what="close drains original helper")
        await await_or_fail(backend.state(), what="replacement helper ready")
        assert ops.read_text().splitlines() == ["hello", "state", "ax_action", "hello", "state"]
    finally:
        send.set()
        await await_or_fail(asyncio.gather(edit, *([shutdown] if shutdown else []), return_exceptions=True), what="workers drained")
        if runtime and shutdown is None:
            await close_session(runtime.loop)
        await asyncio.to_thread(close)
