import asyncio
import json
import sys
from io import StringIO
from types import SimpleNamespace
from typing import Self

import pytest
from rich.console import Console

from evals.computer_macos.reset import Desktop
from zeta.agent.tool_results import validated_tool_result
from zeta.config.settings import ComputerUseConfig
from zeta.core.retention.computer import ComputerScreenshotRetention
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.server.connections import ConnectionRegistry
from zeta.server.event_contract import (
    approval_request,
    assistant_message,
    tool_end,
    tool_output,
    tool_start,
)
from zeta.server.handlers.history_projection import _history_entry_rows
from zeta.server.handlers.registry import session_history
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.server.session_replay.in_flight import InFlightReply
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools.computer.backend import AccessibilitySnapshot
from zeta.tools.computer.fake import FakeBackend
from zeta.tools.computer.mac import MacBackend
from zeta.tools.computer.projection import computer_state
from zeta.tui.render import render_event


def _params(event: str, fields: dict[str, object]) -> bytes:
    return FrameCodec().notification(EventDescriptor(event), "session", **fields)


def test_computer_tool_end_and_history_omit_screenshot_bytes(tmp_path) -> None:
    marker = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAHnOcQAAAAABJRU5ErkJggg=="
    result = ToolResult(
        "shot",
        "screenshot 1x1",
        content_blocks=[
            {"type": "image", "data": marker, "mimeType": "image/png", "width": 1, "height": 1, "size": 70}
        ],
        structured_content={"computer": {"has_screenshot": True, "control": "idle"}},
    )
    call = ToolCall("shot", "computer", {"action": "screenshot"})
    live = _params(
        "tool_end",
        tool_end(
            StreamEvent(
                StreamEventType.TOOL_EXECUTION_END,
                tool_call=call,
                tool_result=result,
                data={},
            )
        ),
    )
    assert marker.encode() not in live
    assert b'"width":1,"height":1,"size":70,"data_omitted":true' in live
    assert b'"control":"idle"' in live

    store = ConversationStore(tmp_path)
    retention = ComputerScreenshotRetention()
    try:
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [],
                tool_result=retention.durable(result),
            )
        )
        entry = store.entry(store.branch_refs()[0])
        rows = _history_entry_rows(entry, {}, fidelity=True)
        encoded = FrameCodec().response("history", {"groups": [rows]})
        assert marker.encode() not in encoded
        assert b'"width":1,"height":1,"size":70,"data_omitted":true' in encoded
        assert b'"control":"idle"' in encoded
    finally:
        store.close()


def test_live_projection_golden_params_are_byte_exact() -> None:
    call = ToolCall("call", "bash", {"command": "printf 'x'"})
    cases = [
        (
            "assistant_message",
            assistant_message(
                StreamEvent(
                    StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, []),
                )
            ),
            b'{"jsonrpc":"2.0","method":"event","params":{"event":"assistant_message","session_id":"session","message":{"role":"assistant","content":[]}}}\n',
        ),
        (
            "tool_start",
            tool_start(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_START,
                    tool_call=call,
                    data={"x": None},
                )
            ),
            b'{"jsonrpc":"2.0","method":"event","params":{"event":"tool_start","session_id":"session","tool_call":{"id":"call","name":"bash","arguments":{"command":"printf \'x\'"}},"data":{"x":null}}}\n',
        ),
        (
            "tool_output",
            tool_output(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_UPDATE,
                    tool_call=None,
                    delta=None,
                    data={},
                )
            ),
            b'{"jsonrpc":"2.0","method":"event","params":{"event":"tool_output","session_id":"session","tool_call":null,"output":"","data":{}}}\n',
        ),
        (
            "tool_end",
            tool_end(
                StreamEvent(
                    StreamEventType.TOOL_EXECUTION_END,
                    tool_call=call,
                    tool_result=ToolResult("call", "done", False),
                    data={},
                )
            ),
            b'{"jsonrpc":"2.0","method":"event","params":{"event":"tool_end","session_id":"session","tool_call":{"id":"call","name":"bash","arguments":{"command":"printf \'x\'"}},"tool_result":{"tool_call_id":"call","content":"done","is_error":false},"data":{}}}\n',
        ),
    ]
    for name, fields, expected in cases:
        assert _params(name, fields) == expected


def _computer_event(control: str, *, action: str = "type", bundle: object = "com.example.app", shortcut: object = "ctrl+opt+cmd+esc") -> StreamEvent:
    arguments = {"action": action, "text": "secret input"}
    if action == "batch":
        arguments = {"action": "batch", "actions": [{"action": "type", "text": "secret input"}, {"action": "key", "text": "TAB"}]}
    call = ToolCall("computer-call", "computer", arguments)
    structured = {
        "computer": {
            "action": action,
            "control": control,
            "kill_switch": shortcut,
            "frontmost_bundle_id": bundle,
            "has_screenshot": True,
            "thumbnail": "raw-base64",
            **({"ax_elements": 3, "ax_partial": True} if action == "observe" else {}),
            **({"batch_total": 2, "batch_completed": 1, "stopped_index": 1, "stopped_action": "key"} if action == "batch" else {}),
        },
        "unrelated": "private result",
    }
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(
            "computer-call",
            "private result",
            control != "idle",
            content_blocks=[
                {"type": "text", "text": "private result"},
                {"type": "image", "data": "raw-base64", "mimeType": "image/png"},
            ],
            structured_content=structured,
        ),
        data={"unrelated": "private event"},
    )


def _wire(event: StreamEvent, *, start: bool) -> dict[str, object]:
    descriptor = EventDescriptor.TOOL_START if start else EventDescriptor.TOOL_END
    fields = tool_start(event) if start else tool_end(event)
    frame = FrameCodec().notification(descriptor, "session", **fields)
    assert frame is not None
    return json.loads(frame)["params"]


def test_computer_start_end_frame_projection_is_bounded_and_uses_existing_names() -> None:
    for control in ("active", "idle", "denied", "killed"):
        end_event = _computer_event(control)
        start_event = StreamEvent(
            StreamEventType.TOOL_EXECUTION_START,
            tool_call=end_event.tool_call,
            data={"unrelated": "private event"},
        )
        start = _wire(start_event, start=True)
        end = _wire(end_event, start=False)

        assert start["event"] == "tool_start"
        assert end["event"] == "tool_end"
        assert start["computer"] == {
            "action": "type",
            "control": "active",
        }
        assert end["computer"] == {
            "action": "type",
            "control": control,
            "kill_switch": "ctrl+opt+cmd+esc",
            "frontmost_bundle_id": "com.example.app",
        }
        assert start["tool_call"]["arguments"] == {"action": "type"}
        assert end["tool_call"]["arguments"] == {"action": "type"}
        assert end["tool_result"] == {
            "tool_call_id": "computer-call",
            "is_error": control != "idle",
            "content_blocks": [
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "size": 7,
                    "data_omitted": True,
                }
            ],
        }
        wire_text = json.dumps((start, end))
        for excluded in ("secret input", "raw-base64", "thumbnail", "private result", "private event", "has_screenshot"):
            assert excluded not in wire_text


def test_computer_projection_omits_malformed_optional_values_and_extras() -> None:
    event = _computer_event("denied", bundle="b" * 20_000, shortcut={"bad": True})
    oversized = _wire(event, start=False)
    assert oversized["computer"] == {"action": "type", "control": "denied"}
    assert event.tool_result is not None
    event = StreamEvent(
        event.type,
        tool_call=event.tool_call,
        tool_result=ToolResult(
            event.tool_result.tool_call_id,
            event.tool_result.content,
            event.tool_result.is_error,
            content_blocks=event.tool_result.content_blocks,
            structured_content={
                "computer": "malformed",
                "oversized": "x" * 20_000,
                "thumbnail": "raw-base64",
            },
        ),
    )
    params = _wire(event, start=False)
    assert params["computer"] == {"action": "type", "control": "idle"}
    assert len(json.dumps(params)) < 1000


@pytest.mark.parametrize("action", ["type", "observe", "batch"])
def test_computer_history_matches_live_state_and_stubs_images(action: str) -> None:
    event = _computer_event("idle" if action == "observe" else "denied", action=action, bundle="com.example.app")
    live = _wire(event, start=False)
    result = event.tool_result
    assert result is not None
    entry = SimpleNamespace(
        id="entry",
        type="message",
        data={
            "message": {
                "role": "tool",
                "content": [{"type": "tool_use", "tool_call": event.tool_call.to_dict()}],
                "tool_result": result.to_dict(),
            }
        },
    )
    rows = _history_entry_rows(
        entry,
        {},
        {},
        include_delivery_id=False,
        fidelity=True,
        content_read=False,
        approval_origin=False,
    )
    history_result = rows[0]["tool_result"]
    assert history_result["structured_content"] == {"computer": live["computer"]}
    assert history_result["content_blocks"] == [
        {"type": "image", "mimeType": "image/png", "size": 7, "data_omitted": True}
    ]
    history_wire = json.dumps(rows)
    assert "raw-base64" not in history_wire
    assert "private result" not in history_wire
    if action == "batch":
        assert _wire(event, start=True)["computer"]["batch_total"] == 2
        assert live["computer"] == {
            "action": "batch", "control": "denied", "kill_switch": "ctrl+opt+cmd+esc", "frontmost_bundle_id": "com.example.app",
            "batch_total": 2, "batch_completed": 1, "stopped_index": 1, "stopped_action": "key",
        }
        approval = json.loads(_params("approval_request", approval_request({"request_id": "batch", "tool_call": event.tool_call.to_dict()})))
        assert approval["params"]["tool_call"]["arguments"] == {"action": "batch", "actions": [{"action": "type"}, {"action": "key"}]}
        assert "secret input" not in history_wire + json.dumps(live) + json.dumps(approval)
    if action == "observe":
        assert live["computer"]["ax_elements"] == 3
        assert live["computer"]["ax_partial"] is True
        assert "private result" not in json.dumps(live)
        output = StringIO()
        Console(file=output, width=80, force_terminal=False).print(render_event(event))
        assert "observe · idle · AX: 3 elements (partial)" in output.getvalue()
        assert "private result" not in output.getvalue()


@pytest.mark.asyncio
async def test_read_text_counts_reach_tui_and_serve_without_document_text(tmp_path) -> None:
    backend = FakeBackend(snapshot=AccessibilitySnapshot([{"id": "", "role": "AXTextArea", "value": "DOC-private\nline two"}]))
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty(),
                            computer=ComputerUseConfig(enabled=True, default_app_access="allow"))
    registry.computer_backend = backend
    try:
        observation = await registry.execute(ToolCall("obs", "computer", {"action": "observe"}))
        element_id = observation["content"][-1]["text"].splitlines()[1].split()[0]
        call = ToolCall("read", "computer", {"action": "read_text", "element_id": element_id})
        result = validated_tool_result(await registry.execute(call), call.id)
    finally:
        await registry.close()
    event = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result)
    expected = {
        "action": "read_text", "control": "idle", "kill_switch": "ctrl+opt+cmd+esc", "frontmost_bundle_id": "com.example.app",
        "text_lines": [1, 2, 2], "text_chars": 20, "text_complete": True, "element_id": element_id,
    }
    live = _wire(event, start=False)
    assert live["computer"] == expected
    durable = ComputerScreenshotRetention().durable(result)
    entry = SimpleNamespace(id="entry", type="message", data={"message": {
        "role": "tool", "content": [{"type": "tool_use", "tool_call": call.to_dict()}], "tool_result": durable.to_dict(),
    }})
    rows = _history_entry_rows(entry, {}, {}, include_delivery_id=False, fidelity=True, content_read=False, approval_origin=False)
    # History carries the element id in the call arguments, as for element actions.
    assert rows[0]["tool_result"]["structured_content"] == {"computer": {k: v for k, v in expected.items() if k != "element_id"}}
    output = StringIO()
    Console(file=output, width=120, force_terminal=False).print(render_event(event))
    assert f"read_text · idle · read lines 1-2 of 2 · element {element_id[:8]}:1" in output.getvalue()
    assert "DOC-private" in result.content
    assert "DOC-private" not in json.dumps([live, rows]) + output.getvalue()
    for bad in ({"text_lines": [2, 1, 2]}, {"text_lines": [1, 1, 1], "text_chars": 0}, {"text_chars": 262_145}, {"text_complete": "yes"}):
        state = {**result.structured_content["computer"], **bad}
        assert "text_lines" not in computer_state("computer", call.arguments, {"computer": state}, running=False)


@pytest.mark.asyncio
async def test_child_history_does_not_inherit_parent_computer_state(tmp_path) -> None:
    parent = ConversationStore(tmp_path, session_id="parent")
    child = ConversationStore(tmp_path, session_id="child")
    call = ToolCall("parent-computer", "computer", {"action": "screenshot"})
    parent.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    parent.append_message(
        Message(
            MessageRole.TOOL_RESULT,
            [],
            tool_result=ToolResult(
                call.id,
                "parent private result",
                structured_content={
                    "computer": {
                        "action": "screenshot",
                        "control": "denied",
                        "frontmost_bundle_id": "com.parent.secret",
                    }
                },
            ),
        )
    )
    child.append_message(
        Message(MessageRole.ASSISTANT, [TextContent("child-only content")])
    )

    runtime = SimpleNamespace(
        session_id=child.session_id,
        opened=SimpleNamespace(store=child),
    )

    class Use:
        is_view = False

        def __init__(self) -> None:
            self.runtime = runtime

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def transfer_to(self, _completion: object) -> None:
            return None

    class Controllers:
        def selected(self, _connection: object, session_id: str) -> Use:
            assert session_id == child.session_id
            return Use()

        def require_current(self, *_args: object) -> None:
            return None

    class Connection:
        def __init__(self) -> None:
            self.server = SimpleNamespace(runtime=runtime, controllers=Controllers())

        async def close(self) -> None:
            return None

    connection = Connection()
    connections = ConnectionRegistry(asyncio.get_running_loop(), InFlightReply)
    connections.register(connection)
    try:
        connections.negotiate_role(
            connection,
            "controller",
            "1.0",
            frozenset({"session_history_fidelity"}),
        )
        connection.connections = connections
        result = await session_history(
            connection,
            "child-history",
            {"session_id": child.session_id},
            None,
        )
        response = json.loads(FrameCodec().response("child-history", result))
    finally:
        await connections.aclose()
        parent.close()
        child.close()

    wire = json.dumps(response)
    assert "child-only content" in wire
    assert "computer" not in wire
    assert "denied" not in wire
    assert "com.parent.secret" not in wire
    assert "parent private result" not in wire


def test_bounded_tool_output_golden_matches_origin_main() -> None:
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_UPDATE,
        tool_call=None,
        delta="x" * 9000,
        data={},
    )
    expected = b'{"jsonrpc":"2.0","method":"event","params":{"event":"tool_output","session_id":"session","tool_call":null,"output":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx... [truncated: 1000 bytes]","data":{}}}\n'
    assert _params("tool_output", tool_output(event)) == expected


@pytest.mark.parametrize("action", ["set_value", "select_text"])
def test_element_action_renders_target_without_disclosing_text(action: str) -> None:
    element_id = "10000000-0000-0000-0000-000000000000:12"
    call = ToolCall("element", "computer", {"action": action, "element_id": element_id, "text": "private input"})
    # Only set_value reads back a value; a stray flag on select_text is not projected.
    computer = {"action": action, "value_differs": True}
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, "private result", structured_content={"computer": computer}),
    )
    live = _wire(event, start=False)
    assert live["computer"]["element_id"] == element_id
    assert live["computer"].get("value_differs") is (True if action == "set_value" else None)
    assert live["tool_call"]["arguments"] == {"action": action, "element_id": element_id}
    entry = SimpleNamespace(
        id="entry", type="message", data={"message": {"role": "assistant", "content": [
            {"type": "tool_use", "tool_call": call.to_dict()}
        ]}},
    )
    history = _history_entry_rows(entry, {}, {}, include_delivery_id=False, fidelity=True, content_read=False, approval_origin=False)
    history_call = history[0]["content"][0]["tool_call"]
    assert history_call["arguments"] == live["tool_call"]["arguments"]
    assert history_call["arguments_truncated"] is True
    output = StringIO()
    Console(file=output, width=80, force_terminal=False).print(render_event(event))
    terminal = output.getvalue()
    label = "set_value · idle · element 10000000:12 · value differs" if action == "set_value" else "select_text · idle · element 10000000:12"
    assert label in terminal
    assert "private input" not in json.dumps((live, history, terminal))


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [MacBackend, Desktop])
@pytest.mark.parametrize(("code", "message"), [
    ("secure_input", "secure input is enabled"),
    ("not_permitted", "frontmost app changed during AX action"),
])
async def test_ax_write_completed_even_when_helper_blocks_capture(tmp_path, backend, code: str, message: str) -> None:
    helper = """
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "hello":
        reply = {"ok": True, "accessibility": True, "screen_recording": True, "kill_switch": True}
    elif req["op"] == "state":
        reply = {"ok": True, "frontmost_bundle_id": "dev.zeta.fake", "locked": False, "secure_input": False}
    elif req["op"] == "fingerprint":
        reply = {"ok": True, "token": 1}
    elif req["op"] == "ax_action":
        reply = {"ok": False, "error": {"code": sys.argv[1], "message": sys.argv[2], "completed": True}}
    else:
        raise AssertionError(req["op"])
    print(json.dumps({"id": req["id"], **reply}), flush=True)
"""
    registry = ToolRegistry(
        tmp_path, skill_catalog=SkillCatalog.empty(), computer=ComputerUseConfig(enabled=True, default_app_access="allow"),
    )
    registry.computer_backend = backend([sys.executable, "-c", helper, code, message])
    call = ToolCall("press", "computer", {"action": "press", "element_id": "10000000-0000-0000-0000-000000000000:12"})
    try:
        result = validated_tool_result(await registry.execute(call), call.id)
    finally:
        await registry.close()
    assert not result.is_error, result.content
    assert "press done; screenshot failed" in result.content and "observe" in result.content
    assert not any(block["type"] == "image" for block in result.content_blocks or ())
    event = StreamEvent(StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=result)
    live = _wire(event, start=False)
    assert live["tool_result"] == {"tool_call_id": "press", "is_error": False}
    output = StringIO()
    Console(file=output, width=100, force_terminal=False).print(render_event(event))
    assert "press · idle · element 10000000:12" in output.getvalue()
