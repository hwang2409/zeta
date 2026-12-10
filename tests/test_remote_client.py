from __future__ import annotations

import asyncio
import errno
import json
import os
import queue
import re
import signal
import sys
import threading
from asyncio import unix_events
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from tests.support.fake_backend import FakeBackend
from tests.support.owned import owned_app
from zeta.core.checkpoints import ConversationEntry
from zeta.core.store import ConversationStore
from zeta.protocol import host_context
from zeta.protocol.types import (
    ImageContent,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.remote import transport as transport_module
from zeta.remote.client import RemoteSessionClient
from zeta.remote.discovery import split_target, validate_host
from zeta.remote.transport import RemoteTransport, TransportItem, remote_bridge_command
from zeta.remote.wire import (
    SERVER_CLOSED,
    BoundedLineDecoder,
    RemoteWireError,
    decode_line,
)
from zeta.runtime.loop import AgentLoop
from zeta.server import event_contract
from zeta.server.handlers.history import replay_history
from zeta.server.handlers.history_projection import HISTORY_GROUP_TRUNCATED
from zeta.server.protocol import (
    MAX_FRAME_BYTES,
    EventDescriptor,
    FrameCodec,
    negotiated_features,
)
from zeta.skills import SkillCatalog
from zeta.tui.app import FullScreenPromptSession, TUIApp
from zeta.tui.slash_handlers.remote import RemoteViewMixin, RemoteViewState


def test_remote_target_and_shell_validation() -> None:
    assert split_target("home:abc") == ("home", "abc")
    with pytest.raises(ValueError):
        validate_host("bad host")
    with pytest.raises(ValueError):
        split_target("home:a/b")
    command = remote_bridge_command("attach", "abc")
    assert 'command -v zeta' in command
    assert '"$HOME/.local/bin/zeta"' in command
    with pytest.raises(ValueError):
        remote_bridge_command("attach", "a;b")


def test_remote_line_decoder_bounds_frames_split_across_chunks() -> None:
    decoder = BoundedLineDecoder()
    assert decoder.feed(b'{"a":') == []
    assert decoder.feed(b'1}\n\n{"b":2}\n') == [b'{"a":1}', b'{"b":2}']
    # the bound is the serve frame limit: a full history page from the server fits.
    assert BoundedLineDecoder().feed(b"x" * MAX_FRAME_BYTES + b"\n") == [b"x" * MAX_FRAME_BYTES]
    with pytest.raises(RemoteWireError):
        BoundedLineDecoder().feed(b"x" * (MAX_FRAME_BYTES + 1))
    with pytest.raises(RemoteWireError):
        BoundedLineDecoder().feed(b"x" * (MAX_FRAME_BYTES + 1) + b"\n")
    # a deeply nested frame fits the size bound but overflows the json parser's recursion.
    with pytest.raises(RemoteWireError):
        decode_line(b"[" * 100_000 + b"]" * 100_000)


def _scripted_transport(attach_lines: list[bytes], *, exit_after: bool = True):
    rows = b"".join(
        b'{"kind":"session","session_id":"%s","name":"%s","state":"idle"}\n' % (sid, sid)
        for sid in (b"abc123", b"def456")
    )

    class Transport:
        def __init__(self, host: str, *, callback, **_: object) -> None:
            self.callback = callback

        def start(self, command: str) -> None:
            if "attach" not in command:
                self.callback(TransportItem("stdout", rows))
                self.callback(TransportItem("exit", b"0"))
                return
            for line in attach_lines:
                self.callback(TransportItem("stdout", line))
            if exit_after:
                self.callback(TransportItem("exit", b"0"))

        def send(self, data: bytes) -> None:
            return None

        async def close_async(self) -> None:
            return None

    return Transport


def _entry(data: dict[str, object]) -> ConversationEntry:
    return ConversationEntry(1, "row-1", None, "main", "x", data)


def _server_fields(descriptor: EventDescriptor) -> dict[str, object]:
    """Payload of one event as the server builds it, with event_contract's own builders."""
    call = ToolCall("call-1", "bash", {"command": "ls"})
    builders = {
        EventDescriptor.ASSISTANT_DELTA: lambda: {"delta": "hi", "kind": "assistant"},
        EventDescriptor.ASSISTANT_MESSAGE: lambda: event_contract.assistant_message(StreamEvent(
            StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, [TextContent("done")]))),
        EventDescriptor.TOOL_START: lambda: event_contract.tool_start(
            StreamEvent(StreamEventType.TOOL_EXECUTION_START, tool_call=call), fidelity=True),
        EventDescriptor.TOOL_OUTPUT: lambda: event_contract.tool_output(
            StreamEvent(StreamEventType.TOOL_EXECUTION_UPDATE, tool_call=call, delta="chunk"), fidelity=True),
        EventDescriptor.TOOL_END: lambda: event_contract.tool_end(StreamEvent(
            StreamEventType.TOOL_EXECUTION_END, tool_call=call, tool_result=ToolResult("call-1", "ok")), fidelity=True),
        EventDescriptor.CONFIG_CHANGED: lambda: event_contract.config_changed_wire_fields(
            StreamEvent(StreamEventType.CONFIG_CHANGED, data={"message": "model changed"})),
        EventDescriptor.DELIVERY_STATUS: lambda: event_contract.delivery_status_row(
            _entry({"status": "accepted", "delivery_id": "d1"})),
        EventDescriptor.SERVED_TURN_END: lambda: event_contract.served_turn_end_row(
            _entry({"turn_id": "t1", "reason": "completed"})),
        EventDescriptor.APPROVAL_REQUEST: lambda: event_contract.approval_request(
            {"approval_id": "a1", "tool_call": call.to_dict(), "summary": "run ls"}),
        EventDescriptor.APPROVAL_END: lambda: event_contract.approval_end({"approval_id": "a1", "decision": "approved"}),
        EventDescriptor.ERROR: lambda: {"error": {"code": "boom", "message": "remote failed"}},
    }
    for name, wire in event_contract.NOTIFICATION_WIRE_EVENTS.items():
        builders[wire] = lambda name=name: {"data": event_contract.notification_payload({"kind": name, "text": "x"})}
    # events built inline in control.py: a payload with keys this client has never seen.
    fields = builders.get(descriptor, lambda: {"data": {"future": True}, "added_in_a_newer_zeta": [1, 2]})()
    # like delivery.py, the server drops a row's own "event" key when it publishes the row.
    return {**{key: value for key, value in fields.items() if key != "event"}, "future_key": {"nested": "value"}}


def _history_frame() -> bytes:
    """A history reply with the server's projected system rows next to a plain user row."""
    rows = [
        {"id": "u1", "role": "user", "content": [{"type": "text", "text": "hi"}], "added_in_a_newer_zeta": 1},
        event_contract.delivery_status_row(_entry({"status": "accepted", "delivery_id": "d1"})),
        event_contract.served_turn_end_row(_entry({"turn_id": "t1", "reason": "completed"})),
    ]
    return json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"messages": rows}}).encode() + b"\n"


@pytest.mark.asyncio
async def test_every_server_event_frame_decodes_or_is_ignored_never_fatal() -> None:
    codec = FrameCodec()
    frames = [
        bytes(codec.notification(descriptor, "abc123", **_server_fields(descriptor)))
        for descriptor in EventDescriptor
    ] + [_history_frame(), b'{"jsonrpc":"2.0","method":"event","params":{"event":"invented_after_this_client"}}\n']
    client = RemoteSessionClient(Path("/tmp/remote-test"), transport_factory=_scripted_transport(frames))
    await client.attach("home", "abc123")
    events: list[StreamEvent] = []
    try:
        while not isinstance(event := await asyncio.wait_for(client.next_event(), 10), str):
            events.append(event)
    finally:
        await client.detach()
    # the server_closing frame names why the link ends; no frame is fatal
    assert event == SERVER_CLOSED, f"a real server frame ended the remote view: {event}"
    deltas = [item.delta for item in events if item.type is StreamEventType.TOOL_EXECUTION_UPDATE]
    assert deltas == ["chunk"], "tool_output.output must reach the view as the tool delta"
    assert {StreamEventType.TOOL_EXECUTION_START, StreamEventType.TOOL_EXECUTION_END, StreamEventType.MESSAGE_END} <= {
        item.type for item in events
    }


@pytest.mark.asyncio
async def test_fatal_frame_closes_transport_before_consumer_drains() -> None:
    frame = bytes(FrameCodec().notification(EventDescriptor.ASSISTANT_DELTA, "abc123", delta="hi"))
    transport = _scripted_transport([frame * 256 + b"not json\n"], exit_after=False)
    closed = asyncio.Event()

    class ClosingTransport(transport):
        async def close_async(self) -> None:
            closed.set()

    client = RemoteSessionClient(Path("/tmp/remote-test"), transport_factory=ClosingTransport)
    await client.attach("home", "abc123")
    try:
        # Let the scheduled transport callbacks and consumer run without reading an event.
        await asyncio.sleep(0)
        assert closed.is_set(), "a full consumer queue blocked transport close"
        while not isinstance(event := await asyncio.wait_for(client.next_event(), 10), str):
            pass
        assert event == "fatal: invalid remote frame"
    finally:
        await client.detach()


@pytest.mark.asyncio
async def test_attach_ignores_hello_result_before_history() -> None:
    frames = [
        b'{"jsonrpc":"2.0","id":1,"result":{"protocol_version":"1.1"}}\n',
        b'{"jsonrpc":"2.0","method":"event","params":{"event":"usage","usage":{"input_tokens":1}}}\n',
        b'{"jsonrpc":"2.0","id":2,"result":{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}}\n',
    ]
    client = RemoteSessionClient(Path("/tmp/remote-test"), transport_factory=_scripted_transport(frames, exit_after=False))
    await client.attach("home", "abc123")
    try:
        event = await asyncio.wait_for(client.next_event(), 10)
        assert event.type.value == "message_end"
    finally:
        await client.detach()


@pytest.mark.asyncio
async def test_configured_remote_keeps_ssh_user_and_port(tmp_path: Path) -> None:
    (tmp_path / "settings.toml").write_text('[remotes]\nlaptop = "ssh://henry@laptop:2222"\n')
    seen: list[tuple[str, object]] = []
    base = _scripted_transport([])

    def factory(host: str, **kwargs: object):
        seen.append((host, kwargs.get("port")))
        return base(host, **kwargs)

    rows, _ = await RemoteSessionClient(tmp_path, transport_factory=factory).discover()
    assert [row.host for row in rows] == ["laptop", "laptop"]
    assert seen == [("henry@laptop", 2222)], f"ssh target lost the URL's user or port: {seen}"


@pytest.mark.asyncio
async def test_two_aliases_of_one_machine_list_each_session_once(tmp_path: Path) -> None:
    base = _scripted_transport([])

    class SameMachine(base):
        def start(self, command: str) -> None:
            # the bridge's list output: the host line names the machine, rows follow.
            self.callback(TransportItem("stdout", b'{"kind":"host","bridge_version":1,"machine_id":"m1"}\n'))
            super().start(command)

    rows, errors = await RemoteSessionClient(tmp_path, transport_factory=SameMachine).discover(("alias-a", "alias-b"))
    assert errors == ()
    assert [row.session_id for row in rows] == ["abc123", "def456"], rows
    assert {row.machine_id for row in rows} == {"m1"}


def test_attach_history_replays_prompt_text_and_named_tool_card(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    try:
        call = ToolCall("call-1", "bash", {"command": "echo streamed-line-1"})
        store.append_message(with_message_origin(
            Message(MessageRole.USER, [TextContent("hello remote")]), MessageOrigin.USER))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("running a command now."), ToolUseContent(call)]))
        store.append_message(Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult("call-1", "streamed-line-1")))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("after the tool.")]))
        # the rows the host's serve sends for session_history_and_subscribe.
        result, _, _ = replay_history(SimpleNamespace(opened=SimpleNamespace(store=store)), include_delivery_id=False,
                                      fidelity=True, content_read=False, served_turn_end=False)
    finally:
        store.close()
    frame = json.dumps({"jsonrpc": "2.0", "id": 2, "result": result}).encode()
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for event in decode_line(frame):
        state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    for expected in ("hello remote", "running a command now.", "bash echo streamed-line-1", "streamed-line-1", "after the tool."):
        assert expected in rendered, f"attach history lost {expected!r}:\n{rendered}"


def test_attach_history_keeps_user_rows_with_images(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    try:
        png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        image = ImageContent(png, "image/png", str(tmp_path / "attachments" / "a" / "shot.png"), 68)
        store.append_message(with_message_origin(
            Message(MessageRole.USER, [TextContent("see this image"), image]), MessageOrigin.USER))
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("nice image.")]))
        result, _, _ = replay_history(SimpleNamespace(opened=SimpleNamespace(store=store)), include_delivery_id=False,
                                      fidelity=True, content_read=False, served_turn_end=False)
    finally:
        store.close()
    frame = json.dumps({"jsonrpc": "2.0", "id": 2, "result": result}).encode()
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for event in decode_line(frame):
        state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    for expected in ("see this image", "nice image."):
        assert expected in rendered, f"attach history lost {expected!r}:\n{rendered}"


def test_attach_history_shows_the_host_context_row(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    try:
        context = host_context.validate({"label": "NM-174 · ticket", "data": {"id": "NM-174"}})
        store.append_message(host_context.attach(with_message_origin(
            Message(MessageRole.USER, [TextContent("what blocks this?")]), MessageOrigin.USER), context))
        result, _, _ = replay_history(SimpleNamespace(opened=SimpleNamespace(store=store)), include_delivery_id=False,
                                      fidelity=True, content_read=False, served_turn_end=False)
    finally:
        store.close()
    frame = json.dumps({"jsonrpc": "2.0", "id": 2, "result": result}).encode()
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for event in decode_line(frame):
        state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    assert "what blocks this?" in rendered
    assert f"context · NM-174 · ticket · {host_context.size(context)} bytes" in rendered
    assert '"id"' not in rendered


def test_attach_history_renders_system_rows_and_notification_cards() -> None:
    notification = {"kind": "task_exited", "task_id": "t1", "exit_code": 0, "headline": "build done"}
    rows = [
        {"id": "e1", "role": "system", "content": [{"type": "text", "text": HISTORY_GROUP_TRUNCATED}], "tool_result": None},
        {"id": "e2", "role": "system", "content": [{"type": "text", "text": "background task t1 exited (0); build done"}],
         "tool_result": None, "notification": notification},
    ]
    frame = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"messages": rows}}).encode()
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for event in decode_line(frame):
        state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    assert f"system · {HISTORY_GROUP_TRUNCATED}" in rendered, rendered
    assert "⏺ task t1 exited (0) · build done" in rendered, rendered


def test_live_remote_text_finishes_as_markdown_and_skips_child_tool_events() -> None:
    def frame(params: dict[str, object]) -> bytes:
        return json.dumps({"jsonrpc": "2.0", "method": "event", "params": {"session_id": "abc123", **params}}).encode()

    child_call = {"id": "child-call", "name": "bash", "arguments": {"command": "echo child-only"}}
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for raw in (
        frame({"event": "tool_start", "tool_call": child_call, "data": {"agent_instance_id": "child-1"}}),
        frame({"event": "message_start"}),
        frame({"event": "assistant_delta", "delta": "a **bold** ", "kind": "assistant"}),
        frame({"event": "assistant_delta", "delta": "word", "kind": "assistant"}),
        frame({"event": "assistant_message", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "a **bold** word"}]}}),
    ):
        for event in decode_line(raw):
            state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    assert "echo child-only" not in rendered, rendered
    assert "a bold word" in rendered and "**" not in rendered, rendered


def test_live_remote_retry_drops_the_discarded_attempt() -> None:
    def frame(params: dict[str, object]) -> bytes:
        return json.dumps({"jsonrpc": "2.0", "method": "event", "params": {"session_id": "abc123", **params}}).encode()

    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for raw in (
        frame({"event": "message_start"}),
        frame({"event": "assistant_delta", "delta": "dropped attempt", "kind": "assistant"}),
        frame({"event": "assistant_reset"}),
        frame({"event": "assistant_delta", "delta": "a **bold** word", "kind": "assistant"}),
        frame({"event": "assistant_message", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "a **bold** word"}]}}),
    ):
        for event in decode_line(raw):
            state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    assert "dropped attempt" not in rendered, rendered
    assert "a bold word" in rendered and "**" not in rendered, rendered


@pytest.mark.asyncio
async def test_remote_viewer_hello_negotiates_assistant_reset() -> None:
    """The view drops a retried attempt on assistant_reset, which serve sends only when negotiated."""
    sent: list[dict[str, object]] = []

    class Recording(_scripted_transport([], exit_after=False)):
        def send(self, data: bytes) -> None:
            sent.extend(json.loads(line) for line in data.splitlines())

    client = RemoteSessionClient(Path("/tmp/remote-test"), transport_factory=Recording)
    await client.attach("home", "abc123")
    await client.detach()
    hello = next(request for request in sent if request["method"] == "hello")
    assert "assistant_reset" in negotiated_features(hello["params"]["features"]), hello


def test_remote_view_shows_host_approval_rows() -> None:
    def frame(event: str, **params: object) -> bytes:
        return json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "session_id": "abc123", "event": event, **params}}).encode()

    call = {"id": "call-1", "name": "bash", "arguments": {"command": "git push"}}
    other = {"id": "call-2", "name": "write", "arguments": {"path": "a.txt"}}
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for raw in (
        frame("approval_request", request_id="call-1", delegated=False, tool_call=call),
        frame("approval_end", request_id="call-1", tool_call=call, data={"decision": "deny"}),
        frame("approval_end", request_id="call-2", tool_call=other,
              data={"decision": "abort", "reason": "turn_canceled"}, reason="turn_canceled"),
    ):
        for event in decode_line(raw):
            state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    assert "approval pending on host · bash git push" in rendered, rendered
    assert "approval denied on host · bash git push" in rendered, rendered
    assert "approval aborted (turn_canceled) on host · write path=a.txt" in rendered, rendered


def test_remote_view_names_the_child_that_owns_a_host_approval() -> None:
    from zeta.core.approval import ApprovalRequest
    from zeta.server.approval_lifecycle import ApprovalLifecycle

    lifecycle = ApprovalLifecycle(
        request_turn_failure=lambda: None, policy=lambda: None, session_id=lambda: "abc123",
        parent_store=lambda: None, offload=lambda *_args: None, is_closing=lambda: False,
    )
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for child, harness in (("abc123:1", None), ("abc123:2", "agy")):
        request = ApprovalRequest(
            "call-1", ToolCall("call-1", "bash", {"command": "git push"}),
            child_instance_id=child, harness=harness,
        )
        payload = lifecycle.observe(request)
        frame = bytes(FrameCodec().notification(EventDescriptor.APPROVAL_REQUEST, "abc123", **payload))
        for event in decode_line(frame):
            state.render(event)
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", state.transcript.render(120))
    assert "approval pending on host · abc123:1 · bash git push" in rendered, rendered
    assert "approval pending on host · abc123:2 (agy) · bash git push" in rendered, rendered


def test_remote_view_shows_truncated_reply_note_from_the_serve_frame() -> None:
    from tests.support.serve_contract import validate_frame

    end = StreamEvent(
        StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, [TextContent("partial")]),
        data={"truncated": True, "dropped_tool_calls": 2, "usage": {"input_tokens": 1}},
    )
    frame = bytes(FrameCodec().notification(
        EventDescriptor.ASSISTANT_MESSAGE, "abc123", **event_contract.assistant_message(end)))
    params = json.loads(frame)["params"]
    assert params.get("data") == {"truncated": True, "dropped_tool_calls": 2}, params
    validate_frame(json.loads(frame))
    state = RemoteViewState.create(SimpleNamespace(console=Console()), "home", "abc123", "")
    for event in decode_line(frame):
        state.render(event)
    rendered = state.transcript.render(120)
    assert "response truncated (stream ended early; dropped 2 incomplete tool calls)" in rendered, rendered


def _remote_app(tmp_path: Path, transport) -> RemoteViewMixin:
    class App(RemoteViewMixin):
        def __init__(self) -> None:
            self.console = Console()
            self._zeta_home = tmp_path
            self._active_session = None
            self._agent_navigation = SimpleNamespace(show_external_view=lambda *_: None, clear_external_view=lambda: None)
            self._init_remote_view()
            self._remote_session_client = RemoteSessionClient(tmp_path, transport_factory=transport)

        def _invalidate_prompt(self) -> None:
            return None

        def _print_system(self, output: str) -> None:
            self.system_lines.append(output)

    app = App()
    app.system_lines = []
    return app


@pytest.mark.asyncio
async def test_remote_transcript_renders_session_settings_change(tmp_path: Path) -> None:
    frame = (
        b'{"jsonrpc":"2.0","method":"event","params":{"event":"session_settings_changed",'
        b'"session_id":"abc123","data":{"model":"gpt-5.6-luna","approval_mode":"allow"}}}\n'
    )
    app = _remote_app(tmp_path, _scripted_transport([frame]))
    try:
        assert await app.slash_remote("home:abc123") == ""
        state = app._remote_view
        await asyncio.wait_for(app._remote_event_task, 10)
        assert "session settings changed · approval mode: allow" in state.transcript.render(120)
    finally:
        await app.slash_detach("")


def _fake_ssh(tmp_path: Path) -> str:
    """An ssh that lists one session on host "good" and fails like a missing key on any other host."""
    fake = tmp_path / "ssh"
    fake.write_text(
        '#!/bin/sh\n'
        'while [ "$1" != "--" ]; do shift; done\n'
        'if [ "$2" = good ]; then echo \'{"kind":"session","session_id":"abc123","name":"a","state":"idle"}\'; exit 0; fi\n'
        'echo "debug1: some earlier line" >&2\n'
        'echo "Permission denied (publickey)." >&2\n'
        'exit 255\n'
    )
    fake.chmod(0o755)
    return str(fake)


@pytest.mark.asyncio
async def test_remote_exit_joins_transport_without_explicit_close(tmp_path: Path) -> None:
    loop = asyncio.get_running_loop()
    exited: asyncio.Future[bytes] = loop.create_future()

    def publish(item: TransportItem) -> None:
        if item.stream == "exit":
            loop.call_soon_threadsafe(exited.set_result, item.data)

    transport = RemoteTransport("bad", ssh=_fake_ssh(tmp_path), callback=publish)
    transport.start("list")
    thread = transport._thread
    assert thread is not None
    try:
        assert await asyncio.wait_for(exited, 10) == b"255"
        await asyncio.wait_for(asyncio.to_thread(thread.join, 1), 10)
        assert not thread.is_alive(), "transport thread survived publication of SSH exit"
    finally:
        await asyncio.wait_for(transport.close_async(), 10)


@pytest.mark.asyncio
async def test_remote_close_signals_before_reap_and_joins_when_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = tmp_path / "ssh"
    fake.write_text(
        "#!/bin/sh\n"
        "trap '' TERM\n"
        "while IFS= read -r line; do printf '%s %s\\n' \"$$\" \"$line\"; done\n"
    )
    fake.chmod(0o755)
    loop = asyncio.get_running_loop()
    stdout = asyncio.StreamReader()

    def publish(item: TransportItem) -> None:
        if item.stream == "stdout":
            loop.call_soon_threadsafe(stdout.feed_data, item.data)

    events: list[tuple[int, str | signal.Signals]] = []
    real_killpg, real_waitpid = os.killpg, os.waitpid
    real_observe = transport_module.observe_child_exit

    def killpg(pgid: int, sig: signal.Signals) -> None:
        events.append((pgid, sig))
        real_killpg(pgid, sig)

    def observe(pid: int) -> None:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        real_observe(pid)
        events.append((pid, "observed"))

    def waitpid(pid: int, flags: int) -> tuple[int, int]:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        result = real_waitpid(pid, flags)
        events.append((pid, "reaped"))
        return result

    monkeypatch.setattr(os, "killpg", killpg)
    # test-contract: seam record when the shared observer returns, before the transport reaps.
    monkeypatch.setattr(transport_module, "observe_child_exit", observe)
    monkeypatch.setattr(os, "waitpid", waitpid)
    transport = RemoteTransport("good", ssh=str(fake), max_queue=1, callback=publish)
    transport.send(b"before start\n")
    with pytest.raises(queue.Full):
        transport.send(b"overflow\n")
    transport.start("attach")
    thread = transport._thread
    assert thread is not None
    try:
        pid_bytes, _, first = (await asyncio.wait_for(stdout.readline(), 10)).partition(b" ")
        assert first == b"before start\n"
        transport.send(b"after start\n")
        assert await asyncio.wait_for(stdout.readline(), 10) == pid_bytes + b" after start\n"
        closing = asyncio.create_task(transport.close_async())
        loop.call_soon(closing.cancel)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 10)
        assert not thread.is_alive(), "close propagated cancellation before joining the transport"
        pid = int(pid_bytes)
        assert events == [(pid, signal.SIGTERM), (pid, signal.SIGKILL), (pid, "observed"), (pid, "reaped")]
    finally:
        await asyncio.wait_for(transport.close_async(), 10)


@pytest.mark.parametrize("operation", ["discover", "attach"])
@pytest.mark.asyncio
async def test_remote_observer_failure_is_reported_after_reap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    fake = tmp_path / "ssh"
    fake.write_text("#!/bin/sh\nexec cat >/dev/null\n")
    fake.chmod(0o755)
    pids: list[int] = []
    reaps: list[tuple[int, int]] = []
    real_waitpid = os.waitpid

    def waitpid(pid: int, flags: int) -> tuple[int, int]:
        result = real_waitpid(pid, flags)
        if result[0] == pid:
            reaps.append(result)
        return result

    def fail_observation(pid: int) -> None:
        pids.append(pid)
        raise OSError(errno.EMFILE, "test observer exhausted file descriptors")

    # test-contract: seam fail the shared observer after the real SSH child is spawned.
    monkeypatch.setattr(transport_module, "observe_child_exit", fail_observation)
    monkeypatch.setattr(os, "waitpid", waitpid)
    client = RemoteSessionClient(tmp_path, ssh=str(fake))
    try:
        reason = "ssh exit observation failed:.*test observer exhausted file descriptors"
        if operation == "discover":
            with pytest.raises(RemoteWireError, match=reason):
                await asyncio.wait_for(client.discover(("good",)), 10)
        else:
            await client.attach("good", "abc123")
            event = await asyncio.wait_for(client.next_event(), 10)
            assert isinstance(event, str) and re.search(reason, event) and event.startswith("fatal: "), event
        (pid,) = pids
        ((reaped_pid, status),) = reaps
        assert reaped_pid == pid and os.WIFSIGNALED(status), reaps
        with pytest.raises(ChildProcessError):
            real_waitpid(pid, os.WNOHANG)
    finally:
        await asyncio.wait_for(client.detach(), 10)


@pytest.mark.asyncio
async def test_ssh_failure_is_reported_not_shown_as_no_sessions(tmp_path: Path) -> None:
    client = RemoteSessionClient(tmp_path, ssh=_fake_ssh(tmp_path))
    with pytest.raises(RemoteWireError, match=r"^ssh to laptop failed: Permission denied \(publickey\)\.$"):
        await client.discover(("laptop",))
    rows, errors = await client.discover(("good", "laptop"))
    assert [row.session_id for row in rows] == ["abc123"]
    assert errors == ("ssh to laptop failed: Permission denied (publickey).",)


@pytest.mark.asyncio
async def test_remote_close_never_signals_a_reaped_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "ssh"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import os, select\n"
        "if os.fork() == 0:\n"
        "    select.select([0], [], [], 15)  # hold both output pipes until stdin closes\n"
        "os._exit(0)\n"
    )
    fake.chmod(0o755)
    loop = asyncio.get_running_loop()
    reaped: asyncio.Future[int] = loop.create_future()
    release_publication = threading.Event()
    real_waitpid = os.waitpid
    signals: list[tuple[int, int]] = []

    def waitpid(pid: int, flags: int) -> tuple[int, int]:
        result = real_waitpid(pid, flags)
        if result[0] == pid:
            loop.call_soon_threadsafe(reaped.set_result, pid)
        return result

    class ReapingWatcherOS:
        # Select asyncio's threaded reaping path even on Python with WNOWAIT and
        # Linux with pidfds. Hold the watcher after real reap but before notification.
        def __getattr__(self, name: str):
            if name == "waitid":
                raise AttributeError(name)
            return getattr(os, name)

        def waitpid(self, pid: int, flags: int) -> tuple[int, int]:
            result = waitpid(pid, flags)
            release_publication.wait(15)
            return result

    def killpg(pgid: int, sig: int) -> None:
        # Never deliver a test signal to a number whose identity may have changed.
        signals.append((pgid, sig))
        release_publication.set()

    monkeypatch.setattr(unix_events, "can_use_pidfd", lambda: False)
    monkeypatch.setattr(unix_events, "os", ReapingWatcherOS())
    monkeypatch.setattr(os, "waitpid", waitpid)
    monkeypatch.setattr(os, "killpg", killpg)
    transport = RemoteTransport("good", ssh=str(fake))
    transport.start("attach")
    try:
        await asyncio.wait_for(reaped, 10)
        assert not release_publication.is_set(), "cleanup ran before close was requested"
        await asyncio.wait_for(transport.close_async(), 10)
        assert signals == [], "cleanup attempted a numeric group signal after real reap"
    finally:
        release_publication.set()
        await asyncio.wait_for(transport.close_async(), 10)


@pytest.mark.asyncio
async def test_failed_remote_command_output_is_repainted_without_a_keypress(tmp_path: Path) -> None:
    # the slash command finishes after its enter key was drawn; the screen must repaint its output.
    app = TUIApp(
        AgentLoop(FakeBackend([]), ConversationStore(tmp_path / "sessions"), skill_catalog=SkillCatalog.empty()),
        provider="codex", model="offline", zeta_home=tmp_path, console=Console(file=StringIO()),
    )
    async with owned_app(app):
        app._remote_session_client = RemoteSessionClient(tmp_path, ssh=_fake_ssh(tmp_path))
        with create_pipe_input() as pipe:
            app._active_session = FullScreenPromptSession(input=pipe, output=DummyOutput(), multiline=True)
            painted: list[str] = []
            app._invalidate_prompt = lambda: painted.append(app._transcript.render(120))  # type: ignore[method-assign]
            app._submit_input("/remote bad")
            pipeline = app._submissions
            while pipeline._slash_tasks or (pipeline._consumer is not None and not pipeline._consumer.done()):
                pending = [task for task in (pipeline._consumer, *pipeline._slash_tasks.values()) if task is not None]
                await asyncio.wait_for(asyncio.gather(*map(asyncio.shield, pending), return_exceptions=True), 10)
            assert "ssh to bad failed" in app._transcript.render(120), "the command did not report the ssh failure"
            assert painted and "ssh to bad failed" in painted[-1], "the ssh failure was printed but never repainted"


@pytest.mark.asyncio
async def test_attach_ssh_failure_ends_the_view_with_the_ssh_error(tmp_path: Path) -> None:
    app = _remote_app(tmp_path, RemoteTransport)
    app._remote_session_client.ssh = _fake_ssh(tmp_path)
    try:
        await app._remote_client().attach("laptop", "abc123")
        app._remote_view = state = RemoteViewState.create(app, "laptop", "abc123", "")
        await asyncio.wait_for(app._consume_remote_events(state, app._remote_client()), 10)
        assert "ssh to laptop failed: Permission denied (publickey)." in state.transcript.render(120), "attach ended without the ssh error"
        assert state.disconnected
    finally:
        await app.slash_detach("")


@pytest.mark.asyncio
async def test_fatal_link_error_ends_the_remote_view_with_its_reason(tmp_path: Path) -> None:
    app = _remote_app(tmp_path, _scripted_transport([b"not json\n"], exit_after=False))
    try:
        assert await app.slash_remote("home:abc123") == ""
        state, task = app._remote_view, app._remote_event_task
        done, _ = await asyncio.wait({task}, timeout=10)
        assert done, "the remote view kept waiting after a fatal link error"
        assert state.disconnected
        assert "invalid remote frame" in state.transcript.render(120)
    finally:
        await app.slash_detach("")


@pytest.mark.asyncio
async def test_remote_host_shutdown_ends_the_view_with_a_closing_notice(tmp_path: Path) -> None:
    closing = bytes(FrameCodec().notification(
        EventDescriptor.SERVER_CLOSING, None, data={"reason": "shutdown", "instance_id": "a" * 32}))
    app = _remote_app(tmp_path, _scripted_transport([closing]))
    try:
        assert await app.slash_remote("home:abc123") == ""
        state, task = app._remote_view, app._remote_event_task
        done, _ = await asyncio.wait({task}, timeout=10)
        assert done, "the remote view kept waiting after the host shut down"
        assert state.disconnected
        assert SERVER_CLOSED in state.transcript.render(120), "the view did not say the remote zeta shut down"
    finally:
        await app.slash_detach("")


@pytest.mark.asyncio
async def test_second_remote_attach_stops_the_first_view_consumer(tmp_path: Path) -> None:
    app = _remote_app(tmp_path, _scripted_transport([], exit_after=False))
    first = None
    try:
        assert await app.slash_remote("home:abc123") == ""
        first = app._remote_event_task
        assert await app.slash_remote("home:def456") == ""
        assert first is not None and first.done(), "the first view's event consumer kept waiting after a second attach"
    finally:
        if first is not None and not first.done():
            first.cancel()
            await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), 10)
        await app.slash_detach("")


@pytest.mark.parametrize(("remote_home", "expected"), [("~/.zeta", "{home}/.zeta"), ("~", "{home}"), ("/srv/z home", "/srv/z home")])
def test_bridge_command_expands_remote_home_on_the_remote_shell(tmp_path: Path, remote_home: str, expected: str) -> None:
    import os
    import subprocess

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "zeta"
    fake.write_text('#!/bin/sh\nprintf "%s" "$ZETA_HOME"\n')
    fake.chmod(0o755)
    env = {**os.environ, "HOME": str(tmp_path), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    result = subprocess.run(["sh", "-c", remote_bridge_command("list", remote_home=remote_home)], env=env, capture_output=True, text=True, timeout=10, check=True)
    assert result.stdout == expected.format(home=tmp_path)
