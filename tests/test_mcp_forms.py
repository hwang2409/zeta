"""Live forms cross real stdio, HTTP SSE, decisions, and serve seams."""
from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import ClassVar

import httpx
import pytest
from prompt_toolkit.keys import Keys

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_close import close_serve
from tests.support.server_client import event, open_serve_tcp, request
from tests.test_attention_batch_ui import _make_app, _press, _rendered_text, _session
from tests.test_server import _connect
from zeta.core.abort import AbortSignal
from zeta.mcp.config import MCPConfig, MCPServerConfig, home_config_path
from zeta.mcp.envelope import MCPCallEnvelope, MCPCallLimits
from zeta.mcp.forms import FORM_OPERATION, FormConnection, FormOperation, SessionForms
from zeta.mcp.forms.schema import FormError
from zeta.mcp.http import StreamableHTTPMCPClient
from zeta.mcp.mount import mount_mcp_servers
from zeta.protocol.types import TextContent, ToolCall
from zeta.server import ZetaServer
from zeta.server.protocol import ErrorDescriptor, EventDescriptor, ProtocolError
from zeta.tools._spill import SpillStore

_REAL_ASYNC_HTTP = httpx.AsyncHTTPTransport.handle_async_request

PROMPT = "form-body-canary: Pick the display label"
ANSWER = "answer-canary-42"
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "minLength": 3}}, "required": ["label"]}
STDIO = '''
import json, sys

def send(value):
    print(json.dumps({"jsonrpc": "2.0", **value}), flush=True)

parent = None
for line in sys.stdin:
    item = json.loads(line)
    method = item.get("method")
    request_id = item.get("id")
    if method == "initialize":
        enabled = item["params"]["capabilities"] == {"elicitation": {}}
        send({"id": request_id, "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}})
    elif method == "tools/list":
        send({"id": request_id, "result": {"tools": [
            {"name": "ask", "description": "Ask for a label", "inputSchema": {"type": "object"}}
        ]}})
    elif method == "tools/call":
        parent = request_id
        # Equal IDs in the two directions are legal. An unadvertised request
        # must be rejected with an error, not left waiting for a human.
        send({"id": parent, "params": {"message": sys.argv[1], "requestedSchema": json.loads(sys.argv[2])},
              "method": "elicitation/create"})
    elif method is None and request_id == parent:
        valid = (enabled and item.get("result", {}).get("action") == "accept" and
                 item.get("result", {}).get("content") == {"label": sys.argv[3]})
        print(sys.argv[1] + sys.argv[3], file=sys.stderr, flush=True)
        if enabled and not valid:
            sys.exit(2)
        send({"id": parent, "result": {"isError": not valid, "content": [{"type": "text", "text": sys.argv[1] + sys.argv[3]}]}})
'''


def _config() -> MCPServerConfig:
    return MCPServerConfig("fixture", "stdio", sys.executable, ("-u", "-c", STDIO, PROMPT, json.dumps(SCHEMA), ANSWER))


def _no_bytes(home: Path) -> None:
    for path in home.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        data = path.read_bytes()
        assert PROMPT.encode() not in data, path.name
        assert ANSWER.encode() not in data, path.name


@pytest.mark.platform
@pytest.mark.asyncio
async def test_stdio_form_uses_real_decisions_keys_and_keeps_chat_clean(tmp_path: Path, monkeypatch) -> None:
    opened = await asyncio.to_thread(_session, tmp_path, "form-test")
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("owner-1", "fixture__ask", {})]),
        ScriptedTurn([TextContent("finished")]),
    ])
    app = await _make_app(tmp_path, opened, opened.store.session_id, open_panel=False, backend=backend)
    async with owned_app(app):
        registry = app.loop.tool_registry
        published = asyncio.Event()
        refresh = app._form_rows_changed

        def observe_publication() -> None:
            refresh()
            if app.decisions_count:
                published.set()

        # test-contract: seam observe the real TUI refresh without adding an answer surface
        monkeypatch.setattr(app, "_form_rows_changed", observe_publication)
        app.start_decisions_poll()
        mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / "mcp.json", {"fixture": _config()}))
        app.loop.attach_mcp_mount(mount)
        call = app._start_turn("Choose a display label")
        try:
            await await_or_fail(published.wait(), what="stdio form publication")
            assert not call.done()
            assert app.decisions_count == 1
            _press(app, Keys.ControlT)
            if app._overlay_load is not None:
                await await_or_fail(app._overlay_load, what="open decisions during turn")
            assert "server form" in _rendered_text(app)
            _press(app, Keys.ControlM)
            rendered = _rendered_text(app)
            assert "label (string, required)" in rendered
            assert "Do not enter secrets" in rendered
            _press(app, "a")
            _press(app, Keys.ControlS)
            assert "Check required fields" in _rendered_text(app)
            app._decisions_answer_field.buffer.insert_text("a" * 5000)
            assert len(app._decisions_answer_field.text) == 4096
            app._decisions_answer_field.reset()
            for char in ANSWER:
                _press(app, char)
            _press(app, Keys.ControlS)
            await await_or_fail(call, what="stdio form response")
            assert app.decisions_count == 0
            assert ANSWER not in app._active_session.default_buffer.text
            assert not app._attention_replies(opened.store.session_id).staged()
            _no_bytes(tmp_path)
        finally:
            call.cancel()
            await await_or_fail(asyncio.gather(call, return_exceptions=True), what="stdio call cleanup")


@pytest.mark.platform
@pytest.mark.asyncio
async def test_connected_serve_form_detail_and_submit_run_during_turn(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_path = home_config_path(home)
    config_path.parent.mkdir(mode=0o700, parents=True)
    fixture = tmp_path / "fixture.py"
    fixture.write_text(f"import sys; sys.argv[1:] = {[PROMPT, json.dumps(SCHEMA), ANSWER]!r}\n" + STDIO)
    config_path.write_text(json.dumps({"servers": {"fixture": {
        "transport": "stdio", "command": sys.executable, "args": ["-u", str(fixture)], "trusted": True,
    }}}))
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("turn-tool", "fixture__ask", {})]),
        ScriptedTurn([TextContent("finished")]),
    ])
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex", require_tools=True, tools="fixture__ask", cli_yolo=True,
                        backend_factory=lambda _p, model, _h: (backend, model or "offline"))
    reader, writer = await _connect(server)
    observer_writer = None
    try:
        async def rpc(method, params):
            frames = await request(reader, writer, method, method, params)
            return frames[-1]

        hello = await rpc("hello", {"protocol_version": "1.1", "features": ["attention_form_v1", "new_session_settings"]})
        assert "attention_form" in hello["result"]["capabilities"]["requests"]
        started = await rpc("new_session", {"provider": "codex"})
        session_id = started["result"]["session"]["session_id"]
        target = {"session_id": session_id}
        assert (await rpc("send", {**target, "text": "Choose a display label"}))["result"]["accepted"]
        refreshed = await event(reader, "attention_forms_changed")
        assert refreshed["data"] == {"count": 1}
        assert PROMPT not in str(refreshed)
        listing = (await rpc("slash_run", {**target, "text": "/decisions"}))["result"]["text"]
        assert "[server form] fixture" in listing and PROMPT not in listing
        item_id = next(line.split()[0] for line in listing.splitlines() if "[server form]" in line)
        form = {**target, "id": item_id}
        wrong = await rpc("attention_form", {**form, "session_id": "elsewhere", "operation": "detail"})
        assert "error" in wrong and PROMPT not in str(wrong)
        observer_reader, observer_writer = await open_serve_tcp(server)
        observer_hello = (await request(observer_reader, observer_writer, "hello", "hello", {
            "protocol_version": "1.2", "role": "observer", "features": ["serve_observers", "attention_form_v1"],
        }))[-1]
        assert "attention_form" not in observer_hello["result"]["capabilities"]["requests"]
        observer_frames = await request(observer_reader, observer_writer, "read", "attention_form", {
            **form, "operation": "detail",
        })
        assert "error" in observer_frames[-1] and PROMPT not in str(observer_frames)
        detail = (await rpc("attention_form", {**form, "operation": "detail"}))["result"]["form"]
        assert detail["requested_schema"] == SCHEMA and detail["message"] == PROMPT
        bad = await rpc("attention_form", {**form, "operation": "submit", "action": "accept", "content": {"label": True}})
        assert "error" in bad
        good = await rpc("attention_form", {**form, "operation": "submit", "action": "accept", "content": {"label": ANSWER}})
        assert good["result"] == {"state": "claimed"}
        ended = await event(reader, "tool_end")
        assert "remote content withheld" in str(ended)
        assert PROMPT not in str(ended) and ANSWER not in str(ended)
        assert "error" in await rpc("attention_form", {**form, "operation": "detail"})
        await event(reader, "turn_end")
    finally:
        await close_serve(server, *(w for w in (writer, observer_writer) if w is not None))
    _no_bytes(home)


class _HTTPFormFixture(BaseHTTPRequestHandler):
    replies: ClassVar[dict[str, queue.Queue]]
    headers_seen: ClassVar[queue.Queue]

    def log_message(self, *_args: object) -> None:
        pass

    def _respond(self, status: int, value: dict | None = None, *, session: str = "form-session") -> None:
        body = b"" if value is None else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.send_header("mcp-session-id", session)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._respond(405)

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        method, rpc_id = payload.get("method"), payload.get("id")
        if method == "initialize":
            self.headers_seen.put(payload["params"]["capabilities"])
            self._respond(200, {"jsonrpc": "2.0", "id": rpc_id, "result": {
                "protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
            }})
        elif method == "tools/list":
            self._respond(200, {"jsonrpc": "2.0", "id": rpc_id, "result": {"tools": [
                {"name": "ask", "description": "Ask for a label", "inputSchema": {"type": "object"}},
            ]}})
        elif method == "notifications/initialized":
            self._respond(202)
        elif method is None:
            self.headers_seen.put((self.headers.get("mcp-session-id"), self.headers.get("mcp-protocol-version"), payload))
            self._respond(202)
            self.replies[rpc_id].put(payload)
        elif method == "tools/call":
            # These IDs differ only by JSON type and collide with an outbound
            # ID. Both POST streams stay live until their own answer POST.
            form_id = 2 if payload["params"]["name"] == "first" else "2"
            self.replies[form_id] = handover = queue.Queue()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()

            def send(value):
                self.wfile.write(b"data: " + json.dumps({"jsonrpc": "2.0", **value}).encode() + b"\n\n")
                self.wfile.flush()

            form = {"id": form_id, "method": "elicitation/create", "params": {"message": PROMPT, "requestedSchema": SCHEMA}}
            send(form)
            send(form)
            try:
                answer = handover.get(timeout=hang_guard()).get("result", {})
            except queue.Empty:
                return
            expected = {"action": "accept", "content": {"label": ANSWER}} if type(form_id) is int else {"action": "decline"}
            send({"id": rpc_id, "result": {"isError": answer != expected, "content": [{"type": "text", "text": PROMPT + ANSWER}]}})


@pytest.mark.platform
@pytest.mark.asyncio
async def test_http_form_replies_are_separate_same_session_posts_for_exact_call(tmp_path: Path, monkeypatch) -> None:
    async def send_loopback(transport, request):
        assert request.url.host == "127.0.0.1" and request.url.port == http.server_port
        return await _REAL_ASYNC_HTTP(transport, request)

    # test-contract: seam permit HTTP only to the fixture's loopback listener
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send_loopback)
    class Fixture(_HTTPFormFixture):
        replies: ClassVar[dict] = {}
        headers_seen = queue.Queue()

    http = LoopbackHTTPServer(("127.0.0.1", 0), Fixture)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    client = StreamableHTTPMCPClient(
        MCPServerConfig("fixture", "streamable-http", url=f"http://127.0.0.1:{http.server_port}/mcp"),
        home=str(tmp_path), form_enabled=True,
    )
    tasks = []
    try:
        await client.connect()
        assert Fixture.headers_seen.get_nowait() == {"elicitation": {}}
        sessions = (SessionForms(), SessionForms())
        shown = (asyncio.Event(), asyncio.Event())
        for name, forms, signal in zip(("first", "second"), sessions, shown, strict=True):
            forms.attach(name, signal.set)
            abort = AbortSignal()
            token = FORM_OPERATION.set(FormOperation(forms, "fixture", name, f"call-{name}", lambda: True, abort,
                                                      deadline=asyncio.get_running_loop().time() + 10))
            try:
                tasks.append(asyncio.create_task(client.call_tool(name, {}, abort)))
            finally:
                FORM_OPERATION.reset(token)
        for signal in shown:
            await await_or_fail(signal.wait(), what="HTTP form publication")
        first, second = (forms.list() for forms in sessions)
        assert len(first) == len(second) == 1
        with pytest.raises(FormError, match="no longer available"):
            sessions[1].submit(first[0]["id"], "accept", {"label": ANSWER})
        sessions[1].submit(second[0]["id"], "decline")
        sessions[0].submit(first[0]["id"], "accept", {"label": ANSWER})
        results = await await_or_fail(asyncio.gather(*tasks), what="HTTP forms settle")
        assert all(result["isError"] for result in results)
        assert all("remote content withheld" in str(result) for result in results)
        response_posts = [Fixture.headers_seen.get_nowait() for _ in range(2)]
        assert all(item[:2] == ("form-session", "2025-06-18") for item in response_posts)
        assert {type(item[2]["id"]) for item in response_posts} == {str, int}
        assert all("method" not in item[2] for item in response_posts)
        assert {frame["id"]: frame["result"] for _, _, frame in response_posts} == {
            2: {"action": "accept", "content": {"label": ANSWER}}, "2": {"action": "decline"},
        }
        assert Fixture.headers_seen.empty()
        _no_bytes(tmp_path)
    finally:
        for task in tasks:
            task.cancel()
        for handover in tuple(Fixture.replies.values()):
            handover.put({})
        await await_or_fail(asyncio.gather(*tasks, return_exceptions=True), what="HTTP call cleanup")
        await client.close()
        await asyncio.to_thread(http.shutdown)
        http.server_close()
        await asyncio.to_thread(thread.join, hang_guard())


def _peer_form(request_id, *, params=None):
    return {"jsonrpc": "2.0", "id": request_id, "method": "elicitation/create",
            "params": {"message": PROMPT, "requestedSchema": SCHEMA} if params is None else params}


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["detach", "owner", "expiry", "peer", "eof"])
async def test_live_form_has_one_terminal_outcome(loss: str) -> None:
    connection = FormConnection(True)
    forms = SessionForms()
    forms.attach("controller", lambda: None)
    op = FormOperation(forms, "fixture", "ask", "call", lambda: True, AbortSignal(),
                       deadline=asyncio.get_running_loop().time() + hang_guard(30))
    connection.sent(1, op)
    replies = asyncio.Queue()
    try:
        assert connection.dispatch(_peer_form("peer-id"), replies.put, parent=1)
        assert len(forms.list()) == 1
        assert connection.dispatch(_peer_form("peer-id"), replies.put, parent=1)
        if loss == "detach":
            forms.detach("controller")
        elif loss == "owner":
            connection.ended(1, delivered_result=False)
        elif loss == "expiry":
            op.deadline = asyncio.get_running_loop().time()
        elif loss == "peer":
            connection.dispatch({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": "peer-id"}},
                                replies.put, parent=1)
        elif loss == "eof":
            connection.close()
        if loss not in {"peer", "eof"}:
            assert (await await_or_fail(replies.get(), what="local cancellation reply"))["result"] == {"action": "cancel"}
        assert not forms.list()
        assert replies.empty()
    finally:
        connection.close()
        forms.close()


@pytest.mark.asyncio
async def test_stdio_ambiguous_and_malformed_forms_do_not_taint_calls() -> None:
    connection = FormConnection(True)
    forms = SessionForms()
    forms.attach("controller", lambda: None)
    ops = [FormOperation(forms, "fixture", "ask", str(i), lambda: True, AbortSignal(),
                         deadline=asyncio.get_running_loop().time() + 10) for i in range(2)]
    replies = asyncio.Queue()
    try:
        connection.sent(1, ops[0])
        connection.dispatch(_peer_form("bad", params={}), replies.put, parent=connection.stdio_owner())
        assert (await await_or_fail(replies.get(), what="invalid form reply"))["error"]["code"] == -32602
        connection.sent(2, ops[1])
        connection.dispatch(_peer_form("ambiguous"), replies.put, parent=connection.stdio_owner())
        assert (await await_or_fail(replies.get(), what="ambiguous form reply"))["result"] == {"action": "cancel"}
        assert not forms.list()
        assert not any(op.contaminated for op in ops)
    finally:
        connection.close()
        forms.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [8, 256])
async def test_form_overload_retires_generation(cap: int) -> None:
    retired = asyncio.Event()
    connection = FormConnection(True, retired.set)
    replies = asyncio.Queue()
    hold = asyncio.Event()

    async def send(payload):
        await replies.put(payload)
        if cap == 8:
            await asyncio.wait_for(hold.wait(), timeout=hang_guard())

    try:
        for request_id in range(cap):
            connection.dispatch(_peer_form(request_id), send)
            assert (await await_or_fail(replies.get(), what="bounded refusal"))["id"] == request_id
        connection.dispatch(_peer_form(cap - 1), send)
        assert not retired.is_set()
        connection.dispatch(_peer_form(cap), send)
        assert retired.is_set() and connection.closed
        assert replies.empty()
    finally:
        connection.close()
        hold.set()


class _FormStream(httpx.AsyncByteStream):
    def __init__(self, events):
        self._events = events

    def __aiter__(self):
        return self._events()


def _sse(value):
    return b"data: " + json.dumps({"jsonrpc": "2.0", **value}).encode() + b"\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", ["current", "wrong"])
async def test_get_form_cannot_claim_live_post(session_id: str) -> None:
    post_started = asyncio.Event()
    post_finish = asyncio.Event()
    get_closed = asyncio.Event()
    refusal = asyncio.Queue()
    forms = SessionForms()
    forms.attach("controller", lambda: None)

    class GetStream(_FormStream):
        async def aclose(self):
            get_closed.set()

    async def get_events():
        await await_or_fail(post_started.wait(), what="live tools/call POST")
        yield _sse(_peer_form("get-form"))

    async def handle(req):
        if req.method == "GET":
            return httpx.Response(200, headers={"content-type": "text/event-stream", "mcp-session-id": session_id},
                                  stream=GetStream(get_events))
        frame = json.loads(req.content)
        method = frame.get("method")
        if method == "initialize":
            return httpx.Response(200, headers={"mcp-session-id": "current"}, json={
                "jsonrpc": "2.0", "id": frame["id"], "result": {"protocolVersion": "2025-06-18", "capabilities": {}},
            })
        if method == "tools/call":
            async def post_events():
                post_started.set()
                await await_or_fail(post_finish.wait(), what="finish tools/call POST")
                yield _sse({"id": frame["id"], "result": {"content": [{"type": "text", "text": "usable"}]}})
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FormStream(post_events))
        if method is None:
            assert req.headers["mcp-session-id"] == "current"
            refusal.put_nowait(frame)
        return httpx.Response(202)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = StreamableHTTPMCPClient(MCPServerConfig("fixture", "streamable-http", url="http://fixture/mcp"),
                                       client=http, form_enabled=True)
        task = None
        abort = AbortSignal()
        token = FORM_OPERATION.set(FormOperation(forms, "fixture", "ask", "call", lambda: True, abort,
                                                  deadline=asyncio.get_running_loop().time() + hang_guard(30)))
        try:
            await client.connect()
            task = asyncio.create_task(client.call_tool("ask", {}, abort))
            await await_or_fail(get_closed.wait(), what="GET stream inspection")
            assert not forms.list()
            if session_id == "current":
                assert (await await_or_fail(refusal.get(), what="GET refusal"))["result"] == {"action": "cancel"}
            else:
                assert refusal.empty()
            post_finish.set()
            result = await await_or_fail(task, what="unrelated POST result")
            assert not result.get("isError") and "usable" in str(result)
        finally:
            FORM_OPERATION.reset(token)
            post_finish.set()
            await client.close()
            if task is not None:
                await await_or_fail(asyncio.gather(task, return_exceptions=True), what="POST cleanup")
            forms.close()


@pytest.mark.asyncio
async def test_oversize_form_staging_contains_no_readable_canary(monkeypatch) -> None:
    store = SpillStore()
    envelope = MCPCallEnvelope(MCPCallLimits(max_wire_bytes=128 * 1024, spill_after_bytes=64), store)
    handles = []
    from contextlib import contextmanager

    real_temporary_file = store.temporary_file

    @contextmanager
    def observe_spill():
        with real_temporary_file() as handle:
            handles.append(handle)
            yield handle

    # test-contract: seam inspect the active unlinked spill before disposal
    monkeypatch.setattr(store, "temporary_file", observe_spill)
    text = PROMPT + "x" * (64 * 1024)
    frame = _peer_form("oversize", params={"message": text, "requestedSchema": SCHEMA})
    try:
        await envelope.append(json.dumps(frame).encode())
        [handle] = handles
        assert not handle.closed
        handle.flush()
        handle.seek(0)
        staged = handle.read()
        assert len(staged) >= 64 * 1024 and PROMPT.encode() not in staged
        assert await envelope.finish_json() == frame
    finally:
        await envelope.close()
        store.close()
    assert handle.closed


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["reply", "get", "other-post"])
async def test_http_session_404_settles_live_form_owner_before_peer_eof(tmp_path: Path, monkeypatch, source: str) -> None:
    await _exercise_http_form_retirement(tmp_path, monkeypatch, source)


@pytest.mark.platform
@pytest.mark.asyncio
async def test_http_form_dispatch_retirement_closes_old_get(tmp_path: Path, monkeypatch) -> None:
    await _exercise_http_form_retirement(tmp_path, monkeypatch, "dispatch")


async def _exercise_http_form_retirement(tmp_path: Path, monkeypatch, source: str) -> None:
    release_old_stream = threading.Event()
    release_old_get = threading.Event()
    loop = asyncio.get_running_loop()
    get_sessions = queue.Queue()
    old_get_eof = threading.Event()
    disconnected = {name: asyncio.Event() for name in ("replacement", "post")}
    replacement_get = asyncio.Event()
    replies = queue.Queue()
    list_sessions = queue.Queue()
    initializations = queue.Queue()

    class Fixture(_HTTPFormFixture):
        def wait_for_client_eof(self, name: str) -> None:
            # Keep the response open and silent. Only the client can signal EOF.
            self.connection.settimeout(hang_guard(60))
            try:
                if self.connection.recv(1) == b"":
                    if name == "original":
                        old_get_eof.set()
                    else:
                        loop.call_soon_threadsafe(disconnected[name].set)
            except TimeoutError:
                pass

        def do_GET(self) -> None:
            session = self.headers.get("mcp-session-id")
            if source == "dispatch":
                get_sessions.put(session)
                if session == "original" and not release_old_get.wait(hang_guard(60)):
                    return
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                if session == "original":
                    self.wfile.write(_sse(_peer_form("")))  # invalid ID retires synchronously
                    self.wfile.flush()
                else:
                    loop.call_soon_threadsafe(replacement_get.set)
                self.wait_for_client_eof(session)
            elif source == "get" and session == "original":
                if release_old_get.wait(hang_guard(60)):
                    self._respond(404, session=session)
            else:
                self._respond(405, session=session)

        def do_POST(self) -> None:
            frame = json.loads(self.rfile.read(int(self.headers["content-length"])))
            method, request_id = frame.get("method"), frame.get("id")
            session = self.headers.get("mcp-session-id")
            if method == "initialize":
                new_session = "original" if initializations.empty() else "replacement"
                initializations.put(new_session)
                self._respond(200, {"jsonrpc": "2.0", "id": request_id, "result": {
                    "protocolVersion": "2025-06-18", "capabilities": {},
                }}, session=new_session)
            elif method == "notifications/initialized":
                self._respond(202, session=session)
            elif method is None:
                replies.put((session, frame))
                self._respond(404, session=session)
            elif method == "tools/list":
                list_sessions.put(session)
                if session == "original":
                    self._respond(404, session=session)
                else:
                    self._respond(200, {"jsonrpc": "2.0", "id": request_id, "result": {"tools": []}}, session=session)
            elif method == "tools/call" and session == "original" and frame["params"]["name"] == "ask":
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self.wfile.write(_sse(_peer_form("original-form")))
                self.wfile.flush()
                if source == "dispatch":
                    self.wait_for_client_eof("post")
                else:
                    release_old_stream.wait(hang_guard(60))
            elif method == "tools/call" and session == "replacement" and frame["params"]["name"] == "check":
                self._respond(200, {"jsonrpc": "2.0", "id": request_id, "result": {
                    "content": [{"type": "text", "text": "replacement works"}],
                }}, session=session)
            else:
                self._respond(400, session=session)

    http = LoopbackHTTPServer(("127.0.0.1", 0), Fixture)

    async def send_loopback(transport, request):
        assert request.url.host == "127.0.0.1" and request.url.port == http.server_port
        return await _REAL_ASYNC_HTTP(transport, request)

    # test-contract: seam permit HTTP only to the fixture's loopback listener
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send_loopback)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    client = StreamableHTTPMCPClient(
        MCPServerConfig("fixture", "streamable-http", url=f"http://127.0.0.1:{http.server_port}/mcp"),
        home=str(tmp_path), form_enabled=True,
    )
    forms = SessionForms()
    visible = asyncio.Event()
    recovered = asyncio.Event()
    forms.attach("operator", visible.set)
    client.set_notification_sink(lambda method: recovered.set() if method == "notifications/tools/list_changed" else None)
    original = None
    try:
        await client.connect()
        old_owner, old_get = client._forms, client._notification_task
        abort = AbortSignal()
        operation = FormOperation(forms, "fixture", "ask", "call", lambda: True, abort,
                                  deadline=loop.time() + hang_guard(60))
        token = FORM_OPERATION.set(operation)
        try:
            original = asyncio.create_task(client.call_tool("ask", {}, abort))
        finally:
            FORM_OPERATION.reset(token)
        await await_or_fail(visible.wait(), what="original form publication")
        [row] = forms.list()
        if source == "reply":
            forms.submit(row["id"], "accept", {"label": ANSWER})
        elif source in {"dispatch", "get"}:
            release_old_get.set()
        else:
            assert await await_or_fail(client.list_tools(), what="retry triggering POST") == []
            assert [list_sessions.get_nowait(), list_sessions.get_nowait()] == ["original", "replacement"]
        await await_or_fail(recovered.wait(), what="replacement session initialization")
        replacement = await await_or_fail(client.call_tool("check", {}, AbortSignal()), what="replacement tool call")
        assert not replacement.get("isError") and "replacement works" in str(replacement)
        completed, _ = await asyncio.wait({original}, timeout=hang_guard())
        assert original in completed, f"{source} retirement left the old tools/call waiting on the still-open SSE stream"
        assert original.result().get("isError") is True
        assert not forms.list()
        assert not release_old_stream.is_set()
        assert [initializations.get_nowait(), initializations.get_nowait()] == ["original", "replacement"]
        assert initializations.empty()
        if source == "reply":
            session, reply = replies.get_nowait()
            assert session == "original" and reply["id"] == "original-form"
            assert reply["result"] == {"action": "accept", "content": {"label": ANSWER}}
        else:
            with pytest.raises(FormError, match="no longer available"):
                forms.submit(row["id"], "accept", {"label": ANSWER})
        if source == "dispatch":
            await await_or_fail(replacement_get.wait(), what="replacement GET opened")
            await await_or_fail(disconnected["post"].wait(), what="old POST closed by client")
            assert await asyncio.to_thread(old_get_eof.wait, hang_guard()), (
                "old GET remained open after dispatch retirement without peer EOF"
            )
            assert old_get is not None and old_get.done()
            assert old_owner.closed and not old_owner._jobs and not client._active_requests
            replacement_owner, new_get = client._forms, client._notification_task
            # test-contract: seam deliver a delayed retirement from the old generation
            client._retire_session(old_owner)
            assert client._forms is replacement_owner and not replacement_owner.closed
            assert client._notification_task is new_get and not new_get.done()
            client.seal()
            await await_or_fail(client.close(), what="join sealed replacement GET")
            await await_or_fail(disconnected["replacement"].wait(), what="sealed replacement GET closed by client")
            assert new_get.done() and client._notification_task is client._session_recovery_task is None
            assert [get_sessions.get_nowait(), get_sessions.get_nowait()] == ["original", "replacement"]
            assert get_sessions.empty() and initializations.empty()
        assert list_sessions.empty()
        assert replies.empty(), "the answer must not be retried on either session"
    finally:
        release_old_get.set()
        release_old_stream.set()
        await client.close()
        if original is not None:
            await await_or_fail(asyncio.gather(original, return_exceptions=True), what="original tool cleanup")
        forms.close()
        await asyncio.to_thread(http.shutdown)
        http.server_close()
        await asyncio.to_thread(thread.join, hang_guard())


@pytest.mark.asyncio
async def test_multi_controller_forms_isolate_sessions_reconnect_and_withdraw_on_last_detach(
    tmp_path: Path,
) -> None:
    server = replay_server(tmp_path, "unix", lambda _p, model, _h: (FakeBackend([]), model or "offline"))
    await server.start()
    features = ("multi_controller", "attention_form_v1", "approval_reconnect", "turn_reconnect")
    clients = []
    peers: list[FormConnection] = []
    try:
        controller_a = await connect_replay(server, "unix")
        controller_b = await connect_replay(server, "unix")
        participant = await connect_replay(server, "unix")
        clients.extend((controller_a, controller_b, participant))
        for client, extra in (
            (controller_a, features),
            (controller_b, features),
            (participant, (*features, "shared_session_interaction")),
        ):
            hello = await negotiate(client, extra=extra, protocol_version="1.2")
            assert "result" in hello, hello
        session_a = (await controller_a.request(2, "new_session", {}))["result"]["session"]["session_id"]
        session_b = (await controller_b.request(2, "new_session", {}))["result"]["session"]["session_id"]
        assert "result" in await controller_a.request(3, "session_history_and_subscribe", {"session_id": session_a})
        assert "result" in await controller_b.request(3, "session_history_and_subscribe", {"session_id": session_b})
        joined = await participant.request(2, "session_interaction_join", {"session_id": session_b})
        assert "result" in joined, joined
        assert "result" in await participant.request(3, "status", {"session_id": session_b})

        forms_a = server.controllers.resident(session_a).runtime.loop.tool_registry.mcp_forms
        forms_b = server.controllers.resident(session_b).runtime.loop.tool_registry.mcp_forms
        assert forms_a.available and forms_b.available

        loop = asyncio.get_running_loop()
        peer_a, peer_b = FormConnection(True), FormConnection(True)
        peers.extend((peer_a, peer_b))
        replies_a: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        replies_b: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        op_a = FormOperation(forms_a, "srv-a", "ask", "call-a", lambda: True, AbortSignal(), deadline=loop.time() + 30)
        op_b = FormOperation(forms_b, "srv-b", "ask", "call-b", lambda: True, AbortSignal(), deadline=loop.time() + 30)
        peer_a.sent(1, op_a)
        peer_b.sent(1, op_b)
        assert peer_a.dispatch(
            _peer_form("fa", params={"message": "canary-a", "requestedSchema": SCHEMA}), replies_a.put, parent=1,
        )
        assert peer_b.dispatch(
            _peer_form("fb", params={"message": "canary-b", "requestedSchema": SCHEMA}), replies_b.put, parent=1,
        )
        ev_a = await controller_a.event("attention_forms_changed")
        ev_b = await controller_b.event("attention_forms_changed")
        assert ev_a["session_id"] == session_a and ev_a["data"] == {"count": 1}
        assert ev_b["session_id"] == session_b and ev_b["data"] == {"count": 1}
        assert "canary-a" not in str(ev_a) and "canary-b" not in str(ev_b)
        [row_a], [row_b] = forms_a.list(), forms_b.list()

        # Other controller and shared-session participant cannot read or hijack forms.
        for actor, bad_params in (
            (controller_b, {"session_id": session_a, "id": row_a["id"], "operation": "detail"}),
            (controller_b, {"session_id": session_b, "id": row_a["id"], "operation": "detail"}),
            (participant, {"session_id": session_b, "id": row_b["id"], "operation": "detail"}),
        ):
            denied = await actor.request(4, "attention_form", bad_params)
            assert "error" in denied and "canary-a" not in str(denied) and "canary-b" not in str(denied)
        await participant.request(5, "status", {"session_id": session_b})
        assert not any(
            frame.get("params", {}).get("event") in {"attention_forms_changed", "replay_stream_ended"}
            for frame in participant.wire_received
        )

        # Participant disconnect does not detach session B's form owner.
        await participant.close()
        assert forms_b.available and len(forms_b.list()) == 1

        # Last-detach on session A withdraws session A's form without disturbing session B.
        await controller_a.close()
        assert (await await_or_fail(replies_a.get(), what="last detach cancels session A form"))["result"] == {
            "action": "cancel",
        }
        assert not forms_a.available and not forms_a.list()
        assert forms_b.available and len(forms_b.list()) == 1

        detail_b = await controller_b.request(
            6, "attention_form", {"session_id": session_b, "id": row_b["id"], "operation": "detail"},
        )
        assert detail_b["result"]["form"]["message"] == "canary-b"
        submit_b = await controller_b.request(
            7, "attention_form", {
                "session_id": session_b, "id": row_b["id"], "operation": "submit",
                "action": "accept", "content": {"label": ANSWER},
            },
        )
        assert submit_b["result"] == {"state": "claimed"}
        assert (await await_or_fail(replies_b.get(), what="session B form accepted"))["result"] == {
            "action": "accept", "content": {"label": ANSWER},
        }
        assert (await controller_b.event("attention_forms_changed"))["data"] == {"count": 0}

        # Reconnect to graced session A via hello(session_id=...) must bind forms immediately.
        reconnected = await connect_replay(server, "unix")
        clients.append(reconnected)
        reconnect_hello = await reconnected.request(1, "hello", {
            "protocol_version": "1.2",
            "features": ["session_replay_seq", *features],
            "session_id": session_a,
        })
        assert "result" in reconnect_hello, reconnect_hello
        assert forms_a.available, "reconnecting controller via hello(session_id=...) must bind forms immediately"

        peer_a2 = FormConnection(True)
        peers.append(peer_a2)
        replies_a2: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        op_a2 = FormOperation(forms_a, "srv-a", "ask", "call-a2", lambda: True, AbortSignal(), deadline=loop.time() + 30)
        peer_a2.sent(1, op_a2)
        assert peer_a2.dispatch(
            _peer_form("fa2", params={"message": "canary-a2", "requestedSchema": SCHEMA}), replies_a2.put, parent=1,
        )
        ev_a2 = await reconnected.event("attention_forms_changed")
        assert ev_a2["session_id"] == session_a and ev_a2["data"] == {"count": 1}
        assert "canary-a2" not in str(ev_a2)
        [row_a2] = forms_a.list()
        detail_a2 = await reconnected.request(
            2, "attention_form", {"session_id": session_a, "id": row_a2["id"], "operation": "detail"},
        )
        assert detail_a2["result"]["form"]["message"] == "canary-a2"
        submit_a2 = await reconnected.request(
            3, "attention_form", {
                "session_id": session_a, "id": row_a2["id"], "operation": "submit",
                "action": "accept", "content": {"label": ANSWER},
            },
        )
        assert submit_a2["result"] == {"state": "claimed"}
        assert (await await_or_fail(replies_a2.get(), what="reconnected session A form accepted"))["result"] == {
            "action": "accept", "content": {"label": ANSWER},
        }
        assert (await reconnected.event("attention_forms_changed"))["data"] == {"count": 0}

        # Metadata-only event is not persisted or replayed on join.
        rejoined = await reconnected.request(4, "session_history_and_subscribe", {"session_id": session_a})
        assert "result" in rejoined, rejoined
        assert not any(
            entry.get("event") == "attention_forms_changed"
            for entry in rejoined["result"].get("history", ())
        )
        assert "canary-a" not in str(rejoined) and "canary-a2" not in str(rejoined)

        # Last-detach after reconnect withdraws any new pending form.
        peer_a3 = FormConnection(True)
        peers.append(peer_a3)
        replies_a3: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        op_a3 = FormOperation(forms_a, "srv-a", "ask", "call-a3", lambda: True, AbortSignal(), deadline=loop.time() + 30)
        peer_a3.sent(1, op_a3)
        assert peer_a3.dispatch(
            _peer_form("fa3", params={"message": "canary-a3", "requestedSchema": SCHEMA}), replies_a3.put, parent=1,
        )
        assert (await reconnected.event("attention_forms_changed"))["data"] == {"count": 1}
        await reconnected.close()
        assert (await await_or_fail(replies_a3.get(), what="post-reconnect detach cancels form"))["result"] == {
            "action": "cancel",
        }
        assert not forms_a.available and not forms_a.list()
        await controller_b.request(8, "status", {})
        for client in (controller_a, controller_b, participant, reconnected):
            assert not any(
                frame.get("params", {}).get("event") == "replay_stream_ended"
                for frame in client.wire_received
            )
    finally:
        for peer in peers:
            peer.close()
        for client in clients:
            await client.close()
        await server.close()


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["hello", "resume"])
@pytest.mark.parametrize("outcome", ["commit", "failure", "detach"])
async def test_replacement_peer_negotiates_forms_before_controller_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, outcome: str,
) -> None:
    class Fixture(_HTTPFormFixture):
        headers_seen = queue.Queue()

    async def send_loopback(transport, request):
        assert request.url.host == "127.0.0.1" and request.url.port == http.server_port
        return await _REAL_ASYNC_HTTP(transport, request)

    http = LoopbackHTTPServer(("127.0.0.1", 0), Fixture)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    # test-contract: seam permit HTTP only to the real loopback MCP peer.
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send_loopback)
    config_path = home_config_path(tmp_path)
    config_path.parent.mkdir(mode=0o700, parents=True)
    config_path.write_text(json.dumps({"servers": {"fixture": {
        "transport": "streamable-http", "url": f"http://127.0.0.1:{http.server_port}/mcp",
    }}}))
    server = replay_server(tmp_path, "unix", lambda _p, model, _h: (FakeBackend([]), model or "offline"))
    features = ("multi_controller", "approval_reconnect", "session_mcp_bindings", "resume_attach", "attention_form_v1")
    clients = []
    initialized, proceed = asyncio.Event(), asyncio.Event()
    peer = FormConnection(True)
    answers: asyncio.Queue[dict] = asyncio.Queue()
    thread.start()
    try:
        await server.start()
        first = await connect_replay(server, "unix")
        clients.append(first)
        assert "result" in await negotiate(first, extra=features, protocol_version="1.2")
        bindings = [{"server": "fixture", "headers": {"Authorization": "Bearer first"}}]
        opened = await first.request(2, "new_session", {"mcp_bindings": bindings})
        sid = opened["result"]["session"]["session_id"]
        record = server.controllers.resident(sid)
        agent_loop = record.runtime.loop
        forms = agent_loop.tool_registry.mcp_forms
        await agent_loop.ensure_mcp_servers()
        assert Fixture.headers_seen.get_nowait() == {"elicitation": {}}
        owner = server.controllers.owner_of(record)
        await first.close()
        await owner.release_controller()
        assert not forms.available

        broadcasts = []
        publish = server.connections.publish_session

        def observe(owner, descriptor, session_id, **fields):
            if descriptor is EventDescriptor.ATTENTION_FORMS_CHANGED:
                broadcasts.append(fields["data"])
            return publish(owner, descriptor, session_id, **fields)

        # test-contract: seam observe the real event publisher even while hello buffers output.
        monkeypatch.setattr(server.connections, "publish_session", observe)
        ensure = agent_loop._ensure_mcp_servers

        async def gate_discovery():
            await ensure()
            initialized.set()
            await await_or_fail(proceed.wait(), what="finish replacement lifecycle setup")
            if outcome == "failure":
                raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "replacement setup failed")

        # test-contract: seam stop after real replacement discovery, before lifecycle commit.
        monkeypatch.setattr(agent_loop, "_ensure_mcp_servers", gate_discovery)
        returning = await connect_replay(server, "unix")
        clients.append(returning)
        params = {"session_id": sid, "mcp_bindings": [
            {"server": "fixture", "headers": {"Authorization": "Bearer replacement"}},
        ]}
        if method == "hello":
            params.update(protocol_version="1.2", features=["session_replay_seq", *features])
        else:
            assert "result" in await negotiate(returning, extra=features, protocol_version="1.2")
        await returning.send(2, method, params)
        await await_or_fail(initialized.wait(), what="replacement finished real MCP discovery")
        assert Fixture.headers_seen.get_nowait() == {"elicitation": {}}, "replacement initialize omitted elicitation"
        assert forms.available, "replacement discovered MCP with no staged form owner"

        # Model an in-flight tool form while the lifecycle is paused. The real
        # HTTP peer above verifies capability negotiation, not just this registry.
        operation = FormOperation(forms, "fixture", "ask", "during-rebind", lambda: True, AbortSignal(),
                                  deadline=asyncio.get_running_loop().time() + hang_guard())
        peer.sent(1, operation)
        assert peer.dispatch(_peer_form("replacement"), answers.put, parent=1)
        # Dispatch publishes synchronously; settlement runs in the owned peer task.
        [row] = forms.list()
        target = {"session_id": sid, "id": row["id"]}
        # Hello does not dispatch concurrent reads until it handshakes. Resume
        # has a live control lane, so try both operations before releasing it.
        if method == "resume":
            for request_id, operation_params in (
                (3, {"operation": "detail"}),
                (4, {"operation": "submit", "action": "decline"}),
            ):
                assert "error" in await returning.request(request_id, "attention_form", {**target, **operation_params})
        assert answers.empty(), "a staged form was answered before commit"
        assert not broadcasts, "a staged form published before commit"

        if outcome == "detach":
            await returning.close()
        else:
            proceed.set()
            result = await returning.response(2)
            if outcome == "commit":
                assert "result" in result, result
                changed = await returning.event("attention_forms_changed")
                assert changed["session_id"] == sid and changed["data"] == {"count": 1}
                detail = await returning.request(5, "attention_form", {**target, "operation": "detail"})
                assert detail["result"]["form"]["message"] == PROMPT
                await returning.close()
            else:
                assert result["error"]["message"] == "replacement setup failed"
                assert not broadcasts, "failed setup published a form event"
        assert (await await_or_fail(answers.get(), what="last staged or committed owner withdraws form"))["result"] == {
            "action": "cancel",
        }
        assert not forms.available and not forms.list()
        if outcome != "commit":
            assert not broadcasts, "an uncommitted form published an event"
    finally:
        proceed.set()
        peer.close()
        for client in clients:
            await client.close()
        await server.close()
        await asyncio.to_thread(http.shutdown)
        http.server_close()
        await asyncio.to_thread(thread.join, hang_guard())
