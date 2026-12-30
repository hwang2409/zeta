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

import pytest
from prompt_toolkit.keys import Keys

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.serve_close import close_serve
from tests.support.server_client import event, request
from tests.test_attention_batch_ui import _make_app, _press, _rendered_text, _session
from tests.test_server import _connect
from zeta.core.abort import AbortSignal
from zeta.mcp.config import MCPConfig, MCPServerConfig, home_config_path
from zeta.mcp.forms import FORM_OPERATION, FormConnection, FormOperation, SessionForms
from zeta.mcp.forms.schema import FormError
from zeta.mcp.http import StreamableHTTPMCPClient
from zeta.mcp.mount import mount_mcp_servers
from zeta.protocol.types import TextContent, ToolCall
from zeta.server import ZetaServer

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
async def test_stdio_form_uses_real_decisions_keys_and_keeps_chat_clean(tmp_path: Path) -> None:
    opened = _session(tmp_path, "form-test")
    app = await _make_app(tmp_path, opened, opened.store.session_id)
    async with owned_app(app):
        registry = app.loop.tool_registry
        app.start_decisions_poll()
        published = asyncio.Event()
        registry.mcp_forms.attach("test-publication", published.set)
        mount = await mount_mcp_servers(registry, MCPConfig(tmp_path / "mcp.json", {"fixture": _config()}))
        app.loop.attach_mcp_mount(mount)
        call = asyncio.create_task(registry.execute(ToolCall("owner-1", "fixture__ask", {})))
        try:
            await await_or_fail(published.wait(), what="stdio form publication")
            assert app.decisions_count == 1
            assert "server form" in _rendered_text(app)
            _press(app, Keys.ControlM)
            rendered = _rendered_text(app)
            assert "label (string, required)" in rendered
            assert "Do not enter secrets" in rendered
            _press(app, "a")
            _press(app, Keys.ControlS)
            assert "Check required fields" in _rendered_text(app)
            _press(app, Keys.ControlH)
            for char in ANSWER:
                _press(app, char)
            _press(app, Keys.ControlS)
            result = await await_or_fail(call, what="stdio form response")
            assert result.get("isError") is True
            assert "remote content withheld" in str(result)
            assert app.decisions_count == 0
            assert ANSWER not in app._active_session.default_buffer.text
            assert not app._attention_replies(opened.store.session_id).staged()
            _no_bytes(tmp_path)
        finally:
            registry.mcp_forms.detach("test-publication")
            call.cancel()
            await await_or_fail(asyncio.gather(call, return_exceptions=True), what="stdio call cleanup")


@pytest.mark.platform
@pytest.mark.asyncio
async def test_connected_serve_form_detail_and_submit_run_during_turn(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_path = home_config_path(home)
    config_path.parent.mkdir(parents=True)
    fixture = tmp_path / "fixture.py"
    fixture.write_text(f"import sys; sys.argv[1:] = {[PROMPT, json.dumps(SCHEMA), ANSWER]!r}\n" + STDIO)
    config_path.write_text(json.dumps({"servers": {"fixture": {
        "transport": "stdio", "command": sys.executable, "args": ["-u", str(fixture)], "trusted": True,
    }}}))
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("turn-tool", "fixture__ask", {})]),
        ScriptedTurn([TextContent("finished")]),
    ])
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex", require_tools=True,
                        backend_factory=lambda _p, model, _h: (backend, model or "offline"))
    reader, writer = await _connect(server)
    try:
        async def rpc(method, params):
            frames = await request(reader, writer, method, method, params)
            return frames[-1]

        hello = await rpc("hello", {"protocol_version": "1.1", "features": ["attention_form_v1", "new_session_settings"]})
        assert "attention_form" in hello["result"]["capabilities"]["requests"]
        started = await rpc("new_session", {"provider": "codex", "approval_mode": "allow", "model": "offline"})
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
        await close_serve(server, writer)
    _no_bytes(home)


class _HTTPFormFixture(BaseHTTPRequestHandler):
    replies: ClassVar[dict[str, queue.Queue]]
    headers_seen: ClassVar[queue.Queue]

    def log_message(self, *_args: object) -> None:
        pass

    def _respond(self, status: int, value: dict | None = None) -> None:
        body = b"" if value is None else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.send_header("mcp-session-id", "form-session")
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
async def test_http_form_replies_are_separate_same_session_posts_for_exact_call(tmp_path: Path) -> None:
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
                       deadline=asyncio.get_running_loop().time() + (0.1 if loss == "expiry" else 10))
    connection.sent(1, op)
    replies = asyncio.Queue()
    stream = object()
    try:
        assert connection.dispatch(_peer_form("peer-id"), replies.put, stream, parent=1)
        assert len(forms.list()) == 1
        assert connection.dispatch(_peer_form("peer-id"), replies.put, stream, parent=1)
        if loss == "detach":
            forms.detach("controller")
        elif loss == "owner":
            connection.ended(1, delivered_result=False)
        elif loss == "peer":
            connection.dispatch({"method": "notifications/cancelled", "params": {"requestId": "peer-id"}},
                                replies.put, stream, parent=1)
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
    stream = object()
    try:
        connection.sent(1, ops[0])
        connection.dispatch(_peer_form("bad", params={}), replies.put, stream)
        assert (await await_or_fail(replies.get(), what="invalid form reply"))["error"]["code"] == -32602
        connection.sent(2, ops[1])
        connection.dispatch(_peer_form("ambiguous"), replies.put, stream)
        assert (await await_or_fail(replies.get(), what="ambiguous form reply"))["result"] == {"action": "cancel"}
        assert not forms.list()
        assert not any(op.contaminated for op in ops)
    finally:
        connection.close()
        forms.close()
