from __future__ import annotations

import asyncio
import json
import os
from functools import partial
from pathlib import Path

import httpx
import pytest

from tests.support.account_homes import build_account_home
from tests.support.branch_reads import branch_messages
from tests.support.completion import ManualDeadlineClock, completion_control
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from zeta.accounts import AccountId
from zeta.agent.durable import durable_message
from zeta.config.settings import load_settings, resolve
from zeta.core.project_context import ProjectContext
from zeta.core.session import SessionManager
from zeta.core.slash import resolve_session_budget
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    StreamEventType,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.providers.completion import TRANSPORT_IDLE_SECONDS
from zeta.providers.factory import build_backend
from zeta.providers.ollama import DEFAULT_OLLAMA_MODEL, OllamaBackend, OllamaError
from zeta.providers.transport import cleanup_transport
from zeta.runtime.cleanup import close_session
from zeta.runtime.composition import compose_runtime
from zeta.runtime.loop import AgentLoop
from zeta.server import model_selection
from zeta.server import runtime as server_runtime
from zeta.skills.agent_catalog import AgentCatalog
from zeta.skills.catalog import SkillCatalog
from zeta.tui.bootstrap import build_backend as build_interactive_backend

_ORIGINAL_HTTP_REQUEST = httpx.HTTPTransport.handle_request
_ORIGINAL_ASYNC_HTTP_REQUEST = httpx.AsyncHTTPTransport.handle_async_request
_STALL_SECONDS = 0.05
_CLIENT_DEADLINE_SECONDS = 10.0


async def _captured_num_ctx(backend: OllamaBackend) -> int:
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=(
                json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"
            ).encode(),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        probe = OllamaBackend(
            model=backend.model,
            base_url=backend.base_url,
            client=client,
            stall_seconds=backend.stall_seconds,
            stall_retries=backend.stall_retries,
            diagnostics_path=backend.diagnostics_path,
            token_budget=backend.token_budget,
            model_context_window=backend.model_context_window,
        )
        [event async for event in probe.complete([], [], control=completion_control())]
    return payloads[0]["options"]["num_ctx"]


@pytest.fixture(autouse=True)
def _use_real_ollama_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER")


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.yielded = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            self.yielded += 1
            yield chunk


class _ClosingStream(httpx.AsyncByteStream):
    def __init__(
        self, stream: httpx.AsyncByteStream, transport: _LoopbackAsyncHTTPTransport
    ) -> None:
        self.stream = stream
        self.transport = transport

    async def __aiter__(self):
        async for chunk in self.stream:
            yield chunk

    async def aclose(self) -> None:
        await self.stream.aclose()
        self.transport.closed_streams += 1


class _LoopbackAsyncHTTPTransport(httpx.AsyncHTTPTransport):
    """Use the captured real transport only for this test server."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.closed_streams = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host in {"127.0.0.1", "localhost", "::1"}
        response = await _ORIGINAL_ASYNC_HTTP_REQUEST(self, request)
        response.stream = _ClosingStream(response.stream, self)
        return response


class _TCPHTTPServer:
    def __init__(self) -> None:
        self.scripts: list = []
        self.calls = 0
        self.request_bodies: list[bytes] = []
        self.first_body_sent = asyncio.Event()
        self.second_request_received = asyncio.Event()
        self.server: asyncio.Server | None = None
        self.tasks: set[asyncio.Task] = set()

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)

    @property
    def url(self) -> str:
        assert self.server is not None
        return f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        self.tasks.add(task)
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            content_length = next(
                (
                    int(line.split(b":", 1)[1])
                    for line in headers.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                ),
                0,
            )
            body = await reader.readexactly(content_length) if content_length else b""
            self.request_bodies.append(body)
            script = self.scripts[min(self.calls, len(self.scripts) - 1)]
            self.calls += 1
            if self.calls == 2:
                self.second_request_received.set()
            await script(writer, self)
        except (asyncio.IncompleteReadError, ConnectionError, BrokenPipeError):
            pass
        finally:
            self.tasks.discard(task)
            writer.close()

    async def close(self) -> None:
        assert self.server is not None
        self.server.close()
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.server.wait_closed()


@pytest.fixture
async def tcp_http_server(monkeypatch: pytest.MonkeyPatch):
    # The loopback transport captures the real method before conftest's
    # autouse network blocker patches it, without mutating HTTPX module state.
    assert httpx.AsyncHTTPTransport is httpx._transports.default.AsyncHTTPTransport

    def loopback_request(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        assert request.url.host in {"127.0.0.1", "localhost", "::1"}
        return _ORIGINAL_HTTP_REQUEST(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", loopback_request)
    server = _TCPHTTPServer()
    await server.start()
    try:
        yield server
    finally:
        await server.close()
        assert httpx.AsyncHTTPTransport is httpx._transports.default.AsyncHTTPTransport


def _show_response(payload: dict, *, status: int = 200):
    async def respond(writer, server) -> None:
        await _response(
            writer,
            server,
            [json.dumps(payload).encode()],
            status=status,
        )

    return respond


async def _response(
    writer, server, body_chunks, *, status=200, wait=None, wait_before=None
):
    body = b"".join(body_chunks)
    writer.write(
        f"HTTP/1.1 {status} Test\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
    )
    await writer.drain()
    if wait_before is not None:
        await wait_before.wait()
    for index, chunk in enumerate(body_chunks):
        writer.write(chunk)
        await writer.drain()
        if index == 0:
            server.first_body_sent.set()
        if wait is not None and index == 0:
            await wait.wait()


class _DelayedLinesResponse:
    status_code = 200

    def __init__(self, rows: list[tuple[float, str]]) -> None:
        self.rows = rows

    async def aiter_bytes(self):
        for delay, line in self.rows:
            await asyncio.sleep(delay)
            yield line.encode() + b"\n"


class _StreamContext:
    def __init__(self, response, header_delay: float = 0) -> None:
        self.response = response
        self.header_delay = header_delay

    async def __aenter__(self):
        await asyncio.sleep(self.header_delay)
        return self.response

    async def __aexit__(self, *args):
        return None


class _ScriptedClient:
    def __init__(self, scripts: list[tuple[float, list[tuple[float, str]]]]) -> None:
        self.scripts = scripts
        self.calls = 0

    def stream(self, *args, **kwargs):
        header_delay, rows = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        return _StreamContext(_DelayedLinesResponse(rows), header_delay)


from zeta.server.runtime import ServerRuntime


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_frame", "match"),
    [
        ({"message": {"content": 1}, "done": False}, "text delta"),
        ({"message": {"tool_calls": {}}, "done": False}, "tool_calls"),
        (
            {
                "message": {
                    "tool_calls": [
                        {"function": {"name": "bash", "arguments": "{bad"}}
                    ]
                },
                "done": False,
            },
            "arguments are malformed JSON",
        ),
        ({"message": {"content": "leak"}, "done": "yes"}, "done must"),
        (
            {"message": {"content": "leak"}, "prompt_eval_count": "bad"},
            "prompt_eval_count",
        ),
        (
            {"message": {"content": "leak"}, "prompt_eval_count": -1},
            "prompt_eval_count",
        ),
        (
            {"message": {"content": "leak"}, "eval_count": False},
            "eval_count",
        ),
        (
            {"message": {"content": "leak"}, "eval_count": -1},
            "eval_count",
        ),
    ],
)
async def test_ollama_rejects_malformed_first_frame_before_emitting_events(
    bad_frame, match
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=(json.dumps(bad_frame) + "\n").encode()
            )
        )
    ) as client:
        events = []
        with pytest.raises(OllamaError, match=match):
            async for event in OllamaBackend(client=client).complete([], [], control=completion_control()):
                events.append(event)
        assert events == []


@pytest.mark.asyncio
async def test_ollama_rejects_later_frame_without_emitting_its_text() -> None:
    rows = [
        {"message": {"content": "good"}},
        {"message": {"content": "bad", "tool_calls": {}}, "done": True},
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                content=("\n".join(json.dumps(row) for row in rows) + "\n").encode(),
            )
        )
    ) as client:
        events = []
        with pytest.raises(OllamaError, match="tool_calls"):
            async for event in OllamaBackend(client=client).complete([], [], control=completion_control()):
                events.append(event)
        assert [
            event.delta
            for event in events
            if event.type is StreamEventType.MESSAGE_UPDATE
        ] == ["good"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prompt_eval_count", "bad"),
        ("prompt_eval_count", -1),
        ("eval_count", False),
        ("eval_count", -1),
    ],
)
async def test_ollama_rejects_later_malformed_frame_without_emitting_its_text(
    field: str, value: object
) -> None:
    rows = [
        {"message": {"content": "good"}},
        {"message": {"content": "bad"}, field: value, "done": True},
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                content=("\n".join(json.dumps(row) for row in rows) + "\n").encode(),
            )
        )
    ) as client:
        events = []
        with pytest.raises(OllamaError, match=field):
            async for event in OllamaBackend(client=client).complete([], [], control=completion_control()):
                events.append(event)
        assert [event.delta for event in events if event.type is StreamEventType.MESSAGE_UPDATE] == [
            "good"
        ]


def test_ollama_endpoint_uses_global_settings_but_not_project_settings(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "settings.toml").write_text(
        'ollama_base_url = "http://settings.example"\n', encoding="utf-8"
    )
    project = tmp_path / "project" / ".zeta"
    project.mkdir(parents=True)
    (project / "settings.toml").write_text(
        'ollama_base_url = "http://project.example"\n', encoding="utf-8"
    )
    monkeypatch.delenv("ZETA_OLLAMA_BASE_URL", raising=False)
    backend, _ = build_backend("ollama", None, home=tmp_path)
    assert isinstance(backend, OllamaBackend)
    assert backend.base_url == "http://settings.example"


def test_ollama_explicit_endpoint_beats_environment_and_settings(tmp_path, monkeypatch) -> None:
    (tmp_path / "settings.toml").write_text(
        'ollama_base_url = "http://settings.example"\n', encoding="utf-8"
    )
    monkeypatch.setenv("ZETA_OLLAMA_BASE_URL", "http://environment.example")
    backend, _ = build_backend(
        "ollama", None, home=tmp_path, ollama_base_url="http://explicit.example"
    )
    assert isinstance(backend, OllamaBackend)
    assert backend.base_url == "http://explicit.example"


def test_ollama_endpoint_environment_overrides_home_settings(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "settings.toml").write_text(
        'ollama_base_url = "http://settings.example"\n', encoding="utf-8"
    )
    monkeypatch.setenv("ZETA_OLLAMA_BASE_URL", "http://environment.example/")
    backend, model = build_backend("ollama", None, home=tmp_path)
    assert model == DEFAULT_OLLAMA_MODEL
    assert isinstance(backend, OllamaBackend)
    assert backend.base_url == "http://environment.example"


@pytest.mark.asyncio
async def test_ollama_chat_streams_text_and_tool_call() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        rows = [
            {"message": {"role": "assistant", "content": "hi"}},
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "bash", "arguments": {"command": "pwd"}}}
                    ],
                },
                "done": True,
            },
        ]
        return httpx.Response(
            200, content="\n".join(json.dumps(row) for row in rows).encode()
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OllamaBackend(client=client)
        events = [
            event
            async for event in backend.complete(
                [Message(MessageRole.USER, [TextContent("hello")])],
                [{"name": "bash", "parameters": {"type": "object"}}],
            control=completion_control())
        ]
    assert backend.model == DEFAULT_OLLAMA_MODEL
    assert [event.type for event in events] == [
        StreamEventType.MESSAGE_START,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_UPDATE,
        StreamEventType.MESSAGE_END,
    ]
    assert events[-1].message is not None
    assert events[-1].message.content[-1].tool_call.name == "bash"  # type: ignore[union-attr]
    assert seen["tools"][0]["function"]["name"] == "bash"


@pytest.mark.asyncio
async def test_ollama_rejects_malformed_tool_arguments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        row = {
            "message": {
                "tool_calls": [{"function": {"name": "bash", "arguments": "{bad"}}]
            }
        }
        return httpx.Response(200, content=(json.dumps(row) + "\n").encode())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(OllamaError, match="arguments are malformed JSON"):
            [event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())]


@pytest.mark.asyncio
async def test_ollama_accepts_assistant_tool_use_on_follow_up() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=(
                json.dumps({"message": {"content": "done"}, "done": True}) + "\n"
            ).encode(),
        )

    assistant = Message(
        MessageRole.ASSISTANT,
        [
            TextContent("calling"),
            __import__(
                "zeta.protocol.types", fromlist=["ToolUseContent"]
            ).ToolUseContent(
                __import__("zeta.protocol.types", fromlist=["ToolCall"]).ToolCall(
                    "ollama-0", "bash", {"command": "pwd"}
                )
            ),
        ],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        events = [
            event
            async for event in OllamaBackend(client=client).complete([assistant], [], control=completion_control())
        ]
    assert events[-1].message is not None
    assert seen[0]["messages"][0]["tool_calls"][0]["function"]["name"] == "bash"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "token_budget", "expected"),
    [
        ("qwen3:4b", None, 8_192),
        ("qwen3:4b-instruct", 32_768, 32_768),
        ("qwen3:4b-instruct", 16_000, 16_000),
        ("locally-created-model", None, 8_192),
        ("qwen3:4b", 6_000, 6_000),
        ("qwen3:4b", 100_000, 100_000),
    ],
)
async def test_ollama_num_ctx_sends_the_budget_it_is_given(
    model: str, token_budget: int | None, expected: int
) -> None:
    backend = OllamaBackend(model=model, token_budget=token_budget)
    assert await _captured_num_ctx(backend) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "expected"), [(100_000, 32_768), (16_000, 16_000)])
async def test_ollama_instruct_num_ctx_uses_effective_budget(
    requested: int, expected: int
) -> None:
    effective, _ = resolve_session_budget(
        requested, True, "ollama", "qwen3:4b-instruct", None
    )
    assert effective == expected
    assert await _captured_num_ctx(
        OllamaBackend(model="qwen3:4b-instruct", token_budget=effective)
    ) == expected


@pytest.mark.asyncio
async def test_unknown_ollama_model_reads_context_window_once(tcp_http_server) -> None:
    tcp_http_server.scripts = [
        _show_response(
            {
                "model_info": {
                    "general.architecture": "qwen2",
                    "qwen2.context_length": 65_536,
                },
                "parameters": "temperature 0.7",
            }
        )
    ]

    backend, _ = await asyncio.to_thread(
        build_backend,
        "ollama",
        "local-model",
        ollama_base_url=tcp_http_server.url,
    )

    assert isinstance(backend, OllamaBackend)
    assert backend.model_context_window == 65_536
    assert backend.token_budget == 65_536
    assert tcp_http_server.calls == 1
    assert json.loads(tcp_http_server.request_bodies[0]) == {"model": "local-model"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_budget", "expected_budget"),
    [(None, 65_536), (32_768, 32_768)],
)
async def test_unknown_ollama_window_is_used_by_the_whole_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tcp_http_server,
    requested_budget: int | None,
    expected_budget: int,
) -> None:
    tcp_http_server.scripts = [
        _show_response({"model_info": {"qwen2.context_length": 65_536}})
    ]
    monkeypatch.setenv("ZETA_OLLAMA_BASE_URL", tcp_http_server.url)
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    config = resolve(
        load_settings(home=home, project_dir=project / ".zeta").settings,
        cli_provider="ollama",
        cli_model="local-model",
        cli_yolo=None,
        cli_token_budget=requested_budget,
        default_provider="codex",
    )
    manager = SessionManager(home)

    composition = await asyncio.to_thread(
        lambda: compose_runtime(
            home=home,
            cwd=project,
            manager=manager,
            config=config,
            provider="ollama",
            model="local-model",
            project_context=ProjectContext("system", ()),
            backend_builder=build_interactive_backend,
            skill_catalog=SkillCatalog.empty(),
            agent_catalog=AgentCatalog.empty(),
        )
    )
    try:
        backend = composition.loop.backend
        persisted = manager.read_metadata(composition.opened.metadata.session_id)
        assert isinstance(backend, OllamaBackend)
        assert backend.model_context_window == 65_536
        assert backend.token_budget == expected_budget
        assert composition.loop.context_assembler.token_budget == expected_budget
        assert persisted.compaction_budget == expected_budget
        assert tcp_http_server.calls == 1
    finally:
        await close_session(composition.loop)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"model_info": {}},
        {"model_info": {"qwen2.context_length": 0}},
        {"model_info": {"qwen2.context_length": "32768"}},
    ],
)
async def test_unknown_ollama_model_invalid_show_falls_back(
    tcp_http_server, payload: dict
) -> None:
    tcp_http_server.scripts = [_show_response(payload)]

    backend, _ = await asyncio.to_thread(
        build_backend,
        "ollama",
        "local-model",
        ollama_base_url=tcp_http_server.url,
        token_budget=32_768,
    )

    assert isinstance(backend, OllamaBackend)
    assert backend.model_context_window == 8_192
    assert backend.token_budget == 8_192


@pytest.mark.asyncio
async def test_unknown_ollama_model_show_error_falls_back(tcp_http_server) -> None:
    tcp_http_server.scripts = [_show_response({"error": "failed"}, status=500)]

    backend, _ = await asyncio.to_thread(
        build_backend,
        "ollama",
        "local-model",
        ollama_base_url=tcp_http_server.url,
        token_budget=32_768,
    )

    assert isinstance(backend, OllamaBackend)
    assert backend.model_context_window == 8_192
    assert backend.token_budget == 8_192


@pytest.mark.asyncio
async def test_unknown_ollama_model_honors_num_ctx_parameter(tcp_http_server) -> None:
    tcp_http_server.scripts = [
        _show_response(
            {
                "model_info": {"qwen2.context_length": 65_536},
                "parameters": "temperature 0.7\nnum_ctx 24576\nstop END",
            }
        )
    ]

    backend, _ = await asyncio.to_thread(
        build_backend,
        "ollama",
        "local-model",
        ollama_base_url=tcp_http_server.url,
        token_budget=32_768,
    )

    assert isinstance(backend, OllamaBackend)
    assert backend.model_context_window == 24_576
    assert backend.token_budget == 24_576


def test_ollama_build_uses_resolved_transport_settings(tmp_path) -> None:
    backend, _ = build_backend(
        "ollama",
        None,
        home=tmp_path,
        stall_seconds=7,
        stall_retries=4,
        ollama_base_url="http://resolved.example",
    )
    assert isinstance(backend, OllamaBackend)
    assert backend.base_url == "http://resolved.example"
    assert backend.stall_seconds == 7
    assert backend.stall_retries == 4


@pytest.mark.asyncio
async def test_ollama_rejects_premature_eof_and_top_level_error() -> None:
    for row, match in [
        ({"message": {"content": "partial"}}, "ended before"),
        ({"error": "bad model"}, "error"),
    ]:

        def handler(request: httpx.Request, row=row) -> httpx.Response:
            return httpx.Response(200, content=(json.dumps(row) + "\n").encode())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(OllamaError, match=match):
                [event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())]


@pytest.mark.asyncio
async def test_ollama_preserves_multiple_frame_calls_and_usage() -> None:
    rows = [
        {"message": {"tool_calls": [{"function": {"name": "one", "arguments": {}}}]}},
        {
            "message": {"tool_calls": [{"function": {"name": "two", "arguments": {}}}]},
            "done": True,
            "done_reason": "tool_calls",
            "prompt_eval_count": 3,
            "prompt_eval_cached_count": 1,
            "eval_count": 4,
        },
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                content=("\n".join(json.dumps(row) for row in rows) + "\n").encode(),
            )
        )
    ) as client:
        events = [
            event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())
        ]
    calls = [event.tool_call for event in events if event.tool_call is not None]
    assert len({call.id for call in calls}) == 2
    assert all(call.id.startswith("ollama-") for call in calls)
    assert events[-1].data["stop_reason"] == "tool_use"
    assert events[-1].data["usage"] == {
        "prompt_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 1},
        "completion_tokens": 4,
        "input_tokens": 2,
        "output_tokens": 4,
        "cache_read_input_tokens": 1,
    }


@pytest.mark.asyncio
async def test_ollama_rejects_stream_line_over_one_mibibyte() -> None:
    chunk = b"x" * (256 * 1024)
    stream = _ChunkStream([chunk] * 8)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=stream)
        )
    ) as client:
        with pytest.raises(OllamaError, match="stream line exceeded 1048576 bytes"):
            [event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())]
    assert stream.yielded == 5


@pytest.mark.asyncio
async def test_ollama_accepts_stream_line_at_one_mibibyte() -> None:
    row = json.dumps({"message": {"content": "ok"}, "done": True}).encode()
    stream = _ChunkStream([row + b" " * (1024 * 1024 - len(row)), b"\n"])
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=stream)
        )
    ) as client:
        events = [
            event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())
        ]
    assert events[-1].message == Message(
        MessageRole.ASSISTANT, [TextContent("ok")]
    )


@pytest.mark.asyncio
async def test_ollama_retries_connect_error_and_closes_owned_client(
    monkeypatch,
) -> None:
    class OwnedClient:
        def __init__(self, **kwargs) -> None:
            self.closed = False

        def stream(self, *args, **kwargs):
            raise httpx.ConnectError(
                "offline", request=httpx.Request("POST", "http://ollama")
            )

        async def aclose(self) -> None:
            self.closed = True
            clients.append(self)

    clients: list[OwnedClient] = []
    monkeypatch.setattr("zeta.providers.ollama.httpx.AsyncClient", OwnedClient)
    monkeypatch.setattr("zeta.providers.completion.retry_wait_seconds", lambda *args: 0)
    backend = OllamaBackend(stall_retries=1)
    with pytest.raises(OllamaError):
        [event async for event in backend.complete([], [], control=completion_control())]
    assert clients == []
    await backend.aclose()
    assert len(clients) == 1
    assert clients[0].closed


@pytest.mark.asyncio
async def test_ollama_503_honors_retry_after(monkeypatch) -> None:
    calls = 0
    sleeps: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                503,
                headers={"retry-after": "7"},
                text="temporarily unavailable",
                request=request,
            )
        return httpx.Response(
            200,
            content=b'{"message":{"content":"ok"},"done":true}\n',
            request=request,
        )

    async def no_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("zeta.providers.transport.asyncio.sleep", no_sleep)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        events = [
            event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())
        ]

    assert calls == 2
    assert sleeps == [7.0]
    retry = next(event for event in events if event.type is StreamEventType.RETRY)
    assert retry.data["text"].startswith("503 server error, retrying")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("done_reason", "expected"),
    [("stop", "end_turn"), ("length", "max_tokens")],
)
async def test_ollama_01211_done_reasons_are_normalized(done_reason, expected) -> None:
    row = {
        "message": {"content": "answer"},
        "done": True,
        "done_reason": done_reason,
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=(json.dumps(row) + "\n").encode()
            )
        )
    ) as client:
        events = [
            event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())
        ]
    assert events[-1].data["stop_reason"] == expected


def _endpoint_sources(
    home: Path,
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment_wins: bool,
) -> str:
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    (home / "settings.toml").write_text(
        'ollama_base_url = "http://settings.example"\n', encoding="utf-8"
    )
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "settings.toml").write_text(
        'ollama_base_url = "http://project.example"\n', encoding="utf-8"
    )
    if environment_wins:
        monkeypatch.setenv("ZETA_OLLAMA_BASE_URL", "http://environment.example")
        return "http://environment.example"
    monkeypatch.delenv("ZETA_OLLAMA_BASE_URL", raising=False)
    return "http://settings.example"


@pytest.mark.asyncio
@pytest.mark.parametrize("environment_wins", [True, False])
async def test_interactive_composition_resolves_ollama_endpoint_centrally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment_wins: bool
) -> None:
    home = tmp_path / "home"
    project_dir = tmp_path / "project" / ".zeta"
    expected = _endpoint_sources(home, project_dir, monkeypatch, environment_wins)
    config = resolve(
        load_settings(home=home, project_dir=project_dir).settings,
        cli_provider="ollama",
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=6_000,
    default_provider="codex",
    )
    builder_kwargs: dict[str, object] = {}

    def backend_builder(provider: str, model: str | None, **kwargs):
        builder_kwargs.update(kwargs)
        return build_interactive_backend(provider, model, **kwargs)

    composition = await asyncio.to_thread(lambda: compose_runtime(
        home=home,
        cwd=project_dir.parent,
        manager=SessionManager(home),
        config=config,
        provider="ollama",
        model=None,
        project_context=ProjectContext("system", ()),
        backend_builder=backend_builder,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    ))
    try:
        assert isinstance(composition.loop.backend, OllamaBackend)
        assert composition.loop.backend.base_url == expected
        assert builder_kwargs["token_budget"] == 6_000
        assert await _captured_num_ctx(composition.loop.backend) == 6_000
    finally:
        await close_session(composition.loop)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_budget", "expected_budget"),
    [(None, 40_960), (100_000, 40_960), (6_000, 6_000)],
    ids=["default", "larger-than-window", "smaller-than-window"],
)
async def test_interactive_ollama_budget_is_identical_everywhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_budget: int | None,
    expected_budget: int,
) -> None:
    monkeypatch.delenv("ZETA_OLLAMA_BASE_URL", raising=False)
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    config = resolve(
        load_settings(home=home, project_dir=project / ".zeta").settings,
        cli_provider="ollama",
        cli_model="qwen3:4b",
        cli_yolo=None,
        cli_token_budget=requested_budget,
    default_provider="codex",
    )
    manager = SessionManager(home)
    composition = await asyncio.to_thread(lambda: compose_runtime(
        home=home,
        cwd=project,
        manager=manager,
        config=config,
        provider="ollama",
        model="qwen3:4b",
        project_context=ProjectContext("system", ()),
        backend_builder=build_interactive_backend,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    ))
    try:
        backend = composition.loop.backend
        assert isinstance(backend, OllamaBackend)
        persisted = manager.read_metadata(composition.opened.metadata.session_id)
        assert persisted.compaction_budget == expected_budget
        assert composition.loop.context_assembler.token_budget == expected_budget
        assert await _captured_num_ctx(backend) == expected_budget
    finally:
        await close_session(composition.loop)


@pytest.mark.asyncio
async def test_resumed_ollama_budget_is_reconciled_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ZETA_OLLAMA_BASE_URL", raising=False)
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    manager = SessionManager(home)
    opened = await asyncio.to_thread(lambda: manager.create(
        provider="ollama",
        model="qwen3:4b",
        cwd=project,
        compaction_budget=100_000,
        budget_pinned=True,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    ))
    config = resolve(
        load_settings(home=home, project_dir=project / ".zeta").settings,
        cli_provider="ollama",
        cli_model="qwen3:4b",
        cli_yolo=None,
        cli_token_budget=None,
    default_provider="codex",
    )
    composition = await asyncio.to_thread(lambda: compose_runtime(
        home=home,
        cwd=project,
        manager=manager,
        config=config,
        provider="ollama",
        model="qwen3:4b",
        project_context=ProjectContext("system", ()),
        backend_builder=build_interactive_backend,
        opened=opened,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    ))
    try:
        backend = composition.loop.backend
        assert isinstance(backend, OllamaBackend)
        persisted = manager.read_metadata(composition.opened.metadata.session_id)
        assert persisted.compaction_budget == 40_960
        assert composition.loop.context_assembler.token_budget == 40_960
        assert await _captured_num_ctx(backend) == 40_960
    finally:
        await close_session(composition.loop)


@pytest.mark.asyncio
@pytest.mark.parametrize("environment_wins", [True, False])
async def test_server_session_creation_resolves_ollama_endpoint_centrally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment_wins: bool
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    expected = _endpoint_sources(home, project / ".zeta", monkeypatch, environment_wins)
    with (home / "settings.toml").open("a", encoding="utf-8") as settings:
        settings.write("token_budget = 6_001\n")
    original_default_backend = server_runtime.default_backend
    builder_kwargs: dict[str, object] = {}

    def default_backend(provider: str, model: str | None, path: Path, **kwargs):
        builder_kwargs.update(kwargs)
        return original_default_backend(provider, model, path, **kwargs)

    monkeypatch.setattr(server_runtime, "default_backend", default_backend)
    runtime = ServerRuntime(home, cwd=project, provider="ollama")
    try:
        await runtime.create_session(provider="ollama")
        assert runtime.loop is not None
        assert isinstance(runtime.loop.backend, OllamaBackend)
        assert runtime.loop.backend.base_url == expected
        assert builder_kwargs["token_budget"] == 6_001
        assert await _captured_num_ctx(runtime.loop.backend) == 6_001
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("environment_wins", [True, False])
async def test_server_provider_switch_resolves_ollama_endpoint_centrally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment_wins: bool
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    expected = _endpoint_sources(home, project / ".zeta", monkeypatch, environment_wins)
    monkeypatch.setattr(
        "zeta.providers.factory.model_context_window",
        lambda _model, _base_url: 8_192,
    )
    runtime = ServerRuntime(home, cwd=project, provider="codex")
    backend = runtime.backend_for_model("ollama", "locally-created-model")
    assert isinstance(backend, OllamaBackend)
    assert backend.base_url == expected
    assert await _captured_num_ctx(backend) == 8_192


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["tui", "serve"])
@pytest.mark.parametrize("cancel", [False, True], ids=["timeout", "cancel"])
async def test_ollama_model_recovery_keeps_loop_responsive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tcp_http_server, frontend: str, cancel: bool
) -> None:
    from zeta.cli.main import build_parser
    from zeta.tui.bootstrap import create_app

    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZETA_OLLAMA_BASE_URL", tcp_http_server.url)
    start_model, target = "qwen3:4b", "local:recovery"
    release_response = asyncio.Event()

    async def stalled_response(writer, server):
        await asyncio.wait_for(release_response.wait(), timeout=10)
        await _show_response({"model_info": {"qwen2.context_length": 65_536}})(writer, server)

    successful_probe = _show_response({"model_info": {"qwen2.context_length": 65_536}})
    tcp_http_server.scripts = [successful_probe, stalled_response, successful_probe]

    if frontend == "tui":
        monkeypatch.setattr("zeta.tui.app.build_backend", build_interactive_backend)
        args = build_parser().parse_args(["--provider", "ollama", "--model", start_model])
        app = await asyncio.to_thread(create_app, args)
        loop = app.loop
        close = app.close
    else:
        # A serve model switch needs a fallback model from Claude or Codex.
        start_model = "gpt-5.6-luna"
        account = (AccountId("codex", "default"),)
        await asyncio.to_thread(build_account_home, home, account, available=account, defaults=account)
        runtime = ServerRuntime(home, cwd=tmp_path, provider="codex")
        await runtime.create_session(provider="codex", model=start_model)
        loop = runtime.loop
        close = runtime.close
    context = loop.account_context
    manager = context.manager
    original = loop.backend
    original_budget = loop.context_assembler.token_budget
    recovery = None
    try:
        real_read = manager._read
        real_write = manager._write_unlocked
        wrote_model = False

        def write_and_lose_confirmation(metadata, *, directory_fd):
            nonlocal wrote_model
            real_write(metadata, directory_fd=directory_fd)
            wrote_model = metadata.model == target

        def fail_commit_reread(*args, **kwargs):
            if wrote_model:
                raise OSError("lost commit confirmation")
            return real_read(*args, **kwargs)

        with monkeypatch.context() as commit_fault:
            # test-contract: seam lose the commit confirmation after a real metadata write
            commit_fault.setattr(manager, "_write_unlocked", write_and_lose_confirmation)
            # test-contract: seam fail only the authoritative reread in the switch
            commit_fault.setattr(manager, "_read", fail_commit_reread)
            if frontend == "tui":
                assert (await app.slash_model(target)).startswith("model unchanged:")
            else:
                with pytest.raises(OSError, match="session settings were not persisted"):
                    await model_selection.apply(runtime, target, "ask")

        assert tcp_http_server.calls == 1
        assert context.account_state_unknown
        assert manager.read_metadata(context.metadata.session_id).model == target
        assert loop.backend is original

        recovery = asyncio.create_task(context.ensure_account_state(loop))
        await asyncio.wait_for(tcp_http_server.second_request_received.wait(), timeout=10)
        assert loop.backend is original, "recovery blocked the event loop until the Ollama timeout"
        assert context.metadata.model == start_model
        assert loop.context_assembler.token_budget == original_budget
        assert [json.loads(body) for body in tcp_http_server.request_bodies] == [{"model": target}] * 2

        if cancel:
            recovery.cancel()
            await asyncio.sleep(0)
            release_response.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(recovery, timeout=10)
            assert loop.backend is original
            assert context.metadata.model == start_model
            assert context.account_state_unknown
            await asyncio.wait_for(context.ensure_account_state(loop), timeout=10)
        else:
            await asyncio.wait_for(recovery, timeout=10)

        assert loop.backend is not original
        assert loop.backend.model == context.metadata.model == target
        expected = 65_536 if cancel else 8_192
        assert loop.backend.token_budget == loop.context_assembler.token_budget == expected
        assert not context.account_state_unknown
    finally:
        release_response.set()
        if recovery is not None:
            await asyncio.wait_for(asyncio.gather(recovery, return_exceptions=True), timeout=10)
        await close()


@pytest.mark.asyncio
async def test_server_ollama_create_and_switch_budgets_match_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(
        'provider = "ollama"\nmodel = "qwen3:4b"\ntoken_budget = 100000\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("ZETA_OLLAMA_BASE_URL", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    runtime = ServerRuntime(home, cwd=project, provider="ollama")
    try:
        await runtime.create_session(provider="ollama", model="qwen3:4b")
        assert runtime.loop is not None
        backend = runtime.loop.backend
        assert isinstance(backend, OllamaBackend)
        assert runtime.metadata.compaction_budget == 40_960
        assert runtime.loop.context_assembler.token_budget == 40_960
        assert await _captured_num_ctx(backend) == 40_960

        await model_selection.apply(runtime, "qwen3:4b", "ask")
        persisted = runtime.manager.read_metadata(runtime.session_id)
        assert persisted.compaction_budget == 40_960
        assert runtime.loop.context_assembler.token_budget == 40_960
        assert await _captured_num_ctx(backend) == 40_960
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_server_resume_reconciles_ollama_budget_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    manager = SessionManager(home)
    opened = await asyncio.to_thread(lambda: manager.create(
        provider="ollama",
        model="qwen3:4b",
        cwd=project,
        compaction_budget=100_000,
        budget_pinned=True,
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
    ))
    opened.store.close()
    monkeypatch.delenv("ZETA_OLLAMA_BASE_URL", raising=False)
    runtime = ServerRuntime(home, cwd=project, provider="ollama")
    try:
        await runtime.resume_session(opened.metadata.session_id)
        assert runtime.loop is not None
        backend = runtime.loop.backend
        assert isinstance(backend, OllamaBackend)
        persisted = manager.read_metadata(runtime.session_id)
        assert persisted.compaction_budget == 40_960
        assert runtime.loop.context_assembler.token_budget == 40_960
        assert await _captured_num_ctx(backend) == 40_960
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_server_switch_to_ollama_caps_persisted_assembler_and_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir(mode=0o700)
    project.mkdir()
    (home / "settings.toml").write_text(
        'provider = "claude"\nmodel = "claude-sonnet-4-6"\ntoken_budget = 100000\n',
        encoding="utf-8",
    )
    original_default_backend = server_runtime.default_backend

    def default_backend(provider: str, model: str | None, path: Path, **kwargs):
        if provider == "claude":
            selected = model or "claude-sonnet-4-6"
            return FakeBackend([]), selected
        return original_default_backend(provider, model, path, **kwargs)

    monkeypatch.setattr(server_runtime, "default_backend", default_backend)
    monkeypatch.delenv("ZETA_OLLAMA_BASE_URL", raising=False)
    account = (AccountId("anthropic", "default"),)
    await asyncio.to_thread(build_account_home, home, account, available=account, defaults=account)
    runtime = ServerRuntime(home, cwd=project, provider="claude")
    try:
        await runtime.create_session(
            provider="claude", model="claude-sonnet-4-6"
        )
        assert runtime.loop is not None
        assert runtime.loop.context_assembler.token_budget == 100_000

        await model_selection.apply(runtime, "qwen3:4b", "ask")

        backend = runtime.loop.backend
        assert isinstance(backend, OllamaBackend)
        persisted = runtime.manager.read_metadata(runtime.session_id)
        assert persisted.compaction_budget == 40_960
        assert runtime.loop.context_assembler.token_budget == 40_960
        assert await _captured_num_ctx(backend) == 40_960
    finally:
        await runtime.close()


def test_ollama_replays_removed_tool_call_and_result() -> None:
    from zeta.providers.ollama import _messages, _tools

    call_id = "agent-wait-call-1"
    messages = [
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall(call_id, "agent_wait", {"handles": ["h1"]}))],
        ),
        Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call_id, "completed")),
    ]
    payload = {
        "messages": _messages(messages),
        "tools": _tools([{"name": "bash", "description": "run a command", "parameters": {"type": "object"}}]),
    }

    assert payload["messages"][0]["tool_calls"] == [
        {"function": {"name": "agent_wait", "arguments": {"handles": ["h1"]}}}
    ]
    assert payload["messages"][1] == {
        "role": "tool",
        "tool_name": "agent_wait",
        "content": "completed",
    }
    assert all(tool["function"]["name"] != "agent_wait" for tool in payload["tools"])


def test_ollama_tool_result_payload_has_tool_name_and_matches_history() -> None:
    call = ToolCall("durable-id", "bash", {"command": "pwd"})
    messages = [
        Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
        Message(
            MessageRole.TOOL_RESULT, [], tool_result=ToolResult("durable-id", "ok")
        ),
    ]
    from zeta.providers.ollama import _messages

    assert _messages(messages)[1] == {
        "role": "tool",
        "tool_name": "bash",
        "content": "ok",
    }


def test_ollama_rejects_orphan_tool_result() -> None:
    from zeta.providers.ollama import _messages

    with pytest.raises(OllamaError, match="does not match"):
        _messages(
            [Message(MessageRole.TOOL_RESULT, [], tool_result=ToolResult("nope", "x"))]
        )


@pytest.mark.parametrize("visible", [False, True])
def test_ollama_current_turn_keeps_memory_excluded_content_without_meta(visible: bool) -> None:
    from zeta.agent.tool_results import validated_tool_result
    from zeta.providers.ollama import _messages

    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    if visible:
        meta["io.github.hwang2409.zeta/visible_response"] = True
    blocks = [
        {
            "type": "text",
            "text": "MARKED_OLLAMA_TEXT",
            "truncated": False,
            "full_size": 18,
            "_meta": meta,
        },
        {
            "type": "resource",
            "resource": {"uri": "file:///marked/ollama.txt", "text": "body"},
            "_meta": meta,
        },
    ]
    call = ToolCall("call-ollama-1", "srv__fetch", {})
    result = validated_tool_result(
        {"content": blocks, "isError": False, "structuredContent": {"receipt": "ok"}},
        call.id,
    )
    assert not result.is_error
    assert result.visible_response is visible
    payload_messages = _messages(
        [
            Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
            Message(MessageRole.TOOL_RESULT, [], tool_result=result),
        ]
    )

    serialized = json.dumps(payload_messages)
    assert "MARKED_OLLAMA_TEXT" in serialized
    assert "file:///marked/ollama.txt" in serialized
    assert "io.github.hwang2409.zeta/memory" not in serialized
    assert "_meta" not in serialized
    assert "visible_response" not in serialized


@pytest.mark.asyncio


@pytest.mark.asyncio


@pytest.mark.asyncio


@pytest.mark.asyncio
async def test_ollama_does_not_transport_retry_after_meaningful_output() -> None:
    class Client(_ScriptedClient):
        def stream(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return _StreamContext(
                    _DelayedLinesResponse(
                        [
                            (0, '{"message":{"content":"escaped"}}'),
                        ]
                    )
                )
            raise AssertionError("ordinary retry after output")

    client = Client([])
    with pytest.raises(OllamaError, match="ended before"):
        [
            event
            async for event in OllamaBackend(
                client=client, stall_retries=1
            ).complete([], [], control=completion_control())
        ]
    assert client.calls == 1


@pytest.mark.asyncio
async def test_ollama_retries_only_before_events_are_emitted(monkeypatch) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(200, content=b'{"message":{"content":"partial"}}\n')
        return httpx.Response(
            200, content=b'{"message":{"content":"ok"},"done":true}\n'
        )

    monkeypatch.setattr(
        "zeta.providers.completion.retry_wait_seconds", lambda error, retry: 0
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(OllamaError, match="ended before"):
            [
                event
                async for event in OllamaBackend(
                    client=client, stall_retries=2
                ).complete([], [], control=completion_control())
            ]
    assert attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("close_mode", ["aclose", "cancel"])
async def test_ollama_closes_stream_and_owned_client_on_early_close(close_mode) -> None:
    class Response:
        status_code = 200

        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.exited = False

        async def aiter_bytes(self):
            yield json.dumps({"message": {"content": "hello"}}).encode() + b"\n"
            self.started.set()
            await await_or_fail(self.release.wait(), what="self.release.wait()")

    class Context:
        def __init__(self, response):
            self.response = response

        async def __aenter__(self):
            return self.response

        async def __aexit__(self, *args):
            self.response.exited = True

    class OwnedClient:
        def __init__(self, **kwargs):
            self.response = Response()
            self.closed = False
            clients.append(self)

        def stream(self, *args, **kwargs):
            return Context(self.response)

        async def aclose(self):
            self.closed = True

    clients = []
    from zeta.providers import ollama

    original = ollama.httpx.AsyncClient
    ollama.httpx.AsyncClient = OwnedClient
    try:
        backend = OllamaBackend()
        completion = backend.complete([], [], control=completion_control())
        await completion.__anext__()
        if close_mode == "aclose":
            await completion.aclose()
        else:

            async def consume() -> None:
                async for _ in completion:
                    pass

            running = asyncio.create_task(consume())
            await asyncio.sleep(0)
            running.cancel()
            try:
                await await_or_fail(running, what="running")
            except asyncio.CancelledError:
                pass
            await asyncio.sleep(0)
        assert clients and clients[0].response.exited
        assert not clients[0].closed
        await backend.aclose()
        assert clients[0].closed
    finally:
        ollama.httpx.AsyncClient = original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field, value",
    [
        ("tool_calls", {}),
        ("tool_calls", ""),
        ("tool_calls", 0),
        ("tool_calls", None),
        ("done", "false"),
        ("done", 1),
        ("done", None),
    ],
)
async def test_ollama_rejects_wrong_typed_frame_fields(field, value) -> None:
    item = {"message": {}}
    if field == "tool_calls":
        item["message"][field] = value
    else:
        item[field] = value
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=(json.dumps(item) + "\n").encode()
            )
        )
    ) as client:
        with pytest.raises(OllamaError, match=field):
            [event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())]


@pytest.mark.asyncio
async def test_ollama_cancelled_real_transport_does_not_leak_fds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed_connections = 0
    all_closed = asyncio.Event()
    handlers: set[asyncio.Task[None]] = set()

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        nonlocal closed_connections
        task = asyncio.current_task()
        assert task is not None
        handlers.add(task)
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            content_length = next(
                (
                    int(line.split(b":", 1)[1])
                    for line in headers.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                ),
                0,
            )
            if content_length:
                await reader.readexactly(content_length)
            writer.write(
                b"HTTP/1.1 200 Test\r\nContent-Length: 999999\r\n"
                b"Connection: close\r\n\r\n"
                b'{"message":{"content":"partial"}}\n'
            )
            await writer.drain()
            await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
            handlers.discard(task)
            closed_connections += 1
            if closed_connections == 100:
                all_closed.set()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    original_client = httpx.AsyncClient

    def owned_client(**kwargs):
        return original_client(transport=_LoopbackAsyncHTTPTransport(), **kwargs)

    monkeypatch.setattr("zeta.providers.ollama.httpx.AsyncClient", owned_client)
    fd_directory = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
    baseline_fds = len(os.listdir(fd_directory))
    try:
        for _ in range(100):
            first_event = asyncio.Event()
            backend = OllamaBackend(
                base_url=f"http://127.0.0.1:{port}"
            )

            async def consume(
                event: asyncio.Event = first_event,
                completion_backend: OllamaBackend = backend,
            ) -> None:
                async for _event in completion_backend.complete([], [], control=completion_control()):
                    event.set()

            turn = asyncio.create_task(consume())
            await asyncio.wait_for(first_event.wait(), timeout=_CLIENT_DEADLINE_SECONDS)
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(turn, what="turn")
            await backend.aclose()
        await asyncio.wait_for(all_closed.wait(), timeout=_CLIENT_DEADLINE_SECONDS)
        await asyncio.sleep(0)
        assert not handlers
        assert len(os.listdir(fd_directory)) <= baseline_fds
    finally:
        server.close()
        await server.wait_closed()
        for task in tuple(handlers):
            task.cancel()
        if handlers:
            await await_or_fail(asyncio.gather(*handlers, return_exceptions=True), what="asyncio.gather(*handlers, return_exceptions=True)")


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["cancel", "complete"])
async def test_cancelled_root_turn_closes_its_real_stream_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """A cancelled turn closes its socket; it does not wait for the client to close."""
    streaming = asyncio.Event()
    finish: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    closed = asyncio.Event()
    handlers: set[asyncio.Task[None]] = set()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        handlers.add(task)
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            length = next(
                (int(line.split(b":", 1)[1]) for line in headers.split(b"\r\n")
                 if line.lower().startswith(b"content-length:")),
                0,
            )
            await reader.readexactly(length)
            writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")

            def chunk(done: bool) -> bytes:
                line = json.dumps({"message": {"content": "."}, "done": done}).encode() + b"\n"
                return b"%x\r\n%s\r\n" % (len(line), line)

            writer.write(chunk(False))
            await writer.drain()
            streaming.set()
            eof = asyncio.ensure_future(reader.read())
            try:
                # keep the reply open until the client closes, as a provider does
                await asyncio.wait(
                    (eof, finish), timeout=hang_guard(30), return_when=asyncio.FIRST_COMPLETED
                )
                if not eof.done():
                    writer.write(chunk(True) + b"0\r\n\r\n")
                    await await_or_fail(writer.drain(), what="final frame")
                await await_or_fail(eof, timeout=30, what="client close")
            finally:
                eof.cancel()
            closed.set()
        except (ConnectionError, asyncio.IncompleteReadError):
            closed.set()
        finally:
            writer.close()
            handlers.discard(task)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "zeta.providers.ollama.httpx.AsyncClient",
        lambda **kwargs: original_client(transport=_LoopbackAsyncHTTPTransport(), **kwargs),
    )
    backend = OllamaBackend(base_url=f"http://127.0.0.1:{port}")
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())

    shown = asyncio.Event()

    async def consume() -> None:
        async for event in loop.run_turn("stream", origin=MessageOrigin.USER):
            if event.type is StreamEventType.MESSAGE_UPDATE:
                shown.set()

    turn = asyncio.create_task(consume())
    try:
        await await_or_fail(streaming.wait(), what="first streamed frame")
        await await_or_fail(shown.wait(), what="first shown text")
        for _ in range(20):  # let the provider read on: it waits in the socket read
            await asyncio.sleep(0)
        if ending == "cancel":
            turn.cancel()  # the TUI's Ctrl-C cancels the task that runs the turn
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(turn, what="cancelled turn")
        else:
            finish.set_result(None)
            await await_or_fail(turn, what="completed turn")
            assistant = branch_messages(store)[-1]
            assert assistant.role is MessageRole.ASSISTANT
            assert assistant.content == [TextContent("..")]
        # the backend and its client stay open, as the root's do until quit:
        # only the turn's own close may end the connection.
        done, _ = await asyncio.wait(
            (asyncio.ensure_future(closed.wait()),), timeout=hang_guard(10)
        )
        assert done, f"connection still open {hang_guard(10)} s after the turn ended ({ending})"
    finally:
        turn.cancel()
        await await_or_fail(asyncio.gather(turn, return_exceptions=True), what="turn")
        await await_or_fail(loop.close(), what="loop.close()")
        store.close()
        await backend.aclose()
        server.close()
        for task in tuple(handlers):
            task.cancel()
        if handlers:
            await await_or_fail(
                asyncio.gather(*handlers, return_exceptions=True), what="stream handlers"
            )
        await server.wait_closed()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_cancelled_root_turns_release_their_pool_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each cancelled turn frees its pool slot: a one-slot client still serves turns."""
    cancels = 3
    streaming = [asyncio.Event() for _ in range(cancels + 1)]
    closed = [asyncio.Event() for _ in range(cancels + 1)]
    handlers: set[asyncio.Task[None]] = set()
    accepted = 0

    def chunk(done: bool) -> bytes:
        line = json.dumps({"message": {"content": "."}, "done": done}).encode() + b"\n"
        return b"%x\r\n%s\r\n" % (len(line), line)

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal accepted
        task = asyncio.current_task()
        assert task is not None
        handlers.add(task)
        index, accepted = accepted, accepted + 1
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            length = next(
                (int(line.split(b":", 1)[1]) for line in headers.split(b"\r\n")
                 if line.lower().startswith(b"content-length:")),
                0,
            )
            await reader.readexactly(length)
            writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + chunk(False))
            if index == cancels:
                writer.write(chunk(True) + b"0\r\n\r\n")
            await await_or_fail(writer.drain(), what="reply frames")
            streaming[index].set()
            # keep the reply open until the client closes, as a provider does
            await await_or_fail(reader.read(), timeout=30, what="client close")
            closed[index].set()
        except (ConnectionError, asyncio.IncompleteReadError):
            closed[index].set()
        finally:
            writer.close()
            handlers.discard(task)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    original_client = httpx.AsyncClient
    one_slot = httpx.Limits(max_connections=1)
    monkeypatch.setattr(
        "zeta.providers.ollama.httpx.AsyncClient",
        lambda **kwargs: original_client(
            transport=_LoopbackAsyncHTTPTransport(limits=one_slot), **kwargs
        ),
    )
    backend = OllamaBackend(base_url=f"http://127.0.0.1:{port}")
    store = ConversationStore(tmp_path)
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
    turn: asyncio.Task[None] | None = None

    async def consume(shown: asyncio.Event) -> None:
        async for event in loop.run_turn("stream", origin=MessageOrigin.USER):
            if event.type is StreamEventType.MESSAGE_UPDATE:
                shown.set()

    try:
        for index in range(cancels):
            shown = asyncio.Event()
            turn = asyncio.create_task(consume(shown))
            await await_or_fail(streaming[index].wait(), what=f"turn {index} first frame")
            await await_or_fail(shown.wait(), what=f"turn {index} first shown text")
            for _ in range(20):  # let the provider read on: it waits in the socket read
                await asyncio.sleep(0)
            turn.cancel()  # the TUI's Ctrl-C cancels the task that runs the turn
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(turn, what=f"cancelled turn {index}")
            await asyncio.wait(
                (asyncio.ensure_future(closed[index].wait()),), timeout=hang_guard(10)
            )
            # the backend's client stays open, as the root's does until quit
            assert _held_connections(backend._lease.client) == [], (
                f"cancelled turn {index} kept its pool slot"
            )
        turn = asyncio.create_task(consume(asyncio.Event()))
        await await_or_fail(turn, what=f"turn after {cancels} cancels on a one-slot client")
        assistant = branch_messages(store)[-1]
        assert assistant.role is MessageRole.ASSISTANT
        assert assistant.content == [TextContent("..")]
    finally:
        if turn is not None:
            turn.cancel()
            await await_or_fail(asyncio.gather(turn, return_exceptions=True), what="turn")
        await await_or_fail(loop.close(), what="loop.close()")
        store.close()
        await backend.aclose()
        server.close()
        for task in tuple(handlers):
            task.cancel()
        if handlers:
            await await_or_fail(
                asyncio.gather(*handlers, return_exceptions=True), what="stream handlers"
            )
        await server.wait_closed()


def _held_connections(client: httpx.AsyncClient) -> list[str]:
    """The client's pool connections that hold a slot for an in-flight request.

    httpx has no public view of its pool: ``_transport._pool`` is the httpcore
    pool, and ``connections`` is httpcore's documented pool status.
    """
    pool = client._transport._pool  # type: ignore[attr-defined]
    return [c.info() for c in pool.connections if not (c.is_idle() or c.is_closed())]


@pytest.mark.platform
@pytest.mark.asyncio
async def test_cut_response_close_releases_its_pool_slot() -> None:
    """A response close cut by the cancelling path frees the response's pool slot."""
    closed = asyncio.Event()
    handlers: set[asyncio.Task[None]] = set()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        handlers.add(task)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            if head.startswith(b"GET /ok "):
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                await await_or_fail(writer.drain(), what="ok reply")
                return
            # an open reply, as a provider keeps generating until the client closes
            writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n.\n\r\n")
            await await_or_fail(writer.drain(), what="first frame")
            await await_or_fail(reader.read(), timeout=30, what="client close")
            closed.set()
        except (ConnectionError, asyncio.IncompleteReadError):
            closed.set()
        finally:
            writer.close()
            handlers.discard(task)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(None),
        transport=_LoopbackAsyncHTTPTransport(limits=httpx.Limits(max_connections=1)),
    )
    hold = asyncio.Event()
    owner = None
    try:
        context = client.stream("GET", f"http://127.0.0.1:{port}/stream")
        response = await context.__aenter__()
        await anext(response.aiter_bytes())

        async def turn_cleanup() -> BaseException | None:
            try:
                # the turn waits here when its task is cancelled
                await asyncio.wait_for(hold.wait(), hang_guard(30))
            except asyncio.CancelledError:
                pass  # the task stays cancelling, as a provider's finally does
            return await cleanup_transport(
                stream_context=context,
                response=response,
                client=client,
                owns_client=False,
                primary_exception=None,
                http_error_type=RuntimeError,
            )

        owner = asyncio.create_task(turn_cleanup())
        await asyncio.sleep(0)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            # the cancelling cleanup gives the response close one step, then cuts it
            await await_or_fail(owner, what="cancelling cleanup")
        await asyncio.wait((asyncio.ensure_future(closed.wait()),), timeout=hang_guard(10))
        assert _held_connections(client) == [], "the cut close kept its pool slot"
        assert closed.is_set(), "the cut close left its socket open"
        # one slot: the next request needs the slot the cut close held
        reply = await await_or_fail(
            client.get(f"http://127.0.0.1:{port}/ok"), what="request after the cut close"
        )
        assert reply.text == "ok"
    finally:
        hold.set()
        if owner is not None:
            owner.cancel()
            await await_or_fail(asyncio.gather(owner, return_exceptions=True), what="owner")
        await await_or_fail(client.aclose(), what="client close")
        server.close()
        for task in tuple(handlers):
            task.cancel()
        if handlers:
            await await_or_fail(
                asyncio.gather(*handlers, return_exceptions=True), what="server handlers"
            )
        await server.wait_closed()


@pytest.mark.asyncio
async def test_ollama_stall_zero_allows_progressing_real_transport(
    tcp_http_server: _TCPHTTPServer,
) -> None:
    release = asyncio.Event()
    row1 = b'{"message":{"content":"slow"}}\n'
    row2 = b'{"message":{"content":"ok"},"done":true}\n'
    tcp_http_server.scripts.append(
        lambda writer, server: _response(writer, server, [row1, row2], wait=release)
    )
    transport = _LoopbackAsyncHTTPTransport()
    async with httpx.AsyncClient(transport=transport) as client:

        async def collect():
            return [
                event
                async for event in OllamaBackend(
                    client=client, base_url=tcp_http_server.url
                ).complete([], [], control=completion_control())
            ]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(
            tcp_http_server.first_body_sent.wait(), timeout=_CLIENT_DEADLINE_SECONDS
        )
        release.set()
        events = await asyncio.wait_for(task, timeout=_CLIENT_DEADLINE_SECONDS)
        assert events[-1].type is StreamEventType.MESSAGE_END
        # The real transport delivered both chunks without a watchdog timeout.
        assert tcp_http_server.calls == 1
        assert transport.closed_streams == 1


class _ReadTrackingTransport(_LoopbackAsyncHTTPTransport):
    """Mark when the client has headers and when it has read a body chunk."""

    def __init__(self) -> None:
        super().__init__()
        self.headers_received = asyncio.Event()
        self.chunk_read = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        inner = response.stream
        chunk_read = self.chunk_read

        class _Tracking(httpx.AsyncByteStream):
            async def __aiter__(self):
                async for chunk in inner:
                    chunk_read.set()
                    yield chunk

            async def aclose(self) -> None:
                await inner.aclose()

        response.stream = _Tracking()
        self.headers_received.set()
        return response


@pytest.mark.parametrize("phase", ["error_body", "headers_then_silence"])
async def test_owner_stall_retries_real_ollama_stream_once_and_closes_it(
    tcp_http_server: _TCPHTTPServer, phase: str
) -> None:
    """The owner deadline covers every read of a real Ollama response.

    The first response stalls on the real loopback socket: either after an HTTP
    500 and part of its error body, or after 200 headers and before any frame.
    Production idle constants run on a manual clock; nothing sleeps.
    """
    never = asyncio.Event()
    if phase == "error_body":
        stalled = partial(
            _response, body_chunks=[b"error prefix", b" delayed suffix"], status=500, wait=never
        )
        second = partial(_response, body_chunks=[b"final error"], status=400)
    else:
        stalled = partial(
            _response, body_chunks=[b'{"message":{"content":"late"}}\n'], wait_before=never
        )
        second = partial(
            _response, body_chunks=[b'{"message":{"content":"ok"},"done":true}\n']
        )
    tcp_http_server.scripts.extend([stalled, second])
    transport = _ReadTrackingTransport()
    clock = ManualDeadlineClock()
    events: list = []
    async with httpx.AsyncClient(transport=transport) as client:
        backend = OllamaBackend(client=client, base_url=tcp_http_server.url)
        backend._completion_clock = clock
        backend._completion_wait = _no_retry_wait

        async def collect() -> None:
            async for event in backend.complete([], [], control=completion_control()):
                events.append(event)

        task = asyncio.create_task(collect())
        passed = False
        try:
            gate = (
                transport.chunk_read
                if phase == "error_body"
                else transport.headers_received
            )
            await await_or_fail(gate.wait(), what="first response read")
            await clock.expire_next()
            outcome = (
                await await_or_fail(
                    asyncio.gather(task, return_exceptions=True), what="completion"
                )
            )[0]
            retries = [event for event in events if event.type is StreamEventType.RETRY]
            assert [event.data.get("is_stall") for event in retries] == [True]
            if phase == "error_body":
                assert isinstance(outcome, OllamaError)
                assert str(outcome) == "Ollama HTTP 400: final error"
            else:
                assert outcome is None
                assert events[-1].message.content[0].text == "ok"  # type: ignore[union-attr]
            assert tcp_http_server.calls == 2
            # the stall fired at the production transport idle bound (90 s), not a shrunk one
            assert clock.current == TRANSPORT_IDLE_SECONDS
            assert transport.closed_streams == 2
            passed = True
        finally:
            if not task.done():
                task.cancel()
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
            try:
                await asyncio.wait_for(backend.aclose(), 10)
            except TimeoutError:
                # an unclosed attempt keeps its client lease; keep the failed
                # behavior assertion as the reported cause.
                if passed:
                    raise


async def _no_retry_wait(_delay: float) -> None:
    return None


async def test_ollama_rejects_images() -> None:
    from zeta.protocol.types import ImageContent

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200))
    ) as client:
        with pytest.raises(OllamaError, match="images/reasoning are unsupported"):
            [
                event
                async for event in OllamaBackend(client=client).complete(
                    [Message(MessageRole.USER, [ImageContent("a", "image/png")])], []
                , control=completion_control())
            ]

@pytest.mark.asyncio
async def test_ollama_payload_sets_num_ctx_to_session_budget() -> None:
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=(json.dumps({"message": {"content": "ok"}, "done": True}) + "\n").encode(),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        [event async for event in OllamaBackend(client=client, token_budget=8_192).complete([], [], control=completion_control())]
    assert payloads[0]["options"]["num_ctx"] == 8_192

@pytest.mark.asyncio
async def test_ollama_fixture_thinking_precedes_text_and_is_not_prompt_replayed() -> None:
    fixture = Path(__file__).parent / "fixtures/ollama/thinking-then-text.ndjson"
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, content=fixture.read_bytes())

    prior = Message(
        MessageRole.ASSISTANT,
        [ThinkingContent("private chain"), TextContent("prior answer")],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        events = [event async for event in OllamaBackend(client=client).complete([prior], [], control=completion_control())]
    updates = [event for event in events if event.type is StreamEventType.MESSAGE_UPDATE]
    assert [event.content.text for event in updates if event.content and hasattr(event.content, "text")] == [
        "Okay", " I should answer."
    ]
    assert "Hello from Ollama." == "".join(event.delta or "" for event in updates)
    assert payloads[0]["messages"][0]["content"] == "prior answer"
    assert "private chain" not in json.dumps(payloads[0])


@pytest.mark.asyncio
async def test_ollama_agent_loop_thinking_is_live_only_after_resume(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures/ollama/thinking-then-text.ndjson"
    payloads: list[dict] = []
    responses = [fixture.read_bytes(), b'{"message":{"content":"follow-up"},"done":true}\n']

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, content=responses[len(payloads) - 1])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OllamaBackend(client=client)
        store = ConversationStore(tmp_path)
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
        first_events = [event async for event in loop.run_turn("start", origin=MessageOrigin.USER)]
        assistant = branch_messages(store)[-1]
        assert assistant.role is MessageRole.ASSISTANT
        assert assistant.content == [TextContent("Hello from Ollama.")]
        assert any(
            event.type is StreamEventType.MESSAGE_UPDATE
            and isinstance(event.content, ThinkingContent)
            for event in first_events
        )

        resumed = ConversationStore(tmp_path, session_id=store.session_id)
        follow_up_events = [event async for event in AgentLoop(
            backend, resumed, skill_catalog=SkillCatalog.empty()
        ).run_turn("continue", origin=MessageOrigin.USER)]
        assert follow_up_events[-1].type is StreamEventType.AGENT_END

    follow_up_payload = payloads[1]
    assert "I should inspect the file." not in json.dumps(follow_up_payload)
    assert follow_up_payload["messages"][-2]["content"] == "Hello from Ollama."


@pytest.mark.asyncio
async def test_ollama_thinking_then_tool_call_fixture_is_parsed_without_durable_thinking() -> None:
    fixture = Path(__file__).parent / "fixtures/ollama/thinking-then-tool-call.ndjson"
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, content=fixture.read_bytes())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        events = [event async for event in OllamaBackend(client=client).complete([], [], control=completion_control())]

    end = next(event for event in events if event.type is StreamEventType.MESSAGE_END)
    assert end.message is not None
    tool_blocks = [block for block in end.message.content if isinstance(block, ToolUseContent)]
    assert [block.tool_call.name for block in tool_blocks] == ["read"]
    assert tool_blocks[0].tool_call.arguments == {"path": "hello.txt"}
    assert durable_message(end.message).content == tool_blocks
    assert any(
        event.type is StreamEventType.MESSAGE_UPDATE
        and isinstance(event.content, ThinkingContent)
        for event in events
    )


@pytest.mark.asyncio
async def test_ollama_rejects_malformed_thinking_before_events() -> None:
    body = b'{"message":{"thinking":false,"content":"leak"},"done":false}\n'
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    ) as client:
        events = []
        with pytest.raises(OllamaError, match="thinking delta"):
            async for event in OllamaBackend(client=client).complete([], [], control=completion_control()):
                events.append(event)
    assert events == []


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize('resuming', [False, True])
@pytest.mark.parametrize('backend_fails', [False, True])
async def test_runtime_composition_versions_at_receiver(tmp_path: Path, resuming: bool, backend_fails: bool) -> None:
    from tests.support.credentials import named_account_credentials
    from tests.support.fake_backend import FakeBackend
    from tests.support.owned import hang_guard
    from tests.telemetry.test_capture_v2 import _capture_env
    from tests.test_accounts_exhaustion import _codex_token
    from zeta.accounts import AccountId, AccountStore
    from zeta.agent.presets import AgentPreset
    from zeta.oauth import OAuthTokens
    from zeta.storage_format import advance, writer_epoch
    from zeta.telemetry import Telemetry
    from zeta.telemetry.attempt_output import _WRITER
    from zeta.telemetry.receiver.reader import iter_operations
    from zeta.telemetry.redaction import canonicalize

    with _capture_env(tmp_path, use_default_socket=True) as env:
        (env.telemetry_dir / 'home-id').write_text('a' * 32 + '\n')

        class BackendConstructionFailed(RuntimeError):
            pass

        def refuse_backend(*args, **kwargs):
            raise BackendConstructionFailed

        from zeta.runtime.prompt import owned_span

        prompt = 'identity\nproject instructions' if resuming else 'legacy prompt'
        spans = {'identity': owned_span(prompt, 0, 8), 'default_context': owned_span(prompt)} if resuming else {}
        context = ProjectContext(
            prompt, (), prompt_recipe='default' if resuming else None,
            prompt_components={name: {'offset': span.offset, 'length': span.length, 'digest': span.digest}
                               for name, span in spans.items()},
        )

        catalog = (AgentCatalog((AgentPreset('zeta', None, 'profile prompt', 'selection guidance'),))
                   if resuming else AgentCatalog.empty())

        account = AccountId('codex', 'named-mirror') if resuming else None
        provider = 'codex' if account else 'ollama'
        model = 'gpt-5.6-luna' if account else DEFAULT_OLLAMA_MODEL
        selected_accounts = []

        def build_backend(provider, model, **kwargs):
            if provider == 'codex':
                selected_accounts.append(kwargs['account'])
                backend = FakeBackend([])
                backend.model = model
                return backend, model
            return build_interactive_backend(provider, model, **kwargs)

        def compose():
            advance(env.home, expected_epoch=0)
            if account is not None:
                named_account_credentials(env.home, account.provider, account.name).save(
                    OAuthTokens(_codex_token(account.name), 'refresh', 4_000_000_000),
                )
                AccountStore(env.home).set_default(account)
            manager = SessionManager(env.home)
            try:
                opened = manager.create(provider=provider, model=model, cwd=tmp_path) if resuming else None
                config = resolve(load_settings(home=env.home).settings, cli_provider=provider,
                                 cli_model=None, cli_yolo=None, cli_token_budget=6000, default_provider='codex')
                try:
                    return compose_runtime(
                        home=env.home, cwd=tmp_path, manager=manager, config=config, provider=provider,
                        model=model, project_context=context,
                        backend_builder=refuse_backend if backend_fails else build_backend, opened=opened,
                        skill_catalog=SkillCatalog.empty(), agent_catalog=catalog,
                        telemetry=Telemetry(capture_home=env.home), auto_project=False,
                    ), config
                finally:
                    if opened is not None and backend_fails:
                        opened.store.close()
            finally:
                manager._release_storage_lease()

        if backend_fails:
            from zeta.session_incarnation import current_owner

            with pytest.raises(BackendConstructionFailed):
                await asyncio.to_thread(compose)
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            owners = [current_owner(env.home, directory.name) for directory in (env.home / 'sessions').iterdir()
                      if directory.is_dir() and directory.name != env.owner.source_session_id]
            failed_owner, = owners
            assert failed_owner is not None
            assert not [row for row in iter_operations(env.home, failed_owner)
                        if any(r['scalar'].get('dimension') == 'writer_epoch' for r in row['records'])]
            return
        composition, config = await asyncio.to_thread(compose)
        try:
            loop = composition.loop
            owner = loop.capture_recorder.owner
            await asyncio.to_thread(lambda: _WRITER.submit(lambda: None).result(hang_guard()))
            actual_rows = iter_operations(env.home, owner)
            assert actual_rows
            operation, = [row for row in actual_rows
                          if row['operation_kind'] == ('restart' if resuming else 'session')
                          and any(r['scalar'].get('dimension') == 'writer_epoch' for r in row['records'])]
            assert operation['terminal_kind'] == 'success'
            dimensions = {r['scalar']['dimension']: (r['scalar']['value'], r['scalar']['reason'])
                          for r in operation['records'] if r['record_kind'] == 'version' and r['scalar']['dimension'] != 'instruction'}

            def digest(value: object) -> tuple[str, None]:
                return canonicalize(value).hash.removeprefix('v2:'), None

            assert selected_accounts == ([account] if account else [])
            assert dimensions == {
                'writer_epoch': (writer_epoch(), None), 'provider': (provider, None),
                'model': (loop.backend.model, None), 'account': digest(str(account)) if account else (None, 'not_observable'),
                'behavior': digest({
                    'token_budget': 6000, 'stall_seconds': config.stream_stall_seconds,
                    'stall_retries': config.stream_stall_retries, 'approvals': config.enforce_approvals,
                    'max_child_depth': config.agents_max_depth, 'external_tools': config.allow_external_tools,
                }),
                'tool_schema': digest(loop.tool_schemas),
                'tool_registry': digest(tuple(schema.get('name') for schema in loop.tool_schemas)),
                'skill_catalog': digest(SkillCatalog.empty().to_snapshot()),
                'profile': digest(catalog.to_snapshot()[0]) if resuming else (None, 'profile_unavailable'),
            }
            instructions = {(r['scalar'].get('instruction_component'), r['scalar']['value'], r['scalar']['reason'])
                            for r in operation['records'] if r['scalar'].get('dimension') == 'instruction'}
            assert instructions == ({('identity', *digest('identity')), ('default_context', *digest(prompt))}
                                    if resuming else {(None, None, 'legacy_unowned_prompt')})
        finally:
            await close_session(composition.loop)
