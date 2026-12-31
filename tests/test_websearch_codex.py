from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console

from tests.support.credentials import named_account_credentials
from tests.support.owned import await_or_fail, hang_guard
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.store import AccountCredentials
from zeta.codex import (
    CodexBackendError,
    CodexHTTPError,
    CodexLoginRequiredError,
    CodexStreamError,
)
from zeta.core.abort import AbortSignal
from zeta.oauth import OAuthTokens
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry, _codex_side_call, websearch
from zeta.tools.websearch import codex
from zeta.tools.websearch.codex import CodexSearchResult


@pytest.fixture
async def registry(tmp_path: Path):
    registry = ToolRegistry(tmp_path, skill_catalog=SkillCatalog.empty())
    yield registry
    await registry.close()


async def execute(registry: ToolRegistry) -> dict:
    return await registry.execute(ToolCall("search", "websearch", {"query": "zeta"}))


_REAL_ASYNC_CLIENT = httpx.AsyncClient


class _ManualTimeout:
    def __init__(self, clock: _ManualTimeoutClock, delay: float) -> None:
        self.clock = clock
        self.deadline = clock.now + delay
        self.expired = False
        self.task: asyncio.Task[object] | None = None
        self.cancelling = 0

    async def __aenter__(self) -> None:
        task = asyncio.current_task()
        assert task is not None
        assert self.clock.active is None
        self.task = task
        self.cancelling = task.cancelling()
        self.clock.active = self

    async def __aexit__(self, exc_type, _exc, _tb) -> bool:
        self.clock.active = None
        if self.expired and exc_type is asyncio.CancelledError:
            assert self.task is not None
            if self.task.uncancel() <= self.cancelling:
                raise TimeoutError
        return False


class _ManualTimeoutClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.active: _ManualTimeout | None = None

    def timeout(self, delay: float) -> _ManualTimeout:
        return _ManualTimeout(self, delay)

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        active = self.active
        assert active is not None
        if self.now >= active.deadline and not active.expired:
            active.expired = True
            assert active.task is not None
            active.task.cancel()
        heartbeat = asyncio.Event()
        asyncio.get_running_loop().call_soon(heartbeat.set)
        await heartbeat.wait()


def _manual_timeout(monkeypatch: pytest.MonkeyPatch) -> _ManualTimeoutClock:
    clock = _ManualTimeoutClock()
    real_timeout = asyncio.timeout
    monkeypatch.setattr(
        _codex_side_call,
        "asyncio",
        SimpleNamespace(**(vars(asyncio) | {"timeout": clock.timeout})),
    )
    assert _codex_side_call.asyncio is not asyncio
    assert asyncio.timeout is real_timeout
    monkeypatch.setattr(codex, "CODEX_SEARCH_DEADLINE", 10.0)
    return clock


def install_codex_transport(
    monkeypatch: pytest.MonkeyPatch,
    *,
    body: bytes = b"",
    status: int = 200,
    stream: httpx.AsyncByteStream | None = None,
) -> None:
    async def access_token(_store, _client, **_kwargs):
        return "test-token"

    def handler(_request: httpx.Request) -> httpx.Response:
        if stream is not None:
            return httpx.Response(status, stream=stream)
        return httpx.Response(status, content=body)

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(AccountCredentials, "access_token", access_token)
    monkeypatch.setattr(
        AccountCredentials, "auth_headers", lambda _store, _token: {}
    )
    monkeypatch.setattr(codex.httpx, "AsyncClient", client_factory)


def sse(*events: dict) -> bytes:
    return (
        b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)
        + b"data: [DONE]\n\n"
    )


def install_ddg_result(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def ddg(query, max_results, _web_clients, _signal):
        calls.append(query)
        return [{"title": "D", "url": "https://d.example", "snippet": "s"}]

    monkeypatch.setattr(websearch, "_ddg_search", ddg)
    return calls


@pytest.mark.asyncio
async def test_websearch_no_codex_login_uses_duckduckgo(monkeypatch, registry):
    async def no_login(query, signal, **_kwargs):
        raise CodexLoginRequiredError("no Codex OAuth login found; log in first")

    async def ddg(query, max_results, _web_clients, _signal):
        return [{"title": "D", "url": "https://d.example", "snippet": "s"}]

    monkeypatch.setattr(codex, "search", no_login)
    monkeypatch.setattr(websearch, "_ddg_search", ddg)
    result = await execute(registry)
    assert result["structuredContent"]["backend"] == "duckduckgo"


@pytest.mark.asyncio
async def test_websearch_codex_success_returns_answer_and_sources(
    monkeypatch, registry
):
    fixture = (Path(__file__).parent / "fixtures/codex_search_success.sse").read_text()
    assert "response.output_text.delta" in fixture

    async def hosted(query, signal, **_kwargs):
        return CodexSearchResult(
            "The answer is 42.",
            [{"title": "Example source", "url": "https://example.com/source"}],
        )

    monkeypatch.setattr(codex, "search", hosted)
    result = await execute(registry)
    assert result["structuredContent"] == {
        "backend": "codex",
        "answer": "The answer is 42.",
        "sources": [{"title": "Example source", "url": "https://example.com/source"}],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 429])
async def test_websearch_codex_http_error_falls_back_to_duckduckgo(
    monkeypatch, registry, status
):
    async def hosted(query, signal, **_kwargs):
        raise CodexHTTPError(
            f"Codex search failed with HTTP {status}", status_code=status
        )

    async def ddg(query, max_results, _web_clients, _signal):
        return []

    monkeypatch.setattr(codex, "search", hosted)
    monkeypatch.setattr(websearch, "_ddg_search", ddg)
    result = await execute(registry)
    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert str(status) in result["structuredContent"]["codex_failure"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [CodexStreamError("stream failed"), CodexBackendError("timed out")],
)
async def test_websearch_codex_failures_fall_back(monkeypatch, registry, failure):
    async def hosted(query, signal, **_kwargs):
        raise failure

    async def ddg(query, max_results, _web_clients, _signal):
        return []

    monkeypatch.setattr(codex, "search", hosted)
    monkeypatch.setattr(websearch, "_ddg_search", ddg)
    result = await execute(registry)
    assert result["structuredContent"]["backend"] == "duckduckgo"


@pytest.mark.asyncio
async def test_websearch_serial_codex_503_and_ddg_timeout_report_safe_causes(
    monkeypatch, registry
):
    calls = []

    async def hosted(query, signal, **_kwargs):
        calls.append("Codex")
        raise CodexHTTPError("synthetic-private-codex", status_code=503)

    async def ddg_request(url, **_kwargs):
        calls.append(url)
        raise httpx.ReadTimeout("synthetic-private-ddg")

    monkeypatch.setattr(codex, "search", hosted)
    monkeypatch.setattr(websearch, "get_response", ddg_request)
    result = await execute(registry)
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "synthetic-private" not in text
    assert "Codex: HTTP 503" in text
    assert "DuckDuckGo HTML: timed out" in text
    assert "try again later" in text
    assert calls == ["Codex", websearch.DDG_HTML_ENDPOINT]

    call = ToolCall("search", "websearch", {"query": "zeta"})
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=ToolResult(call.id, text, is_error=result["isError"]),
    )
    from zeta.tui.render import render_event

    output = StringIO()
    console = Console(file=output, width=80, color_system=None)
    receipt = render_event(event)
    assert receipt is not None
    console.print(receipt)
    shown = output.getvalue()
    assert "Codex: HTTP 503" in shown
    assert "DuckDuckGo HTML: timed out" in shown
    assert "synthetic-private" not in shown


@pytest.mark.asyncio
@pytest.mark.platform
async def test_websearch_mixed_failure_reaches_serve_tool_end(monkeypatch, tmp_path):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.support.serve_close import close_serve
    from tests.support.server_client import event, request
    from tests.support.sockets import short_socket_path
    from zeta.protocol.types import TextContent
    from zeta.server import ZetaServer

    async def hosted(query, signal, **_kwargs):
        raise CodexHTTPError("synthetic-private-codex", status_code=503)

    async def ddg_request(url, **_kwargs):
        raise httpx.ReadTimeout("synthetic-private-ddg")

    monkeypatch.setattr(codex, "search", hosted)
    monkeypatch.setattr(websearch, "get_response", ddg_request)
    call = ToolCall("search", "websearch", {"query": "zeta"})
    backend = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])])
    server = ZetaServer(
        home=tmp_path,
        socket_path=short_socket_path(tmp_path),
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    writer = None
    try:
        await await_or_fail(server.start(), what="serve listener startup")
        reader, writer = await await_or_fail(
            asyncio.open_unix_connection(str(server.socket_path)), what="serve socket connection"
        )
        await request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await request(reader, writer, 2, "new_session", {"provider": "codex"})
        await request(reader, writer, 3, "send", {"text": "search the web"})
        approval = await event(reader, "approval_request")
        await request(reader, writer, 4, "approve", {"request_id": approval["request_id"]})
        receipt = await event(reader, "tool_end")
        result = receipt["tool_result"]
        assert result["is_error"] is True
        assert "Codex: HTTP 503" in result["content"]
        assert "DuckDuckGo HTML: timed out" in result["content"]
        assert "synthetic-private" not in result["content"]
        await event(reader, "agent_end")
    finally:
        await close_serve(server, *(() if writer is None else (writer,)))


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", [False, True], ids=["deadline", "abort"])
async def test_websearch_ddg_stalled_route_stops_without_lite(
    monkeypatch, registry, abort
):
    signal = AbortSignal()
    calls = []

    async def no_login(query, signal, **_kwargs):
        raise CodexLoginRequiredError("not signed in")

    async def stalled(url, **_kwargs):
        calls.append(url)
        if abort:
            signal.abort()
        await asyncio.wait_for(asyncio.Event().wait(), timeout=hang_guard())

    monkeypatch.setattr(codex, "search", no_login)
    monkeypatch.setattr(websearch, "get_response", stalled)
    monkeypatch.setattr(websearch, "DDG_ROUTE_DEADLINE", 0.0)
    call = ToolCall("search", "websearch", {"query": "zeta"})
    result = await registry.execute(call, abort_signal=signal)
    if abort:
        assert result["isCanceled"] is True
    else:
        assert result["isError"] is True
        assert "DuckDuckGo HTML: timed out" in result["content"][0]["text"]
    assert calls == [websearch.DDG_HTML_ENDPOINT]


@pytest.mark.asyncio
async def test_websearch_abort_does_not_fall_back(monkeypatch, registry):
    signal = AbortSignal()
    signal.abort()
    called = False

    async def hosted(query, received, **_kwargs):
        raise ValueError("should not be converted to fallback")

    async def ddg(query, max_results, _web_clients, _signal):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(codex, "search", hosted)
    monkeypatch.setattr(websearch, "_ddg_search", ddg)
    with pytest.raises(asyncio.CancelledError):
        await websearch._websearch(registry, {"query": "zeta"}, signal)
    assert not called


@pytest.mark.asyncio
async def test_websearch_login_checked_per_call(monkeypatch, registry):
    calls = 0

    async def hosted(query, signal, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return CodexSearchResult("ok", [])
        raise CodexLoginRequiredError("no Codex OAuth login found; log in first")

    async def ddg(query, max_results, _web_clients, _signal):
        return []

    monkeypatch.setattr(codex, "search", hosted)
    monkeypatch.setattr(websearch, "_ddg_search", ddg)
    assert (await execute(registry))["structuredContent"]["backend"] == "codex"
    second = await execute(registry)
    assert second["structuredContent"]["backend"] == "duckduckgo"
    assert "codex_failure" not in second["structuredContent"]


def test_websearch_tool_description_backend_neutral(registry):
    websearch.register(registry)
    text = registry.definitions_by_name["websearch"].description
    assert "Search the web" in text
    assert "Codex" not in text
    assert "DuckDuckGo" not in text


@pytest.mark.asyncio
async def test_websearch_receipt_shows_backend_from_real_tool_content(
    monkeypatch, registry
):
    from zeta.tui.render import _receipt_arguments

    async def hosted(query, signal, **_kwargs):
        return CodexSearchResult(
            "answer", [{"title": "source", "url": "https://example.com"}]
        )

    monkeypatch.setattr(codex, "search", hosted)
    result = await execute(registry)
    call = ToolCall("search", "websearch", {"query": "zeta"})
    content = result["content"][0]["text"]
    summary = _receipt_arguments(call, content, structured=result["structuredContent"])
    assert "codex" in summary
    assert "1 results" in summary


@pytest.mark.asyncio
async def test_codex_incomplete_stream_falls_back(monkeypatch, registry):
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": "partial"},
            {"type": "response.incomplete"},
        ),
    )
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert calls == ["zeta"]
    assert "stream failed" in result["structuredContent"]["codex_failure"]


@pytest.mark.asyncio
async def test_codex_eof_before_completion_falls_back(monkeypatch, registry):
    install_codex_transport(
        monkeypatch,
        body=sse({"type": "response.output_text.delta", "delta": "partial"}),
    )
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert calls == ["zeta"]
    assert "before completion" in result["structuredContent"]["codex_failure"]


@pytest.mark.asyncio
async def test_codex_whitespace_answer_falls_back(monkeypatch, registry):
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": " \n\t"},
            {"type": "response.completed"},
        ),
    )
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert calls == ["zeta"]
    assert "no answer" in result["structuredContent"]["codex_failure"]


@pytest.mark.asyncio
async def test_codex_failed_status_falls_back(monkeypatch, registry):
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": "partial"},
            {"type": "response.completed", "response": {"status": "failed"}},
        ),
    )
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert calls == ["zeta"]
    assert (
        "did not complete successfully" in result["structuredContent"]["codex_failure"]
    )


@pytest.mark.asyncio
async def test_codex_fixture_stream_success(monkeypatch, registry):
    fixture = (Path(__file__).parent / "fixtures/codex_search_success.sse").read_bytes()
    install_codex_transport(monkeypatch, body=fixture)

    result = await execute(registry)

    assert result["structuredContent"] == {
        "backend": "codex",
        "answer": "The answer is 42.",
        "sources": [{"title": "Example source", "url": "https://example.com/source"}],
    }


@pytest.mark.asyncio
async def test_codex_many_sources_truncates_not_fails(monkeypatch, registry):
    sources = [
        {"title": f"Source {index}", "url": f"https://example.com/{index}"}
        for index in range(50)
    ]
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": "answer"},
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": [
                        {
                            "type": "web_search_call",
                            "action": {"sources": sources},
                        }
                    ],
                },
            },
        ),
    )
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    content = result["structuredContent"]
    assert content["backend"] == "codex"
    assert len(content["sources"]) == codex.CODEX_SEARCH_MAX_SOURCES
    assert content["sources_truncated"] == 30
    assert "(30 more sources omitted)" in result["content"][0]["text"]
    assert calls == []


@pytest.mark.asyncio
async def test_codex_answer_truncation_never_resumes(monkeypatch, registry):
    monkeypatch.setattr(codex, "CODEX_SEARCH_MAX_ANSWER_BYTES", 5)
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": "abcd💥"},
            {"type": "response.output_text.delta", "delta": "Z"},
            {"type": "response.completed"},
        ),
    )

    result = await codex.search("zeta", AbortSignal())

    assert result.answer == "abcd"
    assert result.answer_truncated is True


@pytest.mark.asyncio
async def test_codex_omitted_source_count_exact_before_saturation(monkeypatch):
    monkeypatch.setattr(codex, "CODEX_SEARCH_MAX_SOURCES", 1)
    monkeypatch.setattr(codex, "CODEX_SEARCH_MAX_SEEN_SOURCES", 4)
    sources = [
        {"title": f"Source {index}", "url": f"https://example.com/{index}"}
        for index in range(4)
    ]
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": "answer"},
            {"type": "response.completed", "response": {"output": [{
                "type": "web_search_call", "action": {"sources": sources}
            }]}},
        ),
    )

    result = await codex.search("zeta", AbortSignal())

    assert result.sources_truncated == 3
    assert result.sources_truncated_at_least is False


@pytest.mark.asyncio
async def test_codex_omitted_source_count_marked_at_least_after_saturation(monkeypatch):
    monkeypatch.setattr(codex, "CODEX_SEARCH_MAX_SOURCES", 1)
    monkeypatch.setattr(codex, "CODEX_SEARCH_MAX_SEEN_SOURCES", 3)
    sources = [
        {"title": f"Source {index}", "url": f"https://example.com/{index}"}
        for index in range(4)
    ]
    sources.append(sources[-1])
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": "answer"},
            {"type": "response.completed", "response": {"output": [{
                "type": "web_search_call", "action": {"sources": sources}
            }]}},
        ),
    )

    result = await codex.search("zeta", AbortSignal())

    assert result.sources_truncated == 3
    assert result.sources_truncated_at_least is True


@pytest.mark.asyncio
async def test_codex_long_answer_truncates_not_fails(monkeypatch, registry):
    limit = codex.CODEX_SEARCH_MAX_ANSWER_BYTES
    install_codex_transport(
        monkeypatch,
        body=sse(
            {
                "type": "response.output_text.delta",
                "delta": "x" * (limit + 1),
            },
            {"type": "response.output_text.delta", "delta": "still consumed"},
            {"type": "response.completed"},
        ),
    )
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    content = result["structuredContent"]
    assert content["backend"] == "codex"
    assert len(content["answer"].encode()) <= limit
    assert content["answer_truncated"] is True
    assert "[answer truncated]" in result["content"][0]["text"]
    assert calls == []


@pytest.mark.asyncio
async def test_codex_deadline_covers_credential_acquisition(monkeypatch, registry):
    install_codex_transport(
        monkeypatch,
        body=sse(
            {"type": "response.output_text.delta", "delta": "answer"},
            {"type": "response.completed"},
        ),
    )
    clock = _manual_timeout(monkeypatch)
    acquisition_started = asyncio.Event()
    release_acquisition = asyncio.Event()

    async def blocked_access_token(_store, _client, **_kwargs):
        acquisition_started.set()
        await await_or_fail(release_acquisition.wait(), what="acquisition release")
        return "test-token"

    monkeypatch.setattr(AccountCredentials, "access_token", blocked_access_token)
    calls = install_ddg_result(monkeypatch)
    search = asyncio.create_task(execute(registry))

    try:
        await asyncio.wait_for(acquisition_started.wait(), timeout=10)
        await clock.advance(9.999)
        assert not search.done()
        assert calls == []
        await clock.advance(0.001)
        result = await asyncio.wait_for(search, timeout=10)
    finally:
        release_acquisition.set()

    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert calls == ["zeta"]
    assert "timed out" in result["structuredContent"]["codex_failure"]


@pytest.mark.asyncio
async def test_codex_user_abort_during_credential_acquisition_no_fallback(
    monkeypatch, registry
):
    install_codex_transport(monkeypatch)
    acquisition_started = asyncio.Event()

    async def slow_access_token(_store, _client, **_kwargs):
        acquisition_started.set()
        await await_or_fail(asyncio.Event().wait(), what="acquisition release")
        return "test-token"

    monkeypatch.setattr(AccountCredentials, "access_token", slow_access_token)
    calls = install_ddg_result(monkeypatch)
    task = asyncio.create_task(
        websearch._websearch(registry, {"query": "zeta"}, AbortSignal())
    )
    await asyncio.wait_for(acquisition_started.wait(), timeout=10)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await await_or_fail(task, what="credential task")

    assert calls == []


@pytest.mark.asyncio
async def test_codex_overall_deadline_falls_back(monkeypatch, registry):
    stream_started = asyncio.Event()
    release_stream = asyncio.Event()

    class BlockedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            stream_started.set()
            await release_stream.wait()
            yield sse(
                {"type": "response.output_text.delta", "delta": "answer"},
                {"type": "response.completed"},
            )

    install_codex_transport(monkeypatch, stream=BlockedStream())
    clock = _manual_timeout(monkeypatch)
    calls = install_ddg_result(monkeypatch)
    search = asyncio.create_task(execute(registry))

    try:
        await asyncio.wait_for(stream_started.wait(), timeout=10)
        await clock.advance(9.999)
        assert not search.done()
        assert calls == []
        await clock.advance(0.001)
        result = await asyncio.wait_for(search, timeout=10)
    finally:
        release_stream.set()

    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert calls == ["zeta"]
    assert "timed out" in result["structuredContent"]["codex_failure"]


@pytest.mark.asyncio
async def test_codex_user_abort_during_stream_no_fallback(monkeypatch, registry):
    signal = AbortSignal()

    class AbortingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield sse({"type": "response.output_text.delta", "delta": "partial"})
            signal.abort()
            yield sse({"type": "response.completed"})

    install_codex_transport(monkeypatch, stream=AbortingStream())
    calls = install_ddg_result(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        await websearch._websearch(registry, {"query": "zeta"}, signal)
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 429])
async def test_codex_http_401_and_429_fall_back_through_transport(
    monkeypatch, registry, status
):
    install_codex_transport(monkeypatch, status=status)
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    assert result["structuredContent"]["backend"] == "duckduckgo"
    assert calls == ["zeta"]
    assert str(status) in result["structuredContent"]["codex_failure"]


def test_websearch_does_not_import_providers():
    environment = os.environ.copy()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import zeta.tools.websearch; "
                "print([m for m in sys.modules if m.startswith('zeta.providers')])"
            ),
        ],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.asyncio
async def test_codex_limit_falls_back_to_next_codex_account(monkeypatch, registry, tmp_path):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("ZETA_HOME", str(home))
    first, second = AccountId("codex", "first"), AccountId("codex", "second")

    def register() -> None:
        for account in (first, second):
            named_account_credentials(home, "codex", account.name).save(
                OAuthTokens("unused", "unused", 9_999_999_999)
            )
        AccountStore(home).set_default(first)

    await asyncio.to_thread(register)
    reset = int((datetime.now(UTC) + timedelta(hours=3)).timestamp())
    limit = json.dumps({"error": {
        "type": "usage_limit_reached", "resets_at": reset, "limit_window_minutes": 300,
    }}).encode()
    served: list[AccountId] = []

    async def access_token(_store, _client, **_kwargs):
        return "test-token"

    def handler(request: httpx.Request) -> httpx.Response:
        account = AccountId(*request.headers["x-test-account"].split(":", 1))
        served.append(account)
        if account == first:
            return httpx.Response(429, content=limit)
        return httpx.Response(200, content=sse(
            {"type": "response.output_text.delta", "delta": "answer"},
            {"type": "response.completed"},
        ))

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(AccountCredentials, "access_token", access_token)
    monkeypatch.setattr(
        AccountCredentials, "auth_headers",
        lambda store, _token: {"x-test-account": str(store.account)},
    )
    monkeypatch.setattr(codex.httpx, "AsyncClient", client_factory)
    calls = install_ddg_result(monkeypatch)

    result = await execute(registry)

    assert result["structuredContent"]["backend"] == "codex", result
    assert served == [first, second]
    # the held account is skipped without a request until its reset
    result = await execute(registry)
    assert result["structuredContent"]["backend"] == "codex", result
    assert served == [first, second, second]
    assert calls == []
