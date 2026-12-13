from __future__ import annotations

import asyncio
import errno
import fcntl
import gzip
import io
import os
import shlex
import stat
import sys
import threading
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import httpx
import pytest

from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import await_or_fail
from zeta.core.store import ConversationStore
from zeta.mcp.client import MCPResourceContent, translate_call_result
from zeta.mcp.resources import fetch_resource
from zeta.protocol.types import StructuredToolResult, ToolCall
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools import _spill as spill_module
from zeta.tools import fetch as fetch_tool
from zeta.tools._spill import SpillStore

_REAL_ASYNC_HTTP_HANDLER = httpx.AsyncHTTPTransport.handle_async_request


def _python_command(source: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(source)}"


def _store(tmp_path: Path, name: str = "session") -> ConversationStore:
    cwd = tmp_path / "cwd"
    cwd.mkdir(exist_ok=True)
    return ConversationStore(
        tmp_path / "sessions", session_id=name, cwd=cwd, bash_cwd=cwd
    )


def _retained_paths(spills: SpillStore) -> tuple[Path, ...]:
    with spills._lock:
        directory = spills._directory_identity
        if directory is None:
            return ()
        with spills._byte_budget._lock:
            return tuple(
                spills.root / artifact.name
                for artifact in spills._byte_budget._retained.values()
                if artifact.directory == directory
            )


async def _next_loop_turn() -> None:
    resumed = asyncio.Event()
    asyncio.get_running_loop().call_soon(resumed.set)
    await asyncio.wait_for(resumed.wait(), 10)


class _ByteStream(httpx.AsyncByteStream):
    def __init__(self, content: bytes) -> None:
        self.content = content

    async def __aiter__(self):
        yield self.content

    async def aclose(self) -> None:
        return None


@contextmanager
def _serve(body: bytes) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = LoopbackHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/large"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class _InterleavedReader(io.BytesIO):
    def __init__(self, started: threading.Event, resume: threading.Event) -> None:
        super().__init__(b"a" * 100)
        self._started = started
        self._resume = resume
        self._reads = 0

    def read(self, size: int = -1) -> bytes:
        self._reads += 1
        result = super().read(size)
        if self._reads == 1:
            return result
        self._started.set()
        assert self._resume.wait(timeout=5)
        return result


def _mock_fetch(
    monkeypatch: pytest.MonkeyPatch,
    response: httpx.Response,
) -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        if isinstance(response.stream, _ByteStream):
            return httpx.Response(
                response.status_code,
                headers=response.headers,
                stream=_ByteStream(response.stream.content),
                request=request,
            )
        return response

    transport = httpx.MockTransport(handle)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        fetch_tool.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (
                fetch_tool.socket.AF_INET,
                fetch_tool.socket.SOCK_STREAM,
                6,
                "",
                ("93.184.216.34", 0),
            )
        ],
    )
    monkeypatch.setattr(
        fetch_tool.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )


@pytest.mark.asyncio
async def test_large_text_result_spills_full_content(tmp_path: Path) -> None:
    value = "0123456789" * 5_000
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        registry.register("large", lambda arguments: value)

        result = await registry.execute(ToolCall("large-call", "large", {}))
        block = result["content"][0]
        spill_path = Path(block["spill_path"])

        assert block["truncated"] is True
        assert block["full_size"] == len(value.encode())
        assert len(block["text"]) <= 1_000
        assert block["text"].startswith(value[:100])
        assert block["text"].endswith(value[-100:])
        assert str(spill_path) in block["text"]
        assert spill_path.is_absolute()
        assert spill_path.is_relative_to(store.session_dir / "spill")
        assert spill_path.read_text() == value
        assert stat.S_IMODE(spill_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(spill_path.parent.stat().st_mode) == 0o700
        await registry.close()


@pytest.mark.asyncio
async def test_registry_spill_does_not_encode_on_event_loop(tmp_path: Path) -> None:
    value = "large output ☃" * 100_000
    loop_thread = threading.get_ident()
    encoding_threads: list[int] = []

    def record_full_output_encode(_frame, event: str, argument: object) -> None:
        if (
            event == "c_call"
            and getattr(argument, "__name__", None) == "encode"
            and getattr(argument, "__self__", None) is value
        ):
            encoding_threads.append(threading.get_ident())

    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=64,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        registry.register(
            "large",
            lambda arguments: {
                "content": [
                    {
                        "type": "text",
                        "text": value,
                        "truncated": False,
                        "full_size": len(value),
                    }
                ],
                "isError": False,
                "structuredContent": None,
            },
        )

        threading.setprofile_all_threads(record_full_output_encode)
        try:
            result = await registry.execute(ToolCall("large-call", "large", {}))
        finally:
            threading.setprofile_all_threads(None)
            await registry.close()

    assert Path(result["content"][0]["spill_path"]).read_text() == value
    assert result["content"][0]["full_size"] == len(value.encode())
    assert encoding_threads
    assert loop_thread not in encoding_threads


@pytest.mark.asyncio
async def test_registry_multi_block_result_keeps_all_spills_under_tight_limit(
    tmp_path: Path,
) -> None:
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=64,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        registry.spills.max_bytes = 150
        values = [character * 100 for character in "abc"]
        registry.register(
            "multi",
            lambda arguments: {
                "content": [
                    {
                        "type": "text",
                        "text": value,
                        "truncated": False,
                        "full_size": len(value),
                    }
                    for value in values
                ],
                "isError": False,
                "structuredContent": None,
            },
        )

        result = await registry.execute(ToolCall("multi-call", "multi", {}))
        spill_paths = [Path(block["spill_path"]) for block in result["content"]]

        assert [path.read_text() for path in spill_paths] == values
        await registry.close()


@pytest.mark.asyncio
async def test_spill_readable_under_restricted_policy(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    with _store(tmp_path) as store:
        producer = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=512,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        producer.register("large", lambda arguments: "secret" * 2_000)
        produced = await producer.execute(ToolCall("large-call", "large", {}))
        spill_path = produced["content"][0]["spill_path"]

        restricted = ToolRegistry(
            store.cwd,
            session_store=store,
            tool_allow=["read"],
            skill_catalog=SkillCatalog.empty(),
        )
        readable = await restricted.execute(
            ToolCall("read-spill", "read", {"path": spill_path})
        )
        denied = await restricted.execute(
            ToolCall("read-outside", "read", {"path": str(outside)})
        )

        assert readable["isError"] is False
        assert readable["content"][0]["text"].startswith("secret")
        assert denied["isError"] is True
        assert "path escaped" in denied["content"][0]["text"]
        await restricted.close()
        await producer.close()


@pytest.mark.asyncio
async def test_restricted_spill_reads_are_session_anchored(tmp_path: Path) -> None:
    with _store(tmp_path, "parent") as parent, _store(tmp_path, "other") as other:
        producer = ToolRegistry(
            parent.cwd,
            session_store=parent,
            max_output_chars=64,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        producer.register("large", lambda arguments: "parent secret" * 100)
        produced = await producer.execute(ToolCall("large", "large", {}))
        spill_path = Path(produced["content"][0]["spill_path"])

        restricted_cwd = tmp_path / "restricted-cwd"
        restricted_cwd.mkdir()
        restricted = ToolRegistry(
            restricted_cwd,
            session_store=parent,
            tool_allow=["read"],
            skill_catalog=SkillCatalog.empty(),
        )
        own = await restricted.execute(
            ToolCall("own", "read", {"path": str(spill_path)})
        )
        dotdot = await restricted.execute(
            ToolCall(
                "dotdot",
                "read",
                {"path": str(spill_path.parent / ".." / "conversation.jsonl")},
            )
        )

        symlink_path = spill_path.parent / "symlink.txt"
        symlink_path.symlink_to(tmp_path / "outside.txt")
        symlink = await restricted.execute(
            ToolCall("symlink", "read", {"path": str(symlink_path)})
        )

        outside = tmp_path / "hardlink-source.txt"
        outside.write_text("outside")
        hardlink_path = spill_path.parent / "hardlink.txt"
        hardlink_path.hardlink_to(outside)
        hardlink = await restricted.execute(
            ToolCall("hardlink", "read", {"path": str(hardlink_path)})
        )

        other_registry = ToolRegistry(
            other.cwd,
            session_store=other,
            max_output_chars=64,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        other_registry.register("large", lambda arguments: "other secret" * 100)
        other_result = await other_registry.execute(ToolCall("other", "large", {}))
        other_spill = other_result["content"][0]["spill_path"]
        other_session = await restricted.execute(
            ToolCall("other-session", "read", {"path": other_spill})
        )

        child_root = parent.session_dir / "agents"
        with ConversationStore(
            child_root,
            session_id="child",
            cwd=restricted_cwd,
            bash_cwd=restricted_cwd,
        ) as child:
            child_registry = ToolRegistry(
                restricted_cwd,
                session_store=child,
                tool_allow=["read"],
                skill_catalog=SkillCatalog.empty(),
            )
            child_to_parent = await child_registry.execute(
                ToolCall("parent-spill", "read", {"path": str(spill_path)})
            )
            await child_registry.close()

        assert own["isError"] is False
        assert "parent secret" in own["content"][0]["text"]
        for name, denied in {
            "dotdot": dotdot,
            "symlink": symlink,
            "hardlink": hardlink,
            "other-session": other_session,
            "child-to-parent": child_to_parent,
        }.items():
            assert denied["isError"] is True, (name, denied)
        await other_registry.close()
        await restricted.close()
        await producer.close()


@pytest.mark.asyncio
async def test_fetch_temporary_file_closes_after_repeated_cancellation(
    tmp_path: Path,
) -> None:
    started = threading.Event()
    release = threading.Event()
    entered = threading.Event()
    exited = threading.Event()
    closed = threading.Event()
    descriptors: list[int] = []
    handles: list[io.FileIO] = []
    exit_calls = 0

    class GatedTemporaryFile:
        def __enter__(self) -> io.FileIO:
            descriptor = os.open(
                tmp_path / "fetch-private", os.O_RDWR | os.O_CREAT, 0o600
            )
            descriptors.append(descriptor)
            handle = io.FileIO(descriptor, "r+", closefd=False)
            handles.append(handle)
            started.set()
            assert release.wait(timeout=10)
            entered.set()
            return handle

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: object,
        ) -> None:
            del exc_type, exc_value, traceback
            nonlocal exit_calls
            exit_calls += 1
            handles[0].close()
            os.close(descriptors[0])
            exited.set()
            closed.set()

    class Spills:
        def temporary_file(self) -> GatedTemporaryFile:
            return GatedTemporaryFile()

    async def use_temporary_file() -> None:
        async with fetch_tool._temporary_file(Spills()):
            raise AssertionError("cancelled acquisition yielded a handle")

    task = asyncio.create_task(use_temporary_file())
    try:
        assert await asyncio.to_thread(started.wait, 10)
        task.cancel()
        await _next_loop_turn()
        task.cancel()
        await _next_loop_turn()
        release.set()
        assert await asyncio.to_thread(entered.wait, 10)
        # Block the loop thread: the abandoned file must close without the loop.
        assert closed.wait(timeout=10), "abandoned temporary file was not closed"
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)

        assert await asyncio.to_thread(exited.wait, 10)
        assert exit_calls == 1
        with pytest.raises(OSError) as error:
            os.fstat(descriptors[0])
        assert error.value.errno == errno.EBADF
    finally:
        release.set()
        with suppress(BaseException):
            await asyncio.wait_for(task, timeout=10)
        for handle in handles:
            handle.close()
        for descriptor in descriptors:
            with suppress(OSError):
                os.close(descriptor)


@pytest.mark.asyncio
async def test_fetch_large_body_bounded_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body_size = 24 * 1024 * 1024
    body = b"m" * body_size
    response = httpx.Response(
        200,
        headers={"content-type": "text/plain"},
        stream=_ByteStream(body),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        tracemalloc.start()
        try:
            result = await registry.execute(
                ToolCall(
                    "fetch-memory",
                    "fetch",
                    {"url": "https://example.com", "max_bytes": body_size},
                )
            )
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        block = result["content"][0]
        assert result["isError"] is False
        assert Path(block["spill_path"]).stat().st_size == body_size
        assert peak < body_size // 2
        await registry.close()


@pytest.mark.asyncio
async def test_fetch_large_html_bounded_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Peak stays near 2-2.7 MB at any body size (the spill copy's 1 MiB chunk);
    # 8 MiB keeps it well under the size/2 bound, and buffering the body breaks it.
    body_size = 8 * 1024 * 1024
    body = (b"<p>readable words</p>" * ((body_size // 21) + 1))[:body_size]
    response = httpx.Response(
        200,
        headers={"content-type": "text/html; charset=utf-8"},
        stream=_ByteStream(body),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        tracemalloc.start()
        try:
            result = await registry.execute(
                ToolCall("fetch-html-memory", "fetch", {"url": "https://example.com"})
            )
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert result["isError"] is False
        assert Path(result["content"][0]["spill_path"]).stat().st_size > body_size // 2
        assert peak < body_size // 2
        await registry.close()


@pytest.mark.asyncio
async def test_fetch_html_marker_after_old_bound_is_reachable_by_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = "MARKER-AFTER-OLD-BOUND"
    body = ("<html><body>" + ("prefix " * 2_000) + marker + "</body></html>").encode()
    response = httpx.Response(
        200,
        headers={"content-type": "text/html; charset=utf-8"},
        stream=_ByteStream(body),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=500,
            skill_catalog=SkillCatalog.empty(),
        )
        first = await registry.execute(
            ToolCall("fetch-html", "fetch", {"url": "https://example.com"})
        )
        current = first

        def page_text(result: StructuredToolResult) -> str:
            text = result["content"][0]["text"]
            return text.split("\n\n", 1)[-1]

        pages = [page_text(current)]
        while "next_offset" in current["content"][0]:
            current = await registry.execute(
                ToolCall(
                    "fetch-html-page",
                    "fetch",
                    {
                        "url": "https://example.com",
                        "offset": current["content"][0]["next_offset"],
                    },
                )
            )
            pages.append(page_text(current))

        assert marker in "".join(pages)
        assert marker in Path(first["content"][0]["spill_path"]).read_text()
        await registry.close()


@pytest.mark.asyncio
async def test_fetch_large_page_succeeds_and_spills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"a" * (5 * 1024 * 1024)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        _REAL_ASYNC_HTTP_HANDLER,
    )
    with _serve(body) as url, _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        result = await registry.execute(ToolCall("fetch-large", "fetch", {"url": url}))
        block = result["content"][0]
        spilled = Path(block["spill_path"])

        assert result["isError"] is False
        assert spilled.read_bytes() == body
        assert block["next_offset"] > 0
        page = await registry.execute(
            ToolCall(
                "fetch-page-2",
                "fetch",
                {"url": url, "offset": block["next_offset"]},
            )
        )
        assert page["isError"] is False
        assert "full readable content" in page["content"][0]["text"]
        assert page["content"][0]["text"].endswith("a")
        await registry.close()


@pytest.mark.asyncio
async def test_fetch_decompressed_large_page_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"z" * (5 * 1024 * 1024)
    response = httpx.Response(
        200,
        headers={"content-type": "text/plain", "content-encoding": "gzip"},
        stream=_ByteStream(gzip.compress(body)),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        result = await registry.execute(
            ToolCall(
                "fetch-gzip-large",
                "fetch",
                {"url": "https://example.com", "max_bytes": 3 * 1024 * 1024},
            )
        )
        block = result["content"][0]
        spilled = Path(block["spill_path"])

        assert result["isError"] is False
        assert spilled.read_bytes() == body[: 3 * 1024 * 1024]
        assert "stopped at" in block["text"]
        assert "decompressed safety limit" in block["text"]
        await registry.close()


@pytest.mark.asyncio
async def test_fetch_ceiling_marker_is_reachable_in_published_raw_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"<html><body>received marker" + (b"x" * 200) + b"</body></html>"
    response = httpx.Response(
        200,
        headers={"content-type": "text/html; charset=utf-8"},
        stream=_ByteStream(body),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        result = await registry.execute(
            ToolCall(
                "fetch-ceiling",
                "fetch",
                {"url": "https://example.com", "max_bytes": 80},
            )
        )
        text = result["content"][0]["text"]
        raw_line = next(
            line
            for line in text.splitlines()
            if line.startswith("notice: all body bytes received")
        )
        raw_path = Path(raw_line.rsplit(" saved at ", 1)[1])

        assert result["isError"] is False
        assert "stopped at 80 bytes" in text
        assert raw_path.read_bytes() == body[:80]
        await registry.close()


@pytest.mark.asyncio
async def test_ceiling_fetch_keeps_both_artifacts_under_tight_spill_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"readable text " * 20
    response = httpx.Response(
        200,
        headers={"content-type": "text/plain; charset=utf-8"},
        stream=_ByteStream(body),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        registry.spills.max_bytes = 100
        result = await registry.execute(
            ToolCall(
                "fetch-tight-spill",
                "fetch",
                {"url": "https://example.com", "max_bytes": 80},
            )
        )

        block = result["content"][0]
        raw_line = next(
            line
            for line in block["text"].splitlines()
            if line.startswith("notice: all body bytes received")
        )
        readable_path = Path(block["spill_path"])
        raw_path = Path(raw_line.rsplit(" saved at ", 1)[1])

        assert readable_path.exists()
        assert raw_path.exists()
        assert readable_path.read_text() == body[:80].decode()
        assert raw_path.read_bytes() == body[:80]
        await registry.close()


@pytest.mark.asyncio
async def test_artifact_paths_survive_tiny_output_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"readable text " * 20
    response = httpx.Response(
        200,
        headers={"content-type": "text/plain; charset=utf-8"},
        stream=_ByteStream(body),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=64,
            skill_catalog=SkillCatalog.empty(),
        )
        result = await registry.execute(
            ToolCall(
                "fetch-tiny-budget",
                "fetch",
                {"url": "https://example.com", "max_bytes": 80},
            )
        )

        artifacts = result["structuredContent"]["artifacts"]
        assert [artifact["name"] for artifact in artifacts] == ["readable", "raw"]
        assert [artifact["full_size"] for artifact in artifacts] == [80, 80]
        assert all(Path(artifact["path"]).exists() for artifact in artifacts)
        await registry.close()


def test_spill_group_eviction_protects_newest_group(tmp_path: Path) -> None:
    spill = SpillStore(max_bytes=100)
    try:
        old_path = spill.write_bytes("old", "call", 0, b"o" * 40)
        paths = spill.write_group(
            "fetch",
            "call",
            {"readable": [b"r" * 70], "raw": [b"w" * 80]},
        )

        assert not old_path.exists()
        assert paths.keys() == {"readable", "raw"}
        assert all(path.exists() for path in paths.values())
        assert sum(path.stat().st_size for path in paths.values()) == 150
    finally:
        spill.close()


@pytest.mark.asyncio
async def test_fetch_truncated_gzip_returns_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"partial body " * 10_000
    compressed = gzip.compress(body)[:-8]
    response = httpx.Response(
        200,
        headers={"content-type": "text/plain", "content-encoding": "gzip"},
        stream=_ByteStream(compressed),
    )
    _mock_fetch(monkeypatch, response)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd, session_store=store, skill_catalog=SkillCatalog.empty()
        )
        result = await registry.execute(
            ToolCall("fetch-truncated", "fetch", {"url": "https://example.com"})
        )

        assert result["isError"] is False
        assert "partial body" in result["content"][0]["text"]
        assert "compressed stream ended early" in result["content"][0]["text"]
        await registry.close()


@pytest.mark.asyncio
async def test_bash_large_output_spills(tmp_path: Path) -> None:
    output = "line\n" * 200_000
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        result = await registry.execute(
            ToolCall(
                "bash-large",
                "bash",
                {"command": _python_command("print('line\\n' * 200000, end='')")},
            )
        )
        block = result["content"][0]
        spilled = Path(block["spill_path"])

        assert result["isError"] is False
        assert spilled.read_text() == f"stdout:\n{output}\nstderr:\n"
        assert result["structuredContent"]["stdout"].startswith("line\n")
        await registry.close()


@pytest.mark.asyncio
async def test_bash_output_over_spill_budget_keeps_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spill_module, "SPILL_SESSION_MAX_BYTES", 64 * 1024, raising=False)
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=2_000,
            skill_catalog=SkillCatalog.empty(),
        )
        registry.spills.max_bytes = 16 * 1024
        try:
            # 4096 bytes is each stream's saved limit: stdout fits exactly, stderr is one byte over.
            source = (
                "import sys; sys.stdout.write('o' * 200003); "
                "sys.stderr.write('e' * 4094 + 'END'); sys.exit(3)"
            )
            result = await registry.execute(
                ToolCall("bash-huge", "bash", {"command": _python_command(source), "max_output": 1000})
            )
            assert result.get("structuredContent", {}).get("exit_code") == 3, result["content"]
            block = result["content"][0]
            saved_path = block["spill_path"]
            assert (
                f"[output truncated: 204117 bytes total; output saved to {saved_path} "
                "(partial: first 4096 bytes of each stream). Read it with read using offset/limit.]"
            ) in block["text"]
            # The preview tail still shows the last stderr bytes, past the saved prefix.
            assert block["text"].rstrip().endswith("eeeEND")
            saved = Path(saved_path).read_text()
            assert saved == (
                "stdout:\n" + "o" * 4096 + "\n[195907 later bytes not saved]"
                + "\nstderr:\n" + "e" * 4094 + "EN" + "\n[1 later bytes not saved]"
            )

            source = "import sys; sys.stdout.write('o' * 4096); sys.stderr.write('e' * 4096)"
            result = await registry.execute(
                ToolCall("bash-at-limit", "bash", {"command": _python_command(source), "max_output": 1000})
            )
            block = result["content"][0]
            assert (
                f"[output truncated: 8209 bytes total; full output saved to {block['spill_path']}. "
                "Read it with read using offset/limit.]"
            ) in block["text"]
            assert Path(block["spill_path"]).read_text() == (
                "stdout:\n" + "o" * 4096 + "\nstderr:\n" + "e" * 4096
            )
        finally:
            await registry.close()


@pytest.mark.asyncio
async def test_closed_child_spills_are_reclaimed_for_a_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_cap = spill_module.SPILL_MIN_ARTIFACT_CHARGE
    monkeypatch.setattr(
        spill_module, "SPILL_SESSION_MAX_BYTES", shared_cap, raising=False
    )
    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        first = root.clone_for_session(first_store)
        second = first.clone_for_session(second_store)
        first.spills.max_bytes = shared_cap
        second.spills.max_bytes = shared_cap
        try:
            old_path = first.spills.write_bytes("tool", "first", 0, b"a" * 100)
            await first.close()

            new_path = second.spills.write_bytes("tool", "second", 0, b"b" * 60)
            total = sum(
                path.stat().st_size
                for store in (first, second)
                if store.spills.root.exists()
                for path in store.spills.root.iterdir()
                if not path.name.startswith(".")
            )

            assert new_path.read_bytes() == b"b" * 60
            assert not old_path.exists()
            assert total <= shared_cap
        finally:
            await second.close()
            await first.close()
            await root.close()


@pytest.mark.asyncio
async def test_tiny_mcp_resources_have_a_bounded_shared_artifact_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    minimum = getattr(spill_module, "SPILL_MIN_ARTIFACT_CHARGE", 4 * 1024)
    tree_cap = minimum * 4
    monkeypatch.setattr(
        spill_module, "SPILL_SESSION_MAX_BYTES", tree_cap, raising=False
    )

    class TinyResourceClient:
        def __init__(self) -> None:
            self.calls = 0

        async def read_resource(
            self, uri: str
        ) -> tuple[MCPResourceContent, ...]:
            del uri
            self.calls += 1
            return (MCPResourceContent(b"x" if self.calls % 2 else b""),)

    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        first = root.clone_for_session(first_store)
        second = root.clone_for_session(second_store)
        client = TinyResourceClient()
        paths: list[Path] = []
        try:
            for index in range(12):
                attachment = await fetch_resource(
                    client,  # type: ignore[arg-type]
                    server="tiny",
                    uri=f"mcp://tiny/{index}",
                    spill_store=(first if index % 2 else second).spills,
                )
                paths.extend(attachment.spill_paths)

            assert all(not path.exists() for path in paths[:-4])
            assert all(path.exists() for path in paths[-4:])
            retained = _retained_paths(first.spills) + _retained_paths(second.spills)
            assert len(retained) <= tree_cap // minimum
        finally:
            await second.close()
            await first.close()
            await root.close()


@pytest.mark.asyncio
async def test_cross_store_reclaim_removes_owner_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    minimum = getattr(spill_module, "SPILL_MIN_ARTIFACT_CHARGE", None)
    tree_cap = minimum or 1
    monkeypatch.setattr(
        spill_module, "SPILL_SESSION_MAX_BYTES", tree_cap, raising=False
    )
    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        first = root.clone_for_session(first_store)
        second = root.clone_for_session(second_store)
        try:
            old_path = first.spills.write_bytes("tool", "old", 0, b"x")
            sibling_path = second.spills.write_bytes("tool", "sibling", 0, b"y")

            assert not old_path.exists()
            assert _retained_paths(first.spills) == ()

            newest_path = first.spills.write_bytes("tool", "new", 0, b"z")
            assert not sibling_path.exists()
            assert _retained_paths(first.spills) == (newest_path,)
        finally:
            await second.close()
            await first.close()
            await root.close()


def test_cross_store_reclaim_cannot_deadlock_two_writers(tmp_path: Path) -> None:
    minimum = spill_module.SPILL_MIN_ARTIFACT_CHARGE
    budget = spill_module.SpillByteBudget(max_bytes=minimum * 3)
    with _store(tmp_path, "first") as first_store, _store(
        tmp_path, "second"
    ) as second_store:
        first = SpillStore(
            session_dir=first_store.session_dir,
            directory_fd=first_store.directory_fd,
            byte_budget=budget,
        )
        second = SpillStore(
            session_dir=second_store.session_dir,
            directory_fd=second_store.directory_fd,
            byte_budget=budget,
        )
        second.write_bytes("tool", "old-second", 0, b"b")
        first.write_bytes("tool", "old-first-1", 0, b"a")
        first.write_bytes("tool", "old-first-2", 0, b"a")

        second_has_lock = threading.Event()
        resume_second = threading.Event()
        first_selected_second = threading.Event()
        resume_first_reclaim = threading.Event()
        second_selected_first = threading.Event()
        real_second_write_staged = second._write_staged
        real_reopen_and_unlink = budget._reopen_and_unlink

        def gated_second_write_staged(*args: object, **kwargs: object) -> None:
            second_has_lock.set()
            assert resume_second.wait(timeout=10)
            real_second_write_staged(*args, **kwargs)  # type: ignore[arg-type]

        def gated_reopen_and_unlink(
            artifact: spill_module._RetainedArtifact,
        ) -> None:
            if artifact.directory == second._directory():
                first_selected_second.set()
                assert resume_first_reclaim.wait(timeout=10)
            elif artifact.directory == first._directory():
                second_selected_first.set()
            real_reopen_and_unlink(artifact)

        second._write_staged = gated_second_write_staged  # type: ignore[method-assign]
        budget._reopen_and_unlink = gated_reopen_and_unlink  # type: ignore[method-assign]
        failures: list[BaseException] = []

        def write_first() -> None:
            try:
                first.write_bytes("tool", "new-first", 0, b"x")
            except (AssertionError, OSError, RuntimeError, ValueError) as exc:
                failures.append(exc)

        def write_second() -> None:
            try:
                second.write_group(
                    "tool", "new-second", {"0": [b"x"], "1": [b"y"]}
                )
            except (AssertionError, OSError, RuntimeError, ValueError) as exc:
                failures.append(exc)

        second_thread = threading.Thread(target=write_second, daemon=True)
        first_thread = threading.Thread(target=write_first, daemon=True)
        second_thread.start()
        assert second_has_lock.wait(timeout=10)
        first_thread.start()
        assert first_selected_second.wait(timeout=10)
        resume_second.set()
        assert second_selected_first.wait(timeout=10)
        resume_first_reclaim.set()
        first_thread.join(timeout=10)
        second_thread.join(timeout=10)

        # The timeout is only a deadlock guard; completion is the behavior under test.
        finished = not first_thread.is_alive() and not second_thread.is_alive()
        try:
            assert finished
            assert failures == []
            retained = _retained_paths(first) + _retained_paths(second)
            expected = sum(
                max(path.stat().st_size, minimum) for path in retained if path.exists()
            )
            assert budget._used_bytes == expected <= budget.max_bytes
        finally:
            if finished:
                first.close()
                second.close()


@pytest.mark.asyncio
async def test_read_after_cross_store_reclaim_reports_artifact_gone_and_repairs_view(
    tmp_path: Path,
) -> None:
    minimum = spill_module.SPILL_MIN_ARTIFACT_CHARGE
    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            tool_allow=["read"],
            skill_catalog=SkillCatalog.empty(),
        )
        first = root.clone_for_session(first_store)
        second = root.clone_for_session(second_store)
        budget = first.spills._byte_budget
        budget.max_bytes = minimum
        victim = first.spills.write_bytes("tool", "victim", 0, b"victim")
        reader_fd = first.spills.open_read(victim)
        reclaim_unlinked = threading.Event()
        release_reclaim = threading.Event()
        real_forget = budget.forget
        reclaim_thread_id: list[int] = []

        def gated_forget(
            directory: spill_module._SpillDirectory, name: str
        ) -> None:
            if name == victim.name and not reclaim_thread_id:
                reclaim_thread_id.append(threading.get_ident())
                reclaim_unlinked.set()
                assert release_reclaim.wait(timeout=10)
            real_forget(directory, name)

        budget.forget = gated_forget  # type: ignore[method-assign]
        failures: list[BaseException] = []

        def reclaim() -> None:
            try:
                second.spills.write_bytes("tool", "replacement", 0, b"new")
            except (AssertionError, OSError, RuntimeError, ValueError) as exc:
                failures.append(exc)

        thread = threading.Thread(target=reclaim)
        thread.start()
        try:
            assert reclaim_unlinked.wait(timeout=10)
            assert not victim.exists()
            assert os.read(reader_fd, 6) == b"victim"
            assert _retained_paths(first.spills) == (victim,)

            result = await first.execute(
                ToolCall("read-gone", "read", {"path": str(victim)})
            )

            assert result["isError"] is True
            assert "spill artifact is gone" in result["content"][0]["text"]
            assert _retained_paths(first.spills) == ()
        finally:
            os.close(reader_fd)
            release_reclaim.set()
            thread.join(timeout=10)
            await second.close()
            await first.close()
            await root.close()
        assert not thread.is_alive()
        assert failures == []
        assert budget._used_bytes == minimum


@pytest.mark.asyncio
async def test_child_spills_share_one_root_byte_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    minimum = 4 * 1024
    shared_cap = minimum + 50
    monkeypatch.setattr(
        spill_module, "SPILL_SESSION_MAX_BYTES", shared_cap, raising=False
    )
    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        first = root.clone_for_session(first_store)
        second = root.clone_for_session(second_store)
        first.spills.max_bytes = minimum
        second.spills.max_bytes = minimum
        try:
            old_path = first.spills.write_bytes("tool", "duplicate", 0, b"a" * 100)
            sibling_path = second.spills.write_bytes(
                "tool", "duplicate", 0, b"a" * 100
            )
            assert not old_path.exists()

            newest_path = first.spills.write_bytes("tool", "new", 0, b"c" * 100)
            assert not sibling_path.exists()
            second.spills.reserve_transient(50)
            second.spills.reserve_transient(1)
            second.spills.release_transient(51)
            assert not newest_path.exists()

            def broken_parts() -> Iterator[bytes]:
                yield b"x" * 50
                raise OSError("source failed")

            with pytest.raises(OSError, match="source failed"):
                second.spills.write_parts("tool", "broken", 0, broken_parts())
            other_path = second.spills.write_bytes("tool", "other", 0, b"d" * 50)
            assert other_path.read_bytes() == b"d" * 50
        finally:
            await second.close()
            await first.close()
            await root.close()


@pytest.mark.asyncio
async def test_concurrent_call_limit_reservations_reclaim_retained_spills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_limit = 64
    shared_cap = spill_module.SPILL_MIN_ARTIFACT_CHARGE + call_limit
    monkeypatch.setattr(
        spill_module, "SPILL_SESSION_MAX_BYTES", shared_cap, raising=False
    )
    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="retained-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as retained_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-call",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_call_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-call",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_call_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        retained = root.clone_for_session(retained_store)
        first_call = root.clone_for_session(first_call_store)
        second_call = root.clone_for_session(second_call_store)
        retained.spills.max_bytes = 100
        retained_path = retained.spills.write_bytes(
            "tool", "retained", 0, b"r" * 100
        )
        ready = threading.Barrier(3)
        release = threading.Event()
        failures: list[BaseException] = []

        def reserve_call(registry: ToolRegistry) -> None:
            try:
                registry.spills.reserve_transient(call_limit)
                ready.wait(timeout=30)
                assert release.wait(timeout=30)
                registry.spills.release_transient(call_limit)
            except (
                AssertionError,
                RuntimeError,
                ValueError,
                threading.BrokenBarrierError,
            ) as exc:
                failures.append(exc)
                ready.abort()

        threads = [
            threading.Thread(target=reserve_call, args=(registry,))
            for registry in (first_call, second_call)
        ]
        for thread in threads:
            thread.start()
        try:
            ready.wait(timeout=30)
            assert failures == []
            assert not retained_path.exists()
        finally:
            release.set()
            for thread in threads:
                thread.join(timeout=30)
            await second_call.close()
            await first_call.close()
            await retained.close()
            await root.close()
        assert not any(thread.is_alive() for thread in threads)
        assert failures == []


@pytest.mark.asyncio
async def test_transient_bytes_alone_raise_typed_shared_spill_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        spill_module, "SPILL_SESSION_MAX_BYTES", 100, raising=False
    )
    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        first = root.clone_for_session(first_store)
        second = root.clone_for_session(second_store)
        first.spills.configure_transient_limit(100)
        second.spills.configure_transient_limit(100)
        try:
            first.spills.reserve_transient(60)
            with pytest.raises(RuntimeError, match="spill budget is full") as error:
                second.spills.reserve_transient(41)
            assert type(error.value).__name__ == "SpillFullError"
            first.spills.release_transient(60)
        finally:
            await second.close()
            await first.close()
            await root.close()


@pytest.mark.asyncio
async def test_missing_reclaimed_file_returns_its_charge_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_cap = spill_module.SPILL_MIN_ARTIFACT_CHARGE
    monkeypatch.setattr(
        spill_module, "SPILL_SESSION_MAX_BYTES", shared_cap, raising=False
    )
    with (
        _store(tmp_path, "parent") as parent_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="first-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as first_store,
        ConversationStore(
            parent_store.session_dir / "agents",
            session_id="second-child",
            cwd=parent_store.cwd,
            bash_cwd=parent_store.cwd,
        ) as second_store,
    ):
        root = ToolRegistry(
            parent_store.cwd,
            session_store=parent_store,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        first = root.clone_for_session(first_store)
        second = root.clone_for_session(second_store)
        first.spills.max_bytes = shared_cap
        second.spills.max_bytes = shared_cap
        try:
            missing = first.spills.write_bytes("tool", "missing", 0, b"a" * 100)
            missing.unlink()
            live = second.spills.write_bytes("tool", "live", 0, b"b" * 100)

            first.spills.configure_transient_limit(shared_cap)
            first.spills.reserve_transient(shared_cap)
            assert not live.exists()
            first.spills.release_transient(shared_cap)
            assert second.spills.write_bytes(
                "tool", "after", 0, b"c" * 100
            ).read_bytes() == b"c" * 100
        finally:
            await second.close()
            await first.close()
            await root.close()


@pytest.mark.asyncio
async def test_mcp_large_result_spills(tmp_path: Path) -> None:
    value = "mcp" * 20_000
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=1_000,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        registry.register_mcp(
            "server__large",
            lambda arguments: translate_call_result(
                {"content": [{"type": "text", "text": value}], "isError": False}
            ),
            owner=object(),
            generation=1,
        )

        result = await registry.execute(ToolCall("mcp-large", "server__large", {}))

        assert Path(result["content"][0]["spill_path"]).read_text() == value
        await registry.close()


def test_concurrent_spill_stores_do_not_break_each_other(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        first = SpillStore(
            session_dir=store.session_dir,
            directory_fd=store.directory_fd,
            max_bytes=50,
        )
        second = SpillStore(
            session_dir=store.session_dir,
            directory_fd=store.directory_fd,
            max_bytes=50,
        )
        started = threading.Event()
        resume = threading.Event()
        failures: list[OSError] = []

        def write_first() -> None:
            try:
                first.write_parts(
                    "first", "call", 0, [_InterleavedReader(started, resume)]
                )
            except OSError as exc:
                failures.append(exc)

        second_paths: list[Path] = []
        second_finished = threading.Event()

        def write_second() -> None:
            try:
                second_paths.append(second.write_bytes("second", "call", 0, b"b" * 100))
            except OSError as exc:
                failures.append(exc)
            finally:
                second_finished.set()

        first_thread = threading.Thread(target=write_first)
        second_thread = threading.Thread(target=write_second)
        first_thread.start()
        assert started.wait(timeout=5)
        second_thread.start()
        try:
            assert not second_finished.wait(timeout=0.1)
        finally:
            resume.set()
            first_thread.join(timeout=5)
            second_thread.join(timeout=5)
            first.close()
            second.close()

        assert not first_thread.is_alive()
        assert not second_thread.is_alive()
        assert failures == []
        assert len(second_paths) == 1
        assert second_paths[0].name.endswith(".txt")


@pytest.mark.asyncio
async def test_async_spill_lock_wait_does_not_block_loop_or_leak_lock(
    tmp_path: Path,
) -> None:
    with _store(tmp_path) as store:
        spill = SpillStore(
            session_dir=store.session_dir,
            directory_fd=store.directory_fd,
        )
        directory_fd = spill._ensure_directory()
        lock_fd = os.open(
            ".spill.lock",
            os.O_RDWR | os.O_CREAT,
            mode=0o600,
            dir_fd=directory_fd,
        )
        locked = threading.Event()
        release = threading.Event()

        def hold_lock() -> None:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            locked.set()
            assert release.wait(timeout=10)
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

        holder = threading.Thread(target=hold_lock)
        holder.start()
        assert locked.wait(timeout=10)

        write = asyncio.create_task(spill.awrite_parts("async", "call", 0, [b"complete"]))
        try:
            heartbeat = asyncio.Event()
            asyncio.get_running_loop().call_soon(heartbeat.set)
            await asyncio.wait_for(heartbeat.wait(), timeout=10)
            assert not write.done()

            write.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(write, what="canceled spill write")

            # Cancellation stops the await, not the worker. It must still publish
            # and release the advisory lock before a later writer runs.
            path = await await_or_fail(
                spill.awrite_parts("after", "call", 0, [b"after"]),
                what="spill after releasing the advisory lock",
            )
            assert path.read_bytes() == b"after"
        finally:
            release.set()
            if not write.done():
                write.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await await_or_fail(write, what="canceled spill write")
            holder.join(timeout=10)
            spill.close()


@pytest.mark.asyncio
async def test_async_spill_double_cancel_joins_worker_before_close() -> None:
    minimum = spill_module.SPILL_MIN_ARTIFACT_CHARGE
    budget = spill_module.SpillByteBudget(max_bytes=minimum)
    spill = SpillStore(byte_budget=budget)
    read_started = threading.Event()
    release_read = threading.Event()

    class GatedPart:
        def __init__(self) -> None:
            self._read = False

        def seek(self, _offset: int) -> None:
            return None

        def read(self, _size: int) -> bytes:
            if self._read:
                return b""
            self._read = True
            read_started.set()
            assert release_read.wait(timeout=10)
            return b"complete"

    write = asyncio.create_task(spill.awrite_parts("async", "call", 0, [GatedPart()]))
    try:
        assert await asyncio.to_thread(read_started.wait, 10)
        write.cancel()
        await _next_loop_turn()
        write.cancel()
        await _next_loop_turn()

        assert not write.done()
        release_read.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(write, timeout=10)

        retained = _retained_paths(spill)
        assert len(retained) == 1
        assert retained[0].read_bytes() == b"complete"
        assert budget._used_bytes == minimum
        spill.close()
        assert budget._used_bytes == 0
    finally:
        release_read.set()
        if not write.done():
            write.cancel()
        await asyncio.wait_for(asyncio.gather(write, return_exceptions=True), 10)
        spill.close()


@pytest.mark.asyncio
async def test_spill_dir_bounded_evicts_oldest(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        registry = ToolRegistry(
            store.cwd,
            session_store=store,
            max_output_chars=64,
            register_builtin=False,
            skill_catalog=SkillCatalog.empty(),
        )
        registry.spills.max_bytes = 150
        registry.register("large", lambda arguments: arguments["value"])

        first = await registry.execute(ToolCall("first", "large", {"value": "a" * 100}))
        second = await registry.execute(
            ToolCall("second", "large", {"value": "b" * 100})
        )
        first_path = Path(first["content"][0]["spill_path"])
        second_path = Path(second["content"][0]["spill_path"])

        assert not first_path.exists()
        assert second_path.read_text() == "b" * 100
        assert sum(path.stat().st_size for path in second_path.parent.iterdir()) <= 150
        await registry.close()


@pytest.mark.asyncio
async def test_ephemeral_session_spill_cleanup(tmp_path: Path) -> None:
    registry = ToolRegistry(
        tmp_path,
        max_output_chars=64,
        register_builtin=False,
        skill_catalog=SkillCatalog.empty(),
    )
    registry.register("large", lambda arguments: "x" * 1_000)
    spill_root = registry.spills.root

    assert not spill_root.exists()
    result = await registry.execute(ToolCall("ephemeral", "large", {}))
    spill_path = Path(result["content"][0]["spill_path"])

    assert spill_path.parent == spill_root
    assert spill_path.exists()
    assert spill_root.parent != tmp_path
    await registry.close()
    assert not spill_root.exists()
