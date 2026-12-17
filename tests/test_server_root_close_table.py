"""Root close joins every nested owner and reports its failure once (lifecycle slice 7c)."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import zeta
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from tests.support.sockets import short_socket_path
from tests.support.storage_homes import initialize_storage_home
from tests.test_account_home_refresh import Home, outcome, own_client
from tests.test_server import _connect, _request
from zeta.accounts import AccountError
from zeta.accounts.home import AccountHomes
from zeta.core.abort import AbortSignal
from zeta.mcp import MCPMount, MCPServerConfig, StdioMCPClient
from zeta.mcp import mount as mcp_mount
from zeta.oauth import OAuthTokens
from zeta.protocol.types import StreamEvent, StreamEventType
from zeta.server import ZetaServer
from zeta.server.approval_settlement.owner import TaskOwner, queue_traceback
from zeta.server.runtime import ServerRuntime
from zeta.server.session_controllers import SessionController
from zeta.tools._web_clients import SessionWebClients

_ZETA = str(Path(zeta.__file__).parent)
_LOGGERS = ("zeta.server.server", "zeta.server.session_controllers")
CLOSE_FAILED = "serve close failed"

# initialize and tools/list reply; tools/call never does, so the call is pending at close.
MCP_SERVER = r"""
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}
    else:
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}) + "\n")
    sys.stdout.flush()
"""


@dataclass
class Root:
    server: ZetaServer
    writer: asyncio.StreamWriter
    reader: asyncio.StreamReader
    caplog: pytest.LogCaptureFixture
    flushed: asyncio.Event
    runtime_closes: list[str] = field(default_factory=list)
    frozen: set[asyncio.Task[Any]] = field(default_factory=set)
    abandoned: set[asyncio.Task[Any]] = field(default_factory=set)
    failing: asyncio.Event = field(default_factory=asyncio.Event)
    closing: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def logs(self, message: str) -> int:
        # every traceback queued before this record is written before it
        queue_traceback(logging.getLogger("tests.root_close_flush"), "flush",
                        exc_info=(Exception, Exception("flush"), None))
        await await_or_fail(self.flushed.wait(), what="flush the traceback writer")
        self.flushed.clear()
        return sum(message in entry.getMessage() for entry in self.caplog.records)


def _zeta_tasks() -> set[asyncio.Task[Any]]:
    tasks = set()
    for task in asyncio.all_tasks():
        code = getattr(task.get_coro(), "cr_code", None)
        if code is not None and code.co_filename.startswith(_ZETA):
            tasks.add(task)
    return tasks


async def close_during_request(root: Root, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """R1: a request handler is parked in its runtime call when close starts."""
    entered = asyncio.Event()

    async def held_create(*args: Any, **kwargs: Any) -> None:
        entered.set()
        await await_or_fail(asyncio.Event().wait(), timeout=30, what="only close's cancel ends it")

    # test-contract: seam park the new_session handler inside its runtime call.
    monkeypatch.setattr(ServerRuntime, "create_session", held_create)
    payload = {"jsonrpc": "2.0", "id": 4, "method": "new_session", "params": {}}
    root.writer.write(json.dumps(payload).encode() + b"\n")
    await await_or_fail(entered.wait(), what="handler parked")
    await await_or_fail(root.server.close(), what="root close")
    tail = await await_or_fail(root.reader.read(), what="read to EOF")
    replies = [json.loads(line) for line in tail.splitlines() if line.strip()]
    handled = [reply for reply in replies if reply.get("id") == 4]
    return {"parked reply": "error" if handled and "error" in handled[-1] else "eof",
            "runtime closes": len(root.runtime_closes)}


async def _publisher(root: Root, monkeypatch: pytest.MonkeyPatch, fail: bool) -> dict[str, object]:
    """R2: close waits, unbounded, for an approval publisher held on its history write."""
    record = root.server.controllers.attached()
    release, started = asyncio.Event(), asyncio.Event()
    error = OSError("history write failed")

    async def held_write(*args: Any, **kwargs: Any) -> None:
        started.set()
        await await_or_fail(release.wait(), timeout=30, what="release the history write")
        if fail:
            raise error

    # test-contract: seam the approval publisher's durable history write is held.
    monkeypatch.setattr(record.control, "_event", held_write)
    record.control._publish_background_event("child", StreamEvent(StreamEventType.TOOL_APPROVAL_START))
    await await_or_fail(started.wait(), what="publisher holds its write")
    (publisher,) = record.publishers
    retiring = asyncio.Event()
    retire = SessionController.retire_publishers

    async def observed_retire(self: SessionController) -> None:
        retiring.set()
        await retire(self)

    # test-contract: seam signal when close reaches the publisher join.
    monkeypatch.setattr(SessionController, "retire_publishers", observed_retire)
    closing = asyncio.create_task(root.server.close())
    await await_or_fail(retiring.wait(), what="close joins the publisher")
    for _ in range(3):
        await asyncio.sleep(0)
    held = not closing.done() and root.runtime_closes == []
    release.set()
    await await_or_fail(closing, what="root close")
    return {"close waited": held, "publisher done first": root.runtime_closes == ["after publisher"],
            "publisher logs": await root.logs("approval event publisher failed"),
            "runtime closes": len(root.runtime_closes), "publisher": publisher.done()}


async def publisher_settles(root: Root, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    return await _publisher(root, monkeypatch, fail=False)


async def publisher_fails(root: Root, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    return await _publisher(root, monkeypatch, fail=True)


async def mcp_retirement(root: Root, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """R3: root close joins the stdio retirement: client closed once, child reaped."""
    loop = root.server.controllers.attached().runtime.loop
    await await_or_fail(loop.ensure_mcp_servers(), what="mount the stdio server")
    client = loop._mcp_mount._actors["fake"]._client
    assert isinstance(client, StdioMCPClient)
    process = client._process
    closes: list[StdioMCPClient] = []
    close = StdioMCPClient.close

    async def counted(self: StdioMCPClient) -> None:
        closes.append(self)
        await close(self)

    # test-contract: seam count every client close the root close reaches.
    monkeypatch.setattr(StdioMCPClient, "close", counted)
    calling = asyncio.create_task(client.call_tool("echo", {}, AbortSignal()))
    async with asyncio.timeout(10):
        # test-contract: seam the pending call has no public signal.
        while not client._pending:
            await asyncio.sleep(0)
    await await_or_fail(root.server.close(), what="root close")
    result = await await_or_fail(calling, what="pending call settles")
    return {"client closes": closes.count(client), "retired": client._close_task.done(),
            "reaped": process is not None and process.returncode is not None,
            "call": "error" if result["isError"] else "ok", "runtime closes": len(root.runtime_closes)}


async def refresh_publish(root: Root, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """R4: close seals home admission first and returns only after the rotated token is durable."""
    homes = root.server._account_homes
    assert isinstance(homes, AccountHomes)
    path = root.server.home / "account" / "home"
    path.parent.mkdir(mode=0o700)
    await asyncio.to_thread(initialize_storage_home, path)
    home = Home(path, homes, await asyncio.to_thread(homes.open, path), asyncio.get_running_loop())
    await asyncio.to_thread(home.adapter().save, OAuthTokens("old-access", "old-refresh", 1))
    closes = []
    real_close = AccountHomes._close
    real_stop = AccountHomes.begin_stop
    admission_closed = asyncio.Event()
    joining, joined_receipts = asyncio.Event(), asyncio.Event()

    def observed_stop(self, **kwargs):
        snapshot = real_stop(self, **kwargs)
        admission_closed.set()
        return snapshot

    async def counted(self, snapshot):
        closes.append(self)
        joining.set()
        await real_close(self, snapshot)
        joined_receipts.set()

    # test-contract: seam observe the root's admission transition and receipt join.
    monkeypatch.setattr(AccountHomes, "begin_stop", observed_stop)
    monkeypatch.setattr(AccountHomes, "_close", counted)
    try:
        refresh = asyncio.create_task(own_client(home))
        await home.next_exchange()
        closing = asyncio.create_task(root.server.close())
        await await_or_fail(admission_closed.wait(), what="home admission is closed")
        # a waiter that arrives during close joins the refresh already in flight
        joined = asyncio.create_task(own_client(home))
        try:
            await asyncio.to_thread(homes.open, root.server.home / "account" / "other")
            opened = "opened"
        except AccountError as exc:
            opened = str(exc)
        await await_or_fail(joining.wait(), what="close reaches the receipt join")
        # the refresh is gated off-loop, so only the receipt join keeps the drain pending
        await asyncio.to_thread(lambda: None)
        held = not joined_receipts.is_set() and not closing.done()
        home.allow()
        await await_or_fail(closing, what="root close")
        durable = await home.durable()
        late = await outcome(asyncio.create_task(own_client(home, force=True)))
    finally:
        home.allow(2)
    return {"open during close": opened, "close waited": held, "refresh": await outcome(refresh),
            "joined": await outcome(joined), "refresh after close": late,
            "durable": durable, "home closes": len(closes),
            "runtime closes": len(root.runtime_closes)}


async def cancelled_only_waiter(root: Root, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """R5: the only waiter is cancelled; the failure is still reported once, after drain."""
    root.failing.set()
    closing = asyncio.create_task(root.server.close())
    await await_or_fail(root.closing.wait(), what="nested close entered")
    closing.cancel()
    root.release.set()
    try:
        await await_or_fail(closing, what="cancelled waiter")
        waiter = "returned"
    except asyncio.CancelledError:
        waiter = "cancelled"
    return {"waiter": waiter, "close logs": await root.logs(CLOSE_FAILED),
            "runtime closes": len(root.runtime_closes)}


async def repeated_waiters(root: Root, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """R6: a cancelled and a live waiter; the live one owns the failure; later close is a no-op."""
    root.failing.set()
    cancelled = asyncio.create_task(root.server.close())
    await await_or_fail(root.closing.wait(), what="nested close entered")
    live = asyncio.create_task(root.server.close())
    await asyncio.sleep(0)
    cancelled.cancel()
    root.release.set()
    results = []
    for task in (cancelled, live):
        try:
            await await_or_fail(task, what="close waiter")
            results.append("returned")
        except asyncio.CancelledError:
            results.append("cancelled")
        except RuntimeError as exc:
            results.append(str(exc))
    await await_or_fail(root.server.close(), what="repeat close is a no-op")
    return {"waiters": tuple(results), "close logs": await root.logs(CLOSE_FAILED),
            "runtime closes": len(root.runtime_closes)}


ROWS = {
    "R1-close-during-request": (close_during_request, {"parked reply": "eof", "runtime closes": 1}),
    "R2-publisher-settles": (publisher_settles, {
        "close waited": True, "publisher done first": True, "publisher logs": 0,
        "runtime closes": 1, "publisher": True}),
    "R2-publisher-fails": (publisher_fails, {
        "close waited": True, "publisher done first": True, "publisher logs": 1,
        "runtime closes": 1, "publisher": True}),
    "R3-mcp-retirement": (mcp_retirement, {
        "client closes": 1, "retired": True, "reaped": True, "call": "error", "runtime closes": 1}),
    "R4-refresh-publish": (refresh_publish, {
        "open during close": "account home is closing", "close waited": True,
        "refresh": "new-access-1", "joined": "new-access-1",
        "refresh after close": "account home is closing", "durable": "new-refresh-1", "home closes": 1, "runtime closes": 1}),
    "R5-cancelled-only-waiter": (cancelled_only_waiter, {
        "waiter": "cancelled", "close logs": 1, "runtime closes": 1}),
    "R6-repeated-waiters": (repeated_waiters, {
        "waiters": ("cancelled", "runtime close failed"), "close logs": 0, "runtime closes": 1}),
}


@pytest.mark.parametrize("row", ROWS, ids=list(ROWS))
@pytest.mark.asyncio
async def test_root_close_joins_nested_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, row: str
) -> None:
    scenario, expected = ROWS[row]
    monkeypatch.setenv("WIKI_AGENT_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "mcp.json").write_text(json.dumps({"servers": {"fake": {
        "transport": "stdio", "command": sys.executable, "args": ["-u", "-c", MCP_SERVER],
    }}}))
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=short_socket_path(tmp_path),
        backend_factory=lambda *_: (FakeBackend([]), "offline"),
    )
    for name in (*_LOGGERS, "tests.root_close_flush"):
        caplog.set_level(logging.ERROR, logger=name)
    loop = asyncio.get_running_loop()
    flushed = asyncio.Event()

    def observe(entry: logging.LogRecord) -> bool:
        if entry.name == "tests.root_close_flush":
            loop.call_soon_threadsafe(flushed.set)
        return True

    caplog.handler.addFilter(observe)
    reader, writer = await _connect(server)
    root = Root(server, writer, reader, caplog, flushed)
    try:
        await _request(reader, writer, 1, "hello", {"protocol_version": "1.0"})
        await _request(reader, writer, 2, "new_session", {"provider": "codex"})
        record = server.controllers.attached()
        runtime_close = record.runtime.close

        async def observed_close() -> None:
            root.closing.set()
            publishers_done = all(task.done() for task in record.publishers)
            root.runtime_closes.append("after publisher" if publishers_done else "before publisher")
            if root.failing.is_set():
                await await_or_fail(root.release.wait(), what="release the nested close")
            await runtime_close()
            if root.failing.is_set():
                raise RuntimeError("runtime close failed")

        # test-contract: seam count and optionally fail the one nested runtime close.
        monkeypatch.setattr(record.runtime, "close", observed_close)
        freeze = server.controllers.freeze

        def observed_freeze() -> None:
            root.frozen = _zeta_tasks() - {asyncio.current_task()}
            freeze()

        # test-contract: seam snapshot every task admitted before the freeze.
        monkeypatch.setattr(server.controllers, "freeze", observed_freeze)
        drain = TaskOwner.drain

        async def observed_drain(self: TaskOwner, timeout: float) -> None:
            await drain(self, timeout)
            root.abandoned.update(self.tasks)

        # test-contract: seam name the one known exclusion below.
        monkeypatch.setattr(TaskOwner, "drain", observed_drain)
        observed = await scenario(root, monkeypatch)
        assert server._close_task is not None and server._close_task.done()
        # Excluded: TaskOwner.drain leaves stuck settlement tasks pending after its documented
        # bound (APPROVAL_SETTLEMENT_CLOSE_TIMEOUT); follow-up: hwang2409/zeta#1766.
        pending = {task for task in root.frozen - root.abandoned if not task.done()}
        assert root.frozen, "close never froze its owners"
        assert pending == set(), "a task admitted before the freeze outlived root close"
    finally:
        caplog.handler.removeFilter(observe)
        root.release.set()
        writer.close()
        with contextlib.suppress(BaseException):
            await await_or_fail(server.close(), what="dispose server")
    assert observed == expected


# Nested close owners on the same CloseOnce rule: a factory, its close body seam, its report.
NESTED = {
    "account-homes": (AccountHomes, AccountHomes, "_close", "account homes close failed"),
    "web-clients": (SessionWebClients, SessionWebClients, "_close_clients", "web clients close failed"),
    "mcp-stdio-client": (
        lambda: StdioMCPClient(MCPServerConfig("nested", "stdio", sys.executable, ("-c", ""))),
        StdioMCPClient, "_dispose_client", "MCP stdio client close failed",
    ),
    "mcp-mount": (lambda: MCPMount(()), mcp_mount, "_close_actors", "MCP mount close failed"),
}
# Waiters at the close failure: every one cancelled (nobody else reports it), or one live.
WAITERS = {"all-cancelled": (["cancelled", "cancelled"], 1), "one-live": (["cancelled", "raised"], 0)}


@pytest.mark.parametrize("waiters", WAITERS, ids=list(WAITERS))
@pytest.mark.parametrize("row", NESTED, ids=list(NESTED))
@pytest.mark.asyncio
async def test_nested_close_reports_a_failure_no_waiter_received_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, row: str, waiters: str
) -> None:
    factory, target, body, message = NESTED[row]
    expected_outcomes, expected_reports = WAITERS[waiters]
    entered, release = asyncio.Event(), asyncio.Event()
    error = RuntimeError("nested close failed")
    loop = asyncio.get_running_loop()
    unretrieved: list[dict[str, Any]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unretrieved.append(context))

    async def failing(*_args: object) -> None:
        entered.set()
        await await_or_fail(release.wait(), what="release the failing close body")
        raise error

    async def outcome(task: asyncio.Task[None]) -> str:
        try:
            await await_or_fail(task, what="close waiter")
        except asyncio.CancelledError:
            return "cancelled"
        except RuntimeError as exc:
            assert exc is error
            return "raised"
        return "returned"

    # test-contract: seam fail the owner's close body while the waiters wait.
    monkeypatch.setattr(target, body, failing)
    caplog.set_level(logging.ERROR)
    try:
        owner = factory()
        tasks = [asyncio.create_task(owner.close()) for _ in range(2)]
        await await_or_fail(entered.wait(), what="close body entered")
        closer = owner._close_task
        assert closer is not None
        cancelled = tasks if waiters == "all-cancelled" else tasks[:1]
        for task in cancelled:
            task.cancel()
        outcomes = [await outcome(task) for task in cancelled]
        release.set()
        outcomes += [await outcome(task) for task in tasks[len(cancelled):]]
        async with asyncio.timeout(10):
            # test-contract: seam nobody may wait, so the close has no public end signal.
            while not closer.done():
                await asyncio.sleep(0)
        await asyncio.sleep(0)  # the task's done callbacks run before this resumes
        del closer, owner, tasks
        gc.collect()
    finally:
        loop.set_exception_handler(previous_handler)
    reports = [r.getMessage() for r in caplog.records if r.exc_info and r.exc_info[1] is error]
    assert (outcomes, reports) == (expected_outcomes, [message] * expected_reports)
    assert unretrieved == [], "a close failure reached no owner (never retrieved)"


@pytest.mark.asyncio
async def test_settlement_drain_returns_after_cancelled_task_cleanup() -> None:
    owner = TaskOwner()
    started, cleaned = asyncio.Event(), []

    async def stuck() -> None:
        started.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 10)
        finally:
            cleaned.append("finally ran")

    task = owner.start("stuck", stuck(), "settlement")
    try:
        await await_or_fail(started.wait(), what="settlement task start")
        await asyncio.wait_for(owner.drain(0.05), 10)
        assert cleaned == ["finally ran"], "drain returned before the cancelled task cleaned up"
    finally:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)
