"""Behavior and surface tests for computer use slice 2b (ZETA-553): macOS executor and CLI."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
from collections.abc import Callable
from contextlib import suppress
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.support.server_client import frames_until_event, request
from tests.support.sockets import short_socket_path
from zeta.cli import computer as computer_cli
from zeta.cli.computer import (
    ComputerPaths,
    run_setup,
    run_start,
    run_status,
    run_stop,
)
from zeta.core.abort import AbortSignal
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.store import ConversationStore
from zeta.core.tool_dispatch import HALT_TEXT, ToolBatchOutcome, dispatch_tool_calls
from zeta.protocol.types import (
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolResult,
)
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import AgentCatalog
from zeta.tools.computer import macos as macos_mod
from zeta.tools.computer.macos import MacOSComputerExecutor
from zeta.tools.computer.scaling import ScreenGeometry, fit, to_local
from zeta.tools.registry import ToolRegistry
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")

_TARGET = "com.apple.TextEdit pid 4242 window 9001"
_STOPPED_MESSAGE = "computer use is stopped; run zeta computer start to resume"


def _png_b64(width: int = 1600, height: int = 1200) -> str:
    image = Image.new("RGB", (width, height), color=(18, 28, 42))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_plain(renderable: Any, width: int = 120) -> str:
    buffer = StringIO()
    Console(file=buffer, width=width, force_terminal=False, color_system=None).print(
        renderable
    )
    return buffer.getvalue()


class FakeHelperServer:
    """In-process unix-socket server speaking the ZetaComputer JSON-lines protocol."""

    def __init__(
        self,
        socket_path: Path,
        *,
        stop_path: Path,
        width: int = 1600,
        height: int = 1200,
        scale: float = 2.0,
        origin: tuple[float, float] = (320.0, 180.0),
        target: str = _TARGET,
    ) -> None:
        self.socket_path = socket_path
        self.stop_path = stop_path
        self.width = width
        self.height = height
        self.scale = scale
        self.origin = origin
        self.target = target
        self._png_b64 = _png_b64(width, height)

        self._server: asyncio.AbstractServer | None = None
        self._connections = 0
        self.connection_count = 0
        self.active_lease: tuple[int, str] | None = None
        self.requests: list[tuple[int, dict[str, Any]]] = []
        self.release_count = 0
        self.pointer: tuple[float, float] = (400.0, 300.0)
        self.accessibility = True
        self.screen_recording = True

        self.fail_next: dict[str, tuple[str, str, bool]] = {}
        self.drop_on_op: set[str] = set()
        self.block_ops: set[str] = set()
        self.op_started = asyncio.Event()
        self.disconnected = asyncio.Event()
        self.events_after_disconnect: list[dict[str, Any]] = []
        self._in_flight: tuple[int, asyncio.Future[tuple[str, str, bool]]] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._client_writers: set[asyncio.StreamWriter] = set()
        self._disconnected_conn_ids: set[int] = set()

    async def start(self) -> None:
        self.socket_path.unlink(missing_ok=True)
        self._server = await asyncio.start_unix_server(
            self._handle_client, path=str(self.socket_path)
        )

    async def stop(self) -> None:
        for writer in list(self._client_writers):
            with suppress(Exception):
                writer.close()
        if self._server is not None:
            self._server.close()
            with suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.wait_for(
                asyncio.gather(*self._tasks, return_exceptions=True), hang_guard()
            )
        self._tasks.clear()
        self.socket_path.unlink(missing_ok=True)

    def _is_stopped(self) -> bool:
        return self.stop_path.exists()

    async def _send(self, writer: asyncio.StreamWriter, reply: dict[str, Any]) -> None:
        if writer.is_closing():
            return
        raw = (json.dumps(reply, separators=(",", ":")) + "\n").encode("utf-8")
        # test-contract: transport fake computer helper unix socket
        writer.write(raw)
        with suppress(OSError):
            await writer.drain()

    def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._connections += 1
        conn_id = self._connections
        self.connection_count += 1
        self._client_writers.add(writer)
        task = asyncio.create_task(self._serve_connection(conn_id, reader, writer))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _serve_connection(
        self, conn_id: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        in_flight_tasks: set[asyncio.Task[None]] = set()
        try:
            while True:
                # test-contract: transport fake computer helper unix socket
                line = await reader.readline()
                if not line:
                    break
                req = json.loads(line.decode("utf-8"))
                self.requests.append((conn_id, req))
                op = req.get("op", "")
                if op in {"status", "stop", "start", "release_all"}:
                    reply = self._always_served(req)
                    await self._send(writer, reply)
                else:
                    op_task = asyncio.create_task(
                        self._run_lease_op(conn_id, req, writer)
                    )
                    in_flight_tasks.add(op_task)
                    op_task.add_done_callback(in_flight_tasks.discard)
        except (OSError, ValueError):
            pass
        finally:
            self._disconnected_conn_ids.add(conn_id)
            if self.active_lease is not None and self.active_lease[0] == conn_id:
                self.active_lease = None
            if self._in_flight is not None and self._in_flight[0] == conn_id:
                fut = self._in_flight[1]
                if not fut.done():
                    fut.set_result(("aborted", "the connection closed", False))
            self.disconnected.set()
            for task in list(in_flight_tasks):
                task.cancel()
            if in_flight_tasks:
                await asyncio.wait_for(
                    asyncio.gather(*in_flight_tasks, return_exceptions=True),
                    hang_guard(),
                )
            self._client_writers.discard(writer)
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    def _always_served(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        op = req["op"]
        if op == "status":
            lease = (
                {"id": "lease-1", "session_id": self.active_lease[1]}
                if self.active_lease is not None
                else None
            )
            return {
                "id": req_id,
                "ok": True,
                "stopped": self._is_stopped(),
                "lease": lease,
                "busy": self._in_flight is not None,
                "locked": False,
                "secure_input": None,
                "accessibility": self.accessibility,
                "screen_recording": self.screen_recording,
            }
        if op == "stop":
            self.stop_path.parent.mkdir(parents=True, exist_ok=True)
            self.stop_path.write_bytes(b"")
            self.release_count += 1
            if self._in_flight is not None and not self._in_flight[1].done():
                self._in_flight[1].set_result(("killed", _STOPPED_MESSAGE, True))
            return {"id": req_id, "ok": True}
        if op == "start":
            self.stop_path.unlink(missing_ok=True)
            return {"id": req_id, "ok": True}
        if op == "release_all":
            self.release_count += 1
            if "release_all" in self.fail_next:
                kind, msg, completed = self.fail_next.pop("release_all")
                return {
                    "id": req_id,
                    "ok": False,
                    "kind": kind,
                    "message": msg,
                    "completed": completed,
                }
            if self._in_flight is not None and not self._in_flight[1].done():
                self._in_flight[1].set_result(("aborted", "aborted", False))
            return {"id": req_id, "ok": True}
        return {"id": req_id, "ok": False, "kind": "bad_request", "message": "unknown"}

    async def _run_lease_op(
        self, conn_id: int, req: dict[str, Any], writer: asyncio.StreamWriter
    ) -> None:
        req_id = req.get("id")
        op = req["op"]
        if op in self.drop_on_op:
            self.drop_on_op.discard(op)
            writer.close()
            return
        if op == "open_lease":
            if "open_lease" in self.fail_next:
                kind, msg, completed = self.fail_next.pop("open_lease")
                await self._send(
                    writer,
                    {
                        "id": req_id,
                        "ok": False,
                        "kind": kind,
                        "message": msg,
                        "completed": completed,
                    },
                )
                return
            if self.active_lease is not None and self.active_lease[0] != conn_id:
                await self._send(
                    writer,
                    {
                        "id": req_id,
                        "ok": False,
                        "kind": "not_allowed",
                        "message": f"busy (lease held by {self.active_lease[1]})",
                        "completed": False,
                    },
                )
                return
            self.active_lease = (conn_id, str(req.get("session_id", "")))
            await self._send(writer, {"id": req_id, "ok": True, "lease_id": "lease-1"})
            return
        if op == "close_lease":
            if self.active_lease is not None and self.active_lease[0] == conn_id:
                self.active_lease = None
            await self._send(writer, {"id": req_id, "ok": True})
            return
        if self.active_lease is None or self.active_lease[0] != conn_id:
            await self._send(
                writer,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": "not_allowed",
                    "message": "no lease; open one first",
                    "completed": False,
                },
            )
            return
        if op in self.block_ops:
            self.block_ops.discard(op)
            cancel_fut: asyncio.Future[tuple[str, str, bool]] = (
                asyncio.get_running_loop().create_future()
            )
            self._in_flight = (conn_id, cancel_fut)
            self.op_started.set()
            try:
                kind, msg, completed = await asyncio.wait_for(cancel_fut, hang_guard())
            finally:
                self._in_flight = None
            if conn_id in self._disconnected_conn_ids:
                return
            await self._send(
                writer,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": kind,
                    "message": msg,
                    "completed": completed,
                },
            )
            return
        if self._is_stopped():
            await self._send(
                writer,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": "killed",
                    "message": _STOPPED_MESSAGE,
                    "completed": False,
                },
            )
            return
        if op in self.fail_next:
            kind, msg, completed = self.fail_next.pop(op)
            await self._send(
                writer,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": kind,
                    "message": msg,
                    "completed": completed,
                },
            )
            return
        if conn_id in self._disconnected_conn_ids:
            self.events_after_disconnect.append(req)
            return
        if op == "capture":
            await self._send(
                writer,
                {
                    "id": req_id,
                    "ok": True,
                    "png_base64": self._png_b64,
                    "width": self.width,
                    "height": self.height,
                    "scale": self.scale,
                    "origin_x": self.origin[0],
                    "origin_y": self.origin[1],
                    "size": [self.width / self.scale, self.height / self.scale],
                    "target": self.target,
                    "title": "Untitled",
                },
            )
            return
        if op == "cursor_position":
            await self._send(
                writer,
                {
                    "id": req_id,
                    "ok": True,
                    "target": self.target,
                    "x": self.pointer[0],
                    "y": self.pointer[1],
                },
            )
            return
        if op == "pointer":
            if "x" in req and "y" in req:
                self.pointer = (float(req["x"]), float(req["y"]))
            elif req.get("action") == "drag" and req.get("path"):
                last = req["path"][-1]
                self.pointer = (float(last[0]), float(last[1]))
            await self._send(writer, {"id": req_id, "ok": True, "effect": "OK"})
            return
        if op in {"scroll", "type", "key", "hold_key"}:
            if op == "scroll" and "x" in req and "y" in req:
                self.pointer = (float(req["x"]), float(req["y"]))
            await self._send(writer, {"id": req_id, "ok": True, "effect": "OK"})
            return
        await self._send(
            writer,
            {
                "id": req_id,
                "ok": False,
                "kind": "bad_request",
                "message": f"unknown op: {op}",
                "completed": False,
            },
        )


def _registry(tmp_path: Path, executor: MacOSComputerExecutor) -> ToolRegistry:
    return ToolRegistry(
        tmp_path,
        approval_policy=ApprovalPolicy(default=ApprovalDecision.ALLOW),
        skill_catalog=SkillCatalog.empty(),
        agent_catalog=AgentCatalog.empty(),
        inbox_enabled=False,
        code_mode_enabled=False,
        computer_executor=executor,
    )


def _loop(
    tmp_path: Path, executor: MacOSComputerExecutor
) -> tuple[AgentLoop, ConversationStore]:
    store = ConversationStore(tmp_path / "session", cwd=tmp_path)
    loop = AgentLoop(
        FakeBackend([]),
        store,
        registry=_registry(tmp_path, executor),
        skill_catalog=SkillCatalog.empty(),
    )
    return loop, store


async def _dispatch_batch(loop: AgentLoop, calls: list[ToolCall]) -> list[ToolResult]:
    from zeta.agent.tool_results import validated_tool_result

    batch = ToolBatchOutcome(loop, calls, validated_tool_result)
    return [
        event.tool_result
        async for event in dispatch_tool_calls(batch)
        if event.type is StreamEventType.TOOL_EXECUTION_END
        and event.tool_result is not None
    ]


# 1. Each helper failure kind -> "<kind>: message" (+ completed suffix) + batch halt, plus busy lease.
@pytest.mark.asyncio
async def test_each_failure_kind_formats_message_and_halts_batch(
    tmp_path: Path,
) -> None:
    sock = short_socket_path(tmp_path, "cu-kinds")
    helper = FakeHelperServer(sock, stop_path=tmp_path / "stopped")
    await helper.start()
    executor = MacOSComputerExecutor(socket_path=sock, session_id="sess-kinds")
    loop, store = _loop(tmp_path, executor)
    try:
        # Establish geometry once with a screenshot.
        [shot] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("shot-0", "computer", {"action": "screenshot"})]
            ),
            what="initial screenshot",
        )
        assert shot.is_error is False

        all_kinds = (
            "needs_foreground",
            "unsupported",
            "not_allowed",
            "hard_denied",
            "killed",
            "locked",
            "secure_input",
            "not_permitted",
            "stale",
            "bad_request",
            "internal",
            "aborted",
        )
        for kind in all_kinds:
            before_count = len(helper.requests)
            helper.fail_next["pointer"] = (kind, f"reason for {kind}", False)
            results = await await_or_fail(
                _dispatch_batch(
                    loop,
                    [
                        ToolCall(
                            f"c-{kind}",
                            "computer",
                            {"action": "left_click", "coordinate": [10, 20]},
                        ),
                        ToolCall(
                            f"after-{kind}",
                            "computer",
                            {"action": "type", "text": "must not run"},
                        ),
                    ],
                ),
                what=f"dispatch {kind}",
            )
            assert results[0].is_error is True
            assert results[0].content == f"{kind}: reason for {kind}"
            assert results[1].is_error is True
            assert results[1].content == HALT_TEXT
            # Only the single failing pointer op reached the helper; the halted call did not.
            assert [r[1]["op"] for r in helper.requests[before_count:]] == ["pointer"]

        # completed=True appends "; the action was performed"; unknown kind maps to internal.
        helper.fail_next["type"] = ("needs_foreground", "key window lost", True)
        [partial] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("c-partial", "computer", {"action": "type", "text": "hi"})]
            ),
            what="partial failure",
        )
        assert partial.is_error is True
        assert (
            partial.content
            == "needs_foreground: key window lost; the action was performed"
        )

        helper.fail_next["type"] = ("unexpected_future_kind", "boom", False)
        [mapped] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("c-unk", "computer", {"action": "type", "text": "hi"})]
            ),
            what="unknown kind mapping",
        )
        assert mapped.is_error is True
        assert mapped.content == "internal: boom"

        # A second executor sees not_allowed: busy because sess-kinds holds the lease.
        second = MacOSComputerExecutor(socket_path=sock, session_id="sess-other")
        loop2, store2 = _loop(tmp_path / "other", second)
        try:
            [busy] = await await_or_fail(
                _dispatch_batch(
                    loop2, [ToolCall("c-busy", "computer", {"action": "screenshot"})]
                ),
                what="busy lease",
            )
            assert busy.is_error is True
            assert busy.content == "not_allowed: busy (lease held by sess-kinds)"
        finally:
            await loop2.close()
            store2.close()
    finally:
        await loop.close()
        store.close()
        await helper.stop()


# 2. Stop during an in-flight op -> killed + batch halt; start resumes; CLI status/start/setup.
@pytest.mark.asyncio
async def test_stop_during_op_start_resumes_and_cli_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sock = short_socket_path(tmp_path, "cu-stop")
    stop_path = tmp_path / "state" / "stopped"
    paths = ComputerPaths(
        state_dir=tmp_path / "state",
        socket_path=sock,
        stop_path=stop_path,
        app_path=tmp_path / "ZetaComputer.app",
        launch_agent_path=tmp_path / "dev.zeta.computer-helper.plist",
    )
    helper = FakeHelperServer(sock, stop_path=stop_path)
    await helper.start()
    executor = MacOSComputerExecutor(socket_path=sock, session_id="sess-stop")
    loop, store = _loop(tmp_path, executor)
    try:
        [shot] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("s1", "computer", {"action": "screenshot"})]
            ),
            what="initial screenshot",
        )
        assert shot.is_error is False

        # CLI status uses preflight checks only (no prompts) and prints both text and JSON.
        assert await asyncio.to_thread(run_status, paths=paths) == 0
        status_line = capsys.readouterr().out.strip()
        assert "helper=running" in status_line
        assert "accessibility=granted" in status_line
        assert "screen_recording=granted" in status_line
        assert "stopped=no" in status_line

        assert await asyncio.to_thread(run_status, as_json=True, paths=paths) == 0
        status_json = json.loads(capsys.readouterr().out)
        assert status_json["running"] is True and status_json["stopped"] is False

        # Block a hold_key op in flight, then invoke `zeta computer stop`.
        helper.block_ops.add("hold_key")
        batch_task = asyncio.create_task(
            _dispatch_batch(
                loop,
                [
                    ToolCall(
                        "hk-1",
                        "computer",
                        {"action": "hold_key", "text": "a", "duration": 5},
                    ),
                    ToolCall("after-stop", "computer", {"action": "type", "text": "no"}),
                ],
            )
        )
        await await_or_fail(helper.op_started.wait(), what="hold_key started")
        assert await asyncio.to_thread(run_stop, paths=paths) == 0
        capsys.readouterr()

        results = await await_or_fail(batch_task, what="stopped batch")
        assert stop_path.exists()
        assert results[0].is_error is True
        assert results[0].content.startswith("killed:")
        assert results[1].is_error is True and results[1].content == HALT_TEXT

        # Further ops stay killed while stopped.
        [still_stopped] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("t-stopped", "computer", {"action": "type", "text": "x"})]
            ),
            what="call while stopped",
        )
        assert still_stopped.is_error is True
        assert still_stopped.content.startswith("killed:")

        # `zeta computer start` clears the stop file and resumes actions.
        assert await asyncio.to_thread(run_start, paths=paths) == 0
        capsys.readouterr()
        assert not stop_path.exists()
        [resumed] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("t-ok", "computer", {"action": "type", "text": "ok"})]
            ),
            what="call after start",
        )
        assert resumed.is_error is False and resumed.content == "OK"
    finally:
        await loop.close()
        store.close()
        await helper.stop()

    # Status reports not_running without prompting when the helper socket is gone.
    assert await asyncio.to_thread(run_status, paths=paths) == 1
    assert "helper=not_running" in capsys.readouterr().out

    # On darwin, `run_start` kickstarts a down helper and reports not_running if it stays down.
    monkeypatch.setattr(computer_cli.sys, "platform", "darwin")
    expected_service = f"gui/{os.getuid()}/dev.zeta.computer-helper"
    cmds: list[list[str]] = []

    def _noop_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    assert (
        await asyncio.to_thread(
            run_start,
            paths=paths,
            runner=_noop_runner,
            timeout=0.15,
            poll_interval=0.02,
        )
        == 1
    )
    assert "helper=not_running" in capsys.readouterr().out
    assert cmds == [["launchctl", "kickstart", expected_service]]

    # When kickstart brings the helper back asynchronously after returning,
    # `run_start` retries until it replies and succeeds. The helper comes up only
    # after a stand-in listener has dropped one post-kickstart query, so a single
    # query after kickstart would fail.
    running_loop = asyncio.get_running_loop()
    restarted = FakeHelperServer(sock, stop_path=stop_path)
    cmds.clear()
    delayed_futures: list[Any] = []
    query_dropped = asyncio.Event()

    async def _drop_connection(
        _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        writer.close()
        query_dropped.set()

    async def _delayed_start() -> None:
        sock.unlink(missing_ok=True)
        refuser = await asyncio.start_unix_server(_drop_connection, path=str(sock))
        try:
            await await_or_fail(query_dropped.wait(), what="post-kickstart query")
        finally:
            refuser.close()
            await await_or_fail(refuser.wait_closed(), what="refuser closed")
        await restarted.start()

    def _kickstart_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        if cmd[:2] == ["launchctl", "kickstart"]:
            delayed_futures.append(
                asyncio.run_coroutine_threadsafe(_delayed_start(), running_loop)
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    try:
        assert (
            await asyncio.to_thread(
                run_start,
                paths=paths,
                runner=_kickstart_runner,
                timeout=5.0,
                poll_interval=0.02,
            )
            == 0
        )
        assert capsys.readouterr().out.strip() == "started"
        assert cmds == [["launchctl", "kickstart", expected_service]]

        # `run_setup` launches ZetaComputer setup via LaunchServices, reads the result JSON,
        # kickstarts the serving helper, and runs status.
        paths.app_path.mkdir(parents=True, exist_ok=True)
        setup_cmds: list[list[str]] = []

        def _setup_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            setup_cmds.append(cmd)
            if cmd[0] == "open":
                result_idx = cmd.index("--result") + 1
                Path(cmd[result_idx]).write_text(
                    json.dumps(
                        {
                            "accessibility": True,
                            "screen_recording": True,
                            "capture_consent": "recorded",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
            return subprocess.CompletedProcess(cmd, 0, "", "")

        assert (
            await asyncio.to_thread(
                run_setup,
                paths=paths,
                runner=_setup_runner,
                timeout=2.0,
                poll_interval=0.01,
            )
            == 0
        )
        setup_out = capsys.readouterr().out
        assert '"capture_consent": "recorded"' in setup_out
        assert "helper=running" in setup_out
        assert setup_cmds[0][:8] == [
            "open",
            "-n",
            "-g",
            "-a",
            str(paths.app_path),
            "--args",
            "setup",
            "--result",
        ]
        assert setup_cmds[1] == ["launchctl", "kickstart", "-k", expected_service]

        # First-run incomplete result (false/false/"not_attempted") exits 1 and names
        # the missing items with instructions to re-run `zeta computer setup`.
        def _incomplete_setup_runner(
            cmd: list[str],
        ) -> subprocess.CompletedProcess[str]:
            if cmd[0] == "open":
                result_idx = cmd.index("--result") + 1
                Path(cmd[result_idx]).write_text(
                    json.dumps(
                        {
                            "accessibility": False,
                            "screen_recording": False,
                            "capture_consent": "not_attempted",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
            return subprocess.CompletedProcess(cmd, 0, "", "")

        assert (
            await asyncio.to_thread(
                run_setup,
                paths=paths,
                runner=_incomplete_setup_runner,
                timeout=2.0,
                poll_interval=0.01,
            )
            == 1
        )
        incomplete_cap = capsys.readouterr()
        assert "accessibility" in incomplete_cap.err
        assert "screen_recording" in incomplete_cap.err
        assert "capture_consent (not_attempted)" in incomplete_cap.err
        assert "then run `zeta computer setup` again" in incomplete_cap.err

        # `run_setup` times out cleanly if the helper never writes the result file.
        assert (
            await asyncio.to_thread(
                run_setup,
                paths=paths,
                runner=_noop_runner,
                timeout=0.02,
                poll_interval=0.01,
            )
            == 1
        )
        assert "timed out" in capsys.readouterr().err
    finally:
        for fut in delayed_futures:
            await await_or_fail(asyncio.wrap_future(fut), what="delayed helper start")
        await restarted.stop()


# 3. Socket loss mid-op and while disconnected -> internal + batch halt, then lazy reconnect.
@pytest.mark.asyncio
async def test_socket_loss_fails_batch_and_reconnects_lazily(tmp_path: Path) -> None:
    sock = short_socket_path(tmp_path, "cu-loss")
    helper = FakeHelperServer(sock, stop_path=tmp_path / "stopped")
    await helper.start()
    executor = MacOSComputerExecutor(socket_path=sock, session_id="sess-loss")
    loop, store = _loop(tmp_path, executor)
    try:
        [shot] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("s1", "computer", {"action": "screenshot"})]
            ),
            what="initial screenshot",
        )
        assert shot.is_error is False

        # Drop socket mid-op.
        helper.drop_on_op.add("pointer")
        results = await await_or_fail(
            _dispatch_batch(
                loop,
                [
                    ToolCall(
                        "c-drop",
                        "computer",
                        {"action": "left_click", "coordinate": [20, 30]},
                    ),
                    ToolCall("c-after", "computer", {"action": "type", "text": "nope"}),
                ],
            ),
            what="mid-op socket drop",
        )
        assert results[0].is_error is True
        assert results[0].content.startswith("internal:")
        assert results[1].is_error is True and results[1].content == HALT_TEXT

        # Stop server completely -> unavailable socket fails with internal.
        await helper.stop()
        [down] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("c-down", "computer", {"action": "screenshot"})]
            ),
            what="call with helper down",
        )
        assert down.is_error is True and down.content.startswith("internal:")

        # Restart helper -> lazy reconnect opens a fresh lease and succeeds.
        helper2 = FakeHelperServer(sock, stop_path=tmp_path / "stopped")
        await helper2.start()
        try:
            [recovered] = await await_or_fail(
                _dispatch_batch(
                    loop, [ToolCall("c-ok", "computer", {"action": "screenshot"})]
                ),
                what="lazy reconnect",
            )
            assert recovered.is_error is False
            assert helper2.connection_count == 1
        finally:
            await helper2.stop()
    finally:
        await loop.close()
        store.close()
        await helper.stop()


# 4. Abort -> connection close, no further events, lazy reopen; release_all & close ownership.
@pytest.mark.asyncio
async def test_abort_closes_connection_no_further_events_and_lifecycle(
    tmp_path: Path,
) -> None:
    sock = short_socket_path(tmp_path, "cu-abort")
    helper = FakeHelperServer(sock, stop_path=tmp_path / "stopped")
    await helper.start()
    executor = MacOSComputerExecutor(socket_path=sock, session_id="sess-abort")
    # Lazy: construction opens no socket connection.
    assert helper.connection_count == 0
    # release_all when idle does not connect and never raises.
    await executor.release_all()
    assert helper.connection_count == 0

    loop, store = _loop(tmp_path, executor)
    try:
        [shot] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("s1", "computer", {"action": "screenshot"})]
            ),
            what="initial screenshot",
        )
        assert shot.is_error is False
        assert helper.connection_count == 1

        # Block an op and abort via AbortSignal (the real runtime turn-abort path).
        from zeta.agent.tool_results import validated_tool_result

        helper.block_ops.add("type")
        abort_signal = AbortSignal()
        batch = ToolBatchOutcome(
            loop,
            [
                ToolCall("t-abort", "computer", {"action": "type", "text": "slow"}),
                ToolCall("t-never", "computer", {"action": "key", "text": "Return"}),
            ],
            validated_tool_result,
        )

        async def _run_abortable() -> list[ToolResult]:
            out: list[ToolResult] = []
            async for event in dispatch_tool_calls(batch, abort_signal=abort_signal):
                if (
                    event.type is StreamEventType.TOOL_EXECUTION_END
                    and event.tool_result is not None
                ):
                    out.append(event.tool_result)
            return out

        abort_task = asyncio.create_task(_run_abortable())
        await await_or_fail(helper.op_started.wait(), what="blocked type op started")
        abort_signal.abort()
        abort_results = await await_or_fail(abort_task, what="aborted batch")
        assert abort_results[0].is_canceled is True

        await await_or_fail(helper.disconnected.wait(), what="helper saw socket close")
        assert helper.events_after_disconnect == []
        assert helper.active_lease is None
        assert not any(
            req.get("op") == "key" for _, req in helper.requests
        )

        # Next call reopens lazily on a new connection (connection_count == 2).
        [after] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("t-reopen", "computer", {"action": "type", "text": "hi"})]
            ),
            what="lazy reopen after abort",
        )
        assert after.is_error is False
        assert helper.connection_count == 2

        # release_all maps to helper op and swallows helper failures without raising.
        before_releases = helper.release_count
        await executor.release_all()
        assert helper.release_count == before_releases + 1
        helper.fail_next["release_all"] = ("internal", "ignored", False)
        await executor.release_all()
    finally:
        await loop.close()
        store.close()
        await helper.stop()


# 5. Points sent unchanged (non-zero fake origin never added) + monotonic request ids on one socket.
@pytest.mark.asyncio
async def test_points_sent_unchanged_with_nonzero_origin(tmp_path: Path) -> None:
    sock = short_socket_path(tmp_path, "cu-points")
    helper = FakeHelperServer(
        sock,
        stop_path=tmp_path / "stopped",
        width=1600,
        height=1200,
        scale=2.0,
        origin=(320.0, 180.0),
    )
    await helper.start()
    executor = MacOSComputerExecutor(socket_path=sock, session_id="sess-pts")
    loop, store = _loop(tmp_path, executor)
    try:
        [shot] = await await_or_fail(
            _dispatch_batch(
                loop, [ToolCall("s1", "computer", {"action": "screenshot"})]
            ),
            what="screenshot",
        )
        assert shot.is_error is False
        ret_w, ret_h = fit(1600, 1200)
        geom = ScreenGeometry(
            frame_width=1600,
            frame_height=1200,
            scale=2.0,
            image_width=ret_w,
            image_height=ret_h,
            target=_TARGET,
        )
        expected_click = to_local(geom, 620, 465)
        expected_drag_start = to_local(geom, 100, 120)
        expected_drag_end = to_local(geom, 500, 400)
        expected_move = to_local(geom, 250, 260)
        expected_scroll = to_local(geom, 300, 310)

        results = await await_or_fail(
            _dispatch_batch(
                loop,
                [
                    ToolCall(
                        "c1",
                        "computer",
                        {"action": "left_click", "coordinate": [620, 465], "text": "shift+cmd"},
                    ),
                    ToolCall(
                        "c2",
                        "computer",
                        {
                            "action": "left_click_drag",
                            "start_coordinate": [100, 120],
                            "coordinate": [500, 400],
                        },
                    ),
                    ToolCall(
                        "c3",
                        "computer",
                        {"action": "mouse_move", "coordinate": [250, 260]},
                    ),
                    ToolCall("c4", "computer", {"action": "left_mouse_down"}),
                    ToolCall("c5", "computer", {"action": "left_mouse_up"}),
                    ToolCall(
                        "c6",
                        "computer",
                        {
                            "action": "scroll",
                            "coordinate": [300, 310],
                            "scroll_direction": "down",
                            "scroll_amount": 4,
                        },
                    ),
                    ToolCall("c7", "computer", {"action": "cursor_position"}),
                    ToolCall("c8", "computer", {"action": "key", "text": "cmd+c", "repeat": 2}),
                ],
            ),
            what="pointer and scroll batch",
        )
        assert all(not r.is_error for r in results), [r.content for r in results]
        # Single persistent connection for the whole batch.
        assert helper.connection_count == 1
        req_ids = [int(req["id"]) for _, req in helper.requests]
        assert req_ids == list(range(1, len(req_ids) + 1))

        by_op = [req for _, req in helper.requests]
        click_req = next(
            r for r in by_op if r["op"] == "pointer" and r.get("action") == "click"
        )
        assert click_req["x"] == pytest.approx(expected_click[0])
        assert click_req["y"] == pytest.approx(expected_click[1])
        assert click_req["x"] < 800.0 and click_req["y"] < 600.0
        assert click_req["modifiers"] == ["shift", "cmd"]

        drag_req = next(
            r for r in by_op if r["op"] == "pointer" and r.get("action") == "drag"
        )
        assert drag_req["path"][0][0] == pytest.approx(expected_drag_start[0])
        assert drag_req["path"][0][1] == pytest.approx(expected_drag_start[1])
        assert drag_req["path"][1][0] == pytest.approx(expected_drag_end[0])
        assert drag_req["path"][1][1] == pytest.approx(expected_drag_end[1])

        move_req = next(
            r for r in by_op if r["op"] == "pointer" and r.get("action") == "move"
        )
        assert move_req["x"] == pytest.approx(expected_move[0])
        assert move_req["y"] == pytest.approx(expected_move[1])

        scroll_req = next(r for r in by_op if r["op"] == "scroll")
        assert scroll_req["x"] == pytest.approx(expected_scroll[0])
        assert scroll_req["y"] == pytest.approx(expected_scroll[1])
        assert (scroll_req["dx"], scroll_req["dy"]) == (0, -4)

        key_req = next(r for r in by_op if r["op"] == "key")
        assert key_req["key"] == "cmd+c" and key_req["repeat"] == 2
    finally:
        await loop.close()
        store.close()
        await helper.stop()


# 6. TUI + serve render tests through the real paths for not_allowed/hard_denied and killed.
@pytest.mark.asyncio
async def test_tui_and_serve_render_not_allowed_hard_denied_and_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real TUI render path via tui/render.py -> computer_tool_card.
    cases = [
        (
            "t-na",
            {"action": "screenshot"},
            "not_allowed: no target selected; use computer_target select",
        ),
        (
            "t-hd",
            {"action": "type", "text": "secret"},
            "hard_denied: the element is a secure text field",
        ),
        (
            "t-kill",
            {"action": "left_click", "coordinate": [12, 34]},
            f"killed: {_STOPPED_MESSAGE}",
        ),
    ]
    for call_id, args, error_text in cases:
        event = StreamEvent(
            StreamEventType.TOOL_EXECUTION_END,
            tool_call=ToolCall(call_id, "computer", args),
            tool_result=ToolResult(call_id, error_text, is_error=True),
        )
        rendered = render_event(event)
        assert not isinstance(rendered, Fold)
        plain = _render_plain(rendered)
        assert f"computer {args['action']}" in plain
        assert "· error" in plain
        assert error_text in plain

    # Real `zeta serve` TCP path with `[computer] executor = "macos"` talking to FakeHelperServer.
    monkeypatch.chdir(tmp_path)
    sock = short_socket_path(tmp_path, "cu-serve")
    stop_path = tmp_path / "stopped"
    helper = FakeHelperServer(sock, stop_path=stop_path)
    await helper.start()
    monkeypatch.setattr(macos_mod, "DEFAULT_SOCKET_PATH", sock)

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(
        '[retention]\ndays = 0\n\n[computer]\nexecutor = "macos"\n',
        encoding="utf-8",
    )
    backend = FakeBackend(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall("cu-na", "computer", {"action": "screenshot"}),
                ]
            ),
            ScriptedTurn([TextContent("not allowed observed")]),
            ScriptedTurn(
                tool_calls=[
                    ToolCall("cu-hd", "computer", {"action": "screenshot"}),
                ]
            ),
            ScriptedTurn([TextContent("hard denied observed")]),
            ScriptedTurn(
                tool_calls=[
                    ToolCall("cu-kill", "computer", {"action": "screenshot"}),
                ]
            ),
            ScriptedTurn([TextContent("killed observed")]),
        ]
    )
    server = ZetaServer(
        home=home,
        cwd=tmp_path,
        port=0,
        provider="claude",
        backend_factory=lambda _p, model, _h: (backend, model or "claude-opus-5-5"),
        approval_reconnect_grace=0,
    )
    await server.start()
    assert server.port is not None
    token = json.loads((home / "run" / f"serve.tcp.{server.port}.json").read_text())[
        "token"
    ]
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", server.port, limit=4 * 1024 * 1024
    )
    try:
        features = [
            "session_history_fidelity",
            "session_history_read_v1",
            "session_replay_seq",
        ]
        hello = await request(
            reader,
            writer,
            1,
            "hello",
            {"protocol_version": "1.2", "token": token, "features": features},
        )
        assert "result" in hello[-1]
        created = await request(
            reader,
            writer,
            2,
            "new_session",
            {"provider": "claude", "model": "claude-opus-5-5"},
        )
        session_id = created[-1]["result"]["session"]["session_id"]
        policy = server.controllers.attached().runtime.loop.tool_registry.approval_policy
        assert policy is not None
        policy.default = ApprovalDecision.ALLOW

        async def _send_and_tool_end(
            req_id: int, prompt: str, prepare: Callable[[], None]
        ) -> dict[str, Any]:
            prepare()
            await request(reader, writer, req_id, "send", {"text": prompt})
            frames = await frames_until_event(reader, "agent_end")
            [end] = [
                f["params"]
                for f in frames
                if f.get("params", {}).get("event") == "tool_end"
            ]
            return end["tool_result"]

        na_live = await _send_and_tool_end(
            3,
            "try not_allowed",
            lambda: helper.fail_next.__setitem__(
                "capture",
                ("not_allowed", "no target selected; use computer_target select", False),
            ),
        )
        assert na_live["is_error"] is True
        assert (
            na_live["content"]
            == "not_allowed: no target selected; use computer_target select"
        )

        hd_live = await _send_and_tool_end(
            4,
            "try hard_denied",
            lambda: helper.fail_next.__setitem__(
                "capture",
                ("hard_denied", "com.apple.Terminal is never allowed (terminal)", False),
            ),
        )
        assert hd_live["is_error"] is True
        assert (
            hd_live["content"]
            == "hard_denied: com.apple.Terminal is never allowed (terminal)"
        )

        kill_live = await _send_and_tool_end(
            5,
            "try killed",
            lambda: stop_path.write_bytes(b""),
        )
        assert kill_live["is_error"] is True
        assert kill_live["content"] == f"killed: {_STOPPED_MESSAGE}"

        # Read back persisted tool results via session_history_read.
        await request(
            reader,
            writer,
            6,
            "new_session",
            {"provider": "claude", "model": "claude-opus-5-5"},
        )
        history = await request(
            reader, writer, 7, "session_history_read", {"session_id": session_id}
        )
        stored = {
            row["tool_result"]["tool_call_id"]: row["tool_result"]
            for row in history[-1]["result"]["messages"]
            if row.get("role") == "tool_result" and row.get("tool_result")
        }
        assert stored["cu-na"]["is_error"] is True
        assert stored["cu-na"]["content"] == na_live["content"]
        assert stored["cu-hd"]["is_error"] is True
        assert stored["cu-hd"]["content"] == hd_live["content"]
        assert stored["cu-kill"]["is_error"] is True
        assert stored["cu-kill"]["content"] == kill_live["content"]
    finally:
        await close_serve(server, writer)
        await helper.stop()
