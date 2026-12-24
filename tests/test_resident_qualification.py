"""Integrated restart and host-qualification tests for ZETA-560 slice 5.

Exercises the real ``zeta resident run`` and ``zeta resident health`` CLI commands
against a disposable advanced home (resident development epoch), persistent loopback FakeRelay hub,
real subprocess crash/signal boundaries (``SIGKILL`` and ``SIGTERM``), live provider
credential recovery, UTC/token boundaries, and the >200 relay-outage rollover matrix.
"""

from __future__ import annotations

import asyncio
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail, hang_guard
from tests.test_resident_execution import (
    _ALLOW_INBOX_RELAY_TOML,
    _DAY_1,
    _DAY_2,
    _SENDER_ADDRESS,
    _SENDER_PROJECT,
    _SENDER_SESSION,
    _hex_id,
    _install_execution_receipts,
    _join_sender,
    _make_backend_builder,
    _MutableClock,
    _publish_relay_inbox_message,
    _read_inbox_snapshot,
    _ScriptedBackend,
    _sent_replies,
)
from tests.test_resident_lifecycle import (
    _create_resident_fixture_async,
    _enroll_relay,
    _RelayWire,
    _write_account,
)
from zeta.accounts import AccountCredentialLockTimeoutError
from zeta.core.session import SessionManager
from zeta.core.session_execution import execution_owner_state
from zeta.core.session_tree_budget import (
    RESIDENT_ASSIGNMENT_LIMIT,
    RelayEnvelope,
    SessionTreeBudget,
    render_resident_reply_body,
    resident_reply_id,
)
from zeta.core.session_tree_budget._resident import RESIDENT_TOKEN_LIMIT
from zeta.core.session_tree_budget.ledger import (
    RESIDENT_LIMITS,
    RESIDENT_WINDOW_POLICY,
    BudgetSource,
)
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import (
    ErrorInfo,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.providers.completion import CompletionControl
from zeta.relay.client import RelayClient, exchange_enrollment
from zeta.relay.credential import load_credential, save_credential
from zeta.resident import (
    EXIT_OK,
    EXIT_STORAGE_EPOCH,
    ResidentSession,
)
from zeta.resident._execution import terminal_reply_title
from zeta.resident.health import RESIDENT_HEALTH_SCHEMA
from zeta.storage_format import (
    FEATURE_EPOCHS,
    WRITER_EPOCH,
    StorageFeature,
    StorageFormatError,
    open_writer,
)

pytestmark = pytest.mark.platform

_FAKE_RELAY_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
_ZETA_BIN = str(Path(sys.executable).with_name("zeta"))


@pytest.fixture(autouse=True)
def _qualification_receipts():
    with pytest.MonkeyPatch.context() as patch:
        _install_execution_receipts(patch.setattr)
        yield


class _LoopbackRelayHub:
    """In-process loopback HTTP/1.1 adapter exposing one persistent ``FakeRelay`` to subprocesses."""

    def __init__(self) -> None:
        self.fake = FakeRelay(lambda: (datetime.now(UTC) - _FAKE_RELAY_EPOCH).total_seconds())
        self.send_status_codes: list[int] = []
        self.routes: list[str] = []
        self.outage_send = False
        self.server: asyncio.Server | None = None
        self.url = ""
        self._tasks: set[asyncio.Task[Any]] = set()
        self._reply_events: dict[str, asyncio.Event] = {}
        self._ack_events: dict[int, asyncio.Event] = {}

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self.server.sockets[0]
        port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

    async def close(self) -> None:
        for join in list(self.fake._joins.values()):
            if join.stream is not None:
                join.stream.close()
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await await_or_fail(
                asyncio.gather(*self._tasks, return_exceptions=True), what="relay client shutdown"
            )
        self._tasks.clear()

    def watch_reply(self, in_reply_to: str) -> asyncio.Event:
        event = self._reply_events.setdefault(in_reply_to, asyncio.Event())
        if any(
            msg.data.get("kind") == "reply" and msg.data.get("in_reply_to") == in_reply_to
            for msg in self.fake._messages.values()
        ):
            event.set()
        return event

    def watch_ack(self, message_id: str) -> asyncio.Event:
        message = self.fake._messages[message_id]
        event = self._ack_events.setdefault(message.cursor, asyncio.Event())
        if self.fake._acked.get(message.recipient, 0) >= message.cursor:
            event.set()
        return event

    def transport(self) -> httpx.MockTransport:
        async def _dispatch(request: httpx.Request) -> httpx.Response:
            return await self._dispatch_request(request)

        return httpx.MockTransport(_dispatch)

    async def _dispatch_request(self, request: httpx.Request) -> httpx.Response:
        route = request.url.path.rsplit("/", 1)[-1]
        self.routes.append(route)
        if self.outage_send and route == "send":
            return httpx.Response(503, json={"code": "relay_unavailable"})
        response = await self.fake.handle(request)
        if route == "send":
            self.send_status_codes.append(response.status_code)
            with suppress(ValueError):
                body = json.loads(request.content or b"{}")
                in_reply_to = body.get("in_reply_to")
                if isinstance(in_reply_to, str) and in_reply_to in self._reply_events:
                    self._reply_events[in_reply_to].set()
        elif route == "ack" and response.status_code == 200:
            event = self._ack_events.get(response.json()["acked_cursor"])
            if event is not None:
                event.set()
        return response

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            header_bytes = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.LimitOverrunError):
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()
            return
        finally:
            if task is not None:
                self._tasks.discard(task)

        if task is not None:
            self._tasks.add(task)
        try:
            head_text = header_bytes.decode("latin-1")
            lines = head_text.split("\r\n")
            method, target, _ = lines[0].split(" ", 2)
            headers: list[tuple[str, str]] = []
            content_length = 0
            for line in lines[1:]:
                if not line:
                    continue
                name, value = line.split(":", 1)
                value = value.strip()
                headers.append((name, value))
                if name.lower() == "content-length":
                    content_length = int(value)
            body = await reader.readexactly(content_length) if content_length else b""
            request = httpx.Request(method, f"{ORIGIN}{target}", headers=headers, content=body)
            response = await self._dispatch_request(request)
            if response.headers.get("content-type") == "text/event-stream":
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                try:
                    async for chunk in response.aiter_bytes():
                        if not chunk:
                            continue
                        writer.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        await writer.drain()
                    writer.write(b"0\r\n\r\n")
                    await writer.drain()
                except (ConnectionError, OSError, asyncio.CancelledError):
                    pass
                finally:
                    await response.aclose()
            else:
                payload = await response.aread()
                content_type = response.headers.get("content-type", "application/json")
                writer.write(
                    f"HTTP/1.1 {response.status_code} OK\r\n"
                    f"Content-Type: {content_type}\r\n"
                    f"Content-Length: {len(payload)}\r\n"
                    f"Connection: close\r\n\r\n".encode("ascii")
                    + payload
                )
                await writer.drain()
                await response.aclose()
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            if task is not None:
                self._tasks.discard(task)
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


def _write_subprocess_hook(hook_dir: Path) -> None:
    """Install a test-only sitecustomize hook for real ``zeta resident run`` subprocesses."""
    hook_dir.mkdir(parents=True, exist_ok=True)
    # test-contract: seam bridges real resident subprocesses to local FakeRelay and scripted backend.
    (hook_dir / "sitecustomize.py").write_text(
        """
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import httpx

_CFG_PATH = os.environ.get("ZETA_TEST_RESIDENT_CFG")
if _CFG_PATH:
    _CFG = json.loads(Path(_CFG_PATH).read_text(encoding="utf-8"))
    from zeta.protocol.types import (
        Message,
        MessageRole,
        StreamEvent,
        StreamEventType,
        TextContent,
        ToolCall,
        ToolUseContent,
    )
    from tests.test_resident_execution import _install_execution_receipts
    from zeta.resident.runtime import ResidentSession

    _install_execution_receipts(setattr)
    from zeta.runtime._async_close import CloseOutcome

    class _LoopbackTransport(httpx.AsyncBaseTransport):
        def __init__(self, base_url: str) -> None:
            self._base_url = base_url.rstrip("/")
            self._inner = httpx.AsyncHTTPTransport()

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.raw_path.decode("ascii")
            rewritten = httpx.Request(
                request.method,
                f"{self._base_url}{path}",
                headers=request.headers,
                content=request.content,
            )
            return await self._inner.handle_async_request(rewritten)

        async def aclose(self) -> None:
            await self._inner.aclose()

    class _FileClock:
        def __init__(self, clock_path: str) -> None:
            self._path = Path(clock_path)

        def utc_now(self) -> datetime:
            raw = self._path.read_text(encoding="utf-8").strip()
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)

    def _append_trace(entry: dict) -> None:
        trace_path = _CFG.get("trace_path")
        if not trace_path:
            return
        with open(trace_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\\n")
            fh.flush()

    def _signal_fd(env_key: str, payload: bytes) -> None:
        fd_str = os.environ.pop(env_key, None)
        if fd_str is None:
            return
        fd = int(fd_str)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)

    class _FakeRun:
        def __init__(self, gen) -> None:
            self._gen = gen

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await self._gen.__anext__()

        async def aclose(self) -> None:
            close = getattr(self._gen, "aclose", None)
            if close is not None:
                await close()

        def commit(self, *_args, **_kwargs) -> None:
            pass

    class _SubprocessBackend:
        def __init__(self, provider: str, model: str) -> None:
            self.provider = provider
            self.model = model
            self._step = 0

        @property
        def connection_setup_count(self) -> int:
            return 1

        def set_token_budget(self, token_budget) -> None:
            del token_budget

        def retire(self) -> None:
            pass

        async def aclose(self, *, report_failure=None) -> CloseOutcome:
            del report_failure
            return CloseOutcome(())

        def complete(self, messages, tool_schemas, *, control):
            del tool_schemas
            self._step += 1
            step = self._step
            mode = _CFG.get("mode", "forbid")
            _append_trace({"event": "provider_call", "mode": mode, "step": step, "pid": os.getpid()})

            async def _stream():
                if mode == "forbid":
                    raise AssertionError("provider must not be called in forbid mode")
                lease = await control.session_tree_turn.admit_attempt()
                usage = _CFG.get("usage", {"input_tokens": 40, "output_tokens": 10})
                try:
                    yield StreamEvent(type=StreamEventType.MESSAGE_START)
                    if mode == "complete_assignment":
                        aid = _CFG["assignment_id"]
                        sender = _CFG["sender"]
                        if step == 1:
                            calls = [
                                ToolCall("tc_claim", "inbox", {"action": "claim", "id": aid}),
                                ToolCall(
                                    "tc_reply",
                                    "relay",
                                    {
                                        "action": "send",
                                        "to": sender,
                                        "kind": "reply",
                                        "title": "Done",
                                        "body": "qualified reply",
                                        "in_reply_to": aid,
                                    },
                                ),
                                ToolCall(
                                    "tc_done",
                                    "inbox",
                                    {"action": "done", "id": aid, "outcome": "completed"},
                                ),
                            ]
                            yield StreamEvent(
                                type=StreamEventType.MESSAGE_END,
                                message=Message(
                                    MessageRole.ASSISTANT, [ToolUseContent(c) for c in calls]
                                ),
                                data={"usage": usage, "stop_reason": "tool_use"},
                            )
                        else:
                            yield StreamEvent(
                                type=StreamEventType.MESSAGE_END,
                                message=Message(MessageRole.ASSISTANT, [TextContent("handled")]),
                                data={"usage": usage, "stop_reason": "end_turn"},
                            )
                    elif mode == "block_after_start":
                        _signal_fd("ZETA_TEST_EVENT_FD", b"started_stream\\n")
                        await asyncio.Future()
                    elif mode == "spawn_shell_and_block":
                        if step == 1:
                            call = ToolCall(
                                "tc_bg",
                                "run_background",
                                {"command": "sleep 60"},
                            )
                            yield StreamEvent(
                                type=StreamEventType.MESSAGE_END,
                                message=Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                                data={"usage": usage, "stop_reason": "tool_use"},
                            )
                        else:
                            pid_line = ""
                            for msg in reversed(messages):
                                tr = getattr(msg, "tool_result", None)
                                if tr is not None and isinstance(tr.content, str):
                                    pid_line = tr.content
                                    break
                            _signal_fd(
                                "ZETA_TEST_EVENT_FD",
                                (json.dumps({"event": "shell_spawned", "text": pid_line}) + "\\n").encode(),
                            )
                            await asyncio.Future()
                    elif mode == "simple_complete":
                        yield StreamEvent(
                            type=StreamEventType.MESSAGE_END,
                            message=Message(MessageRole.ASSISTANT, [TextContent("ok")]),
                            data={"usage": usage, "stop_reason": "end_turn"},
                        )
                finally:
                    await lease.settle(usage)

            return _FakeRun(_stream())

    def _build_backend(provider: str, model: str | None, **kwargs):
        del kwargs
        backend = _SubprocessBackend(provider, model or "claude-sonnet-4-6")
        return backend, backend.model

    _orig_open = ResidentSession.open.__func__

    async def _wrapped_open(cls, *args, **kwargs):
        kwargs.setdefault("relay_transport", _LoopbackTransport(_CFG["relay_url"]))
        kwargs.setdefault("backend_builder", _build_backend)
        if _CFG.get("clock_path"):
            kwargs.setdefault("clock", _FileClock(_CFG["clock_path"]))
        if _CFG.get("pause_before_barrier"):
            kwargs.setdefault("heartbeat_interval", 0)
        if _CFG.get("mode") in ("complete_assignment", "simple_complete") and not _CFG.get(
            "pause_before_barrier"
        ):
            def _on_health(health):
                if (
                    health.last_turn.get("outcome") == "completed"
                    and health.assignments.get("reconciling") == 0
                    and health.inbox.get("turn") == "idle"
                ):
                    _signal_fd("ZETA_TEST_EVENT_FD", b"turn_done\\n")

            kwargs.setdefault("on_health_change", _on_health)
        session = await _orig_open(cls, *args, **kwargs)
        if _CFG.get("pause_before_barrier"):
            _orig_barrier = session._execution._commit_started_with_authority_proof

            async def _hold_before_barrier(*b_args, **b_kwargs):
                _signal_fd("ZETA_TEST_EVENT_FD", b"before_barrier\\n")
                await asyncio.Future()
                return await _orig_barrier(*b_args, **b_kwargs)

            session._execution._commit_started_with_authority_proof = _hold_before_barrier

        def _notify_ready() -> None:
            _signal_fd("ZETA_TEST_READY_FD", b"ready\\n")

        asyncio.get_running_loop().call_soon(_notify_ready)
        return session

    ResidentSession.open = classmethod(_wrapped_open)
""".lstrip(),
        encoding="utf-8",
    )


def _read_pipe_line(fd: int, *, what: str, timeout: float | None = None) -> bytes:
    limit = hang_guard(15) if timeout is None else timeout
    with os.fdopen(fd, "rb") as stream:
        with selectors.DefaultSelector() as selector:
            selector.register(stream, selectors.EVENT_READ)
            events = selector.select(timeout=limit)
        assert events, f"timed out waiting for {what}"
        return stream.readline()


def _wait_for_ready(proc: subprocess.Popen[str], fd: int, *, what: str) -> None:
    try:
        line = _read_pipe_line(fd, what=what)
        assert line == b"ready\n", f"expected {what}, got {line!r}"
    except AssertionError as exc:
        if proc.poll() is None:
            proc.kill()
        try:
            _, stderr = proc.communicate(timeout=hang_guard(10))
        except subprocess.TimeoutExpired as timeout:
            stderr = (timeout.stderr or b"").decode(errors="replace")
        raise AssertionError(f"{exc}\nresident child stderr:\n{stderr or '(empty)'}") from exc


def _spawn_resident_subprocess(
    *,
    home: Path,
    session_id: str,
    project_id: str,
    hook_dir: Path,
    cfg: dict[str, Any],
    cfg_path: Path,
    with_event_pipe: bool = False,
) -> tuple[subprocess.Popen[str], int, int | None]:
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    # The console script's import path does not include the checkout root.
    checkout_root = Path(__file__).resolve().parents[1]
    proc_pythonpath = os.pathsep.join(
        filter(None, (str(hook_dir), str(checkout_root), os.environ.get("PYTHONPATH")))
    )
    ready_r, ready_w = os.pipe()
    event_r: int | None = None
    event_w: int | None = None
    pass_fds: list[int] = [ready_w]
    env = {
        **os.environ,
        "ZETA_HOME": str(home),
        "ZETA_TEST_LIVE_HOME": "1",
        "PYTHONPATH": proc_pythonpath,
        "ZETA_TEST_RESIDENT_CFG": str(cfg_path),
        "ZETA_TEST_READY_FD": str(ready_w),
    }
    if with_event_pipe:
        event_r, event_w = os.pipe()
        pass_fds.append(event_w)
        env["ZETA_TEST_EVENT_FD"] = str(event_w)
    try:
        proc = subprocess.Popen(
            [_ZETA_BIN, "resident", "run", "--session", session_id, "--project", project_id],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            pass_fds=tuple(pass_fds),
        )
    except BaseException:
        os.close(ready_r)
        if event_r is not None:
            os.close(event_r)
        raise
    finally:
        os.close(ready_w)
        if event_w is not None:
            os.close(event_w)
    return proc, ready_r, event_r


def _run_health_cli(home: Path, session_id: str) -> tuple[int, str, str]:
    res = subprocess.run(
        [_ZETA_BIN, "resident", "health", "--session", session_id],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env={**os.environ, "ZETA_HOME": str(home), "ZETA_TEST_LIVE_HOME": "1"},
        timeout=hang_guard(10),
        check=False,
    )
    return res.returncode, res.stdout, res.stderr


def _read_trace(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path.exists():
        return []
    return [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _close_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=hang_guard(10))
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()


async def _enroll_hub_relay(home: Path, hub: _LoopbackRelayHub, machine: str = "node-a") -> None:
    transport = hub.transport()
    token = hub.fake.issue_token()
    cred = await exchange_enrollment(ORIGIN, machine, token, transport=transport)
    await asyncio.to_thread(save_credential, home, cred, replace=True)


async def _join_hub_sender(
    hub: _LoopbackRelayHub,
    *,
    machine: str = "ctrl",
    project_id: str = _SENDER_PROJECT,
    session_id: str = _SENDER_SESSION,
    name: str = "lead",
) -> tuple[RelayClient, Any]:
    transport = hub.transport()
    cred = await exchange_enrollment(ORIGIN, machine, hub.fake.issue_token(), transport=transport)
    client = RelayClient(cred, transport=transport)
    join = await client.join(project_id, session_id, name)
    return client, join


@pytest.mark.asyncio
async def test_qualification_real_command_lifecycle_exact_sender_zero_startup_turn_and_rollback(
    tmp_path: Path,
) -> None:
    before_resident = FEATURE_EPOCHS[StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1] - 1
    # 1. Build a disposable home from before resident support in a short helper subprocess so no
    #    writer lease from this process collides with `zeta storage-format advance`.
    setup_code = (
        "import json, sys; from pathlib import Path; "
        "from tests.test_resident_lifecycle import _create_resident_fixture, _write_account; "
        "from tests.test_resident_execution import _ALLOW_INBOX_RELAY_TOML; "
        "home, _, sid, pid, addr = _create_resident_fixture("
        "Path(sys.argv[1]), with_v3_budget=False, epoch=int(sys.argv[2]), "
        "settings_toml=_ALLOW_INBOX_RELAY_TOML); "
        "_write_account(home); "
        "print(json.dumps([str(home), sid, pid, addr]))"
    )
    setup = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", setup_code, str(tmp_path / "live"), str(before_resident)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env={**os.environ, "ZETA_HOME": str(tmp_path / "live" / "home"), "ZETA_TEST_LIVE_HOME": "1"},
        timeout=hang_guard(15),
        check=True,
    )
    home_str, session_id, project_id, relay_address = json.loads(setup.stdout)
    home = Path(home_str)

    # Whole-home backup BEFORE advancing (real copy, single link count).
    backup_home = tmp_path / "backup_pre_resident"
    await asyncio.to_thread(shutil.copytree, home, backup_home)
    for item in backup_home.rglob("*"):
        if item.is_file():
            assert item.stat().st_nlink == 1

    # Unadvanced pre-resident home exits 69 with exact advance instruction.
    env = {**os.environ, "ZETA_HOME": str(home), "ZETA_TEST_LIVE_HOME": "1"}
    pre_adv = await asyncio.to_thread(
        subprocess.run,
        [_ZETA_BIN, "resident", "run", "--session", session_id, "--project", project_id],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=hang_guard(10),
        check=False,
    )
    assert pre_adv.returncode == EXIT_STORAGE_EPOCH
    assert pre_adv.stdout == ""
    assert (
        f"zeta storage-format advance --expected-epoch {before_resident} "
        f"--target-epoch {WRITER_EPOCH}"
    ) in pre_adv.stderr

    # Explicit advance + idle version-3 budget provisioning (outside resident run).
    adv = await asyncio.to_thread(
        subprocess.run,
        [
            _ZETA_BIN,
            "storage-format",
            "advance",
            "--expected-epoch",
            str(before_resident),
            "--target-epoch",
            str(WRITER_EPOCH),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=hang_guard(10),
        check=False,
    )
    assert adv.returncode == 0

    def _provision_v3() -> None:
        mgr = SessionManager(home, owner_surface="headless")
        opened = mgr.open(session_id)
        try:
            budget = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch)
            asyncio.run(
                budget.create(
                    RESIDENT_LIMITS,
                    window_policy=RESIDENT_WINDOW_POLICY,
                    assignment_limit=RESIDENT_ASSIGNMENT_LIMIT,
                )
            )
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_provision_v3)

    hub = _LoopbackRelayHub()
    await hub.start()
    hook_dir = tmp_path / "hook"
    _write_subprocess_hook(hook_dir)
    trace_path = tmp_path / "trace.jsonl"
    clock_path = tmp_path / "clock.txt"
    clock_path.write_text("2027-07-01T12:00:00Z\n", encoding="utf-8")

    auth_sender = None
    unauth_sender = None
    proc1: subprocess.Popen[str] | None = None
    proc2: subprocess.Popen[str] | None = None
    try:
        await _enroll_hub_relay(home, hub)
        auth_sender, auth_join = await _join_hub_sender(hub, machine="ctrl", name="lead")
        unauth_sender, unauth_join = await _join_hub_sender(hub, machine="outsider", name="bot")
        wrong_case_join = await auth_sender.join(_SENDER_PROJECT, "f" * 32, "Lead")

        aid_unauth = _hex_id(1001)
        aid_case = _hex_id(1002)
        aid_ok = _hex_id(1003)

        # 2. Launch REAL `zeta resident run` subprocess.
        proc1, ready_r1, event_r1 = _spawn_resident_subprocess(
            home=home,
            session_id=session_id,
            project_id=project_id,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "complete_assignment",
                "assignment_id": aid_ok,
                "sender": _SENDER_ADDRESS,
                "trace_path": str(trace_path),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg1.json",
            with_event_pipe=True,
        )
        assert event_r1 is not None
        await asyncio.to_thread(_wait_for_ready, proc1, ready_r1, what="proc1 ready")
        assert proc1.poll() is None

        # Verify saved relay address restored with ZERO startup model calls!
        assert _read_trace(trace_path) == []
        code, health_out, health_err = await asyncio.to_thread(_run_health_cli, home, session_id)
        assert code == EXIT_OK, health_err
        assert health_err == ""
        h1 = json.loads(health_out.strip())
        assert h1["schema"] == RESIDENT_HEALTH_SCHEMA
        assert h1["process"]["state"] == "ready"
        assert h1["process"]["pid"] == proc1.pid
        assert h1["relay"]["address"] == relay_address
        assert h1["relay"]["state"] == "live"
        assert h1["provider"]["state"] == "unknown"
        assert h1["memory"] == {"automatic": False}
        assert h1["assignments"]["used"] == 0

        # 3. Unauthorized sender and wrong-case sender -> information, ZERO model calls.
        await unauth_sender.send(
            unauth_join, aid_unauth, relay_address, "change_request", "unauth", "ignore", None
        )
        await auth_sender.send(
            wrong_case_join, aid_case, relay_address, "change_request", "case", "ignore", None
        )

        # The bridge imports each message before acknowledging its cursor in stream order.
        await await_or_fail(hub.watch_ack(aid_case).wait(), what="untrusted relay imports")
        snap = await asyncio.to_thread(_read_inbox_snapshot, home, project_id)
        assert {aid_unauth, aid_case} <= {row["id"] for row in snap["new"]}
        assert _read_trace(trace_path) == []

        # 4. Authorized exact sender -> ONE turn and ONE reply over real relay stream!
        reply_seen = hub.watch_reply(aid_ok)
        await auth_sender.send(
            auth_join, aid_ok, relay_address, "change_request", "authorized", "execute", None
        )
        turn_line = await asyncio.to_thread(_read_pipe_line, event_r1, what="authorized turn done")
        assert turn_line == b"turn_done\n"
        await await_or_fail(reply_seen.wait(), what="authorized reply delivered to relay")

        trace_after_run1 = _read_trace(trace_path)
        assert len(trace_after_run1) == 2  # step 1 tool calls + step 2 final response (one turn)
        replies = _sent_replies(hub.fake, _SENDER_ADDRESS)
        assert len(replies) == 1
        assert replies[0]["in_reply_to"] == aid_ok
        assert replies[0]["body"] == "qualified reply"

        # Clean SIGTERM -> exit 0, empty stdout, lease released, health == stopped.
        proc1.send_signal(signal.SIGTERM)
        stdout1, _stderr1 = await asyncio.to_thread(proc1.communicate, hang_guard(10))
        assert proc1.returncode == EXIT_OK
        assert stdout1 == ""
        code_stop, out_stop, _ = await asyncio.to_thread(_run_health_cli, home, session_id)
        assert code_stop == EXIT_OK
        h_stop = json.loads(out_stop.strip())
        assert h_stop["process"]["state"] == "stopped"
        assert h_stop["process"]["exit_code"] == EXIT_OK
        assert h_stop["assignments"]["used"] == 1
        assert h_stop["assignments"]["reconciling"] == 0

        # 5. Restart REAL `zeta resident run` -> restores same address, ZERO startup turn, ZERO replay!
        proc2, ready_r2, _ = _spawn_resident_subprocess(
            home=home,
            session_id=session_id,
            project_id=project_id,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "forbid",
                "trace_path": str(trace_path),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg2.json",
            with_event_pipe=False,
        )
        await asyncio.to_thread(_wait_for_ready, proc2, ready_r2, what="proc2 ready")
        code2, out2, _ = await asyncio.to_thread(_run_health_cli, home, session_id)
        assert code2 == EXIT_OK
        h2 = json.loads(out2.strip())
        assert h2["process"]["state"] == "ready"
        assert h2["process"]["pid"] == proc2.pid
        assert h2["relay"]["address"] == relay_address
        assert h2["relay"]["state"] == "live"
        assert h2["assignments"]["used"] == 1
        assert _read_trace(trace_path) == trace_after_run1  # zero extra model call on restart!

        proc2.send_signal(signal.SIGTERM)
        stdout2, _ = await asyncio.to_thread(proc2.communicate, hang_guard(10))
        assert proc2.returncode == EXIT_OK
        assert stdout2 == ""

        # 6. Pre-resident writer refusal leaves bytes unchanged; the pre-advance backup reopens cleanly.
        budget_file = home / "sessions" / session_id / "session_tree_budget.json"
        manifest_file = home / "storage-format.json"
        budget_before = budget_file.read_bytes()
        manifest_before = manifest_file.read_bytes()
        with pytest.raises(
            StorageFormatError,
            match=f"stored format {WRITER_EPOCH} is newer than writer capability {before_resident}",
        ):
            await asyncio.to_thread(open_writer, home, capability=before_resident)
        assert budget_file.read_bytes() == budget_before
        assert manifest_file.read_bytes() == manifest_before

        restored_home = tmp_path / "restored_pre_resident"
        await asyncio.to_thread(shutil.copytree, backup_home, restored_home)

        def _verify_restored_pre_resident_epoch() -> int:
            with open_writer(restored_home, capability=before_resident) as lease:
                return lease.observed_epoch

        assert await asyncio.to_thread(_verify_restored_pre_resident_epoch) == before_resident
    finally:
        if proc1 is not None:
            _close_proc(proc1)
        if proc2 is not None:
            _close_proc(proc2)
        for client in (auth_sender, unauth_sender):
            if client is not None:
                await client.aclose()
        await hub.close()


@pytest.mark.asyncio
async def test_qualification_real_subprocess_sigkill_crash_restart_matrix(tmp_path: Path) -> None:
    hub = _LoopbackRelayHub()
    await hub.start()
    hook_dir = tmp_path / "hook"
    _write_subprocess_hook(hook_dir)
    clock_path = tmp_path / "clock.txt"
    clock_path.write_text("2027-07-01T12:00:00Z\n", encoding="utf-8")

    sender_client = None
    procs: list[subprocess.Popen[str]] = []
    try:
        sender_client, _ = await _join_hub_sender(hub)

        # Case A: SIGKILL in `reserved` (before execution-start barrier) ->
        # health reports `stale`, restart executes ONCE with zero double charge.
        home_a, _, sid_a, pid_a, addr_a = await _create_resident_fixture_async(tmp_path / "case_a")
        await asyncio.to_thread(_write_account, home_a)
        await _enroll_hub_relay(home_a, hub, machine="node-a")
        aid_a = _hex_id(2001)
        await asyncio.to_thread(
            _publish_relay_inbox_message, home_a, pid_a, sid_a, addr_a, message_id=aid_a
        )
        trace_a = tmp_path / "trace_a.jsonl"
        p_a1, r_a1, ev_a1 = _spawn_resident_subprocess(
            home=home_a,
            session_id=sid_a,
            project_id=pid_a,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "simple_complete",
                "pause_before_barrier": True,
                "trace_path": str(trace_a),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg_a1.json",
            with_event_pipe=True,
        )
        procs.append(p_a1)
        assert ev_a1 is not None
        await asyncio.to_thread(_wait_for_ready, p_a1, r_a1, what="case_a1 ready")
        assert (
            await asyncio.to_thread(_read_pipe_line, ev_a1, what="case_a1 reached pre-barrier")
            == b"before_barrier\n"
        )
        p_a1.kill()
        await asyncio.to_thread(p_a1.wait, hang_guard(10))
        assert _read_trace(trace_a) == []

        code_stale_a, out_stale_a, _ = await asyncio.to_thread(_run_health_cli, home_a, sid_a)
        assert code_stale_a == EXIT_OK
        h_stale_a = json.loads(out_stale_a.strip())
        assert h_stale_a["process"]["state"] == "stale"
        assert h_stale_a["process"]["exit_code"] is None

        p_a2, r_a2, ev_a2 = _spawn_resident_subprocess(
            home=home_a,
            session_id=sid_a,
            project_id=pid_a,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "simple_complete",
                "trace_path": str(trace_a),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg_a2.json",
            with_event_pipe=True,
        )
        procs.append(p_a2)
        assert ev_a2 is not None
        await asyncio.to_thread(_wait_for_ready, p_a2, r_a2, what="case_a2 ready")
        assert await asyncio.to_thread(_read_pipe_line, ev_a2, what="case_a2 done") == b"turn_done\n"
        p_a2.send_signal(signal.SIGTERM)
        await asyncio.to_thread(p_a2.communicate, hang_guard(10))
        assert p_a2.returncode == EXIT_OK
        assert len(_read_trace(trace_a)) == 1
        code_a2, out_a2, _ = await asyncio.to_thread(_run_health_cli, home_a, sid_a)
        assert code_a2 == EXIT_OK
        h_a2 = json.loads(out_a2.strip())
        assert h_a2["assignments"]["used"] == 1
        assert h_a2["assignments"]["reconciling"] == 0

        # Case B: SIGKILL in `started` (during model stream) ->
        # health reports `stale`, restart makes ZERO model call and emits ONE `outcome_unknown`.
        home_b, _, sid_b, pid_b, addr_b = await _create_resident_fixture_async(
            tmp_path / "case_b", relay_machine="node-b"
        )
        await asyncio.to_thread(_write_account, home_b)
        await _enroll_hub_relay(home_b, hub, machine="node-b")
        aid_b = _hex_id(2002)
        await asyncio.to_thread(
            _publish_relay_inbox_message, home_b, pid_b, sid_b, addr_b, message_id=aid_b
        )
        trace_b = tmp_path / "trace_b.jsonl"
        p_b1, r_b1, ev_b1 = _spawn_resident_subprocess(
            home=home_b,
            session_id=sid_b,
            project_id=pid_b,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "block_after_start",
                "trace_path": str(trace_b),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg_b1.json",
            with_event_pipe=True,
        )
        procs.append(p_b1)
        assert ev_b1 is not None
        await asyncio.to_thread(_wait_for_ready, p_b1, r_b1, what="case_b1 ready")
        assert (
            await asyncio.to_thread(_read_pipe_line, ev_b1, what="case_b1 entered stream")
            == b"started_stream\n"
        )
        p_b1.kill()
        await asyncio.to_thread(p_b1.wait, hang_guard(10))
        assert len(_read_trace(trace_b)) == 1

        code_stale_b, out_stale_b, _ = await asyncio.to_thread(_run_health_cli, home_b, sid_b)
        assert code_stale_b == EXIT_OK
        assert json.loads(out_stale_b.strip())["process"]["state"] == "stale"

        reply_b_event = hub.watch_reply(aid_b)
        p_b2, r_b2, _ = _spawn_resident_subprocess(
            home=home_b,
            session_id=sid_b,
            project_id=pid_b,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "forbid",
                "trace_path": str(trace_b),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg_b2.json",
            with_event_pipe=False,
        )
        procs.append(p_b2)
        await asyncio.to_thread(_wait_for_ready, p_b2, r_b2, what="case_b2 ready")
        await await_or_fail(reply_b_event.wait(), what="case_b2 outcome_unknown sent")
        p_b2.send_signal(signal.SIGTERM)
        await asyncio.to_thread(p_b2.communicate, hang_guard(10))
        assert p_b2.returncode == EXIT_OK
        assert len(_read_trace(trace_b)) == 1  # zero second model call!
        replies_b = [r for r in _sent_replies(hub.fake, _SENDER_ADDRESS) if r["in_reply_to"] == aid_b]
        assert len(replies_b) == 1
        assert replies_b[0]["id"] == resident_reply_id(aid_b)
        assert replies_b[0]["body"] == render_resident_reply_body("outcome_unknown", "2027-07-01")
        snap_b = await asyncio.to_thread(_read_inbox_snapshot, home_b, pid_b)
        assert snap_b["done"][0]["outcome"] == "outcome_unknown"
        assert snap_b["done"][0]["reply"] is None

        # Case C: Crash after server 201 accept before `relay_accepted` commit ->
        # restart retries exact `reply_id`, relay returns 200 (zero duplicate!), completes inbox.
        home_c, _, sid_c, pid_c, addr_c = await _create_resident_fixture_async(
            tmp_path / "case_c", relay_machine="node-c"
        )
        await _enroll_hub_relay(home_c, hub, machine="node-c")
        aid_c = _hex_id(2003)
        await asyncio.to_thread(
            _publish_relay_inbox_message, home_c, pid_c, sid_c, addr_c, message_id=aid_c
        )
        env_c = RelayEnvelope(
            to=_SENDER_ADDRESS, in_reply_to=aid_c, title=terminal_reply_title("outcome_unknown")
        )
        clock = _MutableClock(_DAY_1)

        def _seed_c() -> None:
            mgr = SessionManager(home_c, owner_surface="headless")
            opened = mgr.open(sid_c)
            try:
                b = SessionTreeBudget(home_c, sid_c, opened.store.execution_lease.epoch, clock=clock)
                asyncio.run(b.admit_assignments([aid_c]))
                asyncio.run(b.mark_assignments_started([aid_c]))
                asyncio.run(b.stage_terminal_reply(aid_c, "outcome_unknown", env_c))
                ProjectInbox(mgr.project_registry, sessions_root=home_c / "sessions").claim(
                    pid_c, aid_c, sid_c
                )
            finally:
                opened.store.close()
                mgr._storage_lease.close()
                if mgr.project_registry is not None:
                    mgr.project_registry._storage_lease.close()

        await asyncio.to_thread(_seed_c)
        cred_c = await asyncio.to_thread(load_credential, home_c)
        assert cred_c is not None
        pre_client = RelayClient(cred_c, transport=hub.transport())
        try:
            join_c = await pre_client.join(pid_c, sid_c, "resident")
            first_send = await pre_client.send(
                join_c,
                resident_reply_id(aid_c),
                env_c.to,
                env_c.kind,
                env_c.title,
                render_resident_reply_body("outcome_unknown", "2027-07-01"),
                env_c.in_reply_to,
            )
            assert first_send.created is True
        finally:
            await pre_client.aclose()

        hub.send_status_codes.clear()
        p_c, r_c, _ = _spawn_resident_subprocess(
            home=home_c,
            session_id=sid_c,
            project_id=pid_c,
            hook_dir=hook_dir,
            cfg={"relay_url": hub.url, "mode": "forbid", "clock_path": str(clock_path)},
            cfg_path=tmp_path / "cfg_c.json",
            with_event_pipe=False,
        )
        procs.append(p_c)
        await asyncio.to_thread(_wait_for_ready, p_c, r_c, what="case_c ready")
        p_c.send_signal(signal.SIGTERM)
        await asyncio.to_thread(p_c.communicate, hang_guard(10))
        assert p_c.returncode == EXIT_OK
        assert hub.send_status_codes == [200]  # idempotent 200 replay, zero duplicate!
        replies_c = [r for r in _sent_replies(hub.fake, _SENDER_ADDRESS) if r["in_reply_to"] == aid_c]
        assert len(replies_c) == 1
        snap_c = await asyncio.to_thread(_read_inbox_snapshot, home_c, pid_c)
        assert snap_c["done"][0]["outcome"] == "outcome_unknown"

        # Case D: Crash after `relay_accepted` before inbox completion ->
        # restart sends ZERO relay requests and completes inbox cleanly.
        home_d, _, sid_d, pid_d, addr_d = await _create_resident_fixture_async(
            tmp_path / "case_d", relay_machine="node-d"
        )
        await _enroll_hub_relay(home_d, hub, machine="node-d")
        aid_d = _hex_id(2004)
        await asyncio.to_thread(
            _publish_relay_inbox_message, home_d, pid_d, sid_d, addr_d, message_id=aid_d
        )

        def _seed_d() -> None:
            env = RelayEnvelope(
                to=_SENDER_ADDRESS, in_reply_to=aid_d, title=terminal_reply_title("outcome_unknown")
            )
            mgr = SessionManager(home_d, owner_surface="headless")
            opened = mgr.open(sid_d)
            try:
                b = SessionTreeBudget(home_d, sid_d, opened.store.execution_lease.epoch, clock=clock)
                asyncio.run(b.admit_assignments([aid_d]))
                asyncio.run(b.mark_assignments_started([aid_d]))
                asyncio.run(b.stage_terminal_reply(aid_d, "outcome_unknown", env))
                asyncio.run(b.mark_replies_accepted((aid_d,)))
            finally:
                opened.store.close()
                mgr._storage_lease.close()
                if mgr.project_registry is not None:
                    mgr.project_registry._storage_lease.close()

        await asyncio.to_thread(_seed_d)
        hub.send_status_codes.clear()
        p_d, r_d, _ = _spawn_resident_subprocess(
            home=home_d,
            session_id=sid_d,
            project_id=pid_d,
            hook_dir=hook_dir,
            cfg={"relay_url": hub.url, "mode": "forbid", "clock_path": str(clock_path)},
            cfg_path=tmp_path / "cfg_d.json",
            with_event_pipe=False,
        )
        procs.append(p_d)
        await asyncio.to_thread(_wait_for_ready, p_d, r_d, what="case_d ready")
        p_d.send_signal(signal.SIGTERM)
        await asyncio.to_thread(p_d.communicate, hang_guard(10))
        assert p_d.returncode == EXIT_OK
        assert hub.send_status_codes == []  # zero relay sends!
        snap_d = await asyncio.to_thread(_read_inbox_snapshot, home_d, pid_d)
        assert snap_d["done"][0]["outcome"] == "outcome_unknown"

        # Case E: Crash after inbox `done` before transcript completion ->
        # inbox `done` is authoritative: zero model call, zero `outcome_unknown`, ledger cleared.
        home_e, _, sid_e, pid_e, addr_e = await _create_resident_fixture_async(
            tmp_path / "case_e", relay_machine="node-e"
        )
        await _enroll_hub_relay(home_e, hub, machine="node-e")
        aid_e = _hex_id(2005)
        await asyncio.to_thread(
            _publish_relay_inbox_message, home_e, pid_e, sid_e, addr_e, message_id=aid_e
        )

        def _seed_e() -> None:
            mgr = SessionManager(home_e, owner_surface="headless")
            opened = mgr.open(sid_e)
            try:
                b = SessionTreeBudget(home_e, sid_e, opened.store.execution_lease.epoch, clock=clock)
                asyncio.run(b.admit_assignments([aid_e]))
                asyncio.run(b.mark_assignments_started([aid_e]))
                inbox = ProjectInbox(mgr.project_registry, sessions_root=home_e / "sessions")
                inbox.claim(pid_e, aid_e, sid_e)
                inbox.done_with_outcome(pid_e, aid_e, sid_e, "completed", reply=None)
            finally:
                opened.store.close()
                mgr._storage_lease.close()
                if mgr.project_registry is not None:
                    mgr.project_registry._storage_lease.close()

        await asyncio.to_thread(_seed_e)
        hub.send_status_codes.clear()
        p_e, r_e, _ = _spawn_resident_subprocess(
            home=home_e,
            session_id=sid_e,
            project_id=pid_e,
            hook_dir=hook_dir,
            cfg={"relay_url": hub.url, "mode": "forbid", "clock_path": str(clock_path)},
            cfg_path=tmp_path / "cfg_e.json",
            with_event_pipe=False,
        )
        procs.append(p_e)
        await asyncio.to_thread(_wait_for_ready, p_e, r_e, what="case_e ready")
        p_e.send_signal(signal.SIGTERM)
        await asyncio.to_thread(p_e.communicate, hang_guard(10))
        assert p_e.returncode == EXIT_OK
        assert hub.send_status_codes == []
        code_e, out_e, _ = await asyncio.to_thread(_run_health_cli, home_e, sid_e)
        assert code_e == EXIT_OK
        assert json.loads(out_e.strip())["assignments"]["reconciling"] == 0
    finally:
        for p in procs:
            _close_proc(p)
        if sender_client is not None:
            await sender_client.aclose()
        await hub.close()


@pytest.mark.asyncio
async def test_qualification_real_subprocess_sigterm_at_started_with_child_shell_and_restart(
    tmp_path: Path,
) -> None:
    hub = _LoopbackRelayHub()
    await hub.start()
    hook_dir = tmp_path / "hook"
    _write_subprocess_hook(hook_dir)
    clock_path = tmp_path / "clock.txt"
    clock_path.write_text("2027-07-01T12:00:00Z\n", encoding="utf-8")
    trace_path = tmp_path / "trace_sigterm.jsonl"

    settings = (
        "[approval]\n"
        'allow = ["run_background(sleep 60)", "inbox(claim)", "inbox(done)", "relay(send)"]\n'
    )
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path / "sigterm_home", settings_toml=settings
    )
    await asyncio.to_thread(_write_account, home)
    await _enroll_hub_relay(home, hub)

    sender_client = None
    proc1: subprocess.Popen[str] | None = None
    proc2: subprocess.Popen[str] | None = None
    child_pid: int | None = None
    try:
        sender_client, _ = await _join_hub_sender(hub)
        aid1 = _hex_id(3001)
        aid2 = _hex_id(3002)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid1,
            created_at="2027-07-01T12:00:01Z",
        )

        # 1. Subprocess starts, crosses `started`, spawns real background `sleep 60`, blocks.
        proc1, ready_r1, event_r1 = _spawn_resident_subprocess(
            home=home,
            session_id=session_id,
            project_id=project_id,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "spawn_shell_and_block",
                "trace_path": str(trace_path),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg_term1.json",
            with_event_pipe=True,
        )
        assert event_r1 is not None
        await asyncio.to_thread(_wait_for_ready, proc1, ready_r1, what="term proc1 ready")
        spawn_line = await asyncio.to_thread(_read_pipe_line, event_r1, what="background shell spawned")
        spawn_info = json.loads(spawn_line.decode("utf-8"))
        text = spawn_info["text"]
        assert "(pid " in text, f"expected background pid in tool result, got {text!r}"
        child_pid = int(text.split("(pid ", 1)[1].split(")", 1)[0])
        os.kill(child_pid, 0)  # owned background shell process is alive!

        # 2. Deliver real SIGTERM -> no terminal send, clean exit 0, child killed, lease released.
        proc1.send_signal(signal.SIGTERM)
        stdout1, _stderr1 = await asyncio.to_thread(proc1.communicate, hang_guard(10))
        assert proc1.returncode == EXIT_OK
        assert stdout1 == ""
        assert _sent_replies(hub.fake, _SENDER_ADDRESS) == []  # caller remains pending!
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)  # owned background shell group terminated!
        child_pid = None

        session_dir = home / "sessions" / session_id
        fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            assert execution_owner_state(fd) is None
        finally:
            os.close(fd)

        code1, out1, _ = await asyncio.to_thread(_run_health_cli, home, session_id)
        assert code1 == EXIT_OK
        h1 = json.loads(out1.strip())
        assert h1["process"]["state"] == "stopped"
        assert h1["process"]["exit_code"] == EXIT_OK
        assert h1["assignments"]["reconciling"] == 1

        # 3. Queue a brand-new assignment aid2 BEFORE restart.
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid2,
            created_at="2027-07-01T12:00:05Z",
        )
        trace_before_restart = _read_trace(trace_path)
        reply1_event = hub.watch_reply(aid1)

        # 4. Restart REAL `zeta resident run` -> emits ONE `outcome_unknown` for aid1 BEFORE aid2!
        proc2, ready_r2, event_r2 = _spawn_resident_subprocess(
            home=home,
            session_id=session_id,
            project_id=project_id,
            hook_dir=hook_dir,
            cfg={
                "relay_url": hub.url,
                "mode": "simple_complete",
                "trace_path": str(trace_path),
                "clock_path": str(clock_path),
            },
            cfg_path=tmp_path / "cfg_term2.json",
            with_event_pipe=True,
        )
        assert event_r2 is not None
        await asyncio.to_thread(_wait_for_ready, proc2, ready_r2, what="term proc2 ready")
        # At open/ready, startup reconciliation has ALREADY emitted aid1's outcome_unknown!
        await await_or_fail(reply1_event.wait(), what="aid1 outcome_unknown emitted before aid2")
        replies_at_ready = _sent_replies(hub.fake, _SENDER_ADDRESS)
        assert len(replies_at_ready) == 1
        assert replies_at_ready[0]["id"] == resident_reply_id(aid1)
        assert replies_at_ready[0]["body"] == render_resident_reply_body(
            "outcome_unknown", "2027-07-01"
        )

        # aid2 now executes cleanly once.
        assert await asyncio.to_thread(_read_pipe_line, event_r2, what="aid2 completed") == b"turn_done\n"
        proc2.send_signal(signal.SIGTERM)
        stdout2, _ = await asyncio.to_thread(proc2.communicate, hang_guard(10))
        assert proc2.returncode == EXIT_OK
        assert stdout2 == ""

        trace_after_restart = _read_trace(trace_path)
        assert len(trace_after_restart) == len(trace_before_restart) + 1  # only aid2 ran!
        code2, out2, _ = await asyncio.to_thread(_run_health_cli, home, session_id)
        assert code2 == EXIT_OK
        h2 = json.loads(out2.strip())
        assert h2["assignments"]["used"] == 2
        assert h2["assignments"]["reconciling"] == 0
    finally:
        if child_pid is not None:
            with suppress(ProcessLookupError, OSError):
                os.kill(child_pid, signal.SIGKILL)
        if proc1 is not None:
            _close_proc(proc1)
        if proc2 is not None:
            _close_proc(proc2)
        if sender_client is not None:
            await sender_client.aclose()
        await hub.close()


@pytest.mark.asyncio
async def test_qualification_provider_missing_revoked_transient_recovery_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(
        tmp_path, settings_toml=_ALLOW_INBOX_RELAY_TOML
    )
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    aid_missing = _hex_id(4001)
    aid_ok1 = _hex_id(4002)
    aid_revoked = _hex_id(4003)
    aid_after_revoked = _hex_id(4004)
    aid_transient = _hex_id(4005)
    aid_ok2 = _hex_id(4006)

    call_mode = "ok"
    model_calls = 0

    async def scripted_handler(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal model_calls
        del step, messages, tool_schemas
        model_calls += 1
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        usage = {"input_tokens": 15, "output_tokens": 5}
        try:
            if call_mode == "auth_401":
                yield StreamEvent(
                    type=StreamEventType.ERROR,
                    error=ErrorInfo("auth_error", "token revoked", status_code=401, provider_error=True),
                )
                return
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("ok")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(None if call_mode == "auth_401" else usage)

    backends: list[_ScriptedBackend] = []
    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(scripted_handler, backends),
        relay_transport=wire,
        clock=clock,
    )
    try:
        # 1. Missing credentials -> relay stays live, terminal `provider_unavailable`, zero model calls.
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_missing,
            created_at="2027-07-01T12:00:01Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="missing creds terminalized")
        assert model_calls == 0
        assert resident.health().relay["state"] == "live"
        assert resident.health().provider == {
            "state": "degraded",
            "reason": "provider_credentials_unavailable",
        }

        # 2. Repair credentials without restart -> assignment executes and recovers to ready!
        await asyncio.to_thread(_write_account, home)
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_ok1,
            created_at="2027-07-01T12:00:02Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="repaired creds succeeded")
        assert model_calls == 1
        assert resident.health().provider == {"state": "ready", "reason": None}
        assert resident.health().process["state"] == "ready"

        # 3. Revoked credentials during call (401) -> marks `provider_auth_failed`, process stays live!
        call_mode = "auth_401"
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_revoked,
            created_at="2027-07-01T12:00:03Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="revoked 401 handled")
        assert model_calls == 2
        assert resident.health().relay["state"] == "live"
        assert resident.health().provider == {
            "state": "degraded",
            "reason": "provider_auth_failed",
        }
        assert resident.health().process["state"] == "degraded"

        # Remove credentials so the subsequent admission before repair stays unavailable without dispatch.
        for cred_file in (home / "accounts").rglob("*"):
            if cred_file.is_file():
                cred_file.unlink()
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_after_revoked,
            created_at="2027-07-01T12:00:04Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="post-revocation assignment refused")
        assert model_calls == 2  # zero provider dispatch while degraded!

        # 4. Repair credentials, then inject transient account-store lock timeout -> degraded, not fatal!
        await asyncio.to_thread(_write_account, home)
        call_mode = "ok"
        loop_thread = threading.get_ident()

        def _lock_timeout(*_args: Any, **_kwargs: Any) -> Any:
            assert threading.get_ident() != loop_thread
            raise AccountCredentialLockTimeoutError()

        monkeypatch.setattr(
            "zeta.accounts.session.SessionAccountContext.require_active_available",
            _lock_timeout,
        )
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_transient,
            created_at="2027-07-01T12:00:05Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="transient lock timeout refused")
        assert model_calls == 2
        assert resident.health().relay["state"] == "live"
        assert resident.health().provider == {
            "state": "degraded",
            "reason": "provider_credentials_unavailable",
        }

        # 5. Transient fault clears -> next assignment recovers to ready without process restart!
        monkeypatch.undo()
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_ok2,
            created_at="2027-07-01T12:00:06Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="recovered after transient fault")
        assert model_calls == 3
        assert resident.health().provider == {"state": "ready", "reason": None}
        assert resident.health().process["state"] == "ready"
        assert resident.health().assignments["used"] == 6
        assert resident.health().assignments["reconciling"] == 0
    finally:
        await resident.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_qualification_utc_rollover_token_boundary_and_backward_clock(tmp_path: Path) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(tmp_path)
    await asyncio.to_thread(_write_account, home)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    # Settle 5,000,000 observed tokens on Day 1 from a descendant in the root tree.
    def _exhaust_day1_tokens() -> None:
        mgr = SessionManager(home, owner_surface="headless")
        opened = mgr.open(session_id)
        try:
            budget = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch, clock=clock)
            turn = asyncio.run(budget.admit_turn(BudgetSource("child_day1", "background")))
            attempt = asyncio.run(budget.admit_attempt(turn))
            asyncio.run(
                budget.settle_attempt(
                    attempt, {"input_tokens": RESIDENT_TOKEN_LIMIT, "output_tokens": 0}
                )
            )
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_exhaust_day1_tokens)

    model_calls = 0

    async def handler(
        step: int,
        messages: Sequence[Message],
        tool_schemas: Sequence[Any],
        control: CompletionControl,
    ) -> AsyncIterator[StreamEvent]:
        nonlocal model_calls
        del step, messages, tool_schemas
        model_calls += 1
        lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
        usage = {"input_tokens": 100, "output_tokens": 50}
        try:
            yield StreamEvent(type=StreamEventType.MESSAGE_START)
            yield StreamEvent(
                type=StreamEventType.MESSAGE_END,
                message=Message(MessageRole.ASSISTANT, [TextContent("day2 ok")]),
                data={"usage": usage, "stop_reason": "end_turn"},
            )
        finally:
            await lease.settle(usage)

    aid_day1 = _hex_id(5001)
    aid_day2 = _hex_id(5002)
    aid_back = _hex_id(5003)

    resident = await ResidentSession.open(
        home,
        session_id,
        project_id,
        backend_builder=_make_backend_builder(handler, []),
        relay_transport=wire,
        clock=clock,
    )
    try:
        # Day 1: token limit exhausted -> terminal `token_limit`, zero model call.
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_day1,
            created_at="2027-07-01T23:59:59Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="day1 token_limit refused")
        assert model_calls == 0
        assert resident.health().tokens["state"] == "exhausted"
        replies1 = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies1) == 1
        assert replies1[0]["body"] == render_resident_reply_body("token_limit", "2027-07-01")

        # Cross UTC midnight to Day 2 -> resets tokens & assignments, NO midnight replay of aid_day1!
        clock.current = _DAY_2
        snap_roll = await resident.verify_budget_integrity()
        assert snap_roll.window_id == "2027-07-02"
        assert snap_roll.used.tokens == 0
        assert snap_roll.assignments is not None and snap_roll.assignments.used == 0
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="midnight no replay")
        assert model_calls == 0

        # New Day 2 assignment executes normally.
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_day2,
            created_at="2027-07-02T00:00:01Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="day2 assignment ran")
        assert model_calls == 1
        assert resident.health().tokens["window_id"] == "2027-07-02"
        assert resident.health().tokens["used"] == 150
        assert resident.health().assignments["used"] == 1

        # Backward clock movement never reopens Day 1.
        clock.current = _DAY_1
        await asyncio.to_thread(
            _publish_relay_inbox_message,
            home,
            project_id,
            session_id,
            relay_address,
            message_id=aid_back,
            created_at="2027-07-02T00:00:02Z",
        )
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="backward clock stays on day2")
        assert model_calls == 2
        assert resident.health().assignments["window_id"] == "2027-07-02"
        assert resident.health().assignments["used"] == 2
    finally:
        await resident.close("done")
        await sender_client.aclose()


@pytest.mark.asyncio
async def test_qualification_outage_515_backlog_mixed_states_utc_rollover_and_restart_drain(
    tmp_path: Path,
) -> None:
    clock = _MutableClock(_DAY_1)
    home, _, session_id, project_id, relay_address = await _create_resident_fixture_async(tmp_path)
    wire = _RelayWire()
    await _enroll_relay(home, wire)
    sender_client, _ = await _join_sender(wire)

    # 515 ordered trusted assignments under relay outage:
    # - #1: `reserved` (Day 1 admitted, never started)
    # - #2: `started` (Day 1 crossed barrier before crash/restart)
    # - #3: `relay_accepted` (Day 1 already accepted on relay, awaiting inbox completion)
    # - #4..#512: `reply_intent` (197 Day-1 admitted + 312 over-limit `assignment_limit` -> 512 total!)
    # - #513..#515: excess rows left durably `new` beyond the 512-record cap!
    all_ids = [_hex_id(6000 + i) for i in range(1, 516)]
    id_reserved = all_ids[0]
    id_started = all_ids[1]
    id_accepted = all_ids[2]
    intent_ids = all_ids[3:512]
    excess_ids = all_ids[512:]  # 3 excess rows (#513..#515)

    def _seed_mixed_515_outage() -> None:
        reg = ProjectRegistry(home / "projects")
        try:
            inbox = ProjectInbox(reg, sessions_root=home / "sessions")
            base = datetime(2027, 7, 1, 10, 0, tzinfo=UTC)
            for idx, aid in enumerate(all_ids):
                ts = (base + timedelta(seconds=idx)).isoformat().replace("+00:00", "Z")
                inbox.publish_relay_information(
                    {
                        "id": aid,
                        "from": _SENDER_ADDRESS,
                        "from_session_id": _SENDER_SESSION,
                        "to": relay_address,
                        "to_session_id": session_id,
                        "kind": "change_request",
                        "title": "backlog",
                        "body": "work",
                        "in_reply_to": None,
                        "created_at": ts,
                        "expires_at": "2027-07-05T12:00:00Z",
                    },
                    recipient_project=project_id,
                    recipient_session=session_id,
                )
        finally:
            reg._storage_lease.close()

        mgr = SessionManager(home, owner_surface="headless")
        opened = mgr.open(session_id)
        try:
            budget = SessionTreeBudget(home, session_id, opened.store.execution_lease.epoch, clock=clock)
            envelopes = {
                aid: RelayEnvelope(
                    to=_SENDER_ADDRESS,
                    in_reply_to=aid,
                    title=terminal_reply_title("assignment_limit"),
                )
                for aid in all_ids[:512]
            }
            asyncio.run(budget.admit_assignments(all_ids[:512], refusal_envelopes=envelopes))
            # #2 -> started; #3 -> started -> reply_intent -> relay_accepted
            asyncio.run(budget.mark_assignments_started([id_started, id_accepted]))
            env_acc = RelayEnvelope(
                to=_SENDER_ADDRESS,
                in_reply_to=id_accepted,
                title=terminal_reply_title("outcome_unknown"),
            )
            asyncio.run(budget.stage_terminal_reply(id_accepted, "outcome_unknown", env_acc))
            asyncio.run(budget.mark_replies_accepted((id_accepted,)))
            # #4..#200 (197 Day-1 admitted rows) -> provider_unavailable reply_intent
            admitted_intents = {
                aid: RelayEnvelope(
                    to=_SENDER_ADDRESS,
                    in_reply_to=aid,
                    title=terminal_reply_title("provider_unavailable"),
                )
                for aid in all_ids[3:200]
            }
            asyncio.run(budget.stage_terminal_replies("provider_unavailable", admitted_intents))
            # Confirm all 4 reconciliation states are durably present at the exact 512 cap!
            recs = asyncio.run(budget.resident_reconciliation())
            assert len(recs) == 512
            assert {r.state for r in recs} == {"reserved", "started", "reply_intent", "relay_accepted"}
        finally:
            opened.store.close()
            mgr._storage_lease.close()
            if mgr.project_registry is not None:
                mgr.project_registry._storage_lease.close()

    await asyncio.to_thread(_seed_mixed_515_outage)

    # Cross UTC midnight to Day 2 while relay delivery is STILL unavailable and provider has no creds.
    clock.current = _DAY_2
    outage_active = True
    orig_handle = wire._handle

    async def gated_handle(request: httpx.Request) -> httpx.Response:
        if outage_active and request.url.path.endswith("/send"):
            raise httpx.ConnectError("relay send outage")
        return await orig_handle(request)

    wire.handler = gated_handle  # type: ignore[assignment]

    resident = await ResidentSession.open(
        home, session_id, project_id, relay_transport=wire, clock=clock, heartbeat_interval=0
    )
    try:
        await await_or_fail(resident.wait_until_idle(), what="day2 outage settled at 512 cap")
        h_outage = resident.health()
        assert h_outage.process["state"] == "degraded"  # live & degraded, never exits 70!
        assert h_outage.assignments["window_id"] == "2027-07-02"
        # #3 (`relay_accepted`) completed locally without relay send, freeing 1 slot ->
        # #513 entered on Day 2 (`assignments.used == 1`), bringing reconciling right back to 512!
        assert h_outage.assignments["used"] == 1
        assert h_outage.assignments["reconciling"] == 512
        assert _sent_replies(wire.fake, _SENDER_ADDRESS) == []  # zero sends during outage!

        snap_outage = await asyncio.to_thread(_read_inbox_snapshot, home, project_id)
        done_ids = {row["id"] for row in snap_outage["done"]}
        new_ids = {row["id"] for row in snap_outage["new"]}
        assert id_accepted in done_ids  # completed locally without relay send!
        assert set(excess_ids[1:]).issubset(new_ids)  # #514 and #515 remain durably `new`!

        # Restore relay and repair provider credentials -> drains all 512 prior intents in
        # exact stable order, then admits & executes the remaining prefix (#514, #515) cleanly!
        await asyncio.to_thread(_write_account, home)
        day2_runs = 0

        async def day2_handler(
            step: int,
            messages: Sequence[Message],
            tool_schemas: Sequence[Any],
            control: CompletionControl,
        ) -> AsyncIterator[StreamEvent]:
            nonlocal day2_runs
            del step, messages, tool_schemas
            day2_runs += 1
            lease = await control.session_tree_turn.admit_attempt()  # type: ignore[union-attr]
            usage = {"input_tokens": 10, "output_tokens": 5}
            try:
                yield StreamEvent(type=StreamEventType.MESSAGE_START)
                yield StreamEvent(
                    type=StreamEventType.MESSAGE_END,
                    message=Message(MessageRole.ASSISTANT, [TextContent("prefix ok")]),
                    data={"usage": usage, "stop_reason": "end_turn"},
                )
            finally:
                await lease.settle(usage)

        resident.backend_owner._backend_builder = _make_backend_builder(day2_handler, [])
        outage_active = False
        resident.wake_inbox()
        await await_or_fail(resident.wait_until_idle(), what="outage drained and prefix executed")

        h_final = resident.health()
        assert h_final.process["state"] == "ready"
        assert h_final.assignments["window_id"] == "2027-07-02"
        assert h_final.assignments["used"] == 3  # #513 (provider_unavailable) + #514 + #515
        assert h_final.assignments["reconciling"] == 0
        assert day2_runs == 2  # #514 and #515 executed once each!

        expected_replied_ids = [id_reserved, id_started, *intent_ids, excess_ids[0]]
        replies = _sent_replies(wire.fake, _SENDER_ADDRESS)
        assert len(replies) == 512
        assert [r["in_reply_to"] for r in replies] == expected_replied_ids
        assert [r["id"] for r in replies] == [resident_reply_id(aid) for aid in expected_replied_ids]
        # Verify #3 (`relay_accepted`) was never re-sent and #2 (`started`) got `outcome_unknown`.
        assert all(r["in_reply_to"] != id_accepted for r in replies)
        assert replies[1]["body"] == render_resident_reply_body("outcome_unknown", "2027-07-02")
    finally:
        await resident.close("done")
        await sender_client.aclose()
