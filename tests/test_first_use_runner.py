"""Drive the public runner with a disposable PTY/RPC peer, never live zeta."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import itertools
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from dataclasses import replace
from enum import StrEnum
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.fake_backend import OfflineBackend
from tests.support.owned import await_or_fail, close_owned_app, hang_guard
from tests.support.processes import SPAWN_DEADLINE_SECONDS
from tests.test_server_child_control import _session
from zeta.acp import _child
from zeta.acp import session as acp_session
from zeta.agent import runner as agent_runner
from zeta.agent.tool_results import validated_tool_result
from zeta.core.abort import AbortSignal
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.skills.agent_catalog import discover_session_agents
from zeta.tui.app import TUIApp

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/first_use_runner.py"
# The product's zeta import has the full spawn bound; the scenario itself stays short.
_RUN_GUARD = SPAWN_DEADLINE_SECONDS + 10
SPEC = importlib.util.spec_from_file_location("first_use_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)
COMPLETE, CANCEL = runner._AGY_OFFLINE.children


class Check(StrEnum):
    FIRST = "first"
    SECOND = "second"
    UNKNOWN = "unknown"


# The PTY peer sends no provider requests on startup. Its only input is the
# public terminal or RPC protocol; HTTP tests below exercise actual wire input.
PEER = r'''
import asyncio, json, os, pathlib, signal, socket, sys
import zeta
from zeta.remote.descriptor import Descriptor, publish, socket_path
fd = int(sys.argv[1]); home = pathlib.Path(os.environ['ZETA_HOME'])
assert not {'OPENAI_API_KEY', 'HTTPS_PROXY', 'AGY_TOKEN', 'CODEX_HOME', 'XDG_CONFIG_HOME'} & os.environ.keys()
assert not any(pathlib.Path.home().iterdir()), 'nonempty HOME'
assert home.parent == pathlib.Path.home().parent == pathlib.Path.cwd().parent
assert os.environ['ZETA_OLLAMA_BASE_URL'].startswith('http://127.0.0.1:')
os.write(fd, (str(pathlib.Path(zeta.__file__).resolve()) + '\n').encode()); os.close(fd)
kind = 'serve' if 'serve' in sys.argv else 'tui'
started = ended = False
stop = None
session = dict(session_id='disposable', provider='ollama', model='qwen3:4b')
ID = 'disposable:1'
def draw(state=None):
    if state and state != 'running':
        card = (f'╭──────────────╮\r\n│ first-use native child :1 · {state} │\r\n'
                '│ background child canceled │\r\n│ assistant: first-use native child tail │\r\n╰──────────────╯\r\n')
    else:
        card = f'╭──────────────╮\r\n│ first-use native child · {state} │\r\n│ first-use native child tail │\r\n╰──────────────╯\r\n' if state else ''
    text = '\x1b[2J\x1b[H' + card + ' › type a message...\r\n INSERT  ollama/qwen3:4b  allow  …/project  idle  0 (0%)'
    os.write(1, text.encode())
def row(status):
    return dict(run_id=ID, description='first-use native child', status=status)
async def rpc(reader, writer):
    global started, ended
    try:
        while raw := await reader.readline():
            req = json.loads(raw); method = req['method']; params = req['params']
            if method == 'hello': result = dict(capabilities=dict(features=params['features']))
            elif method == 'new_session': result = dict(session=session)
            elif method == 'status': result = dict(session=session, state='idle')
            elif method == 'send': result = dict(accepted=True, text=params['text'])
            elif method == 'session_history_and_subscribe':
                rows = []
                if started:
                    rows.append(dict(event='child_started', run_id=ID, child=row('running')))
                if ended:
                    rows.append(dict(event='child_ended', run_id=ID, child=row('canceled')))
                    rows.append(dict(notification=dict(child_instance_id=ID, status='canceled',
                                                       text='background child canceled')))
                    rows.append(dict(tool_result=dict(structured_content=dict(handle=ID, status='cancellation_confirmed'))))
                result = dict(messages=rows)
            elif method == 'child_run_list': result = dict(runs=[row('canceled' if ended else 'running')])
            elif method == 'child_run_events': result = dict(child=row('canceled'), messages=[])
            elif method == 'child_run_history': result = dict(messages=[dict(role='assistant', content=[dict(type='text', text='first-use native child tail')])])
            else: raise AssertionError(method)
            writer.write((json.dumps(dict(jsonrpc='2.0', id=req['id'], result=result))+'\n').encode())
            await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()
async def main():
    global stop
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    path = pathlib.Path(sys.argv[sys.argv.index('--socket') + 1]) if kind == 'serve' else socket_path(home, 'disposable')
    if kind == 'tui':
        from zeta.remote.descriptor import create_observer_socket
        sock, _ = create_observer_socket(path)
        server = await asyncio.start_unix_server(rpc, sock=sock)
        publish(home, Descriptor(str(path), 'disposable', os.getpid()))
        draw()
        loop.add_reader(0, inputs)
    else:
        # The runner can lstat as soon as bind publishes the path.
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            mask = os.umask(0o177)
            try:
                sock.bind(str(path))
            finally:
                os.umask(mask)
            try:
                server = await asyncio.start_unix_server(rpc, sock=sock)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        except BaseException:
            sock.close()
            raise
    try:
        await stop.wait()
    finally:
        server.close()
        await server.wait_closed()
        path.unlink(missing_ok=True)
    print('owned peer stderr tail', file=sys.stderr)
buffer = b''
def inputs():
    global started, ended, buffer
    data = os.read(0, 4096)
    if b'\x04' in data:
        stop.set(); return
    buffer += data
    while b'\r' in buffer:
        line, buffer = buffer.split(b'\r', 1)
        if line == b'first-use-native-start':
            started = True; draw('running')
        elif line == b'first-use-native-cancel' and started:
            ended = True; draw('canceled')
asyncio.run(main())
'''


@pytest.fixture
def peer(monkeypatch):
    # test-contract: seam inject fault or fake process at the real runner seam
    monkeypatch.setattr(runner, "_BOOT", PEER)
    # test-contract: seam inject fault or fake process at the real runner seam
    monkeypatch.setattr(runner, "_revision", lambda root: "current-head")
    async def no_provider_listener(*args, **kwargs):
        raise AssertionError("tests must not launch an HTTP provider listener")

    async def synthetic_provider_port(self):
        return 12345  # The synthetic peers never contact a provider.

    monkeypatch.setattr(runner.asyncio, "start_server", no_provider_listener)
    monkeypatch.setattr(runner._Provider, "start", synthetic_provider_port)
    monkeypatch.setattr(runner, "STARTUP_TIMEOUT", 2.0)
    monkeypatch.setattr(runner, "REQUEST_TIMEOUT", 2.0)
    monkeypatch.setattr(runner, "SHUTDOWN_TIMEOUT", 1.0)
    if sys.platform != "darwin":
        # Linux has no production sandbox adapter. Only this local test peer
        # can run here, and it makes no outbound calls.
        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_sandbox", lambda *args: [])


def scenario(journey, ids=(Check.FIRST,)):
    return runner.Scenario("test", frozenset({runner.Surface.SERVE}), ids,
                           lambda chat: runner.Reply(text="reply"), journey)


async def exercise(tmp_path, scenario, surface=runner.Surface.SERVE):
    path = tmp_path.resolve() / "proof"
    result = await asyncio.wait_for(runner.run(scenario, path, surface), _RUN_GUARD)
    final = path / "result.json"
    rows = [json.loads(line) for line in (path / "journal.jsonl").read_bytes().splitlines()]
    assert [row["sequence"] for row in rows] == list(range(1, len(rows) + 1))
    return result, json.loads(final.read_bytes()) if final.exists() else None, rows


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("tmux"), reason="private macOS PTY/tmux")
@pytest.mark.parametrize("mutant, pending, error", [
    ("none", None, None),
    ("old-start-completed", "started", "child_started expected running"),
    ("missing-composer", "tui_ready", "visible composer"),
    ("missing-live-tail", "live_tui", "with tail 'first-use native child tail'"),
    ("missing-reason", "terminal_serve", "canceled receipt reason 'background child canceled'"),
    ("empty-child-history", "terminal_serve", "child_run_history exact assistant tail"),
    ("wrong-child-history", "terminal_serve", "child_run_history exact assistant tail"),
    ("wrong-child-identity", "terminal_serve", "child 'disposable:1' with status"),
    ("stale-terminal-card", "terminal_tui", "in state 'canceled'"),
])
async def test_native_journey_rejects_old_production_signals(peer, monkeypatch, tmp_path, mutant, pending, error):
    history = "dict(role='assistant', content=[dict(type='text', text='first-use native child tail')])"
    changes = {
        "old-start-completed": ("child=row('running')", "child=row('completed')"),
        "missing-composer": (" › type a message...", "                      "),
        "missing-live-tail": ("│ first-use native child tail │", "│ child transcript unavailable │"),
        "missing-reason": ("text='background child canceled'", "text=''"),
        "empty-child-history": (history, ""),
        "wrong-child-history": (history, history.replace("tail'", "tail with extra text'")),
        "wrong-child-identity": ("child=row('canceled'), messages=[]", "child=dict(row('canceled'), run_id='other:1'), messages=[]"),
        "stale-terminal-card": ("draw('canceled')", "draw('canceled running')"),
    }
    if mutant != "none":
        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_BOOT", PEER.replace(*changes[mutant]))
    result, final, rows = await exercise(tmp_path, runner.native_child_cancel_scenario(), runner.Surface.TUI)
    assert final["cleanup"]["passed"], final
    if pending is not None:
        assert result.verdict == "FAIL", final
        assert final["assertions"][pending] == "pending"
        assert error in final["error"]["message"]
        assert final["error"]["expectation"]
        assert final["error"]["last_observation"]["value"]
        assert final["terminal_reason"] != "normal_exit"
        assert "owned peer stderr tail" in final["stderr_tail"]["product"]
        assert final["owned_before"][-1]["identity"]
        if mutant == "missing-live-tail":
            assert "child transcript unavailable" in final["error"]["last_observation"]["value"]
        return
    # The synthetic peer makes no provider requests: readiness is a public TUI signal.
    assert result.verdict == "PASS", final
    assert all(value == "passed" for value in final["assertions"].values())
    assert (tmp_path / "proof/tui-live.txt").exists()
    assert (tmp_path / "proof/tui-terminal.txt").exists()
    terminal, = (row["observation"]["value"] for row in rows if row.get("assertion") == "terminal_serve")
    assert terminal["receipt"]["text"] == "background child canceled"
    assert terminal["history"]["messages"][0]["content"][0]["text"] == "first-use native child tail"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ("wire.jsonl", "fixture_counter", "provider_request"))
async def test_fixture_proof_cannot_promote_assertion(peer, tmp_path, source):
    def prepare(ctx):
        ctx.pass_assertion(Check.FIRST, runner.Observation(source, "looks ready"))

    async def journey(ctx, obs):
        pytest.fail("fixture proof must be refused before launch")

    result, final, _ = await exercise(tmp_path, replace(scenario(journey), prepare=prepare))
    assert not result.claimed
    assert result.verdict == "FAIL", final
    assert final["error"]["message"] == f"unsupported proof source: {source}"
    assert final["assertions"] == {"first": "failed"}


@pytest.mark.asyncio
async def test_failed_journey_keeps_exact_error_stages_and_owned_evidence(peer, tmp_path):
    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())
        raise RuntimeError("send failed\nterminal reason from caller")

    result, final, rows = await exercise(tmp_path, scenario(journey))
    assert result.verdict == "FAIL"
    assert final["error"]["message"] == "send failed\nterminal reason from caller"
    assert "raise RuntimeError" in final["error"]["traceback"]
    assert final["terminal_reason"] == "serve_failed"
    assert "owned peer stderr tail" in final["stderr_tail"]["product"]
    assert [row["assertion"] for row in rows if "assertion" in row] == ["first"]
    assert final["owned_before"][0]["identity"][0] == os.getpid()
    assert final["owned_after"][0]["returncode"] == 0
    assert final["diagnostics"][0]["value"]["state"] == "idle"


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", ("none", "prefix", "all", "unknown", "duplicate"))
async def test_only_complete_closed_assertion_set_freezes_pass(peer, tmp_path, behavior):
    async def journey(ctx, obs):
        if behavior != "none":
            ctx.pass_assertion(Check.FIRST, await obs.status())
        if behavior == "all":
            ctx.pass_assertion(Check.SECOND, await obs.status())
        if behavior in ("duplicate", "unknown"):
            ctx.pass_assertion(Check.FIRST if behavior == "duplicate" else Check.UNKNOWN, await obs.status())

    result, final, rows = await exercise(tmp_path, scenario(journey, (Check.FIRST, Check.SECOND)))
    assert result.verdict == ("PASS" if behavior == "all" else "FAIL"), final
    assert final["assertions"]["second"] == ("passed" if behavior == "all" else "pending")
    if behavior in ("duplicate", "unknown"):
        assert final["error"]["message"].startswith(f"{behavior} assertion ID")
    assert rows[-2]["stage"] == "cleanup"
    with pytest.raises(FileExistsError):
        await asyncio.wait_for(runner.run(scenario(journey), tmp_path.resolve() / "proof", runner.Surface.SERVE), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ("preflight", "bind", "exec"))
async def test_claim_waits_for_actual_exec(peer, monkeypatch, tmp_path, where):
    def refuse(*args):
        raise OSError("synthetic refusal before product exec")

    if where == "preflight":
        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_revision", refuse)
    elif where == "bind":
        async def no_bind(*args, **kwargs):
            refuse()
        monkeypatch.setattr(runner._Provider, "start", no_bind)
    else:
        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_BOOT", "raise SystemExit(17)")

    async def journey(ctx, obs):
        pytest.fail("unexpected journey")

    result, final, _ = await exercise(tmp_path, scenario(journey))
    assert result.verdict == "FAIL"
    assert final["claim"] == "not_created"
    assert not (tmp_path / "proof/claim.json").exists()
    assert bool(final["owned_after"]) == (where == "exec")


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ("head", "import", "stderr", "socket"))
async def test_cleanup_and_recheck_veto_pass(peer, monkeypatch, tmp_path, change):
    boot = PEER
    if change == "stderr":
        boot = boot.replace("'owned peer stderr tail'", "'x'*70000 + 'tail'")
    elif change == "socket":
        boot = boot.replace(
            "await server.wait_closed()\n        path.unlink(missing_ok=True)",
            "await server.wait_closed()\n        path.unlink(missing_ok=True); socket.socket(socket.AF_UNIX).bind(str(path))",
        )
    # test-contract: seam inject fault or fake process at the real runner seam
    monkeypatch.setattr(runner, "_BOOT", boot)

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())
        if change == "head":
            # test-contract: seam inject fault or fake process at the real runner seam
            monkeypatch.setattr(runner, "_revision", lambda root: "changed-head")
        elif change == "import":
            # test-contract: seam inject fault or fake process at the real runner seam
            monkeypatch.setattr(runner, "_IMPORT", "print('/wrong/zeta/__init__.py')")

    result, final, _ = await exercise(tmp_path, scenario(journey))
    assert result.verdict == "FAIL", final
    assert final["assertions"]["first"] == "passed"
    assert result.terminal_reason == {"head": "revision_changed", "import": "wrong_import",
                                      "stderr": "evidence_truncated", "socket": "cleanup_unproven"}[change]
    if change == "stderr":
        assert len(final["stderr_tail"]["product"]) == runner.TAIL
        assert final["stderr_tail"]["product"].endswith("tail\n")


@pytest.mark.asyncio
async def test_environment_and_concurrent_input_order(peer, monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "HTTPS_PROXY", "AGY_TOKEN", "CODEX_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, "never-forward")

    async def journey(ctx, obs):
        one, two = await asyncio.wait_for(asyncio.gather(ctx.send_serve("one"), ctx.send_serve("two")), 10)
        ctx.pass_assertion(Check.FIRST, one)
        ctx.pass_assertion(Check.SECOND, two)

    result, final, rows = await exercise(tmp_path, scenario(journey, (Check.FIRST, Check.SECOND)))
    assert result.verdict == "PASS", final
    assert [r["observation"]["value"]["text"] for r in rows if r.get("input") == "serve_send"] == ["one", "two"]
    assert final["claim"] == "created"
    owned = json.loads((tmp_path / "proof/claim.json").read_bytes())
    assert owned["pid"] == final["owned_before"][0]["pid"]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase,sig", (("preflight", signal.SIGINT), ("serve", signal.SIGTERM),
                                       ("cleanup", signal.SIGHUP), ("freeze", signal.SIGINT)))
async def test_interruption_preserves_journal_and_cannot_freeze_pass(peer, monkeypatch, tmp_path, phase, sig):
    def send_signal():
        # Only the current test runner; the run has installed its own handler.
        os.kill(os.getpid(), sig)

    if phase == "preflight":
        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_revision", lambda root: send_signal() or "head")
    elif phase == "cleanup":
        close = runner._Provider.close

        async def interrupt_close(self):
            send_signal()
            await asyncio.wait_for(close(self), 10)

        monkeypatch.setattr(runner._Provider, "close", interrupt_close)
    elif phase == "freeze":
        original = runner._write

        def interrupt_freeze(path, data, **kwargs):
            original(path, data, **kwargs)
            if path.name == ".result.pending":
                send_signal()

        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_write", interrupt_freeze)

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())
        if phase == "serve":
            send_signal()
            await obs.status()

    result, final, rows = await exercise(tmp_path, scenario(journey))
    assert result.verdict == "FAIL", final
    assert result.terminal_reason == ("evidence_finalize_failed" if phase == "freeze" else f"{phase}_interrupted")
    assert final["verdict"] == "FAIL"
    assert final["cleanup"]["passed"], final
    assert final["claim"] == ("not_created" if phase == "preflight" else "created")
    if phase == "freeze":
        assert rows[-1]["terminal_reason"] == result.terminal_reason


@pytest.mark.asyncio
async def test_cleanup_refuses_changed_identity_without_signaling(peer, monkeypatch, tmp_path):
    boot = PEER.replace("loop.add_signal_handler(signal.SIGTERM, stop.set)",
                        "loop.add_signal_handler(signal.SIGTERM, lambda: print('unexpected TERM', file=sys.stderr))")
    boot = boot.replace("await writer.wait_closed()", "await writer.wait_closed(); asyncio.get_running_loop().call_later(0.25, stop.set)")
    # test-contract: seam inject fault or fake process at the real runner seam
    monkeypatch.setattr(runner, "_BOOT", boot)
    original = runner._identity

    def no_signal(*args):
        pytest.fail(f"sent a signal despite changed identity: {args}")

    # test-contract: fail at the actual direct/group signal seams
    monkeypatch.setattr(runner.os, "kill", no_signal)
    monkeypatch.setattr(runner.os, "killpg", no_signal)

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())

        def stale(pid):
            parent, group, birth = original(pid)
            return parent, group, birth + " stale"

        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_identity", stale)

    result, final, _ = await exercise(tmp_path, scenario(journey))
    assert result.terminal_reason == "cleanup_unproven", final
    assert final["verdict"] == "FAIL"
    assert "identity changed for direct PID" in final["error"]["message"]
    assert "unexpected TERM" not in final["stderr_tail"]["product"]


@pytest.mark.asyncio
@pytest.mark.parametrize("graceful, has_waitid", [(True, True), (False, True), (False, False)],
                         ids=("public-owner-close", "exact-group-fallback", "exact-pid-ps-fallback"))
async def test_product_descendant_cleanup(peer, monkeypatch, tmp_path, graceful, has_waitid):
    if not has_waitid:
        # test-contract: exercise Python versions without waitid on macOS
        monkeypatch.delattr(os, "waitid", raising=False)
    boot = PEER.replace("    global stop\n", '''    global stop
    descendant = await asyncio.wait_for(asyncio.create_subprocess_exec(
        sys.executable, '-c', 'import time; time.sleep(8)', stderr=sys.stderr), 2)
    assert os.getpgid(descendant.pid) == os.getpid()
    print(f'descendant {descendant.pid}', file=sys.stderr, flush=True)
''')
    if graceful:
        boot = boot.replace("        server.close()", '''        descendant.terminate()
        await asyncio.wait_for(descendant.wait(), 2)
        print('owner reaped descendant', file=sys.stderr, flush=True)
        server.close()''')
    else:
        # Exit on public close without settling the child. Its inherited
        # stderr holds the group open even after the leader becomes a zombie.
        boot = boot.replace("    print('owned peer stderr tail', file=sys.stderr)", "    os._exit(0)")
    # test-contract: seam inject a synthetic owner and record the real group signal
    monkeypatch.setattr(runner, "_BOOT", boot)
    original = os.killpg
    signals = []

    def killpg(group, sig):
        signals.append((group, sig))
        original(group, sig)

    monkeypatch.setattr(runner.os, "killpg", killpg)

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())

    result, final, _ = await exercise(tmp_path, scenario(journey))
    leader, = final["owned_after"]
    stderr = final["stderr_tail"]["product"]
    descendant = int(stderr.splitlines()[0].removeprefix("descendant "))
    if graceful:
        assert result.verdict == "PASS", final
        assert "owner reaped descendant" in stderr
        assert not signals
    else:
        assert result.verdict == "FAIL", final
        assert signals == [(leader["pid"], signal.SIGKILL)]
    assert final["cleanup"]["passed"], final
    assert leader["returncode"] is not None
    # A killed orphan may briefly be a zombie until its OS parent reaps it.
    observed = await asyncio.wait_for(asyncio.to_thread(
        subprocess.run, ["/bin/ps", "-p", str(descendant), "-o", "state="],
        capture_output=True, text=True, timeout=2, check=False), 10)
    assert not observed.stdout.strip() or observed.stdout.strip().startswith("Z")


class MemoryHTTP:
    def __init__(self):
        self.body = bytearray()

    def get_extra_info(self, name):
        assert name == "peername"
        return "127.0.0.1", 1

    def write(self, data):
        self.body.extend(data)

    async def drain(self):
        pass

    def close(self):
        pass

    async def wait_closed(self):
        pass


def post_chat(body):
    return (b"POST /api/chat HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n" + body)


async def exchange(provider, request):
    reader, writer = asyncio.StreamReader(limit=16384), MemoryHTTP()
    reader.feed_data(request)
    reader.feed_eof()
    await asyncio.wait_for(provider._serve(reader, writer), 10)
    header, body = bytes(writer.body).split(b"\r\n\r\n", 1)
    return header.split(b"\r\n")[0], body


@pytest.mark.asyncio
async def test_wire_requests_are_bounded_input_not_proof():
    provider = runner._Provider(lambda chat: runner.Reply(text=chat.messages[-1]["content"], hold=True))
    tags = b"GET /api/tags HTTP/1.1\r\n\r\n"
    chat = b'{"model":"qwen3:4b","stream":true,"messages":[{"role":"user","content":"prompt"}]}'
    for request in (tags, post_chat(chat), b"GET /api/show HTTP/1.1\r\n\r\n"):
        status, _ = await exchange(provider, request)
        assert status == b"HTTP/1.1 400 Bad Request"
    provider.prompt = provider.model_picker = True
    for request in (post_chat(b"[]"), post_chat(b'{"model":1,"model":2}'), post_chat(b'{"messages":NaN}'),
                    post_chat(chat.replace(b'"prompt"', b'0')), post_chat(b"x" * 1_048_577)[:100],
                    b"POST /api/chat HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
                    b"POST /api/chat HTTP/1.1\r\nX: " + b"x" * 17000 + b"\r\n\r\n"):
        status, _ = await exchange(provider, request)
        assert status == b"HTTP/1.1 400 Bad Request"
    status, raw = await exchange(provider, tags)
    assert status == b"HTTP/1.1 200 OK"
    assert json.loads(raw) == {"models": [{"name": "qwen3:4b"}]}
    status, raw = await exchange(provider, post_chat(chat))
    assert status == b"HTTP/1.1 200 OK"
    assert json.loads(raw) == {"done": False, "message": {"content": "prompt", "role": "assistant"}, "model": "qwen3:4b"}


@pytest.mark.asyncio
async def test_native_provider_commits_tail_before_holding_next_child_request():
    # Model the actual Ollama history ordering without a listener or product.
    provider = runner._Provider(runner.native_child_cancel_scenario().provider)
    provider.prompt = True

    async def chat(*messages):
        request = post_chat(json.dumps({"model": "qwen3:4b", "stream": True, "messages": messages}).encode())
        status, body = await exchange(provider, request)
        assert status == b"HTTP/1.1 200 OK"
        frame, = body.splitlines()
        return json.loads(frame)

    start = await chat({"role": "user", "content": "first-use-native-start"})
    agent, = start["message"]["tool_calls"]
    assert agent["function"]["name"] == "agent"
    child = {"role": "user", "content": agent["function"]["arguments"]["prompt"]}
    first = await chat(child)
    assert first["done"] is True
    assert first["message"]["content"] == "first-use native child tail"
    read, = first["message"]["tool_calls"]
    assert read["function"]["name"] == "read"
    held = await chat(child, first["message"], {"role": "tool", "tool_name": "read", "content": "private input"})
    assert held == {"done": False, "message": {"role": "assistant", "content": ""}, "model": "qwen3:4b"}


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt network rules")
async def test_sandbox_allows_assigned_port_but_not_another_owned_loopback_listener(peer, monkeypatch, tmp_path):
    with socket.socket() as allowed, socket.socket() as other:
        allowed.bind(("127.0.0.1", 0))
        allowed.listen()

        async def allowed_port(self):
            return allowed.getsockname()[1]

        monkeypatch.setattr(runner._Provider, "start", allowed_port)
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        probe = f'''
import errno, socket
with socket.create_connection(('127.0.0.1', int(os.environ['ZETA_OLLAMA_BASE_URL'].rsplit(':', 1)[1])), timeout=1):
    pass
try:
    with socket.create_connection(('127.0.0.1', {port}), timeout=1):
        raise AssertionError('sandbox permitted other port')
except OSError as exc:
    assert exc.errno in (errno.EPERM, errno.EACCES), exc
'''
        # test-contract: seam inject fault or fake process at the real runner seam
        monkeypatch.setattr(runner, "_BOOT", PEER.replace("os.write(fd,", probe + "\nos.write(fd,"))

        async def journey(ctx, obs):
            ctx.pass_assertion(Check.FIRST, await obs.status())

        result, final, _ = await exercise(tmp_path, scenario(journey))
        assert result.verdict == "PASS", final


@pytest.mark.asyncio
async def test_pre_spawn_signal_prevents_product_launch(peer, monkeypatch, tmp_path):
    launch = runner._Runtime.launch
    pipe = os.pipe
    fired = False

    async def launch_with_signal(self, *args):
        def pipe_with_signal():
            nonlocal fired
            if not fired:
                fired = True
                signal.raise_signal(signal.SIGHUP)
            return pipe()

        # test-contract: seam inject a real signal at direct-launch pipe setup
        with monkeypatch.context() as patch:
            patch.setattr(os, "pipe", pipe_with_signal)
            await launch(self, *args)

    monkeypatch.setattr(runner._Runtime, "launch", launch_with_signal)

    async def journey(ctx, obs):
        pytest.fail("interrupted launch must not reach the journey")

    result, final, _ = await exercise(tmp_path, scenario(journey))
    assert fired
    assert final["owned_after"] == [], final
    assert final["owned_before"] == []
    assert result.verdict == "FAIL"
    assert result.terminal_reason == "preflight_interrupted"
    assert final["claim"] == "not_created"
    assert not (tmp_path / "proof/claim.json").exists()
    assert final["cleanup"] == {"passed": True, "errors": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", (runner.Stage.STARTUP, runner.Stage.SHUTDOWN))
async def test_interruption_at_owned_process_transitions(peer, monkeypatch, tmp_path, stage):
    if stage is runner.Stage.SHUTDOWN:
        probe = '''
os.umask(0o022)
bind = socket.socket.bind
start = asyncio.start_unix_server

def observe_bind(sock, address):
    bind(sock, address)
    mode = pathlib.Path(address).lstat().st_mode & 0o777
    print(f'serve socket bound at mode {mode:03o}', file=sys.stderr)

async def observe_handoff(rpc, path=None, *, sock=None):
    server = await start(rpc, path, sock=sock)
    address = pathlib.Path(server.sockets[0].getsockname())
    if address.lstat().st_mode & 0o077:
        await asyncio.wait_for(stop.wait(), 10)
    return server

socket.socket.bind = observe_bind
asyncio.start_unix_server = observe_handoff
'''
        # test-contract: seam hold an unsafe listener at handoff until runner cleanup, not a timed race
        monkeypatch.setattr(runner, "_BOOT", PEER.replace("asyncio.run(main())", probe + "\nasyncio.run(main())"))

    enter = runner._Evidence.enter  # test-contract: seam interrupt real stage entry, not a synthetic verdict

    def interrupt(self, current):
        enter(self, current)
        if current is stage:
            os.kill(os.getpid(), signal.SIGHUP)

    monkeypatch.setattr(runner._Evidence, "enter", interrupt)  # test-contract: seam deliver a real signal

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())

    result, final, _ = await exercise(tmp_path, scenario(journey))
    assert result.verdict == "FAIL"
    reason = "preflight_interrupted" if stage is runner.Stage.STARTUP else "shutdown_interrupted"
    assert result.terminal_reason == reason, final["error"]
    if stage is runner.Stage.SHUTDOWN:
        assert "serve socket bound at mode 600" in final["stderr_tail"]["product"]
    assert final["cleanup"]["passed"], final
    assert all(item["returncode"] is not None for item in final["owned_after"])


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin returns EPERM for a zombie-only group")
async def test_shutdown_interruption_allows_public_owner_to_finish(peer, monkeypatch, tmp_path):
    from zeta.core.process.child_exit import observe_child_exit

    wait_eof = runner._Owned.wait_stderr_eof
    interrupted = False

    async def interrupt_after_exit(owner):
        nonlocal interrupted
        await wait_eof(owner)
        if not interrupted:
            interrupted = True
            await asyncio.wait_for(asyncio.to_thread(observe_child_exit, owner.process.pid), 10)
            os.kill(os.getpid(), signal.SIGHUP)
            # Let the runner's signal callback execute before the direct reap.
            checkpoint = asyncio.Event()
            asyncio.get_running_loop().call_soon(checkpoint.set)
            await asyncio.wait_for(checkpoint.wait(), 10)

    # test-contract: deliver a real interruption while the exited leader is still unreaped
    monkeypatch.setattr(runner._Owned, "wait_stderr_eof", interrupt_after_exit)

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())

    result, final, _ = await exercise(tmp_path, scenario(journey))
    assert result.verdict == "FAIL"
    assert result.terminal_reason == "shutdown_interrupted"
    assert final["cleanup"] == {"passed": True, "errors": []}, final
    assert final["owned_after"][0]["returncode"] == 0
    assert "owned peer stderr tail" in final["stderr_tail"]["product"]


@pytest.mark.parametrize("boundary, code, reason", [
    ("takeover-pending", 2, "preflight_interrupted"),
    ("pre-evidence", 2, "preflight_interrupted"),
    ("claim-open", 1, "startup_failed"),
    ("claim-short-write", 1, "startup_failed"),
    ("claim-fsync", 1, "startup_failed"),
    ("finalize-journal", 1, "evidence_finalize_failed"),
    ("result-write", 1, "evidence_finalize_failed"),
    ("result-file-fsync", 1, "evidence_finalize_failed"),
    ("result-rename", 1, "evidence_finalize_failed"),
    ("result-dir-fsync", 1, "evidence_finalize_failed"),
    ("before-release", 1, "evidence_finalize_failed"),
    ("release-pending", 1, "evidence_finalize_failed"),
    ("reentry", 0, "normal_exit"),
])
def test_attempt_boundaries(peer, monkeypatch, tmp_path, boundary, code, reason):
    path = tmp_path.resolve() / "proof"
    fired = False
    previous_deliveries = []
    sig = signal.SIGHUP
    write, rename, sync = runner._write, os.replace, runner._sync_dir
    freeze = runner._Evidence.freeze
    fsync = os.fsync
    set_handler, set_mask = signal.signal, signal.pthread_sigmask

    def interrupt():
        nonlocal fired
        if not fired:
            fired = True
            signal.raise_signal(sig)

    def write_at_boundary(destination, data, **kwargs):
        if destination.name == "claim.json" and boundary.startswith("claim-"):
            with monkeypatch.context() as patch:
                if boundary == "claim-open":
                    def denied(*args):
                        raise OSError("claim open failed")
                    patch.setattr(os, "open", denied)
                elif boundary == "claim-short-write":
                    patch.setattr(os, "write", lambda fd, raw: 0)
                else:
                    def unsynced(fd):
                        raise OSError("claim fsync failed")
                    patch.setattr(os, "fsync", unsynced)
                return write(destination, data, **kwargs)
        if destination == path / "journal.jsonl":
            if boundary == "pre-evidence" and not kwargs:
                interrupt()
            if boundary == "finalize-journal" and data and json.loads(data)["stage"] == runner.Stage.FINALIZE:
                interrupt()
        if boundary == "result-file-fsync" and destination == path / ".result.pending":
            with monkeypatch.context() as patch:
                def signal_at_fsync(fd):
                    fsync(fd)
                    interrupt()
                patch.setattr(os, "fsync", signal_at_fsync)
                return write(destination, data, **kwargs)
        write(destination, data, **kwargs)
        if boundary == "result-write" and destination == path / ".result.pending":
            interrupt()

    def rename_at_boundary(source, destination):
        rename(source, destination)
        if boundary == "result-rename" and destination == path / "result.json":
            interrupt()

    def sync_at_boundary(directory):
        sync(directory)
        if boundary == "result-dir-fsync" and directory == path and (path / "result.json").exists():
            interrupt()

    def freeze_at_boundary(self, *args):
        freeze(self, *args)
        if boundary == "before-release":
            interrupt()

    def handler_at_boundary(signum, handler):
        if boundary == "takeover-pending" and signum == signal.SIGTERM:
            interrupt()
        return set_handler(signum, handler)

    def mask_at_boundary(how, signals):
        previous = set_mask(how, signals)
        if boundary == "release-pending" and how == signal.SIG_BLOCK and (path / "result.json").exists():
            interrupt()
        return previous

    async def journey(ctx, obs):
        if boundary == "reentry":
            with pytest.raises(runner.RunnerError, match="already owns"):
                await asyncio.wait_for(runner.run(selected, path.with_name("reentry"), runner.Surface.SERVE), 10)
        ctx.pass_assertion(Check.FIRST, await obs.status())

    selected = scenario(journey)
    # test-contract: inject only at real publication operations; use synthetic peer through the CLI and public run
    monkeypatch.setattr(runner, "_write", write_at_boundary)  # test-contract: durability inject claim/result writes
    monkeypatch.setattr(os, "replace", rename_at_boundary)
    monkeypatch.setattr(runner, "_sync_dir", sync_at_boundary)  # test-contract: durability inject after actual fsync
    monkeypatch.setattr(runner._Evidence, "freeze", freeze_at_boundary)
    monkeypatch.setattr(runner, "native_child_cancel_scenario", lambda: selected)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--scenario", "native-child-cancel",
                                   "--surface", "serve", "--evidence", str(path)])
    def caller_handler(signum, _frame):
        previous_deliveries.append(signum)

    original = signal.signal(sig, caller_handler)
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    # test-contract: send real signals during the main-thread signal mask transitions
    monkeypatch.setattr(signal, "signal", handler_at_boundary)
    monkeypatch.setattr(signal, "pthread_sigmask", mask_at_boundary)
    try:
        exit_code = runner.main()
        final_path = path / "result.json"
        assert final_path.is_file(), "attempt did not retain a result"
        final = json.loads(final_path.read_bytes())
        preflight = code == 2
        assert final["claim"] == ("not_created" if preflight else "created")
        assert final["verdict"] == ("PASS" if code == 0 else "FAIL")
        assert exit_code == code
        assert final["terminal_reason"] == reason
        assert final["cleanup"] == {"passed": True, "errors": []}
        assert not (path / ".result.pending").exists()
        assert bool(final["owned_after"]) == (not preflight)
        assert all(item["returncode"] is not None for item in final["owned_after"])
        if not boundary.startswith("claim-") and boundary != "reentry":
            assert fired, f"signal boundary was not exercised: {boundary}"
        assert not previous_deliveries
        assert signal.getsignal(sig) is caller_handler
        assert signal.pthread_sigmask(signal.SIG_BLOCK, set()) == mask
        signal.raise_signal(sig)
        assert previous_deliveries == [sig]
        if boundary == "reentry":
            assert not path.with_name("reentry").exists()
            assert runner.main() == 2  # exclusive evidence directory, no second attempt
            assert json.loads(final_path.read_bytes()) == final
    finally:
        set_handler(sig, original)


@pytest.mark.asyncio
async def test_interrupted_journal_append_cannot_freeze_pass(peer, monkeypatch, tmp_path):
    write = runner._write  # test-contract: durability inject real journal write failure after a passed row

    def interrupted_write(path, data, **kwargs):
        if path.name == "journal.jsonl" and b'"assertion": "second"' in data:
            raise OSError("second assertion journal fsync failed")
        write(path, data, **kwargs)

    monkeypatch.setattr(runner, "_write", interrupted_write)  # test-contract: durability fault-inject journal append

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())
        ctx.pass_assertion(Check.SECOND, await obs.status())

    result, final, rows = await exercise(tmp_path, scenario(journey, (Check.FIRST, Check.SECOND)))
    assert result.verdict == "FAIL"
    assert final["error"]["message"] == "second assertion journal fsync failed"
    assert final["assertions"] == {"first": "passed", "second": "pending"}
    assert [row["assertion"] for row in rows if "assertion" in row] == ["first"]
    assert final["cleanup"]["passed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "retained", "cosmetic", "wrong-title", "wrong-handle", "missing-handle", "wrong-state",
    "false-state-token", "stale-running", "wrong-reason", "wrong-tail", "earlier-receipt",
])
async def test_native_terminal_card_from_retained_pane(case):
    fixtures = Path(__file__).with_name("fixtures") / "first_use_runner"
    live = (fixtures / "pr1922-live.txt").read_text()
    terminal = (fixtures / "pr1922-terminal.txt").read_text()
    changes = {
        "cosmetic": ("child :1 · canceled · 1 turns", "child  :1  ·  canceled  ·  1 turn"),
        "wrong-title": ("child :1 · canceled", "child extra :1 · canceled"),
        "wrong-handle": ("child :1 · canceled", "child :10 · canceled"),
        "missing-handle": ("child :1 · canceled", "child · canceled"),
        "wrong-state": (":1 · canceled · 1 turns", ":1 · completed · 1 turns"),
        "false-state-token": (":1 · canceled · 1 turns", ":1 · not canceled · 1 turns"),
        "stale-running": (":1 · canceled · 1 turns", ":1 · canceled · running"),
        "wrong-reason": ("│ background child canceled", "│ reason: background child canceled"),
        "wrong-tail": ("assistant: first-use native child tail", "assistant: first-use native child tail extra"),
    }
    if case in changes:
        before, after = changes[case]
        assert before in terminal
        terminal = terminal.replace(before, after, 1)
    elif case == "earlier-receipt":
        terminal = (fixtures / "earlier-completion.txt").read_text()

    # Replay only observations in memory; never start a runner attempt or a peer.
    runtime = SimpleNamespace(evidence=SimpleNamespace(enter=Mock()), retry=AsyncMock(
        side_effect=runner.RunnerError("no more retained panes"),
    ))
    tui = runner.TuiObserver(runtime)
    runtime.tmux_command = Mock(return_value=live)
    runtime.observe = runner.Observation
    started = runner.Observation(runner.Source.CHILD_LIST, {"run_id": "retained-session:1"})
    terminal_serve = runner.Observation(runner.Source.CHILD_HISTORY, {
        "receipt": {"text": "background child canceled"},
        "history": {"messages": [{"role": "assistant", "content": [
            {"type": "text", "text": "first-use native child tail"},
        ]}]},
    })
    serve = SimpleNamespace(wait_started=AsyncMock(return_value=started), wait_running=AsyncMock(),
                            wait_cancel_result=AsyncMock(), wait_terminal=AsyncMock(return_value=terminal_serve))

    async def submit(text):
        if text == "first-use-native-cancel":
            runtime.tmux_command.return_value = terminal

    ctx = SimpleNamespace(serve=AsyncMock(return_value=serve), submit_tui=submit, pass_assertion=Mock())
    try:
        await asyncio.wait_for(runner.native_child_cancel_scenario().journey(ctx, tui), 10)
    except runner.RunnerError as exc:
        assert case not in {"retained", "cosmetic"}, f"retained terminal card rejected: {exc}"
        assert exc.last == runner.Observation(runner.Source.TUI, terminal)
        assert "in state 'canceled'" in exc.expectation
    else:
        assert case in {"retained", "cosmetic"}, f"invalid terminal card accepted: {case}"
        ctx.pass_assertion.assert_any_call(runner._Native.TERMINAL_TUI, runner.Observation(runner.Source.TUI, terminal))


def agy_row(child, run_id, state="running", *, elapsed=0.2, step="turn 1: thinking"):
    row = {"run_id": run_id, "execution_kind": "external", "harness": "agy", "model": "gemini-4-neon-high",
               "session_id": "disposable", "parent_run_id": None, "description": child.description, "status": state,
               "accepts_follow_ups": False, "elapsed_seconds": elapsed, "current_step": step,
               "turns_used": 0, "tool_count": 0, "finished_at": None}
    # Terminal rows keep the last live step; the shapes match test_agy_journey_accepts_real_product_shapes.
    if state == "completed":
        row.update(finished_at="2026-12-06T00:00:00Z", turns_used=1, tool_count=1, final_result=(
            "offline agy result · 1 turns · 0.2s · 1 tool calls · error=false · canceled=false"))
    elif state == "canceled":
        row.update(finished_at="2026-12-06T00:00:00Z", final_result=(
            "background child canceled · 0 turns · 0.1s · 0 tool calls · error=false · canceled=true"))
    return row


def agy_history(child, *, completed=False):
    text = f"Run the one-shot offline task.\n\n{child.task}"
    messages = [{"id": f"user-{child.terminal}", "role": "user", "content": [{"type": "text", "text": text}]}]
    if completed:
        messages.append({"id": "assistant-1", "role": "assistant", "content": [{"type": "text", "text": "offline agy result"}]})
    return {"messages": messages, "next_offset": None}


def agy_card(child, state):
    description = f"{runner._AGY_PRESET} · {child.description}"
    user = ["user: Run the one-shot offline task.", f"user: {child.task}"]
    if state == "running":
        lines = [f"{description} (agy) · 0.2s · gemini-4-neon-high · running",
                 "turn 1: thinking", *user]
    elif state == "completed":
        # A completed card folds to its header line; its completion box keeps the result.
        lines = [f"complete ← {child.description} :1 (agy) · completed · 1 turn · 0.1s",
                 "model: gemini-4-neon-high", "offline agy result"]
        return (f"  {description} :1 (agy) · completed · 1 turn · 0.2s · 1 tool call · gemini-4-neon-high\n"
                "  ╭─╮\n" + "".join(f"  │ {line} │\n" for line in lines) + "  ╰─╯\n")
    else:
        lines = [f"{description} :2 (agy) · canceled · 0 turns · 0.2s · 0 tool calls · gemini-4-neon-high",
                 "background child canceled", *user]
    return "  ╭─╮\n" + "".join(f"  │ {line} │\n" for line in lines) + "  ╰─╯\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_mutation", ["legacy-result-only", "is-error", "wrong-tool", "wrong-call-id"])
async def test_agy_journey_rejects_invalid_cancel_confirmation(tmp_path, monkeypatch, cancel_mutation):
    scenario = runner.agy_offline_scenario()
    root = tmp_path.resolve()
    evidence = runner._Evidence(root / "proof", SCRIPT.parents[1], scenario.name)
    runtime = runner._Runtime(SCRIPT.parents[1], root / "private", evidence, scenario)
    runtime.private.mkdir()
    runtime.environment(12345)
    ctx = runner.RunContext(runtime, scenario)
    scenario.prepare(ctx)
    tui = runner.TuiObserver(runtime)
    obs = runtime.observe
    monkeypatch.setattr(tui, "wait_ready", AsyncMock(return_value=obs(runner.Source.TUI, "ready")))
    serve = runner.ServeObserver(runtime, None, None, "disposable")
    runtime.peer = serve
    complete, cancel = COMPLETE, CANCEL
    first, second = "disposable:1", "disposable:2"
    child, run_id, state, cancellation = complete, first, "running", False
    calls, launched = [], []

    async def submit(text):
        nonlocal child, run_id, state, cancellation
        reply = scenario.provider(runner.Chat(({"role": "user", "content": text},)))
        calls.append(reply.tool)
        if reply.tool == "agent":
            child, run_id = (complete, first) if len(calls) == 1 else (cancel, second)
            assert reply.arguments == {"prompt": child.task, "description": child.description, "cwd": str(runtime.cwd),
                                           "preset": "agy-first-use", "background": True, "model": "gemini-4-neon-high"}
            launched.append({"role": "assistant", "content": [{"type": "tool_use", "tool_call": {
                "id": f"agent-{len(calls)}", "name": "agent", "arguments": reply.arguments}}]})
            record = Path(runtime.env["ZETA_HOME"]) / f"sessions/{len(calls)}/external-process.lock"
            record.parent.mkdir(parents=True)
            record.write_text(json.dumps({"run_id": run_id, "harness": "agy", "pid": 4242, "pgid": 4242,
                                          "sid": 4242, "birth": [1, 2]}))
            state = "running"
        else:
            assert reply.arguments == {"handle": second}
            cancellation = True

    async def rpc(method, **params):
        nonlocal state
        assert params["session_id"] == "disposable"
        if method == "session_history_and_subscribe":
            started = agy_row(child, run_id, elapsed=0.0, step="starting")
            messages = [*launched, {"event": "child_started", "run_id": run_id, "child": started}]
            if cancellation or (child is complete and (runtime.cwd / "release-first-use").exists()):
                state = child.terminal
                messages.append({"event": "child_ended", "run_id": run_id, "child": agy_row(child, run_id, state)})
            if cancellation:
                structured = {"handle": second, "status": "cancellation_confirmed"}
                if cancel_mutation == "legacy-result-only":
                    messages.append({"tool_result": {"structured_content": structured}})
                else:
                    call = {"id": "cancel-call", "name": "agent_status" if cancel_mutation == "wrong-tool" else "agent_cancel",
                            "arguments": {"handle": second}}
                    result = {"tool_call_id": "other-call" if cancel_mutation == "wrong-call-id" else "cancel-call",
                              "is_error": cancel_mutation == "is-error", "content": f"agent cancellation confirmed: {second}",
                              "structured_content": structured}
                    messages.extend([
                        {"role": "assistant", "content": [{"type": "tool_use", "tool_call": call}]},
                        {"role": "tool_result", "tool_result": result},
                    ])
            return {"messages": messages}
        row = agy_row(child, run_id, state)
        row.pop("final_result", None)  # only the child_ended row carries the terminal result
        if method == "child_run_list":
            return {"runs": [row]}
        assert params["run_id"] == run_id
        if method == "child_run_events":
            return {"child": row}
        assert method == "child_run_history"
        return agy_history(child, completed=state == "completed")

    # test-contract: seam feed witnessed captures and RPC replies, with no live runtime
    monkeypatch.setattr(tui, "capture", lambda: obs(runner.Source.TUI, agy_card(child, state)))
    monkeypatch.setattr(ctx, "submit_tui", submit)
    # test-contract: seam feed production-shaped RPC replies without starting serve
    monkeypatch.setattr(serve, "_rpc", rpc)
    with pytest.raises(runner.RunnerError, match="invalid agent_cancel confirmation"):
        await asyncio.wait_for(scenario.journey(ctx, tui), 10)
    rows = [json.loads(line) for line in (evidence.path / "journal.jsonl").read_text().splitlines()]
    assert runner._Agy.CANCEL_RESULT not in [row["assertion"] for row in rows if "assertion" in row]


class _RunnerParent(OfflineBackend):
    """Parent model that answers with the agy scenario's own provider."""

    def __init__(self, provider):
        self.provider = provider
        self.calls = itertools.count(1)
        self.woken_by: list[object] = []  # every child notice that reached the parent model

    @owned_completion
    async def complete(self, messages, tool_schemas):
        self.woken_by += [n.get("description") for n in messages[-1].metadata.get("notifications", ())]
        names = {block.tool_call.id: block.tool_call.name for message in messages
                 for block in message.content if isinstance(block, ToolUseContent)}
        chat = [{"role": "tool", "tool_name": names.get(message.tool_result.tool_call_id)}
                if message.tool_result is not None else
                {"role": "user", "content": "".join(b.text for b in message.content if isinstance(b, TextContent))}
                for message in messages if message.tool_result is not None or message.role is MessageRole.USER]
        reply = self.provider(runner.Chat(tuple(chat)))
        block = (ToolUseContent(ToolCall(f"parent-{next(self.calls)}", reply.tool, reply.arguments))
                 if reply.tool else TextContent(reply.text))
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(role=MessageRole.ASSISTANT, content=[block]))


@pytest.mark.asyncio
async def test_agy_journey_accepts_real_product_shapes(tmp_path, monkeypatch):
    # The whole agy journey and its oracles run against the real serve, child
    # lifecycle, ACP fixture peer, and TUI transcript: no hand-made shapes.
    scenario = runner.agy_offline_scenario()
    root = tmp_path.resolve()
    evidence = runner._Evidence(root / "proof", SCRIPT.parents[1], scenario.name)
    runtime = runner._Runtime(SCRIPT.parents[1], root / "private", evidence, scenario)
    runtime.private.mkdir()
    runtime.environment(12345)
    ctx = runner.RunContext(runtime, scenario)
    scenario.prepare(ctx)
    home = Path(runtime.env["ZETA_HOME"])
    parent = _RunnerParent(scenario.provider)
    async with _session(home, parent) as (server, _client, session_id):
        # The runner's own observer connection and hello, as ctx.serve(history_fidelity=True) sends them.
        serve = runtime.peer = runner.ServeObserver(
            runtime, *await asyncio.open_unix_connection(server.socket_path, limit=runner.JOURNAL), session_id)
        features = [*runner._FEATURES, "session_history_fidelity"]
        hello = await serve._rpc("hello", protocol_version="1.2", features=features, role="observer")
        assert set(features[1:]) <= set(hello["capabilities"]["features"]), hello
        loop = server.controllers.attached().runtime.loop
        app = TUIApp(loop, provider="codex", model="offline", console=Console(file=StringIO(), width=160))
        # test-contract: seam select the full-screen render target without starting a prompt session
        monkeypatch.setattr(app, "_full_screen_active", lambda: True)
        sink = loop._background_event_sink
        receipts: list[object] = []  # the agy children's client frames, in the order the TUI received them
        first_receipt = asyncio.Event()

        def publish(event):
            sink(event)
            app._handle_background_event(event)
            if event.type is StreamEventType.AGENT_NOTIFICATION and event.data.get("kind") == "agent_completion":
                receipts.append(event.data.get("description"))
                first_receipt.set()

        loop.set_background_event_sink(publish)
        stop_watch = app._presenter.watch_child_activity(session_id, app._invalidate_background_prompt)
        tui = runner.TuiObserver(runtime)
        # test-contract: seam the TUI frame is the real transcript render, not a tmux pane
        monkeypatch.setattr(tui, "capture", lambda: runtime.observe(
            runner.Source.TUI, Text.from_ansi(app._transcript.render(160)).plain))
        monkeypatch.setattr(tui, "wait_ready", AsyncMock(return_value=runtime.observe(runner.Source.TUI, "ready")))

        turns = {"open": 0, "max": 0}
        consume = app._consume_turn

        async def counted_turn(*args, **kwargs):
            turns["open"] += 1
            turns["max"] = max(turns["max"], turns["open"])
            try:
                return await consume(*args, **kwargs)
            finally:
                turns["open"] -= 1

        # test-contract: seam count the TUI's parent turns at the one method every turn runs through
        monkeypatch.setattr(app, "_consume_turn", counted_turn)

        async def submit_tui(text):
            if text == "first-use-agy-canceled":
                # A root child's success is board-only: its client frame, not a parent wake, precedes the next prompt.
                await await_or_fail(first_receipt.wait(), what="the first child's receipt frame")
            await app._submissions.submit_text(text)

        # test-contract: seam typed input enters the TUI's own submission pipeline instead of a PTY
        monkeypatch.setattr(ctx, "submit_tui", submit_tui)
        try:
            await asyncio.wait_for(scenario.journey(ctx, tui), 60)
        finally:
            (runtime.cwd / "release-first-use").touch()
            stop_watch()
            serve.close()
            loop.set_background_event_sink(sink)
            await close_owned_app(app)
    # Success and cancel reach the TUI exactly once each and never wake the root model; turns never overlap.
    assert receipts == ["agy complete", "agy cancel"] and parent.woken_by == [] and turns["max"] == 1
    rows = [json.loads(line) for line in (evidence.path / "journal.jsonl").read_text().splitlines()]
    assert [row["assertion"] for row in rows if "assertion" in row] == list(runner._Agy)
    # The parent's own agent calls, with their explicit model, are journaled from serve history.
    calls = [row["parent_call"] for row in rows if "parent_call" in row]
    assert [(call["name"], call["arguments"]["description"], call["arguments"]["model"]) for call in calls] == [
        ("agent", "agy complete", "gemini-4-neon-high"), ("agent", "agy cancel", "gemini-4-neon-high")]
    captures = [row["observation"] for row in rows if "capture" in row.get("observation", {})]
    assert len(captures) == 4
    for capture in captures:
        assert capture["sha256"] == hashlib.sha256((evidence.path / capture["capture"]).read_bytes()).hexdigest()
    assert [set(row["agy_leader"]) for row in rows if "agy_leader" in row] == [{"pid", "pgid", "start"}] * 2


@pytest.mark.parametrize(("key", "value"), [
    ("run_id", None), ("run_id", "disposable:2"), ("session_id", "stale"), ("execution_kind", "native"),
    ("harness", "other"), ("model", "gemini-4-neon-low"), ("model", None), ("status", "completed"),
    ("elapsed_seconds", float("nan")), ("elapsed_seconds", float("inf")), ("elapsed_seconds", -1),
    ("elapsed_seconds", "0.2"), ("elapsed_seconds", True), ("current_step", "unknown"),
    ("current_step", " "), ("turns_used", True), ("tool_count", -1), ("tool_count", "0"),
    ("terminal_error", {}), ("finished_at", 12),
])
def test_agy_rejects_invalid_serve_row(key, value):
    child = COMPLETE
    row = agy_row(child, "disposable:1")
    if value is None:
        del row[key]
    else:
        row[key] = value
    obs = runner.Observation(runner.Source.CHILD_LIST, row)
    with pytest.raises(runner._WaitError) as caught:
        runner._require_agy_row(obs, "disposable:1", "running", child)
    assert caught.value.last is obs


@pytest.mark.parametrize("value", [None, "offline agy result stale", "background child canceled",
                                  "offline agy result · 1 turns · 0.2s · 1 tool calls · error=true · canceled=false"])
def test_agy_requires_exact_terminal_result(value):
    child = COMPLETE
    row = agy_row(child, "disposable:1", "completed")
    row.pop("final_result")
    if value is not None:
        row["final_result"] = value
    obs = runner.Observation(runner.Source.CHILD_EVENTS, row)
    with pytest.raises(runner._WaitError, match="final_result"):
        runner._require_agy_row(obs, "disposable:1", "completed", child, result=True)


@pytest.mark.parametrize("mutation", ["role", "block", "text", "duplicate", "missing-id", "stale", "missing-user"])
def test_agy_rejects_invalid_child_history(mutation):
    child = COMPLETE
    value = agy_history(child, completed=True)
    user, assistant = value["messages"]
    if mutation == "role":
        assistant["role"] = "system"
    elif mutation == "block":
        assistant["content"][0]["type"] = "thinking"
    elif mutation == "text":
        assistant["content"][0]["text"] += " extra"
    elif mutation == "duplicate":
        assistant["id"] = user["id"]
    elif mutation == "missing-id":
        del assistant["id"]
    elif mutation == "stale":
        child = CANCEL
        value["messages"].pop()
    else:
        child = CANCEL
        value["messages"].clear()
    obs = runner.Observation(runner.Source.CHILD_HISTORY, value)
    with pytest.raises(runner._WaitError) as caught:
        runner._require_agy_history(obs, child, completed=child is COMPLETE)
    assert caught.value.last is obs


@pytest.mark.parametrize(("state", "old", "new"), [
    ("running", "gemini-4-neon-high", "gemini-4-neon-low"), ("running", " · gemini-4-neon-high", ""),
    ("running", " · running", " · not running"), ("running", "0.2s", "0.0s"),
    ("running", "0.2s", "NaNs"), ("running", " · 0.2s", ""), ("running", " (agy)", ""),
    ("running", "agy complete", "agy complete extra"), ("running", "turn 1: thinking", "starting"),
    ("running", "first-use-agy-complete-task", "wrong task"), ("running", "╰─╯", "---"),
    ("completed", " · completed", " · canceled"), ("completed", " :1", " :10"),
    ("completed", " :1", ""), ("completed", "offline agy result", "offline agy result extra"),
    ("canceled", "background child canceled", "background child canceled extra"),
    ("canceled", "first-use-agy-cancel-task", "first-use-agy-complete-task"),
])
def test_agy_rejects_invalid_tui_card(state, old, new):
    child, run_id = (CANCEL, "disposable:2") if state == "canceled" else (COMPLETE, "disposable:1")
    pane = agy_card(child, state)
    assert old in pane
    assert not runner._agy_card(runner.Observation(runner.Source.TUI, pane.replace(old, new)), child, run_id, state,
                            "offline agy result" if state == "completed" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", ["failed", "completed"])
async def test_agy_running_card_wait_fails_fast_on_terminal_card_and_keeps_frames(tmp_path, monkeypatch, ended):
    # Rehearsal 2: the peer exited at 25 s while the runner waited 1800 s for a running card.
    child = COMPLETE
    evidence = runner._Evidence(tmp_path.resolve() / "proof", SCRIPT.parents[1], "agy-offline")
    runtime = runner._Runtime(SCRIPT.parents[1], tmp_path / "private", evidence, runner.agy_offline_scenario())
    tui = runner.TuiObserver(runtime)
    live = agy_card(child, "running").replace("turn 1: thinking", "child transcript unavailable")
    # A failed card stays open, so its header is inside the box.
    failed = (f"  ╭─╮\n  │ {runner._AGY_PRESET} · {child.description} :1 (agy) · failed · 1 turn · 0.2s"
              " · 1 tool call · gemini-4-neon-high │\n  │ child failed │\n  ╰─╯\n")
    # A completed card folds to its unboxed header line.
    failed = failed if ended == "failed" else agy_card(child, "completed")
    frames = iter([live, live, failed])
    # test-contract: seam feed witnessed panes without tmux; the last pane repeats
    monkeypatch.setattr(tui, "capture", lambda: runtime.observe(runner.Source.TUI, next(frames, failed)))
    with pytest.raises(runner._WaitError) as caught:
        await asyncio.wait_for(runner._wait_agy_card(tui, child, "disposable:1", "running", None, 2), hang_guard(10))
    assert f"TUI shows the run terminal: {ended}" in str(caught.value)
    assert caught.value.last.value == failed
    rows = [json.loads(line) for line in evidence.journal.read_text().splitlines()]
    assert [row["observation"]["value"] for row in rows if row["outcome"] == "observed"] == [live]


@pytest.mark.parametrize("unsafe", [None, "profile", "fixture", "python", "project"])
def test_agy_preparation_is_disposable(tmp_path, monkeypatch, unsafe):
    scenario = runner.agy_offline_scenario()
    root = tmp_path.resolve()
    checkout = root / "checkout"
    fixture = checkout / "tests/fixtures/acp_agent.py"
    fixture.parent.mkdir(parents=True)
    outside = root / "outside"
    outside.mkdir()
    if unsafe == "fixture":
        fixture.symlink_to(SCRIPT.parents[1] / "tests/fixtures/acp_agent.py")
    else:
        fixture.touch()
    private = root / "private"
    private.mkdir()
    runtime = runner._Runtime(checkout, private, None, scenario)
    runtime.environment(12345)
    home = private / "zeta"
    if unsafe == "profile":
        (home / "agents").symlink_to(outside, target_is_directory=True)
    if unsafe == "project":
        runtime.cwd.rmdir()
        runtime.cwd.symlink_to(outside, target_is_directory=True)
    if unsafe == "python":
        monkeypatch.setattr(sys, "executable", "/bin/sh")
    if unsafe:
        with pytest.raises(runner.RunnerError, match="unsafe"):
            scenario.prepare(runner.RunContext(runtime, scenario))
        assert not list(outside.iterdir())
        assert not (home / "acp.json").exists()
        return
    scenario.prepare(runner.RunContext(runtime, scenario))
    profile = home / "agents/agy-first-use.md"
    assert "\nname: agy-first-use\n" in profile.read_text()
    assert "\nharness: agy\naccepts_follow_ups: false\n" in profile.read_text()
    config = home / "acp.json"
    assert json.loads(config.read_text()) == {"agents": {
        "agy": {"command": sys.executable, "args": [str(fixture), "first-use"]},
    }}
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in (profile, config))
    assert not list(runtime.cwd.iterdir()) and not list((private / "home").iterdir())


def test_agy_cli_has_one_canonical_name(tmp_path, monkeypatch, capsys):
    dispatch = AsyncMock(return_value=SimpleNamespace(verdict="PASS", terminal_reason="synthetic"))
    # test-contract: seam inspect dispatch without running or claiming a journey
    monkeypatch.setattr(runner, "run", dispatch)
    for name in ("agy-offline", "native-child-cancel", "agy", "fake-agy"):
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--scenario", name, "--evidence", str(tmp_path / "proof")])
        if name in {"agy-offline", "native-child-cancel"}:
            assert runner.main() == 0
            assert dispatch.await_args.args[0].name == name
        else:
            with pytest.raises(SystemExit) as caught:
                runner.main()
            assert caught.value.code == 2
            choices = capsys.readouterr().err.rpartition("(choose from ")[2].rstrip().rstrip(")")
            assert choices.replace("'", "").split(", ") == ["native-child-cancel", "agy-offline", "agy-real"]
    # test-contract: seam aliases must not reach run
    assert dispatch.await_count == 2


@pytest.mark.parametrize(("argv", "code"), [
    (["--scenario", "agy-real"], 2),
    (["--scenario", "agy-real", "--agy-command", "/bin/agy"], 2),
    (["--scenario", "agy-real", "--protect-pid", "4242"], 2),
    (["--scenario", "agy-real", "--agy-command", "/bin/agy", "--protect-pid", "1"], 2),
    (["--scenario", "agy-offline", "--agy-command", "/bin/agy"], 2),
    (["--scenario", "native-child-cancel", "--protect-pid", "4242"], 2),
    (["--scenario", "agy-real", "--agy-command", "/nonexistent/agy", "--protect-pid", "4242"], 2),
    (["--scenario", "agy-real", "--agy-command", "AGY", "--protect-pid", "4242"], 0),
])
def test_agy_real_cli_requires_its_flags_only_for_agy_real(tmp_path, monkeypatch, argv, code):
    agy = tmp_path.resolve() / "agy"
    agy.write_bytes(b"agy program")
    agy.chmod(0o700)
    argv = [str(agy) if arg == "AGY" else arg for arg in argv]
    dispatch = AsyncMock(return_value=SimpleNamespace(verdict="PASS", terminal_reason="synthetic"))
    # test-contract: seam inspect dispatch without running or claiming a journey
    monkeypatch.setattr(runner, "run", dispatch)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *argv, "--evidence", str(tmp_path / "proof")])
    if code:
        if "/nonexistent/agy" in argv:
            assert runner.main() == code
        else:
            with pytest.raises(SystemExit) as caught:
                runner.main()
            assert caught.value.code == code
        assert not (tmp_path / "proof").exists()
        # test-contract: seam rejected flags must not reach run
        assert not dispatch.await_count
        return
    assert runner.main() == 0
    real = dispatch.await_args.args[0]
    assert (real.name, real.sandbox, real.protect, real.required_assertions) == (
        "agy-real", False, 4242, tuple(runner._Agy))


@pytest.mark.parametrize(("text", "accepted"), [
    ("NEONQUAL", True), ("NEONQUAL.", True), ("NEONQUAL\n", True), (" NEONQUAL. ", True),
    ("", False), ("The answer is NEONQUAL", False), ("NEONQUAL\nNEONQUAL", False), ("NEONQUAL..", False),
    ("neonqual", False), ("NEONQUAL" + " " * 57, False), (None, False), (b"NEONQUAL", False),
])
def test_agy_real_result_oracle_is_bounded(text, accepted):
    assert runner._neonqual(text) is accepted
    # The offline oracle stays exact.
    assert runner._AGY_OFFLINE.accept_result("offline agy result")
    assert not runner._AGY_OFFLINE.accept_result("offline agy result.")


def test_agy_real_history_drives_card_text():
    # The real config is built inside its factory; the same oracle on an offline child shows the rule.
    complete = replace(COMPLETE, config=replace(runner._AGY_OFFLINE, accept_result=runner._neonqual))
    history = agy_history(complete, completed=True)
    history["messages"][0]["content"][0]["text"] = complete.initial_prompt
    history["messages"][1]["content"][0]["text"] = "NEONQUAL.\n"
    _, persisted = runner._require_agy_history(runner.Observation(runner.Source.CHILD_HISTORY, history),
                                               complete, completed=True)
    assert persisted == "NEONQUAL.\n"
    card = agy_card(complete, "completed").replace("offline agy result", "NEONQUAL.")
    obs = runner.Observation(runner.Source.TUI, card)
    assert runner._agy_card(obs, complete, "disposable:1", "completed", persisted)
    assert not runner._agy_card(obs, complete, "disposable:1", "completed", "NEONQUAL")
    # The completion box shows elapsed as 1m15s from 60 s and 1h02m from an hour.
    for elapsed in ("1m15s", "1h02m"):
        long_run = runner.Observation(runner.Source.TUI, card.replace("1 turn · 0.1s", f"1 turn · {elapsed}"))
        assert runner._agy_card(long_run, complete, "disposable:1", "completed", persisted), elapsed


@pytest.mark.parametrize("unsafe", [None, "relative", "symlink", "not-executable", "group-writable", "other-owner"])
def test_agy_real_preparation_passes_home_only_to_agy(tmp_path, monkeypatch, unsafe):
    root = tmp_path.resolve()
    agy = root / "bin/agy"
    agy.parent.mkdir()
    agy.write_bytes(b"agy program")
    agy.chmod(0o700)
    target = agy
    if unsafe == "relative":
        target = Path("bin/agy")
    elif unsafe == "symlink":
        target = root / "bin/agy-link"
        target.symlink_to(agy)
    elif unsafe == "not-executable":
        agy.chmod(0o600)
    elif unsafe == "group-writable":
        agy.chmod(0o720)
    real_home = "/nonexistent/real-home"  # a string only: nothing may exist or be read there
    # test-contract: seam fake account metadata; the runner passes it to agy as strings only
    monkeypatch.setattr(runner.pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=real_home, pw_name="henry"))
    if unsafe == "other-owner":
        uid = os.getuid() + 1
        # test-contract: seam another owner without chown
        monkeypatch.setattr(runner.os, "getuid", lambda: uid)
    if unsafe:
        # The factory main() calls rejects the path before any runtime or evidence exists.
        with pytest.raises(runner.RunnerError, match="unsafe agy executable .*resolved absolute path"):
            runner.agy_real_scenario(target, 4242)
        return
    scenario = runner.agy_real_scenario(target, 4242)
    evidence = runner._Evidence(root / "proof", SCRIPT.parents[1], scenario.name)
    private = root / "private"
    private.mkdir()
    runtime = runner._Runtime(SCRIPT.parents[1], private, evidence, scenario)
    runtime.environment(12345)
    home = private / "zeta"
    scenario.prepare(runner.RunContext(runtime, scenario))
    assert json.loads((home / "acp.json").read_text()) == {"agents": {"agy": {"command": "/usr/bin/env", "args": [
        f"HOME={real_home}", "USER=henry", "LOGNAME=henry", "PATH=/usr/bin:/bin:/usr/sbin:/sbin", str(agy), "acp",
    ]}}}
    assert (home / "acp.json").stat().st_mode & 0o777 == 0o600
    assert runtime.env["HOME"] == str(private / "home") and not list((private / "home").iterdir())
    [row] = [json.loads(line) for line in evidence.journal.read_text().splitlines()]
    assert row["agy_command"] == {"size": 11, "sha256": hashlib.sha256(b"agy program").hexdigest()}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["kept", "missing", "denied", "changed", "leader-alive"])
async def test_protected_census_and_agy_leader_are_proven_without_signals(peer, monkeypatch, tmp_path, case):
    # Fake PIDs above every pid_max (Linux <= 2**22, macOS 99998): the runner's real product
    # child is signaled during the run and can never share one of these PIDs.
    guard, lead = 2**22 + 4242, 2**22 + 4343
    protected = {"pid": guard, "pgid": guard, "start": [100, 5]}
    leader = {"pid": lead, "pgid": lead, "start": [200, 7]}
    seen = {guard: [None] if case == "missing" else [protected, {**protected, "start": [101, 0]}]
            if case == "changed" else [protected, protected], lead: [leader]}
    signaled = []
    kill, killpg = os.kill, os.killpg

    def census(asked):
        if case == "denied" and asked == guard:
            raise PermissionError(1, "Operation not permitted")
        return seen[asked].pop(0) if len(seen[asked]) > 1 else seen[asked][0]

    # test-contract: seam synthetic process metadata instead of a real unrelated process
    monkeypatch.setattr(runner, "_census", census)
    monkeypatch.setattr(os, "kill", lambda pid, sig: (signaled.append(pid), kill(pid, sig))[1])
    monkeypatch.setattr(os, "killpg", lambda pid, sig: (signaled.append(pid), killpg(pid, sig))[1])

    async def journey(ctx, obs):
        ctx.pass_assertion(Check.FIRST, await obs.status())
        if case == "leader-alive":
            ctx._runtime.leaders.append(leader)

    result, final, rows = await exercise(tmp_path, replace(scenario(journey), protect=guard))
    assert guard not in signaled and lead not in signaled
    if case in {"missing", "denied"}:
        assert (result.verdict, result.terminal_reason, final["claim"]) == ("FAIL", "protected_process_missing",
                                                                            "not_created")
        assert final["owned_after"] == [] and [row["protected_before"] for row in rows if "protected_before" in row] == [[]]
        errors = [row["protected_before_error"] for row in rows if "protected_before_error" in row]
        if case == "denied":
            assert errors == ["PermissionError(1, 'Operation not permitted')"]
            assert "census not permitted or failed: PermissionError(1" in final["error"]["message"]
        else:
            assert errors == [] and "not a live process" in final["error"]["message"]
        return
    assert [row["protected_before"] for row in rows if "protected_before" in row] == [[protected]]
    expected = {"kept": ("PASS", "normal_exit"), "changed": ("FAIL", "protected_process_changed"),
                "leader-alive": ("FAIL", "cleanup_unproven")}[case]
    assert (result.verdict, result.terminal_reason) == expected, final
    assert final["protected"]["before"] == protected
    if case == "leader-alive":
        assert "agy leader alive" in final["error"]["message"]


def test_census_reads_a_live_process_without_patching():
    # The real identity path (libproc on darwin, /proc on linux) that the agy-real census uses.
    seen = runner._census(os.getpid())
    assert seen == {"pid": os.getpid(), "pgid": os.getpgid(0), "start": seen["start"]}
    assert seen["start"] and all(isinstance(part, int) for part in seen["start"])
    assert runner._census(os.getpid()) == seen


@pytest.mark.parametrize("secret", [
    "/fake/home/fun/zeta/x.py", "henry@example.com", "ya29.a0AfB_x-y", "1//0gAbcdefghijklmnopqrstu",
    "AIza" + "B" * 35, "eyJhbGci.eyJzdWIi.c2lnbmF0", "Bearer abc.def",
])
def test_evidence_redacts_every_write(tmp_path, secret):
    evidence = runner._Evidence(tmp_path.resolve() / "proof", SCRIPT.parents[1], "agy-real")
    evidence.home = "/fake/home"
    observed = {"value": f"seen {secret} end"}
    evidence.row("observed", observation=observed)
    digest = evidence.capture("tui.txt", f"pane {secret}\n")
    evidence.claim({"argv": [secret]})
    evidence.freeze({"verdict": "FAIL", "error": {"message": secret}})
    assert observed == {"value": f"seen {secret} end"}  # oracle input stays unredacted
    for name in ("journal.jsonl", "tui.txt", "claim.json", "result.json"):
        text = (evidence.path / name).read_text()
        assert secret not in text and "/fake/home/" not in text, name
    assert digest == hashlib.sha256((evidence.path / "tui.txt").read_bytes()).hexdigest()
    assert json.loads((evidence.path / "result.json").read_text())["redactions"] == 4
    assert "/fake/homestead" in runner._redact("/fake/homestead", "/fake/home")[0]


@pytest.mark.asyncio
async def test_agy_failure_keeps_last_progress_and_direct_cleanup(peer, tmp_path):
    async def journey(ctx, serve):
        runtime = ctx._runtime
        child = COMPLETE
        run_id = "disposable:1"
        started = runtime.observe(runner.Source.SESSION_HISTORY, agy_row(child, run_id, elapsed=0.0, step="starting"))
        ctx.pass_assertion(runner._Agy.COMPLETE_STARTED, started)
        runtime.diagnostics.append({"agy_child": run_id})
        # The synthetic RPC peer keeps returning a valid but stale starting row.
        serve._list = AsyncMock(return_value=runtime.observe(runner.Source.CHILD_LIST, {"runs": [started.value]}))
        await runner._wait_agy_progress(serve, child, run_id, 0.0, 0.1)

    agy = runner.agy_offline_scenario()
    result, final, rows = await exercise(tmp_path, replace(agy, journey=journey, prepare=None,
                                                          surfaces=frozenset({runner.Surface.SERVE})))
    assert result.verdict == "FAIL"
    assert final["terminal_reason"] == "serve_failed"
    assert final["error"]["type"] == "_WaitError"
    assert "agy progress and elapsed advance" in final["error"]["message"]
    assert "_wait_agy_progress" in final["error"]["traceback"]
    assert final["error"]["last_observation"]["value"]["current_step"] == "starting"
    assert final["owned_before"][0]["identity"][:2] == [os.getpid(), final["owned_before"][0]["pid"]]
    assert final["owned_after"][0]["returncode"] == 0
    assert "owned peer stderr tail" in final["stderr_tail"]["product"]
    assert len(final["stderr_tail"]["product"].encode()) <= runner.TAIL
    assert final["cleanup"] == {"passed": True, "errors": []}
    assert any(row.get("terminal_reason") == "serve_failed" for row in rows)
    assert final["assertions"]["complete_started_serve"] == "passed"
    assert final["assertions"]["complete_progress_serve"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "cancel"])
async def test_acp_first_use_composes_fresh_child_prompt(mode, tmp_path, monkeypatch):
    scenario = runner.agy_offline_scenario()
    runtime = runner._Runtime(SCRIPT.parents[1], tmp_path / "private", None, scenario)
    runtime.private.mkdir()
    runtime.environment(12345)
    scenario.prepare(runner.RunContext(runtime, scenario))
    home = runtime.private / "zeta"
    child = COMPLETE if mode == "complete" else CANCEL
    call = ToolCall("first-use", "agent", {
        "preset": runner._AGY_PRESET, "prompt": child.task, "description": child.description,
        "background": True, "model": runner._AGY_MODEL, "cwd": str(runtime.cwd),
    })
    turn = Mock(wraps=_child._turn)
    history = []

    async def send_prompt(_text, _on_tool, _on_text, *, sequence):
        child_loop = turn.call_args.args[4]
        store = child_loop.store
        history.extend(store.entry(ref).data["message"] for ref in store.branch_refs() if ref.type == "message")
        return "offline"

    prompt = AsyncMock(side_effect=send_prompt)
    # test-contract: seam replace ACP I/O and observe the entry to real _turn without changing its input
    monkeypatch.setattr(acp_session, "ACPSession", lambda *_, **_options: SimpleNamespace(
        start=AsyncMock(), close=AsyncMock(), prompt=prompt, wait_for_idle_wake=AsyncMock(),
        question=None, record=None, transport=SimpleNamespace(session_id="offline"),
    ))
    # test-contract: seam spy on the composed argument before real staging
    monkeypatch.setattr(_child, "_turn", turn)
    with ConversationStore(home / "sessions", cwd=runtime.cwd) as store:
        loop = AgentLoop(None, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True,
                         live_config_home=home, live_config_project_dir=runtime.cwd,
                         agent_catalog=discover_session_agents(home=home, project_dir=runtime.cwd))
        try:
            await agent_runner.run_agent_tool(loop, call, call.arguments, AbortSignal(), None, validated_tool_result, str)
            # test-contract: seam join this background child before closing the parent
            await asyncio.wait_for(loop._background_child_watchers[call.id], 10)
        finally:
            await loop.close()
    expected = f"Run the one-shot offline task.\n\nfirst-use-agy-{mode}-task"
    # test-contract: seam catch composition errors before delivery can change the text
    assert [call.args[5] for call in turn.call_args_list] == [expected]
    # test-contract: seam check delivery sends the same text once, with nothing staged twice
    prompt.assert_awaited_once()
    assert prompt.await_args.args[0] == expected
    [user] = history
    assert user["role"] == "user"
    assert user["metadata"][MESSAGE_ORIGIN_METADATA] == MessageOrigin.AGENT_PROMPT.value
    assert user["content"] == [{"type": "text", "text": expected}]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "cancel", "no-model", "bad-model", "bare", "mixed", "extra"])
async def test_acp_first_use_fixture_wire(mode, tmp_path):
    path = SCRIPT.parents[1] / "tests/fixtures/acp_agent.py"
    root = tmp_path.resolve()
    # test-contract: seam own only the synthetic stdio executable, never the production ACP client
    proc = await asyncio.create_subprocess_exec(sys.executable, str(path), "first-use", cwd=root,
                                               env={"HOME": str(root)}, start_new_session=True,
                                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    async def send(method, params, rid=1):
        # test-contract: transport synthetic ACP fixture stdio, not a serve socket
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode() + b"\n")
        await asyncio.wait_for(proc.stdin.drain(), 10)

    async def receive():
        frame = json.loads(await asyncio.wait_for(proc.stdout.readline(), 10))
        assert frame["jsonrpc"] == "2.0"
        return frame

    try:
        caps = {} if mode == "no-model" else {"session": {"configOptions": {}}}
        await send("initialize", {"protocolVersion": 1, "clientCapabilities": caps, "clientInfo": {"name": "zeta"}})
        if mode == "no-model":
            assert await asyncio.wait_for(proc.wait(), 10) != 0
            return
        assert (await receive())["result"] == {"protocolVersion": 1}
        await send("session/new", {"cwd": str(root), "mcpServers": []}, 2)
        session = (await receive())["result"]
        sid = session["sessionId"]
        model, level = acp_session.NEON_CHOICES["gemini-4-neon-high"]
        if mode == "bad-model":
            model = "not-neon"
        assert [option["currentValue"] for option in session["configOptions"]] != [model, level]
        await send("session/set_config_option", {"configId": "model", "value": model, "sessionId": sid}, 3)
        if mode == "bad-model":
            assert await asyncio.wait_for(proc.wait(), 10) != 0
            return
        assert (await receive())["result"]["configOptions"][0]["currentValue"] == model
        await send("session/set_config_option", {"configId": "thought_level", "value": level, "sessionId": sid}, 5)
        selected = (await receive())["result"]["configOptions"]
        assert [option["currentValue"] for option in selected] == [model, level]
        complete = "Run the one-shot offline task.\n\nfirst-use-agy-complete-task"
        text = {
            "complete": complete,
            "cancel": "Run the one-shot offline task.\n\nfirst-use-agy-cancel-task",
            "bare": "first-use-agy-complete-task",
            "mixed": complete + "\n\nfirst-use-agy-cancel-task",
            "extra": complete + "\n\nfirst-use-agy-complete-task",
        }[mode]
        await send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]}, 4)
        if mode in {"bare", "mixed", "extra"}:
            assert await asyncio.wait_for(proc.wait(), 10) != 0
            assert await asyncio.wait_for(proc.stdout.read(), 10) == b""
            return
        progress = (await receive())["params"]["update"]
        assert progress["sessionUpdate"] == "agent_thought_chunk"
        if mode == "cancel":
            assert progress["content"]["text"] == "waiting for cancellation"
            proc.stdin.close()
            assert await asyncio.wait_for(proc.stdout.read(), 10) == b""
        else:
            assert progress["content"]["text"] == "preparing offline result"
            (root / "release-first-use").touch()
            tool = (await receive())["params"]["update"]
            assert (tool["sessionUpdate"], tool["status"]) == ("tool_call", "completed")
            assert (await receive())["params"]["update"]["content"] == {"type": "text", "text": "offline agy result"}
            assert await receive() == {"jsonrpc": "2.0", "id": 4, "result": {"stopReason": "end_turn"}}
            proc.stdin.close()
        assert await asyncio.wait_for(proc.wait(), 10) == 0
    finally:
        proc.stdin.close()
        if proc.returncode is None:
            proc.kill()
            await asyncio.wait_for(proc.wait(), 10)
