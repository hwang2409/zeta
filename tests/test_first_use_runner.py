"""Drive the public runner with a disposable PTY/RPC peer, never live zeta."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/first_use_runner.py"
SPEC = importlib.util.spec_from_file_location("first_use_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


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
    result = await asyncio.wait_for(runner.run(scenario, path, surface), 10)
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
