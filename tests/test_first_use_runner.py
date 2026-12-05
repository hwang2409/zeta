"""Drive the public runner with a disposable PTY/RPC peer, never live zeta."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import signal
import socket
import sys
from dataclasses import replace
from enum import StrEnum
from pathlib import Path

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
import asyncio, json, os, pathlib, signal, sys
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
                    rows.append(dict(tool_result=dict(structured_content=dict(handle=ID, status='cancellation_confirmed'))))
                result = dict(messages=rows)
            elif method == 'child_run_list': result = dict(runs=[row('canceled' if ended else 'running')])
            elif method == 'child_run_events': result = dict(child=row('canceled'), messages=[])
            elif method == 'child_run_history': result = dict(messages=[dict(role='assistant', content='first-use native child tail')])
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
        server = await asyncio.start_unix_server(rpc, path)
        path.chmod(0o600)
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
@pytest.mark.parametrize("mutant", ("none", "old-start-completed", "missing-composer", "stale-terminal-card"))
async def test_native_journey_rejects_old_production_signals(peer, monkeypatch, tmp_path, mutant):
    boot = PEER
    if mutant == "old-start-completed":
        boot = boot.replace("child=row('running')", "child=row('completed')")
    elif mutant == "missing-composer":
        boot = boot.replace(" › type a message...", "                      ")
    elif mutant == "stale-terminal-card":
        boot = boot.replace("draw('canceled')", "draw('canceled running')")
    # test-contract: seam inject fault or fake process at the real runner seam
    monkeypatch.setattr(runner, "_BOOT", boot)
    result, final, _ = await exercise(tmp_path, runner.native_child_cancel_scenario(), runner.Surface.TUI)
    assert final["cleanup"]["passed"], final
    if mutant == "none":
        # No /api/tags (or /api/chat) before readiness: the startup oracle
        # cannot depend on a fake provider request that never occurs.
        assert result.verdict == "PASS", final
        assert all(value == "passed" for value in final["assertions"].values())
        assert (tmp_path / "proof/tui-live.txt").exists()
        assert (tmp_path / "proof/tui-terminal.txt").exists()
    else:
        assert result.verdict == "FAIL", final
        if mutant == "old-start-completed":
            assert "child_started expected running" in final["error"]["message"]
        elif mutant == "missing-composer":
            assert "visible composer" in final["error"]["message"]
        else:
            assert final["assertions"]["terminal_tui"] == "pending"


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
        monkeypatch.setattr(runner.asyncio, "start_server", no_bind)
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
        boot = boot.replace("path.unlink(missing_ok=True)", "import socket; path.unlink(missing_ok=True); socket.socket(socket.AF_UNIX).bind(str(path))")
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
    if phase == "freeze":
        assert final is None
        assert rows[-1]["terminal_reason"] == "evidence_finalize_failed"
    else:
        assert final["cleanup"]["passed"], final
        assert final["claim"] == ("not_created" if phase == "preflight" else "created")


@pytest.mark.asyncio
async def test_cleanup_refuses_changed_identity_without_signaling(peer, monkeypatch, tmp_path):
    boot = PEER.replace("loop.add_signal_handler(signal.SIGTERM, stop.set)",
                        "loop.add_signal_handler(signal.SIGTERM, lambda: print('unexpected TERM', file=sys.stderr))")
    boot = boot.replace("await writer.wait_closed()", "await writer.wait_closed(); asyncio.get_running_loop().call_later(0.25, stop.set)")
    # test-contract: seam inject fault or fake process at the real runner seam
    monkeypatch.setattr(runner, "_BOOT", boot)
    original = runner._identity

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
async def test_wire_requests_are_bounded_input_not_proof():
    provider = runner._Provider(lambda chat: runner.Reply(text=chat.messages[-1]["content"], hold=True))
    port = await asyncio.wait_for(provider.start(), 10)

    async def exchange(request, *, streaming=False):
        reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 10)
        try:
            writer.write(request)
            await asyncio.wait_for(writer.drain(), 10)
            header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            if streaming:
                # test-contract: transport loopback HTTP NDJSON, not newline JSON-RPC
                body = await asyncio.wait_for(reader.readline(), 10)
            else:
                body = await asyncio.wait_for(reader.read(), 10)
            return header.split(b"\r\n")[0], body
        finally:
            writer.close()
            await asyncio.wait_for(writer.wait_closed(), 10)

    def post(body):
        return (b"POST /api/chat HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: "
                + str(len(body)).encode() + b"\r\n\r\n" + body)

    tags = b"GET /api/tags HTTP/1.1\r\n\r\n"
    chat = b'{"model":"qwen3:4b","stream":true,"messages":[{"role":"user","content":"prompt"}]}'
    try:
        for request in (tags, post(chat), b"GET /api/show HTTP/1.1\r\n\r\n"):
            status, _ = await asyncio.wait_for(exchange(request), 10)
            assert status == b"HTTP/1.1 400 Bad Request"
        provider.prompt = provider.model_picker = True
        for request in (post(b"[]"), post(b'{"model":1,"model":2}'), post(b'{"messages":NaN}'),
                        post(chat.replace(b'"prompt"', b'0')), post(b"x" * 1_048_577)[:100],
                        b"POST /api/chat HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
                        b"POST /api/chat HTTP/1.1\r\nX: " + b"x" * 17000 + b"\r\n\r\n"):
            status, _ = await asyncio.wait_for(exchange(request), 10)
            assert status == b"HTTP/1.1 400 Bad Request"
        status, raw = await asyncio.wait_for(exchange(tags), 10)
        assert status == b"HTTP/1.1 200 OK"
        assert json.loads(raw) == {"models": [{"name": "qwen3:4b"}]}
        status, raw = await asyncio.wait_for(exchange(post(chat), streaming=True), 10)
        assert status == b"HTTP/1.1 200 OK"
        assert json.loads(raw) == {"done": False, "message": {"content": "prompt", "role": "assistant"}, "model": "qwen3:4b"}
    finally:
        await asyncio.wait_for(provider.close(), 10)
    with pytest.raises(ConnectionRefusedError):
        await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 10)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt network rules")
async def test_sandbox_allows_fake_port_but_not_another_owned_loopback_listener(peer, monkeypatch, tmp_path):
    with socket.socket() as other:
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
@pytest.mark.parametrize("stage", (runner.Stage.STARTUP, runner.Stage.SHUTDOWN))
async def test_interruption_at_owned_process_transitions(peer, monkeypatch, tmp_path, stage):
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
    assert result.terminal_reason == f"{stage}_interrupted"
    assert final["cleanup"]["passed"], final
    assert all(item["returncode"] is not None for item in final["owned_after"])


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
